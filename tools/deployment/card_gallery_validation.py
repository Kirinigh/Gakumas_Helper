"""Verify card galleries which retain part of a previously disabled catalog.

The staged classification binds the uncompressed gallery digests. The two
runtime galleries can keep markers inline (schema 2) or share one marker
table (schema 3). The badge gallery always keeps its own schema-2 mask.
Only the source tree contains the raw arena union ancestor.
"""

from __future__ import annotations

import io
import os
import re
import json
import hashlib
import subprocess
from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Mapping, Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

COMPONENTS = {
    "card_vision": "skill-base",
    "arena_card_vision": "skill-arena",
    "arena_badge_reference": "badge-reference",
}
CLASSIFICATION = "data/skill_card_classification.json"
MARKERS = "resource/base/model/shared_upgrade_markers_v1.npz"
BADGE = "arena_badge_reference"
MASK_RULE = "temporary-placeholder-reference-v1"
PLACEHOLDER_TOOL = "task095-temporary-placeholder-append-v1"


class GalleryValidationError(ValueError):
    """The release disagrees with the accepted data or its runtime contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GalleryValidationError(message)


def _file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise GalleryValidationError(f"invalid gallery path: {relative!r}")
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()) and path.is_file(), f"missing or escaping gallery file: {relative}")
    return path


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _arrays(source: Path | io.BytesIO) -> dict[str, np.ndarray]:
    with np.load(source, allow_pickle=False) as data:
        _require(len(set(data.files)) == len(data.files), "duplicate array in gallery")
        return {k: data[k] for k in data.files}


def _archive_digest(data: Mapping[str, np.ndarray]) -> str:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **data)
    return hashlib.sha256(buffer.getbuffer()).hexdigest().upper()


def _verify_archives(checks: list[tuple[str, dict, str]]) -> None:
    # Compression is independent for each immutable archive. Keep the same
    # NumPy writer and byte digests; never normalize or reorder the members.
    with ThreadPoolExecutor(max_workers=3) as workers:
        actual = workers.map(_archive_digest, (data for _, data, _ in checks))
        for (label, _, expected), digest in zip(checks, actual, strict=True):
            _require(digest == expected, f"{label} archive digest differs")


def _marker_table(path: Path) -> np.ndarray:
    marker_file = _arrays(path)
    _require(set(marker_file) == {"upgrade_marker_table"}, "unexpected shared marker table members")
    table = marker_file["upgrade_marker_table"]
    _require(
        table.dtype == np.float32
        and table.ndim == 4
        and table.shape[1:] == (24, 24, 3)
        and 0 < len(table) <= 65536
        and np.isfinite(table).all(),
        "invalid shared marker table",
    )
    return table


def _baseline_reader(assets: Path, baseline: Path | None, expected: str) -> Callable[[str], bytes]:
    """Select by the retained classification digest, never by release number."""
    if baseline is not None:
        _require(_digest(_file(baseline, CLASSIFICATION).read_bytes()) == expected, "wrong gallery baseline classification")
        return lambda relative: _file(baseline, relative).read_bytes()

    # Only read local Git objects. Detached source exports and shallow clones
    # can supply the previous gallery tree directly instead.
    repo = assets.parent
    if (repo / ".git").exists() and assets.name == "assets":

        def git(*args: str) -> bytes:
            try:
                return subprocess.check_output(
                    ["git", "--no-optional-locks", "-C", str(repo), *args],
                    env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
                    stderr=subprocess.PIPE,
                )
            except (OSError, subprocess.CalledProcessError) as error:
                raise GalleryValidationError("cannot read local gallery history; supply --gallery-baseline") from error

        history = git("log", "--first-parent", "-2", "--format=%H", "--", "assets/" + CLASSIFICATION)
        for line in history.splitlines():
            prefix = line.decode("ascii") + ":assets/"
            if _digest(git("cat-file", "blob", prefix + CLASSIFICATION)) == expected:
                return lambda relative: git("cat-file", "blob", prefix + relative)
    raise GalleryValidationError("retained gallery baseline unavailable; supply --gallery-baseline")


def _coverage(index: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    rows = index["gallery_coverage"]
    result = {row["component"]: row for row in rows}
    _require(len(rows) == len(COMPONENTS) and set(result) == set(COMPONENTS.values()), "classification coverage is incomplete")
    return result


def _cards(index: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    cards = index["cards"]
    _require(all(type(row["business_id"]) is int for row in cards), "invalid classification ID type")
    _require([row["business_id"] for row in cards] == list(range(1, len(cards) + 1)), "classification IDs are incomplete or unordered")
    return {row["business_id"]: row for row in cards}


def _disabled(cards: Mapping[int, dict[str, Any]]) -> list[int]:
    return [bid for bid, row in cards.items() if "temporary_placeholder" in row["source"]]


def _check_disabled_suffix(before, after, disabled):
    added = list(range(len(before) + 1, len(after) + 1))
    _require(list(after) == [*before, *added] and len(added) % 2 == 0
             and _disabled(before) and disabled == _disabled(before) + added, "invalid disabled-only suffix")
    for bid, row in before.items():
        _require(row == after[bid], f"unrelated classification changed: {bid}")
    for bid in added[::2]:
        normal, plus = after[bid], after[bid + 1]
        _require(
            normal["upgraded"] is False and plus["upgraded"] is True
            and not normal["name"].endswith(("+", "＋")) and plus["name"] in (normal["name"] + "+", normal["name"] + "＋")
            and all(normal[key] == plus[key] for key in ("kind", "plan", "rarity"))
            and all(normal["source"][key] == plus["source"][key] for key in ("catalog_source_type", "catalog_p_idol_id", "card_type"))
            and all(row["source"]["temporary_placeholder"]["provisional_family_id"] == f"provisional:{bid}" for row in (normal, plus)),
            f"invalid disabled pair: {bid}",
        )


def _check_transition(before, after, disabled) -> set[int]:
    if len(after) > len(before):
        _check_disabled_suffix(before, after, disabled)
        return set()
    _require(before.keys() == after.keys(), "retained gallery catalog scope changed")
    old_disabled = set(_disabled(before))
    activated = old_disabled - set(disabled)
    _require(bool(activated) and set(disabled) < old_disabled, "retained gallery activation set is invalid")
    families = {bid: before[bid]["source"]["temporary_placeholder"]["provisional_family_id"] for bid in old_disabled}
    _require({families[i] for i in activated}.isdisjoint(families[i] for i in disabled), "partially activated card family")
    for bid, row in after.items():
        if bid not in activated:
            _require(before[bid] == row, f"unrelated classification changed: {bid}")
    return activated


def _check_catalog(cards, catalog, checked_ids):
    _require(
        all(type(r["id"]) is int for r in catalog) and [r["id"] for r in catalog] == list(cards),
        "packaged catalog order or IDs changed",
    )
    for bid in checked_ids:
        row = cards[bid]
        actual = catalog[bid - 1]
        _require(
            row["name"] == actual["name"]
            and row["upgraded"] is actual["upgraded"]
            and row["plan"] == actual["plan"]
            and row["rarity"] == actual["rarity"]
            and row["source"]["catalog_source_type"] == actual["sourceType"]
            and row["source"]["catalog_p_idol_id"] == (actual.get("pIdolId") or None),
            f"card identity differs from packaged catalog: {bid}",
        )


def _badge_refresh_targets(before, after, names, *, adding=False):
    """A fixed-icon refresh cannot change any classification or activate a placeholder."""
    _require({k: v for k, v in before.items() if k != "gallery_coverage"}
             == {k: v for k, v in after.items() if k != "gallery_coverage"}, "badge refresh changed classification")
    _require(isinstance(names, list) and names and all(isinstance(n, str) for n in names)
             and names == sorted(set(names)), "invalid refreshed badge names")
    cards = _cards(after)
    targets = {}
    pairs = set()
    if adding:
        _require(len(names) == 2, "additional badge references require a single normal/+ pair")
    pattern = r"([1-9][0-9]*)[.](v2)[.]png" if adding else r"([1-9][0-9]*)_([1-9][0-9]*)[.]png"
    for name in names:
        match = re.fullmatch(pattern, name)
        _require(match is not None, "invalid refreshed badge variant")
        bid, suffix = int(match[1]), match[2]
        row = cards.get(bid)
        _require(row and "temporary_placeholder" not in row["source"] and row.get("internal_id")
                 and row.get("asset_id") and type(row["upgraded"]) is bool, "badge refresh requires existing native identities")
        targets[name] = (bid, row["internal_id"])
        pairs.add((row["internal_id"], row["asset_id"], suffix, row["upgraded"]))
    _require(len(pairs) == len(names) and all((i, a, suffix, not grade) in pairs for i, a, suffix, grade in pairs),
             "badge refresh splits a normal/+ variant")
    return targets


def _verify_badge_additions(old, new, targets, live_count):
    """Only insert a complete pair before the live suffix. Retain existing and disabled rows byte for byte."""
    _require(old.keys() == new.keys() and len(targets) == 2, "additional badge fields or count differ")
    count = int(old["reference_enabled"].sum())
    pos = count - live_count
    _require(0 < pos < count and all(re.fullmatch(r"L[0-9]{4}", n) for n in old["reference_names"][pos:count]),
             "additional badge references require the retained live suffix")
    for key, left in old.items():
        right = new[key]
        _require(right.shape == (len(left) + 2, *left.shape[1:]) and left.dtype == right.dtype
                 and right[:pos].tobytes() == left[:pos].tobytes() and right[pos + 2:].tobytes() == left[pos:].tobytes(),
                 f"additional badge references changed retained {key}")
    names = new["reference_names"].tolist()
    _require(len(names) == len(set(names)) and names[pos:pos + 2] == sorted(targets, key=lambda n: targets[n][0]),
             "additional badge names or order differ")
    seen = {row.tobytes() for row in old["top_coarse"]}
    for i in range(pos, pos + 2):
        bid, native = targets[names[i]]
        original = np.flatnonzero(old["business_ids"] == bid)
        _require(len(original) == 1 and old["reference_enabled"][original[0]]
                 and old["reference_names"][original[0]] == f"{bid}.png"
                 and old["visual_group_ids"][original[0]] == native
                 and new["reference_enabled"][i] and new["business_ids"][i] == bid
                 and new["visual_group_ids"][i] == native, "additional badge identity differs")
        coarse = new["top_coarse"][i].tobytes()
        _require(coarse not in seen, "additional badge duplicates existing identity feature")
        seen.add(coarse)


def _verify_refresh_rows(old, new, targets):
    """Allow only the declared coarse and green features. Keep names, order and the enabled mask exact."""
    _require(old.keys() == new.keys(), "badge refresh array keys changed")
    changed = set()
    for key, left in old.items():
        right = new[key]
        _require(left.shape == right.shape and left.dtype == right.dtype, f"badge refresh layout changed: {key}")
        if targets and key in ("top_coarse", "green_masks"):
            changed.update(np.flatnonzero((left != right).reshape(len(left), -1).any(axis=1)).tolist())
        else:
            _require(left.tobytes() == right.tobytes(), f"badge refresh changed retained {key}")
    if targets:
        names = old["reference_names"].tolist()
        _require(len(names) == len(set(names)) and {names[i] for i in changed} == set(targets),
                 "badge changes differ from the approved names")
        for i in changed:
            _require(old["reference_enabled"][i] and targets[names[i]] == (int(old["business_ids"][i]), str(old["visual_group_ids"][i])),
                     "badge refresh identity or scope differs")


def _expanded(data: Mapping[str, np.ndarray], table: np.ndarray) -> dict[str, np.ndarray]:
    _require("upgrade_markers" not in data and "upgrade_marker_indices" in data, "mixed or missing shared marker representation")
    indices = data["upgrade_marker_indices"]
    _require(
        indices.dtype == np.uint16 and indices.shape == (len(data["card_ids"]),) and int(indices.max(initial=0)) < len(table),
        "invalid shared marker indices",
    )
    # Keep the original archive member order when restoring the schema-2 bytes.
    return {
        ("upgrade_markers" if key == "upgrade_marker_indices" else key): (table[values] if key == "upgrade_marker_indices" else values)
        for key, values in data.items()
    }


def _verify_previous_rows(old, new, activated: set[int], field: str, appended: tuple[int, ...] = ()) -> None:
    _require(old.keys() == new.keys(), "gallery array names changed since the baseline")
    old_ids = old[field].astype(int)
    new_ids = new[field].astype(int)
    if appended:
        start = len(old_ids)
        _require(not activated and new_ids[start:].tolist() == list(appended)
                 and not old["reference_enabled"][-1] and not new["reference_enabled"][start:].any(), "invalid disabled tail")
        for key, values in old.items():
            prefix = new[key][:start]
            _require(prefix.dtype == values.dtype and prefix.shape == values.shape and prefix.tobytes() == values.tobytes(),
                     f"retained gallery rows changed: {key}")
            if key not in {field, "visual_group_ids", "class_names", "upgrade_counts", "reference_names"}:
                # All placeholders use the same neutral art, including the shared marker index.
                _require(all(row.tobytes() == values[-1].tobytes() for row in new[key][start:]),
                         f"appended placeholder payload changed: {key}")
        return
    old_kept = ~np.isin(old_ids, list(activated))
    new_kept = ~np.isin(new_ids, list(activated))
    _require(
        old_ids[~old_kept].tolist() == new_ids[~new_kept].tolist() == sorted(activated)
        and not old["reference_enabled"][~old_kept].any()
        and new["reference_enabled"][~new_kept].all(),
        "replacement did not transition from disabled to enabled",
    )
    for key, values in old.items():
        left, right = values[old_kept], new[key][new_kept]
        _require(np.array_equal(left, right), f"retained gallery rows changed: {key}")


@dataclass
class VerifiedGalleries:
    history: Path
    parents: dict[str, tuple[Path, dict[str, Any]]]
    arrays: dict[str, dict[str, np.ndarray]]


def _approved_assets(candidate: Path, assets: Path, relative: str) -> None:
    _require(
        _file(candidate, relative).read_bytes() == _file(assets, relative).read_bytes(),
        f"packaged bytes differ from approved source: {relative}",
    )


def _check_mask(data, field, count, enabled, disabled):
    flags = data["reference_enabled"]
    ids = data[field].astype(int)
    _require(ids.ndim == 1 and flags.ndim == 1, "invalid gallery identity dimensions")
    _require(
        type(count) is int
        and count > 0
        and flags.dtype == np.bool_
        and flags.shape == ids.shape == (count + len(disabled),)
        and flags[:count].all()
        and not flags[count:].any(),
        "enabled prefix or disabled mask differs",
    )
    _require(set(ids[:count]) == enabled and ids[count:].tolist() == disabled, "enabled or disabled IDs disagree")
    _require(all(array.ndim and len(array) == len(ids) for array in data.values()), "gallery row arrays disagree")
    return ids


@dataclass
class PriorGalleries:
    read: Callable[[str], bytes]
    coverage: dict[str, dict]
    classification_sha256: str
    disabled: list[int]
    enabled: set[int]
    activated: set[int]
    appended: tuple[int, ...] = ()
    refresh: dict[str, tuple[int, str]] | None = None

    def compare(self, rel, build, tag, field, stored, expanded, table, checks):
        prior = self.coverage[tag]
        _require(build["retained_classification_sha256"] == self.classification_sha256, "retained classification binding differs")
        _require(
            build["retained_disabled_reference_proof"]
            == {
                "manifest_sha256": prior["manifest_sha256"],
                "gallery_sha256": prior["gallery_sha256"],
                "disabled_business_ids": self.disabled,
                "enabled_business_ids": sorted(self.enabled),
                "rule_version": MASK_RULE,
            },
            f"{tag} retained evidence differs",
        )
        blob = self.read(rel)
        old = _arrays(io.BytesIO(blob))
        _check_mask(old, field, prior["row_count"] - len(self.disabled), self.enabled, self.disabled)
        if "upgrade_marker_indices" in old:
            if table is None:
                raise GalleryValidationError("compressed baseline needs its marker table; supply --gallery-baseline")
            prior_raw = _expanded(old, table)
            checks.append((f"{tag} prior", prior_raw, prior["gallery_sha256"]))
        else:
            _require(_digest(blob) == prior["gallery_sha256"], f"{tag} prior gallery digest differs")
            prior_raw = old
        if self.refresh:
            _require(not self.appended and not self.activated, "badge refresh cannot change gallery scope")
            if "upgrade_marker_indices" in old and "upgrade_marker_indices" in stored:
                _verify_refresh_rows(old, stored, {})
            if tag == COMPONENTS[BADGE] and "additional_badge_references" in build:
                prior_badge = json.loads(self.read((Path(rel).parent / "manifest.json").as_posix()))
                live_count = sum(row["added_reference_count"] for row in prior_badge["source"]["live_reference_updates"])
                _verify_badge_additions(prior_raw, expanded, self.refresh, live_count)
            else:
                _verify_refresh_rows(prior_raw, expanded, self.refresh if tag == COMPONENTS[BADGE] else {})
            return
        if "upgrade_marker_indices" in old and "upgrade_marker_indices" in stored:
            # Retained rows must preserve the indices as well as the pixels.
            _verify_previous_rows(old, stored, self.activated, field, self.appended)
        _verify_previous_rows(prior_raw, expanded, self.activated, field, self.appended)


def _check_disabled_rows(manifest, data, count, cards, disabled, previous=None):
    declaration = manifest["source"]["temporary_placeholders"]
    refs = declaration["references"]
    _require(declaration["business_ids"] == disabled and len(refs) == len(disabled), "placeholder list differs")
    for i, bid in enumerate(disabled):
        card = cards[bid]
        temp = card["source"]["temporary_placeholder"]
        group = temp["provisional_family_id"]
        expected = dict(business_id=bid, name=card["name"], upgraded=card["upgraded"], visual_group_id=group, reference_enabled=False)
        if previous and bid in previous.appended:
            _require(temp["catalog"] == manifest["build"]["current_catalog_source"] and temp["catalog"] != declaration["catalog"],
                     f"appended catalog binding differs: {bid}")
            if "reference_names" in data:
                _require(data["reference_names"][count + i] == f"T{bid:04d}", f"placeholder badge name differs: {bid}")
        if temp["catalog"] != declaration["catalog"]:
            # An existing override must already be pinned in the unchanged predecessor classification.
            _require(previous and (bid in previous.appended or bid in previous.disabled), f"unbound placeholder catalog: {bid}")
            expected["catalog"] = temp["catalog"]
        _require(
            temp["reference_enabled"] is False
            and temp["rule_version"] == MASK_RULE
            and temp["image_sha256"] == declaration["image_sha256"]
            and refs[i] == expected
            and str(data["visual_group_ids"][count + i]) == group,
            f"placeholder binding differs: {bid}",
        )
        if "upgrade_counts" in data:
            _require(
                data["class_names"][count + i] == f"{bid}_temp" and int(data["upgrade_counts"][count + i]) == int(card["upgraded"]),
                f"placeholder class or upgrade state differs: {bid}",
            )


def _check_parent(directory, manifest, coverage, data, count, badge, checks):
    build = manifest["build"]
    path = _file(directory, "inherited-manifest.json")
    parent = _json(path)
    parent_schema = 2 if badge else 1
    _require(
        type(parent["schema_version"]) is int and parent["schema_version"] == parent_schema and manifest["component"] == parent["component"],
        "invalid inherited manifest",
    )
    binding = build["enabled_parent_validation" if badge else "inherited_validation"]
    prefix = {k: v[:count] for k, v in data.items() if badge or k != "reference_enabled"}
    # The badge wrapper's enabled prefix (including its all-true mask)
    # is already encoded and verified by _validate_ready_masked_badge_inheritance.
    if not badge:
        checks.append(("enabled prefix", prefix, parent["gallery"]["sha256"]))
    _require(
        build["tool_contract"] == PLACEHOLDER_TOOL
        and build["mode"] == "GALLERY_ONLY_NO_TRAINING"
        and build["base_manifest_sha256"] == _digest(path.read_bytes())
        and build["base_gallery_sha256"] == parent["gallery"]["sha256"],
        "inherited manifest or enabled prefix digest differs",
    )
    _require(
        binding
        == {
            "manifest_path": path.name,
            "manifest_sha256": build["base_manifest_sha256"],
            "gallery_sha256": build["base_gallery_sha256"],
            "row_count": count,
            "scope": "enabled_original_rows_only",
            "array_relation": "EXACT_PREFIX",
        },
        "enabled prefix validation binding differs",
    )
    _require(parent.get("model") == manifest.get("model"), "encoder declaration changed")
    runtime = dict(
        parent["runtime"],
        temporary_reference_rule_version=MASK_RULE,
        temporary_placeholder_business_ids=manifest["runtime"]["temporary_placeholder_business_ids"],
    )
    _require(manifest["runtime"] == runtime, "runtime thresholds or placeholder rule changed")
    _require(
        coverage["enabled_business_id_count"] == len(set(map(int, data["business_ids" if badge else "card_ids"][:count]))),
        "classification enabled count differs",
    )
    if not badge:
        class_table = (json.dumps(prefix["class_names"].tolist(), ensure_ascii=False, indent=2) + "\n").encode()
        _require(
            parent["gallery"]["class_table_sha256"] in {_digest(class_table), _digest(class_table.replace(b"\n", b"\r\n"))},
            "enabled prefix class table changed",
        )
    return parent


def _check_p_item_exclusions(index, catalog):
    """The packaged classification must actually keep disabled pairs and TOPS out of image matching."""
    from agent.arena_winrate._p_item_eligibility import PLANS, _source_matches, _declared_placeholders

    items = index.get("items") if isinstance(index, dict) else None
    _require(isinstance(items, list) and all(isinstance(row, dict) and type(row.get("business_id")) is int for row in items),
             "invalid P-item classification rows")
    rows = {row["business_id"]: row for row in items}
    _require(len(rows) == len(items), "duplicate P-item classification ID")
    declaration = index.get("temporary_missing_references", {})
    ids = declaration.get("business_ids", []) if isinstance(declaration, dict) else None
    _require(isinstance(ids, list) and all(type(i) is int for i in ids)
             and _declared_placeholders(index, rows) == frozenset(ids), "P-item disabled pairs disagree with the reader")
    # A stale index can pass byte checks against its own source but leave event items
    # in the reader's unknown-kind fallback. Check only the stage rows affected by this.
    _require(isinstance(catalog, list) and all(isinstance(item, dict) for item in catalog), "invalid P-item catalog")
    for item in catalog:
        if item.get("sourceType") != "tops" or item.get("mode") != "stage":
            continue
        bid = item.get("id")
        row = rows.get(bid) if type(bid) is int else None
        _require(row is not None and row.get("kind") == "other" and row.get("reference_available") is False
                 and row.get("paired_business_id") is None and row.get("plan") == item.get("plan")
                 and isinstance(row.get("plan"), str) and row["plan"] in PLANS and _source_matches(item, row),
                 f"TOPS P-item exclusion differs from catalog: {bid}")


def _verify_runtime(paths, enabled, counts):
    # Use the release tools' checked-out readers, never the candidate's Python modules.
    from agent.card_selection.embedding import EmbeddingCardRecognizer
    from agent.live_decision.masked_art import FrozenMaskedArt
    from agent.arena_winrate.badge_reference import BadgeReferenceGallery

    for key, root in paths.items():
        if key == BADGE:
            gallery = BadgeReferenceGallery.load(root)
        else:
            rec = EmbeddingCardRecognizer.load(root)
            gallery = rec.gallery
            if key == "card_vision":
                hif = FrozenMaskedArt.load(rec, root / "hif")
                _require(
                    len(hif._prepared) == 7 and all(set(map(int, model.gallery.card_ids)) == enabled for model in hif._prepared.values()),
                    "masked gallery profiles or enabled IDs differ",
                )
        _require(int(gallery.reference_enabled.sum()) == counts[key], f"{key} runtime enabled count differs")


def validate_retained_galleries(
    candidate: Path,
    *,
    assets: Path,
    baseline: Path | None,
    manifests: Mapping[str, dict],
    paths: Mapping[str, str],
    catalog_path: Path,
    status: str,
    placeholder_sha256: str,
) -> VerifiedGalleries:
    """Bind package rows to the accepted source tree, prior galleries and current catalog."""
    candidate, assets = candidate.resolve(), assets.resolve()
    _require(not assets.is_relative_to(candidate), "approved source assets must be independent of the candidate")
    schema = manifests["card_vision"]["schema_version"]
    compact = schema == 3
    for name in COMPONENTS:
        version = manifests[name]["schema_version"]
        _require(
            type(version) is int and version == (2 if name == BADGE else schema) and version in (2, 3),
            "mixed or unsupported card gallery schemas",
        )
    directories = {k: _file(candidate, paths[k]).parent for k in COMPONENTS}
    arena_dir = Path(paths["arena_card_vision"]).parent
    history = arena_dir / "preserved_base"
    if compact:
        _require(not (candidate / history).exists(), "compact package contains source-only arena history")
    for filename in (CLASSIFICATION, "data/p_item_classification.json", "data/p_item_detail_text.json"):
        _approved_assets(candidate, assets, filename)
    index = _json(_file(assets, CLASSIFICATION))
    cards = _cards(index)
    disabled = _disabled(cards)
    enabled = set(cards) - set(disabled)
    _require(disabled and enabled and index["status"] == status, "invalid retained classification status or scope")
    coverage = _coverage(index)
    previous = None
    activated = set()
    prev_hash = manifests["card_vision"]["build"].get("retained_classification_sha256")
    change_fields = {"refreshed_badge_references", "additional_badge_references"}
    declared = change_fields.intersection(manifests[BADGE]["build"])
    _require(len(declared) <= 1, "cannot add and replace badge references together")
    adding = "additional_badge_references" in declared
    refreshing = bool(declared)
    _require(not refreshing or prev_hash is not None, "badge refresh requires a verified predecessor")
    _require(all(change_fields.isdisjoint(manifests[key]["build"]) for key in COMPONENTS if key != BADGE),
             "badge refresh metadata on an embedding component")
    if prev_hash is not None:
        read = _baseline_reader(assets, baseline, prev_hash)
        old_index = json.loads(read(CLASSIFICATION))
        old_cards = _cards(old_index)
        old_disabled = _disabled(old_cards)
        refreshed = None
        if refreshing:
            field, = declared
            refreshed = _badge_refresh_targets(old_index, index, manifests[BADGE]["build"][field], adding=adding)
        else:
            activated = _check_transition(old_cards, cards, disabled)
        appended = tuple(bid for bid in cards if bid not in old_cards)
        if appended:
            _require(index["sources"]["temporary_placeholder_catalog"] == old_index["sources"]["temporary_placeholder_catalog"],
                     "retained placeholder source changed")
        previous = PriorGalleries(read, _coverage(old_index), prev_hash, old_disabled, set(old_cards) - set(old_disabled),
                                   activated, appended, refreshed)
    else:
        _require(disabled == list(range(len(enabled) + 1, len(cards) + 1)), "noncontiguous placeholders need retained proof")
        _require(baseline is None, "unexpected baseline for append-only galleries")
    checked_ids = set(disabled) | activated
    if previous and previous.refresh:
        checked_ids.update(bid for bid, _ in previous.refresh.values())
    _check_catalog(cards, _json(catalog_path), checked_ids)
    _check_p_item_exclusions(_json(_file(assets, "data/p_item_classification.json")), _json(_file(catalog_path.parent, "p_items.json")))
    table = None
    # A source checkout may omit the shared table. The source manifests still
    # bind it, and the classification pins both original (expanded) archives.
    if compact:
        path = _file(candidate, MARKERS)
        if (assets / MARKERS).exists():
            _approved_assets(candidate, assets, MARKERS)
        marker_sha = _digest(path.read_bytes())
        table = _marker_table(path)
    prior_table = table
    if previous:
        # Prefer the predecessor's own table. A source checkout may track
        # only the indices, in which case the prior raw digest must still
        # be reproduced exactly using the current table.
        if baseline is not None and (baseline / MARKERS).is_file():
            prior_table = _marker_table(_file(baseline, MARKERS))
        elif not compact and (assets / MARKERS).is_file():
            prior_table = _marker_table(_file(assets, MARKERS))
    parents = {}
    expanded = {}
    counts = {}
    for key, tag in COMPONENTS.items():
        badge = key == BADGE
        root = directories[key]
        rel = Path(paths[key]).parent
        manifest = manifests[key]
        info = manifest["gallery"]
        build = manifest["build"]
        record = coverage[tag]
        if compact:
            _approved_assets(candidate, assets, paths[key])
            _approved_assets(candidate, assets, (rel / info["path"]).as_posix())
        else:
            _require(
                _digest(_file(candidate, paths[key]).read_bytes()) == record["manifest_sha256"],
                f"{key} schema-2 manifest differs from approved classification",
            )
        for file in ["inherited-manifest.json", "temporary-card.png"]:
            _approved_assets(candidate, assets, (rel / file).as_posix())
        _require(
            manifest["production_handoff"]["status"] == manifest["validation"]["state"] == status, f"{key} placeholder handoff status differs"
        )
        _require(
            manifest["runtime"]["temporary_placeholder_business_ids"] == disabled
            and all(type(bid) is int for bid in manifest["runtime"]["temporary_placeholder_business_ids"]),
            f"{key} placeholder IDs differ from classification",
        )
        declaration = manifest["source"]["temporary_placeholders"]
        _require(
            declaration["status"] == status
            and declaration["catalog"] == index["sources"]["temporary_placeholder_catalog"]
            and declaration["image_path"] == "temporary-card.png"
            and declaration["image_sha256"] == _digest(_file(root, "temporary-card.png").read_bytes()) == placeholder_sha256,
            f"{key} placeholder source or artwork differs",
        )
        count = counts[key] = build["enabled_rows"]
        _require(
            count == build["preserved_rows"]
            and build["appended_rows"] == len(disabled)
            and record["row_count"] == count + len(disabled)
            and record["business_id_count"] == len(cards)
            and record["temporary_placeholder_business_id_count"] == len(disabled),
            f"{key} row counts differ",
        )
        checks = []
        gallery_path = _file(root, info["path"])
        _require(gallery_path.stat().st_size == info["bytes"], f"{key} archive size differs")
        stored = _arrays(gallery_path)
        field = "business_ids" if badge else "card_ids"
        ids = _check_mask(stored, field, count, enabled, disabled)
        if badge:
            for file in [
                "hard_negative_evaluation.json",
                "inherited/manifest.json",
                "inherited/hard_negative_evaluation.json",
                "inherited/" + info["path"],
            ]:
                _approved_assets(candidate, assets, (rel / file).as_posix())
        else:
            _approved_assets(candidate, assets, (rel / info["class_table_path"]).as_posix())
            _require(_file(root, info["class_table_path"]).stat().st_size == info["class_table_bytes"], f"{key} class table size differs")
        if compact and not badge:
            _require(info["upgrade_marker_table_sha256"] == marker_sha, f"{key} shared marker table hash differs")
            values = _expanded(stored, table)
            _require(info["reconstructed_sha256"] == record["gallery_sha256"], f"{key} raw source digest differs")
            checks.append((f"{key} expanded", values, record["gallery_sha256"]))
        else:
            values = stored
            _require(info["sha256"] == record["gallery_sha256"], f"{key} raw gallery differs from approved original")
        if not badge:
            expanded[key] = values
        if previous:
            previous.compare((rel / info["path"]).as_posix(), build, tag, field, stored, values, prior_table, checks)
        else:
            _require(
                not {"retained_disabled_reference_proof", "retained_classification_sha256"} & build.keys(), f"{key} unexpected retained proof"
            )
        _check_disabled_rows(manifest, values, count, cards, disabled, previous)
        for bid in activated:
            sel = ids == bid
            _require(
                set(values["visual_group_ids"][sel]) == {cards[bid]["internal_id"]}
                and (badge or np.all(values["upgrade_counts"][sel] == int(cards[bid]["upgraded"]))),
                f"{key} activated identity or upgrade differs: {bid}",
            )
        parent = _check_parent(root, manifest, record, values, count, badge, checks)
        if refreshing:
            prior = json.loads(previous.read(paths[key]))
            _require(build["current_catalog_source"] == prior["build"]["current_catalog_source"]
                     and manifest["runtime"] == prior["runtime"]
                     and declaration == prior["source"]["temporary_placeholders"], f"{key} badge refresh changed catalog, mask or runtime")
            if badge:
                source = manifest["source"]
                inner = _json(_file(root, "inherited/manifest.json"))["source"]
                if adding:
                    _require(inner["base_reference_file_count"] == prior["build"]["enabled_rows"] + 2
                             - sum(row["added_reference_count"] for row in inner["live_reference_updates"]),
                             "additional badge references have an inconsistent fixed parent count")
                _require(source["live_reference_updates"] == prior["source"]["live_reference_updates"]
                         and source["extension_dataset_manifest_sha256"] != prior["source"]["extension_dataset_manifest_sha256"]
                         and all(source.get(k) and source[k] == parent["source"].get(k) == inner.get(k) for k in
                                 ("extension_dataset_manifest_sha256", "extension_dataset_id", "live_reference_updates",
                                  "repository", "revision", "license", "reference_set_sha256")),
                         "badge refresh provenance or live evaluation lineage differs")
            else:
                _require(build["base_manifest_sha256"] == prior["build"]["base_manifest_sha256"],
                         f"{key} badge refresh changed embedding parent")
        if checks:
            _verify_archives(checks)
        parents[key] = (root, parent)
    for name in ("manifest.json", "gallery.npz"):
        _approved_assets(candidate, assets, (Path(paths["card_vision"]).parent / "hif" / name).as_posix())
    badge_source = manifests[BADGE]["source"]
    arena = manifests["arena_card_vision"]
    _require(
        badge_source["arena_gallery_sha256"] == arena["gallery"]["sha256"]
        and badge_source["arena_component_manifest_sha256"] == _digest(_file(candidate, paths["arena_card_vision"]).read_bytes()),
        "badge is not bound to the stored arena gallery and manifest",
    )
    _require(
        parents["arena_card_vision"][1]["build"]["tool_contract"] == "task095-arena-full-ui-union-v1",
        "missing full UI arena union evidence",
    )
    ancestor = _file(assets, (history / "manifest.json").as_posix())
    raw_arena = _json(ancestor)
    raw_table = raw_arena["gallery"]
    classes = _file(ancestor.parent, raw_table["class_table_path"])
    _require(
        _digest(classes.read_bytes()) == raw_table["class_table_sha256"]
        and _json(classes)
        == expanded["arena_card_vision"]["class_names"][: parents["arena_card_vision"][1]["build"]["preserved_rows"]].tolist(),
        "source-only arena class table differs",
    )
    _verify_runtime(directories, enabled, counts)
    return VerifiedGalleries(ancestor.parent, parents, expanded)
