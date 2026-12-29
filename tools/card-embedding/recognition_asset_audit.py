"""Read-only reconciliation of verified local source, display and recognition inputs.

No URLs, training, live captures or runtime registration. Findings are advisory.
The compact component inventory and source admission remain separate gates.
"""

from __future__ import annotations

import io
import re
import csv
import gzip
import json
import hashlib
import unicodedata
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image

from tools.joint_identity_source import CONTRACT
from tools.published_ui_reference import (
    PublishedUiReferenceError,
    validate_published_ui_references,
    validate_published_ui_reference_png,
)

if __package__:
    from .build_formation_card_art import art_names
    from .build_skill_card_classification import ORIGINS, classify
else:
    from build_formation_card_art import art_names
    from build_skill_card_classification import ORIGINS, classify

MODEL = Path("resource/base/model")
GALLERIES = {
    "base": "classify/card_embedding/card_embedding_gallery.npz",
    "arena": "embedding/arena_card/arena_card_embedding_gallery.npz",
    "badge": "embedding/arena_badge_reference/badge_reference_gallery.npz",
    "hand": "classify/card_embedding/hif/gallery.npz",
    "p_item": "embedding/p_item_reference/p_item_rendered_reference_gallery.npz",
}
CLASSIFICATIONS = ("skill_card_classification", "p_item_classification", "p_item_detail_text")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        if not value or value in result or isinstance(value, bool):
            raise ValueError(f"Empty or duplicate {key}: {value}")
        result[value] = row
    return result


def card_master(rows):
    result = {}
    for row in rows:
        key = row["id"], row["upgradeCount"]
        if type(key[1]) is not int or key[1] < 0 or key in result or type(row["isCharacterAsset"]) is not bool:
            raise ValueError(f"Invalid or duplicate native skill: {key}")
        result[key] = row
    return result


def normalized(name):
    return "".join(unicodedata.normalize("NFKC", name).split())


def classification_diff(kind, rows, catalog, findings):
    for bid, row in rows.items():
        item = catalog.get(bid)
        if not item:
            findings["missing_mapping"].append([kind, bid, "absent_from_catalog"])
            continue
        source = row["source"]
        frozen = {
            "plan": row["plan"],
            "sourceType": source["catalog_source_type"],
            "rarity": source["catalog_rarity"],
        }
        if kind == "p_item":
            frozen["mode"] = source["catalog_mode"]
            official = source.get("official") or {}
            if source["catalog_plan"] != item["plan"] and row["plan"] == item["plan"]:
                findings["review"].append([kind, bid, "historical_plan", source["catalog_plan"], item["plan"]])
            # Preserve the original catalog snapshot. A corrected, non-inheritable item's historical
            # rarity cannot change a text binding; the native projection is checked separately.
            if (item["mode"] == "produce" and item["rarity"] != frozen["rarity"]
                    and official.get("rarity") == "ProduceItemRarity_" + item["rarity"].title()):
                findings["review"].append([kind, bid, "historical_rarity", frozen["rarity"], item["rarity"]])
                del frozen["rarity"]
        else:
            frozen["type"] = source["card_type"]
        bad = [key for key, value in frozen.items() if item[key] != value]
        if (item["pIdolId"] or None) != source["catalog_p_idol_id"]:
            bad.append("pIdolId")
        if type(row["upgraded"]) is not bool or item["upgraded"] is not row["upgraded"]:
            bad.append("upgraded")
        if row["name"] != item["name"]:
            status = "spelling" if normalized(row["name"]) == normalized(item["name"]) else "title"
            findings["review"].append([kind, bid, status, row["name"], item["name"]])
        if bad:
            findings["conflicts"].append([kind, bid, "catalog_fields", bad])


def compare_native(previous, current, fields):
    """Compare by the native key, including grade. A new grade is not a new business ID."""
    return {
        "added": sorted(current.keys() - previous.keys()),
        "removed": sorted(previous.keys() - current.keys()),
        "changed": [
            [key, changed] for key in sorted(previous.keys() & current.keys())
            if (changed := [k for k in fields if previous[key][k] != current[key][k]])
        ],
    }


def source_inventory(classification, lineage, datasets):
    """Replay only the manifests pinned in the classification, even in a longer rebuild history."""
    pins = {r["manifest_sha256"].lower() for r in classification["sources"]["datasets"]}
    roots = {}
    if lineage:
        inventory = read(lineage)
        for raw, expected in zip(inventory["paths"], inventory["sha256s"], strict=True):
            if expected.lower() in pins:
                path = Path(raw)
                if path.name != "dataset_manifest.json" or digest(path) != expected.lower():
                    raise ValueError(f"Changed source dataset: {path}")
                roots[expected.lower()] = path.parent
    for root in datasets:
        sha = digest(root / "dataset_manifest.json")
        if sha not in pins:
            raise ValueError(f"Unpinned source dataset: {root}")
        roots[sha] = root
    return art_names(classification, roots.values())


def compare_skills(cards, catalog, native, bindings, findings):
    classification_diff("skill", cards, catalog, findings)
    disabled = set()
    seasonal = {key for key, row in catalog.items() if row["sourceType"] == "tops"}
    groups = {}
    enabled = {}
    for bid in sorted(catalog.keys() - cards.keys()):
        findings["missing_mapping"].append(["skill", bid, "not_classified"])
    for bid, row in cards.items():
        temp = row["source"].get("temporary_placeholder")
        if temp is not None:
            disabled.add(bid)
            groups[bid] = temp["provisional_family_id"]
            if temp["reference_enabled"] is not False or row["internal_id"] or row["asset_id"]:
                findings["conflicts"].append(["skill", bid, "unsafe_placeholder"])
            continue
        if bid in seasonal:
            findings["conflicts"].append(["skill", bid, "event_enabled"])
        key = row["internal_id"], int(row["upgraded"])
        if key in enabled:
            findings["conflicts"].append(["skill", bid, "duplicate_native_grade", enabled[key]])
        enabled[key] = bid
        # Same visual family as the frozen embedding builder; identities stay distinct.
        groups[bid] = "april-fools-asari" if 789 <= bid <= 794 else row["internal_id"]
        current = native.get(key)
        if not current or key not in bindings:
            findings["missing_mapping"].append(["skill", bid, "native_grade", key])
            continue
        if (current["assetId"], current["isCharacterAsset"]) != bindings[key][:2]:
            findings["conflicts"].append(["skill", bid, "native_art", current["assetId"]])
        if bid in catalog and normalized(current["name"]) != normalized(catalog[bid]["name"]):
            findings["conflicts"].append(["skill", bid, "native_title", current["name"], catalog[bid]["name"]])
        if bid not in catalog:
            continue
        try:
            labels, _ = classify(catalog[bid], current)
        except (KeyError, ValueError):
            findings["conflicts"].append(["skill", bid, "native_classification"])
            continue
        if any(row[k] != v for k, v in labels.items()):
            findings["conflicts"].append(["skill", bid, "native_facets", labels])
            continue
        source = row["source"]
        if (source["official_plan"], source["official_rarity"]) != (current["planType"], current["rarity"]):
            joint = source.get("joint_identity", {})
            if (source["official_plan"] is None and source["official_rarity"] is None
                    and joint.get("contract") == CONTRACT and joint.get("business_id") == bid
                    and source.get("kind_basis") == "catalog_source_with_joint_identity"
                    and not any(r[:2] == ["skill", bid] for r in findings["conflicts"])):
                # Resolve the two labels from the current native row without rewriting frozen evidence.
                findings["reuse"].setdefault("native_facets", {})[bid] = {
                    "native": key, "official_plan": current["planType"], "official_rarity": current["rarity"],
                }
            else:
                findings["conflicts"].append(["skill", bid, "native_plan_or_rarity"])
        changed = {k: [source.get(k), current.get(k)] for k in ORIGINS if source.get(k) != current.get(k)}
        if changed:
            findings["review"].append(["skill", bid, "origin_fields", changed])
    outside = []
    for key, row in native.items():
        if key[1] > 1:
            if (row["id"], 1) in bindings and row["assetId"] != bindings[row["id"], 1][0]:
                findings["review"].append(["skill", key, "higher_grade_art", row["assetId"]])
        elif key not in enabled:
            if row["libraryHidden"] and row["isRefine"]:
                outside.append(key)
            else:
                findings["missing_mapping"].append(["skill", key, "unassigned_native", row["assetId"]])
    findings["pending"]["skill"] = sorted(disabled - seasonal)
    findings["outside"]["skill_tops"] = sorted(seasonal)
    findings["outside"]["display_only_grades"] = sorted(outside)
    findings["counts"].update(skill_enabled=len(enabled), skill_disabled=len(disabled),
                              bound_hidden_grades=sum(bool(native.get(k, {}).get("libraryHidden")) for k in enabled))
    return groups, disabled, enabled


def plus_rows(catalog, new_csv, cards, native, findings):
    published = index(read(catalog / "skill_cards_plus_plus.json"), "id")
    current = published
    if new_csv:
        with new_csv.open(encoding="utf-8-sig", newline="") as stream:
            current = index([{**row, "id": int(row["id"]), "upgraded": row["upgraded"] == "TRUE"}
                             for row in csv.DictReader(stream)], "id")
    for bid, row in current.items():
        base = cards.get(bid)
        if not base or not base["upgraded"] or row["upgraded"] is not True:
            findings["missing_mapping"].append(["skill", bid, "second_upgrade_parent"])
            continue
        grade = native.get((base["internal_id"], 2))
        if not grade or grade["assetId"] != base["asset_id"] or normalized(grade["name"]) != normalized(row["name"]):
            findings["conflicts"].append(["skill", bid, "second_upgrade_binding"])
    findings["outside"]["second_upgrade"] = {
        "registered": len(published), "observed": len(current),
        "added": sorted(current.keys() - published.keys()), "removed": sorted(published.keys() - current.keys()),
    }


def check_items(classification, text, catalog, native, findings):
    items = index(classification["items"], "business_id")
    refs = index(text["rows"], "id")
    declaration = classification.get("temporary_missing_references", {})
    pending = set(declaration.get("business_ids", []))
    if pending and declaration.get("reference_enabled") is not False:
        findings["conflicts"].append(["p_item", "unsafe_placeholder_declaration"])
    classification_diff("p_item", items, catalog, findings)
    eligible = {i for i, r in catalog.items() if r["mode"] == "stage" and r["sourceType"] in ("pIdol", "support")}
    required = eligible - pending
    event = {i for i, r in catalog.items() if r["sourceType"] == "tops"}
    excluded = set()
    paired = defaultdict(list)
    for bid in sorted(catalog.keys() - items.keys()):
        if bid in eligible or (bid in event and catalog[bid]["mode"] == "stage"):
            findings["missing_mapping"].append(["p_item", bid, "not_classified"])
        else:
            excluded.add(bid)
    for bid, row in items.items():
        source = row["source"]
        official = source["official"]
        mate_id = row.get("paired_business_id")
        temp = source.get("temporary_missing_reference")
        if (temp is not None) != (bid in pending) or (bid in pending and (
            temp["reference_enabled"] is not False or row["reference_available"] or official or not mate_id
        )):
            findings["conflicts"].append(["p_item", bid, "unsafe_placeholder"])
        if bid in eligible:
            expected_kind = "p_idol" if catalog[bid]["sourceType"] == "pIdol" else "support_inheritable"
            if row["kind"] != expected_kind:
                findings["conflicts"].append(["p_item", bid, "kind", expected_kind])
        if bid in event and (row["kind"] != "other" or row["reference_available"] or mate_id):
            findings["conflicts"].append(["p_item", bid, "event_enabled"])
        if mate_id is not None:
            mate = items.get(mate_id)
            if (not mate or mate.get("paired_business_id") != bid or row["plan"] != mate["plan"]
                    or row["upgraded"] is mate["upgraded"] or row["reference_available"] != mate["reference_available"]
                    or source["catalog_p_idol_id"] != mate["source"]["catalog_p_idol_id"]
                    or (official or {}).get("assetId") != (mate["source"]["official"] or {}).get("assetId")):
                findings["conflicts"].append(["p_item", bid, "pair", mate_id])
        if bid in required and not row["reference_available"]:
            findings["missing_image"].append(["p_item", bid, "disabled_inherited_reference"])
        if not official:
            if row["reference_available"] or bid in required:
                findings["missing_mapping"].append(["p_item", bid, "unbound_reference"])
            continue
        if bid in required and row["kind"] == "p_idol":
            paired[row["plan"], source["catalog_p_idol_id"], official["assetId"]].append(bid)
        current = native.get(official["id"])
        if not current:
            findings["missing_mapping"].append(["p_item", bid, "native_item", official["id"]])
        elif (current["isUpgraded"] is not row["upgraded"] or official["isUpgraded"] is not row["upgraded"] or
              any(current[k] != official[k] for k in ("name", "assetId", "planType", "rarity", "libraryHidden",
                                                     "isExamEffect", "originIdolCardId", "originSupportCardId"))):
            findings["conflicts"].append(["p_item", bid, "native_item", official["id"]])
    # Check both directions even if both reciprocal links have disappeared.
    for bids in paired.values():
        if len(bids) > 1 and (len(bids) != 2 or any(items[i].get("paired_business_id") not in bids for i in bids)):
            findings["conflicts"].append(["p_item", sorted(bids), "missing_pair_links"])
    findings["counts"]["p_item_pairs"] = sum(len(group) == 2 for group in paired.values())
    if len(pending) != len(declaration.get("business_ids", [])) or not pending <= eligible:
        findings["conflicts"].append(["p_item", "invalid_placeholder_set"])
    for bid in sorted(pending - items.keys()):
        findings["conflicts"].append(["p_item", bid, "unknown_placeholder"])
    for bid in sorted(refs.keys() - required):
        findings["conflicts"].append(["text", bid, "outside_bound_scope"])
    fields = ("id", "name", "mode", "sourceType", "pIdolId", "upgraded", "plan", "rarity")
    for bid in sorted(required):
        ref = refs.get(bid)
        body = ref and ref["paragraphs"]
        if not isinstance(body, list) or not body or not all(isinstance(p, str) and p.strip() for p in body):
            findings["missing_mapping"].append(["text", bid, "body"])
            continue
        frozen = ref["active"]
        row = catalog[bid]
        official = items.get(bid, {}).get("source", {}).get("official") or {}
        if (not official or ref["source_id"] != official["id"] or ref["name"] != items[bid]["name"]
                or any(frozen.get(k) != row[k] for k in fields)
                or "".join(frozen["effects"].split()) != "".join(row["effects"].split())):
            findings["conflicts"].append(["text", bid, "binding", ref["source_id"]])
    findings["pending"]["p_item"] = sorted(pending)
    findings["outside"]["p_item_tops"] = sorted(event)
    findings["counts"]["bound_hidden_items"] = sum(
        bool(row["reference_available"] and (row["source"]["official"] or {}).get("libraryHidden")) for row in items.values()
    )
    findings["outside"]["p_item_unclassified_non_inheritable"] = sorted(excluded)
    findings["counts"].update(p_item_classified=len(items), text_required=len(eligible), text_rows=len(refs))
    return items


def check_owners(cards, items, native, native_items, findings):
    """Join direct ownership only. Derived cards need not carry their parent's native owner."""
    owners, reverse = defaultdict(list), defaultdict(set)
    for kind, rows in (("skill", cards), ("p_item", items)):
        for bid, row in rows.items():
            owner = row["source"]["catalog_p_idol_id"]
            if not owner:
                continue
            if kind == "skill":
                source = native.get((row["internal_id"], int(row["upgraded"])))
            else:
                source = native_items.get((row["source"]["official"] or {}).get("id"))
            if source and (origin := source.get("originIdolCardId")):
                owners[owner].append((kind, bid, origin))
                reverse[origin].add(owner)
    joined = 0
    for owner, links in owners.items():
        origins = {v[2] for v in links}
        if len(origins) > 1 or any(len(reverse[v]) > 1 for v in origins):
            findings["conflicts"].append(["owner", owner, "native_owner", links])
        elif len({v[0] for v in links}) == 2:
            joined += 1
        else:
            findings["review"].append(["owner", owner, "single_source", links])
    findings["counts"]["joined_owners"] = joined


def verify_pictures(data, items, manifest, findings):
    ids = data["p_item_ids"].tolist()
    expected = {i for i, row in items.items() if row["reference_available"] is True}
    for bid in sorted(expected - set(ids)):
        findings["missing_image"].append(["p_item", bid, "rendered"])
    for bid in sorted(set(ids) - expected):
        findings["conflicts"].append(["p_item", bid, "unexpected_reference"])
    offsets, content = data["png_offsets"], data["png_bytes"]
    if (len(ids) != len(set(ids)) or offsets.shape != (len(ids) + 1,) or offsets[0] != 0 or offsets[-1] != len(content)
            or np.any(offsets[1:] <= offsets[:-1]) or content.dtype != np.uint8):
        raise ValueError("Invalid P-item reference index")
    provenance = manifest["source"].get("extension_provenance", {})
    evidence = provenance.get("published_ui_crops", {}).get("references", {})
    if "published_ui_crops" in provenance:
        delta = provenance["base_gallery"]
        try:
            validate_published_ui_references(evidence, expected_ids=delta["added_business_ids"] + delta["replaced_business_ids"],
                                             catalog_rows=items, component="p_item")
        except PublishedUiReferenceError as exc:
            findings["conflicts"].append(["p_item", "published_bindings", str(exc)])
    if set(manifest["source"]["business_ids"]) != set(ids):
        findings["conflicts"].append(["p_item", "manifest_ids"])
    images = defaultdict(list)
    for i, bid in enumerate(ids):
        raw = content[offsets[i]:offsets[i + 1]].tobytes()
        try:
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                image.verify()
        except (OSError, SyntaxError, ValueError):
            findings["conflicts"].append(["p_item", bid, "invalid_png"])
        source = evidence.get(str(bid))
        if source:
            try:
                validate_published_ui_reference_png(source, raw)
            except PublishedUiReferenceError:
                findings["conflicts"].append(["p_item", bid, "published_view"])
        images[raw].append(bid)
    for group in images.values():
        if len(group) == 1:
            continue
        declared = manifest["source"].get("plan_to_business_id", {})
        if (any(bid not in items or not items[bid]["source"]["official"] or declared.get(items[bid]["plan"]) != bid for bid in group)
                or len({(items[bid]["source"]["official"]["id"], items[bid]["upgraded"]) for bid in group}) != 1):
            findings["conflicts"].append(["p_item", group, "unproven_shared_image"])
        else:
            findings["reuse"]["p_item_by_plan"].append(group)
    findings["counts"].update(p_item_images=len(ids), p_item_distinct_images=len(images), p_item_published_ids=sorted(map(int, evidence)))


def gallery(assets, kind, findings):
    path = assets / MODEL / GALLERIES[kind]
    manifest = read(path.parent / "manifest.json")
    spec = manifest.get("gallery", manifest.get("reference_gallery", {}))
    expected = manifest["gallery_sha256"] if kind == "hand" else spec["sha256"]
    if digest(path) != expected.lower():
        findings["conflicts"].append([kind, "gallery_digest", manifest.get("schema_version")])
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    if kind in ("base", "arena"):
        if manifest["schema_version"] == 3:
            marker_file = assets / MODEL / "shared_upgrade_markers_v1.npz"
            if digest(marker_file) != spec["upgrade_marker_table_sha256"].lower():
                findings["conflicts"].append([kind, "marker_table_digest"])
            with np.load(marker_file, allow_pickle=False) as f:
                table = f["upgrade_marker_table"]
                if (f.files != ["upgrade_marker_table"] or table.dtype != np.float32 or table.shape[1:] != (24, 24, 3)
                        or not 0 < len(table) <= 65536 or not np.isfinite(table).all()):
                    raise ValueError("Invalid shared marker table")
            indices = data.pop("upgrade_marker_indices")
            if ("upgrade_markers" in data or indices.dtype != np.uint16 or indices.shape != data["card_ids"].shape
                    or int(indices.max(initial=0)) >= len(table)):
                raise ValueError(f"Invalid compact marker indices: {kind}")
            data["upgrade_markers"] = table[indices]
        elif manifest["schema_version"] != 2 or "upgrade_markers" not in data or "upgrade_marker_indices" in data:
            raise ValueError(f"Invalid inline markers: {kind}")
        for info, key in ((spec, "class_table_"), (manifest["model"], "")):
            name = info[key + "path"]
            file = path.parent / name
            if Path(name).name != name or digest(file) != info[key + "sha256"].lower():
                findings["conflicts"].append([kind, key + "file_digest"])
            elif key and read(file) != data["class_names"].tolist():
                findings["conflicts"].append([kind, "class_table_order"])
    elif kind == "hand":
        expected = {f"embeddings_{x}_{y}" for x, y in manifest["mask_keys"]}
        if expected != {key for key in data if key.startswith("embeddings_")}:
            findings["conflicts"].append([kind, "mask_vectors"])
    return data, manifest


def check_parity(kind, left, right, findings):
    """Compare expanded members, not compressed archives or filenames."""
    names = next((k for k in ("class_names", "reference_names", "p_item_ids") if k in left and k in right), None)
    if names and not np.array_equal(left[names], right[names]):
        original = set(left[names].tolist())
        compact = set(right[names].tolist())
        findings["conflicts"].append([kind, "compact_names", {"missing": sorted(original - compact), "extra": sorted(compact - original)}])
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            findings["conflicts"].append([kind, "compact_layout", key])
        elif not np.array_equal(a, b):
            if key == "png_bytes":
                findings["conflicts"].append([kind, "compact_png_payload"])
            else:
                changed = np.flatnonzero((a != b).reshape(len(a), -1).any(axis=1))
                rows = left[names][changed].tolist() if names and len(a) == len(left[names]) else changed.tolist()
                findings["conflicts"].append([kind, "compact_rows", key, rows])


def expected_classes(enabled, bindings):
    normal, hand = {}, {}
    for key, bid in enabled.items():
        if key not in bindings:
            continue
        asset, character, variants = bindings[key]
        for name in sorted(variants):
            suffix = "_" + name.removeprefix(asset + "-") if character else ""
            normal[str(bid) + suffix] = bid
            hand[f"{bid}_{name}"] = bid
    return normal, hand


def check_card_rows(data, kind, cards, groups, disabled, expected, findings):
    badge = kind == "badge"
    ids = data["business_ids" if badge else "card_ids"].astype(int).tolist()
    names = data["reference_names" if badge else "class_names"].tolist()
    visual = data["visual_group_ids"].tolist()
    if len(set(names)) != len(names) or any(len(a) != len(ids) for a in data.values()):
        raise ValueError(f"Duplicate names or mismatched column lengths: {kind}")
    if kind == "hand":
        mask = np.ones(len(ids), dtype=bool)
    else:
        mask = data["reference_enabled"]
        if mask.dtype != np.bool_ or mask.shape != (len(ids),):
            raise ValueError(f"Invalid reference mask: {kind}")
    classes = set()
    for pos, (bid, name, group, active) in enumerate(zip(ids, names, visual, mask, strict=True)):
        if bid not in cards or group != groups[bid] or bool(active) != (bid not in disabled):
            findings["conflicts"].append([kind, bid, "identity_or_mask", name])
            continue
        if not badge and int(data["upgrade_counts"][pos]) != int(cards[bid]["upgraded"]):
            findings["conflicts"].append([kind, bid, "grade", name])
        if not active:
            if name != (f"T{bid:04d}" if badge else f"{bid}_temp"):
                findings["conflicts"].append([kind, bid, "placeholder_name", name])
        elif badge:
            if not re.fullmatch(fr"{bid}(?:_[a-z0-9]+|\.v2)?\.png|L[0-9]{{4}}", name):
                findings["conflicts"].append([kind, bid, "reference_name", name])
        else:
            key = name.removesuffix("_full_ui") if kind == "arena" else name
            if expected.get(key) != bid:
                findings["conflicts"].append([kind, bid, "class_variant", name])
            classes.add(name)
    if not badge:
        for name in sorted(expected.keys() - classes):
            findings["missing_mapping"].append([kind, expected[name], "vector", name])
        vectors = [v for k, v in data.items() if k == "embeddings" or k.startswith("embeddings_")]
        for vec in vectors:
            if vec.ndim != 2 or not np.isfinite(vec).all() or not np.any(vec[mask], axis=1).all():
                findings["conflicts"].append([kind, "invalid_vector"])
        if not vectors:
            raise ValueError(f"No embeddings: {kind}")
    expected_ids = set(cards) - disabled if kind == "hand" else set(cards)
    for bid in sorted(expected_ids - set(ids)):
        findings["missing_mapping"].append([kind, bid, "no_rows"])
    findings["counts"][kind] = {"active_rows": int(mask.sum()), "disabled_rows": int((~mask).sum())}
    if kind == "hand":
        findings["counts"][kind]["channels"] = len(vectors)
    elif kind == "arena":
        findings["counts"][kind]["full_ui"] = sum(name.endswith("_full_ui") for name in classes)


def check_badges(data, datasets, cards, bindings, groups, findings, source_by_name):
    """Recompute fixed-icon features with the existing generator, without an encoder."""
    from build_card_badge_gallery import _extension_references

    names = data["reference_names"].tolist()
    views = defaultdict(list)
    for root in datasets:
        path = root / "dataset_manifest.json"
        manifest, refs = _extension_references(path, group_by_id=groups)
        original = manifest["sources"].get("original_dataset_sha256")
        source = (original or digest(path)).lower()
        rows = index(read(root / manifest["mapping"]["crosswalk_path"]), "business_id")
        icons = index(manifest["icons"]["images"], "class_name")
        for ref in refs:
            bid = ref.business_id
            row = rows[bid]
            key = row["internal_id"], row["upgrade_count"]
            variant = icons[ref.class_name]["asset_variant"]
            if (bid not in cards or key not in bindings or bindings[key][:2] != (row["asset_id"], row["is_character_asset"])
                    or key != (cards[bid]["internal_id"], int(cards[bid]["upgraded"]))
                    or variant not in bindings[key][2] or source_by_name.get(variant) != source):
                findings["conflicts"].append(["badge", bid, "source_binding", ref.reference_name])
                continue
            positions = np.flatnonzero((data["business_ids"] == bid) & data["reference_enabled"]
                                       & (data["top_coarse"] == ref.top_coarse).all(axis=(1, 2, 3)))
            matches = [names[i] for i in positions if np.array_equal(data["green_masks"][i], ref.green_mask)]
            expected = ref.reference_name
            if original and not row["is_character_asset"] and expected == f"{bid}.png" and f"{bid}.v2.png" in names:
                expected = f"{bid}.v2.png"
            if matches != [expected]:
                findings["missing_mapping"].append(["badge", bid, "fixed_view", expected, matches])
            views[ref.reference_name].append({
                "dataset": manifest["dataset_id"], "asset": variant, "matched": matches, "sha256": ref.file_sha256,
            })
    findings["fixed_views"] = dict(views)
    for name, rows in views.items():
        if len({r["sha256"] for r in rows}) > 1:
            findings["changes"]["same_name_sources"].append(name)
    extra = defaultdict(list)
    for name, bid in zip(names, data["business_ids"].tolist(), strict=True):
        if name.endswith(".v2.png"):
            extra[groups.get(bid)].append(bid)
    for group, bids in extra.items():
        if (group is None or len(bids) != 2 or {cards[i]["upgraded"] for i in bids} != {False, True}
                or any(f"{i}.png" not in names for i in bids)):
            findings["conflicts"].append(["badge", group, "incomplete_extra_pair", bids])


def previous_rows(kind, before, after, findings):
    """Join by stable logical name, so a valid insertion need not have the same index."""
    if kind == "p_item":
        def images(data):
            offsets = data["png_offsets"]
            return {bid: data["png_bytes"][offsets[i]:offsets[i + 1]].tobytes()
                    for i, bid in enumerate(data["p_item_ids"].tolist())}

        old, new = images(before), images(after)
        changed = sorted(i for i in old.keys() & new.keys() if old[i] != new[i])
    else:
        key = "reference_names" if kind == "badge" else "class_names"
        old = {name: i for i, name in enumerate(before[key].tolist())}
        new = {name: i for i, name in enumerate(after[key].tolist())}
        shared = sorted(old.keys() & new.keys())
        left, right = [old[k] for k in shared], [new[k] for k in shared]
        changed = {}
        if [k for k in old if k in new] != [k for k in new if k in old]:
            findings["review"].append([kind, "prior_row_order"])
        if before.keys() != after.keys():
            findings["review"].append([kind, "feature_fields", sorted(before.keys() ^ after.keys())])
        for field in sorted((before.keys() & after.keys()) - {key}):
            a, b = before[field][left], after[field][right]
            if a.shape != b.shape or a.dtype != b.dtype:
                findings["review"].append([kind, "feature_format", field])
            elif not np.array_equal(a, b):
                delta = np.flatnonzero((a != b).reshape(len(a), -1).any(axis=1))
                changed[field] = [shared[i] for i in delta]
    findings["changes"][kind] = {
        "added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys()), "changed": changed,
    }


def check_aliases(aliases, art, findings):
    """Only the primary source bytes justify reuse. A matching display filename is insufficient."""
    count = 0
    for name, target in sorted(aliases.items()):
        if name not in art or target not in art:
            findings["review"].append(["display", name, "unverified_alias_source", target])
        elif art[name][2]["sha256"].lower() != art[target][2]["sha256"].lower():
            findings["conflicts"].append(["display", name, "alias_art", target])
        else:
            count += 1
    findings["counts"]["verified_raw_aliases"] = count


def source_changes(art, enabled, bindings, sprites, previous, pc, present, items, findings, native):
    uses = defaultdict(list)
    role_parents = defaultdict(list)
    invalid = set()
    blocked = {item[1] for item in findings["conflicts"] + findings["missing_mapping"] if item[0] == "skill"}
    for conflict in findings["conflicts"]:
        if conflict[0] == "owner":
            blocked.update(bid for kind, bid, _ in conflict[3] if kind == "skill")
    for key, bid in enabled.items():
        if key in bindings:
            asset, character, variants = bindings[key]
            current = native.get(key)
            if bid in blocked or not current or (current["assetId"], current["isCharacterAsset"]) != (asset, character):
                invalid.update(variants)
            if character:
                role_parents[asset].append(bid)
            for name in variants:
                uses[name].append(bid)
    item_uses = defaultdict(list)
    for bid, item in items.items():
        if row := item["source"]["official"]:
            item_uses[row["assetId"]].append(bid)
    changed = {name for name in previous.keys() & sprites.keys() if previous[name] != sprites[name]}
    findings["changes"]["removed_sprites"] = sorted(previous.keys() - sprites.keys())
    new_names = sprites.keys() - previous.keys() if previous else set()
    findings["changes"]["new_roles"] = {}
    findings["pending"]["unassigned_assets"] = []
    native_assets = {v["assetId"] for v in native.values()}
    for name in sorted(pc.keys() | changed | new_names):
        bids = item_uses.get(name, []) if name.startswith("img_general_pitem_") else uses.get(name, [])
        state = pc.get(name, "SPRITE_ADDED" if name in new_names else "SPRITE_CHANGED")
        findings["changes"]["source"].append([name, state, sorted(bids)])
        if not bids and state not in ("REMOVE", "DELETE"):
            parent = name.rpartition("-")[0]
            if parent in role_parents:
                # A parent is a lead only. Suffixes are not interchangeable.
                findings["changes"]["new_roles"][name] = sorted(role_parents[parent])
            elif name not in native_assets:
                findings["pending"]["unassigned_assets"].append(name)
    valid = {}
    for name, (dataset, path, metadata) in art.items():
        if not path.is_file():
            findings["missing_image"].append(["skill", name, "raw", sorted(uses[name])])
        elif digest(path) != metadata["sha256"].lower():
            findings["conflicts"].append(["skill", name, "raw_content", sorted(uses[name])])
        else:
            valid[name] = dataset
    findings["counts"]["verified_raw_names"] = len(valid)
    if not sprites:
        return set(valid)
    findings["outside"]["raw_only"] = sorted(art.keys() - sprites.keys())
    findings["outside"]["sprite_only"] = sorted(sprites.keys() - art.keys())
    for name in sorted(sprites.keys() - present):
        if name in valid and name in uses and name not in invalid and name not in changed and name not in pc:
            findings["reuse"]["display"][name] = {"dataset": valid[name], "business_ids": sorted(uses[name])}
        else:
            findings["missing_image"].append(["display", name, "review_source"])
    return set(valid)


def catalog_delta(catalog, path):
    """Compare the observed CSV to the deployed conversion without replacing it."""
    with gzip.open(path, mode="rt", encoding="utf-8-sig", newline="") as stream:
        observed = index([{**row, "id": int(row["id"])} for row in csv.DictReader(stream)], "id")
    converted = {
        bid: {k: str(v).upper() if isinstance(v, bool) else str(v) for k, v in row.items() if k != "id"}
        for bid, row in catalog.items()
    }
    return {
        "added": sorted(observed.keys() - converted.keys()),
        "removed": sorted(converted.keys() - observed.keys()),
        "changed": [[bid, changed] for bid in sorted(observed.keys() & converted.keys())
                    if (changed := [k for k, v in converted[bid].items() if v != observed[bid].get(k)])],
    }


def media_changes(folder, fixed_views):
    """Daily receipts describe observations, never an authority to label an image."""
    result = defaultdict(list)
    scanned = defaultdict(dict)
    for line in (folder / "daily-media.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["kind"] not in ("skill", "p") or row["part"] != "icons":
            continue
        key = (row["kind"], row["number"], row["source"], row["path"])
        if key in scanned:
            raise ValueError(f"Duplicate daily media observation: {key}")
        scanned[key]["prior"] = (row["previous_result"], row.get("prior"), row.get("prior_pixels"))
        scanned[key]["head"] = (row["result"], row.get("sha256"), row.get("decoded_rgba_sha256"))
    variants = folder / "variants.json"
    if variants.exists():
        for row in read(variants):
            if row["part"] != "icons":
                continue
            name = f"{row['number']}_{row['idol']}"
            if Path(row["path"]).stem != name:
                raise ValueError(f"Variant number and icon path disagree: {row['path']}")
            key = ("skill", row["number"], row["role"], row["path"])
            if row["phase"] in scanned[key]:
                raise ValueError(f"Duplicate variant observation: {key}")
            scanned[key][row["phase"]] = ("MEDIA" if row["status"] == "OK" else row["status"], row.get("sha256"), row.get("rgba"))
            if row["phase"] == "head" and row["role"] == "primary" and name + ".png" not in fixed_views:
                result["unbound_role" if row["status"] == "OK" else "unavailable_role"].append(name)
    for key, versions in sorted(scanned.items()):
        if "head" not in versions:
            result["not_rechecked"].append(key)
            continue
        old, before, pixels = versions.get("prior", ("not_probed", None, None))
        new, after, current = versions["head"]
        name = Path(key[3]).name
        if key[0] == "skill" and key[2] == "primary" and new == "MEDIA" and name in fixed_views:
            matches = [v["matched"] for v in fixed_views[name] if v["sha256"].lower() == after.lower()]
            if len(matches) == 1 and len(matches[0]) == 1:
                result["fixed_matches"].append([name, matches[0][0]])
            else:
                result["unmatched_primary"].append(name)
        if old == "not_probed":
            result["no_baseline"].append(key)
        elif old != new:
            result["availability"].append([*key, old, new])
        elif new == "MEDIA" and (before != after or pixels != current):
            mode = "encoding_only" if pixels and pixels == current else "content_changed"
            result[mode].append(key)
    return {"variants_checked": variants.exists(), "paths": len(scanned), **result}


def audit(args, present, sprites, previous, pc):
    findings = {
        "counts": {}, "pending": {}, "outside": {}, "missing_image": [], "missing_mapping": [], "conflicts": [], "review": [],
        "reuse": {"display": {}, "p_item_by_plan": []}, "changes": {"source": [], "same_name_sources": []},
    }
    data = {name: read(args.assets / "data" / f"{name}.json") for name in CLASSIFICATIONS}
    findings["revisions"] = {name: obj["revision"] for name, obj in data.items()}
    source = args.official / "source-snapshot.json"
    if source.exists():
        snapshot = read(source)
        findings["revisions"]["native"] = {name: snapshot[name]["commit"] for name in ("ProduceCard", "ProduceItem")}
        if len(set(findings["revisions"]["native"].values())) != 1:
            findings["conflicts"].append(["native", "mixed_sources"])
    findings["checked"] = {"sprites": bool(sprites), "compact": bool(args.compact_assets), "prior": bool(args.previous_assets),
                           "prior_native": bool(args.previous_official), "fixed_datasets": len(args.badge_dataset)}
    if args.compact_assets:
        for name, obj in data.items():
            if obj != read(args.compact_assets / "data" / f"{name}.json"):
                findings["conflicts"].append([name, "compact_metadata"])
    if args.previous_assets:
        old = read(args.previous_assets / "data/p_item_detail_text.json")
        text = data["p_item_detail_text"]
        if old["revision"] == text["revision"] and old["rows"] != text["rows"]:
            findings["conflicts"].append(["text", "changed_without_revision"])
    skill = data["skill_card_classification"]
    cards = index(skill["cards"], "business_id")
    bindings, art, _ = source_inventory(skill, args.lineage, args.dataset)
    native = card_master(read(args.official / "card-master-short.json"))
    native_items = index(read(args.official / "item-identity-short.json"), "id")
    if args.previous_official:
        fields = ("name", "assetId", "libraryHidden", "isRefine", "planType", "rarity")
        findings["changes"]["native_skills"] = compare_native(
            card_master(read(args.previous_official / "card-master-short.json")), native, (*fields, "isCharacterAsset"))
        findings["changes"]["native_items"] = compare_native(
            index(read(args.previous_official / "item-identity-short.json"), "id"), native_items, (*fields, "isUpgraded", "isExamEffect"))
    skill_catalog = index(read(args.catalog / "skill_cards.json"), "id")
    item_catalog = index(read(args.catalog / "p_items.json"), "id")
    groups, disabled, enabled = compare_skills(cards, skill_catalog, native, bindings, findings)
    plus_rows(args.catalog, args.plus_csv, cards, native, findings)
    items = check_items(data["p_item_classification"], data["p_item_detail_text"], item_catalog, native_items, findings)
    check_owners(cards, items, native, native_items, findings)
    valid = source_changes(art, enabled, bindings, sprites, previous, pc, present, items, findings, native)
    aliases = args.gallery / "aliases.json"
    check_aliases(read(aliases) if aliases.is_file() else {}, {n: art[n] for n in valid}, findings)
    normal, hand = expected_classes(enabled, bindings)
    coverage = index(skill["gallery_coverage"], "component")
    records = {"base": coverage["skill-base"], "arena": coverage["skill-arena"], "badge": coverage["badge-reference"],
               "p_item": data["p_item_classification"]["gallery_coverage"]}
    base_manifest = read(args.assets / MODEL / "classify/card_embedding/manifest.json")
    for kind in GALLERIES:
        raw, manifest = gallery(args.assets, kind, findings)
        if kind in records:
            spec = manifest["reference_gallery" if kind == "p_item" else "gallery"]
            parent = (args.assets / MODEL / GALLERIES[kind]).parent
            if (records[kind]["gallery_sha256"] != spec["sha256"]
                    or records[kind]["manifest_sha256"].lower() != digest(parent / "manifest.json")):
                findings["conflicts"].append([kind, "classification_parent"])
        elif (manifest["source_gallery_sha256"] != base_manifest["gallery"]["sha256"]
                or manifest["source_classes_sha256"] != base_manifest["gallery"]["class_table_sha256"]
                or manifest["source_model_sha256"] != base_manifest["model"]["sha256"]):
            findings["conflicts"].append(["hand", "source_binding"])
        if kind == "p_item":
            verify_pictures(raw, items, manifest, findings)
        else:
            check_card_rows(raw, kind, cards, groups, disabled, hand if kind == "hand" else normal, findings)
            if kind == "badge":
                pins = {row["dataset_id"]: row["manifest_sha256"].lower() for row in skill["sources"]["datasets"]}
                check_badges(raw, args.badge_dataset, cards, bindings, groups, findings,
                             {name: pins[source[0]] for name, source in art.items()})
        if args.compact_assets:
            compact, other = gallery(args.compact_assets, kind, findings)
            if kind in ("base", "arena") and (
                other["model"] != manifest["model"] or manifest["schema_version"] != 2 or other["schema_version"] != 3
                or other["gallery"]["reconstructed_sha256"] != manifest["gallery"]["sha256"]
            ):
                findings["conflicts"].append([kind, "compact_parent"])
            if kind in ("hand", "p_item") and manifest != other:
                findings["conflicts"].append([kind, "compact_source"])
            check_parity(kind, raw, compact, findings)
        if args.previous_assets:
            before, _ = gallery(args.previous_assets, kind, findings)
            previous_rows(kind, before, raw, findings)
    if args.media:
        findings["changes"]["media"] = media_changes(args.media, findings["fixed_views"])
        for name, catalog in (("skill_cards", skill_catalog), ("p_items", item_catalog)):
            path = args.media / f"primary-{name}.csv.gz"
            findings["changes"][name + "_catalog"] = catalog_delta(catalog, path) if path.is_file() else None
    return findings
