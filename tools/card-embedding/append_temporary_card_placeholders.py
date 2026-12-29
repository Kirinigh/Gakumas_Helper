"""Preserve disabled placeholders during catalog updates or a verified badge refresh.

The generated rows complete catalog coverage but cannot participate in image
recognition. They are neutral local artwork, never official game UI or master
identities. This tool writes a new candidate directory and never promotes it.
"""

from __future__ import annotations

import re
import sys
import json
import shutil
import hashlib
import argparse
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "agent"))

from card_selection.embedding import OnnxCardEmbedder, extract_upgrade_marker

RULE = "temporary-placeholder-reference-v1"
STATUS = "USER_AUTHORIZED_TEMPORARY_PLACEHOLDERS_REAL_SAMPLES_PENDING"
ORIGINS = ("originIdolCardId", "originSupportCardId", "originPrimaStellaIdolCardId", "originCharacterId")
PLANS = {"free": "Common", "sense": "Plan1", "logic": "Plan2", "anomaly": "Plan3"}
RARITIES = {"N": "N", "R": "R", "SR": "Sr", "SSR": "Ssr", "L": "Legend"}
EMBEDDING_KEYS = {"embeddings", "class_names", "card_ids", "visual_group_ids", "upgrade_counts", "upgrade_markers"}
REFERENCE_KEYS = {"business_ids", "visual_group_ids", "reference_names", "top_coarse", "green_masks"}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value, *, newline="\n"):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline=newline)


def inside(root, value):
    require(isinstance(value, str) and value, "missing component path")
    relative = Path(value)
    require(not relative.is_absolute(), "component path must be relative")
    resolved = (root / relative).resolve()
    require(resolved.is_relative_to(root.resolve()), "component path escapes its root")
    return resolved


def catalog_rows(path, *, allow_sparse=False, allow_tops=False):
    rows = read(path)
    require(isinstance(rows, list) and rows, "catalog must be a nonempty list")
    ids = [r.get("id") for r in rows]
    require(all(type(i) is int and i > 0 for i in ids), "invalid catalog ID")
    require(ids == sorted(set(ids)), "catalog IDs must be unique and ordered")
    require(allow_sparse or ids == list(range(1, len(rows) + 1)), "catalog IDs must be contiguous and ordered")
    for row in rows:
        require(isinstance(row.get("name"), str) and row["name"], "invalid catalog name")
        require(type(row.get("upgraded")) is bool, "invalid catalog upgrade state")
        require(row.get("plan") in PLANS and row.get("rarity") in {*RARITIES, "T"}, "invalid catalog facets")
        if allow_tops and row.get("sourceType") == "tops":
            require(not row.get("pIdolId") and row.get("type") in {"active", "mental"}, "invalid TOPS placeholder")
        else:
            require(row.get("sourceType") in {"default", "produce", "pIdol", "support"}, "invalid catalog source")
    return rows


def new_families(rows, decoded=None, *, appended=False):
    require(rows, "placeholder extension must contain normal/+ pairs")
    result = {}
    paired_count = len(rows) - len(rows) % 2
    for normal, upgraded in zip(rows[:paired_count:2], rows[1:paired_count:2], strict=True):
        require(not normal["upgraded"] and upgraded["upgraded"], "normal/+ pair order mismatch")
        require(normal["name"].rstrip("+＋") == upgraded["name"].rstrip("+＋"), "normal/+ name mismatch")
        require(all(normal[k] == upgraded[k] for k in ("plan", "rarity", "sourceType")), "normal/+ facets mismatch")
        if appended or normal["sourceType"] == "tops":
            require(normal["type"] == upgraded["type"] and (normal.get("pIdolId") or None) == (upgraded.get("pIdolId") or None)
                    and not normal["name"].endswith(("+", "＋")) and upgraded["name"] in (normal["name"] + "+", normal["name"] + "＋"),
                    "invalid disabled pair")
        result[normal["id"]] = result[upgraded["id"]] = f"provisional:{normal['id']}"
    if paired_count != len(rows):
        card = rows[-1]
        matches = [row for row in decoded or () if row.get("name", "").rstrip("+＋") == card["name"]]
        require(
            card["rarity"] == "L" and card["sourceType"] == "pIdol" and not card["upgraded"]
            and len(matches) == 1 and matches[0].get("upgradeCount") == 0
            and "identity_source" not in matches[0] and matches[0].get("id")
            and matches[0].get("rarity") == "ProduceCardRarity_Legend"
            and all(row.get("id") != matches[0]["id"] or row is matches[0] for row in decoded),
            "placeholder extension must contain normal/+ pairs or a native single-state Legend",
        )
        result[card["id"]] = f"provisional:{card['id']}"
    return result


def placeholder_image():
    image = Image.new("RGB", (130, 130), (224, 224, 224))
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 5, 124, 124), outline=(96, 96, 96), width=2)
    font = ImageFont.load_default(size=13)
    draw.text((65, 56), "TEMPORARY", anchor="mm", fill=(64, 64, 64), font=font)
    draw.text((65, 77), "NO GAME ART", anchor="mm", fill=(64, 64, 64), font=ImageFont.load_default(size=10))
    return image


def load_component(root, accepted_ids, *, embedding):
    root = Path(root).resolve()
    manifest = read(root / "manifest.json")
    schema = manifest.get("schema_version")
    all_enabled_badge = not embedding and schema == 2
    require(schema == 1 or all_enabled_badge, "input must be an active schema-1 component or all-enabled badge")
    runtime = manifest.get("runtime", {})
    temporary = {key: value for key, value in runtime.items() if key.startswith("temporary_")}
    if all_enabled_badge:
        require(temporary == {
            "temporary_reference_rule_version": RULE, "temporary_placeholder_business_ids": [],
        } and "temporary_placeholders" not in manifest.get("source", {}), "schema-2 badge must declare no placeholders")
    else:
        require(not temporary, "existing temporary declaration is not appendable")
    path = inside(root, manifest["gallery"]["path"])
    require(sha(path) == manifest["gallery"]["sha256"], "input gallery digest mismatch")
    with np.load(path, allow_pickle=False) as payload:
        arrays = {key: payload[key].copy() for key in payload.files}
    keys = EMBEDDING_KEYS if embedding else REFERENCE_KEYS
    require(set(arrays) == (keys | {"reference_enabled"} if all_enabled_badge else keys), "unsupported or already extended input arrays")
    ids = arrays["card_ids"] if embedding else arrays["business_ids"]
    count = len(ids)
    if all_enabled_badge:
        mask = arrays.pop("reference_enabled")
        require(mask.dtype == np.bool_ and mask.shape == (count,) and mask.all(), "schema-2 badge mask must be strictly all enabled")
    require(all(v.ndim >= 1 and len(v) == count for v in arrays.values()), "input row arrays disagree")
    require(set(map(int, ids)) == set(accepted_ids), "input component/classification coverage mismatch")
    names = arrays["class_names"] if embedding else arrays["reference_names"]
    require(len(set(map(str, names))) == count, "input reference names are not unique")
    groups_by_id = {}
    for bid, group in zip(ids, arrays["visual_group_ids"], strict=True):
        require(groups_by_id.setdefault(int(bid), str(group)) == str(group), "input family mapping is inconsistent")
    if embedding:
        classes = inside(root, manifest["gallery"]["class_table_path"])
        require(sha(classes) == manifest["gallery"]["class_table_sha256"], "input class table digest mismatch")
        require(read(classes) == names.tolist(), "input class table order mismatch")
        model = inside(root, manifest["model"]["path"])
        require(sha(model) == manifest["model"]["sha256"], "input model digest mismatch")
        require(arrays["embeddings"].shape == (count, 128), "invalid embedding dimensions")
        require(arrays["upgrade_markers"].shape == (count, 24, 24, 3), "invalid marker dimensions")
    else:
        require(arrays["top_coarse"].shape == (count, 8, 16, 3), "invalid card reference dimensions")
        require(arrays["green_masks"].shape == (count, 96, 96), "invalid green mask dimensions")
    return root, manifest, arrays


def preserved_badge_files(badge, arena, accepted_ids):
    badge_root, badge_manifest, badge_arrays = badge
    arena_root, arena_manifest, arena_arrays = arena
    if badge_manifest["schema_version"] != 2:
        return {}

    badge_build = badge_manifest["build"]
    inherited = badge_build["inherited_validation"]
    inner_manifest_path = inside(badge_root, inherited["manifest_path"])
    inner_root = inner_manifest_path.parent
    require(inner_root != badge_root and inner_manifest_path.name == "manifest.json",
            "schema-2 badge must bind a separate inherited manifest")
    require(inherited["scope"] == "enabled_original_rows_only" and inherited["array_relation"] == "EXACT_PREFIX"
            and inherited["row_count"] == len(badge_arrays["business_ids"])
            and sha(inner_manifest_path) == inherited["manifest_sha256"] == badge_build["base_manifest_sha256"]
            and inherited["gallery_sha256"] == badge_build["base_gallery_sha256"],
            "schema-2 badge inherited manifest binding mismatch")
    _, inner, inner_arrays = load_component(inner_root, accepted_ids, embedding=False)
    require(inner["schema_version"] == 1 and inner["component"] == badge_manifest["component"]
            and inner["gallery"]["sha256"] == inherited["gallery_sha256"],
            "schema-2 badge must inherit the exact schema-1 gallery")
    require(all(inner_arrays[key].dtype == values.dtype and inner_arrays[key].shape == values.shape
                and inner_arrays[key].tobytes() == values.tobytes() for key, values in badge_arrays.items()),
            "schema-2 badge active arrays differ from the inherited gallery")
    evaluation = inner["evaluation"]
    report_path = inside(inner_root, evaluation["path"])
    report_mirror = inside(badge_root, evaluation["path"])
    report = read(report_path)
    require(sha(report_path) == sha(report_mirror) == evaluation["sha256"]
            and evaluation["status"] == report["status"] == "PASS"
            and report["components"]["candidate"]["gallery_sha256"] == inherited["gallery_sha256"]
            and report["components"]["candidate"]["reference_row_count"] == inherited["row_count"],
            "schema-1 badge evaluation binding mismatch")

    badge_source = badge_manifest["source"]
    require(badge_source["arena_component"] == arena_manifest["component"]
            and badge_source["arena_component_manifest_sha256"] == sha(arena_root / "manifest.json")
            and badge_source["arena_gallery_sha256"] == arena_manifest["gallery"]["sha256"],
            "schema-2 badge is not bound to the supplied arena component")
    arena_build = arena_manifest["build"]
    require(arena_build["tool_contract"] == "task095-arena-full-ui-union-v1",
            "schema-2 badge requires a full-UI arena parent")
    raw_manifest_path = inside(arena_root, "preserved_base/manifest.json")
    raw_root = raw_manifest_path.parent
    raw = read(raw_manifest_path)
    raw_gallery = inside(raw_root, raw["gallery"]["path"])
    raw_classes = inside(raw_root, raw["gallery"]["class_table_path"])
    inner_source = inner["source"]
    require(raw["schema_version"] == 1 and raw["component"] == inner_source["arena_component"] == arena_manifest["component"]
            and raw["model"] == arena_manifest["model"]
            and sha(raw_manifest_path) == inner_source["arena_component_manifest_sha256"] == arena_build["base_manifest_sha256"]
            and sha(raw_gallery) == raw["gallery"]["sha256"] == inner_source["arena_gallery_sha256"] == arena_build["base_gallery_sha256"]
            and sha(raw_classes) == raw["gallery"]["class_table_sha256"],
            "schema-1 badge is not bound to the preserved raw arena component")
    count = arena_build["preserved_rows"]
    with np.load(raw_gallery, allow_pickle=False) as payload:
        require(set(payload.files) == EMBEDDING_KEYS and len(payload["class_names"]) == count
                and read(raw_classes) == payload["class_names"].tolist()
                and len(arena_arrays["class_names"]) == count + arena_build["appended_rows"],
                "preserved raw arena row contract mismatch")
        for key, values in arena_arrays.items():
            prefix, original = values[:count], payload[key]
            same = (np.array_equal(prefix, original) if key == "class_names"
                    else prefix.dtype == original.dtype and prefix.shape == original.shape
                    and prefix.tobytes() == original.tobytes())
            require(same, f"preserved raw arena {key} is not an exact prefix")
    return {
        "badge-reference": tuple(path.relative_to(badge_root) for path in (
            inner_manifest_path, inside(inner_root, inner["gallery"]["path"]), report_path, report_mirror,
        )),
        "skill-arena": tuple(path.relative_to(arena_root) for path in (raw_manifest_path, raw_gallery, raw_classes)),
    }


def append_arrays(arrays, rows, groups, image, *, vector=None):
    """Keep every old row and append only disabled placeholder references."""
    embedding = "embeddings" in arrays
    ids = [row["id"] for row in rows]
    old_ids = arrays["card_ids"] if embedding else arrays["business_ids"]
    require(not set(ids) & set(map(int, old_ids)), "placeholder IDs already exist")
    require("reference_enabled" not in arrays, "duplicate placeholder append")
    count = len(ids)
    extra = {"visual_group_ids": np.asarray([groups[i] for i in ids])}
    if embedding:
        require(vector is not None and np.asarray(vector).shape == (128,), "placeholder vector dimension mismatch")
        vector = np.asarray(vector, dtype=np.float32)
        require(np.isfinite(vector).all() and abs(float(np.linalg.norm(vector)) - 1.0) < 1e-3, "invalid normalized placeholder vector")
        extra.update(
            embeddings=np.repeat(vector[None, :], count, axis=0),
            class_names=np.asarray([f"{i}_temp" for i in ids]),
            card_ids=np.asarray(list(map(str, ids))),
            upgrade_counts=np.asarray([int(row["upgraded"]) for row in rows], dtype=arrays["upgrade_counts"].dtype),
            upgrade_markers=np.repeat(extract_upgrade_marker(image)[None, :], count, axis=0),
        )
    else:
        bgr = np.asarray(image)[:, :, ::-1].copy()
        normalized = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
        coarse = cv2.resize(normalized[:48], (16, 8), interpolation=cv2.INTER_AREA)
        extra.update(
            business_ids=np.asarray(ids, dtype=arrays["business_ids"].dtype),
            reference_names=np.asarray([f"T{i:04d}" for i in ids]),
            top_coarse=np.repeat(coarse[None, :], count, axis=0),
            green_masks=np.zeros((count, 96, 96), dtype=arrays["green_masks"].dtype),
        )
    result = {}
    for key, value in arrays.items():
        require(key in extra, f"unsupported row array {key}")
        appended = extra[key].astype(value.dtype, copy=False)
        # Fixed-width string arrays may not silently truncate identity fields.
        if value.dtype.kind in "US":
            require(appended.tolist() == extra[key].tolist(), f"new {key} exceeds inherited string width")
        result[key] = np.concatenate((value, appended), axis=0)
        require(np.array_equal(result[key][:len(value)], value), f"inherited {key} changed")
    result["reference_enabled"] = np.concatenate((np.ones(len(old_ids), dtype=np.bool_), np.zeros(count, dtype=np.bool_)))
    return result


def validate_replacements(replaced, cards, proof, sources):
    """Require complete families with real identities in all three accepted galleries."""
    families = {}
    for bid in sorted(replaced):
        card = cards[bid]
        family = proof["references"][bid]["visual_group_id"]
        identity = (card.get("internal_id"), card.get("asset_id"))
        require(all(isinstance(value, str) and value.strip() for value in identity)
                and not identity[0].startswith("provisional:")
                and "temporary_placeholder" not in card["source"], "replacement needs a native identity and asset")
        require(families.setdefault(family, identity) == identity, "replacement family identities disagree")
        for _, _, arrays in sources:
            ids = arrays["card_ids"] if "card_ids" in arrays else arrays["business_ids"]
            mask = ids.astype(int) == bid
            require(mask.any() and np.all(arrays["visual_group_ids"][mask] == identity[0]),
                    "replacement visual group differs from native identity")
            if "upgrade_counts" in arrays:
                require(np.all(arrays["upgrade_counts"][mask] == int(card["upgraded"])),
                        "replacement upgrade state differs from classification")


def verified_badge_refresh(dataset, source, proof, cards, *, add_pair=False):
    """Recompute named PNG features before allowing a change to any enabled row."""
    from build_card_badge_gallery import _extension_references, additional_fixed_pair

    root, manifest, arrays = source
    original = proof["manifest"]
    inherited = read(inside(root, manifest["build"]["inherited_validation"]["manifest_path"]))
    origin = inherited["source"]
    require(origin["extension_dataset_manifest_sha256"] == sha(dataset)
            and origin["live_reference_updates"] == original["source"]["live_reference_updates"]
            and inherited["runtime"] == {k: v for k, v in original["runtime"].items() if not k.startswith("temporary_")},
            "badge refresh dataset, live lineage or runtime differs")
    report = read(inside(root, inherited["evaluation"]["path"]))
    require(len(report["gates"]) == 9 and all(v["status"] == "PASS" for v in report["gates"].values()),
            "badge refresh has incomplete evaluation")
    groups = {bid: card["internal_id"] for bid, card in cards.items()}
    extension, refs = _extension_references(dataset, group_by_id=groups)
    fixed = extension["sources"]["fixed_icons"]
    require(all(fixed.get(k) and fixed[k] == origin.get(field) == manifest["source"].get(field)
                for k, field in (("repository", "repository"), ("commit", "revision"), ("license", "license")))
            and origin["extension_dataset_id"] == extension["dataset_id"], "badge refresh source differs")
    mapping = read(inside(dataset.parent, extension["mapping"]["crosswalk_path"]))
    for row in mapping:
        card = cards[row["business_id"]]
        require(row["internal_id"] == card["internal_id"] and row["asset_id"] == card["asset_id"]
                and row["catalog_name"] == card["name"] and row["upgrade_count"] == int(card["upgraded"]),
                "badge refresh native binding differs")
    if add_pair:
        extra = additional_fixed_pair(dataset, extension, refs, proof["arrays"])
        return verify_extra_badge_rows(arrays, proof, extra)
    return verify_badge_rows(arrays, proof, cards, refs)


def verify_extra_badge_rows(arrays, proof, extra):
    """Insert just the new fixed pair immediately before the verified live prototypes."""
    old = proof["arrays"]
    names = old["reference_names"][proof["flags"]].tolist()
    live = sum(batch["added_reference_count"] for batch in proof["manifest"]["source"]["live_reference_updates"])
    start = len(names) - live
    require(0 < live < len(names) and all(re.fullmatch(r"L[0-9]{4}", n) for n in names[start:]),
            "additional badge pair requires a retained live suffix")
    suffix = [ref.reference_name for ref in extra]
    require(len(suffix) == 2 and arrays["reference_names"].tolist() == names[:start] + suffix + names[start:],
            "additional badge pair changed original name order or count")
    for field in REFERENCE_KEYS:
        data = arrays[field]
        before = old[field][proof["flags"]]
        require(data.dtype == before.dtype and data.shape == (len(before) + 2, *before.shape[1:])
                and data[:start].tobytes() == before[:start].tobytes()
                and data[start + 2:].tobytes() == before[start:].tobytes(),
                f"additional badge pair changed retained {field}")
    for i, ref in enumerate(extra, start):
        require(arrays["business_ids"][i] == ref.business_id and arrays["visual_group_ids"][i] == ref.visual_group_id
                and np.array_equal(arrays["top_coarse"][i], ref.top_coarse)
                and np.array_equal(arrays["green_masks"][i], ref.green_mask),
                "additional badge owner or feature differs from verified PNG")
    return suffix


def verify_badge_rows(arrays, proof, cards, refs):
    """Require an unchanged order and paired, pre-existing character variants."""
    before, enabled = proof["arrays"], proof["flags"]
    for key in REFERENCE_KEYS:
        retained = before[key][enabled]
        require(arrays[key].dtype == retained.dtype and arrays[key].shape == retained.shape, "badge refresh layout changed")
        if key not in ("top_coarse", "green_masks"):
            require(np.array_equal(arrays[key], retained), "badge refresh identities or order changed")
    positions = {str(name): i for i, name in enumerate(arrays["reference_names"])}
    changed = {}
    pairs = set()
    for item in refs:
        name, bid = item.reference_name, item.business_id
        require(name in positions and name == item.class_name + ".png", "badge refresh name not in parent")
        i = positions[name]
        card = cards[bid]
        require(arrays["business_ids"][i] == bid and arrays["visual_group_ids"][i] == card["internal_id"]
                and item.visual_group_id == card["internal_id"], "badge refresh owner differs")
        expected = {"top_coarse": item.top_coarse, "green_masks": item.green_mask}
        require(all(np.array_equal(arrays[key][i], row) for key, row in expected.items()), "badge features differ from verified PNG")
        if all(np.array_equal(before[key][i], row) for key, row in expected.items()):
            continue
        match = re.fullmatch(r"([1-9][0-9]*)_([1-9][0-9]*)[.]png", name)
        require(match and int(match[1]) == bid and name not in changed, "invalid badge variant name")
        pairs.add((card["internal_id"], card["asset_id"], match[2], card["upgraded"]))
        changed[name] = expected
    require(changed and len(pairs) == len(changed)
            and all((native, art, variant, not up) in pairs for native, art, variant, up in pairs),
            "badge refresh requires complete changed normal/+ variants")
    return changed


def append_retained_disabled(arrays, proof, rows, *, badge_updates=None):
    """Keep old references by identity and reuse the exact disabled row payloads."""
    old = proof["arrays"]
    require(set(old) - {"reference_enabled"} == set(arrays), "retained placeholder array contract differs")
    key = "class_names" if "embeddings" in arrays else "reference_names"
    current_names = list(map(str, arrays[key]))
    indices = {name: i for i, name in enumerate(current_names)}
    require(len(indices) == len(current_names), "new active reference names are duplicated")
    old_names = list(map(str, old[key][proof["flags"]]))
    require(all(name in indices for name in old_names), "retained proof active reference disappeared")
    positions = [indices[name] for name in old_names]
    require(positions == sorted(positions), "retained active reference order changed")
    for field in arrays:
        expected = old[field][proof["flags"]]
        if badge_updates and field in ("top_coarse", "green_masks"):
            for i, name in enumerate(old_names):
                if name in badge_updates:
                    expected[i] = badge_updates[name][field]
        require(np.array_equal(arrays[field][positions], expected), f"retained active {field} changed")
    keep = ~proof["flags"] & np.isin(proof["ids"], [row["id"] for row in rows])
    require(proof["ids"][keep].tolist() == [row["id"] for row in rows], "retained disabled row order differs")
    result = {}
    for field, value in arrays.items():
        extra = old[field][keep]
        appended = extra.astype(value.dtype, copy=False)
        require(np.array_equal(appended, extra), f"retained {field} cannot preserve its values")
        result[field] = np.concatenate((value, appended), axis=0)
    result["reference_enabled"] = np.concatenate((np.ones(len(current_names), np.bool_), np.zeros(len(rows), np.bool_)))
    return result


def candidate_component(source, output, rows, groups, image, image_sha, catalog_source, *, embedder_factory=OnnxCardEmbedder, peer_arena_root=None, retained_proof=None, preserved_files=(), badge_updates=None):
    root, original, arrays = source
    manifest = deepcopy(original)
    newline = "\r\n" if b"\r\n" in (root / "manifest.json").read_bytes() else "\n"
    embedding = "embeddings" in arrays
    if retained_proof is not None:
        require(original.get("component") == retained_proof["manifest"].get("component"), "retained parent component role differs")
    if embedding and retained_proof is not None:
        require(original["model"]["sha256"] == retained_proof["manifest"]["model"]["sha256"], "retained parent fixed encoder differs")
    vector = None
    extending = retained_proof is not None and any(row["id"] not in retained_proof["references"] for row in rows)
    if extending:
        previous = retained_proof["manifest"]["build"]
        require(sha(root / "manifest.json") == previous["base_manifest_sha256"]
                and original["gallery"]["sha256"] == previous["base_gallery_sha256"],
                "disabled extension changed the validated active parent")
    if embedding and (retained_proof is None or extending):
        embedder = embedder_factory(inside(root, original["model"]["path"]), expected_model_sha256=original["model"]["sha256"], source_color_order="RGB")
        # Reuse the runtime encoder preprocessing for this neutral rendered image.
        vector = embedder.embed(np.asarray(image), (0, 0, image.width, image.height))
    if retained_proof is not None and not extending:
        extended = append_retained_disabled(arrays, retained_proof, rows, badge_updates=badge_updates)
    else:
        extended = append_arrays(arrays, rows, groups, image, vector=vector)
        if extending:
            previous_arrays = retained_proof["arrays"]
            require(extended.keys() == previous_arrays.keys(), "disabled extension changed array fields")
            for field, original_rows in previous_arrays.items():
                prefix = extended[field][:len(original_rows)]
                require(prefix.dtype == original_rows.dtype and prefix.shape == original_rows.shape
                        and prefix.tobytes() == original_rows.tobytes(), f"disabled extension changed prior {field}")
    output.mkdir()
    # Preserve the exact validated parent, including full-UI dataset lineage and
    # historical evaluations. Those conclusions apply only to the enabled rows.
    inherited_manifest = output / "inherited-manifest.json"
    shutil.copyfile(root / "manifest.json", inherited_manifest)
    for relative in preserved_files:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
    image_path = output / "temporary-card.png"
    if retained_proof is not None:
        shutil.copyfile(retained_proof["image"], image_path)
    else:
        image.save(image_path, format="PNG", compress_level=9)
    require(sha(image_path) == image_sha, "placeholder image serialization changed")
    gallery = inside(output, manifest["gallery"]["path"])
    gallery.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(gallery, **extended)
    manifest["gallery"].update(sha256=sha(gallery), bytes=gallery.stat().st_size)
    if embedding:
        model = inside(output, manifest["model"]["path"])
        model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inside(root, manifest["model"]["path"]), model)
        classes = inside(output, manifest["gallery"]["class_table_path"])
        classes.parent.mkdir(parents=True, exist_ok=True)
        classes_newline = "\r\n" if b"\r\n" in inside(root, original["gallery"]["class_table_path"]).read_bytes() else "\n"
        write(classes, extended["class_names"].tolist(), newline=classes_newline)
        manifest["gallery"].update(class_table_sha256=sha(classes), class_table_bytes=classes.stat().st_size)
    all_ids = sorted(set(map(int, extended["card_ids"] if embedding else extended["business_ids"])))
    ids = [row["id"] for row in rows]
    manifest["schema_version"] = 2
    manifest.setdefault("runtime", {}).update(temporary_reference_rule_version=RULE, temporary_placeholder_business_ids=ids)
    source_metadata = manifest.setdefault("source", {})
    inherited_domain = source_metadata.get("source_domain")
    source_metadata["inherited_source_domain"] = inherited_domain
    source_metadata["source_domain"] = (inherited_domain or "INHERITED_REFERENCES") + "_WITH_EXCLUDED_TEMPORARY_PLACEHOLDERS"
    source_metadata.update(
        business_card_ids=all_ids,
        business_card_id_count=len(all_ids),
        business_card_id_min=min(all_ids),
        business_card_id_max=max(all_ids),
        business_card_id_set_sha256=hashlib.sha256(json.dumps(all_ids, separators=(",", ":")).encode("ascii")).hexdigest().upper(),
        temporary_placeholders={
            "status": STATUS,
            "source_kind": "USER_AUTHORIZED_NEUTRAL_PLACEHOLDER_ART",
            "historical_provenance_scope": "inherited enabled rows only",
            "catalog": catalog_source,
            "image_path": "temporary-card.png",
            "image_sha256": image_sha,
            "business_ids": ids,
            "references": [{"business_id": row["id"], "name": row["name"], "upgraded": row["upgraded"], "visual_group_id": groups[row["id"]], "reference_enabled": False} for row in rows],
            "replacement_required": "replace placeholders with verified actual card art and matching source identities; rebuild and validate after release",
        },
    )
    if embedding:
        source_metadata.update(image_class_count=len(extended["card_ids"]), visual_identity_count=len(set(map(str, extended["visual_group_ids"]))))
    else:
        source_metadata["reference_file_count"] = len(extended["business_ids"])
        manifest["gallery"].update(business_card_id_count=len(all_ids), visual_group_count=len(set(map(str, extended["visual_group_ids"]))))
        if peer_arena_root is not None:
            peer_manifest_path = Path(peer_arena_root) / "manifest.json"
            peer_manifest = read(peer_manifest_path)
            source_metadata.update(
                arena_component_manifest_sha256=sha(peer_manifest_path),
                arena_gallery_sha256=peer_manifest["gallery"]["sha256"],
            )
    for field in ("promotion", "evaluation"):
        manifest.pop(field, None)
    manifest["build"] = {
        "tool_contract": "task095-temporary-placeholder-append-v1",
        "mode": "GALLERY_ONLY_NO_TRAINING",
        "base_manifest_sha256": sha(root / "manifest.json"),
        "base_gallery_sha256": original["gallery"]["sha256"],
        "preserved_rows": len(next(iter(arrays.values()))),
        "appended_rows": len(rows),
        "enabled_rows": int(extended["reference_enabled"].sum()),
        "inherited_validation": {
            "manifest_path": inherited_manifest.name,
            "manifest_sha256": sha(inherited_manifest),
            "gallery_sha256": original["gallery"]["sha256"],
            "row_count": len(next(iter(arrays.values()))),
            "scope": "enabled_original_rows_only",
            "array_relation": "EXACT_PREFIX",
        },
    }
    if retained_proof is not None:
        manifest["build"]["retained_disabled_reference_proof"] = retained_proof["evidence"]
    if badge_updates:
        manifest["build"]["refreshed_badge_references"] = sorted(badge_updates)
    if original["schema_version"] == 2:
        manifest["build"]["enabled_parent_validation"] = manifest["build"]["inherited_validation"]
        manifest["build"]["inherited_validation"] = deepcopy(original["build"]["inherited_validation"])
    manifest["validation"] = {
        "state": STATUS,
        "preserved_active_reference_rows": "ARRAY_PREFIX_IDENTICAL",
        "placeholder_recognition_acceptance": "NOT_APPLICABLE_DISABLED",
        "pending": ["verified_card_art_and_identities", "independent_live_recognition", "full_read_latency"],
    }
    manifest["production_handoff"] = {"status": STATUS, "reason": "user authorized inactive catalog placeholders; no new recognition or real-sample acceptance claimed"}
    write(output / "manifest.json", manifest, newline=newline)
    return manifest, extended


def labels(card):
    rarity = "N" if card["rarity"] == "T" and card.get("type") == "trouble" else card["rarity"]
    require(rarity in RARITIES, "invalid normalized card rarity")
    source = card["sourceType"]
    kind = "other" if rarity == "L" else "p_idol" if source == "pIdol" else "support" if source == "support" else "basic" if "基本" in card["name"] else "other"
    return {"plan": card["plan"], "rarity": rarity, "kind": kind}


def classification(old, rows, groups, components, catalog_source, image_sha, *, decoded=None, decoded_sha=None, retained_index=None):
    result = deepcopy(old)
    old_by_id = {row["business_id"]: row for row in old["cards"]}
    require(len(old_by_id) == len(old["cards"]), "old classification IDs are duplicated")
    new_ids = [row["id"] for row in rows]
    require(len(new_ids) == len(set(new_ids)) and not set(new_ids) & set(old_by_id), "placeholder classification IDs overlap")
    official_by_name = {}
    for row in decoded or []:
        if row.get("upgradeCount") in {0, 1} and "identity_source" not in row:
            key = (row["name"].rstrip("+＋"), row["upgradeCount"])
            require(key not in official_by_name, "ambiguous decoded official identity")
            official_by_name[key] = row
    retained = {row["business_id"]: row for row in retained_index["cards"]} if retained_index is not None else {}
    for card in rows:
        if card["id"] in retained:
            result["cards"].append(deepcopy(retained[card["id"]]))
            continue
        official = official_by_name.get((card["name"].rstrip("+＋"), int(card["upgraded"])))
        facets = labels(card)
        if official:
            require(official["planType"] == "ProducePlanType_" + PLANS[facets["plan"]], "decoded official plan conflict")
            require(official["rarity"] == "ProduceCardRarity_" + RARITIES[facets["rarity"]], "decoded official rarity conflict")
            require(isinstance(official.get("id"), str) and official["id"] and isinstance(official.get("assetId"), str) and official["assetId"], "invalid decoded official identity")
        result["cards"].append({
            "business_id": card["id"], "name": card["name"], "upgraded": card["upgraded"],
            "internal_id": official["id"] if official else None,
            "asset_id": official["assetId"] if official else None,
            **facets,
            "source": {
                "catalog_source_type": card["sourceType"], "catalog_p_idol_id": card.get("pIdolId") or None,
                "catalog_rarity": card["rarity"], "card_type": card["type"],
                "official_plan": official["planType"] if official else None,
                "official_rarity": official["rarity"] if official else None,
                **{key: official.get(key, "") if official else None for key in ORIGINS},
                "kind_basis": "user_rule_all_legend_other" if facets["rarity"] == "L" else "catalog_source_for_temporary_placeholder",
                "temporary_placeholder": {
                    "status": STATUS, "reference_enabled": False, "rule_version": RULE,
                    "provisional_family_id": groups[card["id"]], "image_sha256": image_sha,
                    "catalog": catalog_source,
                    "official_identity_status": "FROZEN_DECODED_MASTER" if official else "UNKNOWN_PENDING",
                    "decoded_master_sha256": decoded_sha if official else None,
                    "gameplay_effects_status": "NOT_VALIDATED_BY_PLACEHOLDER_UPDATE",
                },
            },
        })
    result["cards"].sort(key=lambda row: row["business_id"])
    result["revision"] = "task095-temporary-placeholder-" + str(len(result["cards"])) + "-v1"
    result["status"] = STATUS
    result.setdefault("sources", {})["temporary_placeholder_catalog"] = (
        deepcopy(retained_index["sources"]["temporary_placeholder_catalog"])
        if retained_index is not None else catalog_source
    )
    result["indexes"] = {facet: {value: [r["business_id"] for r in result["cards"] if r[facet] == value] for value in values} for facet, values in result["facets"].items()}
    result["counts"] = {facet: {value: len(ids) for value, ids in groups.items()} for facet, groups in result["indexes"].items()}
    result["gallery_coverage"] = components
    result_by_id = {row["business_id"]: row for row in result["cards"]}
    require(all(result_by_id[bid] == row for bid, row in old_by_id.items()), "old classification records changed")
    return result


def build(*, catalog, accepted_catalog, classification_path, base_root, arena_root, badge_root, output, catalog_revision, decoded_master=None, embedder_factory=OnnxCardEmbedder, retained_placeholder_roots=None, retained_classification_path=None, retained_catalog=None, badge_refresh_manifest=None, badge_addition_manifest=None, catalog_repository="https://github.com/gakumas-tools/gakumas-tools"):
    require(re.fullmatch(r"[0-9a-f]{40}", catalog_revision), "catalog revision must be a frozen commit")
    catalog, accepted_catalog, classification_path = map(Path, (catalog, accepted_catalog, classification_path))
    output = Path(output).resolve()
    require(not output.exists(), "output already exists; refusing overwrite or duplicate append")
    inputs = [catalog, accepted_catalog, classification_path, Path(base_root), Path(arena_root), Path(badge_root)]
    if decoded_master:
        inputs.append(Path(decoded_master))
    if retained_placeholder_roots is not None:
        inputs.extend(map(Path, retained_placeholder_roots))
    if retained_classification_path is not None:
        inputs.append(Path(retained_classification_path))
    adding = badge_addition_manifest is not None
    require(not adding or badge_refresh_manifest is None, "cannot add and replace badge references together")
    dataset = badge_addition_manifest if adding else badge_refresh_manifest
    refresh = dataset is not None
    if refresh:
        require(retained_placeholder_roots is not None and retained_catalog is None and decoded_master is None,
                "badge refresh requires only retained parents and an unchanged catalog")
        inputs.append(Path(dataset))
    if retained_catalog is not None:
        require(retained_placeholder_roots is not None, "retained catalog requires parent component proofs")
        inputs.append(Path(retained_catalog))
    require(all(not path.resolve().is_relative_to(output) and not output.is_relative_to(path.resolve()) for path in inputs), "output overlaps an input")
    proofs = None
    replaced = set()
    require(retained_placeholder_roots is not None or retained_classification_path is None, "retained classification requires parent component proofs")
    if retained_placeholder_roots is not None:
        require(len(retained_placeholder_roots) == 3, "three retained placeholder parents are required")
        module_root = str(Path(__file__).resolve().parent)
        if module_root not in sys.path:
            sys.path.insert(0, module_root)
        from disabled_reference_proof import load_disabled_reference_proof

        proofs = [load_disabled_reference_proof(root) for root in retained_placeholder_roots]
        require(all(proof["disabled_ids"] == proofs[0]["disabled_ids"] for proof in proofs), "retained parents disagree on disabled IDs")
    # TOPS is never a valid active source. It may only occur in the disabled part of a proven catalog.
    current = catalog_rows(catalog, allow_tops=proofs is not None)
    accepted = catalog_rows(accepted_catalog, allow_sparse=proofs is not None)
    appended = set()
    if proofs is None:
        require(current[:len(accepted)] == accepted, "accepted catalog history changed")
        new = current[len(accepted):]
    else:
        by_id = {row["id"]: row for row in current}
        require(all(by_id.get(row["id"]) == row for row in accepted), "accepted catalog history changed")
        accepted_set = {row["id"] for row in accepted}
        new = [row for row in current if row["id"] not in accepted_set]
        disabled = set(proofs[0]["disabled_ids"])
        replaced = accepted_set & disabled
        if retained_catalog is not None:
            # A new disabled suffix and an activation are separate, independently checked transitions.
            prior = catalog_rows(retained_catalog, allow_tops=True)
            require(len(current) > len(prior) and current[:len(prior)] == prior, "retained catalog prefix changed or empty extension")
            require(not replaced and len(prior) == len(accepted_set | disabled), "disabled extension changed prior scope")
            appended = {row["id"] for row in current[len(prior):]}
            require(len(appended) % 2 == 0, "disabled extension requires complete pairs")
            prior_sha = sha(retained_catalog)
        require({row["id"] for row in new} == (disabled - replaced) | appended, "retained placeholder delta differs from parent proof")
        previous_placeholders = [by_id[bid] for bid in proofs[0]["disabled_ids"]]
        for proof in proofs:
            old_active = set(proof["evidence"]["enabled_business_ids"])
            if refresh:
                require(not replaced and old_active == accepted_set and proof["manifest"]["build"]["current_catalog_source"]
                        == {"repository": catalog_repository, "revision": catalog_revision, "sha256": sha(catalog)},
                        "badge refresh must retain the entire parent catalog")
            elif appended:
                parent = proof["manifest"]
                source = parent["build"].get("current_catalog_source", parent["source"]["temporary_placeholders"]["catalog"])
                require(source["sha256"] == prior_sha and set(proof["ids"]) == accepted_set | disabled
                        and old_active == accepted_set, "disabled extension parent catalog or enabled scope differs")
            else:
                require(old_active < accepted_set, "retained parent has no newly accepted identity")
            added = accepted_set - old_active
            if replaced:
                require(added == replaced, "replacement must preserve the parent's business ID scope")
                groups = {bid: proof["references"][bid]["visual_group_id"] for bid in disabled}
                require({groups[bid] for bid in replaced}.isdisjoint(groups[bid] for bid in disabled - replaced),
                        "replacement cannot split a placeholder family")
            elif not appended and not refresh:
                require(min(added) > max(proof["ids"]), "new accepted identities must follow the retained parent scope")
            for row in previous_placeholders:
                reference = proof["references"][row["id"]]
                require((row["name"], row["upgraded"]) == (reference["name"], reference["upgraded"]), "retained placeholder catalog identity changed")
    decoded = read(decoded_master) if decoded_master else None
    require(decoded is None or isinstance(decoded, list), "decoded master must be a frozen row list")
    groups = new_families([row for row in new if row["id"] not in appended], decoded)
    if proofs is not None:
        require(all(groups[bid] == proof["references"][bid]["visual_group_id"] for proof in proofs for bid in groups), "retained placeholder family changed")
    if appended:
        groups.update(new_families([row for row in new if row["id"] in appended], decoded, appended=True))
    old = read(classification_path)
    retained_index = None
    if proofs is not None:
        require(retained_classification_path is not None, "retained classification is required with parent proofs")
        retained_index = read(retained_classification_path)
        retained_cards = {row["business_id"]: row for row in retained_index["cards"]}
        require(len(retained_cards) == len(retained_index["cards"]) and set(retained_cards) == set(map(int, proofs[0]["ids"])), "retained classification parent coverage differs")
        coverage = {row["component"]: row for row in retained_index["gallery_coverage"]}
        require(len(coverage) == len(retained_index["gallery_coverage"]) == 3 and set(coverage) == {"skill-base", "skill-arena", "badge-reference"}, "retained classification component coverage differs")
        current_cards = {row["business_id"]: row for row in old["cards"]}
        for name, proof in zip(("skill-base", "skill-arena", "badge-reference"), proofs, strict=True):
            require(coverage[name]["manifest_sha256"] == proof["evidence"]["manifest_sha256"] and coverage[name]["gallery_sha256"] == proof["evidence"]["gallery_sha256"], "retained classification is not bound to the supplied parent components")
            require(all(current_cards.get(bid) == retained_cards[bid] for bid in proof["evidence"]["enabled_business_ids"]), "accepted classification history differs from retained parent")
            for card in previous_placeholders:
                row = retained_cards[card["id"]]
                temporary = row["source"]["temporary_placeholder"]
                require((row["name"], row["upgraded"]) == (card["name"], card["upgraded"]) and all(row[k] == v for k, v in labels(card).items()), "retained classification identity/facets differ")
                require(temporary["status"] == STATUS and temporary["rule_version"] == RULE and temporary["reference_enabled"] is False, "retained classification disabled declaration differs")
                require(temporary["provisional_family_id"] == proof["references"][card["id"]]["visual_group_id"] and temporary["image_sha256"] == sha(proof["image"]), "retained classification placeholder reference differs")
                require(row["source"]["catalog_source_type"] == card["sourceType"] and row["source"]["card_type"] == card["type"]
                        and row["source"]["catalog_p_idol_id"] == (card.get("pIdolId") or None), "retained classification source differs")
                default = proof["manifest"]["source"]["temporary_placeholders"]["catalog"]
                require(temporary["catalog"] == proof["references"][card["id"]].get("catalog", default),
                        "retained classification placeholder provenance differs")
        require(retained_index["sources"]["temporary_placeholder_catalog"] == proofs[0]["manifest"]["source"]["temporary_placeholders"]["catalog"], "retained classification catalog differs")
    accepted_ids = [row["id"] for row in accepted]
    require([r["business_id"] for r in old["cards"]] == accepted_ids, "accepted classification coverage mismatch")
    require(old["sources"]["catalog_sha256"] == sha(accepted_catalog), "accepted catalog/classification binding mismatch")
    for index_row, catalog_row in zip(old["cards"], accepted, strict=True):
        require(index_row["name"] == catalog_row["name"] and index_row["upgraded"] == catalog_row["upgraded"], "accepted classification identity changed")
        require(all(index_row[k] == v for k, v in labels(catalog_row).items()), "accepted classification facets changed")
    sources = [load_component(root, accepted_ids, embedding=embedding) for root, embedding in ((base_root, True), (arena_root, True), (badge_root, False))]
    require(len({str(source[0]) for source in sources}) == 3, "duplicate input component roots")
    if replaced:
        validate_replacements(replaced, current_cards, proofs[0], sources)
    preserved = preserved_badge_files(sources[2], sources[1], accepted_ids)
    badge_updates = None
    if refresh:
        require(preserved, "badge refresh requires an evaluated badge with its active parent")
        for (root, _, _), proof in zip(sources[:2], proofs[:2], strict=True):
            require(sha(root / "manifest.json") == proof["manifest"]["build"]["base_manifest_sha256"],
                    "badge refresh changed an embedding parent")
        verified = verified_badge_refresh(Path(dataset), sources[2], proofs[2], current_cards, add_pair=adding)
        if not adding:
            badge_updates = verified
    if preserved:
        coverage_rows = old["gallery_coverage"]
        coverage = {row["component"]: row for row in coverage_rows}
        require(len(coverage) == len(coverage_rows) == 3, "accepted classification component coverage mismatch")
        for name, (root, manifest, arrays) in zip(("skill-base", "skill-arena", "badge-reference"), sources, strict=True):
            ids = arrays["card_ids"] if "card_ids" in arrays else arrays["business_ids"]
            require(coverage.get(name) == {
                "component": name, "manifest_sha256": sha(root / "manifest.json"),
                "gallery_sha256": manifest["gallery"]["sha256"], "row_count": len(ids),
                "business_id_count": len(accepted_ids), "join_key": "business_id",
            }, "accepted classification is not bound to the supplied schema-2 badge and gallery set")
    require(re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", catalog_repository), "catalog repository must be explicit GitHub provenance")
    catalog_source = {"repository": catalog_repository, "revision": catalog_revision, "sha256": sha(catalog)}
    image = placeholder_image()
    output.mkdir(parents=True)
    image_path = output / "temporary-card.png"
    if proofs is None:
        image.save(image_path, format="PNG", compress_level=9)
    else:
        require(all(sha(proof["image"]) == sha(proofs[0]["image"]) for proof in proofs), "retained parents use different placeholder images")
        shutil.copyfile(proofs[0]["image"], image_path)
        if appended:
            with Image.open(image_path) as frozen:
                require(frozen.mode == image.mode and frozen.size == image.size and frozen.tobytes() == image.tobytes(),
                        "retained neutral image differs from the project placeholder")
    components = []
    for name, source in zip(("skill-base", "skill-arena", "badge-reference"), sources, strict=True):
        candidate_root = output / name
        placeholder_catalog = (proofs[len(components)]["manifest"]["source"]["temporary_placeholders"]["catalog"]
                               if proofs is not None else catalog_source)
        manifest, arrays = candidate_component(
            source, candidate_root, new, groups, image, sha(image_path),
            placeholder_catalog,
            embedder_factory=embedder_factory,
            peer_arena_root=output / "skill-arena" if name == "badge-reference" else None,
            retained_proof=proofs[len(components)] if proofs is not None else None,
            preserved_files=preserved.get(name, ()),
            badge_updates=badge_updates if name == "badge-reference" else None,
        )
        if proofs is not None:
            if adding and name == "badge-reference":
                manifest["build"]["additional_badge_references"] = sorted(verified)
            manifest["build"]["retained_classification_sha256"] = sha(retained_classification_path)
            manifest["build"]["current_catalog_source"] = catalog_source
            for ref in manifest["source"]["temporary_placeholders"]["references"]:
                bid = ref["business_id"]
                if bid in appended:
                    ref["catalog"] = catalog_source
                else:
                    previous = proofs[len(components)]["references"][bid]
                    if "catalog" in previous:
                        ref["catalog"] = previous["catalog"]
                    require(ref == previous, "retained placeholder reference changed")
            write(candidate_root / "manifest.json", manifest, newline="\r\n" if b"\r\n" in (candidate_root / "manifest.json").read_bytes() else "\n")
        ids = arrays["card_ids"] if "card_ids" in arrays else arrays["business_ids"]
        components.append({"component": name, "manifest_sha256": sha(candidate_root / "manifest.json"), "gallery_sha256": manifest["gallery"]["sha256"], "row_count": len(ids), "business_id_count": len(current), "enabled_business_id_count": len(accepted), "temporary_placeholder_business_id_count": len(new), "join_key": "business_id"})
    result = classification(old, new, groups, components, catalog_source, sha(image_path), decoded=decoded, decoded_sha=sha(decoded_master) if decoded_master else None, retained_index=retained_index)
    write(output / "skill_card_classification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "accepted-catalog", "classification-path", "base-root", "arena-root", "badge-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--catalog-revision", required=True)
    parser.add_argument("--decoded-master", type=Path)
    parser.add_argument("--retained-placeholder-roots", action="append", type=Path)
    parser.add_argument("--retained-classification-path", type=Path)
    parser.add_argument("--retained-catalog", type=Path, help="Bound full parent catalog for disabled-only suffixes")
    parser.add_argument("--badge-addition-manifest", type=Path, help="Additional fixed views for an existing normal/+ pair")
    parser.add_argument("--badge-refresh-manifest", type=Path, help="Verified fixed PNG dataset for paired, existing badge variants only")
    parser.add_argument("--catalog-repository", default="https://github.com/gakumas-tools/gakumas-tools")
    args = parser.parse_args()
    result = build(**vars(args))
    print(json.dumps({"status": result["status"], "card_count": len(result["cards"]), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
