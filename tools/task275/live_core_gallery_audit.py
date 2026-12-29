"""Compare gallery keys with the pinned exam tables offline.

Run with python -m tools.task275.live_core_gallery_audit --assets assets.
Only the exact master ID, art key and grade join a GKH reference to a card.
Use --support-source with the original support PNG folder to compare all
three views by key. The report does not enable or transfer any references.
"""

import json
import zipfile
import argparse
from io import BytesIO
from pathlib import Path
from collections import defaultdict

import numpy as np

from agent.production.vision import support_bank
from agent.live_decision.hiro_runtime import HIRO_REVISION, HIRO_MASTER_REVISION, hiro_runtime_root
from agent.live_decision.live_core.master import read_master_tables

GALLERIES = {
    "hand": "classify/card_embedding/card_embedding_gallery.npz",
    "masked": "classify/card_embedding/hif/gallery.npz",
    "arena": "embedding/arena_card/arena_card_embedding_gallery.npz",
    "badge": "embedding/arena_badge_reference/badge_reference_gallery.npz",
}


def card_catalog(cards, towers):
    """Keep variants within their declared families. An arbitrary suffix is not a role."""
    roles = {row["id"].rsplit("-", 1)[-1] for row in towers}
    families, forms, names = {}, {}, {}
    for row in cards:
        wire, grade = row["id"], row["upgradeCount"]
        art, character = row["assetId"], row["isCharacterAsset"]
        if not roles or not art or type(character) is not bool or type(grade) is not int or grade < 0:
            raise ValueError("Invalid role or card definition")
        if (wire, grade) in forms or families.setdefault(wire, (art, character)) != (art, character):
            raise ValueError(f"Duplicate or inconsistent card form: {wire}")
        forms[wire, grade] = art
        for name in ([f"{art}-{role}" for role in roles] if character else [art]):
            if names.setdefault(name, wire) != wire:
                raise ValueError(f"Ambiguous art key: {name}")
    return names, forms


def indexed_cards(names, labels, rows):
    """Count family presence and missing role variants separately from pixel collisions."""
    owners = defaultdict(set)
    for label, row in zip(labels, rows, strict=True):
        if label in names:
            owners[row].add(names[label])
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate gallery labels")
    covered = {names[label] for label in labels if label in names}
    return {
        "labels": len(labels),
        "families": len(covered),
        "missing_families": sorted(set(names.values()) - covered),
        "missing_keys": sorted(names.keys() - set(labels)),
        "extra_keys": sorted(set(labels) - names.keys()),
        "shared_across_families": sorted({tuple(sorted(ids)) for ids in owners.values() if len(ids) > 1}),
    }


def bound_cards(forms, classification, enabled):
    """A later catalog can legitimately contain enabled IDs absent from the pinned master."""
    ids = {str(row["business_id"]): row for row in classification}
    if len(ids) != len(classification) or enabled - ids.keys():
        raise ValueError("Duplicate or unclassified business ID")
    matched, unmatched = defaultdict(list), []
    for key in sorted(enabled):
        row = ids[key]
        wire, grade = row["internal_id"], row["upgraded"]
        if type(grade) is bool and row["asset_id"] and forms.get((wire, int(grade))) == row["asset_id"]:
            matched[wire].append(key)
        else:
            unmatched.append(key)
    return {
        "enabled": len(enabled),
        "unbound": unmatched,
        "families": len(matched),
        "missing_families": sorted({wire for wire, _ in forms} - matched.keys()),
        "by_family": dict(matched),
    }


def enabled_ids(path, classification, *, masked=False):
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["business_ids" if "business_ids" in archive else "card_ids"].astype(str)
        if masked and "reference_enabled" not in archive:
            # The prepared masks already exclude disabled base references.
            flags = np.ones(ids.shape, dtype=bool)
        else:
            flags = archive["reference_enabled"]
        if ids.ndim != 1 or flags.dtype != np.bool_ or ids.shape != flags.shape:
            raise ValueError("Invalid reference mask")
        enabled = set(ids[flags].tolist())
        if enabled.intersection(ids[~flags].tolist()):
            raise ValueError("Mixed reference states for one business ID")
        if "upgrade_counts" in archive:
            grades = {str(row["business_id"]): row["upgraded"] for row in classification}
            for key, grade, active in zip(ids, archive["upgrade_counts"], flags, strict=True):
                if active and grades.get(key) != grade:
                    raise ValueError(f"Gallery grade disagrees with classification: {key}")
        return enabled


def icon_coverage(rows, keys):
    missing = [row for row in rows if row["assetId"] not in keys]
    assets = {row["assetId"] for row in rows}
    return {
        "assets": len(assets),
        "covered": len(assets & keys),
        "extra": sorted(keys - assets),
        "missing": sorted(assets - keys),
        "missing_visible": sorted({row["assetId"] for row in missing if not row["libraryHidden"]}),
        "missing_visible_exam": sorted({row["assetId"] for row in missing
                                        if not row["libraryHidden"] and row.get("isExamEffect") is True}),
    }


def rendered_coverage(names, visible, gallery, bound):
    """Check what the memory reader can open, including loaded supplemental art."""
    if gallery is None:
        labels, unique = [], []
    else:
        labels, pixels = gallery
        if pixels.dtype != np.uint8 or pixels.shape != (len(labels), 48, 48, 3):
            raise ValueError("Invalid memory icon gallery")
        # Use exact pixels. Suffixes do not prove that two references differ.
        packed = np.ascontiguousarray(pixels).ravel().view(np.dtype(f"V{48 * 48 * 3}"))
        unique = np.unique(packed, return_inverse=True)[1].reshape(-1).tolist()
    result = indexed_cards(names, labels, unique)
    result["physical"] = len(set(unique))
    result["missing_visible"] = sorted(visible.intersection(result["missing_families"]))
    # An embedding with the right identity does not supply a rendered icon.
    result["other_references"] = {
        key: [view for view, entries in bound.items() if key in entries["by_family"]]
        for key in result["missing_visible"]
    }
    return result


def loaded_views(names, visible, rendered):
    """Static labels survive an incompatible master pointer. Check real consumers too."""
    from agent.production.vision import deck, prebuilt_card_art

    def summarize(view, *, by_base=False):
        if view is None:
            return {"labels": 0, "families": 0, "missing_visible": sorted(visible)}
        labels, matrix = view
        if len(labels) != len(matrix):
            raise ValueError("Loaded gallery has inconsistent labels")
        binding = {deck.base_asset(k): v for k, v in names.items()} if by_base else names
        families = {binding[key] for key in labels if key in binding}
        return {"labels": len(labels), "families": len(families), "missing_visible": sorted(visible - families)}

    return {
        "hand": summarize(prebuilt_card_art.gray("hand")),
        "enchant": summarize(prebuilt_card_art.gray("enchant")),
        "memory_art": summarize(prebuilt_card_art.art()),
        "memory_rendered": summarize(rendered),
        "grid": summarize(deck._grid_art_index(), by_base=True),
    }


def inconsistencies(report):
    """Keep source/reader failures separate from intentional scope exclusions."""
    failed = [f"readers.{name}" for name, view in report["readers"].items() if not view["families"]]
    support = report["support"]
    for name in ("field_conflicts", "invalid_limits", "index_without_pixels", "pixels_without_index"):
        if support[name]:
            failed.append("support." + name)
    for view, differences in support.get("source_differences", {}).items():
        if differences:
            failed.append("support.source_differences." + view)
    for name in ("missing_options", "extra_options", "inconsistent_options", "unavailable"):
        if support["hif11"][name]:
            failed.append("support.hif11." + name)
    for group in ("hiro_items", "gkh_items"):
        record = report[group]
        if (not record["covered"] or record["sources"]["declared_without_pixels"]
                or any(record["sources"]["unusable_by_size"].values())):
            failed.append(group + ".sources")
    return failed


def item_templates(directory, *, hud=False):
    """Check the effective loose/compact overlays at every size the clients consume."""
    from agent.production.vision.items import _icon_images
    from agent.p_item_recognition.icons import icon_templates

    sizes = (44, 52, 66) if hud else (44, 66)
    bank = directory / ("hud.library" if hud else "pitem.library")
    sources = {p.stem for p in directory.glob("official-art/*.webp" if hud else "*.png")}
    order = []
    if bank.is_file():
        with zipfile.ZipFile(bank) as archive:
            members = archive.namelist()
            order = json.loads(archive.read("order.json"))
            if (not isinstance(order, list) or not order or not all(isinstance(k, str) and k for k in order)
                    or len(set(order)) != len(order) or len(set(members)) != len(members)):
                raise ValueError(f"Invalid item index in {bank.name}")
            expected = {f"{size}/{key}" for key in order for size in sizes} | {"order.json"}
            if expected != set(members):
                raise ValueError(f"Unpaired templates in {bank.name}: {sorted(expected ^ set(members))[:5]}")
    if not (sources or order):
        available = {size: set() for size in sizes}
    elif hud:
        available = {size: {k for k, _, _ in rows} for size, rows in icon_templates(directory, sizes).items()}
    else:
        available = {size: {k for k, pixels in _icon_images(directory, size) if (pixels[..., 3] > 128).any()}
                     for size in sizes}
    if hud:
        from agent.p_item_recognition.identity import item_crosswalk

        mapping = directory / "crosswalk.json"
        declared = {row["asset_name"] for row in item_crosswalk(directory)} if mapping.is_file() else set()
    else:
        index = directory / "index.json"
        declared = set(json.loads(index.read_bytes())) if index.is_file() else set()
    present = set.intersection(*available.values())
    return present, {
        "declaration": "crosswalk.json" if hud else "index.json",
        "loose": len(sources), "packed": len(order), "overlaid": sorted(sources.intersection(order)),
        "declared_without_pixels": sorted(declared - present), "pixels_without_declaration": sorted(present - declared),
        "unusable_by_size": {str(size): sorted((set(order) | sources) - keys) for size, keys in available.items()},
    }


def _support_source(folder):
    """Rebuild all three exact views in memory, never an approximate thumbnail."""
    from tools.deployment.compact_runtime import support_features

    files = sorted(folder.glob("*.png"))
    if not files:
        return {view: {} for view in support_bank.VIEWS}
    with BytesIO() as stream:
        support_features(files, stream)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            keys = archive["keys"].tolist()
            return {view: dict(zip(keys, archive[view], strict=True)) for view in support_bank.VIEWS}


def _level_groups(rows):
    ranks = ["SupportCardLevelLimitRank_Unknown", *(f"SupportCardLevelLimitRank__{n}" for n in range(1, 5))]
    limits = defaultdict(dict)
    for row in rows:
        group, rank, value = row["id"], row["rank"], row["levelLimit"]
        if rank not in ranks or rank in limits[group] or type(value) is not int or value <= 0:
            raise ValueError(f"Invalid or duplicate support level: {group}/{rank}")
        limits[group][rank] = value
    return {group for group, caps in limits.items()
            if caps.keys() == set(ranks) and all(caps[a] <= caps[b] for a, b in zip(ranks, ranks[1:]))}


def support_coverage(directory, cards, levels, *, source=None):
    from agent.route.hif_rental import _ATTRS
    from agent.production.vision.support_screens import BADGE_BLANK

    bank = support_bank.load(directory)
    original = _support_source(directory)
    views = {
        name: {**bank.rows(name, blank=BADGE_BLANK if name == "masked" else None), **original[name]}
        for name in support_bank.VIEWS
    }
    expected = {f"img_general_{row['assetId']}_thumb-landscape": row for row in cards}
    if len(expected) != len(cards) or len({r["id"] for r in cards}) != len(cards):
        raise ValueError("Duplicate support master identity or artwork")
    if len({r["id"] for r in bank.index.values()}) != len(bank.index):
        raise ValueError("Duplicate support identity in index")
    complete = _level_groups(levels)
    invalid_limits = sorted(r["id"] for r in cards if r["supportCardLevelLimitId"] not in complete)
    conflicts = {}
    for key in expected.keys() & bank.index.keys():
        fields = [f for f in ("id", "name", "type", "rarity") if expected[key][f] != bank.index[key].get(f)]
        if fields:
            conflicts[key] = fields
    pixels = set.intersection(*(set(rows) for rows in views.values()))
    valid = {row["id"] for key, row in expected.items()
             if key in pixels and key in bank.index and key not in conflicts
             and row["id"] not in invalid_limits and row["type"] in _ATTRS}
    result = {
        "master": len(cards), "index": len(bank.index), "bound": len(valid),
        "missing_ids": sorted({row["id"] for row in cards} - valid),
        "missing_index": sorted(expected.keys() - bank.index.keys()),
        "index_without_pixels": sorted(bank.index.keys() - pixels),
        "pixels_without_index": sorted(set.union(*(set(r) for r in views.values())) - bank.index.keys()),
        "extra_index": sorted(bank.index.keys() - expected.keys()),
        "invalid_limits": invalid_limits, "field_conflicts": dict(sorted(conflicts.items())),
        "views": {name: len(rows) for name, rows in views.items()},
    }
    if source is not None:
        raw = _support_source(source)
        if not all(raw.values()):
            raise ValueError(f"No support PNGs at {source}")
        result["source_differences"] = {
            name: sorted(key for key in refs.keys() | views[name].keys()
                         if key not in refs or key not in views[name] or not np.array_equal(refs[key], views[name][key]))
            for name, refs in raw.items()
        }
    return result


def rental_options(cases, cards, missing, plan):
    from agent.route.hif_rental import _HIF11_CARDS

    seen, mismatched = set(), []
    for case in cases:
        key = case["name"]
        value = case.get("pipeline_override", {}).get("ProduceHifRentalSettings", {}).get("attach", {}).get("support_id")
        if key in ("none", "custom") and not value:
            continue
        if value != key or key in seen:
            mismatched.append(key)
        seen.add(key)
    # Count only the pack's own explicit choices. A complete gallery does not
    # extend the allowed list or turn another plan's cards into rental options.
    accepted = {r["id"] for r in cards if r["planType"] in ("ProducePlanType_Common", plan)}
    return {
        "allowed": len(_HIF11_CARDS), "options": len(seen), "inconsistent_options": sorted(mismatched),
        "missing_options": sorted(_HIF11_CARDS - seen), "extra_options": sorted(seen - _HIF11_CARDS),
        "unavailable": sorted(_HIF11_CARDS - (accepted - set(missing))),
    }


def _drink_keys(directory, pack):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    files = manifest["source_files"]
    ids = manifest["ids"]
    if len(set(ids)) != len(ids) or set(ids) != files.keys() or len(set(files.values())) != len(ids):
        raise ValueError("Inconsistent drink references")
    # A compact package intentionally reuses Hiro's PNGs.
    available = {p.name for p in pack.glob("*.png")}
    return {Path(name).stem for key, name in files.items()
            if (directory / f"{key}.png").is_file() or name in available}


def audit(assets, display=None, *, support_source=None):
    from agent.production.vision import card_icon_render
    from agent.route.chinai77_policy import IDOL

    data = read_master_tables("ProduceCard", "Tower", "ProduceDrink", "ProduceItem",
                              "SupportCard", "SupportCardLevelLimit", "IdolCard")
    names, forms = card_catalog(data["ProduceCard"], data["Tower"])
    root = hiro_runtime_root()
    packs = root / "assets/pack"
    visible = {row["id"] for row in data["ProduceCard"] if not row["libraryHidden"]}
    output = {"hiro": HIRO_REVISION, "master": HIRO_MASTER_REVISION, "required_keys": len(names),
              "families": len(set(names.values())), "visible_families": len(visible), "gkh": {}}
    for label, path in (("hiro_hand", packs / "card-index-v1/features.npz"),
                        ("hiro_grid", root / "resources/game_data/skill_card_indices/grid.npz")):
        with np.load(path, allow_pickle=False) as archive:
            output[label] = indexed_cards(names, archive["names"].tolist(), archive["rows"].tolist())
            output[label]["missing_visible"] = sorted(visible.intersection(output[label]["missing_families"]))
    classification = json.loads((assets / "data/skill_card_classification.json").read_bytes())["cards"]
    for label, relative in GALLERIES.items():
        path = assets / "resource/base/model" / relative
        enabled = enabled_ids(path, classification, masked=label == "masked")
        result = bound_cards(forms, classification, enabled)
        result["missing_visible"] = sorted(visible - result["by_family"].keys())
        output["gkh"][label] = result
    rendered = card_icon_render.templates()
    output["memory"] = rendered_coverage(names, visible, rendered, output["gkh"])
    output["readers"] = loaded_views(names, visible, rendered)
    support = support_coverage(packs / "support", data["SupportCard"], data["SupportCardLevelLimit"],
                               source=support_source)
    options = json.loads((assets / "tasks/produce.json").read_bytes())["option"]
    (plan,) = [row["planType"] for row in data["IdolCard"] if row["id"] == IDOL]
    support["hif11"] = rental_options(options["HIF 指定支援卡"]["cases"], data["SupportCard"], support["missing_ids"], plan)
    output["support"] = support
    if display:
        from tools.deployment.formation_art import gallery

        physical, _ = gallery(display, set(names))
        output["display_only"] = indexed_cards(names, list(physical), physical.values())
    drinks = packs / "icons/drink"
    output["hiro_drinks"] = icon_coverage(data["ProduceDrink"], {p.stem for p in drinks.glob("*.png")})
    output["gkh_drinks"] = icon_coverage(data["ProduceDrink"], _drink_keys(assets / "data/hif_drink_icons", drinks))
    for group, folder in (("hiro_items", packs / "icons/pitem"), ("gkh_items", assets / "data/hif_item_icons")):
        keys, sources = item_templates(folder, hud=group == "gkh_items")
        output[group] = {**icon_coverage(data["ProduceItem"], keys), "sources": sources}
    output["inconsistencies"] = inconsistencies(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--display", type=Path, help="Optional complete 72px formation display gallery")
    parser.add_argument("--support-source", type=Path, help="Original support PNG directory, compared in memory only")
    parser.add_argument("--check", action="store_true", help="Exit nonzero on unusable readers or inconsistent references")
    args = parser.parse_args()
    report = audit(args.assets, args.display, support_source=args.support_source)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and report["inconsistencies"]:
        raise SystemExit(1)
