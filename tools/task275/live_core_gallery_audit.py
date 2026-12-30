"""Compare gallery keys with the pinned exam tables offline.

Run with python -m tools.task275.live_core_gallery_audit --assets assets.
Only the exact master ID, art key and grade join a GKH reference to a card.
Repeat --support-source for separate original and supplemental support PNG
folders to compare all three views by key. The report does not enable or transfer any references.
Use --paired-candidate with a staged recognition inventory to also rebuild
skill and customization tables in a temporary folder, compare native rules,
check the four expanded galleries, and verify P-item text, artwork and
identities. Use --rules-node when the matching GKArenaTool runtime/node
is staged separately.
Use --previous with a saved JSON report to list per-reader ID changes.
This comparison never changes the current report's --check outcome.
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


def _visible_coverage(visible, loaded):
    # The gallery can legitimately contain hidden items and role variants.
    # Neither belongs in the numerator for the visible catalogue.
    missing = visible - loaded
    return {"visible": len(visible), "covered_visible": len(visible) - len(missing), "missing_visible": sorted(missing)}


def icon_coverage(rows, keys):
    missing = [row for row in rows if row["assetId"] not in keys]
    assets = {row["assetId"] for row in rows}
    return {
        "assets": len(assets),
        "covered": len(assets & keys),
        "extra": sorted(keys - assets),
        "missing": sorted(assets - keys),
        **_visible_coverage({row["assetId"] for row in rows if not row["libraryHidden"]}, keys),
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
    result.update(_visible_coverage(visible, {names[label] for label in labels if label in names}))
    # An embedding with the right identity does not supply a rendered icon.
    result["other_references"] = {
        key: [view for view, entries in bound.items() if key in entries["by_family"]]
        for key in result["missing_visible"]
    }
    return result


def loaded_views(names, visible, rendered):
    """Static labels survive an incompatible master pointer. Check real consumers too."""
    from agent.production.vision import deck, prebuilt_card_art

    roles = {key for key, wire in names.items() if wire in visible and deck.base_asset(key) != key}

    def summarize(view, *, by_base=False):
        labels, matrix = view if view is not None else ([], [])
        if len(labels) != len(matrix):
            raise ValueError("Loaded gallery has inconsistent labels")
        binding = {deck.base_asset(k): v for k, v in names.items()} if by_base else names
        families = {binding[key] for key in labels if key in binding}
        result = {"labels": len(labels), "families": len(families), **_visible_coverage(visible, families)}
        # The grid reader strips role suffixes before returning its labels.
        if not by_base:
            result["missing_role_keys"] = sorted(roles.difference(labels))
        return result

    views = {
        "hand": summarize(prebuilt_card_art.gray("hand")),
        "enchant": summarize(prebuilt_card_art.gray("enchant")),
        "memory_art": summarize(prebuilt_card_art.art()),
        "memory_rendered": summarize(rendered),
        "grid": summarize(deck._grid_art_index(), by_base=True),
    }
    # This is a second lookup after a missed exam cell, not a vote in the gray index.
    index = deck._exam_cell_index()
    if index is not None:
        sides, _ = index
        views["exam_cell_art"] = summarize((sides.names, sides.pixels))
    # Keep the reader gap visible. Explain a deliberate hold only if the
    # unframed reader actually decoded that same role, not just a filename.
    decoded = roles.difference(views["memory_art"]["missing_role_keys"])
    if decoded:
        paths = {p.stem: p.parent.name for p in prebuilt_card_art.extra_paths(unframed=True) if p.stem in decoded}
        for view, folder in (("memory_rendered", "skill_card_art_no_render"),
                             ("exam_cell_art", "skill_card_art_no_cell")):
            held = [key for key in views.get(view, {}).get("missing_role_keys", []) if paths.get(key) == folder]
            if held:
                views[view]["withheld_role_keys"] = held
    return views


def _coverage_sets(report):
    """Use consumer IDs, not totals. Don't treat absent checks in older reports as empty sets."""
    groups = {"support.missing_ids": set(report["support"]["missing_ids"])}
    for name, reader in report["readers"].items():
        for field in ("missing_visible", "missing_role_keys"):
            if field in reader:
                groups[f"readers.{name}.{field}"] = set(reader[field])
    for name, view in report["gkh"].items():
        groups[f"gkh.{name}.bindings"] = {(wire, key) for wire, keys in view["by_family"].items() for key in keys}
        groups[f"gkh.{name}.unbound"] = set(view["unbound"])
    for name in ("hiro_items", "gkh_items", "hiro_drinks", "gkh_drinks"):
        groups[name + ".missing_visible"] = set(report[name]["missing_visible"])
    if "paired" in report:
        paired = report["paired"]
        groups["item_text.missing_ids"] = set(paired["item_text"]["missing_ids"])
        if "formation_items" in paired:
            groups["formation_items.missing_visible_exam"] = set(paired["formation_items"]["missing_visible_exam"])
            groups["formation_items.unbound"] = set(paired["formation_items"]["unbound"])
        # Equal counts can hide a swapped grade, changed asset or new use
        # limit. A report predating the binding fields cannot compare them.
        for source, field in (("formation_items", "shared_bindings"), ("cultivation_items", "owned_counters")):
            if field in paired.get(source, {}):
                groups[f"{source}.{field}"] = {(key, *values) for key, values in paired[source][field].items()}
        review = paired["cultivation_items"]["review"]
        for name in ("missing_master", "master_only", "outside_active_inputs", "unresolved",
                     "text_identity_conflicts", "local_without_body",
                     "local_text_conflicts", "owned_counter_only", "no_fixed_counter", "multiple_schedules"):
            groups["cultivation_items." + name] = set(review.get(name, ()))
    return groups


def coverage_changes(previous, current):
    before, after = _coverage_sets(previous), _coverage_sets(current)
    changes = {}
    for key in sorted(before.keys() & after.keys()):
        if before[key] != after[key]:
            changes[key] = {"added": sorted(after[key] - before[key]), "removed": sorted(before[key] - after[key])}
    return {"changes": changes, "not_compared": sorted(before.keys() ^ after.keys())}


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
    if "paired" in report:
        failed.extend(_paired_conflicts(report["paired"]))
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

    if isinstance(folder, (list, tuple)):
        files = []
        for source in folder:
            images = sorted(source.glob("*.png"))
            if not images:
                raise ValueError(f"No support PNGs at {source}")
            files.extend(images)
    else:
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


def _rule_rows(mounted, rules):
    """Compare the same rule fields while preserving the two text representations."""
    results = {}
    for name, fields in (("ProduceCard", ("id", "upgradeCount")), ("ProduceCardCustomize", ("id", "customizeCount")),
                         ("ProduceCardGrowEffect", ("id",)), ("ProduceItem", ("id",))):
        def index(rows):
            by_key = {tuple(row[field] for field in fields): row for row in rows}
            if len(rows) != len(by_key):
                raise ValueError(f"Duplicate rule identity in {name}")
            return by_key

        here, there = index(mounted[name]), index(rules[name])
        changes = []
        separate = []
        common = here.keys() & there.keys()
        for key in sorted(here.keys() ^ there.keys()):
            side, row = ("mounted", here[key]) if key in here else ("rules", there[key])
            if name == "ProduceItem" and row.get("isExamEffect") is False:
                separate.append({"only_in": side, "id": row["id"], "asset": row.get("assetId"),
                                 "support": row.get("originSupportCardId")})
            else:
                changes.append({"key": key, "only_in": side})
        for key in sorted(common):
            a, b = here[key], there[key]
            different = []
            for field in sorted(a.keys() | b.keys()):
                # The engine projection omits the original paragraphs. The
                # separate text audit renders them from the mounted master.
                if field == "produceDescriptions" and field not in b:
                    continue
                x, y = a.get(field), b.get(field)
                if field == "rarity" and isinstance(x, str) and isinstance(y, str):
                    x, y = x.upper(), y.upper()
                if field not in a or field not in b or type(x) is not type(y) or x != y:
                    different.append(field)
            if different:
                changes.append({"key": key, "fields": different})
        results[name] = {"common": len(common), "conflicts": changes, "non_exam_only": separate}
    return results


def _paired_skills(assets, candidate, node, original):
    from tempfile import TemporaryDirectory

    from tools.sync_skill_card_catalog import sync

    catalog = candidate / "assets/arena-winrate/node_modules/gakumas-data/json"
    data = assets / "data"
    node = node or candidate / "assets/arena-gka/data/runtime/node"
    with TemporaryDirectory() as work:
        csv, options = Path(work) / "skill_cards.csv", Path(work) / "customizations.json"
        rules, current = sync(data, catalog, csv, node=node, options_output=options)
        stale = [p.name for p in (csv, options) if p.read_text("utf-8-sig") != (data / p.name).read_text("utf-8-sig")]
        option_count = len(json.loads(options.read_bytes()))
    forms = json.loads((candidate / "data/skill_card_classification.json").read_bytes())["cards"]
    local = json.loads((data / "skill_card_classification.json").read_bytes())["cards"]
    expected = {str(row["business_id"]) for row in current}
    indexed = {str(row["business_id"]): row for row in forms}
    if len(indexed) != len(forms):
        raise ValueError("Duplicate skill classification")
    fields = ("business_id", "internal_id", "asset_id", "upgraded", "name", "plan")
    changed = {key for key, row in indexed.items() if row.get("internal_id") or row.get("asset_id")} ^ expected
    changed.update(indexed.keys() ^ {str(row["business_id"]) for row in local})
    for row in local:
        cid = str(row["business_id"])
        other = indexed.get(cid, {})
        if any(type(row.get(k)) is not type(other.get(k)) or row.get(k) != other.get(k) for k in fields):
            changed.add(cid)
    views = {}
    for key, relative in GALLERIES.items():
        incoming = enabled_ids(candidate / "resource/base/model" / relative, forms, masked=key == "masked")
        active = {cid for ids in original[key]["by_family"].values() for cid in ids}
        views[key] = {"incoming_difference": sorted(expected ^ incoming),
                      "mounted_difference": sorted(expected ^ active), "unbound": original[key]["unbound"]}
    result = {"enabled": len(expected), "disabled": len(local) - len(expected),
              "customizations": option_count, "stale_files": stale,
              "changed_ids": sorted(changed), "views": views}
    return rules["tables"], result


def _formation_items(assets, rows):
    """The formation slot reader can use additional artwork absent from the HUD."""
    from agent.live_decision import idol_road_formation as formation
    from agent.live_decision.high_score.contracts import PlanType

    directory = assets / "data/hif_item_icons"
    library, _, _ = formation._formation_memory_icon_library(directory, 44)
    loaded = set(library.keys)
    extra, images = formation._arena_memory_items(directory)
    aliases = {plan.value.lower(): formation._arena_memory_aliases(directory, plan)[1] for plan in PlanType}
    master = {row["id"]: row for row in rows}
    unbound = []
    bindings = {}
    for row in extra:
        key, wire, art = str(row["business_id"]), row["official_id"], row["asset_name"]
        targets = aliases.values() if row["plan"] == "free" else (aliases.get(row["plan"], {}),)
        official = master.get(wire, {})
        if (art not in loaded or art not in images or official.get("assetId") != art
                or official.get("isUpgraded") is not row["upgraded"]
                or any(mapping.get(key) != wire for mapping in targets)):
            unbound.append(key)
        else:
            bindings[key] = [wire, art, row["plan"], row["upgraded"]]
    return {**icon_coverage(rows, loaded), "loaded": len(loaded), "shared_art": sorted(images.keys() & loaded),
            "shared_forms": len(extra), "shared_bindings": bindings, "unbound": sorted(unbound)}


def _paired(assets, candidate, node, original):
    from tools.audit_p_item_text import audit_p_item_text
    from tools.task275_item_coverage import build_recognition_asset_report
    from tools.audit_card_gallery_views import audit_card_gallery_views
    from tools.audit_cultivation_p_items import audit as cultivation_items

    tables, skills = _paired_skills(assets, candidate, node, original)
    data = read_master_tables("ProduceCard", "ProduceCardCustomize", "ProduceCardGrowEffect", "ProduceItem",
                              "ProduceDescriptionLabel", "ProduceDescriptionSwap", "IdolCard", "SupportCard")
    rules = _rule_rows(data, tables)
    text = audit_p_item_text(candidate, assets, native_tables=data)
    items = build_recognition_asset_report(p_items_path=assets / "data/p_items.csv",
                                           asset_root=candidate / "resource/base/model/embedding/p_item_reference")
    # Paths differ between inline and compact inventories even for identical data.
    legacy = {key: value for key, value in items.items() if key not in ("manifest", "gallery")}
    return {"skills": skills, "rules": rules, "item_text": text, "legacy_items": legacy,
            "gallery_views": audit_card_gallery_views(assets.resolve(), candidate.resolve()),
            "formation_items": _formation_items(assets.resolve(), data["ProduceItem"]),
            "cultivation_items": cultivation_items(assets.resolve())}


def _paired_conflicts(paired):
    skills = paired["skills"]
    failures = ["paired.rules." + table for table, result in paired["rules"].items() if result["conflicts"]]
    failures.extend("paired." + path for path in skills["stale_files"])
    if skills["changed_ids"]:
        failures.append("paired.skill_identity")
    for key, views in skills["views"].items():
        if any(views.values()):
            failures.append("paired.gallery." + key)
    if paired["item_text"]["status"] != "PASS":
        failures.append("paired.item_text")
    if paired["gallery_views"]["status"] != "PASS":
        failures.append("paired.gallery_views")
    if paired["formation_items"]["unbound"]:
        failures.append("paired.formation_items.unbound")
    # Body-text exceptions in the frozen CSV remain visible in the
    # cultivation report. Only the reader's actual errors fail this check.
    for reason in ("unresolved", "text_identity_conflicts"):
        if paired["cultivation_items"]["counts"].get(reason):
            failures.append("paired.cultivation_items." + reason)
    return failures


def audit(assets, display=None, *, support_source=None, candidate=None, rules_node=None):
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
    if candidate is not None:
        output["paired"] = _paired(assets, candidate, rules_node, output["gkh"])
    output["inconsistencies"] = inconsistencies(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--display", type=Path, help="Optional complete 72px formation display gallery")
    parser.add_argument("--support-source", type=Path, action="append",
                        help="Original support PNG directory, repeat for supplemental art")
    parser.add_argument("--check", action="store_true", help="Exit nonzero on unusable readers or inconsistent references")
    parser.add_argument("--paired-candidate", type=Path, help="Matching staged GKH recognition inventory")
    parser.add_argument("--rules-node", type=Path, help="Optional separate GKArenaTool data/runtime/node directory")
    parser.add_argument("--previous", type=Path, help="Compare IDs with a previous JSON report from this tool")
    args = parser.parse_args()
    if args.rules_node and not args.paired_candidate:
        parser.error("--rules-node requires --paired-candidate")
    report = audit(args.assets, args.display, support_source=args.support_source,
                   candidate=args.paired_candidate, rules_node=args.rules_node)
    if args.previous:
        report["coverage_changes"] = coverage_changes(json.loads(args.previous.read_bytes()), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and report["inconsistencies"]:
        raise SystemExit(1)
