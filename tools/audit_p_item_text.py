"""Read-only P-item audit for a composed package or a gallery inventory.

Run from the repository with python -B -m tools.audit_p_item_text INVENTORY.
Use the checked-out readers, never Python from the input package. The ordinary
release gate, the recognition paths and their coverage policy remain independent.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np

from agent.arena_winrate import p_item_text_reference as text
from tools.calibrated_p_item_reference import pair_upgraded_p_items
from agent.p_item_recognition.reference import PItemReferenceError, PItemRenderedReferenceGallery
from tools.deployment.p_item_text_coverage import (
    CATALOG_PATH,
    REFERENCE_PATH,
    CLASSIFICATION_PATH,
    _candidate_file,
    _validated_temporary_missing_ids,
)
from agent.arena_winrate._p_item_eligibility import _source_matches
from agent.arena_winrate.p_item_text_component import REFERENCE_FILENAME, load_reference

_GALLERY = Path("resource/base/model/embedding/p_item_reference")
_ENGINE = Path("assets/arena-winrate")


def _read(root: Path, name: str | Path):
    return json.loads(_candidate_file(root, str(name)).read_bytes())


def _images(root: Path) -> dict[int, np.ndarray]:
    manifest = _read(root, _GALLERY / "manifest.json")
    _candidate_file(root, str(_GALLERY / manifest["reference_gallery"]["path"]))
    gallery = PItemRenderedReferenceGallery.load(root / _GALLERY)
    return dict(zip(gallery.p_item_ids, gallery.rendered_bgr, strict=True))


def _indexed(rows, key="id"):
    index = text.unique_rows(rows, key)
    if any(type(number) is not int or number < 1 for number in index):
        raise ValueError(f"invalid {key}")
    return index


def _same_identity(left, right):
    # JSON false and 0 compare equal in Python, but only one is a valid grade.
    return (text._binding_matches(left, right) and type(left.get("id")) is type(right.get("id")) is int
            and type(left.get("upgraded")) is type(right.get("upgraded")) is bool
            and type(left.get("pIdolId")) is type(right.get("pIdolId")))


def _same_source(left, right):
    keys = ("id", "assetId", "name", "planType", "isUpgraded", "isExamEffect", "rarity", "originIdolCardId", "originSupportCardId")
    return bool(left and right and all(
        type(left.get(field)) is type(right.get(field)) and left.get(field) == right.get(field) for field in keys
    ))


def _check_native(tables, items, references, classes, issues):
    """Recreate the literal exam UI text without interpreting the simulator DSL."""
    def group(table, *fields):
        return text._group(text._table(tables, table), fields)

    sources = group("ProduceItem", "id")
    labels = {key[0]: rows for key, rows in group("ProduceDescriptionLabel", "id").items()}
    swaps = group("ProduceDescriptionSwap", "id", "swapType")
    idols, supports = group("IdolCard", "id"), group("SupportCard", "id")
    for number, row in references.items():
        matches = sources.get((row.get("source_id"),), ())
        if len(matches) != 1:
            issues["native_source_missing_or_ambiguous"].add(number)
            continue
        native = matches[0]
        try:
            text._validate_source(items[number], native, idols, supports)
            official = classes[number]["source"].get("official")
            if (native["name"] != row["name"]
                    or text._mapped_name(items[number]) != text.normalize(native["name"]).removesuffix("+")
                    or (official and not _same_source(official, native))):
                issues["native_identity"].add(number)
            if text.render_paragraphs(native, labels, swaps) != row["paragraphs"]:
                issues["native_paragraphs"].add(number)
        except (ValueError, KeyError, TypeError):
            issues["native_render_or_identity"].add(number)


def _compare_text(current, approved, issues, prefix=""):
    # Keep source ID, literal title and ordered paragraphs independent of the
    # embedded RIS binding. A nonempty body can still belong to the other grade.
    rows, frozen = _indexed(current["rows"]), _indexed(approved["rows"])
    if current["revision"] != approved["revision"]:
        issues[prefix + "revision"].add(current["revision"])
    for number in rows.keys() ^ frozen.keys():
        issues[prefix + ("extra_text" if number in rows else "missing_text")].add(number)
    for number in rows.keys() & frozen.keys():
        for key in ("name", "source_id", "paragraphs"):
            if rows[number].get(key) != frozen[number].get(key):
                issues[prefix + key].add(number)
        if not _same_identity(rows[number]["active"], frozen[number]["active"]):
            issues[prefix + "active_binding"].add(number)
    return rows


def _check_engine_copy(root, current, issues):
    # GK and non-arena readers can see the package file while an independently
    # bound RIS component gets its own text file. Never compare just revisions.
    manifest = _read(root, _ENGINE / "manifest.json")
    declaration = manifest.get("p_item_text_reference")
    if declaration is None:
        return
    if not isinstance(declaration, dict) or declaration.get("path") != REFERENCE_FILENAME:
        raise ValueError("invalid component text declaration")
    bound = load_reference(_candidate_file(root, str(_ENGINE / REFERENCE_FILENAME)))
    if declaration.get("revision") != bound["revision"]:
        raise ValueError("component text revision mismatch")
    _compare_text(bound, current, issues, "component_")


def audit_p_item_text(candidate: Path, approved_assets: Path, *, native_tables: dict | None = None) -> dict:
    """Compare exact source rows, artwork and arena eligibility without publishing changes."""
    root, approved = candidate.resolve(), approved_assets.resolve()
    raw_catalog = _read(root, CATALOG_PATH)
    items = _indexed(raw_catalog)
    reference = load_reference(_candidate_file(root, REFERENCE_PATH))
    frozen = load_reference(_candidate_file(approved, REFERENCE_PATH))
    classification = _read(root, CLASSIFICATION_PATH)
    classes = _indexed(classification["items"], "business_id")
    reviewed = _indexed(_read(approved, CLASSIFICATION_PATH)["items"], "business_id")
    images, originals = _images(root), _images(approved)
    disabled = _validated_temporary_missing_ids(root, _candidate_file(root, CATALOG_PATH))
    coverage = text.reference_coverage(reference, raw_catalog)
    required = {i for i, row in items.items() if row.get("mode") == "stage" and row.get("sourceType") in ("pIdol", "support")}
    pairs = pair_upgraded_p_items(raw_catalog, sorted(required))
    pairs.update({base: plus for plus, base in pairs.items()})
    issues = defaultdict(set)
    rows = _compare_text(reference, frozen, issues)
    _check_engine_copy(root, reference, issues)
    issues["missing_text"].update(set(coverage["missing_ids"]) - disabled)
    issues["catalog_binding"].update(coverage["binding_mismatch_ids"])

    for number, item in items.items():
        if number in rows and number not in required:
            issues["out_of_scope"].add(number)
        if item.get("sourceType") == "tops":
            entry = classes.get(number, {})
            if (number in rows or number in images or entry.get("kind") != "other"
                    or entry.get("reference_available") is not False):
                issues["event_item"].add(number)
    for number in sorted(required):
        item, entry = items[number], classes.get(number)
        if not entry or number not in reviewed:
            issues["classification_missing"].add(number)
            continue
        expect_image = number not in disabled
        if entry.get("reference_available") is not expect_image or (number in images) != expect_image:
            issues["image_eligibility"].add(number)
        if expect_image and (number not in originals or not np.array_equal(images.get(number), originals[number])):
            issues["reviewed_image"].add(number)
        kind = "p_idol" if item["sourceType"] == "pIdol" else "support_inheritable"
        if (entry.get("kind") != kind or entry.get("plan") != item["plan"]
                or entry.get("upgraded") is not item["upgraded"] or not _source_matches(item, entry)):
            issues["classification_identity"].add(number)
        if entry.get("paired_business_id") != pairs.get(number):
            issues["upgrade_pair"].add(number)
        if number not in rows:
            continue
        row = rows[number]
        if not _same_identity(row["active"], item):
            issues["catalog_binding"].add(number)
        source = entry["source"]
        official = source.get("official")
        # Previously verified detail-only entries remain usable without a gallery
        # match. An image exemption alone is never a text or identity approval.
        if number in disabled and official is None:
            continue
        original = reviewed[number]["source"]
        if (not _same_source(official, original.get("official"))
                or source.get("official_mapping") != original.get("official_mapping")):
            issues["reviewed_source"].add(number)
        if (not official or row.get("source_id") != official.get("id") or row["name"] != official.get("name")
                or official.get("isUpgraded") is not item["upgraded"]):
            issues["text_identity"].add(number)
    if native_tables is not None:
        _check_native(native_tables, items, {i: rows[i] for i in required & rows.keys()}, classes, issues)
    problems = {name: sorted(ids) for name, ids in sorted(issues.items()) if ids}
    return {
        "status": "REVIEW" if problems else "PASS",
        "revision": reference["revision"],
        "approved_revision": frozen["revision"],
        "native_checked": native_tables is not None,
        "required_count": len(required),
        "reference_count": len(required & rows.keys()),
        "bound_count": len(required - set(coverage["missing_ids"]) - issues["catalog_binding"]),
        "image_count": len(required & images.keys()),
        "other_image_count": len(images.keys() - required),
        "missing_ids": coverage["missing_ids"],
        "disabled_image_ids": sorted(disabled),
        "text_only_ids": sorted(disabled & rows.keys()),
        # Effect availability is distinct from title and body coverage on legacy engines.
        "empty_effect_ids": sorted(i for i in required if not str(items[i].get("effects") or "").strip()),
        "issues": problems,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="composed client or inventory root containing data, resource and assets")
    parser.add_argument("--approved-assets", type=Path, default=Path(__file__).resolve().parents[1] / "assets",
                        help="independent reviewed assets tree containing data and resource")
    parser.add_argument("--native-tables", type=Path, help="optional decoded native JSON tables accepted by compile_reference")
    args = parser.parse_args(argv)
    try:
        native = None if args.native_tables is None else json.loads(args.native_tables.read_bytes())
        if args.native_tables is not None and not isinstance(native, dict):
            raise ValueError("native tables must be an object")
        result = audit_p_item_text(args.candidate, args.approved_assets, native_tables=native)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, PItemReferenceError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
