"""Offline checks on controlled catalogs assembled from the checked-in P-item assets."""

import json
import shutil
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tools.audit_p_item_text import main, audit_p_item_text
from tools.deployment.p_item_text_coverage import CATALOG_PATH, REFERENCE_PATH, CLASSIFICATION_PATH
from agent.arena_winrate.p_item_text_reference import reference_coverage

ASSETS = Path(__file__).resolve().parents[1] / "assets"
MODEL = Path("resource/base/model/embedding/p_item_reference")
ENGINE = Path("assets/arena-winrate")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def get(root, path):
    return json.loads((root / path).read_bytes())


def by_id(rows, key="id"):
    return {row[key]: row for row in rows}


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "inventory"
    reference = get(ASSETS, REFERENCE_PATH)
    classification = get(ASSETS, CLASSIFICATION_PATH)
    rows = by_id(reference["rows"])
    # The repository does not ship the engine. Build test-only rows from the
    # existing bindings and the frozen catalog fields for other inventory.
    items = []
    for entry in classification["items"]:
        source = entry["source"]
        number = entry["business_id"]
        if number in rows:
            items.append(rows[number]["active"])
        else:
            items.append(dict(
                id=number, name=entry["name"], upgraded=entry["upgraded"], rarity=source["catalog_rarity"],
                plan=source["catalog_plan"], mode=source["catalog_mode"], sourceType=source["catalog_source_type"],
                pIdolId=source["catalog_p_idol_id"], effects="",
            ))
    write(root / CATALOG_PATH, items)
    write(root / ENGINE / "manifest.json", {})
    write(root / REFERENCE_PATH, reference)
    write(root / CLASSIFICATION_PATH, classification)
    shutil.copytree(ASSETS / MODEL, root / MODEL)
    blank = classification["temporary_missing_references"]["placeholder_image"]
    shutil.copyfile(ASSETS / blank, root / blank)
    return root


def test_approved_images_and_split_teacher_charm_are_not_ambiguous_errors(package):
    before = {p: p.stat().st_mtime_ns for p in package.rglob("*") if p.is_file()}
    result = audit_p_item_text(package, ASSETS)
    assert result["status"] == "PASS", result
    assert result["bound_count"] == result["image_count"] == len(get(package, REFERENCE_PATH)["rows"])
    assert result["disabled_image_ids"] == result["missing_ids"]
    assert not result["native_checked"]
    assert result["other_image_count"] > 0
    assert before == {p: p.stat().st_mtime_ns for p in package.rglob("*") if p.is_file()}


@pytest.mark.parametrize("field", ["paragraphs", "name", "source_id"])
def test_same_revision_and_active_binding_do_not_authorize_a_different_body(package, field):
    ref = get(package, REFERENCE_PATH)
    rows = by_id(ref["rows"])
    rows[536][field] = rows[537][field]
    assert reference_coverage(ref, get(package, CATALOG_PATH))["binding_mismatch_ids"] == []
    write(package / REFERENCE_PATH, ref)
    assert audit_p_item_text(package, ASSETS)["issues"][field] == [536]


@pytest.mark.parametrize("number,field,value,issue", [
    (536, "paired_business_id", 535, "upgrade_pair"),
    (536, "reference_available", False, "image_eligibility"),
    (406, "plan", "logic", "classification_identity"),
    (537, "official.isUpgraded", False, "text_identity"),
    (537, "official.assetId", "img_general_pitem_3-335", "reviewed_source"),
    (174, "official.name", "アイドルパワー測定器", "text_identity"),
])
def test_crossed_artwork_grade_alias_and_plan(package, number, field, value, issue):
    index = get(package, CLASSIFICATION_PATH)
    entry = by_id(index["items"], "business_id")[number]
    if field.startswith("official."):
        entry = entry["source"]["official"]
        field = field.split(".")[1]
    assert entry[field] != value
    entry[field] = value
    write(package / CLASSIFICATION_PATH, index)
    assert audit_p_item_text(package, ASSETS)["issues"][issue] == [number]


def test_component_overriding_package_text_cannot_reuse_a_revision(package):
    ref = get(package, REFERENCE_PATH)
    target = package / ENGINE / "p_item_detail_text.json"
    write(package / ENGINE / "manifest.json", {"p_item_text_reference": {"path": target.name, "revision": ref["revision"]}})
    write(target, ref)
    assert audit_p_item_text(package, ASSETS)["status"] == "PASS"
    by_id(ref["rows"])[7]["paragraphs"] = ["スコア+9"]
    write(target, ref)
    assert audit_p_item_text(package, ASSETS)["issues"] == {"component_paragraphs": [7]}


def test_same_ids_with_swapped_images_are_not_equivalent(package):
    path = package / MODEL / "manifest.json"
    manifest = json.loads(path.read_bytes())
    gallery = path.parent / manifest["reference_gallery"]["path"]
    with np.load(gallery, allow_pickle=False) as reader:
        values = dict(reader)
    ids = values["p_item_ids"]
    i, j = (ids.tolist().index(n) for n in (536, 537))
    ids[i], ids[j] = ids[j], ids[i]
    np.savez(gallery, **values)
    manifest["reference_gallery"]["sha256"] = hashlib.sha256(gallery.read_bytes()).hexdigest().upper()
    write(path, manifest)
    assert audit_p_item_text(package, ASSETS)["issues"]["reviewed_image"] == [536, 537]


def test_native_audition_literal_catches_an_error_already_in_both_copies(package, capsys):
    # Local, deliberately small native fixture. Only the teacher charm and its
    # three plans have a source here. They share an identity, not a plan.
    ref = get(package, REFERENCE_PATH)
    entry = by_id(get(package, CLASSIFICATION_PATH)["items"], "business_id")[406]
    native = deepcopy(entry["source"]["official"])
    rows = by_id(ref["rows"])
    first, last = rows[406]["paragraphs"]
    native["produceDescriptions"] = [
        {"text": first + "\n"},
        {"text": "元の説明", "produceDescriptionSwapId": "fixture"},
    ]
    tables = {
        "ProduceItem": [native],
        "ProduceDescriptionSwap": [
            {"id": "fixture", "swapType": "ProduceDescriptionSwapType_Lesson", "text": "別の説明"},
            {"id": "fixture", "swapType": "ProduceDescriptionSwapType_Audition", "text": last},
        ],
    }
    rows[406]["paragraphs"] = [first, "別の説明"]
    write(package / REFERENCE_PATH, ref)
    source = package / "master.json"
    write(source, tables)
    assert main([str(package), "--approved-assets", str(package), "--native-tables", str(source)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["issues"]["native_paragraphs"] == [406]
    assert not {406, 407, 408}.intersection(report["issues"]["native_source_missing_or_ambiguous"])


def test_blank_engine_effects_are_reported_separately_from_body_coverage(package):
    ref, catalog = get(package, REFERENCE_PATH), get(package, CATALOG_PATH)
    for number in (530, 534, 536):
        by_id(catalog)[number]["effects"] = ""
    write(package / CATALOG_PATH, catalog)
    mixed = audit_p_item_text(package, ASSETS)
    assert mixed["issues"]["catalog_binding"] == [530, 534, 536]
    assert mixed["bound_count"] == len(ref["rows"]) - 3
    for number in (530, 534, 536):
        by_id(ref["rows"])[number]["active"]["effects"] = ""
    write(package / REFERENCE_PATH, ref)
    legacy = audit_p_item_text(package, package)
    assert legacy["status"] == "PASS"
    assert legacy["bound_count"] == len(ref["rows"])
    assert set(legacy["empty_effect_ids"]) >= {530, 534, 536}


def test_verified_detail_only_reference_never_enables_the_placeholder_image(package):
    ref, items = get(package, REFERENCE_PATH), by_id(get(package, CATALOG_PATH))
    disabled = get(package, CLASSIFICATION_PATH)["temporary_missing_references"]["business_ids"]
    number = next(i for i in disabled if items[i]["upgraded"])
    items[number]["effects"] = "at:startOfStage { genki+=1 }"
    write(package / CATALOG_PATH, list(items.values()))
    ref["rows"].append({
        "id": number, "active": items[number], "source_id": "fixture-detail-only",
        "name": items[number]["name"], "paragraphs": ["元気+1"],
    })
    write(package / REFERENCE_PATH, ref)
    assert audit_p_item_text(package, ASSETS)["issues"]["extra_text"] == [number]
    approved = audit_p_item_text(package, package)
    assert approved["status"] == "PASS" and approved["text_only_ids"] == [number]
    assert number in approved["disabled_image_ids"] and number not in approved["missing_ids"]


def test_boolean_grade_cannot_be_replaced_with_zero(package):
    ref = get(package, REFERENCE_PATH)
    by_id(ref["rows"])[536]["active"]["upgraded"] = 0
    write(package / REFERENCE_PATH, ref)
    assert audit_p_item_text(package, ASSETS)["issues"]["catalog_binding"] == [536]


def test_switching_an_inherited_pair_to_production_only_is_visible(package):
    items = get(package, CATALOG_PATH)
    for number in (536, 537):
        by_id(items)[number]["mode"] = "produce"
    write(package / CATALOG_PATH, items)
    assert audit_p_item_text(package, ASSETS)["issues"]["out_of_scope"] == [536, 537]
