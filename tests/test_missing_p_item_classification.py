from __future__ import annotations

import io
import sys
import json
import importlib.util
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("append_missing_p_item_classification", ROOT / "tools/p-item-embedding/append_missing_p_item_classification.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return path


def catalog_item(bid, name, upgraded, *, owner=1, plan="free"):
    return dict(id=bid, name=name, upgraded=upgraded, plan=plan, mode="stage", sourceType="pIdol",
                pIdolId=owner, rarity="SSR", welfare=False, effects="unchanged gameplay data")


def source_fields(item):
    return dict(catalog_plan=item["plan"], catalog_mode=item["mode"], catalog_source_type=item["sourceType"],
                catalog_p_idol_id=item["pIdolId"] or None, catalog_rarity=item["rarity"], catalog_welfare=item["welfare"])


@pytest.fixture
def inputs(tmp_path):
    accepted = [catalog_item(1, "既存", False), catalog_item(2, "既存+", True)]
    current = accepted + [catalog_item(3, "将来", False, owner=17, plan="logic"), catalog_item(4, "将来+", True, owner=17, plan="logic")]
    accepted_path = write(tmp_path / "accepted.json", accepted)
    current_path = write(tmp_path / "current.json", current)
    gallery_root = tmp_path / "gallery"
    gallery_root.mkdir()
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (25, 60, 90)).save(buffer, format="PNG")
    encoded = buffer.getvalue()
    np.savez_compressed(gallery_root / "gallery.npz", p_item_ids=np.array([1, 2], dtype=np.int32),
                        png_bytes=np.frombuffer(encoded * 2, dtype=np.uint8), png_offsets=np.array([0, len(encoded), len(encoded) * 2], dtype=np.int64))
    manifest_path = write(gallery_root / "manifest.json", {
        "schema_version": 1, "recognizer": "p_item_rendered_reference_v1",
        "source": {"business_id_count": 2, "business_ids": [1, 2], "accepted_provenance": {"unmodified": True}},
        "reference_gallery": {"path": "gallery.npz", "sha256": BUILDER.digest(gallery_root / "gallery.npz"), "business_id_count": 2},
    })
    items = [{"business_id": item["id"], "name": item["name"], "upgraded": item["upgraded"], "plan": "free", "kind": "p_idol",
              "paired_business_id": 2 if item["id"] == 1 else 1, "reference_available": True,
              "source": {**source_fields(item), "official": {"id": f"known-{item['id']}", "assetId": "known-art"},
                         "official_mapping": "unique_normalized_name", "accepted_note": {"keep": [1, 2]}}} for item in accepted]
    facets = {"plan": dict(free="共通", sense="センス", logic="ロジック", anomaly="アノマリー"),
              "kind": dict(p_idol="P 偶像固有", support_inheritable="可继承支援卡道具", support_non_inheritable="不可继承支援卡道具", other="其他")}
    indexes = {facet: {value: [row["business_id"] for row in items if row[facet] == value] for value in values} for facet, values in facets.items()}
    classification = {
        "schema_version": 1, "revision": "accepted", "status": "OFFLINE_VALIDATED", "classification_rule": "p_item_plan_and_four_kinds_v1",
        "runtime_filtering_enabled": False, "sources": {"catalog": {"revision": "b" * 40, "p_items_sha256": BUILDER.digest(accepted_path)}, "official_master": {"untouched": [1, 2]}},
        "facets": facets, "items": items, "indexes": indexes,
        "counts": {facet: {value: len(ids) for value, ids in groups.items()} for facet, groups in indexes.items()}, "official_unmapped_business_ids": [],
        "gallery_coverage": {"component": "p_item_reference", "join_key": "business_id", "business_id_count": 2,
                             "manifest_sha256": BUILDER.digest(manifest_path), "gallery_sha256": BUILDER.digest(gallery_root / "gallery.npz"), "without_reference_business_ids": []},
    }
    classification_path = write(tmp_path / "classification.json", classification)
    return dict(catalog=current_path, accepted_catalog=accepted_path, classification=classification_path, gallery_root=gallery_root,
                output=tmp_path / "candidate/classification.json", placeholder_output=tmp_path / "candidate/p_item_missing-reference.png", catalog_revision="a" * 40)


def change_catalog(inputs, change):
    rows = BUILDER.read(inputs["catalog"])
    change(rows)
    write(inputs["catalog"], rows)


def test_append_preserves_objects_sources_gallery_and_builds_only_blank_display_asset(inputs):
    old = deepcopy(BUILDER.read(inputs["classification"]))
    gallery_before = {path.name: path.read_bytes() for path in inputs["gallery_root"].iterdir()}
    result = BUILDER.build(**inputs)
    assert result["items"][:2] == old["items"]
    assert {key: value for key, value in result["sources"].items() if key != "temporary_placeholder_catalog"} == old["sources"]
    assert result["sources"]["temporary_placeholder_catalog"]["revision"] == "a" * 40
    assert result["sources"]["temporary_placeholder_catalog"]["sha256"] == BUILDER.digest(inputs["catalog"])
    assert result["temporary_missing_references"] == {
        "rule_version": BUILDER.RULE, "business_ids": [3, 4], "placeholder_image": "resource/base/model/embedding/p_item_missing-reference.png",
        "reference_enabled": False, "status": BUILDER.STATUS,
    }
    assert result["gallery_coverage"] == {**old["gallery_coverage"], "without_reference_business_ids": [3, 4]}
    assert result["official_unmapped_business_ids"] == [3, 4]
    assert result["counts"]["kind"]["p_idol"] == 4
    assert result["indexes"]["plan"]["logic"] == [3, 4]
    assert result["runtime_filtering_enabled"] is False
    for row, partner in zip(result["items"][2:], [4, 3], strict=True):
        assert row["paired_business_id"] == partner
        assert row["kind"] == "p_idol" and row["plan"] == "logic"
        assert row["reference_available"] is False
        assert row["source"]["official"] is None
        assert row["source"]["official_mapping"] == "catalog_only_temporary_missing_reference"
        assert row["source"]["temporary_missing_reference"] == {
            "rule_version": BUILDER.RULE, "reference_enabled": False, "reason": "VERIFIED_IDENTITY_AND_UI_PENDING",
        }
        assert row["source"]["catalog_p_idol_id"] == 17
        assert "joint_identity" not in row["source"]
    with Image.open(inputs["placeholder_output"]) as image:
        assert image.format == "PNG" and image.mode == "RGB" and image.size == (64, 64)
        assert np.all(np.asarray(image) == 255)
        assert not image.info and not image.getexif()
    assert {path.name: path.read_bytes() for path in inputs["gallery_root"].iterdir()} == gallery_before
    assert BUILDER.read(inputs["classification"]) == old
    assert BUILDER.read(inputs["output"]) == result


def test_cultivation_only_support_gaps_do_not_get_arena_placeholders(inputs):
    def insert_cultivation_rows(rows):
        for row in rows[2:]:
            row["id"] += 2
        rows[2:2] = [
            dict(catalog_item(bid, name, False, owner=""), mode="produce", sourceType="support")
            for bid, name in ((3, "育成専用甲"), (4, "育成専用乙"))
        ]

    change_catalog(inputs, insert_cultivation_rows)
    result = BUILDER.build(**inputs)
    assert [row["business_id"] for row in result["items"]] == [1, 2, 5, 6]
    assert [row["paired_business_id"] for row in result["items"][-2:]] == [6, 5]
    assert result["temporary_missing_references"]["business_ids"] == [5, 6]
    assert result["gallery_coverage"]["without_reference_business_ids"] == [5, 6]


@pytest.mark.parametrize("omitted_mode", ["produce", "stage"])
def test_sparse_accepted_parent_allows_only_cultivation_support_omissions(inputs, omitted_mode):
    accepted = BUILDER.read(inputs["accepted_catalog"])
    later_pair = [catalog_item(4, "既存別", False), catalog_item(5, "既存別+", True)]
    omitted = dict(catalog_item(3, "育成専用", False, owner=""), mode=omitted_mode, sourceType="support")
    current = accepted + [omitted] + later_pair + [catalog_item(6, "将来", False), catalog_item(7, "将来+", True)]
    write(inputs["accepted_catalog"], accepted + later_pair)
    write(inputs["catalog"], current)
    classification = BUILDER.read(inputs["classification"])
    classification["sources"]["catalog"]["p_items_sha256"] = BUILDER.digest(inputs["accepted_catalog"])
    classification["items"] += [
        {"business_id": item["id"], "name": item["name"], "upgraded": item["upgraded"],
         "paired_business_id": partner, "plan": "free", "kind": "p_idol", "reference_available": False,
         "source": {**source_fields(item), "official": None}}
        for item, partner in zip(later_pair, (5, 4), strict=True)
    ]
    write(inputs["classification"], classification)

    if omitted_mode == "stage":
        with pytest.raises(ValueError, match="omits a non-cultivation-support item"):
            BUILDER.build(**inputs)
        assert not inputs["output"].exists() and not inputs["placeholder_output"].exists()
    else:
        result = BUILDER.build(**inputs)
        assert result["items"][:-2] == classification["items"]
        assert [row["business_id"] for row in result["items"]] == [1, 2, 4, 5, 6, 7]
        assert result["temporary_missing_references"]["business_ids"] == [6, 7]


def test_output_is_deterministic_and_does_not_encode_or_append_npz(inputs, monkeypatch):
    engine = Mock()
    engine.InferenceSession.side_effect = AssertionError("blank image must not enter an encoder")
    monkeypatch.setitem(sys.modules, "onnxruntime", engine)
    monkeypatch.setattr(np, "savez_compressed", lambda *a, **kw: pytest.fail("recognition gallery must not be written"))
    BUILDER.build(**inputs)
    second = {**inputs, "output": inputs["output"].with_name("second.json"), "placeholder_output": inputs["placeholder_output"].with_name("second.png")}
    BUILDER.build(**second)
    assert inputs["output"].read_bytes() == second["output"].read_bytes()
    assert inputs["placeholder_output"].read_bytes() == second["placeholder_output"].read_bytes()
    engine.InferenceSession.assert_not_called()
    with np.load(inputs["gallery_root"] / "gallery.npz", allow_pickle=False) as arrays:
        assert arrays["p_item_ids"].tolist() == [1, 2]
        assert "reference_enabled" not in arrays.files


def test_cli_uses_generic_catalog_flags(inputs, monkeypatch, capsys):
    argv = ["append_missing_p_item_classification.py"]
    for key, value in inputs.items():
        argv.extend(("--" + key.replace("_", "-"), str(value)))
    monkeypatch.setattr(sys, "argv", argv)
    BUILDER.main()
    result = json.loads(capsys.readouterr().out)
    assert result["missing_business_ids"] == [3, 4]
    assert result["active_references"] == 2
    assert inputs["output"].is_file() and inputs["placeholder_output"].is_file()


@pytest.mark.parametrize("change,message", [
    (lambda r: r[0].update(effects="changed"), "accepted catalog history changed"),
    (lambda r: r[-1].update(id=3), "contiguous and ordered"),
    (lambda r: r[-1].update(id=5), "contiguous and ordered"),
    (lambda r: r[-1].update(upgraded=False), "pair state order"),
    (lambda r: r[-1].update(name="wrong+"), "pair name"),
    (lambda r: r[-1].update(pIdolId=18), "pair source"),
    (lambda r: [row.update(sourceType="support") for row in r[-2:]], "only P-idol stage"),
    (lambda r: [row.update(mode="produce") for row in r[-2:]], "only P-idol stage"),
    (lambda r: [row.update(pIdolId="") for row in r[-2:]], "only P-idol stage"),
    (lambda r: r.pop(), "complete pairs"),
    (lambda r: r.__delitem__(slice(2, None)), "no new missing-reference"),
])
def test_invalid_or_changed_catalog_is_rejected_before_writes(inputs, change, message):
    change_catalog(inputs, change)
    with pytest.raises(ValueError, match=message):
        BUILDER.build(**inputs)
    assert not inputs["output"].exists() and not inputs["placeholder_output"].exists()


@pytest.mark.parametrize("kind", ["source_digest", "owner", "duplicate_append", "availability", "classification_order"])
def test_accepted_classification_must_remain_bound(inputs, kind):
    value = BUILDER.read(inputs["classification"])
    if kind == "source_digest":
        value["sources"]["catalog"]["p_items_sha256"] = "0" * 64
    elif kind == "owner":
        value["items"][0]["source"]["catalog_p_idol_id"] = 99
    elif kind == "duplicate_append":
        value["temporary_missing_references"] = {}
    elif kind == "availability":
        value["items"][0]["reference_available"] = False
    else:
        value["items"].reverse()
    write(inputs["classification"], value)
    with pytest.raises(ValueError):
        BUILDER.build(**inputs)
    assert not inputs["output"].exists()


@pytest.mark.parametrize("target", ["gallery", "manifest_binding", "source_count", "masked_gallery"])
def test_gallery_payload_and_binding_cannot_be_changed_to_hide_gaps(inputs, target):
    root = inputs["gallery_root"]
    if target == "gallery":
        (root / "gallery.npz").write_bytes((root / "gallery.npz").read_bytes() + b"changed")
    elif target == "manifest_binding":
        value = BUILDER.read(inputs["classification"])
        value["gallery_coverage"]["manifest_sha256"] = "0" * 64
        write(inputs["classification"], value)
    else:
        manifest = BUILDER.read(root / "manifest.json")
        if target == "source_count":
            manifest["source"]["business_id_count"] = 3
        else:
            np.savez_compressed(root / "gallery.npz", p_item_ids=np.array([1, 2], dtype=np.int32), reference_enabled=np.array([True, False]))
            manifest["reference_gallery"]["sha256"] = BUILDER.digest(root / "gallery.npz")
        write(root / "manifest.json", manifest)
    with pytest.raises(ValueError):
        BUILDER.build(**inputs)
    assert not inputs["output"].exists()


def test_blank_asset_cannot_be_written_inside_recognition_gallery(inputs):
    with pytest.raises(ValueError, match="outside the recognition gallery"):
        BUILDER.build(**{**inputs, "placeholder_output": inputs["gallery_root"] / "missing.png"})
    assert not (inputs["gallery_root"] / "missing.png").exists()


def test_output_overwrite_and_reusing_appended_classification_are_rejected(inputs):
    BUILDER.build(**inputs)
    with pytest.raises(ValueError, match="output already exists"):
        BUILDER.build(**inputs)
    repeated = {**inputs, "classification": inputs["output"], "output": inputs["output"].with_name("repeat.json"),
                "placeholder_output": inputs["placeholder_output"].with_name("repeat.png")}
    with pytest.raises(ValueError, match="duplicate missing-reference append"):
        BUILDER.build(**repeated)


def test_revision_must_be_an_explicit_frozen_commit(inputs):
    with pytest.raises(ValueError, match="frozen commit"):
        BUILDER.build(**{**inputs, "catalog_revision": "main"})
