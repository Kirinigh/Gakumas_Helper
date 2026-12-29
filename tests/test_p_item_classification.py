import json
import importlib.util
from pathlib import Path

import yaml
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("p_item_classification", ROOT / "tools/p-item-embedding/build_p_item_classification.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def example(source="support", mode="stage", bid=7, upgraded=False):
    item = dict(
        id=bid,
        name="道具" + ("+" if upgraded else ""),
        upgraded=upgraded,
        plan="free",
        mode=mode,
        sourceType=source,
        pIdolId="",
        rarity="SSR",
        welfare=False,
    )
    official = dict(
        id=f"item-{bid}",
        name=item["name"],
        assetId="art",
        planType="ProducePlanType_Common",
        isExamEffect=mode == "stage",
        isUpgraded=upgraded,
        originIdolCardId="",
        originSupportCardId="",
        rarity="ProduceItemRarity_Ssr",
        libraryHidden=False,
        isChallenge=False,
        isHighScoreRush=False,
        isResearch=False,
        isEasy=False,
        isLimited=False,
    )
    return item, official


@pytest.mark.parametrize(
    "source,mode,kind",
    [
        ("pIdol", "stage", "p_idol"),
        ("support", "stage", "support_inheritable"),
        ("support", "produce", "support_non_inheritable"),
        ("produce", "produce", "other"),
        ("produce", "stage", "other"),
    ],
)
def test_four_kinds(source, mode, kind):
    assert BUILDER.classify(*example(source, mode))[0]["kind"] == kind


@pytest.mark.parametrize("change", ["source", "mode", "plan", "flag", "unmapped"])
def test_unknown_or_contradictory_data_rejected(change):
    item, official = example()
    if change == "source":
        item["sourceType"] = "new_source"
    elif change == "mode":
        item["mode"] = "unknown"
    elif change == "plan":
        item["plan"] = "sense"
    elif change == "flag":
        official["isExamEffect"] = False
    else:
        official = None
    with pytest.raises(ValueError):
        BUILDER.classify(item, official)


def test_official_plan_correction_and_business_split():
    item, official = example(bid=115)
    item["plan"] = "logic"
    labels, basis = BUILDER.classify(item, official)
    assert labels["plan"] == "free" and basis == "official_plan"
    item["id"], item["plan"] = 406, "sense"
    labels, basis = BUILDER.classify(item, official)
    assert labels["plan"] == "sense" and basis == "existing_business_plan_split"


@pytest.fixture
def fixture_inputs(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        return path

    rows, masters = zip(example(bid=7), example(bid=8, upgraded=True), strict=True)
    catalog = write("catalog.json", rows)
    master = tmp_path / "master.yaml"
    master.write_text(yaml.safe_dump(list(masters), allow_unicode=True), encoding="utf-8")
    evidence = write(
        "evidence.json", {"catalog": dict(repository="frozen", path="p_items.json", revision="a" * 40, p_items_sha256=BUILDER.digest(catalog))}
    )
    receipt = write("receipt.json", [dict(file="ProduceItem.yaml", sha256=BUILDER.digest(master), url="frozen")])
    crosswalk = write("crosswalk.json", [dict(business_id=r["id"], name=r["name"], upgraded=r["upgraded"], asset_name="art") for r in rows])
    dataset = write("dataset.json", {"mapping": dict(crosswalk_path="crosswalk.json", crosswalk_sha256=BUILDER.digest(crosswalk))})
    np.savez(tmp_path / "gallery.npz", p_item_ids=np.array([7, 8], dtype=np.int64))
    write(
        "manifest.json",
        {
            "reference_gallery": dict(path="gallery.npz", sha256=BUILDER.digest(tmp_path / "gallery.npz"), business_id_count=2),
            "source": {"business_ids": [7, 8]},
        },
    )
    return (catalog, master, evidence, receipt, dataset, tmp_path)


def test_build_pairs_and_determinism(fixture_inputs):
    index = BUILDER.build(*fixture_inputs, revision="test")
    assert index == BUILDER.build(*fixture_inputs, revision="test")
    assert [r["paired_business_id"] for r in index["items"]] == [8, 7]
    assert index["counts"]["kind"]["support_inheritable"] == 2


@pytest.mark.parametrize("name", ["catalog.json", "master.yaml", "crosswalk.json", "gallery.npz"])
def test_changed_frozen_input_rejected(fixture_inputs, name):
    path = fixture_inputs[-1] / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        BUILDER.build(*fixture_inputs, revision="test")


def test_missing_arena_reference_rejected(fixture_inputs):
    root = fixture_inputs[-1]
    np.savez(root / "gallery.npz", p_item_ids=np.array([7], dtype=np.int64))
    manifest = BUILDER.read(root / "manifest.json")
    manifest["reference_gallery"].update(sha256=BUILDER.digest(root / "gallery.npz"), business_id_count=1)
    manifest["source"]["business_ids"] = [7]
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="missing existing arena reference"):
        BUILDER.build(*fixture_inputs, revision="test")


def test_complete_artifact():
    index = BUILDER.read(ROOT / "assets/data/p_item_classification.json")
    items = {r["business_id"]: r for r in index["items"]}
    assert list(items) == [*range(1, 524), *range(526, 540), *range(696, 724)]
    assert index["counts"]["kind"] == dict(p_idol=347, support_inheritable=50, support_non_inheritable=92, other=76)
    assert index["official_unmapped_business_ids"] == [*range(431, 440), 532, 533, 538, 539]
    assert index["status"] == "USER_AUTHORIZED_TEMPORARY_MISSING_REFERENCES"
    assert index["temporary_missing_references"]["business_ids"] == [532, 533, 538, 539]
    assert index["temporary_missing_references"]["reference_enabled"] is False
    assert index["sources"]["tops_event_only"]["business_ids"] == list(range(696, 724))
    assert set(index["gallery_coverage"]["without_reference_business_ids"]) == {i for i, r in items.items() if not r["reference_available"]}
    assert items[700]["source"]["official"]["id"] == "pitem_01-1-097-refine"
    for bid in range(696, 724):
        item = items[bid]
        source = item["source"]
        native = source["official"]
        assert (item["kind"], item["upgraded"], item["paired_business_id"], item["reference_available"]) == ("other", False, None, False)
        assert source["catalog_source_type"] == "tops" and "temporary_missing_reference" not in source
        assert native["name"] == item["name"] and native["libraryHidden"] is True and native["isRefine"] is True
        stage = bid not in {698, 699, *range(709, 715)}
        assert native["isExamEffect"] is stage and source["catalog_mode"] == ("stage" if stage else "produce")
    for normal, name, owner in (
        (532, "踏み出した輝き", 172),
        (534, "燃え上がる輝き", 173),
        (536, "夢中にさせる輝き", 174),
        (538, "トップスターの輝き", 175),
    ):
        for bid, partner in ((normal, normal + 1), (normal + 1, normal)):
            item = items[bid]
            assert item["name"] == name + ("+" if bid != normal else "")
            assert item["upgraded"] is (bid != normal)
            assert item["paired_business_id"] == partner
            assert item["source"]["catalog_p_idol_id"] == owner
            if normal in (534, 536):
                assert item["reference_available"] is True
                official = item["source"]["official"]
                prefix, asset, native_owner = {
                    534: ("01", "335", "i_card-hume-3-020"),
                    536: ("02", "331", "i_card-fktn-3-018"),
                }[normal]
                assert official["id"] == f"pitem_{prefix}-3-{asset}-{bid - normal}"
                assert official["assetId"] == f"img_general_pitem_3-{asset}"
                assert official["originIdolCardId"] == native_owner
                assert official["isUpgraded"] is item["upgraded"] and official["isExamEffect"] is True
                assert "temporary_missing_reference" not in item["source"]
            else:
                assert item["reference_available"] is False
                assert item["source"]["official"] is None
                assert item["source"]["temporary_missing_reference"]["reference_enabled"] is False
            if owner in (174, 175):
                assert (item["plan"], item["kind"], item["source"]["catalog_mode"]) == ("logic", "p_idol", "stage")
    for normal, family, owner, native_owner in (
        (526, 396, 169, "i_card-ttmr-3-019"),
        (528, 397, 170, "i_card-hrnm-3-019"),
    ):
        for bid, partner in ((normal, normal + 1), (normal + 1, normal)):
            item = items[bid]
            source = item["source"]
            assert item["reference_available"]
            assert item["paired_business_id"] == partner
            assert source["catalog_p_idol_id"] == owner
            assert source["official"]["id"] == f"pitem_01-3-{family}-{bid - normal}"
            assert source["official"]["assetId"] == f"img_general_pitem_3-{family}"
            assert source["official"]["originIdolCardId"] == native_owner
            assert "temporary_missing_reference" not in source
    for bid, partner in ((530, 531), (531, 530)):
        item = items[bid]
        assert item["name"] == "零れ落ちるメロディ" + ("+" if bid == 531 else "")
        assert item["reference_available"]
        assert item["upgraded"] is (bid == 531)
        assert item["paired_business_id"] == partner
        assert item["source"]["catalog_p_idol_id"] == 171
        official = item["source"]["official"]
        assert official["id"] == f"pitem_02-3-398-{bid - 530}"
        assert official["assetId"] == "img_general_pitem_3-398"
        assert official["originIdolCardId"] == "i_card-hmsz-3-022"
    for facet, groups in index["indexes"].items():
        assert sorted(i for ids in groups.values() for i in ids) == list(items)
        for value, ids in groups.items():
            assert ids == [i for i, r in items.items() if r[facet] == value]
            assert len(ids) == index["counts"][facet][value]
    assert sum(r["reference_available"] for r in items.values()) == 470
    assert sum(r["upgraded"] for r in items.values()) == 172
    for r in items.values():
        if r["paired_business_id"] is not None:
            partner = items[r["paired_business_id"]]
            assert partner["paired_business_id"] == r["business_id"]
            assert all(partner[f] == r[f] for f in BUILDER.FACETS)
    assert items[115]["plan"] == "free" and items[142]["plan"] == "logic"
    assert [items[i]["plan"] for i in (406, 407, 408)] == ["sense", "logic", "anomaly"]
    assert items[485]["paired_business_id"] == 486
    assert items[488]["paired_business_id"] == 489
    assert items[487]["kind"] == "support_non_inheritable"
    assert not items[487]["reference_available"]
    assert items[490]["plan"] == "anomaly"
    assert items[490]["kind"] == "support_non_inheritable"
    assert not items[490]["reference_available"]
    assert items[490]["source"]["official"]["isExamEffect"] is False
    assert items[490]["source"]["official"]["originSupportCardId"]
    for bid in range(491, 495):
        assert items[bid]["kind"] == "p_idol"
        assert items[bid]["reference_available"]
        official = items[bid]["source"]["official"]
        assert items[bid]["source"]["official_mapping"] == "unique_normalized_name"
        assert official["id"] == (f"pitem_03-3-347-{bid - 491}" if bid < 493 else f"pitem_01-3-346-{bid - 493}")
        assert official["isExamEffect"] is True
        assert official["originIdolCardId"] == ("i_card-hume-3-022" if bid < 493 else "i_card-kllj-3-022")
    assert items[496]["paired_business_id"] == 497
    for bid in (496, 497):
        assert items[bid]["plan"] == "logic"
        assert items[bid]["kind"] == "p_idol"
        assert items[bid]["reference_available"]
        assert items[bid]["source"]["official"] is not None
    assert items[500]["paired_business_id"] == 501
    for bid in (500, 501):
        assert items[bid]["plan"] == "sense"
        assert items[bid]["kind"] == "p_idol"
        assert items[bid]["reference_available"]
        assert items[bid]["source"]["official"]["isExamEffect"] is True
        assert items[bid]["source"]["official"]["assetId"] == "img_general_pitem_3-349"
    for bid in (495, 498, 499, 502, 503):
        assert items[bid]["kind"] == "support_non_inheritable"
        assert not items[bid]["reference_available"]
        assert items[bid]["source"]["official"]["isExamEffect"] is False
    assert items[504]["paired_business_id"] == 505 and items[505]["paired_business_id"] == 504
    for bid in (504, 505):
        item = items[bid]
        source = item["source"]
        official = source["official"]
        assert (item["plan"], item["kind"]) == ("anomaly", "p_idol")
        assert item["upgraded"] is (bid == 505) and item["reference_available"] is True
        assert source["catalog_p_idol_id"] == 161 and source["catalog_mode"] == "stage"
        assert "temporary_missing_reference" not in source
        assert official["id"] == f"pitem_03-3-337-{bid - 504}"
        assert official["assetId"] == "img_general_pitem_3-337"
        assert official["planType"] == "ProducePlanType_Plan3"
        assert official["rarity"] == "ProduceItemRarity_Ssr"
        assert official["originIdolCardId"] == "i_card-atbm-3-015"
        assert official["isUpgraded"] is (bid == 505) and official["isExamEffect"] is True
    for normal, upgraded, plan, owner, family, native_owner in (
        (506, 507, "anomaly", 162, "03-3-334", "kcna-3-019"),
        (508, 509, "logic", 163, "02-3-336", "hmsz-3-018"),
    ):
        assert items[normal]["paired_business_id"] == upgraded and items[upgraded]["paired_business_id"] == normal
        for bid in (normal, upgraded):
            item, source = items[bid], items[bid]["source"]
            assert item["kind"] == "p_idol" and item["plan"] == plan
            assert item["reference_available"] is True and source["catalog_p_idol_id"] == owner
            assert source["official_mapping"] == "unique_normalized_name"
            assert "temporary_missing_reference" not in source
            official = source["official"]
            assert official["id"] == f"pitem_{family}-{bid - normal}"
            assert official["assetId"] == "img_general_pitem_" + family[3:]
            assert official["originIdolCardId"] == "i_card-" + native_owner
            assert official["isUpgraded"] is (bid == upgraded) and official["isExamEffect"] is True
    support = items[510]
    assert (support["name"], support["kind"], support["plan"]) == ("過激め？チョイス", "support_non_inheritable", "logic")
    assert support["paired_business_id"] is None and support["reference_available"] is False
    assert support["source"]["catalog_mode"] == "produce"
    assert support["source"]["official"]["id"] == "pitem_02-3-357-0"
    assert support["source"]["official"]["originSupportCardId"] == "s_card-3-0114"
    assert support["source"]["official"]["isExamEffect"] is False
    album = items[511]
    assert (album["name"], album["kind"], album["plan"]) == ("仲良しアルバム", "support_non_inheritable", "sense")
    assert album["upgraded"] is False and album["paired_business_id"] is None
    assert album["reference_available"] is False and album["source"]["catalog_mode"] == "produce"
    assert album["source"]["official"]["id"] == "pitem_01-3-362-0"
    assert album["source"]["official"]["assetId"] == "img_general_pitem_3-362"
    assert album["source"]["official"]["originSupportCardId"] == "s_card-3-0122"
    assert album["source"]["official"]["isExamEffect"] is False
    assert album["source"]["official"]["isUpgraded"] is False
    for normal, upgraded, owner, family, rarity, native_owner in (
        (512, 513, 164, "01-3-393", "SSR", "hkne-3-000"),
        (514, 515, 165, "01-2-171", "SR", "hkne-2-000"),
        (518, 519, 166, "01-1-100", "R", "hkne-1-000"),
    ):
        assert items[normal]["paired_business_id"] == upgraded
        assert items[upgraded]["paired_business_id"] == normal
        for bid in (normal, upgraded):
            item = items[bid]
            source, official = item["source"], item["source"]["official"]
            assert (item["plan"], item["kind"], item["reference_available"]) == ("sense", "p_idol", True)
            assert item["upgraded"] is (bid == upgraded)
            assert source["catalog_p_idol_id"] == owner and source["catalog_rarity"] == rarity
            assert official["id"] == f"pitem_{family}-{bid - normal}"
            assert official["assetId"] == "img_general_pitem_" + family[3:]
            assert official["originIdolCardId"] == "i_card-" + native_owner
            assert official["isExamEffect"] is True
    for bid, name, family, owner in (
        (516, "お嬢様おでかけセット", "01-3-356", "s_card-3-0115"),
        (517, "お掃除の成果", "01-2-137", "s_card-2-0084"),
    ):
        item = items[bid]
        assert (item["name"], item["plan"], item["kind"]) == (name, "sense", "support_non_inheritable")
        assert item["paired_business_id"] is None and item["reference_available"] is False
        assert item["source"]["catalog_mode"] == "produce"
        assert item["source"]["official"]["id"] == f"pitem_{family}-0"
        assert item["source"]["official"]["originSupportCardId"] == owner
        assert item["source"]["official"]["isExamEffect"] is False
    for normal, upgraded, name, plan, owner, native, native_owner in (
        (520, 521, "乖離する美学", "sense", 167, "01-3-394", "i_card-atbm-3-020"),
        (522, 523, "轟く名前", "anomaly", 168, "03-3-395", "i_card-amao-3-023"),
    ):
        for bid, partner, suffix in ((normal, upgraded, ""), (upgraded, normal, "+")):
            item = items[bid]
            source = item["source"]
            assert (item["name"], item["plan"], item["kind"]) == (name + suffix, plan, "p_idol")
            assert item["paired_business_id"] == partner and item["upgraded"] is (bid == upgraded)
            assert item["reference_available"] is True
            assert (source["catalog_mode"], source["catalog_source_type"], source["catalog_p_idol_id"]) == ("stage", "pIdol", owner)
            assert source["catalog_rarity"] == "SSR" and source["catalog_welfare"] is False
            assert source["official_mapping"] == "unique_normalized_name"
            assert "temporary_missing_reference" not in source
            official = source["official"]
            assert official["id"] == f"pitem_{native}-{int(bid == upgraded)}"
            assert official["assetId"] == f"img_general_pitem_{native[3:]}"
            assert official["originIdolCardId"] == native_owner
            assert official["isExamEffect"] is True and official["isUpgraded"] is (bid == upgraded)
    assert not index["runtime_filtering_enabled"]


def test_exact_combination_filters():
    index = BUILDER.read(ROOT / "assets/data/p_item_classification.json")
    expected = [r["business_id"] for r in index["items"] if r["plan"] in {"free", "logic"} and r["kind"] == "support_inheritable"]
    assert BUILDER.select_ids(index, plan=["free", "logic"], kind="support_inheritable") == expected
    assert BUILDER.select_ids(index) == [*range(1, 524), *range(526, 540), *range(696, 724)]
    assert 511 in BUILDER.select_ids(index, plan="sense", kind="support_non_inheritable")
    assert 511 not in BUILDER.select_ids(index, kind="support_inheritable")
    assert {516, 517} <= set(BUILDER.select_ids(index, plan="sense", kind="support_non_inheritable"))
    assert not {516, 517} & set(BUILDER.select_ids(index, kind="support_inheritable"))
    assert BUILDER.select_ids(index, kind=[]) == []
    with pytest.raises(ValueError):
        BUILDER.select_ids(index, kind="unknown")
