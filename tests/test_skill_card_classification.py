import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("classification", ROOT / "tools/card-embedding/build_skill_card_classification.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def example(source="produce", rarity="N", name="カード", **origins):
    return (
        dict(id=1, plan="free", rarity=rarity, type="active", sourceType=source, name=name),
        dict(planType="ProducePlanType_Common", rarity="ProduceCardRarity_" + rarity, **origins),
    )


@pytest.mark.parametrize("source", ["produce", "pIdol", "support", "default"])
def test_legend_always_other(source):
    card, master = example(source, "L", "基本カード", originPrimaStellaIdolCardId="idol")
    master["rarity"] = "ProduceCardRarity_Legend"
    assert BUILDER.classify(card, master)[0]["kind"] == "other"


@pytest.mark.parametrize(
    "source,name,kind",
    [
        ("pIdol", "カード", "p_idol"),
        ("support", "カード", "support"),
        ("default", "基本カード", "basic"),
        ("produce", "カード", "other"),
    ],
)
def test_explicit_catalog_source_without_official_owner(source, name, kind):
    assert BUILDER.classify(*example(source, name=name))[0]["kind"] == kind


def test_trouble_uses_official_n():
    card, master = example()
    card.update(rarity="T", type="trouble")
    assert BUILDER.classify(card, master)[0]["rarity"] == "N"
    card["type"] = "active"
    with pytest.raises(ValueError, match="rarity conflict"):
        BUILDER.classify(card, master)


def test_conflicting_source_rejected():
    with pytest.raises(ValueError, match="conflicting ownership"):
        BUILDER.classify(*example("pIdol", originSupportCardId="support"))
    with pytest.raises(ValueError, match="unknown card source"):
        BUILDER.classify(*example("unknown"))
    card, master = example()
    card["plan"] = "sense"
    with pytest.raises(ValueError, match="plan conflict"):
        BUILDER.classify(card, master)


def test_complete_artifact_and_partitions():
    index = BUILDER.read(ROOT / "assets/data/skill_card_classification.json")
    cards = {c["business_id"]: c for c in index["cards"]}
    assert list(cards) == list(range(1, 980))
    for normal, family, owner, native_owner in (
        (936, 295, 169, "i_card-ttmr-3-019"),
        (938, 296, 170, "i_card-hrnm-3-019"),
    ):
        for bid in (normal, normal + 1):
            card = cards[bid]
            assert card["internal_id"] == f"p_card-01-ido-3_{family}"
            assert card["asset_id"] == f"img_general_skillcard_ido-3_{family}"
            assert card["upgraded"] is (bid != normal)
            assert card["source"]["catalog_p_idol_id"] == owner
            assert card["source"]["originIdolCardId"] == native_owner
    for bid in (940, 941):
        card = cards[bid]
        assert card["name"] == "海底のゆりかご" + ("+" if bid == 941 else "")
        assert card["internal_id"] == "p_card-02-ido-3_297"
        assert card["asset_id"] == "img_general_skillcard_ido-3_297"
        assert card["upgraded"] is (bid == 941)
        assert card["source"]["catalog_p_idol_id"] == 171
        assert card["source"]["originIdolCardId"] == "i_card-hmsz-3-022"
    for facet, groups in index["indexes"].items():
        assert sorted(i for ids in groups.values() for i in ids) == list(cards)
        for value, ids in groups.items():
            assert ids == [i for i, c in cards.items() if c[facet] == value]
            assert index["counts"][facet][value] == len(ids)
    assert len(index["indexes"]["rarity"]["L"]) == 28
    assert all(cards[i]["kind"] == "other" for i in index["indexes"]["rarity"]["L"])
    assert cards[875]["kind"] == cards[876]["kind"] == "other"
    assert cards[23]["rarity"] == "N" and cards[23]["source"]["catalog_rarity"] == "T"
    assert cards[757]["kind"] == cards[832]["kind"] == "p_idol"
    for bid in range(881, 887):
        assert cards[bid]["kind"] == ("p_idol" if bid < 885 else "support")
        assert cards[bid]["source"]["official_plan"] is None
        assert cards[bid]["source"]["official_rarity"] is None
        assert cards[bid]["source"]["joint_identity"]["business_id"] == bid
    pairs = {}
    for card in cards.values():
        labels = tuple(card[f] for f in BUILDER.FACETS)
        family = card["internal_id"]
        if family is None:
            family = card["source"]["temporary_placeholder"]["provisional_family_id"]
        assert pairs.setdefault(family, labels) == labels
    for bid in (887, 888):
        card = cards[bid]
        assert "temporary_placeholder" not in card["source"]
        assert (card["plan"], card["kind"], card["rarity"]) == ("logic", "p_idol", "SSR")
        assert card["internal_id"] == "p_card-02-ido-3_248"
        assert card["asset_id"] == "img_general_skillcard_ido-3_248"
        assert card["upgraded"] is (bid == 888)
        assert card["source"]["official_plan"] == "ProducePlanType_Plan2"
        assert card["source"]["official_rarity"] == "ProduceCardRarity_Ssr"
        assert card["source"]["originIdolCardId"] == "i_card-hski-3-022"
    released_families = (
        (889, "sense", "R", "01-men-1_026"),
        (891, "sense", "R", "01-men-1_091"),
        (893, "sense", "SR", "01-act-2_108"),
        (895, "sense", "SR", "01-act-2_113"),
        (897, "logic", "R", "02-men-1_093"),
        (899, "logic", "R", "02-men-1_094"),
        (901, "logic", "SR", "02-act-2_044"),
        (903, "logic", "SR", "02-act-2_116"),
        (905, "anomaly", "SR", "03-act-2_118"),
        (907, "anomaly", "SR", "03-act-2_120"),
    )
    for normal_id, plan, rarity, family in released_families:
        for bid in (normal_id, normal_id + 1):
            card = cards[bid]
            source = card["source"]
            assert "temporary_placeholder" not in source
            assert (card["plan"], card["kind"], card["rarity"]) == (plan, "other", rarity)
            assert card["internal_id"] == f"p_card-{family}"
            assert card["asset_id"] == f"img_general_skillcard_{family[3:]}"
            assert card["upgraded"] is (bid == normal_id + 1)
            assert source["official_plan"] == f"ProducePlanType_Plan{family[:2].lstrip('0')}"
            assert source["official_rarity"] == {"R": "ProduceCardRarity_R", "SR": "ProduceCardRarity_Sr"}[rarity]
            assert source["catalog_source_type"] == "produce"
            assert source["kind_basis"] == "remaining_card"
    for bid in (909, 910):
        card = cards[bid]
        assert (card["plan"], card["kind"], card["rarity"]) == ("sense", "p_idol", "SSR")
        assert card["internal_id"] == "p_card-01-ido-3_249"
        assert card["asset_id"] == "img_general_skillcard_ido-3_249"
        assert card["upgraded"] is (bid == 910)
        assert card["source"]["official_plan"] == "ProducePlanType_Plan1"
        assert card["source"]["originIdolCardId"] == "i_card-jsna-3-021"
    for normal_id, asset in ((911, 209), (913, 222)):
        assert cards[normal_id]["name"].rstrip("+＋") == cards[normal_id + 1]["name"].rstrip("+＋")
        for bid in (normal_id, normal_id + 1):
            card = cards[bid]
            source = card["source"]
            assert "temporary_placeholder" not in source
            assert (card["plan"], card["kind"], card["rarity"]) == ("anomaly", "p_idol", "SSR")
            assert card["internal_id"] == f"p_card-03-ido-3_{asset}"
            assert card["asset_id"] == f"img_general_skillcard_ido-3_{asset}"
            assert card["upgraded"] is (bid == normal_id + 1)
            assert source["official_plan"] == "ProducePlanType_Plan3"
            assert source["official_rarity"] == "ProduceCardRarity_Ssr"
            assert source["catalog_source_type"] == "pIdol"
            assert source["catalog_p_idol_id"] == 161
            assert source["originIdolCardId"] == "i_card-atbm-3-015"
    released_idol_families = (
        (915, "anomaly", 162, "03-ido-3_206", "kcna-3-019"),
        (917, "anomaly", 162, "03-ido-3_219", "kcna-3-019"),
        (919, "logic", 163, "02-ido-3_208", "hmsz-3-018"),
        (921, "logic", 163, "02-ido-3_221", "hmsz-3-018"),
        (946, "sense", 173, "01-ido-3_207", "hume-3-020"),
        (948, "sense", 173, "01-ido-3_220", "hume-3-020"),
        (952, "logic", 174, "02-ido-3_199", "fktn-3-018"),
        (954, "logic", 174, "02-ido-3_212", "fktn-3-018"),
    )
    for normal_id, plan, owner, family, native_owner in released_idol_families:
        assert cards[normal_id]["name"].rstrip("+＋") == cards[normal_id + 1]["name"].rstrip("+＋")
        for bid in (normal_id, normal_id + 1):
            card, source = cards[bid], cards[bid]["source"]
            assert (card["plan"], card["kind"], card["rarity"]) == (plan, "p_idol", "SSR")
            assert card["upgraded"] is (bid == normal_id + 1)
            assert card["internal_id"] == "p_card-" + family
            assert card["asset_id"] == "img_general_skillcard_" + family[3:]
            assert source["catalog_source_type"] == "pIdol"
            assert source["catalog_p_idol_id"] == owner
            assert source["official_plan"] == "ProducePlanType_Plan" + family[:2].lstrip("0")
            assert source["official_rarity"] == "ProduceCardRarity_Ssr"
            assert source["originIdolCardId"] == "i_card-" + native_owner
            assert "temporary_placeholder" not in source
    for normal, rarity, owner, family, native_owner in (
        (923, "SSR", 164, "01-ido-3_292", "hkne-3-000"),
        (925, "SR", 165, "01-ido-2_170", "hkne-2-000"),
        (927, "R", 166, "01-ido-1_138", "hkne-1-000"),
    ):
        for bid in (normal, normal + 1):
            card, source = cards[bid], cards[bid]["source"]
            assert (card["plan"], card["kind"], card["rarity"]) == ("sense", "p_idol", rarity)
            assert card["internal_id"] == "p_card-" + family
            assert card["asset_id"] == "img_general_skillcard_" + family[3:]
            assert card["upgraded"] is (bid == normal + 1)
            assert source["catalog_p_idol_id"] == owner
            assert source["originIdolCardId"] == "i_card-" + native_owner
            assert "temporary_placeholder" not in source
    assert cards[923]["name"] == "柔らかな光の中で"
    assert cards[923]["rarity"] != "L"  # The historical alternate label now has formal ID 935.
    for bid in (950, 951):
        card = cards[bid]
        assert card["name"] == "皆さんを夢中に（輝）" + ("+" if bid == 951 else "")
        assert card["upgraded"] is (bid == 951)
        assert (card["plan"], card["kind"], card["rarity"]) == ("sense", "p_idol", "SSR")
        assert card["internal_id"] == "p_card-01-ido-3_340"
        assert card["asset_id"] == "img_general_skillcard_ido-3_340"
        assert card["source"]["catalog_p_idol_id"] == 173
        # This skill is granted by an item. Preserve the empty native origin.
        assert card["source"]["originIdolCardId"] == ""
        assert card["source"]["kind_basis"] == "catalog_pIdol_source"
        assert "temporary_placeholder" not in card["source"]
    for normal, title in (
        (946, "叶えた夢は、いまも"),
        (948, "皆さんを夢中に"),
        (952, "夢みたいな現実"),
        (954, "伝われ～～～っ！"),
    ):
        assert cards[normal]["name"] == title
        assert cards[normal + 1]["name"] == title + "+"
    disabled_ids = [*range(942, 946), *range(956, 980)]
    event_titles = ("表現力α", "判断力α", "応用力α", "適応力α", "完成度α", "習熟度α", "洗練度α", "主体性α", "柔軟性α", "積極性α")
    for bid in range(960, 980):
        card = cards[bid]
        assert card["name"] == event_titles[(bid - 960) // 2] + ("+" if bid % 2 else "")
        assert card["upgraded"] is bool(bid % 2) and card["source"]["catalog_source_type"] == "tops"
        assert card["internal_id"] is None and card["asset_id"] is None and card["kind"] == "other"
        marker = card["source"]["temporary_placeholder"]
        assert marker["reference_enabled"] is False and marker["provisional_family_id"] == f"provisional:{bid - bid % 2}"
        assert marker["catalog"]["revision"] == "39426117ac1d472f1b712c0632a47d3736c4200f"
        assert marker["catalog"] != index["sources"]["temporary_placeholder_catalog"]
    assert [bid for bid, card in cards.items() if "temporary_placeholder" in card["source"]] == disabled_ids
    assert index["status"] == "USER_AUTHORIZED_TEMPORARY_PLACEHOLDERS_REAL_SAMPLES_PENDING"
    for normal, name, owner in (
        (942, "未来に向かうために", 172),
        (944, "楽しさをみんなにも！", 172),
        (956, "ぜんぶを掴み取って", 175),
        (958, "走り続ける姿", 175),
    ):
        for bid in (normal, normal + 1):
            card = cards[bid]
            assert card["name"] == name + ("+" if bid != normal else "")
            assert card["upgraded"] is (bid != normal)
            assert card["internal_id"] is None and card["asset_id"] is None
            assert card["source"]["catalog_p_idol_id"] == owner
            if owner == 175:
                assert (card["plan"], card["kind"], card["rarity"]) == ("logic", "p_idol", "SSR")
            placeholder = card["source"]["temporary_placeholder"]
            assert placeholder["reference_enabled"] is False
            assert placeholder["catalog"] == index["sources"]["temporary_placeholder_catalog"]
            assert placeholder["provisional_family_id"] == f"provisional:{normal}"
    for normal, name, plan, cards_in_family, source_type, owner, kind, card_type, native, origin_field, origin in (
        (929, "噛み合わない理屈", "sense", 2, "pIdol", 167, "p_idol", "mental", "01-ido-3_293",
         "originIdolCardId", "i_card-atbm-3-020"),
        (931, "噛み合わないプライド", "anomaly", 2, "pIdol", 168, "p_idol", "active", "03-ido-3_294",
         "originIdolCardId", "i_card-amao-3-023"),
        (933, "勝たしてもらうで！", "sense", 2, "support", None, "support", "mental", "01-sup-3_254",
         "originSupportCardId", "s_card-3-0117"),
        (935, "恩に報いる一番星", "anomaly", 1, "pIdol", 147, "other", "mental", "03-ido-100_049",
         "originPrimaStellaIdolCardId", "i_card-atbm-3-018"),
    ):
        for bid in range(normal, normal + cards_in_family):
            card, source = cards[bid], cards[bid]["source"]
            upgraded = bid != normal
            assert card["name"] == name + ("+" if upgraded else "")
            assert card["upgraded"] is upgraded
            assert (card["plan"], card["kind"], card["rarity"]) == (plan, kind, "L" if bid == 935 else "SSR")
            assert card["internal_id"] == "p_card-" + native
            assert card["asset_id"] == "img_general_skillcard_" + native[3:]
            assert source["official_plan"] == "ProducePlanType_Plan" + native[1]
            assert source["official_rarity"] == ("ProduceCardRarity_Legend" if bid == 935 else "ProduceCardRarity_Ssr")
            assert source[origin_field] == origin
            assert (source["catalog_source_type"], source["catalog_p_idol_id"], source["card_type"]) == (source_type, owner, card_type)
    assert not index["runtime_filtering_enabled"]


def test_filters_union_intersection_and_invalid_values():
    index = BUILDER.read(ROOT / "assets/data/skill_card_classification.json")
    expected = [c["business_id"] for c in index["cards"] if c["plan"] in {"free", "sense"} and c["rarity"] == "L"]
    assert BUILDER.select_ids(index, plan=["free", "sense"], rarity="L") == expected
    assert BUILDER.select_ids(index) == list(range(1, 980))
    assert BUILDER.select_ids(index, plan=[]) == []
    for filters in [dict(plan="unknown"), dict(unknown="sense")]:
        with pytest.raises(ValueError):
            BUILDER.select_ids(index, **filters)


def test_duplicate_source_identity_rejected():
    with pytest.raises(ValueError, match="duplicate identity"):
        BUILDER.indexed([{"id": 1}, {"id": 1}], lambda r: r["id"])
