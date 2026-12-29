import io
import json
import hashlib
import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/card-embedding"))
    return importlib.import_module("recognition_asset_audit")


@pytest.fixture
def report():
    return {
        "counts": {}, "pending": {}, "outside": {}, "missing_image": [], "missing_mapping": [], "conflicts": [], "review": [],
        "reuse": {"display": {}, "p_item_by_plan": []}, "changes": {"source": [], "same_name_sources": []},
    }


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_media_keeps_grade_and_role_and_distinguishes_encoding_from_content(tmp_path, audit):
    checks = [
        dict(kind="p", number=bid, part="icons", source="primary", path=f"p/{bid}.png",
             previous_result=state, result="MEDIA", prior="a", sha256="b", prior_pixels="A", decoded_rgba_sha256=pixels)
        for bid, state, pixels in [(12, "MEDIA", "A"), (13, "MEDIA", "B"), (14, "HTTP404", "A")]
    ]
    (tmp_path / "daily-media.jsonl").write_text("\n".join(map(json.dumps, checks)))
    variants = [dict(number=12, idol=suffix, phase=phase, part="icons", role="primary", path=f"skill/12_{suffix}.png",
                     status=state, sha256=phase, rgba=phase)
                for suffix, state in ((1, "OK"), (14, "HTTP404"), (15, "OK")) for phase in ("prior", "head")]
    dump(tmp_path / "variants.json", variants)
    changes = audit.media_changes(tmp_path, {"12_1.png": []})
    assert changes["unbound_role"] == ["12_15"]
    assert changes["unavailable_role"] == ["12_14"]
    assert [r[3] for r in changes["content_changed"]] == ["p/13.png", "skill/12_1.png", "skill/12_15.png"]
    assert changes["encoding_only"][0][1] == 12
    assert changes["availability"][0][-2:] == ["HTTP404", "MEDIA"]


def test_added_native_grade_and_hidden_flag_have_their_own_keys(audit):
    ordinary = {"id": "native", "upgradeCount": 0, "assetId": "art", "isCharacterAsset": False, "libraryHidden": False}
    old = audit.card_master([ordinary])
    new = audit.card_master([{**ordinary, "libraryHidden": True}, {**ordinary, "upgradeCount": 2}])
    delta = audit.compare_native(old, new, ("libraryHidden", "assetId"))
    assert delta == {"added": [("native", 2)], "changed": [[("native", 0), ["libraryHidden"]]], "removed": []}
    with pytest.raises(ValueError, match="duplicate native"):
        audit.card_master([ordinary, ordinary])


def test_second_upgrade_requires_its_native_grade(tmp_path, audit, report):
    dump(tmp_path / "skill_cards_plus_plus.json", [])
    csv = tmp_path / "changed.csv"
    csv.write_text("id,name,upgraded\n8,c++,TRUE\n")
    cards = {8: {"upgraded": True, "internal_id": "C", "asset_id": "art"}}
    native = {("C", 2): {"assetId": "art", "name": "c++"}}
    audit.plus_rows(tmp_path, csv, cards, native, report)
    assert report["outside"]["second_upgrade"]["added"] == [8]
    assert not report["conflicts"]
    audit.plus_rows(tmp_path, csv, cards, {}, report)
    assert report["conflicts"] == [["skill", 8, "second_upgrade_binding"]]


def test_named_classes_do_not_guess_character_or_promote_hidden_grade(audit, report):
    rows = {("C", 0): 30, ("C", 1): 31}
    binding = ("art", True, {"art-hski", "art-nasr"})
    normal, hand = audit.expected_classes(rows, dict.fromkeys(rows, binding))
    assert normal == {"30_hski": 30, "30_nasr": 30, "31_hski": 31, "31_nasr": 31}
    assert set(hand) == {"30_art-hski", "30_art-nasr", "31_art-hski", "31_art-nasr"}
    data = dict(class_names=np.array(["30_hski", "30_hkne", "31_hski", "31_nasr"]), card_ids=np.array([30, 30, 31, 31]),
                visual_group_ids=np.array(["C"] * 4), upgrade_counts=np.array([0, 0, 0, 1]),
                embeddings=np.ones((4, 2)), reference_enabled=np.ones(4, dtype=bool))
    audit.check_card_rows(data, "base", {30: {"upgraded": False}, 31: {"upgraded": True}}, {30: "C", 31: "C"}, set(), normal, report)
    assert ["base", 30, "vector", "30_nasr"] in report["missing_mapping"]
    assert ["base", 30, "class_variant", "30_hkne"] in report["conflicts"]
    assert ["base", 31, "grade", "31_hski"] in report["conflicts"]


def test_reuse_requires_current_bytes_and_native_id_and_keeps_unassigned_views(tmp_path, audit, report):
    roles = {"a-hski", "a-ttmr", "a-hume", "a-jsna"}
    sprites = dict.fromkeys(roles | {"a-hkne", "b"}, "v1")
    changed = {**sprites, "a-ttmr": "v2"}
    present = {"a-ttmr", "a-jsna"}
    source = tmp_path / "good"
    source.write_bytes(b"verified")
    data = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    art = {k: ("batch", source, data) for k in roles | {"b"}}
    art["a-hume"] = "batch", tmp_path / "gone", data
    art["a-jsna"] = "batch", source, {"sha256": "00" * 32}
    key, other = ("A", 0), ("B", 1)
    bindings = {key: ("a", True, roles), other: ("b", False, {"b"})}
    pc = {"a-hkne": "ADD", "img_general_pitem_3-395": "UPDATE", "unknown": "ADD"}
    items = {bid: {"source": {"official": {"assetId": "img_general_pitem_3-395"}}} for bid in (522, 523)}
    native = {key: {"assetId": "a", "isCharacterAsset": True}, other: {"assetId": "renamed", "isCharacterAsset": False}}
    audit.source_changes(art, {key: 30, other: 32}, bindings, changed, sprites, pc, present, items, report, native)
    assert report["reuse"]["display"] == {"a-hski": {"dataset": "batch", "business_ids": [30]}}
    assert report["changes"]["new_roles"] == {"a-hkne": [30]}
    assert ["a-ttmr", "SPRITE_CHANGED", [30]] in report["changes"]["source"]
    assert ["img_general_pitem_3-395", "UPDATE", [522, 523]] in report["changes"]["source"]
    assert report["pending"]["unassigned_assets"] == ["unknown"]
    assert ["skill", "a-hume", "raw", [30]] in report["missing_image"]
    assert ["skill", "a-jsna", "raw_content", [30]] in report["conflicts"]


def item_pair():
    rows, catalog, native, text = [], {}, {}, []
    for bid, grade in ((11, False), (17, True)):
        name, ref = ("C+" if grade else "C"), f"native-{int(grade)}"
        native[ref] = dict(id=ref, assetId="img_general_pitem_3-394", isUpgraded=grade, name=name, planType="ProducePlanType_Plan1",
                           rarity="ProduceItemRarity_Ssr", libraryHidden=False, isExamEffect=True, originIdolCardId="owner",
                           originSupportCardId="")
        catalog[bid] = dict(id=bid, name=name, mode="stage", sourceType="pIdol", upgraded=grade, rarity="SSR",
                            pIdolId=100, plan="sense", effects="a + b")
        source = dict(catalog_mode="stage", catalog_plan="sense", catalog_source_type="pIdol", catalog_rarity="SSR",
                      catalog_p_idol_id=100, official=native[ref].copy())
        rows.append(dict(business_id=bid, source=source, name=name, plan="sense", kind="p_idol", upgraded=grade,
                         reference_available=True, paired_business_id=11 if grade else 17))
        text.append(dict(id=bid, name=name, paragraphs=["example"], active={**catalog[bid], "effects": "a+b"}, source_id=ref))
    return {"items": rows}, {"rows": text}, catalog, native


def test_item_pair_reuses_only_the_art_not_the_text_or_grade(audit, report):
    data, text, catalog, native = item_pair()
    audit.check_items(data, text, catalog, native, report)
    assert not report["conflicts"] and not report["missing_mapping"]
    text["rows"][1]["source_id"] = "native-0"
    text["rows"][0]["paragraphs"] = ["  "]
    catalog[17]["effects"] = "a + c"
    native["native-1"]["isUpgraded"] = False
    data["items"][1]["paired_business_id"] = None
    audit.check_items(data, text, catalog, native, report)
    assert ["text", 11, "body"] in report["missing_mapping"]
    assert ["p_item", 11, "pair", 17] in report["conflicts"]
    assert ["p_item", 17, "native_item", "native-1"] in report["conflicts"]
    assert ["text", 17, "binding", "native-0"] in report["conflicts"]


def test_pending_pair_and_event_do_not_require_or_enable_references(audit, report):
    data, text, catalog, native = item_pair()
    data["temporary_missing_references"] = {"business_ids": [11, 17], "reference_enabled": False}
    for row in data["items"]:
        row["reference_available"] = False
        row["source"].update(official=None, temporary_missing_reference={"reference_enabled": False})
    catalog[35] = {**catalog[11], "id": 35, "sourceType": "tops"}
    data["items"].append({**data["items"][0], "business_id": 35, "kind": "other", "paired_business_id": None,
                          "source": {**data["items"][0]["source"], "catalog_source_type": "tops"}})
    data["items"][-1]["source"].pop("temporary_missing_reference")
    audit.check_items(data, {"rows": []}, catalog, native, report)
    assert report["pending"]["p_item"] == [11, 17] and report["outside"]["p_item_tops"] == [35]
    assert not report["missing_mapping"] and not report["conflicts"]
    data["items"][0]["reference_available"] = data["items"][-1]["reference_available"] = True
    audit.check_items(data, text, catalog, native, report)
    assert ["p_item", 11, "unsafe_placeholder"] in report["conflicts"]
    assert ["p_item", 35, "event_enabled"] in report["conflicts"]
    assert ["text", 17, "outside_bound_scope"] in report["conflicts"]


def test_pixel_duplicates_only_reuse_verified_split_identity(audit, report):
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(stream, "PNG")
    buf = stream.getvalue()
    data = dict(p_item_ids=np.array([11, 17]), png_offsets=np.array([0, len(buf), 2*len(buf)]),
                png_bytes=np.frombuffer(buf * 2, dtype=np.uint8))
    items = {i: dict(reference_available=True, source={"official": {"id": "same"}}, upgraded=False, plan=p)
             for i, p in ((11, "sense"), (17, "logic"))}
    manifest = {"source": {"business_ids": [11, 17], "plan_to_business_id": {"sense": 11, "logic": 17}}}
    audit.verify_pictures(data, items, manifest, report)
    assert report["reuse"]["p_item_by_plan"] == [[11, 17]] and not report["conflicts"]
    items[17]["upgraded"] = True
    audit.verify_pictures(data, items, manifest, report)
    assert ["p_item", [11, 17], "unproven_shared_image"] in report["conflicts"]
    with pytest.raises(ValueError, match="reference index"):
        audit.verify_pictures({**data, "png_offsets": np.array([0, 0, 2*len(buf)])}, items, manifest, report)


def test_previous_and_compact_deltas_do_not_trust_unchanged_filenames(audit, report):
    first = {"reference_names": np.array(["10.png", "11.png"]), "top_coarse": np.array([[1], [2]])}
    more = {"reference_names": np.array(["10.png", "10.v2.png", "11.png"]), "top_coarse": np.array([[1], [9], [3]])}
    audit.previous_rows("badge", first, more, report)
    assert report["changes"]["badge"] == {"added": ["10.v2.png"], "removed": [], "changed": {"top_coarse": ["11.png"]}}
    audit.previous_rows("badge", more, first, report)
    assert report["changes"]["badge"]["removed"] == ["10.v2.png"]
    left = {"embeddings": np.ones((2, 3)), "upgrade_markers": np.ones((2, 1))}
    audit.check_parity("arena", left, left, report)
    assert not report["conflicts"]
    audit.check_parity("arena", left, {**left, "upgrade_markers": np.array([[1.], [2.]])}, report)
    assert ["arena", "compact_rows", "upgrade_markers", [1]] in report["conflicts"]


def test_disabled_row_and_half_of_an_extra_pair_are_detected(audit, report):
    data = {"reference_names": np.array(["30.png", "31.png", "30.v2.png", "T0032"]),
            "business_ids": np.array([30, 31, 30, 32]), "visual_group_ids": np.array(["C", "C", "C", "temp"]),
            "reference_enabled": np.ones(4, dtype=bool)}
    cards = {30: {"upgraded": False}, 31: {"upgraded": True}, 32: {"upgraded": False}}
    groups = {30: "C", 31: "C", 32: "temp"}
    audit.check_card_rows(data, "badge", cards, groups, {32}, {}, report)
    audit.check_badges(data, [], cards, {}, groups, report, {})
    assert ["badge", 32, "identity_or_mask", "T0032"] in report["conflicts"]
    assert ["badge", "C", "incomplete_extra_pair", [30]] in report["conflicts"]


def test_item_links_cannot_both_disappear_and_text_cannot_stay_frozen(audit, report):
    data, text, catalog, native = item_pair()
    for row in data["items"]:
        row.pop("paired_business_id")
    catalog[11]["effects"] = "a+c"
    audit.check_items(data, text, catalog, native, report)
    assert ["p_item", [11, 17], "missing_pair_links"] in report["conflicts"]
    assert ["text", 11, "binding", "native-0"] in report["conflicts"]


def test_alias_must_follow_original_art(audit, report):
    art = {name: ("source", None, {"sha256": value}) for name, value in (("a", "01"), ("b", "01"), ("c", "02"))}
    audit.check_aliases({"b": "a", "c": "a", "d": "a"}, art, report)
    assert report["counts"]["verified_raw_aliases"] == 1
    assert report["conflicts"] == [["display", "c", "alias_art", "a"]]
    assert report["review"] == [["display", "d", "unverified_alias_source", "a"]]


def test_compact_data_expands_only_in_range_unsigned_indices(tmp_path, audit, report):
    path = tmp_path / audit.MODEL / audit.GALLERIES["base"]
    path.parent.mkdir(parents=True)
    table_path = tmp_path / audit.MODEL / "shared_upgrade_markers_v1.npz"
    table = np.arange(2 * 24 * 24 * 3, dtype=np.float32).reshape((2, 24, 24, 3))
    np.savez(table_path, upgrade_marker_table=table)
    classes = path.parent / "labels.json"
    dump(classes, ["12", "13"])
    model = path.parent / "model"
    model.write_bytes(b"fixed model")

    def build(indices):
        np.savez(path, class_names=["12", "13"], card_ids=["12", "13"], upgrade_marker_indices=indices)
        spec = dict(sha256=audit.digest(path), class_table_path=classes.name, class_table_sha256=audit.digest(classes),
                    upgrade_marker_table_sha256=audit.digest(table_path))
        dump(path.parent / "manifest.json", dict(schema_version=3, gallery=spec, model=dict(path=model.name, sha256=audit.digest(model))))
        return audit.gallery(tmp_path, "base", report)[0]

    data = build(np.array([1, 0], dtype=np.uint16))
    assert np.array_equal(data["upgrade_markers"], table[[1, 0]])
    assert not report["conflicts"]
    for invalid in (np.array([0, 2], dtype=np.uint16), np.array([1, -1], dtype=np.int16)):
        with pytest.raises(ValueError, match="compact marker"):
            build(invalid)


def test_predeployment_csv_is_a_delta_not_an_activation(tmp_path, audit):
    import gzip

    catalog = {12: dict(id=12, upgraded=False, cost="1"), 13: dict(id=13, upgraded=True, cost="2"), 14: dict(id=14)}
    path = tmp_path / "primary-skill_cards.csv.gz"
    path.write_bytes(gzip.compress(b"id,upgraded,cost\n12,FALSE,1\n13,TRUE,1\n15,FALSE,0\n"))
    assert audit.catalog_delta(catalog, path) == {"added": [15], "removed": [14], "changed": [[13, ["cost"]]]}
    assert catalog[13]["cost"] == "2" and 15 not in catalog


def test_hidden_bound_card_keeps_its_grade_and_unassigned_refinement_stays_outside(audit, report):
    source = {"catalog_source_type": "pIdol", "catalog_p_idol_id": 3, "catalog_rarity": "SSR", "card_type": "active"}
    source.update(official_plan="ProducePlanType_Plan2", official_rarity="ProduceCardRarity_Ssr")
    cards = {41: dict(upgraded=False, source=source, name="item", asset_id="art", internal_id="C", plan="logic", kind="p_idol", rarity="SSR")}
    catalog = {41: dict(id=41, name="item", upgraded=False, rarity="SSR", plan="logic", pIdolId=3, sourceType="pIdol", type="active")}
    row = dict(assetId="art", name="item", libraryHidden=True, isCharacterAsset=False, isRefine=False,
               planType="ProducePlanType_Plan2", rarity="ProduceCardRarity_Ssr")
    native = {("C", 0): row, ("ref", 0): {**row, "isRefine": True, "assetId": "refine"}}
    _, disabled, enabled = audit.compare_skills(cards, catalog, native, {("C", 0): ("art", False, {"art"})}, report)
    assert enabled == {("C", 0): 41} and not disabled and not report["conflicts"]
    assert report["outside"]["display_only_grades"] == [("ref", 0)]
    source.update(official_plan=None, official_rarity=None, joint_identity={"contract": audit.CONTRACT, "business_id": 41},
                  kind_basis="catalog_source_with_joint_identity")
    audit.compare_skills(cards, catalog, native, {("C", 0): ("art", False, {"art"})}, report)
    assert report["reuse"]["native_facets"][41]["official_plan"] == "ProducePlanType_Plan2"
    source["joint_identity"]["business_id"] = 42
    audit.compare_skills(cards, catalog, native, {("C", 0): ("art", False, {"art"})}, report)
    assert ["skill", 41, "native_plan_or_rarity"] in report["conflicts"]
    catalog[41]["sourceType"] = "tops"
    audit.compare_skills(cards, catalog, native, {("C", 0): ("art", False, {"art"})}, report)
    assert ["skill", 41, "event_enabled"] in report["conflicts"]


def test_cross_library_owner_link_is_bidirectional_and_never_inferred(audit, report):
    cards = {1: {"source": {"catalog_p_idol_id": 90}, "internal_id": "direct", "upgraded": False},
             2: {"source": {"catalog_p_idol_id": 90}, "internal_id": "derived", "upgraded": True}}
    items = {3: {"source": {"catalog_p_idol_id": 90, "official": {"id": "item"}}}}
    native = {("direct", 0): {"originIdolCardId": "A"}, ("derived", 1): {"originIdolCardId": ""}}
    native_items = {"item": {"originIdolCardId": "A"}}
    audit.check_owners(cards, items, native, native_items, report)
    assert report["counts"]["joined_owners"] == 1 and not report["conflicts"]
    native_items["item"]["originIdolCardId"] = "B"
    audit.check_owners(cards, items, native, native_items, report)
    assert report["conflicts"] == [["owner", 90, "native_owner", [("skill", 1, "A"), ("p_item", 3, "B")]]]
    native_items["item"]["originIdolCardId"] = "A"
    items[3]["source"]["catalog_p_idol_id"] = 91
    audit.check_owners(cards, items, native, native_items, report)
    assert {r[1] for r in report["conflicts"]} == {90, 91}
    assert not native[("derived", 1)]["originIdolCardId"]
