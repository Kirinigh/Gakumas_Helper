"""Offline gallery coverage must not become a guessed card or item identity."""

import json
import zipfile

import cv2
import numpy as np
import pytest

from tools.deployment.compact_runtime import icons, support_features
from tools.task275.live_core_gallery_audit import (
    _drink_keys,
    bound_cards,
    enabled_ids,
    card_catalog,
    loaded_views,
    icon_coverage,
    indexed_cards,
    item_templates,
    rental_options,
    inconsistencies,
    coverage_changes,
    support_coverage,
    rendered_coverage,
)


def _card(wire, art, *, grade=0, character=False):
    return dict(id=wire, assetId=art, upgradeCount=grade, isCharacterAsset=character)


def test_compare_actual_rules_by_grade_and_level_without_treating_text_format_as_a_rule():
    from tools.task275.live_core_gallery_audit import _rule_rows

    def tables():
        return {
            "ProduceCard": [dict(id="a", upgradeCount=0, rarity="ProduceCardRarity_Ssr", isInitial=False)],
            "ProduceCardCustomize": [dict(id="b", customizeCount=n, producePoint=n*10) for n in (1, 2)],
            "ProduceCardGrowEffect": [dict(id="c", timing="turn-start")],
            "ProduceItem": [dict(id="d", isExamEffect=True)],
        }

    runtime, candidate = tables(), tables()
    runtime["ProduceCard"][0]["produceDescriptions"] = ["literal"]
    candidate["ProduceCard"][0]["rarity"] = "ProduceCardRarity_SSR"
    candidate["ProduceCardCustomize"].reverse()
    candidate["ProduceItem"].append(dict(id="e", isExamEffect=False, assetId="alt"))
    result = _rule_rows(runtime, candidate)
    assert not any(t["conflicts"] for t in result.values())
    assert result["ProduceItem"]["non_exam_only"][0]["id"] == "e"
    candidate["ProduceCard"][0]["isInitial"] = 0
    candidate["ProduceCardCustomize"][0]["producePoint"] += 1
    candidate["ProduceCardGrowEffect"][0]["timing"] = "turn-end"
    candidate["ProduceItem"][1]["isExamEffect"] = True
    report = _rule_rows(runtime, candidate)
    assert report["ProduceCard"]["conflicts"][0]["fields"] == ["isInitial"]
    assert report["ProduceCardCustomize"]["conflicts"] == [{"key": ("b", 2), "fields": ["producePoint"]}]
    assert report["ProduceCardGrowEffect"]["conflicts"][0]["fields"] == ["timing"]
    assert report["ProduceItem"]["conflicts"] == [{"key": ("e",), "only_in": "rules"}]
    candidate["ProduceCard"].append(candidate["ProduceCard"][0])
    with pytest.raises(ValueError, match="Duplicate rule identity"):
        _rule_rows(runtime, candidate)


def test_joint_rebuild_reports_a_stale_price_and_a_missing_disabled_label(tmp_path, monkeypatch):
    from tools import sync_skill_card_catalog
    from tools.task275 import live_core_gallery_audit as audit

    assets, candidate = tmp_path / "approved", tmp_path / "inventory"
    active = dict(business_id=2, internal_id="a", asset_id="card", upgraded=True)
    disabled = dict(business_id=3, internal_id=None, asset_id=None, upgraded=False)
    for root, rows in ((assets, [active, disabled]), (candidate, [active])):
        (root / "data").mkdir(parents=True)
        (root / "data/skill_card_classification.json").write_text(json.dumps({"cards": rows}), encoding="utf-8")
    (assets / "data/skill_cards.csv").write_bytes(b"1,2\r\n")
    options = assets / "data/customizations.json"
    options.write_bytes(b"[11]")

    def rebuild(data, catalog, output, *, node, options_output):
        output.write_bytes(b"1,2\n")
        options_output.write_bytes(b"[12]")
        return {"tables": {}}, [active]

    monkeypatch.setattr(sync_skill_card_catalog, "sync", rebuild)
    monkeypatch.setattr(audit, "enabled_ids", lambda *a, masked: set() if masked else {"2"})
    originals = {key: {"by_family": {"a": ["2"]}, "unbound": []} for key in audit.GALLERIES}
    _, skills = audit._paired_skills(assets, candidate, None, originals)
    assert options.read_bytes() == b"[11]"
    assert skills["changed_ids"] == ["3"]
    assert skills["stale_files"] == ["customizations.json"]
    problems = audit._paired_conflicts({"skills": skills, "rules": {}, "item_text": {"status": "REVIEW"},
                                        "gallery_views": {"status": "REVIEW", "issues": {"inventory.hand": "marker"}},
                                        "formation_items": {"unbound": ["7"]},
                                        "cultivation_items": {"counts": {"unresolved": 1, "no_fixed_counter": 2}}})
    assert set(problems) == {"paired.customizations.json", "paired.skill_identity", "paired.gallery.masked",
                             "paired.item_text", "paired.gallery_views", "paired.cultivation_items.unresolved",
                             "paired.formation_items.unbound"}


def test_formation_art_is_counted_once_and_each_grade_still_needs_the_right_alias(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agent.live_decision import idol_road_formation as formation
    from tools.task275.live_core_gallery_audit import _formation_items

    rows = [dict(id=wire, assetId="extra", libraryHidden=False, isExamEffect=True, isUpgraded=grade)
            for wire, grade in (("one", False), ("two", True))]
    forms = [dict(business_id=n, official_id=row["id"], asset_name="extra", plan="free", upgraded=row["isUpgraded"])
             for n, row in enumerate(rows)]
    keys = ["extra"]
    mapped = {plan: {"0": "one", "1": "two"} for plan in formation.PlanType}
    monkeypatch.setattr(formation, "_formation_memory_icon_library", lambda d, size: (SimpleNamespace(keys=keys), 0, 0))
    monkeypatch.setattr(formation, "_arena_memory_items", lambda d: (forms, {"extra": object()}))
    monkeypatch.setattr(formation, "_arena_memory_aliases", lambda d, plan: ({}, mapped[plan], {}))
    report = _formation_items(tmp_path, rows)
    assert report["shared_art"] == ["extra"] and report["shared_forms"] == 2
    assert report["shared_bindings"] == {"0": ["one", "extra", "free", False], "1": ["two", "extra", "free", True]}
    assert not report["missing_visible_exam"] and not report["unbound"]
    mapped[formation.PlanType.LOGIC]["1"] = "one"
    assert _formation_items(tmp_path, rows)["unbound"] == ["1"]
    assert "1" not in _formation_items(tmp_path, rows)["shared_bindings"]
    rows[0]["isUpgraded"] = True
    assert _formation_items(tmp_path, rows)["unbound"] == ["0", "1"]
    keys.clear()
    assert _formation_items(tmp_path, rows)["missing_visible_exam"] == ["extra"]


def test_offline_item_audit_uses_the_runtime_cultivation_plan_codes():
    from tools.audit_cultivation_p_items import _PLANS as offline
    from agent.live_decision.cultivation_maa_exam import _PLANS as active

    assert offline == active


def test_role_suffix_only_covers_declared_families_and_retains_missing_variants():
    cards = [_card("one", "act", character=True), _card("two", "sup"), _card("three", "ido")]
    names, _ = card_catalog(cards, [{"id": "tower-hkne"}, {"id": "tower-hmsz"}])
    labels = ["act-hmsz", "act-nasr", "sup-hkne", "ido", "ido_mid-hkne-01"]
    result = indexed_cards(names, labels, [0, 1, 2, 0, 3])
    assert result["families"] == 2
    assert result["missing_families"] == ["two"]
    assert result["missing_keys"] == ["act-hkne", "sup"]
    assert result["extra_keys"] == ["act-nasr", "ido_mid-hkne-01", "sup-hkne"]
    assert result["shared_across_families"] == [("one", "three")]


def test_role_variants_sharing_pixels_do_not_inflate_family_count():
    names, _ = card_catalog([_card("one", "men", character=True)], [{"id": "tower-amao"}, {"id": "tower-ttmr"}])
    result = indexed_cards(names, ["men-amao", "men-ttmr"], [4, 4])
    assert result["families"] == 1
    assert result["shared_across_families"] == []


@pytest.mark.parametrize("other", [_card("two", "art"), _card("one", "art"), _card("one", "another", grade=1)])
def test_conflicting_master_never_creates_an_alias(other):
    with pytest.raises(ValueError):
        card_catalog([_card("one", "art"), other], [{"id": "tower-hkne"}])


def test_gkh_binding_needs_enabled_id_asset_and_exact_grade():
    forms = {("master", 0): "art", ("hidden", 0): "ref"}
    classification = [
        dict(business_id=1, internal_id="master", asset_id="art", upgraded=False),
        dict(business_id=2, internal_id="other", asset_id="art", upgraded=False),
        dict(business_id=3, internal_id="master", asset_id="other", upgraded=False),
        dict(business_id=4, internal_id="master", asset_id="art", upgraded=True),
        dict(business_id=5, internal_id="hidden", asset_id="ref", upgraded=False),
    ]
    result = bound_cards(forms, classification, {"1", "2", "3", "4"})
    assert result["by_family"] == {"master": ["1"]}
    assert result["unbound"] == ["2", "3", "4"]
    assert result["missing_families"] == ["hidden"]


def test_gallery_reads_only_active_ids_and_rejects_inconsistent_states(tmp_path):
    path = tmp_path / "gallery.npz"
    rows = [dict(business_id=1, upgraded=False), dict(business_id=2, upgraded=True)]
    np.savez(path, card_ids=["1", "1", "2"], reference_enabled=[True, True, False], upgrade_counts=[0, 0, 1])
    assert enabled_ids(path, rows) == {"1"}
    assert enabled_ids(path, rows, masked=True) == {"1"}
    np.savez(path, card_ids=["1"], upgrade_counts=[0])
    assert enabled_ids(path, rows, masked=True) == {"1"}
    np.savez(path, card_ids=["1", "1"], reference_enabled=[True, False])
    with pytest.raises(ValueError, match="Mixed"):
        enabled_ids(path, rows)
    np.savez(path, card_ids=["1"], reference_enabled=[True], upgrade_counts=[1])
    with pytest.raises(ValueError, match="grade"):
        enabled_ids(path, rows)


def test_icon_coverage_keeps_hidden_and_non_exam_gaps_separate():
    items = [
        dict(assetId="shared", libraryHidden=False, isExamEffect=True, isUpgraded=grade)
        for grade in (False, True)
    ] + [
        dict(assetId="hidden", libraryHidden=True, isExamEffect=True),
        dict(assetId="produce", libraryHidden=False, isExamEffect=False),
        dict(assetId="missing", libraryHidden=False, isExamEffect=True),
    ]
    result = icon_coverage(items, {"shared", "missing-thumb"})
    assert result["covered"] == 1
    assert (result["visible"], result["covered_visible"]) == (3, 1)
    mixed = icon_coverage(items, {"shared", "hidden"})
    assert (mixed["covered"], mixed["covered_visible"]) == (2, 1)
    assert result["extra"] == ["missing-thumb"]
    assert result["missing"] == ["hidden", "missing", "produce"]
    assert result["missing_visible"] == ["missing", "produce"]
    assert result["missing_visible_exam"] == ["missing"]


def test_drink_catalog_needs_loose_or_packaged_source_and_unique_assets(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "tea.png").touch()
    (tmp_path / "1.png").touch()
    manifest = tmp_path / "manifest.json"
    files = {"1": "water.png", "2": "tea.png", "3": "latte.png"}
    manifest.write_text(json.dumps(dict(ids=list(files), source_files=files)), encoding="utf-8")
    assert _drink_keys(tmp_path, pack) == {"water", "tea"}
    files["3"] = "tea.png"
    manifest.write_text(json.dumps(dict(ids=list(files), source_files=files)), encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent"):
        _drink_keys(tmp_path, pack)


def test_memory_requires_real_loaded_images_and_keeps_distinct_families():
    names = {"red": "one", "blue": "two", "white": "three"}
    images = np.zeros((2, 48, 48, 3), np.uint8)
    other = {"hand": {"by_family": {"three": ["5"]}}}
    missing = rendered_coverage(names, set(names.values()), None, other)
    assert missing["physical"] == 0 and missing["families"] == 0
    actual = rendered_coverage(names, set(names.values()), (["red", "blue"], images), other)
    assert actual["physical"] == 1 and actual["families"] == 2
    assert actual["shared_across_families"] == [("one", "two")]
    assert actual["other_references"] == {"three": ["hand"]}
    assert actual["missing_visible"] == ["three"]
    images[0, -1, -1, 2] = 1
    assert rendered_coverage(names, set(), (["red", "blue"], images), {})["physical"] == 2
    with pytest.raises(ValueError, match="memory"):
        rendered_coverage(names, set(), (["red", "blue"], images[:, :12]), {})


def test_reader_mismatch_does_not_hide_behind_the_archived_labels(monkeypatch):
    from agent.production.vision import deck, prebuilt_card_art

    monkeypatch.setattr(prebuilt_card_art, "gray", lambda key: None)
    monkeypatch.setattr(prebuilt_card_art, "art", lambda: None)
    monkeypatch.setattr(deck, "_grid_art_index", lambda: (["card"], np.ones((1, 6))))
    names = {"card-hrnm": "skill"}
    assert indexed_cards(names, ["card-hrnm"], [0])["families"] == 1
    views = loaded_views(names, {"skill", "missing"}, None)
    assert views["grid"] == {"labels": 1, "families": 1, "visible": 2, "covered_visible": 1,
                             "missing_visible": ["missing"]}
    assert views["hand"]["labels"] == 0
    items = {"covered": 12, "sources": {"declared_without_pixels": [], "unusable_by_size": {"44": []}}}
    support = dict(field_conflicts={}, invalid_limits=[], index_without_pixels=[], pixels_without_index=[],
                   missing_ids=["uncollected"], rental=dict(missing_options=[], extra_options=[],
                                                         inconsistent_options=[], unavailable=[]))
    report = dict(readers=views, support=support, hiro_items=items, gkh_items=items)
    assert inconsistencies(report) == ["readers.hand", "readers.enchant", "readers.memory_art", "readers.memory_rendered"]
    report["readers"] = {"grid": views["grid"]}
    assert not inconsistencies(report)
    support["source_differences"] = {"hiro": [], "masked": ["one"]}
    support["rental"]["missing_options"] = ["expected"]
    assert inconsistencies(report) == ["support.source_differences.masked", "support.rental.missing_options"]


def test_offline_role_holds_explain_only_missing_views_with_decoded_art(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from agent.production.vision import deck, prebuilt_card_art

    names = {"art-hkne": "one", "art-hrnm": "one", "art-hmsz": "one"}
    templates = (["art-hkne", "art-hrnm"], np.ones((2, 6)))
    monkeypatch.setattr(prebuilt_card_art, "gray", lambda key: templates)
    monkeypatch.setattr(prebuilt_card_art, "art", lambda: templates)
    monkeypatch.setattr(prebuilt_card_art, "extra_paths", lambda *, unframed: [
        tmp_path / "skill_card_art_no_render/art-hkne.png", tmp_path / "skill_card_art_no_cell/art-hrnm.png",
        tmp_path / "skill_card_art_no_render/art-hmsz.png",
    ])
    monkeypatch.setattr(deck, "_grid_art_index", lambda: None)
    sides = SimpleNamespace(names=["art-hkne"], pixels=np.ones((1, 6)))
    monkeypatch.setattr(deck, "_exam_cell_index", lambda: (sides, None))
    views = loaded_views(names, {"one"}, (["art-hrnm"], np.ones((1, 6))))
    assert views["memory_rendered"]["missing_role_keys"] == ["art-hkne", "art-hmsz"]
    assert views["memory_rendered"]["withheld_role_keys"] == ["art-hkne"]
    assert views["exam_cell_art"]["withheld_role_keys"] == ["art-hrnm"]
    assert "withheld_role_keys" not in views["memory_art"]


def test_reader_role_gaps_are_not_carried_over_to_the_family_only_grid(monkeypatch):
    from agent.production.vision import deck, prebuilt_card_art

    names = {"card-hrnm": "one", "card-hmsz": "one", "other-hmsz": "hidden", "art": "two"}
    monkeypatch.setattr(prebuilt_card_art, "gray", lambda key: (["card-hrnm", "art"], np.ones((2, 6))))
    monkeypatch.setattr(prebuilt_card_art, "art", lambda: None)
    monkeypatch.setattr(deck, "_grid_art_index", lambda: (["card", "art"], np.ones((2, 6))))
    views = loaded_views(names, {"one", "two"}, None)
    assert views["hand"]["missing_visible"] == []
    assert views["hand"]["missing_role_keys"] == ["card-hmsz"]
    assert views["memory_art"]["missing_role_keys"] == ["card-hmsz", "card-hrnm"]
    assert "missing_role_keys" not in views["grid"]


def test_rendered_visibility_counts_distinct_visible_families_including_unindexed_ones():
    names = {"primary": "a", "other-role": "a", "unlisted": "b"}
    gallery = (list(names), np.zeros((3, 48, 48, 3), np.uint8))
    report = rendered_coverage(names, {"a", "new"}, gallery, {})
    assert report["families"] == 2 and report["labels"] == 3
    assert (report["covered_visible"], report["visible"]) == (1, 2)
    assert report["missing_visible"] == ["new"]


def test_coverage_changes_show_equal_count_swaps_without_assuming_old_report_coverage():
    icons = {key: {"missing_visible": []} for key in ("hiro_items", "gkh_items", "hiro_drinks", "gkh_drinks")}

    def snapshot(key):
        return dict(**icons, support={"missing_ids": [key]}, readers={"hand": {"missing_visible": []}},
                    gkh={"hand": {"by_family": {key: ["2"]}, "unbound": []}},
                    paired={"item_text": {"missing_ids": []}, "cultivation_items": {"review": {}}})

    a, b = snapshot("old"), snapshot("new")
    b["readers"]["hand"]["missing_role_keys"] = ["new-hrnm"]
    a["paired"]["cultivation_items"]["review"]["local_text_conflicts"] = [123]
    delta = coverage_changes(a, b)
    assert delta["not_compared"] == ["readers.hand.missing_role_keys"]
    assert delta["changes"] == {
        "support.missing_ids": {"added": ["new"], "removed": ["old"]},
        "gkh.hand.bindings": {"added": [("new", "2")], "removed": [("old", "2")]},
        "cultivation_items.local_text_conflicts": {"added": [], "removed": [123]},
    }
    assert coverage_changes(b, b) == {"changes": {}, "not_compared": []}


def test_same_size_p_item_changes_are_visible_without_conflating_counts_and_ids():
    def snapshot(grade, limit, native):
        paired = {
            "item_text": {"missing_ids": []},
            "formation_items": {"missing_visible_exam": [], "unbound": [],
                                "shared_bindings": {"5": ["id", "art", "sense", grade]}},
            "cultivation_items": {"owned_counters": {"id": ["art", limit]},
                                  "review": {"master_only": [native]}},
        }
        icons = {name: {"missing_visible": []} for name in ("hiro_items", "gkh_items", "hiro_drinks", "gkh_drinks")}
        return dict(**icons, support={"missing_ids": []}, readers={}, gkh={}, paired=paired)

    old, now = snapshot(False, 3, 10), snapshot(True, 2, 20)
    changes = coverage_changes(old, now)["changes"]
    assert changes["formation_items.shared_bindings"]["removed"] == [("5", "id", "art", "sense", False)]
    assert changes["cultivation_items.owned_counters"] == {
        "removed": [("id", "art", 3)], "added": [("id", "art", 2)]}
    assert changes["cultivation_items.master_only"] == {"removed": [10], "added": [20]}
    del old["paired"]["cultivation_items"]["owned_counters"]
    del old["paired"]["formation_items"]["shared_bindings"]
    assert coverage_changes(old, now)["not_compared"] == [
        "cultivation_items.owned_counters", "formation_items.shared_bindings"]


def _tile(level):
    image = np.full((48, 96, 4), level, np.uint8)
    image[:, :, 3] = 255
    image[:, :32, :3] = 254
    return cv2.imencode(".png", image)[1].tobytes()


def _support(tmp_path):
    loose, bank = tmp_path / "original", tmp_path / "bank"
    loose.mkdir()
    bank.mkdir()
    rows, metadata = [], {}
    for i in (1, 2):
        card = dict(id=f"s_card-2-{i:04}", name=f"skill{i}", type="SupportCardType_Dance", rarity="SR")
        stem = f"img_general_csprt-2-{i:04}_thumb-landscape"
        metadata[stem] = card
        (loose / (stem + ".png")).write_bytes(_tile(i * 60))
        rows.append(dict(card, assetId=f"csprt-2-{i:04}", supportCardLevelLimitId="sr"))
    levels = [dict(id="sr", rank=f"SupportCardLevelLimitRank__{n}" if n else "SupportCardLevelLimitRank_Unknown",
                   levelLimit=30 + 5*n) for n in range(5)]
    support_features(sorted(loose.glob("*.png"), reverse=True), bank / "support_features.npz")
    (bank / "index.json").write_text(json.dumps(metadata), encoding="utf-8")
    return loose, bank, rows, levels


def test_support_crosschecks_per_view_by_key_even_when_generation_order_differs(tmp_path):
    loose, bank, rows, levels = _support(tmp_path)
    good = support_coverage(bank, rows, levels, source=loose)
    assert good["bound"] == 2
    assert good["source_differences"] == {"hiro": [], "masked": [], "qualifier": []}
    key = "img_general_csprt-2-0002_thumb-landscape"
    (loose / (key + ".png")).write_bytes(_tile(8))
    changed = support_coverage(bank, rows, levels, source=loose)
    assert changed["source_differences"] == {"hiro": [key], "masked": [key], "qualifier": [key]}


def test_separate_support_sources_must_reproduce_all_views_once(tmp_path):
    loose, bank, rows, levels = _support(tmp_path)
    extra = tmp_path / "supplement"
    extra.mkdir()
    one = next(loose.glob("*.png"))
    with pytest.raises(ValueError, match="No support PNGs"):
        support_coverage(bank, rows, levels, source=[loose, extra])
    payload = one.read_bytes()
    one.rename(extra / one.name)
    result = support_coverage(bank, rows, levels, source=[loose, extra])
    assert result["bound"] == 2 and not any(result["source_differences"].values())
    one.write_bytes(payload)
    with pytest.raises(ValueError, match="Duplicate support artwork"):
        support_coverage(bank, rows, levels, source=[loose, extra])


def test_support_index_cannot_supply_missing_art_metadata_or_levels(tmp_path):
    loose, bank, rows, levels = _support(tmp_path)
    rows[0]["rarity"] = "SSR"
    first = "img_general_csprt-2-0001_thumb-landscape"
    report = support_coverage(bank, rows, levels)
    assert report["missing_ids"] == [rows[0]["id"]]
    assert report["field_conflicts"] == {first: ["rarity"]}
    assert len(support_coverage(bank, rows, levels[:-1])["invalid_limits"]) == 2
    with pytest.raises(ValueError, match="level"):
        support_coverage(bank, rows, [*levels, levels[0]])
    (loose / "index.json").write_bytes((bank / "index.json").read_bytes())
    (loose / (first + ".png")).unlink()
    report = support_coverage(loose, rows, levels)
    assert report["index_without_pixels"] == [first] and report["bound"] == 1


def test_support_dropdown_covers_all_plans_and_does_not_repeat_a_card():
    cases = [{"name": "none"}]
    for name, target in (("a", "a"), ("a", "a"), ("c", "b")):
        cases.append(dict(name=name, pipeline_override={"ProduceHifRentalSettings": {"attach": {"support_id": target}}}))
    cards = [dict(id="a", planType="A"), dict(id="b", planType="B")]
    result = rental_options(cases, cards, ["b"])
    assert result["missing_options"] == ["b"] and result["extra_options"] == ["c"]
    assert result["inconsistent_options"] == ["a", "c"]
    assert result["unavailable"] == ["b"]
    all_plans = [dict(name=k, pipeline_override={"ProduceHifRentalSettings": {"attach": {"support_id": k}}})
                 for k in ("a", "b")]
    assert rental_options(all_plans, cards, []) == dict(allowed=2, options=2, missing_options=[], extra_options=[],
                                                       inconsistent_options=[], unavailable=[])


@pytest.mark.parametrize("hud", [False, True])
def test_item_templates_use_real_masks_and_every_size(tmp_path, hud):
    pictures = [tmp_path / (label + ".png") for label in ("abc", "def")]
    for i, path in enumerate(pictures):
        image = np.zeros((80, 80, 4), dtype=np.uint8)
        image[10:70, 10:70] = (i * 80, 100, 120, 255)
        path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    packed = tmp_path / "packed"
    packed.mkdir()
    icons(pictures, packed / ("hud.library" if hud else "pitem.library"), hud=hud)
    if hud:
        entries = [dict(asset_name="abc", business_id=6), dict(asset_name="abc", business_id=7)]
        (packed / "crosswalk.json").write_text(json.dumps(entries), encoding="utf-8")
    else:
        (packed / "index.json").write_text('{"abc": "name"}', encoding="utf-8")
    keys, report = item_templates(packed, hud=hud)
    assert keys == {"abc", "def"}
    assert report["pixels_without_declaration"] == ["def"]
    assert all(not values for values in report["unusable_by_size"].values())
    assert ("52" in report["unusable_by_size"]) == hud


def test_item_metadata_without_pixels_stays_missing(tmp_path):
    (tmp_path / "index.json").write_text('{"old": "name"}', encoding="utf-8")
    keys, result = item_templates(tmp_path)
    assert not keys and result["declared_without_pixels"] == ["old"]


@pytest.mark.parametrize(("order", "reason"), [(["icon", "icon"], "index"), (["icon"], "Unpaired")])
def test_bad_item_order_or_lost_view_does_not_count_as_installed(tmp_path, order, reason):
    with zipfile.ZipFile(tmp_path / "pitem.library", "w") as archive:
        archive.writestr("order.json", json.dumps(order))
        archive.writestr("44/icon", _tile(3))
    with pytest.raises(ValueError, match=reason):
        item_templates(tmp_path)
