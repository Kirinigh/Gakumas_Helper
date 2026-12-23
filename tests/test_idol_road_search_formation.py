"""Offline tests for the tower-only reader and the binding to the selected physical cards."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import hiro_runtime, idol_road_maa
from agent.idol_road_search import formation, navigation
from agent.idol_road_search.stage import StageReading
from agent.idol_road_search.store import fingerprint
from agent.idol_road_search.engine import TowerEngine
from agent.live_decision.idol_road_formation import scrolled_formation_row_top
from agent.live_decision.high_score.contracts import PlanType
from agent.live_decision.idol_road_card_rules import tower_stage_timeline

pytestmark = pytest.mark.skipif(not hiro_runtime.hiro_runtime_root().is_dir(), reason="requires the pinned Hiro master")


def screen_rows(page, *, layer=8, name="有村麻央", params=True, recommended="好調"):
    db = formation.catalog()
    config = db.tables.layer_exam("tower_001-amao", 8, "exam_parameter_buff")["exam"]["produce_exam_battle_config_id"]
    totals = (1500, 2300, 2800)
    bonuses = db.tables.score_bonus_permils(config, totals)
    labels = [(f"STAGE {layer}", 90, 64), ("挑戦する", 360, 1090), (f"{page}/2", 360, 675),
              ("おすすめ効果", 130, 955), (recommended, 139, 1003)]
    if page == 1:
        labels.extend([("ターン", 293, 96), ("12", 291, 51), ("体力", 436, 545), ("75", 436, 580),
                       (name, 282, 406), ("学園生活", 270, 374)])
        for y, total, bonus in zip((401, 458, 519), totals, bonuses, strict=True):
            labels.append((f"{bonus // 10}%", 633, y))
            if params:
                labels.append((str(total), 539, y))
    return [dict(text=text, box=(x - 20, y - 10, 40, 20)) for text, x, y in labels]


def formation_host(monkeypatch, *, idol="i_card-amao-1-000", params=True):
    db = formation.catalog()
    tower, mechanic, _ = db.idol_key(idol)
    name = db.names[db.idols[idol]["characterId"]]
    variants = db.master.gimmick_variants("tower_001", mechanic, 8)
    bound = db.tables.layer_exam(tower, 8, mechanic)["exam"]
    identity = bound["produce_exam_gimmick_effect_group_id"] or variants[0]
    host = SimpleNamespace(page=1, pages={1: screen_rows(1, name=name, params=params), 2: screen_rows(2)})
    host.cards = [dict(id="p_card-01-act-1_002", upgrade_count=1),
                  dict(id="p_card-01-act-1_002", upgrade_count=1)]
    host.inspect_formation_effects = Mock(return_value=tower_stage_timeline(8, identity))
    first, second = np.zeros((2, 1280, 720, 3), np.uint8)

    def show_page(point, page):
        assert point == ((457, 675) if page == 2 else (263, 675))
        host.page = page
        return first if page == 1 else second

    def poll(reader, purpose, **kwargs):
        result = reader(first if host.page == 1 else second)
        if result is None:
            raise TimeoutError(purpose)
        return result

    host.show_page = show_page
    host.poll = poll
    host.formation_ocr = lambda frame: host.pages[1 if frame is first else 2]
    host.click = Mock(side_effect=AssertionError("unexpected challenge input"))
    monkeypatch.setattr(formation, "read_formation_fixed_item_assets", lambda *_: ())
    monkeypatch.setattr(formation, "item_ids", lambda *_: [])
    monkeypatch.setattr(formation, "read_cards", lambda *_, **__: deepcopy(host.cards))
    return host


def test_recheck_reads_both_pages_including_each_copy_and_never_challenges(monkeypatch):
    host = formation_host(monkeypatch)
    branches = formation.official_cards()[("p_card-01-act-1_002", 1)]["produceCardCustomizeIds"]
    for index, card in enumerate(host.cards):
        card["customizes"] = [dict(id=branches[index], customize_count=1)]
    doc = formation.read_formation(host, target="有村 麻央", layer=0, report=Mock())
    assert formation.catalog().validate(doc).config_bound
    assert [c["customizes"][0]["id"] for c in doc["produce_cards"][:2]] == branches[:2]
    engine = TowerEngine(doc)
    first, second = engine.setup["opening"]["deck"][:2]
    assert first["guid"] != second["guid"]
    assert first["customizeGrowEffectIds"] != second["customizeGrowEffectIds"]
    formation.recheck_formation(host, doc, report=Mock())
    assert host._observed_formation == (formation.tower_game_day(), fingerprint(doc))
    host.cards.reverse()
    with pytest.raises(ValueError, match="编成已改变"):
        formation.recheck_formation(host, doc, report=Mock())
    assert host._observed_formation is None
    assert host.inspect_formation_effects.call_count == 3
    host.click.assert_not_called()


def test_uniquely_resolved_stage_does_not_require_an_extra_prebinding(monkeypatch):
    host = formation_host(monkeypatch, idol="i_card-ssmk-1-000")
    doc = formation.read_formation(host, target="紫雲清夏", layer=8, report=Mock())
    assert not formation.catalog().validate(doc).config_bound
    doc["config_bound"] = True
    assert not formation.catalog().validate(doc).config_bound
    host.prepare = Mock()
    host.show_page = Mock(side_effect=AssertionError("duplicate formation read"))
    engine = TowerEngine(doc)
    formation.prepare_battle(host, engine)
    host.prepare.assert_called_once()
    assert host.prepare.call_args.args == ("recorded",)
    host.click.assert_not_called()


def test_prepared_reader_does_not_route_recorded_to_the_native_simulator(monkeypatch):
    host = formation_host(monkeypatch)
    doc = formation.read_formation(host, target="", layer=8, report=Mock())
    engine = TowerEngine(doc)
    monkeypatch.setattr(idol_road_maa, "adapt_hif_context", lambda context, **_: context)
    battle = idol_road_maa.IdolRoadMaaBattle(SimpleNamespace(), lambda _: False, log=Mock())
    battle._art = Mock()
    battle._observed_formation = host._observed_formation
    formation.prepare_battle(battle, engine)
    assert battle.algorithm == "recorded"
    assert battle.native_session is battle.native_rules is None
    assert battle.deck_ids[:2] == ("25", "25")
    assert all(cid in battle.card_catalog.cards[face] for cid, face in zip(battle.deck_ids, engine.faces, strict=True))
    assert not idol_road_maa.supports_native_policy("recorded")
    engine.faces = engine.faces[:-1]
    with pytest.raises(ValueError, match="基础卡组"):
        formation.prepare_battle(battle, engine)


@pytest.mark.parametrize("change", ["recommendation", "no_timeline"])
def test_fixed_binding_survives_optional_missing_or_advisory_evidence(monkeypatch, change):
    host = formation_host(monkeypatch)
    expected = formation.read_formation(host, target="", layer=8, report=Mock())
    if change == "recommendation":
        host.pages[2] = screen_rows(2, recommended="好印象")
    else:
        host.inspect_formation_effects.return_value = None
    assert formation.read_formation(host, target="", layer=8, report=Mock()) == expected
    host.click.assert_not_called()


@pytest.mark.parametrize("change", ["day", "idol", "layer", "parameters"])
def test_conflicting_formation_read_discards_earlier_evidence(monkeypatch, change):
    if change == "parameters":
        host = formation_host(monkeypatch, idol="i_card-ssmk-1-000", params=False)
    else:
        host = formation_host(monkeypatch)
    host._observed_formation = ("old", "old")
    target = ""
    if change == "day":
        monkeypatch.setattr(formation, "tower_game_day", Mock(side_effect=["first", "second"]))
    elif change == "idol":
        target = "紫雲清夏"
    elif change == "layer":
        host.pages[2] = screen_rows(2, layer=9)
    with pytest.raises(ValueError):
        formation.read_formation(host, target=target, layer=8, report=Mock())
    assert host._observed_formation is None
    host.click.assert_not_called()


def test_known_config_does_not_authorize_another_gimmick_or_rival(monkeypatch):
    host = formation_host(monkeypatch)
    doc = formation.read_formation(host, target="", layer=8, report=Mock())
    db = formation.catalog()
    menu = db.master.gimmick_variants("tower_001", doc["mechanic"], 8)
    stage = db.validate(doc)
    other = next(x for x in menu if x != stage.gimmick)
    fixed = db.tables.stage_items_for(other, "tower_001", stage.mechanic, stage.layer)
    with pytest.raises(ValueError, match="机关"):
        db.validate(dict(doc, produce_item_ids=fixed, exam=dict(
            doc["exam"], produce_exam_gimmick_effect_group_id=other, produce_item_ids=fixed)))
    with pytest.raises(ValueError, match="对手组"):
        db.validate(dict(doc, exam=dict(doc["exam"], produce_exam_battle_npc_group_id=stage.npc_group[:-1] + "9")))
    with pytest.raises(ValueError, match="固定道具"):
        db.validate(dict(doc, produce_item_ids=[next(iter(db.fixed_assets))]))
    with pytest.raises(ValueError, match="机关"):
        db.resolve(StageReading(doc["idol_card_id"], 8, 12, (1000,) * 3, None, other,
                                tuple(db.fixed_assets[k] for k in fixed)))


def test_same_art_keeps_separate_customizations_and_needs_consistent_grade(monkeypatch):
    image = np.full((1280, 720, 3), 230, np.uint8)
    for x in (120, 211):
        image[375:459, x:x + 82] = (240, 160, 45)
        image[400:408, x + 60:x + 68] = (0, 0, 255)
    tooltip = image.copy()
    tooltip[300:460, 20:370] = 255
    host = SimpleNamespace(selected=None, jobs=[])
    host.capture = lambda: image if host.selected is None else tooltip
    host.poll = lambda reader, *_, **__: reader(host.capture())

    def click(point, *, purpose):
        host.jobs.append(purpose)
        host.selected = point[0] if purpose == "tower-card-detail" else None
        return len(host.jobs)

    def ocr(frame):
        assert frame is tooltip
        body = ["パラメータ+15", "好調3ターン"] if host.selected == 161 else ["スコア+9", "好調4ターン"]
        return [SimpleNamespace(text=line, box=(42, 315 + i * 32, 165, 20))
                for i, line in enumerate(["軽い足取り+", *body])]

    host.click, host.ocr = click, ocr
    matcher = formation.load_formation_thumbnail_matcher()
    monkeypatch.setattr(matcher, "identify", lambda *_: "25")
    monkeypatch.setattr(formation, "badge_count", lambda frames, box: 1)
    monkeypatch.setattr(formation.time, "sleep", lambda _: None)
    result = formation.read_cards(host, image, PlanType.SENSE, fourth=False, bottom=False, report=Mock())
    assert [c["id"] for c in result] == ["p_card-01-act-1_002"] * 2
    assert [c["upgrade_count"] for c in result] == [1, 1]
    assert "lesson_add-6" in result[0]["customizes"][0]["id"]
    assert "parameter_buff_turn_add-1" in result[1]["customizes"][0]["id"]
    assert host.jobs == ["tower-card-detail", "tower-close-card-detail"] * 2
    image[400:408, 180:188] = 230
    with pytest.raises(ValueError, match="主数据不匹配"):
        formation.read_cards(host, image, PlanType.SENSE, fourth=False, bottom=False, report=Mock())
    assert len(host.jobs) == 4
    image[400:408, 180:188] = (0, 0, 255)
    # An uncustomized copy needs only an exact grade and identity.
    monkeypatch.setattr(formation, "badge_count", lambda frames, box: 0)
    plain = formation.read_cards(host, image, PlanType.SENSE, fourth=False, bottom=False, report=Mock())
    assert len(plain) == 2 and all("customizes" not in card for card in plain)
    assert len(host.jobs) == 4


@pytest.mark.parametrize(("cid", "plan", "body", "cost", "effect"), [
    (113, PlanType.SENSE, "好調8ターン", 3, "parameter_buff_turn_add-1"),
    (113, PlanType.SENSE, "好調7ターン", 1, "cost_reduce-2"),
    (173, PlanType.LOGIC, "好印象+10", None, "review_add-3"),
    (259, PlanType.LOGIC, "好印象+8\nやる気+4", None, "review_add-3"),
    (297, PlanType.LOGIC, "やる気+7\n好印象+5", None, "aggressive_add-3"),
    (339, PlanType.LOGIC, "好印象の230%分パラメータ上昇\n元気の70%分パラメータ上昇", None,
     "lesson_depend_exam_review_add-800"),
    (393, PlanType.ANOMALY, "元気+10", 0, "cost_reduce-2"),
    (35, PlanType.SENSE, "パラメータ+29", 4, "lesson_add-6"),
])
def test_effect_mapping_survives_reordered_local_branches(cid, plan, body, cost, effect):
    card = formation.official_cards()[formation.gallery_faces(plan)[cid]]
    costs = (cost,) * 3 if cost is not None else None
    resolved = formation.resolve_customizations(cid, card, card["name"] + "\n" + body, 1, costs)
    assert len(resolved) == 1 and resolved[0]["customize_count"] == 1
    assert effect in resolved[0]["id"]


def test_customization_rejects_wrong_card_and_inconsistent_cost():
    card = formation.official_cards()[formation.gallery_faces(PlanType.SENSE)[113]]
    with pytest.raises(ValueError, match="标题"):
        formation.resolve_customizations(113, card, "別のカード+\n好調8ターン", 1, (3, 3, 3))
    body = "始まりの合図+\n好調7ターン"
    resolved = formation.resolve_customizations(113, card, body, 1, (1, 3, 1))
    assert "cost_reduce-2" in resolved[0]["id"]
    for costs in ((1, 3, None), (3, 3, 1)):
        with pytest.raises(formation.ArenaCatalogError):
            formation.resolve_customizations(113, card, body, 1, costs)


@pytest.mark.parametrize("cid, plan, text, count, expected", [
    (778, PlanType.LOGIC, '好印象が6以上の場合、使用可\n好印象強化+200%（4ターン）\n以降の4ターンの間、直接効果で好印象が増加後、好印象の100%分パラメータ上昇',
     1, 'p_card_custom-wrapper-p_card-02-act-3_187-a-01'),
    (778, PlanType.LOGIC, '好印象が10以上の場合、使用可\n好印象強化+200%（4ターン）\n以降の4ターンの間、直接効果で好印象が増加後、好印象の130%分パラメータ上昇',
     1, 'p_card_custom-wrapper-p_card-02-act-3_187-b-01'),
    (625, PlanType.SENSE, '集中が10以上の場合、次のターン\n好調が12ターン以上の場合、2ターン後',
     1, 'p_card_custom-wrapper-p_card-01-sup-3_160-b-01'),
    (625, PlanType.SENSE, '集中が15以上の場合、次のターン\n好調が8ターン以上の場合、2ターン後',
     1, 'p_card_custom-wrapper-p_card-01-sup-3_160-a-01'),
    (778, PlanType.LOGIC, '好印象が10以上の場合、使用可\n好印象強化+200%（4ターン）\n以降の4ターンの間、直接効果で好印象が増加後、好印象の100%分パラメータ上昇',
     1, None),
    (778, PlanType.LOGIC, '好印象が6以上の場合、使用可\n好印象強化+200%（4ターン）\n以降の4ターンの間、直接効果で好印象が増加後、好印象の130%分パラメータ上昇',
     1, None),
    (778, PlanType.LOGIC, '好印象が10以上の場合、使用可\n好印象強化+200%（4ターン）\n以降の4ターンの間、直接効果で好印象が増加後、好印象の130%分パラメータ上昇',
     2, None),
    (625, PlanType.SENSE, '集中が15以上の場合、次のターン\n好調が12ターン以上の場合、2ターン後',
     1, None),
])
def test_same_price_unique_options_use_the_observed_branch(cid, plan, text, count, expected):
    card = formation.official_cards()[formation.gallery_faces(plan)[cid]]
    detail = card["name"] + "\n" + text
    if expected is None:
        with pytest.raises(ValueError):
            formation.resolve_customizations(cid, card, detail, count)
    else:
        assert formation.resolve_customizations(cid, card, detail, count) == [
            {"id": expected, "customize_count": 1}]


def test_gallery_crosswalk_uses_plan_grade_and_asset_for_each_card(monkeypatch):
    for plan in PlanType:
        faces = formation.gallery_faces(plan)
        assert faces[242] == ("p_card-00-sup-2_028", 0)
        assert faces[243] == ("p_card-00-sup-2_028", 1)
    sample = formation.official_cards()["p_card-01-act-1_002", 1]
    row = dict(internal_id=sample["id"], asset_id=sample["assetId"], upgraded=True, plan="sense")
    cards = {920: row, 921: dict(row, asset_id="other"), 922: dict(row, upgraded=False),
             923: dict(row, plan="free"), 924: dict(row, upgraded="FALSE"),
             925: dict(row, internal_id="new-card-missing-from-master")}
    monkeypatch.setattr(formation, "load_formation_thumbnail_matcher", lambda: SimpleNamespace(cards=cards))
    packaged = formation.gallery_faces.__wrapped__
    assert packaged(PlanType.SENSE) == {920: (sample["id"], 1), 922: (sample["id"], 0)}
    assert packaged(PlanType.LOGIC) == {}


def test_memory_item_uses_shared_slot_reader_and_preserves_order(monkeypatch):
    reader = Mock(return_value=("pitem_01-3-115-1", "pitem_01-3-115-0", "pitem_01-3-136-0"))
    monkeypatch.setattr(formation, "read_formation_items", reader)
    assert formation.item_ids(None, PlanType.SENSE) == list(reader.return_value)
    assert reader.call_args.args[3] == PlanType.SENSE
    reader.side_effect = ValueError("ambiguous slot")
    with pytest.raises(ValueError, match="ambiguous slot"):
        formation.item_ids(None, PlanType.LOGIC)


def test_scrolled_rows_without_lower_border_need_two_distinct_edges():
    image = np.full((1280, 720, 3), 240, np.uint8)
    image[383:385, 29:566] = 30
    assert scrolled_formation_row_top(image, False) is None
    image[477:479, 154:692] = 30
    assert scrolled_formation_row_top(image, False) is None
    image[477:479, 154:692] = 240
    image[479:481, 154:692] = 30
    assert scrolled_formation_row_top(image, False) == 384
    assert scrolled_formation_row_top(image, True) is None


@pytest.mark.parametrize("missing", ["produce_exam_gimmick_effect_group_id", "produce_exam_battle_npc_group_id",
                                     "produce_item_ids", "exam_effect_type"])
def test_partial_hiro_binding_is_not_marked_as_fixed(monkeypatch, missing):
    host = formation_host(monkeypatch)
    doc = formation.read_formation(host, target="", layer=8, report=Mock())
    db = formation.catalog()
    partial = dict(doc["exam"])
    del partial[missing]
    monkeypatch.setattr(db.tables, "layer_exam", lambda *_: dict(exam=partial))
    assert not db.validate(doc).config_bound


def test_targeted_navigation_stops_on_foreign_idol_or_unacknowledged_action():
    host = SimpleNamespace(poll=Mock(), enter_challengeable_floor=Mock(), enter_idol_road=Mock(),
                           tap_visible_control=Mock(return_value=None))
    host.poll.return_value = ("floor", "有村麻央")
    with pytest.raises(ValueError, match="偶像"):
        navigation.navigate(host, "紫雲清夏", 8, Mock())
    host.enter_challengeable_floor.assert_not_called()
    host.poll.return_value = ("menu", "ReturnHome")
    with pytest.raises(ValueError, match="回执"):
        navigation.navigate(host, "紫雲清夏", 8, Mock())
    host.enter_idol_road.assert_not_called()
    host.poll.return_value = ("floor", "紫雲清夏")
    host.enter_challengeable_floor.return_value = None
    with pytest.raises(ValueError, match="回执"):
        navigation.navigate(host, "紫雲清夏", 8, Mock())
    host.enter_challengeable_floor.assert_called_once_with(requested_layer=8, idol="紫雲清夏")


def test_targeted_entry_leaves_an_existing_resume_dialog_to_the_ordinary_task(monkeypatch):
    image = np.zeros((1280, 720, 3), np.uint8)
    monkeypatch.setattr(idol_road_maa, "_battle_dialog_header", Mock(return_value=(820, 890)))
    monkeypatch.setattr(idol_road_maa, "tower_entry_header", Mock(return_value=(820, 890)))
    host = SimpleNamespace(poll=lambda read, _: read(image), recognition=Mock(return_value=True), click=Mock())
    enter = idol_road_maa.IdolRoadMaaBattle.enter_idol_road
    with pytest.raises(ValueError, match="弹窗"):
        enter(host, "紫雲清夏", high_score=True)
    host.recognition.assert_not_called()
    idol_road_maa._battle_dialog_header.assert_not_called()
    enter(host, "紫雲清夏")
    host.recognition.assert_called_once_with("IdolRoadResumeSaved", image)
    idol_road_maa.tower_entry_header.assert_called_once()
    host.click.assert_not_called()
