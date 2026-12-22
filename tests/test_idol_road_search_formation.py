"""Offline tests for the tower-only reader and the binding to the selected physical cards."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import hiro_runtime, idol_road_maa
from agent.idol_road_search import setup, formation, navigation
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


def test_unbound_archive_is_not_a_current_observation(monkeypatch):
    host = formation_host(monkeypatch, idol="i_card-ssmk-1-000")
    doc = formation.read_formation(host, target="紫雲清夏", layer=8, report=Mock())
    assert not formation.catalog().validate(doc).config_bound
    doc["config_bound"] = True
    engine = TowerEngine(doc)
    with pytest.raises(ValueError, match="实读"):
        formation.prepare_battle(SimpleNamespace(), engine)
    monkeypatch.setattr(formation, "tower_game_day", lambda: "another day")
    with pytest.raises(ValueError, match="当前编成"):
        formation.prepare_battle(host, engine)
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
    engine.setup["opening"]["deck"][0]["customizeGrowEffectIds"] = ["unrelated"]
    with pytest.raises(ValueError, match="定制"):
        formation.prepare_battle(battle, engine)
    engine.faces = engine.faces[:-1]
    with pytest.raises(ValueError, match="牌序"):
        formation.prepare_battle(battle, engine)


@pytest.mark.parametrize("change", ["day", "idol", "layer", "plan", "parameters", "variant"])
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
    elif change == "plan":
        host.pages[2] = screen_rows(2, recommended="好印象")
    elif change == "variant":
        host.inspect_formation_effects.return_value = None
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
    # A missing branch must not pre-empt reading the actual tooltip.
    monkeypatch.setattr(formation, "_growth_steps", lambda: {})
    host.ocr = lambda frame, **_: ocr(frame)
    host.recognition = lambda *_: SimpleNamespace(filtered_results=ocr(tooltip))
    with pytest.raises(ValueError, match="无法确认"):
        formation.read_cards(host, image, PlanType.SENSE, fourth=False, bottom=False, report=Mock())
    assert host.jobs == ["tower-card-detail", "tower-close-card-detail"] * 3
    # An uncustomized copy needs only an exact grade and identity.
    monkeypatch.setattr(formation, "badge_count", lambda frames, box: 0)
    plain = formation.read_cards(host, image, PlanType.SENSE, fourth=False, bottom=False, report=Mock())
    assert len(plain) == 2 and all("customizes" not in card for card in plain)
    assert len(host.jobs) == 6


@pytest.mark.parametrize(("cid", "plan", "body", "cost", "effect"), [
    (113, PlanType.SENSE, "好調8ターン", 3, "parameter_buff_turn_add-1"),
    (113, PlanType.SENSE, "好調7ターン", 1, "cost_reduce-2"),
    (173, PlanType.LOGIC, "好印象+10", None, "review_add-3"),
    (259, PlanType.LOGIC, "好印象+8\nやる気+4", None, "review_add-3"),
    (297, PlanType.LOGIC, "やる気+7\n好印象+5", None, "aggressive_add-3"),
    (339, PlanType.LOGIC, "好印象の230%分パラメータ上昇\n元気の70%分パラメータ上昇", None,
     "lesson_depend_exam_review_add-800"),
    (393, PlanType.ANOMALY, "元気+10", 0, "cost_reduce-2"),
    (113, PlanType.SENSE, "好調7ターン\nパラメータ+6", 3, "exam_lesson-0006-01"),
    (173, PlanType.LOGIC, "好印象+7\n好印象の60%分パラメータ上昇", None, "exam_lesson_depend_exam_review-0600"),
    (259, PlanType.LOGIC, "好印象+5\nやる気+7", None, "aggressive_add-3"),
    (297, PlanType.LOGIC, "やる気+4\n好印象+8", None, "review_add-3"),
    (339, PlanType.LOGIC, "好印象の150%分パラメータ上昇\n元気の110%分パラメータ上昇", None,
     "lesson_depend_block_add-400"),
    (393, PlanType.ANOMALY, "元気+14", 2, "block_add-4"),
    (393, PlanType.ANOMALY, "元気+10\n保留のスコア値増加+3", 2, "search-hold-all-0_0-g_effect-lesson_add-3"),
    (35, PlanType.SENSE, "パラメータ+29", 4, "lesson_add-6"),
    (35, PlanType.SENSE, "パラメータ+23\n元気+9", 4, "exam_block-0009"),
    (219, PlanType.SENSE, "パラメータ+48\nターン追加+1", None, "exam_extra_turn"),
    (219, PlanType.SENSE, "パラメータ+48\nスキルカード使用数追加+1", None, "exam_playable_value_add-01"),
    (499, PlanType.ANOMALY, "全力値+3\n消費体力減少2ターン", None, "exam_stamina_consumption_down-02"),
])
def test_effect_mapping_survives_reordered_local_branches(cid, plan, body, cost, effect):
    card = formation.official_cards()[formation.gallery_faces(plan)[cid]]
    costs = (cost,) * 3 if cost is not None else None
    resolved = formation.resolve_customizations(cid, card, card["name"] + "\n" + body, 1, costs)
    assert len(resolved) == 1 and resolved[0]["customize_count"] == 1
    instance, _ = setup._card(0, dict(id=card["id"], upgrade_count=1, customizes=resolved))
    assert effect in instance["customizeGrowEffectIds"][0]


def test_customization_requires_exact_title_verified_cost_and_consistent_branch():
    card = formation.official_cards()[formation.gallery_faces(PlanType.SENSE)[113]]
    with pytest.raises(ValueError, match="标题"):
        formation.resolve_customizations(113, card, "始まりの合図++\n好調8ターン", 1, (3, 3, 3))
    with pytest.raises(ValueError):
        formation.resolve_customizations(113, card, "始まりの合図+\n好調7ターン", 1, (1, 3, None))
    with pytest.raises(ValueError):
        formation.resolve_customizations(113, card, "始まりの合図+\n好調7ターン", 1, (3, 3, 3))
    with pytest.raises(ValueError, match="定制次数"):
        formation.resolve_customizations(113, dict(card, maxCustomizeCount=1), "始まりの合図+\n好調10ターン", 2, (3,) * 3)
    # The local price is 70, the master price 100. The visible growth is the same.
    changed = formation.official_cards()[formation.gallery_faces(PlanType.LOGIC)[153]]
    branch, = formation.resolve_customizations(153, changed, "届いて！+\n元気の500%分パラメータ上昇\n体力消費1", 1)
    assert "lesson_depend_block_add-1000" in branch["id"]


@pytest.mark.parametrize("accept_majority", [False, True])
def test_tower_uses_the_installed_cost_reader_verdict(monkeypatch, accept_majority):
    # The development catalog needs three equal values. The shipped catalog
    # accepts two equal values. The tower must pass all frames through unchanged.
    card = formation.official_cards()[formation.gallery_faces(PlanType.SENSE)[113]]
    reader = formation.customizations()
    check = Mock(side_effect=None if accept_majority else formation.ArenaCatalogError("disagreed"))
    monkeypatch.setattr(reader, "certify_card_face_generic_cost", check)
    args = 113, card, "始まりの合図+\n好調7ターン", 1, (1, 3, 1)
    if accept_majority:
        branch, = formation.resolve_customizations(*args)
        assert "cost_reduce-2" in branch["id"]
    else:
        with pytest.raises(formation.ArenaCatalogError, match="disagreed"):
            formation.resolve_customizations(*args)
    check.assert_called_once_with(113, resolved={"29": 1}, frame_values=args[-1])


def test_master_amount_stays_local_to_the_card_with_a_different_effect():
    shared = formation._customization_catalog()
    card = formation.official_cards()[formation.gallery_faces(PlanType.SENSE)[35]]
    with pytest.raises(ValueError):
        formation.resolve_customizations(35, card, "ハイタッチ+\nパラメータ+23\n元気+4", 1, (4,) * 3)
    assert shared.options["27"]["actions"] == "genki+=4"


def test_unrelated_branch_conflict_cannot_block_a_selected_growth():
    card = formation.official_cards()[formation.gallery_faces(PlanType.LOGIC)[47]]
    options = formation._customization_catalog().options
    # Local generic cost -2 is not master stamina cost -1.
    with pytest.raises(ValueError, match="分支"):
        formation._official_branch(card, options["29"], 1)
    assert "lesson_depend_block_add" in formation._official_branch(card, options["67"], 1)


def test_repeated_growth_labels_use_their_actual_target_and_tier():
    card = formation.official_cards()[formation.gallery_faces(PlanType.ANOMALY)[425]]
    options = formation._customization_catalog().options
    assert "search-hold" in formation._official_branch(card, options["44"], 1)
    assert "search-hand" in formation._official_branch(card, options["45"], 1)
    card = formation.official_cards()[formation.gallery_faces(PlanType.ANOMALY)[393]]
    key = formation._official_branch(card, options["77"], 3)
    instance, _ = setup._card(0, dict(id=card["id"], upgrade_count=1,
        customizes=[{"id": key, "customize_count": 3}]))
    assert instance["customizeGrowEffectIds"][0].endswith("g_effect-lesson_add-11")


@pytest.mark.parametrize(("cid", "plan", "detail", "effect"), [
    (778, PlanType.LOGIC, "好印象が6以上の場合、使用可\n好印象強化+200%（4ターン）\n好印象の100%分パラメータ上昇",
     "g_effect-play_trigger_change-e_trigger-none-review_up-10-e_trigger-none-review_up-6"),
    (778, PlanType.LOGIC, "好印象が10以上の場合、使用可\n直接効果で好印象が増加後、好印象の１３０％分\nパラメータ上昇",
     "g_effect-p_card-02-act-3_187-enc_1"),
    (625, PlanType.SENSE, "集中が10以上の場合、次のターン\n好調が12ターン以上の場合、2ターン後",
     "g_effect-play_effect_trigger_change-e_trigger-none-lesson_buff_up-15-e_trigger-none-lesson_buff_up-10"),
    (625, PlanType.SENSE, "集中が15以上の場合、次のターン\n好調が8ターン以上の場合、2ターン後",
     "g_effect-play_effect_trigger_change-e_trigger-none-parameter_buff_up-12-e_trigger-none-parameter_buff_up-8"),
])
def test_same_price_detail_reaches_the_intended_engine_effect(monkeypatch, cid, plan, detail, effect):
    face = formation.gallery_faces(plan)[cid]
    card = formation.official_cards()[face]
    # Change only the master branch order. Both the scan and the recheck must
    # identify the effect even when the badge digit was obscured.
    monkeypatch.setitem(card, "produceCardCustomizeIds", list(reversed(card["produceCardCustomizeIds"])))
    for count in (1, None):
        custom = formation.resolve_customizations(cid, card, card["name"] + "\n" + detail, count)
        instance, _ = setup._card(0, dict(id=face[0], upgrade_count=face[1], customizes=custom))
        assert instance["customizeCount"] == 1
        assert instance["customizeGrowEffectIds"] == [effect]


@pytest.mark.parametrize("detail", [
    "好印象が10以上\n好印象の100%分パラメータ上昇",
    "好印象が6以上\n好印象の130%分パラメータ上昇",
    "好印象が10以上\n好印象の30%分パラメータ上昇",
    "好印象が6以上\n好印象が10以上\n好印象の100%分パラメータ上昇",
    "好印象が6以上\n好印象の135%分パラメータ上昇",
    "好印象強化+200%（4ターン）",
])
def test_tied_branches_reject_stale_cut_off_or_conflicting_evidence(detail):
    card = formation.official_cards()[formation.gallery_faces(PlanType.LOGIC)[778]]
    with pytest.raises(ValueError):
        formation.resolve_customizations(778, card, card["name"] + "\n" + detail, 1)


def test_unknown_equal_price_growth_never_defaults_to_list_order(monkeypatch):
    card = formation.official_cards()[formation.gallery_faces(PlanType.LOGIC)[778]]
    effect = formation._master_rows("ProduceExamEffect")["e_effect-exam_lesson_depend_exam_review-1300-01"]
    monkeypatch.setitem(effect, "effectValue1", 1200)
    with pytest.raises(ValueError, match="数值"):
        formation.resolve_customizations(778, card, card["name"] + "\n好印象が10以上\n好印象の130%分", 1)
    branch, = formation.resolve_customizations(778, card, card["name"] + "\n好印象が10以上\n好印象の120%分", 1)
    assert branch["id"] == card["produceCardCustomizeIds"][1]


def test_equal_price_with_conflicting_timing_stays_unbound():
    # The local option says next turn. The offered master effect fires immediately.
    card = formation.official_cards()[formation.gallery_faces(PlanType.ANOMALY)[499]]
    with pytest.raises(ValueError, match="分支"):
        formation.resolve_customizations(499, card, card["name"] + "\n全力値+3\n次のターン、温存に変更", 1)


@pytest.mark.parametrize("detail", [
    "集中が10以上\n好調が8ターン以上", "集中が15以上\n好調が12ターン以上", "集中が15以上",
])
def test_conditional_pair_needs_one_visible_change(detail):
    card = formation.official_cards()[formation.gallery_faces(PlanType.SENSE)[625]]
    with pytest.raises(ValueError):
        formation.resolve_customizations(625, card, card["name"] + "\n" + detail, 1)


@pytest.mark.parametrize(("cid", "plan", "detail", "growth"), [
    (778, PlanType.LOGIC, "好印象が6以上の場合、使用可", "review_up-6"),
    (778, PlanType.LOGIC, "好印象の130%分パラメータ上昇", "enc_1"),
    (625, PlanType.SENSE, "集中が10以上", "lesson_buff_up-10"),
])
def test_confirmed_badge_and_positive_value_survive_a_missing_unchanged_line(cid, plan, detail, growth):
    card = formation.official_cards()[formation.gallery_faces(plan)[cid]]
    text = card["name"] + "\n" + detail
    custom = formation.resolve_customizations(cid, card, text, 1)
    instance, _ = setup._card(0, dict(id=card["id"], upgrade_count=1, customizes=custom))
    assert instance["customizeGrowEffectIds"][0].endswith(growth)
    with pytest.raises(ValueError):
        formation.resolve_customizations(cid, card, text, None)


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


def test_memory_item_icon_crosswalk_disambiguates_grade_and_plan(monkeypatch):
    items = {key: official for plan in PlanType for key, official in formation._memory_item_ids(plan).items()}
    assert {row["id"] for row in formation.memory_items()} <= items.keys()
    assert items["193"] == "pitem_02-3-071-1"
    assert items["pitem_02-3-321-1"] == "pitem_02-3-321-1"
    monkeypatch.setattr(formation, "read_formation_items", lambda *_, **__: ("243", "242", "295"))
    assert formation.item_ids(None, PlanType.SENSE) == ["pitem_01-3-115-1", "pitem_01-3-115-0", "pitem_01-3-136-0"]
    with pytest.raises(ValueError, match="道具"):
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
def test_incomplete_hiro_binding_is_not_a_fixed_record(monkeypatch, missing):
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
