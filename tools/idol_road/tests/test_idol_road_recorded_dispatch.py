"""Replay actions go through the original host with visible evidence and job receipts."""

from types import SimpleNamespace
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.live_decision import idol_road_choice
from agent.idol_road_search import playback
from agent.idol_road_search.live import Session
from agent.idol_road_search.engine import Face, Move, Selection
from agent.live_decision.exam_loop import ExamNoProgress, ExamReobserved
from tests.test_idol_road_playback import Battle, Engine, position
from agent.live_decision.idol_road_maa import IdolRoadMaaBattle
from agent.live_decision.high_score.contracts import ActionKind


def current(battle, **changes):
    screen = battle.observe_live(battle.capture())
    return replace(screen, observation=replace(screen.observation, **changes))


@pytest.fixture
def driver(monkeypatch):
    tick = iter(range(500))
    monkeypatch.setattr(playback, "time", SimpleNamespace(monotonic=lambda: next(tick)))
    battle, history = Battle(), []
    player = playback.Playback(battle, Engine(), Mock(), Mock())
    player.on_receipt = history.append
    return player, battle, history


@pytest.mark.parametrize("field,value", [
    ("algorithm", "uinet-2.1"), ("algorithm", "chinai"), ("native_session", object()),
    ("native_rules", object()), ("guard_tower_controls", False), ("card_catalog", None),
])
def test_replay_rejects_a_host_switched_after_binding(driver, field, value):
    player, battle, _ = driver
    setattr(battle, field, value)
    with pytest.raises(ValueError, match="独立"):
        player.dispatch(battle.state, Move(("play", 1)), (), current(battle))
    assert not battle.events


def test_reorder_keeps_original_position_and_new_physical_slot(driver):
    player, battle, history = driver
    source = battle.state
    screen = current(battle, hand=("b", "a"))

    def submit(before, action):
        assert before is source and battle.live_screen is screen
        assert (action.card_instance_id, action.source_slot) == ("right", 0)
        battle.click((140, 850), purpose="confirm-card")

    battle.submit = submit
    result = player.dispatch(source, Move(("play", 1)), (), screen)
    assert player.before_screen is screen
    assert [entry["taps"][0]["job"] for entry in history] == [None, 1]
    assert result["card"] == "right" and result["slot"] == 0
    with pytest.raises(ValueError, match="重复派发"):
        player.dispatch(battle.state, Move(("play", 1)), (), current(battle))
    player.wait("after", expected=[battle.state.frame])
    assert history[-1]["observed"] == battle.frame_id
    assert player.pending_action is None and battle.events == ["play"]


def test_rebind_at_final_maa_lookup_records_actual_slot(driver):
    player, battle, _ = driver
    original = current(battle)
    fresh = current(battle, hand=("b", "a"))
    locate = battle.current_card_target = Mock(return_value=(fresh, 0, (70, 830, 105, 140)))

    def submit(before, action):
        assert before is battle.state and action.source_slot == 1
        _, slot, _ = battle.current_card_target("fresh", original, 1)
        assert slot == 0
        battle.click((120, 900), purpose="confirm-card")

    battle.submit = submit
    receipt = player.dispatch(battle.state, Move(("play", 1)), (), original)
    assert battle.current_card_target is locate
    assert receipt["slot"] == 0 and receipt["card"] == "right"


@pytest.mark.parametrize("bad", [None, 0, True, SimpleNamespace(succeeded=False, job_id=8)])
def test_missing_job_keeps_unresolved_intent_and_restores_host(driver, bad):
    player, battle, history = driver
    dispatch = battle.click = Mock(return_value=bad)
    before = battle.state
    with pytest.raises(ValueError, match="缺少点击回执"):
        player.dispatch(before, Move(("play", 1)), (), current(battle))
    assert battle.click is dispatch
    assert history[-1]["taps"] == [dict(phase="confirm-card", frame=battle.frame_id, job=None)]
    with pytest.raises(ValueError, match="重复派发"):
        player.dispatch(before, Move(("play", 1)), (), current(battle))
    dispatch.assert_called_once()


def test_checked_job_object_keeps_its_actual_id(driver):
    player, battle, _ = driver
    battle.click = Mock(return_value=SimpleNamespace(succeeded=True, job_id=93))
    result = player.dispatch(battle.state, Move(("play", 1)), (), current(battle))
    assert result["taps"][0]["job"] == 93


@pytest.mark.parametrize("invalid", ["wrong-score", "stale-frame", "status", "unplayable", "ended", "slot"])
def test_inconsistent_live_evidence_rejects_dispatch(driver, invalid):
    player, battle, _ = driver
    before = battle.state
    if invalid == "ended":
        before = replace(before, ended=True)
    changes = {"wrong-score": dict(score=999), "stale-frame": dict(frame_id="other"),
               "status": dict(statuses=(("good_impression_turns", 8),)),
               "unplayable": dict(playable=(0,))}
    with pytest.raises(ValueError):
        player.dispatch(before, Move(("play", -1 if invalid == "slot" else 1)), (),
                        current(battle, **changes.get(invalid, {})))
    assert not battle.events


def test_ambiguous_menu_rejected_before_parent_input(driver):
    player, battle, _ = driver
    choice = Selection("copy", ("same2",))
    options = (("same1", "left", 1, "Hand"), ("same2", "left", 1, "Hand"))
    menu = ("copy", 21, 3, 1, 1, options)
    with pytest.raises(ValueError, match="同面实例"):
        player.dispatch(battle.state, Move(("play", 1), (choice,)), [menu], current(battle))
    assert not battle.events


def test_identical_faces_with_distinct_edits_cannot_be_rebound(driver):
    player, battle, _ = driver
    before = battle.state
    before = replace(before, hand={"left": ("left", 1, 0), "right": ("left", 1, 3)},
                     frame=replace(before.frame, hand=(Face("left", 1),) * 2))
    with pytest.raises(ValueError, match="异定制"):
        player.dispatch(before, Move(("play", 1)), (), current(battle, hand=("a", "a")))
    assert not battle.events


@pytest.mark.parametrize("sent", [False, True])
def test_reobserved_request_does_not_continue_to_a_dependent_menu(driver, sent):
    player, battle, history = driver
    ask = Selection("copy", ("left",))
    menu = ("copy", 21, 3, 1, 1, (("left", "left", 1, "Hand"),))
    original = battle.state
    player._choice = Mock()

    def submit(before, action):
        assert before is original and action.card_instance_id == "right"
        if sent:
            battle.click((42, 820), purpose="select-card")
        return ExamReobserved(before, dispatch_no_effect=True)

    battle.click = Mock(return_value=68)
    battle.submit = submit
    with pytest.raises(ValueError, match="重读"):
        player.dispatch(original, Move(("play", 1), (ask,)), [menu], current(battle))
    assert history[-1]["reobserved"] and battle.click.call_count == int(sent)
    player._choice.assert_not_called()


def test_first_tap_with_no_select_can_only_be_settled_by_a_changed_screen(driver):
    player, battle, history = driver

    def submit(*_):
        battle.click((50, 800), purpose="select-card")
        raise ExamNoProgress("idol_road_no_progress:target-select")

    battle.click = Mock(return_value=17)
    battle.submit = submit
    player.dispatch(battle.state, Move(("play", 0)), (), current(battle))
    with pytest.raises(ValueError, match="不符"):
        player.wait("unchanged", expected=[battle.state.frame])
    assert "observed" not in history[-1]
    battle.state = position(2, 10)
    player.wait("new", expected=[battle.state.frame])
    assert history[-1]["observed"] == battle.frame_id
    battle.click.assert_called_once()


@pytest.mark.parametrize("action", ["end", "drink"])
def test_skip_and_drink_use_the_same_controller_and_verified_prestate(driver, action):
    player, battle, _ = driver
    player.engine.document = {"drink_ids": ["x"]}
    before = battle.state
    screen = current(battle, drinks=((0, "x"),), available_drinks=(0,))
    battle.submit = IdolRoadMaaBattle.submit.__get__(battle)
    battle.click = Mock(side_effect=[20, 21])
    if action == "drink":
        from agent.live_decision import idol_road_maa
        battle.current_drink_target = Mock(return_value=(20, 75))
        battle.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        token = ("drink", 0)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(idol_road_maa, "upstream_drink_actions", lambda *_: {"use": (12, 23, 42, 50)})
            result = player.dispatch(before, Move(token), (), screen)
        assert result["drink"] == "x" and result["slot"] == 0
        assert [tap["phase"] for tap in result["taps"]] == ["open-drink", "use-drink"]
    else:
        result = player.dispatch(before, Move(("end",)), (), screen)
        assert result["action"] == ActionKind.END_TURN.value
        assert [tap["phase"] for tap in result["taps"]] == ["skip-turn"]
    assert player.before_screen is screen and battle.live_screen is screen


def test_changed_bottle_is_not_consumed(driver):
    player, battle, _ = driver
    player.engine.document = {"drink_ids": ["x"]}
    battle.kernel = SimpleNamespace(drinks={})
    with pytest.raises(ValueError, match="饮料"):
        player.dispatch(battle.state, Move(("drink", 0)), (), current(battle, drinks=((0, "y"),), available_drinks=(0,)))
    assert not battle.events


def test_hidden_grade_updates_screen_passed_to_maa_without_overwriting_visible_titles():
    battle = Battle()
    battle.card_catalog.cards[("left", 0)] = ["base"]
    player = playback.Playback(battle, Engine(), Mock(), Mock())
    screen = current(battle, hand=("base", "base", "base", "base"), explicit_upgrade_slots=frozenset({1}))
    boxes = ((10, 100, 100, 120), (70, 100, 100, 120), (130, 100, 100, 120), (270, 100, 100, 120))
    screen = replace(screen, boxes=boxes)
    assert screen.visible_titles == {2, 3}
    resolved = player._overlaps(None, screen, ())
    assert resolved.observation.hand == ("a", "base", "base", "base")
    assert resolved.observation.estimated_upgrade_slots == {0}
    assert screen.observation.hand[0] == "base"


def test_common_overlap_reader_rechecks_faces_and_keeps_explicit_titles(driver):
    player, battle, _ = driver
    screen = current(battle, hand=("a", "a", "b", "b"), explicit_upgrade_slots=frozenset({1}))
    expected = replace(battle.state.frame, hand=(Face("left", 1),) + (Face("right", 1),) * 3)
    corrected = replace(screen, observation=replace(screen.observation, hand=("b",) * 4))
    battle.read_overlapping_forms = Mock(return_value=corrected)
    result = player._overlaps("pixels", screen, [expected])
    battle.read_overlapping_forms.assert_called_once_with("pixels", screen, Counter(a=1, b=3))
    assert result.observation.hand == ("b", "a", "b", "b")
    assert result.observation.estimated_upgrade_slots == {0}
    assert player.matches(result, expected)


def test_copy_jobs_survive_the_nested_choice_and_match_session_contract(driver, monkeypatch):
    player, battle, history = driver
    before = battle.state
    menu = ("copy", 21, 3, 1, 1, (("left", "left", 1, "Hand"), ("other", "right", 1, "Hand")))
    move = Move(("play", 1), (Selection("copy", ("left",)),))
    boxes = ((20, 30, 30, 40), (110, 30, 30, 40))
    events = []

    def click(point, *, purpose):
        events.append(purpose)
        return 200 + len(events)

    battle.click = click
    battle.context = None
    battle.client_size = (720, 1280)
    battle.formation_matcher = SimpleNamespace(identify_visible_target=lambda frame, box, _: "b" if box == boxes[0] else "a")
    battle.loadout = SimpleNamespace(idol=SimpleNamespace(plan="LOGIC"))
    battle.kernel = SimpleNamespace(cards={"a": SimpleNamespace(name="A+")})
    battle.native_target_choice_visible = lambda *_: True
    battle.choice_text = lambda *_: None

    def buttons(_):
        return (None, (484, 980, 80, 34)) if len(events) < 3 else None

    monkeypatch.setattr(playback, "battle_choice_buttons", buttons)
    monkeypatch.setattr(idol_road_choice, "battle_choice_buttons", buttons)
    monkeypatch.setattr(idol_road_choice, "hif_choice_grid", lambda *a, **kw: boxes)
    monkeypatch.setattr(idol_road_choice, "_choice_selected_slot", lambda *_: 1 if len(events) == 2 else None)
    monkeypatch.setattr(idol_road_choice, "_choice_selected_title_rows", lambda *_: [SimpleNamespace(text="A＋")])
    result = player.dispatch(before, move, [menu], current(battle))
    assert events == ["confirm-card", "preview-recorded-copy", "confirm-recorded-copy"]
    assert result["choices"][0]["slots"] == ((1, "left"),)
    assert result["choices"][0]["job_id"] == 203 and [row["job"] for row in result["taps"]] == [201, 202, 203]
    Session._require_receipt({"receipt": history[-1]}, move, before.frame)
    with pytest.raises(ValueError):
        Session._require_receipt({"receipt": history[-2]}, move, before.frame)
    assert history[-2]["menu"]["choice_progress"]["steps"]["confirm"]["job"] == 203
    player.resume_choice(before, [menu], move.choices)
    # Recovery in the gap after the OK job and before appending the typed receipt.
    player.receipt = history[-2]
    confirm = player.receipt["menu"]["choice_progress"]["steps"]["confirm"]
    confirm["job"] = 201  # The parent card job is not the panel confirmation.
    with pytest.raises(ValueError, match="原动作回执不符"):
        player.resume_choice(before, [menu], move.choices)
    confirm["job"] = 203
    player.resume_choice(before, [menu], move.choices)
    Session._require_receipt({"receipt": player.receipt}, move, before.frame)
    assert len(events) == 3


def test_missing_parent_does_not_resume_a_visible_menu(driver):
    player, battle, _ = driver
    battle.capture = Mock(side_effect=AssertionError("unowned panel"))
    with pytest.raises(ValueError, match="原动作回执"):
        player.resume_choice(battle.state, [], [])
    assert not battle.events


def test_only_network_recovery_is_not_a_card_receipt(driver):
    player, battle, history = driver
    before = battle.state
    battle.click = Mock(return_value=38)

    def recover_only(*_):
        battle.click((32, 24), purpose="hiro-network-retry")

    battle.submit = recover_only
    with pytest.raises(ValueError, match="缺少原动作的 Maa"):
        player.dispatch(before, Move(("play", 1)), (), current(battle))
    assert battle.click.call_count == 1
    assert not history or not history[-1]["taps"]


@pytest.mark.parametrize("allowed,word,expected", [
    (True, None, [701, 702]), (False, None, []), (True, "購入", []),
])
def test_actual_host_rebinds_the_click_and_preserves_the_maa_guard(monkeypatch, allowed, word, expected):
    import numpy as np

    from agent.live_decision.hiro_runtime import hiro_module

    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    sent = []
    shot = SimpleNamespace(succeeded=True, get=lambda: image)
    shot.wait = lambda: shot

    def tap(x, y):
        sent.append((x, y))
        job = SimpleNamespace(succeeded=True, job_id=700 + len(sent))
        job.wait = lambda: job
        return job

    guard = hiro_module("runtime.guard")
    monkeypatch.setattr(guard, "word_at", lambda *_: word)
    ctrl = SimpleNamespace(post_click=tap, post_screencap=lambda: shot)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=ctrl))
    host = IdolRoadMaaBattle(context, lambda _: allowed, log=Mock())
    host.algorithm, host.guard_tower_controls = "recorded", True
    host._recorded_cards = Battle().card_catalog
    host.ocr = lambda *_, **kwargs: ()
    host.capture()
    boxes = ((156, 884, 190, 250), (372, 884, 190, 250))
    host.hand_boxes = lambda _: (boxes, (0, 1))
    host.current_skip = lambda *_: (624, 741, 82, 81)
    host.live_hand_titles = lambda *_: ({}, set(), {})
    host.card_id = lambda image, box, slot, **kwargs: ("b", "a")[slot]
    host.read_live_hand_form = lambda image, box, slot, card, title: card
    host._hif_has_select = lambda context, image, box: bool(sent) and box == boxes[0]
    screen = replace(current(Battle(), frame_id=host.frame_id), boxes=boxes)
    player = playback.Playback(host, Engine(), Mock(), Mock())
    before, move = position(1, 0), Move(("play", 1))
    if expected:
        receipt = player.dispatch(before, move, (), screen)
        assert [row["job"] for row in receipt["taps"]] == expected
        assert [row["phase"] for row in receipt["taps"]] == ["select-card", "confirm-card"]
        assert receipt["slot"] == 0 and receipt["card"] == "right"
        assert sent == [(251, 1009), (251, 1009)]
    else:
        with pytest.raises(guard.DangerBlocked if word else ValueError):
            player.dispatch(before, move, (), screen)
        assert not sent and player.receipt["taps"][0]["job"] is None
    assert "click" not in vars(host) and "current_card_target" not in vars(host)


def test_opening_the_drink_is_not_a_use_receipt(driver):
    player, battle, history = driver
    player.engine.document = {"drink_ids": ["x"]}
    before, move = battle.state, Move(("drink", 0))
    screen = current(battle, drinks=((0, "x"),), available_drinks=(0,))
    battle.click = Mock(return_value=971)

    def open_only(*_):
        battle.click((115, 980), purpose="open-drink")
        raise ExamNoProgress("drink-detail")

    battle.submit = open_only
    with pytest.raises(ExamNoProgress, match="drink-detail"):
        player.dispatch(before, move, (), screen)
    assert history[-1]["taps"][-1]["job"] == 971
    with pytest.raises(ValueError, match="回执"):
        Session._require_receipt({"receipt": history[-1]}, move, before.frame)
    battle.click.assert_called_once()
