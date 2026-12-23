"""Replay actions go through the original host with visible evidence and job receipts."""

from types import SimpleNamespace
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.live_decision import idol_road_choice
from agent.idol_road_search import playback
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
    battle = Battle()
    return playback.Playback(battle, Engine(), Mock(), Mock()), battle


@pytest.mark.parametrize("field,value", [
    ("algorithm", "uinet-2.1"), ("algorithm", "chinai"), ("native_session", object()),
    ("native_rules", object()), ("guard_tower_controls", False), ("card_catalog", None),
])
def test_replay_rejects_a_host_switched_after_binding(driver, field, value):
    player, battle = driver
    setattr(battle, field, value)
    with pytest.raises(ValueError, match="独立"):
        player.dispatch(battle.state, Move(("play", 1)), (), current(battle))
    assert not battle.events


def test_reorder_keeps_original_position_and_new_physical_slot(driver):
    player, battle = driver
    source = battle.state
    screen = current(battle, hand=("b", "a"))

    def submit(before, action):
        assert before is source and battle.live_screen is screen
        assert (action.card_instance_id, action.source_slot) == ("right", 0)
        battle.click((140, 850), purpose="confirm-card")

    battle.submit = submit
    player.dispatch(source, Move(("play", 1)), (), screen)
    player.wait("after", expected=[battle.state.frame])
    assert player.pending_action is None and battle.events == ["play"]


@pytest.mark.parametrize("invalid", ["wrong-score", "stale-frame", "status", "unplayable", "ended", "slot"])
def test_inconsistent_live_evidence_rejects_dispatch(driver, invalid):
    player, battle = driver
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


def test_menu_cannot_guess_between_different_customizations(driver):
    player, battle = driver
    choice = Selection("copy", ("right",))
    menu = ("copy", 21, 3, 1, 1, (("left", "left", 1, "Hand"), ("right", "left", 1, "Hand")))
    before = replace(battle.state, hand={"left": ("left", 1, 0), "right": ("left", 1, 3)})
    with pytest.raises(ValueError, match="异定制"):
        player._bind_menu(menu, choice, before)
    assert not battle.events


def test_same_face_in_stable_order_keeps_the_planned_slot(driver):
    player, battle = driver
    source = replace(battle.state, hand={"left": ("left", 1, 0), "right": ("left", 1, 3)},
                     frame=replace(battle.state.frame, hand=(Face("left", 1),) * 2))
    battle.submit = Mock()
    player.dispatch(source, Move(("play", 1)), (), current(battle, hand=("a", "a")))
    action = battle.submit.call_args.args[1]
    assert (action.card_instance_id, action.source_slot) == ("right", 1)


@pytest.mark.parametrize("sent", [False, True])
def test_reobserved_request_does_not_continue_to_a_dependent_menu(driver, sent):
    player, battle = driver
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
    assert battle.click.call_count == int(sent)
    player._choice.assert_not_called()


def test_unconfirmed_first_tap_is_not_dispatched_twice(driver):
    player, battle = driver

    def submit(*_):
        battle.click((50, 800), purpose="select-card")
        raise ExamNoProgress("idol_road_no_progress:target-select")

    battle.click = Mock(return_value=17)
    battle.submit = submit
    with pytest.raises(ExamNoProgress, match="target-select"):
        player.dispatch(battle.state, Move(("play", 0)), (), current(battle))
    battle.click.assert_called_once()


@pytest.mark.parametrize("action", ["end", "drink"])
def test_skip_and_drink_use_the_same_controller_and_verified_prestate(driver, action):
    player, battle = driver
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
            player.dispatch(before, Move(token), (), screen)
        assert player.pending_action.drink_id == "x" and player.pending_action.source_slot == 0
        assert [call.kwargs["purpose"] for call in battle.click.call_args_list] == ["open-drink", "use-drink"]
    else:
        player.dispatch(before, Move(("end",)), (), screen)
        assert player.pending_action.kind is ActionKind.END_TURN
        assert [call.kwargs["purpose"] for call in battle.click.call_args_list] == ["tower-route-skip"]
    assert battle.live_screen is screen


def test_changed_bottle_is_not_consumed(driver):
    player, battle = driver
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
    player, battle = driver
    screen = current(battle, hand=("a", "a", "b", "b"), explicit_upgrade_slots=frozenset({1}))
    expected = replace(battle.state.frame, hand=(Face("left", 1),) + (Face("right", 1),) * 3)
    corrected = replace(screen, observation=replace(screen.observation, hand=("b",) * 4))
    battle.read_overlapping_forms = Mock(return_value=corrected)
    result = player._overlaps("pixels", screen, [expected])
    battle.read_overlapping_forms.assert_called_once_with("pixels", screen, Counter(a=1, b=3))
    assert result.observation.hand == ("b", "a", "b", "b")
    assert result.observation.estimated_upgrade_slots == {0}
    assert player.matches(result, expected)


def test_copy_uses_the_shared_choice_handler_after_parent_input(driver, monkeypatch):
    player, battle = driver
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
    player.dispatch(before, move, [menu], current(battle))
    assert events == ["confirm-card", "preview-recorded-copy", "confirm-recorded-copy"]


def test_missing_parent_does_not_resume_a_visible_menu(driver):
    player, battle = driver
    battle.capture = Mock(side_effect=AssertionError("unowned panel"))
    with pytest.raises(ValueError, match="定位"):
        player.resume_choice(battle.state, [], [])
    assert not battle.events


@pytest.mark.parametrize("selected", [True, False])
def test_resume_copy_only_from_an_untouched_matching_grid(driver, monkeypatch, selected):
    player, battle = driver
    menu = ("copy", 21, 3, 1, 1, (("left", "left", 1, "Hand"), ("right", "right", 1, "Hand")))
    choices = (Selection("copy", ("left",)),)
    battle.ocr = Mock(return_value=[SimpleNamespace(text="選択されていません")])
    battle.choice_card_id = Mock(side_effect=("b", "a"))
    monkeypatch.setattr(playback, "hif_choice_grid", lambda *_, **kwargs: ((0,), (1,)))
    monkeypatch.setattr(playback, "_choice_selected_slot", lambda *_: 0 if selected else None)
    player._choice = Mock()
    if selected:
        with pytest.raises(ValueError, match="已有选择"):
            player.resume_choice(battle.state, [menu], choices)
        player._choice.assert_not_called()
    else:
        player.resume_choice(battle.state, [menu], choices)
        player._choice.assert_called_once()
    assert not battle.events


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
        player.dispatch(before, move, (), screen)
        logged = [call.args[0] for call in host.log.call_args_list if call.args[0].get("event") == "idol_road_maa_input"]
        assert [row["job_id"] for row in logged] == expected
        assert [row["purpose"] for row in logged] == ["select-card", "confirm-card"]
        assert sent == [(251, 1009), (251, 1009)]
    else:
        with pytest.raises(guard.DangerBlocked if word else ValueError):
            player.dispatch(before, move, (), screen)
        assert not sent
    assert "click" not in vars(host) and "current_card_target" not in vars(host)


def test_drink_detail_failure_never_issues_use(driver):
    player, battle = driver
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
    battle.click.assert_called_once()
    assert battle.click.call_args.kwargs["purpose"] == "open-drink"
