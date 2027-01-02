"""Offline counterexamples for the recorded Tower input and handback boundary."""

from io import BytesIO
from copy import deepcopy
from types import SimpleNamespace as NS
from itertools import count
from contextlib import closing, nullcontext
from dataclasses import replace
from unittest.mock import Mock, MagicMock

import numpy as np
import pytest
from test_idol_road_retry import sample_dialog
from test_idol_road_session import reopen
from test_idol_road_playback import RECORD, Battle, Engine, position

from agent.live_decision import idol_road_maa, idol_road_choice
from agent.idol_road_search import live, worker, playback, workflow, navigation
from agent.production.runtime import guard
from agent.idol_road_search.store import Archive
from agent.idol_road_search.engine import Move, Position, Selection
from agent.live_decision.exam_loop import ExamReobserved, ExamSettlement
from agent.live_decision.live_core import maa_host
from agent.idol_road_search.options import Options
from agent.production.runtime.frame import Frame


@pytest.fixture
def session(tmp_path, monkeypatch):
    ticks = count()
    monkeypatch.setattr(playback, "time", NS(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live, "maa_vision", lambda _: nullcontext())
    monkeypatch.setattr(live, "read_formation_overview", lambda rows: NS(layer=1))
    with closing(Archive(root=tmp_path, clock=lambda: "today")) as store:
        deck = store.save(dict(tower_id="test", layer=1, mechanic="exam_review", exam={"stage": "bound"},
                               idol_card_id="test", starting_stamina=70, max_stamina=70, produce_item_ids=[],
                               score_bonus_permils={}, produce_cards=[dict(id=x, upgrade_count=1) for x in "abbcde"]))
        store.lock(deck, "today", 123)
        battle = Battle()
        battle.ocr = Mock()
        yield live.Session(battle, store, deck, Engine(), "today", Options("play"), Mock(), Mock())


@pytest.mark.parametrize("change", ["layer", "stage", "order", "duplicate", "edit"])
def test_bound_deck_rejects_changed_floor_six_card_order_or_copy(session, change):
    changed = deepcopy(session.deck.document)
    cards = changed["produce_cards"]
    if change == "layer":
        changed["layer"] = 2
    elif change == "stage":
        changed["exam"]["stage"] = "other"
    elif change == "order":
        cards[0], cards[5] = cards[5], cards[0]
    elif change == "duplicate":
        del cards[1]
    else:
        cards[2]["customizes"] = [{"id": "edit", "customize_count": 1}]
    with pytest.raises(ValueError, match="不一致"):
        session.store.save(changed, specified=session.deck.id)
    assert session.store.get().document == session.deck.document
    assert not session.battle.events


@pytest.mark.parametrize("change", [
    {"algorithm": "recommended"}, {"algorithm": "gakumas-engine"}, {"native_session": object()},
    {"guard_tower_controls": False}, {"native_rules": object()},
])
def test_ordinary_or_replaced_host_never_enters_sample_or_replay(session, change):
    vars(session.battle).update(change)
    session.options = Options("auto", relock=True)
    plan = Mock()
    with pytest.raises(ValueError, match="独立"):
        session.run("formation", None, plan)
    plan.assert_not_called()
    assert not session.battle.events and session.store.pending("today") is None


def test_route_is_verified_before_the_challenge_button(session):
    session.engine.verify = Mock(side_effect=ValueError("存档不符"))
    with pytest.raises(ValueError, match="存档不符"):
        session.run("formation", None, lambda: RECORD)
    assert not session.battle.events and session.store.pending("today") is None


def test_same_recorded_card_mapping_can_be_rebuilt_without_changing_owner_or_routes(session):
    host = session.battle
    host.native_rules = deepcopy(host.native_rules)
    session.player._check_host()
    host.native_rules.cards[("left", 1)] = ["other"]
    with pytest.raises(ValueError):
        session.player._check_host()
    assert not host.events


@pytest.mark.parametrize("job", [None, True, -1, NS(job_id=17, succeeded=False), NS(job_id=17)])
def test_real_challenge_requires_a_checked_job_and_cannot_double_send(session, job):
    click = session.battle.click = Mock(return_value=job)
    with pytest.raises(ValueError, match="回执"):
        session.run("formation", None, lambda: RECORD)
    state = session.store.pending("today")[1]
    sending = state["pending"]["sending"]
    assert sending["job"] is None and sending["purpose"] == "tower-enter-challenge"
    with pytest.raises(ValueError, match="未重新进场"):
        reopen(session).run("formation", state, Mock())
    click.assert_called_once()


def test_primary_job_survives_interrupt_and_never_substitutes_for_the_effect(session):
    battle = session.battle

    def submit(before, action):
        battle.click((400, 888), purpose="confirm-card")
        raise InterruptedError

    battle.submit = submit
    with pytest.raises(InterruptedError):
        session.run("formation", None, lambda: RECORD)
    state = session.store.pending("today")[1]
    pending = state["pending"]
    assert pending["action"]["card_instance_id"] == "right" and pending["action"]["source_slot"] == 1
    assert pending["hand"] == ["a", "b"] and pending["frame"] == "fixture-0"
    assert pending["taps"] == [dict(phase="primary", purpose="confirm-card", frame="fixture-0",
                                    point=[400, 888], job=2, run=session.player.inputs.owner)]
    assert "click" not in vars(battle)
    battle.state = position(1, 0)
    with pytest.raises(ValueError, match="不符"):
        reopen(session).run("exam", state, Mock())
    assert battle.events == ["tower-enter-challenge", "play"]


def test_rediscovery_before_click_is_not_a_confirmed_action(session):
    session.battle.submit = Mock(return_value=ExamReobserved(None))
    with pytest.raises(ValueError, match="画面已变化"):
        session.run("exam", None, lambda: RECORD)
    assert session.store.pending("today")[1]["in_flight"]
    assert not session.battle.events


def test_hidden_instance_difference_cannot_prove_the_previous_action(session):
    before = position(1, 0).frame
    after = replace(before, instances=("hidden", "right"), actions=0)
    with pytest.raises(ValueError, match="不符"):
        session.player.wait("反馈", expected=[after], feedback_from=before)
    assert not session.battle.events


@pytest.mark.parametrize("occupied", [True, False])
def test_drink_requires_its_actual_slot_to_be_consumed(session, occupied):
    battle = session.battle
    player = session.player
    screen = battle.observe_live(battle.state)
    bottle = replace(screen, observation=replace(screen.observation, drinks=((1, "tea"),), available_drinks=(1,)))
    battle.click = Mock(side_effect=[63, NS(job_id=64, succeeded=True)])

    def submit(before, action):
        assert action.drink_id == "tea" and action.source_slot == 1
        battle.click((30, 90), purpose="open-drink")
        battle.click((90, 90), purpose="use-drink")

    battle.submit = submit
    player.dispatch(battle.state, Move(("drink", 1)), (), bottle)
    assert [t["job"] for t in player.inputs.pending["taps"]] == [63, 64]
    assert player.inputs.pending["job"] == 64
    battle.observe_live = Mock(return_value=bottle if occupied else screen)
    before = battle.state.frame
    if occupied:
        with pytest.raises(ValueError, match="不符"):
            player.wait("饮料", expected=[before], feedback_from=before)
    else:
        assert player.wait("饮料", expected=[before], feedback_from=before) == screen
    assert battle.observe_live.call_args.kwargs == {"blocked_drink_slot": 1}
    assert battle.click.call_count == 2


def test_replay_accepts_a_shifted_rack_after_use_and_keeps_the_original_job(session):
    player, battle = session.player, session.battle
    screen = battle.observe_live(battle.state)
    before = replace(screen, observation=replace(screen.observation, drinks=((0, "tea"), (1, "water")),
                                                 available_drinks=(0, 1)))
    after = replace(screen, observation=replace(screen.observation, drinks=((0, "water"),),
                                                available_drinks=(0,)))
    battle.click = Mock(side_effect=[63, 64])

    def submit(_, action):
        battle.click((30, 90), purpose="open-drink")
        battle.click((90, 90), purpose="use-drink")

    battle.submit = submit
    player.dispatch(battle.state, Move(("drink", 0)), (), before)
    battle.observe_live = Mock(return_value=after)
    assert player.wait("feedback", expected=[battle.state.frame], feedback_from=battle.state.frame) is after
    assert player.inputs.pending["job"] == 64 and battle.click.call_count == 2


def test_maa_rebound_slot_is_recorded_separately_from_the_planned_instance(session):
    battle = session.battle
    screen = battle.observe_live(battle.state)
    moved = replace(screen, observation=replace(screen.observation, hand=("b", "a")))
    battle.current_card_target = Mock(return_value=(moved, 0, (1, 20, 50, 70)))

    def submit(before, action):
        battle.current_card_target(None, screen, action.source_slot)
        battle.click((26, 55), purpose="confirm-card")

    battle.submit = submit
    session.player.dispatch(battle.state, Move(("play", 1)), (), screen)
    pending = session.player.inputs.pending
    assert pending["action"]["source_slot"] == 1
    assert pending["physical_card"] == dict(source_slot=0, card_id="b", box=[1, 20, 50, 70], frame="fixture-0")
    assert pending["job"] == 1
    with pytest.raises(ValueError, match="未重复"):
        session.player.dispatch(battle.state, Move(("play", 1)), (), screen)
    assert battle.events == ["play"]


def duplicate_hand(other=(0, None, 0)):
    return Position.decode(123, 0, dict(
        turn=1, remaining=5, attribute=1, score=0, stamina=70, block=0, ended=False, review=0, aggressive=0, plays=1,
        hand=[["x", "left", 1, 0, "[]", 0], ["y", "left", 1, *other], ["z", "right", 1, 0, "[]", 0]]))


@pytest.mark.parametrize("other", [(1, "[]", 0), (0, "[]/4", 0), (0, None, 1)])
def test_same_face_different_custom_growth_or_cost_cannot_be_inferred_from_position(session, other):
    before = duplicate_hand(other)
    screen = session.battle.observe_live(before)
    screen = replace(screen, observation=replace(screen.observation, hand=("a", "a", "b")))
    # An intent carries the original slot. A submitter that skips the target
    # reread must still fail before it reaches the real click implementation.
    session.battle.submit = lambda *_: session.battle.click((150, 900), purpose="select-card")
    with pytest.raises(ValueError, match="同名异定制"):
        session.player.dispatch(before, Move(("play", 0)), (), screen)
    assert not session.battle.events


def test_reordered_equivalent_copies_keep_logical_target_and_click_the_observed_slot(session):
    before = duplicate_hand()
    screen = session.battle.observe_live(before)
    screen = replace(screen, observation=replace(screen.observation, hand=("a", "b", "a"), playable=(1, 2)))
    session.battle.submit = Mock(return_value=NS(job_id=35, succeeded=True))
    session.player.dispatch(before, Move(("play", 1)), (), screen)
    action = session.battle.submit.call_args.args[1]
    assert action.card_instance_id == "y" and action.source_slot == 2
    assert session.player.inputs.pending["job"] == 35


def test_stable_intent_without_a_physical_binding_never_unlocks_a_menu_or_feedback(session):
    before = duplicate_hand((1, '["custom"]', 0))
    screen = session.battle.observe_live(before)
    screen = replace(screen, observation=replace(screen.observation, hand=("a", "a", "b")))
    session.battle.submit = Mock(return_value=35)
    player = session.player
    player.dispatch(before, Move(("play", 1)), (), screen)
    action = session.battle.submit.call_args.args[1]
    assert (action.card_instance_id, action.source_slot) == ("y", 1)
    assert player.pending_action == action and player.inputs.pending["job"] is None
    with pytest.raises(ValueError, match="缺少实际出牌回执"):
        player.wait("after", expected=[before.frame])
    with pytest.raises(ValueError, match="缺少实际出牌回执"):
        player.resume_choice(before, (), ())
    with pytest.raises(ValueError, match="未重复"):
        player.dispatch(before, Move(("play", 1)), (), screen)
    session.battle.submit.assert_called_once()
    assert not session.battle.events


@pytest.mark.parametrize("case", [
    "stable", "equivalent-reorder", "different-reorder", "removed", "late-reorder", "late-removed",
    "unread", "unavailable", "stale", "changed-cost", "art", "neighbour-masked", "target-masked",
    "changed-status", "real-flat-mask", "real-raised-mask", "real-other-changed", "real-cost-changed",
])
def test_same_face_slots_through_actual_submit_and_guard(monkeypatch, case):
    # Exercise the original host's target reread, selection and confirmation,
    # replacing only screen evidence and the final controller with fixtures.
    image = np.zeros((1280, 720, 3), np.uint8)
    shot = NS(succeeded=True, get=lambda: image)
    shot.wait = lambda: shot
    sent = []

    def tap(x, y):
        sent.append((x, y))
        job = NS(succeeded=True, job_id=100 + len(sent))
        job.wait = lambda: job
        return job

    monkeypatch.setattr(guard, "word_at", lambda *_: "")
    controller = NS(post_click=tap, post_screencap=lambda: shot)
    host = idol_road_maa.IdolRoadMaaBattle(NS(tasker=NS(stopping=False, controller=controller)), lambda _: True,
                                          log=Mock())
    host.algorithm, host.guard_tower_controls = "recorded", True
    host.native_rules = Battle().native_rules
    host.ocr = lambda *_args, **_kwargs: ()
    host.capture()
    original = ("a", "a", "b")
    reordered = ("b", "a", "a")
    seen = {"different-reorder": reordered, "equivalent-reorder": ("a", "b", "a"),
            "removed": ("a", "b")}.get(case, original)
    fresh = {"late-reorder": reordered, "late-removed": ("a", "b")}.get(case, seen)
    before = duplicate_hand((0, None, 0) if case == "equivalent-reorder" else (1, '["custom"]', 0))
    boxes = tuple((x, 884, 190, 250) for x in (62, 265, 468))
    template = Battle().observe_live(before)
    current = replace(template, boxes=boxes[:len(seen)], observation=replace(
        template.observation, frame_id=host.frame_id, hand=seen, playable=(1, 2),
        statuses=(("motivation", 0),) if case == "changed-status" else ()))
    slot = 2 if case == "equivalent-reorder" else 1

    def reread(frame, *, bound_slot=None):
        assert frame is host.image
        if case == "unread":
            return None
        hand = {"neighbour-masked": ("a", "a", None), "target-masked": ("a", None, "b")}.get(case, fresh)
        return replace(current, boxes=boxes[:len(fresh)], observation=replace(
            current.observation, hand=hand, playable=(0, 2) if case == "unavailable" else (1, 2),
            status_slots=("animation",) if case == "art" else (),
            statuses=(("motivation", 3),) if case == "changed-status" else (),
            stamina=68 if case == "changed-cost" else current.observation.stamina,
            frame_id=current.observation.frame_id if case == "stale" else host.frame_id))

    host.observe_live = reread
    host.current_skip = lambda *_: (624, 741, 82, 81)
    host.live_hand_titles = lambda *_: ({}, set(), {})
    host.hand_boxes = lambda _: (boxes[:len(fresh)], (1, 2))
    host.card_id = lambda image, box, index, **kwargs: fresh[index]
    host.read_live_hand_form = lambda image, box, index, card, title: card
    host._hif_has_select = lambda context, image, box: bool(sent) and box == boxes[slot]

    if case.startswith("real-"):
        # Keep both the official card reader and its public observation cache.
        # A masked neighbour may justify one target check, never a new decision.
        del host.observe_live
        raised = (boxes[0], (265, 857, 190, 250), boxes[2])
        host.hand_boxes = lambda _: (raised if sent and case == "real-raised-mask" else boxes, (1, 2))
        host._hif_has_select = lambda context, image, box: bool(sent) and box[0] == boxes[slot][0]
        host.live_hand_titles = lambda *_: ({1: "a"}, set(), {})
        host.target = lambda *_: None
        host.recognition = lambda *_: False
        prior = current.observation
        host.read_exam_position = lambda _: (prior.attribute, prior.score)
        host.read_stamina = lambda _: prior.stamina + int(case == "real-cost-changed")
        host.read_genki = lambda _: prior.genki
        host.remaining_turns = lambda _: prior.turns
        host.card_id = lambda image, box, index, **kw: (
            ("b" if case == "real-other-changed" else "a"), "a", None)[index]
        host.estimate_occluded_upgrades = lambda _img, _boxes, ids, _: (ids, frozenset())
        host._faded_hand_form = lambda *_: None
        host.read_live_drinks = lambda *_: {}
        host.kernel = NS()
        host.is_trouble_card = lambda _: False
        host.numbers = lambda *_: None
        host.read_status_value = lambda *_: None
        monkeypatch.setattr(maa_host, "read_tower_status_values", lambda *_: {})
        host.live_screen = current
        assert host.observe_live(host.image) is None

    def poll(read, purpose):
        result = read(host.capture())
        if result is None:
            raise playback.ExamNoProgress(purpose)
        return result

    host.poll = poll
    player = playback.Playback(host, Engine(), Mock(), Mock())
    if case in ("stable", "equivalent-reorder", "art", "neighbour-masked", "real-flat-mask", "real-raised-mask"):
        player.dispatch(before, Move(("play", 1)), (), current)
        assert (player.pending_action.card_instance_id, player.pending_action.source_slot) == ("y", slot)
        assert [tap["job"] for tap in player.inputs.pending["taps"]] == [101, 102]
        assert sent == [(boxes[slot][0] + 95, 1009),
                        (boxes[slot][0] + 95, 982 if case == "real-raised-mask" else 1009)]
        if case.startswith("real-"):
            assert host.observe_live(host.image) is None
            assert host.live_screen.observation.hand == original
    else:
        with pytest.raises((ValueError, playback.ExamNoProgress), match="同名异定制|画面与路线不符|current-card-target"):
            player.dispatch(before, Move(("play", 1)), (), current)
        assert not sent
    assert "current_card_target" not in vars(host) and "click" not in vars(host)


@pytest.mark.parametrize("selection", [
    Selection("wrong", ("left",)), Selection("copy", ("missing",)), Selection("copy", ("left", "left")),
])
def test_mismatched_choice_is_rejected_before_primary_dispatch(session, selection):
    battle = session.battle
    menu = ("copy", 21, 3, 1, 1, (("left", "left", 1, "hand"),))
    with pytest.raises(ValueError, match="目标"):
        session.player.dispatch(battle.state, Move(("play", 1), (selection,)), [menu], battle.observe_live(battle.state))
    assert not battle.events


@pytest.fixture
def panel(session, monkeypatch):
    battle = session.battle
    boxes = ((10, 200, 50, 60), (100, 200, 50, 60))
    state = NS(selected=None, closed=False)
    buttons = lambda _: None if state.closed else ((85, 1080, 70, 40), (430, 1090, 70, 40))
    for module in (playback, idol_road_choice):
        monkeypatch.setattr(module, "battle_choice_buttons", buttons)
    monkeypatch.setattr(idol_road_choice, "CHOICE_BOXES", boxes)
    monkeypatch.setattr(idol_road_choice, "hif_choice_grid", lambda *args, **kwargs: boxes)
    monkeypatch.setattr(idol_road_choice, "low_move_layout", lambda *_: False)
    monkeypatch.setattr(idol_road_choice, "_choice_selected_slot", lambda *_: state.selected)
    monkeypatch.setattr(idol_road_choice, "_choice_selected_title_rows", lambda *_: [NS(text="A")])
    battle.context = None
    battle.client_size = (720, 1280)
    battle.choice_visible = battle.native_target_choice_visible = lambda *_: True
    battle.kernel = NS(cards={"a": NS(name="A"), "b": NS(name="B")})
    battle.formation_matcher = NS(identify_visible_target=lambda *_: "a")
    battle.loadout = NS(idol=NS(plan="logic"))
    battle.choice_card_id = lambda *_: "a"
    battle.target = battle.choice_text = lambda *_: None
    copy_image = np.zeros((1280, 720, 3), dtype=np.uint8)
    battle.ocr = Mock(return_value=[NS(text="コピーするスキルカードを選択", box=(20, 31, 253, 47))])
    original = battle.poll

    def click(point, *, purpose):
        battle.events.append((purpose, point))
        if point[1] == 230:
            state.selected = int(point[0] > 100)
        return len(battle.events)

    def poll(read, purpose, **kwargs):
        if purpose == "tower-choice-closed":
            state.closed = True
        if purpose == "recorded-copy-title":
            return original(lambda _: read(copy_image), purpose, **kwargs)
        return original(read, purpose, **kwargs)

    battle.click = click
    battle.poll = poll
    session._save("play", offset=0, in_flight=True, seed=123, route=RECORD.encode())
    return NS(session=session, player=session.player, before=duplicate_hand(),
              options=(("x", "left", 1, "hand"), ("y", "left", 1, "hand")))


@pytest.mark.parametrize("kind", [21, 30])
def test_copy_restores_acknowledged_preview_without_tapping_again(panel, kind):
    session = panel.session
    menu = ("copy", kind, 3, 1, 1, panel.options)
    wanted = Selection("copy", ("y",))
    data = panel.player._bind_menu(menu, wanted, panel.before)
    original = panel.player.inputs.persist

    def interrupt():
        original()
        if panel.player.inputs.pending.get("taps"):
            raise InterruptedError

    panel.player.inputs.persist = interrupt
    with pytest.raises(InterruptedError):
        panel.player._choice(data, wanted)
    state = session.store.pending("today")[1]
    assert state["pending"]["choice_progress"]["steps"]["preview"]["job"] is None
    assert state["pending"]["taps"][0]["job"] == 1
    restored = reopen(session)
    restored._bind(state)
    restored.player.resume_choice(panel.before, (menu,), (wanted,))
    assert session.battle.ocr.called
    assert session.battle.events == [("preview-recorded-copy", (35, 230)), ("confirm-recorded-copy", (465, 1110))]
    result = session.store.pending("today")[1]["pending"]["choices"][0]
    assert result["slots"] == [[0, "y"]] and result["job_id"] == 2
    assert "pending_record" not in vars(session.battle)


@pytest.mark.parametrize("kind", [21, 30])
@pytest.mark.parametrize("interrupt", [False, True])
def test_recorded_copy_retries_only_a_missed_preview_and_recovers_the_real_second_job(
        panel, monkeypatch, kind, interrupt):
    session, player = panel.session, panel.player
    battle = session.battle
    menu = ("copy", kind, 3, 1, 1, panel.options)
    wanted = Selection("copy", ("y",))
    data = player._bind_menu(menu, wanted, panel.before)
    original = battle.click
    ticks = count()
    now = [0.]

    def clock():
        now[0] = float(next(ticks))
        return now[0]

    monkeypatch.setattr(idol_road_choice, "monotonic", clock, raising=False)
    monkeypatch.setattr(type(battle), "frame_id", property(lambda _: f"capture-{now[0]}"))
    monkeypatch.setattr(idol_road_choice, "_choice_selected_title_rows",
                        lambda *_: [] if len(battle.events) == 1 else [NS(text="A")])
    buttons = idol_road_choice.battle_choice_buttons
    monkeypatch.setattr(idol_road_choice, "battle_choice_buttons",
                        lambda img: (None, None) if len(battle.events) == 1 else buttons(img))

    def lose_first(point, *, purpose):
        if not battle.events:
            battle.events.append((purpose, point))
            return 1
        return original(point, purpose=purpose)

    battle.click = lose_first
    if interrupt:
        persist = player.inputs.persist

        def stop_after_second():
            persist()
            if len(player.inputs.pending.get("taps", [])) == 2:
                raise InterruptedError

        player.inputs.persist = stop_after_second
        with pytest.raises(InterruptedError):
            player._choice(data, wanted)
        state = session.store.pending("today")[1]
        assert state["pending"]["choice_progress"]["steps"]["copy-retry"]["job"] is None
        restored = reopen(session)
        restored._bind(state)
        restored.player.resume_choice(panel.before, (menu,), (wanted,))
    else:
        player._choice(data, wanted)
    record = session.store.pending("today")[1]["pending"]
    assert record["choices"][0]["slots"] == [[0, "y"]]
    assert record["choices"][0]["job_id"] == 3
    assert [tap["job"] for tap in record["taps"]] == [1, 2, 3]
    assert battle.events == [("preview-recorded-copy", (35, 230))] * 2 + [("confirm-recorded-copy", (465, 1110))]


def test_two_equivalent_targets_keep_order_and_distinct_cells(panel):
    selection = Selection("move", ("y", "x"))
    data = panel.player._bind_menu(("move", 9, 7, 2, 2, panel.options), selection, panel.before)
    panel.player._choice(data, selection)
    pending = panel.session.store.pending("today")[1]["pending"]
    assert pending["choices"][0]["slots"] == [[0, "y"], [1, "x"]]
    assert [tap["job"] for tap in pending["taps"]] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("stop_after", [None, 2, 4])
def test_recorded_move_restores_the_retried_cell_without_replaying_a_checked_slot(panel, monkeypatch, stop_after):
    session, player = panel.session, panel.player
    battle = session.battle
    menu = ("move", 9, 7, 1, 1, panel.options)
    selection = Selection("move", ("y",))
    data = player._bind_menu(menu, selection, panel.before)
    state = NS(sequence=0, marker=None, checked=0)
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    original_click = battle.click

    def capture():
        state.sequence += 1
        return image

    def poll(probe, purpose):
        for _ in range(12):
            if (observed := probe(capture())) is not None:
                return observed
        raise playback.ExamNoProgress(purpose)

    def controls(_):
        return None if len(battle.events) == 5 else (None, (430, 1090, 70, 40) if state.checked else None)

    def click(point, *, purpose):
        job = original_click(point, purpose=purpose)
        if job == 2:
            state.marker = 0
        if job == 4:
            state.checked = 1
        return job

    battle.poll, battle.click, battle.capture = poll, click, capture
    battle.ocr = lambda _, *, roi: [NS(text="保留へ移動" if roi[1] == 25 else f"{state.checked}/1 移動",
                                      box=(120, 28, 90, 25))]
    monkeypatch.setattr(type(battle), "frame_id", property(lambda _: f"read-{state.sequence}"))
    for module in (playback, idol_road_choice):
        monkeypatch.setattr(module, "battle_choice_buttons", controls)
    monkeypatch.setattr(idol_road_choice, "_choice_selected_slot",
                        lambda _, boxes: 0 if state.marker == 0 and boxes and boxes[0][0] == 10 else None)
    monkeypatch.setattr(idol_road_choice, "_choice_selected_title_rows", lambda *_: [])
    if stop_after is not None:
        persist = player.inputs.persist

        def stop_between_records():
            persist()
            if len(player.inputs.pending.get("taps", [])) == stop_after:
                raise InterruptedError

        player.inputs.persist = stop_between_records
        with pytest.raises(InterruptedError):
            player._choice(data, selection)
        resume = reopen(session)
        resume._bind(session.store.pending("today")[1])
        resume.player.resume_choice(panel.before, (menu,), (selection,))
    else:
        player._choice(data, selection)
    pending = session.store.pending("today")[1]["pending"]
    assert [tap["job"] for tap in pending["taps"]] == [1, 2, 3, 4, 5]
    assert [tap["point"] for tap in pending["taps"]] == [[35, 230]] * 4 + [[465, 1110]]
    assert pending["choices"][0]["job_id"] == 5 and pending["choices"][0]["slots"] == [[0, "y"]]


@pytest.mark.parametrize("change", ["frame", "centre", "outside", "run", "job", "unacknowledged"])
def test_choice_recovery_uses_the_issued_job_and_real_cell_without_replaying(panel, change):
    inputs = panel.player.inputs
    step = dict(owner="run", frame="frame", job=18, point=[41, 19], box=(30, 10, 24, 26),
                purpose="preview-recorded-copy")
    tap = dict(phase="choice", run="run", frame="frame", job=18, point=[41, 19], purpose=step["purpose"])
    if change in ("frame", "unacknowledged"):
        step["frame"] = "summary"
        if change == "unacknowledged":
            step["job"] = None
    elif change in ("centre", "outside"):
        step["point"] = [42 if change == "centre" else 100, 19]
    else:
        tap[change] = "other" if change == "run" else 19
    inputs.pending.update(choice_progress={"steps": {"preview": step}}, taps=[tap])
    if change in ("frame", "centre"):
        inputs.restore_choice()
        assert step["job"] == 18 and tap["point"] == [41, 19] and tap["frame"] == "frame"
    else:
        with pytest.raises(ValueError):
            inputs.restore_choice()
    assert not panel.session.battle.events


@pytest.mark.parametrize("change", ["missing", "wrong", "duplicate"])
def test_torn_selection_never_replays_a_missing_conflicting_or_duplicate_job(panel, change):
    inputs = panel.player.inputs
    inputs.pending.update(choice_progress={"steps": {"preview": dict(
        owner="run", frame="frame", job=None, point=[41, 19], purpose="preview-recorded-copy")}})
    receipt = dict(phase="choice", run="run", frame="frame", job=18, point=[41, 19], purpose="preview-recorded-copy")
    inputs.pending["taps"] = {"missing": [], "wrong": [dict(receipt, point=[40, 19])],
                              "duplicate": [receipt, receipt]}[change]
    with pytest.raises(ValueError, match="回执"):
        panel.player.resume_choice(panel.before, (), ())
    assert not panel.session.battle.events


@pytest.mark.parametrize("actual,failed", [(0, True), (42, False)])
def test_actual_early_ranking_completes_once_without_remaining_moves(session, actual, failed):
    battle = session.battle
    original = battle.observe_live
    battle.observe_live = lambda frame: original(frame) if frame.index == 0 else None
    battle.read_hiro_tower_settlement = lambda _: ExamSettlement(4 if failed else 2, actual, None, failed=failed)
    session.run("formation", None, lambda: RECORD)
    assert battle.events == ["tower-enter-challenge", "play", "stop"]
    assert session.store.db.execute("SELECT expected, actual, stars FROM results").fetchall() == [
        (50, actual, 0 if failed else 3)]
    assert session.store.pending("today") is None


@pytest.mark.parametrize("score", [None, 31])
def test_unreadable_score_or_unconfirmed_stars_does_not_invent_a_result(session, score):
    session.battle.read_hiro_tower_settlement = lambda _: ExamSettlement(None, score, None, failed=True)
    session.battle.settle_hiro_tower = Mock()
    with pytest.raises(ValueError, match="终分" if score is None else "星数"):
        session.run("formation", None, lambda: RECORD)
    assert session.store.db.execute("SELECT count(*) FROM results").fetchone() == (0,)
    assert session.store.pending("today")[1]["phase"] == ("play" if score is None else "settling")
    assert session.battle.events == ["tower-enter-challenge"] + ["play"] * 5


def test_ranking_restart_and_clear_resume_cannot_confirm_again_or_overwrite_actual(session):
    battle = session.battle
    battle.read_hiro_tower_settlement = Mock(return_value=ExamSettlement(1, 41, None))
    session._save("play", seed=123, route=RECORD.encode(), offset=4, in_flight=True)
    battle.click = Mock(return_value=91)

    def interrupted(result, attempts):
        battle.click((123, 456), purpose="tower-ranking-next")
        raise InterruptedError

    battle.settle_hiro_tower = interrupted
    with pytest.raises(InterruptedError):
        session.run("ranking", session.store.pending("today")[1], Mock())
    state = session.store.pending("today")[1]
    assert state["phase"] == "settling" and state["score"] == 41
    with pytest.raises(ValueError, match="未重复"):
        reopen(session).run("ranking", state, Mock())
    def clear(_):
        battle.screen_clear = (1, 2)
        return ExamSettlement(None, None, None)

    battle.read_hiro_tower_settlement = clear
    reopen(session).run("clear", state, Mock())
    with pytest.raises(ValueError, match="进度已变化"):
        reopen(session).run("clear", state, Mock())
    battle.click.assert_called_once()
    assert session.store.db.execute("SELECT expected, actual, stars FROM results").fetchall() == [(50, 41, 2)]


@pytest.mark.parametrize("page", ["ranking", "clear"])
def test_pending_result_page_is_returned_without_floor_navigation(page):
    # Before prepare_battle there is no formation. Retry and BackToList are
    # both present on a failed ranking and on a successful one-star clear.
    frame = np.zeros((1280, 720, 3), np.uint8)
    frame[550:615, 174:246] = (70, 0, 255)
    battle = object.__new__(idol_road_maa.IdolRoadMaaBattle)
    battle.screen_clear = (1, 3)
    battle.enter_idol_road = battle.enter_challengeable_floor = Mock()
    battle.recognition = lambda name, *_: NS(best_result=NS(box=(1, 1, 40, 16))) if name in (
        "IdolRoadRetry", "IdolRoadBackToList") else None
    battle.poll = lambda read, _: read(frame)
    battle.read_result_page = lambda _: None

    def read(image, **kwargs):
        assert image is frame
        if page == "ranking":
            return [NS(text="不合格")] if kwargs.get("roi") == (20, 120, 240, 80) else []
        if not kwargs:
            return [NS(text="CLEAR", box=(250, 210, 72, 24))]
        return [NS(text="1")] if kwargs.get("only_rec") else []

    battle.ocr = read
    assert navigation.navigate(battle, "", 0, Mock(), awaiting_result=True) == page
    assert battle.screen_clear == ((1, 1) if page == "clear" else None)
    battle.enter_idol_road.assert_not_called()
    battle.enter_challengeable_floor.assert_not_called()


@pytest.mark.parametrize("rank,failed", [(4, True), (4, False), (2, True), (None, False)])
def test_failed_or_unverified_ranking_cannot_inherit_same_floor_perfect(session, rank, failed):
    session._save("settling", seed=123, route=RECORD.encode(), score=41, rank=rank, failed=failed)
    state = session.store.pending("today")[1]
    session.battle.read_hiro_tower_settlement = lambda _: setattr(session.battle, "screen_clear", (1, 3))
    with pytest.raises(ValueError, match="未证明通关"):
        session.run("clear", state, Mock())
    assert session.store.pending("today")[1] == state
    assert session.store.db.execute("SELECT count(*) FROM results").fetchone() == (0,)
    assert not session.battle.events


@pytest.mark.parametrize("purpose,job", [("retry-confirm", 15), ("tower-ranking-next", None)])
def test_only_a_ranking_transition_receipt_can_link_a_separate_clear_page(session, purpose, job):
    session._save("settling", seed=123, route=RECORD.encode(), score=41, rank=1, failed=False,
                  pending={"taps": [dict(phase="settlement", purpose=purpose, run="original", job=job)]})
    state = session.store.pending("today")[1]
    with pytest.raises(ValueError, match="缺少本局"):
        session.run("clear", state, Mock())
    assert session.store.pending("today")[1] == state and not session.battle.events
    assert session.store.db.execute("SELECT count(*) FROM results").fetchone() == (0,)


@pytest.mark.parametrize("other", ["no-stars", "p-ranking", "different-floor", "failed", "conflict"])
def test_stale_clear_cannot_complete_another_frame_or_floor(session, other):
    session._save("settling", seed=123, route=RECORD.encode(), score=41, rank=1, failed=False,
                  pending={"taps": [dict(phase="settlement", purpose="tower-ranking-next", run="original", job=63)]})
    state = session.store.pending("today")[1]
    battle = session.battle
    battle.screen_clear = (1, 3)

    def read(image):
        assert battle.screen_clear is None
        if other == "p-ranking":
            return None
        if other == "failed":
            return ExamSettlement(4, 41, None, failed=True)
        if other == "different-floor":
            battle.screen_clear = (2, 3)
        if other == "conflict":
            battle.screen_clear = (1, 3)
            return ExamSettlement(4, 41, None, failed=True)
        return ExamSettlement(None, None, None)

    battle.read_hiro_tower_settlement = read
    with pytest.raises((ValueError, playback.ExamNoProgress), match="冲突|不符|tower-resume-clear"):
        session.run("clear", state, Mock())
    assert session.store.pending("today")[1] == state and not battle.events
    assert session.store.db.execute("SELECT count(*) FROM results").fetchone() == (0,)


def test_workflow_reopens_the_original_profile_and_hands_back_a_ranking_only_once(session, monkeypatch):
    battle = session.battle
    session._save("play", seed=123, route=RECORD.encode(), offset=4, in_flight=True)
    battle.recognition = lambda *_: False
    battle.result_page_ready = lambda _: True
    battle.read_hiro_tower_settlement = lambda _: ExamSettlement(1, 44, None)
    monkeypatch.setattr(workflow, "tower_game_day", lambda: "today")
    monkeypatch.setattr(workflow, "Archive", lambda profile: Archive(
        profile, root=session.store.directory.parent, clock=lambda: "today"))
    monkeypatch.setattr(workflow, "TowerEngine", Mock(return_value=session.engine))
    prepare = Mock()
    monkeypatch.setattr(workflow, "prepare_battle", prepare)
    for name in ("read_formation", "scanner_path", "_plan"):
        monkeypatch.setattr(workflow, name, Mock(side_effect=AssertionError("unrelated task")))
    workflow.run_task(Options("auto"), lambda: battle, lambda: False, Mock())
    prepare.assert_called_once_with(battle, session.engine)
    assert battle.events == ["stop"] and session.store.pending("today") is None
    assert session.store.db.execute("SELECT expected, actual, stars FROM results").fetchall() == [(50, 44, 3)]


def test_acknowledged_retry_reuses_saved_formation_without_starting_or_replanning(session):
    session._save("retry", seed=123, rebuild=False, route=RECORD.encode())
    session.player.inputs.pending.update(retry_job=82, taps=[
        dict(purpose="retry-same-formation", job=81), dict(purpose="retry-confirm", job=82)])
    session.player.inputs.save()
    plan = Mock()
    reopen(session).run("exam", session.store.pending("today")[1], plan)
    plan.assert_not_called()
    assert session.battle.events == ["play"] * 5 + ["stop"]


@pytest.mark.parametrize("error", ["option", "duplicate", "lost", "wrong-page"])
def test_mismatched_retry_does_not_open_the_exam(session, error):
    session._save("retry", seed=123, rebuild=False, route=RECORD.encode())
    session.player.inputs.pending.update(retry_job=82, taps=[
        dict(purpose="retry-rebuild-formation" if error == "option" else "retry-same-formation",
             job=82 if error == "duplicate" else 81),
        dict(purpose="retry-confirm", job=None if error == "lost" else 82)])
    session.player.inputs.save()
    with pytest.raises(ValueError, match="回执|页面"):
        reopen(session).run("formation" if error == "wrong-page" else "exam", session.store.pending("today")[1], Mock())
    assert session.store.pending("today")[1]["phase"] == "retry" and not session.battle.events


@pytest.mark.parametrize("paid", [False, True])
def test_sample_recording_keeps_fresh_free_retry_guard_and_separate_maa_jobs(session, monkeypatch, paid):
    battle = session.battle
    image, rows = sample_dialog()
    dialog = dict(kind="retry_confirm", title="再挑戦確認", body="ステージを再挑戦しますか？進行中のデータは破棄されます")
    monkeypatch.setattr(Frame, "dialog", property(lambda _: dialog))
    monkeypatch.setattr(guard, "word_at", lambda *_: "")
    battle.capture = lambda: image
    battle.poll = lambda read, purpose: read(image) or read(image)
    battle.ocr = Mock(return_value=rows)
    battle.check_screen_retry_budget = Mock()
    battle.target = Mock(return_value=(388, 1142, 173, 40))

    def tap(point, *, purpose):
        battle.events.append(purpose)
        if paid:
            dialog["body"] += "チケット"
        return 130 + len(battle.events)

    battle.click = tap
    session._save("retry", seed=123, rebuild=True, route=None)
    inputs = session.player.inputs

    def confirm():
        with inputs.observe("retry"):
            idol_road_maa.IdolRoadMaaBattle.confirm_sample_retry(battle, rebuild=True, check=session.check)

    if paid:
        with pytest.raises(ValueError, match="未点击"):
            confirm()
        assert battle.events == ["retry-rebuild-formation"]
        assert len(session.store.pending("today")[1]["pending"]["taps"]) == 1
    else:
        confirm()
        assert inputs.retry_receipt(True, None) == 132
        assert battle.events == ["retry-rebuild-formation", "retry-confirm"]
        taps = session.store.pending("today")[1]["pending"]["taps"]
        assert [(t["job"], t["point"]) for t in taps] == [(131, [187, 1035]), (132, [474, 1162])]
    assert battle.click == tap


@pytest.mark.parametrize("reason", ["timeout", "cancel", "invalid"])
def test_worker_failure_releases_the_offline_child_without_input(monkeypatch, reason):
    child = MagicMock()
    child.__enter__.return_value = child
    child.stdout = BytesIO(b"not a record\n")
    child.stdin = BytesIO()
    child.poll.return_value = None
    monkeypatch.setattr(worker, "engine_paths", lambda: ("offline.exe", "table"))
    monkeypatch.setattr(worker.subprocess, "Popen", Mock(return_value=child))
    check = Mock(side_effect=[None, InterruptedError()]) if reason == "cancel" else None
    with pytest.raises(InterruptedError if reason == "cancel" else ValueError,
                       match={"timeout": "超时", "cancel": None, "invalid": "运行失败"}[reason]):
        list(worker.events({"command": "fixture"}, timeout=0 if reason == "timeout" else 5, check=check))
    child.kill.assert_called_once()
    child.wait.assert_called_once()
    assert child.stdin.closed
