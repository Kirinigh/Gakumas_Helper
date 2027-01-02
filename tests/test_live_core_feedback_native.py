"""Use the visible green-tea example with a new native exam. Later jobs and HUDs are simulated."""

import json
from types import SimpleNamespace as NS
from dataclasses import asdict, replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import exam_hud, cultivation_maa_exam
from agent.production.paths import root as rule_root
from agent.live_decision.exam_loop import ExamNoProgress, ExamCardConfirmation
from agent.live_decision.live_core import timing, maa_host
from agent.live_decision.high_score import policy_factory
from agent.live_decision.idol_road_maa import TowerScreen
from agent.live_decision.live_core.loop import Effect, ExamLoop
from agent.live_decision.live_core.ports import Attempt, NativePort
from agent.live_decision.idol_road_runtime import ATTRIBUTES, TowerFrame, tower_opening
from agent.live_decision.live_core.maa_exam import MaaExam, _drive_exam
from agent.live_decision.cultivation_maa_exam import CultivationEntry, CultivationMaaExam
from agent.live_decision.high_score.contracts import PlanType, ActionKind, GameAction, DeckKnowledge
from agent.live_decision.high_score.decision_box import DecisionBox

pytestmark = pytest.mark.skipif(not rule_root().is_dir(), reason='requires pinned native exam runtime')

# The sixteen observed cells from the 2026-12-26 round-two hold dialog.
VISIBLE = dict(enumerate(('656', '698', '703', '437', '433', '439', '850', '852',
                          '99', '591', '591', '590', '418', '518', '555', '422')))


def host(path, owner, *, battle_type=CultivationMaaExam):
    battle = object.__new__(battle_type)
    battle.entry = CultivationEntry('produce-008', 'i_card-hski-3-018', 47)
    battle.context = NS(tasker=NS(stopping=False))
    battle.sequence, battle.algorithm = 1, 'uinet-2.1'
    battle.position_path, battle.position_owner = path, owner
    battle.observed_types, battle.timeline, battle.item_uses = [], {}, {}
    battle.lesson = battle.lesson_base = None
    battle.card_confirmation = None
    battle._art = lambda: None
    if battle_type is CultivationMaaExam:
        battle.exam_label = lambda _: 'r2'
    battle.log = lambda _: None
    battle.capture = object
    battle.click = lambda *_a, **_kw: pytest.fail('a restored transaction must not be sent again')
    return battle


@pytest.fixture
def before_turn_item(tmp_path, monkeypatch):
    """A real StartPlay trigger on a short exam. The first HUD still shows old genki."""
    from agent.route.hif_exam import HifMaaExam

    path = tmp_path / 'native-exam.json'
    monkeypatch.setattr(policy_factory, 'build_battle_policy', lambda *_a, **_kw: policy_factory.NativePolicy(None, 2))
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: None)
    monkeypatch.setattr('agent.live_decision.live_core.maa_exam._settled_exam_frame', lambda capture: capture())

    def player(owner):
        battle = host(path, owner, battle_type=HifMaaExam)
        battle.entry = CultivationEntry('produce-007', 'i_card-amao-3-000', 36, (311, 173, 207))
        battle.label, battle.live_screen = 'qualify-1', None
        battle.read_hand_strip = Mock(return_value=NS(hit=False))
        return battle

    b = player('first')
    b.item_uses = {'49': None}
    b.configure_resources(None, PlanType.SENSE, 7, (15750, 9260, 7820), None)
    b.observed_types.append(1)
    prior = TowerFrame('old', 7, 'vocal', 0, 32, 5, ('666', '643', '1'), (), (0, 1, 2),
                       statuses=(('good_condition_turns', 4), ('concentration', 7)))
    b.deck_ids = (*prior.hand, '3', '5', '7', '15', '17', '665')
    before = tower_opening(b.kernel, b.loadout, prior, b.deck_ids, native=True, partial_deck=True, item_uses=b.item_uses)
    rules = b.native_session = b.native_rules.open(before, b.loadout, None, b.observed_types,
                                                  item_uses=b.item_uses, statuses=prior.statuses)
    rules.exam.update(produce=b.entry.produce, step='AUDITION_MID1')
    end = next(a for a in rules.legal_actions(before, prior) if a.kind is ActionKind.END_TURN)
    deal = replace(prior, frame_id='dealt', turns=6, hand=('665', '3', '5'), stamina=34,
                   statuses=(('good_condition_turns', 3),))
    return b, before, end, deal, player


@pytest.mark.parametrize('button', [None, (628, 747, 72, 70)])
def test_late_startplay_never_commits_a_preview_or_requires_the_model_to_agree(before_turn_item, button):
    b, before, end, deal, _ = before_turn_item
    rules = b.native_session
    raw = rules.native.export_json()
    assert rules.turn_item_in_flight(before, end, deal)
    assert rules.turn_item_in_flight(before, None, replace(deal, genki=6, statuses=(('concentration', 7),)))
    assert not rules.turn_item_in_flight(before, None, replace(deal, genki=4))
    box = DecisionBox(rules, before, physical_drinks=True)
    bridge = MaaExam(None, b, box, None)
    now = 0.

    def sleep(seconds):
        nonlocal now
        now += seconds

    port = NativePort(bridge, b.label, pytest.fail, None, clock=lambda: now)
    port.overlay = lambda *_a, **_k: False
    port.ended = lambda img: False
    port.animation = pytest.fail
    stream = iter((TowerScreen(deal, (), button, {}),
                   TowerScreen(replace(deal, frame_id='still'), (), button, {}),
                   TowerScreen(replace(deal, frame_id='settled', genki=6), (), button, {})))
    b.capture = lambda: next(stream)
    b.observe_live = lambda img: img

    def dispatch(frame, *, force_skip):
        bridge.settlement = frame.screen.observation.genki
        return True

    port.dispatch = dispatch
    driver = ExamLoop(port, clock=port.clock, sleep=sleep)
    driver.last_turn = before.state.turns_remaining
    assert driver.run() == 6 and now == 2 * timing.STABLE_GAP
    assert rules.native.export_json() == raw and box.request is before
    sleep(timing.SETTLE_FAST_MAX)
    assert not port.settling_turn(bridge.recognize(TowerScreen(deal, (), None, {})), 7)


@pytest.fixture
def turn_item(before_turn_item):
    b, before, end, deal, player = before_turn_item
    rules = b.native_session
    step = rules.observe_frame(before, end, deal)
    rules.observe_transition(before.state, end, step)
    b.observed_types[:] = [1, 1]
    b.live_screen = TowerScreen(deal, tuple((30 + i * 180, 900, 110, 200) for i in deal.playable), None, {})
    b.save_committed_exam(step.request, deal)
    assert (step.request.state.genki, step.request.state.concentration) == (5, 9)
    play = next(a for a in rules.legal_actions(step.request, deal) if a.source_slot == 0)
    fresh = replace(deal, frame_id='settled', genki=6, statuses=deal.statuses + (('concentration', 9),))
    return b, step.request, play, fresh, player


@pytest.mark.parametrize('effect', ['delayed_item', 'score', 'unrelated'])
def test_idle_resume_uses_the_same_hud_as_live_without_reapplying_an_item(turn_item, effect):
    battle, request, _, fresh, player = turn_item
    prior = battle.live_screen.observation
    if effect == 'score':
        fresh = replace(prior, frame_id='score', score=prior.score + 37)
    elif effect == 'unrelated':
        fresh = replace(prior, frame_id='other', hand=('665', '3', '643'))
    screen = replace(battle.live_screen, observation=fresh)
    saved = battle.position_path.read_bytes()
    resumed = player('next')
    resumed.observe_live = lambda _: screen
    if effect == 'unrelated':
        with pytest.raises(ValueError):
            resumed.restore_committed_exam(battle.label)
        assert battle.position_path.read_bytes() == saved
        return
    box = DecisionBox(battle.native_session, request, physical_drinks=True)
    view = MaaExam(None, battle, box, None)
    current = view.refresh_live(view.recognized_frame(object(), screen), idle=True)
    assert current is not None
    assert resumed.restore_committed_exam(battle.label)
    restored = resumed._restored_exam_box.request
    assert (restored.state.genki, restored.state.score) == (fresh.genki, fresh.score)
    assert restored.state == current.state
    assert restored.card_slots == request.card_slots
    assert resumed.native_session.native.exam_card_play_count == battle.native_session.native.exam_card_play_count
    assert json.loads(resumed.native_session.native.export_json())['items'] == json.loads(
        battle.native_session.native.export_json())['items']


@pytest.mark.parametrize('reordered', [True, False])
@pytest.mark.parametrize('extra', [False, True])
@pytest.mark.parametrize('numbers', [{}, {'stamina': 35}, {'score': 37}, {'genki': 6}, {'genki': 6, 'score': 37}])
def test_retained_hand_and_late_counters_share_one_idle_rebind(turn_item, reordered, extra, numbers):
    battle, request, _, _, player = turn_item
    prior = battle.live_screen.observation
    retained = prior.hand[::-1] if reordered else prior.hand
    row = (*retained, '7') if extra else retained
    fresh = replace(prior, frame_id='now', hand=row, **numbers)
    screen = replace(battle.live_screen, observation=fresh)
    old_ids = {c.card_id: c.instance_id for c in request.state.deck.hand}
    origin = json.loads(battle.native_session.native.export_json())
    current = DecisionBox(battle.native_session, request, physical_drinks=True)
    view = MaaExam(None, battle, current, None)
    live = view.refresh_live(view.recognized_frame(object(), screen), idle=True)
    assert live is not None
    resumed = player('next')
    resumed.observe_live = lambda _: screen
    resumed.click = pytest.fail
    assert resumed.restore_committed_exam(battle.label)
    restored = resumed._restored_exam_box.request
    assert restored.state == live.state
    assert tuple(c.card_id for c in restored.state.deck.hand) == row
    assert {c.card_id: c.instance_id for c in restored.state.deck.hand if c.card_id in old_ids} == old_ids
    assert (restored.state.genki, restored.state.score, restored.state.stamina) == (fresh.genki, fresh.score, fresh.stamina)
    for session in (resumed.native_session, battle.native_session):
        actual = json.loads(session.native.export_json())
        assert actual['play_log'] == origin['play_log'] and actual['items'] == origin['items']


@pytest.mark.parametrize('pending', ['skip', 'confirmed'])
def test_added_turn_keeps_its_item_and_tracks_the_arriving_row(before_turn_item, pending):
    # A fresh real button and the same total can precede both the item
    # result and the last cards. The item and the grant have separate owners.
    *_, player = before_turn_item
    b = player('bonus')
    b.entry = CultivationEntry('produce-007', 'i_card-jsna-3-017', 43)
    b.item_uses = {'72': None, 'pitem_02-3-321-0': 1}
    b.configure_resources(None, PlanType.LOGIC, 2, (15750, 9260, 7820), None)
    old = TowerFrame('old', 2, 'visual', 0, 32, 5, ('672', '715', '650'), (), (0, 1, 2))
    b.live_screen = TowerScreen(old, (), None, {})
    deck = (*old.hand, '95', '23', '11', '427', '874', '45')
    before = tower_opening(b.kernel, b.loadout, old, deck, native=True, item_uses=b.item_uses)
    rules = b.native_session = b.native_rules.open(before, b.loadout, None, [3], item_uses=b.item_uses,
                                                  statuses=old.statuses)
    rules.exam.update(produce=b.entry.produce, step='AUDITION_MID1')
    saved = rules.native.export_json()
    box = DecisionBox(rules, before, physical_drinks=True)
    bridge = MaaExam(None, b, box, None)
    now = 0.
    port = NativePort(bridge, b.label, pytest.fail, None, clock=lambda: now)
    legal = rules.legal_actions(before, old)
    if pending == 'skip':
        action = next(a for a in legal if a.kind is ActionKind.END_TURN)
        port.attempt = Attempt('skip', now, phases={'primary'})
    else:
        action = next(a for a in legal if a.source_slot == 2)
        port.attempt = Attempt('play:2', now, phases={'card-open', 'card-confirm'})
    box.bind_host_action(before, action, legal)
    box.mark_dispatched(before, action, confirmed=pending != 'skip')
    trial = rules._fork(before, action, old)
    assert trial.current_turn == 2 and trial.remain_turn == old.turns and trial.extra_turn == 1
    new = replace(old, frame_id='partial', stamina=trial.stamina, genki=trial.block - 1, hand=('95', '23', '11'))
    assert rules.turn_item_in_flight(before, action, new)
    assert not rules.turn_item_in_flight(before, action, replace(new, hand=old.hand))

    def arriving(size, genki):
        nonlocal now
        now += timing.STABLE_GAP
        frame = replace(new, frame_id=str(now), hand=(*new.hand, '427', '874')[:size], genki=genki)
        boxes = tuple((i * (630 // size), 884, 190, 249) for i in range(size))
        sample = bridge.recognized_frame(object(), TowerScreen(frame, boxes, (623, 742, 69, 72), {}))
        return port.settling_turn(sample, old.turns)

    assert arriving(3, trial.block - 1)
    assert arriving(3, trial.block - 1)
    assert arriving(4, trial.block)
    assert arriving(5, trial.block)
    assert not arriving(5, trial.block)
    now += timing.SETTLE_FAST_MAX
    assert not arriving(3, trial.block - 1)
    assert box.request is before and box.pending_action == action and saved == rules.native.export_json()


def test_turn_item_visible_at_dispatch_discards_only_the_unsent_intent(turn_item):
    b, request, action, fresh, _ = turn_item
    box = DecisionBox(b.native_session, request, physical_drinks=True)
    bridge = MaaExam(None, b, box, None)
    port = NativePort(bridge, b.label, pytest.fail, None)
    frame = bridge.recognized_frame(object(), b.live_screen)
    assert port.settling_turn(frame, 7)
    bridge.read = lambda *_: (NS(candidates={'play:0': action}), 'screen')
    port.signature = lambda _: ((fresh.turns, fresh.stamina, fresh.genki), ())
    port.dialog_top = lambda _: None
    b.current_card_target = pytest.fail
    b.log = Mock()

    def choose(before, legal):
        box.bind_host_action(before, action, legal)
        return action

    box.choose = choose
    assert not port.dispatch(frame, force_skip=False)
    assert not port.pending and box.pending_action is None and not bridge.action_taps
    assert b.log.call_args.args[0]['reason'] == 'turn-start-changed'
    assert not port.memory.blocked and port.stale_streak == 1


def test_late_item_in_the_running_exam_does_not_replay_the_first_tap(turn_item, monkeypatch):
    b, request, action, fresh, _ = turn_item
    box = DecisionBox(b.native_session, request, physical_drinks=True)
    bridge = MaaExam(None, b, box, None)
    port = NativePort(bridge, b.label, pytest.fail, None)
    box.bind_host_action(request, action, b.native_session.legal_actions(request, b.live_screen.observation))
    box.mark_dispatched(request, action, confirmed=False)
    monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
    b.recognition = lambda *_a: False
    b.result_page_ready = lambda _: False
    b.observe_live = Mock(return_value=replace(b.live_screen, observation=fresh))
    port.attempt = Attempt('play:0', port.clock(), frame=bridge.recognized_frame(object(), b.live_screen),
                           phases={'card-open'}, card_point=(85, 1000))
    bridge.feedback = b.action_feedback(request, action, shared_ui=True)
    bridge.action_taps, bridge.last_job = 1, 1
    assert port.reconcile(bridge.recognize(object())) is Effect.MISSED
    assert not bridge.action_applied and box.pending_action is None and not port.pending
    assert box.request.state.genki == 6 and box.request.state.concentration == 9
    assert box.request.card_slots == request.card_slots and not b.native_session.native.exam_card_play_count
    assert b.read_hand_strip.call_count == 1


@pytest.fixture
def automatic_turn(before_turn_item, request):
    """The 06:06 qualifier. A confirmed move-to-top card leaves two cards visible until the deal."""
    *_, player = before_turn_item
    b = player('first')
    b.item_uses = {'49': None}
    b.configure_resources(None, PlanType.SENSE, 8, (16470, 8640, 12470), None)
    b.observed_types.append(3)
    card, target = getattr(request, 'param', ('599', '664'))
    before = TowerFrame('before', 8, 'visual', 0, 36, 1, (card, '597', target), (), (0, 2),
                        statuses=(('good_condition_turns', 3), ('concentration', 2)))
    b.deck_ids = (*before.hand, '144', '671', '107', '666')
    opening = tower_opening(b.kernel, b.loadout, before, b.deck_ids, native=True, partial_deck=True,
                            item_uses=b.item_uses)
    rules = b.native_session = b.native_rules.open(opening, b.loadout, None, b.observed_types,
                                                  item_uses=b.item_uses, statuses=before.statuses)
    rules.exam.update(produce=b.entry.produce, step='AUDITION_MID1')
    b.live_screen = TowerScreen(before, (), (628, 747, 72, 70), {})
    play = next(a for a in rules.legal_actions(opening, before) if a.source_slot == 0)
    interim = replace(before, frame_id='survivors', hand=before.hand[1:], playable=(1,), stamina=32,
                      statuses=(('good_condition_turns', 7), ('concentration', 5)))
    deal = replace(before, frame_id='turn4', turns=7, attribute='vocal', hand=('225', '144', '664'),
                   playable=(0, 1, 2), stamina=32, genki=2, explicit_upgrade_slots=frozenset({0}),
                   statuses=(('good_condition_turns', 6), ('concentration', 7)))
    return b, opening, play, interim, deal, player


@pytest.mark.parametrize('automatic_turn', [('87', '664')], indirect=True)
def test_immediate_extra_play_is_not_a_turn_ending_animation(automatic_turn):
    b, request, play, interim, _, _ = automatic_turn
    rules = b.native_session
    assert not rules.turn_end_in_flight(request, play, interim)
    trial = rules.trial(request, play, interim)
    assert trial.current_turn == rules.native.current_turn
    assert any(token[0] == 'play' for token in trial.legal_actions())


@pytest.mark.parametrize('restored', [False, True])
def test_turn_ending_animation_cannot_supply_an_extra_play(automatic_turn, monkeypatch, restored):
    b, request, play, interim, deal, player = automatic_turn
    now = 0.
    monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
    if restored:
        b.live_screen = replace(b.live_screen, boxes=tuple((48 + i * 216, 883, 187, 251) for i in range(3)))
        b.save_committed_exam(request, b.live_screen.observation)
        saved = json.loads(b.position_path.read_bytes())
        taps = [dict(run='first', phase=phase, job=i, frame=phase, purpose='hiro-exam', point=[115, 1010])
                for i, phase in enumerate(('card-open', 'card-confirm'), 1)]
        saved['pending'] = dict(action=asdict(play), job=1, confirmed=2, run='first', taps=taps,
                                card_target=saved['boxes'][0])
        b._write_position(saved)
        b = player('next')
        b.observe_live = lambda _: TowerScreen(interim, (), None, {})
        assert b.restore_committed_exam(b.label)
        box = b._restored_exam_box
        assert box.pending_action == play and json.loads(b.position_path.read_bytes()) == saved
        bridge = MaaExam(None, b, box, None)
        bridge.restore_panel(b.resume_panel)
        port = NativePort(bridge, b.label, pytest.fail, None, clock=lambda: now)
    else:
        box = DecisionBox(b.native_session, request, physical_drinks=True)
        bridge = MaaExam(None, b, box, None)
        port = NativePort(bridge, b.label, pytest.fail, None, clock=lambda: now)
        box.bind_host_action(request, play, b.native_session.legal_actions(request, b.live_screen.observation))
        box.mark_dispatched(request, play, confirmed=True)
        port.attempt = Attempt('play:0', now, phases={'card-open', 'card-confirm'})
        b.card_confirmation = ExamCardConfirmation((49, 883, 187, 251), now)
        bridge.action_taps, bridge.last_job = 2, 100
        bridge.feedback = b.action_feedback(request, play, shared_ui=True)
    rules = b.native_session
    raw = rules.native.export_json()
    b.recognition = lambda *_a: False
    b.result_page_ready = lambda _: False
    b.observe_live = lambda img: img
    port.overlay = lambda *_a, **_kw: False
    port.ended = lambda _: False
    port.dispatch = pytest.fail
    driver = ExamLoop(port, clock=port.clock)
    driver.last_turn = 8
    for now in (0., .6, 1.4, 2.3, 3.5):
        port.capture = Mock(return_value=TowerScreen(replace(interim, frame_id=f'still-{now}'), (), None, {}))
        driver.tick()
        assert rules.native.export_json() == raw and rules.candidate is None
        assert box.pending_action == play and port.pending
    now = 4.5
    port.capture = Mock(return_value=TowerScreen(replace(deal, frame_id='arriving', genki=1), (), None, {}))
    driver.tick()
    assert box.pending_action == play and port.pending
    now = 5.2
    port.capture = Mock(return_value=TowerScreen(deal, (), (628, 747, 72, 70), {}))
    driver.tick()
    assert box.pending_action is None and not port.pending
    assert rules.native.exam_card_play_count == 1
    assert box.request.state.turns_remaining == 7 and box.request.state.genki == 2
    assert box.request.state.actions_remaining == 2


@pytest.mark.parametrize('ready', ['button', 'new_hand', 'fallback'])
def test_possible_extra_play_resumes_on_evidence_or_normal_settle_limit(automatic_turn, ready):
    b, request, play, interim, _, _ = automatic_turn
    rules = b.native_session
    box = DecisionBox(rules, request, physical_drinks=True)
    bridge = MaaExam(None, b, box, None)
    now = 0.
    port = NativePort(bridge, b.label, pytest.fail, None, clock=lambda: now)
    box.bind_host_action(request, play, rules.legal_actions(request, b.live_screen.observation))
    box.mark_dispatched(request, play, confirmed=True)
    port.attempt = Attempt('play:0', now, phases={'card-open', 'card-confirm'})
    first = TowerScreen(interim, (), None, {})
    assert port.settling_play(bridge.recognized_frame(object(), first))
    now = timing.SETTLE_FAST_MAX if ready == 'fallback' else timing.STABLE_GAP
    hand = ('597', '107') if ready == 'new_hand' else interim.hand
    fresh = replace(first, observation=replace(interim, frame_id='new', hand=hand),
                    skip=(628, 747, 72, 70) if ready == 'button' else None)
    assert not port.settling_play(bridge.recognized_frame(object(), fresh))


@pytest.fixture
def pending_during_turn_end(automatic_turn):
    return _pending_on_survivors(automatic_turn, immediate=False)


def _pending_on_survivors(automatic_turn, *, immediate):
    b, request, play, interim, deal, player = automatic_turn
    rules = b.native_session
    if immediate:
        trial = rules.trial(request, play)
        assert trial.remain_turn == interim.turns
        interim = replace(interim, stamina=trial.stamina, genki=trial.block, score=trial.score,
                          statuses=(('concentration', trial.lesson_buff),))
    held = rules.observe_frame(request, play, interim)
    assert held and held.request.state.actions_remaining == 1
    if immediate:
        assert 'actions_remaining' not in rules.observed_delta
    else:
        assert rules.observed_delta['actions_remaining'] == 1
    rules.observe_transition(request.state, play, held)
    b.live_screen = TowerScreen(interim, ((157, 883, 188, 251), (374, 884, 188, 250)), None, {})
    b.save_committed_exam(held.request, interim)
    tap = next(a for a in rules.legal_actions(held.request, interim) if a.source_slot == 1)
    return b, held.request, tap, deal, player


@pytest.mark.parametrize('restore', [False, True])
def test_dialog_confirmation_without_select_is_not_an_opening_tap(pending_during_turn_end, monkeypatch, restore):
    b, request, action, deal, player = pending_during_turn_end
    saved = json.loads(b.position_path.read_bytes())
    prior = b.live_screen
    trial = b.native_session.trial(request, action, deal, observed_draws=True)
    actual = replace(deal, stamina=trial.stamina, genki=trial.block)
    screen = TowerScreen(actual, ((50, 883, 187, 249), (265, 883, 189, 249), (482, 884, 188, 250)),
                         (628, 747, 72, 70), {})
    if restore:
        taps = [dict(run='first', phase=phase, job=101+i, frame=str(i), purpose='hiro-exam', point=xy)
                for i, (phase, xy) in enumerate([('card-open', [440, 1010]), ('dialog-confirm', [460, 1120])])]
        saved['pending'] = dict(action=asdict(action), job=101, confirmed=False, run='first', taps=taps,
                                card_target=saved['boxes'][1])
        b._write_position(saved)
        b = player('next')
    b.observe_live = lambda _: screen
    b.reobserve_pending = lambda *_a, **_kw: pytest.fail('confirmed dialog is not an unconfirmed tap')
    b.observe_native_successor = Mock(wraps=b.observe_native_successor)
    if restore:
        assert b.restore_committed_exam(b.label)
        box = b._restored_exam_box
    else:
        monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
        b.recognition = lambda *_a: False
        b.result_page_ready = lambda _: False
        box = DecisionBox(b.native_session, request, physical_drinks=True)
        box.bind_host_action(request, action, b.native_session.legal_actions(request, prior.observation))
        box.mark_dispatched(request, action, confirmed=True)
        bridge = MaaExam(None, b, box, None)
        bridge.feedback = b.action_feedback(request, action, shared_ui=True)
        bridge.action_taps, bridge.last_job, bridge.dialog_confirmation_sent = 2, 102, True
        assert bridge.observe(object()) and bridge.action_applied
    assert b.observe_native_successor.call_args.kwargs['confirmed']
    assert box.pending_action is None and b.native_session.native.exam_card_play_count == 2


@pytest.mark.parametrize('restore', [False, True])
@pytest.mark.parametrize('update', [dict(stamina=30), dict(score=320)])
def test_first_tap_lost_during_previous_effect_rebinds_the_hand(pending_during_turn_end, monkeypatch, restore, update):
    b, request, action, _, player = pending_during_turn_end
    saved = json.loads(b.position_path.read_bytes())
    prior = b.live_screen
    changed = replace(prior.observation, frame_id='arrived', **update)
    monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
    if restore:
        tap = dict(run='first', phase='card-open', job=101, frame='open', purpose='hiro-exam', point=[440, 1010])
        saved['pending'] = dict(action=asdict(action), job=101, confirmed=False, run='first', taps=[tap],
                                card_target=saved['boxes'][1])
        b._write_position(saved)
        b = player('next')
        b.observe_live = lambda _: replace(prior, observation=changed)
        assert b.restore_committed_exam(b.label)
        box = b._restored_exam_box
        bridge = MaaExam(None, b, box, None)
        bridge.restore_panel(b.resume_panel)
        port = NativePort(bridge, b.label, pytest.fail, None)
    else:
        box = DecisionBox(b.native_session, request, physical_drinks=True)
        bridge = MaaExam(None, b, box, None)
        port = NativePort(bridge, b.label, pytest.fail, None)
        box.bind_host_action(request, action, b.native_session.legal_actions(request, prior.observation))
        box.mark_dispatched(request, action, confirmed=False)
        port.attempt = Attempt('play:1', port.clock(), frame=bridge.recognized_frame(object(), prior),
                               phases={'card-open'}, card_point=(440, 1010))
        bridge.feedback = b.action_feedback(request, action, shared_ui=True)
        bridge.action_taps, bridge.last_job = 1, 101
    b.recognition = lambda *_a: False
    b.result_page_ready = lambda _: False
    b.observe_live = lambda _: replace(prior, observation=changed)
    port.attempt.start -= timing.EFFECT_WAIT
    current = json.loads(b.native_session.native.export_json())
    loop = ExamLoop(port)
    first = port.recognize(port.capture())
    loop._live(first)
    first_gap = loop.next_poll
    assert box.pending_action == action
    # Reusing the same capture or passing through an interstitial cannot prove a miss.
    loop._live(first)
    port.capture()
    changed = replace(changed, frame_id='settling')
    loop._live(port.recognize(port.capture()))
    assert box.pending_action == action
    changed = replace(changed, frame_id='settled')
    loop._live(port.recognize(port.capture()))
    assert box.pending_action is None and not port.pending and not bridge.action_applied and not bridge.reconciling
    assert not loop.misses and not port.memory.blocked
    assert (box.request.state.stamina, box.request.state.score) == (changed.stamina, changed.score)
    committed = json.loads(b.position_path.read_bytes())
    assert not committed.get('pending')
    native = json.loads(committed['native'])
    assert native['play_log'] == current['play_log'] and native['zones'] == current['zones']
    assert native['items'] == current['items']
    assert action in b.native_session.legal_actions(box.request, changed)
    assert first_gap == .3


@pytest.mark.parametrize('restore', [False, True])
@pytest.mark.parametrize('automatic_turn', [('599', card) for card in ('664', '87', '15', '17', '23')], indirect=True)
def test_automatic_turn_with_item_and_new_card_does_not_charge_first_tap(
        pending_during_turn_end, monkeypatch, restore):
    b, request, action, deal, player = pending_during_turn_end
    original = json.loads(b.native_session.native.export_json())
    screen = TowerScreen(deal, ((50, 883, 187, 249), (265, 883, 189, 249), (482, 884, 188, 250)),
                         (628, 747, 72, 70), {})
    if restore:
        saved = json.loads(b.position_path.read_bytes())
        tap = dict(run='first', phase='card-open', job=101, frame='open', purpose='hiro-exam', point=[440, 1010])
        saved['pending'] = dict(action=asdict(action), job=101, confirmed=False, run='first', taps=[tap],
                                card_target=saved['boxes'][1])
        b._write_position(saved)
        b = player('next')
        b.observe_live = lambda _: screen
        assert b.restore_committed_exam(b.label)
        box = b._restored_exam_box
    else:
        box = DecisionBox(b.native_session, request, physical_drinks=True)
        bridge = MaaExam(None, b, box, None)
        port = NativePort(bridge, b.label, pytest.fail, None)
        box.bind_host_action(request, action, b.native_session.legal_actions(request, b.live_screen.observation))
        box.mark_dispatched(request, action, confirmed=False)
        monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
        b.recognition = lambda *_a: False
        b.result_page_ready = lambda _: False
        b.observe_live = lambda _: screen
        port.attempt = Attempt('play:1', port.clock(), frame=bridge.recognized_frame(object(), b.live_screen),
                               phases={'card-open'}, card_point=(440, 1010))
        bridge.feedback = b.action_feedback(request, action, shared_ui=True)
        bridge.action_taps, bridge.last_job = 1, 101
        # A new deal is already progress. The old slot must not count toward
        # three consecutive failures or a forced skip in the new turn.
        assert port.reconcile(bridge.recognize(object())) is Effect.REREAD
        assert not bridge.action_applied and not port.pending
        assert not port.memory.blocked and not port.same_misses
    state = box.request.state
    assert box.pending_action is None
    assert (state.turns_remaining, state.stamina, state.genki, state.concentration) == (7, 32, 2, 7)
    assert state.actions_remaining == 2
    assert tuple(c.card_id for c in state.deck.hand) == deal.hand
    assert state.score_multiplier == 16.47
    saved = json.loads(b.position_path.read_bytes())
    current = json.loads(saved['native'])
    assert not saved.get('pending')
    assert current['play_log'] == original['play_log'] and current['exam_card_play_count'] == 1
    assert current['items'][0][1] == original['items'][0][1] + 1
    assert current['zones']['lost'] == original['zones']['lost']
    assert current['remaining_actions'] == 1
    rules = b.native_session
    assert rules.legal_actions(box.request, deal)
    stats = rules._observation(tuple(rules.actions))['num']
    assert (stats['playable'], stats['plays']) == (2, 0)


@pytest.mark.parametrize('automatic_turn', [('599', '15'), ('599', '17')], indirect=True)
def test_equal_cost_play_with_its_visible_status_still_commits(pending_during_turn_end):
    b, request, play, deal, _ = pending_during_turn_end
    rules = b.native_session
    # Same resources as the automatic end, but the actual buff identifies the play.
    key = 'good_condition_turns' if b.live_screen.observation.hand[1] == '15' else 'concentration'
    actual = replace(deal, statuses=((key, 9),), score=500)
    b.observe_live = lambda _: replace(b.live_screen, observation=actual)
    step = b.reobserve_pending(object(), request, play, first_tap=True)
    rules.observe_transition(request.state, play, step)
    assert rules.native.exam_card_play_count == 2 and rules.native.score == 500
    assert getattr(step.request.state, key) == 9


@pytest.mark.parametrize('automatic_turn,immediate', [(('599', '23'), False), (('87', '23'), True)],
                         indirect=['automatic_turn'], ids=['next-turn', 'this-turn'])
@pytest.mark.parametrize('restore', [False, True])
@pytest.mark.parametrize('confirmation', [None, 'card-confirm', 'dialog-confirm'])
def test_identical_deal_uses_the_previous_play_without_overriding_confirmations(
        automatic_turn, immediate, restore, confirmation, monkeypatch):
    """天賦の才+ grants its action later, シュプレヒコール+ now. Both lead into 眠気."""
    b, request, action, deal, player = _pending_on_survivors(automatic_turn, immediate=immediate)
    rules = b.native_session
    prior = b.live_screen
    # The ordinary pre-decision re-read changes the frame ID, not the play allowance.
    new = replace(prior.observation, frame_id='unchanged-hand')
    request = rules.observed_position(request, new)
    rules.reobserve(request)
    b.accept_live_screen(replace(prior, observation=new), request)
    b.save_committed_exam(request, new)
    assert action in rules.legal_actions(request, new)
    # Neither branch is given the next hand. Even the dealt instances coincide.
    played, passive = (rules.trial(request, a) for a in (action, None))
    assert played.zone('hand') == passive.zone('hand') and played.remain_turn == passive.remain_turn == 7
    assert (played.score, played.stamina, played.block) == (passive.score, passive.stamina, passive.block)
    refs = rules._cards(played, request.state)
    deal = replace(deal, hand=tuple(refs[g].card_id for g in played.zone('hand')),
                   attribute=ATTRIBUTES[played.turn_types[played.current_turn-1]-1],
                   stamina=played.stamina, genki=played.block, score=played.score,
                   explicit_upgrade_slots=frozenset(), statuses=(('concentration', played.lesson_buff),))
    fresh = TowerScreen(deal, tuple((49+i*216, 883, 188, 251) for i in range(3)), (628, 747, 72, 70), {})
    phases = ['card-open'] + ([confirmation] if confirmation else [])
    applied = immediate or confirmation is not None
    if restore:
        saved = json.loads(b.position_path.read_bytes())
        taps = [dict(run='first', phase=phase, job=101+i, frame=phase, purpose='hiro-exam', point=[440, 1010])
                for i, phase in enumerate(phases)]
        saved['pending'] = dict(action=asdict(action), job=101, confirmed=102 if confirmation == 'card-confirm' else False,
                                run='first', taps=taps, card_target=saved['boxes'][1])
        b._write_position(saved)
        b = player('next')
        b.observe_live = lambda _: fresh
        assert b.restore_committed_exam(b.label)
        box = b._restored_exam_box
    else:
        box = DecisionBox(rules, request, physical_drinks=True)
        bridge = MaaExam(None, b, box, None)
        port = NativePort(bridge, b.label, pytest.fail, None)
        box.bind_host_action(request, action, rules.legal_actions(request, new))
        box.mark_dispatched(request, action, confirmed=bool(confirmation))
        monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
        b.recognition = lambda *_a: False
        b.result_page_ready = lambda _: False
        b.observe_live = lambda _: fresh
        if confirmation == 'card-confirm':
            b.card_confirmation = ExamCardConfirmation(prior.boxes[1], port.clock())
        bridge.dialog_confirmation_sent = confirmation == 'dialog-confirm'
        bridge.feedback = b.action_feedback(request, action, shared_ui=True)
        bridge.action_taps, bridge.last_job = len(phases), 100+len(phases)
        port.attempt = Attempt('play:1', port.clock(), phases=set(phases), card_point=(440, 1010))
        assert port.reconcile(bridge.recognize(object())) is (Effect.APPLIED if applied else Effect.REREAD)
        assert not port.pending and not port.same_misses and not port.memory.blocked
    assert box.pending_action is None
    current = json.loads(b.position_path.read_bytes())
    assert not current.get('pending') and not current.get('followup_play')
    native = b.native_session.native
    assert native.remain_turn == 7 and native.exam_card_play_count == 1 + int(applied)
    assert action.card_instance_id in native.zone('lost' if applied else 'grave')
    assert action.card_instance_id not in native.zone('grave' if applied else 'lost')
    assert native.zone('hand') == played.zone('hand')
    assert b.native_session.legal_actions(box.request, deal)
    assert box.request.state.actions_remaining == (1 if immediate else 2)


@pytest.mark.parametrize('automatic_turn', [('599', '23')], indirect=True)
@pytest.mark.parametrize('changed', ['missing', 'previous', 'hand', 'turn', 'plays'])
def test_costless_play_is_not_disproved_by_unchanged_counters(pending_during_turn_end, changed):
    b, request, play, deal, _ = pending_during_turn_end
    rules = b.native_session
    # Without a matching earlier play the old uncertainty still applies.
    if changed == 'missing':
        rules.followup_play = None
    else:
        rules.followup_play[changed] = None
    prior = rules.native.export_json()
    b.observe_live = lambda _: replace(b.live_screen, observation=deal)
    assert b.reobserve_pending(object(), request, play, first_tap=True) is None
    assert rules.native.export_json() == prior and rules.candidate is None


@pytest.mark.parametrize('automatic_turn', [('599', '23')], indirect=True)
def test_unconfirmed_card_that_left_before_the_deal_is_never_undone(pending_during_turn_end):
    b, request, play, deal, _ = pending_during_turn_end
    rules = b.native_session
    prior = b.live_screen
    left = replace(prior.observation, frame_id='card-left', hand=('597',), playable=())
    b.observe_live = lambda _: replace(prior, observation=left)
    step = b.reobserve_pending(object(), request, play, first_tap=True)
    rules.observe_transition(request.state, play, step)
    assert play.card_instance_id in rules.native.zone('lost')
    after = rules.observed_position(step.request, deal)
    rules.reobserve(after)
    assert play.card_instance_id in rules.native.zone('lost')
    assert rules.native.exam_card_play_count == 2 and rules.native.remain_turn == 7
    assert 'followup_play' not in rules.committed_position(after)


@pytest.mark.parametrize('automatic_turn', [('599', '23')], indirect=True)
def test_a_changed_hand_does_not_reuse_the_previous_grant_if_it_changes_back(pending_during_turn_end):
    b, request, _, _, _ = pending_during_turn_end
    rules = b.native_session
    original = b.live_screen.observation
    assert rules.committed_position(request)['followup_play']['source'] == 'survivors'
    for index, hand in enumerate((original.hand[::-1], original.hand)):
        frame = replace(original, frame_id=f'changed-{index}', hand=hand)
        request = rules.observed_position(request, frame)
        rules.reobserve(request)
        assert 'followup_play' not in rules.committed_position(request)


@pytest.mark.parametrize('automatic_turn', [('599', '23')], indirect=True)
def test_unchanged_engine_preflight_still_belongs_to_the_previous_play(pending_during_turn_end):
    b, request, play, deal, _ = pending_during_turn_end
    rules = b.native_session
    b.algorithm = 'gakumas-engine'
    box = DecisionBox(rules, request, physical_drinks=True)
    bridge = MaaExam(None, b, box, None)
    before = b.live_screen
    verified = replace(before, observation=replace(before.observation, frame_id='exact-preflight'))
    current = bridge.refresh_live(bridge.recognized_frame(object(), verified), idle=True)
    assert current.snapshot_id == request.snapshot_id and b.live_screen == verified
    assert play in rules.legal_actions(request, verified.observation)
    b.observe_live = lambda _: replace(before, observation=deal)
    observed = b.reobserve_pending(object(), request, play, first_tap=True)
    rules.reobserve(observed.request)
    assert rules.native.exam_card_play_count == 1 and play.card_instance_id in rules.native.zone('grave')


def test_automatic_turn_never_discards_a_real_play_or_explains_unrelated_changes(pending_during_turn_end):
    b, request, play, deal, _ = pending_during_turn_end
    rules = b.native_session
    old = rules.native.export_json()
    for inconsistent in (replace(deal, genki=4), replace(deal, stamina=30), replace(deal, turns=6),
                         replace(deal, drinks=((0, '12'),))):
        b.observe_live = lambda _, value=inconsistent: replace(b.live_screen, observation=value)
        assert b.reobserve_pending(object(), request, play, first_tap=True) is None
        assert rules.native.export_json() == old
    trial = rules.trial(request, play, deal, observed_draws=True)
    actual = replace(deal, stamina=trial.stamina, genki=trial.block)
    b.observe_live = lambda _: replace(b.live_screen, observation=actual)
    step = b.reobserve_pending(object(), request, play, first_tap=True)
    rules.observe_transition(request.state, play, step)
    assert rules.native.exam_card_play_count == 2


def _shown_multiplier(battle, screen, rate):
    from agent.live_decision.live_core.hud import ExamHud, Reading

    frame = screen.observation
    measured = ExamHud(frame.frame_id, battle.label)
    measured.fields.update(attribute=Reading(frame.attribute, 'attribute_hud'),
                           verified_permil=Reading(rate, 'attribute_hud'))
    return replace(screen, hud=measured)


def _status(slot, name, value, unit=None, *, duration=None):
    from agent.live_decision.idol_road_status import VisibleStatus

    return VisibleStatus(slot, 'status', 'ProduceExamEffectType_Exam' + name, None, value, unit, duration, (),
                         False, False)


def test_native_ready_observation_keeps_the_attribute_rank_stance_and_live_statuses_without_percent(turn_item):
    from agent.production.contracts import GameState
    from agent.production.loop.reduce import reduce
    from agent.production.vision.observe import observation
    from agent.live_decision.live_core.hud import ExamHud, Reading
    from agent.live_decision.live_core.ports import TurnMemory

    b, request, _, _, _ = turn_item
    rules = b.native_session
    screen = b.live_screen
    current = replace(screen.observation, statuses=(('motivation', 0), ('good_impression_turns', 21)),
                      status_slots=(_status(0, 'StaminaConsumptionDown', 2, 'ターン'),
                                    _status(1, 'ReviewMultiple', 35, '%', duration=1)),
                      stance=dict(type='Concentration', step=2, full_power_point=0))
    hud = ExamHud(current.frame_id, b.label)
    hud.fields.update(attribute=Reading('vocal', 'attribute_hud'), rank=Reading(2, 'ranking'),
                      rivals=Reading((815, None), 'ranking'), status_slots=Reading(current.status_slots, 'status_column'),
                      stance=Reading(current.stance, 'stance_icon_and_gauge'))
    b.live_screen = replace(screen, observation=current, hud=hud)
    box = DecisionBox(rules, request, physical_drinks=True)
    bridge = MaaExam(None, b, box, lambda turn: rules.legal_actions(turn, current))
    bridge.session = NS(trace=None, observe=Mock(return_value=None))
    bridge.read(bridge.recognized_frame(object(), b.live_screen), TurnMemory(b.label))
    captured = bridge.session.observe.call_args.kwargs
    fields = captured['fields']
    obs = observation(1, 0., captured['scene'], fields, area='produce', ready=captured['ready'])
    exam = reduce(GameState(), obs).exam
    assert exam['attr'] == 'Vo' and exam['multiplier_permil'] is None
    assert exam['my_rank_index'] == 2 and exam['npc_scores'] == [815, None]
    assert (exam['motivation'], exam['impression']) == (0, 21)
    assert exam['stance'] == current.stance
    assert [(row['value'], row['unit']) for row in exam['statuses']] == [(2, 'turns'), (35, 'percent')]
    assert exam['statuses'][1]['turns'] == 1
    assert 'estimated_upgrade_slots' in fields and fields['hand'][0]['card_id'] == current.hand[0]


@pytest.mark.parametrize('version', [1, 2])
def test_native_model_keeps_unique_visible_effects_without_rewriting_native_layers(turn_item, version):
    b, request, _, _, _ = turn_item
    rules = b.native_session
    rules.observation_version = version
    before = rules.native.export_json()
    slots = (_status(0, 'StaminaConsumptionDown', 2, 'ターン'),
             _status(1, 'LessonValueMultiple', 35, '%', duration=1),
             _status(2, 'AntiDebuff', 1, '回'),
             replace(_status(3, 'BlockRestriction', 2, 'ターン'), alternatives=('other',)),
             replace(_status(4, 'Panic', 1, 'ターン'), faint=True),
             _status(5, 'ReviewMultiple', 135, '%', duration=2),
             _status(6, 'ReviewMultiple', 10, '%', duration=1))
    frame = replace(b.live_screen.observation, status_slots=slots)
    legal = rules.legal_actions(request, frame)
    views = []

    def decide(view):
        views.append(view)
        return dict(action=view['legal'][0], probs=[1.] + [0.] * (len(view['legal']) - 1))

    rules.model = NS(decide=decide)
    assert rules.choose(request, legal) in legal
    view, = views
    assert ['stamina_consumption_down', 1., 2] in view['status']
    assert ['lesson_parameter_multiple', .35, 1] in view['status']
    assert ['anti_debuff', 1., -1] in view['status']
    assert not {'block_restriction', 'panic', 'review_multiple'}.intersection(row[0] for row in view['status'])
    assert rules.native.export_json() == before
    rules.legal_actions(request, replace(frame, status_slots=()))
    assert 'anti_debuff' not in {row[0] for row in rules._observation(tuple(rules.actions))['status']}


def test_remaining_one_turn_is_not_lost_and_stacked_totals_are_not_flattened():
    from agent.live_decision.idol_road_native import _with_visible_statuses

    slots = (_status(0, 'StaminaConsumptionDown', 1, 'ターン'), _status(1, 'ReviewMultiple', 135, '%', duration=1))
    layers = [['review_multiple', 1.25, -1], ['review_multiple', .1, 1]]
    view = {'status': [['stamina_consumption_down', 1., 2], *layers]}
    shown = _with_visible_statuses(view, slots)
    assert shown['status'] == [['stamina_consumption_down', 1., 1], *layers]
    assert view['status'] == [['stamina_consumption_down', 1., 2], *layers]


@pytest.mark.parametrize('version', [1, 2])
def test_same_frame_multiplier_reaches_policy_rules_save_and_reload(turn_item, version):
    from agent.production.contracts import GameState
    from agent.production.loop.reduce import reduce
    from agent.production.vision.observe import observation
    from agent.live_decision.live_core.ports import TurnMemory

    b, request, _, _, player = turn_item
    rules = b.native_session
    rules.observation_version = version
    box = DecisionBox(rules, request, physical_drinks=True)
    bridge = MaaExam(None, b, box, lambda current: rules.legal_actions(current, b.live_screen.observation))
    bridge.session = NS(trace=None, observe=Mock(return_value=None))
    memory = TurnMemory(b.label)
    b.multiplier_sources = ('checkpoint',) * 3
    before = json.loads(rules.native.export_json())
    values = [16690, *b.multipliers[1:]]
    read = _shown_multiplier(b, b.live_screen, values[0])
    state, _ = bridge.read(bridge.recognized_frame(object(), read), memory)
    captured = bridge.session.observe.call_args.kwargs
    assert state.candidates and captured['ready'] and captured['fields']['multiplier_pct'] == 1669
    obs = observation(1, 0., captured['scene'], captured['fields'], area='produce', ready=captured['ready'])
    assert reduce(GameState(), obs).exam['attr_permil'] == {'Vo': 16690}
    assert memory.attr_permil == {'Vo': 16690}
    assert box.request.state.score_multiplier == 16.69 and box.request.snapshot_id == request.snapshot_id
    assert (box.request.state.score_multiplier, *box.request.state.future_score_multipliers) == tuple(
        values[('vocal', 'dance', 'visual').index(attr)] / 1000 for attr in request.state.turn_attributes)
    view = rules._observation(tuple(rules.actions))
    assert view['v'] == f'uiobs.v{version}' and view['exam']['permil'] == values
    saved = json.loads(b.position_path.read_bytes())
    assert json.loads(saved['native']) == dict(before, bonus_permil=[[i, n] for i, n in enumerate(values, 1)])
    assert saved['binding']['multipliers'] == values
    assert saved['binding']['multiplier_sources'] == ['hud', 'checkpoint', 'checkpoint']
    assert saved['public']['state']['score_multiplier'] == 16.69

    resumed = player('again')
    resumed.observe_live = lambda _: replace(read, hud=None)
    assert resumed.restore_committed_exam(b.label)
    assert resumed._restored_exam_box.request.state.score_multiplier == 16.69
    assert resumed.native_session.multipliers == tuple(values) == resumed.multipliers
    assert resumed.multiplier_sources == ('hud', 'checkpoint', 'checkpoint')


def test_first_accepted_frame_after_action_updates_rates_before_any_extra_read(before_turn_item):
    b, before, end, deal, _ = before_turn_item
    rules = b.native_session
    b.multiplier_sources = ('checkpoint',) * 3
    box = DecisionBox(rules, before, physical_drinks=True)
    box.bind_host_action(before, end, (end,))
    box.mark_dispatched(before, end, confirmed=True)
    fresh = _shown_multiplier(b, TowerScreen(replace(deal, genki=6), (), None, {}), 16690)
    bridge = MaaExam(None, b, box, None)
    bridge.recognize = lambda _: NS(screen=fresh)
    bridge.action_taps = 1

    def observed(_):
        step = rules.observe_frame(before, end, fresh.observation)
        assert step is not None
        b.accept_live_screen(fresh, step.request)
        return step

    bridge.feedback = NS(read=observed)
    assert bridge.observe(object()) and box.pending_action is None
    assert box.request.state.score_multiplier == 16.69
    assert rules._observation((('end',),))['exam']['permil'][0] == 16690
    b.save_committed_exam(box.request, fresh.observation)
    current = json.loads(b.position_path.read_bytes())
    assert current['binding']['multipliers'][0] == 16690
    assert current['public']['state']['score_multiplier'] == 16.69
    assert not current.get('pending')


@pytest.mark.parametrize('mode', ['cultivation', 'tower'])
def test_finite_item_badge_first_visible_after_opening_reaches_policy_and_same_frame_save(
        turn_item, monkeypatch, mode):
    from agent.live_decision import idol_road_maa as tower
    from agent.live_decision import cultivation_maa_exam as cultivation

    b, request, _, _, _ = turn_item
    rules = b.native_session
    assert b.item_uses == {'49': None}
    source = 'enchant-p_item_effect_00-3-020-0-enc01'
    assert [source, 1, -1] in rules._observation((('end',),))['ench']
    b.image = object()
    b.unplayable_drinks = set()
    b._counter_keys = {'49': '49'}
    read = Mock(return_value={'49': 0})
    if mode == 'tower':
        b.observed_item_uses = lambda: tower.IdolRoadMaaBattle.observed_item_uses(b)
    monkeypatch.setattr(maa_host if mode == 'tower' else cultivation, 'read_bound_item_uses', read)
    legal = b.native_legal_reader()
    assert legal(request) and legal(request)
    assert read.call_count == 1
    assert all(row[0] != source for row in rules._observation(tuple(rules.actions))['ench'])
    b.save_committed_exam(request, b.live_screen.observation)
    saved = json.loads(b.position_path.read_bytes())
    assert json.loads(saved['native']) == json.loads(rules.native.export_json())
    assert saved['binding']['items'] == {'49': None} and not saved.get('pending')


def test_rate_read_cannot_change_a_dispatched_action_or_preempt_its_receipt(turn_item):
    from agent.live_decision.live_core.cultivation import sync_audition_rates

    b, request, action, fresh, _ = turn_item
    rules = b.native_session
    box = DecisionBox(rules, request, physical_drinks=True)
    b.multiplier_sources = ('checkpoint',) * 3
    original = rules.native.export_json()
    box.bind_host_action(request, action, rules.legal_actions(request, b.live_screen.observation))
    box.mark_dispatched(request, action, confirmed=False)
    assert not box.sync_audition_multipliers((12340, 4560, 7890))
    sync_audition_rates(b, _shown_multiplier(b, b.live_screen, 12340), box=box)
    assert box.pending_action == action and box.request is request
    assert rules.native.export_json() == original
    assert rules.late_turn_item(request, action, b.live_screen.observation, fresh) == '49'


@pytest.mark.parametrize('read_concentration', [True, False])
def test_item_between_deal_and_first_tap_rebinds_once_on_resume(turn_item, read_concentration):
    b, request, play, fresh, player = turn_item
    saved = json.loads(b.position_path.read_bytes())
    tap = dict(run='first', phase='card-open', job=1, frame='open', purpose='hiro-exam', point=[85, 1000])
    saved['pending'] = dict(action=asdict(play), job=1, confirmed=False, run='first', taps=[tap],
                            card_target=saved['boxes'][0])
    b._write_position(saved)
    resumed = player('next')
    if not read_concentration:
        fresh = replace(fresh, statuses=b.live_screen.observation.statuses)
    resumed.observe_live = Mock(return_value=replace(b.live_screen, observation=fresh))
    assert resumed.restore_committed_exam(b.label)
    box = resumed._restored_exam_box
    assert box.pending_action is None and box.request.card_slots == request.card_slots
    assert (box.request.state.genki, box.request.state.concentration) == (6, 9)
    rebound = json.loads(b.position_path.read_bytes())
    assert not rebound.get('pending')
    old, new = (json.loads(p['native']) for p in (saved, rebound))
    assert old['items'][0][1] == 1
    for field in ('zones', 'items', 'play_log', 'counters', 'turn_card_play_count'):
        assert old[field] == new[field]


def test_turn_item_never_explains_a_conflicting_observation_or_selection(turn_item):
    b, request, play, fresh, _ = turn_item
    rules, deal = b.native_session, b.live_screen.observation
    assert rules.late_turn_item(request, play, deal, fresh) == '49'
    for changed in (replace(fresh, genki=7), replace(fresh, score=1), replace(fresh, hand=fresh.hand[1:]),
                    replace(fresh, statuses=(('concentration', 11),)), replace(fresh, turns=5)):
        assert rules.late_turn_item(request, play, deal, changed) is None
    b.observe_live = lambda image: replace(b.live_screen, observation=fresh)
    for rows in ((), (NS(text='SELECT', box=(40, 1100, 90, 20)),)):
        b.read_hand_strip.return_value = NS(hit=True, filtered_results=rows)
        assert b.reobserve_pending(object(), request, play, first_tap=True) is None
    b.read_hand_strip.return_value = NS(hit=False)
    b.card_confirmation = object()
    assert b.reobserve_pending(object(), request, play, first_tap=True) is None
    assert b.live_screen.observation is deal and rules.native.block == 5


def test_past_activation_is_not_this_turn_and_a_real_play_still_wins(turn_item):
    b, request, play, fresh, _ = turn_item
    from gakumas_exam.native import master_path

    rules, deal = b.native_session, b.live_screen.observation
    original = rules.native
    earlier = json.loads(original.export_json())
    earlier['counters']['currentTurnTotalBlock'] = 0
    rules.native = type(original)(master_path(rules.rules.master), json.dumps(earlier))
    assert rules.late_turn_item(request, play, deal, fresh) is None
    rules.native = original

    played = replace(deal, frame_id='played', turns=5, hand=('1', '7', '17'), statuses=())
    trial = rules.trial(request, play, played, observed_draws=True)
    refs = rules._cards(trial, request.state)
    played = replace(played, score=trial.score, stamina=trial.stamina, genki=trial.block,
                     hand=tuple(refs[g].card_id for g in trial.zone('hand')))
    b.observe_live = lambda _: replace(b.live_screen, observation=played)
    step = b.reobserve_pending(object(), request, play, first_tap=True)
    rules.observe_transition(request.state, play, step)
    assert rules.native.exam_card_play_count == 1 and rules.native.remain_turn == 5
    assert not b.read_hand_strip.call_count


@pytest.mark.parametrize('produce,label', [('produce-007', 'qualify-1'), ('produce-008', 'r1')])
@pytest.mark.parametrize('case', ['live', 'committed', 'known', 'pending'])
def test_visible_deal_uses_one_native_hand_and_never_replays_the_previous_card(
        tmp_path, monkeypatch, produce, label, case):
    """Two survivors may be visible either before or after a position was saved."""
    from agent.route.hif_exam import HifMaaExam

    path = tmp_path / 'native-exam.json'
    monkeypatch.setattr(policy_factory, 'build_battle_policy', lambda *_a, **_kw: policy_factory.NativePolicy(None, 2))
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: None)
    monkeypatch.setattr('agent.live_decision.live_core.maa_exam._settled_exam_frame', lambda capture: capture())

    def player(owner):
        b = host(path, owner, battle_type=HifMaaExam)
        b.entry = CultivationEntry(produce, 'i_card-amao-3-000', 45, (311, 173, 207))
        b.label, b.live_screen = label, None
        b.capture = Mock(side_effect=object)
        return b

    first = player('first')
    first.configure_resources(None, PlanType.SENSE, 7, (5460, 9260, 7820), None)
    survivors = TowerFrame('survivors', 7, 'visual', 95, 41, 6, ('379', '645'), (), (0, 1))
    prior = (replace(survivors, frame_id='before', hand=('665', *survivors.hand), playable=(0, 1, 2))
             if case == 'pending' else survivors)
    first.live_screen = TowerScreen(prior, tuple((30 + i * 180, 900, 110, 200) for i in prior.playable), None, {})
    first.observed_types.append(3)
    first.deck_ids = (*prior.hand, '1', '3', '5', '7', '15', '17')
    before = tower_opening(first.kernel, first.loadout, prior, first.deck_ids, native=True, partial_deck=True)
    rules = first.native_session = first.native_rules.open(before, first.loadout, None, first.observed_types, item_uses={})
    rules.exam.update(produce=produce, step='AUDITION_MID1')
    first.save_committed_exam(before, prior)
    saved = json.loads(path.read_bytes())
    action = None
    if case == 'pending':
        action = next(a for a in rules.legal_actions(before, prior) if a.card_instance_id == 'formation:0')
        taps = [dict(run='first', phase=phase, job=i, frame=f'tap-{i}', purpose='hiro-exam', point=[85, 1000])
                for i, phase in enumerate(('card-open', 'card-confirm'), 1)]
        saved['pending'] = dict(action=asdict(action), job=1, confirmed=2, run='first', taps=taps,
                                card_target=saved['boxes'][0])
        first._write_position(saved)
    deal = replace(prior, frame_id='deal', turns=6, attribute='dance', hand=('666', '87', '705'), playable=(0, 1, 2))
    trial = rules.trial(before, action, deal, observed_draws=True)
    deal = replace(deal, score=trial.score, stamina=trial.stamina, genki=trial.block)
    if case == 'known':
        # Already bound draws must not even enter the registration fallback.
        refs = rules._cards(trial, before.state)
        deal = replace(deal, hand=tuple(refs[g].card_id for g in trial.zone('hand')))
        monkeypatch.setattr(type(rules), '_align_partial_formation', pytest.fail)
    if case == 'committed':
        # Observing the next turn is not evidence that a first tap missed.
        assert rules.observed_position(before, deal, allow_new_draw=False) is None
        assert rules.observed_position(before, replace(deal, turns=5)) is None
        assert rules.observed_position(before, replace(deal, turns=prior.turns)) is None
        assert rules.observed_position(before, replace(deal, drinks=((0, '12'),))) is None
        assert not rules.candidate
    screens = [TowerScreen(survivors, (), None, {})] if case == 'pending' else []
    screens.append(TowerScreen(deal, (), None, {}))
    if case == 'live':
        # The running loop has already read this frame. Give the policy
        # its actual available moves without a capture, title scan or retry.
        resumed = first
        first.read_overlapping_forms = first.capture = pytest.fail
        box = DecisionBox(rules, before, physical_drinks=True)
        bridge = MaaExam(None, first, box, lambda req: rules.legal_actions(req, first.live_screen.observation))
        state, source = bridge.read(bridge.recognized_frame(object(), screens[0]), NS(blocked=()))
        assert source == 'screen' and state.candidates and box.request.snapshot_id == 'deal'
    else:
        resumed = player('resumed')
        resumed.observe_live = Mock(side_effect=screens)
        resumed.read_overlapping_forms = lambda image, fresh, *a, **kw: fresh
        assert resumed.restore_committed_exam(label)
        assert resumed.observe_live.call_count == resumed.capture.call_count == len(screens)
        box = resumed._restored_exam_box
    assert box.pending_action is None
    current = json.loads(path.read_bytes())
    assert current['frame'][:6] == [6, 'dance', deal.score, deal.stamina, deal.genki, list(deal.hand)]
    assert current['observed_types'] == [3, 2] and not current.get('pending')
    native = json.loads(current['native'])
    assert len(native['play_log']) == int(case == 'pending')
    assert len(native['cards']) == len(first.deck_ids) + (0 if case == 'known' else 3)
    again = player('reloaded')
    again.observe_live = Mock(return_value=TowerScreen(replace(deal, frame_id='again'), (), None, {}))
    assert again.restore_committed_exam(label)
    assert again.capture.call_count == again.observe_live.call_count == 1
    assert again.native_session.native.zone('hand') == resumed.native_session.native.zone('hand')
    assert len(again.native_session.native.cards_info()) == len(native['cards'])


@pytest.fixture(scope='module')
def green_record(tmp_path_factory):
    path = tmp_path_factory.mktemp('green') / 'native-exam.json'
    battle = host(path, 'opening')
    battle.configure_resources(None, PlanType.ANOMALY, 12, (5460, 9260, 7820), None)
    frame = TowerFrame('opening', 12, 'visual', 0, 47, 0, ('421', '585', '774'),
                       ((0, '19'), (1, '17')), (0, 1, 2))
    battle.live_screen = TowerScreen(frame, ((30, 900, 110, 200), (210, 900, 110, 200), (390, 900, 110, 200)),
                                     None, {})
    before = tower_opening(battle.kernel, battle.loadout, frame, frame.hand, native=True, partial_deck=True)
    session = battle.native_session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses={})
    session.exam['produce'] = battle.entry.produce
    session.unread_formation_cards = None
    battle.save_committed_exam(before, frame)
    legal = session.legal_actions(before, frame)
    tea, = (a for a in legal if a.drink_id == '17')
    box = DecisionBox(session, before)
    box.bind_host_action(before, tea, legal)
    bridge = MaaExam(None, battle, box, lambda _: legal)
    del battle.click  # Use the real persistence path with a fake controller on this host only.
    battle.image = object()
    battle.current_drink_target = lambda image, action, _: (120, 601) if action == tea else None
    for number, phase in enumerate(('drink-open', 'drink-use'), 1):
        battle.sequence = number
        battle.context.tasker.controller = NS(post_click=lambda *_: NS(wait=lambda: NS(succeeded=True, job_id=number)))
        assert bridge.submit_tap((300, 600), phase) == ((120, 601) if number == 1 else (300, 600))
    # Simulate interruption between receiving the confirm job and recording the native answer.
    assert session.confirmed_drink == (before.snapshot_id, tea)
    assert [t['point'] for t in battle.pending_record['pending']['taps']] == [[120, 601], [300, 600]]
    slots = {str(key): cid for key, cid in VISIBLE.items()}
    menu = session.bind_observed_move_cards(before, tea, slots)
    target, = (card for card in menu.cards if card.card_id == VISIBLE[8])
    progress = dict(effect=menu.effect, targets=[[8, '99', target.instance_id]],
                    steps={'select-8': dict(job=201, frame='chosen', owner='move', point=[139, 863]),
                           'confirm': dict(job=202, frame='confirmed', owner='move', point=[360, 1158])})
    battle.pending_record['pending'].update(move_cards=slots, choice_progress=progress)
    battle.write_pending_record()
    after = replace(frame, frame_id='observed', drinks=((0, '19'),))
    return path.read_bytes(), battle.live_screen, replace(battle.live_screen, observation=after), target


@pytest.fixture
def green(green_record, tmp_path, monkeypatch):
    # Use the production box and rule engine. No inference is required to restore a pending action.
    monkeypatch.setattr(policy_factory, 'build_battle_policy', lambda *_a, **_kw: policy_factory.NativePolicy(None, 2))
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: None)
    monkeypatch.setattr(cultivation_maa_exam, 'pending_exam_panel', lambda *_: None)
    data, before, after, target = green_record
    path = tmp_path / 'native-exam.json'
    path.write_bytes(data)
    return path, before, after, target


@pytest.mark.parametrize('change', ['master', 'unmarked', 'older', 'non_int'])
def test_same_hiro_cannot_replay_unfinished_input_under_different_local_rules(green, change):
    path, *_ = green
    record = json.loads(path.read_bytes())
    assert record['pending'] and record['native_revision'] == 1
    if change == 'master':
        record['master'] = 'other-master'
    elif change == 'unmarked':
        del record['native_revision']
    else:
        record['native_revision'] = 0 if change == 'older' else True
    path.write_text(json.dumps(record), encoding='utf-8')
    original = path.read_bytes()
    resumed = host(path, 'resume')
    resumed.capture = pytest.fail
    with pytest.raises(ValueError, match='saved_rules_changed'):
        resumed.restore_committed_exam('r2')
    assert path.read_bytes() == original


def test_confirmed_tea_reconstructs_hold_once_after_the_button_disappears(green):
    path, before, after, target = green
    resumed = host(path, 'resume')
    resumed.observe_live = lambda _: after
    assert resumed.restore_committed_exam('r2')
    request = resumed._restored_exam_box.request
    assert resumed._restored_exam_box.pending_action is None
    assert request.drink_slots == ((0, '19'),) and request.state.deck.held == (target,)
    assert tuple(card.card_id for card in request.state.deck.hand) == before.observation.hand
    assert request.state.deck.knowledge is DeckKnowledge.UNKNOWN and request.state.deck.conservation_valid
    assert 'pending' not in json.loads(path.read_bytes())
    again = host(path, 'next-owner')
    again.observe_live = lambda _: replace(after, observation=replace(after.observation, frame_id='later'))
    assert again.restore_committed_exam('r2')
    assert again._restored_exam_box.request.state.deck.held == (target,)
    assert again._restored_exam_box.request.drink_slots == ((0, '19'),)
    assert again.native_session.choice_receipts == []


def test_tea_overlay_outranks_the_consumed_bottle_behind_it(green, monkeypatch):
    path, _, after, target = green
    resumed = host(path, 'resume')
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: (None, (285, 1130, 150, 56)))
    monkeypatch.setattr(cultivation_maa_exam, 'pending_exam_panel', lambda *_: 'choice')
    resumed.observe_live = lambda _: after
    assert resumed.restore_committed_exam('r2')
    pending = json.loads(path.read_bytes())['pending']
    assert pending['awaiting_choice_close'] and 'choice_progress' not in pending
    assert [step['job'] for step in pending['choice_steps'][0].values()] == [201, 202]
    assert pending['choices'][0]['slots'] == [[8, target.instance_id]]
    assert resumed._restored_exam_box.pending_action.drink_id == '17'
    assert resumed._restored_exam_box.request.state.deck.held == ()
    assert resumed.native_session.choice_receipts[0].job_id == 202
    still_open = host(path, 'repeat')
    still_open.observe_live = lambda _: after
    assert still_open.restore_committed_exam('r2')
    assert len(still_open.native_session.choice_receipts) == 1
    assert json.loads(path.read_bytes())['pending'] == pending


@pytest.mark.parametrize('broken', ['slot', 'face', 'owner', 'job'])
def test_invalid_tea_receipt_preserves_original_position(green, broken):
    path, _, after, _ = green
    resumed = host(path, 'recovery')
    saved = json.loads(path.read_bytes())
    progress = saved['pending']['choice_progress']
    if broken == 'slot':
        progress['targets'][0][0] = 9
    elif broken == 'face':
        progress['targets'][0][1] = '591'
    elif broken == 'owner':
        progress['steps']['confirm']['owner'] = ''
    else:
        progress['steps']['confirm']['job'] = None
    resumed._write_position(saved)
    original = path.read_bytes()
    resumed.observe_live = lambda _: after
    with pytest.raises(ValueError):
        resumed.restore_committed_exam('r2')
    assert path.read_bytes() == original


def test_confirmed_tea_accepts_a_late_hud_without_replaying(green, monkeypatch):
    path, before, after, target = green
    resumed = host(path, 'resume')
    views = iter((before, after))
    resumed.observe_live = lambda _: next(views)
    monkeypatch.setattr('agent.live_decision.live_core.maa_exam._settled_exam_frame', lambda capture: capture())
    assert resumed.restore_committed_exam('r2')
    assert resumed._restored_exam_box.request.state.deck.held == (target,)
    assert 'pending' not in json.loads(path.read_bytes())


def test_restored_deselection_on_an_unchanged_hand_is_an_observed_miss_not_a_play(green, monkeypatch):
    path, before, _, _ = green
    saved = json.loads(path.read_bytes())
    played, slot = saved['card_slots'][0]
    action = GameAction(ActionKind.PLAY_CARD, card_instance_id=played, source_slot=slot)
    phases = ('card-open', 'card-confirm', 'card-retap-1', 'card-retap-2', 'card-deselect')
    taps = [dict(run=saved['run'], phase=phase, job=n, frame=f'tap-{n}', purpose='hiro-exam',
                 point=[85, 1000] if phase != 'card-deselect' else [360, 330])
            for n, phase in enumerate(phases, 1)]
    saved['pending'] = dict(action=asdict(action), job=1, confirmed=2, run=saved['run'], taps=taps,
                            card_target=saved['boxes'][slot])
    resumed = host(path, 'resume')
    resumed._write_position(saved)
    resumed.observe_live = lambda _: replace(before, observation=replace(before.observation, frame_id='after'))
    resumed.current_skip = lambda *_: (600, 750, 80, 80)
    monkeypatch.setattr('agent.live_decision.live_core.maa_exam._settled_exam_frame', lambda capture: capture())
    assert resumed.restore_committed_exam('r2')
    assert resumed.resume_panel['pending']['confirmed'] == 2
    bridge = MaaExam(None, resumed, resumed._restored_exam_box, None)
    bridge.restore_panel(resumed.resume_panel)
    port = NativePort(bridge, 'r2', None, None)
    port.selects = lambda _: ()
    bridge.feedback = NS(read=lambda _: None)
    assert port.reconcile(bridge.recognize(object())) is Effect.MISSED
    assert port.memory.blocked == [f'play:{slot}']
    assert bridge.box.pending_action is None and bridge.box.request.state.score == before.observation.score
    assert 'pending' not in json.loads(path.read_bytes())


def test_opening_a_bottle_never_confirms_a_use(green, monkeypatch):
    path, before, _, _ = green
    resumed = host(path, 'resume')
    saved = json.loads(path.read_bytes())
    pending = saved['pending']
    del pending['move_cards'], pending['choice_progress']
    pending['taps'].pop()
    resumed._write_position(saved)
    resumed.observe_live = lambda _: before
    monkeypatch.setattr('agent.live_decision.live_core.maa_exam._settled_exam_frame', lambda capture: capture())
    assert resumed.restore_committed_exam('r2')
    assert resumed.resume_panel['pending'] == pending
    assert resumed._restored_exam_box.pending_action.drink_id == '17'
    assert getattr(resumed.native_session, 'confirmed_drink', None) is None
    assert resumed._restored_exam_box.request.drink_slots == before.observation.drinks
    assert json.loads(path.read_bytes()) == saved
    bridge = MaaExam(None, resumed, resumed._restored_exam_box, None)
    bridge.restore_panel(resumed.resume_panel)
    now = 0.
    port = NativePort(bridge, 'r2', None, None, clock=lambda: now)
    bridge.feedback = NS(read=lambda _: None)
    assert port.reconcile(bridge.recognize(object())) is Effect.WAIT
    now += timing.EFFECT_WAIT + 1.
    assert port.reconcile(bridge.recognize(object())) is Effect.MISSED
    assert bridge.box.pending_action is None and bridge.box.request.drink_slots == before.observation.drinks
    assert 'pending' not in json.loads(path.read_bytes())


def test_no_effect_evidence_preserves_a_confirmed_choice_as_pending(green, monkeypatch):
    path, before, _, _ = green
    resumed = host(path, 'resume')
    resumed.observe_live = lambda _: before
    monkeypatch.setattr('agent.live_decision.live_core.maa_exam._settled_exam_frame', lambda capture: capture())
    with pytest.raises(ValueError, match='尚不能核销'):
        resumed.restore_committed_exam('r2')
    persisted = json.loads(path.read_bytes())['pending']
    assert persisted['choices'][0]['job_id'] == 202
    assert resumed._restored_exam_box.request.state.deck.held == ()
    assert resumed._restored_exam_box.pending_action.drink_id == '17'


def test_cancel_during_tea_reentry_keeps_the_receipt_and_performs_no_input(green, monkeypatch):
    path, _, after, _ = green
    resumed = host(path, 'resume')
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: (None, (285, 1130, 150, 56)))
    monkeypatch.setattr(cultivation_maa_exam, 'pending_exam_panel', lambda *_: 'choice')
    resumed.observe_live = lambda _: after
    assert resumed.restore_committed_exam('r2')
    before = path.read_bytes()
    bridge = MaaExam(None, resumed, resumed._restored_exam_box, None)
    bridge.restore_panel(resumed.resume_panel)
    port = NativePort(bridge, 'r2', None, None)
    closed = []
    resumed.native_session.close = lambda: closed.append(True)
    resumed.capture = lambda: pytest.fail('a stopped task must not capture a new frame')
    resumed.context.tasker.stopping = True
    with pytest.raises(ExamNoProgress, match='maa_exam_stopped'):
        _drive_exam(port)
    assert path.read_bytes() == before and bridge.box.pending_action.drink_id == '17'
    assert port.result is None and bridge.box.final_score is None
    assert closed == [True]


def test_result_handover_never_credits_a_model_projection_or_restarts_play(green):
    path, _, _, _ = green
    resumed = host(path, 'resume')
    resumed.observe_live = lambda _: None
    resumed.result_page_ready = lambda _: True
    resumed.read_result_page = lambda _: dict(rank=2, score=117)
    assert resumed.restore_committed_exam('r2')
    for _ in range(2):
        result = resumed.run_cultivation()
        assert (result.rank, result.score) == (2, 117)
    assert not hasattr(resumed, '_restored_exam_box')


@pytest.mark.parametrize('route', ['produce-007', 'produce-008'])
def test_late_extended_turn_deal_does_not_spend_a_skip(tmp_path, route):
    """The last play leaves two 眠気 visible while 頂点の輝き adds a turn."""
    battle = host(tmp_path / 'native-exam.json', 'extra')
    battle.entry = CultivationEntry(route, 'i_card-jsna-3-017', 47)
    battle.item_uses = {'pitem_02-3-321-0': 2}
    battle.configure_resources(None, PlanType.LOGIC, 2, (5460, 9260, 7820), None)
    frame = TowerFrame('old', 2, 'visual', 0, 32, 9, ('23', '23', '650'), (), (0, 1, 2))
    deck = (*frame.hand, '672', '715', '11', '650', '11', '672')
    before = tower_opening(battle.kernel, battle.loadout, frame, deck, native=True, item_uses=battle.item_uses)
    session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses=battle.item_uses)
    session.exam['produce'] = route
    session.unread_formation_cards = None
    legal = session.legal_actions(before, frame)
    action, = (a for a in legal if a.source_slot == 2)
    trial = session._fork(before, action)
    assert trial.current_turn == 2 and trial.remain_turn == 2
    interim = replace(frame, frame_id='out', hand=('23', '23'), playable=(0, 1),
                      stamina=trial.stamina, genki=trial.block, score=trial.score)
    fresh = replace(interim, frame_id='new', hand=('672', '715', '650'), score=trial.score + 500, playable=(0, 1, 2))
    assert session.exchange_in_flight(before, action, interim)
    assert not session.exchange_in_flight(before, action, fresh)
    assert not session.exchange_in_flight(before, action, replace(interim, turns=1))
    # Reproduce a saved partial observation if the full deal arrived after polling ended.
    box = DecisionBox(session, before, physical_drinks=True)
    box.bind_host_action(before, action, legal)
    step = session.observe_frame(before, action, interim, previous_frame=frame, confirmed_card=True)
    assert step is not None
    box.observe_transition(before.state, action, step)
    prior = box.request
    assert prior.state.turn == before.state.turn
    assert prior.state.deck.hand == before.state.deck.hand[:2]
    history = json.loads(session.native.export_json())['play_log']
    assert len(history) == 1
    assert session.observed_exchange(prior, fresh) is None
    for mismatch in (replace(fresh, turns=1), replace(fresh, frame_id=prior.snapshot_id),
                     replace(fresh, hand=('672', '715', '427')), replace(fresh, score=trial.score - 1)):
        assert session.observed_exchange(prior, mismatch, late_turn=True) is None
    session.observed_types.append(3)
    if route == 'produce-007':
        # The old vocal/visual dial and the actual 1+1 deal can disagree.
        # An explicitly upgraded card must keep its original physical copy.
        fresh = replace(fresh, attribute='vocal', hand=('672', '715', '651'), explicit_upgrade_slots=frozenset({2}))
    battle.native_session = session
    battle.live_screen = TowerScreen(interim, (), None, {})
    current, _ = battle.reobserve_visible(None, prior, TowerScreen(fresh, (), None, {}))
    assert current is not None
    assert session.observed_types == [3, 3]
    box.reobserve_idle(current)
    assert tuple(c.card_id for c in current.state.deck.hand) == fresh.hand
    assert current.state.deck.hand[2].instance_id == 'formation:6'
    assert current.state.turn_attributes[0] == fresh.attribute
    assert session.observed_types == [3, ATTRIBUTES.index(fresh.attribute) + 1]
    assert session.native.turn_types[1] == session.observed_types[1]
    assert current.state.score == fresh.score
    assert session.native.current_turn == 2 and session.native.remain_turn == 2
    assert json.loads(session.native.export_json())['play_log'] == history
    assert session.observed_exchange(current, replace(fresh, frame_id='again'), late_turn=True) is None


@pytest.mark.parametrize('route', ['idle', 'skip', 'first'])
@pytest.mark.parametrize('shorter', [False, True])
def test_late_skip_can_replace_three_stale_cards_with_three_real_cards(tmp_path, monkeypatch, route, shorter):
    battle = host(tmp_path / 'native-exam.json', 'extra')
    battle.label = 'qualify-2'
    battle.entry = CultivationEntry('produce-007', 'i_card-jsna-3-017', 43)
    battle.item_uses = {'pitem_02-3-321-0': 1}
    battle.configure_resources(None, PlanType.LOGIC, 2, (15710, 10080, 23540), None)
    old = TowerFrame('old', 2, 'vocal', 8710, 36, 109, ('23', '824', '427'), (), (0, 2))
    if shorter:
        old = replace(old, hand=(*old.hand, '11'))
    deck = (*old.hand, '95', '651', '99', '715', '672') + (() if shorter else ('11',))
    before = tower_opening(battle.kernel, battle.loadout, old, deck, native=True, item_uses=battle.item_uses)
    session = battle.native_session = battle.native_rules.open(before, battle.loadout, None, [1],
                                                               item_uses=battle.item_uses)
    session.exam['produce'] = 'produce-007'
    session.unread_formation_cards = None
    box = DecisionBox(session, before, physical_drinks=True)
    legal = session.legal_actions(before, old)
    skip, = (a for a in legal if a.kind is ActionKind.END_TURN)
    interim = replace(old, frame_id='same')
    fresh = replace(old, frame_id='deal', hand=('95', '651', '99'), score=15456, stamina=37, attribute='visual')
    assert session.exchange_in_flight(before, skip, interim)
    assert not session.exchange_in_flight(before, skip, fresh)
    box.bind_host_action(before, skip, legal)
    trial = session._fork(before, skip, old)
    assert trial.remain_turn == 2
    step = session._match_visible_draw(before, skip, interim, trial, confirmed_draw=True)
    assert step is not None
    box.observe_transition(before.state, skip, step)
    prior = box.request
    for wrong in (replace(fresh, hand=old.hand), replace(fresh, score=old.score)):
        assert session.observed_exchange(prior, wrong, late_turn=True) is None
    battle.live_screen = TowerScreen(interim, (), None, {})
    screen = TowerScreen(fresh, (), None, {})
    if route == 'idle':
        result, _ = battle.reobserve_visible(None, prior, screen)
        box.reobserve_idle(result)
    else:
        # An input arrived during the old animation. Re-read the real deal
        # without logging a second SKIP, playing a survivor or spending HP.
        battle.observe_live = lambda _: screen
        battle.read_hand_strip = pytest.fail
        battle.recognition = lambda *_: False
        battle.result_page_ready = lambda _: False
        battle.save_committed_exam = Mock()
        monkeypatch.setattr('agent.live_decision.live_core.maa_host.read_exam_select_markers', lambda *a, **kw: (None, []))
        monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
        bridge = MaaExam(None, battle, box, None)
        port = NativePort(bridge, battle.label, pytest.fail, None)
        legal = session.legal_actions(prior, interim)
        action = next(a for a in legal if a.kind is ActionKind.END_TURN) if route == 'skip' else next(
            a for a in legal if a.kind is ActionKind.PLAY_CARD)
        box.bind_host_action(prior, action, legal)
        box.mark_dispatched(prior, action, confirmed=False)
        bridge.action_taps, bridge.last_job = 1, 12
        bridge.feedback = battle.action_feedback(prior, action, shared_ui=True)
        port.attempt = (Attempt('skip', port.clock(), phases={'primary'}) if route == 'skip' else
                        Attempt(f'play:{action.source_slot}', port.clock(), phases={'card-open'}))
        assert port.reconcile(bridge.recognize(object())) is Effect.REREAD
        assert not box.pending_action and not port.pending and not bridge.action_applied
        result = box.request
        battle.save_committed_exam.assert_called_once()
    assert session.native.current_turn == 2 and session.native.exam_card_play_count == 0
    assert tuple(c.card_id for c in result.state.deck.hand) == fresh.hand
    assert (result.state.stamina, result.state.score) == (37, 15456)
    assert not {c.instance_id for c in prior.state.deck.hand} & set(session.native.zone('deck'))


def test_rebound_hand_breaks_the_miss_streak_without_counting_a_play():
    port = NS(classify=pytest.fail, pending=True, progress=pytest.fail)
    loop = ExamLoop(port, clock=lambda: 0.)

    def feedback(outcome):
        port.reconcile = lambda _: outcome
        loop._live(NS(remaining=2))

    feedback(Effect.MISSED)
    feedback(Effect.MISSED)
    feedback(Effect.REREAD)
    feedback(Effect.MISSED)
    assert (loop.misses, loop.force_skip) == (1, False)
    feedback(Effect.MISSED)
    feedback(Effect.MISSED)
    assert loop.force_skip


@pytest.mark.parametrize('second', ['874', 'p_card-02-men-2_111++'])
def test_bonus_turn_finishes_dealing_and_healing_during_first_tap(tmp_path, monkeypatch, second):

    battle = host(tmp_path / 'native-exam.json', 'extra')
    battle.entry = CultivationEntry('produce-007', 'i_card-jsna-3-017', 43)
    battle.item_uses = {'pitem_02-3-321-0': 1}
    battle.configure_resources(None, PlanType.LOGIC, 2, (12960, 10080, 22910), None)
    frame = TowerFrame('old', 2, 'visual', 0, 18, 98, ('672', '715', '650'), (), (0, 1, 2))
    deck = (*frame.hand, '23', second, '95', '23', '23', '650', '11')
    before = tower_opening(battle.kernel, battle.loadout, frame, deck, native=True, item_uses=battle.item_uses)
    session = battle.native_session = battle.native_rules.open(before, battle.loadout, None, [3],
                                                               item_uses=battle.item_uses)
    session.exam['produce'] = 'produce-007'
    session.unread_formation_cards = None
    box = DecisionBox(session, before, physical_drinks=True)
    legal = session.legal_actions(before, frame)
    card, = (a for a in legal if a.source_slot == 2)
    box.bind_host_action(before, card, legal)
    first = replace(frame, frame_id='first', hand=('23', second, '95'), score=91016,
                    statuses=(('motivation', 35), ('good_impression_turns', 122)))
    step = session.observe_frame(before, card, first, previous_frame=frame, confirmed_card=True)
    assert step is not None
    box.observe_transition(before.state, card, step)
    assert session.native.extra_turn == 1
    request = box.request
    battle.live_screen = TowerScreen(first, (), None, {})
    now = 0.
    bridge = MaaExam(None, battle, box, None)
    port = NativePort(bridge, 'qualify-1', pytest.fail, None, clock=lambda: now)

    def arriving(n):
        expanded = replace(first, hand=first.hand + ('23',) * (n - 3), score=95392, stamina=19)
        boxes = tuple((i * (630 // n), 884, 190, 249) for i in range(n))
        return port.settling_turn(bridge.recognized_frame(object(), TowerScreen(expanded, boxes, None, {})), 2)

    assert not arriving(3)
    assert arriving(4)
    now += timing.STABLE_GAP
    assert arriving(5)
    now += timing.STABLE_GAP
    assert not arriving(5)
    legal = session.legal_actions(request, first)
    assert any(a.source_slot == 1 for a in legal), (legal, session.native.zone('hand'))
    play, = (a for a in legal if a.source_slot == 1)
    box.bind_host_action(request, play, legal)
    box.mark_dispatched(request, play, confirmed=False)
    battle.live_screen = screen = TowerScreen(first, (), None, {})
    battle.read_hand_strip = pytest.fail
    battle._recovered_hand = None
    fresh = replace(first, frame_id='full', score=95392, stamina=19, hand=(*first.hand, '23', '23'), playable=(1, 2))
    if second != '874':
        screen = replace(screen, boxes=tuple((i * 124, 884, 190, 249) for i in range(5)))
        clipped = replace(fresh, hand=('23', '715', '95', '23', '23'), explicit_upgrade_slots=frozenset({1}))
        battle.hiro_visible_grade = lambda *args: None
        assert battle._late_hif_deal(first, replace(screen, observation=clipped), image=object()) is None
        battle.hiro_visible_grade = lambda image, box, slot, cid: 2 if cid == second else None
        assert battle._late_hif_deal(first, replace(screen, observation=clipped), image=object()).observation.hand == fresh.hand
        fresh = clipped
    battle.observe_live = lambda _: replace(screen, observation=fresh)
    monkeypatch.setattr(maa_host, 'read_exam_select_markers', lambda *a, **kw: (None, ['SELECT']))
    assert battle.reobserve_pending(object(), request, play, first_tap=True) is None
    monkeypatch.setattr(maa_host, 'read_exam_select_markers', lambda *a, **kw: (None, []))
    for wrong in (replace(fresh, stamina=17), replace(fresh, attribute='dance'), replace(fresh, score=200)):
        battle.observe_live = lambda _, obs=wrong: replace(screen, observation=obs)
        assert battle.reobserve_pending(object(), request, play, first_tap=True) is None
    battle.observe_live = lambda _: replace(screen, observation=fresh)
    answer = battle.reobserve_pending(object(), request, play, first_tap=True)
    assert answer is not None and answer.dispatch_no_effect
    box.reobserve_unsubmitted(request, play, answer.request)
    assert session.native.exam_card_play_count == 1 and box.pending_action is None
    assert tuple(c.card_id for c in box.request.state.deck.hand) == (*first.hand, '23', '23')
    assert box.request.state.deck.hand[:3] == request.state.deck.hand
    assert (box.request.state.stamina, box.request.state.score) == (19, 95392)
    assert box.request.state.deck.conservation_valid


def test_guaranteed_draw_waits_past_survivors_and_recovers_the_current_score(tmp_path):
    battle = host(tmp_path / 'native-exam.json', 'qualify-2')
    battle.entry = CultivationEntry('produce-007', 'i_card-jsna-3-017', 43)
    battle.configure_resources(None, PlanType.LOGIC, 6, (15710, 10080, 22910), None)
    frame = TowerFrame('old', 6, 'vocal', 2414, 36, 68, ('23', '710', '824'), (), (0, 1, 2))
    before = tower_opening(battle.kernel, battle.loadout, frame, (*frame.hand, '715', '651'), native=True)
    session = battle.native_session = battle.native_rules.open(before, battle.loadout, None, [1], item_uses={})
    session.exam['produce'] = 'produce-007'
    session.unread_formation_cards = None
    box = DecisionBox(session, before, physical_drinks=True)
    legal = session.legal_actions(before, frame)
    play, = (a for a in legal if a.source_slot == 1)
    box.bind_host_action(before, play, legal)
    interim = replace(frame, frame_id='mid', hand=('23', '824'), genki=65, score=6924, playable=(0, 1))
    fresh = replace(frame, frame_id='full', hand=(*interim.hand, '715'), genki=65)
    assert session.exchange_in_flight(before, play, interim)
    assert not session.exchange_in_flight(before, play, fresh)
    assert not session.late_card_draw(interim, fresh)
    # Reproduce a previously committed survivor frame with the adjacent rival score.
    step = session.observe_frame(before, play, interim, previous_frame=frame, confirmed_card=True)
    assert step is not None
    box.observe_transition(before.state, play, step)
    prior = box.request
    assert prior.state.score == 6924
    assert session.late_card_draw(interim, fresh)
    assert not session.late_card_draw(interim, replace(fresh, genki=63))
    assert not session.late_card_draw(interim, replace(fresh, stamina=30))
    current = session.observed_position(prior, fresh)
    assert current is not None and current.state.score == 2414
    box.reobserve_idle(current)
    assert session.native.exam_card_play_count == 1
    assert current.state.deck.hand[:2] == prior.state.deck.hand
    assert tuple(c.card_id for c in current.state.deck.hand) == fresh.hand
    assert current.state.deck.conservation_valid


@pytest.mark.parametrize('produce', ['produce-007', 'produce-008'])
@pytest.mark.parametrize('kind', ['card', 'drink'])
@pytest.mark.parametrize('resumed', [False, True])
@pytest.mark.parametrize('arrived', [0, 1])
def test_same_turn_draw_of_two_does_not_commit_the_first_append(tmp_path, monkeypatch, produce, kind, resumed, arrived):
    from agent.route.hif_exam import HifMaaExam

    battle = host(tmp_path / 'draw.json', 'draw', battle_type=HifMaaExam)
    battle.entry = CultivationEntry(produce, 'i_card-jsna-3-017', 43)
    battle.label = 'qualify-2' if produce == 'produce-007' else 'r1'
    battle.configure_resources(None, PlanType.LOGIC, 6, (15710, 10080, 22910), None)
    old = TowerFrame('old', 6, 'vocal', 2414, 36, 10, ('23', '98', '824'), ((0, '14'),), (1, 2))
    battle.deck_ids = (*old.hand, '715', '651', '672')
    before = tower_opening(battle.kernel, battle.loadout, old, battle.deck_ids, native=True)
    session = battle.native_session = battle.native_rules.open(before, battle.loadout, None, [1], item_uses={})
    session.exam.update(produce=produce, step='AUDITION_MID1')
    battle.observed_types.append(1)
    battle.live_screen = TowerScreen(old, tuple((30 + i * 210, 900, 185, 240) for i in range(3)), None, {})
    battle.save_committed_exam(before, old)
    box = DecisionBox(session, before, physical_drinks=True)
    bridge = MaaExam(None, battle, box, None)
    now = 0.
    port = NativePort(bridge, battle.label, pytest.fail, None, clock=lambda: now)
    legal = session.legal_actions(before, old)
    if kind == 'card':
        action = next(a for a in legal if a.source_slot == 1)
        port.attempt = Attempt('play:1', now, phases={'card-open', 'card-confirm'})
    else:
        action = next(a for a in legal if a.drink_id == '14')
        port.attempt = Attempt('drink:0', now, phases={'drink-open', 'drink-use'})
        session.confirmed_drink = before.snapshot_id, action
    box.bind_host_action(before, action, legal)
    box.mark_dispatched(before, action, confirmed=True)
    retained = tuple(c for c in before.state.deck.hand if c.instance_id != action.card_instance_id)
    trial = session._fork(before, action)
    assert trial.current_turn == 1 and len(trial.zone('hand')) == len(retained) + 2
    ids = tuple(c.card_id for c in retained)
    complete = replace(old, frame_id='full', hand=(*ids, '715', '651'), stamina=trial.stamina, genki=trial.block,
                       drinks=() if kind == 'drink' else old.drinks, playable=(1, 2, 3))
    n = len(ids) + arrived
    partial = replace(complete, frame_id='partial', hand=complete.hand[:n], playable=tuple(range(1, n)))

    if resumed:
        monkeypatch.setattr(policy_factory, 'build_battle_policy', lambda *_a, **_kw: policy_factory.NativePolicy(None, 2))
        monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: None)
        monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
        saved = json.loads(battle.position_path.read_bytes())
        phases = ('card-open', 'card-confirm') if kind == 'card' else ('drink-open', 'drink-use')
        taps = [dict(run='draw', phase=phase, job=i, frame=f'tap-{i}', purpose='hiro-exam', point=[310, 1000])
                for i, phase in enumerate(phases, 1)]
        saved['pending'] = dict(action=asdict(action), job=1, confirmed=2 if kind == 'card' else False,
                                run='draw', taps=taps, card_target=saved['boxes'][1] if kind == 'card' else None)
        battle._write_position(saved)
        b = host(battle.position_path, 'next', battle_type=HifMaaExam)
        b.entry, b.label, b.live_screen = battle.entry, battle.label, None
        b.capture = lambda: np.zeros((1280, 720, 3), dtype=np.uint8)
        b.recognition, b.result_page_ready = lambda *_: False, lambda _: False
        b.observe_live = lambda _: TowerScreen(partial, (), (623, 742, 69, 72), {})
        assert b.restore_committed_exam(b.label)
        box, session = b._restored_exam_box, b.native_session
        assert box.pending_action == action and json.loads(b.position_path.read_bytes()) == saved
        before = box.request
        bridge = MaaExam(None, b, box, None)
        bridge.restore_panel(b.resume_panel)
        port = NativePort(bridge, b.label, pytest.fail, None, clock=lambda: now)

    def observed(frame):
        boxes = tuple((i * (630 // len(frame.hand)), 884, 190, 249) for i in range(len(frame.hand)))
        new = bridge.recognized_frame(object(), TowerScreen(frame, boxes, (623, 742, 69, 72), {}))
        return port.settling_turn(new, old.turns) or port.settling_play(new)

    assert observed(partial)
    assert box.request is before and session.native.exam_card_play_count == 0
    if not arrived and resumed:
        # A confirmed payment can precede the entire draw, even after the old animation budget.
        now = timing.SETTLE_FAST_MAX + .3
        b.observe_live = Mock(return_value=TowerScreen(replace(partial, frame_id='still'), (),
                                                      (623, 742, 69, 72), {}))
        assert port.reconcile(bridge.recognize(object())) is Effect.WAIT
        assert port.pending and box.request is before
        assert json.loads(b.position_path.read_bytes()) == saved
    now += timing.STABLE_GAP
    assert not observed(complete)
    if resumed:
        b.observe_live = Mock(return_value=TowerScreen(complete, (), (623, 742, 69, 72), {}))
        assert port.reconcile(bridge.recognize(object())) is Effect.APPLIED
        if kind == 'drink':
            assert b.observe_live.call_args.kwargs['blocked_drink_slot'] == action.source_slot
        assert not json.loads(b.position_path.read_bytes()).get('pending')
    else:
        step = session.observe_frame(before, action, complete, previous_frame=old, confirmed_card=kind == 'card')
        assert step is not None
        box.observe_transition(before.state, action, step)
    assert box.request.state.deck.hand[:len(retained)] == retained
    assert tuple(c.card_id for c in box.request.state.deck.hand) == complete.hand
    assert session.native.current_turn == 1 and session.native.exam_card_play_count == (kind == 'card')
    assert len(session.native.cards_info()) == 6
    assert box.request.state.stamina == complete.stamina and box.request.state.deck.conservation_valid


def test_confirmed_play_on_a_provisional_deal_is_counted_once(tmp_path):
    battle = host(tmp_path / 'native-exam.json', 'extra')
    battle.item_uses = {'pitem_02-3-321-0': 1}
    battle.configure_resources(None, PlanType.LOGIC, 2, (5460, 9260, 7820), None)
    frame = TowerFrame('old', 2, 'visual', 0, 32, 25, ('23', '45', '650'), (), (0, 1, 2))
    deck = (*frame.hand, '672', '715', '11', '650', '11', '96')
    before = tower_opening(battle.kernel, battle.loadout, frame, deck, native=True, item_uses=battle.item_uses)
    session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses=battle.item_uses)
    session.exam['produce'] = 'produce-007'
    session.unread_formation_cards = None
    box = DecisionBox(session, before, physical_drinks=True)
    legal = session.legal_actions(before, frame)
    play, = (a for a in legal if a.source_slot == 2)
    box.bind_host_action(before, play, legal)
    trial = session._fork(before, play, frame)
    interim = replace(frame, frame_id='observed', hand=('23', '45'), playable=(0, 1),
                      stamina=trial.stamina, genki=trial.block, score=trial.score)
    # Reproduce the persisted position from the partial-deck observer,
    # before the decision to prefer the original two survivors.
    step = session._match_visible_draw(before, play, interim, trial, confirmed_draw=True)
    assert step is not None
    box.observe_transition(before.state, play, step)
    prior = box.request
    assert prior.state.turn == 2
    legal = session.legal_actions(prior, interim)
    card, = (a for a in legal if a.source_slot == 1)
    box.bind_host_action(prior, card, legal)
    predicted = session._fork(prior, card)
    assert predicted.remain_turn == 1
    actual = replace(interim, frame_id='deal', hand=('672', '715', '650'), score=prior.state.score + 100,
                     stamina=predicted.stamina, genki=predicted.block, playable=(0, 1, 2))
    assert session.observe_frame(prior, card, actual, previous_frame=interim) is None
    step = session.observe_frame(prior, card, actual, previous_frame=interim, confirmed_card=True)
    assert step is not None
    box.observe_transition(prior.state, card, step)
    assert box.request.state.turn == 2 and box.request.state.turns_remaining == 2
    assert tuple(c.card_id for c in box.request.state.deck.hand) == actual.hand
    assert session.native.exam_card_play_count == 2
    assert 'formation:1' not in session.native.zone('grave')
    assert card.card_instance_id in session.native.zone('lost')


@pytest.mark.parametrize('route', ['rules', 'running', 'resumed'])
@pytest.mark.parametrize('produce', ['produce-007', 'produce-008'])
@pytest.mark.parametrize('bonus', [False, True])
def test_extra_draw_reuses_qualified_survivors_before_learning_new_copies(tmp_path, monkeypatch, produce, route, bonus):
    # Sena qualifier 3, steps 1312-13. The fourth card is real; the
    # simulator dealt three and already discarded the old 715 and 23.
    battle = host(tmp_path / 'native-exam.json', 'extended')
    # Repeat the same draw with the real turn-extension item: the dial
    # still totals two, but the native turn and physical hand both changed.
    turns = 2 if bonus else 3
    battle.item_uses = {'pitem_02-3-321-0': 1} if bonus else {}
    battle.configure_resources(None, PlanType.LOGIC, turns, (5460, 9260, 7820), None)
    frame = TowerFrame('old', turns, 'visual', 8854, 44, 66, ('778', '824', '715', '23'), (), (0, 1, 2),
                       statuses=(('good_impression_turns', 18), ('motivation', 15)))
    deck = (*frame.hand, '427', '651', '95', '650', '874')
    before = tower_opening(battle.kernel, battle.loadout, frame, deck, native=True, item_uses=battle.item_uses)
    session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses=battle.item_uses, statuses=frame.statuses)
    session.exam['produce'] = produce
    session.unread_formation_cards = None
    box = DecisionBox(session, before, physical_drinks=True)
    battle.native_session = session
    battle.entry = replace(battle.entry, produce=produce)
    battle.label = 'r1' if produce == 'produce-008' else 'qualify-3'
    bridge = MaaExam(None, battle, box, None)
    if route == 'running':
        port = NativePort(bridge, battle.label, pytest.fail, None)
    legal = session.legal_actions(before, frame)
    action, = (a for a in legal if a.source_slot == 0)
    box.bind_host_action(before, action, legal)
    predicted = session._fork(before, action)
    assert len(predicted.zone('hand')) == 3 and predicted.remain_turn == 2
    fresh = replace(frame, frame_id='four', turns=2, score=12994, stamina=41, genki=61,
                    hand=('427', '23', 'p_card-02-men-2_111++', '651'), playable=(0, 2, 3),
                    explicit_upgrade_slots=frozenset({0, 2, 3}))
    assert session._match_confirmed_turn_draw(before, action, fresh, predicted, frame, False) is None
    if route == 'rules':
        step = session.observe_frame(before, action, fresh, previous_frame=frame, confirmed_card=True)
        assert step is not None
        box.observe_transition(before.state, action, step)
    else:
        # Run the same sequence through Maa's first observation, including
        # the original confirmation. No fake rule or decision callbacks.
        battle.live_screen = TowerScreen(frame, ((50, 884, 192, 248),), None, {})
        battle.observe_live = lambda _image: TowerScreen(fresh, (), None, {})
        battle.recognition = lambda *_: False
        battle.result_page_ready = lambda _: False
        battle.save_committed_exam = Mock()
        monkeypatch.setattr('agent.live_decision.live_core.maa_host.battle_choice_buttons', lambda _: None)
        box.mark_dispatched(before, action, confirmed=True)
        if route == 'resumed':
            bridge.restore_panel({'boxes': battle.live_screen.boxes, 'pending': {
                'confirmed': True, 'taps': [{'phase': 'card-open', 'job': 11}, {'phase': 'card-confirm', 'job': 12}]}})
            port = NativePort(bridge, battle.label, pytest.fail, None)
        else:
            battle.card_confirmation = ExamCardConfirmation(battle.live_screen.boxes[0], 1.)
            bridge.feedback = battle.action_feedback(before, action, shared_ui=True)
            bridge.action_taps, bridge.last_job = 2, 12
            port.attempt = Attempt('play:0', port.clock(), phases={'card-open', 'card-confirm'})
        assert port.reconcile(bridge.recognize(object())) is Effect.APPLIED
        assert not port.pending and box.pending_action is None
        battle.save_committed_exam.assert_called_once()
    assert session.native.current_turn == before.state.turn + 1
    assert session.native.extra_turn == int(bonus)
    assert session.native.zone('hand') == ['formation:4', 'formation:3', 'formation:2', 'formation:5']
    assert session.native.exam_card_play_count == 1
    assert len(session.native.cards_info()) == len(deck)
    assert action.card_instance_id in session.native.zone('lost')
    assert 'formation:6' in session.native.zone('deck')  # projected 95 was never dealt
    assert session.native.zone('grave') == ['formation:1']
    row = next(c for c in json.loads(session.native.export_json())['cards'] if c['guid'] == 'formation:2')
    assert row['base_upgrade'] == 1 and len(row['support_upgrades']) == 1
    assert box.request.state.deck.conservation_valid


@pytest.mark.parametrize('produce', ['produce-007', 'produce-008'])
def test_newly_observed_hif_support_is_not_learned_as_a_permanent_form(tmp_path, produce):
    battle = host(tmp_path / 'native-exam.json', 'partial')
    battle.configure_resources(None, PlanType.LOGIC, 2, (5460, 9260, 7820), None)
    frame = TowerFrame('old', 2, 'visual', 0, 32, 9, ('23', '23', '650'), (), (0, 1, 2))
    before = tower_opening(battle.kernel, battle.loadout, frame, frame.hand, native=True, partial_deck=True)
    session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses={})
    session.exam['produce'] = produce
    session.unread_formation_cards = None
    trial = session.native.clone()
    card = 'p_card-02-men-2_111+++'
    drawn = replace(frame, frame_id='more', hand=(*frame.hand, card), explicit_upgrade_slots=frozenset({3}),
                    support_marks=((3, card, 1, 2),))
    assert session._align_partial_formation(before, drawn, trial) == 1
    guid = trial.zone('hand')[-1]
    row = next(c for c in json.loads(trial.export_json())['cards'] if c['guid'] == guid)
    assert row['base_upgrade'] == 1 and len(row['support_upgrades']) == 2
    assert trial.card_info(guid)[:2] == ('p_card-02-men-2_111', 3)


@pytest.mark.parametrize('covered,redraw', [(False, False), (True, False), (False, True)])
def test_late_extended_turn_preserves_real_survivors_and_confirmed_plays(tmp_path, covered, redraw):
    battle = host(tmp_path / 'native-exam.json', 'extra')
    battle.item_uses = {'pitem_02-3-321-0': 1}
    battle.configure_resources(None, PlanType.LOGIC, 2, (5460, 9260, 7820), None)
    frame = TowerFrame('old', 2, 'visual', 0, 32, 9, ('23', '23', '650'), (), (0, 1, 2))
    deck = (*frame.hand, '94', '744', '650', '715', '672', '96', '874', '651')
    before = tower_opening(battle.kernel, battle.loadout, frame, deck, native=True, item_uses=battle.item_uses)
    session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses=battle.item_uses)
    session.exam['produce'] = 'produce-008'
    session.unread_formation_cards = None
    box = DecisionBox(session, before, physical_drinks=True)

    def play(prior, name, hand):
        request = box.request
        legal = session.legal_actions(request, prior)
        card, = (a for a in legal if a.source_slot == 2)
        box.bind_host_action(request, card, legal)
        trial = session._fork(request, card)
        next_frame = replace(prior, frame_id=name, hand=hand, score=trial.score, genki=trial.block,
                             stamina=trial.stamina, playable=tuple(range(len(hand))))
        if name == 'linger':
            assert trial.remain_turn == 1
            assert session.exchange_in_flight(request, card, next_frame)
        step = session.observe_frame(request, card, next_frame, previous_frame=prior, confirmed_card=True)
        assert step is not None
        box.observe_transition(request.state, card, step)
        return next_frame

    first = play(frame, 'bonus', ('94', '744', '650'))
    interim = play(first, 'linger', ('94', '744'))
    assert session.followup_play['source'] == 'survivors'
    prior = box.request
    fresh = replace(interim, frame_id='full', hand=('651', '96', '715', '874'), playable=(0, 1, 2, 3),
                    score=interim.score + 1500)
    if redraw:
        fresh = replace(fresh, hand=(*fresh.hand[:3], '94'))
    history = json.loads(session.native.export_json())['play_log']
    assert len(history) == 2
    assert session.observed_exchange(prior, replace(fresh, score=interim.score), late_turn=True) is None
    session.followup_play['source'] = 'rules'
    assert session.observed_exchange(prior, fresh, late_turn=True) is None
    session.followup_play['source'] = 'survivors'
    if covered:
        battle.native_session = session
        boxes = tuple((10 + 150 * i, 884, 190, 250) for i in range(4))
        clipped = replace(fresh, hand=('650', '96', '714', '874'), explicit_upgrade_slots=frozenset({3}))
        assert session.observed_exchange(prior, clipped, late_turn=True) is None
        assert session.observed_exchange(prior, replace(clipped, hand=('650', '96', '427', '874')),
                                         late_turn=True, covered=frozenset({0, 1, 2})) is None
        current, observed = battle._late_extended_deal(None, prior, TowerScreen(clipped, boxes, None, {}))
        assert observed.observation.hand == fresh.hand
        assert observed.observation.estimated_upgrade_slots == {0, 2}
        assert observed.observation.explicit_upgrade_slots == {3}
    else:
        current = session.observed_exchange(prior, fresh, late_turn=True)
    assert current is not None
    box.reobserve_idle(current)
    assert session.followup_play is None
    if redraw:
        survivor, discarded = prior.state.deck.hand
        assert current.state.deck.hand[-1].instance_id == survivor.instance_id
        assert survivor.instance_id not in session.native.zone('grave')
        assert session.native.zone('grave')[-1] == discarded.instance_id
    else:
        assert session.native.zone('grave')[-2:] == [c.instance_id for c in prior.state.deck.hand]
    assert tuple(c.card_id for c in current.state.deck.hand) == fresh.hand
    assert json.loads(session.native.export_json())['play_log'] == history


@pytest.mark.parametrize('points,tick', [(0, 0), (10763, 10)])
def test_late_exchange_drink_uses_the_physical_receipt_and_the_fixed_heal_once(tmp_path, points, tick):
    from agent.live_decision.live_core.hif_memory import last_consumed_drink

    battle = host(tmp_path / 'native-exam.json', 'again')
    battle.configure_resources(None, PlanType.SENSE, 12, (5460, 9260, 7820), None)
    frame = TowerFrame('opening', 12, 'visual', points, 32, 0, ('597', '35', '112'), ((0, '12'), (1, '9')), (0, 1, 2))
    before = tower_opening(battle.kernel, battle.loadout, frame, (*frame.hand, '7', '9', '11'), native=True)
    session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses={})
    session.exam['produce'] = 'produce-008'
    session.unread_formation_cards = None
    box = DecisionBox(session, before, physical_drinks=True)
    legal = session.legal_actions(before, frame)
    action, = (a for a in legal if a.drink_id == '9')
    box.bind_host_action(before, action, legal)
    session.confirmed_drink = before.snapshot_id, action
    interim = replace(frame, frame_id='empty-slot', drinks=((0, '12'),))
    fresh = replace(interim, frame_id='after', hand=('301', '225', '117'), stamina=34, score=points + tick)
    assert session.exchange_in_flight(before, action, interim)
    assert not session.exchange_in_flight(before, action, fresh)
    assert not session.exchange_in_flight(before, replace(action, drink_id='12'), interim)
    step = session.observe_frame(before, action, interim, previous_frame=frame)
    assert step is not None
    box.observe_transition(before.state, action, step)
    prior = box.request
    forms = session.rules.drink_forms
    fields = dict(hand=[dict(card_id=c) for c in frame.hand], hp=32, score=points, remaining_turns=12,
                  drinks=[dict(slot=i, drink_id=forms[c]) for i, c in frame.drinks])
    executed = dict(ok=True, page_before='HIF_EXAM', action=dict(kind='UseDrink', args=dict(slot=1)))
    row = dict(state=dict(exam_session=dict(label='r2')), observation=dict(fields=fields), execution=executed)
    path = tmp_path / 'steps.jsonl'
    path.write_text(json.dumps(row) + '\n', encoding='utf-8')
    drink = last_consumed_drink(path, 'r2', interim, forms)
    assert drink == (forms['9'], 32)
    assert last_consumed_drink(path, 'r1', interim, forms) is None
    assert last_consumed_drink(path, 'r2', frame, forms) is None
    retry = dict(notes=['r2 敗退（第 3 名，总分 None），使用再挑戦（free）'],
                 observation=dict(page=dict(name='unknown')), state=row['state'])
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(retry) + '\n')
    assert last_consumed_drink(path, 'r2', interim, forms) is None
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row) + '\n')
    assert last_consumed_drink(path, 'r2', interim, forms) == drink
    assert session.observed_exchange(prior, fresh) is None
    assert session.observed_exchange(prior, replace(fresh, stamina=33), drink=drink) is None
    assert session.observed_exchange(prior, replace(fresh, score=points - 1), drink=drink) is None
    assert session.observed_exchange(prior, replace(fresh, turns=11), drink=drink) is None
    assert session.observed_exchange(prior, replace(fresh, drinks=frame.drinks), drink=drink) is None
    current = session.observed_exchange(prior, fresh, drink=drink)
    assert current is not None
    box.reobserve_idle(current)
    assert current.state.stamina == 34 and session.native.stamina == 34
    assert current.state.score == session.native.score == points + tick
    assert tuple(c.card_id for c in current.state.deck.hand) == fresh.hand
    assert current.drink_slots == interim.drinks and session.native.exam_card_play_count == 0
    assert current.state.deck.discard == prior.state.deck.discard
    assert current.state.deck.conservation_valid
    executed['action'] = dict(kind='PlayCard', args=dict(slot=0))
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row) + '\n')
    assert last_consumed_drink(path, 'r2', interim, forms) is None


def test_paid_draw_updates_late_stamina_and_grade_once(tmp_path):
    battle = host(tmp_path / 'native-exam.json', 'paid')
    battle.label = 'qualify-2'
    battle.entry = CultivationEntry('produce-007', 'i_card-jsna-3-017', 43)
    battle.configure_resources(None, PlanType.LOGIC, 2, (12960, 10080, 22910), None)
    frame = TowerFrame('before', 2, 'visual', 33785, 24, 73, ('672', '427', '715', '23'),
                       ((0, '14'),), (0, 1, 2, 3))
    before = tower_opening(battle.kernel, battle.loadout, frame, (*frame.hand, '45', '95'), native=True)
    session = battle.native_session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses={})
    session.exam['produce'] = battle.entry.produce
    box = DecisionBox(session, before, physical_drinks=True)
    legal = session.legal_actions(before, frame)
    drink, = (a for a in legal if a.drink_id == '14')
    box.bind_host_action(before, drink, legal)
    session.confirmed_drink = before.snapshot_id, drink
    early = replace(frame, frame_id='early', hand=(*frame.hand, '45'), drinks=(), score=37474,
                    playable=(0, 1, 2, 3, 4))
    final = replace(early, frame_id='paid', stamina=22, explicit_upgrade_slots=frozenset({4}),
                    hand=('672', '427', '714', '23', 'p_card-02-act-1_003++'))
    assert session.exchange_in_flight(before, drink, early)
    assert not session.exchange_in_flight(before, drink, final)
    direct = session.observe_frame(before, drink, final, previous_frame=frame)
    assert direct is not None
    assert tuple(c.card_id for c in direct.request.state.deck.hand) == (*frame.hand, 'p_card-02-act-1_003++')
    step = session.observe_frame(before, drink, early, previous_frame=frame)
    assert step is not None
    box.observe_transition(before.state, drink, step)
    prior = box.request
    row = dict(state=dict(exam_session=dict(label=battle.label)),
               observation=dict(fields=dict(hand=[dict(card_id=c) for c in frame.hand], hp=24, score=33785,
                                            remaining_turns=2, drinks=[dict(slot=0, drink_id=session.rules.drink_forms['14'])])),
               execution=dict(ok=True, page_before='HIF_EXAM', action=dict(kind='UseDrink', args=dict(slot=0))))
    screen = TowerScreen(final, tuple((18 + 123 * i, 884, 189, 250) for i in range(5)), None, {})
    assert battle._late_drink_draw(prior, screen, early) is None
    (tmp_path / 'steps.jsonl').write_text(json.dumps(row) + '\n', encoding='utf8')
    assert battle._late_drink_draw(prior, replace(screen, observation=replace(final, stamina=21)), early) is None
    current, updated = battle._late_drink_draw(prior, screen, early)
    box.reobserve_idle(current)
    assert current.card_slots == prior.card_slots
    assert updated.observation.hand == (*frame.hand, 'p_card-02-act-1_003++')
    assert tuple(card.card_id for card in current.state.deck.hand) == updated.observation.hand
    assert current.state.stamina == 22 and not current.drink_slots and not session.native.drinks
    assert battle._late_drink_draw(current, screen, updated.observation) is None


@pytest.mark.parametrize('drink', ['14', '22'])
def test_draw_and_vinegar_never_recover_as_hold(tmp_path, drink):
    battle = host(tmp_path / 'native-exam.json', 'again')
    battle.configure_resources(None, PlanType.SENSE, 12, (5460, 9260, 7820), None)
    frame = TowerFrame('opening', 12, 'visual', 0, 47, 0, ('1', '3', '5'), ((2, drink),), (0, 1, 2))
    before = tower_opening(battle.kernel, battle.loadout, frame, (*frame.hand, '7', '9', '11'), native=True)
    session = battle.native_session = battle.native_rules.open(before, battle.loadout, None, [3], item_uses={})
    action, = (a for a in session.legal_actions(before, frame) if a.drink_id == drink)
    pending = dict(action=asdict(action), run='first', job=101, confirmed=False,
                   taps=[dict(run='first', job=101, phase='drink-open'), dict(run='first', job=102, phase='drink-use')])
    if drink == '22':
        choice = session.pending_choice(before, action)
        assert choice.destination == 1
        card = choice.cards[0]
        pending['choice_progress'] = dict(effect=choice.effect, targets=[[0, card.card_id, card.instance_id]],
            steps=dict(confirm=dict(owner='first', frame='selected', job=103)))
    else:
        assert session.pending_choice(before, action) is None
    saved = json.loads(json.dumps(dict(boxes=[], pending=pending)))
    box = battle._restored_exam_box = DecisionBox(session, before)
    battle.bind_dispatched_exam_action(frame, saved)
    assert session.confirmed_drink == (before.snapshot_id, action)
    assert box.pending_action == action and session.native.zone('hold') == []
    assert len(session.choice_receipts) == (1 if drink == '22' else 0)
    if drink == '22':
        assert session.moved_to_hand == {card.instance_id}
    trial = session._fork(before, action, None)
    assert len(trial.zone('hand')) == (5 if drink == '14' else 4)
    assert not trial.zone('hold') and not trial.drinks
    assert session.native.zone('hand') == ['formation:0', 'formation:1', 'formation:2']
    refs = session._cards(trial, before.state)
    shown = replace(frame, frame_id='after', stamina=trial.stamina, genki=trial.block, score=trial.score,
                    drinks=(), hand=tuple(refs[guid].card_id for guid in trial.zone('hand')))
    step = session.observe_frame(before, action, shown)
    assert step is not None
    box.observe_transition(before.state, action, step)
    assert not box.request.drink_slots and not box.request.state.deck.held
    assert tuple(c.card_id for c in box.request.state.deck.hand) == shown.hand
    with pytest.raises(ValueError, match='feedback_does_not_match'):
        box.observe_transition(before.state, action, step)


@pytest.mark.parametrize('title,button,panel', [
    ('Pドリンク詳細', '使う', 'drink'), ('Pドリンク使用確認', '決定', 'confirmation'),
    ('通信エラー', '使う', None), ('データ更新', '使う', None), ('日付変更', '使う', None),
    ('選択確認', '決定', 'choice'), ('リタイア', 'キャンセル', 'cancel'),
])
def test_resume_rechecks_the_frontmost_dialog(monkeypatch, title, button, panel):
    from agent.live_decision import inventory
    from agent.live_decision.live_core import dialogs

    image = np.zeros((1280, 720, 3), np.uint8)
    rows = [NS(text=title, box=(50, 320, 250, 25)), NS(text=button, box=(450, 1150, 100, 30))]
    monkeypatch.setattr(dialogs, 'battle_dialog_header', lambda _: (300, 365))
    monkeypatch.setattr(inventory, '_inventory_ocr', lambda *_args, **_kw: rows)
    pending = dict(action=dict(kind='USE_DRINK'), move_limit=dict(move_job=2), awaiting_choice_close=True)
    assert cultivation_maa_exam.pending_exam_panel(None, image, dict(pending=pending)) == panel
    if title == '選択確認':
        pending.pop('move_limit')
        assert cultivation_maa_exam.pending_exam_panel(None, image, dict(pending=pending)) is None


def test_login_conflict_stops_without_repeating_the_saved_transaction():
    from agent.production.runtime import loop
    from agent.route.exam_handoff import recover_exam_interrupt

    boxes = [('通信エラー', .99, (45, 315, 240, 362)), ('別の端末でログイン', .99, (60, 470, 590, 520))]
    frame = NS(has_dialog=True, boxes=boxes, texts=[NS(text=row[0]) for row in boxes],
               dialog=dict(kind='comm_error', y=330))
    session = NS(pending=dict(job=22, action='drink-use'))
    runtime = NS(session=session, screen=NS(shot=lambda: frame), device=NS(tap=lambda *_: pytest.fail('no input')))
    with pytest.raises(loop.ResumeBlocked, match='登录'):
        recover_exam_interrupt(runtime, frame, handle_retry=True)
    assert runtime.session is session and session.pending == dict(job=22, action='drink-use')


@pytest.mark.parametrize('moved', [False, True])
def test_communication_recovery_only_uses_the_verified_retry_button(moved):
    from agent.route.exam_handoff import recover_exam_interrupt

    def dialog(y):
        boxes = [('通信エラー', .99, (45, 315, 240, 362)), ('リトライ', .99, (460, y, 560, y + 30))]
        return NS(has_dialog=True, boxes=boxes, dialog=dict(kind='comm_error', y=330))

    session = NS(pending=dict(job=22, action='drink-use'))
    taps = []
    runtime = NS(session=session, screen=NS(shot=lambda: dialog(1080 if moved else 1150)),
                 device=NS(tap=lambda *point: taps.append(point)), clock=lambda: 0., sleep=lambda _: None)
    assert recover_exam_interrupt(runtime, dialog(1150), reread_handled=True, handle_retry=True)
    assert taps == ([] if moved else [(510, 1165)])
    assert runtime.session is session and session.pending == dict(job=22, action='drink-use')


@pytest.mark.parametrize('title', ['日付変更', 'データ更新'])
def test_title_interrupt_resumes_the_same_session(monkeypatch, title):
    from agent.route import exam_handoff
    from agent.production.runtime import play, finish

    frame = NS(has_dialog=True, boxes=[(title, .99, (45, 315, 240, 362)), ('タイトルへ', .99, (250, 955, 470, 1000))])
    session = NS(recoveries={}, pending=dict(job=22, action='drink-use'))
    runtime = NS(session=session)
    calls = []
    from agent.production.devices import active
    previous = active.current()
    monkeypatch.setattr(play, 'recover_date_change',
                        lambda rt, state: calls.append(('title', rt is runtime, state is session)))
    monkeypatch.setattr(finish, 'resume_produce',
                        lambda rt: calls.append(('resume', rt is runtime, rt.session is session)))
    assert exam_handoff.recover_exam_interrupt(runtime, frame)
    assert active.current() is previous
    assert calls == [('title', True, True), ('resume', True, True)]
    assert session.pending == dict(job=22, action='drink-use')


@pytest.mark.parametrize('mode, label', [
    ('produce-001', 'hajime-mid1'), ('produce-002', 'hajime-final'),
    ('produce-003', 'hajime-lesson-vo'), ('produce-003', 'hajime-mid1'),
    ('produce-006', 'hajime-lesson-vo'), ('produce-006', 'hajime-final'),
    ('produce-004', 'nia-mid1'), ('produce-005', 'nia-mid2'), ('produce-005', 'nia-final'),
    ('produce-007', 'qualify-1'), ('produce-007', 'qualify-2'), ('produce-007', 'qualify-3'),
    ('produce-008', 'r1'), ('produce-008', 'r2'),
])
def test_run_and_resume_share_the_same_physical_redeal_across_modes(tmp_path, monkeypatch, mode, label):
    from agent.route.hif_exam import HifMaaExam

    lesson = label.startswith('hajime-lesson')
    location = tmp_path / 'native-exam.json'
    battle_type = HifMaaExam if mode in ('produce-007', 'produce-008') else CultivationMaaExam
    monkeypatch.setattr(policy_factory, 'build_battle_policy', lambda *_a, **_kw: policy_factory.NativePolicy(None, 2))
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: None)

    def player(owner):
        battle = host(location, owner, battle_type=battle_type)
        if battle_type is CultivationMaaExam:
            del battle.exam_label
        battle.entry = CultivationEntry(mode, 'i_card-jsna-3-017', 43)
        battle.label, battle.live_screen = label, None
        return battle

    prior = TowerFrame('old', 6, 'vocal', 2414, 36, 10, ('23', '98', '824'), ((0, '14'),), (1, 2))
    first = player('opening')
    if lesson:
        first.lesson = dict(goal='clear', left=45, parameter=242)
    first.configure_resources(None, PlanType.LOGIC, 6, (15710, 10080, 22910), None)
    first.deck_ids = (*prior.hand, '715', '651', '672')
    first.observed_types.append(1)
    before = tower_opening(first.kernel, first.loadout, prior, first.deck_ids, native=True)
    session = first.native_session = first.native_rules.open(before, first.loadout, None, [1], item_uses={})
    step = {'hajime-final': 'AUDITION_FINAL', 'nia-mid2': 'AUDITION_MID2', 'nia-final': 'AUDITION_FINAL',
            'qualify-2': 'AUDITION_MID2', 'qualify-3': 'AUDITION_FINAL', 'r2': 'AUDITION_FINAL'}.get(label, 'AUDITION_MID1')
    session.exam.update(produce=mode, step=(29 if mode == 'produce-006' else 1) if lesson else step, lesson=lesson)
    first.live_screen = TowerScreen(prior, (), None, {})
    first.save_committed_exam(before, prior)
    hud = replace(prior, frame_id='fresh', hand=('824', '23', '98', '715'), playable=(0, 2, 3), genki=11, score=2514)
    screen = replace(first.live_screen, observation=hud)
    box = DecisionBox(session, before, physical_drinks=True)
    bridge = MaaExam(None, first, box, None)
    observed = bridge.refresh_live(bridge.recognized_frame(object(), screen), idle=True)
    restored = player('resume')
    restored.observe_live = lambda _: screen
    assert restored.restore_committed_exam(label)
    after = restored._restored_exam_box.request
    assert after.state == observed.state and after.card_slots == observed.card_slots
    assert (after.state.turn, after.state.genki, after.state.score) == (1, 11, 2514)
    assert [c.card_id for c in after.state.deck.hand] == list(hud.hand)
    assert after.drink_slots == prior.drinks and restored.native_session.native.exam_card_play_count == 0
