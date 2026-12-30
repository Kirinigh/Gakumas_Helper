"""Use the visible green-tea example with a new native exam. Later jobs and HUDs are simulated."""

import json
from types import SimpleNamespace as NS
from dataclasses import asdict, replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import exam_hud, cultivation_maa_exam
from agent.live_decision.exam_loop import ExamNoProgress
from agent.live_decision.live_core import timing
from agent.live_decision.high_score import policy_factory
from agent.live_decision.hiro_runtime import hiro_module, hiro_runtime_root
from agent.live_decision.hiro_maa_exam import MaaExam, _drive_exam
from agent.live_decision.idol_road_maa import TowerScreen
from agent.live_decision.live_core.loop import Effect
from agent.live_decision.live_core.ports import NativePort
from agent.live_decision.idol_road_runtime import TowerFrame, tower_opening
from agent.live_decision.cultivation_maa_exam import CultivationEntry, CultivationMaaExam
from agent.live_decision.high_score.contracts import PlanType, ActionKind, GameAction, DeckKnowledge
from agent.live_decision.high_score.decision_box import DecisionBox

pytestmark = pytest.mark.skipif(not hiro_runtime_root().is_dir(), reason='requires pinned native exam runtime')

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


@pytest.mark.parametrize('produce,label', [('produce-007', 'qualify-1'), ('produce-008', 'r1')])
@pytest.mark.parametrize('case', ['live', 'committed', 'known', 'pending'])
def test_visible_deal_uses_one_native_hand_and_never_replays_the_previous_card(
        tmp_path, monkeypatch, produce, label, case):
    """Two survivors may be visible either before or after a position was saved."""
    from agent.route.hiro_hif_exam import HifMaaExam

    path = tmp_path / 'native-exam.json'
    monkeypatch.setattr(policy_factory, 'build_battle_policy', lambda *_a, **_kw: policy_factory.NativePolicy(None, 2))
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: None)
    monkeypatch.setattr('agent.live_decision.hiro_maa_exam._settled_exam_frame', lambda capture: capture())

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
    monkeypatch.setattr('agent.live_decision.hiro_maa_exam._settled_exam_frame', lambda capture: capture())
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
    monkeypatch.setattr('agent.live_decision.hiro_maa_exam._settled_exam_frame', lambda capture: capture())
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
    monkeypatch.setattr('agent.live_decision.hiro_maa_exam._settled_exam_frame', lambda capture: capture())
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
    monkeypatch.setattr('agent.live_decision.hiro_maa_exam._settled_exam_frame', lambda capture: capture())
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
    from agent.route.hiro_exam import recover_exam_interrupt

    boxes = [('通信エラー', .99, (45, 315, 240, 362)), ('別の端末でログイン', .99, (60, 470, 590, 520))]
    frame = NS(has_dialog=True, boxes=boxes, texts=[NS(text=row[0]) for row in boxes],
               dialog=dict(kind='comm_error', y=330))
    session = NS(pending=dict(job=22, action='drink-use'))
    runtime = NS(session=session, screen=NS(shot=lambda: frame), device=NS(tap=lambda *_: pytest.fail('no input')))
    with pytest.raises(hiro_module('runtime.loop').ResumeBlocked, match='登录'):
        recover_exam_interrupt(runtime, frame, handle_retry=True)
    assert runtime.session is session and session.pending == dict(job=22, action='drink-use')


@pytest.mark.parametrize('moved', [False, True])
def test_communication_recovery_only_uses_the_verified_retry_button(moved):
    from agent.route.hiro_exam import recover_exam_interrupt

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
    from agent.route import hiro_exam

    frame = NS(has_dialog=True, boxes=[(title, .99, (45, 315, 240, 362)), ('タイトルへ', .99, (250, 955, 470, 1000))])
    session = NS(recoveries={}, pending=dict(job=22, action='drink-use'))
    runtime = NS(session=session)
    calls = []
    from agent.production.devices import active
    previous = active._RT
    monkeypatch.setattr(hiro_module('runtime.play'), 'recover_date_change',
                        lambda rt, state: calls.append(('title', rt is runtime, state is session)))
    monkeypatch.setattr(hiro_module('runtime.finish'), 'resume_produce',
                        lambda rt: calls.append(('resume', rt is runtime, rt.session is session)))
    assert hiro_exam.recover_exam_interrupt(runtime, frame)
    assert active._RT is previous
    assert calls == [('title', True, True), ('resume', True, True)]
    assert session.pending == dict(job=22, action='drink-use')
