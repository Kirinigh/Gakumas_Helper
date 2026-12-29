"""Offline receipt and interruption tests. No device or native app is opened."""

import json
from types import SimpleNamespace as NS
from dataclasses import asdict, replace

import pytest

from agent.live_decision.live_core.receipts import (
    tap_intent,
    checked_job,
    begin_exam_tap,
    acknowledge_tap,
    verify_pending_dispatch,
)
from agent.live_decision.high_score.contracts import ActionKind, GameAction


@pytest.mark.parametrize('bad', [None, True, False, 0, -1, '321', NS(job_id=321), NS(job_id=321, succeeded=1),
                                 NS(job_id=321, succeeded=False), NS(job_id=True, succeeded=True)])
def test_intent_is_not_a_dispatch_receipt(bad):
    with pytest.raises(ValueError):
        checked_job(bad)


def test_job_numbers_are_scoped_to_the_sending_task():
    first = tap_intent(phase='drink-open', frame='before', point=(40, 60), purpose='bottle', run='task-1')
    opened = acknowledge_tap(first, NS(job_id=8, succeeded=True))
    assert first['job'] is None and opened['job'] == 8
    use = tap_intent(phase='drink-use', frame='detail', point=(50, 65), purpose='use', run='task-1')
    with pytest.raises(ValueError, match='重复'):
        acknowledge_tap(use, 8, [opened])
    assert acknowledge_tap(dict(use, run='task-2'), 8, [opened])['job'] == 8


def test_an_unrelated_card_cannot_complete_the_planned_action():
    planned = GameAction(ActionKind.PLAY_CARD, card_instance_id='816', source_slot=0)
    actual = replace(planned, card_instance_id='818', source_slot=1)
    pending = dict(action=asdict(planned), taps=[dict(run='a', job=1, phase='card-open')])
    with pytest.raises(ValueError, match='动作'):
        begin_exam_tap(pending, actual, tap_intent(phase='card-confirm', frame='after',
                       point=(145, 960), purpose='select', run='a'))
    assert pending == dict(action=asdict(planned), taps=[dict(run='a', job=1, phase='card-open')])


def dispatched_drink():
    drink = GameAction(ActionKind.USE_DRINK, drink_id='17', source_slot=1)
    return dict(action=asdict(drink), run='original', job=100, confirmed=False,
                taps=[dict(phase='drink-open', job=100, run='original'),
                      dict(phase='drink-use', job=101, run='original')])


@pytest.mark.parametrize('change', [
    {'sending': 'drink-use'}, {'job': False}, {'run': 'foreign'}, {'job': 101},
    {'confirmed': 101}, {'taps': []}, {'move_limit': {'job': None}},
    {'choice_progress': {'steps': {'select-8': {'job': None, 'owner': 'original'}}}},
    {'choice_progress': {'steps': {'confirm': {'job': 101, 'owner': 'original'}}}},
    {'choices': [{'job_id': True, 'owner': 'original'}]},
])
def test_corrupt_or_interrupted_receipts_are_not_reinterpreted(change):
    pending = dict(dispatched_drink(), **change)
    before = json.dumps(pending)
    with pytest.raises(ValueError):
        verify_pending_dispatch(pending)
    assert json.dumps(pending) == before


def test_current_format_can_continue_on_new_task_without_reusing_a_job():
    pending = dispatched_drink()
    pending['taps'].append(dict(run='another', job=100, phase='dialog-confirm'))
    before = json.dumps(pending)
    verify_pending_dispatch(pending)
    assert json.dumps(pending) == before


def test_repeated_use_with_a_different_job_is_not_a_single_confirmed_dispatch():
    pending = dispatched_drink()
    pending['taps'].append(dict(run='another', job=102, phase='drink-use'))
    with pytest.raises(ValueError, match='已派发'):
        verify_pending_dispatch(pending)


def test_bottle_open_alone_cannot_own_a_choice_panel():
    pending = dispatched_drink()
    pending['taps'].pop()
    verify_pending_dispatch(pending)
    with pytest.raises(ValueError, match='开瓶'):
        verify_pending_dispatch(pending, choice_panel=True)
    pending['move_cards'] = {'8': '99'}
    with pytest.raises(ValueError, match='开瓶'):
        verify_pending_dispatch(pending)


def test_even_equivalent_copies_must_preserve_the_actual_cell():
    pending = dispatched_drink()
    pending.update(choices=[dict(owner='another', frame_id='selected', job_id=202, slots=[[9, 'copy']])],
                   choice_steps=[{'preview-9': dict(owner='another', frame='preview', job=201),
                                  'confirm': dict(owner='another', frame='selected', job=202)}])
    verify_pending_dispatch(pending)
    pending['choices'][0]['slots'] = [[10, 'copy']]
    with pytest.raises(ValueError, match='确认'):
        verify_pending_dispatch(pending)


@pytest.mark.parametrize('changed', [None, 'owner', 'job', 'slot', 'lost-step', 'duplicate'])
def test_optional_step_details_bind_by_the_actual_job_not_history_position_or_summary_frame(changed):
    pending = dispatched_drink()
    steps = {'select-3': dict(owner='b', frame='seen', job=5),
             'confirm': dict(owner='b', frame='dispatch', job=6)}
    pending.update(choices=[dict(owner='b', frame_id='summary', job_id=6, slots=[[3, 'selected']]),
                            dict(owner='c', frame_id='other', job_id=6, slots=[[0, 'other']])],
                   choice_steps=[steps])
    if changed == 'owner':
        steps['confirm']['owner'] = 'd'
    if changed == 'job':
        steps['confirm']['job'] = 7
    if changed == 'slot':
        pending['choices'][0]['slots'][0][0] = 4
    if changed == 'lost-step':
        steps['select-3']['job'] = None
    if changed == 'duplicate':
        pending['choice_steps'].append(steps)
    saved = json.dumps(pending)
    if changed:
        with pytest.raises(ValueError):
            verify_pending_dispatch(pending)
    else:
        verify_pending_dispatch(pending)
    assert json.dumps(pending) == saved


@pytest.fixture
def exam(tmp_path):
    from agent.live_decision.cultivation_maa_exam import CultivationMaaExam

    host = object.__new__(CultivationMaaExam)
    host.log = lambda _: None
    host.position_path = tmp_path / 'native-exam.json'
    host._saved_exam_frame, host.position_owner = 'original-frame', 'original'
    host._write_position(dict(frame_id=host._saved_exam_frame, run=host.position_owner,
                              card_slots=[['formation:0', 0], ['formation:1', 1]]))
    host.sequence = 1
    host.sent = []

    def send(x, y):
        host.sent.append(((x, y), json.loads(host.position_path.read_bytes())))
        return NS(wait=lambda: NS(job_id=len(host.sent), succeeded=True))

    host.context = NS(tasker=NS(stopping=False, controller=NS(post_click=send)))
    return host


@pytest.mark.parametrize('drink_id', ['14', '17', '19'])
def test_bottle_use_and_modal_are_distinct_one_shot_receipts(exam, drink_id):
    exam._write_position(dict(frame_id=exam._saved_exam_frame, run=exam.position_owner,
                              frame=[12, 'visual', 0, 47, 0, [], [[1, drink_id]]]))
    exam.dispatched_exam_action = GameAction(ActionKind.USE_DRINK, drink_id=drink_id, source_slot=1)
    for number, phase in enumerate(('drink-open', 'drink-use', 'dialog-confirm'), 1):
        exam.sequence = number
        exam.exam_tap_phase = phase
        assert exam.click((20, number), purpose='exam') == number
        point, saved = exam.sent[-1]
        assert saved['pending']['sending'] == phase
        assert saved['pending']['dispatch'] == dict(phase=phase, frame=exam.frame_id, point=list(point),
                                                     purpose='exam', job=None, run='original')
    original = exam.position_path.read_bytes()
    pending = json.loads(original)['pending']
    assert 'dispatch' not in pending and 'sending' not in pending
    assert [row['job'] for row in pending['taps']] == [1, 2, 3]
    assert pending['job'] == 1 and pending['confirmed'] is False
    verify_pending_dispatch(pending)
    for phase in ('drink-open', 'drink-use', 'dialog-confirm'):
        exam.exam_tap_phase = phase
        with pytest.raises(ValueError, match='已派发'):
            exam.click((20, 15), purpose='exam')
    assert len(exam.sent) == 3 and exam.position_path.read_bytes() == original


def test_wrong_instance_cannot_overwrite_the_original_position(exam):
    exam.dispatched_exam_action = GameAction(ActionKind.PLAY_CARD, card_instance_id='formation:1', source_slot=0)
    exam.exam_tap_phase = 'card-open'
    original = exam.position_path.read_bytes()
    with pytest.raises(ValueError, match='槽位'):
        exam.click((150, 930), purpose='play')
    assert exam.position_path.read_bytes() == original and not exam.sent


def test_card_receipts_preserve_physical_target_and_original_confirmation(exam):
    exam.dispatched_exam_action = GameAction(ActionKind.PLAY_CARD, card_instance_id='formation:1', source_slot=1)
    exam.dispatched_card_target = (200, 800, 140, 200)
    for key in ('card-open', 'card-open', 'card-confirm'):
        exam.exam_tap_phase = key
        exam.click((270, 930), purpose='play')
        exam.sequence += 1
    original = exam.position_path.read_bytes()
    pending = json.loads(original)['pending']
    assert pending['confirmed'] == 3 and pending['card_target'] == list(exam.dispatched_card_target)
    assert [t['frame'] for t in pending['taps']] == ['tower-frame-1', 'tower-frame-2', 'tower-frame-3']
    verify_pending_dispatch(pending)
    exam.record_card_confirmation(3)
    with pytest.raises(ValueError, match='回执不符'):
        exam.record_card_confirmation(2)
    with pytest.raises(ValueError, match='已派发'):
        exam.click((270, 930), purpose='play')
    assert len(exam.sent) == 3 and exam.position_path.read_bytes() == original


def test_held_select_receipts_preserve_original_confirm_and_never_rearm_after_cancellation(exam):
    exam.dispatched_exam_action = GameAction(ActionKind.PLAY_CARD, card_instance_id='formation:1', source_slot=1)
    exam.dispatched_card_target = (200, 800, 140, 200)
    for phase in ('card-open', 'card-confirm', 'card-retap-1', 'card-retap-2', 'card-deselect'):
        exam.exam_tap_phase = phase
        exam.click((360, 330) if phase == 'card-deselect' else (270, 930), purpose='hiro-exam')
        exam.sequence += 1
        pending = json.loads(exam.position_path.read_bytes())['pending']
        verify_pending_dispatch(pending)
    assert pending['confirmed'] == 2 and [t['job'] for t in pending['taps']] == [1, 2, 3, 4, 5]
    exam.record_card_confirmation(2)
    for phase in ('card-retap-1', 'card-open', 'card-confirm', 'card-deselect'):
        exam.exam_tap_phase = phase
        with pytest.raises(ValueError, match='已派发'):
            exam.click((270, 930), purpose='hiro-exam')
    assert len(exam.sent) == 5
    del pending['taps'][2]
    with pytest.raises(ValueError, match='已派发'):
        verify_pending_dispatch(pending)


def test_unknown_dispatch_stays_pending_and_cannot_be_retried(exam):
    exam.dispatched_exam_action = GameAction(ActionKind.END_TURN)
    exam.context.tasker.controller.post_click = lambda *_: NS(wait=lambda: NS(job_id=None, succeeded=True))
    with pytest.raises(ValueError, match='Maa'):
        exam.click((400, 700), purpose='end')
    original = exam.position_path.read_bytes()
    pending = json.loads(original)['pending']
    assert pending['sending'] == 'primary' and pending['job'] is None
    with pytest.raises(ValueError):
        verify_pending_dispatch(pending)
    exam.context.tasker.controller.post_click = lambda *_: pytest.fail('unknown job must not be replayed')
    with pytest.raises(ValueError):
        exam.click((400, 700), purpose='end')
    assert exam.position_path.read_bytes() == original


def test_stop_or_stale_position_never_dispatches(exam):
    from agent.live_decision.exam_loop import ExamNoProgress

    exam.dispatched_exam_action = GameAction(ActionKind.END_TURN)
    original = exam.position_path.read_bytes()
    exam.context.tasker.stopping = True
    with pytest.raises(ExamNoProgress, match='stopped'):
        exam.click((400, 700), purpose='end')
    exam.context.tasker.stopping = False
    exam._saved_exam_frame = 'elsewhere'
    with pytest.raises(ValueError, match='前态'):
        exam.click((400, 700), purpose='end')
    assert not exam.sent and exam.position_path.read_bytes() == original


def test_acknowledged_tap_can_finish_publication_without_another_click(exam, monkeypatch):
    from agent.route import ownership

    exam.dispatched_exam_action = GameAction(ActionKind.END_TURN)
    publish = ownership.publish_flushed_record

    def interrupt(temporary, path):
        if exam.sent:
            raise PermissionError('write-back interrupted')
        publish(temporary, path)

    monkeypatch.setattr(ownership, 'publish_flushed_record', interrupt)
    with pytest.raises(RuntimeError, match='write-back interrupted'):
        exam.click((123, 456), purpose='end')
    with pytest.raises(ValueError):
        verify_pending_dispatch(json.loads(exam.position_path.read_bytes())['pending'])
    assert exam.pending_record['pending']['job'] == 1
    monkeypatch.setattr(ownership, 'publish_flushed_record', publish)
    exam.write_pending_record()
    saved = json.loads(exam.position_path.read_bytes())
    verify_pending_dispatch(saved['pending'])
    assert saved == exam.pending_record and len(exam.sent) == 1


def test_different_rules_never_reenter_or_replace_user_checkpoint(exam):
    exam.entry = NS(produce='produce-008', idol='alice')
    exam.algorithm = 'uinet-2.1'
    exam._write_position(dict(hiro='other-version', label='r2', algorithm=exam.algorithm,
                              binding=dict(exam=vars(exam.entry)), pending=dispatched_drink()))
    original = exam.position_path.read_bytes()
    exam.capture = lambda: pytest.fail('must not enter a different runtime')
    assert not exam.restore_committed_exam('r1')
    with pytest.raises(ValueError, match='saved_rules_changed'):
        exam.restore_committed_exam('r2')
    assert not exam.sent and exam.position_path.read_bytes() == original


def test_saved_zero_turn_is_not_a_missing_counter():
    from agent.live_decision.idol_road_runtime import TowerFrame
    from agent.live_decision.cultivation_maa_exam import CultivationMaaExam
    from agent.live_decision.idol_road_navigation import TowerLoadoutCache

    frame = TowerFrame('last', 0, 'visual', 0, 0, 0, (), (), ())
    saved = dict(run='before', frame_id=frame.frame_id, frame=TowerLoadoutCache._opening_key(frame),
                 end_available=False, skip_recovery=0, faint_slots=[], estimated_upgrade_slots=[],
                 explicit_upgrade_slots=[])
    restored = CultivationMaaExam._prior_frame(json.loads(json.dumps(saved)))
    assert restored.frame_id == 'before:last' and restored.turns == restored.skip_recovery == 0


@pytest.mark.parametrize('remaining', [4, 5])
def test_extra_turn_after_native_reentry_keeps_the_same_exam_and_refreshes_the_hand(remaining):
    from agent.live_decision.live_core.ports import NativePort, TurnMemory

    checkpoint = NS(from_checkpoint=True)
    host = NS(log=lambda _: None, native_session=checkpoint)
    # A prior confirmed action has just settled as turn 5, including one or two bonus turns.
    box = NS(pending_action=None, request=NS(state=NS(turn=5, turns_remaining=remaining)))
    bridge = NS(host=host, box=box, read=lambda *_: (None, 'no_target'))
    port = NativePort(bridge, 'r2', None, None)
    port.journal.restored = True
    port.memory = TurnMemory('r2', turn=4, last_remaining=4, blocked=['play:0'], max_hp=47)
    frame = NS(remaining=remaining)
    assert not port.dispatch(frame, force_skip=False)
    assert port.memory.max_hp == 47 and port.journal.restored
    assert (port.memory.turn, port.memory.last_remaining, port.memory.blocked) == (5, remaining, [])
    # A second read of the same turn cannot clear a newly learned restriction.
    port.memory.block('play:2')
    assert not port.dispatch(frame, force_skip=False)
    assert port.memory.turn == 5 and port.memory.blocked == ['play:2']


def test_persisted_terminal_report_is_a_reference_for_this_return_only(tmp_path):
    from agent.route.ownership import HifInputSession, write_hif_record

    source = '101-round-1'
    live = dict(run_id='live', revision=3)
    receipt = dict(live, accepted=True, terminal=True, frame_ids=['settled'], score=0, round_number=1)
    state = dict(run_id='run', ownership=dict(owner='task275', game_pid=123, revision=4, phase='battle'),
                 transition=dict(pending=None, stopped=False), ledger=dict(state={}, pending=None),
                 handoff=dict(handoff_id='first', round_number=1, live_context=live, source_frame_ids=['entry']))
    report = dict(id=source, status='TERMINAL_VERIFIED', live_return=True, transaction_closed=True,
                  handoff_return_prepared=True, terminal_settlement=receipt, handoff_ownership_revision=4,
                  endpoints=dict(game=dict(pid=123)), round_context=dict(live, round_number=1),
                  handoff_opening=dict(route_run_id='run', handoff_id='first', live_run_id='live',
                                       live_revision=3, round_number=1),
                  decisions=[dict(action='play:1', job=321, status='observed')])
    report_path = tmp_path / f'result-{source}.json'
    path = tmp_path / 'shared.json'
    write_hif_record(report_path, report)
    write_hif_record(path, state)
    session = HifInputSession(path, owner='task275', game_pid=123, run_id='run')
    # Isolate publication inside an already-owned lease. No OS or device access.
    session._active, session._record = True, state
    with pytest.raises(ValueError, match='differs'):
        session.return_to_nonbattle(dict(receipt, score=10), terminal_source=source, terminal_runtime=tmp_path)
    assert json.loads(path.read_bytes()) == state
    write_hif_record(report_path, dict(report, terminal_settlement=dict(receipt, score=False)))
    with pytest.raises(ValueError, match='differs'):
        session.return_to_nonbattle(receipt, terminal_source=source, terminal_runtime=tmp_path)
    assert json.loads(path.read_bytes()) == state
    write_hif_record(report_path, report)
    session.return_to_nonbattle(receipt, terminal_source=source, terminal_runtime=tmp_path)
    persisted = json.loads(path.read_bytes())
    assert persisted['ownership']['owner'] == 'task600' and persisted['ownership']['revision'] == 5
    assert persisted['handoff']['terminal_receipt'] == receipt
    assert persisted['handoff']['terminal_source'] == source and 'decisions' not in persisted['handoff']
    assert json.loads(report_path.read_bytes()) == report
    with pytest.raises(ValueError, match='active battle'):
        session.return_to_nonbattle(receipt, terminal_source=source, terminal_runtime=tmp_path)
    assert json.loads(path.read_bytes()) == persisted
