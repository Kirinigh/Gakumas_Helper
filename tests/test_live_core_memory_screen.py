"""Offline screen dispatch recovery. No screenshots, Maa tasks or game calls."""

import json
from types import SimpleNamespace as NS

import pytest

from agent.live_decision.exam_loop import ExamNoProgress
from agent.live_decision.live_core.loop import Effect
from agent.live_decision.live_core.ports import Attempt, ScreenPort, TurnMemory
from agent.live_decision.live_core.memory import ExamJournal
from agent.live_decision.live_core.screen import ScreenFrame
from agent.live_decision.live_core.receipts import tap_intent, acknowledge_tap
from agent.live_decision.live_core.visible_moves import VisibleMoves, _Move, _Panel
from agent.live_decision.live_core.screen_receipt import restore, snapshot


@pytest.fixture
def session(tmp_path):
    return NS(trace=NS(dir=tmp_path, produce_run_id='maa-1'), state=NS(
        produce={}, sources={}, exam=None, exam_session=NS(label=None)))


def _attempt(token='skip'):
    cards = [NS(available=True, card=NS(name='A')), None, NS(available=True, card=NS(name='A'))]
    frame = ScreenFrame(object(), 1., 0, 24, 0, cards, {}, ((0, None), (1, '17'), (3, '17')))
    attempt = Attempt(token, 2., frame=frame)
    if token.startswith('play:'):
        attempt.card_point = (440, 925)
        attempt.layout = ((0, 24, 0), ((25, 136), (55, 136)))
    return attempt


def _tap(attempt, phase, job=None, point=(201, 854), run='maa-1'):
    intent = tap_intent(phase=phase, point=point, frame=f'screen-{len(attempt.receipts) + 1}',
                        purpose=attempt.token, run=run)
    if job is None:
        attempt.sending = intent
        return
    attempt.sending = None
    attempt.receipts.append(acknowledge_tap(intent, job, attempt.receipts))
    attempt.phases.add(phase)
    attempt.taps.append(point)


def _journal(session):
    journal = ExamJournal(session, 'r1', list().append)
    return journal, journal.open(TurnMemory('r1'))


def _port(session, device, events):
    host = NS(log=events.append)
    reader = NS(new_memory=TurnMemory, commit=pytest.fail)
    return ScreenPort(host, 'r1', pytest.fail, session, reader, device, pytest.fail,
                      guard=lambda *_: None, communication=pytest.fail, source='recommended',
                      clock=lambda: device.now, sleep=pytest.fail)


def test_port_confirmed_skip_is_observed_after_restart_and_not_resubmitted(session):
    events, taps = [], []
    device = NS(sequence=3, last_dispatch=None, now=0.)

    def tap(x, y):
        pending = json.loads((session.trace.dir / 'exam_memory.json').read_bytes())['screen_pending']
        assert pending['sending']['job'] is None and pending['sending']['point'] == [x, y]
        taps.append((x, y))
        device.last_dispatch = NS(status='succeeded', receipt_id=20 + len(taps))

    device.tap = tap
    first = _port(session, device, events)
    first.attempt = _attempt()
    first.attempt.frame.remaining = 1
    first.tap(658, 770, phase='primary')
    device.sequence += 1
    first.tap(485, 1160, phase='dialog-confirm')
    first.finish()
    resumed = _port(session, device, events)
    assert resumed.attempt.restored and resumed.attempt.confirmed
    assert resumed.attempt.receipts[-1]['job'] == 22
    device.now += 20.
    assert resumed.reconcile(first.attempt.frame) is Effect.WAIT
    assert resumed.journal.screen_pending is not None
    assert resumed.reconcile(_attempt().frame) is Effect.APPLIED
    assert not resumed.pending and resumed.journal.screen_pending is None
    assert taps == [(658, 770), (485, 1160)]
    assert _journal(session)[0].screen_pending is None


@pytest.mark.parametrize('token', ['play:0', 'drink:1'])
def test_restored_draw_tracks_the_original_slot_until_the_cards_arrive(session, token):
    from agent.live_decision.live_core.hand import draw_hint

    device = NS(sequence=1, last_dispatch=None, now=0.)
    port = _port(session, device, [])
    attempt = port.attempt = _attempt(token)
    attempt.frame.remaining = attempt.frame.turn_dial = 2
    attempt.frame.cards = [NS(available=True, card=NS(name=name)) for name in 'ABC']
    source = NS(slot=0 if token.startswith('play') else 1, text='スキルカードを2枚引く')
    attempt.draws, attempt.exchange = draw_hint(NS(hand=[source], drinks=[source]), token)
    assert (attempt.draws, attempt.exchange) == (2, False)
    if token.startswith('play'):
        _tap(attempt, 'card-open', 9, point=attempt.card_point)
        _tap(attempt, 'card-confirm', 10, point=attempt.card_point)
        retained = 'BC'
    else:
        _tap(attempt, 'drink-open', 9)
        _tap(attempt, 'drink-use', 10)
        retained = 'ABC'
    port.save_screen_pending()
    port.finish()
    resumed = _port(session, device, [])
    assert resumed.attempt.confirmed and resumed.attempt.draws == 2
    for tail in ('', 'D', 'DE'):
        frame = _attempt().frame
        frame.remaining = frame.turn_dial = 2
        frame.cards = [NS(available=True, card=NS(name=name)) for name in retained + tail]
        if token.startswith('drink'):
            frame.drink_slots = ((0, None), (3, '17'))
        assert resumed.reconcile(frame) is (Effect.APPLIED if tail == 'DE' else Effect.WAIT)
    assert not resumed.pending


def test_restart_keeps_the_observed_dial_when_the_badge_offsets_a_turn(session):
    device = NS(sequence=1, last_dispatch=None, now=0.)
    first = _port(session, device, [])
    first.memory.observe_turn(2)
    first.attempt = _attempt()
    first.attempt.frame.remaining = first.attempt.frame.turn_dial = 2
    _tap(first.attempt, 'primary', 9)
    first.save_screen_pending()
    first.finish()
    resumed = _port(session, device, [])
    assert resumed.attempt.receipts[-1]['job'] == 9
    frame = _attempt().frame
    frame.remaining, frame.turn_dial = 2, 1
    frame.cards[0].card.name = 'B'
    assert resumed.reconcile(frame) is Effect.APPLIED
    assert not resumed.pending and not resumed.journal.screen_pending
    assert resumed.memory.turn == 2


def test_port_does_not_replace_an_inflight_skip_with_an_older_device_receipt(session):
    calls = []
    device = NS(sequence=3, last_dispatch=NS(status='succeeded', receipt_id=12), now=0.,
                tap=lambda x, y: calls.append((x, y)))
    first = _port(session, device, [])
    first.attempt = _attempt()
    with pytest.raises(ExamNoProgress, match='receipt_missing'):
        first.tap(658, 770, phase='primary')
    first.finish()
    with pytest.raises(ExamNoProgress, match='unconfirmed_dispatch'):
        _port(session, device, [])
    assert calls == [(658, 770)]


def test_skip_receipt_survives_finish_and_does_not_touch_native_position(session, tmp_path):
    native = tmp_path / 'native-exam.json'
    native.write_bytes(b'{"active":{"job":8}}')
    journal, memory = _journal(session)
    attempt = _attempt()
    _tap(attempt, 'primary', 21, (658, 770))
    _tap(attempt, 'dialog-confirm', 22, (485, 1160))
    expected = snapshot(attempt)
    journal.save(memory, screen_pending=expected)
    journal.save(memory, finished=False)
    session.trace.produce_run_id = 'maa-2'
    resumed, current = _journal(session)
    saved = resumed.screen_pending
    assert resumed.restored and saved == expected and saved['confirmed']['job'] == 22
    assert saved['taps'] == [(658, 770), (485, 1160)] and saved['signature'][0] == 0
    assert 'frame' not in saved and 'img' not in saved and 'observation' not in saved
    with pytest.raises(ValueError, match='pending'):
        resumed.restart(TurnMemory('r1'))
    with pytest.raises(ValueError, match='pending'):
        resumed.save(current, finished=True)
    assert _journal(session)[0].screen_pending == saved
    resumed.save(current, screen_pending=None)
    assert _journal(session)[0].screen_pending is None
    assert native.read_bytes() == b'{"active":{"job":8}}'
    assert {p.name for p in tmp_path.iterdir()} == {'native-exam.json', 'exam_memory.json'}


def test_prewrite_and_receipt_write_interruption_do_not_authorize_a_second_send(session, monkeypatch):
    journal, memory = _journal(session)
    attempt = _attempt('play:2')
    _tap(attempt, 'card-open', 32, attempt.card_point)
    _tap(attempt, 'card-confirm', point=(441, 914))
    journal.save(memory, screen_pending=snapshot(attempt))
    _tap(attempt, 'card-confirm', 33, (441, 914))

    def fail(_path, _other):
        raise OSError('interrupted')

    monkeypatch.setattr(type(journal.path), 'replace', fail)
    with pytest.raises(OSError, match='interrupted'):
        journal.save(memory, screen_pending=snapshot(attempt))
    resumed, _ = _journal(session)
    pending = resumed.screen_pending
    assert pending['confirmed'] is None and pending['sending']['phase'] == 'card-confirm'
    assert pending['sending']['job'] is None and pending['receipts'][0]['job'] == 32
    assert pending['card_point'] == (440, 925) and pending['layout'] == attempt.layout
    assert pending['signature'] == attempt.frame.signature


def test_brief_reader_lock_republishes_only_the_completed_job_record(session, monkeypatch):
    journal, memory = _journal(session)
    attempt = _attempt('play:2')
    _tap(attempt, 'card-open', 42, attempt.card_point)
    journal.save(memory, screen_pending=snapshot(attempt))
    _tap(attempt, 'card-confirm', 43, (441, 914))
    pending = snapshot(attempt)
    replace = type(journal.path).replace
    writes = []

    def held_once(path, target):
        writes.append((path, target, path.read_bytes()))
        if len(writes) == 1:
            raise PermissionError('reader holds the previous record')
        return replace(path, target)

    monkeypatch.setattr(type(journal.path), 'replace', held_once)
    journal.save(memory, screen_pending=pending)
    resumed, _ = _journal(session)
    assert len(writes) == 2 and writes[0] == writes[1]
    assert [tap['job'] for tap in resumed.screen_pending['receipts']] == [42, 43]


def test_recovered_attempt_only_requires_signature_and_retains_task_scoped_jobs(session):
    attempt = _attempt('play:2')
    _tap(attempt, 'card-open', 32, attempt.card_point)
    _tap(attempt, 'card-confirm', 32, (441, 914), run='maa-2')
    journal, memory = _journal(session)
    journal.save(memory, screen_pending=snapshot(attempt))
    saved = _journal(session)[0].screen_pending
    frame = NS(signature=saved['signature'], remaining=0)
    replay = Attempt(saved['token'], 3., frame=frame, card_point=saved['card_point'], layout=saved['layout'],
                     receipts=saved['receipts'], taps=saved['taps'], phases=set(saved['phases']))
    assert snapshot(replay) == saved
    assert saved['confirmed']['run'] == 'maa-2'


def test_secondary_move_and_primary_drink_survive_the_same_file_roundtrip(session):
    attempt = _attempt('drink:1')
    _tap(attempt, 'drink-open', 7, (134, 50))
    _tap(attempt, 'drink-use', 8, (518, 882))
    journal, memory = _journal(session)
    host = NS(frame_id='screen-9', position_owner='maa-1', log=list().append)
    jobs, writes = iter((9, 10)), []
    active = VisibleMoves(host, lambda *args, **kwargs: next(jobs))
    active.remember(NS(drinks=[NS(slot=1, drink_id='17')]), attempt.token)
    box = (81, 693, 118, 118)
    active.panel = _Panel(_Move(7, 1, 1, 'cards'), {8: ('A', 1, box)}, {8: box}, None)
    active.moves = ()

    def persist():
        journal.save(memory, screen_pending=snapshot(attempt, active.snapshot()))
        writes.append(_journal(session)[0].screen_pending)

    host.save_screen_pending = persist
    active._send('select-move-choice', (140, 752), slot=8)
    active.panel.selected = 1
    host.frame_id = 'screen-10'
    active._send('confirm-move-choice', (360, 1160))
    moves = active.snapshot()
    received = _journal(session)[0].screen_pending
    assert received['signature'][4] == ((0, None), (1, '17'), (3, '17'))
    assert received['confirmed']['job'] == 8
    visible = VisibleMoves(NS(), pytest.fail)
    visible.restore(received['moves'])
    assert ('confirm-move-choice', None) in visible.panel.sent and visible.receipts[-1]['job'] == 10
    assert list(visible.panel.targets) == [8] and visible.view.drink_id == '17'
    with pytest.raises(ValueError, match='bottle'):
        snapshot(attempt, dict(moves, source=dict(slot=1, drink_id='19')))
    with pytest.raises(ValueError, match='bottle'):
        snapshot(attempt, dict(moves, source=dict(slot=3, drink_id='17')))
    assert len(writes) == 4
    interrupted = writes[-2]['moves']
    assert interrupted['sending'] == dict(moves['receipts'][-1], job=None)
    with pytest.raises(ValueError, match='receipt_missing'):
        VisibleMoves(NS(), pytest.fail).restore(interrupted)
    with pytest.raises(ValueError, match='primary_receipt_missing'):
        snapshot(_attempt('drink:1'), moves)
    moves['receipts'][0]['job'] = 7
    with pytest.raises(ValueError, match='duplicate'):
        snapshot(attempt, moves)


def test_mutating_a_recovered_attempt_does_not_change_the_last_acknowledged_checkpoint(session):
    journal, memory = _journal(session)
    attempt = _attempt()
    _tap(attempt, 'primary', 21)
    journal.save(memory, screen_pending=snapshot(attempt))
    restored = journal.screen_pending
    restored['receipts'].clear()
    restored['phases'].append('dialog-confirm')
    journal.save(memory)
    actual = _journal(session)[0].screen_pending
    assert actual['confirmed']['job'] == 21 and actual['phases'] == ['primary']
    assert len(actual['receipts']) == 1


def test_restore_rebuilds_derived_display_fields_but_uses_the_actual_controller_receipt():
    attempt = _attempt('play:2')
    _tap(attempt, 'card-open', 51, attempt.card_point)
    _tap(attempt, 'card-confirm', 52)
    expected = snapshot(attempt)
    saved = json.loads(json.dumps(expected))
    saved['taps'][0] = [320, 925]
    saved['phases'] = ['card-open']
    saved['confirmed']['frame'] = 'later-summary'
    assert restore(saved) == expected
    assert saved['taps'][0] == [320, 925]


@pytest.mark.parametrize('change', ['job', 'phase', 'token', 'confirm', 'slot', 'point', 'inflight',
                                   'target', 'missing'])
def test_contradictory_or_missing_dispatch_evidence_is_not_a_fresh_attempt(change):
    attempt = _attempt('play:2')
    _tap(attempt, 'card-open', 51, attempt.card_point)
    _tap(attempt, 'card-confirm', 52)
    saved = json.loads(json.dumps(snapshot(attempt)))
    if change == 'job':
        saved['receipts'][0]['job'] = True
    elif change == 'phase':
        saved['receipts'][0]['phase'] = 'drink-use'
    elif change == 'token':
        saved['receipts'][0]['purpose'] = 'play:0'
    elif change == 'confirm':
        saved['confirmed']['job'] = 1
    elif change == 'slot':
        saved['token'] = 'play:3'
    elif change == 'point':
        saved['receipts'][0]['point'] = [320, 925]
    elif change == 'inflight':
        saved['sending'] = saved['confirmed']
    elif change == 'target':
        saved['card_point'] = [300, 888]
    elif change == 'missing':
        del saved['receipts']
    with pytest.raises(ValueError):
        restore(saved)
