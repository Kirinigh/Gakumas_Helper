from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.live_decision import hiro_maa_exam
from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.live_core import loop, timing, session
from agent.live_decision.idol_road_maa import IdolRoadMaaBattle


def test_transaction_and_frame_ports_use_one_dispatcher_and_the_same_receipt_types():
    from live_decision import exam_loop, hif_live_host
    from live_decision.live_core import visible_moves

    from agent.live_decision import exam_loop as package

    assert loop.run_exam_session is hif_live_host.run_exam_session is exam_loop.run_exam_session
    assert exam_loop.ExamOutcome is package.ExamOutcome is session.ExamOutcome
    assert visible_moves.TargetChanged is session.TargetChanged
    calls = []
    # Consume a pending job on a legacy production import, then commit exactly
    # one observed result through the package import. Zero is a real score.
    result = hif_live_host.run_exam_session(
        execute=lambda i: i,
        observe=lambda i: package.ExamCycle(package.ExamOutcome.REOBSERVE if i == 1 else package.ExamOutcome.RESULT, i),
        recover=lambda n: not calls.append(('reread', n)),
        commit=lambda n: calls.append(('committed', n)) or 0,
    )
    assert result == 0
    assert calls == [('reread', 1), ('committed', 2)]


def test_unknown_outcome_cannot_commit_or_dispatch_twice():
    execute, commit, recover = Mock(), Mock(), Mock()
    with pytest.raises(ValueError, match='unrecognized exam cycle'):
        session.run_exam_session(execute=execute, observe=lambda _: session.ExamCycle('invalid', None),
                                 commit=commit, recover=recover)
    execute.assert_called_once_with(1)
    assert not commit.called and not recover.called


@pytest.mark.parametrize('reason', ['budget', 'stopped', 'recovered'])
def test_explicit_transaction_limits_stay_with_the_transaction(reason):
    calls = []
    result = session.run_exam_session(
        execute=lambda i: calls.append(i) or i,
        observe=lambda i: session.ExamCycle(session.ExamOutcome.REOBSERVE if i == 1 else session.ExamOutcome.PROGRESS, i),
        recover=lambda _: reason != 'stopped', commit=lambda i: calls.append(('step', i)),
        limit=2, expired=lambda: reason == 'recovered', on_limit=lambda: calls.append('limit'),
    )
    assert result is None
    assert calls == {'budget': [1, 2, ('step', 2), 'limit'], 'stopped': [1],
                     'recovered': [1, 2, ('step', 2)]}[reason]


@pytest.mark.parametrize('label', ['tower-7', None])
@pytest.mark.parametrize('resume', [True, False])
def test_unlabelled_floor_uses_the_same_native_controller(monkeypatch, label, resume):
    from agent.live_decision import idol_road_maa as maa

    host = object.__new__(IdolRoadMaaBattle)
    host.algorithm = 'uinet-2.1'
    host.loadout = Obj(overview=Obj(layer=7, max_stamina=57))
    host.native_legal_reader = lambda: 'legal'
    host.native_rules = Obj()
    host.opening_item_uses = lambda: {}
    host.kernel, host.observed_types, host.timeline = object(), [], ()
    host.unread_formation_cards, host.deck_ids = 0, ('1',)
    host.live_screen = Obj(observation=Obj(attribute='dance', hand=('1',), statuses=(), status_slots=()))
    host.rust_stage = None
    host.submit = pytest.fail
    host._restored_exam_box = 'old' if resume else None
    opened = Mock(return_value=('new', Obj()))
    run = Mock(return_value=ExamSettlement(2, 3461, 48))
    monkeypatch.setattr(maa, 'tower_opening', Mock())
    monkeypatch.setattr(maa, 'open_native_decision_box', opened)
    monkeypatch.setattr(hiro_maa_exam, 'run_maa_exam', run)
    assert host.run_live_exam(hiro_label=label, hiro_session='same').score == 3461
    assert opened.call_count == int(not resume)
    run.assert_called_once_with(host, 'old' if resume else 'new', 'legal',
                                label='tower-7', session='same', formation_max_stamina=57)


@pytest.mark.parametrize('length', [0, 1, 3, 137])
def test_simulated_ordinary_run_has_no_extra_capture_or_action_limit(length):
    time = [0.]
    port = Obj(result=None, pending=False, classify=pytest.fail, animation=pytest.fail, progress=Mock())
    port.capture = Mock(side_effect=list(range(length + 1)))
    port.overlay = lambda *args, **kwargs: False
    port.recognize = lambda image: Obj(remaining=length - image)
    port.usable = lambda _: True
    port.dispatch = Mock(return_value=True)
    def ended(image):
        if image == length:
            port.result = ExamSettlement(None, 0, 31)
        return port.result is not None
    port.ended = ended
    engine = loop.ExamLoop(port, clock=lambda: time[0], sleep=lambda delay: time.__setitem__(0, time[0] + delay))
    assert engine.run() == ExamSettlement(None, 0, 31)
    assert port.capture.call_count == length + 1
    assert port.dispatch.call_count == length
    assert time[0] == pytest.approx(timing.POLL * length)


def test_recovered_card_advances_only_once_after_a_recovery_read():
    bridge = hiro_maa_exam.MaaExam(None, Obj(), Obj(pending_action=None), None)
    bridge.stalled_recovery = ('old', 'frame-1')
    def settled(*args, **kwargs):
        bridge.stalled_recovery = None
        return True
    bridge.observe = settled
    assert bridge.reconcile(Obj(screen=Obj(), img='frame-2'), allow_miss=False)
    assert not bridge.reconciling


@pytest.mark.parametrize('source, current, sent, expected', [
    (0, ('b', 'c', 'c'), True, True),
    (2, ('a', 'b', 'c'), True, True),
    (0, ('b', 'c', 'c'), False, False),
    (0, ('c', 'b', 'c'), True, False),
    # The replacement at 0 is read, the rack lost one bottle and the
    # unread neighbour does not contradict the ordered shift.
    (0, ('b', None, 'c'), True, True),
    (0, (None, 'c', 'c'), True, False),
    (0, ('b', None, 'd'), True, False),
    (0, ('b', None, 'c'), False, False),
    (0, ('b', 'c'), True, False),
    (0, ('a', 'b', 'c', 'c'), True, False),
])
def test_visible_drink_reconciliation_requires_the_rack_before_and_after_use(source, current, sent, expected):
    from agent.live_decision.live_core.ports import Attempt, ScreenPort

    def frame(bottles):
        return Obj(img=None, remaining=5, signature=(5, 0, 0, (), tuple(enumerate(bottles))))
    port = object.__new__(ScreenPort)
    phases = {'drink-open', 'drink-use'} if sent else {'drink-open'}
    port.attempt = Attempt(f'drink:{source}', 0., frame(('a', 'b', 'c', 'c')), phases=phases)
    port._accept = Mock(return_value=loop.Effect.APPLIED)
    port.clock = lambda: 0.
    assert port.reconcile(frame(current)) is (loop.Effect.APPLIED if expected else loop.Effect.WAIT)
    assert port._accept.call_count == int(expected)


def test_withdrawal_before_post_only_rereads_unknown_delivery_does_not_retry():
    calls = []
    def execute(i):
        calls.append(i)
        if i == 1:
            raise session.TargetChanged('date-change')
        raise OSError('job unknown')
    with pytest.raises(OSError, match='job unknown'):
        session.run_exam_session(execute=execute, observe=pytest.fail, commit=pytest.fail, recover=pytest.fail,
                                 limit=3)
    assert calls == [1, 2]


@pytest.mark.parametrize('turns,confirmed,ranking,expected', [
    (1, True, True, True), (1, False, True, False), (1, True, False, False),
    (2, True, True, False), (0, True, True, True),
])
def test_pending_primary_suppresses_animation_until_rank_is_actually_visible(turns, confirmed, ranking, expected):
    from agent.live_decision.live_core.ports import Attempt, NativePort

    port = object.__new__(NativePort)
    port.attempt = Attempt('play:0', 0., phases={'card-confirm'} if confirmed else {'card-open'})
    port.host = Obj(finished_rank_banner=Mock(return_value=ranking), advance_exam_animation=Mock(return_value=True))
    port.box = Obj(request=Obj(state=Obj(turns_remaining=turns)))
    assert port._animate('frame') is expected
    assert port.host.advance_exam_animation.call_count == int(expected)
    if expected:
        port.host.advance_exam_animation.assert_called_once_with('frame', ranking=True)


def test_native_retry_reuses_the_rebound_physical_slot_not_the_original_policy_slot():
    from agent.live_decision.live_core.ports import Attempt, NativePort

    port = object.__new__(NativePort)
    frame = Obj(img=object(), screen=object())
    port.attempt = Attempt('play:0', 0., frame=frame, physical_slot=1)
    port.last_image = object()
    port.host = Obj(retry_selection_target=Mock(return_value=None))
    port.bridge = Obj(submit_tap=Mock())
    assert port.tap(300, 915, phase='card-open') is None
    port.host.retry_selection_target.assert_called_once_with(port.last_image, frame.screen, 1)
    port.bridge.submit_tap.assert_not_called()
    assert port.attempt.token == 'play:0'
