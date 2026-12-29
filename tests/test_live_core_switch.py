"""V14-06. A formal finals handler must not take over an unclosed native action."""

import sys
import json
import zipfile
from types import SimpleNamespace as NS

import pytest
from test_live_core_feedback_native import (
    host,
    green_record,  # noqa: F401
)

from agent.route import hiro_exam, hiro_product
from tools.deployment import file_update
from agent.route.battle_policy import FAST_PROFILE, STRONG_PROFILE, UINET21_PROFILE
from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.hiro_runtime import hiro_module
from agent.live_decision.cultivation_maa_exam import CultivationEntry

IDOL = 'i_card-hski-3-018'


@pytest.mark.parametrize('algorithm', [FAST_PROFILE, STRONG_PROFILE])
@pytest.mark.parametrize('case', ['pending', 'sent-without-job', 'unknown-owner', 'prior-round', 'other-idol', 'other-mode', 'idle', 'retry'])
def test_formal_transaction_does_not_reissue_native_input(tmp_path, monkeypatch, algorithm, case):
    path = tmp_path / 'main' / 'native-exam.json'
    path.parent.mkdir()
    saved = dict(label='r1' if case == 'prior-round' else 'r2', run='original-owner', algorithm=UINET21_PROFILE,
                 binding=dict(exam=dict(produce='produce-007' if case == 'other-mode' else 'produce-008',
                                        idol='other' if case == 'other-idol' else IDOL)))
    if case != 'idle':
        saved['pending'] = dict(job=17, taps=[dict(phase='drink-use', job=17, run='original-owner')])
    if case == 'unknown-owner':
        saved['binding'] = None
    if case == 'sent-without-job':
        saved['pending'] = dict(job=None, sending='drink-use')
    if case != 'retry':
        path.write_text(json.dumps(saved), encoding='utf8')
    session = NS(state=NS(produce={}, exam_session=NS(label='r2')),
                 trace=NS(native_position=path, produce_run_id='new-owner'))
    calls = []

    def transaction(rt, label, battle, *, resume):
        calls.append((label, resume))
        return ExamSettlement(1, 6500, None)

    monkeypatch.setitem(sys.modules, 'custom.action.produce', NS(_open_idol_road_maa=lambda *_a, **_kw: (NS(capture=pytest.fail), {})))
    monkeypatch.setitem(sys.modules, 'custom.action.live_decision', NS(_ocr_live_score=None, _locate_live_self_rank=None))
    monkeypatch.setattr('agent.exam_tracker.untracked_exam', lambda *_: None)
    play = hiro_exam.play_cultivation_exam(None, CultivationEntry('produce-008', IDOL, 47), algorithm,
                                           log=lambda _: None, transaction=transaction)
    rt = NS(gkh_resume_exam=case != 'retry')
    if case in ('pending', 'sent-without-job', 'unknown-owner'):
        with pytest.raises(hiro_module('runtime.loop').ResumeBlocked, match='pending_receipt_unresolved'):
            play(rt, 'r2', session, None)
        assert not calls
    else:
        assert play(rt, 'r2', session, None).score == 6500
        assert calls == [('r2', case != 'retry')]
    if case == 'retry':
        assert not path.exists()
    else:
        assert path.read_bytes() == json.dumps(saved).encode()


@pytest.mark.parametrize('segment,other', [('main', 'qualify'), ('qualify', 'main')])
def test_only_an_outstanding_action_can_reserve_the_other_segment(tmp_path, segment, other):
    path = tmp_path / 'trace-a' / other / 'native-exam.json'
    path.parent.mkdir(parents=True)
    starts = {other: dict(job_id=11, sdk_success=True)}
    prior = dict(trace_run='trace-a', produce='produce-007', idol=IDOL, starts=starts,
                 exam_policies={segment: UINET21_PROFILE})
    report = dict(run_id='new', produce='produce-008', exam_policies={segment: UINET21_PROFILE}, idol=IDOL)
    path.write_text('{"pending":null}')
    trace = hiro_product._trace_run(tmp_path, {'pid': 5}, report, segment, True, prior=(None, prior))
    assert trace == 'trace-a' and report['starts'] == starts
    path.write_text('{"pending":{"job":17}}')
    with pytest.raises(ValueError, match='unsettled_hif_segment:' + other):
        hiro_product._trace_run(tmp_path, {'pid': 5}, report, segment, True, prior=(None, prior))


@pytest.mark.parametrize('paid', [True, False])
def test_idle_saved_exam_can_switch_policy_without_losing_its_trace(tmp_path, paid):
    path = tmp_path / 'trace-a/main/native-exam.json'
    path.parent.mkdir(parents=True)
    original = b'{"pending":null}'
    path.write_bytes(original)
    prior = dict(trace_run='trace-a', produce='produce-008', idol=IDOL, exam_policies={'main': UINET21_PROFILE})
    if paid:
        prior['starts'] = {'main': dict(job_id=11, sdk_success=True)}
    report = dict(run_id='new', produce='produce-008', exam_policies={'main': FAST_PROFILE}, idol=IDOL)
    assert hiro_product._trace_run(tmp_path, {'pid': 5}, report, 'main', True, prior=(None, prior)) == 'trace-a'
    assert report.get('starts') == prior.get('starts') and path.read_bytes() == original
    assert report['exam_policies']['main'] == FAST_PROFILE


def test_outer_route_preserves_the_unsettled_strategy(tmp_path):
    path = tmp_path / 'trace-a/main/native-exam.json'
    path.parent.mkdir(parents=True)
    prior = dict(trace_run='trace-a', produce='produce-008', idol=IDOL, exam_policies={'main': UINET21_PROFILE})
    original = b'{"pending":{"job":17}}'
    path.write_bytes(original)
    for profile in (FAST_PROFILE, STRONG_PROFILE):
        report = dict(run_id='new', produce='produce-008', exam_policies={'main': profile}, idol=IDOL)
        with pytest.raises(ValueError, match='未结算'):
            hiro_product._trace_run(tmp_path, {'pid': 5}, report, 'main', True, prior=(None, prior))
    assert path.read_bytes() == original


def test_failed_delta_keeps_the_unsettled_receipt_in_place(green_record, tmp_path, monkeypatch):  # noqa: F811
    from agent.live_decision import exam_hud, cultivation_maa_exam
    from agent.live_decision.high_score import policy_factory

    raw, _, after, target = green_record
    original = json.loads(raw)
    root = tmp_path / 'program'
    path = root / '.local/runtime-data/hif/trace-a/main/native-exam.json'
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    history = path.with_name('steps.jsonl')
    history.write_bytes(b'{"seq":450}\n')
    archive = tmp_path / 'bad-delta.zip'
    key = path.relative_to(root).as_posix()
    changes = dict(added=[file_update.STATE, key], modified=[], deleted=[], added_dir=[], deleted_dir=[])
    with zipfile.ZipFile(archive, 'w') as delta:
        delta.writestr('changes.json', json.dumps(changes))
        delta.writestr(file_update.STATE, b'{}')
        delta.writestr(key, b'{}')
    with pytest.raises(ValueError, match='mutable update path'):
        file_update._verify_delta(archive, {}, {key: 'unexpected'}, 'unused')
    assert path.read_bytes() == raw and history.read_bytes() == b'{"seq":450}\n'

    # A different runtime may read the path but must reject it before any screen input.
    foreign = host(path, 'new-run')
    foreign.capture = pytest.fail
    with monkeypatch.context() as other:
        other.setattr('agent.live_decision.live_core.rules.HIRO_REVISION', 'different-runtime')
        with pytest.raises(ValueError, match='saved_rules_changed'):
            foreign.restore_committed_exam('r2')
    assert path.read_bytes() == raw and original['pending']['choice_progress']['steps']['confirm']['job'] == 202
    monkeypatch.setattr(policy_factory, 'build_battle_policy', lambda *_a, **_kw: policy_factory.NativePolicy(None, 2))
    monkeypatch.setattr(exam_hud, 'battle_choice_buttons', lambda _: None)
    monkeypatch.setattr(cultivation_maa_exam, 'pending_exam_panel', lambda *_: None)
    for owner in ('restored', 'next-task'):
        battle = host(path, owner)
        battle.observe_live = lambda _: after
        assert battle.restore_committed_exam('r2')
        box = battle._restored_exam_box
        assert box.pending_action is None and box.request.state.deck.held == (target,)
        assert box.request.drink_slots == ((0, '19'),)
        assert 'pending' not in json.loads(path.read_bytes())
        assert history.read_bytes() == b'{"seq":450}\n'
