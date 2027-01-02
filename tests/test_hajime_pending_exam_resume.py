import sys
import json
from types import SimpleNamespace

import pytest

from agent.route import exam_handoff, campaign_entry
from agent.production.loop.errors import ResumeBlocked
from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.cultivation_maa_exam import CultivationEntry


@pytest.fixture(params=['hiro-410-12345-1-maa-11002', 'hiro-410-12345-1-maa-11002-loop-2',
                       'gkh-410-12345-1-maa-11002', 'gkh-410-12345-1-maa-11002-loop-3'])
def audition_receipt(tmp_path, request):
    trace = 'hiro-410-12345-1-maa-11001'
    owner = request.param
    latest = 'hiro-410-12345-1-maa-11003'
    report = dict(trace_run=trace, produce='produce-003', idol='i_card-jsna-3-017',
                  exam_policies={'hajime': 'uinet-2.1'}, starts={'hajime': {'sdk_success': True}})
    prior = dict(report, run_id=latest, status='stopped', reason='cultivation_hajime_deck_control_changed')
    owner_path = tmp_path / f'result-{owner}.json'
    owner_path.write_text(json.dumps(dict(report, run_id=owner, status='running')), encoding='utf-8')
    position = tmp_path / 'native-exam.json'
    saved = dict(run=owner, label='hajime-final', algorithm='uinet-2.1',
                 binding={'exam': {'produce': report['produce'], 'idol': report['idol']}},
                 pending=dict(run=owner, action={'kind': 'PLAY_CARD'}, job=101, confirmed=103,
                              taps=[dict(run=owner, job=101, phase='card-open'),
                                    dict(run=owner, job=103, phase='card-confirm')]))
    return saved, position, owner_path, prior, report


@pytest.mark.parametrize('outcome', [
    'same run', 'foreign trace', 'different policy', 'unconfirmed', 'sending', 'missing confirm tap', 'wrong phase',
])
def test_deck_recovery_uses_confirmed_audition_receipt_from_same_paid_trace(tmp_path, audition_receipt, outcome):
    saved, position, owner_path, prior, report = audition_receipt
    if outcome == 'foreign trace':
        owner_record = json.loads(owner_path.read_bytes())
        owner_record['trace_run'] = prior['run_id']
        owner_path.write_text(json.dumps(owner_record), encoding='utf-8')
    elif outcome == 'different policy':
        saved['algorithm'] = 'recommended'
    elif outcome == 'unconfirmed':
        saved['pending']['confirmed'] = False
    elif outcome == 'sending':
        saved['pending']['sending'] = 'card-confirm'
    elif outcome == 'missing confirm tap':
        saved['pending']['taps'].pop()
    elif outcome == 'wrong phase':
        saved['pending']['taps'][1]['phase'] = 'card-open'
    original = json.dumps(saved).encode()
    position.write_bytes(original)

    assert campaign_entry._owned_hajime_combat_deck_pending(tmp_path, position, prior, report) is (outcome == 'same run')
    assert position.read_bytes() == original


@pytest.mark.parametrize('stop, lesson, foreign_payment, expected', [
    ('cultivation_hajime_deck_panel_changed', True, False, True),
    ('cultivation_hajime_deck_control_changed', True, False, True),
    ('cultivation_exam_pending_receipt_unresolved', True, False, False),
    ('cultivation_hajime_deck_panel_changed', True, True, False),
    ('cultivation_hajime_deck_panel_changed', False, False, False),
])
def test_held_lesson_deck_requires_its_panel_stop_and_exact_paid_start(
        tmp_path, audition_receipt, stop, lesson, foreign_payment, expected):
    saved, position, owner_path, prior, report = audition_receipt
    saved['label'] = 'hajime-lesson-da-hard'
    saved['binding']['exam']['lesson'] = lesson
    prior['reason'] = stop
    report['starts']['hajime']['job_id'] = 500
    owner = json.loads(owner_path.read_bytes())
    owner['starts']['hajime']['job_id'] = 501 if foreign_payment else 500
    owner_path.write_text(json.dumps(owner), encoding='utf-8')
    original = json.dumps(saved).encode()
    position.write_bytes(original)

    assert campaign_entry._owned_hajime_combat_deck_pending(tmp_path, position, prior, report) is expected
    assert position.read_bytes() == original


@pytest.mark.parametrize('resume_exam, settled', [(False, False), (True, False), (True, True)])
def test_pending_checkpoint_survives_fallback_until_verified_settlement(
        monkeypatch, audition_receipt, resume_exam, settled):
    saved, position, _, _, report = audition_receipt
    original = json.dumps(saved).encode()
    position.write_bytes(original)
    calls = []
    result = ExamSettlement(1, 116615, None)

    def restore(label):
        calls.append(('restore', label))
        assert position.read_bytes() == original
        return settled

    def run(**_):
        calls.append(('run', saved['label']))
        assert settled and position.read_bytes() == original
        return result

    battle = SimpleNamespace(capture=object, restore_committed_exam=restore, run_cultivation=run)
    monkeypatch.setattr('agent.live_decision.live_core.device.open_exam_host', lambda *_, **__: (battle, None))
    monkeypatch.setitem(sys.modules, 'custom.action.live_decision',
                        SimpleNamespace(_ocr_live_score=None, _locate_live_self_rank=None))
    monkeypatch.setattr('agent.live_decision.live_core.maa_exam.run_maa_screen_exam',
                        lambda *_, **__: pytest.fail('An unresolved pending action reached the screen policy'))
    session = SimpleNamespace(state=SimpleNamespace(produce={}),
                              trace=SimpleNamespace(native_position=position, produce_run_id=saved['run']))
    play = exam_handoff.ExamHandoff(None, CultivationEntry(report['produce'], report['idol'], 43),
                                           saved['algorithm'], log=lambda _: None)
    runtime = SimpleNamespace(gkh_resume_exam=resume_exam)

    if settled:
        assert play(runtime, saved['label'], session, None) is result
        assert calls == [('restore', saved['label']), ('run', saved['label'])]
        assert not position.exists()
    else:
        with pytest.raises(ResumeBlocked, match='cultivation_exam_pending_receipt_unresolved'):
            play(runtime, saved['label'], session, None)
        assert calls == ([('restore', saved['label'])] if resume_exam else [])
        assert position.read_bytes() == original
