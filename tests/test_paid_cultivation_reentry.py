"""After return from the title, feed the real route handlers the first visible pages.

The save, screen, OCR, dispatch receipts and exam outcome are synthetic.
The resume flow, page dispatch and settlement handoff use production code.
"""

import json
from copy import deepcopy
from types import SimpleNamespace as Obj
from contextlib import contextmanager

import numpy as np
import pytest

from agent.route import hiro_cultivation as route
from agent.production.loop import pause_flag
from agent.production.vision import hif as hif_vision
from agent.production.vision import ocr, quick, scene, hajime, card_move
from agent.production.vision import pages as vision_pages
from agent.production.vision import classify as vision
from agent.production.produce import hif
from agent.production.runtime import nav, loop, frame, guard, finish
from agent.route.hiro_product import _trace_run
from agent.production.brain.state import ExamMemory
from agent.production.loop.session import Session
from agent.live_decision.hiro_runtime import hiro_binding
from agent.production.contracts.trace import TraceWriter
from agent.route.cultivation_dispatch import RouteReceipts
from agent.live_decision.live_core.device import DispatchReceipt


@pytest.fixture
def resume(tmp_path, monkeypatch):
    monkeypatch.setattr(pause_flag, 'ENABLED', False)
    monkeypatch.setattr(quick, 'commu_bar', lambda _: False)

    def run(mode, pages, *, pending=None, exam=None, prior_stage=None, prior_exam=None, produce_policy=None):
        from agent.route import hiro_hif, hiro_hif_exam
        from agent.live_decision.live_core.memory import ExamJournal

        produce = {'qualify': 'produce-007', 'main': 'produce-008', 'nia': 'produce-004', 'hajime': 'produce-003'}[mode]
        config = dict(produce=produce, idol='i_card-hski-3-018', exam_policies={mode: 'recommended'})
        prior = dict(config, trace_run='paid', starts={mode: dict(job_id=88, sdk_success=True, cost=20)},
                     ap_refills={mode: dict(job_id=72, sdk_success=True, count=1)}, route_pending=pending)
        report = dict(config, run_id='resumed')
        campaign = mode == 'main'
        report['trace_run'] = _trace_run(tmp_path, dict(pid=7), report, mode, True, full_hif=campaign,
                                         prior=(None, deepcopy(prior)))
        folder = tmp_path / report['trace_run']
        assert folder == tmp_path / 'paid'
        if prior_stage:
            (folder / mode).mkdir(parents=True)
            (folder / mode / 'next-exam.json').write_text(json.dumps(prior_stage), encoding='utf-8')
        if prior_exam:
            trace = route._Trace(folder / mode, mode, pytest.fail, None)
            trace.writer = TraceWriter(folder, mode)
            try:
                session = Session(trace, shoot=pytest.fail)
                session.state.exam_session.label = prior_exam
                session.record(session.observe(scene='EXAM', fields=False, img=np.zeros((1, 1, 3), np.uint8)))
                if pages[0][0] == 'EXAM_CARD_MOVE':
                    journal = ExamJournal(session, prior_exam, pytest.fail)
                    journal.save(ExamMemory(prior_exam))
            finally:
                trace.writer.close()

        events, taps, visited, played = [], [], [], []
        now, cursor = 0., 0
        steps = [('resume', {}), *pages, ('PRODUCE_END', {}), ('reward', {}), ('home', {})]
        images = [np.full((1280, 720, 3), 105 + i, np.uint8) for i in range(len(steps))]

        def page(image):
            return steps[int(image[0, 0, 0]) - 105]

        def read(image, region=None):
            name, fields = page(image)
            words = {'resume': [('プロデュース再開', 150), ('再開する', 1054)],
                     'idol': [('1.アイドル選択', 60), ('選抜試験メモリー', 90)],
                     'confirm': [('2.開始確認', 60), ('H.I.F本戦へ', 1090)],
                     'PRODUCE_END': [('MEMORY', 180), ('生成', 1130)],
                     'reward': [('獲得アイテム', 180), ('メモリー再生成チケット', 350), ('OK', 1100)]}
            if name == 'HIF_FINALS_RANKING':
                words[name] = [('タップして次へ' if fields.get('kind') == 'standings' else '次へ', 1010)]
            if name == 'TOWER_RANKING':
                return [ocr.Text('合格', ocr.Box(60, 130, 164, 174)), ocr.Text('次へ', ocr.Box(310, 1100, 410, 1150))]
            return [ocr.Text(word, ocr.Box(300, y - 10, 420, y + 10)) for word, y in words.get(name, ())]

        def find(f, key):
            name, _ = page(f.img)
            # This fixture advances its page cursor outside the handler. Within
            # the result loop the clicked Next fades before the title does.
            if name == 'HIF_EXAM_RESULT' and key == 'Common.ButtonNext' and taps and taps[-1][0] == name:
                return None
            if ((name == 'home' and key == 'Daily.ButtonHomeCurrent')
                    or (name == 'idol' and key == 'Produce.TextStepIndicator1')
                    or (name == 'unknown' and key == 'Produce.LogoHif')
                    or (name == 'PRODUCE_END' and key == 'InProduce.End.ButtonGenerate')
                    or (name == 'HIF_EXAM_RESULT' and key == 'Common.ButtonNext')):
                return Obj(rect=ocr.Box(300, 1120, 420, 1140))

        def tap(x, y):
            nonlocal cursor
            name = steps[cursor][0]
            assert name not in ('unknown', 'idol', 'confirm'), f'unexpected input after resume: {name} {(x, y)}'
            taps.append((name, x, y))
            device.last_dispatch = DispatchReceipt('succeeded', 1, 'post_click', (x, y), 100 + len(taps))
            if name in ('resume', 'PRODUCE_END', 'reward'):
                cursor += 1

        def sleep(seconds):
            nonlocal now
            now += seconds

        def classify(image):
            name, fields = page(image)
            name = {'idol': 'unknown', 'confirm': 'HIF_FINALS_START'}.get(name, name)
            return vision.PageHit(name, 'synthetic', fields=fields)

        device = Obj(name='offline', context=Obj(), produce_run_id=report['run_id'], last_dispatch=None,
                     screenshot=lambda: images[cursor], tap=tap)
        device.route_receipts = RouteReceipts(device, report, lambda: None)
        runtime = loop.Runtime(device, classify, interrupts=(), clock=lambda: now, sleep=sleep, rescue=False)
        step = runtime.step

        def observe():
            nonlocal cursor
            assert 1 <= cursor <= len(pages) + 1
            current = steps[cursor][0]
            visited.append(current)
            result = step()
            if current in ('unknown', 'idol', 'confirm'):
                pytest.fail(f'paid opening screen entered ordinary dispatch: {current} {result.kind}')
            if current != 'PRODUCE_END':
                cursor += 1
            return result

        @contextmanager
        def borrow(*args, **kwargs):
            with hiro_binding(runtime):
                yield runtime

        def play(rt, label, session, ended):
            nonlocal cursor
            assert rt is runtime and session.trace.dir == folder / mode
            assert rt.gkh_resume_exam
            assert label == exam and not played
            played.append(label)
            cursor += 1
            return Obj(rank=1, score=52000, failed=False)

        monkeypatch.setattr(route, 'hiro_maa_route', borrow)
        monkeypatch.setattr(hiro_hif, 'hiro_maa_route', borrow)
        monkeypatch.setattr(runtime, 'step', observe)
        monkeypatch.setattr(runtime, 'absorb', lambda error, *_: pytest.fail(repr(error)))
        monkeypatch.setattr(nav, 'find', find)
        monkeypatch.setattr(frame, 'screen_texts', read)
        monkeypatch.setattr(guard, 'screen_texts', read)
        monkeypatch.setattr(ocr, 'screen_texts', read)
        monkeypatch.setattr(hif, 'screen_texts', read)
        monkeypatch.setattr(vision_pages, 'classify_page', page)
        monkeypatch.setattr(card_move, 'is_card_move', lambda img: page(img)[0] == 'EXAM_CARD_MOVE')
        monkeypatch.setattr(scene, 'classify_current', lambda: Obj(scene='HIF_EXAM'))
        monkeypatch.setattr(hif_vision, 'is_finals_strip', lambda _: mode == 'main')
        monkeypatch.setattr(hif_vision, 'read_hif_exam', lambda img: page(img)[1])
        monkeypatch.setattr(hajime, 'exam_rank', lambda img: page(img)[1])
        monkeypatch.setattr(hiro_hif_exam, 'read_qualifier_result', lambda img: page(img)[1])
        monkeypatch.setattr(hif, '_acquire_overlay', lambda _: None)
        common = dict(skin='i_card-skin-hski-3-018', play_exam=play, log=events.append, trace_root=folder,
                      produce_policy=produce_policy)
        if campaign:
            code = hiro_hif.run_hiro_hif_campaign(device, lambda _: (), **common, enter=pytest.fail,
                                                  resume_qualifier=True, resume_segment=report['resume_segment'],
                                                  opening_submitted=lambda segment: segment in report['starts'])
        else:
            route.run_hiro_cultivation(device, lambda _: (), mode=mode, **common,
                                       difficulty={'nia': 'pro', 'hajime': 'master'}.get(mode),
                                       opening_submitted=lambda: mode in report['starts'], resume_saved=True, retry=False)
            code = 0
        assert report['starts'] == prior['starts'] and report['ap_refills'] == prior['ap_refills']
        assert taps.pop(0) == ('resume', 360, 1054)
        if code:
            assert code == 3 and not taps and not played
            assert not any(e['event'] == 'cultivation_segment_returned' for e in events)
            return next(e['reason'] for e in events if e['event'] == 'hiro_hif_segment_stopped')
        assert runtime.finished and cursor == len(steps) - 1
        assert [e['segment'] for e in events if e['event'] == 'cultivation_segment_returned'] == [mode]
        assert taps[-2:] == [('PRODUCE_END', 360, 1130), ('reward', 360, 1100)]
        return Obj(report=report, visits=visited, taps=taps[:-2], events=events, exams=played)

    return run


@pytest.mark.parametrize('with_advice', [False, True])
def test_same_offer_after_paid_resume_waits_for_the_claim_and_finishes(resume, with_advice):
    from agent.production.brain.external_produce import ProducePolicy

    policy = ProducePolicy(Obj(call=pytest.fail), {'SELECT_CARD'}) if with_advice else None
    offer = [['card-1', 1], ['card-2', 0], ['card-3', 1]]
    pending = dict(segment='main', page='SELECT_CARD', job_id=90, sdk_success=True, offer=offer)
    fields = dict(candidates=[dict(card_id=card_id, upgrade=up) for card_id, up in offer])
    result = resume('main', [('SELECT_CARD', fields)], pending=pending, produce_policy=policy)
    assert not result.taps and not result.exams and 'route_pending' not in result.report
    assert result.visits == ['SELECT_CARD', 'PRODUCE_END']


@pytest.mark.parametrize('phase', ['returned', 'advancing'])
def test_paid_qualifier_result_distinguishes_unconsumed_and_sent_next(resume, phase):
    pending = dict(segment='qualify', page='HIF_EXAM_RESULT', label='qualify-2', rank=1,
                   score=52000, failed=False, phase=phase)
    if phase == 'advancing':
        pending.update(job_id=91, sdk_success=True)
    fields = dict(exam=2, exam_no=2, passed=True, score=52000, rank=1)
    result = resume('qualify', [('HIF_EXAM_RESULT', fields)] * 2, pending=pending)
    assert result.taps == ([('HIF_EXAM_RESULT', 360, 1130)] if phase == 'returned' else [])
    assert not result.exams and 'route_pending' not in result.report


def test_paid_finals_before_and_after_round_go_to_the_matching_ranking(resume):
    start = dict(kind='standings', finals_round=2, rank=3, score=336933)
    end = dict(kind='final', finals_round=2, rank=1, score=905396, round_score=429707, outcome='優勝')
    result = resume('main', [('HIF_FINALS_RANKING', start), ('HIF_FINALS_RANKING', end)])
    assert result.taps == [('HIF_FINALS_RANKING', 360, 1010)] * 2
    assert not result.exams
    assert [(e['exam'], e['score'], e['round_score']) for e in result.events
            if e['event'] == 'finals_round_result'] == [('r2', 905396, 429707)]


@pytest.mark.parametrize('scene', ['HIF_EXAM', 'EXAM_CARD_MOVE'])
def test_paid_qualifier_exam_observes_the_visible_attempt_then_advances_once(resume, scene):
    fields = dict(exam=2, exam_no=2, passed=True, score=52000, rank=1)
    initial = (scene, dict(participants=64) if scene == 'HIF_EXAM' else {})
    result = resume('qualify', [initial, ('HIF_EXAM_RESULT', fields), ('HIF_EXAM_RESULT', fields)],
                    exam='qualify-2', prior_exam='qualify-2' if scene == 'EXAM_CARD_MOVE' else None)
    assert result.exams == ['qualify-2']
    assert result.taps == [('HIF_EXAM_RESULT', 360, 1130)]


@pytest.mark.parametrize('mode,stage,label', [
    ('hajime', None, 'hajime-final'),
    ('nia', 'mid1', 'nia-mid1#audition-2'),
    ('nia', 'mid2', 'nia-mid2#audition-2'),
    ('nia', 'final', 'nia-final#audition-2'),
])
def test_paid_results_only_credit_the_returned_stage_after_reentry(resume, mode, stage, label):
    if mode == 'hajime':
        pages = [('TOWER_RANKING', dict(rank=1, score=0, failed=False))]
        options = dict(prior_exam=label)
        expected = [('TOWER_RANKING', 360, 1125)]
    else:
        pages = [('NIA_AUDITION_SELECT', _nia_selected(stage)),
                 ('NIA_EXAM_RESULT', dict(rank=1, score=0, failed=False, next=[360, 1090]))]
        options = dict(prior_stage=dict(stage=stage, audition_number=2),
                       pending=dict(segment=mode, page='NIA_AUDITION_SELECT', job_id=92, sdk_success=True))
        expected = [('NIA_EXAM_RESULT', 360, 1090)]
    result = resume(mode, pages, **options)
    assert not result.exams and result.taps == expected
    assert [(e['label'], e['rank'], e['score']) for e in result.events
            if e['event'] == 'cultivation_exam_result'] == [(label, 1, 0)]


def _nia_selected(stage):
    return dict(stage=stage, start=(350, 940), expanded=True, chosen_need=2000, votes=3000,
                tiers=[dict(vote_need=2000, index=0, number=2, locked=False, center=(230, 400))])


def test_nia_same_visible_selection_starts_once_only_if_unsubmitted(resume):
    page = ('NIA_AUDITION_SELECT', _nia_selected('final'))
    result = resume('nia', [page, page, ('NIA_EXAM_RESULT', dict(rank=1, score=400, next=[360, 1090]))])
    assert result.taps == [('NIA_AUDITION_SELECT', 350, 940), ('NIA_EXAM_RESULT', 360, 1090)]
    assert [e['label'] for e in result.events if e['event'] == 'cultivation_exam_result'] == ['nia-final#audition-2']


def test_paid_allowance_is_not_itself_a_completed_cultivation(resume):
    result = resume('main', [('ALLOWANCE', {})])
    assert result.visits == ['ALLOWANCE', 'PRODUCE_END']
    assert result.taps == [('ALLOWANCE', *finish.BLANK_TAP)]
    assert not result.exams


@pytest.mark.parametrize('scene,reason', [('unknown', '剧本选择页'), ('idol', '本战开始已提交'), ('confirm', '本战开始已提交')])
def test_paid_route_cannot_treat_a_visible_selector_as_an_unpaid_opening(resume, scene, reason):
    result = resume('main', [(scene, {})])
    assert isinstance(result, str) and reason in result
