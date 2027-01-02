"""HIF admission, score and interval regressions with no game or controller."""

import json
import subprocess
from types import SimpleNamespace as Obj
from contextlib import nullcontext

import pytest

from agent.route import hif_exam, hif_campaign, cultivation_run
from agent.production.state import finals_context
from agent.production.vision import hif as vision
from agent.production.vision import ocr, pages, scene
from agent.production.produce import hif
from agent.production.runtime import loop, finish, opening
from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.live_core import finals
from agent.production.bench_bridge import hif_permil as rule
from agent.production.search.exam_env import audition_row
from agent.live_decision.live_core.timing import schedule_scope
from agent.live_decision.cultivation_maa_exam import CultivationEntry, load_native_tower, cultivation_master


def _runtime(tmp_path, mode='main', *, paid=False, resumed=False, play_exam=None):
    class Runtime:
        clock = staticmethod(lambda: 0.)
        sleep = staticmethod(lambda _: None)
        classify = None

    rt = Runtime()
    rt.gkh_resume_exam = resumed
    trace = cultivation_run._Trace(tmp_path, mode, lambda _: None, None)
    battle, core = cultivation_run._new_runtime(
        rt, trace, mode=mode, difficulty=None, skin='i_card-skin-hski-3-017', main_attr='Vi', play_exam=play_exam,
        fallback=None, log=lambda _: None, retry=True, reward_policy='hiro', opening_submitted=lambda: paid)
    return rt, core, battle


@pytest.mark.parametrize('paid,resumed,recorded,npc,own,expected', [
    (True, False, False, 2, 1, 'r1'),  # 303,269 originally read as 503,269.
    (False, False, False, 2, 1, 'r2'),
    (True, False, False, 2, None, 'r2'),
    (True, False, True, 1, 1, 'r2'),
    (True, True, False, 2, 1, 'r2'),
    (True, True, False, None, None, 'r2'),
])
def test_paid_opening_resolves_rival_only_on_same_fresh_frame(
        tmp_path, monkeypatch, paid, resumed, recorded, npc, own, expected):
    monkeypatch.delenv('GKH_HIF_RESUME_CLI', raising=False)
    rt, core, _ = _runtime(tmp_path, paid=paid, resumed=resumed)
    rt.session.trace.r1_recorded = recorded
    image, checked = object(), []
    monkeypatch.setattr(scene, 'classify_current', lambda: Obj(scene='HIF_EXAM'))
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: image))
    # Misuzu's archived R2 checkpoint has 12 total turns, nine remaining and
    # 12,976 points. A resumed position must not use the nine-turn R1 shortcut.
    monkeypatch.setattr(vision, 'read_hif_exam',
                        lambda _: dict(remaining_turns=9, finals_round=npc, my_score=12976 if resumed else None))
    monkeypatch.setattr(vision, 'is_final_exam', lambda frame: frame is image)
    monkeypatch.setattr(hif_exam, 'finals_opening_round', lambda frame: checked.append(frame) or own)
    assert core._battle_label(None) == expected
    assert core.exam_count == 1
    assert checked == ([image] if paid and not resumed and not recorded else [])


def test_two_sessions_can_admit_an_exam_and_a_lesson_without_sharing_counts(monkeypatch):
    class Segment:
        scenario = 'main'
        exam_count = lesson_count = 0

        def _r1_done_in_trace(self):
            return self.previous

        def _settle_exam_scene(self, scene):
            return scene

    first, other = Segment(), Segment()
    first.previous, other.previous = True, False
    monkeypatch.setattr(scene, 'classify_current', lambda: Obj(scene='LESSON'))
    assert hif_exam.hif_battle_label(first, Obj(), opening_submitted=None) == 'r2'
    assert hif_exam.hif_battle_label(other, Obj(), opening_submitted=None) == 'lesson-1'
    assert (first.exam_count, first.lesson_count, other.exam_count, other.lesson_count) == (1, 0, 0, 1)
    assert vars(Segment).keys().isdisjoint({'exams_done', 'lessons_done'})


@pytest.mark.parametrize('cli,transition', [(False, False), (True, False), (False, True)])
def test_historical_start_and_zero_at_nine_do_not_relabel_round_two(monkeypatch, tmp_path, cli, transition):
    monkeypatch.setenv('GKH_HIF_RESUME_CLI', '1' if cli else '0')
    rt, core, _ = _runtime(tmp_path, paid=True, resumed=not transition)
    rt.gkh_hif_resumed_segment = transition
    monkeypatch.setattr(scene, 'classify_current', lambda: Obj(scene='HIF_EXAM'))
    monkeypatch.setattr(hif, 'device', Obj(screenshot=object))
    monkeypatch.setattr(vision, 'read_hif_exam',
                        lambda _: dict(remaining_turns=9, finals_round=2, my_score=0))
    monkeypatch.setattr(hif_exam, 'finals_opening_round', lambda _: pytest.fail('used prior charge as new'))
    assert core._battle_label(None) == 'r2'


def test_resume_only_reads_this_traces_actual_first_round(tmp_path):
    trace = Obj(dir=tmp_path / 'main', r1_recorded=False)
    trace.dir.mkdir()
    first = dict(page=dict(name='HIF_FINALS_RANKING'), fields=dict(kind='round_result', round_result=1))
    second = {**first, 'fields': dict(kind='round_result', round_result=2)}
    (tmp_path / 'steps.jsonl').write_text(json.dumps(dict(observation=first)))
    records = trace.dir / 'steps.jsonl'
    records.write_text(json.dumps(dict(observation=second, state=dict(last=first))) + '\n')
    assert not finals.first_round_recorded(trace)
    with records.open('a') as fp:
        fp.write(json.dumps(dict(observation={}, observations_before=[first]), separators=(',', ':')) + '\n')
    assert finals.first_round_recorded(trace)
    assert trace.r1_recorded


def test_qualifier_numbers_retry_and_result_reentry(tmp_path, monkeypatch):
    def play(rt, label, session, ended):
        assert label == 'qualify-2'
        session.state.exam_session.label = label
        return ExamSettlement(33, 4800, 4700, failed=True)

    rt, core, battle = _runtime(tmp_path, 'qualify', play_exam=play)
    image = object()
    monkeypatch.setattr(scene, 'classify_current', lambda: Obj(scene='HIF_EXAM'))
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: image))
    monkeypatch.setattr(vision, 'is_finals_strip', lambda _: False)
    sizes = iter([128, 64, 64, 32])
    monkeypatch.setattr(vision, 'read_hif_exam', lambda _: dict(participants=next(sizes)))
    assert [core._battle_label(None) for _ in range(2)] == ['qualify-1', 'qualify-2']
    battle('qualify-2', None)
    calls = []

    def retry(self, label, *, is_result):
        assert is_result(image)
        calls.append(label)
        return True

    monkeypatch.setattr(hif.HifCore, '_retry_if_failed', retry)
    result = dict(exam_no=3, rank=33, score=4800, passed=False)
    monkeypatch.setattr(vision, 'is_hif_result', lambda _: True)
    monkeypatch.setattr(vision, 'read_hif_result', lambda _: result)
    handler = rt.handlers['HIF_EXAM_RESULT']
    frame, hit = Obj(img=image), Obj(name='HIF_EXAM_RESULT', fields={})
    assert handler(rt, frame, hit) is loop.STAY
    assert calls == []
    result['exam_no'] = 2
    assert handler(rt, frame, hit) is loop.DONE
    assert handler(rt, frame, hit) is loop.STAY
    assert calls == ['qualify-2']
    assert [core._battle_label(None) for _ in range(2)] == ['qualify-2', 'qualify-3']


@pytest.mark.parametrize('passed,score,valid', [(False, 0, True), (False, None, True),
                                                (True, None, False), (None, 178, False), (True, 916, True)])
def test_qualifier_preserves_score_and_actual_exam(monkeypatch, passed, score, valid):
    monkeypatch.setattr(vision, 'is_hif_result', lambda _: True)
    monkeypatch.setattr(vision, 'read_hif_result', lambda _: dict(exam_no=3, passed=passed, rank=2, score=score))
    host = object.__new__(hif_exam.HifMaaExam)
    host.label, host.ocr, host.result_exam = 'qualify-2', lambda _: (), None
    assert host.read_result_page(None) == (dict(rank=2, score=score, failed=not passed) if valid else None)
    assert host.result_exam == ('qualify-3' if valid else None)


@pytest.mark.parametrize('label,turns,model_step', [
    ('qualify-1', 10, 'AUDITION_MID1'), ('qualify-2', 12, 'AUDITION_MID2'),
    ('qualify-3', 12, 'AUDITION_FINAL'), ('r1', 9, 'AUDITION_MID1'), ('r2', 12, 'AUDITION_MID2'),
])
def test_five_stages_reach_actual_master_and_model(label, turns, model_step):
    host = object.__new__(hif_exam.HifMaaExam)
    host.label = label
    produce, stage = finals.HIF_STAGES[label]
    host.entry = CultivationEntry(produce, 'i_card-shro-3-018', 42, (700, 800, 900), round_key=stage)
    exam, bonus, row = host.bind_audition_opening(None, turns, cultivation_master(), load_native_tower()[1],
                                                 audition_row)
    assert (exam['produce'], exam['step'], row['produceId']) == (produce, model_step, produce)
    assert row['stepType'] == 'ProduceStepType_Audition' + {'mid1': 'Mid1', 'mid2': 'Mid2', 'final': 'Final'}[stage]
    assert all(x > 0 for x in bonus) and host.multiplier_sources == ('base',) * 3


@pytest.mark.parametrize('stage,profile,version', [
    ('qualify-1', 'uinet-1.1', 1), ('qualify-2', 'uinet-2.1', 2),
    ('r1', 'hif-gkms-uinet21-trial-v1', 2), ('r2', 'uinet-2.1', 2),
])
def test_native_hif_strategy_receives_the_confirmed_customization(monkeypatch, stage, profile, version):
    from agent.live_decision import hif_gkms_runtime
    from agent.live_decision.live_core import maa_exam
    from agent.live_decision.idol_road_maa import TowerScreen
    from agent.live_decision.idol_road_runtime import TowerFrame
    from agent.live_decision.high_score.contracts import PlanType

    host = object.__new__(hif_exam.HifMaaExam)
    produce, phase = finals.HIF_STAGES[stage]
    host.label, host.algorithm = stage, profile
    host.entry = CultivationEntry(produce, 'i_card-kcna-3-014', 46, round_key=phase)
    host._art, host.opening_item_uses, host.observed_item_uses = lambda: None, dict, dict
    host.capture = host.click = pytest.fail
    host.lesson, host.item_uses, host.timeline, host.observed_types = None, {}, {}, []
    host.unplayable_drinks, host.rust_stage = set(), None
    host.configure_resources(None, PlanType.SENSE, 10, (3470, 5920, 4190), None)
    forms = {cid: form for form, ids in host.native_rules.cards.items() for cid in ids}
    form = ('p_card-01-men-3_006', 1)
    card, = host.native_rules.cards[form]
    marks = {'p_card_custom-070-g_effect-block_add-9': 1}
    host.deck_ids = (card, '1', '3', '5')
    rows = [dict(card_id=forms[cid][0], upgrade=forms[cid][1], customize=marks if cid == card else {})
            for cid in host.deck_ids]
    host.session = Obj(state=Obj(produce=dict(deck=rows, deck_size=len(rows)), pending_review=set()))
    frame = TowerFrame('opening', 10, 'vocal', 0, 46, 0, ('1', card, '3'), (), (0, 1, 2))
    host.live_screen = TowerScreen(frame, (), None, {})
    views = []

    def decide(view):
        views.append(view)
        return dict(action=view['legal'][0], probs=[1.] + [0.] * (len(view['legal']) - 1))

    def run(battle, box, legal, **_):
        options = legal(box.request)
        assert len(options) > 1 and box.choose(box.request, options) in options

    monkeypatch.setattr(maa_exam, 'run_maa_exam', run)
    monkeypatch.setattr(hif_gkms_runtime, 'load_model' if version == 1 else 'load_uinet21',
                        lambda **kw: Obj(decide=decide, version=version))
    host.run_live_exam(exam_label=stage, exam=dict(produce=produce, step='AUDITION_MID1', plan=2,
                                                  idol=host.entry.idol, crit=[250, 300, 200]))
    view, = views
    assert view['v'] == f'uiobs.v{version}'
    assert view['hand'][1]['id'] == form[0] and view['hand'][1].get('c') == [list(item) for item in marks.items()]
    assert all('c' not in row for row in (view['hand'][0], view['hand'][2], *view['deck']))
    assert host.native_session.unread_formation_cards == 0


def test_schedule_rebinds_qualifier_without_reusing_previous_briefing():
    host = object.__new__(hif_exam.HifMaaExam)
    host.entry = CultivationEntry('produce-007', 'i_card-shro-3-018', 42, (700, 800, 900), round_key='mid2')
    host.label, host.log = 'qualify-2', lambda _: None
    exam_session = Obj(label=host.label, brief_exam_no=2, brief_permil={'Vi': 99999})
    host.session = Obj(state=Obj(exam={}, sources={}, seq=3, exam_session=exam_session))
    with schedule_scope() as probed:
        host.apply_opening_schedule(dict(current_turn=1, pass_text='16位以上で選抜試験３突破',
                                         permil={'Da': 8300}, turn_types=['Da', None, 'Vi']))
        assert host.label == exam_session.label == 'qualify-3'
        assert host.entry.round_key == 'final' and probed == {'qualify-3'}
        assert host.timeline[3].attribute == 'visual'
    _, bonus, _ = host.bind_audition_opening(None, 12, cultivation_master(), load_native_tower()[1],
                                             audition_row)
    assert bonus[1] == 8300 and bonus[2] != 99999
    assert host.multiplier_sources == ('base', 'schedule', 'base')


@pytest.mark.parametrize('text,expected,percent', [('ビジュアル3515％', 'visual', 35150),
                                                   ('ベジュアル3515', 'visual', None),
                                                   ('ダンス', 'dance', None)])
def test_hif_visible_attribute_and_percent_share_one_read(monkeypatch, text, expected, percent):
    import numpy as np

    from agent.live_decision.live_core import hud

    host = object.__new__(hif_exam.HifMaaExam)
    calls, readings = [], []
    monkeypatch.setattr(vision, 'ocr', lambda crop: calls.append(crop.shape) or [(text, 1.0)])
    monkeypatch.setattr(hud, 'note_multiplier', lambda host, img, reading: readings.append(reading))
    assert host._audition_attribute(np.zeros((1280, 720, 3), dtype=np.uint8)) == expected
    assert readings == [percent] and len(calls) == 1


@pytest.mark.parametrize('stage', finals.HIF_STAGES)
@pytest.mark.parametrize('attr,name,pct', [
    ('vocal', 'ボーカル', 1575), ('dance', 'ダンス', 891), ('visual', 'ビジュアル', 1125),
])
def test_native_hif_first_deal_uses_the_displayed_attribute_not_the_base(monkeypatch, stage, attr, name, pct):
    import numpy as np

    from agent.live_decision.live_core import hud, cultivation
    from agent.live_decision.idol_road_maa import TowerScreen
    from agent.live_decision.idol_road_runtime import TowerFrame

    base = (3080, 1770, 2390)
    i = ('vocal', 'dance', 'visual').index(attr)
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    battle = object.__new__(hif_exam.HifMaaExam)
    battle.label, battle.sequence, battle.lesson = stage, 7, None
    battle.entry, battle.timeline, battle.algorithm = Obj(), {}, 'uinet-2.1'
    battle.log = lambda _: None
    battle.session = Obj(state=Obj(produce={'star': 180}))
    battle.loadout = Obj(overview=Obj(multiplier_permils=base))
    battle._base_multipliers = battle.multipliers = base
    battle.multiplier_sources = ('base',) * 3
    indications = []
    monkeypatch.setattr(vision, 'ocr', lambda _: [(name, .99), (f'{pct}％', .99)])
    monkeypatch.setattr(vision.digits, 'read_dddd', lambda *_: None)

    def read(img, _):
        assert img is image
        frame = TowerFrame(battle.frame_id, 6, battle._audition_attribute(img), 0, 32, 6, ('1',), (), (0,))
        return TowerScreen(frame, (), None, {})

    def recognize_line(pixels, params):
        indications.append(params)
        return [Obj(text=str(pct), box=(0, 0, 70, 20), score=.999)]

    battle._read_live = read
    with ocr.bind_ocr(pytest.fail, read_line=recognize_line):
        screen = hud.observe_hud(battle, image, None)
    assert indications == [{'only_rec': True}]
    memory = Obj(attr_permil={})
    cultivation.sync_audition_rates(battle, screen, memory=memory)
    assert battle.multipliers == battle.loadout.overview.multiplier_permils
    assert battle.multipliers[i] == 10 * pct and battle.multiplier_sources[i] == 'hud'
    assert set(battle.multiplier_sources) == {'hud', 'estimate'}
    assert memory.attr_permil == {finals.ATTRS[i]: 10 * pct}
    assert battle.session.state.produce == {'star': 180}


@pytest.mark.parametrize('printed,digits,expected', [
    ('1575%', '1575', 1575), ('575%', '1575', None), ('1575%', '575', None),
    ('1575%', '', None), ('1575', '1575', 1575),
])
def test_same_frame_numeric_vote_does_not_reuse_another_exam(monkeypatch, printed, digits, expected):
    import numpy as np

    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    monkeypatch.setattr(vision.digits, 'read_dddd', lambda *_: None)
    line = lambda p, kw: [Obj(text=digits, box=(0, 0, 60, 32), score=.99)] if digits else ()
    with ocr.bind_ocr(lambda _: (), read_line=line):
        pct = vision._parse_attr('ボーカル' + printed)['multiplier_pct']
        got, votes = vision._vote_multiplier(image, pct, None, 'vocal')
        assert got == expected and votes == [pct, int(digits) if digits else None]


@pytest.mark.parametrize('star,carry', [(600, False), (1200, True)])
def test_observed_values_and_exact_account_correction(star, carry):
    base = (10000, 9300, 8100)
    actual = tuple(rule.effective(x, 420, rule.star_bonus('r1', star)) for x in base)
    state = Obj(exam_session=Obj(brief_permil={'Vo': actual[0], 'Da': 10}))
    observed, sources = finals.observed_multipliers('r1', state, dict(permil={'Da': actual[1]}))
    produce = dict(star=star, audition_bonus_permil=500)
    resolved, origins, correction = finals.resolve_multipliers('r1', produce, base, observed, sources)
    assert resolved == actual and correction == 420
    assert origins == ('briefing', 'schedule', 'derived')
    assert produce['audition_bonus_permil'] == (420 if carry else 500)


@pytest.mark.parametrize('label', ['r1', 'r2'])
def test_hif_reopen_preserves_own_briefing_before_first_native_position(tmp_path, label):
    active = Obj(label=label, brief_permil={'Da': 20200}, brief_exam_no=None)
    session = Obj(trace=Obj(dir=tmp_path, mode='main'), state=Obj(exam_session=active))
    saved = dict(label=label, turn=0, last_remaining=None, brief_exam_no=None,
                 brief_permil=dict(Vo=27130, Da=20480, Vi=45200))
    row = dict(observation=dict(page=dict(name='EXAM')), state=dict(exam_session=saved))
    path = tmp_path / 'steps.jsonl'
    path.write_text(json.dumps(row), encoding='utf8')
    host = object.__new__(hif_exam.HifMaaExam)
    host.session, host.label = session, label
    host._visible_opening, host.capture = lambda image: True, object
    assert host.can_resume_opening()
    rates, sources = finals.observed_multipliers(label, session.state, {'permil': {'Vi': 45300}})
    assert rates == dict(Vo=27130, Da=20200, Vi=45300)
    assert sources == dict(Vo='briefing', Da='briefing', Vi='schedule')
    active.brief_permil = None
    for update in (dict(label='r2' if label == 'r1' else 'r1'), dict(turn=1), dict(brief_exam_no=1)):
        path.write_text(json.dumps(dict(row, state=dict(exam_session=saved | update))), encoding='utf8')
        assert host.can_resume_opening()
        assert active.brief_permil is None
    path.write_text(json.dumps(row) + '\n' + json.dumps(dict(row, observation=dict(page=dict(name='HIF_EXAM')))),
                    encoding='utf8')
    assert host.can_resume_opening()
    assert active.brief_permil is None


def test_qualifier_observation_estimates_are_not_a_second_account_reading():
    from agent.live_decision.live_core import cultivation

    base = (3080, 1770, 2390)
    produce = {'star': 180}
    host = Obj(label='qualify-1', session=Obj(state=Obj(produce=produce)))
    observed = {'Vo': 15750}
    estimated, origins = cultivation._project_rates(host, base, observed, {'Vo': 'hud'})
    assert estimated == (15750, 7970, 10760)
    assert origins == ('hud', 'estimate', 'estimate') and produce == {'star': 180}
    observed['Da'] = rule.effective(1770, 704, rule.S_MAX)
    verified, sources = cultivation._project_rates(host, base, observed, dict.fromkeys(observed, 'hud'))
    assert verified == tuple(rule.effective(rate, 704, rule.S_MAX) for rate in base)
    assert sources == ('hud', 'hud', 'derived') and produce['audition_bonus_permil'] == 704


@pytest.mark.parametrize('produce,observed', [({}, {}), ({'star': 1200}, {'Vo': 31990}),
                                               ({'star': 1200}, {'Vo': 31990, 'Da': 7000})])
def test_unknown_or_conflicting_factors_never_guess_an_account(produce, observed):
    values, _, correction = finals.resolve_multipliers('r1', produce, (9000, 9300, 8100), observed,
                                                       dict.fromkeys(observed, 'schedule'))
    assert values[2] == 8100 and correction is None and 'audition_bonus_permil' not in produce
    for index, key in enumerate(finals.ATTRS):
        if key in observed:
            assert values[index] == observed[key]


def test_recovered_position_keeps_limit_and_multipliers(monkeypatch):
    host = object.__new__(hif_exam.HifMaaExam)
    host.label, host.algorithm = 'r1', 'uinet-2.1'
    host.entry = CultivationEntry('produce-008', 'i_card-hski-3-017', 56, round_key='mid1')
    host.opening_bonus = (30020, 18630, 32990)
    host.recovered_position = {'position': {'native': '{"limit_turn":9}'}}
    exam, bonus, _ = host.bind_audition_opening(None, 8, cultivation_master(), load_native_tower()[1],
                                                audition_row)
    assert exam['step'] == 'AUDITION_MID1' and bonus == host.opening_bonus
    bound = []
    monkeypatch.setattr(hif_exam.CultivationMaaExam, 'configure_resources',
                        lambda self, image, plan, turns, bonus, stage: bound.append(turns))
    host.configure_resources(object(), None, 8, bonus, None)
    assert bound == [9] and host.multiplier_sources == ('checkpoint',) * 3


@pytest.mark.parametrize('end,expected', [('retry', 0), ('eliminated', 3), ('memory-unread', 0), ('home', 0)])
def test_campaign_chains_only_from_the_finals_page(monkeypatch, end, expected):
    calls, events = [], []
    selected = (2222, 837, 1591)
    # The campaign no longer loads the standalone tool. Forbid any external process here.
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **kw: pytest.fail('standalone CLI took over'))
    from agent.production.vision.ocr import Box

    waits, frames = [], []
    rows = [Obj(text=str(n), rect=Box(x-18, 482, x+18, 502)) for n, x in zip(selected, (400, 525, 640))]
    page = Obj(img=None, texts=rows[:-1] if end == 'memory-unread' else rows)

    def shot():
        frames.append(1)
        return page if end != 'home' and waits else None

    runtime = Obj(screen=Obj(shot=shot), clock=lambda: sum(waits), sleep=waits.append)
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(runtime))
    monkeypatch.setattr(hif_campaign, '_read_qualifier_memory', lambda *_: pytest.fail('multi-frame probe'))
    monkeypatch.setattr(opening, 'on_finals_page', lambda frame: frame is page)
    monkeypatch.setattr(opening, 'on_finals_step1', lambda _: False)

    def run(*_, mode, enter, play_exam, log, **kwargs):
        enter(None)
        session = Obj(state=Obj(pending_review=[], produce={}), trace=Obj(mode=mode, seq=4))
        for label in (('qualify-1', 'qualify-2', 'qualify-3') if mode == 'qualify' else ('r1', 'r2')):
            play_exam(None, label, session, None)
            if label == 'qualify-3':
                log(dict(event='cultivation_exam_result', label=label, score=20876, failed=True))
                if end == 'eliminated':
                    log(dict(event='exam_failed', exam=label))
                    return
                log(dict(event='exam_retry', exam=label))
                play_exam(None, label, session, None)
            if label == 'r1':
                calls.append('interval')

    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', run)
    monkeypatch.setattr(hif_exam, 'ExamHandoff',
                        lambda context, entry, policy, **kw: lambda rt, label, *args: calls.append((label, policy)))
    play = hif_exam.play_hif_exam(None, 'idol', log=events.append, qualifier_policy='recommended')
    result = hif_campaign.run_hif_campaign(None, None, skin='skin', log=events.append, play_exam=play,
                                             enter=lambda rt, mode, memory: calls.append((mode, memory)))
    assert result == expected
    stages = [('qualify', ()), *((f'qualify-{i}', 'recommended') for i in range(1, 4))]
    if end != 'eliminated':
        stages.append(('qualify-3', 'recommended'))
    if end in ('retry', 'memory-unread'):
        stats = selected if end == 'retry' else None
        assert [e['memory'] for e in events if e['event'] == 'hiro_hif_selected_qualifier_memory'] == [stats]
        stages += [('main', ()), ('r1', 'uinet-2.1'), 'interval', ('r2', 'uinet-2.1')]
        assert waits == [.5] and len(frames) == 2
    elif end == 'home':
        assert waits == [.5] * 12 and events[-1] == dict(event='hiro_hif_finals_skipped', reason='not_on_finals_page')
    else:
        assert not frames
    assert calls == stages


@pytest.mark.parametrize('paid,expected', [(False, 'qualify'), (True, 'main')])
def test_hif_live_qualifier_replaces_only_an_unpaid_route_guess(tmp_path, monkeypatch, paid, expected):
    import numpy as np

    image = np.full((1280, 720, 3), 90, np.uint8)
    image[10:30, 222:249] = (0, 135, 220)
    image[20:130, 675:695] = 10
    monkeypatch.setattr(vision, '_match_white', lambda *_: (.942, (353, 58)))
    assert not vision.six_strip_right(image) and not vision.is_finals_strip(image)
    rt = Obj(screen=Obj(shot=lambda: Obj(img=image)), classify=lambda _: Obj(name='HIF_EXAM'))
    (tmp_path / 'qualify').mkdir()
    (tmp_path / 'qualify/native-exam.json').write_text(json.dumps({'label': 'qualify-1'}), encoding='utf-8')
    calls = []
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(rt))
    monkeypatch.setattr(opening, 'on_finals_page', lambda _: False)
    monkeypatch.setattr(hif_campaign, '_resume_entry', lambda *_: None)
    monkeypatch.setattr(hif_campaign, '_chained_finals_page', lambda _: None)
    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', lambda *_, **kwargs: calls.append(kwargs))
    events = []
    hif_campaign.run_hif_campaign(None, None, skin='skin', log=events.append, play_exam=None,
                                    enter=lambda *_: pytest.fail('second charge'), trace_root=tmp_path,
                                    opening_submitted=lambda mode: mode == 'qualify' or paid,
                                    resume_qualifier=True, resume_segment='main')
    assert [entry['mode'] for entry in calls] == [expected]
    assert calls[0]['resume_saved'] and calls[0]['enter'] is None
    assert [e['segment'] for e in events if e['event'] == 'hiro_hif_resume_segment'] == [expected]


def test_resume_interval_never_reenters_opening_or_probes_old_memory(monkeypatch):
    frame = Obj(img=object())
    rt = Obj(screen=Obj(shot=lambda: frame), classify=lambda _: Obj(name='HIF_ROUND_INTERVAL'))
    calls = []
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(rt))
    monkeypatch.setattr(opening, 'on_finals_page', lambda _: False)
    monkeypatch.setattr(hif_campaign, '_read_qualifier_memory', lambda *_: pytest.fail('unexpected old memory read'))
    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', lambda *_, **kwargs: calls.append(kwargs))
    status = hif_campaign.run_hif_campaign(None, None, skin='skin', log=lambda _: None, play_exam=None,
                                             enter=None, opening_submitted=lambda mode: mode == 'main',
                                             resume_qualifier=True, standalone_memory=(111, 222, 333))
    assert status == 0 and len(calls) == 1
    assert calls[0]['mode'] == 'main' and calls[0]['resume_saved'] and calls[0]['enter'] is None


@pytest.mark.parametrize('page', ['HIF_EXAM', 'HIF_ROUND_INTERVAL', 'HIF_FINALS_RANKING'])
def test_qualifier_only_resume_cannot_play_visible_finals(tmp_path, monkeypatch, page):
    calls = []
    rt, core, _ = _runtime(tmp_path, 'qualify', resumed=True, play_exam=lambda *_: calls.append('played'))
    frame = Obj(img=object())
    rt.screen = Obj(frame=frame)
    monkeypatch.setattr(scene, 'classify_current', lambda: Obj(scene='HIF_EXAM'))
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: frame.img))
    monkeypatch.setattr(vision, 'is_finals_strip', lambda _: True)
    with pytest.raises(loop.ResumeBlocked, match='场次不符'):
        rt.handlers[page](rt, frame, Obj(name=page, fields={}))
    assert not calls and core.scenario == 'qualify' and core.exam_count == 0


@pytest.mark.parametrize('mode,label', [('qualify', 'r1'), ('qualify', 'r2'), ('main', 'qualify-2')])
def test_saved_label_cannot_bypass_segment_ownership(monkeypatch, mode, label):
    monkeypatch.setattr(hif_exam, 'ExamHandoff',
                        lambda *args, **kwargs: lambda *_: pytest.fail('wrong segment dispatched'))
    dispatch = hif_exam.play_hif_exam(None, 'idol', log=lambda _: pytest.fail('wrong exam admitted'))
    with pytest.raises(loop.ResumeBlocked, match='场次不符') as blocked:
        dispatch(None, label, Obj(trace=Obj(mode=mode)), None)
    assert not hasattr(blocked.value, 'hif_finals_scene')


@pytest.mark.parametrize('pending', [None, 'route', 'native'])
def test_full_resume_late_finals_strip_rebinds_only_a_clear_save(tmp_path, monkeypatch, pending):
    rt = Obj(screen=Obj(shot=lambda: Obj(img=object())), classify=lambda _: Obj(name='unknown'))
    device = Obj(route_receipts=Obj(pending={'segment': 'qualify'} if pending == 'route' else None))
    if pending == 'native':
        (tmp_path / 'qualify').mkdir()
        (tmp_path / 'qualify/native-exam.json').write_text('{"pending":{"job":3}}')
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(rt))
    monkeypatch.setattr(hif_campaign, '_resume_entry', lambda *_: None)
    monkeypatch.setattr(opening, 'on_finals_page', lambda _: False)
    monkeypatch.setattr(hif_campaign, '_read_qualifier_memory', lambda *_: pytest.fail('memory probe on existing save'))
    segments, events = [], []

    def run(*args, mode, enter, entered_save, resume_saved, **kwargs):
        assert enter is None and resume_saved
        segments.append((mode, entered_save))
        if mode == 'qualify':
            hif_exam.require_hif_segment(mode, 'main', scene='HIF_EXAM')

    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', run)
    result = hif_campaign.run_hif_campaign(device, None, skin='skin', log=events.append,
        enter=lambda *_: pytest.fail('second AP start'), play_exam=None, resume_qualifier=True, trace_root=tmp_path)
    assert result == (3 if pending else 0)
    assert segments == ([('qualify', False)] if pending else [('qualify', False), ('main', True)])
    assert [event['segment'] for event in events if event['event'] == 'hiro_hif_resume_segment'] == (
        [] if pending else ['main'])


@pytest.mark.parametrize('with_advice', [False, True])
@pytest.mark.parametrize('segment,segments', [('main', ['main']), ('qualify', ['qualify']),
                                               (None, ['qualify', 'main'])])
def test_product_selection_preserves_starts_and_budget(monkeypatch, tmp_path, segment, segments, with_advice):
    from concurrent.futures import ThreadPoolExecutor

    from agent.route import bootstrap, campaign_entry
    from agent.production.devices.active import MAA_SESSION_OWNER
    from agent.production.brain.external_produce import ProducePolicy

    advice = ProducePolicy(Obj(call=pytest.fail), {'STUDY'}) if with_advice else None
    monkeypatch.delenv('GKH_HIF_RESUME_CLI', raising=False)
    nodes = {
        'ProduceChooseIdol': {'recognition': {'param': {'custom_recognition_param':
            {'idol_name': '篠澤広', 'song_name': 'ガラクタロード'}}}},
        'ProduceHifQualifierBattleSettings': {'attach': {'algorithm': 'recommended'}},
        'ProduceHiroHifFinalsSettings': {'attach': {'battle_policy': 'uinet-2.1'}},
        'ProduceHifMainAttributeSettings': {'attach': {'attribute': 'Vi'}},
    }
    task = Obj(entry='Produce', status=Obj(running=True), task_id=30)
    argv = Obj(task_detail=task, node_name='ProduceHiroCampaignEntry', custom_action_name='ProduceRunHiroCampaign')
    controller = Obj(info={'hwnd': 123}, set_screenshot_target_long_side=lambda width: width == 1280)
    context = Obj(get_node_data=nodes.get, tasker=Obj(controller=controller, stopping=False),
                  get_task_job=lambda: Obj(job_id=30, status=task.status))
    endpoint = dict(game=dict(pid=10, created_at_100ns=20), maa=dict(created_at_100ns=24))
    monkeypatch.setattr(bootstrap, '_product_paths', lambda: (tmp_path / 'hif.json', tmp_path, None))
    monkeypatch.setattr(bootstrap, '_endpoint', lambda *_, **kw: endpoint)
    monkeypatch.setattr(bootstrap, '_instance_endpoint', lambda value: value)
    landing = Obj()
    # The next observation can miss the header. Neither the host nor the
    # native opening may then turn a chained finals into a trip from home.
    monkeypatch.setattr(opening, 'on_finals_page', lambda frame: frame is landing)
    homes = []
    monkeypatch.setattr(finish, 'finish_produce_end', lambda *args, **kw: homes.append('home'))
    monkeypatch.setattr(opening, 'enter_produce', lambda *a, **kw: pytest.fail('second opening from home'))
    rt = Obj(screen=Obj(shot=lambda: landing), clock=lambda: 0.)
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(rt))
    monkeypatch.setattr(opening, 'on_finals_step1', lambda _: False)
    monkeypatch.setattr(hif_campaign, '_memory_columns', lambda *_: (2222, 837, 1591))
    monkeypatch.setattr(hif_exam, 'ExamHandoff', lambda *args, **kw: None)
    calls = []

    def start(self, rt, mode, *, memory, **kwargs):
        calls.append((mode, memory))
        if segment is None and mode == 'main':
            assert opening._hif(rt, mode, None, None) is None
        assert not self.refill and set(self.costs) == set(segments)
        self.starts[mode] = dict(cost=self.costs[mode])
        self.persist(self.starts)

    def can_claim():
        if not MAA_SESSION_OWNER.acquire(blocking=False):
            return False
        MAA_SESSION_OWNER.release()
        return True

    has, reader, cache = pages._has, pages.read_finals_ranking_page, pages._last

    def run(device, ocr, *, enter, **kwargs):
        assert kwargs.get('produce_policy') is advice
        assert not pool.submit(can_claim).result()
        assert pages._has is has and pages.read_finals_ranking_page is reader and pages._last is cache
        device.authorise()
        enter(Obj(screen=Obj(shot=lambda: None)))

    monkeypatch.setattr(campaign_entry.CultivationOpening, 'enter', start)
    monkeypatch.setattr(campaign_entry, 'run_cultivation_segment', run)
    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', run)
    with ThreadPoolExecutor(1) as pool:
        report = campaign_entry.run_campaign(context, argv, campaign=True, hif_segment=segment, log=lambda _: None,
                                               **({'produce_policy': advice} if with_advice else {}))
        assert pool.submit(can_claim).result()
    assert report['status'] == 'settled'
    assert list(report['starts']) == segments
    assert [mode for mode, _ in calls] == segments
    assert calls[-1][1] == ()
    if segment is None:
        assert homes == ['home'] and 'qualifier_memory' not in report
        assert any(row.get('memory') == (2222, 837, 1591) for row in report['exams'])
    assert report['qualifier_policy'] == ('recommended' if 'qualify' in segments else None)
    assert bool(report['finals_policy_profile']) == ('main' in segments)


def test_interval_uses_only_verified_deck_and_actual_remaining_inventory(monkeypatch, tmp_path):
    context = finals_context
    monkeypatch.setattr(context, 'CONTEXT', {})
    monkeypatch.setattr(context, '_notify_sim', lambda *_: None)
    state = Obj(pending_review=['produce.deck'], produce=dict(deck=[dict(card_id='A', upgrade=2)], items=['item']),
                exam_session=Obj(brief_permil={'Da': 17240}))
    host = Obj(session=Obj(state=state, trace=Obj(dir=tmp_path)), opening_panel=dict(permil={'Vo': 18920}))
    last = Obj(drinks=[Obj(drink_id='b'), Obj(drink_id='b')])
    memory = Obj(attr_permil={'Vo': 18290, 'Vi': 9130}, max_hp=48)
    result = ExamSettlement(3, 336933, 280778)
    finals.note_exam(host, 'r1', last, memory, None)
    finals.note_exam(host, 'r2', last, memory, result)
    assert not context.CONTEXT
    finals.note_exam(host, 'r1', last, memory, result)
    assert context.CONTEXT == dict(drinks=['b', 'b'], permil={'Vo': 18920, 'Vi': 9130, 'Da': 17240}, max_hp=48)
    assert state.exam_session.brief_permil is None
    assert state.produce['items'] == ['item']
    state.pending_review.clear()
    last.drinks = []
    finals.note_exam(host, 'r1', last, memory, result)
    context.CONTEXT.clear()
    restored = context.load_context(tmp_path)
    assert restored['drinks'] == [] and restored['deck'] == [['A', 2]]
    last.drinks = [Obj(drink_id=None)]
    state.produce['deck'] = [dict(card_id='unconfirmed', upgrade=0)]
    finals.note_exam(host, 'r1', last, memory, result)
    assert 'drinks' not in restored and restored['deck'] == [['A', 2]]


def test_formal_attempt_resumes_same_policy_and_hands_interval_back_once(monkeypatch, tmp_path):
    from agent.live_decision import hif_battle_entry, hif_current_battle_session

    context = finals_context
    monkeypatch.setattr(context, 'CONTEXT', {})
    monkeypatch.setattr(context, '_notify_sim', lambda *_: None)
    attempts, logs = [], []
    monkeypatch.setattr(hif_current_battle_session, 'latest_formal_attempt', lambda *args: 4)
    monkeypatch.setattr(hif_current_battle_session, 'formal_attempt_state', lambda *args: ('saved', False, True))
    monkeypatch.setattr(hif_exam, 'recover_exam_interrupt', lambda rt, frame: True)
    rt = Obj(screen=Obj(shot=lambda: 'date'), session=Obj(state=Obj(produce={}, pending_review=[]),
                                                         trace=Obj(dir=tmp_path)))

    def run(context, *, run_id, expected_round, authorise_task, **kw):
        assert authorise_task() and expected_round == 1
        attempts.append(run_id)
        if len(attempts) == 1:
            return dict(status='STOP', stop_reason='date')
        return dict(status='TERMINAL_VERIFIED', current_battle_finished=True,
                    terminal_settlement=dict(round_number=1, score=336933, rank=3), interval_drinks=['actual'],
                    terminal_report=dict(observed_live_context=dict(max_stamina=42)))

    monkeypatch.setattr(hif_battle_entry, 'run_current_page_battle', run)

    def bound(profile):
        return hif_exam.play_formal_hif_finals(None, runtime=tmp_path, trace_run='run',
            game=dict(pid=10, observed_client_size=[720, 1280]), profile=profile,
            authorize=lambda: None, log=logs.append)

    with pytest.raises(loop.ResumeBlocked, match='saved'):
        bound('different')(rt, 'r1', None, resume=True)
    assert not attempts
    assert bound('saved')(rt, 'r1', None, resume=True) == ExamSettlement(3, 336933, None)
    assert attempts == ['run-r1-exam4'] * 2
    assert context.CONTEXT == dict(drinks=['actual'], max_hp=42)
    assert [event['status'] for event in logs] == ['STOP', 'TERMINAL_VERIFIED']


def test_ranking_records_actual_round_once_and_keeps_retries_separate(monkeypatch, tmp_path):
    rt, core, _ = _runtime(tmp_path)
    records, events = [], []
    monkeypatch.setattr(core.s, 'observe', lambda **row: row['fields'])
    monkeypatch.setattr(core.s, 'record', records.append)
    monkeypatch.setattr(core.rec, 'log', lambda event, **kw: events.append(kw))
    monkeypatch.setattr(pages, 'classify_page', lambda page: ('HIF_FINALS_RANKING', page))
    # Exercise the current heading and actual per-attempt fields, not a cached decision.
    monkeypatch.setattr(pages, '_texts', lambda _: [('現在順位', (10, 170, 120, 214))])
    monkeypatch.setattr(pages, 'read_finals_ranking_page', lambda page, boxes: page)
    first = dict(kind='round_result', round_result=1, score=336933, round_score=336933, rank=3)
    final = dict(kind='final', finals_round=2, score=905396, round_score=429707, outcome='敗退', rank=2)
    seen = set()
    for label, page in [('r1', first), ('r2', final)]:
        core._record_round_result(page, label, seen)
        core._record_round_result(page, label, set())
    assert records == [first, final]
    assert [(r['exam'], r['score'], r['round_score']) for r in events] == [
        ('r1', 336933, 336933), ('r2', 905396, 429707)]
    rt.session.trace.exam_retries['r2'] = 1
    core._record_round_result(final, 'r2', seen)
    assert len(records) == 3


@pytest.mark.parametrize('screen', [False, True])
def test_formal_exam_hosts_return_r2_increment_without_input(monkeypatch, screen):
    import numpy as np

    from agent.live_decision.live_core import maa_exam
    from agent.live_decision.live_core.cultivation import run_screen

    page = dict(kind='final', finals_round=2, rank=2, score=905396, round_score=429707, outcome='敗退')
    monkeypatch.setattr(hif_exam, 'read_finals_result', lambda *_: page)
    context = Obj(tasker=Obj(controller=Obj(), stopping=False))
    images = iter([np.zeros((1280, 720, 3), dtype=np.uint8)])
    host = object.__new__(hif_exam.HifMaaExam)
    host.context, host.label, host.exam_classifier = context, 'r2', None
    host.capture, host.click = lambda: next(images), pytest.fail
    host._authorized, host.check_tower_date = lambda: True, lambda _: None
    host.log, host.ocr, host.result_page_ready = lambda _: None, lambda *args, **kw: (), lambda _: True
    if screen:
        result = run_screen(host, 'r2', None, None, 'recommended')
        assert result == ExamSettlement(2, 429707, None, failed=True)
    else:
        recorded = []
        box = Obj(request=Obj(state=Obj(score=333333)), pending_action=None,
                  record_final_score=lambda score, **kw: recorded.append((score, kw)))
        result = maa_exam.run_maa_exam(host, box, pytest.fail, label='r2')
        assert result == ExamSettlement(2, 429707, 333333, failed=True)
        assert recorded == [(429707, dict(observed_result=True))]


def test_split_final_gain_is_not_a_second_rank(monkeypatch):
    import numpy as np

    boxes = [('準優勝', (200, 75, 315, 105)), ('ログ', (537, 471, 606, 507)),
             ('299,412', (330, 470, 439, 502)), ('807,585', (210, 475, 327, 513))]
    monkeypatch.setattr(pages, '_merged_total', lambda image, value, *_: int(value))
    monkeypatch.setattr(pages, '_merged_gain', lambda image, value, *_: int(value))
    monkeypatch.setattr(vision, 'read_retry', lambda _: None)
    page = hif_exam.read_ranking_page(np.zeros((1280, 720, 3), dtype=np.uint8), boxes)
    assert len(page['entries']) == 1
    assert finals.observed_finals_round_score(page, 2) == dict(rank=2, score=299412,
                                                               cumulative_score=807585, outcome='runner_up')
    assert finals.observed_finals_round_score(page, 1) is None
    assert finals.observed_finals_round_score({**page, 'round_score': None}, 2) is None
    assert finals.observed_finals_round_score({**page, 'kind': 'standings'}, 2) is None
    assert finals.observed_finals_round_score({**page, 'round_score': 0}, 2)['score'] == 0


@pytest.mark.parametrize('reread,orphan_y,expected', [
    ('744,625+410.634', 664, 410634),
    ('744,625+410', 664, None),
    ('744,625+510,634', 664, None),
    ('744,626+410,634', 664, None),
    ('', 664, None),
    ('', 484, 410),
])
def test_maa_clipped_player_gain_needs_same_row_revote(monkeypatch, reread, orphan_y, expected):
    """Maa's two votes on the original Misuzu crop both stopped at x467."""
    import numpy as np

    boxes = [('敗退', (21, 93, 115, 144)), ('現在順位', (18, 169, 122, 200)), ('ログ', (621, 650, 671, 681)),
             ('744,625+410', (223, 653, 467, 697)), ('4', (497, orphan_y, 518, orphan_y + 22))]
    reads = []
    monkeypatch.setattr(pages, '_merged_total', lambda image, value, *_: int(value))
    monkeypatch.setattr(pages, '_merged_gain', lambda image, value, *_: int(value))
    monkeypatch.setattr(vision, 'read_retry', lambda _: None)
    monkeypatch.setattr(ocr, 'ocr',
                        lambda crop, scale: reads.append((crop.shape, scale)) or [(reread, 1.)])
    page = hif_exam.read_ranking_page(np.zeros((1280, 720, 3), dtype=np.uint8), boxes)
    assert reads == ([((52, 303, 3), 3)] if orphan_y == 664 else [])
    assert page['score'] == 744625 and page['rank'] == 3
    assert page['round_score'] == page['my_gain'] == page['entries'][0]['gain'] == expected
    receipt = finals.observed_finals_round_score(page, 2)
    assert receipt == (None if expected is None else dict(
        rank=3, score=expected, cumulative_score=744625, outcome='defeat'))


@pytest.mark.parametrize('reread,expected', [('+429,707', 429707), ('29,707', None), ('429,701', None)])
def test_covered_final_confirms_only_the_original_player_gain(monkeypatch, reread, expected):
    """The color cut missed the first digit behind the retry confirmation."""
    import numpy as np

    boxes = [('敗退', (29, 105, 120, 157)), ('現在順位', (28, 180, 128, 213)),
             ('ログ', (612, 476, 660, 504)), ('905,396', (228, 479, 390, 522)),
             ('+429,707', (388, 483, 516, 516)), ('再挑戦確認', (54, 844, 218, 881))]
    monkeypatch.setattr(pages, '_merged_total', lambda image, value, *_: int(value))
    monkeypatch.setattr(pages, '_merged_gain', lambda *_: None)
    monkeypatch.setattr(vision, 'read_retry', lambda _: None)
    monkeypatch.setattr(ocr, 'ocr', lambda crop, scale: [(reread, 1.)])
    page = hif_exam.read_ranking_page(np.zeros((1280, 720, 3), dtype=np.uint8), boxes)
    assert page['score'] == 905396 and page['rank'] == 2
    assert page['round_score'] == page['my_gain'] == page['entries'][0]['gain'] == expected
