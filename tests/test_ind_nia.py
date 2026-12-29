"""服从当前 Maa 任务的模拟设备，只把画面读数送入 NIA 的本地会话和派发。"""

import json
from types import SimpleNamespace as Obj
from itertools import count

import numpy as np
import pytest

from agent.production.devices import active
from agent.production.runtime import nia_sample as nia
from agent.production.contracts import Action, Decision, ActionKind
from agent.production.loop.errors import ResumeBlocked
from agent.production.produce.nia import ACT_WAIT_S, SETTLE_MAX_S, UNDECIDED_STOP_S, NiaPages
from agent.production.loop.session import Session
from agent.production.runtime.loop import DONE, STAY
from agent.production.vision.classify import UNKNOWN, PageHit


class Offline:
    def __init__(self):
        self.now = 0
        self.screen = Obj(frame=Obj(img=np.zeros((64, 36, 3), np.uint8), texts=[]))
        self.screen.shot = lambda: self.screen.frame
        self.taps = []
        self.device = Obj(tap=lambda x, y: self.taps.append((x, y)))

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def checkpoint(self):
        pass


@pytest.fixture
def case(tmp_path):
    rt = Offline()
    decisions, records, logs = [], [], []
    trace = Obj(next_seq=count(1).__next__, save_frame=lambda *_: None, write=records.append, dir=tmp_path)
    rt.session = Session(trace, clock=rt.clock, shoot=pytest.fail)
    rt.session.state.produce = dict(step=4, votes=3400)
    nia.set_mode(rt.session, nia.MODES['pro'])

    class Trial(nia.nia_core('produce-004')):
        exam_count = 0
        next_exam_file = tmp_path / 'next-exam.json'
        s = rt.session
        rec = Obj(log=lambda event, **kw: logs.append(dict(event=event, **kw)))
        deciders = Obj(decide=lambda name, state: decisions.pop(0))
        retries_used = {}

    core = Trial.__new__(Trial)
    pages = NiaPages(core, core.next_exam_file)

    def show(name, **fields):
        hit = PageHit(name, fields=fields)
        return pages.handlers()[name](rt, rt.screen.frame, hit)

    return Obj(rt=rt, core=core, pages=pages, show=show, decisions=decisions, records=records, logs=logs)


def test_sales_keeps_identity_across_layout_change_and_dispatches_new_position(case):
    places = [dict(index=i, kind=k, center=(350, 600 + 120*i)) for i, k in enumerate(['local', 'resort'])]
    case.decisions.append(Decision(Action.event_select(1)))
    assert case.show('NIA_SALES_PLACE', places=places) is DONE
    assert case.records[0].state.page_fields['places'] == places
    assert case.show('NIA_SALES_PLACE', places=places) is STAY
    case.rt.sleep(ACT_WAIT_S)
    expanded = [dict(index=0, kind='resort', center=(350, 500)), dict(index=1, kind='local', center=(350, 840))]
    fields = dict(places=expanded, expanded=True, start=(560, 890))
    assert case.show('NIA_SALES_PLACE', selected=1, **fields) is DONE
    case.rt.sleep(ACT_WAIT_S)
    assert case.show('NIA_SALES_PLACE', selected=0, **fields) is DONE
    assert case.rt.taps == [(350, 720), (350, 500), (560, 890)]
    assert len(case.records) == 1


def test_sales_event_waits_for_readable_choice_and_stops_on_original_deadline(case):
    case.decisions.extend([Decision(Action.ui(ActionKind.WAIT), '没有选项')] * 3)
    assert case.show('NIA_SALES_EVENT') is STAY
    case.rt.sleep(UNDECIDED_STOP_S - .5)
    assert case.show('NIA_SALES_EVENT') is STAY
    case.rt.sleep(.5)
    with pytest.raises(ResumeBlocked, match='没有选项'):
        case.show('NIA_SALES_EVENT')
    assert not case.rt.taps and len(case.records) == 3


def test_topic_uses_the_selected_row_and_never_accepts_a_negative_index(case):
    topic = dict(choices=[dict(index=i, center=[220, 760+130*i], attr=a) for i, a in enumerate(('Vo', 'Vi'))])
    case.decisions.extend([Decision(Action.event_select(-1)), Decision(Action.event_select(1))])
    assert case.show('NIA_SALES_EVENT', **topic) is STAY
    assert case.show('NIA_SALES_EVENT', **topic) is DONE
    assert case.show('NIA_SALES_EVENT', **topic) is STAY
    assert case.rt.taps == [(220, 890)]


@pytest.mark.parametrize('stage,index', [('mid1', 2), ('mid2', 1), ('final', 0)])
def test_quoted_tier_survives_sliding_animation_covered_banner_and_restart(case, stage, index):
    tiers = [dict(vote_need=need, index=i, number=3-i, center=(330, 500+140*i)) for i, need in enumerate((8000, 3300, 0))]
    case.decisions.append(Decision(Action(ActionKind.EVENT_SELECT, dict(select=index, audition_number=3-index))))
    assert case.show('NIA_AUDITION_SELECT', stage=stage, votes=10000, tiers=tiers) is DONE
    observation = case.records[0].observation
    assert observation.fields['votes'] == 10000 and case.core.s.state.produce['mode'] == 'produce-004'
    assert case.core.s.state.produce['step'] == 4
    case.rt.sleep(ACT_WAIT_S)
    assert case.show('NIA_AUDITION_SELECT', settling=True, tiers=[dict(tiers[0], number=1)]) is STAY
    case.rt.sleep(SETTLE_MAX_S - .5)
    assert case.show('NIA_AUDITION_SELECT', expanded=True, chosen_need=tiers[index]['vote_need'], start=[300, 980]) is DONE
    assert case.rt.taps == [tiers[index]['center'], (300, 980)]
    assert len(case.records) == 1
    choice = case.core.next_exam_file
    assert json.loads(choice.read_bytes()) == dict(stage=stage, audition_number=3-index)
    resumed = type(case.core).__new__(type(case.core))
    label = f'nia-{stage}#audition-{3-index}'
    assert resumed._result_label()[0] == label
    assert resumed._battle_label(None) == label
    assert choice.exists()  # 保留到上层核实本次尝试已经结束。


def test_settling_after_existing_deadline_does_not_wait_forever(case):
    fields = dict(stage='mid2', settling=True, tiers=[dict(vote_need=0, number=1, center=(300, 740))])
    assert case.show('NIA_AUDITION_SELECT', **fields) is STAY
    case.rt.sleep(SETTLE_MAX_S)
    case.decisions.append(Decision(Action.event_select(0)))
    assert case.show('NIA_AUDITION_SELECT', **fields) is DONE
    assert case.rt.taps == [(300, 740)]


@pytest.mark.parametrize('page,y', [('NIA_AUDITION_BONUS', 1222), ('NIA_AUDITION_RESULT', 1147)])
def test_display_pages_obey_same_page_delay_and_observed_tap(case, page, y):
    assert case.show(page) is DONE
    assert case.show(page) is STAY
    case.rt.sleep(ACT_WAIT_S)
    assert case.show(page, tap=[262, 1090]) is DONE
    assert case.rt.taps == [(360, y), (262, 1090)]


def test_trace_runs_keep_a_single_attempt_over_resume_without_inheriting_a_stale_label(tmp_path):
    folders = [tmp_path / 'nia', tmp_path / 'nia-r1']
    first, second = 'nia-mid1#audition-1', 'nia-mid2#audition-3'

    def step(path, name, label, after=None):
        row = dict(observation=dict(page=dict(name=name)), state=dict(exam_session=dict(label=label)))
        if after:
            row.update(state_after=dict(exam_session=dict(label=after)))
        with (path / 'steps.jsonl').open('a', encoding='utf-8') as file:
            print(json.dumps(row), file=file)

    for folder in folders:
        folder.mkdir()
    step(folders[0], 'HIF_EXAM', first)
    step(folders[1], 'HIF_EXAM', first)
    assert nia._TrialHistory.read(folders) == nia._TrialHistory(1, first, first)
    step(folders[1], 'HIF_EXAM_RESULT', first)
    step(folders[1], 'HIF_EXAM', first)
    assert nia._TrialHistory.read(folders) == nia._TrialHistory(2, first, None)
    step(folders[1], 'HIF_EXAM', first, second)
    assert nia._TrialHistory.read(folders) == nia._TrialHistory(2, second, second)
    step(folders[1], 'HIF_EXAM_RESULT', second)
    assert nia._TrialHistory.read(folders) == nia._TrialHistory(2, second, None)


def test_result_observation_and_tier_feedback_are_idempotent_and_keep_actual_zero(case, monkeypatch):
    from agent.production.state import nia_tiers

    history = []
    monkeypatch.setattr(nia_tiers, 'record', lambda *args, **kw: history.append((args, kw)))
    case.core.s.state.exam_session.label = 'nia-final#audition-2'
    result = dict(rank=1, score=0, next=[301, 1108], retry={'left': 1})
    assert case.show('NIA_EXAM_RESULT', **result) is DONE
    assert case.show('NIA_EXAM_RESULT', **result) is STAY
    case.core._record_rank_result('nia-final#audition-2', case.rt.screen.frame.img, result)
    assert case.rt.taps == [(301, 1108)] and len(case.logs) == 1
    assert history == [(('produce-004', 'final', 2, True), dict(score=0, rank=1, attempt=None))]
    # HIF_EXAM_RESULT 的输入为 my_score，统一观察契约投影成 score。
    observed = case.core.s.last.fields
    assert observed['score'] == 0 and observed['rank'] == 1 and observed['passed'] is True


def test_unbound_result_does_not_invent_tier_and_no_attempts_remaining_can_advance(case):
    case.core.exam_count = 2
    case.core._retry_if_failed = lambda *args, **kwargs: False
    case.core._end_produce_blocked = lambda *_: None
    label, basis = case.core._result_label()
    assert label == 'nia-mid2' and basis.startswith('画面读不到场次')
    assert case.show('NIA_EXAM_RESULT', failed=True, rank=2, score=None, retry={'left': 0}) is DONE
    assert case.rt.taps == [(382, 1134)]


def test_retry_miss_never_advances_to_end_produce(case):
    case.core._retry_if_failed = lambda *args, **kwargs: False
    case.core._end_produce_blocked = lambda *_: '还有再挑战次数'
    result = dict(failed=True, rank=2, score=9002, next=[300, 1120])
    assert case.show('NIA_EXAM_RESULT', **result) is STAY
    outcome = case.show('NIA_EXAM_RESULT', **result)
    assert outcome.kind == 'stop' and outcome.reason == '还有再挑战次数'
    assert not case.rt.taps


def test_bound_choice_is_saved_without_changing_live_stage(case):
    choice = dict(stage='mid2', audition_number=3)
    case.pages._save_next_exam(choice=choice)
    assert case.core.nia_stage is None and case.core.nia_audition_number is None
    assert case.core._battle_label(None) == 'nia-mid2#audition-3'


def test_day_change_neither_counts_nor_advances_then_the_fresh_result_can_retry(case, monkeypatch):
    from agent.production.state import nia_tiers
    from agent.production.vision import hif, ocr, hajime

    core = case.core
    label = 'nia-mid2#audition-2'
    core.s.state.exam_session.label = label
    core.exam_count = 2
    result = dict(rank=2, failed=True, score=9492, next=[382, 1134], retry=dict(left=1, free=True))
    button = Obj(text='再挑戦', rect=Obj(center=Obj(y=1134)))
    monkeypatch.delenv('HIRO_NIA_RETRY', raising=False)
    monkeypatch.setattr(nia_tiers, 'record', lambda *a, **kw: None)
    monkeypatch.setattr(hif, 'is_hif_result', lambda _: False)
    monkeypatch.setattr(hajime, 'exam_rank', lambda _: result)
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: [button])
    sent = []

    def submit(current, selected, texts, *, require_cost):
        assert current == label and selected is button and texts == [button] and require_cost
        sent.append(case.rt.screen.frame.img)
        return 'free'

    def effect(current):
        assert current == label
        core._retry_interrupted = len(sent) == 1
        return not core._retry_interrupted

    core._click_retry, core._retry_took_effect = submit, effect
    core._end_produce_blocked = pytest.fail
    with active.bound(case.rt):
        assert case.show('NIA_EXAM_RESULT', **result) is STAY
        assert [row['event'] for row in case.logs] == ['exam_result']
        assert not case.rt.taps and core._retry_label == label
        case.rt.screen.frame.img = case.rt.screen.frame.img.copy()  # 日切后另一次读数。
        assert case.show('NIA_EXAM_RESULT', **result) is DONE
        assert case.show('NIA_EXAM_RESULT', **result) is STAY
    assert len(sent) == 2 and sent[0] is not sent[1]
    assert not case.rt.taps and core.exam_restarted and core.exam_count == 1
    assert [row['event'] for row in case.logs] == ['exam_result', 'exam_retry']
    assert core._battle_label(None) == label and core.exam_count == 2


def test_switch_disables_retry_without_touching_a_free_attempt(case, monkeypatch):
    from agent.production.vision import hif, hajime

    monkeypatch.setenv('HIRO_NIA_RETRY', 'off')
    monkeypatch.setattr(hif, 'is_hif_result', lambda _: False)
    monkeypatch.setattr(hajime, 'exam_rank', lambda _: dict(rank=2, failed=True, retry=dict(left=1, free=True)))
    case.core._click_retry = pytest.fail
    with active.bound(case.rt):
        assert not case.core._retry_if_failed('nia-mid1')
    assert [row['event'] for row in case.logs] == ['exam_result'] and not case.rt.taps


def test_sampler_classifies_tower_exam_without_using_the_tower_route_or_storing_side_files(tmp_path):
    seen = []
    incoming = iter([PageHit('TOWER_EXAM', 'strip', fields={'participants': 6})] * 4 + [PageHit('TOWER_HOME')])
    sample = nia.Sampler(lambda _: next(incoming), tmp_path, save_frame=lambda im, hit: seen.append(hit.name))
    first = sample(np.full((64, 36, 3), 2, np.uint8))
    assert first.name == 'EXAM' and first.fields == {'participants': 6}
    for value in (2, 5, 6):
        sample(np.full((64, 36, 3), value, np.uint8))
    assert sample(np.full((64, 36, 3), 6, np.uint8)) == UNKNOWN
    assert seen == ['EXAM', 'EXAM', 'unknown']
    assert not list(tmp_path.iterdir())


def test_quiet_scene_has_a_finite_tap_budget_and_respects_danger_text(case, monkeypatch):
    from agent.production.vision import pages, quick

    monkeypatch.setattr(quick, 'bottom_bubble', lambda _: None)
    monkeypatch.setattr(pages, 'dialog_header', lambda _: None)
    advance = nia.make_advance(None)
    frame = case.rt.screen.frame
    assert not advance(case.rt, frame, UNKNOWN)
    case.rt.sleep(nia.QUIET_WAIT_S)
    frame.texts = [Obj(text='ジュエル', rect=Obj(center=Obj(y=400)))]
    assert not advance(case.rt, frame, UNKNOWN)
    frame.texts[0].text, frame.texts[0].rect.center.y = '無料', 1124
    assert not advance(case.rt, frame, UNKNOWN)
    frame.texts = []
    for _ in range(nia.QUIET_TAP_MAX):
        assert advance(case.rt, frame, UNKNOWN)
        case.rt.sleep(nia.QUIET_WAIT_S)
    assert not advance(case.rt, frame, UNKNOWN)
    case.rt.sleep(nia.UNKNOWN_STOP_S)
    with pytest.raises(ResumeBlocked, match='unknown'):
        advance(case.rt, frame, UNKNOWN)
    assert case.rt.taps == [(12, 12)] * 6


def test_unknown_timer_ignores_a_connection_or_other_handlers_and_saves_only_via_the_task(case, monkeypatch):
    from agent.production.vision import quick

    frame, rt = case.rt.screen.frame, case.rt
    frame.texts = [Obj(text='決定')]
    saved = []
    rt.session.trace.save = lambda *args: saved.append(args)
    advance = nia.make_advance(None)
    connecting = iter([False, True, False, False, False])
    monkeypatch.setattr(nia, '_connecting', lambda _: next(connecting))
    monkeypatch.setattr(quick, 'bottom_bubble', lambda _: None)
    assert not advance(rt, frame, UNKNOWN)
    rt.sleep(19)
    assert not advance(rt, frame, UNKNOWN)
    rt.sleep(16)
    assert not advance(rt, frame, UNKNOWN)
    rt.sleep(19)
    rt._acted_at = rt.now
    assert not advance(rt, frame, UNKNOWN)
    assert not rt.taps and not saved
    rt.sleep(nia.UNKNOWN_STOP_S)
    with pytest.raises(ResumeBlocked):
        advance(rt, frame, UNKNOWN)
    assert not rt.taps and len(saved) == 1 and saved[0][0] == 'failure_scene' and saved[0][2] is frame.img


@pytest.mark.parametrize('text,where', [('カードをチェンジしました', (360, 1030)), ('Da.が100上昇した!', (12, 12)), ('購入する', None)])
def test_only_recognised_transition_messages_use_their_own_target(case, monkeypatch, text, where):
    from agent.production.vision import quick

    monkeypatch.setattr(quick, 'bottom_bubble', lambda _: ('TRANSITION', dict(text=text)))
    assert nia._transition_target(case.rt.screen.frame.img) == where


def test_support_art_bands_exclude_the_uniform_loading_flash():
    image = np.full((1280, 720, 3), (220, 195, 20), dtype=np.uint8)
    assert not nia._event_art(image)
    image[520:820] = 0
    assert nia._event_art(image)


@pytest.mark.parametrize('stage,header', [('mid1', '1次'), ('mid2', '2次'), ('final', '最終')])
@pytest.mark.parametrize('votes,number,selection', [(None, 2, 810), (0, 1, 930), (9810, 3, 690)])
def test_vote_read_to_actual_rule_decision_and_selected_tier(case, monkeypatch, stage, header, votes, number, selection):
    from agent.production.vision import ocr
    from agent.production.brain.deciders import ProduceDeciders

    monkeypatch.delenv('HIRO_NIA_TIER_HISTORY', raising=False)
    case.core.deciders = ProduceDeciders(None)
    texts = [ocr.Text(header + 'オーディション', ocr.Box(10, 68, 200, 98)),
             ocr.Text('オーディションを選択してください', ocr.Box(30, 150, 600, 182))]
    for i, prompt in enumerate(('9,000以上', '3,300以上', '条件なし')):
        texts.append(ocr.Text(prompt, ocr.Box(300, 730+i*120, 420, 750+i*120)))

    def read(image, rect=None):
        if rect:
            return [] if votes is None else [ocr.Text(str(votes), ocr.Box(540, 124, 670, 145))]
        return texts

    monkeypatch.setattr(ocr, 'screen_texts', read)
    sample = nia.Sampler(lambda _: PageHit('commu'), case.core.s.trace.dir)
    first = sample(case.rt.screen.frame.img)
    assert first.name == 'NIA_AUDITION_SELECT'
    assert case.show(first.name, **first.fields) is DONE
    assert case.rt.taps == [(360, selection)]
    case.rt.sleep(ACT_WAIT_S)
    texts[1] = ocr.Text('オーディション開始', ocr.Box(440, selection-10, 540, selection+10))
    second = sample(case.rt.screen.frame.img)
    assert case.show(second.name, **second.fields) is DONE
    assert case.rt.taps == [(360, selection), (490, selection)]
    assert case.core._battle_label(None) == f'nia-{stage}#audition-{number}'


@pytest.mark.parametrize('scenario', ['hajime', 'nia'])
def test_hidden_briefing_requires_consecutive_complete_stable_multipliers(case, monkeypatch, scenario):
    from agent.production.vision import ocr, pages

    labels = [ocr.Text(word, ocr.Box(100, y, 400, y+25)) for y, word in [(100, '審査基準'), (280, '合格条件')]]
    rates = dict(Vo=120, Da=95, Vi=None)
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: labels)
    monkeypatch.setattr(pages, 'read_exam_briefing', lambda *_: dict(complete=True, multiplier_pct=rates.copy()))
    hits = iter([UNKNOWN] * 4 + [PageHit('LOADING'), UNKNOWN, UNKNOWN])
    sample = nia.Sampler(lambda _: next(hits), case.core.s.trace.dir, nia=scenario == 'nia')
    image = np.zeros((1280, 720, 3), np.uint8)
    assert sample(image) == sample(image) == UNKNOWN
    rates['Vi'] = 104
    assert sample(image) == UNKNOWN
    rates['Vi'] = 105
    assert sample(image) == UNKNOWN
    assert sample(image).name == 'LOADING'
    assert sample(image) == UNKNOWN
    resolved = sample(image)
    assert resolved.name == 'HIF_EXAM_BRIEFING'
    assert resolved.fields['multiplier_pct'] == rates and resolved.fields['_quick']['tap'] == (360, 1200)
    assert not case.rt.taps


@pytest.mark.parametrize('quote,kind', [('無料', 'free'), ('再挑戦チケット', 'ticket'), ('再挑戦確認', None), ('ジュエル', None)])
def test_retry_from_recovered_result_checks_the_dialog_even_with_a_free_hint(case, monkeypatch, quote, kind):
    from agent.production.vision import hif as vision
    from agent.production.vision import ocr, hajime
    from agent.production.produce import hif

    monkeypatch.delenv('HIRO_RETRY_MAX', raising=False)
    monkeypatch.delenv('HIRO_NIA_RETRY', raising=False)
    monkeypatch.setattr(hif, 'time', Obj(monotonic=case.rt.clock))
    monkeypatch.setattr(hif, 'sleep', case.rt.sleep)
    monkeypatch.setattr(hif, '_dialog_on', lambda _: False)
    monkeypatch.setattr(vision, 'is_hif_result', lambda _: False)
    rank = dict(rank=2, failed=True, score=111, retry=dict(left=1, free=True))
    monkeypatch.setattr(hajime, 'exam_rank', lambda _: rank)
    result = [ocr.Text('再挑戦', ocr.Box(90, 1100, 170, 1160)), ocr.Text('本日あと1回無料', ocr.Box(20, 1020, 260, 1070))]
    dialog = [ocr.Text(quote, ocr.Box(90, 500, 660, 580)),
              ocr.Text('決定', ocr.Box(420, 810, 620, 890)), ocr.Text('キャンセル', ocr.Box(100, 810, 300, 890))]
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: result)
    monkeypatch.setattr(hif, 'screen_texts', lambda _: dialog if len(case.rt.taps) == 1 else [])
    with active.bound(case.rt):
        assert case.core._retry_if_failed('nia-mid1') is (kind is not None)
    assert case.rt.taps == [(130, 1130), (520 if kind else 200, 850)]
    assert case.core.retries_used == ({kind: 1} if kind else {})
    assert [event['event'] for event in case.logs] == ['exam_result'] + (['exam_retry'] if kind else [])


def test_nia_starts_only_through_the_single_shared_prepare_and_start(case, monkeypatch):
    from agent.production.runtime import opening

    events = []
    monkeypatch.setattr(opening, 'at_produce_scenario', lambda _: True)
    monkeypatch.setattr(opening, 'enter_produce', pytest.fail)
    monkeypatch.setattr(opening, 'select_scenario', lambda _, name: events.append(name))
    monkeypatch.setattr(nia, 'choose_difficulty', lambda _, difficulty, **kw: events.append((difficulty, kw)))
    monkeypatch.setattr(opening, 'prepare', lambda _, segment, **kw: events.append((segment, kw)))
    monkeypatch.setattr(opening, 'start', lambda _: events.append('start'))
    nia.new_produce(case.rt, 'master', idol='idol', support_set=2, event=True)
    assert events == [
        'Produce.LogoNia',
        ('master', dict(words=None, mode='nia', event=True, set_event=True)),
        ('qualify', dict(scope='nia:master', idol='idol', support_set=2)),
        'start',
    ]


@pytest.mark.parametrize('received,manual', [(True, False), (False, False), (True, True)])
def test_route_keeps_one_exam_and_rechecks_only_an_active_automatic_choice(tmp_path, monkeypatch, received, manual):
    from agent.route import hiro_cultivation as route
    from agent.route.cultivation_dispatch import RouteReceipts
    from agent.live_decision.live_core.device import DispatchReceipt

    calls, report = [], dict(starts={})
    rt = Offline()
    rt.raw_device = rt.device
    rt.interrupts = ()
    rt.classify = lambda _: UNKNOWN
    rt.device.last_dispatch = None
    rt.device.route_receipts = RouteReceipts(rt.device, report, lambda: None)
    trace = route._Trace(tmp_path, 'nia', lambda _: None, None)
    selection = tmp_path / 'next-exam.json'
    expected = dict(stage='mid2', audition_number=2)

    def send(x, y):
        # 实际输入回调进入前，已登记本页待核实。未取得回执不得再次派发。
        if not rt.taps:
            assert report['route_pending']['job_id'] is None
        rt.taps.append((x, y))
        if received:
            job_id = 70 + len(rt.taps)
            rt.device.last_dispatch = DispatchReceipt('succeeded', 1, 'post_click', (x, y), job_id)
            return job_id

    def play(runtime, label, session, ended):
        calls.append(('enter', label))
        assert session.state.exam_session.label == label
        assert json.loads(selection.read_bytes()) == expected
        return Obj(score=0, rank=1, failed=False)

    rt.device.tap = send
    events, pauses = [], []
    settings = Obj(level=0, manual={'mid2'}, stage=lambda _, fields: fields['stage'], pause=lambda _, stage: pauses.append(stage))
    _, core = route._new_runtime(rt, trace, mode='nia', difficulty='pro', skin='i_card-skin-hski-3-018',
                                 main_attr='Da', play_exam=play, fallback=None, log=events.append, retry=False, reward_policy='hiro',
                                 nia_auditions=settings if manual else None)
    core.s.state.exam_session.label = 'nia-mid1#audition-1'
    core.exam_count = 1
    monkeypatch.setattr(core, '_finish_exam', lambda label: calls.append(('return', label)))
    hit = PageHit('NIA_AUDITION_SELECT', fields=dict(stage='mid2', votes=4100, expanded=True, start=(510, 895),
                  chosen_need=3300, tiers=[dict(vote_need=3300, index=0, number=2, center=(360, 760), locked=False)]))
    start = rt.handlers[hit.name]
    if received:
        assert start(rt, rt.screen.frame, hit) is DONE
        assert report['route_pending']['job_id'] == 71
    else:
        with pytest.raises(ResumeBlocked, match='回执'):
            start(rt, rt.screen.frame, hit)
        assert report['route_pending']['job_id'] is None
    assert start(rt, rt.screen.frame, hit) is STAY
    assert rt.taps == [(510, 895)] and not calls and json.loads(selection.read_bytes()) == expected
    rt.sleep(ACT_WAIT_S + 1.)
    hit.fields['start'] = (520, 898)
    if received and not manual:
        assert start(rt, rt.screen.frame, hit) is DONE
        assert rt.taps == [(510, 895), (520, 898)]
        assert report['route_pending']['job_id'] == 72 and not calls
    else:
        assert start(rt, rt.screen.frame, hit) is STAY
        assert rt.taps == [(510, 895)] and not calls
    if manual:
        # 本次手动接管走到结算页，未进入程序的 play 回调。上一场标签仍留在考试会话中。
        from agent.production.state import nia_tiers

        feedback = []
        monkeypatch.setattr(nia_tiers, 'record', lambda *args, **kw: feedback.append((args, kw['score'])))
        result = PageHit('NIA_EXAM_RESULT', fields=dict(score=9876, rank=1, failed=False, next=[380, 1134]))
        assert pauses == ['mid2']
        assert rt.handlers[result.name](rt, rt.screen.frame, result) is DONE
        credited = [(e['label'], e['score']) for e in events if e.get('event') == 'cultivation_exam_result']
        assert credited == [('nia-mid2#audition-2', 9876)]
        assert feedback == [(('produce-004', 'mid2', 2, True), 9876)]
        assert rt.taps == [(510, 895), (380, 1134)] and not calls
    elif received:
        exam = rt.handlers['HIF_EXAM']
        assert exam(rt, rt.screen.frame, PageHit('HIF_EXAM')) is DONE
        assert exam(rt, rt.screen.frame, PageHit('HIF_EXAM')) is STAY
        assert calls == [('enter', 'nia-mid2#audition-2'), ('return', 'nia-mid2#audition-2')]
        assert 'route_pending' not in report and not selection.exists()
