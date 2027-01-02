"""本地开局离线验证。时间、输入与画面均由测试提供。"""

from types import SimpleNamespace as Obj
from contextvars import Context

import numpy as np
import pytest

from agent.production.state import unlocks, idol_locks
from agent.production.vision import ocr, idols, ui_templates
from agent.production.produce import prep_steps, idol_select, memory_select
from agent.production.runtime import nav, guard, opening, prepare_start
from agent.production.loop.errors import ResumeBlocked, DriveTimeoutError

SKIN = 'i_card-skin-jsna-3-017'
STEPS = [f'Produce.TextStepIndicator{tag}' for tag in ('1', '2', '3', '4Or2')]


def word(value, x=360, y=875):
    return ocr.Text(value, ocr.Box(x - 8, y - 6, x + 8, y + 6))


def page(*templates, rows=(), dialog=None):
    return Obj(templates=set(templates), texts=rows, img=np.zeros((1280, 720, 3), np.uint8),
               has_dialog=dialog is not None, dialog=dialog, t=0.)


class Script:
    def __init__(self, *frames):
        self.frames, self.index, self.time = list(frames), 0, 0.
        self.taps = []
        self.screen = self
        self.device = self.raw_device = Obj(name='simulated', tap=self.tap)
        self.classify = lambda _: Obj(name='UNKNOWN')

    @property
    def frame(self):
        return self.frames[self.index]

    def shot(self):
        return self.frame

    def tick(self):
        return self.frame, None

    def clock(self):
        return self.time

    def sleep(self, t):
        self.time += t

    def tap(self, *xy):
        self.taps.append(xy)
        self.index = min(self.index + 1, len(self.frames) - 1)
        return len(self.taps) + 30

    def drive(self, step, timeout, label, **kwargs):
        end = self.time + timeout
        while self.time < end:
            if (answer := step(self.frame)) is not None:
                return answer
            self.sleep(.3)
        raise DriveTimeoutError(label)


@pytest.fixture(autouse=True)
def controls(monkeypatch):
    monkeypatch.setattr(nav, 'find', lambda frame, name, **kw: word(name, 360, 1100) if name in frame.templates else None)
    monkeypatch.setattr(nav, 'goto_home', lambda _: pytest.fail('unexpected home navigation'))


@pytest.mark.parametrize('new', [False, True])
def test_existing_save_overrides_scenario_and_discard_only_cancels(monkeypatch, new):
    monkeypatch.setattr(nav, 'goto_home', lambda _: None)
    rt = Script(page('Produce.LogoHif', 'Produce.ButtonResume'))
    assert not opening.at_produce_scenario(rt.frame)
    if new:
        with pytest.raises(ResumeBlocked, match='继续存档'):
            opening.enter_produce(rt, new=True)
    else:
        assert opening.enter_produce(rt, new=False) == 'resume'
    assert not rt.taps
    rt = Script(page('Produce.LogoNia', 'Produce.BreakProduceDialog.Title',
                     rows=[word('開始する', 501), word('キャンセル', 205)]))
    with pytest.raises(ResumeBlocked, match='破弃'):
        opening.enter_produce(rt, new=new)
    assert rt.taps == [(205, 875)]


@pytest.mark.parametrize('mode,level,first,desired', [
    ('hajime', 'legend', 'REGULAR', 'レジエンド'), ('hajime', 'regular', 'LEGEND', 'レギュラー'),
    ('hajime', 'pro', None, 'プロ'), ('nia', 'pro', None, 'PRO'), ('nia', 'master', None, 'マスター'),
    ('qualify', None, None, '選抜試験'),
])
def test_full_opening_uses_selected_presets_then_charges_once(monkeypatch, mode, level, first, desired):
    calls, ap, scopes = [], [], []
    monkeypatch.setattr(unlocks, 'record', lambda *args: calls.append(args))
    monkeypatch.setattr(idol_locks, 'clear', lambda card, scope: scopes.append((card, scope)))
    monkeypatch.setattr(opening, 'step1_next_disabled', lambda _: False)
    monkeypatch.setattr(opening, '_next_enabled', lambda frame, name: nav.find(frame, name))
    monkeypatch.setattr(prep_steps, 'set_number', lambda _: 8)
    monkeypatch.setattr(idol_select, 'has_image', lambda _: False)
    logo = {'hajime': 'Produce.LogoHajime', 'nia': 'Produce.LogoNia', 'qualify': 'Produce.LogoHif'}[mode]
    if mode == 'qualify':
        monkeypatch.setattr(nav, 'goto_home', lambda _: None)
    modes = [page(logo, rows=[word('初'), word(first)])] if first else []
    rt = Script(*modes, page(logo, 'Produce.ButtonHifQualify', rows=[word(desired)]),
                page(STEPS[0], 'Produce.Step1.ButtonNext', rows=[word('[ガラクタロード]', 440, 80), word('十王星南', 470, 160)]),
                page(STEPS[1], 'Produce.Step2.ButtonNext'), page(STEPS[2], 'Produce.Step3.ButtonNext'),
                page(STEPS[3], 'Produce.Step4.ButtonProduceStart', rows=[word('衣装'), word('獲得量'), word('使う')]),
                page())

    def submit(x, y, *, dispatch):
        assert rt.index == len(rt.frames) - 2
        job = dispatch(x, y)
        ap.append(job)
        return job

    def advance(runtime, frame, indicator, match, step):
        sent = opening._tap_next_once(runtime, frame, indicator, match, step)
        if sent:
            calls.append(step)
        return sent

    with opening.bind(charge=submit, refill=None), opening.bind(next_once=advance):
        opening.new_produce(rt, mode, difficulty=level, idol=SKIN, support_set=8, memory_set=8)
    assert scopes == [(SKIN, 'hif' if mode == 'qualify' else f'{mode}:{level}')]
    assert calls == ([] if not level else [(f'features.difficulty.{mode}.{level}', 'open')]) + [2, 3]
    assert rt.taps == ([(75, 755)] if first else []) + [(360, 1100 if mode == 'qualify' else 875)] + [(360, 1100)] * 4
    assert ap == [30 + len(rt.taps)]


@pytest.mark.parametrize('mode,extra,expected', [('main', None, 0), ('qualify', 0, 0), ('qualify', None, 20), ('nia', None, 0)])
def test_ap_policy_is_bound_only_to_this_opening(monkeypatch, mode, extra, expected):
    calls = []
    rt = Script(page('Produce.TextAPInsufficient'))

    def refill(shoot, click, read, **options):
        assert shoot() is rt.frame.img and click == rt.tap
        calls.append(options['extra_ap'])
        return {'ok': True}

    def choose():
        if mode == 'nia':
            prepare_start.choose_difficulty(rt, 'master')
        else:
            opening.choose_mode(rt, mode, extra_ap=extra)

    with opening.bind(refill=refill):
        with opening.bind(refill=None), pytest.raises(ResumeBlocked, match='disabled'):
            choose()
        with pytest.raises(ResumeBlocked, match='disabled'):
            Context().run(choose)
        with pytest.raises(ResumeBlocked, match='仍然'):
            choose()
    with pytest.raises(ResumeBlocked, match='disabled'):
        choose()
    assert calls == [expected] and not rt.taps


def test_ap_jewel_prompt_is_cancelled_before_confirmation(monkeypatch):
    from agent.production.loop.ap_refill import refill_drinks

    rt = Script(page('Produce.TextAPInsufficient', rows=[word('APが7不足'), word('回復する'),
                                                        word('ジュエル'), word('キャンセル', 155)]))
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: rt.frame.texts)
    with opening.bind(refill=refill_drinks), pytest.raises(ResumeBlocked, match='ジュエル'):
        opening.choose_mode(rt, 'qualify')
    assert rt.taps == [(155, 875)]


@pytest.mark.parametrize('resume', [False, True])
def test_hif_chained_finals_insufficient_ap_refills_once_and_requotes(monkeypatch, resume):
    from contextlib import nullcontext

    from agent.route import hif_campaign
    from agent.route.cultivation_opening import CultivationOpening
    from agent.route.cultivation_dispatch import RouteReceipts

    prompt = page('Produce.TextAPInsufficient', rows=[
        word('AP不足', 110, 972), word('APが10不足しています', 185, 1053), word('回復する', 521, 1159)])
    prompt.boxes = [(w.text, w.conf, tuple(w.rect)) for w in prompt.texts]
    confirm = page(opening.FINALS_START_BUTTON)
    after = page(opening.FINALS_START_BUTTON, rows=[word('30→10', y=1110)])
    rt = Script(confirm, prompt,
                page(rows=[word('APドリンク', 220, 640), word('使う', 560, 650)]),
                page(rows=[word('APドリンクを消費'), word('使用数', 200, 932), word('1', 420, 932),
                           word('回復する', 510, 1160)]),
                after, page())
    rt.classify = lambda _: Obj(name='ACTION_SELECT' if rt.index == 5 else 'DIALOG')
    rt.raw_device.last_dispatch = None
    monkeypatch.setattr(ocr, 'screen_texts', lambda *_: rt.frame.texts)
    report = dict(starts={'qualify': dict(job_id=8, sdk_success=True)})
    receipts = rt.raw_device.route_receipts = RouteReceipts(rt.raw_device, report, lambda: None)
    owner = CultivationOpening(costs={'main': 20}, persist=lambda data: report.update(starts=data), refill=receipts.refill)

    def tap(*point):
        if point == (510, 1160):
            assert report['ap_refills']['main']['sdk_success'] is None
            assert 'main' not in report['starts']
        job = rt.tap(*point)
        rt.raw_device.last_dispatch = Obj(receipt_id=job, point=point, status='succeeded', operation='post_click')
        return job

    rt.raw_device.tap = tap
    if resume:
        rt.index = 1
        report['starts']['main'] = dict(job_id=100021625, sdk_success=True, quoted_ap=None)
        owner.starts.update(report['starts'])
        monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(rt))

        def run(*_, mode, enter, resume_saved, **kwargs):
            assert mode == 'main' and not resume_saved
            enter(rt)

        monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', run)
        assert hif_campaign.run_hif_campaign(rt.raw_device, None, skin=SKIN,
            enter=lambda rt, mode, memory: owner.enter(rt, mode, skin=SKIN, memory=memory),
            play_exam=None, log=lambda _: None, resume_qualifier=True, resume_segment='main',
            opening_submitted=owner.starts.__contains__, refill_finals=owner.refill_finals) == 0
    else:
        owner.starts.update(report['starts'])
        owner.enter(rt, 'main', skin=SKIN)

    assert report['ap_refusals']['main'] == dict(job_id=100021625 if resume else 31, sdk_success=True,
                                                quoted_ap=None, shortfall=10)
    assert rt.taps == ([] if resume else [(360, 1100)]) + [(521, 1159), (560, 650), (510, 1160), (360, 1100)]
    assert report['ap_refills']['main'] == dict(count=1, sdk_success=True, job_id=33 if resume else 34)
    assert report['starts']['main'] == dict(job_id=34 if resume else 35, sdk_success=True,
                                            quoted_ap=dict(before=30, after=10, cost=20))
    assert report['starts']['qualify']['job_id'] == 8
    with pytest.raises(ResumeBlocked, match='不重复'):
        owner.refill_finals(rt, prompt)


def test_event_switch_is_read_only_by_default_and_cross_checks_color():
    rt = Script(page('Produce.LogoNia', rows=[word('イベントモードON')]),
                page('Produce.LogoNia', rows=[word('イベントモードOFF')]))
    assert opening.read_event_switch(rt.frame, 'nia') == (None, (468, 764))
    rt.frame.img[748:780, 415:520] = (0, 128, 255)
    assert opening.set_event_mode(rt, None, scenario='nia') is True and not rt.taps
    assert opening.set_event_mode(rt, False, scenario='nia') is False
    assert rt.taps == [(468, 764)]


@pytest.mark.parametrize('hint', ['', '初星課題40達成で解放'])
def test_only_visible_unlock_text_is_recorded(monkeypatch, hint):
    recorded = []
    monkeypatch.setattr(unlocks, 'record', lambda *args: recorded.append(args))
    rt = Script(page('Produce.LogoNia', rows=[word('マスター'), word(hint, y=510)]))
    with pytest.raises(ResumeBlocked, match='解放'):
        prepare_start.choose_difficulty(rt, 'master')
    assert len(rt.taps) == 6
    assert recorded == ([('features.difficulty.nia.master', 'locked', hint)] if hint else [])


@pytest.mark.parametrize('outcome', ['accepted', 'no_receipt', 'delayed', 'price_changed', 'button_changed', 'forbidden'])
def test_guard_refresh_precedes_quote_and_receipt(monkeypatch, outcome):
    from agent.route.cultivation_opening import CultivationOpening

    confirm = page(opening.FINALS_START_BUTTON, rows=[word('80→60', y=1110)])
    current = page(opening.FINALS_START_BUTTON, rows=[word('75→45' if outcome == 'price_changed' else '75→55', y=1110)])
    if outcome == 'button_changed':
        current.templates.clear()
    rt = Script(confirm, current, page())
    rt.time = 1.
    rt.classify = lambda pixels: Obj(name='ACTION_SELECT' if rt.index == 2 else 'unknown')
    events = []
    rt.session = Obj(trace=Obj(next_seq=lambda: 1, save_frame=lambda _, image: events.append(('trace', image is current.img))),
                     note=lambda _: None)

    def refresh():
        rt.index = 1
        rt.frame.t = rt.clock()
        events.append('refresh')
        return current

    def submit(x, y):
        assert events[-1] == ('receipt', None, None)
        events.append('dispatch')
        if outcome == 'delayed':
            rt.taps.append((x, y))
            return 31
        job = rt.tap(x, y)
        return job if outcome != 'no_receipt' else None

    def persist(records):
        row = records['main']
        assert row['quoted_ap'] == dict(before=75, after=55, cost=20)
        events.append(('receipt', row['sdk_success'], row['job_id']))

    monkeypatch.setattr(guard, 'word_at', lambda *_: 'ジュエル' if outcome == 'forbidden' else None)
    rt.raw_device.tap = submit
    rt.device = guard.GuardedDevice(rt.raw_device, Obj(frame=confirm, clock=rt.clock, shot=refresh))
    original = rt.device.on_tap = lambda *_: None
    owner = CultivationOpening(costs={'main': 20}, persist=persist, refill=False)
    if outcome == 'accepted':
        owner.enter(rt, 'main', skin=SKIN)
    elif outcome == 'delayed':
        with pytest.raises(DriveTimeoutError, match='开始 H.I.F 本战'):
            owner.enter(rt, 'main', skin=SKIN)
    else:
        with pytest.raises(ResumeBlocked):
            owner.enter(rt, 'main', skin=SKIN)
    assert rt.device.on_tap is original
    assert events[0] == 'refresh'
    if outcome in ('price_changed', 'button_changed', 'forbidden'):
        assert not owner.starts and not rt.taps
        assert not any(event[0] == 'receipt' for event in events)
        return
    assert events[:4] == ['refresh', ('trace', True), ('receipt', None, None), 'dispatch']
    assert owner.starts['main']['job_id'] == (None if outcome == 'no_receipt' else 31)
    rt.index = 0
    with pytest.raises(ResumeBlocked, match='already submitted'):
        owner.enter(rt, 'main', skin=SKIN)
    assert rt.taps == [(360, 1100)]


def test_finals_check_can_compose_and_rereads_after_memory_selection(monkeypatch):
    rt = Script(page(opening.FINALS_START_BUTTON))
    events = []
    monkeypatch.setattr(memory_select, 'memory_missing_on_page', lambda nums, **kw: events.append('read') or ['921'])
    monkeypatch.setattr(memory_select, 'select_memory', lambda *a, **kw: events.append('choose') or True)
    original = opening.memory_check()

    def expected(runtime, _):
        return original(runtime, ('921', '781', '990'))

    with opening.bind(check_main_memory=expected):
        outer = opening.memory_check()
        with opening.bind(check_main_memory=lambda runtime, nums: outer(runtime, nums)), pytest.raises(memory_select.MemoryMismatch):
            opening.new_produce(rt, 'main', idol=SKIN)
        assert opening.memory_check() is expected
    assert opening.memory_check() is original
    assert not rt.taps and events == ['read', 'choose', 'read']


def test_takeover_reenters_only_visible_steps_and_rejects_running_save(monkeypatch):
    steps = []

    def interrupted(*args, **kw):
        steps.append(1)
        raise opening.TakeoverInterrupted

    monkeypatch.setattr(opening, 'step2', lambda *a, **kw: steps.append(2))
    monkeypatch.setattr(opening, 'step3', lambda *a, **kw: steps.append(3))
    monkeypatch.setattr(opening, 'step4', lambda *a, **kw: steps.append(4))
    rt = Script(page(STEPS[2]))
    with opening.bind(step1=interrupted):
        assert opening.prepare(rt, 'qualify', idol=SKIN) is False
        assert steps == [1, 3, 4]
        rt.frame.templates.clear()
        rt.classify = lambda _: Obj(name='ACTION_SELECT')
        with pytest.raises(ResumeBlocked, match='继续存档'):
            opening.prepare(rt, 'qualify', idol=SKIN)
        assert steps == [1, 3, 4, 1]
    assert not rt.taps


@pytest.mark.parametrize('planned', [0, 3, 4])
def test_only_deliberate_partial_memories_can_be_confirmed(monkeypatch, planned):
    monkeypatch.setattr(prep_steps, 'set_number', lambda _: 7)
    rt = Script(page(STEPS[2], rows=[word('完了する', 510, 1112), word('キャンセル', 181, 1112)],
                     dialog={'title': 'メモリー編成確認'}), page(STEPS[3]))
    plan = {'memory': {'chosen': ['item'] * planned}}
    if planned == 3:
        opening.step3(rt, set_no=7, plan=plan)
        assert rt.taps == [(510, 1112)]
    else:
        with pytest.raises(ResumeBlocked, match='空位'):
            opening.step3(rt, set_no=7, plan=plan)
        assert rt.taps == [(181, 1112)]


def test_unconfirmed_boost_and_wrong_frame_never_reach_start(monkeypatch):
    rows = [word('衣装'), word('アイテム'), word('使う', 390, 1100)]
    target = 'Produce.Step4.CheckboxNoteBoost'
    rt = Script(page(STEPS[3], target, rows=rows), page('Common.ButtonConfirmNoIcon'))
    monkeypatch.setattr(ui_templates, 'checkbox_checked', lambda *args: True)
    with pytest.raises(ResumeBlocked, match='已离开'):
        opening.step4(rt)
    assert rt.taps == [(360, 1100)]
    assert not opening._tap_next_once(rt, rt.frame, STEPS[2], word('次へ'), 3)


def test_confirmed_portrait_still_rejects_another_card_or_person(monkeypatch):
    monkeypatch.setattr(idol_select, 'has_image', lambda _: True)
    monkeypatch.setattr(idols, 'query', lambda *a, **kw: (f'{SKIN}_1.png', 2.))
    for title, person, expected in [('[ガラクタロード]別衣装', '十王星南', True),
                                    ('[Campus mode!!]', '十王星南', False), ('[ガラクタロード]', '雨夜燕', False)]:
        frame = page(STEPS[0], rows=[word(title, 512, 81), word(person, 530, 155)])
        assert opening.idol_selected(frame, SKIN) is expected


def test_locate_returns_to_top_for_weak_match_only_after_strong_pass(monkeypatch):
    monkeypatch.setattr(idol_select, 'has_image', lambda _: True)
    monkeypatch.setattr(idols, 'query_margin', lambda _: (SKIN, 10., 10.3))
    image = page().img
    swipes = []
    target = idol_select.locate(SKIN, shoot=lambda: image, swipe=lambda *xy: swipes.append(xy), sleep=lambda _: None)
    assert len(swipes) == 2 and swipes[0][3] < swipes[0][1] and swipes[1][3] > swipes[1][1]
    assert target.x1 == 30 and target.y1 == ui_templates.box('Produce.BoxIdolOverviewIdols').y1 - 8


def test_name_scan_learns_only_a_complete_cell_and_preserves_existing_attempts(monkeypatch):
    image = page().img
    image.fill(255)
    image[590:787, 30:179] = np.arange(149, dtype=np.uint8)[None, :, None]
    taps, learned, tried = [], [], []
    bank = Obj(table=lambda: None, learn=lambda card, desc: learned.append((card, desc.shape)))
    monkeypatch.setattr(idols, 'query', lambda *a, **kw: None)
    rows = [word('SSR', 90, 40), word('[ガラクタロード]', 425, 28), word('十王星南', 435, 68)]
    found = idol_select.tap_and_read(image, ('ガラクタロード', '十王星南'), tap=lambda *xy: taps.append(xy),
                                    sleep=lambda _: None, ocr=lambda: [(r.text, r.rect) for r in rows],
                                    tried=tried, want='jsna-3-017', learned=bank)
    assert taps == [found.center] and len(tried) == 1
    assert learned == [('jsna-3-017', (idols.DIM,))]
    assert idol_select.cell_at(image, 104, 640) == (30, 590)
    assert idol_select.cell_at(image, 104, 567) is None


def test_preset_rereads_after_lost_page_input_and_stops_on_unreadable_number(monkeypatch):
    rt = Script(page())
    readings = iter([7, 8, 8, 9])
    monkeypatch.setattr(prep_steps, 'set_number', lambda _: next(readings))
    assert prep_steps.select_set(9, shoot=rt.shot, tap=rt.tap, clock=rt.clock, sleep=rt.sleep)
    assert rt.taps == [ui_templates.point('Produce.PointProduceNextSet')] * 3
    monkeypatch.setattr(prep_steps, 'set_number', lambda _: None)
    assert not prep_steps.select_set(9, shoot=rt.shot, tap=rt.tap, clock=rt.clock, sleep=rt.sleep)
    assert len(rt.taps) == 3


@pytest.mark.parametrize('scenario', ['new_card', 'locked'])
def test_keep_selected_version_and_record_only_a_sustained_lock(monkeypatch, scenario):
    saved = []
    request = page(STEPS[0], 'Produce.Step1.ButtonNext')
    popup = page(rows=[word('切り替える', 480, 1120), word('切り替えない', 174, 1120)],
                 dialog=dict(title='プロテュースアイドル変更'))
    rt = Script(request, popup, page(STEPS[1]))
    monkeypatch.setattr(opening, 'idol_selected', lambda *_: True)
    monkeypatch.setattr(opening, 'step1_next_disabled', lambda _: scenario == 'locked')
    monkeypatch.setattr(idol_locks, 'record', lambda *args: saved.append(('locked', *args)))
    monkeypatch.setattr(idol_locks, 'clear', lambda *args: saved.append(('open', *args)))
    if scenario == 'locked':
        with pytest.raises(ResumeBlocked, match='锁定'):
            opening.step1(rt, SKIN, scope='nia:master')
        assert rt.clock() >= 4 and not rt.taps
        assert saved == [('locked', SKIN, 'nia:master')]
    else:
        opening.step1(rt, SKIN, scope='nia:master')
        assert rt.taps == [(360, 1100), (174, 1120)]
        assert saved == [('open', SKIN, 'nia:master')]


def test_list_confirm_can_be_retried_without_tapping_idol_twice(monkeypatch):
    from agent.production.produce import card_search_filter

    overview = page('Produce.IdolOverview.ButtonConfirm', 'Common.ButtonConfirmNoIcon')
    rt = Script(page('Produce.ButtonPIdolOverview'), overview, overview, overview, page(STEPS[0]))
    monkeypatch.setattr(card_search_filter, 'enabled', lambda _: False)
    monkeypatch.setattr(idol_select, 'load_learned', lambda: None)
    monkeypatch.setattr(idol_select, 'locate', lambda *a, **kw: ocr.Box(31, 776, 179, 960))
    opening.select_idol(rt, SKIN)
    assert rt.taps == [(360, 1100), (105, 868), (360, 1100), (360, 1100)]


def test_finals_carousel_does_not_touch_default_memory(monkeypatch):
    wrong = page(STEPS[0], rows=[word('[Campus mode!!]', 451, 92), word('十王星南', 451, 150)])
    right = page(STEPS[0], rows=[word('[ガラクタロード]', 451, 92), word('十王星南', 451, 150)])
    rt = Script(wrong, right)
    monkeypatch.setattr(idol_select, 'has_image', lambda _: False)
    monkeypatch.setattr(opening, 'step1_next_disabled', lambda _: False)
    opening.pick_finals_idol(rt, rt.frame, SKIN)
    assert rt.taps == [(380, 860)]


def test_memory_rental_transition_must_cancel_before_step3(monkeypatch):
    rt = Script(page(STEPS[1], 'Produce.Step2.ButtonNext'),
                page('Produce.TextRentAvailable', rows=[word('レンタルメモリー', 280, 935), word('キャンセル', 270, 1142)]),
                page(STEPS[2]))
    monkeypatch.setattr(prep_steps, 'set_number', lambda _: 4)
    monkeypatch.setattr(opening, '_next_enabled', lambda frame, name: nav.find(frame, name))
    opening.step2(rt, set_no=4)
    assert rt.taps == [(360, 1100), (270, 1142)] and rt.index == 2


def test_reserved_start_and_recovery_after_interrupted_delivery(monkeypatch):
    from agent.route.cultivation_opening import CultivationOpening

    rt = Script(page(opening.FINALS_START_BUTTON, rows=[word('80→60', y=1100)]))
    records = []

    def tap(*point):
        rt.taps.append(point)
        raise opening.TakeoverInterrupted

    rt.raw_device.tap = tap
    owner = CultivationOpening(costs={'main': 20}, persist=lambda data: records.append(dict(data['main'])), refill=False)
    with pytest.raises(ResumeBlocked, match='already submitted'):
        owner.enter(rt, 'main', skin=SKIN)
    assert records == [{'quoted_ap': {'before': 80, 'after': 60, 'cost': 20}, 'sdk_success': None, 'job_id': None}]
    assert rt.taps == [(360, 1100)]
