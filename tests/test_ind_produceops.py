"""隔离培育动作测试。所有输入均为记录回调。"""

from types import SimpleNamespace as Obj

import numpy as np
import pytest

from agent.production.exec import step
from agent.production.produce import ops, action_select
from agent.production.produce import download_wait as download
from agent.production.vision.ocr import Box, Text
from agent.production.loop.errors import DriveTimeoutError
from agent.production.devices.base import DeviceError


class Scene:
    def __init__(self, *images):
        self.images = iter(images)
        self.points = []
        self.elapsed = 0.

    def shot(self):
        return next(self.images)

    def tap(self, x, y):
        self.points.append((x, y))
        return len(self.points)

    def clock(self):
        return self.elapsed

    def sleep(self, seconds):
        self.elapsed += seconds

    def controls(self):
        return dict(shoot=self.shot, click=self.tap, clock=self.clock, sleep=self.sleep)


def test_observe_buttons_and_ocr_centres():
    assert ops.center(Box(220, 410, 300, 480)) == ops.center((220, 410, 80, 70)) == ops.center((260, 445))
    boxes = [('✕ はい', .98, (4, 5, 60, 47)), ('は い', .93, (71, 66, 197, 130))]
    assert ops.find_text(boxes, 'はい') == (32, 26)
    assert ops.find_text(boxes, ('はい',), exact=True) == (134, 98)
    assert ops.find_text(boxes, 'はい', region=(134, 98, 135, 110)) == (134, 98)
    assert ops.button_text('くはい', 'はい') and ops.button_text('TAPTO　START', 'TAP TO START')
    assert not ops.button_text('いいえはい', 'はい')


def test_cost_observation_takes_priority_over_button():
    yes = Text('→ 再抽選する', Box(450, 920, 520, 960))
    cost = Text('ジュエル 10', Box(22, 610, 202, 670))
    cancel = Text('キャンセル', Box(133, 820, 240, 900))
    assert ops.reroll_confirm_action([yes]) == ('ok', yes, None)
    assert ops.reroll_confirm_action([yes, cost]) == ('cost', None, cost.text)
    assert ops.reroll_confirm_action([yes, cost, cancel]) == ('cost', cancel, cost.text)
    assert ops.reroll_confirm_action([Text('OK', Box(0, 575, 40, 625))]) is None


def test_wait_change_ignores_background_and_marks_stable_again():
    before = np.zeros((100, 200, 3), np.uint8)
    motion = before.copy()
    motion[50:] = 200
    selected = motion.copy()
    selected[0:34, :60] = 95
    roi = (0, 0, 35, 30)
    assert ops.roi_diff(motion, before, roi) == 0
    assert ops.roi_diff(motion, selected, roi) == 95
    scene = Scene(motion, selected, motion, selected, selected)
    changed = ops.wait_change(before, roi=roi, shoot=scene.shot, use_signature=False, clock=scene.clock, sleep=scene.sleep)
    assert changed.reason == 'roi' and changed.waited_s == .15 and changed.img is selected
    stable = ops.wait_stable(roi=roi, shoot=scene.shot, clock=scene.clock, sleep=scene.sleep)
    assert stable.reason == 'stable' and stable.waited_s == pytest.approx(.3) and stable.img is selected


def test_wait_change_explicit_over_page_over_crop(monkeypatch):
    image = np.ones((120, 80), dtype=np.uint8)
    scene = Scene(image, image)
    monkeypatch.setattr(ops, 'page_of', lambda _: 'EVENT')
    controls = dict(page_before='SHOP', shoot=scene.shot, clock=scene.clock, sleep=scene.sleep)
    assert ops.wait_change(image, done=lambda _: True, **controls).reason == 'done'
    page = ops.wait_change(image, **controls)
    assert (page.reason, page.page, page.waited_s) == ('page', 'EVENT', 0.)


def test_run_uses_last_confirmation_and_scoped_capture():
    images = []
    trace = Obj(save_frame=lambda seq, frame: images.append((seq, frame)), next_seq=lambda: len(images)+1)
    scene = Scene(1, 2, 3)
    with ops.capture_scope(trace):
        run = ops.Run('move', 'P', scene.shot, scene.tap, scene.clock, scene.sleep, calib=True,
                      ocr=lambda n: [('移動', 1., (3, 4, 7, 10))] if n == 3 else [])
        run.snap(1, 'a')
        with ops.capture_scope(None):
            run.keep(2, 'b')
        assert run.tap_confirmed((10, 20), lambda n: n == 2, timeout=0) == (True, 2)
        assert run.until_text('移動', timeout=0) == ((5, 7), 3)
        run.keep(3, 'c')
    run.keep(4, 'd')
    assert images == [(1, 1), (2, 3)]
    result = run.result(True, page_after=None)
    assert result.taps == [[10, 20]] and result.page_after is None and result.waited_s == .15


def test_tick_only_runs_before_a_subsequent_check():
    scene = Scene(1, 2, 3)
    run = ops.Run(None, 'P', scene.shot, scene.tap, scene.clock, scene.sleep)
    seen = []
    assert run.until(lambda _: False, .3, tick=seen.append) == (False, 3)
    assert seen == [1, 2]


@pytest.mark.parametrize('kind,extra,reason,clicks', [
    ('commit', [], 'unconfirmed', 1),
    ('open', [2], 'late', 1),
    ('advance', [3], 'gone', 1),
    ('open', [1, 2], 'confirmed', 2),
])
def test_press_checks_before_any_repeat(kind, extra, reason, clicks):
    scene = Scene(1, 1, 1, *extra)
    trace = []
    result = step.press('example', (190, 920), expect=lambda frame: frame == 2, still_there=lambda frame: frame == 1,
                        kind=kind, settle=False, timeout=0, log=lambda event, **data: trace.append((event, data)), **scene.controls())
    assert result.reason == reason and len(scene.points) == clicks
    assert result.retries == clicks-1 and trace == [('step_press', result.record())]
    assert result.ok is (reason in {'late', 'confirmed'})
    assert result.frames == [] and not step._want_frames(True)
    if kind == 'commit':
        assert result.seconds == .15 and len(result.attempts) == 1
    else:
        assert result.attempts[1]['backoff_s'] == .5


def test_advance_with_unchanged_button_but_new_page_cannot_repeat():
    first = np.zeros((640, 360, 3), np.uint8)
    different = first.copy()
    different[200:] = 90
    scene = Scene(first, first, first, first, different, different)
    outcome = step.press('next', (100, 70), kind='advance', timeout=0, expect=lambda _: False, **scene.controls())
    assert outcome.reason == 'gone' and scene.points == [(100, 70)]


@pytest.mark.parametrize('frames,count', [([None], 0), ([1, None], 1), ([1, 1, 1, None], 1)])
def test_missing_schedule_image_is_not_a_closed_panel_or_retry(frames, count):
    scene = Scene(*frames)
    with pytest.raises(DeviceError, match='没有取得画面'):
        step.press('close', (130, 500), kind='advance', settle=False, expect=lambda f: not f,
                   still_there=lambda _: True, timeout=0, **scene.controls())
    assert scene.points == [(130, 500)] * count


@pytest.mark.parametrize('invalid', [False, True, 0, -1, Obj(succeeded=False, job_id=8), Obj(succeeded=True, job_id=None)])
def test_bad_dispatch_has_no_automatic_retry(invalid):
    scene = Scene(1)

    def failed(x, y):
        scene.tap(x, y)
        return invalid

    with pytest.raises(DeviceError):
        step.press('open', (20, 40), kind='open', expect=lambda _: False, retries=2, settle=False,
                   **{**scene.controls(), 'click': failed})
    assert scene.points == [(20, 40)]


def test_read_error_is_not_a_retry():
    scene = Scene(1, 2)
    def broken(image):
        raise ValueError('read failed')
    with pytest.raises(ValueError, match='read failed'):
        step.press('open', (100, 410), expect=broken, kind='open', settle=False, **scene.controls())
    assert scene.points == [(100, 410)]


def test_dispatch_timeout_does_not_return_to_page_retry():
    scene = Scene(1)

    def failed(x, y):
        scene.tap(x, y)
        raise TimeoutError('unknown')

    with pytest.raises(DeviceError, match='点击结果不明'):
        step.press('open', (25, 49), kind='open', expect=lambda _: False, settle=False, **{**scene.controls(), 'click': failed})
    assert scene.points == [(25, 49)]


def _reward_frame(lit):
    img = np.full((1280, 720, 3), 185, np.uint8)
    if lit:
        img[1062:1112, 260:460] = (20, 130, 235)
    return img


def test_acquisition_checks_text_after_the_button_fades(monkeypatch):
    before, selected = _reward_frame(False), _reward_frame(True)
    seen = iter([[('受け取る', .99, (50, 0, 95, 16))], []])
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: next(seen))
    scene = Scene(before, selected, before, before)
    assert ops.fast_acquire((33, 91), **scene.controls())
    assert scene.points == [(33, 91), ops.RECEIVE_TAP] and scene.elapsed == pytest.approx(.55)


def test_acquisition_unlit_and_committed_timeout_are_distinct():
    before, selected = _reward_frame(False), _reward_frame(True)
    scene = Scene(before, before, before)
    assert not ops.fast_acquire((33, 91), lit_timeout=.15, **scene.controls())
    assert scene.points == [(33, 91)] * 2
    submitted = Scene(before, selected, selected)
    assert ops.fast_acquire((33, 91), close_timeout=.2, **submitted.controls()) is None
    assert submitted.points == [(33, 91), ops.RECEIVE_TAP]


def test_second_selection_lights_the_receive_button(monkeypatch):
    before = _reward_frame(False)
    scene = Scene(before, before, _reward_frame(True), before)
    monkeypatch.setattr(ops, 'find_receive', lambda _: None)
    assert ops.fast_acquire((33, 91), lit_timeout=.15, **scene.controls())
    assert scene.points == [(33, 91), (33, 91), ops.RECEIVE_TAP]


@pytest.mark.parametrize('error,expected', [
    (ValueError('OCR failed'), DriveTimeoutError),
    (DeviceError('lost'), DeviceError),
])
def test_acquisition_read_failure_after_commit_is_not_a_retry(monkeypatch, error, expected):
    before = _reward_frame(False)
    scene = Scene(before, _reward_frame(True), before)

    def unread(frame):
        raise error

    monkeypatch.setattr(ops, 'find_receive', unread)
    with pytest.raises(expected):
        ops.fast_acquire((43, 81), **scene.controls())
    assert scene.points == [(43, 81), ops.RECEIVE_TAP]


@pytest.mark.parametrize('visible', [0, 1, 2])
def test_rest_polls_each_visible_target_until_it_changes(monkeypatch, visible):
    scene = Scene('rest', 'rest', 'transition', 'confirm', *(['confirm'] * visible), 'next')
    markers = {
        'InProduce.Rest': ('rest', (90, 120)),
        'InProduce.RestConfirmBtn': ('confirm', (510, 1150)),
    }
    def marker(name):
        page, point = markers[name]
        return Obj(exists=lambda f: f == page, find=lambda f: Obj(center=point) if f == page else None)
    monkeypatch.setattr(action_select, 'tpl', marker)
    monkeypatch.setattr(action_select, 'device', Obj(screenshot=scene.shot, click=scene.tap))
    monkeypatch.setattr(action_select, 'sleep', scene.sleep)
    action_select.action_commit(Obj(option='rest'), clock=scene.clock)
    assert scene.points == [(90, 120)] * 2 + [(510, 1150)] * visible
    assert scene.elapsed == pytest.approx(1.5 + .5 * visible)


@pytest.mark.parametrize('option,template', [('lesson', 'lesson'), ('gift', 'InProduce.ButtonIconGift'), ('sales', '')])
def test_schedule_choice_uses_three_presses_then_waits_for_transition(monkeypatch, option, template):
    scene = Scene(1, 0)
    elapsed = []
    def click(x, y):
        elapsed.append(scene.clock())
        return scene.tap(x, y)
    monkeypatch.setattr(action_select, 'tpl', lambda name: Obj(exists=bool))
    monkeypatch.setattr(action_select, 'device', Obj(screenshot=scene.shot, click=click))
    monkeypatch.setattr(action_select, 'sleep', scene.sleep)
    button = Obj(option=option, rect=Box(80, 70, 100, 100), template=template)
    action_select.action_commit(button, clock=scene.clock)
    assert scene.points == [(90, 85)] * 3
    assert elapsed == pytest.approx([0., .3, .6])
    assert scene.elapsed == pytest.approx(1.1 if template else 1.7)


def test_rest_confirmation_checks_deadline_before_another_press(monkeypatch):
    scene = Scene(*(['confirm'] * 22))
    marker = Obj(exists=lambda _: True, find=lambda _: Obj(center=(510, 1150)))
    monkeypatch.setattr(action_select, 'tpl', lambda _: marker)
    monkeypatch.setattr(action_select, 'device', Obj(screenshot=scene.shot, click=scene.tap))
    monkeypatch.setattr(action_select, 'sleep', scene.sleep)
    with pytest.raises(TimeoutError):
        action_select.action_commit(Obj(option='rest'), clock=scene.clock)
    assert scene.elapsed == pytest.approx(10.)
    assert scene.points == [(510, 1150)] * 20


def test_schedule_choice_stops_on_unconfirmed_device_input(monkeypatch):
    scene = Scene()
    def click(x, y):
        return scene.tap(x, y) if not scene.points else False
    monkeypatch.setattr(action_select, 'device', Obj(click=click))
    monkeypatch.setattr(action_select, 'sleep', scene.sleep)
    with pytest.raises(DeviceError):
        action_select.action_commit(Obj(option='gift', rect=Box(350, 985, 370, 1005), template=''), clock=scene.clock)
    assert scene.points == [(360, 995)] and scene.elapsed == pytest.approx(.3)


@pytest.mark.parametrize('label,value', [('12,53%', 12.53), ('1253%', 12.53), ('10000%', 100.), ('100%', 100.), ('100,11%', None)])
def test_only_download_page_has_progress(label, value):
    assert download.percent(['データダウンロー ド中', label]) == value
    assert download.percent(['NoW LOAdING..', label]) is None


def test_loading_jitter_and_multiple_navigation_calls_share_a_budget(monkeypatch):
    monkeypatch.setattr(download, 'STALL_POLLS', 2)
    budget = download.Budget()
    scene = Scene('12.53%', '12.51%', '12.53%')
    read = lambda value: ['ダウンロード中', value]
    assert download.wait_out(scene.shot, read, scene.sleep, budget=budget)[0] == '12.53%'
    assert budget.spent and budget.polls == budget.stall == 2
    assert download.wait_out(scene.shot, read, scene.sleep, img='12.54%', budget=budget)[0] == '12.54%'
    assert scene.elapsed == 6.


def test_wait_marks_keeps_only_the_current_ocr_frame_even_on_reused_buffers():
    buffer, calls, sequence = [], [], iter(['NoW LOAdING..', 'other', 'target'])
    def shoot():
        buffer[:] = [next(sequence)]
        return buffer
    def read(image):
        calls.append(image[0])
        return [(image[0], .99, (10, 20, 30, 40))]
    assert download.wait_marks(shoot, read, (), tries=2, sleep=lambda sec: None,
                               seen=lambda img, ocr: ocr(img)[0][0] == 'target')
    assert calls == ['NoW LOAdING..', 'other', 'target']
