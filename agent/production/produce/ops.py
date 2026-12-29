"""培育页面共用的定位、派发与观察。

框位置、阈值及页面约定参照 matto49/hiro-gakumas-hero df0d2ae9 的
produce/ops.py (AGPL-3.0-or-later)，KAA 派生逻辑沿用 GPL-3.0。
设备、回执和记录由当前 Maa 任务持有。
"""

import re
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import cv2
import numpy as np

from agent.production.contracts import ExecutionResult
from agent.production.loop.errors import HandBack, ResumeBlocked, DriveTimeoutError
from agent.production.devices.base import DeviceError
from agent.production.devices.active import clock as now
from agent.production.devices.active import sleep, device

logger = logging.getLogger(__name__)
POLL_INTERVAL = .15
ROI_DEFAULT = (140, 70)
ROI_PAD = 4
ROI_DIFF_THRESHOLD = 12.
STABLE_THRESHOLD = 2.
LIT_SAT, LIT_VAL, LIT_VAL_GAIN = 145, 215, 30
RECEIVE_BAND = (1040, 1150)
RECEIVE_ROI = (260, 1062, 200, 50)
RECEIVE_TAP = (360, 1092)
RECEIVE_SAT_GAIN = 50
REROLL_COST_WORDS = ('ジュエル',)
REROLL_CONFIRM = ('再抽選する', '決定', 'はい', 'OK')
CALIB_DIR = None  # Maa 的培育调用不另建图片目录。
_trace = ContextVar('produce_capture_trace', default=None)


@contextmanager
def capture_scope(trace):
    token = _trace.set(trace)
    try:
        yield
    finally:
        _trace.reset(token)


def save_frame(image):
    trace = _trace.get()
    if trace is not None and image is not None:
        try:
            return trace.save_frame(trace.next_seq(), image)
        except OSError as error:
            logger.warning('培育画面保存失败 %s', error)
    return None


def dispatch(click, xy):
    """MaaDevice 在返回前核实派发。转发的显式失败亦不可继续或重试。

    无返回值的记录回调由外层 RouteReceipts 对照 last_dispatch。
    """
    point = [int(xy[0]), int(xy[1])]
    try:
        result = click(*point)
    except OSError as error:
        # 输入端丢失连接时不能把异常交给普通页面重试。
        raise DeviceError(f'Maa 点击结果不明 {point}') from error
    if result is not None:
        from agent.live_decision.live_core.receipts import checked_job

        try:
            checked_job(result)
        except ValueError as error:
            raise DeviceError(str(error)) from error
    return point


def _xywh(target, size=ROI_DEFAULT):
    values = getattr(target, 'xywh', target)
    if len(values) == 2:
        x, y = values
        w, h = size
        return int(x - w / 2), int(y - h / 2), w, h
    x, y, w, h = values
    return int(x), int(y), int(w), int(h)


def center(target):
    x, y, w, h = _xywh(target)
    return x + w // 2, y + h // 2


def _gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _crop(img, roi, pad):
    if roi is None:
        return img
    x, y, w, h = _xywh(roi)
    return img[max(0, y-pad):max(0, y+h+pad), max(0, x-pad):max(0, x+w+pad)]


def roi_diff(a, b, roi=None, pad=ROI_PAD):
    # 只转换按钮区域。整帧里人物动作会淹没按钮变化。
    left, right = (_gray(_crop(img, roi, pad)) for img in (a, b))
    return float(cv2.absdiff(left, right).mean())


def button_sv(img, roi):
    _, saturation, value, _ = cv2.mean(cv2.cvtColor(_crop(img, roi, 0), cv2.COLOR_BGR2HSV))
    return saturation, value


def _lit(saturation, value, baseline):
    return (saturation >= LIT_SAT and value >= LIT_VAL) or (baseline is not None and value - baseline >= LIT_VAL_GAIN)


def orange_lit(img, roi, base_val=None):
    return _lit(*button_sv(img, roi), base_val)


def ocr_boxes(img):
    from agent.production.vision.ocr import ocr_boxes as read

    return read(img, scale=1.5)


def button_text(t, text):
    # 允许 OCR 将按钮前的勾或叉连成至多两个残字。
    value, label = (''.join(s.split()) for s in (t, text))
    return value.endswith(label) and len(value) <= len(label) + 2


def find_text(boxes, needles, *, region=None, exact=False):
    choices = (needles,) if isinstance(needles, str) else tuple(needles)
    for raw, _, (x1, y1, x2, y2) in boxes:
        x, y = (x1 + x2) // 2, (y1 + y2) // 2
        if region and not (region[0] <= x <= region[2] and region[1] <= y <= region[3]):
            continue
        text = raw.replace(' ', '')
        if any(text == key if exact else key in text for key in choices):
            return x, y
    return None


def page_of(img):
    from agent.production.vision.signature import match

    return match(img)[0]


@dataclass
class Waited:
    changed: bool
    reason: str | tuple[int, int] | None
    waited_s: float
    img: np.ndarray
    page: str | None


def read_frame(shoot):
    """缺帧不能交给以“按钮已消失”为条件的观察器。"""
    image = shoot()
    if image is None or isinstance(image, np.ndarray) and not image.size:
        raise DeviceError('没有取得画面，无法核实当前操作')
    return image


def observe(check, timeout, *, shoot, clock, sleep, tick=None, min_checks=1, interval=POLL_INTERVAL, delay_first=False):
    """每次判定只取一帧，交还作出判定时的画面。tick 只在下一帧前执行。"""
    start = clock()
    deadline = start + timeout
    count = 0
    while True:
        if count or delay_first:
            sleep(interval)
        image = read_frame(shoot)
        count += 1
        reason = check(image)
        moment = clock()
        if reason or (moment >= deadline and count >= min_checks):
            return Waited(bool(reason), reason or None, moment - start, image, None)
        if tick is not None:
            tick(image)


def wait_change(before, *, roi=None, page_before=None, done=None, timeout=8., interval=POLL_INTERVAL,
                threshold=ROI_DIFF_THRESHOLD, use_signature=True, shoot=None, clock=now, sleep=sleep):
    page = None

    def reason(image):
        nonlocal page
        if done is not None and done(image):
            return 'done'
        if use_signature:
            page = page_of(image)
            if page is not None and page_before is not None and page != page_before:
                return 'page'
        if roi is not None and roi_diff(before, image, roi) > threshold:
            return 'roi'
        return None

    seen = observe(reason, timeout, shoot=shoot or device.screenshot, clock=clock, sleep=sleep, interval=interval)
    seen.page = page
    return seen


def wait_stable(*, roi=None, timeout=3., interval=POLL_INTERVAL, threshold=STABLE_THRESHOLD, shoot=None, clock=now, sleep=sleep):
    shoot = shoot or device.screenshot
    start = clock()
    last = read_frame(shoot)

    def stable(image):
        nonlocal last
        change = roi_diff(last, image, roi)
        last = image
        return 'stable' if change <= threshold else None

    initial = clock() - start
    seen = observe(stable, timeout - initial, shoot=shoot, clock=clock, sleep=sleep, interval=interval, delay_first=True)
    seen.waited_s += initial
    return seen


class Run:
    """一个页面动作。派发记录保留坐标，业务完成条件由调用方核验。"""

    def __init__(self, action, page, shoot, click, clock, sleep, *, label='', ocr=None, calib=False):
        self.action, self.page = action, page
        self.label = label or page or ''
        self.shoot, self.click_fn, self.ocr = shoot, click, ocr or ocr_boxes
        self.clock, self.sleep, self.t0 = clock, sleep, clock()
        self.waited = 0.
        self.taps = []
        self.calib = _trace.get() if calib else None

    def snap(self, img, tag):
        if self.calib is not None:
            save_frame(img)

    def keep(self, img, tag):
        return save_frame(img)

    def tap(self, xy):
        self.taps.append(dispatch(self.click_fn, xy))

    def wait(self, before, **options):
        options.setdefault('use_signature', False)
        outcome = wait_change(before, shoot=self.shoot, sleep=self.sleep, clock=self.clock, **options)
        self.waited += outcome.waited_s
        return outcome

    def until(self, check, timeout, *, tick=None, min_checks=1):
        outcome = observe(lambda image: 'done' if check(image) else None, timeout, shoot=self.shoot,
                          clock=self.clock, sleep=self.sleep, tick=tick, min_checks=min_checks)
        self.waited += outcome.waited_s
        return outcome.changed, outcome.img

    def tap_confirmed(self, xy, done, timeout, *, what=''):
        self.tap(xy)
        return self.until(done, timeout, min_checks=2)

    def until_text(self, needles, timeout, *, region=None, exact=False):
        point = None

        def found(image):
            nonlocal point
            point = find_text(self.ocr(image), needles, region=region, exact=exact)
            return point is not None

        _, final = self.until(found, timeout)
        return point, final

    def result(self, ok, error=None, page_after='same'):
        return ExecutionResult(action=self.action, ok=ok, taps=list(self.taps), waited_s=round(self.waited, 3),
                               page_before=self.page, page_after=self.page if page_after == 'same' else page_after,
                               error=error, seconds=round(self.clock() - self.t0, 3))


def find_receive(img):
    top, bottom = RECEIVE_BAND
    xy = find_text(ocr_boxes(img[top:bottom]), '受け取る')
    return (xy[0], xy[1] + top) if xy else None


def _receive_once(point, lit, timeout, shoot, click, clock, sleep):
    dispatch(click, point)

    def closed(image):
        if not lit(image) and find_receive(image) is None:
            return 'closed'
        return None

    try:
        result = observe(closed, timeout, shoot=shoot, clock=clock, sleep=sleep, interval=.2, delay_first=True)
    except (DeviceError, ResumeBlocked, HandBack):
        raise
    except (cv2.error, ValueError, TypeError, LookupError, OSError, RuntimeError) as error:
        # 领取后的 OCR 异常不可当作未领取再走慢速提交。
        raise DriveTimeoutError(f'已提交「受け取る」，关闭画面读取失败 {error}') from error
    if not result.changed:
        # 与 Hiro 相同，领取已派发。转场由宿主 verify 核实，不再退回候选选择。
        logger.info('「受け取る」按钮仍在，交给页面复核')
        return None
    return True


def fast_acquire(card_center, *, shoot=None, click=None, sleep=sleep, clock=now, lit_timeout=1.5, close_timeout=3.) -> bool | None:
    """False 未提交，None 已点待复核，True 已观察到关页。仅未提交时可退回慢路径。"""
    shoot, click = shoot or device.screenshot, click or device.click
    base_s, base_v = button_sv(read_frame(shoot), RECEIVE_ROI)

    def lit(image):
        s, v = button_sv(image, RECEIVE_ROI)
        return _lit(s, v, base_v) or s - base_s >= RECEIVE_SAT_GAIN

    for _ in range(2):
        dispatch(click, card_center)
        ready = observe(lambda img: 'lit' if lit(img) else None, lit_timeout, shoot=shoot,
                        clock=clock, sleep=sleep, delay_first=True)
        if ready.changed:
            break
    else:
        return False
    return _receive_once(RECEIVE_TAP, lit, close_timeout, shoot, click, clock, sleep)


def confirm_acquire(tries=3, *, timeout=3.):
    """按当前帧的「受け取る」文字定位，等待该按钮区域变化后再查。"""
    count = 0
    for _ in range(tries):
        frame = read_frame(device.screenshot)
        point = find_receive(frame)
        if point is None:
            break
        dispatch(device.click, point)
        count += 1
        x, y = point
        wait_change(frame, roi=(x - 80, y - 25, 160, 50), timeout=timeout, use_signature=False)
    return count


def reroll_confirm_action(texts):
    """先读完整弹窗。费用提示优先于已读到的确认按钮。"""
    cancel = confirm = cost = None
    for row in texts:
        if row.rect.center.y <= 600:
            continue
        if any(word in row.text for word in REROLL_COST_WORDS):
            cost = cost or row.text
        if 'キャンセル' in row.text:
            cancel = cancel or row
        label = re.sub(r'[^ぁ-ヿ一-鿿A-Za-z0-9]', '', row.text)
        if label in REROLL_CONFIRM:
            confirm = confirm or row
    if cost:
        return 'cost', cancel, cost
    return ('ok', confirm, None) if confirm is not None else None
