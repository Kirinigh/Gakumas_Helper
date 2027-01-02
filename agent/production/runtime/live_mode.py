"""当前培育的横屏演出偏好、按钮识别与动作。

识别位置、阈值和时序对照 matto49/hiro-gakumas-hero df0d2ae9
runtime/live_mode.py (AGPL-3.0-or-later)。仅通过本次 Maa 任务传入的 tap 派发。
"""

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar

from agent.production import preferences
from agent.production.loop.errors import ResumeBlocked

NEW_LIVE_GAP_S = 30.
NO_START_PAGE_S = 6.
SKIP_RETAP_S = 3.
REVEAL_S = 8.
REVEAL_MAX = 6
SKIP_ICON_MIN = .65
SKIP_ICON_BOX = (.88, .04, .98, .20)
CONFIRM_BUTTONS = ('スキップする', 'スキップ', '終了する', 'はい', 'OK', '決定')
_current = ContextVar('gkh_performance', default=None)


@contextmanager
def bind(*, driver, photo_override=None):
    """让选拔、本战及结算使用相同设置，异常退出也恢复外层任务。"""
    token = _current.set((driver, photo_override))
    try:
        yield driver
    finally:
        _current.reset(token)


def mode(env=None):
    if env is None and (current := _current.get()) is not None:
        return current[0].preference
    value = ((os.environ if env is None else env).get('GKH_PRODUCE_LIVE') or '').strip().lower()
    return value if value in ('watch', 'pick', 'auto') else 'play'


def photo_override(env=None):
    if (current := _current.get()) is not None and current[1] is not None:
        return current[1]
    return {'watch': 'stop', 'pick': 'stop', 'auto': 'auto'}.get(mode(env))


def _compact(text):
    return text.replace(' ', '').replace('　', '')


def start_point(w, h, items):
    for text, point in items:
        if 'TAPTOSTART' in _compact(text).upper():
            return tuple(map(int, point))
    if any(word in text for text, _ in items for word in ('作詞', '作曲', '編曲')):
        return w // 2, int(h * .85)


def find_skip(w, h, items):
    for text, (x, y) in items:
        if x > .6 * w and y < .3 * h and 'SKIP' in _compact(text).upper():
            return int(x), int(y)


def _skip_icon_tpl(scale):
    """在当前分辨率画出空心三角与右竖线，沿用原有像素取整方式。"""
    import cv2
    import numpy as np

    def size(n):
        return round(n * scale)

    def point(x, y):
        return size(2) + size(x), size(2) + size(y)

    template = np.zeros((size(38), size(26)), np.uint8)
    cv2.line(template, point(1, 1), point(1, 32), 255, max(2, size(4)))
    for edge in (1, 32):
        cv2.line(template, point(1, edge), point(18, 17), 255, max(1, size(3)))
    cv2.rectangle(template, point(19, 0), point(21, 33), 255, -1)
    return template


def find_skip_icon(img):
    if img is None:
        return None
    h, w = img.shape[:2]
    if w < h or h < 20:
        return None
    import cv2

    left, top, right, bottom = (int(size * factor) for size, factor in zip((w, h, w, h), SKIP_ICON_BOX, strict=True))
    icon = _skip_icon_tpl(h / 720)
    rows, cols = icon.shape
    if bottom - top < rows or right - left < cols or not icon.any():
        return None
    area = cv2.cvtColor(img[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    _, best, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, icon, cv2.TM_CCOEFF_NORMED))
    if best >= SKIP_ICON_MIN:
        return left + x + cols // 2, top + y + rows // 2


def find_confirm(items):
    labels = {}
    for text, point in items:
        labels.setdefault(_compact(text), point)
    skip = any('スキップ' in s and any(word in s for word in ('?', '？', 'しますか')) for s in labels)
    end = any('ライブ' in s and '終了しますか' in s for s in labels)
    split = any('終了確認' in s for s in labels) and any('終了しますか' in s for s in labels)
    if skip or end or split:
        for label in CONFIRM_BUTTONS:
            if label in labels:
                return tuple(map(int, labels[label]))


class LiveWatchTimeout(ResumeBlocked):
    """已选择自己开始演出，超时由现有任务交回。"""


def watch_wait(*, items, env=None, sleep=time.sleep, clock=time.monotonic):
    from agent.production.loop.pause_flag import hold
    from agent.production.runtime.unread_story import notify

    try:
        limit = max(15., float(preferences.get('GKH_PRODUCE_LIVE_TIMEOUT_S', env=env) or 60))
    except ValueError:
        limit = 60.
    notify('等待手动开始演出', f'在游戏内点开始，看完后自动继续。{limit:.0f} 秒后仍未开始则停止任务。')
    # 不写等候文件、不碰游戏窗口。连续两次离开曲目页才交回。
    with hold():
        started, away = clock(), 0
        while clock() - started < limit:
            sleep(3.)
            away = away + 1 if start_point(*items()) is None else 0
            if away >= 2:
                return 'user'
    raise LiveWatchTimeout(f'等待手动开始演出超过 {limit:.0f} 秒')


class LiveDriver:
    def __init__(self, env=None, clock=time.monotonic, *, sleep=time.sleep):
        self.env = os.environ if env is None else env
        self.clock, self.sleep = clock, sleep
        self.last = None

    @property
    def preference(self):
        return mode(self.env)

    def _reset(self, now):
        self.last = self.reveal_at = now
        self.watched = self.noted = False
        self.reveals = self.skip_taps = 0
        self.skip_at = float('-inf')

    def step(self, w, h, items, tap, shoot, img=None):
        now = self.clock()
        if self.last is None or now - self.last > NEW_LIVE_GAP_S:
            self._reset(now)
        self.last = now
        setting = self.preference
        skipping = setting in ('pick', 'auto')
        if skipping:
            if (button := find_confirm(items)) is not None:
                tap(*button)
                return 'confirm'
            if self.skip_taps < REVEAL_MAX and now - self.skip_at >= SKIP_RETAP_S:
                if (button := find_skip(w, h, items) or find_skip_icon(img)) is not None:
                    tap(*button)
                    self.skip_at = now
                    self.skip_taps += 1
                    return 'skip'
        if (button := start_point(w, h, items)) is not None:
            if setting == 'watch':
                if not self.watched:
                    watch_wait(items=shoot, env=self.env, sleep=self.sleep, clock=self.clock)
                    self.watched, self.last = True, self.clock()
                return 'watched'
            tap(*button)
            return 'start'
        if setting == 'watch' and not (self.watched or self.noted) and now - self.reveal_at >= NO_START_PAGE_S:
            from agent.production.runtime.unread_story import notify

            notify('演出已经开始', '未出现曲目页，等演出结束后手选照片。')
            self.noted = True
            return 'noted'
        if skipping and self.reveals < REVEAL_MAX and now - self.reveal_at >= REVEAL_S:
            tap(w // 2, h // 2)
            self.reveal_at = now
            self.reveals += 1
            return 'reveal'


def driver():
    if (active := _current.get()) is None:
        active = LiveDriver(), None
        _current.set(active)
    return active[0]
