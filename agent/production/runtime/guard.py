"""检查点击点和当前弹窗，再交由任务已有的 Maa 设备执行。

危险词、判据和提示对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/guard.py
（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

from contextlib import suppress, contextmanager

from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.frame import Frame, Screen, screen_texts
from agent.production.vision.textnorm import contains

FRESH_S = .5
TAP_ROI = 160, 40
PAD = 6
HARD_WORDS = ('ジュエル', '購入', '課金', '有償', '破棄', 'リタイア')
SAFE_ON_DANGER = ('キャンセル', '閉じる')


class DangerBlocked(ResumeBlocked):
    """保留当前画面，交给外层处理。"""


def word_at(frame: Frame, x: int, y: int):
    """局部识别返回的是整帧坐标，命中文字框时无需再加区域偏移。"""
    height, width = frame.img.shape[:2]
    dx, dy = TAP_ROI
    left, top = max(x - dx, 0), max(y - dy, 0)
    cols, rows = min(x + dx, width) - left, min(y + dy, height) - top
    if cols > 0 and rows > 0:
        for row in screen_texts(frame.img, (left, top, cols, rows)):
            box = row.rect
            if box.x1 - PAD <= x <= box.x2 + PAD and box.y1 - PAD <= y <= box.y2 + PAD:
                return row.text
    return None


def _dialog_term(dialog, words):
    title, body = dialog['title'], dialog.get('body', '')
    if words and (dialog.get('kind') == 'retry_confirm' or '再挑戦' in title + body):
        from .tower import DIALOG_WORDS, retry_cost

        if words == DIALOG_WORDS:
            return retry_cost(dialog)
    return next((term for term in words if term in title or term in body), None)


def check_tap(screen: Screen, x, y, dialog_words=()):
    frame = screen.frame
    if frame is None or screen.clock() - frame.t > FRESH_S:
        # 必须通过调用者的 screen 刷新，保留原窗口、来源及尺寸复核。
        frame = screen.shot()
    word = word_at(frame, x, y) or ''
    dialog = frame.dialog if frame.has_dialog else None
    if dialog is not None and not any(label in word for label in SAFE_ON_DANGER):
        title = dialog['title']
        reason = None
        if dialog['danger']:
            reason = f'危险弹窗「{title}」开着'
        elif term := _dialog_term(dialog, dialog_words):
            reason = f'弹窗「{title}」含「{term}」'
        if reason:
            raise DangerBlocked(f'{reason}，只能点キャンセル：拦下 ({x}, {y}) {word or "（空白处）"}')
    if word:
        for term in HARD_WORDS:
            if contains(word, term):
                raise DangerBlocked(f'要点的「{word}」含「{term}」：拦下 ({x}, {y})')


class GuardedDevice:
    """仅借用已受权限和回执检查的 Maa 方法，不缓存可能被当前操作临时绑定的 tap。"""

    PASS = frozenset(('screenshot', 'swipe', 'alive', 'orientation', 'connect', 'close'))

    def __init__(self, device, screen, dialog_words=()):
        self._device = device
        self._screen = screen
        self._dialog_words = dialog_words
        self.name = device.name
        self.on_tap = None
        self._tap_checks = []

    @contextmanager
    def check_plain_taps(self, check):
        """Run a scoped target check after any frame refresh, before a plain tap."""
        self._tap_checks.append(check)
        try:
            yield
        finally:
            self._tap_checks.pop()

    def _before_tap(self, x, y):
        check_tap(self._screen, x, y, self._dialog_words)
        if self.on_tap is not None:
            # 可选的诊断存帧失败不影响正常派发。权限、发送和回执异常由调用方处理。
            with suppress(Exception):
                self.on_tap(x, y)

    def tap(self, x, y):
        self._before_tap(x, y)
        for check in self._tap_checks:
            check(x, y)
        return self._device.tap(x, y)

    def tap_with_receipt(self, x, y, submit):
        """在最新画面上复核并登记本次操作，派发与回执由原任务拥有。"""
        self._before_tap(x, y)
        return submit(x, y, dispatch=self._device.tap)

    def __getattr__(self, name):
        if name not in self.PASS:
            raise AttributeError(name)
        return getattr(self._device, name)
