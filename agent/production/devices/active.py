"""把当前培育或考试的受控接口绑定到调用上下文。

调用约定和节拍对照 matto49/hiro-gakumas-hero df0d2ae9 devices/active.py
（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

import time
from threading import RLock
from contextlib import contextmanager
from contextvars import ContextVar

from .base import DeviceError

_session = ContextVar('production_session', default=None)
_recorder = ContextVar('production_click_recorder', default=None)
MAA_SESSION_OWNER = RLock()


class NoActiveDevice(RuntimeError):
    """调用者没有绑定 Maa 任务。"""


def current():
    """Return this caller's session without requiring an active device."""
    return _session.get()


def use(rt):
    _session.set(rt)


@contextmanager
def bound(rt):
    previous = _session.set(rt)
    try:
        yield rt
    finally:
        _session.reset(previous)


def active():
    return _session.get() is not None


def _current():
    rt = _session.get()
    if rt is None:
        raise NoActiveDevice('当前没有绑定 Maa 任务')
    return rt


@contextmanager
def record_click(tap):
    """仅旁听本会话中 Maa 已确认的点击，嵌套考试不会记作外层换牌。"""
    token = _recorder.set((_current(), tap))
    try:
        yield
    finally:
        _recorder.reset(token)


def clock():
    rt = _session.get()
    return rt.clock() if rt is not None else time.monotonic()


def sleep(seconds):
    rt = _session.get()
    if rt is None:
        return time.sleep(seconds)
    deadline = rt.clock() + seconds
    while True:
        rt.checkpoint()
        remaining = deadline - rt.clock()
        if remaining <= 0:
            return
        rt.sleep(min(remaining, .2))


def Loop(*, interval=.3):
    while True:
        rt = _session.get()
        if rt is not None:
            rt.checkpoint()
        yield
        (rt.sleep if rt is not None else time.sleep)(interval)


def page_name(img):
    rt = _session.get()
    return rt.classify(img).name if rt is not None else None


def fallback_click():
    """饮料面板查询的备用点击能力。Maa 没有第二条输入路径。"""
    return None


class _SessionDevice:
    def screenshot(self):
        return _current().screen.shot().img

    def click(self, x, y):
        rt = _current()
        x, y = int(x), int(y)
        owner = getattr(rt, 'raw_device', None)
        previous = getattr(owner, 'last_dispatch', None)
        job = rt.device.tap(x, y)
        if job is None:
            # 轮间记录回调可能不返回作业号，只能认本次同点的新回执。
            receipt = getattr(owner, 'last_dispatch', None)
            if (receipt is not None and receipt is not previous and receipt.status == 'succeeded'
                    and receipt.operation == 'post_click' and receipt.point == (x, y)
                    and type(receipt.receipt_id) is int and receipt.receipt_id > 0):
                job = receipt.receipt_id
        recorder = _recorder.get()
        if recorder is not None and recorder[0] is rt and type(job) is int and job > 0:
            recorder[1](x, y)
        return job

    def click_center(self):
        return self.click(360, 640)

    def double_click(self, x, y, interval=.4):
        # 首击回执不明时不派发第二次。两次都必须以设备错误交回未决状态，
        # 避免主循环将回执异常当作普通页面错误重新执行。
        from agent.live_decision.live_core.receipts import checked_job

        def once():
            result = self.click(x, y)
            try:
                return checked_job(result)
            except ValueError as error:
                raise DeviceError(str(error)) from error

        once()
        sleep(interval)
        return once()

    def swipe(self, x1, y1, x2, y2, duration=None, *, hold=0.):
        return _current().device.swipe(x1, y1, x2, y2, duration=.3 if duration is None else duration, hold=hold)


device = _SessionDevice()
