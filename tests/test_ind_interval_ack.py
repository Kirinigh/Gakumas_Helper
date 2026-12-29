"""轮间商店与主循环交接时，迟到、残留和被打断的本战确认。"""

from types import SimpleNamespace as Obj

import pytest
from test_ind_prodintervals import TITLE, _frame

from agent.production.produce import shop, interval
from agent.production.runtime import guard
from agent.production.contracts import Action, ActionKind
from agent.production.vision.ocr import Box, Text
from agent.production.loop.errors import ResumeBlocked
from agent.route.hiro_cultivation import _hiro_interval_execution
from agent.production.devices.base import DeviceError
from agent.production.runtime.loop import Runtime
from agent.production.runtime.frame import Frame

END = shop.END_TAP
GO = (517, 1155)
# In the late case the left white pill is present throughout the shop's 5s wait.
# Hiro tap_end uses the right fallback before the labelled interrupt takes over.
EARLY_GO = [shop.CONFIRM_TAP] * 5


class Interval:
    """Only labels, the clock and the Maa endpoint are simulated."""

    def __init__(self, monkeypatch, *, late=False, next_at=12., interrupted=False):
        self.now, self.taps = 0., []
        self.times = []
        self.next_at, self.late, self.interrupted = next_at, late, interrupted
        self.idle, self.dialog, self.blank = _frame(shelf=True), _frame(dialog=True), _frame()
        self.opening = self.dialog.copy()
        self.opening[1120:, 360:] = 0
        endpoint = Obj(name='offline', tap=self.tap)
        self.rt = Runtime(endpoint, self.classify, clock=lambda: self.now, sleep=self.sleep)
        self.rt.screen.shot = self.shot
        monkeypatch.setattr(guard, 'screen_texts', lambda image, region: self.rt.screen.frame.texts)

    def sleep(self, dt):
        self.now += dt

    def tap(self, x, y):
        self.taps.append((x, y))
        self.times.append(self.now)
        return len(self.taps)

    def classify(self, image):
        if image is self.blank:
            return Obj(name='HIF_EXAM_BRIEFING')
        return Obj(name=interval.PAGE if image is self.idle else 'DIALOG')

    def shot(self):
        if not self.taps:
            image, kind, labels = self.idle, None, [TITLE]
        elif self.interrupted and self.now >= 7:
            image, kind, labels = self.dialog, 'other', [('メンテナンス中', 360, 650)]
        elif self.now >= self.next_at:
            image, kind, labels = self.blank, None, []
        elif self.late and self.now - self.started < 5.5:
            image, kind, labels = self.opening, 'other', [('キャンセル', 200, 1160)]
        else:
            image, kind = self.dialog, 'interval_end'
            labels = [('インターバル終了確認', 300, 630), ('キャンセル', 200, 1160), ('本戦へ', *GO)]
        f = Frame(image, self.now)
        f.texts = [Text(s, Box(x-20, y-10, x+20, y+10)) for s, x, y in labels]
        f.has_dialog = kind is not None
        f.dialog = dict(kind=kind, title=labels[0][0], danger=False, y=630) if kind else None
        self.rt.screen.frame = f
        return f

    def execute(self, action, fields):
        return interval.execute_interval(action, fields, shoot=lambda: self.shot().img,
                                         click=self.rt.device.tap, clock=self.rt.clock, sleep=self.sleep,
                                         ocr=lambda image: self.rt.screen.frame.boxes, calib=False)

    def leave(self):
        self.started = self.now
        run = _hiro_interval_execution(self.rt, self.execute)
        return run(Action(ActionKind.INTERVAL_END), {})


@pytest.mark.parametrize('late', [False, True])
def test_end_confirmation_survives_handover_from_shop_to_runtime(monkeypatch, late):
    visit = Interval(monkeypatch, late=late)
    result = visit.leave()
    assert result.ok and result.page_after == 'HIF_EXAM_BRIEFING'
    assert visit.taps == [END] + (EARLY_GO + [GO] * 4 if late else [GO] * 10)
    assert result.taps == [list(tap) for tap in visit.taps]
    assert all(b > a for a, b in zip(visit.times[1:], visit.times[2:]))
    assert visit.now >= visit.next_at


def test_lingering_confirmation_keeps_normal_stop_notice(monkeypatch):
    visit = Interval(monkeypatch, interrupted=True)
    with pytest.raises(ResumeBlocked, match='维护'):
        visit.leave()
    assert visit.taps[0] == END and set(visit.taps[1:]) == {GO}
    assert max(visit.times) < 7
    assert visit.rt.interval_exit_wait is None


@pytest.mark.parametrize('unknown', [shop.CONFIRM_TAP, GO])
def test_uncertain_late_confirmation_is_not_retried_or_counted(monkeypatch, unknown):
    visit = Interval(monkeypatch, late=True)

    def send(x, y):
        job = visit.tap(x, y)
        if (x, y) == unknown:
            raise DeviceError('unknown')
        return job

    visit.rt.raw_device.tap = send
    with pytest.raises(DeviceError, match='unknown'):
        visit.leave()
    assert visit.taps == [END] + (EARLY_GO if unknown == GO else []) + [unknown]
    assert not getattr(visit.rt, 'interval_end_count', 0)
    assert getattr(visit.rt, 'interval_exit_wait', None) is None


def test_unobserved_exit_times_out_without_blocking_the_next_visit(monkeypatch):
    visit = Interval(monkeypatch, next_at=float('inf'))
    result = visit.leave()
    assert not result.ok and result.taps == [list(tap) for tap in visit.taps]
    assert visit.taps[0] == END and set(visit.taps[1:]) == {GO}
    assert visit.rt.interval_exit_wait is None
    # The next visit to the shop has its own end button and late confirmation.
    visit.taps.clear()
    visit.next_at, visit.late = visit.now + 12., True
    assert visit.leave().ok
    assert visit.taps == [END] + EARLY_GO + [GO] * 4
