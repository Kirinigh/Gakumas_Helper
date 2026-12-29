"""记录一次操作的分次观察。页面类型、节拍和回执字段参照
matto49/hiro-gakumas-hero df0d2ae9 exec/step.py (AGPL-3.0-or-later)。
"""

import logging
from dataclasses import field, dataclass

import cv2
import numpy as np

from agent.production.produce import ops
from agent.production.devices.active import clock as now
from agent.production.devices.active import sleep, device

KINDS = ('open', 'advance', 'commit')
SETTLE_MAX = 3.
BACKOFF = (.5, 1.5)
GONE_ROI_DIFF = ops.ROI_DIFF_THRESHOLD
SCREEN_SAME = 8.
MIN_CHECKS = 2


@dataclass
class StepResult:
    name: str
    kind: str
    ok: bool = False
    reason: str = 'unconfirmed'
    taps: list[list[int]] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    img: np.ndarray | None = None
    frames: list[str] = field(default_factory=list)
    seconds: float = 0.

    @property
    def retries(self):
        return max(0, len(self.taps) - 1)

    def record(self):
        return dict(name=self.name, step_kind=self.kind, ok=self.ok, reason=self.reason, taps=self.taps,
                    attempts=self.attempts, frames=self.frames, seconds=self.seconds)


def _want_frames(forced):
    # Maa 的任务日志已接管画面，关键步骤不另存第二份截图。
    return False


def _screen_diff(a, b):
    return ops.roi_diff(cv2.resize(a, (180, 320)), cv2.resize(b, (180, 320)))


def _same_target(kind, baseline, observed, roi, still_there):
    if still_there is not None:
        return still_there(observed)
    if ops.roi_diff(baseline, observed, roi) > GONE_ROI_DIFF:
        return False
    return kind != 'advance' or _screen_diff(baseline, observed) < SCREEN_SAME


def press(name, target, *, expect, kind, retries=2, settle=True, roi=None, timeout=5., still_there=None,
          shoot=None, click=None, clock=now, sleep=sleep, log=None):
    """交易只发一次。展开和推进操作只在前一笔已送达、原目标还在时允许补点。"""
    if kind not in KINDS:
        raise ValueError(f'未知动作类型 {kind!r}')
    controls = dict(shoot=shoot or device.screenshot, clock=clock, sleep=sleep)
    point = ops.center(target)
    area = target if roi is None else roi
    result = StepResult(name, kind)
    start = clock()
    baseline = None
    limit = 1 if kind == 'commit' else 1 + max(retries, 0)
    for index in range(limit):
        record = dict(n=index+1, xy=list(point), settled=None, settle_s=0.)
        result.attempts.append(record)
        if index:
            record['backoff_s'] = BACKOFF[min(index, len(BACKOFF)) - 1]
            sleep(record['backoff_s'])
        if settle:
            still = ops.wait_stable(roi=area, timeout=SETTLE_MAX, **controls)
            result.img = still.img
            record.update(settled=still.changed, settle_s=round(still.waited_s, 3))
        else:
            result.img = ops.read_frame(controls['shoot'])

        if not index:
            baseline = result.img
        elif expect(result.img):
            result.ok = True
            result.reason = record['skipped'] = 'late'
            break
        elif not _same_target(kind, baseline, result.img, area, still_there):
            result.reason = record['skipped'] = 'gone'
            break

        result.taps.append(ops.dispatch(click or device.click, point))
        seen = ops.observe(lambda img: 'confirmed' if expect(img) else None, timeout, min_checks=MIN_CHECKS, **controls)
        result.img = seen.img
        record.update(waited_s=round(seen.waited_s, 3), confirmed=seen.changed)
        if seen.changed:
            result.ok, result.reason = True, seen.reason
            break

    result.seconds = round(clock() - start, 3)
    if log is not None:
        try:
            log('step_press', **result.record())
        except Exception as error:
            # 写诊断失败不能让宿主重发刚完成的操作。
            logging.getLogger(__name__).warning('%s 操作日志未写入 %s', name, error)
    return result
