"""轮间正常离店失败时，沿用同一 Maa 会话完成结束流程。

模板、节拍与日期切换处理参考 matto49/hiro-gakumas-hero df0d2ae9
produce/interval_exit.py (AGPL-3.0-or-later)，模板源自 KAA (GPL-3.0)。
"""

from .ops import dispatch
from ..loop.errors import HandBack
from ..devices.active import clock as now
from ..devices.active import sleep, device
from ..vision.ui_templates import tpl

TIMEOUT = 30.
BLANK_TAP = (12, 12)


def _forced_title(img):
    from ..vision import pages
    from ..loop.date_change import is_forced_title

    return (getattr(img, 'shape', None) is not None and pages.dialog_header(img) is not None
            and is_forced_title(pages.read_dialog(img)))


def end_interval(*, timeout=TIMEOUT, clock=now):
    deadline = clock() + timeout
    while clock() < deadline:
        image = device.screenshot()
        if _forced_title(image):
            raise HandBack('轮间遇到日期切换或数据更新，交回主循环续跑', kind='forced_title', category='date_change')
        if tpl('InProduce.HifIntervalConfirm.Title').find(image) is not None:
            target = tpl('InProduce.HifIntervalConfirm.ButtonConfirm').find(image)
        else:
            target = tpl('InProduce.HifInterval.ButtonEnd').find(image)
            if target is None and not tpl('InProduce.HifInterval.Title').exists(image):
                return True
        dispatch(device.click, target.rect.center if target else BLANK_TAP)
        sleep(1. if target else .3)
    return False
