"""日切换恢复只使用本机快速判页。参考 Hiro df0d2ae9 loop/assist.py (AGPL-3.0-or-later)。"""

import logging

logger = logging.getLogger(__name__)


def _default_quick(img):
    from agent.production.vision.quick import quick_page

    return quick_page(img)


class Assist:
    def __init__(self, phase: str, *, click, quick=None):
        self.phase = phase
        self.click = click
        self.quick = quick or _default_quick

    def step(self, img, boxes) -> bool:
        from agent.production.runtime.loop import _pass_through

        try:
            page = self.quick(img)
        except _pass_through():
            raise
        except Exception as error:
            logger.debug("%s 快速判页失败 %r", self.phase, error)
            return False
        target = page.get("tap") if page else None
        if target is None:
            return False
        # 派发失败应原样交回，不能作为“未识别”再点一次。
        self.click(*target)
        return True
