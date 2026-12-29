"""首页续跑标记。页面分发和考试重入由 route.cultivation_dispatch 统一处理。

识别区域和关键字对照 matto49/hiro-gakumas-hero df0d2ae9
produce/handlers.py (AGPL-3.0-or-later)，模板源自 KAA (GPL-3.0)。
"""

from ..vision.textnorm import fold, contains

ONGOING = 'プロデュース中'
ONGOING_BOX = (179, 937, 551, 1091)
ONGOING_PAD = 20


def _ongoing_box():
    from ..vision.ui_templates import box

    try:
        region = box('Produce.BoxProduceOngoing')
        return region.x1, region.y1, region.x2, region.y2
    except (LookupError, ValueError, OSError):
        return ONGOING_BOX


def _in_ongoing_box(t, rect):
    if getattr(t, 'rect', None) is None:
        return False
    left, top, right, bottom = rect
    pos = t.rect.center
    return left - ONGOING_PAD <= pos.x <= right + ONGOING_PAD and top - ONGOING_PAD <= pos.y <= bottom + ONGOING_PAD


def _is_ongoing_text(text):
    # 模糊匹配可以容忍片假名误读，但缺少“中”是另一个入口。
    return '中' in fold(text) and contains(text, ONGOING)
