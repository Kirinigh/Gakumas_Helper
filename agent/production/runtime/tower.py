"""普通塔与重放共用现有 Maa 选层、重试和星数判定。

弹窗字段对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/tower.py
（AGPL-3.0-or-later）。挑战进度以 GKH 本次挑战序列为准。
"""

from agent.live_decision.live_core.tower import (
    MAX_TRIES,
    ENTRY_WAIT_S,
    RESULT_REDO_S,
    RETRY_COST_WORDS,
    TowerRun,
    FloorScroll,
    record_result,
    is_result_overlay,
)

__all__ = [
    'DIALOG_WORDS', 'ENTRY_WAIT_S', 'FloorScroll', 'MAX_TRIES', 'RESULT_REDO_S', 'RETRY_COST_WORDS',
    'TowerRun', 'is_result_overlay', 'record_result', 'retry_cost',
]

DIALOG_WORDS = RETRY_COST_WORDS


def retry_cost(dialog: dict | None) -> str | None:
    """沿用派发前检查的消耗词。未找到消耗词仍须由 Maa 核对免费重试目标。"""
    if not dialog:
        return '（没读到确认框）'
    label = (dialog.get('title') or '') + (dialog.get('body') or '')
    return next((word for word in DIALOG_WORDS if word in label), None)
