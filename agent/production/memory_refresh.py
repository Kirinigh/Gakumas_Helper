"""开局补扫的时限及编成异常。依据 matto49/hiro-gakumas-hero
df0d2ae9 memory_refresh.py（AGPL-3.0-or-later）。后续续扫归 GKH 培育任务。
"""

from datetime import datetime, timedelta

BUDGET_S = 180
STALE_AFTER = timedelta(days=1)


class FormationMayHaveChanged(RuntimeError):
    """选择页意外关闭，保留编成现场。"""


class LeftMemoryPicker(RuntimeError):
    """仍停在详情页，不能按选择页操作。"""


def ensure_fresh(style, *, store, run_scan, budget_s=BUDGET_S, now=None):
    """只补本局流派及共通分片。上次中断的分片即使刚写入也要补。"""
    from .state.memory_slices import slices_for_plan

    current = now or datetime.now()
    coverage = store.slice_coverage()

    def fresh(key):
        row = coverage.get(key) or {}
        if not row.get("complete"):
            return False
        try:
            last = datetime.strptime(row.get("scanned_at") or "", "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            return False
        return current - last <= STALE_AFTER

    due = [key for key in slices_for_plan(style) if not fresh(key)]
    result = (run_scan(due, budget_s) or {}) if due else {}
    return {"scanned": due, "pending": list(result.get("pending") or [])}
