"""账号开放状态。字段和证据优先级参照 matto49/hiro-gakumas-hero
df0d2ae9 state/unlocks.py (AGPL-3.0-or-later)。不从等级推断开放情况。
"""

import math
import time
import logging

logger = logging.getLogger(__name__)
OPEN = 'open'
LOCKED = 'locked'
UNKNOWN = 'unknown'
NAMES = {'hajime': '初', 'nia': 'N.I.A', 'hif': 'H.I.F'}


def label(feature: str) -> str:
    name = feature.rsplit('.', 1)[-1]
    if feature.startswith('modes.'):
        return NAMES.get(name, name)
    return name


class FeatureLocked(RuntimeError):
    def __init__(self, feature: str, hint: str | None = None):
        self.feature = feature
        self.hint = hint
        suffix = f'（{hint}）' if hint else ''
        super().__init__(f'{label(feature)} 还没解锁{suffix}')


def empty() -> dict:
    return dict(modes={}, features={})


def _node(arch, feature):
    # difficulty.nia.master 是一个键，不能将难度拆成嵌套表。
    category, _, key = feature.partition('.')
    entries = (arch or {}).get(category) or {}
    return entries.get(key) or {}


def state_of(arch: dict, feature: str) -> str:
    return _node(arch, feature).get('state') or UNKNOWN


def hint_of(arch: dict, feature: str) -> str | None:
    return _node(arch, feature).get('hint')


def checked_at_of(arch: dict, feature: str) -> float | None:
    timestamp = _node(arch, feature).get('checked_at')
    if type(timestamp) in (int, float) and math.isfinite(timestamp):
        return float(timestamp)
    return None


def merge(old: dict, new: dict) -> dict:
    """只更新有新证据的项目。已确认开放的入口再次判锁需带解锁提示。"""
    result = empty()
    for category, entries in result.items():
        entries.update((old or {}).get(category) or {})
        for key, update in ((new or {}).get(category) or {}).items():
            previous = (entries.get(key) or {}).get('state')
            state = update.get('state') or UNKNOWN
            hint = update.get('hint')
            if state == UNKNOWN and previous not in (None, UNKNOWN):
                continue
            if previous == OPEN and state == LOCKED and not hint:
                continue
            entries[key] = dict(state=state, hint=hint)
            if update.get('checked_at') is not None:
                entries[key]['checked_at'] = update['checked_at']
    if (old or {}).get('checked_at'):
        result['checked_at'] = old['checked_at']
    return result


def _open_store():
    from agent.production.store import open_store

    return open_store()


def load() -> dict:
    try:
        archive = _open_store()
        return empty() if archive is None else archive.unlocks()
    except Exception as exc:
        logger.info('开放档案不可用，按未知状态处理。%s', exc)
        return empty()


def record(feature: str, state: str, hint: str | None = None) -> None:
    try:
        archive = _open_store()
        if archive is None or not archive.current_account():
            return
        category, _, key = feature.partition('.')
        evidence = dict(state=state, hint=hint)
        if state == LOCKED:
            evidence['checked_at'] = time.time()
        archive.save_unlocks({category: {key: evidence}})
    except Exception as exc:
        logger.warning('写入开放状态失败 %s=%s，%s', feature, state, exc)
