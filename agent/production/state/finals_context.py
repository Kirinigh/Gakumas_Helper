"""本战首轮实际信息。存档约定来自 matto49/hiro-gakumas-hero
df0d2ae9 state/finals_context.py (AGPL-3.0-or-later)。
"""

import logging
from pathlib import Path
from contextlib import suppress

from agent.production import preferences

from .idol_locks import _load, _write_atomic

# 培育入口按场清空和恢复同一个字典，持有引用的轮间策略必须同步看到更新。
CONTEXT: dict = {}
CONTEXT_FILE = 'finals_context.json'


def note_exam(label: str, *, deck=None, drinks=None, permil=None, max_hp=None, trace_dir=None) -> None:
    if label != 'r1':
        return
    update = {}
    if deck is not None:
        update['deck'] = list(map(list, deck))
    if drinks is not None:
        update['drinks'] = list(drinks)
    if max_hp:
        update['max_hp'] = int(max_hp)
    if permil:
        update['permil'] = {attr: int(value) for attr, value in permil.items() if value}
    CONTEXT.update(update)
    if trace_dir is not None:
        with suppress(OSError):
            _write_atomic(Path(trace_dir) / CONTEXT_FILE, CONTEXT)
    _notify_sim(label, permil, trace_dir)


def _notify_sim(label, permil, trace_dir):
    if preferences.get('GKH_SIM') == '0':
        return
    try:
        from agent.production.sim.interval import on_context

        on_context(label, permil=permil, trace_dir=trace_dir)
    except Exception:
        # 预热只缩短后续推算时间。实际牌组、饮料及倍率仍可独立恢复。
        logging.getLogger(__name__).debug('本战第二轮未预热', exc_info=True)


def load_context(trace_dir) -> dict:
    if saved := _load(Path(trace_dir) / CONTEXT_FILE):
        CONTEXT.update(saved)
        # 读档只切换缓存所属目录，不重复启动 R2 预热。
        _notify_sim('r1', None, trace_dir)
    return CONTEXT
