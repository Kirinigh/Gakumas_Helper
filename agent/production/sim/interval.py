"""Round-one observations, paired planning and persistence for one HIF visit.

Plan keys and the existing local cache layout follow matto49/hiro-gakumas-hero
df0d2ae9, sim/interval.py (AGPL-3.0-or-later).
"""

import pickle
import logging
from pathlib import Path

from agent.production.state.finals_context import CONTEXT

from .gains import (
    SPARE_P_VALUE,
    reroll_ev,
    drink_step,
    take_gains,
    drink_gains,
    drink_price,
    shelf_value,
    start_gains,
    value_hp_target,
)
from .playout import OUENBOU_SIZE, R2Setup, _with, evaluate, bare_exam
from .planning import (
    INTERVAL_FILL_22,
    INTERVAL_RECOVER_FIRST,
    INTERVAL_REFRESH_YIELD,
    fill_order,
    plan_tiered,
    recover_cost,
    _card_rule_key,
    recover_target,
)

__all__ = [
    'CONTEXT', 'SPARE_P_VALUE', 'drink_gains', 'drink_price', 'drink_step', 'reroll_ev',
    'shelf_value', 'start_gains', 'take_gains', 'value_hp_target', 'OUENBOU_SIZE',
    'R2Setup', '_with', 'bare_exam', 'evaluate', 'INTERVAL_FILL_22', 'INTERVAL_RECOVER_FIRST',
    'INTERVAL_REFRESH_YIELD', '_card_rule_key', 'fill_order', 'plan_tiered', 'recover_cost',
    'recover_target', 'on_context', 'save_interval_cache', 'load_interval_cache',
]

INTERVAL_CACHE_FILE = 'interval_cache.pkl'
STATE_DIR = None
_log = logging.getLogger(__name__)


def on_context(label, *, permil=None, trace_dir=None):
    """Called only after finals_context has recorded or restored the first exam."""
    global STATE_DIR
    if label != 'r1':
        return
    if trace_dir is not None:
        STATE_DIR = Path(trace_dir)
    if not (permil and CONTEXT.get('deck') and CONTEXT.get('max_hp') and CONTEXT.get('permil')):
        return
    from .resource import prewarm
    from ..brain.decision_common import _sim_ready

    if _sim_ready():
        prewarm('r2', deck=CONTEXT['deck'], max_hp=CONTEXT['max_hp'], permil=CONTEXT['permil'])


class _LocalPlan(pickle.Unpickler):
    """The on-disk visit contains only ordinary containers, sets, tuples and scalar values."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError('轮间缓存不包含可执行对象')


def save_interval_cache(obj):
    if STATE_DIR is None or not CONTEXT:
        return
    path = Path(STATE_DIR) / INTERVAL_CACHE_FILE
    pending = path.with_suffix('.tmp')
    try:
        pending.write_bytes(pickle.dumps(obj, protocol=4))
        pending.replace(path)
    except (OSError, pickle.PickleError, TypeError):
        _log.debug('轮间缓存未保存', exc_info=True)


def load_interval_cache():
    # A resumed run may have discarded its earlier state after a new day was
    # observed. An old path must never revive that plan by mode and step alone.
    if STATE_DIR is None or not CONTEXT:
        return None
    try:
        with (Path(STATE_DIR) / INTERVAL_CACHE_FILE).open('rb') as handle:
            visit = _LocalPlan(handle).load()
    except (OSError, pickle.PickleError, EOFError, ValueError, TypeError, OverflowError):
        return None
    return visit if isinstance(visit, dict) else None
