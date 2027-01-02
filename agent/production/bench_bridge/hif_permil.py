"""Local HIF preview arithmetic and the factors shared with Live Core.

Equations and stage constants from matto49/hiro-gakumas-hero df0d2ae9,
bench_bridge/hif_permil.py (AGPL-3.0-or-later). Only Live Core reconciles
and persists an account bonus in a running exam.
"""

import math
from ctypes import c_float
from statistics import median
from dataclasses import dataclass

ATTRS = ('Vo', 'Da', 'Vi')
DEFAULT_A, A_MAX = 500, 1000
S_MIN, S_MAX, FALLBACK_S = 200, 2000, 1900
_STAGES = {
    'qualify-1': ('produce-007', 'mid1', 50, 70),
    'qualify-2': ('produce-007', 'mid2', 200, 145),
    'qualify-3': ('produce-007', 'final', 400, 215),
    'r1': ('produce-008', 'mid1', 600, 270),
    'r2': ('produce-008', 'final', 800, 325),
}


def star_bonus(stage, star):
    if stage not in _STAGES or star is None:
        return None
    _, _, line, width = _STAGES[stage]
    value = int(star)
    if value < line:
        return S_MIN + (800 * value + line - 1) // line
    return min(S_MAX, 1000 + (1000 * (value - line) + width - 1) // width)


def effective(base, a, s, v=0):
    """Round at each float32 boundary, including the final division by ten."""
    def factor(permil):
        return c_float(1 + c_float(permil / 1000).value).value

    with_account = c_float(base * factor(a)).value
    combined = c_float(with_account * factor(s + v)).value
    return 10 * math.ceil(c_float(combined / 10).value)


def in_range(base, value, v=0):
    """Hiro's plausible envelope for readings checked against the base curve."""
    return effective(base, 0, S_MIN, v) * 0.98 <= value <= effective(base, A_MAX, S_MAX, v) * 1.02


def base_for(card, stage, params):
    if not card or stage not in _STAGES or not all((params or {}).get(name) for name in ATTRS):
        return None
    from agent.production.search.exam_env import audition_row

    from .tower import score_bonus_permils

    mode, step, _, _ = _STAGES[stage]
    try:
        config = audition_row(card, mode, step, None)['produceExamBattleConfigId']
        values = score_bonus_permils(config, [int(params[name]) for name in ATTRS])
    except (LookupError, ValueError, TypeError, OSError):
        return None
    return dict(zip(ATTRS, values))


@dataclass(frozen=True)
class Resolved:
    permil: dict | None
    source: str
    a: int
    s: int | None


def _fit(observed, low, high, estimate, at):
    hits = [n for n in range(low, high + 1) if all(at(attr, n) == value for attr, value in observed.items())]
    if hits:
        return hits[len(hits) // 2]
    return min(high, max(low, estimate))


def resolve(base, seen, *, star, stage, a=DEFAULT_A, v=0, trusted=None):
    """Preview the next drink decision. Estimated rates stay distinguishable from known rates."""
    def positive(readings):
        return {k: int(x) for k, x in (readings or {}).items() if k in ATTRS and x and int(x) > 0}

    brief = positive(trusted)
    readings = positive(seen) | brief
    if not all(int((base or {}).get(k) or 0) > 0 for k in ATTRS):
        return Resolved(readings, '读数', a, None) if len(readings) == 3 else Resolved(None, '无', a, None)
    values = {k: int(base[k]) for k in ATTRS}
    usable = {k: x for k, x in readings.items() if in_range(values[k], x, v)}
    bonus = star_bonus(stage, star)
    source = '推算'
    overrides = {}
    if bonus is None:
        if usable:
            ratio = median(x / values[k] for k, x in usable.items())
            estimate = round((ratio / (1 + a / 1000) - 1) * 1000) - v
            bonus = _fit(usable, S_MIN, S_MAX, estimate, lambda k, n: effective(values[k], a, n, v))
            source = '读数定スター性加成'
        else:
            source, bonus = '估算（スター性和倍率都没读到）', FALLBACK_S
    elif usable:
        correction = {k: x / effective(values[k], a, bonus, v) for k, x in usable.items()}
        mismatch = {k: usable[k] for k, ratio in correction.items() if abs(ratio - 1) > 0.02}
        ratios = correction.values()
        if len(mismatch) == len(usable) >= 2 and max(ratios) - min(ratios) <= 0.01:
            estimate = round(((1 + a / 1000) * median(ratios) - 1) * 1000)
            a = _fit(usable, 0, A_MAX, estimate, lambda k, n: effective(values[k], n, bonus, v))
            source = f'推算（A 按读数修正为 {a}）'
        elif mismatch:
            source, overrides = '推算 + 读数', mismatch
    if accepted := {k: x for k, x in brief.items() if k in usable}:
        overrides.update(accepted)
        source = '说明页读数' if len(accepted) == 3 else source + ' + 说明页'
    projection = {k: effective(value, a, bonus, v) for k, value in values.items()}
    return Resolved(projection | overrides, source, a, bonus)
