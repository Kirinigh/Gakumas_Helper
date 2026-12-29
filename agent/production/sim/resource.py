"""Paired estimates for the next exam after a purchase, swap or reward.

Reference opening, cutoffs and seed sequence from matto49/hiro-gakumas-hero
df0d2ae9 sim/resource.py (AGPL-3.0-or-later).
"""

from math import sqrt
from statistics import fmean

from agent.production.state.produce import ATTRS
from agent.production.state.knowledge import FINALS_REFERENCE_PERMIL

from . import playout
from .planning import _diff

POLICY = 'community'
BATCHES = (16, 32, 64, 100)
R1_TEMPLATE = 'campus-20261019/r1-opening'
R2_TEMPLATE = playout.TEMPLATE
REFERENCE_PERMIL = dict(Vo=26000, Da=23000, Vi=16000)
# Keep duplicates and upgrade levels in their original instance order. Never
# export these comparison-only cards to the route's observed deck.
REFERENCE_DECK = [
    ('p_card-02-men-2_111', 1), ('p_card-00-sup-3_027', 2), ('p_card-02-men-2_052', 0),
    ('p_card-02-act-2_062', 1), ('p_card-02-men-2_057', 2), ('p_card-02-ido-3_105', 1),
    ('p_card-02-men-3_002', 1), ('p_card-02-men-3_040', 1), ('p_card-02-men-1_006', 1),
    ('p_card-02-sup-3_178', 1), ('p_card-02-act-1_037', 1), ('p_card-02-men-2_004', 0),
    ('p_card-02-men-2_100', 1), ('p_card-02-act-3_045', 1), ('p_card-02-act-1_071', 0),
    ('p_card-02-men-1_006', 1), ('p_card-02-men-2_008', 0), ('p_card-02-men-1_006', 1),
    ('p_card-02-act-2_047', 0), ('p_card-02-act-3_039', 1), ('p_card-02-men-1_031', 1),
    ('p_card-02-men-2_056', 1), ('p_card-02-sup-3_094', 1),
]


def setup_for(exam: str, *, deck, drinks, hp, max_hp, permil=None):
    notes = []
    if not deck:
        notes.append('牌组没记账：用参考牌组')
    rates = {attr: value for attr, value in (permil or {}).items() if value}
    if not rates:
        rates = dict(REFERENCE_PERMIL if exam == 'selection' else FINALS_REFERENCE_PERMIL)
        notes.append('倍率没有：用参考倍率')
    lowest = min(rates.values())
    for attr in ATTRS:
        rates.setdefault(attr, lowest)
    setup = playout.R2Setup(
        deck=list(map(tuple, deck or REFERENCE_DECK)), drinks=list(filter(None, drinks)),
        hp=hp, max_hp=max_hp, permil=rates, fill=exam == 'r2',
        template=R1_TEMPLATE if exam == 'r1' else R2_TEMPLATE,
    )
    return setup, notes


def adaptive_eval(setups, *, threshold=2.0, batches=BATCHES, workers=4, policy=POLICY, **options):
    """Reuse prior paired outcomes. Stop on clear gains or an unpromising upper projection."""
    samples = [[] for _ in setups]
    previous, estimates = 0, []
    for count in batches:
        results = playout.evaluate(setups, range(previous, count), policy, workers=workers, **options)
        estimates = []
        for scores, row in zip(samples, results, strict=True):
            scores.extend(row['scores'])
            gain, error = _diff(samples[0], scores)
            estimates.append(dict(n=count, mean=round(fmean(scores)), gain=round(gain), gain_se=round(error)))
        if len(estimates) < 2:
            break
        best = max(estimates[1:], key=lambda row: row['gain'])
        ratio = best['gain'] / max(1, best['gain_se'])
        if count >= 32 and ratio > threshold:
            break
        if ratio * sqrt(batches[-1] / count) < 0.75 * threshold:
            break
        previous = count
    return estimates


_warmed = set()


def _warm(opening):
    playout.bare_exam(opening)
    return True


def prewarm(exam, *, deck, max_hp, permil=None, workers=4):
    size = playout.sim_workers(workers)
    if size <= 1:
        return False
    setup, _ = setup_for(exam, deck=deck, drinks=[], hp=max_hp, max_hp=max_hp, permil=permil)
    key = setup.key()
    if key in _warmed:
        return False
    pool = playout._pool(size)
    for _ in range(size):
        pool.submit(_warm, setup)
    _warmed.add(key)
    return True
