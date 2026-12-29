"""Paired HIF resource and interval simulations, independent of the live exam host.

Reference: matto49/hiro-gakumas-hero df0d2ae9, sim/interval.py
(AGPL-3.0-or-later). The fixture IDs, instance numbering, pairing order and
seed streams are part of the comparison protocol.
"""

import os
import json
import statistics
from copy import deepcopy
from math import sqrt
from uuid import NAMESPACE_OID, uuid5
from random import Random
from functools import partial, lru_cache
from collections import Counter, defaultdict
from dataclasses import field, replace, dataclass
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from agent.production.paths import resource, prepare_rules

from .env import clone, fast_apply
from .engine import Exam, rules

TEMPLATE = 'campus-20261019/r2-opening'
STAR_BASELINE_R2 = 800
OUENBOU_SIZE = 22
OUENBOU_BASICS = (
    'p_card-00-act-0_001', 'p_card-02-men-0_039', 'p_card-00-men-0_003', 'p_card-02-act-0_032', 'p_card-02-men-0_041',
    'p_card-00-act-0_002', 'p_card-02-men-0_011', 'p_card-02-act-0_037', 'p_card-02-men-0_012', 'p_card-02-act-0_038',
)


@dataclass
class R2Setup:
    """One candidate. Empty loadout fields remove template entries, None keeps them."""

    deck: list
    drinks: list
    hp: int
    max_hp: int
    permil: dict
    star: int | None = None
    template: str = TEMPLATE
    fill: bool = True
    items: tuple | None = None
    supports: tuple | None = None
    skills: tuple | None = None
    ouenbou_pool: tuple | None = None
    plan: int | None = None

    def key(self) -> tuple:
        # Stars are applied to the final scores, outside the simulated game.
        cards = [tuple(tuple(x) if isinstance(x, list) else x for x in card) for card in self.deck]
        supports = None if self.supports is None else tuple(tuple(sorted(row.items())) for row in self.supports)
        return (
            tuple(sorted(cards)), tuple(sorted(self.drinks)), self.hp, self.max_hp,
            tuple(sorted(self.permil.items())), self.template, self.fill,
            None if self.items is None else tuple(sorted(self.items)), supports,
            None if self.skills is None else tuple(sorted(self.skills)), self.ouenbou_pool, self.plan,
        )


def _with(setup: R2Setup, **changes) -> R2Setup:
    copied = dict(deck=list(setup.deck), drinks=list(setup.drinks), permil=dict(setup.permil))
    return replace(setup, **(copied | changes))


def ouenbou_pool(idol_card_id: str | None) -> tuple | None:
    """Read the unconverted style name and its unupgraded cheering-stick cards."""
    if not idol_card_id:
        return None
    from agent.production.state.modes import exam_style

    suffix = exam_style(str(idol_card_id).replace('i_card-skin-', 'i_card-'))
    if not suffix:
        return None
    for prefix in ('create_set-', ''):
        pools = rules().catalog.by_id('ProduceCardPool', f'p_random_pool-produce_007-{prefix}{suffix}')
        if pools:
            return tuple((x['id'], int(x['ratio'])) for x in pools[0]['produceCardRatios'] if not int(x.get('upgradeCount') or 0))
    return None


def ouenbou_fill(deck: list, pool: tuple | None = None) -> list:
    missing = max(0, OUENBOU_SIZE - len(deck))
    if not pool or not missing:
        return list(deck) + [(OUENBOU_BASICS[i % len(OUENBOU_BASICS)], 0) for i in range(missing)]

    # Allocate the remainder deterministically. A tie prefers the heavier entry, then its ID.
    total = sum(weight for _, weight in pool)
    quota = {card: missing * weight / total for card, weight in pool}
    counts = {card: int(value) for card, value in quota.items()}
    order = sorted(quota, key=lambda card: (counts[card] - quota[card], -quota[card], card))
    for card in order[:missing - sum(counts.values())]:
        counts[card] += 1
    ordered = sorted(pool, key=lambda pair: (-pair[1], pair[0]))
    return list(deck) + [(card, 0) for card, _ in ordered for _ in range(counts[card])]


@lru_cache(maxsize=128)
def _custom_reactions(item_id: str) -> int:
    if not item_id.startswith('customize_pitem-'):
        return 0
    # The live observation has no counter for a customized item. Use its production limit.
    rows = rules().catalog.by_id('ProduceCustomizeItem', item_id)
    return max(1, int(rows[0].get('produceEffectTriggerCount') or 1)) if rows else 1


def loadout_into(o: dict, *, items=None, supports=None, skills=None) -> None:
    if items is not None:
        o['items'] = []
        for item in items:
            count = _custom_reactions(item)
            o['items'].append(dict(_id=item, _fireCount=0, _reactionCount=count, _itemType=2 if count else 1, _parentCustomItemIds=[]))
    if supports is not None:
        o['supports'] = [dict(row) for row in supports]
    if skills is not None:
        statuses = [s for s in o.get('active_statuses') or [] if not (s.get('data') or {}).get('_startEnchantOriginId')]
        statuses.extend({'type': {'class': 'TriggerEffectStatusEffect'}, 'data': {'_startEnchantOriginId': sk}} for sk in skills)
        o['active_statuses'] = statuses


@lru_cache(maxsize=2)
def _template(name: str = TEMPLATE) -> dict:
    return json.loads(resource(f'vendor/gakumas-player/data/openings/{name}.json').read_bytes())


def r2_opening(setup: R2Setup) -> dict:
    template = _template(setup.template)
    opening = deepcopy({k: v for k, v in template.items() if k not in ('zones', 'cards', 'drinks', 'source')})
    prototype = next(iter(template['cards'].values()))
    deck = ouenbou_fill(setup.deck, setup.ouenbou_pool) if setup.fill and setup.template == TEMPLATE else setup.deck
    cards = {}
    for index, (card, level, *custom) in enumerate(deck):
        guid = 'card-' + uuid5(NAMESPACE_OID, f'{card}@{level}#{index}').hex[:24]
        instance = deepcopy(prototype)
        counts = list(custom[0]) if custom else [0, 0, 0]
        instance.update(instance=guid, card_id=card, effective_upgrade=level, customize_counts=counts)
        instance['native'].update(_baseUpgradeCount=level, _playCount=0)
        cards[guid] = instance
    opening['cards'] = cards
    opening['zones'] = {name: list(cards) if name == 'deck' else [] for name in template['zones']}
    opening['drinks'] = [{'_id': drink} for drink in setup.drinks]
    loadout_into(opening, items=setup.items, supports=setup.supports, skills=setup.skills)
    scalars = opening['scalars']
    scalars.update(stamina=min(setup.hp, setup.max_hp), maxStamina=setup.max_hp)
    for key, attr in (('vocal', 'Vo'), ('dance', 'Da'), ('visual', 'Vi')):
        scalars[key + 'BonusPermil'] = setup.permil[attr]
    if setup.plan:
        scalars['planType'] = setup.plan
    # Retain the comparison protocol's synthetic R2 marker even for a shorter R1 schedule.
    opening['source'] = dict(synthetic=True, template=TEMPLATE)
    return opening


def star_factor(star: int | None) -> float:
    prepare_rules()
    from gakumas_produce.multiplier import star_factor as factor

    return factor(star, STAR_BASELINE_R2) if star else 2.0


@dataclass(frozen=True)
class _Candidate:
    # Hash the original inventory key but build a miss from the actual observed order.
    key: tuple
    setup: R2Setup = field(compare=False)


@lru_cache(maxsize=128)
def _prepare(candidate: _Candidate) -> Exam:
    return Exam(r2_opening(candidate.setup))


def bare_exam(setup: R2Setup) -> Exam:
    return _prepare(_Candidate(setup.key(), setup))


EPISODE_CACHE = 512


@lru_cache(maxsize=EPISODE_CACHE)
def _initial(exam: Exam, seed: int):
    return exam.episode(seed)


def _env(setup: R2Setup, seed: int):
    return clone(_initial(bare_exam(setup), seed))


def _couple(env, base_env, seed: int) -> None:
    """Align unchanged cards with the baseline and reuse each variant's own instances."""
    zones, original = env.zones, base_env.zones
    cards, prior = env.cards, base_env.cards
    instances = defaultdict(list)
    for guid in zones['hand'] + zones['deck']:
        instances[cards[guid].partition(':')[0]].append(guid)

    # Reserve all exact matches before filling any gaps, including duplicate copies.
    remaining = Counter({key: len(group) for key, group in instances.items()})
    order, gaps = [], []
    for guid in original['hand'] + original['deck']:
        key = prior[guid].partition(':')[0]
        if remaining[key]:
            order.append(key)
            remaining[key] -= 1
        else:
            gaps.append((len(order), key.partition('@')[0]))
            order.append(None)

    extra = list(remaining.elements())
    for pos, card in gaps:
        if not extra:
            break
        # An upgrade occupies the old card's position before considering an exchange.
        match = next((idx for idx, key in enumerate(extra) if key.partition('@')[0] == card), 0)
        order[pos] = extra.pop(match)
    rng = Random(seed * 7919 + 17)
    for key in extra:
        order.insert(rng.randrange(len(order) + 1), key)
    aligned = [instances[key].pop() for key in order if key is not None]
    hand_size = len(zones['hand'])
    zones['hand'] = aligned[:hand_size]
    zones['deck'] = aligned[hand_size:]


def play(setup: R2Setup, seed: int, policy: str = 'community', *, base: R2Setup | None = None) -> int:
    if policy != 'community':
        raise ValueError(f'不支持的轮间模拟策略 {policy!r}')
    from .policies import community_action

    battle = _env(setup, seed)
    if base is not None and base is not setup and base.key() != setup.key():
        _couple(battle, _initial(bare_exam(base), seed), seed)
    rng = Random(seed)
    while not battle.ended:
        fast_apply(battle, community_action(battle, rng))
    return battle.score


def sim_workers(asked: int) -> int:
    """Windows spawn reloads the application and its OCR stack in each process."""
    setting = os.environ.get('HIRO_SIM_WORKERS', '')
    cap = int(setting) if setting.isdecimal() else int(os.name == 'nt')
    return max(1, min(asked, cap)) if cap else asked


_POOL: ProcessPoolExecutor | None = None
_POOL_N = 0


def _reset_pool() -> None:
    global _POOL, _POOL_N
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL, _POOL_N = None, 0


def _pool(workers: int) -> ProcessPoolExecutor:
    global _POOL, _POOL_N
    size = sim_workers(workers)
    if _POOL is None or _POOL_N != size:
        _reset_pool()
        _POOL = ProcessPoolExecutor(max_workers=size)
        _POOL_N = size
    return _POOL


def _trial(seed, *, setups, policy, options):
    # A whole seed goes to one worker, whose opening cache is local to that process.
    return [play(setup, seed, policy, base=setups[0], **options) for setup in setups]


def _trials(run, seeds: list, workers: int):
    if workers <= 1 or len(seeds) <= 1:
        return list(map(run, seeds))
    chunk = max(1, len(seeds) // (2 * workers))
    try:
        return list(_pool(workers).map(run, seeds, chunksize=chunk))
    except BrokenProcessPool:
        _reset_pool()
        return list(_pool(workers).map(run, seeds, chunksize=chunk))


def _stderr(values: list[float]) -> int:
    return round(statistics.stdev(values) / sqrt(len(values))) if len(values) > 1 else 0


def evaluate(setups: list, seeds, policy: str = 'community', workers: int = 4, **kw) -> list[dict]:
    """Score alternatives with identical seeds. Report uncertainty on paired gains."""
    if not setups:
        return []
    run = partial(_trial, setups=setups, policy=policy, options=kw)
    trials = _trials(run, list(seeds), sim_workers(workers))
    reports = []
    for index, setup in enumerate(setups):
        factor = star_factor(setup.star)
        scores = [row[index] * factor / 2.0 for row in trials]
        base = reports[0]['scores'] if reports else scores
        gains = [x - y for x, y in zip(scores, base, strict=True)]
        reports.append({
            'mean': round(statistics.fmean(scores)), 'se': _stderr(scores), 'star_factor': round(factor, 4),
            'n': len(scores), 'scores': scores, 'gain': round(statistics.fmean(gains)), 'gain_se': _stderr(gains),
        })
    return reports


def expected(setup: R2Setup, seeds, policy: str = 'community', **kw) -> dict:
    return evaluate([setup], seeds, policy, workers=1, **kw)[0]
