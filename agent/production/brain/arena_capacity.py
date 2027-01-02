"""H.I.F. contest memory budgets."""

import re
from itertools import combinations
from collections import Counter, defaultdict
from dataclasses import dataclass

from .memory_targets import compact

# Non-idol cost, not the number of skills or the points paid for customization.
# S4 and higher have no confirmed upper bound in the published table.
RANKS = {
    'S': (13000, 546, 642), 'S+': (14500, 546, 741),
    'SS': (16000, 651, 804), 'SS+': (18000, 651, 858),
    'SSS': (20000, 546, 858), 'SSS+': (23000, 546, 858),
    'S4': (26000, None, None), 'S4+': (30000, None, None), 'S5': (35000, None, None),
}
_SIDES = {'主': 'main', '副': 'sub', None: ''}
_SLOT = re.compile(r'([^@×*\[\]]+)(\[均可\])?(?:\[(\d),(\d),(\d)\])?(?:@([主副]))?(?:[×*]([1-9][0-9]?))?')


def capacity(rank):
    if rank not in RANKS:
        raise ValueError('练卡的预计评价无效。')
    score, lower, upper = RANKS[rank]
    return dict(rank=rank, score=score, lower=lower, upper=upper, items=3 if score >= 20000 else 2,
                custom=2 if score >= 20000 else 1, second_random=rank == 'SSS',
                guaranteed_levels=0 if score < 14500 else 1 if score < 16000 else 2)


def card_kind(row):
    if row.get('originIdolCardId'):
        return 'idol'
    if row.get('originSupportCardId'):
        return 'support'
    if (row.get('isInitialDeckProduceCard') or row.get('libraryHidden')
            or row['rarity'].split('_')[-1] not in ('R', 'Sr', 'Ssr')):
        return 'other'
    return 'ordinary'


def card_cost(row):
    if card_kind(row) == 'idol':
        return 0
    value = row.get('evaluation')
    # The pinned master uses one third of the community scale for R/SR/SSR.
    # A missing/zero value never makes the card free.
    return 3 * value if type(value) is int and value > 0 else None


def branch_catalog(master):
    labels = {x['type']: x['produceCardCustomizeDescription'] or x['name']
              for x in master.rows('ProduceDescriptionProduceCardGrowEffect')}
    effects = {x['id']: labels.get(x['effectType']) for x in master.rows('ProduceCardGrowEffect')}
    groups = defaultdict(dict)
    for step in master.rows('ProduceCardCustomize'):
        label = step['description'] or '／'.join(dict.fromkeys(
            effects[k] for k in step['produceCardGrowEffectIds'] if effects.get(k)))
        clean = (label or '').replace('\\n', '').replace('\n', '')
        groups[step['id']][step['customizeCount']] = dict(label=clean, price=step['producePoint'])
    return {key: [rows[i] for i in range(1, len(rows) + 1)] for key, rows in groups.items()
            if set(rows) == set(range(1, len(rows) + 1))}


@dataclass(frozen=True)
class Slot:
    name: str
    cid: str
    grade: int
    kind: str
    cost: int | None
    owner: str
    unique: bool
    custom: tuple
    side: str
    matches: frozenset

    @property
    def either(self):
        return len(self.matches) > 1

    def text(self):
        return (self.name + ('[均可]' if self.either else '')
                + ('[' + ','.join(map(str, self.custom)) + ']' if self.custom else '')
                + {'main': '@主', 'sub': '@副', '': ''}[self.side])


def describe(slots):
    return '；'.join(name + (f'×{n}' if n > 1 else '') for name, n in Counter(s.text() for s in slots).items())


def read_slots(text, master, book, grade, plan_type=None):
    if grade not in ('minimum', 'exact'):
        raise ValueError('练卡目标强化设置无效。')
    table = {(r['id'], r['upgradeCount']): r for r in master.rows('ProduceCard')}
    codes = {name: pair for pair, name in book.cards.items()}
    branches = None
    result = []
    for value in compact(text).split(';') if compact(text) else ():
        m = _SLOT.fullmatch(value)
        if not m:
            raise ValueError(f'目标卡格式无效「{value}」，例「軌道修正+[1,0,0]@主×1」。')
        name, either, a, b, c, face, count = m.groups()
        # Ordinary memory matching has its own global threshold. Here each
        # physical copy carries its own grade requirement through both runs.
        forms = book.alternatives('stage', name, bool(either))
        cid, level = codes[name]
        row = table[cid, level]
        kind = card_kind(row)
        if either and (level != 0 or len(forms) != 2):
            raise ValueError(f'「{name}」请用普通卡名加 [均可]。')
        if kind == 'other':
            raise ValueError(f'「{name}」不属于可指定的竞技场技能。')
        if plan_type and row['planType'] not in ('ProducePlanType_Common', plan_type):
            raise ValueError(f'「{name}」与所选偶像的方案不相符。')
        custom = ()
        if a is not None:
            if level != 1 or either:
                raise ValueError(f'「{name}」只有强化卡（+）可指定定制。')
            custom = (int(a), int(b), int(c))
            if branches is None:
                branches = branch_catalog(master)
            limits = [len(branches.get(key, [])) for key in row['produceCardCustomizeIds']]
            if not 0 < sum(custom) <= row['maxCustomizeCount'] or any(
                    n > lim for n, lim in zip(custom, limits + [0, 0, 0])):
                raise ValueError(f'「{name}」定制次数超出本卡或所选分支的上限。')
        cost = card_cost(table[cid, 1] if either else row)
        slot = Slot(name, cid, level, kind, cost, row['originIdolCardId'],
                    bool(row['noDeckDuplication']), custom, _SIDES[face], forms)
        result.extend([slot] * int(count or 1))
        if len(result) > 12:
            raise ValueError('主副合计最多 10 张非固有卡，另外各有 1 个固有位。')
    counts = Counter(s.cid for s in result)
    for s in result:
        if (s.unique or s.owner) and counts[s.cid] > 1:
            raise ValueError(f'「{s.name}」不可重复，主副合计只能指定一张。')
    return tuple(result)


def fits(slots, face, idol, rank):
    return (all((not s.side or s.side == face) and (not s.owner or not idol or s.owner == idol) for s in slots)
            and sum(s.kind == 'idol' for s in slots) <= 1
            and sum(s.kind != 'idol' for s in slots) <= 5
            and sum(s.kind == 'support' for s in slots) <= 1
            and sum(bool(s.custom) for s in slots if s.kind == 'ordinary') <= capacity(rank)['custom'])


def summary(slots, rank):
    info = capacity(rank)
    cost = sum(s.cost for s in slots) if all(s.cost is not None for s in slots) else None
    return dict(info, cards=describe(slots), cost=cost, count=sum(s.kind != 'idol' for s in slots),
                support=sum(s.kind == 'support' for s in slots),
                customized=sum(bool(s.custom) for s in slots if s.kind == 'ordinary'),
                triple=any(sum(s.custom) > info['guaranteed_levels'] for s in slots))


def splits(slots, first, idols, ranks):
    """Enumerate possible contributions, preserving duplicates and each copy's requested branches."""
    second = 'sub' if first == 'main' else 'main'
    if len(slots) > 12 or sum(not s.owner for s in slots) > 10:
        return
    seen = set()
    for n in range((len(slots) + 1) // 2, min(6, len(slots)) + 1):
        for indices in combinations(range(len(slots)), n):
            left = tuple(slots[i] for i in indices)
            if left in seen or not fits(left, first, idols.get(first), ranks[first]):
                continue
            seen.add(left)
            right = tuple(s for i, s in enumerate(slots) if i not in indices)
            if fits(right, second, idols.get(second), ranks[second]):
                yield left, right


def allocation(slots, first, idols, ranks, paired):
    second = 'sub' if first == 'main' else 'main'
    if not paired:
        if not fits(slots, first, idols.get(first), ranks[first]):
            raise ValueError('请核对本面固有卡、5 个非固有位、1 个支援技能位和预计评价的普通定制上限。')
        return [(slots, ())]

    def score(pair):
        # Only a planning preference. Never reject confirmed results on an estimated cost.
        values = [summary(row, ranks[face]) for row, face in zip(pair, (first, second))]
        over = sum(max(0, v['cost'] - v['upper']) for v in values if v['cost'] and v['upper'])
        return over, len(pair[0]) - len(pair[1]), abs((values[0]['cost'] or 0) - (values[1]['cost'] or 0))

    result = sorted(splits(slots, first, idols, ranks), key=score)
    if not result:
        raise ValueError('无法分配主副目标。请核对第一份至少一半、每面 5 个非固有位、1 个支援技能位、固有归属和普通定制上限。')
    return result
