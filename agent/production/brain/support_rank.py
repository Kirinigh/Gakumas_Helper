"""按攻略包的推荐率编成，按各培育模式的要求补足 SP 卡。

排序、补位和报告约定依据 matto49/hiro-gakumas-hero df0d2ae9
brain/support_rank.py (AGPL-3.0-or-later)。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from . import support_select as ss
from .support_select import sp_attrs

NEED_MAIN, NEED_SUB = 2, 1
LOW_LEVEL = 0.75
MISSING_TOP = 12
LEVELS = ('reach', 'now')


def ranking_shares(fam, difficulty, idol_card):
    from .guides import ranking_stats

    rows, source = ranking_stats(fam, difficulty, idol_card, 'formation.support')
    return {key: row['share'] for key, row in rows.items()}, source


def reachable_level(entry: dict) -> int:
    """按已观察到的突破段查上限。没有突破证据时只用实际等级。"""
    level = int(entry.get('level') or 1)
    breaks, rank = entry.get('breaks'), entry.get('limit_rank')
    if breaks is None and not rank:
        return level
    try:
        master = ss._catalog()
        key = master.one('SupportCard', str(entry.get('support_card_id')))['supportCardLevelLimitId']
        levels = sorted(master.by_id('SupportCardLevelLimit', key), key=lambda row: row['levelLimit'])
    except (LookupError, RuntimeError, OSError):
        return level
    if isinstance(breaks, int) and 0 <= breaks < len(levels):
        cap = levels[breaks]['levelLimit']
    else:
        cap = next((r['levelLimit'] for r in levels if rank and r['rank'] == rank), None)
    return max(level, int(cap)) if cap else level


@dataclass
class _Candidate:
    current: ss.Slot
    rated: ss.Slot
    reach: int
    share: float | None

    @property
    def effective(self):
        return (self.share or 0.0) * ss.level_ratio(self.rated)

    @property
    def sp(self):
        return sp_attrs(self.rated)

    def describe(self, counts, swaps):
        result = ss._describe(self.current, counts)
        if not self.current.rental:
            result.update(level_now=self.current.level, level_reach=self.reach)
        result.update(share=self.share, share_eff=round(self.effective, 4), sp_attrs=sorted(self.sp),
                      swapped_in=any(row['in_id'] == self.current.card_id for row in swaps))
        return result


def _balance(ranked, limit, needs, levels):
    """选择排名下标。每次换入恰好补一张目标 SP，不减少已满足的份额。"""
    selected = set(range(min(limit, len(ranked))))
    tags = [row.sp for row in ranked]
    counts = Counter(axis for i in selected for axis in tags[i])
    swaps, shortages = [], []
    for axis, target in needs:
        while counts[axis] < target:
            protected = {key for key, need in needs if counts[key] <= need}
            low, blocked = [], False
            for pos, candidate in enumerate(ranked):
                if pos in selected or axis not in tags[pos]:
                    continue
                card = candidate.rated
                full = ss.guide_full_level(card.card_id)
                if levels == 'now' and full and card.level < full * LOW_LEVEL and card.level < candidate.reach:
                    low.append(f'{card.name}（Lv{card.level}，能升到 {candidate.reach}）')
                    continue
                removable = (i for i in selected if axis not in tags[i] and not (tags[i] - tags[pos]) & protected)
                drop = max(removable, key=lambda i: (not tags[i], i), default=None)
                if drop is None:
                    blocked = True
                    continue
                old = ranked[drop].rated
                swaps.append({'out': old.name, 'out_id': old.card_id, 'in': card.name, 'in_id': card.card_id, 'for': axis})
                selected.remove(drop)
                selected.add(pos)
                counts.subtract(tags[drop])
                counts.update(tags[pos])
                break
            else:
                if blocked:
                    shortages.append(f'{axis} SP 卡凑不到 {target} 张：换谁都会让别的属性 SP 不够')
                else:
                    detail = f"其余 {axis} SP 卡现在等级低于满级的 {LOW_LEVEL:.0%}：{'、'.join(low)}" if low else f'你没有更多 {axis} SP 卡'
                    shortages.append(f'{axis} SP 卡只有 {counts[axis]} 张（要 {target} 张）：{detail}')
                break
    return [ranked[i] for i in sorted(selected)], counts, swaps, shortages


def _rental_pool(rows, size):
    options = [s for row in rows if (s := ss.make_slot(row, rental=True))]
    estimated = not options and size >= 6
    if estimated:
        options = [s for row in ss.virtual_rentals() if (s := ss.make_slot(row, rental=True))]
    return options, estimated


def _rental(rows, owned, size, shares, baseline):
    options, estimated = _rental_pool(rows, size)
    selected = max((s for s in options if s.card_id not in owned),
                   key=lambda s: (shares.get(s.card_id, 0), ss.card_value(s, baseline)[0]), default=None)
    if selected is None:
        return None, False
    return _Candidate(selected, selected, selected.level, shares.get(selected.card_id)), estimated


def choose_by_rate(inventory, shares, *, main, sub, need_main=NEED_MAIN, need_sub=NEED_SUB, size=6, levels='reach',
                   hif_sp=False):
    if levels not in LEVELS:
        raise ValueError(f"levels 只能是 {' / '.join(LEVELS)}：{levels!r}")
    inv = ss.normalize_inventory(inventory)
    ranked, excluded = [], []
    for entry in inv.get('cards') or ():
        slot = ss.make_slot(entry)
        if slot is None:
            excluded.append(dict(support_card_id=entry.get('support_card_id'), rental=False, why=ss.plan_mismatch(entry)))
            continue
        cap = reachable_level(entry)
        rated = ss.make_slot(dict(entry, level=cap)) if levels == 'reach' and cap != slot.level else slot
        ranked.append(_Candidate(slot, rated, cap, shares.get(slot.card_id)))
    if not ranked:
        return dict(error='库存为空', excluded=excluded)

    baseline = ss.sp_counts([])
    ranked.sort(key=lambda row: (-row.effective, -ss.card_value(row.rated, baseline)[0], row.rated.card_id))
    limit = size - int(size >= 6)
    if hif_sp:
        loans, estimated = _rental_pool(inv.get('rentals') or (), size)
        # Runtime inventory can omit the sixth slot. A loan estimate is only a
        # projection. At Step 2 the actual list is compared again.
        by_id = {row.current.card_id: row for row in ranked}
        team = ss.hif_team([row.current for row in ranked], loans, size=size, shares=shares)
        # If every available loan duplicates one of the only five owned
        # cards, leave the fifth intact and look for a real sixth in Step 2.
        if not loans or len(team) < min(limit, len(ranked)) + 1:
            team = [row.current for row in ranked[:limit]]
        picked = [by_id[s.card_id] for s in team if not s.rental]
        loan = next((s for s in team if s.rental), None)
        rental = _Candidate(loan, loan, loan.level, shares.get(loan.card_id)) if loan else None
        details = ss.sp_details(team)
        counts, needs, shortages = details['sp_cards'], details['need'], details['shortages']
        swaps = []
        removed = [r.current for r in ranked[:limit] if r not in picked]
        added = [r.current for r in picked if r not in ranked[:limit]]
        for old, new in zip(reversed(removed), added):
            swaps.append({'out': old.name, 'out_id': old.card_id, 'in': new.name, 'in_id': new.card_id, 'for': 'SP'})
    else:
        needs = ((main, need_main), (sub, need_sub))
        picked, counts, swaps, shortages = _balance(ranked, limit, needs, levels)
        team = [row.current for row in picked]
        rental, estimated = _rental(inv.get('rentals') or (), {s.card_id for s in team}, size, shares, baseline)
        if rental:
            team.append(rental.current)
    # 实际编成、考试、租借估值始终使用当前等级。可升等级仅用于排序和报告。
    total, sp = ss.formation_value(team)
    report = ss.summary(team, total, sp)
    own = [row.describe(sp, swaps) for row in picked]
    if hif_sp:
        report['sp_total'] = details['sp_total']
        for row, selected in zip(own, picked, strict=True):
            row['sp_attrs'] = sorted(sp_attrs(selected.current))
    return dict(report, method='rate', main_attr=main, sub_attr=sub, own=own,
                rental=rental.describe(sp, swaps) if rental else None, rental_estimated=estimated,
                sp_cards={axis: counts[axis] for axis in report['counts']}, need=dict(needs),
                swaps=swaps, shortages=shortages, excluded=excluded)


def missing(shares, inventory, plan_ids, *, top=MISSING_TOP):
    """同属性替代卡供说明使用。可升到标准的自有卡不算缺卡。"""
    owned = {row.get('support_card_id'): row for row in ss.normalize_inventory(inventory).get('cards') or ()}
    substitutes = {}
    master = ss._catalog()
    for cid in plan_ids:
        try:
            card = master.one('SupportCard', cid)
        except (LookupError, RuntimeError, OSError):
            continue
        axis = ss.ATTR_OF.get(card.get('type'))
        substitutes.setdefault(axis, []).append((shares.get(cid, 0.0), card['name'], cid))
    result = []
    for cid in sorted(shares, key=shares.get, reverse=True)[:top]:
        entry = owned.get(cid)
        full = ss.guide_full_level(cid)
        reach = reachable_level(entry) if entry else None
        if reach is not None and (not full or reach >= full * LOW_LEVEL):
            continue
        slot = ss.make_slot(dict(support_card_id=cid, level=full or ss.RENTAL_LEVEL))
        if slot is None:
            continue
        replace = min(substitutes.get(slot.attr, ()), default=None) if cid not in plan_ids else None
        result.append(dict(id=cid, name=slot.name, attr=slot.attr, share=shares[cid], sp_attrs=sorted(sp_attrs(slot)),
                           have=int(entry.get('level') or 1) if entry else None, reach=reach, full=full,
                           instead=replace[1] if replace else None, instead_id=replace[2] if replace else None))
    return result
