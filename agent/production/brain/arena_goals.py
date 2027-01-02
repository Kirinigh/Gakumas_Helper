"""An arena goal is a set of physical card copies, possibly shared across two HIF runs."""

from collections import Counter
from dataclasses import dataclass

from .arena_stats import Requirements, verified
from .arena_switch import validate_targets
from .arena_capacity import Slot, summary, capacity, describe, allocation, read_slots
from .memory_targets import Plan, Target, compact, parse_plan, temporary_title

MODES = {'main': ('main',), 'sub': ('sub',), 'pair': ('main', 'sub'), 'reverse': ('sub', 'main')}


def sides(fields):
    mode = fields.get('arena', 'off')
    if fields.get('mode', 'off') == 'off' or mode == 'off':
        return ()
    if mode not in MODES:
        raise ValueError('竞技场练卡模式无法识别。')
    return MODES[mode]


def _matches(slots, cards, levels):
    """Maximum one-to-one assignment. A customized copy is spent before a flexible one."""
    free = set(range(len(cards)))
    hits, unknown = set(), set()
    for i in sorted(range(len(slots)), key=lambda i: (not slots[i].custom, slots[i].either)):
        slot = slots[i]
        candidates = [j for j in sorted(free) if cards[j] in slot.matches]
        if slot.custom:
            if any(levels[j] is None for j in candidates):
                unknown.add(i)
            candidates = [j for j in candidates if levels[j] is not None and tuple(levels[j]) == slot.custom]
        if candidates:
            hits.add(i)
            free.remove(candidates[0])
            unknown.discard(i)
    return hits, unknown


def _read_levels(memory):
    if memory.stage_custom is None:
        return [None] * len(memory.stage or ())
    if len(memory.stage_custom) != len(memory.stage or ()):
        return [None] * len(memory.stage or ())
    return [row if isinstance(row, (tuple, list)) and len(row) == 3 and all(
        type(v) is int and 0 <= v <= 3 for v in row) and sum(row) <= 3 else None for row in memory.stage_custom]


def _count_keys(slots):
    # A flexible slot shares a single quantity cap with the exact forms in
    # its family. Each physical card is still assigned to at most one slot.
    keys = {s.name: s.name for s in slots}
    for slot in slots:
        if slot.either:
            keys.update(dict.fromkeys(slot.matches, slot.name + '[均可]'))
    return keys


def _counts(keys, stage):
    return Counter(keys[name] for name in stage if name in keys)


@dataclass(frozen=True)
class ContestPlan(Plan):
    side: str
    first: bool
    slots: tuple[Slot, ...]
    total: tuple[Slot, ...]
    combinations: tuple
    previous: tuple
    stats_goal: Requirements
    config: dict

    def requested(self, group):
        if group == 'stats':
            return self.stats_goal.active
        if group == 'stage_custom':
            return any(s.custom for s in self.slots)
        if group == 'stage':
            return bool(self.slots or self.previous)
        return super().requested(group)

    def settings(self):
        return dict(super().settings(), contest=self.config)

    def _coverage(self, stage, levels):
        # A title on this side cannot satisfy a copy pinned to the other side.
        # Never let a foreign pin consume a card or its customization evidence.
        own = self.config['idols'].get(self.side)
        valid = [i for i, slot in enumerate(self.slots) if (not slot.side or slot.side == self.side)
                 and (not slot.owner or not own or slot.owner == own)]
        hits, unread = _matches([self.slots[i] for i in valid], stage, levels)
        all_hits, uncertain = {valid[i] for i in hits}, {valid[i] for i in unread}
        if not self.first or uncertain:
            return all_hits, uncertain, None
        # A qualifying subset must leave a feasible second memory. A spare copy
        # or too many support skills cannot satisfy the hand-off by count alone.
        keys = _count_keys(self.total)
        observed = _counts(keys, stage) if self.quantity == 'exact' else {}
        for left, right in self.combinations:
            if len(left) > len(all_hits):
                continue
            if observed:
                # Every already seen copy must be assignable on this side.
                # An extra copy now would make a pinned or customized
                # remainder impossible to obtain at the exact total count.
                accepted = Counter(keys[s.name] for s in left)
                if any(amount > accepted[name] for name, amount in observed.items()):
                    continue
            hit, _ = _matches(left, stage, levels)
            if len(hit) == len(left):
                counts = Counter(left)
                used = set()
                for i, slot in enumerate(self.slots):
                    if counts[slot] > 0:
                        used.add(i)
                        counts[slot] -= 1
                return used, set(), right
        return all_hits, uncertain, None

    def evaluate(self, memory):
        extra = [t for t in self.targets if t.group != 'stage']
        aux = [memory.compare(t, False) for t in extra]
        cards = memory.stage or ()
        levels = _read_levels(memory)
        used, uncertain, right = self._coverage(cards, levels)
        keys = _count_keys(self.total)
        seen = _counts(keys, (*self.previous, *cards))
        wanted = Counter(keys[s.name] for s in self.total)
        excess = {name for name, count in seen.items() if count > wanted[name] and self.quantity == 'exact'}
        if self.first and self.quantity == 'exact' and right is None and not uncertain:
            credited = Counter(keys[self.slots[i].name] for i in used)
            excess.update(name for name, count in seen.items() if count > credited[name])
        matched = [None if i in uncertain else i in used and keys[slot.name] not in excess
                   for i, slot in enumerate(self.slots)]
        if memory.stage is None and self.requested('stage'):
            matched = [None] * len(matched)
        stats = self.stats_goal.readout(memory.stats) if self.stats_goal.active else None
        unknown = (None in matched or None in aux or (self.requested('stage') and memory.stage is None)
                   or (stats is not None and stats['met'] is None))
        missing = tuple(s for i, s in enumerate(self.slots) if matched[i] is not True)
        if self.first:
            enough = right is not None and not excess
        else:
            enough = not missing and not excess
        if len(sides(self.config['fields'])) == 2:
            # "Any" applies to the additional settlement conditions. It cannot
            # waive card coverage or admit an unconfirmed second paid start.
            ok = enough and (not aux or (all if self.mode == 'all' else any)(aux))
        else:
            # "Any" still requires the complete requested quantity of a given
            # target. Splitting a stack into physical copies cannot weaken it.
            groups = [all(matched[i] for i, s in enumerate(self.slots) if s == target)
                      for target in dict.fromkeys(self.slots)]
            ok = not (aux or groups) or (all if self.mode == 'all' else any)(aux + groups)
        if stats is not None:
            ok = ok and stats['met']
        values = dict(stage=None if memory.stage is None else list(cards))
        for key in ('inherited', 'hif', 'timing', 'ordinary', 'pitems', 'stats'):
            value = getattr(memory, key)
            if self.requested(key) or key == 'timing' and self.requested('inherited'):
                values[key] = list(value) if isinstance(value, tuple) else value
        if self.requested('stage_custom'):
            values['stage_custom'] = [list(row) if row is not None else None for row in levels]
        if self.requested('pitems') and memory.pitem_variants:
            values['pitem_variants'] = [list(names) for names in memory.pitem_variants]
        matches = aux + matched
        return dict(memory=values, matches=matches, hits=matches.count(True), satisfied=None if unknown else bool(ok),
                    coverage=matched.count(True), remaining=describe(missing), excess=sorted(excess),
                    can_complete=enough, stats=stats, reroll_possible=stats is None or stats['met'] is True)


def _check_idols(master, ids):
    table = {r['id']: r for r in master.rows('IdolCard')}
    types, characters = set(), set()
    for identity in ids.values():
        if not identity:
            continue  # The picker can preview before the Maa idol selection has been made.
        if identity not in table:
            raise ValueError('请从当前目录选择要培育的偶像卡。')
        types.add(table[identity]['planType'])
        characters.add(table[identity]['characterId'])
    if len(types) > 1:
        raise ValueError('主副回忆的培育方案必须相同。')
    if len(characters) > 1:
        raise ValueError('主副回忆必须选择同一位偶像，可改选她的同方案偶像卡。')
    return next(iter(types), None)


def _check_items(master, book, cfg, main, plan_type, rank):
    selected = [s for s in compact(cfg.get('pitems', '')).split(';') if s]
    personal = set()
    plans = {r['id']: r['planType'] for r in master.rows('ProduceItem')}
    for name in selected:
        item = book.items.get(name)
        if not item or not (item.idol or item.support):
            raise ValueError(f'主回忆 P 道具「{name}」请选固有或支援来源，不可指定剧本道具。')
        if plan_type and plans[item.item_id] not in (plan_type, 'ProducePlanType_Common'):
            raise ValueError(f'「{name}」与主回忆的方案不符。')
        if item.idol:
            if main and item.idol != main:
                raise ValueError(f'「{name}」属于其他偶像卡。')
            personal.add(name)
    limit = capacity(rank)['items']
    if len(personal) > 1 or len(selected) - len(personal) > limit:
        raise ValueError(f'{rank} 主回忆最多指定 1 件固有及 {limit} 件支援 P 道具。')
    qualifier = {s for s in compact(cfg.get('support_items', '')).split(';') if s}
    if len(qualifier) > limit:
        raise ValueError(f'{rank} 选拔目标支援最多 {limit} 件可继承 P 道具。')
    if cfg['mode'] == 'all' and qualifier:
        minimum = str(cfg.get('minimum_items', '2') or '2')
        final = set(selected) - personal
        if minimum.isdigit() and len(final - qualifier) + int(minimum) > limit:
            raise ValueError(f'{rank} 目标支援无法同时满足选拔下限和最终继承，最多 {limit} 件。')


def contest_plan(fields, master, book, idol, *, previous=None, preview=False):
    order = sides(fields)
    if not order:
        raise ValueError('未启用竞技场练卡。')
    paired = len(order) == 2
    partner = fields.get('partner', '').strip()
    if paired and (not partner or not idol):
        raise ValueError('请先选择主副回忆的偶像卡。')
    ids = {('main' if paired else order[0]): idol}
    if paired:
        ids['sub'] = partner
    if not preview and not all(ids.values()):
        raise ValueError('请先选好培育偶像。')
    plan_type = _check_idols(master, ids)
    ranks = dict(main=fields.get('rank') or 'SSS', sub=fields.get('sub_rank') or 'SSS')
    for rank in ranks.values():
        capacity(rank)
    if previous is not None and not paired:
        raise ValueError('单份回忆不接受另一份进度。')
    side = order[int(previous is not None)]
    first = paired and previous is None
    total = read_slots(fields.get('arena_stage', fields.get('stage', '')), master, book,
                       fields.get('grade', 'exact'), plan_type)
    validate_targets(total, fields, paired)
    if paired and not total:
        raise ValueError('请先选择主副合计的目标卡。')
    if 'main' in order:
        _check_items(master, book, fields, ids.get('main'), plan_type, ranks['main'])
    if first and side == 'sub':
        parse_plan(dict(fields, stage=''), book, hif=True, allow_empty=True)
    config = dict(fields=dict(fields), idols=ids, side=side, ranks=ranks)
    previous_cards, previous_stats = (), None
    slots = total
    if previous is not None:
        # The caller supplies the one retained candidate of this same campaign.
        if previous.get('satisfied') is not True or previous.get('can_complete') is not True:
            raise ValueError('第一份回忆尚未达到组合要求。')
        previous_cards = tuple(previous['memory']['stage'])
        if any(temporary_title(name) for name in previous_cards):
            raise ValueError('第一份回忆的牌组含临时强化，无法核实剩余目标。')
        previous_stats = previous['memory'].get('stats')
        slots = read_slots(previous['remaining'], master, book, fields.get('grade', 'exact'), plan_type)
        config.update(previous_cards=list(previous_cards), previous_stats=previous_stats, remaining=previous['remaining'])
    stats = Requirements.read(fields, side, paired, previous_stats)
    if previous is not None and any(stats.total) and not verified(previous_stats):
        raise ValueError('第一份属性未读全，无法反推另一份要求。')
    combos = allocation(slots, side, ids, ranks, first)
    # Keep the balanced recommendation for the route. Settlement credits every
    # extra matched copy before computing the remainder for the other idol.
    preferred = combos[0]
    combos = sorted(combos, key=lambda pair: (-len(pair[0]), -sum(bool(s.custom) for s in pair[0]),
                                               sum(s.either for s in pair[0])))
    config['recommend'] = {side: summary(preferred[0], ranks[side])}
    if first:
        config['recommend'][order[1]] = summary(preferred[1], ranks[order[1]])
    options = dict(fields, stage='')
    if side == 'sub':
        options.update(inherited='', ordinary='', hif='', pitems='')
    # Reuse all original option parsing, bounds and same-run safety settings.
    base = parse_plan(options, book, hif=True, allow_empty=True)
    aux = tuple(t for t in base.targets if t.group != 'stage')
    if not (total or aux or stats.active):
        raise ValueError('请至少选择目标卡、最终回忆要求或属性下限。')
    targets = aux + tuple(Target('stage', s.text(), s.matches) for s in slots)
    return ContestPlan(targets, base.mode, base.grade, base.value, base.quantity, base.keep, base.attempts, base.tickets,
                       side, first, slots, total, tuple(combos), previous_cards, stats, config)
