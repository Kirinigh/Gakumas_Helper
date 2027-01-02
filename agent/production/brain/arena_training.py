"""Opt-in HIF contest goals. Decisions use only the current run, never the user's save."""

import re
from collections import Counter, defaultdict
from dataclasses import field, dataclass

from .arena_capacity import read_slots
from .memory_targets import compact, permanent_grade

OFF = 'off'


def _limit(options, key, default, label):
    value = options.get(key, default)
    if type(value) not in (str, int) or not re.fullmatch(r'0|[1-9][0-9]?', str(value)):
        raise ValueError(f'竞技场练卡：{label}须为 0 到 99 的整数。')
    return int(value)


@dataclass(frozen=True)
class Goal:
    copies: int
    grade: int
    either: bool

    def accepts(self, level):
        return permanent_grade(level) and (self.either or self.grade == level)


def _progress(wanted, copies):
    """Assign constrained copies first, then spend any remaining cards on flexible slots."""
    strict_plus = all(not g.accepts(0) for g in wanted)
    risky = strict_plus and any(c['source'] == 'ordinary' for c in copies)
    uncertain = any(not g.either and g.grade == 1 for g in wanted) and any(
        c['source'] == 'unknown' and c['upgrade'] == 1 for c in copies)
    available = Counter(c['upgrade'] for c in copies
                        if c['upgrade'] == 0 or c['source'] in ('enhanced', 'changed'))
    if risky or uncertain:
        available[1] = 0
    hits, missing = 0, set()
    for g in sorted(wanted, key=lambda g: g.either):
        n = min(g.copies, len(copies) - hits if g.either else available[g.grade])
        hits += n
        if n < g.copies:
            missing.update(level for level in (0, 1) if g.accepts(level))
    return hits, missing, risky, uncertain


@dataclass
class Training:
    # One clean acquired copy can only satisfy one requested slot.
    goals: dict
    transition: set
    ignored: set
    singletons: set
    names: dict
    support: dict
    minimum_items: int
    minimum_cards: int
    maximum_junk: int | None
    retries: int
    settings: dict
    preferred: set = field(default_factory=set)
    switch_junk: set = field(default_factory=set)

    def evaluate(self, cards, have_items, *, deck_known, events_known):
        item_hits = sorted(set(self.support) & set(have_items))
        reasons = []
        unknown = []
        if len(item_hits) < self.minimum_items:
            (reasons if events_known else unknown).append('支援 P 道具不足' if events_known else '支援事件未读全')
        summary = self.count(cards)
        if self.minimum_cards or self.maximum_junk is not None:
            if not deck_known or summary['uncertain']:
                unknown.append('选拔牌组或强化来源未核实')
            else:
                if summary['hits'] < self.minimum_cards:
                    reasons.append('目标卡张数不足')
                if self.maximum_junk is not None and summary['junk'] > self.maximum_junk:
                    reasons.append('杂卡超限')
        return dict(summary, items=item_hits, reasons=reasons, unknown=unknown,
                    passed=None if unknown else not reasons, deck_known=deck_known, events_known=events_known)

    def count(self, cards):
        groups = defaultdict(list)
        for row in cards:
            groups[row['card_id']].append(row)
        hits, junk, uncertain, risky = 0, [], [], []
        for cid, copies in groups.items():
            if cid not in self.names or any(not permanent_grade(c.get('upgrade')) for c in copies):
                uncertain.append(cid)
                continue
            if cid not in self.goals:
                if cid not in self.ignored | self.transition:
                    junk.extend([cid] * len(copies))
                continue
            wanted = self.goals[cid]
            credited, _, risk, unread = _progress(wanted, copies)
            if unread:
                uncertain.append(cid)
            if risk:
                risky.append(cid)
            hits += credited
            if cid not in self.ignored:
                for c in copies:
                    if not any(g.accepts(c['upgrade']) and (g.either or not c['upgrade']
                               or c['source'] != 'ordinary') for g in wanted):
                        junk.append(cid)
        return dict(hits=hits, junk=len(junk), junk_ids=junk, uncertain=uncertain, ordinary_risk=risky)

    def priority(self, cid, grade, cards):
        """Only an explicit plain or flexible target promotes a plain reward."""
        wants = self.goals.get(cid, ())
        if any(goal.accepts(grade) for goal in wants):
            copies = [c for c in cards if c['card_id'] == cid]
            _, missing, _, _ = _progress(wants, copies)
            return (5, 2 * int(grade in missing) + int(cid in self.preferred))
        if not grade:
            if wants:
                return (0 if cid in self.singletons else 1, 0)
            return (2, 2 if cid in self.transition else int(cid in self.switch_junk))
        if wants:
            return (0 if cid in self.singletons else 1, 0)
        return (4 if cid in self.transition else 3, int(cid in self.switch_junk))

    def protect(self, cid, grade, cards):
        if cid not in self.goals:
            return False
        if not permanent_grade(grade):
            return True
        wanted = self.goals[cid]
        if any(g.either for g in wanted):
            return True
        if not any(g.accepts(grade) for g in wanted):
            return False
        if not grade:
            return True
        known = [c for c in cards if c['card_id'] == cid and c['upgrade'] == grade]
        return not known or any(c['source'] != 'ordinary' for c in known)


def training_plan(options, settlement, book, master, *, allow_empty=False):
    """Read a private training request. A selected final stage deck takes precedence."""
    if options.get('mode', OFF) == OFF:
        return None
    if options['mode'] != 'on':
        raise ValueError('竞技场练卡：模式无法识别。')
    minimum_items = _limit(options, 'minimum_items', '2', '支援道具下限')
    minimum_cards = _limit(options, 'minimum_cards', '0', '目标张数下限')
    maximum_junk = (None if options.get('maximum_junk', '') == ''
                    else _limit(options, 'maximum_junk', '', '杂卡上限'))
    retries = _limit(options, 'retries', '0', '选拔重打上限')
    items = compact(options.get('support_items', ''))
    support = {}
    for name in items.split(';') if items else ():
        item = book.items.get(name)
        if not item or not item.support or item.item_id in support:
            raise ValueError(f'竞技场练卡：请选不重复的支援卡考试道具「{name}」。')
        support[item.item_id] = item.support
    if len(support) > 3:
        raise ValueError('竞技场练卡：目标支援最多 3 件可继承 P 道具。')
    if minimum_items > len(set(support.values())):
        raise ValueError('竞技场练卡：支援道具下限超过可用的不同目标支援数。')

    linked = settlement.get('mode') in ('any', 'all') and bool(compact(settlement.get('stage', '')))
    source = settlement if linked else options
    stage = compact(source.get('stage', ''))
    if not stage and (minimum_cards or maximum_junk is not None):
        raise ValueError('竞技场练卡：检查目标张数或杂卡上限前，请设置目标舞台卡组。')
    if not stage and not minimum_items and not allow_empty:
        raise ValueError('竞技场练卡：请设置支援道具要求或舞台卡组。')
    grade = source.get('grade', 'minimum')
    try:
        deck = read_slots(stage, master, book, grade)
    except ValueError as exc:
        raise ValueError(f'竞技场练卡：{exc}') from exc
    by_name = {name: key for key, name in book.cards.items()}
    names = {cid: name for (cid, level), name in book.cards.items() if level == 0}
    singles, ignored = set(), set()
    for card in master.rows('ProduceCard'):
        cid = card['id']
        if card['noDeckDuplication']:
            singles.add(cid)
        if (card['isInitialDeckProduceCard'] or card['originIdolCardId']
                or card['category'].endswith('_Trouble')):
            ignored.add(cid)
    goals = defaultdict(list)
    for (cid, level, either), quantity in Counter((s.cid, s.grade, s.either) for s in deck).items():
        goals[cid].append(Goal(quantity, level, either))
    if minimum_cards > sum(g.copies for group in goals.values() for g in group):
        raise ValueError('竞技场练卡：目标张数下限超过目标卡组的总张数。')
    bridges = compact(options.get('transition', ''))
    transition = set()
    for name in bridges.split(';') if bridges else ():
        book.alternatives('stage', name, False)
        cid, _ = by_name[name]
        if cid in goals or cid in transition:
            raise ValueError('竞技场练卡：过渡卡不能重复，也不能与舞台目标同名。')
        transition.add(cid)
    settings = dict(stage=stage, grade=grade, transition=bridges, support_items=items, linked=linked,
                    minimum_items=minimum_items, minimum_cards=minimum_cards, maximum_junk=maximum_junk, retries=retries)
    return Training(dict(goals), transition, ignored, singles, names, support,
                    minimum_items, minimum_cards, maximum_junk, retries, settings)
