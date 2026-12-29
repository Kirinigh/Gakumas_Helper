"""培育决策的已知字段。数据契约参照 matto49/hiro-gakumas-hero df0d2ae9 state/produce.py (AGPL-3.0-or-later)。"""

from copy import deepcopy
from dataclasses import field, asdict, dataclass

ATTRS = ('Vo', 'Da', 'Vi')
SELECTION = 'produce-007'
FINALS = 'produce-008'


@dataclass
class DeckCard:
    card_id: str
    upgrade: int = 0
    customized: bool = False
    customize: dict[str, int] = field(default_factory=dict)


@dataclass
class SupportCard:
    support_card_id: str
    level: int | None = None
    limit_rank: str | None = None


@dataclass
class LessonOption:
    main: str
    sub: str | None = None
    sp: bool | None = None


def _restore(rows, record):
    return [row if isinstance(row, record) else record(**row) for row in rows]


def card_position(deck, facts, *, exchange=False):
    """位置只接受回执里的牌组下标。无下标时，仅能扣减一个等价副本。"""
    if exchange:
        card, level = facts.get('remove_card_id'), facts.get('remove_upgrade')
        if type(level) is not int or not facts.get('card_id'):
            return None
    else:
        card, level = facts.get('card_id'), facts.get('upgrade')
    if not card:
        return None
    hits = [i for i, row in enumerate(deck or ()) if row.get('card_id') == card
            and (level is None or row.get('upgrade') == level)]
    if not exchange and type(index := facts.get('deck_index')) is int and index in hits:
        return index
    if hits and all(deck[i] == deck[hits[0]] for i in hits):
        return hits[0]
    return None


def reviewed_deck(prior, rows):
    """按本次一览的顺序重建。定制详情只随匹配的实体带回，优先匹配可见标记。"""
    result = [dict(card_id=row.get('card_id'), upgrade=int(row.get('upgrade') or 0),
                   customized=bool(row.get('customized') or row.get('customize'))) for row in rows]
    remaining = [row for row in prior or () if row.get('customize')]
    # 完整重建先消费带详情的旧实体，随后匹配标记。避免先出现的普通副本抢走定制。
    priority = sorted(range(len(rows)), key=lambda i: (bool(rows[i].get('customize')), result[i]['customized']), reverse=True)
    for i in priority:
        dest = result[i]
        known = rows[i].get('customize')
        copies = [old for old in remaining if old['card_id'] == dest['card_id'] and (not known or old['customize'] == known)]
        candidates = [old for old in copies if old.get('upgrade') == dest['upgrade']] or copies
        if known:
            dest['customize'] = dict(known)
        elif not candidates or any(old['customize'] != candidates[0]['customize'] for old in candidates):
            continue
        elif not dest['customized'] and sum(row['card_id'] == dest['card_id'] and row['upgrade'] == dest['upgrade']
                                            and not row['customized'] for row in result) > len(candidates):
            continue
        else:
            dest.update(customize=dict(candidates[0]['customize']), customized=True)
        if candidates:
            remaining.remove(candidates[0])
    return result


@dataclass
class ProduceState:
    """用于策略计算的完整视图。是否实际读到某字段由 GameState 记录。"""

    idol_card_id: str
    mode: str
    step: int
    stamina: int
    max_stamina: int
    produce_point: int
    params: dict[str, int]
    growth_permil: dict[str, int]
    star: int | None = None
    star_permil: int = 1000
    param_cap: int = 3000
    deck: list[DeckCard] = field(default_factory=list)
    drinks: list[str] = field(default_factory=list)
    drink_capacity: int = 3
    items: list[str] = field(default_factory=list)
    wappen_left: int = 20
    rerolls_left: int = 0
    excludes_left: int = 0
    excluded: list[str] = field(default_factory=list)
    upgrades_done: int = 0
    deletes_done: int = 0
    lessons: dict[int, list[LessonOption]] = field(default_factory=dict)
    supports: list[SupportCard] = field(default_factory=list)
    main_attr: str | None = None
    votes: int | None = None
    rest_left: int | None = None
    challenge_items: list[str] = field(default_factory=list)

    @property
    def family(self) -> str | None:
        from .modes import family

        return family(self.mode)

    def to_dict(self) -> dict:
        data = asdict(self)
        # 未读到突破段的编成沿用原字段。不能按当前等级反推突破段。
        for card in data['supports']:
            if card.get('limit_rank') is None:
                card.pop('limit_rank', None)
        return data

    @classmethod
    def from_dict(cls, d: dict) -> 'ProduceState':
        # JSON 的日程键为字符串。重建后允许策略修改副本，不改变原始观测。
        data = deepcopy(d)
        for key, record in (('deck', DeckCard), ('supports', SupportCard)):
            if key in data:
                data[key] = _restore(data[key], record)
        data['lessons'] = {int(day): _restore(rows, LessonOption) for day, rows in data.get('lessons', {}).items()}
        return cls(**data)
