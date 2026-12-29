"""培育和考试共用的牌面、饮料与存档字段。

字段和效果识别规则依据 matto49/hiro-gakumas-hero df0d2ae9
brain/cards.py (AGPL-3.0-or-later)。
"""

import re
import json
from typing import Self
from functools import cache
from dataclasses import field, asdict, dataclass

_MARKUP = re.compile(r'<[^>]+>')
_CATEGORY = {
    'ProduceCardCategory_ActiveSkill': 'active',
    'ProduceCardCategory_MentalSkill': 'mental',
    'ProduceCardCategory_Trouble': 'trouble',
}


def description_text(raw) -> str:
    """按原顺序拼接主表片段，隔开相邻的两个数值。"""
    parts = json.loads(raw) if isinstance(raw, str) else raw
    chunks = []
    for part in parts or ():
        text = _MARKUP.sub('', part.get('text') or '')
        if not text:
            continue
        if chunks and chunks[-1][-1].isdigit() and text[0].isdigit():
            chunks.append(' ')
        chunks.append(text)
    return ''.join(chunks).strip()


@dataclass
class CardTags:
    clears_genki: bool = False
    halves_genki: bool = False
    once: bool = False
    extra_actions: int = 0
    draws: int = 0
    adds_turn: bool = False
    sustained_turns: int | None = None
    permanent_boost: bool = False
    permanent_trigger: bool = False
    delayed_turns: int | None = None
    makes_sleep: bool = False
    is_sleep: bool = False
    genki_score_pct: int = 0
    impression_score_pct: int = 0
    score_condition: str | None = None
    score_condition_troubles: int | None = None
    genki_min: int | None = None


def _amount(pattern: str, text: str) -> int | None:
    match = re.search(pattern, text)
    return int(match[1]) if match else None


def _immediate_scores(tags: CardTags, text: str) -> None:
    # 与历史记录一致，只在百分比前 25 个字符内检查持续、预约、附魔触发词。
    highest = {'元気': 0, '好印象': 0}
    for hit in re.finditer(r'(元気|好印象)の(\d+)%分パラメータ上昇', text):
        prefix = text[:hit.start()]
        if re.search('ターン開始時|ターン後|スキルカード使用時', prefix[-25:]):
            continue
        highest[hit[1]] = max(highest[hit[1]], int(hit[2]))
        condition = re.search(r'([^\d+]*?が\d+枚?以上)の場合、$', prefix)
        if condition:
            tags.score_condition = condition[1]
            troubles = _amount(r'トラブルカードが(\d+)枚以上', condition[1])
            if troubles is not None:
                tags.score_condition_troubles = troubles
    tags.genki_score_pct = highest['元気']
    tags.impression_score_pct = highest['好印象']


def parse_tags(name: str, text: str, *, once: bool = False) -> CardTags:
    draws = re.findall(r'スキルカードを(?:(\d+)枚)?引く', text)
    actions = re.findall(r'スキルカード使用数追加\+?(\d+)', text)
    tags = CardTags(
        once=once or 'レッスン中1回' in text,
        clears_genki='元気を0にする' in text,
        halves_genki='元気を半分' in text,
        genki_min=_amount(r'元気が(\d+)以上の場合、使用可', text),
        extra_actions=sum(map(int, actions)),
        draws=sum(int(n or 1) for n in draws),
        adds_turn='ターン追加' in text,
        makes_sleep=bool(re.search('眠気を.*生成', text)),
        is_sleep=name.startswith('眠気'),
        sustained_turns=_amount(r'以降の(\d+)ターンの間、ターン開始時、元気の', text),
        delayed_turns=_amount(r'(\d+)ターン後、', text),
        permanent_trigger=bool(re.search('(?:以降|レッスン終了まで)、ターン開始時', text)),
        permanent_boost=bool(re.search(r'パラメータ上昇量増加\d+%(?!（\d+ターン）)', text)),
    )
    _immediate_scores(tags, text)
    return tags


@dataclass
class CardView:
    slot: int
    name: str
    card_id: str | None
    upgrade: int | None
    available: bool
    category: str
    cost: int
    hp_cost: int
    extra_cost: dict | None
    text: str
    tags: CardTags = field(default_factory=CardTags)
    badge_score: int | None = None

    def to_dict(self) -> dict:
        record = asdict(self)
        record['tags'] = {key: value for key, value in record['tags'].items() if value}
        return record

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        fields = d.copy()
        return cls(tags=CardTags(**(fields.pop('tags', None) or {})), **fields)


def card_view(slot: int, card, *, available: bool) -> CardView:
    """未知牌仍占一个原手牌位。通常费用和强制体力消耗分开传递。"""
    if card is None:
        return CardView(slot, '（未识别）', None, 0, available, 'unknown', 0, 0, None, '')
    text = description_text(card.produce_descriptions) or card.effect_display_text or ''
    extra = dict(type=card.cost_type, value=card.cost_value) if card.cost_value else None
    return CardView(
        slot, card.name, card._id, card.upgrade_count or 0, available,
        _CATEGORY.get(str(card.category), 'unknown'), card.stamina or 0, card.force_stamina or 0, extra, text,
        parse_tags(card.name, text, once='Lost' in str(card.play_move_position_type)),
    )


@dataclass
class DrinkView:
    slot: int
    name: str
    drink_id: str | None
    text: str

    @property
    def repeats_card(self) -> bool:
        return any(phrase in self.text for phrase in ('効果をもう1回発動', 'もう一度発動'))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        return cls(**d)


def select(sql: str, *args):
    from agent.production import master
    from agent.production.state.catalog import CatalogUnavailable

    try:
        rows = master.rows(sql, *args)
    except CatalogUnavailable:
        return None
    return next(iter(rows), None)


@cache
def _drink_text(drink_id: str) -> str:
    record = select('SELECT produceDescriptions FROM ProduceDrink WHERE id = ?', drink_id)
    return description_text(record[0]) if record else ''


def drink_view(slot: int, drink) -> DrinkView:
    return DrinkView(slot, drink.name, drink.id, _drink_text(drink.id))
