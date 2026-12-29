"""课程画面读数。调用约定对照 matto49/hiro-gakumas-hero df0d2ae9
perception/lesson.py (AGPL-3.0-or-later，KAA 派生部分 GPL-3.0)。
"""

from dataclasses import field, asdict, dataclass


@dataclass
class HandCard:
    slot: int
    name: str | None
    card_id: str | None
    upgraded: bool
    available: bool
    plan_type: str | None
    category: str | None
    rarity: str | None
    genki_cost: int | None
    hp_cost: int | None
    extra_cost: dict | None
    effect: str
    box: list[int]


@dataclass
class LessonState:
    remaining_turns: int | None
    hp: int | None
    genki: int | None
    hand: list[HandCard] = field(default_factory=list)
    unrecognized_cards: int = 0

    def to_dict(self):
        return asdict(self)


def _read_int(img, box):
    """与游戏字体识别分开，仅处理原课程数字框内的首个数字，保留零值。"""
    from agent.production.vision.digits import dddd_digits

    values = dddd_digits(img[box.y1:box.y2, box.x1:box.x2])
    return next(iter(values), None)


def read_hand(img):
    from agent.production.vision.hif import hand_cards
    from agent.production.vision.cards import card_summary

    hand = []
    missing = 0
    for slot, view in enumerate(hand_cards(img)):
        if view is None or view.card is None:
            missing += 1
            continue
        # 未认出的格子仍占一个位置。共用卡片摘要，保留本张卡的费用和实际强化形态。
        fields = dict(card_summary(view.card))
        hand.append(HandCard(slot=slot, available=view.available, box=list(view.rect.xywh),
                             upgraded=bool(fields.pop('upgrade')), plan_type=fields.pop('plan'), **fields))
    return hand, missing


def read_lesson(img):
    from agent.production.vision.ui_templates import box

    hand, missing = read_hand(img)
    turns, hp, genki = (_read_int(img, box('InProduce.InLesson.Box' + name)) for name in ('RemainingTurns', 'Hp', 'Genki'))
    return LessonState(turns, hp, genki, hand, missing)
