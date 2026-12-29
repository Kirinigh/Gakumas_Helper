"""GKH 培育与考试意图。动作名与参数对照 Hiro df0d2ae9 contracts/action.py (AGPL-3.0-or-later)。"""

from enum import Enum
from typing import Any
from dataclasses import field, dataclass

from .base import VERSION, Contract


class ActionKind(str, Enum):
    PRODUCE_NEXT = 'ProduceNext'
    ACTIVATE_EFFECT = 'ActivateEffect'
    EXCLUDE_CARD = 'ExcludeCard'
    REROLL = 'Reroll'
    SHOP_BUY = 'ShopBuy'
    SHOP_UPGRADE_CARD = 'ShopUpgradeCard'
    SHOP_END = 'ShopEnd'
    EVENT_SELECT = 'EventSelect'
    PRESENT_RECEIVE = 'PresentReceive'
    INTERVAL_BUY = 'IntervalBuy'
    INTERVAL_UPGRADE_CARD = 'IntervalUpgradeCard'
    INTERVAL_CHANGE_CARD = 'IntervalChangeCard'
    INTERVAL_END = 'IntervalEnd'
    CUSTOMIZE_CARD = 'CustomizeCard'
    CUSTOMIZE_END = 'CustomizeEnd'
    SELECT_FORMATION = 'SelectFormation'
    CHANGE_CARD = 'ChangeCard'
    REMOVE_CARD = 'RemoveCard'
    ENHANCE_CARD = 'EnhanceCard'
    DIALOG = 'Dialog'
    SELECT_QUALIFY_MEMORY = 'SelectQualifyMemory'
    DISCARD_DRINK = 'DiscardDrink'
    PLAY_CARD = 'PlayCard'
    USE_DRINK = 'UseDrink'
    SKIP = 'Skip'
    CONTINUE = 'Continue'
    WAIT = 'Wait'
    RECOVER = 'Recover'
    NOOP = 'Noop'


_SLOTS = {ActionKind.PLAY_CARD: 'play', ActionKind.USE_DRINK: 'drink'}
EXAM_KINDS = {*_SLOTS, ActionKind.SKIP}
_UI_KINDS = (ActionKind.CONTINUE, ActionKind.WAIT, ActionKind.RECOVER, ActionKind.NOOP)
_ATTR = {'Vo': 'Vocal', 'Da': 'Dance', 'Vi': 'Visual'}
STEP_TYPE = {
    **{('training', attr, special): f'OpenLesson{name}{suffix}'
       for attr, name in _ATTR.items() for special, suffix in ((False, 'Normal'), (True, 'Sp'))},
    **{('class', attr, None): f'EventSchool{name}' for attr, name in _ATTR.items()},
    ('outing', None, None): 'EventActivity',
    ('gift', None, None): 'Present',
    ('shop', None, None): 'Shop',
    ('rest', None, None): 'Refresh',
    ('special_guidance', None, None): 'SpecialGuidance',
}


def step_type(option: str, attr: str | None = None, sp: bool | None = None) -> str:
    # SP 未知时只为请求命名，观测中的 sp 仍保留 None。
    if option == 'training':
        return STEP_TYPE.get((option, attr, sp), STEP_TYPE.get((option, attr, False), option))
    return STEP_TYPE.get((option, attr, None), option)


@dataclass
class Action(Contract):
    """意图只含目标和选择，不含执行坐标。"""

    kind: ActionKind
    args: dict[str, Any] = field(default_factory=dict)
    version: str = VERSION

    @classmethod
    def play_card(cls, slot: int):
        return cls(ActionKind.PLAY_CARD, dict(slot=int(slot)))

    @classmethod
    def use_drink(cls, slot: int):
        return cls(ActionKind.USE_DRINK, dict(slot=int(slot)))

    @classmethod
    def skip(cls):
        return cls(ActionKind.SKIP)

    @classmethod
    def from_legal(cls, s: str):
        name, _, slot = s.partition(':')
        match name:
            case 'skip':
                return cls.skip()
            case 'play':
                return cls.play_card(slot)
            case 'drink':
                return cls.use_drink(slot)
            case _:
                raise ValueError(f'不是考试动作：{s!r}')

    def legal_key(self) -> str | None:
        if self.kind is ActionKind.SKIP:
            return 'skip'
        if self.kind is ActionKind.PLAY_CARD or self.kind is ActionKind.USE_DRINK:
            return f"{_SLOTS[self.kind]}:{self.args['slot']}"
        return None

    @property
    def slot(self) -> int | None:
        return self.args.get('slot')

    def __str__(self) -> str:
        return self.legal_key() or self.kind.value + (str(self.args) if self.args else '')

    @classmethod
    def produce_next(cls, option: str, *, attr: str | None = None, sp: bool | None = None, select_number: int | None = None):
        args = dict(step_type=step_type(option, attr, sp), option=option, attr=attr, sp=sp, select_number=select_number)
        return cls(ActionKind.PRODUCE_NEXT, args)

    @classmethod
    def activate_effect(cls, *pick_indexes: int):
        return cls(ActionKind.ACTIVATE_EFFECT, dict(pick_indexes=list(map(int, pick_indexes))))

    @classmethod
    def exclude_card(cls, pick_index: int):
        return cls(ActionKind.EXCLUDE_CARD, dict(pick_index=int(pick_index)))

    @classmethod
    def event_select(cls, select: int):
        return cls(ActionKind.EVENT_SELECT, dict(select=int(select)))

    @classmethod
    def ui(cls, kind: ActionKind, **args):
        if kind not in _UI_KINDS:
            raise AssertionError
        return cls(kind, args)
