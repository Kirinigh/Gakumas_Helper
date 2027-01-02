"""Device-free choices for the screen-only and rule-backed exam hosts."""

from __future__ import annotations

import sys
from enum import Enum
from math import isfinite
from dataclasses import dataclass


class HighScoreContractError(ValueError):
    """Raised when a high-score request cannot describe a trustworthy decision."""


class ActionKind(str, Enum):
    PLAY_CARD = "PLAY_CARD"
    USE_DRINK = "USE_DRINK"
    END_TURN = "END_TURN"
    HOLD_CARD = "HOLD_CARD"
    MOVE_CARD = "MOVE_CARD"
    FREE_PLAY = "FREE_PLAY"
    PAID_PLAY = "PAID_PLAY"
    CHOOSE_TARGET = "CHOOSE_TARGET"
    FINISH_SELECTION = "FINISH_SELECTION"


@dataclass(frozen=True)
class GameAction:
    kind: ActionKind
    card_instance_id: str | None = None
    drink_id: str | None = None
    target_id: str | None = None
    source_slot: int | None = None

    def validate(self) -> None:
        if self.kind in {
            ActionKind.PLAY_CARD,
            ActionKind.HOLD_CARD,
            ActionKind.MOVE_CARD,
            ActionKind.FREE_PLAY,
            ActionKind.PAID_PLAY,
        }:
            if not self.card_instance_id:
                raise HighScoreContractError(f"{self.kind.value} requires card_instance_id")
        if self.kind is ActionKind.USE_DRINK and not self.drink_id:
            raise HighScoreContractError("USE_DRINK requires drink_id")
        if self.kind is ActionKind.CHOOSE_TARGET and not self.target_id:
            raise HighScoreContractError("CHOOSE_TARGET requires target_id")


@dataclass(frozen=True)
class DecisionIntent:
    """A proposal can have a target and an estimate, never an execution grant."""

    action: GameAction
    estimated_score: float | None = None

    def __post_init__(self):
        if self.estimated_score is not None and (
                type(self.estimated_score) not in (int, float) or not isfinite(self.estimated_score)):
            raise ValueError('decision_box_invalid_estimate')


class DecisionPhase(str, Enum):
    READY = 'ready'
    PROPOSED = 'proposed'
    DISPATCHED = 'dispatched'
    AWAITING_FEEDBACK = 'awaiting_feedback'
    COMMITTED = 'committed'
    TERMINAL = 'terminal'
    SETTLED = 'settled'
    FAILED = 'failed'
    CLOSED = 'closed'


def confirmed_dispatch(pending):
    """A confirmed input still awaits game feedback. Opening taps alone do not confirm it."""
    progress = pending.get('choice_progress') or {}
    confirm = progress.get('steps', {}).get('confirm') or {}
    return bool(pending.get('confirmed') or pending.get('choices') or confirm.get('job') or any(
        tap.get('job') and tap.get('phase') in ('primary', 'drink-use', 'dialog-confirm', 'card-confirm')
        for tap in pending.get('taps', ())))


def bind_native_token(token, legal):
    """Bind a model/search response without letting False or 0.0 identify the first slot."""
    if isinstance(token, (list, tuple)):
        key = tuple(token)
        if (key == ('end',) or len(key) == 2 and key[0] in ('play', 'drink')
                and type(key[1]) is int and key[1] >= 0) and key in legal:
            return key
    raise ValueError('idol_road_native_search_action_not_visible')


@dataclass
class ScreenRecommendation:
    """One exam's visual recommendation, independent of a deck, model or device.

    The reader supplies available (physical slot, centre x, width) cards and
    (label, confidence, left, width) detections from the same screen. The
    host owns the original recommendation wait and all action receipts.
    """

    opening_drinks: bool = False

    def before_cards(self, *, cards, drinks, blocked):
        """Avoid a card recognition pass when only a bottle or SKIP is needed."""
        if self.opening_drinks:
            for slot in drinks:
                if (key := f'drink:{slot}') not in blocked:
                    return key
            self.opening_drinks = False
        if 'skip' not in blocked and not any(f'play:{slot}' not in blocked for slot, _, _ in cards):
            return 'skip'
        return None

    def choose(self, *, cards, drinks, blocked, rows, wait_elapsed):
        cards = tuple(card for card in cards if f'play:{card[0]}' not in blocked)
        early = self.before_cards(cards=cards, drinks=drinks, blocked=blocked)
        if early is not None or not cards:
            return early
        ranked = []
        for label, score, left, width in rows:
            if label not in ('suggestions', 'cards'):
                continue
            center = left + width / 2
            slot, x, card_width = min(cards, key=lambda card: abs(card[1] - center))
            if abs(x - center) <= min(width, card_width) / 2:
                ranked.append((label == 'suggestions', score, slot))
        if ranked:
            suggested, _, slot = max(ranked)
            if suggested or len(cards) == 1 or wait_elapsed:
                return f'play:{slot}'
        if len(cards) == 1 or wait_elapsed:
            return f'play:{cards[0][0]}'
        return None


# External strategy providers can still import the public short spelling.
# Share the action types used by the canonical Maa entry.
sys.modules.setdefault(__name__[6:] if __name__.startswith('agent.') else 'agent.' + __name__, sys.modules[__name__])
