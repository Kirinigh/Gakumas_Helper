"""GKH 事件记录与预期比较。字段、事件名对照 Hiro df0d2ae9 contracts/events.py (AGPL-3.0-or-later)。"""

from typing import Any
from collections import Counter
from dataclasses import field, dataclass

from .base import VERSION, Contract

ORIGINS = ('action', 'observed', 'inferred', 'review')
BASES = ('master', 'community', 'sim', 'observe_only')
VERDICTS = ('consistent', 'read_error', 'model_gap', 'unpredicted')
CHECK_ACTIONS = ('accept', 'discard_reread', 'mark_pending', 'active_review')
FIELD_STATUS = ('verified', 'predicted', 'observed', 'pending', 'unknown')
EVENT_KINDS = tuple((
    'PRODUCE_START DAY_ADVANCE LESSON STUDY OUTING GIFT ALLOWANCE REST '
    'CARD_ACQUIRE CARD_REROLL CARD_EXCLUDE CARD_UPGRADE CARD_DELETE CARD_CHANGE CARD_AUTO_PROCESS '
    'CARD_CUSTOMIZE SHOP_BUY DRINK_ACQUIRE DRINK_USE DRINK_DISCARD PITEM_ACQUIRE PITEM_CUSTOMIZE PITEM_TRIGGER '
    'WAPPEN_TRIGGER EXAM_START EXAM_RESULT ROUND_INTERVAL_BUY UNMODELED_CHANGE DECK_REVIEW'
).split())


@dataclass
class Event(Contract):
    seq: int
    kind: str
    origin: str
    args: dict[str, Any] = field(default_factory=dict)
    basis: str = 'observe_only'
    confirmed: bool | None = None
    ref: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None
    note: str | None = None
    version: str = VERSION

    def problems(self) -> list[str]:
        errors = super().problems()
        if self.kind not in EVENT_KINDS:
            errors.append(f'$.kind: {self.kind!r} 不在事件表')
        if self.origin not in ORIGINS:
            errors.append(f'$.origin: {self.origin!r} 不在 {ORIGINS}')
        if self.basis not in BASES:
            errors.append(f'$.basis: {self.basis!r} 不在 {BASES}')
        return errors


@dataclass
class Expect:
    value: Any = None
    min: float | None = None
    max: float | None = None
    exact: bool = False
    tolerance: float | None = None
    note: str | None = None

    def admits(self, observed: Any) -> bool:
        # 未读不产生矛盾。精确比较牌组时允许次序变化，保留重复实例的数量。
        if observed is None:
            return True
        numbers = (int, float)
        numeric = isinstance(self.value, numbers) and isinstance(observed, numbers)
        if self.exact:
            if isinstance(observed, list) and isinstance(self.value, list):
                return Counter(map(str, observed)) == Counter(map(str, self.value))
            if numeric and self.tolerance:
                return abs(self.value - observed) <= self.tolerance
            return observed == self.value
        if not isinstance(observed, numbers):
            return True
        lower, upper = self.min, self.max
        if numeric:
            radius = self.tolerance or 0
            if lower is None:
                lower = self.value - radius
            if upper is None:
                upper = self.value + radius
        return (lower is None or lower <= observed) and (upper is None or observed <= upper)


@dataclass
class Prediction(Contract):
    seq: int
    event_seq: int
    fields: dict[str, Expect] = field(default_factory=dict)
    due: str = 'any'
    expires_after: int | None = None
    version: str = VERSION


@dataclass
class Check(Contract):
    seq: int
    field: str
    predicted: Any = None
    observed: Any = None
    verdict: str = 'unpredicted'
    rule: str = 'prediction'
    action: str = 'accept'
    retries: int = 0
    note: str | None = None
    version: str = VERSION

    def problems(self) -> list[str]:
        errors = super().problems()
        if self.verdict not in VERDICTS:
            errors.append(f'$.verdict: {self.verdict!r} 不在 {VERDICTS}')
        if self.action not in CHECK_ACTIONS:
            errors.append(f'$.action: {self.action!r} 不在 {CHECK_ACTIONS}')
        return errors
