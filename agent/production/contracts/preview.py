"""策略的候选预演摘要。字段对照 Hiro df0d2ae9 contracts/preview.py (AGPL-3.0-or-later)。"""

from typing import Any
from dataclasses import field, dataclass

from .base import VERSION, Contract
from .action import Action


@dataclass
class Preview(Contract):
    action: Action
    immediate: dict[str, Any] = field(default_factory=dict)
    expected: float | None = None
    spread: float | None = None
    vs_best: float | None = None
    vs_best_se: float | None = None
    turn_passed: bool | None = None
    summary: dict[str, Any] | None = None
    engine: str = 'sim'
    worlds: int | None = None
    preview_ms: float | None = None
    worlds_planned: int | None = None
    worlds_done: int | None = None
    eliminated: str | None = None
    version: str = VERSION

    @classmethod
    def from_sim(cls, p, action: Action):
        deltas = {key: list(value) if isinstance(value, (list, tuple)) else value for key, value in p.immediate.items()}
        samples = getattr(p, 'samples', None)
        metrics = {key: float(getattr(p, key)) for key in ('expected', 'spread', 'vs_best', 'vs_best_se')}
        timings = {key: getattr(p, key, None) for key in ('preview_ms', 'worlds_planned', 'worlds_done', 'eliminated')}
        return cls(action, deltas, turn_passed=bool(p.turn_passed), summary=p.to_prompt(),
                   worlds=None if samples is None else len(samples), **metrics, **timings)

    @classmethod
    def from_slots(cls, slots: dict):
        return [cls.from_sim(result, Action.from_legal(token)) for token, result in slots.items()]
