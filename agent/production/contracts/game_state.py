"""GKH 培育、考试持久状态。字段对照 Hiro df0d2ae9 contracts/game_state.py (AGPL-3.0-or-later)。"""

from typing import Any
from dataclasses import MISSING, field, fields, dataclass

from .base import VERSION, OPTIONAL, Contract
from .events import Event

MODES = ('home', 'produce', 'contest', 'daily', 'unknown')
PRIORITY = dict(save=4, review=3, event=2, screen=2, infer=1)


@dataclass
class PageState:
    name: str = 'unknown'
    area: str = 'unknown'
    since_seq: int = 0
    stable: bool = False
    frames: int = 0


@dataclass
class Source:
    origin: str
    seq: int
    by: str | None = field(default=None, metadata=OPTIONAL)


@dataclass
class ExamSession:
    label: str | None = None
    turn: int = 0
    last_remaining: int | None = None
    brief_permil: dict[str, int] | None = None
    brief_exam_no: int | None = None
    lesson: dict | None = None
    pending_remaining: int | None = field(default=None, metadata=OPTIONAL)
    unread_remaining: int = field(default=0, metadata=OPTIONAL)
    left_exam: bool = field(default=False, metadata=OPTIONAL)
    panel: dict[str, Any] | None = field(default=None, metadata=OPTIONAL)


@dataclass
class GameState(Contract):
    mode: str = 'unknown'
    page: PageState = field(default_factory=PageState)
    produce: dict[str, Any] | None = None
    exam: dict[str, Any] | None = None
    exam_session: ExamSession = field(default_factory=ExamSession)
    page_fields: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, Source] = field(default_factory=dict)
    seq: int = 0
    pending_page: PageState | None = None
    conflicts: list[str] = field(default_factory=list)
    field_status: dict[str, str] = field(default_factory=dict)
    pending_review: list[str] = field(default_factory=list)
    ledger: list[Event] = field(default_factory=list)
    hidden: dict[str, Any] = field(default_factory=dict, metadata=OPTIONAL)
    version: str = VERSION

    def source_of(self, key: str) -> Source | None:
        return self.sources.get(key)

    def problems(self) -> list[str]:
        errors = super().problems()
        if self.mode not in MODES:
            errors.append(f'$.mode: {self.mode!r} 不在 {MODES}')
        for name, source in self.sources.items():
            if source.origin not in PRIORITY:
                errors.append(f'$.sources.{name}: 来源 {source.origin!r} 不在 {tuple(PRIORITY)}')
        return errors

    def produce_state(self):
        """从已观测字段构造计算输入。HIF 星星缺读与确认为零的含义不同。"""
        if not self.produce:
            return None
        from agent.production.state.modes import NIA, HAJIME, family
        from agent.production.state.produce import ProduceState

        values = {}
        for column in fields(ProduceState):
            value = self.produce.get(column.name)
            if value is not None:
                values[column.name] = value
            elif column.default is MISSING and column.default_factory is MISSING:
                return None
        if 'star' not in values and family(values.get('mode')) not in (HAJIME, NIA):
            return None
        return ProduceState.from_dict(values)

    def unobserved_produce_fields(self) -> list[str]:
        from agent.production.state.produce import ProduceState

        data = self.produce or {}
        return [col.name for col in fields(ProduceState) if data.get(col.name) is None]
