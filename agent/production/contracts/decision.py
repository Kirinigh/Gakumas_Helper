"""GKH 策略输入输出转换。协议对照 Hiro df0d2ae9 contracts/decision.py (AGPL-3.0-or-later)。"""

import json
from typing import Any
from dataclasses import field, dataclass

from .base import VERSION, OPTIONAL, Contract
from .action import Action

SOURCES = ('rule', 'plan', 'sim', 'llm', 'fallback', 'recommended', 'first', 'expert', 'bench', 'plugin')


@dataclass
class LLMTrace:
    """只保存旧决策引用的调用信息，不发起请求。"""

    adapter: str
    model: str | None
    seconds: float
    raw: str
    error: str | None = None
    prompt_version: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cost_usd: float | None = None


def llm_trace_from_call(c: dict) -> LLMTrace:
    payload = c.get('reply')
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    fields = ('error', 'prompt_version', 'input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens', 'cost_usd')
    return LLMTrace(c.get('adapter', 'claude-cli'), c.get('model'), float(c.get('seconds') or 0), text[:4000],
                    **{key: c[key] for key in fields if key in c})


@dataclass
class Candidate:
    action: Action
    preview: dict[str, Any] | None = None
    expected: float | None = None
    note: str | None = None


@dataclass
class Decision(Contract):
    action: Action
    reason: str = ''
    source: str = 'rule'
    confidence: float | None = None
    candidates: list[Candidate] = field(default_factory=list)
    plan: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    line: str = ''
    llm: list[LLMTrace] = field(default_factory=list)
    seconds: float | None = None
    decider: str | None = None
    plugin: str | None = field(default=None, metadata=OPTIONAL)
    version: str = VERSION

    def problems(self) -> list[str]:
        errors = super().problems()
        if self.source not in SOURCES:
            errors.append(f'$.source: {self.source!r} 不在 {SOURCES}')
        return errors

    @classmethod
    def from_battle(cls, d, *, calls=None, candidates=None, seconds=None):
        score = {'rule': 1.0, 'plan': 0.8, 'fallback': 0.3}.get(d.source)
        return cls(Action.from_legal(d.action), d.reason, d.source, score, candidates or [],
                   plan=list(d.plan or ()), warnings=list(d.warnings or ()), line=d.line or '',
                   llm=list(map(llm_trace_from_call, calls or ())), seconds=seconds, decider='battle')

    @classmethod
    def from_pick(cls, d, *, candidates=None, seconds=None):
        score = {'recommended': 0.5, 'first': 0.2}.get(d.source)
        return cls(Action.activate_effect(d.choice), d.reason, d.source, score, candidates or [],
                   line=d.line or '', llm=list(map(llm_trace_from_call, d.calls or ())), seconds=seconds, decider='pick')

    def to_battle(self):
        token = self.action.legal_key()
        if token is None:
            raise ValueError(f'不是考试动作：{self.action}')
        from agent.production.brain.rules import Decision as BattleDecision

        return BattleDecision(token, self.reason, self.source, plan=list(self.plan), line=self.line, warnings=list(self.warnings))
