"""GKH 培育与考试的本地数据模型。

序列化字段、动作标识和页面目录对照 matto49/hiro-gakumas-hero
df0d2ae9 的 src/hiro/contracts（AGPL-3.0-or-later）。
"""

from .base import VERSION, Contract, SchemaError, check, schema_for
from .trace import Step, TraceWriter, read_steps
from .action import EXAM_KINDS, Action, ActionKind, step_type
from .events import EVENT_KINDS, Check, Event, Expect, Prediction
from .preview import Preview
from .decision import Decision, LLMTrace, Candidate, llm_trace_from_call
from .execution import ExecutionResult
from .game_state import MODES, PRIORITY, Source, GameState, PageState, ExamSession
from .observation import FIELD_CATALOG, PageObs, FieldMeta, Observation

CONTRACTS = (Observation, GameState, Action, Decision, Preview, ExecutionResult, Step, Event, Prediction, Check)

__all__ = [
    'CONTRACTS', 'EVENT_KINDS', 'EXAM_KINDS', 'FIELD_CATALOG', 'MODES', 'PRIORITY', 'VERSION',
    'Action', 'ActionKind', 'Candidate', 'Check', 'Contract', 'Decision', 'Event', 'ExamSession', 'ExecutionResult',
    'Expect', 'FieldMeta', 'GameState', 'LLMTrace', 'Observation', 'PageObs', 'PageState', 'Prediction', 'Preview',
    'SchemaError', 'Source', 'Step', 'TraceWriter', 'check', 'llm_trace_from_call', 'read_steps', 'schema_for', 'step_type',
]
