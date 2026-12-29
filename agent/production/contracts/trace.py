"""GKH 每步记录及分段续写。格式对照 Hiro df0d2ae9 contracts/trace.py (AGPL-3.0-or-later)。"""

import json
import time
from typing import Any
from pathlib import Path
from datetime import datetime
from dataclasses import field, dataclass
from collections.abc import Iterator

from .base import VERSION, Contract
from .events import Check, Event, Prediction
from .preview import Preview
from .decision import Decision
from .execution import ExecutionResult
from .game_state import GameState
from .observation import Observation

TRACES = Path('traces')


@dataclass
class Step(Contract):
    """state 固定在执行前，执行后另有观测时由宿主提供 state_after。"""

    seq: int
    t: float
    observation: Observation
    state: GameState
    decision: Decision | None = None
    previews: list[Preview] = field(default_factory=list)
    execution: ExecutionResult | None = None
    observations_before: list[Observation] = field(default_factory=list)
    observations_after: list[Observation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    state_after: GameState | None = None
    events: list[Event] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    version: str = VERSION


def read_steps(trace_dir: Path | str) -> Iterator[Step]:
    """逐行恢复，错误抛给原调用方，避免跳读未决动作。"""
    with (Path(trace_dir) / 'steps.jsonl').open(encoding='utf-8') as records:
        for line in records:
            if line.strip():
                yield Step.from_json(line)


def _last_seq(trace_dir: Path) -> int:
    """仅续号可忽略损坏行。帧可能已交给 Maa，但对应决策尚未写盘。"""
    high = max((int(frame.stem) for frame in (trace_dir / 'frames').glob('*.jpg') if frame.stem.isdecimal()), default=0)
    log = trace_dir / 'steps.jsonl'
    if log.is_file():
        # 让 JSON 按行解码。截断的多字节字符也只影响所在行。
        with log.open('rb') as records:
            for line in records:
                try:
                    high = max(high, int(json.loads(line).get('seq') or 0))
                except (AttributeError, ValueError):
                    continue
    return high


def _initial_separator(log: Path) -> str:
    """只查文件尾。未写新记录就关闭时，原件不能多出换行。"""
    if log.is_file() and log.stat().st_size:
        with log.open('rb') as records:
            records.seek(-1, 2)
            if records.read(1) != b'\n':
                return '\n'
    return ''


def _platform_meta():
    from agent.production.devices import active

    # GKH 只借用已绑定任务，离线读写不假定设备或识别后端。
    device = ocr = None
    if active.active():
        from agent.production.vision.ocr import engine

        device, ocr = 'maa', engine()
    return dict(device=device, screenshot=None, ocr=ocr, native=None)


def _account_meta():
    # 和续跑筛选共用本地记录。查不到就没有账号字段，绝不把未知写成上段的账号。
    from agent.production.state.idol_locks import current_account_info

    try:
        account, _ = current_account_info()
    except (OSError, ImportError, ValueError):
        return {}
    return {'account': account} if account else {}


class TraceWriter:
    """只写每步与续跑信息。截图文件由已有 Maa 保存回调管理。"""

    def __init__(self, root: Path = TRACES, name: str | None = None, meta: dict[str, Any] | None = None, *, save_frame=None):
        self.dir = Path(root) / (name or datetime.now().strftime('%Y%m%d-%H%M%S'))
        (self.dir / 'frames').mkdir(parents=True, exist_ok=True)
        self.seq = _last_seq(self.dir)
        self._save_frame = save_frame
        run = self.dir / 'run.json'
        segment = dict(started=time.time(), platform=_platform_meta(), **_account_meta())
        segment.update(meta or {})
        try:
            first = json.loads(run.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            first = None
        if first is None:
            first = segment
        else:
            segment['first_seq'] = self.seq + 1
            first.setdefault('segments', []).append(segment)
        run.write_text(json.dumps(first, ensure_ascii=False, indent=1), encoding='utf-8')
        log = self.dir / 'steps.jsonl'
        self._prefix = _initial_separator(log)
        self._steps = log.open('a', encoding='utf-8')

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def save_frame(self, seq: int, image) -> str | None:
        return self._save_frame(seq, image) if self._save_frame is not None else None

    def write(self, step: Step) -> None:
        self._steps.write(self._prefix + step.to_json() + '\n')
        self._prefix = ''
        self._steps.flush()

    def close(self) -> None:
        self._steps.close()
