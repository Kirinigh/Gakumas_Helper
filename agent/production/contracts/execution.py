"""Maa 派发后记录。字段对照 Hiro df0d2ae9 contracts/execution.py (AGPL-3.0-or-later)。"""

from dataclasses import field, dataclass

from .base import VERSION, Contract
from .action import Action


@dataclass
class ExecutionResult(Contract):
    """由宿主报告成功与实际点击，未核对的页面转移保持未知。"""

    action: Action
    ok: bool
    taps: list[list[int]] = field(default_factory=list)
    waited_s: float = 0.0
    page_before: str | None = None
    page_after: str | None = None
    expected_transition: bool | None = None
    retries: int = 0
    error: str | None = None
    seconds: float = 0.0
    version: str = VERSION
