"""GKH 培育与考试共享控制流，接口对照 Hiro df0d2ae9 loop/errors.py (AGPL-3.0-or-later)。"""


class ResumeBlocked(RuntimeError):
    """本次运行停止，留在当前页面供外层交接。"""


class DriveTimeoutError(ResumeBlocked):
    """特定步骤等候超时，可由该步骤的调用方按已有规则恢复。"""


class HandBack(RuntimeError):
    """交回判页。按 kind 在同一局累计，不能按普通故障重跑上一个动作。"""

    def __init__(self, message: str, *, kind: str = "handback", limit: int = 10, category: str = "unhandled"):
        super().__init__(message)
        self.kind = kind
        self.limit = limit
        self.category = category
