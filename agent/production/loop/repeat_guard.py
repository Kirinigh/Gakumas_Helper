"""培育会话的重复动作和进展观测。签名、计数与缩略图对照 Hiro df0d2ae9 loop/repeat_guard.py (AGPL-3.0-or-later)。"""

import json
import hashlib

from .errors import ResumeBlocked
from .pause_flag import active_clock

REPEAT_MAX = 3
SCREEN_DIFF = 8.0
VOLATILE = frozenset(
    "center centers box rect conf confidence seconds ms t timings_ms raw img badge_score screenshot stable_frames source".split()
)


class RepeatedNoEffect(ResumeBlocked):
    """由会话根据真实动作结果决定是否中止。"""


def _canonical(value):
    if isinstance(value, dict):
        return {key: _canonical(child) for key, child in value.items() if key not in VOLATILE}
    if isinstance(value, (list, tuple)):
        return list(map(_canonical, value))
    return round(value, 3) if isinstance(value, float) else value


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def state_sig(page: str, *parts) -> str:
    # 与已有会话的轻量状态键保持一致，仅用于对比连续两拍。
    payload = _dump([page, *_canonical(parts)]).encode("utf-8")
    return hashlib.md5(payload, usedforsecurity=False).hexdigest()[:12]


def action_key(action) -> str:
    if action is None:
        return "-"
    body = action.to_dict() if hasattr(action, "to_dict") else action
    if isinstance(body, dict):
        body = {key: value for key, value in body.items() if key != "version"}
    return _dump(body)


def _thumb(img):
    import cv2

    scaled = cv2.resize(img, (90, 160), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY).astype("float32")


class Guard:
    """每局独立计数。画面闪动和检测框抖动都不能清除同一动作的连续次数。"""

    def __init__(self, clock=None):
        self.clock = clock or active_clock
        self.progress_t = self.clock()
        self._observed = None
        self.events = []
        self.reset_streak()

    def reset_streak(self) -> None:
        self.streak = 0
        self.last = None

    def attempt(self, scope: str, sig, action: str) -> int:
        identity = (scope, sig, action)
        if identity != self.last:
            self.last = identity
            self.streak = 0
        self.streak += 1
        if self.streak == REPEAT_MAX:
            self.events.append(dict(kind="repeat_no_effect", scope=scope, action=action, t=self.clock()))
        return self.streak

    def seen(self, page: str, sig: str) -> None:
        if self.last and self.last[0].partition(":")[0] != page:
            self.reset_streak()
        if self._observed != (page, sig):
            self.progress_t = self.clock()
            self._observed = (page, sig)

    def touch(self) -> None:
        """会话外的租借等步骤报告进展。画面取样和超时始终归 Runtime._watch_progress。"""
        self.progress_t = self.clock()
