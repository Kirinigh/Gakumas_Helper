"""培育检查点的可用时间与暂停通知，依据 Hiro df0d2ae9 loop/pause_flag.py (AGPL-3.0-or-later)。"""

import os
import time
import logging
import threading
from pathlib import Path
from contextlib import contextmanager

logger = logging.getLogger(__name__)
_configured = os.environ.get("HIRO_PAUSE_FLAG")
FLAG = Path(_configured or "pause.flag")
ENABLED = bool(_configured)
POLL = 1.0

# 用户等待和旗标暂停可能互相嵌套。最后一项释放之前时钟都保持冻结。
_lock = threading.RLock()
_holds = set()
_since = None
_elapsed = 0.0


def _set_hold(key, enabled):
    global _since, _elapsed
    with _lock:
        if enabled:
            if not _holds:
                _since = time.monotonic()
            _holds.add(key)
        elif key in _holds:
            _holds.remove(key)
            if not _holds:
                _elapsed += time.monotonic() - _since
                _since = None


def paused() -> bool:
    with _lock:
        return bool(_holds)


def active_clock() -> float:
    with _lock:
        return (time.monotonic() if _since is None else _since) - _elapsed


@contextmanager
def hold():
    token = object()
    _set_hold(token, True)
    try:
        yield
    finally:
        _set_hold(token, False)


def reason(flag: Path | None = None) -> str | None:
    try:
        raw = (flag or FLAG).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as error:
        return f"（读不到：{error}）"
    fields = raw.split(maxsplit=1)
    if len(fields) == 2 and fields[0].replace(".", "").isdigit():
        return fields[1]
    return raw or "（没写原因）"


class Watcher:
    """每次检查点复核旗标；仅显式配置时，同时按既有间隔计入长操作中的暂停。"""

    def __init__(self, flow, *, session=None, flag=None, poll=POLL):
        self.flow = flow
        self.session = session
        self.flag = flag or FLAG
        self.poll = poll
        self.events = []
        self._started = None
        self._stop = threading.Event()
        self._thread = None
        self._mutex = threading.Lock()

    def _note(self, kind, message):
        self.events.append(dict(kind=kind, t=time.time(), why=message))
        logger.warning("%s %s", kind, message)
        if self.session is not None:
            try:
                self.session.note(f"{kind}: {time.strftime('%H:%M:%S')} {message}")
            except Exception:
                logger.warning("暂停记录写入失败", exc_info=True)

    def tick(self):
        with self._mutex:
            if self._stop.is_set():
                return
            why = reason(self.flag)
            if self._started is None and why is not None:
                self._started = time.monotonic()
                _set_hold(self, True)
                self.flow.request_pause()
                self._note("rec_pause", why)
            elif self._started is not None and why is None:
                duration = time.monotonic() - self._started
                self._resume()
                self._note("rec_resume", f"继续运行（暂停 {duration:.0f}s）")

    def _resume(self):
        self._started = None
        _set_hold(self, False)
        self.flow.request_resume()

    def _monitor(self):
        while not self._stop.is_set():
            self.tick()
            self._stop.wait(self.poll)

    def start(self):
        if ENABLED and self._thread is None:
            self._thread = threading.Thread(target=self._monitor, name="gkh-pause", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        with self._mutex:
            if self._started is not None:
                self._resume()
