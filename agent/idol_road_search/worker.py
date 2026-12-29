"""Local line protocol. A worker owns one search or one bounded replay batch."""

import json
import time
import queue
import threading
import subprocess
from pathlib import Path
from contextlib import contextmanager

from agent.utils.runtime_paths import resolve_packaged_runtime_path


def _asset(name: str) -> Path:
    source = Path(".local/idol-road/bin") / name
    installed = Path("data/idol_road") / name
    path = resolve_packaged_runtime_path(source, installed)
    if not path.is_file():
        raise ValueError(f"缺少偶像之路高分组件 {name}，请核对引擎与塔主表是否配套")
    return path


def _read_output(stream, output):
    try:
        for line in stream:
            output.put(line)
    finally:
        output.put(None)


def engine_paths():
    return str(_asset("idol-road-engine.exe")), str(_asset("tower-master.gkmp"))


def _spawn():
    args = engine_paths()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, creationflags=flags)


def _stop(child):
    if child.poll() is None:
        child.kill()
        child.wait()


class PublicPreload:
    """Single owner, one fresh worker per public decision. No state crosses searches."""

    def __init__(self):
        self._child = None
        self.check = None

    @property
    def started(self):
        return self._child is not None

    def start(self, check=None):
        # The worker opens the master, then blocks on stdin until the host
        # has validated a complete snapshot. Re-observation sends nothing.
        if check is not None:
            check()
        if self._child is None:
            self._child = _spawn()
            self.check = check

    def take(self):
        child, self._child = self._child, None
        self.check = None
        return child

    def close(self):
        child = self.take()
        if child is not None:
            with child:
                _stop(child)


@contextmanager
def _process(payload, preload=None):
    waiting = preload.take() if preload is not None else None
    with (waiting if waiting is not None else _spawn()) as child:
        if waiting is not None and child.poll() is not None:
            raise ValueError("gakumas-engine 在收到搜索请求前已退出")
        lines = queue.Queue()
        reader = threading.Thread(target=_read_output, args=(child.stdout, lines), daemon=True)
        try:
            reader.start()
            with child.stdin:
                child.stdin.write(payload)
            yield child, lines
        finally:
            _stop(child)
            if reader.ident is not None:
                reader.join(timeout=5)


def events(request, *, check=None, timeout=30, preload=None):
    if preload is not None and request.get("command") != "public":
        raise ValueError("预加载仅适用于普通塔公开局面")
    if preload is not None and check is None:
        check = preload.check
    payload = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    deadline = time.monotonic() + timeout
    if check:
        check()
    with _process(payload, preload) as (child, lines):
        while True:
            if check:
                check()
            if time.monotonic() >= deadline:
                raise ValueError("gakumas-engine 响应超时")
            try:
                line = lines.get(timeout=.15)
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError) as error:
                message = line.decode("utf-8", errors="replace").strip()
                raise ValueError(f"gakumas-engine 运行失败，{message[:320]}") from error
            if not isinstance(event, dict):
                raise ValueError("gakumas-engine 返回的记录不是对象")
            yield event
        try:
            status = child.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            raise ValueError("gakumas-engine 未在输出结束后退出") from error
        if status:
            raise ValueError(f"gakumas-engine 异常退出，代码 {child.returncode}")


def request(command, setup, seed, *, check=None, **data):
    replies = list(events(dict(command=command, setup=setup, seed=seed, **data), check=check))
    if len(replies) != 1:
        raise ValueError(f"gakumas-engine {command} 返回数量异常")
    return replies[0]
