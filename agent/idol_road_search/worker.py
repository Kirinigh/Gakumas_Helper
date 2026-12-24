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
        raise ValueError(f"缺少 gakumas-engine 组件 {name}，请安装完整开发包")
    return path


def _read_output(stream, output):
    try:
        for line in stream:
            output.put(line)
    finally:
        output.put(None)


@contextmanager
def _process(payload):
    args = [str(_asset("idol-road-engine.exe")), str(_asset("tower-master.gkmp"))]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, creationflags=flags) as child:
        lines = queue.Queue()
        reader = threading.Thread(target=_read_output, args=(child.stdout, lines), daemon=True)
        reader.start()
        try:
            with child.stdin:
                child.stdin.write(payload)
            yield child, lines
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            reader.join()


def events(request, *, check=None, timeout=30):
    payload = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    deadline = time.monotonic() + timeout
    if check:
        check()
    with _process(payload) as (child, lines):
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
        if child.wait(timeout=5):
            raise ValueError(f"gakumas-engine 异常退出，代码 {child.returncode}")


def request(command, setup, seed, *, check=None, **data):
    replies = list(events(dict(command=command, setup=setup, seed=seed, **data), check=check))
    if len(replies) != 1:
        raise ValueError(f"gakumas-engine {command} 返回数量异常")
    return replies[0]
