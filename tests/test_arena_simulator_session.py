"""Isolated process lifetime and compatibility checks for progressive arena selection."""

import sys
import time
from unittest.mock import Mock

import pytest

from agent.arena_winrate.adapter import AdapterError, SubprocessArenaAdapter
from agent.arena_winrate.cancellation import ArenaTaskCancelled

PIN = "8318479742420d91097124e629d4e07a7695439b"


def _script(tmp_path, code):
    runner = tmp_path / "runner.mjs"
    runner.write_text('import json,sys,time,os\n' + code, encoding="utf8")
    # Invoke Python directly. The Windows virtualenv launcher otherwise
    # makes the test process a grandchild, unlike the real node.exe.
    return [getattr(sys, "_base_executable", sys.executable), "-X", "utf8", str(runner)]


def test_one_exchange_at_a_time_followed_by_fresh_process(tmp_path):
    from agent.arena_winrate._opponent_simulator import OpponentSimulator

    cmd = _script(tmp_path, """for i,line in enumerate(sys.stdin):
    value=json.loads(line)
    print(json.dumps([os.getpid(),i,value['request_id'],len(value['body'])]),flush=True)
""")
    first = OpponentSimulator(cmd)
    second = OpponentSimulator(cmd)
    with first, second:
        for i in range(3):
            reply = first.exchange({"request_id": str(i), "body": "試" * 160000}, 5, lambda: None)
            assert reply == [first.process.pid, i, str(i), 160000]
        pid, index, key, n = second.exchange({"request_id":"other", "body":"試"}, 5, lambda: None)
        assert (index, key, n) == (0, "other", 1) and pid != first.process.pid
        processes = first.process, second.process
    assert all(p.poll() is not None and p.stdin.closed and p.stdout.closed for p in processes)


@pytest.mark.parametrize("reason", ["timeout", "cancel", "crash", "invalid", "partial"])
def test_stop_during_write_or_read_joins_and_never_submits_another_batch(tmp_path, reason):
    from agent.arena_winrate._opponent_simulator import OpponentSimulator

    busy = "time.sleep(15)"
    code = {"timeout":busy, "cancel":"sys.stdin.readline()\n"+busy, "crash":"sys.exit(9)",
            "invalid":"sys.stdin.readline()\nprint('broken',flush=True)\n"+busy,
            "partial":"sys.stdin.readline()\nsys.stdout.write('{}')" }[reason]
    session = OpponentSimulator(_script(tmp_path, code))
    calls = []

    def check():
        calls.append(None)
        if reason == "cancel" and len(calls) >= 3:
            raise ArenaTaskCancelled("interrupted")

    started = time.monotonic()
    with pytest.raises(ArenaTaskCancelled if reason == "cancel" else AdapterError):
        with session:
            session.exchange({"payload": "a" * 1000000}, .25 if reason == "timeout" else 5, check)
    assert time.monotonic() - started < 4
    assert session.process is not None and session.process.poll() is not None
    assert session.process.stdin.closed and session.process.stdout.closed


def test_cancel_before_spawn(tmp_path):
    from agent.arena_winrate._opponent_simulator import OpponentSimulator

    with OpponentSimulator(_script(tmp_path, "sys.exit(1)")) as session:
        with pytest.raises(ArenaTaskCancelled):
            session.exchange({}, 1, Mock(side_effect=ArenaTaskCancelled()))
        assert session.process is None


def test_failed_exchange_cannot_be_replayed(tmp_path):
    from agent.arena_winrate._opponent_simulator import OpponentSimulator

    with OpponentSimulator(_script(tmp_path, "print('bad',flush=True)")) as session:
        with pytest.raises(AdapterError):
            session.exchange({}, 3, lambda: None)
        child = session.process
        with pytest.raises(AdapterError):
            session.exchange({}, 3, lambda: None)
        assert child.poll() is not None and session.process is child


@pytest.mark.parametrize("name,pin,source,enabled", [
    ("runner.mjs", PIN, 'const ROUND_MODE = "--arena-round";', True),
    ("runner.mjs", PIN, "older source", False),
    ("runner.mjs", "0" * 40, 'const ROUND_MODE = "--arena-round";', False),
    ("other.mjs", PIN, 'const ROUND_MODE = "--arena-round";', False),
])
def test_legacy_unknown_and_other_commands_stay_one_shot(tmp_path, name, pin, source, enabled):
    path = tmp_path / name
    path.write_text(source, encoding="utf8")
    node = tmp_path / "node.exe"
    node.touch()
    adapter = SubprocessArenaAdapter([node, path], expected_upstream_commit=pin, timeout_seconds=1)
    with adapter.progressive_session() as session:
        assert (session is not None) == enabled
        if enabled:
            assert session.process is None
