"""Exercise the shared SIMD CPU transport with bounded real worker pipes."""

import sys
from time import sleep, monotonic
from threading import Event
from unittest.mock import Mock
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import pytest

from agent.live_decision import simd_ocr

_READY = """print('{"ready": true}', flush=True)"""
_REPLY = """print('{"lines": [{"Text": "verified", "Score": 1, "Left": 1, "Top": 2, "Right": 12, "Bottom": 14}]}', flush=True)"""
_FAULTS = {
    "missing-ready": "time.sleep(8)",
    "blocked-write": f"{_READY}; time.sleep(8)",
    "missing-reply": f"{_READY}; sys.stdin.readline(); mark.write_text('request'); time.sleep(8)",
}


def _healthy_command():
    return f"{_READY}\nfor line in sys.stdin:\n {_REPLY}\n"


def _worker(script, *paths):
    return simd_ocr.SimdOcr((sys.executable, "-u", "-c", f"import sys,time; {script}", *map(str, paths)))


def _wait_for_worker(worker):
    deadline = monotonic() + 1.0
    while worker._cpu_pending is not None and monotonic() < deadline:
        sleep(0.005)
    assert worker._cpu_pending is None


@pytest.mark.parametrize("expiry", ["recognition", "validation"])
def test_only_rows_received_before_the_deadline_are_validated(monkeypatch, expiry):
    now = [0.0]
    clock = lambda: now[0]
    monkeypatch.setattr(simd_ocr, "monotonic", clock)
    monkeypatch.setenv("GKH_SIMD_OCR", "cpu")
    rows = (object(),)

    def read(*args, **kwargs):
        now[0] = 1.1 if expiry == "recognition" else 0.9
        return rows

    def accept_frame(_rows):
        now[0] = 1.1
        return True

    worker = Mock(available=True, read=Mock(side_effect=read))
    monkeypatch.setattr(simd_ocr, "configured_simd_ocr", lambda _: worker)
    accept = Mock(side_effect=accept_frame)
    with simd_ocr.limit_ocr_deadline(1.0, clock=clock):
        result = simd_ocr.read_optional_simd_ocr(object(), {}, accept=accept)

    if expiry == "recognition":
        assert result == ()
        accept.assert_not_called()
    else:
        assert result is rows
        accept.assert_called_once_with(rows)
    worker.read.assert_called_once()


@pytest.mark.parametrize("fault", _FAULTS)
def test_cpu_external_deadline_bounds_ready_write_and_reply(tmp_path, fault):
    marker = tmp_path / "child-reached"
    worker = _worker(f"from pathlib import Path\nmark = Path(sys.argv[1]); mark.write_text('spawn'); {_FAULTS[fault]}", marker)
    worker._start = Mock(wraps=worker._start)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    try:
        started = monotonic()
        with simd_ocr.limit_ocr_deadline(started + 0.6):
            with pytest.raises(RuntimeError, match="timed out|did not reply"):
                worker.read(image)
        assert monotonic() - started < 1.0
        assert marker.read_text() == ("request" if fault == "missing-reply" else "spawn")
        _wait_for_worker(worker)
        assert worker.process is None and worker.available
        worker._start.assert_called_once()
        with pytest.raises(RuntimeError, match="unavailable"):
            worker.read(image)
    finally:
        worker.close()


@pytest.mark.parametrize("phase", ["encoding", "startup", "serialization", "write", "reply"])
def test_cpu_never_starts_or_retries_a_request_after_caller_timeout(monkeypatch, phase):
    # Reproduce the dispatch race without relying on Windows timer granularity.
    # The caller has handed off the frame before the worker checks its clock.
    entered, release = Event(), Event()

    class ExpiringFuture(Future):
        def result(self, timeout=None):
            if timeout is not None:
                assert entered.wait(2)
                raise TimeoutError
            return super().result()

    def block():
        entered.set()
        assert release.wait(2)

    def encode(_pixels):
        if phase == "encoding":
            block()
        return b"AA=="

    def start():
        if phase == "startup":
            block()
        raise RuntimeError("worker exited")

    def read(_timeout):
        block()
        raise RuntimeError("worker exited")

    def serialize(_request):
        block()
        return "{}"

    def write(_payload):
        block()
        raise BrokenPipeError("worker exited")

    monkeypatch.setattr(simd_ocr, "Future", ExpiringFuture)
    monkeypatch.setattr(simd_ocr.base64, "b64encode", encode)
    worker = _worker(_healthy_command())
    worker._start = Mock(side_effect=start)
    if phase in ("serialization", "write", "reply"):
        worker.process = process = Mock()
        if phase == "serialization":
            monkeypatch.setattr(simd_ocr, "json", Mock(dumps=serialize))
        elif phase == "write":
            process.stdin.write.side_effect = write
        else:
            worker._read = read
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            worker.read(np.zeros((8, 8, 3), dtype=np.uint8))
        release.set()
        _wait_for_worker(worker)
        assert worker._start.call_count == (1 if phase == "startup" else 0)
        if phase == "serialization":
            process.stdin.write.assert_not_called()
        assert worker.process is None and worker.available
    finally:
        release.set()
        worker.close()


def test_cpu_late_spawn_has_no_parallel_request_and_discards_its_new_process(monkeypatch):
    worker = _worker(_healthy_command())
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    entered, release = Event(), Event()
    actual_spawn = simd_ocr.subprocess.Popen
    spawned = []

    def delayed_spawn(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        process = actual_spawn(*args, **kwargs)
        spawned.append(process)
        return process

    spawn = Mock(side_effect=delayed_spawn)
    monkeypatch.setattr(simd_ocr.subprocess, "Popen", spawn)

    def read():
        with simd_ocr.limit_ocr_deadline(monotonic() + 0.2):
            return worker.read(frame)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(read)
            assert entered.wait(1)
            with pytest.raises(RuntimeError, match="busy"):
                worker.read(frame)
            with pytest.raises(RuntimeError, match="timed out"):
                first.result(timeout=0.65)
            with pytest.raises(RuntimeError, match="busy"):
                worker.read(frame)
            spawn.assert_called_once()
            release.set()
        _wait_for_worker(worker)
        assert len(spawned) == 1 and spawned[0].poll() is not None
        assert worker.process is None
    finally:
        release.set()
        worker.close()


def test_warm_cpu_enforces_its_own_transport_deadline_for_unscoped_callers():
    command = f"""{_READY}
sys.stdin.readline()
{_REPLY}
sys.stdin.readline()
time.sleep(8)
"""
    worker = _worker(command)
    worker._reply_timeout = 0.25
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    try:
        assert [row.text for row in worker.read(image)] == ["verified"]
        started = monotonic()
        with pytest.raises(RuntimeError, match="timed out|did not reply"):
            worker.read(image)
        assert monotonic() - started < 0.75
        _wait_for_worker(worker)
        assert worker.process is None and worker.available
    finally:
        worker.close()


def test_cpu_retries_once_then_cools_down_and_can_serve_the_next_frame(tmp_path, monkeypatch):
    marker = tmp_path / "attempts"
    script = f"""from pathlib import Path
mark = Path(sys.argv[1])
attempt = int(mark.read_text()) + 1 if mark.exists() else 1
mark.write_text(str(attempt))
if attempt <= 2:
    sys.exit(1)
{_healthy_command()}"""
    worker = _worker(script, marker)
    worker._cpu_retry_cooldown = 0.2
    worker._start = Mock(wraps=worker._start)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    monkeypatch.setenv("GKH_SIMD_OCR", "cpu")
    monkeypatch.setattr(simd_ocr, "configured_simd_ocr", lambda _: worker)
    try:
        assert simd_ocr.read_optional_simd_ocr(frame, {}) == ()
        assert worker._start.call_count == 2 and worker.available
        assert simd_ocr.read_optional_simd_ocr(frame, {}) == ()
        assert worker._start.call_count == 2
        sleep(max(0, worker._cpu_retry_after - monotonic()) + 0.01)
        for _ in range(2):
            assert [row.text for row in simd_ocr.read_optional_simd_ocr(frame, {})] == ["verified"]
        assert worker._start.call_count == 3
    finally:
        worker.close()


def test_nested_deadlines_translate_injected_clock_and_do_not_extend_the_outer_budget(monkeypatch):
    configure = Mock()
    monkeypatch.setattr(simd_ocr, "configured_simd_ocr", configure)
    with simd_ocr.limit_ocr_deadline(50.0, clock=lambda: 75.0):
        with simd_ocr.limit_ocr_deadline(None):
            assert simd_ocr.ocr_deadline_expired()
        with simd_ocr.limit_ocr_deadline(monotonic() + 600):
            assert simd_ocr.ocr_deadline_expired()
            assert simd_ocr.read_optional_simd_ocr(None, {}) == ()
    assert not simd_ocr.ocr_deadline_expired()
    configure.assert_not_called()


def test_warm_vulkan_obeys_the_callers_shorter_wait_without_disabling_the_backend(monkeypatch):
    gpu = simd_ocr.VulkanOcr(())
    gpu._warm = True
    release = Event()
    rows = (object(),)

    def wait_for_rows(*_, **__):
        assert release.wait(2)
        return rows

    monkeypatch.setattr(simd_ocr.SimdOcr, "read", wait_for_rows)
    try:
        started = monotonic()
        with simd_ocr.limit_ocr_deadline(50.15, clock=lambda: 50.0):
            assert gpu.read(None) is None
        assert monotonic() - started < 0.5
        pending = gpu._pending
        assert pending is not None and gpu.available
        release.set()
        assert pending.result(timeout=0.5) == rows
        assert gpu.read(None) == rows
    finally:
        release.set()
        gpu.close()
