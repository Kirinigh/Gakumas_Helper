"""Prepare whole-page title evidence while the reader checks duplicate markers.

No Maa context, controller or live capture is passed to a background thread.
The task owns only one transport. The member owns all three pending results.
"""

from __future__ import annotations

import os
import sys
import atexit
import ctypes
from typing import NamedTuple
from pathlib import Path
from threading import Lock, Event, Thread
from concurrent.futures import Future

import numpy as np

from agent.live_decision.simd_ocr import OcrWorker, warm_vulkan_ocr, ocr_deadline_expired

from ._reader_errors import ArenaSessionInvalid

_NODE = {"type": "OCR", "param": {
    "expected": [".+"], "order_by": "Vertical", "color_filter": "", "index": 0,
    "model": "", "only_rec": False, "replace": [], "roi": [0, 0, 0, 0],
    "roi_offset": [0, 0, 0, 0], "threshold": 0.3,
}}
_VERSION = "v5.13.0"


class _Row(NamedTuple):
    text: str
    box: tuple[int, int, int, int]
    score: float


class _Result(NamedTuple):
    hit: bool
    all_results: tuple[_Row, ...]
    filtered_results: tuple[_Row, ...]


def _decode(reply, key, shape):
    if (reply["key"] != key or any(type(n) is not int for n in reply["key"])
            or reply["succeeded"] is not True or reply["hit"] is not True):
        raise ValueError("unconfirmed source OCR response")
    rows = []
    for text, box, score in reply["raw"]:
        if (not isinstance(text, str) or not isinstance(box, list) or len(box) != 4
                or any(type(v) is not int for v in box)
                or not 0 <= box[0] < box[0] + box[2] <= shape[1]
                or not 0 <= box[1] < box[1] + box[3] <= shape[0]
                or type(score) not in (float, int) or not 0 <= score <= 1):
            raise ValueError("malformed source OCR row")
        rows.append(_Row(text, tuple(box), score))
    filtered = tuple(r for r in rows if r.text and r.score >= 0.3)
    if not filtered or [[r.text, list(r.box), r.score] for r in filtered] != reply["filtered"]:
        raise ValueError("unexpected source OCR filtering")
    return _Result(True, tuple(rows), filtered)


def _matches(actual, expected):
    def rows(items):
        return tuple(_Row(r.text, tuple(r.box), r.score) for r in items or ())

    return (actual and actual.hit and rows(actual.all_results) == expected.all_results
            and rows(actual.filtered_results) == expected.filtered_results)


def _binding(port, pool):
    if (not pool.active or port._reader_resources is not pool or ocr_deadline_expired()
            or type(job_id := port.context.get_task_job().job_id) is not int or job_id != pool.task_id
            or port.context.get_node_data("ArenaReaderOCR")["recognition"] != _NODE):
        return None
    resource = port.context.tasker.resource
    return resource.hash if resource.loaded is True else None


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
        ("total_physical", ctypes.c_uint64), ("available_physical", ctypes.c_uint64),
        ("total_commit", ctypes.c_uint64), ("available_commit", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64), ("available_virtual", ctypes.c_uint64),
        ("extended_virtual", ctypes.c_uint64),
    ]


def _worker_capacity():
    """Check this process's scheduling and memory limits, without changing them."""
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    kernel.GetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
    kernel.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(_MemoryStatus),)
    memory = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
    if (not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system))
            or not kernel.GlobalMemoryStatusEx(ctypes.byref(memory))):
        return None
    return mask.value.bit_count(), memory.available_physical, memory.available_commit


def _has_worker_capacity(*, resident=False):
    # The extra Maa resource peaked at ~485 MiB resident / 1.69 GiB committed.
    # Keep a reserve for the game and simulator after accounting for the
    # worker itself. Four logical processors sustained a full two-team overlap.
    try:
        capacity = _worker_capacity()
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False
    if capacity is None:
        return False
    processors, physical, commit = capacity
    reserve = (1 if resident else 2) * 1024**3
    return processors >= 4 and physical >= reserve and commit >= 2 * reserve


def _packaged_worker(revision):
    if os.name != "nt" or not _has_worker_capacity():
        return None
    from maa.library import Library

    python = Path(sys.executable).resolve()
    root = python.parents[1]
    server = root / "runtimes/win-x64/native/MaaAgentServer.dll"
    if (python != root / "python/python.exe" or not (root / "interface.json").is_file()
            or not Library.is_agent_server() or Library.agent_server_libpath.resolve() != server
            or Library.version() != _VERSION):
        return None
    return _Transport(revision, (sys.executable, "-B", "-u", str(Path(__file__).with_name("_source_ocr_worker.py"))))


class _Transport(OcrWorker):
    """One installed Maa resource with the host's own resource revision."""

    def __init__(self, revision, command):
        super().__init__(command)
        self.revision = revision
        self.started = False
        self.ready = None

    def _start(self):
        if self.started:
            raise RuntimeError("source OCR stopped")
        self.started = True
        super()._start()

    def _read(self, timeout):
        message = super()._read(timeout)
        if self.ready is None:
            if (message.get("ready") is not True or message.get("pid") != self.process.pid
                    or message.get("gray8", False) is not False
                    or message.get("version") != _VERSION or message.get("controller") is not False
                    or message.get("revision") != self.revision or message.get("recognition") != _NODE):
                raise RuntimeError("incompatible source OCR worker")
            self.ready = message
        return message

    def close(self):
        atexit.unregister(self.close)
        super().close()


class SourceOcr:
    """Never enqueue a second generation, even during cancellation or recovery."""

    def __init__(self, worker):
        self.worker = worker
        self.generation = 0
        self.busy = Lock()

    def close(self):
        self.worker.close()

    def _retire(self):
        # A native process may take several capture intervals to exit. Stop
        # accepting work synchronously, then reap it off the reader thread.
        self.worker.available = False
        try:
            Thread(target=self.close, daemon=True).start()
        except (RuntimeError, OSError, MemoryError):
            self.close()

    def submit(self, pool, frames):
        if not self.busy.acquire(blocking=False):
            return None
        started = False
        try:
            if not self.worker.available:
                return None
            # The simulator can start between members. Retire the idle worker
            # before copying more frames. The pool keeps this closed session
            # until task end so a transient recovery cannot trigger a restart.
            if self.generation and not _has_worker_capacity(resident=True):
                self._retire()
                return None
            self.generation += 1
            copies = tuple(image.copy() for image in frames)
            for image in copies:
                image.setflags(write=False)
            results = tuple(Future() for _ in copies)
            batch = _Batch(pool, self, frames, copies, results)
            Thread(target=self._run, args=(self.generation, copies, results, batch.discard), daemon=True).start()
            started = True
            return batch
        finally:
            if not started:
                self.busy.release()

    def _run(self, generation, copies, results, discard):
        try:
            for index, pixels in enumerate(copies):
                if discard.is_set() or not self.worker.available:
                    return
                key = [generation, index]
                reply = self.worker.request_pixels(pixels, key=key)
                if not self.worker.available:
                    return
                results[index].set_result(_decode(reply, key, pixels.shape))
        except Exception:
            self.close()
        finally:
            for result in results:
                if not result.done():
                    result.cancel()
            self.busy.release()


class _Batch:
    def __init__(self, pool, session, frames, copies, results):
        self.pool, self.session = pool, session
        self.frames, self.copies, self.results = frames, copies, results
        self.position = 0
        self.discard = Event()

    def read(self, port, image, native):
        # Let an in-flight request finish, but don't send more once this
        # member can no longer use the batch. Never mask a native error.
        try:
            return self._read(port, image, native)
        except BaseException:
            self.discard.set()
            raise

    def _read(self, port, image, native):
        i = self.position
        self.position = 3
        if i >= 3 or self.frames[i] is not image:
            self.discard.set()
            return native()
        live = native() if i == 0 else None
        port._check_cancelled()
        result = None
        try:
            worker = self.session.worker
            if (worker.available and port._reader_resources is self.pool
                    and all(port._card_count_frames.get(k) is self.frames for k in (0, 1))
                    and _binding(port, self.pool) == worker.revision
                    and np.array_equal(image, self.copies[i])):
                if self.results[i].done() and not self.results[i].cancelled():
                    result = self.results[i].result()
                    if i == 0 and not _matches(live, result):
                        self.session.close()
                        result = None
                if i or result is not None:
                    self.position = i + 1
        except ArenaSessionInvalid:
            raise
        except Exception:
            result = None
            self.session.close()
        # Later proposals require a successful comparison on the first frame.
        if not i and result is None:
            self.discard.set()
        port._check_cancelled()
        if i == 0:
            return live
        if result is None:
            return native()
        port._increment("skill_card_source_prefetch_hits")
        return result


def prepare_source_ocr(port, frames):
    pool = getattr(port, "_reader_resources", None)
    if pool is None or pool.task_id is None or len(frames) != 3 or len(set(map(id, frames))) != 3:
        return None
    if not all(isinstance(im, np.ndarray) and im.dtype == np.uint8 and im.shape[1:] == (720, 3)
               and im.shape[0] in (1279, 1280, 1281) and im.shape == frames[0].shape for im in frames):
        return None
    if any(np.may_share_memory(frames[i], frames[j]) for i in range(3) for j in range(i)):
        return None
    try:
        if not all(port._card_count_frames.get(k) is frames for k in (0, 1)) or warm_vulkan_ocr() is None:
            return None
        revision = _binding(port, pool)
        if not revision:
            return None
        session = pool.source_ocr(revision)
        if session is not None:
            return session.submit(pool, frames)
    except ArenaSessionInvalid:
        raise
    except Exception:
        # No dependency on speculative work. The original three native calls
        # remain authoritative whenever the optimization cannot be set up.
        return None
    return None
