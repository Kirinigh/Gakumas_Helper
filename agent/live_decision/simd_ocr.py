"""Shared SimdPaddleOCR worker for live pixel-only recognition."""

import os
import re
import sys
import json
import atexit
import base64
import shutil
import logging
import subprocess
from time import monotonic
from queue import Empty, Queue
from types import SimpleNamespace
from pathlib import Path
from functools import cache, partial
from importlib import import_module
from threading import Lock, Timer, Thread
from contextlib import contextmanager
from contextvars import ContextVar
from concurrent.futures import Future

import cv2
import numpy as np

from agent.utils.runtime_paths import resolve_packaged_runtime_path as resolve_runtime_path

VULKAN_COLD_WAIT_SECONDS = 1.0
# Every gray BGR triplet is exactly one four-byte Base64 unit. OpenCV
# copies the raw bytes of each entry, so the native integer order cancels.
_GRAY_BGR_BASE64 = np.frombuffer(
    base64.b64encode(np.repeat(np.arange(256, dtype=np.uint8), 3)), dtype=np.int32,
)
_wait_for_vulkan_cold = ContextVar("wait_for_vulkan_cold", default=True)
_ocr_deadline = ContextVar("ocr_deadline", default=None)
_vulkan_sequence = ContextVar("vulkan_sequence", default=None)
_cpu_setup_lock = Lock()
_vulkan_setup_lock = Lock()
_configured_vulkan_worker = None


@contextmanager
def limit_ocr_deadline(deadline, *, clock=monotonic):
    """Limit OCR to the caller's absolute deadline, in the supplied clock's units."""
    if deadline is None:
        yield
        return
    if clock is not monotonic:
        deadline = monotonic() + max(0.0, deadline - clock())
    outer = _ocr_deadline.get()
    token = _ocr_deadline.set(min(outer, deadline) if outer is not None else deadline)
    try:
        yield
    finally:
        _ocr_deadline.reset(token)


def ocr_deadline_expired():
    deadline = _ocr_deadline.get()
    return deadline is not None and monotonic() >= deadline


@contextmanager
def without_vulkan_cold_wait():
    """Keep the first Vulkan exchange off a caller's observation deadline."""
    token = _wait_for_vulkan_cold.set(False)
    try:
        yield
    finally:
        _wait_for_vulkan_cold.reset(token)


class _CpuTransportError(RuntimeError):
    """The single-flight CPU worker could not complete this frame."""


class OcrWorker:
    _start_timeout = 10.0
    _reply_timeout = 3.0
    _cpu_retry_cooldown = 1.0

    def __init__(self, command):
        self.command = command
        self.process = None
        self._gray8 = False
        self._raw8 = False
        self.lock = Lock()
        self.available = True
        self._exchange_deadline = None
        self._cpu_dispatch_lock = Lock()
        self._cpu_pending = None
        self._cpu_retry_after = 0.0
        atexit.register(self.close)

    @staticmethod
    def _receive(stream, replies):
        try:
            for line in stream:
                replies.put(line)
        except (OSError, ValueError):
            # A timed-out subprocess may close the pipe while it is being read.
            pass
        finally:
            replies.put(None)

    def _read(self, timeout):
        if self._exchange_deadline is not None:
            timeout = min(timeout, max(0.0, self._exchange_deadline - monotonic()))
        try:
            reply = self.replies.get(timeout=timeout)
        except Empty as error:
            raise RuntimeError('OCR worker did not reply') from error
        if reply is None:
            raise RuntimeError('OCR worker exited')
        try:
            result = json.loads(reply)
        except ValueError as error:
            raise RuntimeError('OCR worker returned an invalid reply') from error
        if not isinstance(result, dict):
            raise RuntimeError('OCR worker returned an invalid reply')
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def _start(self):
        self.replies = Queue()
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        encoding='utf-8', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self._check_transport_live()
        Thread(target=self._receive, args=(self.process.stdout, self.replies), daemon=True).start()
        ready = self._read(self._start_timeout)
        if ready.get('ready') is not True:
            raise RuntimeError('OCR worker is not ready')
        self._gray8 = ready.get('gray8') is True
        self._raw8 = self._gray8 and ready.get('raw8') is True

    def _check_transport_live(self):
        if not self.available:
            raise RuntimeError('OCR worker is unavailable')
        # The caller can already have timed out and killed the pipe while
        # the exchange thread still sees time left on its own clock.
        pending = self._cpu_pending
        if pending is not None and pending.done():
            raise _CpuTransportError('CPU OCR exchange timed out')
        if self._exchange_deadline is not None and monotonic() >= self._exchange_deadline:
            raise RuntimeError('OCR exchange timed out')

    @staticmethod
    def _kill(process):
        if process is not None:
            try:
                if process.poll() is None:
                    process.kill()
            except OSError:
                pass

    def _close_process(self):
        process = self.process
        self._gray8 = False
        self._raw8 = False
        if process is None:
            return
        self.process = None
        try:
            if process.poll() is None:
                process.kill()
            process.wait()
        finally:
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except OSError:
                    pass

    def close(self):
        with self._cpu_dispatch_lock:
            self.available = False
            pending = self._cpu_pending
            if pending is not None and not pending.done():
                pending.set_exception(_CpuTransportError('CPU OCR worker is unavailable'))
            process = self.process
        if self.lock.acquire(blocking=False):
            try:
                self._close_process()
            finally:
                self.lock.release()
        elif process is not None:
            Thread(target=self._kill, args=(process,), daemon=True).start()

    def _request_pixels(self, pixels, **options):
        self._check_transport_live()
        height, width = pixels.shape[:2]
        if 'gray8' in options or 'raw8' in options:
            raise ValueError('gray8 and raw8 are negotiated by the OCR worker')
        metadata = dict(width=width, height=height, **options)
        raw = None
        if pixels.ndim == 3 and pixels.shape[2] == 3 and pixels.dtype == np.uint8 and pixels.strides[2] == 0:
            # Only broadcast channels alias one byte. Keep the first request
            # in BGR so an expired encode cannot start or restart a worker.
            if self.process is not None and self._gray8:
                metadata['gray8'] = True
                plane = np.ascontiguousarray(pixels[:, :, 0])
                if self._raw8:
                    metadata['raw8'] = True
                    raw = memoryview(plane).cast('B')
                else:
                    encoded = base64.b64encode(plane).decode('ascii')
            else:
                encoded = str(memoryview(cv2.LUT(pixels[:, :, 0], _GRAY_BGR_BASE64)), 'ascii')
        else:
            encoded = base64.b64encode(np.ascontiguousarray(pixels)).decode('ascii')
        try:
            if self.process is None:
                self._check_transport_live()
                self._start()
            header = json.dumps(metadata)
            if raw is None:
                # Standard Base64 has no JSON escapes or line breaks.
                payload = ''.join((header[:-1], ', "pixels": "', encoded, '"}\n'))
                self._check_transport_live()
                self.process.stdin.write(payload)
                self.process.stdin.flush()
            else:
                # The previous text request is flushed before waiting for a
                # reply. Write the complete next message on the binary stream.
                prefix = header.encode('ascii') + b'\n'
                stream = self.process.stdin.buffer
                for chunk in (prefix, raw):
                    self._check_transport_live()
                    if stream.write(chunk) != len(chunk):
                        raise RuntimeError('incomplete raw8 request')
                self._check_transport_live()
                stream.flush()
                self._check_transport_live()
            reply = self._read(self._reply_timeout)
            self._check_transport_live()
            return reply
        except (OSError, RuntimeError, KeyError):
            self._close_process()
            raise

    def _run_cpu_exchange(self, pending, deadline, pixels, options):
        reply = error = None
        with self.lock:
            self._exchange_deadline = deadline
            try:
                try:
                    reply = self._request_pixels(pixels, **options)
                except (OSError, RuntimeError):
                    self._check_transport_live()
                    reply = self._request_pixels(pixels, **options)
            except Exception as caught:
                error = caught
            finally:
                self._exchange_deadline = None
        with self._cpu_dispatch_lock:
            if isinstance(error, (OSError, RuntimeError, KeyError)) or pending.done():
                self._cpu_retry_after = monotonic() + self._cpu_retry_cooldown
            if not pending.done():
                if isinstance(error, (OSError, RuntimeError, KeyError)):
                    pending.set_exception(_CpuTransportError(str(error)))
                elif error is not None:
                    pending.set_exception(error)
                else:
                    pending.set_result(reply)
            self._cpu_pending = None

    def request_pixels(self, pixels, **options):
        """Wait for one CPU exchange, leaving any slow subprocess cleanup off this caller."""
        with self._cpu_dispatch_lock:
            now = monotonic()
            bound = _ocr_deadline.get()
            if bound is not None and now >= bound:
                raise _CpuTransportError('CPU OCR exchange timed out')
            if not self.available or now < self._cpu_retry_after:
                raise _CpuTransportError('CPU OCR worker is unavailable')
            if self._cpu_pending is not None:
                raise _CpuTransportError('CPU OCR worker is busy')
            timeout = self._reply_timeout if self.process is not None else self._start_timeout + self._reply_timeout
            deadline = min(now + timeout, bound) if bound is not None else now + timeout
            pending = self._cpu_pending = Future()
            Thread(target=self._run_cpu_exchange, args=(pending, deadline, pixels, options), daemon=True).start()
        try:
            return pending.result(timeout=max(0.0, deadline - monotonic()))
        except TimeoutError:
            with self._cpu_dispatch_lock:
                if not pending.done():
                    pending.set_exception(_CpuTransportError('CPU OCR exchange timed out'))
                    if self.process is not None:
                        Thread(target=self._kill, args=(self.process,), daemon=True).start()
            return pending.result()


class SimdOcr(OcrWorker):
    def recognize(self, pixels, *, only_rec):
        return self.request_pixels(pixels, only_rec=only_rec)['lines']

    def read(self, image, *, roi=None, expected='.+', only_rec=False, threshold=0.3,
             replace=(), order_by='Vertical'):
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
                or image.dtype != np.uint8):
            raise ValueError('expected a BGR image')
        x, y, width, height = roi or (0, 0, image.shape[1], image.shape[0])
        frame = image[y:y + height, x:x + width]
        if frame.shape[:2] != (height, width) or not frame.size:
            raise ValueError('invalid OCR crop')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if roi is not None and 2 * max(width, height) <= 2048:
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        # Keep the three-channel interface. Tiny crops are faster to expand.
        if gray.size < 512:
            pixels = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            pixels = np.broadcast_to(gray[:, :, None], (*gray.shape, 3))
        patterns = (expected,) if isinstance(expected, str) else expected
        rows = []
        for line in self.recognize(pixels, only_rec=only_rec):
            value = line['Text'].strip()
            score = float(line['Score'])
            for source, target in replace:
                value = re.sub(source, target, value)
            if not value or not threshold <= score <= 1 or (patterns and not any(
                    re.search(pattern, value) for pattern in patterns)):
                continue
            left, right = (min(width, max(0, round(line[key] * width / pixels.shape[1])))
                           for key in ('Left', 'Right'))
            top, bottom = (min(height, max(0, round(line[key] * height / pixels.shape[0])))
                           for key in ('Top', 'Bottom'))
            if right > left and bottom > top:
                rows.append(SimpleNamespace(text=value, score=score,
                                            box=(x + left, y + top, right - left, bottom - top)))
        axes = (0, 1) if order_by == 'Horizontal' else (1, 0)
        return tuple(sorted(rows, key=lambda row: (row.box[axes[0]], row.box[axes[1]])))


class VulkanOcr(SimdOcr):
    """Bound the whole GPU exchange, including OS calls and pipe writes."""

    _start_timeout = 45.0
    _reply_timeout = 15.0

    def __init__(self, command):
        super().__init__(command)
        self._dispatch_lock = Lock()
        self._pending = None
        self._warm = False

    def request_pixels(self, pixels, **options):
        with self.lock:
            return self._request_pixels(pixels, **options)

    def is_warm_and_idle(self):
        with self._dispatch_lock:
            return self.available and self._warm and self._pending is None

    def close(self):
        self.available = False
        self._kill(self.process)
        if self.lock.acquire(blocking=False):
            try:
                self._close_process()
            finally:
                self.lock.release()

    def _expire(self, pending):
        with self._dispatch_lock:
            if self._pending is not pending:
                return
            self.available = False
            self._pending = None
            pending.set_exception(RuntimeError('Vulkan OCR exchange timed out'))
        # Cleanup can itself wait on the OS. The CPU fallback must be free to run.
        Thread(target=self.close, daemon=True).start()

    def _exchange(self, pending, timer, deadline, operation):
        rows, error = (), None
        self._exchange_deadline = deadline
        try:
            rows = operation()
        except Exception as caught:
            error = caught
        finally:
            self._exchange_deadline = None
        timer.cancel()
        if monotonic() >= deadline:
            self._expire(pending)
            return

        fatal = isinstance(error, (OSError, RuntimeError, KeyError))
        with self._dispatch_lock:
            if self._pending is not pending:
                return
            self._pending = None
            if error is None:
                self._warm = True
                pending.set_result(rows)
            else:
                if fatal:
                    self.available = False
                pending.set_exception(error)
        if fatal:
            self.close()

    def _submit(self, timeout, operation):
        deadline = monotonic() + timeout
        pending = Future()
        self._pending = pending
        timer = Timer(timeout, self._expire, args=(pending,))
        timer.daemon = True
        timer.start()
        Thread(target=self._exchange, args=(pending, timer, deadline, operation), daemon=True).start()
        return pending, deadline

    def _read_cold(self, image, **params):
        try:
            return super().read(image, **params)
        except (OSError, RuntimeError):
            if not self.available or monotonic() >= self._exchange_deadline:
                raise
            # The failed transport has been closed. Retry the same frame within the original deadline.
            return super().read(image, **params)

    def read(self, image, **params):
        """Return None when this frame has no GPU reply, or the completed rows."""
        with self._dispatch_lock:
            if not self.available or self._pending is not None or ocr_deadline_expired():
                return None
            cold = not self._warm
            operation = self._read_cold if cold else super().read
            timeout = self._start_timeout + self._reply_timeout if cold else 3.0
            wait_until = monotonic() + VULKAN_COLD_WAIT_SECONDS if cold else None
            pending, deadline = self._submit(timeout, partial(operation, image, **params))
        if cold and not _wait_for_vulkan_cold.get():
            return None
        return self._wait_for_reply(pending, deadline, wait_until)

    def _submit_frozen(self, image, params):
        with self._dispatch_lock:
            if not self.available or not self._warm or self._pending is not None:
                return None
            try:
                return self._submit(3.0, partial(super().read, image, **params))
            except (OSError, RuntimeError):
                # No exchange was started. Do not let a timer for this failed
                # submission retire the worker during a subsequent read.
                self._pending = None
                raise

    def _wait_for_reply(self, pending, deadline, wait_until=None):
        wait_until = min(wait_until, deadline) if wait_until is not None else deadline
        bound = _ocr_deadline.get()
        if bound is not None:
            wait_until = min(wait_until, bound)
        try:
            rows = pending.result(timeout=max(0.0, wait_until - monotonic()))
            return None if ocr_deadline_expired() else rows
        except TimeoutError:
            if wait_until < deadline and monotonic() < deadline:
                return None
            self._expire(pending)
            return pending.result()


def configured_simd_ocr(backend='cpu'):
    global _configured_vulkan_worker
    # The cache alone permits duplicate first calls from different threads.
    lock = _vulkan_setup_lock if backend == 'vulkan' else _cpu_setup_lock
    with lock:
        worker = _configured_simd_ocr(backend)
        if backend == 'vulkan':
            _configured_vulkan_worker = worker
        return worker


def warm_vulkan_ocr():
    """Return the existing ready GPU worker without configuring or warming one."""
    if os.getenv('GKH_SIMD_OCR', 'auto') not in ('auto', 'vulkan') or ocr_deadline_expired():
        return None
    with _vulkan_setup_lock:
        worker = _configured_vulkan_worker
    return worker if worker is not None and worker.is_warm_and_idle() else None


@cache
def _configured_simd_ocr(backend):
    model = os.getenv('GKH_SIMD_OCR_MODEL', 'small')
    if model not in ('small', 'medium'):
        return None
    helper = resolve_runtime_path(Path(f'.local/task275-ocr/worker-{model}/GkhSimdOcr.dll'),
                                  Path('data/ocr/GkhSimdOcr.dll'))
    dotnet = shutil.which('dotnet')
    if helper.is_file() and dotnet:
        worker_type = VulkanOcr if backend == 'vulkan' else SimdOcr
        return worker_type((dotnet, str(helper.resolve()), backend, model))
    return None


class _VulkanSequence:
    """One unvalidated GPU reply, scoped to the next frozen crop of this read."""

    def __init__(self, worker, images):
        self.worker = worker
        self.images = iter(images)
        self.current = next(self.images)
        self.pending = None

    def read(self, worker, image, params):
        pending, self.pending = self.pending, None
        if self.current is not image or worker is not self.worker or _ocr_deadline.get() is not None:
            self.current = None
        else:
            self.current = next(self.images, None)
            if pending is not None:
                expected, job = pending
                if params == expected:
                    return worker._wait_for_reply(*job)
                self.current = None
        return worker.read(image, **params)

    def start_next(self, params):
        if (self.current is None or _ocr_deadline.get() is not None or params.get('roi') is not None
                or params.get('expected') != [] or params.get('threshold') != 0
                or params.get('only_rec') or params.get('replace')):
            return
        # Only empty lists can be present. Keep the settings independent of
        # the node dictionary, which is queried anew on the next read.
        frozen = {key: value.copy() if isinstance(value, list) else value for key, value in params.items()}
        try:
            job = self.worker._submit_frozen(self.current, frozen)
        except (OSError, RuntimeError):
            self.current = None
            return
        if job is not None:
            self.pending = frozen, job


@contextmanager
def prefetch_vulkan_sequence(images):
    """Overlap GPU proposals with the caller's native fallback, never with a new capture."""
    sequence = None
    if (len(images) > 1 and _vulkan_sequence.get() is None and _ocr_deadline.get() is None
            and len({id(image) for image in images}) == len(images)
            and all(isinstance(image, np.ndarray) and image.flags.owndata and not image.flags.writeable
                    for image in images)):
        worker = warm_vulkan_ocr()
        if isinstance(worker, VulkanOcr):
            sequence = _VulkanSequence(worker, images)
    token = _vulkan_sequence.set(sequence)
    try:
        yield
    finally:
        _vulkan_sequence.reset(token)


def read_optional_simd_ocr(image, params, *, prefer_gpu=False, index=0, accept=bool):
    if (params.keys() - {'roi', 'expected', 'only_rec', 'threshold', 'replace', 'order_by'}
            or params.get('order_by', 'Vertical') not in ('Horizontal', 'Vertical')):
        return ()
    mode = os.getenv('GKH_SIMD_OCR', 'auto')
    if mode not in ('auto', 'cpu', 'vulkan'):
        return ()
    backends = ('vulkan', 'cpu') if mode == 'vulkan' or (mode == 'auto' and prefer_gpu) else ('cpu',)
    for backend in backends:
        if ocr_deadline_expired():
            break
        worker = configured_simd_ocr(backend)
        if worker is None or not worker.available:
            continue
        try:
            sequence = _vulkan_sequence.get() if backend == 'vulkan' and index == 0 and prefer_gpu else None
            rows = sequence.read(worker, image, params) if sequence else worker.read(image, **params)
        except (TypeError, ValueError, re.error):
            return ()
        except _CpuTransportError:
            continue
        except (OSError, RuntimeError, KeyError) as error:
            worker.available = False
            logging.getLogger(__name__).warning('SIMD OCR %s unavailable: %s', backend, error)
            continue
        if rows is None or ocr_deadline_expired():
            continue
        if -len(rows) <= index < len(rows) and accept(rows):
            # Validation can finish after the transport budget. These rows
            # already arrived on time and do not start another recognition.
            return rows
        if backend == 'vulkan':
            # The GPU completed this frame. Use the caller's native fallback
            # when its rows are empty or fail the caller's evidence checks.
            if sequence is not None:
                sequence.start_next(params)
            break
    return ()


# Maa's top-level inventory reader and its package-qualified OCR nodes use
# the same worker processes and per-call Vulkan cold-start preference.
if __name__ == 'live_decision.simd_ocr':
    sys.modules[__name__] = import_module('agent.live_decision.simd_ocr')
