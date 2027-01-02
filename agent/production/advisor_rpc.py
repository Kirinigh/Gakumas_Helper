"""Explicit, local JSON-RPC advisor for an owner's trusted Python script.

The wire lifecycle and budgets follow Hiro df0d2ae9 plugins_external.py
(AGPL-3.0-or-later). No discovery, shell, task-supplied command or installation.
A subprocess is not a sandbox. Only the caller can select the program.
"""

from __future__ import annotations

import os
import sys
import json
import math
import queue
import threading
import subprocess
from pathlib import Path
from contextlib import suppress

from .contracts import VERSION


class AdvisorError(RuntimeError):
    """Transport failure. Do not forward a worker's message to application logs."""


_MAX_LINE = 8 * 1024 * 1024


def _fields(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError('duplicate advisor field')
    return data


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('non-finite advisor number')
    return number


def _env(python):
    # Do not pass the launcher's credentials, Python search path or application settings.
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA")
           if k in os.environ}
    paths = [python.parent]
    if os.name == "nt":
        paths.extend([python.parent / "Library/bin", Path(os.environ["SystemRoot"]) / "System32"])
    return dict(env, PATH=os.pathsep.join(map(str, paths)), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def _response(stream, request_id):
    while True:
        line = stream.readline(_MAX_LINE + 1)
        if not line.endswith(b'\n') or len(line) > _MAX_LINE:
            raise AdvisorError('advisor_reply_incomplete')
        if not line.lstrip().startswith(b'{'):
            continue  # Numbers and arrays printed by the plugin are not RPC envelopes.
        try:
            reply = json.loads(line.decode('utf-8'), object_pairs_hook=_fields, parse_float=_finite, parse_constant=_finite)
            if not isinstance(reply, dict):
                raise ValueError('invalid advisor response')
        except json.JSONDecodeError:
            continue  # The upstream client permits diagnostic lines on stdout.
        if type(reply.get('id')) is not int or reply['id'] != request_id:
            continue
        if reply.get('jsonrpc') != '2.0' or reply.get('error') is not None or 'result' not in reply:
            raise AdvisorError('advisor_reply_error')
        return reply['result']


def _pump(proc, jobs):
    # A single exchange owns both the write and read. Even a full stdin pipe
    # cannot keep the calling thread past the exchange timeout.
    with proc.stdin, proc.stdout:
        while (job := jobs.get()) is not None:
            request_id, line, out = job
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
                value = None if request_id is None else _response(proc.stdout, request_id)
            except AdvisorError as exc:
                out.put(exc)
            except (OSError, ValueError, RecursionError):
                out.put(AdvisorError('advisor_exchange_failed'))
            else:
                out.put(value)


class LocalAdvisorClient:
    """One serial request stream. The owner closes it when leaving the session."""

    def __init__(self, script: Path, *, python: Path | None = None):
        self._script = Path(script).resolve()
        self._python = Path(python or sys.executable).resolve()
        if self._script.suffix.lower() != '.py':
            raise ValueError('advisor_python_script_required')
        self._lock = threading.Lock()
        self._proc = None
        self._closed = False
        self._starts = self._serial = 0
        self._notifications = ()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def reset_budget(self):
        with self._lock:
            self._starts = 0

    def _start(self):
        if self._starts >= 2:
            raise AdvisorError('advisor_restart_limit')
        self._starts += 1
        try:
            self._proc = subprocess.Popen(
                [str(self._python), '-I', '-B', '-u', '-X', 'utf8', str(self._script)],
                cwd=self._script.parent, env=dict(_env(self._python), GKH_PLUGIN_ROLE='advisor'),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
        except OSError:
            raise AdvisorError('advisor_start_failed') from None
        self._jobs = queue.SimpleQueue()
        self._worker = threading.Thread(target=_pump, args=(self._proc, self._jobs), daemon=True)
        try:
            self._worker.start()
            result = self._exchange('initialize', dict(role='advisor', contracts=VERSION, host='GKH',
                                                       hiro_version=None), 10.)
            if not isinstance(result, dict) or result.get('ok') is not True:
                raise AdvisorError('advisor_not_ready')
            names = result.get('notify') or []
            if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
                raise AdvisorError('advisor_notifications_invalid')
            self._notifications = frozenset(names)
        except BaseException:
            self._stop()
            raise

    def _stop(self):
        proc, self._proc = self._proc, None
        self._notifications = ()
        if proc is None:
            return
        self._jobs.put(None)
        if proc.poll() is None:
            with suppress(OSError):
                proc.kill()
        with suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=2)
        if self._worker.ident is not None:
            self._worker.join(timeout=1)
        else:
            proc.stdin.close()
            proc.stdout.close()

    def _exchange(self, method, params, timeout_s, *, notify=False):
        frame = dict(jsonrpc='2.0', method=method, params=params)
        if not notify:
            self._serial += 1
            frame['id'] = self._serial
        try:
            line = (json.dumps(frame, ensure_ascii=False, allow_nan=False) + '\n').encode()
        except (ValueError, TypeError, RecursionError):
            raise AdvisorError('advisor_invalid_input') from None
        out = queue.SimpleQueue()
        self._jobs.put((frame.get('id'), line, out))
        try:
            value = out.get(timeout=timeout_s)
        except queue.Empty:
            self._stop()
            raise TimeoutError('advisor_timeout') from None
        if isinstance(value, AdvisorError):
            if str(value) != 'advisor_reply_error':
                self._stop()
            raise value
        return value

    def call(self, method: str, params: dict, timeout_s: float = 30.):
        if not math.isfinite(timeout_s) or not 0 < timeout_s <= threading.TIMEOUT_MAX:
            raise ValueError('invalid_advisor_timeout')
        with self._lock:
            if self._closed:
                raise AdvisorError('advisor_closed')
            if self._proc is None or self._proc.poll() is not None:
                self._stop()
                if method in ('exam.round_end', 'produce.end'):
                    return None  # A new process cannot own the previous process's result.
                self._start()
            return self._exchange(method, params, timeout_s)

    def notify(self, method: str, params: dict):
        # Never start a new process to deliver feedback for a previous one.
        with self._lock:
            if method in self._notifications and self._proc is not None and self._proc.poll() is None:
                self._exchange(method, params, 5., notify=True)

    def close(self):
        with self._lock:
            self._closed = True
            try:
                if self._proc is not None and self._proc.poll() is None:
                    with suppress(AdvisorError, TimeoutError, subprocess.TimeoutExpired):
                        self._exchange('shutdown', None, 2.)
                        self._proc.wait(timeout=2)
            finally:
                self._stop()
