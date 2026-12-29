"""One sequential stream of independent simulations, owned by a single evaluation."""

import json
import time
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from .adapter import AdapterError

# Old runners wait for EOF before parsing. Never send them an open-ended stream.
_ROUND_REVISIONS = {
    "8318479742420d91097124e629d4e07a7695439b",
    "8827b07f5aefa0b67c873723551ddf0e6b245873",
}


def supports_round(command, revision):
    if revision not in _ROUND_REVISIONS or len(command) != 2:
        return False
    node, runner = map(Path, command)
    if node.name != "node.exe" or runner != node.with_name("runner.mjs"):
        return False
    try:
        return b'const ROUND_MODE = "--arena-round";' in runner.read_bytes()
    except OSError:
        return False


class SimulatorTimeout(AdapterError):
    """The pipe exceeded its deadline, including process launch and writes."""


class OpponentSimulator:
    """A single pipe exchange at a time. No requests survive cancellation."""

    def __init__(self, command):
        self.command = (*command, "--arena-round")
        self.process = None
        self._closed = False
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arena-simulator-pipe")

    def __enter__(self):
        return self

    def _stop(self):
        self._closed = True
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()

    def __exit__(self, *exc):
        try:
            self._stop()
        finally:
            self._io.shutdown(wait=True)
            if self.process is not None:
                self.process.stdin.close()
                self.process.stdout.close()

    def _transfer(self, payload):
        self.process.stdin.write(payload)
        self.process.stdin.flush()
        return self.process.stdout.readline()

    def exchange(self, request, timeout, check):
        if self._closed:
            raise AdapterError("opponent simulator is closed")
        deadline = time.monotonic() + timeout
        try:
            check()
            if self.process is None:
                self.process = subprocess.Popen(
                    self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            # Both writing a large score cache and reading the response can
            # block. Keep the caller available to enforce the original budget.
            payload = json.dumps(request, ensure_ascii=False).encode("utf8") + b"\n"
            future = self._io.submit(self._transfer, payload)
            while True:
                check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SimulatorTimeout(f"adapter timed out after {timeout:g}s")
                try:
                    line = future.result(timeout=min(.1, remaining))
                except TimeoutError:
                    continue
                check()
                if not line.endswith(b"\n"):
                    raise AdapterError("incomplete response from opponent simulator")
                reply = json.loads(line)
                if isinstance(reply, dict) and "error" in reply:
                    raise AdapterError(f"opponent simulator failed: {str(reply['error'])[-1000:]}")
                if self.process.poll() is not None:
                    raise AdapterError("opponent simulator exited unexpectedly")
                return reply
        except (OSError, ValueError) as error:
            self._stop()
            raise AdapterError(f"opponent simulator exchange failed: {error}") from error
        except BaseException:
            self._stop()
            raise
