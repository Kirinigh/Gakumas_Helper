"""One low-priority replay at a time, plus the latest self-contained prefix."""

from __future__ import annotations

import json
import atexit
import threading
import subprocess
from time import monotonic
from pathlib import Path
from datetime import datetime
from dataclasses import field, dataclass

from .evidence import Exam, Replay, ScheduleMismatch, track
from .progress import Progress


@dataclass(frozen=True)
class Prefix:
    exam: Exam
    replay: Replay | None
    opening: dict
    measured: tuple
    frames: tuple
    actions: tuple
    selections: dict
    score: int | None
    error: str | None
    expired: threading.Event = field(default_factory=threading.Event)
    progress: Progress | None = None

    def request(self, loadout, pool):
        request = self.replay.request(measured=self.measured, ordered_loadout=loadout, pool=pool)
        if self.exam.profile == "hif":
            proof = {
                key: self.opening[key]
                for key in (
                    "order_source",
                    "order_verified",
                    "resources_verified",
                    "placed",
                    "instances",
                )
                if self.opening.get(key) is not None
            }
            # This describes the captured prefix, not the game at the time
            # the asynchronous verification returns. No result controls Maa.
            proof.update(rules=77, settled=self.score is None, frames=list(self.frames), actions=list(self.actions))
            request["binding"]["handoff"] = proof
        return request


def _assets(profile):
    from agent.utils.runtime_paths import resolve_packaged_runtime_path

    def asset(name):
        return resolve_packaged_runtime_path(Path(".local/exam-tracker") / name, Path("data/exam_tracker") / name)

    if profile == "tower":
        master = resolve_packaged_runtime_path(Path(".local/idol-road/bin/tower-master.gkmp"), Path("data/idol_road/tower-master.gkmp"))
    else:
        master = asset("hif.gkmp")
    return asset(f"tracker-{profile}.exe"), master


def _open(prefix, *, runner=None):
    """No game reads. Resolve the captured stage and its quotas exactly once per attempt."""
    if prefix.opening.get("order_verified") is not True:
        return None, None
    if prefix.exam.profile == "tower":
        if not prefix.opening.get("document"):
            return None, None
        from .tower import prepare_isolated

        return prepare_isolated(prefix.opening["document"], runner=runner), None
    loadout = prefix.opening.get("loadout")
    if loadout is None:
        return None, None
    try:
        from agent.live_decision.high_score.chinai77_handoff import hif_pool

        pool = hif_pool(loadout)
        return loadout, {"counts": pool["counts"], "order": pool["order"]}
    except (ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError):
        # With no verified quota, Replay can only use a completely observed
        # schedule. A partially filled schedule stays public.
        return loadout, None


def _compare(request, result, selections):
    try:
        from agent.live_decision.high_score.chinai77_handoff import assess_handoff

        return assess_handoff(request, result, selections=selections)
    except Exception as error:
        return dict(eligible=False, reason=type(error).__name__)


def _write(row):
    """Local diagnostics only. No private candidate, raw bank, loadout or trace."""
    from agent.utils.local_data import DEFAULT_RUNTIME_ROOT

    folder = DEFAULT_RUNTIME_ROOT / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    with (folder / f"exam-tracker-{now:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(dict(row, at=now.isoformat(timespec="seconds")), ensure_ascii=False) + "\n")


class _ReplayProcess:
    """Own only this prefix's one-shot children, never the game or its controller."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.lock = threading.Lock()
        self.cancelled = False
        self.child = None

    def cancel(self):
        with self.lock:
            if self.cancelled:
                return
            self.cancelled = True
            child = self.child
        if child is not None:
            try:
                child.kill()
            except OSError:
                # It may have completed while its stdout was being drained.
                pass

    def __call__(self, args, *, input, check, **kwargs):
        # Spawn, communicate and reap only on the replay thread. Cancellation
        # also covers the interval between process creation and registration.
        if self.cancelled:
            raise InterruptedError
        with subprocess.Popen(args, stdin=subprocess.PIPE, **kwargs) as child:
            with self.lock:
                self.child = child
                cancelled = self.cancelled
            try:
                if cancelled:
                    raise InterruptedError
                stdout, stderr = child.communicate(input)
                if self.cancelled:
                    raise InterruptedError
                result = subprocess.CompletedProcess(args, child.returncode, stdout, stderr)
                if check:
                    result.check_returncode()
                return result
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
            finally:
                with self.lock:
                    self.child = None


class Worker:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = None
        self.terminal = None
        self.thread = None
        self.exam = None
        self.opening = None
        self.active = None
        self.closed = False

    def release(self, exam):
        """End the live prefix only. A captured settlement can finish offline."""
        with self.lock:
            if self.pending is not None and self.pending.exam == exam:
                self.pending.expired.set()
                self.pending = None
            active = self.active
            if active is not None and active.prefix.exam == exam and active.prefix.score is None:
                active.prefix.expired.set()
                active.cancel()
            if self.exam == exam and not (self.terminal is not None and self.terminal.exam == exam):
                self.exam = self.opening = None

    def close(self):
        """Discard queued diagnostics and reap the only possible child at exit."""
        with self.lock:
            self.closed = True
            self.pending = self.terminal = self.exam = self.opening = None
            if self.active is not None:
                self.active.prefix.expired.set()
                self.active.cancel()
            thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def submit(self, prefix):
        with self.lock:
            if self.closed:
                return
            if self.active is not None and self.active.prefix.exam != prefix.exam:
                self.active.prefix.expired.set()
                self.active.cancel()
            if self.terminal is not None and self.terminal.exam != prefix.exam:
                self.terminal.expired.set()
            if self.exam != prefix.exam:
                self.exam = self.opening = None
            # Don't let the next attempt's first frame overwrite a result.
            # Keep at most one final and one newest live prefix, never a
            # backlog proportional to the number of screen reads.
            if prefix.score is not None:
                self.terminal = prefix
                self.pending = None
            else:
                self.pending = prefix
            if self.thread is None:
                thread = threading.Thread(target=self._run, name="exam-tracker", daemon=True)
                thread.start()
                self.thread = thread

    def _run(self):
        while True:
            with self.lock:
                if self.terminal is not None:
                    prefix, self.terminal = self.terminal, None
                elif self.pending is not None:
                    prefix, self.pending = self.pending, None
                else:
                    self.thread = None
                    return
                self.active = _ReplayProcess(prefix)
            start = monotonic()
            info = dict(
                profile=prefix.exam.profile,
                stage=prefix.exam.stage,
                attempt=prefix.exam.attempt,
                steps=len(prefix.actions),
                source=prefix.opening.get("order_source"),
                order_verified=prefix.opening.get("order_verified", False),
                resources_verified=prefix.opening.get("resources_verified", False),
                missing=prefix.opening.get("missing", ()),
                observed_score=prefix.score,
            )
            try:
                if prefix.score is not None and prefix.expired.is_set():
                    # Keep the actual result, but don't launch a stale tool
                    # after the host has switched attempts.
                    info.update(status="superseded")
                else:
                    info.update(self.evaluate(prefix))
            except Exception as error:
                info.update(status="unavailable", reason=type(error).__name__)
            if "eligible" in info:
                info["eligible_at_capture"] = info.pop("eligible")
            if prefix.expired.is_set():
                info.update(superseded=True)
            try:
                _write(dict(info, elapsed_ms=round((monotonic() - start) * 1000)))
            except Exception:
                pass
            if prefix.progress is not None and not prefix.expired.is_set():
                try:
                    prefix.progress.update(info)
                except Exception:
                    # The task logger may have shut down before the last replay.
                    pass
            with self.lock:
                if (self.active.cancelled or prefix.score is not None) and not (
                    self.terminal is not None and self.terminal.exam == prefix.exam
                ):
                    self.exam = self.opening = None
                self.active = None

    def evaluate(self, prefix):
        if prefix.error or prefix.replay is None:
            return dict(status="unavailable", reason=prefix.error or "no_opening")
        binary, master = _assets(prefix.exam.profile)
        if not binary.is_file() or not master.is_file():
            return dict(status="unavailable", reason="missing_binary" if not binary.is_file() else "missing_master")
        with self.lock:
            active = self.active
            if self.closed or active is not None and (active.cancelled or active.prefix is not prefix):
                raise InterruptedError
            opening = self.opening if self.exam == prefix.exam else None
        options = {"runner": active} if active is not None else {}
        if opening is None:
            opening = _open(prefix, **options)
            with self.lock:
                if self.closed or active is not None and active.cancelled:
                    raise InterruptedError
                self.opening, self.exam = opening, prefix.exam
        try:
            request = prefix.request(*opening)
            issue = None
            if prefix.exam.profile == "tower" and prefix.opening.get("order_verified") and opening[0] is None:
                issue = "tower_setup_unavailable"
        except ScheduleMismatch:
            # A measured timeline contradicting the quota invalidates the
            # proposed opening, not the observed moves or the game score.
            request = prefix.request(None, None)
            issue = "schedule_mismatch"
        result = track(binary, master, request, worker=True, **options)
        latest = (result.get("trace") or [{}])[-1]
        info = {
            k: result[k]
            for k in ("status", "scan_ms", "verified_before_result", "observed_minus_model", "public_gauge_repaired", "receipt_issue")
            if k in result
        }
        info.update(mode=request["mode"], candidates=latest.get("candidates") if request["mode"] == "verify" else None)
        if issue is not None:
            info["verification_issue"] = issue
        if result.get("reason"):
            info["reason"] = result["reason"]
        if prefix.exam.profile == "hif" and prefix.score is None:
            comparison = _compare(request, result, prefix.selections)
            info.update(
                eligible=comparison["eligible"],
                chinai=comparison["reason"],
                compared=comparison.get("compared", False),
                missing_77=comparison.get("missing", ()),
            )
        return info


_worker = Worker()
submit = _worker.submit
release = _worker.release
atexit.register(_worker.close)
