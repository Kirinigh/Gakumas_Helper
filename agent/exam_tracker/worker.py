"""One low-priority replay at a time, plus the latest self-contained prefix."""

from __future__ import annotations

import json
import threading
from time import monotonic
from pathlib import Path
from datetime import datetime
from dataclasses import field, dataclass

from .evidence import Exam, Replay, ScheduleMismatch, track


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


def _open(prefix):
    """No game reads. Resolve the captured stage and its quotas exactly once per attempt."""
    if prefix.opening.get("order_verified") is not True:
        return None, None
    if prefix.exam.profile == "tower":
        if not prefix.opening.get("document"):
            return None, None
        from .tower import prepare

        return prepare(prefix.opening["document"]), None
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


class Worker:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = None
        self.terminal = None
        self.thread = None
        self.exam = None
        self.opening = None

    def submit(self, prefix):
        with self.lock:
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

    def evaluate(self, prefix):
        if prefix.error or prefix.replay is None:
            return dict(status="unavailable", reason=prefix.error or "no_opening")
        binary, master = _assets(prefix.exam.profile)
        if not binary.is_file() or not master.is_file():
            return dict(status="unavailable", reason="missing_binary" if not binary.is_file() else "missing_master")
        if self.exam != prefix.exam:
            self.opening = _open(prefix)
            self.exam = prefix.exam
        try:
            request = prefix.request(*self.opening)
            issue = None
        except ScheduleMismatch:
            # A measured timeline contradicting the quota invalidates the
            # proposed opening, not the observed moves or the game score.
            request = prefix.request(None, None)
            issue = "schedule_mismatch"
        result = track(binary, master, request, worker=True)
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


submit = Worker().submit
