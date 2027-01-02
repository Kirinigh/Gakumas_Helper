"""One-way exam events. Only the host can decide, dispatch or confirm effects."""

from __future__ import annotations

import re
from uuid import uuid4

_UNKNOWN = object()


def _key(value):
    """Local record identifiers only. Do not stringify screens, errors or requests."""
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,160}", value):
        return value
    return None


def job_id(job):
    from .receipts import checked_job

    try:
        return checked_job(job)
    except ValueError:
        return None


def emit(source, name, *args):
    """Accept both a Live Core bridge and a legacy host with just a tracker."""
    try:
        target = getattr(source, "exam_events", None) or getattr(source, "tracker", None)
        if target is not None:
            target.notice(name, *args)
    except Exception:
        # A diagnostic subscriber is never a reason to retry a host action.
        pass


class ExamEvents:
    """An attempt-local subscription and a compact index into existing host logs.

    No images or full observations are copied into the index. The sequence is
    local to this invocation, even when the host resumes an older run's job.
    """

    def __init__(self, bridge, label, session, observer=None):
        self.observer = observer
        self.host = bridge.host
        self.box = getattr(bridge, "box", None)
        self.sink = getattr(self.host, "log", None)
        trace = getattr(session, "trace", None)
        pending = getattr(bridge, "resumed_panel", None)
        previous = pending if isinstance(pending, dict) else {}
        if previous.get("taps"):
            previous = previous["taps"][-1]
        native = getattr(self.host, "native_session", None)
        self.attempt = observer.exam.attempt if observer is not None else uuid4().hex
        self.seq = 0
        self.closed = False
        self.before = None
        self.job = None
        self.target = None
        self.has_view = False
        self.accepted = False
        self.reason = None
        self.last_view = None
        self.repeated_views = 0
        self.notice(
            "start",
            dict(
                label=_key(label),
                stage=_key(observer.exam.stage if observer is not None else label),
                run=_key(getattr(self.host, "position_owner", None) or getattr(trace, "produce_run_id", None)),
                segment=_key(getattr(trace, "mode", None)),
                through_step=_key(getattr(trace, "seq", None)),
                retry=_key(getattr(trace, "exam_retries", {}).get(label)),
                resumed=pending is not None or bool(getattr(native, "from_checkpoint", False)),
                previous_run=_key(previous.get("run")),
                previous_job=job_id(previous["job"]) if "job" in previous else None,
                algorithm=_key(getattr(self.host, "algorithm", None)),
                tracking=observer is not None,
            ),
        )

    @property
    def exam(self):
        return self.observer.exam

    @property
    def failed(self):
        return self.observer.failed

    def notice(self, name, *args):
        if self.closed:
            return
        if name in ("visible", "reread"):
            try:
                pending = getattr(self.box, "pending_action", _UNKNOWN)
            except Exception:
                return
            # A legality check during a prompt isn't a settled observation.
            if name == "visible" and pending is not None and pending is not _UNKNOWN:
                return
            if name == "reread":
                args = (*args, pending is None)
        if name == "finish":
            self.closed = True
        if self.observer is not None and name not in ("start", "stop"):
            try:
                self.observer.notice(name, *args)
                if self.observer.failed == "scope_changed":
                    self.closed = True
                    name, args = "stop", ("scope_changed",)
            except Exception:
                # Even the observer's error path is outside the input contract.
                pass
        if callable(self.sink):
            try:
                fields = self._fields(name, *args)
                if name == "visible" and self.last_view is not None and fields == self.last_view:
                    self.repeated_views += 1
                    return
                self.last_view = fields if name == "visible" else None
                self.seq += 1
                self.sink(dict(event="live_exam", attempt=self.attempt, seq=self.seq, phase=name, **fields))
            except Exception:
                pass

    def _fields(self, name, *args):
        if name == "start":
            return args[0]
        if name == "stop":
            self.reason = _key(args[0])
            return dict(reason=self.reason)
        if name == "visible":
            request, legal = args
            hud = getattr(getattr(self.host, "live_screen", None), "observation", None)
            after = self.job if self.accepted else None
            reread = self.has_view and not self.accepted
            self.before = _key(getattr(hud, "frame_id", None))
            self.has_view, self.accepted, self.job = True, False, None
            self.target = None
            return dict(
                snapshot=_key(request.snapshot_id),
                frame=self.before,
                turns_remaining=_key(getattr(hud, "turns", None)),
                score=_key(getattr(hud, "score", None)) if getattr(hud, "rejected_score", None) is None else None,
                legal=len(legal) if isinstance(legal, (tuple, list)) else None,
                reread=reread,
                after_job=after,
            )
        if name == "finish":
            result = args[0]
            score = getattr(result, "score", None)
            if type(score) is not int or score < 0:
                score = None
            failed = getattr(result, "failed", False) is True
            outcome = "stopped" if result is None else "failed" if failed else "no_score" if score is None else "result"
            return dict(
                outcome=outcome,
                reason=self.reason,
                repeated_views=self.repeated_views,
                observer_error=self.failed if self.observer is not None else None,
                score=score,
                rank=_key(getattr(result, "rank", None)),
                after_job=self.job if self.accepted else None,
                pending_job=None if self.accepted else self.job,
            )
        if name == "target":
            action, slot, screen = args
            self.target = action, slot
            frame = _key(getattr(getattr(screen, "observation", None), "frame_id", None))
            return dict(before=self.before, frame=frame, dispatch_frame=_key(getattr(self.host, "frame_id", None)),
                        requested_slot=_key(action.source_slot), actual_slot=_key(slot))
        if name == "choice":
            _, receipt = args
            return dict(
                before=self.before, action_job=self.job, job=job_id(receipt.job_id),
                frame=_key(receipt.frame_id), effect=_key(receipt.effect),
                slots=[_key(slot) for slot, _ in receipt.slots],
            )
        if name == "reread":
            request, released = args
            previous = self.job
            if released and not self.accepted:
                self.job = None
                self.target = None
            return dict(before=self.before, snapshot=_key(request.snapshot_id), previous_job=previous, released=released)
        request, action = args[:2]
        if name == "decision":
            self.target = None
        elif name == "sent":
            self.job = job_id(args[2])
        elif name == "accepted":
            self.accepted = True
        slot = self.target[1] if self.target is not None and self.target[0] == action else getattr(action, "source_slot", None)
        details = {}
        if name == "decision":
            if (origin := _key(getattr(self.box, 'origin', None))) is not None:
                details['origin'] = origin
            estimate = getattr(getattr(self.box, 'pending_intent', None), 'estimated_score', None)
            if type(estimate) in (int, float):
                details['estimated_score'] = estimate
        return dict(
            **details, before=self.before, snapshot=_key(request.snapshot_id), job=self.job,
            kind=_key(getattr(getattr(action, "kind", None), "value", None)),
            slot=_key(slot), algorithm=_key(getattr(self.host, "algorithm", None)),
        )
