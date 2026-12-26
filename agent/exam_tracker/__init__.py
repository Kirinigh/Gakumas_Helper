"""Optional receipt-only observer for the shared Maa examination loop."""

import os
import logging
from contextlib import contextmanager


@contextmanager
def observe_exam(bridge, label, session):
    """Never choose, dispatch, replace the controller or wait for a replay."""
    if os.environ.get("GKH_EXAM_TRACKER") != "shadow":
        yield
        return
    try:
        native = getattr(bridge.host, "native_session", None)
        profile = getattr(native, "exam", {}).get("produce")
        if profile not in ("tower", "produce-007", "produce-008") or native.exam.get("lesson"):
            tracker = None
        else:
            from .shadow import Observer

            tracker = Observer(bridge.host, native, label, session, resumed=bridge.resumed_panel is not None)
    except Exception as error:
        logging.getLogger(__name__).debug("Exam observer unavailable (%s)", type(error).__name__)
        tracker = None
    if tracker is None:
        yield
        return

    original = bridge.legal

    def legal(request):
        # Take the actual host-filtered set, even if a policy never calls
        # choose() (single legal move, Hiro forced skip).
        actions = original(request)
        tracker.notice("visible", request, actions)
        return actions

    bridge.legal = legal
    native.tracker = bridge.tracker = tracker
    try:
        yield
    finally:
        bridge.legal = original
        native.tracker = bridge.tracker = None
        tracker.notice("finish", bridge.settlement)
