"""Optional receipt-only observer for the shared Maa examination loop."""

import os
import logging
from contextlib import ExitStack, contextmanager

from agent.live_decision.live_core.events import ExamEvents


def _task_setting(host, profile):
    """Only read the active Maa task. Do not change defaults for another task."""
    node = "IdolRoadTrackerSettings" if profile == "tower" else "ProduceHifTrackerSettings"
    try:
        setting = (host.context.get_node_data(node) or {}).get("attach") or {}
        value = setting.get("shadow")
        return value if type(value) is bool else None
    except Exception:
        # Older resources and offline callers need no settings node.
        return None


def untracked_exam(host, label):
    """A screen-only or legacy exam has no native receipt stream."""
    if label in ("tower-recommended", "tower-x"):
        profile = "tower"
    elif label in ("qualify-1", "qualify-2", "qualify-3", "r1", "r2"):
        profile = "hif"
    else:
        return
    if _task_setting(host, profile):
        from .progress import notify

        notify(profile, label, "本场没有完整的出牌回执，跳过跟踪，按原策略继续。")


@contextmanager
def observe_exam(bridge, label, session):
    """Never choose, dispatch, replace the controller or wait for a replay."""
    tracker = native = None
    try:
        native = getattr(bridge.host, "native_session", None)
        profile = getattr(native, "exam", {}).get("produce")
        if profile in ("tower", "produce-007", "produce-008") and not native.exam.get("lesson"):
            setting = _task_setting(bridge.host, profile)
            if setting is True or (setting is None and os.environ.get("GKH_EXAM_TRACKER") == "shadow"):
                from .shadow import Observer

                tracker = Observer(bridge.host, native, label, session, resumed=bridge.resumed_panel is not None)
                if setting is True:
                    from .progress import Progress

                    tracker.progress = Progress(tracker.exam)
    except Exception as error:
        logging.getLogger(__name__).debug("Exam observer unavailable (%s)", type(error).__name__)
        tracker = None
    if tracker is None and not callable(getattr(bridge.host, "log", None)):
        yield
        return

    def legal(request):
        # Take the actual host-filtered set, even if a policy never calls
        # choose() (single legal move, Hiro forced skip).
        actions = original(request)
        events.notice("visible", request, actions)
        return actions

    with ExitStack() as scope:
        def bind(obj, key, value):
            previous = getattr(obj, key, None)
            setattr(obj, key, value)
            scope.callback(setattr, obj, key, previous)

        try:
            events = ExamEvents(bridge, label, session, tracker)
            bind(bridge, "exam_events", events)
            original = getattr(bridge, "legal", None)
            if callable(original):
                bind(bridge, "legal", legal)
            if tracker is not None:
                bind(bridge, "tracker", events)
                bind(native, "tracker", events)
        except Exception:
            scope.close()
            yield
            return
        try:
            yield
        except BaseException as error:
            if events.reason is None:
                events.notice("stop", getattr(error, "reason", None) or type(error).__name__)
            raise
        finally:
            events.notice("finish", getattr(bridge, "settlement", None))
