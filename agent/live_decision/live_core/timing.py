"""Run-local schedule and progress rules shared by the Maa entry points."""

from contextlib import contextmanager
from contextvars import ContextVar

# Correspond to the 7451f1c7 exam cadence. No total battle time or action cap.
STABLE_GAP = 0.4
POLL = 0.2
EFFECT_WAIT = 8.
SLOW_DIALOG = 5.
SELECT_GRACE = 1.5
ANIMATION_GAP = 0.4
RECHECK_SELECTION = 0.8
# Hiro produce/deck_review._close spaces dismissals of the same list by .8s.
DETAIL_RETRY = 0.8
STAGE_POINT = (360, 330)
SELECT_DISTANCE = 70
STALL = 180.
CLOCK_GAP = 300.
LEAVE_AFTER = 4.
LEAVE_INTERVAL = 1.5
LEAVE_COUNT = 2

_probes: ContextVar[set[str] | None] = ContextVar('gkh_exam_schedule', default=None)


def schedule_probed():
    observed = _probes.get()
    if observed is None:
        observed = set()
        _probes.set(observed)
    return observed


@contextmanager
def schedule_scope():
    """Nest a produce run without leaking schedule reads to the next run."""
    token = _probes.set(set())
    try:
        yield schedule_probed()
    finally:
        _probes.reset(token)


def same_position(first, second):
    """A missing resource digit alone is not evidence of a new turn or a new hand."""
    if first is None or second is None:
        return False
    (before, left), (after, right) = first, second
    return (left == right and before[0] == after[0]
            and all(a is None or b is None or a == b for a, b in zip(before[1:], after[1:], strict=True)))
