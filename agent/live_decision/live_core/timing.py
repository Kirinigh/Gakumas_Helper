"""Run-local schedule and progress rules shared by the Maa entry points."""

from contextlib import contextmanager
from contextvars import ContextVar

# Correspond to the 7451f1c7 exam cadence. No total battle time or action cap.
STABLE_GAP = 0.4
# Hiro df0d2ae9 exec/exam._settle_fast returns to ordinary observation at this point.
SETTLE_FAST_MAX = 4.
POLL = 0.2
EFFECT_WAIT = 8.
DRINK_CALM = 3.
DRINK_RETRY_AFTER = 2.5
SLOW_DIALOG = 5.
SELECT_GRACE = 1.5
ANIMATION_GAP = 0.4
RECHECK_SELECTION = 0.8
# Hiro produce/deck_review._close spaces dismissals of the same list by .8s.
DETAIL_RETRY = 0.8
# Hiro exec/exam._confirm_dialog returns to observation one second after Cancel.
CANCEL_RETRY = 1.
STAGE_POINT = (360, 330)
SELECT_DISTANCE = 70
STALE_MAX = 3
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


def possible_turn_end(turns, hand, current_turns, current_hand, *, actions_remaining=1):
    """One card left the hand but the next deal may not have arrived yet."""
    return actions_remaining <= 1 and current_turns == turns and len(current_hand) + 1 == len(hand)


class DrinkRecheck:
    """Hiro _confirm_drink_use: look for the current cover, then _screen_calm."""

    def __init__(self, opened):
        self.after = opened + DRINK_RETRY_AFTER
        self.until = self.previous = None

    def ready(self, now, covered, before, read_position):
        if covered or now < self.after:
            self.previous = None
            return False
        if self.until is None:
            self.until = now + DRINK_CALM
        if now >= self.until:
            return False
        if read_position is None:
            # The standalone Maa panel verifies its own checkpoint before opening.
            return True
        current = read_position()
        # An unopened bottle is not a use. Let the transition finish and
        # compare the two latest clear frames, not the old resource digits.
        if current is None or (before is not None and before[0][0] != current[0][0]):
            self.previous = None
            return False
        calm = same_position(self.previous, current)
        self.previous = current
        return calm


def dismissal_due(phase, point, previous, image, elapsed):
    """Hiro spaces Cancel taps and waits for the close button to settle on details."""
    if previous is None or previous is image:
        return False
    if phase == 'detail-close':
        from agent.production.produce import ops

        return elapsed >= DETAIL_RETRY and ops.roi_diff(previous, image, roi=point) <= ops.STABLE_THRESHOLD
    return elapsed >= CANCEL_RETRY
