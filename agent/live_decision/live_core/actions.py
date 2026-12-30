"""One exam input at a time, through the host's guarded, receipt-recording port."""

import time
from math import ceil
from dataclasses import dataclass

from .timing import POLL, DRINK_CALM, STAGE_POINT, SELECT_DISTANCE, RECHECK_SELECTION, DrinkRecheck, same_position

_DRINK_POLL = .3


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Confirmation means a tap was acknowledged. Only observation establishes its effect."""

    confirmed: bool
    unavailable: bool
    reason: str


def selected_target(markers, x):
    """Overlapping OCR hits may name one marker. Two distinct cards are inconclusive."""
    return bool(markers) and all(abs(mx - x) <= SELECT_DISTANCE for mx, _ in markers)


def bound_marker(markers, x, *, previous=None):
    """Use the hit nearest the target; only the retained marker needs to stay put."""
    if not selected_target(markers, x):
        return None
    if previous is not None:
        px, py = previous
        markers = (m for m in markers if abs(m[0] - px) <= 30 and abs(m[1] - py) <= 30)
    return min(markers, key=lambda m: abs(m[0] - x), default=None)


def selection_changed(before, current, point):
    """A stale SELECT may overlay another turn or a rearranged hand.

    Both readers report the badge positions in 8 px cells. The selected card
    alone can rise above the badge strip while all other cards stay in place.
    """
    if before is None or current is None:
        return False
    (old, slots), (new, visible) = before, current
    if old[0] is not None and new[0] is not None and old[0] != new[0]:
        return True
    if slots is None or visible is None or slots == visible:
        return False
    if not slots or not visible:
        return True  # An explicit empty hand differs from an unread strip.
    target = min(range(len(slots)), key=lambda i: abs(slots[i][0] * 8 - point[0]))
    x, _ = slots[target]
    if abs(x * 8 - point[0]) > SELECT_DISTANCE:
        return True
    # The same badge can cross an 8 px boundary when the card rises by one
    # pixel. For a retained marker compare columns, not exact badge heights.
    if len(visible) == len(slots) - 1:
        slots = slots[:target] + slots[target + 1:]
    return len(visible) != len(slots) or any(abs(a[0] - b[0]) > 1 for a, b in zip(slots, visible))


class ExamActions:
    """Points and SELECT centres are in the same logical 720-wide viewport.

    The port checks the current physical target and records each job. The caller
    owns deferred dialogs, persistent selection recovery and state reconciliation.
    """

    def __init__(self, port, *, clock=time.monotonic, sleep=time.sleep):
        self.port = port
        self.clock = clock
        self.sleep = sleep

    def _sent(self, point, phase):
        job = self.port.tap(*point, phase=phase)
        return type(job) is int and job > 0

    def _confirm(self, point, phase):
        if not self._sent(point, phase):
            return ActionResult(False, False, f'{phase}-unacknowledged')
        return ActionResult(True, False, phase)

    def _poll(self, seconds, interval):
        end = self.clock() + seconds
        polls = ceil(seconds / interval)
        for attempt in range(polls):
            left = end - self.clock()
            if left <= 0:
                break
            self.sleep(left if attempt + 1 == polls else min(left, interval))
            yield self.port.capture()

    def _clear(self, image):
        return image is not None and self.port.dialog_top(image) is None

    def _signature(self, image):
        signature = self.port.signature(image)
        if signature is None or signature[0][0] is None or signature[1] is None:
            return None
        return signature

    def play(self, image, point) -> ActionResult:
        if point is None or not self._clear(image):
            return ActionResult(False, False, 'card-target-unavailable')
        x, _ = point
        markers = self.port.selects(image)
        anchor = bound_marker(markers, x)
        if markers and anchor is None:
            if not self._sent(STAGE_POINT, 'auxiliary'):
                return ActionResult(False, False, 'deselect-unacknowledged')
            self.sleep(.6)
            image = self.port.capture()
            if not self._clear(image):
                return ActionResult(False, False, 'deselect-interrupted')
        elif anchor is not None:
            # A marker already present on entry could be the previous card flying out.
            before = self.port.signature(image)
            self.sleep(RECHECK_SELECTION)
            image = self.port.capture()
            current = self.port.selects(image) if self._clear(image) else ()
            if bound_marker(current, x, previous=anchor) is not None:
                if before is not None and selection_changed(before, self.port.signature(image), point):
                    return ActionResult(False, False, 'select-position-changed')
                return self._confirm(point, 'card-confirm')
            return ActionResult(False, False, 'select-moved')

        before = self.port.signature(image)
        for attempt in range(2):
            if not self._sent(point, 'card-open'):
                return ActionResult(False, False, 'card-open-unacknowledged')
            seen = False
            image = None  # A pause can expire the wait before the first new capture.
            for image in self._poll(1.6, POLL):
                if image is None:
                    continue
                if self.port.dialog_top(image) is not None:
                    return ActionResult(False, False, 'card-dialog')
                markers = self.port.selects(image)
                if selected_target(markers, x):
                    # A fresh target SELECT is the confirmation cue. Its lift
                    # moves neighbouring badges and can hide the selected one.
                    if before is not None and before[0][0] is not None:
                        if self.port.selection_turn(image) not in (None, before[0][0]):
                            return ActionResult(False, False, 'select-position-changed')
                    return self._confirm(point, 'card-confirm')
                seen |= bool(markers)
            # A single tap can play the card. Only retry a demonstrably missed selection.
            if attempt or seen or image is None or before is None or not before[1]:
                break
            if not same_position(before, self._signature(image)):
                break
        return ActionResult(False, False, 'select-not-confirmed')

    def _wait_for_bottle(self, image):
        # The initial calm wait is advisory. The port still verifies the slot on the latest frame.
        previous = self._signature(image)
        image = current = None
        for image in self._poll(DRINK_CALM, _DRINK_POLL):
            current = self._signature(image) if self._clear(image) else None
            if same_position(previous, current):
                break
            previous = current
        return image, current

    def drink(self, image, point) -> ActionResult:
        if point is None or not self._clear(image):
            return ActionResult(False, False, 'drink-target-unavailable')
        image, before = self._wait_for_bottle(image)
        if not self._clear(image):
            return ActionResult(False, False, 'drink-target-unavailable')
        if not self._sent(point, 'drink-open'):
            return ActionResult(False, False, 'drink-open-unacknowledged')

        recheck = DrinkRecheck(self.clock())
        seen = reopened = False
        for image in self._poll(8., _DRINK_POLL):
            if image is None:
                recheck.previous = None
                continue
            shown, use = self.port.drink_detail(image)
            if shown and use is not None:
                return self._confirm(use, 'drink-use')
            seen |= shown
            # "seen" explains a timeout. Only the current cover can hide the bottle.
            if not reopened and recheck.ready(self.clock(), shown, before,
                                              lambda: self._signature(image) if self._clear(image) else None):
                if not self._sent(point, 'drink-open'):
                    return ActionResult(False, False, 'drink-reopen-unacknowledged')
                reopened = True
        if seen:
            return ActionResult(False, True, 'drink-use-unavailable')
        return ActionResult(False, reopened, 'drink-detail-missing')

    def skip(self, image, point) -> ActionResult:
        if point is None or not self._clear(image):
            return ActionResult(False, False, 'skip-target-unavailable')
        return self._confirm(point, 'primary')
