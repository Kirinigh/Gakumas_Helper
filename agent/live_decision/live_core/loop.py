"""Single-owner exam loop. The device, state reconciler and policy are supplied by ports.

Every iteration starts with a new observation. A sent action stays bound until the
port reports an observed transition, an observed miss or the actual result.
"""

import time
from dataclasses import dataclass

from agent.live_decision.live_core.session import Effect, ExamCycle, ExamOutcome, advance, run_exam_session

from . import timing
from .dialogs import exam_scene


class ReturnToRoute(RuntimeError):
    """The outer route owns page changes, including a return after an interruption."""

    def __init__(self, reason, *, page=None, category='unhandled'):
        super().__init__(reason)
        self.reason, self.page, self.category = reason, page, category


@dataclass
class Departure:
    """Only known outside pages can end a run. The score reader owns score pages."""

    classify: object
    page: str | None = None
    count: int = 0
    next_probe: float = 0.

    def reset(self):
        self.page, self.count, self.next_probe = None, 0, 0.

    def check(self, image, *, now, missing):
        if missing < timing.LEAVE_AFTER or now < self.next_probe:
            return None
        self.next_probe = now + timing.LEAVE_INTERVAL
        page = getattr(self.classify(image), 'name', None)
        if page != 'DECK_LIST' and exam_scene(page) not in ('outside', 'result'):
            self.count, self.page = 0, None
            return None
        self.count = self.count + 1 if self.page == page else 1
        self.page = page
        return page if self.count >= timing.LEAVE_COUNT else None


class ExamLoop:
    """No action limit or run deadline. The original idle watch only counts lack of progress."""

    def __init__(self, port, *, clock=time.monotonic, sleep=time.sleep):
        self.port = port
        self.clock, self.sleep = clock, sleep
        self.departure = Departure(port.classify)
        self.misses = 0
        self.force_skip = False
        self.last_turn = None
        self.missing_since = None
        self.next_poll = timing.POLL
        self.last_progress = self.last_beat = self.clock()

    def _progress(self):
        self.last_progress = self.clock()
        self.misses = 0
        self.force_skip = False
        self.port.progress()

    def _check_idle(self, now):
        if now - self.last_beat >= timing.CLOCK_GAP:
            self.last_progress = min(now, self.last_progress + now - self.last_beat)
        self.last_beat = now
        if now - self.last_progress >= timing.STALL:
            raise ReturnToRoute('exam_stall')

    def _live(self, frame):
        port = self.port
        self.departure.reset()
        self.missing_since = None
        if frame.remaining is not None and frame.remaining != self.last_turn:
            if self.last_turn is not None:
                self._progress()
            self.last_turn = frame.remaining
        if port.pending:
            outcome = port.reconcile(frame)
            if outcome is Effect.APPLIED:
                self._progress()
            elif outcome is Effect.REREAD:
                # Only consecutive verified misses can force a SKIP. A
                # rebind is not a completed action or an idle-clock reset.
                self.misses = 0
                self.force_skip = False
            elif outcome is Effect.WAIT and getattr(getattr(port, 'attempt', None), 'untaken_sample', None):
                # Hiro HAND_SAME_GAP, only for an unconfirmed play with a changing HUD.
                self.next_poll = 0.3
            elif outcome is Effect.MISSED:
                self.misses += 1
                if self.misses >= 3:
                    self.force_skip = True
                    self.misses = 0
            # A receipt may rebind the hand or inspect another page. Never spend
            # this same observation on a second decision.
            return
        if port.dispatch(frame, force_skip=self.force_skip):
            self.force_skip = False

    def _capture(self, index):
        if self.port.result is not None:
            return None
        if index > 1:
            self.sleep(self.next_poll)
        self.next_poll = timing.POLL
        now = self.clock()
        self._check_idle(now)
        return now, self.port.capture()

    def _observe(self, sample):
        port = self.port
        if port.result is not None:
            return ExamCycle(ExamOutcome.RESULT, port.result)
        now, image = sample
        slow = self.missing_since is not None and now - self.missing_since >= timing.SLOW_DIALOG
        if image is None:
            return ExamCycle(ExamOutcome.REOBSERVE, None)
        if port.overlay(image, slow=slow):
            self.departure.reset()
            return ExamCycle(ExamOutcome.REOBSERVE, None)
        if port.ended(image):
            return ExamCycle(ExamOutcome.RESULT, port.result)
        frame = port.recognize(image)
        if frame is not None and port.usable(frame):
            # The cards can arrive before StartPlay items settle. Keep both
            # sides of the deal on the ordinary dialog/result observation path.
            arrival = getattr(port, 'settling_turn', None)
            settle = getattr(port, 'settling_play', None)
            if ((arrival is not None and arrival(frame, self.last_turn))
                    or (port.pending and settle is not None and settle(frame))):
                self.next_poll = timing.STABLE_GAP
                return ExamCycle(ExamOutcome.REOBSERVE, None)
            return ExamCycle(ExamOutcome.PROGRESS, frame)
        return ExamCycle(ExamOutcome.REOBSERVE, sample)

    def _recover(self, sample):
        if sample is None:
            return True
        now, image = sample
        port = self.port
        if self.missing_since is None:
            self.missing_since = now
        page = self.departure.check(image, now=now, missing=now - self.missing_since)
        if page:
            if exam_scene(page) == 'result':
                fresh = port.capture()
                if fresh is not None and port.ended(fresh):
                    return True
            raise ReturnToRoute('exam_left', page=page, category='page_misjudged')
        port.animation(image)
        return True

    def _commit(self, evidence):
        if self.port.result is not None:
            return self.port.result
        self._live(evidence)

    def tick(self):
        advance(self._observe(self._capture(1)), commit=self._commit, recover=self._recover)

    def run(self):
        return run_exam_session(execute=self._capture, observe=self._observe,
                                commit=self._commit, recover=self._recover)
