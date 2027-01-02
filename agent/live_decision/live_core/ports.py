"""Adapt one observed exam at a time. Every UI operation goes back through its Maa owner."""

import time
from types import SimpleNamespace
from dataclasses import field, asdict, dataclass

from agent.live_decision.live_core.session import TargetChanged

from . import timing
from .hand import (
    faces,
    draw_hint,
    hand_changed,
    untaken_hand,
    visible_play,
    arriving_hand,
    art_draw_hint,
    hand_or_empty,
    same_skip_turn,
    superseded_row,
    play_observable,
    redraw_excluded,
    screen_superseded,
    changed_under_hand,
    dealt_on_extension,
    observed_card_slot,
)
from .loop import Effect, ReturnToRoute
from .events import emit
from .memory import ExamJournal
from .actions import ExamActions, bound_marker, selected_target, selection_changed
from .choices import covers_point, covers_drink_point
from .dialogs import resolve_overlay, visible_drink_use, read_native_choice, battle_dialog_header
from .receipts import SELECT_RECOVERY, tap_intent, checked_job, drink_consumed, acknowledge_tap, selection_recovery_phase
from ..exam_hud import battle_choice_buttons
from ..exam_hand import hiro_hand_click_box
from ..exam_loop import ExamNoProgress
from ..hif_card_retry import same_readable_resources
from ..hif_upstream_ui import HIRO_SKIP_BOX, HIF_SKIP_RECOGNITION, upstream_drink_actions
from ..high_score.contracts import ActionKind

_ACTIONS = {'play': ActionKind.PLAY_CARD, 'drink': ActionKind.USE_DRINK, 'skip': ActionKind.END_TURN}


def token_for(action):
    if action.kind is ActionKind.END_TURN:
        return 'skip'
    if action.kind is ActionKind.PLAY_CARD:
        return f'play:{action.source_slot}'
    if action.kind is ActionKind.USE_DRINK:
        return f'drink:{action.source_slot}'
    return None


def _center(box):
    x, y, w, h = box
    return int(x + w // 2), int(y + h // 2)


def _skip_box(host, frame, initial):
    if frame.remaining is None or initial.remaining != frame.remaining or getattr(frame, 'floating', False):
        return None
    if screen_superseded(initial, frame):
        return None
    name = 'ProduceRecognitionSkipRound'
    hit = host.context.run_recognition(name, frame.img, pipeline_override={name: HIF_SKIP_RECOGNITION})
    if getattr(hit, 'hit', False):
        return hit.best_result.box
    # As in Hiro, a recognized playable frame is enough, including an empty hand.
    if hasattr(frame, 'cards') and hand_or_empty(host, frame):
        return HIRO_SKIP_BOX
    return None


@dataclass
class TurnMemory:
    """Only observations needed across turns; Rust and the policy own their states."""

    exam: str
    turn: int = 0
    last_remaining: int | None = None
    max_hp: int | None = None
    max_hp_source: str | None = None
    attr_permil: dict = field(default_factory=dict)
    blocked: list = field(default_factory=list)

    def observe_turn(self, remaining, *, deal_observed=False):
        if remaining is None:
            return
        if self.last_remaining is None or remaining < self.last_remaining or deal_observed:
            self.turn += 1
            self.blocked.clear()
        self.last_remaining = remaining

    def block(self, token):
        if token not in self.blocked:
            self.blocked.append(token)

    def set_max_hp(self, value, source):
        if type(value) is int and value > 0:
            self.max_hp, self.max_hp_source = value, source
            return True
        return False

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class Attempt:
    token: str
    start: float
    frame: object | None = None
    observation: object | None = None
    card_point: tuple | None = None
    taps: list = field(default_factory=list)
    phases: set = field(default_factory=set)
    unavailable: bool = False
    reason: str | None = None
    receipts: list = field(default_factory=list)
    sending: dict | None = None
    layout: tuple | None = None
    restored: bool = False
    physical_slot: int | None = None
    advised: bool = False
    checked_survivors: bool = False
    settling_survivors: tuple[tuple[str, ...], float] | None = None
    untaken_sample: tuple | None = None
    draws: int | None = None
    exchange: bool = False

    @property
    def kind(self):
        return _ACTIONS[self.token.split(':')[0]]

    @property
    def slot(self):
        if self.physical_slot is not None:
            return self.physical_slot
        return int(self.token.split(':')[1])

    @property
    def confirmed(self):
        return bool(self.phases & {'primary', 'drink-use', 'card-confirm', 'dialog-confirm'})


class ExamPort:
    """The stateful policy and screen recommendation use the same scheduler and inputs."""

    def __init__(self, host, label, classify, session, initial, *, clock=time.monotonic, sleep=time.sleep):
        self.host, self.label, self.classify = host, label, classify
        self.clock, self.sleep = clock, sleep
        self.actions = ExamActions(self, clock=clock, sleep=sleep)
        self.session = session
        self.journal = ExamJournal(session, label, host.log, host=host)
        self.memory = self.journal.open(initial)
        self.initial = initial
        self.journal.panel(self.memory, getattr(host, 'opening_panel', None))
        self.attempt = None
        self.last_image = None
        self.sample_number = 0
        self.stale_streak = 0
        self.last_state = None
        self.last_animation = float('-inf')
        self.missed_token = None
        self.same_misses = 0
        self.first_frame = True
        self._recovery_mark = None
        self._dismissed = None
        self._dismissed_at = None
        self._dismissal_image = None

    def progress(self):
        self.journal.progress()
        self.stale_streak = 0
        self.missed_token = None
        self.same_misses = 0

    def log_record(self, event, **data):
        self.host.log(dict(event=event, exam=self.label, **data))

    @property
    def pending(self):
        return self.attempt is not None

    def _check_running(self):
        if self.host.context.tasker.stopping:
            raise ExamNoProgress('maa_exam_stopped')

    def capture(self):
        self._check_running()
        self.sample_number += 1
        self.last_image = self._capture()
        return self.last_image

    def _dispatch_image(self, frame):
        # Hiro skips only the redundant freshness probe after three misses.
        # Use the *next* decision's image. The target and final Maa guard still run.
        if self.stale_streak >= timing.STALE_MAX:
            self.stale_streak = 0
            if self.last_image is frame.img and not self.host.context.tasker.stopping:
                return frame.img
        return self.capture()

    def dialog_top(self, image):
        header = battle_dialog_header(image)
        return header[0] if header else (100 if battle_choice_buttons(image) is not None else None)

    def drink_detail(self, image):
        return visible_drink_use(self.host, image, upstream_drink_actions)

    def _same_dismissal(self, hit):
        if self._dismissed is None or hit is None or not hit.point:
            return False
        phase, point, reason = self._dismissed
        if (hit.phase, hit.reason) != (phase, reason):
            return False
        if phase == 'detail-close':
            if reason == 'deck-list' and hit.bounds is not None:
                return hit.covers(point)
            return max(abs(a - b) for a, b in zip(point, hit.point, strict=True)) <= 6
        return hit.covers(point)

    def _same_auxiliary(self, image, point):
        kind = self.attempt.kind if self.attempt is not None else None
        hit = resolve_overlay(self.host, image, kind=kind, slow=True)
        if self._dismissed is not None:
            return self._same_dismissal(hit)
        if point == timing.STAGE_POINT:
            # A stale selection must not be confirmed or cancelled on a replacement hand.
            return (hit is None and bool(self.selects(image)) and
                    (not self.attempt or not self._selection_has_changed(image)))
        return hit is not None and hit.point == point

    def overlay(self, image, *, slow=False, hit=None):
        attempt = self.attempt
        if hit is None:
            hit = resolve_overlay(self.host, image, kind=attempt.kind if attempt else None,
                                  slow=slow, restoring=self.restoring)
        if hit is None or hit.phase not in ('auxiliary', 'detail-close', 'drink-cancel'):
            self._dismissal_image = None
        if hit is None:
            self._dismissed = None
        else:
            if hit.phase == 'communication':
                if not self.communication(image):
                    raise ReturnToRoute('comm_error', category='dialog')
                return True
            if hit.phase == 'date-change':
                raise ReturnToRoute('date_change', category='date_change')
            if hit.phase in ('auxiliary', 'detail-close', 'drink-cancel'):
                if hit.phase == 'drink-cancel':
                    if (not attempt or 'drink-open' not in attempt.phases or attempt.confirmed
                            or not attempt.unavailable and self.clock() - attempt.start < timing.EFFECT_WAIT):
                        return True
                    attempt.unavailable = True
                previous = self._dismissal_image
                self._dismissal_image = image
                if (hit.point and self._dismissed
                        and self._dismissed[0] == hit.phase and self._dismissed[2] == hit.reason
                        and not self._same_dismissal(hit)):
                    self._dismissed = hit.phase, hit.point, hit.reason
                    return True  # A moved close control needs a new observation.
                if self._same_dismissal(hit):
                    # Use Hiro's settle criterion on ordinary loop frames.
                    # A nested screenshot loop could swallow an exam result.
                    if self._dismissed_at is None:
                        return True
                    elapsed = self.clock() - self._dismissed_at
                    if hit.phase != 'detail-close' and hit.reason not in ('cancel-danger', 'drink-detail'):
                        return True
                    if not timing.dismissal_due(hit.phase, hit.point, previous, image, elapsed):
                        return True
                if hit.point:
                    self._dismissed = hit.phase, hit.point, hit.reason
                    self._dismissed_at = None
                    if self.tap(*hit.point, phase='auxiliary') is None:
                        # The guard may have changed the frame without sending an input.
                        self._dismissed = None
                    else:
                        self._dismissed_at = self.clock()
                return True
            if hit.phase in ('dialog-confirm', 'drink-use'):
                if attempt and hit.point and hit.phase not in attempt.phases:
                    self.tap(*hit.point, phase=hit.phase)
                return True
            if hit.phase == 'covered' and hit.reason == 'resume':
                raise ReturnToRoute('exam_left', page='resume', category='page_misjudged')
        if ((hit is None and (slow or self.restoring)) or (
                hit is not None and hit.phase == 'choice')) and self.choice(image, hit):
            return True
        if hit is not None:
            # A covered battle is never animation. A result can itself be a dialog.
            if hit.phase == 'covered':
                self.ended(image)
            return True
        return False

    def _choice_started(self):
        return False

    def _play_not_taken(self, frame):
        """Two ordinary live observations, never a second tap or a nested polling loop."""
        active = self.attempt
        prior, active.untaken_sample = active.untaken_sample, None
        if (active.kind is not ActionKind.PLAY_CARD or active.phases != {'card-open'}
                or active.sending or active.unavailable or self._choice_started()
                or not self._same_hand_after_change(frame) or self.selects(frame.img)):
            return False
        stamp = frame.screen.observation.frame_id if getattr(frame, 'screen', None) else self.frame_id
        active.untaken_sample = self.sample_number, stamp
        if prior is None or prior[0] + 1 != self.sample_number or prior[1] == stamp:
            return False
        active.reason = 'play-not-taken'
        return True

    def _can_issue(self, phase):
        """The same one-shot phases apply to native and screen-only actions."""
        active = self.attempt
        if phase in SELECT_RECOVERY:
            return (active is not None and bool(self._recovery_mark)
                    and phase == selection_recovery_phase(active.phases))
        if phase in ('card-confirm', 'drink-use', 'dialog-confirm', 'primary'):
            return active is not None and phase not in active.phases
        return True

    def _same_selection(self, image):
        if self._recovery_mark is None or self._choice_started():
            return False
        return (bound_marker(self.selects(image), self.attempt.card_point[0],
                             previous=self._recovery_mark) is not None
                and not self._selection_has_changed(image))

    def _check_selection(self, image):
        """Hiro's SELECT recovery, attached to the original play and its jobs."""
        active = self.attempt
        if (active is None or active.kind is not ActionKind.PLAY_CARD or active.card_point is None
                or active.sending is not None or not active.phases.intersection(('card-open', 'card-confirm'))
                or self.clock() - active.start < timing.SELECT_GRACE
                or 'dialog-confirm' in active.phases or 'card-deselect' in active.phases
                or self._choice_started()):
            return False
        marks = self.selects(image)
        if not marks:
            return False
        on_target = bound_marker(marks, active.card_point[0])
        if on_target is None and not selected_target(marks, marks[0][0]):
            return True
        if self._selection_has_changed(image):
            return False
        x, y = on_target or marks[0]
        if active.confirmed and not on_target:
            return False
        self.sleep(timing.RECHECK_SELECTION)
        current = self.capture()
        if (current is None or self.dialog_top(current) is not None
                or resolve_overlay(self.host, current, kind=active.kind) is not None):
            return True
        if not on_target:
            markers = self.selects(current)
            if (bound_marker(markers, x, previous=(x, y)) is not None
                    and not selected_target(markers, active.card_point[0])
                    and not self._selection_has_changed(current)):
                self.tap(*timing.STAGE_POINT, phase='auxiliary')
            return True
        self._recovery_mark = x, y
        try:
            if not self._same_selection(current):
                return True
            phase = selection_recovery_phase(active.phases) if active.confirmed else 'card-confirm'
            point = timing.STAGE_POINT if phase == 'card-deselect' else (x, y - 110)
            if not phase or self.tap(*point, phase=phase) is None:
                return True
            if phase == 'card-deselect':
                active.unavailable = True
                active.reason = 'select-retap-exhausted'
                self.sleep(.8)
            else:
                self.sleep(1.)
        finally:
            self._recovery_mark = None
        return True

    def settling_play(self, frame):
        """One look past the surviving cards, before accepting a possible extra action."""
        active = self.attempt
        if (not active or active.checked_survivors or active.kind is not ActionKind.PLAY_CARD
                or not active.confirmed):
            return False
        if getattr(frame, 'screen', None) is not None:
            # A restored SELECT has a bound request but no pre-dispatch image.
            before = self.host.live_screen.observation
            check = timing.possible_turn_end(before.turns, before.hand, frame.remaining, frame.screen.observation.hand,
                                             actions_remaining=self.box.request.state.actions_remaining)
        else:
            check = timing.possible_turn_end(active.frame.remaining, active.frame.signature[3],
                                             frame.remaining, frame.signature[3])
        active.checked_survivors = check
        return check

    def selection_turn(self, image):
        read = getattr(self.host, 'remaining_turns', None)
        return read(image) if read is not None else None

    def _selection_has_changed(self, image):
        # A played card can still cover its old SELECT before the HUD changes.
        # Reuse the same raised-card reader as ScreenReader, only on recovery.
        if self.attempt.confirmed and getattr(image, 'ndim', 0) == 3:
            from agent.production.vision.hand_slots import played_card_floating

            if played_card_floating(image):
                return True
        if self.attempt.layout is not None:
            current = self.signature(image)
            if self.attempt.confirmed and current is not None:
                before = self.attempt.layout[0]
                if any(a is not None and b is not None and a != b for a, b in zip(before, current[0])):
                    return True
            return selection_changed(self.attempt.layout, current, self.attempt.card_point)
        return False

    def _cancel_idle_selection(self, image):
        """A covered hand without a pending action cannot authorize a play."""
        marks = self.selects(image)
        if not marks:
            return False
        self.sleep(timing.RECHECK_SELECTION)
        current = self.capture()
        if current is None or self.dialog_top(current) is not None:
            return True
        if any(abs(x - a) <= 30 and abs(y - b) <= 30
               for a, b in self.selects(current) for x, y in marks):
            self.tap(*timing.STAGE_POINT, phase='auxiliary')
        return True

    def animation(self, image):
        if self._check_selection(image):
            return
        if (self.clock() - self.last_animation < timing.ANIMATION_GAP
                or self.dialog_top(image) is not None or self.selects(image)):
            return
        if self._animate(image):
            self.last_animation = self.clock()

    def _new_turn(self, frame):
        if self.first_frame:
            self.first_frame = False
            # A separately visible bonus can raise the total on the existing
            # dial. Keep the attempt and its schedule in that case.
            dial = getattr(frame, 'turn_dial', None)
            if (self.journal.restored and not self.pending and self.memory.last_remaining is not None
                    and frame.remaining is not None and frame.remaining > self.memory.last_remaining
                    and (dial is None or dial > self.memory.last_remaining)):
                self.memory = self.journal.restart(self.initial)
                self.journal.panel(self.memory, getattr(self.host, 'opening_panel', None))

    def _execute(self, frame, point):
        attempt = self.attempt
        assert attempt is not None
        if attempt.kind is ActionKind.PLAY_CARD:
            attempt.card_point = point
            attempt.layout = self.signature(frame.img)
            outcome = self.actions.play(frame.img, point)
        elif attempt.kind is ActionKind.USE_DRINK:
            outcome = self.actions.drink(frame.img, point)
        else:
            outcome = self.actions.skip(frame.img, point)
        attempt.unavailable = outcome.unavailable
        attempt.reason = outcome.reason
        if not attempt.phases:
            self._discard()
            self.attempt = None
            return False
        return True

    def _complete(self, outcome):
        attempt = self.attempt
        if attempt is None:
            return outcome
        if outcome is Effect.MISSED:
            # As in Hiro's repeat guard, a different position starts a new
            # streak even when the physical slot (or the skip button) is reused.
            screen = getattr(attempt.frame, 'screen', None)
            scene = (self.bridge._recovery_scene(screen.observation) if screen is not None
                     else getattr(attempt.frame, 'signature', None))
            key = attempt.token, attempt.physical_slot, scene
            self.same_misses = self.same_misses + 1 if self.missed_token == key else 1
            self.missed_token = key
            if attempt.unavailable or 'card-deselect' in attempt.phases or self.same_misses >= 3:
                if attempt.token == 'skip':
                    raise ExamNoProgress('idol_road_repeated_skip_no_effect')
                self.memory.block(attempt.token)
        else:
            self.missed_token = None
            self.same_misses = 0
        self.journal.record(attempt.observation, attempt.token, taps=attempt.taps,
                            success=outcome is Effect.APPLIED, elapsed=self.clock() - attempt.start,
                            reason=attempt.reason if outcome is not Effect.APPLIED else None,
                            source='plugin' if attempt.advised else getattr(self, 'source', 'gkh'))
        self.attempt = None
        self.journal.save(self.memory, screen_pending=None)
        return outcome

    def finish(self):
        interval = None
        if self.result is not None:
            from .finals import note_exam
            interval = note_exam(self.host, self.label, self.last_state, self.memory, self.result)
        self.journal.save(self.memory, finished=self.result is not None)
        return interval


def turn_end_in_flight(host, box, screen):
    """The old survivors and a fallback SKIP coordinate do not prove an extra play."""
    if screen is None or getattr(screen, 'skip', True) not in (None, HIRO_SKIP_BOX):
        return False
    probe = getattr(getattr(host, 'native_session', None), 'turn_end_in_flight', None)
    return probe is not None and probe(box.request, box.pending_action, screen.observation)


@dataclass(frozen=True)
class DealProgress:
    partial: bool = False
    item_pending: bool = False
    extended: bool = False
    awaiting_first_draw: bool = False


def deal_progress(host, box, screen):
    """Read a pending draw once, using the same projection on restart and in the loop."""
    session = getattr(host, 'native_session', None)
    preview = getattr(session, 'preview_deal', None)
    before, action = box.request, box.pending_action
    frame = getattr(screen, 'observation', None)
    if preview and frame and (trial := preview(before, action, frame)) is not None:
        partial = len(frame.hand) < len(trial.zone('hand'))
        # The simulator can retract an unobserved bonus. Never apply that
        # correction to a card's own draw while only its survivors show.
        first = (partial and action is not None and trial.current_turn == session.native.current_turn
                 and action.kind is ActionKind.PLAY_CARD and len(frame.hand) + 1 == len(before.state.deck.hand)
                 and session.draws_on_play(action.card_instance_id))
        return DealProgress(partial=partial, awaiting_first_draw=first,
                            item_pending=session.turn_item_in_flight(before, action, frame, trial=trial),
                            extended=(trial.current_turn > session.native.current_turn
                                      and frame.turns == before.state.turns_remaining))
    return DealProgress()


class NativePort(ExamPort):
    """Use the original DecisionBox, including a pending proposal restored by the route."""

    def __init__(self, bridge, label, classify, session, *, max_stamina=None, **kwargs):
        self.bridge, self.box = bridge, bridge.box
        self._preload = None
        if getattr(bridge.host, 'algorithm', None) == 'gakumas-engine' and getattr(self.box, 'advisor', None) is None:
            search = getattr(getattr(bridge.host, 'native_session', None), 'search', None)
            self._preload = getattr(search, 'preload', None)
        initial = TurnMemory(label)
        initial.set_max_hp(max_stamina, 'tower_formation')
        super().__init__(bridge.host, label, classify, session, initial, **kwargs)
        if self.journal.screen_pending is not None:
            # Only the screen reader owns this previous attempt and its receipts.
            raise ExamNoProgress('screen_exam_resume_pending')
        bridge.session = session
        self._arriving_turn = None
        self._arrival_source = None
        self._settle_until = 0.
        self._deal_signature = None
        if self.box.pending_action is not None:
            if not bridge.action_taps:
                raise ExamNoProgress('maa_exam_restored_receipt_missing')
            pending = bridge.resumed_panel
            self.attempt = Attempt(token_for(self.box.pending_action), self.clock(),
                                   phases={t['phase'] for t in pending['taps']})
            if bridge.card_target is not None:
                self.attempt.card_point = _center(bridge.card_target)
            if not self.attempt.confirmed and self.attempt.kind is ActionKind.USE_DRINK:
                bridge.no_effect = True

    @property
    def restoring(self):
        return self.bridge.resumed_panel is not None

    @property
    def result(self):
        return self.bridge.settlement

    def _capture(self):
        return self.host.capture()

    def recognize(self, image):
        if not self.pending and self._preload is not None and self.box.pending_action is None:
            self._preload.start(self._check_running)
        return self.bridge.recognize(image)

    def usable(self, frame):
        return frame.screen is not None

    def settling_play(self, frame):
        """Do not turn the last card's animation into a speculative extra play."""
        active = self.attempt
        if (active and (active.kind is ActionKind.END_TURN or
                        active.confirmed and active.kind in (ActionKind.PLAY_CARD, ActionKind.USE_DRINK))
                and (not active.checked_survivors or active.settling_survivors is not None)):
            exchange = getattr(getattr(self.host, 'native_session', None), 'exchange_in_flight', None)
            if exchange and exchange(self.box.request, self.box.pending_action, frame.screen.observation):
                # The card or bottle left first. The previous cards and their
                # covered grades are not draws. Reuse the existing settle budget.
                if not active.checked_survivors:
                    active.checked_survivors = True
                    active.settling_survivors = frame.screen.observation.hand, self.clock() + timing.SETTLE_FAST_MAX
                if self.clock() < active.settling_survivors[1]:
                    return True
        reread = super().settling_play(frame)
        if not active or not active.checked_survivors:
            return reread
        # Reuse the fast-settle budget for this receipt only. Never renew it.
        if reread:
            if turn_end_in_flight(self.host, self.box, frame.screen):
                active.settling_survivors = frame.screen.observation.hand, self.clock() + timing.SETTLE_FAST_MAX
            return True
        if active.settling_survivors is not None:
            survivors, until = active.settling_survivors
            if (frame.remaining == self.box.request.state.turns_remaining and self.clock() < until
                    and frame.screen.skip in (None, HIRO_SKIP_BOX) and frame.screen.observation.hand == survivors):
                return True
            active.settling_survivors = None
        return False

    def settling_turn(self, frame, previous):
        """Keep moving cards and late StartPlay gains on the ordinary observation path."""
        if frame.remaining is None:
            return False
        before = self.box.request
        if self.pending:
            previous = getattr(before.state, 'turns_remaining', previous)
        source = (getattr(before, 'snapshot_id', None), self.pending)
        arriving = self._arriving_turn == frame.remaining and self._arrival_source == source
        if arriving and self.clock() >= self._settle_until:
            return False
        session = getattr(self.host, 'native_session', None)
        current = getattr(frame.screen, 'observation', None)
        changed = previous != frame.remaining
        uncertain = changed and not arriving and getattr(frame.screen, 'skip', True) in (None, HIRO_SKIP_BOX)
        moving = delayed = False
        if not changed and not self.pending:
            prior = getattr(getattr(self.host, 'live_screen', None), 'observation', None)
            if prior and current and session and getattr(self.host, '_late_hif_deal', None):
                # A late append can also be visible after committing the
                # original play. A score tick alone is not a new deal.
                moving = len(current.hand) > len(prior.hand) and session.settling_draw_effects(prior, current)
        elif current and (not self.pending or self.attempt.confirmed):
            deal = self._deal(frame)
            delayed = deal.item_pending
            moving = deal.extended or deal.partial
        if not (uncertain or moving or delayed):
            self._deal_signature = None
            return False
        if not arriving:
            self._arriving_turn = frame.remaining
            self._arrival_source = source
            self._deal_signature = None
            # Date the incoming row, not the departing card's animation.
            # Its first weak SKIP may arrive after the old row disappeared.
            self._settle_until = self.clock() + timing.SETTLE_FAST_MAX
        # Hiro's light signature uses the HUD and hand markers from this
        # frame. Never wait for a predicted count, score or a repeated OCR.
        if moving:
            signature = self.host.read_progress_signature(frame.img, screen=frame.screen)
            moving = signature is not None and not timing.same_position(self._deal_signature, signature)
            self._deal_signature = signature
        return (uncertain or delayed or moving) and self.clock() < self._settle_until

    def _deal(self, frame):
        # Observation and reconciliation share the same trial, never the next frame's.
        if getattr(self, '_preview_frame', None) is not frame:
            self._preview = deal_progress(self.host, self.box, frame.screen)
            self._preview_frame = frame
        return self._preview

    def _turn_changed_before_tap(self, frame, image):
        """Recheck a provisional deal on the existing dispatch capture."""
        prior = getattr(getattr(frame, 'screen', None), 'observation', None)
        if image is getattr(frame, 'img', None) or prior is None:
            # A trace-only proposal has no row to compare. The action still
            # resolves its physical card, bottle or button on this capture.
            return False
        # The dispatch capture is already read for a bottle or SKIP. Reuse
        # it before posting. Card taps bind the physical card separately.
        if (self.attempt is not None and self.attempt.kind is not ActionKind.PLAY_CARD
                and (now := getattr(getattr(self.recognize(image), 'screen', None), 'observation', None)) is not None):
            base = getattr(getattr(self.host, 'native_session', None), '_base_card_id', None)
            if callable(base):
                old = tuple(base(cid) if cid else None for cid in prior.hand)
                new = tuple(base(cid) if cid else None for cid in now.hand)
            else:
                old, new = prior.hand, now.hand
            if ((prior.turns, prior.attribute) != (now.turns, now.attribute) or superseded_row(old, new)):
                return True
        if self._arriving_turn is None or self._arriving_turn != frame.remaining:
            return False
        from agent.production.vision.hand_slots import played_card_floating

        if getattr(image, 'ndim', 0) == 3 and played_card_floating(image):
            return True
        current = self.signature(image)
        counters = prior.turns, prior.stamina, prior.genki
        if current is None:
            return False
        # The same dispatch capture already contains the hand markers.
        # A sliding row can change the number of targets even if HP and
        # remaining turns are unchanged. Do not compare jitter pixel by pixel.
        return (not same_readable_resources(counters, current[0])
                or bool(current[1]) and len(current[1]) != len(prior.hand))

    def signature(self, image):
        return self.bridge.signature(image)

    def selects(self, image):
        return self.bridge.selects(image)

    def communication(self, image):
        return self.bridge.communication(image)

    def choice(self, image, hit):
        if (self.attempt is None or self.bridge.feedback is None or
                (self.attempt.kind is ActionKind.USE_DRINK and 'drink-use' not in self.attempt.phases)):
            return False
        # The effect owns any further selections. It journals its own sub-jobs.
        return read_native_choice(self, image, hit)

    def _animate(self, image):
        if self.attempt is not None:
            # A ranked finish banner is an observed departure from the hand.
            # An unread hand or a still-pending job alone cannot prove this.
            if (self.box.request.state.turns_remaining in (0, 1)
                    and self.attempt.confirmed and self.host.finished_rank_banner(image)):
                return self.host.advance_exam_animation(image, ranking=True)
            return False
        if self.bridge.card_rejected or self.bridge.reconciling:
            return False
        return self.host.advance_exam_animation(image)

    def _choice_started(self):
        pending = (getattr(self.host, 'pending_record', None) or {}).get('pending') or self.bridge.resumed_panel or {}
        native = getattr(self.host, 'native_session', None)
        return bool(pending.get('sending') or pending.get('dispatch')
                    or pending.get('choices') or pending.get('choice_progress')
                    or getattr(native, 'choice_receipts', None) or getattr(native, 'move_deck', None))

    def _selection_has_changed(self, image):
        screen = self.recognize(image).screen
        if screen is not None:
            observed = screen.observation
            target = getattr(self.attempt.frame, 'screen', None)
            before = (target or self.host.live_screen).observation
            if observed.turns != before.turns:
                return True
            if ((self.attempt.confirmed or len(observed.hand) == len(before.hand))
                    and hand_changed(before.hand, observed.hand)):
                return True
            if self.attempt.confirmed and (
                    observed.drinks != before.drinks or observed.attribute != before.attribute
                    or observed.score != before.score or observed.stamina != before.stamina or observed.genki != before.genki):
                return True
        return super()._selection_has_changed(image)

    def tap(self, x, y, *, phase):
        bridge = self.bridge
        active = self.attempt
        if phase == 'auxiliary':
            return bridge.tap(x, y, phase=phase, revalidate=lambda img: self._same_auxiliary(img, (x, y)))
        if active is None or not self._can_issue(phase):
            return None
        if phase == 'card-open' and self.last_image is not active.frame.img:
            box = self.host.retry_selection_target(self.last_image, active.frame.screen, active.slot)
            if box is None:
                return None
            if not covers_point(hiro_hand_click_box(self.last_image, box), active.card_point):
                return None
            x, y = active.card_point

        # The bridge already verifies the target and turn on a replaced frame.
        # Only a recovery tap also needs the retained marker and original hand.
        check = self._same_selection if self._recovery_mark and phase in ('card-confirm', *SELECT_RECOVERY) else None
        point = bridge.submit_tap((x, y), phase, same_hand=check)
        if point is None:
            return None
        checked_job(bridge.last_job)
        active.phases.add(phase)
        active.taps.append(point)
        if phase == 'card-confirm':
            bridge.confirm(bridge.card_target)
        return bridge.last_job

    def _discard(self):
        self.bridge.not_executed(self.attempt.token, self.attempt.reason or 'target unavailable')

    def dispatch(self, frame, *, force_skip):
        bridge = self.bridge
        if getattr(getattr(self.host, 'native_session', None), 'from_checkpoint', False):
            self.first_frame = False
        self._new_turn(frame)
        turn = getattr(self.box.request.state, 'turn', None)
        if turn is not None:
            if turn != self.memory.turn:
                self.memory.blocked.clear()
            self.memory.turn, self.memory.last_remaining = turn, frame.remaining
        else:
            self.memory.observe_turn(frame.remaining)
        state, _ = bridge.read(frame, self.memory)
        if state is None:
            return False
        self.last_state = state
        request = self.box.request
        self.journal.align_turn(getattr(request.state, 'turn', None), frame.remaining)
        legal = tuple(state.candidates.values())
        pick = None
        if force_skip and 'skip' in state.candidates:
            from agent.route.chinai77 import current_campaign

            if getattr(advisor := current_campaign(), 'strict', False):
                advisor.blocked('exam', '连续无进展，未替 ChinAI 强制跳过')
            action = state.candidates['skip']
            self.box.bind_host_action(request, action, legal, origin='forced')
        else:
            advisor = getattr(self.box, 'advisor', None)
            if advisor is not None:
                from .advisor_view import native_view

                keys = tuple(state.candidates)
                exam = getattr(getattr(self.host, 'native_session', None), 'exam', None) or {}
                pick = advisor.decide(self.label, keys, lambda: native_view(
                    frame.screen, self.host.native_rules, keys), produce=exam.get('produce'))
            if pick is None:
                action = self.box.choose(request, legal)
            else:
                action = legal[pick]
                self.box.bind_host_action(request, action, legal, origin='advisor')
        # Forced and single-legal-action decisions bypass the search entirely.
        # Never keep an unused child alive while an input is pending.
        if self._preload is not None:
            self._preload.close()
        key = token_for(action)
        emit(bridge, 'decision', request, action)
        self.attempt = Attempt(key, self.clock(), frame, bridge.last_observation, advised=pick is not None)
        bridge.last_job = None
        # Rebind while the original owner still holds this action. Detect layout
        # changes before dispatch rather than trusting the model's slot number.
        image = self._dispatch_image(frame)
        point = None
        if image is not None and self.dialog_top(image) is None:
            if self._turn_changed_before_tap(frame, image):
                self.attempt.reason = 'turn-start-changed'
            elif action.kind is ActionKind.PLAY_CARD:
                target = self.host.current_card_target(image, self.host.live_screen, action.source_slot)
                if target is not None:
                    fresh, slot, box = target
                    frame = bridge.recognized_frame(image, fresh)
                    bridge.frame = self.attempt.frame = frame
                    self.attempt.physical_slot = slot
                    bridge.card_target = tuple(box)
                    point = _center(hiro_hand_click_box(image, box))
                    emit(bridge, 'target', action, slot, fresh)
            elif action.kind is ActionKind.USE_DRINK:
                point = self.host.current_drink_target(image, action, request.state.turns_remaining)
            else:
                target = self.host.current_skip(image, request.state.turns_remaining)
                if target is not None:
                    point = _center(target)
            self.stale_streak = self.stale_streak + 1 if point is None else 0
        if point is None:
            self._discard()
            self.attempt = None
            return False
        bridge.executing = True
        try:
            sent = self._execute(frame if action.kind is ActionKind.PLAY_CARD else self.recognize(image), point)
        finally:
            bridge.executing = False
        if sent:
            self._arriving_turn = None
            bridge.waiting_since = self.clock()
            bridge.no_effect = self.attempt.unavailable
            if bridge.feedback is None:
                bridge.feedback = self.host.action_feedback(request, action, shared_ui=True)
            self.attempt.start = self.clock()
        return sent

    def _same_hand_after_change(self, frame):
        bridge = self.bridge
        session = getattr(self.host, 'native_session', None)
        if (not session or not bridge.last_job or bridge.dispatched_effect_pending()
                or bridge.pending_tower_creation() or not frame.screen
                or not changed_under_hand(self.host.live_screen.observation, frame.screen.observation)):
            return False
        # The ordered screen IDs (including upgrades) are already identical.
        # Use the bound instances for the official effect and same-name test.
        hand = [session.native.card_info(guid)[:2] for guid, _ in
                sorted(self.box.request.card_slots, key=lambda pair: pair[1])]
        return redraw_excluded(hand, self.box.pending_action.source_slot)

    def reconcile(self, frame):
        bridge = self.bridge
        action = self.box.pending_action
        active = self.attempt
        elapsed = self.clock() - active.start
        request = self.box.request
        waiting = elapsed >= timing.EFFECT_WAIT
        if (getattr(frame, 'screen', None) is not None and
                frame.screen.observation.frame_id == request.snapshot_id):
            return Effect.WAIT
        if not active.confirmed and self._check_selection(frame.img):
            return Effect.WAIT
        if (active.confirmed and active.kind is ActionKind.PLAY_CARD and getattr(frame, 'screen', None)
                and self._deal(frame).awaiting_first_draw):
            return Effect.WAIT
        prior_frame = getattr(self.host, 'frame_id', None)
        if bridge.reconcile(frame, allow_miss=waiting or active.unavailable):
            if bridge.action_applied or bridge.settlement is not None:
                self._save_current()
                return self._complete(Effect.APPLIED)
            emit(bridge, 'reread', request)
            self._save_current()
            current = self.box.request
            if (not active.confirmed and active.kind is ActionKind.PLAY_CARD
                    and current.state.turns_remaining < request.state.turns_remaining):
                # As in the screen path, the new turn has already progressed.
                # An obsolete selection is not a failed action on the new hand.
                active.reason = 'automatic-turn-before-confirmation'
                return self._complete(Effect.REREAD)
            # The preceding effect can finish dealing after a first tap
            # or SKIP. Use the bound physical slots, not the private deck.
            # A plain refresh of the same request proves no such progress.
            if current is not request and (current.card_slots != request.card_slots
                                           or current.state.turn != request.state.turn):
                active.reason = 'deal-before-confirmation'
                return self._complete(Effect.REREAD)
            return self._complete(Effect.MISSED)
        # Inspection can open a different panel. Never retap a pre-inspection image.
        if getattr(self.host, 'frame_id', None) != prior_frame:
            return Effect.WAIT
        if self._play_not_taken(frame):
            observed = self.host.reobserve_visible(frame.img, request, frame.screen)
            if observed is not None:
                from .cultivation import sync_audition_rates

                current, fresh = observed
                self.box.reobserve_unsubmitted(request, action, current)
                self.host.accept_live_screen(fresh, current)
                sync_audition_rates(self.host, fresh, box=self.box)
                bridge.reset_after_feedback()
                emit(bridge, 'reread', request)
                self._save_current()
                return self._complete(Effect.REREAD)
        if active.confirmed and self._check_selection(frame.img):
            return Effect.WAIT
        deselected = ('card-deselect' in active.phases and not self.selects(frame.img)
                      and not self._choice_started())
        missed_skip = (waiting and action.kind is ActionKind.END_TURN and not bridge.dialog_confirmation_sent
                       and same_skip_turn(self.host.live_screen.observation, frame.screen.observation))
        if ((missed_skip or deselected and self.host.same_live(frame.screen, self.host.live_screen))
                and not bridge.dialog_confirmation_sent
                and frame.screen.observation.frame_id != request.snapshot_id
                and self.host.current_skip(frame.img, request.state.turns_remaining) is not None):
            # A positive input job and an unchanged, playable turn are different facts.
            # Only a real new observation can release the attempt. No direct SKIP retry.
            if deselected and bridge.pending_tower_creation():
                # A creation trial belongs to its one confirmed card. Release it
                # only on that same unchanged, deselected hand, never on a draw.
                native = self.host.native_session
                receipt = native.creation_receipt
                if (receipt.snapshot_id != request.snapshot_id or receipt.action != action
                        or receipt.previous != self.host.live_screen.observation
                        or frame.screen.observation.frame_id in native.creation_preflight
                        or frame.screen.observation.frame_id == receipt.confirm_frame_id):
                    return Effect.WAIT
                self.box.discard_unsubmitted(request, action, observed_no_effect=True)
                native.creation_receipt = None
                self.host.live_screen = frame.screen
            elif (rebound := self.host.reobserve_no_effect(request, action, frame.screen)) is not None:
                self.box.reobserve_unsubmitted(request, action, rebound.request)
            elif deselected and getattr(self.host, 'native_session', None) is None:
                self.box.discard_unsubmitted(request, action, observed_no_effect=True)
                self.host.live_screen = frame.screen
            else:
                return Effect.WAIT
            emit(bridge, 'reread', request)
            bridge.reset_after_feedback()
            self._save_current()
            return self._complete(Effect.MISSED)
        return Effect.WAIT

    def _save_current(self):
        if self.result is None and self.box.pending_action is None:
            save = getattr(self.host, 'save_committed_exam', None)
            if save is not None:
                save(self.box.request, self.host.live_screen.observation)

    def ended(self, image):
        if not self.bridge.ended(image):
            return False
        if self.attempt is not None:
            self._complete(Effect.APPLIED if self.box.final_score is not None else Effect.REREAD)
        return True

    def finish(self):
        try:
            if self._preload is not None:
                self._preload.close()
        finally:
            interval = None
            try:
                if self.result is None:
                    self.box.close()
                elif self.result.score is None:
                    if getattr(self.box, 'lifecycle', None) is not None:
                        self.box.close(unscored=self.result)
                    else:
                        self.box.close()
                interval = super().finish()
            finally:
                if getattr(self.box, 'lifecycle', None) is not None:
                    self.box.close(interval=interval)


class ScreenPort(ExamPort):
    """A screen-only exam uses the same actions and the same dispatch lifecycle."""

    def __init__(self, host, label, classify, session, reader, device, read_result, *,
                 guard, communication, source, retry=False, **kwargs):
        from .visible_moves import VisibleMoves
        from ..high_score.policy_factory import exam_advisor_for

        self.reader, self.device, self.read_result = reader, device, read_result
        self.advisor = exam_advisor_for(source, 'screen')
        self.guard, self.communication_handler = guard, communication
        self.source = source
        self.result = None
        self.waiting_for_retry = retry
        self.restoring = False
        self._current = None
        reader.session = session
        super().__init__(host, label, classify, session, reader.new_memory(label), **kwargs)
        self.moves = VisibleMoves(self, self.tap)
        self._restore_attempt()

    def _restore_attempt(self):
        saved = self.journal.screen_pending
        if self.attempt is not None or not saved or self.moves.independent:
            return
        if saved.get('sending') is not None or (saved.get('moves') or {}).get('sending') is not None:
            raise ExamNoProgress('screen_exam_unconfirmed_dispatch')
        if saved['token'] is None:
            self.moves.restore(saved['moves'])
            self.restoring = True
            return
        signature = saved['signature']
        self.attempt = Attempt(saved['token'], self.clock(),
                               SimpleNamespace(signature=signature, remaining=signature[0], turn_dial=saved['turn_dial']),
                               phases=set(saved['phases']), receipts=saved['receipts'], taps=saved['taps'],
                               reason=saved['reason'], unavailable=saved['unavailable'], layout=saved.get('layout'),
                               card_point=saved['card_point'], restored=True, draws=saved['draws'],
                               exchange=saved['exchange'])
        if saved.get('moves') is not None:
            self.moves.restore(saved['moves'])
        self.waiting_for_retry = False
        self.restoring = True
        self.first_frame = False

    def save_screen_pending(self):
        if not self.journal.persistent:
            return
        from .screen_receipt import snapshot

        self.journal.save(self.memory, screen_pending=snapshot(self.attempt, moves=self.moves.snapshot()))

    @property
    def frame_id(self):
        return f'screen-{self.device.sequence}'

    @property
    def position_owner(self):
        return getattr(self.host, 'position_owner', None) or self.journal.run

    def log(self, event):
        self.host.log(event)

    def ocr(self, *args, **kw):
        return self.host.ocr(*args, **kw)

    @property
    def context(self):
        return self.host.context

    def _capture(self):
        self._restore_attempt()
        image = self.device.screenshot()
        # The screen reader borrows an external capture, so a tower route
        # must still see the day-change dialog. Production handles it in its loop.
        if check := getattr(self.host, 'check_tower_date', None):
            check(image)
        return image

    def recognize(self, image):
        if self._current is None or self._current.img is not image:
            self._current = self.reader.frame(image)
        return self._current

    def signature(self, image):
        return self.reader.signature(image)

    def selects(self, image):
        return self.reader.selects(image)

    def usable(self, frame):
        usable = self.reader.usable(frame)
        if usable:
            self.waiting_for_retry = False
            self._leave_independent_choice()
        return usable

    def _leave_independent_choice(self):
        # A transient cover or an unread frame is not proof the panel closed.
        if self.attempt is None and self.moves.independent:
            self.moves.finish()
            self.journal.save(self.memory, screen_pending=None)
            self.restoring = False

    def communication(self, image):
        return self.communication_handler(self, image)

    def choice(self, image, hit):
        active = self.attempt
        triggered = active is not None and (
            active.kind is ActionKind.USE_DRINK and 'drink-use' in active.phases
            or active.kind is ActionKind.PLAY_CARD and active.confirmed)
        return self.moves.handle(image, from_action=triggered)

    def click(self, point, *, purpose):
        return self.tap(*point, phase='auxiliary')

    def tap(self, x, y, *, phase):
        attempt = self.attempt
        if not self._can_issue(phase):
            return None
        if phase == 'drink-open':
            target = self.reader.drink_point(self.recognize(self.last_image), attempt.slot)
            if target is None:
                return None
            x, y = target
        if phase == 'card-open' and self.last_image is not attempt.frame.img:
            if not self._card_covers(self.last_image, attempt.card_point):
                return None
            x, y = attempt.card_point
        guarded = self.guard(self.last_image, (x, y))
        if guarded is not None and guarded is not self.last_image:
            self.last_image = guarded
            valid = self._same_target(guarded, (x, y), phase)
            if phase in ('preview-move-choice', 'select-move-choice', 'confirm-move-choice', 'confirm-move-limit'):
                if not valid:
                    raise TargetChanged(phase)
                self.moves.before_dispatch(self.frame_id)
            if not valid:
                return None
        primary = attempt is not None and phase in (
            'card-open', 'card-confirm', 'drink-open', 'drink-use', 'primary', 'dialog-confirm', *SELECT_RECOVERY)
        if primary:
            if attempt.sending is not None:
                raise ExamNoProgress('screen_exam_unconfirmed_dispatch')
            attempt.sending = tap_intent(phase=phase, frame=self.frame_id, point=(x, y), purpose=attempt.token,
                                         run=self.position_owner)
            self.save_screen_pending()
        prior = self.device.last_dispatch
        self.device.tap(x, y)
        receipt = self.device.last_dispatch
        if receipt is None or receipt is prior or receipt.status != 'succeeded':
            raise ExamNoProgress('maa_exam_receipt_missing')
        if not primary:
            return checked_job(receipt.receipt_id)
        sent = acknowledge_tap(attempt.sending, receipt.receipt_id, attempt.receipts)
        attempt.receipts.append(sent)
        attempt.sending = None
        attempt.taps.append((x, y))
        attempt.phases.add(phase)
        self.save_screen_pending()
        return sent['job']

    def _card_covers(self, image, point):
        """The original tap must still hit the same legal physical slot, not its exact centre."""
        frame, attempt = self.recognize(image), self.attempt
        target = self._point(frame, attempt.token, initial=attempt.frame)
        if target is None or point is None:
            return False
        if target == point:
            return True
        rect = frame.cards[attempt.slot].rect
        return rect.x1 <= point[0] < rect.x2 and rect.y1 <= point[1] < rect.y2

    def _same_target(self, image, point, phase):
        if phase == 'auxiliary':
            return self._same_auxiliary(image, point)
        kind = self.attempt.kind if self.attempt else None
        hit = resolve_overlay(self.host, image, kind=kind, restoring=phase in ('drink-use', 'dialog-confirm'))
        if phase == 'animation':
            return hit is None and not self.selects(image) and self._is_animation(image)
        if phase in ('card-open', 'drink-open', 'primary', 'card-confirm', *SELECT_RECOVERY) and hit is not None:
            return False
        if phase in SELECT_RECOVERY:
            return self._same_selection(image)
        if phase == 'card-open':
            return self._card_covers(image, point)
        if phase == 'primary':
            return covers_point(_skip_box(self.host, self.recognize(image), self.attempt.frame), point)
        if phase == 'drink-open':
            target = self._point(self.recognize(image), self.attempt.token, initial=self.attempt.frame)
            return covers_drink_point(target, point)
        if phase == 'card-confirm':
            if self._recovery_mark:
                return self._same_selection(image)
            turns = self.attempt.frame.remaining
            return (selected_target(self.selects(image), point[0])
                    and (turns is None or self.selection_turn(image) in (None, turns)))
        if phase in ('drink-use', 'dialog-confirm'):
            return bool(hit and hit.phase == phase and hit.covers(point))
        # The movement code owns its physical grid. A refreshed frame must
        # still show the same uncommitted movement context.
        if phase == 'confirm-move-limit' and (hit is None or (hit.phase, hit.reason) == ('covered', 'dialog')):
            return self.moves.same_target(image, point, phase)
        return bool(hit and hit.phase == 'choice' and self.moves.same_target(image, point, phase))

    def _is_animation(self, image):
        if self.waiting_for_retry or self.pending:
            return False
        node = self.host.context.run_recognition
        health = node('ProduceRecognitionHealthFlag', image)
        if not getattr(health, 'hit', False):
            return False
        name = 'ProduceRecognitionSkipRound'
        if getattr(node(name, image, pipeline_override={name: HIF_SKIP_RECOGNITION}), 'hit', False):
            return False
        return True

    def _animate(self, image):
        return self._is_animation(image) and self.tap(*timing.STAGE_POINT, phase='animation') is not None

    def _point(self, frame, token, *, initial):
        if token == 'skip':
            box = _skip_box(self.host, frame, initial)
            return _center(box) if box is not None else None
        if frame.remaining is None or initial.remaining != frame.remaining or screen_superseded(initial, frame):
            return None
        slot = self.reader.physical_slot(frame, token)
        if slot is None:
            return None
        if token.startswith('drink:'):
            return self.reader.drink_point(frame, slot)
        if len(frame.cards) != len(initial.cards) or not frame.cards[slot]:
            return None
        before = tuple(card[0] for card in initial.signature[3])
        current = tuple(card[0] for card in frame.signature[3])
        if before[slot] != current[slot] and observed_card_slot(before, current, slot) != slot:
            return None  # The recommendation belongs to the physical slot, not a name.
        return tuple(map(int, frame.cards[slot].rect.center))

    def _discard(self):
        # The next read discards the unsubmitted screen proposal.
        self.host.log(dict(event='exam_target_changed', exam=self.label, token=self.attempt.token))
        if self.advisor is not None:
            self.advisor.resolve(False)
        self.moves.finish()

    def _probe_schedule(self, frame):
        """Use the route's own optional opening probe and return to fresh observation."""
        from agent.production.exec import schedule_probe

        if (self.session is None or self.journal.restored or self.memory.turn > 1
                or self.pending or self.moves.independent or frame.remaining is None
                or getattr(self.host, 'opening_panel', None) is not None
                or not schedule_probe.enabled() or not schedule_probe.should_probe(self.label)):
            return False
        seen = timing.schedule_probed()
        if self.label in seen:
            return False
        probe = getattr(self.host, 'probe_opening_schedule', None)
        if probe is None:
            return False
        from ..cultivation_maa_exam import read_opening_schedule

        seen.add(self.label)
        panel = probe(frame.img, frame.remaining, reader=read_opening_schedule)
        if panel and self.label in ('hajime-mid1', 'hajime-final') and panel.get('current_turn') == 1:
            self.host.apply_opening_schedule(panel)
        label = getattr(self.host, 'label', self.label)
        if label != self.label:
            self.label = label
            seen.add(label)
            self.initial = self.reader.new_memory(label)
            self.journal = ExamJournal(self.session, label, self.host.log, host=self.host)
            self.memory = self.journal.open(self.initial)
        self.journal.panel(self.memory, getattr(self.host, 'opening_panel', None))
        return True

    def dispatch(self, frame, *, force_skip):
        self._new_turn(frame)
        if self._probe_schedule(frame):
            return False
        prior = getattr(self.session, 'last', None)
        advisor = self.advisor if not force_skip else None
        if force_skip:
            token = self.reader.decide(frame, self.memory, force_skip=True)
        elif advisor is not None:
            token = self.reader.decide(frame, self.memory, advisor=advisor)
        else:
            token = self.reader.decide(frame, self.memory)
        if token is None:
            if advisor is not None:
                advisor.resolve(False)
            if self.reader.last_state is None and frame.raw.get('hand_layout') in ('partial', 'shifted'):
                self._cancel_idle_selection(frame.img)
            return False
        self.last_state = self.reader.last_state
        self.journal.align_turn(self.memory.turn, frame.remaining)
        observed = getattr(self.session, 'last', None)
        image = self._dispatch_image(frame)
        if image is None or self.dialog_top(image) is not None:
            if advisor is not None:
                advisor.resolve(False)
            return False
        current = self.recognize(image)
        point = self._point(current, token, initial=frame)
        self.stale_streak = self.stale_streak + 1 if point is None else 0
        if point is None:
            if advisor is not None:
                advisor.resolve(False)
            return False
        # If the icon faded during the refresh, the decision frame is the
        # last direct evidence of the original rack. Keep the weak read unknown.
        source = frame if token.startswith('drink:') else current
        self.attempt = Attempt(token, self.clock(), source, observed if observed is not prior else None,
                               advised=advisor is not None and advisor.pending is not None)
        self.attempt.draws, self.attempt.exchange = draw_hint(self.last_state, token, source.signature[3])
        self.moves.remember(self.last_state, token)
        if not self._execute(current, point):
            return False
        self.attempt.start = self.clock()
        self.save_screen_pending()
        return True

    def _complete(self, outcome):
        # The existing no-progress path may stop on the third verified miss.
        # Resolve that negative result once before it raises. Keep APPLIED
        # behind the host's successful journal write.
        rejected = outcome is Effect.MISSED
        if outcome is Effect.REREAD and self.attempt.kind is ActionKind.PLAY_CARD:
            self.reader.retract(self.memory)
            rejected = self.attempt.reason in ('play-not-taken', 'automatic-turn-before-confirmation')
        if rejected and self.advisor is not None:
            self.advisor.resolve(False)
        result = super()._complete(outcome)
        if self.advisor is not None and not rejected:
            self.advisor.resolve(True if outcome is Effect.APPLIED else None)
        self.restoring = False
        self.moves.finish()
        return result

    def finish(self):
        if self.advisor is not None:
            self.advisor.finish(getattr(self.result, 'score', None))
        super().finish()

    def _choice_started(self):
        return bool(self.moves.panel or self.moves.receipts)

    def _selection_has_changed(self, image):
        before = self.attempt.frame.signature
        current = self.recognize(image).signature
        if current[0] is not None and current[0] != before[0]:
            return True
        if self.attempt.confirmed and (
                current[4] != before[4]
                or any(a is not None and b is not None and a != b for a, b in zip(current[1:3], before[1:3]))
                or hand_changed([a for a, _ in before[3]], [b for b, _ in current[3]])):
            return True
        slot = self.attempt.slot
        if slot < len(current[3]) == len(before[3]):
            a, b = before[3][slot][0], current[3][slot][0]
            if a and b and a != b:
                return True
        return super()._selection_has_changed(image)

    def _same_hand_after_change(self, frame):
        before = self.attempt.frame
        prior, now = before.signature, frame.signature
        if (self.attempt.restored or now[0] is None or now[0] != prior[0]
                or now[4] != prior[4] or len(now[3]) != len(prior[3]) or getattr(frame, 'floating', False)):
            return False

        def changed(a, b):
            return a is not None and b is not None and a != b

        if not (changed(prior[1], now[1]) or changed(prior[2], now[2])
                or changed(getattr(before, 'score', None), getattr(frame, 'score', None))):
            return False

        def ids(f):
            return [(row.get('card_id'), row.get('upgrade')) for row in getattr(f, 'hand', None) or ()]

        return untaken_hand(ids(before), ids(frame), self.attempt.slot)

    def _accept(self, *, extended_remaining=None):
        action = self.attempt
        if action.restored:
            # No policy proposal survives a process restart. Only the verified
            # physical action can be settled; the next frame reconstructs the hand.
            self.log_record('exam_recovered_action', token=action.token)
        elif action.token == 'skip':
            self.memory.record_skip()
        else:
            self.reader.commit(self.memory, action.token)
        if extended_remaining is not None:
            self.memory.observe_turn(extended_remaining, deal_observed=True)
        return self._complete(Effect.APPLIED)

    def reconcile(self, frame):
        attempt = self.attempt
        before = attempt.frame
        prior, actual = before.signature, frame.signature
        changed_turn = frame.remaining is not None and before.remaining is not None and frame.remaining < before.remaining
        # An increased total can be a grant on the departing hand. Only
        # consume the next turn on a visible deal or a reduced total.
        extended = (not changed_turn and attempt.kind is not ActionKind.USE_DRINK
                    and dealt_on_extension(before, frame))
        changed_turn = changed_turn or extended
        if attempt.draws is None and attempt.kind is ActionKind.PLAY_CARD and attempt.confirmed:
            attempt.draws, attempt.exchange = art_draw_hint(faces(prior[3])[attempt.slot])
        if (not changed_turn and attempt.confirmed and (attempt.draws or attempt.exchange)
                and self.clock() - attempt.start < timing.SETTLE_FAST_MAX
                and arriving_hand(prior, actual, attempt.slot if attempt.kind is ActionKind.PLAY_CARD else None,
                                  attempt.draws, attempt.exchange)):
            # Continue normal panel/result polling. Do not extend the animation
            # budget or require an exact predicted count on a screen-only route.
            return Effect.WAIT
        if attempt.kind is ActionKind.USE_DRINK:
            effect = 'drink-use' in attempt.phases and drink_consumed(prior[4], actual[4], attempt.slot)
        elif attempt.kind is ActionKind.PLAY_CARD:
            # A hand change alone on an automatic turn end cannot prove that
            # an unconfirmed first tap played the card.
            effect = attempt.confirmed if changed_turn else visible_play(
                prior, actual, attempt.slot, confirmed=attempt.confirmed, exchange=attempt.exchange, draws=attempt.draws)
        else:
            effect = changed_turn
        if effect:
            return self._accept(extended_remaining=frame.remaining if extended else None)
        if changed_turn:
            if extended:
                self.memory.observe_turn(frame.remaining, deal_observed=True)
            if (attempt.kind is ActionKind.PLAY_CARD and attempt.phases == {'card-open'}
                    and not attempt.restored and not self._choice_started() and not attempt.sending
                    and None not in prior[:3] and actual[0] is not None and actual[0] < prior[0]
                    and prior[1:3] == actual[1:3] and prior[4] == actual[4] and getattr(before, 'hand', None)):
                target = before.hand[attempt.slot]
                if target.get('card_id') and play_observable(target['card_id'], target.get('upgrade')):
                    attempt.reason = 'automatic-turn-before-confirmation'
            return self._complete(Effect.REREAD)
        if self._check_selection(frame.img):
            return Effect.WAIT
        if self._play_not_taken(frame):
            return self._complete(Effect.REREAD)
        if attempt.untaken_sample:
            return Effect.WAIT
        # Hiro _same_sig permits a masked HP/genki digit, but no change to
        # the turn, ordered hand (including availability), or drink rack.
        dials = getattr(before, 'turn_dial', None), getattr(frame, 'turn_dial', None)
        dial_changed = None not in dials and dials[0] != dials[1]
        names_changed = any(left[0] != right[0] for left, right in zip(prior[3], actual[3]))
        if (attempt.kind is not ActionKind.USE_DRINK and (dial_changed or prior[0] != actual[0] or names_changed)
                and self.clock() - attempt.start >= timing.EFFECT_WAIT and prior[4] == actual[4]
                and faces(prior[3]) == faces(actual[3]) and all(faces(prior[3]))
                and not attempt.sending and not self._choice_started() and not self.selects(frame.img)
                and not getattr(frame, 'floating', False)):
            # A badge or suffix changed, not the observed deal. Discard the
            # stale proposal, without crediting a play, retrying it or recording a miss.
            attempt.reason = 'visible-modifier-changed'
            return self._complete(Effect.REREAD)
        unchanged = not dial_changed and timing.same_position((prior[:3], prior[3:]), (actual[:3], actual[3:]))
        if ('card-deselect' in attempt.phases and unchanged
                and not self.selects(frame.img) and not self._choice_started()):
            return self._complete(Effect.MISSED)
        if (attempt.unavailable or self.clock() - attempt.start >= timing.EFFECT_WAIT) and unchanged:
            if (attempt.phases == {'card-open'} and getattr(before, 'score', None) is not None
                    and getattr(frame, 'score', None) is not None and before.score != frame.score):
                # The lightweight signature omits the score. A possible redraw
                # is a new screen decision, not a verified miss or play.
                if self._choice_started() or self.selects(frame.img):
                    return Effect.WAIT
                attempt.reason = 'changed-score-unconfirmed'
                return self._complete(Effect.REREAD)
            if not attempt.confirmed or (attempt.kind is ActionKind.END_TURN and 'dialog-confirm' not in attempt.phases):
                return self._complete(Effect.MISSED)
        return Effect.WAIT

    def ended(self, image):
        if self.waiting_for_retry:
            return False
        if self.result is None:
            self.result = self.read_result(image)
            if self.result is not None:
                self._leave_independent_choice()
            if self.result is not None and self.attempt is not None:
                if self.attempt.confirmed:
                    self._accept()
                else:
                    self._complete(Effect.REREAD)
        return self.result is not None
