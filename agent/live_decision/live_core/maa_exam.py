"""Maa adapters for the GKH exam loop, shared by cultivation and tower tasks."""

import time
from types import SimpleNamespace
from functools import wraps
from contextlib import contextmanager
from dataclasses import replace

from agent.exam_tracker import observe_exam, untracked_exam
from agent.live_decision.live_core.session import TargetChanged

from . import timing
from .hud import session_fields
from .loop import ExamLoop, ReturnToRoute
from .ports import NativePort, ScreenPort, token_for
from .tower import SAMPLE_WARNING, RETRY_COST_WORDS, retry_cost_word
from .device import maa_ocr, maa_vision, bind_inputs, maa_guard_screen
from .events import emit
from .actions import selected_target
from .choices import covers_point, prompt_label, covers_drink_point
from .dialogs import resolve_overlay, battle_dialog_header
from ..upgrade import compact_ocr_text
from .receipts import SELECT_RECOVERY, checked_job
from ..exam_hud import battle_choice_buttons
from ..exam_hand import hiro_hand_click_box
from ..exam_loop import ExamResult, ExamNoProgress, ExamReobserved, ExamSettlement, ExamCardConfirmation
from .standalone import maa_exam_session as maa_exam_session
from .cultivation import sync_audition_rates
from ..hif_card_retry import read_exam_select_markers
from ..idol_road_status import VisibleStatus
from ..high_score.contracts import ActionKind, DecisionKind


def _exam_dialog_words(label):
    return RETRY_COST_WORDS if label.startswith('tower-') else ()


def _exam_classifier(label, classify):
    from agent.production.vision import classify as vision_classify
    from agent.production.runtime import tower_play as runtime_tower_play

    if classify is not None:
        return classify
    if label.startswith('tower-'):
        return runtime_tower_play.tower_classify
    return vision_classify.classify


def confirmed_tower_job(result):
    """Maa normally returns the checked task ID. Never accept an unverified job object."""
    return checked_job(result, error='偶像之路缺少点击回执')


def _check_sample_retry(host, frame, point, purpose, rebuild):
    from ..idol_road_navigation import sample_retry_target

    # The scoped reader verifies the sample warning and actual option.
    # A broad OCR pass can contradict those rows but need not repeat them.
    dialog = frame.dialog or {}
    option = 'retry-rebuild-formation' if rebuild else 'retry-same-formation'
    text = prompt_label((dialog.get('title') or '') + (dialog.get('body') or ''))
    if (getattr(host, 'algorithm', None) != 'recorded'
            or purpose not in (option, 'retry-confirm') or retry_cost_word(text)):
        raise ValueError('无法确认免费再挑战，未点击')
    from agent.production.runtime import guard
    word = guard.word_at(frame, *point) or ''
    if (dialog.get('kind') in ('retire', 'data_discard')
            or '破棄' in text.replace(SAMPLE_WARNING, '') or 'リタイア' in text
            or any(guard.contains(word, w) for w in guard.HARD_WORDS)):
        raise ValueError('再挑战警告与采样局不符，未点击')
    confirm = purpose == 'retry-confirm'
    ok = host.target('IdolRoadSampleRetryConfirm', frame.img)
    target = sample_retry_target(frame.img, host.ocr, rebuild=rebuild, confirm=confirm, ok_box=ok)
    if target is None or not (covers_point(ok, point) if confirm else point[0] == target[0] and 980 <= point[1] <= 1090):
        raise ValueError('再挑战弹窗或选项发生变化，未点击')
    return point if confirm else target


@contextmanager
def _guard_exam_clicks(host, label, *, sample_rebuild=None, opening_frame=None):
    """Check the final Maa target before its original dispatch and receipt, including choice panels."""
    from agent.production.runtime import frame as frames
    from agent.production.runtime import guard as runtime_guard
    screen = frames.Screen(SimpleNamespace(screenshot=host.capture), time.monotonic)
    if opening_frame is not None:
        if host.image is not opening_frame:
            raise TargetChanged('opening choice')
        screen.frame = frames.Frame(opening_frame, host._captured_at)
    tap_screen = maa_guard_screen(screen, getattr(host, 'context', None))
    check_tap = runtime_guard.check_tap
    words = _exam_dialog_words(label)
    dispatch = host.click

    def click(point, *, purpose, revalidate=None, prepare=None):
        if sample_rebuild is None:
            original = screen.frame
            check_tap(tap_screen, *point, words)
            if screen.frame is not original and revalidate is not None and not revalidate(screen.frame.img):
                # Guard refreshed an old frame. No Maa operation has been posted.
                if prepare is not None or purpose in ('advance-tower-animation', 'advance-tower-finish-animation'):
                    raise TargetChanged(purpose)
                return _TARGET_MOVED
        else:
            point = _check_sample_retry(host, tap_screen.shot(), point, purpose, sample_rebuild)
        if prepare is not None:
            prepare()
        return dispatch(point, purpose=purpose)

    click.maa_tap_checked = True
    # This is the active Maa owner, not a module in Hiro. Nested dialogue and
    # settlement calls on that same owner must share its checked inputs.
    with bind_inputs(host, lambda: screen.shot().img, click):
        yield


_TARGET_MOVED = object()


def guarded_tower_result(handler):
    """Use the exam's tap check throughout a Maa settlement or retry handler."""
    @wraps(handler)
    def run(host, *args, **kwargs):
        with maa_ocr(host.ocr), _guard_exam_clicks(host, 'tower-result'):
            return handler(host, *args, **kwargs)
    return run


@contextmanager
def guarded_sample_retry(host, rebuild):
    """Use the sample-only prompt policy for the two clicks inside a mid-exam retry."""
    with maa_ocr(host.ocr), _guard_exam_clicks(host, 'tower-result', sample_rebuild=rebuild):
        yield


def skill_card_confirm_button(image):
    if getattr(image, 'size', 0):
        from agent.production.vision import ui_templates as ui

        if ui.tpl('InProduce.DialogSkillCardUseConfirm.Title').exists(image):
            return ui.tpl('InProduce.DialogSkillCardUseConfirm.ButtonConfirm').find(image)
    return None


def communication_frame(host, image, *, retry_only=False):
    """Supply the communication handler with Maa's dialog and OCR coordinates."""
    from agent.production.runtime import interrupts as runtime_interrupts

    empty = SimpleNamespace(img=image, has_dialog=False, boxes=(), texts=(), dialog=None)
    header = battle_dialog_header(image) if getattr(image, 'size', 0) else None
    if header is None:
        return empty
    top, bottom = header
    from agent.production.loop import comm_error as comm
    from agent.production.vision import ocr
    texts = []
    title_y = None
    # A lower orange band can resemble a second dialog on the loading screen.
    # Keep the actual title and button in the frame Hiro checks.
    for row in host.ocr(image):
        x, y, w, h = row.box
        rect = ocr.Box(x, y, x + w, y + h)
        text = compact_ocr_text(row.text)
        if any(hint in text for hint in (*comm.TITLE_HINTS, '通信中にエラー', '网络错误', '通信错误')):
            text = '通信エラー'
            if top <= rect.center.y <= bottom:
                title_y = rect.center.y
        elif text in ('重试', '重試'):
            text = comm.RETRY
        texts.append(ocr.Text(text.translate(ocr._SIMPLIFIED), rect, row.score))
    if title_y is None:
        title_y = runtime_interrupts._comm_title_y(SimpleNamespace(img=image, texts=texts))
    if title_y is None:
        return empty
    boxes = [(row.text, row.conf, tuple(row.rect)) for row in texts if row.rect.center.y >= title_y]
    current = comm.comm_error(boxes)
    if current is None or (retry_only and current['kind'] != 'retry'):
        return empty
    return SimpleNamespace(img=image, has_dialog=True, boxes=boxes, texts=texts,
                           dialog=dict(kind='comm_error', title='通信エラー', y=title_y))


class ExamCommunication:
    def __init__(self, *, capture, ocr, tap, retry_only=False):
        self.ocr, self.retry_only = ocr, retry_only
        self.runtime = SimpleNamespace(screen=SimpleNamespace(shot=lambda: self.frame(capture())),
            device=SimpleNamespace(tap=tap), clock=time.monotonic, sleep=time.sleep, session=None)

    def frame(self, image):
        return communication_frame(self, image, retry_only=self.retry_only)

    def recover(self, image):
        from agent.production.runtime import interrupts as runtime_interrupts

        frame = self.frame(image)
        return runtime_interrupts.comm(frame, self.runtime) if frame.has_dialog else None


def recover_communication(host, image):
    recovery = getattr(host, '_exam_communication', None)
    if recovery is None:
        # Some callers do not expose OCR unless an interrupt is actually visible.
        recovery = host._exam_communication = ExamCommunication(capture=host.capture,
            ocr=lambda frame, **kwargs: host.ocr(frame, **kwargs),
            tap=lambda x, y: host.click((x, y), purpose='hiro-network-retry'))
    detail = recovery.recover(image)
    if detail is None:
        return False
    host.log(dict(event='hiro_communication', detail=detail))
    return True


class MaaExam:
    tracker = None

    def __init__(self, exam, host, box, legal):
        self.host, self.box, self.legal = host, box, legal
        self.label = getattr(host, "label", "")
        self.last_observation = None
        self.frame = None
        self.feedback = None
        self.settlement = None
        self.action_taps = 0
        self.no_effect = False
        self.waiting_since = None
        self.action_applied = False
        self.executing = False
        self.last_job = None
        self.end_turn_job = None
        self.reconciling = False
        self.card_target = None
        self.card_rejected = False
        self.resumed_panel = None
        self.dialog_confirmation_sent = False
        self.drink_use_sent = False
        self.stalled_scene = None
        self.stalled_recovery = None
        self.stalled_attempts = []
        self.stalled_until = None

    def restore_panel(self, saved):
        self.resumed_panel = saved['pending']
        self.last_job = self.resumed_panel['taps'][-1]['job']
        self.action_taps = len(self.resumed_panel['taps'])
        self.dialog_confirmation_sent = any(t['phase'] == 'dialog-confirm' for t in self.resumed_panel['taps'])
        self.drink_use_sent = any(t['phase'] == 'drink-use' for t in self.resumed_panel['taps'])
        action = self.box.pending_action
        if action.kind is ActionKind.END_TURN:
            self.end_turn_job = next((tap['job'] for tap in self.resumed_panel['taps']
                                      if tap['phase'] == 'primary'), None)
        if action.kind is ActionKind.PLAY_CARD:
            target = self.resumed_panel.get('card_target')
            self.card_target = tuple(target if target is not None else saved['boxes'][action.source_slot])
            if self.resumed_panel['confirmed']:
                self.host.card_confirmation = ExamCardConfirmation(self.card_target, time.monotonic())
        self.feedback = self.host.action_feedback(self.box.request, action, shared_ui=True)
        self.waiting_since = time.monotonic()

    def selects(self, image):
        read = getattr(self.host, 'read_hand_strip', None)
        marks, _ = read_exam_select_markers(self.host.context, image, read_strip=read)
        return tuple((x + w // 2, y + h // 2) for x, y, w, h in marks)

    def communication(self, image):
        return recover_communication(self.host, image)

    def recognize(self, image):
        if self.frame is not None and self.frame.img is image:
            return self.frame
        self.frame = self.recognized_frame(image, self.host.observe_live(image))
        return self.frame

    def recognized_frame(self, image, screen):
        hud = screen.observation if screen is not None else None
        return MaaExamFrame(image, screen, hud)

    def signature(self, image):
        screen = self.frame.screen if self.frame is not None and self.frame.img is image else None
        return self.host.read_progress_signature(image, screen=screen)

    def confirm(self, rect):
        if getattr(self.host, 'algorithm', None) == 'gakumas-engine':
            self.host.native_session.confirm_engine_card(
                self.box.request, self.box.pending_action, confirmed_tower_job(self.last_job),
                self.host.live_screen.observation, self.host.frame_id)
        self.waiting_since = time.monotonic()
        self.host.card_confirmation = ExamCardConfirmation(rect, self.waiting_since)
        if self._tracks_dispatch():
            self.host.record_card_confirmation(self.last_job)
        self.feedback = self.host.action_feedback(self.box.request, self.box.pending_action, shared_ui=True)

    def pending_tower_creation(self):
        return (getattr(self.host, 'algorithm', None) == 'gakumas-engine'
                and self.host.native_session.creation_receipt is not None)

    def tap(self, x, y, *, phase=None, revalidate=None):
        if phase == 'auxiliary':
            click = self.host.click
            params = {'revalidate': revalidate} if getattr(click, 'maa_tap_checked', False) is True else {}
            result = click((int(x), int(y)), purpose='exam-auxiliary', **params)
            return None if result is _TARGET_MOVED else checked_job(result)
        if phase is None:
            phase = {ActionKind.PLAY_CARD: 'card-open', ActionKind.USE_DRINK: 'drink-open',
                     ActionKind.END_TURN: 'primary'}[self.box.pending_action.kind]
        return self.last_job if self.submit_tap((x, y), phase) is not None else None

    def _same_target(self, image, point, phase):
        """Only called if the permission/fee check actually replaced the dispatch image."""
        action = self.box.pending_action
        turns = self.box.request.state.turns_remaining
        if phase in ('primary', 'card-open', 'drink-open', 'card-confirm', *SELECT_RECOVERY) and resolve_overlay(
                self.host, image, kind=action.kind) is not None:
            return False
        if phase == 'primary':
            return covers_point(self.host.current_skip(image, turns), point)
        if phase == 'drink-open':
            return covers_drink_point(self.host.current_drink_target(image, action, turns), point)
        if phase == 'card-open':
            target = self.host.current_card_target(image, self.host.live_screen, action.source_slot)
            if not target:
                return False
            x, y, w, h = hiro_hand_click_box(image, target[2])
            return x <= point[0] < x + w and y <= point[1] < y + h
        if phase in SELECT_RECOVERY:
            # The port checks the same SELECT and hand, even for the stage
            # point used to deselect after two ineffective retaps.
            return self.host.remaining_turns(image) in (None, turns)
        if phase == 'card-confirm':
            now = self.host.remaining_turns(image)
            return now in (None, turns) and selected_target(self.selects(image), point[0])
        hit = resolve_overlay(self.host, image, kind=action.kind, restoring=True)
        return bool(hit and hit.phase == phase and hit.covers(point))

    def _tracks_dispatch(self):
        return (getattr(self.host, 'position_path', None) is not None
                or getattr(self.host, '_tower_result_cache', None) is not None
                and (getattr(self.host, '_saved_exam_frame', None) is not None
                     or getattr(self.host, 'pending_record', None) is not None))

    def submit_tap(self, point, phase, *, same_hand=None):
        """Bind a physical target immediately before its one controller operation."""
        if phase in SELECT_RECOVERY and same_hand is None:
            return None
        action, request = self.box.pending_action, self.box.request
        point = tuple(map(int, point))
        if phase == 'primary' and action.kind is ActionKind.END_TURN:
            target = self.host.current_skip(self.host.image, request.state.turns_remaining)
            if target is None:
                return None
            x, y, w, h = target
            point = x + w // 2, y + h // 2
        if phase == 'drink-open' and getattr(self.host, 'current_drink_target', None) is not None:
            point = self.host.current_drink_target(self.host.image, action, request.state.turns_remaining)
            if point is None:
                return None
        record = self._tracks_dispatch()
        if record:
            self.host.dispatched_exam_action = action
            self.host.exam_tap_phase = phase
            self.host.dispatched_card_target = self.card_target
        prior, self.last_job = self.last_job, None
        try:
            click = self.host.click
            if getattr(click, 'maa_tap_checked', False) is True:
                result = click(point, purpose='hiro-exam',
                               revalidate=lambda fresh: self._same_target(fresh, point, phase)
                               and (same_hand is None or same_hand(fresh)))
                if result is _TARGET_MOVED:
                    self.last_job = prior
                    return None
            else:
                result = click(point, purpose='hiro-exam')
            # A controller may leave the job ID unknown. Retain the outstanding
            # attempt for observation, but never treat it as a confirmed input.
            job = None if result is None and getattr(self.host, 'algorithm', None) != 'gakumas-engine' else confirmed_tower_job(result)
            if job == prior and getattr(self.host, 'algorithm', None) == 'gakumas-engine':
                raise ValueError('idol_road_native_receipt_mismatch')
            self.last_job = job
            self.action_taps += 1
            if phase == 'primary':
                self.end_turn_job = job
            if phase == 'dialog-confirm':
                self.dialog_confirmation_sent = True
            if phase == 'drink-use':
                self.drink_use_sent = True
                if getattr(self.host, 'native_session', None) is not None:
                    self.host.native_session.confirmed_drink = request.snapshot_id, action
            if (mark := getattr(self.box, 'mark_dispatched', None)) is not None:
                details = dict(job=job, phase=phase) if getattr(self.box, 'lifecycle', None) is not None else {}
                mark(request, action, confirmed=job is not None and phase not in ('card-open', 'drink-open'), **details)
            emit(self, 'sent', request, action, job)
        finally:
            if record:
                self.host.dispatched_exam_action = None
                self.host.exam_tap_phase = None
                self.host.dispatched_card_target = None
        return point

    def dispatched_effect_pending(self):
        action = self.box.pending_action
        if action is None or not self.action_taps:
            return False
        return (self.dialog_confirmation_sent or self.drink_use_sent or self.end_turn_job is not None
                or self.host.card_confirmation is not None
                or (self.resumed_panel is not None and bool(self.resumed_panel['confirmed']
                    or self.resumed_panel.get('choices') or self.resumed_panel.get('choice_progress'))))

    @staticmethod
    def _recovery_scene(hud):
        return (hud.turns, hud.attribute, hud.score, hud.stamina, hud.genki, hud.hand,
                hud.drinks, hud.playable, hud.end_available)

    @staticmethod
    def _recovery_facts(hud):
        visible = {('hud', key, value) for key, value in hud.statuses}
        typed = {('slot', row.effect_type, row.card_id, row.value, row.unit, row.turns, row.debuff)
                 for row in hud.status_slots if isinstance(row, VisibleStatus) and not row.faint
                 and not row.alternatives and (row.effect_type or row.card_id)
                 and (row.value is not None or row.turns is not None)}
        grades = {('grade', slot, hud.hand[slot]) for slot in hud.explicit_upgrade_slots - hud.estimated_upgrade_slots
                  if 0 <= slot < len(hud.hand)}
        return visible | typed | grades

    @staticmethod
    def _recovery_interstitial(image):
        return (battle_dialog_header(image) is not None or battle_choice_buttons(image) is not None
                or skill_card_confirm_button(image) is not None)

    def _stable_recovery_scene(self, frame, receipt):
        if (frame.screen is None or self.host.live_screen is None
                or self._recovery_interstitial(frame.img)):
            self.stalled_scene = None
            return None
        hud = frame.screen.observation
        scene = self._recovery_scene(hud)
        previous = self.host.live_screen.observation
        baseline = self._recovery_scene(previous)
        facts = self._recovery_facts(hud)
        old_facts = self._recovery_facts(previous)
        if hud.frame_id == previous.frame_id or scene == baseline and not facts - old_facts:
            self.stalled_scene = None
            return None
        signature = receipt, scene
        prior = self.stalled_scene
        self.stalled_scene = signature, hud.frame_id, facts
        if prior is None or prior[0] != signature or prior[1] == hud.frame_id:
            return None
        corroborated = facts & prior[2]
        if scene == baseline and not corroborated - old_facts:
            return None
        return scene, corroborated

    def observe(self, image, *, allow_miss=False, recover_stalled=False, recovery_evidence=None):
        request, action = self.box.request, self.box.pending_action
        if action is None:
            return True
        self.action_applied = False
        fresh = self.recognize(image).screen
        observed = None
        unconfirmed = (self.action_taps and action.kind is ActionKind.PLAY_CARD
                       and self.host.card_confirmation is None)
        if self.action_taps:
            if self.feedback is not None:
                if unconfirmed and self.dialog_confirmation_sent:
                    # A skill-use dialog can accept the card without a SELECT tap.
                    observed = self.feedback.read(image, confirmed_dialog=True)
                else:
                    observed = self.feedback.read(image)
        elif fresh is not None:
            observed = self.host.reobserve_pending(image, request, action)
        if observed is None and fresh is not None and recover_stalled:
            recover = getattr(self.host, 'recover_stalled_exam_action', None)
            receipt = request.snapshot_id, action
            same_receipt = self.stalled_recovery is not None and self.stalled_recovery[0] == receipt
            if not same_receipt:
                self.stalled_attempts = []
            new_evidence = recovery_evidence is not None and all(
                scene != recovery_evidence[0] or recovery_evidence[1] - facts
                for scene, facts in self.stalled_attempts)
            if recover is not None and (not same_receipt or len(self.stalled_attempts) == 1 and new_evidence):
                self.stalled_recovery = receipt, fresh.observation.frame_id
                if recovery_evidence is None:
                    hud = fresh.observation
                    recovery_evidence = self._recovery_scene(hud), self._recovery_facts(hud)
                self.stalled_attempts.append(recovery_evidence)
                self.stalled_scene = None
                observed = recover(request, action, fresh)
                self.stalled_until = time.monotonic() + timing.EFFECT_WAIT if observed is None else None
        if isinstance(observed, ExamResult):
            details = (dict(rank=observed.rank, failed=observed.failed)
                       if getattr(self.box, 'lifecycle', None) is not None else {})
            if observed.terminal_step is None:
                self.box.finish_on_observed_result(request.state, action, observed.score, **details)
            else:
                self.box.observe_transition(request.state, action, observed.terminal_step)
                self.box.record_final_score(observed.score, **details)
            self.settlement = ExamSettlement(observed.rank, self.box.final_score, self.box.request.state.score,
                                             failed=observed.failed)
            emit(self, 'accepted', request, action)
        elif isinstance(observed, ExamReobserved):
            self.box.reobserve_unsubmitted(request, action, observed.request)
        elif observed is not None:
            try:
                self.box.observe_transition(request.state, action, observed)
            except Exception:
                # Only a rule-accepted successor can replace the pending snapshot.
                # A strategy failure must not turn that transition into another tap.
                if (getattr(self.box, 'lifecycle', None) is not None and self.box.pending_action is None
                        and self.box.request.snapshot_id == observed.request.snapshot_id):
                    self.host.save_committed_exam(self.box.request, self.host.live_screen.observation)
                raise
            self.action_applied = True
            emit(self, 'accepted', request, action)
        elif fresh:
            if self.dispatched_effect_pending() or self.pending_tower_creation():
                return False
            if unconfirmed and getattr(self.host, 'native_session', None) is not None:
                from .hand import changed_under_hand

                if changed_under_hand(self.host.live_screen.observation, fresh.observation):
                    # The old timeout path ignores score. Let the hand check
                    # distinguish a late score from a possible same-name draw.
                    return False
            # Hiro returns to its exam loop after a first tap without SELECT.
            # The fresh position can clear this intent without another effect wait.
            if self.action_taps and not allow_miss:
                return False
            if self.action_taps and not (unconfirmed or self.no_effect) and (
                    self.waiting_since is None
                    or time.monotonic() - self.waiting_since < timing.EFFECT_WAIT):
                return False
            if self.host.same_live(fresh, self.host.live_screen):
                self.box.discard_unsubmitted(request, action, observed_no_effect=True)
                self.host.live_screen = fresh
            else:
                if not self.action_taps or (observed := self.host.reobserve_no_effect(
                        request, action, fresh, unconfirmed_image=image if unconfirmed else None)) is None:
                    return False
                self.box.reobserve_unsubmitted(request, action, observed.request)
        else:
            return False
        if self.settlement is None:
            sync_audition_rates(self.host, self.host.live_screen, box=self.box)
        self.reset_after_feedback()
        return True

    def reset_after_feedback(self):
        self.feedback, self.action_taps = None, 0
        self.reconciling = False
        self.no_effect = False
        self.waiting_since = None
        self.card_target = None
        self.card_rejected = False
        self.host.card_confirmation = None
        self.resumed_panel = None
        self.dialog_confirmation_sent = False
        self.drink_use_sent = False
        self.end_turn_job = None
        self.stalled_scene = self.stalled_recovery = self.stalled_until = None
        self.stalled_attempts = []

    def _stop_unreconciled(self):
        self.host.log(dict(event='hiro_exam_dispatched_action_unreconciled', job=self.last_job,
                           snapshot_id=self.box.request.snapshot_id, action=token_for(self.box.pending_action)))
        raise ExamNoProgress('hiro_exam_dispatched_action_unreconciled')

    def ended(self, image):
        if self.settlement is not None:
            return True
        lesson_ended = getattr(self.host, 'lesson_ended', None)
        lesson_finished = lesson_ended(image) if lesson_ended is not None else False
        if not lesson_finished and not self.host.result_page_ready(image):
            return False
        action = self.box.pending_action
        dispatched = action is not None and self.action_taps > 0
        if dispatched and self.observe(image) and self.settlement is not None:
            return True
        result = None if dispatched else self.host.read_result_page(image)
        if result is None and action is not None:
            read = getattr(self.host, 'read_unscored_failure', None)
            result = read(image) if read is not None else None
        # Some lessons and auditions transition after their last action has
        # already been reconciled. Read the displayed result without a retry.
        if result is None:
            if lesson_finished:
                # Hiro confirmed that the lesson scene ended. An unread
                # gain does not settle a pending action or fabricate a score.
                self.settlement = ExamSettlement(None, None, self.box.request.state.score)
                return True
            return False
        state = self.box.request.state
        if result.get('failed') and result['score'] is None:
            self.settlement = ExamSettlement(result['rank'], None, state.score, failed=True)
            return True
        if dispatched:
            return False
        if result['score'] is not None:
            if action is not None:
                # The game ended between decision and dispatch. Close the exam without crediting this action.
                self.box.discard_unsubmitted(self.box.request, action)
            details = (dict(rank=result.get('rank'), failed=result.get('failed', False))
                       if getattr(self.box, 'lifecycle', None) is not None else {})
            self.box.record_final_score(result['score'], observed_result=True, **details)
        self.settlement = ExamSettlement(result['rank'], result['score'], state.score, failed=result.get('failed', False))
        return True

    def reconcile(self, frame, *, allow_miss):
        action = self.box.pending_action
        prior_recovery = self.stalled_recovery
        attempted, attempted_frame = prior_recovery or (None, None)
        evidence = None
        receipt = None
        if (action is not None and action.kind is ActionKind.PLAY_CARD and self.dispatched_effect_pending()
                and self.host.card_confirmation is not None and self.waiting_since is not None
                and time.monotonic() - self.waiting_since >= timing.EFFECT_WAIT
                and getattr(self.host, 'recover_stalled_exam_action', None) is not None):
            receipt = self.box.request.snapshot_id, action
            if (frame.screen is not None and frame.screen.observation.frame_id != attempted_frame
                    and (receipt != attempted or self.stalled_until is not None
                         and time.monotonic() <= self.stalled_until and len(self.stalled_attempts) == 1)):
                evidence = self._stable_recovery_scene(frame, receipt)
        self.reconciling = frame.screen is not None and not self.observe(
            frame.img, allow_miss=allow_miss, recover_stalled=evidence is not None, recovery_evidence=evidence)
        if self.reconciling and self.stalled_recovery != prior_recovery:
            # Inspection can change the active panel and capture fresh frames.
            # A completed observation has already consumed the pending action.
            return False
        elif (self.reconciling and receipt is not None and receipt == attempted and self.stalled_until is not None
               and time.monotonic() >= self.stalled_until and frame.screen.observation.frame_id != attempted_frame
              and not self._recovery_interstitial(frame.img)):
            self._stop_unreconciled()
        return not self.reconciling

    def read(self, frame, memory):
        self.last_observation = None
        if frame.screen is None or self.box.pending_action is not None or self.settlement is not None:
            return None, 'maa_observation_pending'
        request = self.box.request
        if request.decision_kind is not DecisionKind.LIVE:
            return None, 'maa_choice_pending'
        request = self.refresh_live(frame, idle=True)
        if request is None:
            return None, 'maa_idle_position_not_aligned'
        accepted_rate = sync_audition_rates(self.host, frame.screen, box=self.box, memory=memory)
        request = self.box.request
        # Use the physical bottle slot as part of the identity Hiro maps.
        native = getattr(self.host, 'native_rules', None)
        drink_ids = native.drink_forms if native is not None else {}
        drinks = [SimpleNamespace(slot=slot, drink_id=drink_ids.get(cid), name=cid, binding=f'{slot}:{cid}')
                  for slot, cid in request.drink_slots]
        candidates = {key: action for action in self.legal(request)
                      if (key := token_for(action)) is not None and key not in memory.blocked}
        save_position = getattr(self.host, 'save_committed_exam', None)
        if save_position is not None:
            save_position(request, frame.screen.observation)
        if not candidates:
            return None, 'maa_no_legal_visible_action'
        hud = frame.screen.observation
        if getattr(self, 'session', None) is not None:
            sink = getattr(getattr(self.session, 'trace', None), 'save', None)
            raw_score = hud.score if hud.rejected_score is None else hud.rejected_score
            fields = session_fields(frame.screen)
            if accepted_rate is not None:
                # ready=True bypasses the scene adapter. Use the session's attribute and units.
                key, rate = accepted_rate
                fields.update(attr=key, multiplier_pct=rate // 10, multiplier_permil=rate)
            observation = self.session.observe(scene='HIF_EXAM', img=frame.img, ready=True,
                save_frame=getattr(sink, 'screenshots_enabled', False), fields={
                **fields,
                'remaining_turns': hud.turns, 'hp': hud.stamina, 'genki': hud.genki,
                # Session keeps the OCR evidence and gates it in reduce_checked.
                'score': raw_score,
                'hand': [{'slot': slot, 'card_id': cid, 'available': slot in hud.playable}
                         for slot, cid in enumerate(hud.hand)],
                'estimated_upgrade_slots': sorted(hud.estimated_upgrade_slots),
                'drinks': [{'slot': slot, 'drink_id': drink_ids.get(cid)} for slot, cid in hud.drinks],
            })
            self.last_observation = observation
            if path := getattr(observation, 'screenshot', None):
                self.host.log(dict(event='hiro_exam_frame_evidence', frame_id=hud.frame_id,
                                   screenshot=path, previous_job=self.last_job, raw_score=raw_score,
                                   strategy_score=request.state.score))
        return SimpleNamespace(drinks=drinks, candidates=candidates), 'screen'

    def refresh_live(self, frame, *, idle):
        screen = frame.screen
        request = self.box.request
        same = self.host.same_live(screen, self.host.live_screen)
        rebind = (same and getattr(self.host, 'native_session', None) is not None
                  and screen.observation.frame_id != request.snapshot_id)
        if rebind and self.box.pending_action is not None:
            return None
        if getattr(self.host, 'algorithm', None) == 'gakumas-engine':
            # The engine records both the policy snapshot and the visible dispatch hand.
            # No preflight frame may prove that a random card appeared afterwards.
            previous = self.host.live_screen.observation
            current = screen.observation
            self.host.native_session.creation_preflight.update(
                (request.snapshot_id, previous.frame_id, current.frame_id))
            if rebind and idle and replace(current, frame_id=previous.frame_id) == previous:
                # Keep the original request only for an exact (including slots and grades) re-read.
                rebind = False
        if rebind or (idle and not same):
            # A native receipt must identify the same frame as the policy's
            # decision, even when an animation left its visible state intact.
            observed = self.host.reobserve_visible(frame.img, request, screen)
            if observed is None:
                return None
            current, corrected = observed
            self.box.reobserve_idle(current)
            self.host.accept_live_screen(corrected, current)
        elif same:
            self.host.live_screen = screen
        if self.host.live_screen != screen:
            # The same image can be reconciled using the known card forms.
            updated = self.recognized_frame(frame.img, self.host.live_screen)
            frame.screen, frame.remaining = updated.screen, updated.remaining
        self.card_rejected = False
        return self.box.request

    def not_executed(self, key, why):
        """Release Hiro's rejected intent before its next observation."""
        action = self.box.pending_action
        if (action is None or token_for(action) != key or self.action_taps or self.resumed_panel is not None
                or self.dialog_confirmation_sent or self.drink_use_sent):
            return
        self.box.discard_unsubmitted(self.box.request, action)
        emit(self, 'reread', self.box.request)
        self.card_rejected = action.kind is ActionKind.PLAY_CARD
        self.host.log(dict(event='hiro_maa_unsubmitted_action_discarded', action=key, reason=why))


class MaaExamFrame:
    def __init__(self, image, screen, hud):
        self.img, self.screen = image, screen
        self.remaining = hud.turns if hud else None


def _settled_exam_frame(screenshot):
    from agent.production.produce import hif as produce_hif
    from agent.production.produce import ops as produce_ops

    settle = produce_hif.EXAM_END_SETTLE
    return produce_ops.wait_stable(shoot=screenshot, timeout=settle).img


def _drive_exam(port):
    """Keep hand-back compatible with the surrounding cultivation and tower routes."""
    try:
        try:
            result = ExamLoop(port).run()
        except ReturnToRoute as reason:
            from agent.production.loop import errors
            emit(getattr(port, 'bridge', port), 'stop', reason.reason)
            if reason.reason == 'exam_stall':
                count = port.journal.stalled()
                port.log_record('exam_stalled', attempts=count, remaining=port.memory.last_remaining)
                if count >= 2:
                    raise errors.ResumeBlocked(f'[{port.label}] 考试连续 {count} 次没有进展') from reason
                raise errors.HandBack(f'[{port.label}] 考试没有进展', kind='exam_stall', limit=5) from reason
            port.log_record('exam_left', reason=reason.reason, page=reason.page)
            raise errors.HandBack(f'[{port.label}] {reason.page or reason.reason}',
                                  kind=reason.reason, category=reason.category) from reason
        return result
    finally:
        port.finish()


def run_maa_exam(host, box, legal, *, label, session=None, formation_max_stamina=None):
    """Run a receipt-bound policy through Live Core, including in-place recovery."""
    bridge = MaaExam(None, host, box, legal)
    bridge.label = label
    if (saved := getattr(host, 'resume_panel', None)) is not None:
        bridge.restore_panel(saved)
        host.resume_panel = None
    classify = _exam_classifier(label, getattr(host, 'exam_classifier', None))
    with (maa_vision(host.ocr), _guard_exam_clicks(host, label),
          observe_exam(bridge, label, session)):
        port = NativePort(bridge, label, classify, session, max_stamina=formation_max_stamina)
        return _drive_exam(port)


def run_maa_screen_exam(host, read_result, *, label, retry=False, session=None, capture=None, classify=None,
                        policy='hiro-screen', opening_drinks=False):
    """Use the same controller and loop even with no complete deck or engine state."""
    from agent.production.runtime import guard as runtime_guard

    from .device import MaaDevice, _MaaTapScreen
    from .screen import ScreenReader

    untracked_exam(host, label)

    def authorize():
        if not host._authorized():
            raise ValueError('the active Maa input endpoint changed')

    device = MaaDevice(host.context if capture is not None else host.base, authorize, log=host.log, capture=capture)
    from agent.production.runtime import frame as frames
    screen = frames.Screen(device, time.monotonic)
    checks = _MaaTapScreen(screen, device)
    check_tap = runtime_guard.check_tap
    words = _exam_dialog_words(label)

    def guard(image, point):
        source = device.frame
        if source is None or source.logical is not image:
            raise ExamNoProgress('maa_exam_frame_changed')
        age = max(0., time.perf_counter() - source.captured_at)
        screen.frame = frames.Frame(image, time.monotonic() - age)
        check_tap(checks, *point, words)
        return screen.frame.img

    with maa_vision(host.ocr):
        if retry:
            host.enter_same_formation_retry()
        reader = ScreenReader(host, policy=policy, opening_drinks=opening_drinks)
        port = ScreenPort(host, label, _exam_classifier(label, classify), session, reader,
                          device, read_result, guard=guard, communication=recover_communication, source=policy,
                          retry=retry)
        return _drive_exam(port)
