"""Hand the active cultivation route and its original Maa task to Live Core."""

import os
import json
from contextlib import contextmanager
from dataclasses import KW_ONLY, field, replace, dataclass
from collections.abc import Callable

from agent.production.loop.errors import HandBack, ResumeBlocked
from agent.production.runtime.frame import Frame
from agent.live_decision.live_core.cultivation import run_screen, update_exam_entry

from .battle_policy import CHINAI_PROFILE


def _bind_combat_deck_review(battle, runtime):
    from .exam_deck import review_combat_deck

    def read(plan_type, *, verify_offhand_forms=None):
        return review_combat_deck(runtime, plan_type, opening_seen=battle.opening_skip_visible,
                                  verify_offhand_forms=verify_offhand_forms)

    battle.review_hajime_deck = read


def _hajime_audition_resume_entry(entry, label, session):
    """Recover audition parameters from this run's last committed route observation."""
    from agent.production.contracts.trace import read_steps

    if label not in ('hajime-mid1', 'hajime-final'):
        raise ResumeBlocked('cultivation_hajime_resume_opening_unverified')
    last = None
    try:
        for step in read_steps(session.trace.dir):
            last = step
    except (OSError, ValueError):
        raise ResumeBlocked('cultivation_hajime_resume_opening_unverified') from None
    # The examination stopped before creating a native decision or recording a battle action.
    if last is None or last.observation.page.area != 'produce' or last.observation.page.name in (
            'EXAM', 'HIF_EXAM', 'HIF_EXAM_RESULT', 'HAJIME_EXAM_RESULT', 'PRODUCE_END'):
        raise ResumeBlocked('cultivation_hajime_resume_opening_unverified')
    produce = (last.state_after or last.state).produce or {}
    params = tuple((produce.get('params') or {}).get(attr) for attr in ('Vo', 'Da', 'Vi'))
    stamina = produce.get('max_stamina')
    if (produce.get('mode') != entry.produce or produce.get('idol_card_id', entry.idol) != entry.idol
            or any(type(value) is not int or value <= 0 for value in (*params, stamina))):
        raise ResumeBlocked('cultivation_hajime_resume_opening_unverified')
    session.state.produce = {**(session.state.produce or {}), 'params': produce['params'], 'max_stamina': stamina}
    return replace(entry, parameters=params, max_stamina=stamina)


def recover_cultivation_title(rt):
    """Share the segment's date-change budget with in-exam recovery."""
    from agent.production.runtime import play

    if rt.session.recoveries.get('date_change', 0) >= play.MAX_DATE_CHANGES:
        raise ResumeBlocked(f'一段里日切换超过 {play.MAX_DATE_CHANGES} 次，停机')
    play.recover_date_change(rt, rt.session)


def recover_exam_interrupt(rt, frame, *, reread_handled=False, handle_retry=False):
    """Resume a title interruption; capture callers also replace consumed dialog frames."""
    if not frame.has_dialog:
        return False
    from agent.production.loop import comm_error, date_change
    from agent.production.runtime import interrupts

    try:
        interrupts.date_changed(frame, rt)
        message = comm_error.comm_error(frame.boxes)
        if message and (handle_retry or message['kind'] != 'retry'):
            handled = interrupts.comm(frame, rt)
            # A changed dialog consumes this frame without resuming a save.
            # Only the capture loop should reread it; the outer exam must not restart.
            return handled is not None and reread_handled
    except date_change.DateChanged:
        from agent.production.devices.active import bound
        from agent.production.runtime.finish import resume_produce

        with bound(rt):
            try:
                recover_cultivation_title(rt)
                resume_produce(rt)
            except date_change.DataLinkBlocked as error:
                raise ResumeBlocked(str(error)) from error
        return True
    return False


def _during_exam_capture(rt, capture, *, handle_retry=False):
    def read():
        image = capture()
        retry = handle_retry() if callable(handle_retry) else handle_retry
        if recover_exam_interrupt(rt, Frame(image, rt.clock()), reread_handled=True, handle_retry=retry):
            return capture()
        return image

    return read


@contextmanager
def standalone_cultivation_exam(battle, log, *, screen=False):
    """Bind a direct Maa exam node to the same-save recovery before its first frame."""
    from agent.live_decision.live_core.device import MaaDevice, maa_route
    from agent.live_decision.live_core.timing import schedule_scope
    from agent.live_decision.live_core.maa_exam import maa_exam_session
    from agent.live_decision.cultivation_maa_exam import _MODES

    def authorize():
        if not battle._authorized():
            raise ValueError('the active Maa input endpoint changed')

    device = MaaDevice(battle.base, authorize, log=log)
    with (schedule_scope(), maa_exam_session(log) as session,
          maa_route(device, battle.ocr, session=session) as rt):
        if not screen and getattr(getattr(battle, 'entry', None), 'produce', None) in _MODES:
            _bind_combat_deck_review(battle, rt)
        yield session, _during_exam_capture(rt, battle.capture,
            handle_retry=lambda: screen or battle.native_session is None)


def _pending_native_input(saved, label, entry):
    # The trace path scopes the run. A resumed Maa task can have a new owner.
    if not isinstance(saved, dict):
        return True
    if saved.get('pending') is None or saved.get('label') not in (None, label):
        return False
    binding = saved.get('binding')
    exam = binding.get('exam') if isinstance(binding, dict) else None
    return not isinstance(exam, dict) or (
        exam.get('produce') in (None, entry.produce) and exam.get('idol') in (None, entry.idol))


def _read_score(ctx, image):
    from custom.action.live_decision import _ocr_live_score, _locate_live_self_rank

    result = _ocr_live_score(ctx, image, _locate_live_self_rank(ctx, image))
    return result.get('value') if result.get('accepted') else None


class _ExamAttempt:
    """One observed entry, from the route's current controller to the real result."""

    def __init__(self, route, rt, label, session, ended):
        from agent.live_decision.cultivation_maa_exam import _HAJIME_MODES

        self.route = route
        self.rt, self.label, self.session, self.ended = rt, label, session, ended
        self.entry = update_exam_entry(route.entry, label, session)
        self.position = getattr(getattr(session, 'trace', None), 'native_position', None)
        self.resuming = getattr(rt, 'gkh_resume_exam', False) or label == route.handed_back_label
        route.handed_back_label = None
        self.recommended = route.algorithm == 'recommended'
        self.resume_opening = (self.resuming and not self.recommended and route.retry_hajime_opening
                               and route.transaction is None and (self.position is None or not self.position.is_file()))
        if self.resume_opening:
            if self.entry.produce not in _HAJIME_MODES:
                raise ResumeBlocked('cultivation_hajime_resume_opening_unverified')
            self.entry = _hajime_audition_resume_entry(self.entry, label, session)
        self.screen_resume = self.resuming and route.transaction is None and not self.resume_opening

    def _factory(self, ctx, verify, *, log, client_size):
        from agent.live_decision.cultivation_maa_exam import CultivationMaaExam

        route = self.route
        options = dict(log=log, entry=self.entry, algorithm=route.algorithm,
                       client_size=client_size, score_reader=_read_score)
        if route.battle_type is not None and not self.label.startswith('lesson-'):
            return route.battle_type(ctx, verify, **options, label=self.label, session=self.session)
        battle = CultivationMaaExam(ctx, verify, **options)
        battle.label, battle.session = self.label, self.session
        battle.resume_audition_schedule = route.resume_audition_schedule
        return battle

    def open(self):
        from agent.live_decision.live_core.device import open_exam_host
        from agent.live_decision.cultivation_maa_exam import _MODES

        battle, _ = open_exam_host(self.route.context, self.route.log, factory=self._factory,
                                   require_calibrated_size=self.route.transaction is not None)
        battle.exam_classifier = getattr(self.rt, 'classify', None)
        if self.label.startswith('hajime-lesson'):
            battle.lesson_ended = self.ended
            battle.inspect_lesson_hand_growth = self._inspect_growth
        if self.resume_opening:
            battle.require_unplayed_hajime_opening = True
        if not self.recommended and self.entry.produce in _MODES:
            _bind_combat_deck_review(battle, self.rt)
        self.battle = battle
        battle.capture_exam = self._capture

    def _inspect_growth(self, plan_type, target):
        from .exam_deck import review_combat_deck

        return review_combat_deck(self.rt, plan_type, opening_seen=self.battle.opening_skip_visible,
                                  inspect_hand_growth=target)

    def _route_handles_retry(self):
        # Native execution and a separate finals transaction own their own retry.
        return self.route.transaction is None and (self.recommended or self.screen_resume
                or getattr(self.battle, 'native_session', None) is None)

    def _capture(self, capture):
        return _during_exam_capture(self.rt, capture, handle_retry=self._route_handles_retry)()

    def _restore(self):
        """Resolve a pending receipt before allowing the policy to see this hand."""
        path = self.position
        if self.route.transaction is not None:
            if path is not None and path.is_file() and _pending_native_input(
                    json.loads(path.read_bytes()), self.label, self.entry):
                raise ResumeBlocked('cultivation_exam_pending_receipt_unresolved')
            return
        discard_idle = False
        if path is not None:
            if not self.recommended:
                self.battle.position_path = path
                self.battle.position_owner = self.session.trace.produce_run_id
            if self.screen_resume and not self.recommended and self.battle.restore_committed_exam(self.label):
                self.screen_resume = False
                # A current native receipt takes precedence over a manual deck review.
                if getattr(self.battle, 'recovered_position', None) is not None:
                    self.battle.recovered_position = None
            elif self.screen_resume and not self.recommended and self.route.retry_hajime_opening:
                raise ResumeBlocked('cultivation_hajime_resume_opening_unverified')
            elif path.is_file():
                saved = json.loads(path.read_bytes())
                if not isinstance(saved, dict) or saved.get('pending') is not None:
                    raise ResumeBlocked('cultivation_exam_pending_receipt_unresolved')
                discard_idle = getattr(self.battle, 'recovered_position', None) is None
        if self.screen_resume and not self.recommended:
            self.screen_resume = self._use_screen_resume()
        # An unsupported route must retain even an idle position.
        if discard_idle:
            path.unlink(missing_ok=True)

    def _use_screen_resume(self):
        from agent.live_decision.live_core.memory import ExamJournal
        from agent.live_decision.high_score.policy_factory import allows_screen_resume

        if ExamJournal.opening_hold(self.session, self.label):
            return False
        can_open = getattr(self.battle, 'can_resume_opening', None)
        if can_open is not None and can_open():
            return False
        algorithm = self.route.algorithm
        if self.label in ('r1', 'r2') or (can_open is not None and os.environ.get('GKH_HIF_RESUME_CLI') == '1'):
            raise ResumeBlocked(f'HIF {algorithm} opening not confirmed and no native position restored')
        if not allows_screen_resume(algorithm):
            raise ResumeBlocked(f'{algorithm} 不支持改用画面策略恢复。')
        if algorithm == CHINAI_PROFILE:
            from .chinai77 import current_campaign

            if getattr(current_campaign(), 'strict', False):
                raise ResumeBlocked(f'ChinAI {self.label}：严格模式缺少同场原生存档，无法切换到画面策略。')
        return True

    @property
    def policy(self):
        return 'hiro-screen' if self.screen_resume and not self.recommended else self.route.algorithm

    def _run(self):
        self._restore()
        if self.route.transaction is not None:
            from agent.exam_tracker import untracked_exam

            untracked_exam(self.battle, self.label)
            return self.route.transaction(self.rt, self.label, self.battle, resume=self.resuming)
        if self.screen_resume or self.recommended:
            return run_screen(self.battle, self.label, self.session, self.ended, self.policy)
        return self.battle.run_cultivation(exam_session=self.session)

    def run(self):
        self.open()
        try:
            result = self._run()
        except HandBack:
            # Bind only the next admission of this same exam.
            if (not self.recommended and self.route.transaction is None and self.position is not None
                    and self.position.is_file()):
                self.route.handed_back_label = self.session.state.exam_session.label or self.label
            raise
        except ResumeBlocked:
            raise
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
            # A click might already have reached Maa. A generic menu retry is unsafe.
            raise ResumeBlocked(str(error)) from error
        if result is None:
            raise ResumeBlocked('Maa exam returned without a settlement')
        if self.position is not None and self.route.transaction is None:
            self.position.unlink(missing_ok=True)
        if self.resuming:
            self.rt.gkh_resume_exam = False
        actual = getattr(self.battle, 'result_exam', None)
        if actual is not None and actual != self.label:
            self.session.state.exam_session.label = actual
            self.route.log(dict(event='hiro_qualifier_result_label', expected=self.label, actual=actual))
            self.label = actual
        self.route.log(dict(event='cultivation_exam_result', produce=self.entry.produce, idol=self.entry.idol,
                            label=self.label, rank=result.rank, score=result.score, failed=getattr(result, 'failed', False),
                            algorithm=self.policy))
        return result


@dataclass(slots=True)
class ExamHandoff:
    """A per-route callable. No mutable class or process-wide recovery state."""

    context: object
    entry: object
    algorithm: str
    _: KW_ONLY
    log: Callable
    battle_type: Callable | None = None
    transaction: Callable | None = None
    retry_hajime_opening: bool = False
    resume_audition_schedule: object = None
    handed_back_label: str | None = field(default=None, init=False)

    def __call__(self, rt, label, session, ended):
        return _ExamAttempt(self, rt, label, session, ended).run()
