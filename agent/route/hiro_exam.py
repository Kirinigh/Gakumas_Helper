"""Hand the active cultivation route and its original Maa task to Live Core."""

import os
import json
from contextlib import contextmanager
from dataclasses import replace

from agent.production.loop.errors import HandBack, ResumeBlocked
from agent.production.runtime.frame import Frame
from agent.live_decision.live_core.cultivation import run_screen, update_exam_entry

from .battle_policy import CHINAI_PROFILE


def _bind_combat_deck_review(battle, runtime):
    from .hiro_exam_deck import review_combat_deck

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
    from agent.live_decision.hiro_maa_exam import maa_exam_session
    from agent.live_decision.hiro_maa_device import HiroMaaDevice, hiro_maa_route
    from agent.live_decision.live_core.timing import schedule_scope
    from agent.live_decision.cultivation_maa_exam import _MODES

    def authorize():
        if not battle._authorized():
            raise ValueError('the active Maa input endpoint changed')

    device = HiroMaaDevice(battle.base, authorize, log=log)
    with (schedule_scope(), maa_exam_session(log) as session,
          hiro_maa_route(device, battle.ocr, session=session) as rt):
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


def play_cultivation_exam(context, entry, algorithm, *, log, battle_type=None, transaction=None,
                          retry_hajime_opening=False, resume_audition_schedule=None):
    from custom.action.produce import _open_idol_road_maa
    from custom.action.live_decision import _ocr_live_score, _locate_live_self_rank

    from agent.live_decision.cultivation_maa_exam import _MODES, _HAJIME_MODES, CultivationMaaExam

    def read_score(ctx, image):
        result = _ocr_live_score(ctx, image, _locate_live_self_rank(ctx, image))
        return result.get('value') if result.get('accepted') else None

    handed_back_label = None

    def play(rt, label, session, ended):
        nonlocal handed_back_label
        exam_entry = update_exam_entry(entry, label, session)
        position_path = getattr(getattr(session, 'trace', None), 'native_position', None)
        resume_exam = getattr(rt, 'gkh_resume_exam', False) or label == handed_back_label
        handed_back_label = None
        recommended = algorithm == 'recommended'
        resume_opening = (resume_exam and not recommended and retry_hajime_opening and transaction is None
                          and (position_path is None or not position_path.is_file()))
        if resume_opening:
            if exam_entry.produce not in _HAJIME_MODES:
                raise ResumeBlocked('cultivation_hajime_resume_opening_unverified')
            exam_entry = _hajime_audition_resume_entry(exam_entry, label, session)

        def factory(ctx, verify, *, log, client_size):
            if battle_type is not None and not label.startswith('lesson-'):
                return battle_type(ctx, verify, log=log, entry=exam_entry, algorithm=algorithm,
                                   client_size=client_size, score_reader=read_score, label=label, session=session)
            battle = CultivationMaaExam(ctx, verify, log=log, entry=exam_entry, algorithm=algorithm,
                                        client_size=client_size, score_reader=read_score)
            battle.label, battle.session = label, session
            battle.resume_audition_schedule = resume_audition_schedule
            return battle

        battle, _ = _open_idol_road_maa(context, log, factory=factory, require_calibrated_size=transaction is not None)
        battle.hiro_classify = getattr(rt, 'classify', None)
        if label.startswith('hajime-lesson'):
            battle.hiro_lesson_ended = ended

            def inspect_lesson_hand_growth(plan_type, target):
                from .hiro_exam_deck import review_combat_deck

                return review_combat_deck(rt, plan_type, opening_seen=battle.opening_skip_visible,
                                          inspect_hand_growth=target)

            battle.inspect_lesson_hand_growth = inspect_lesson_hand_growth
        screen_resume = resume_exam and transaction is None and not resume_opening
        if resume_opening:
            battle.require_unplayed_hajime_opening = True
        if not recommended and exam_entry.produce in _MODES:
            _bind_combat_deck_review(battle, rt)
        # Only the native battle bridge and HIF transaction own their retry.
        # Recover the opening, the screen policy and a resumed screen in this runtime.
        def handle_retry():
            return transaction is None and (recommended or screen_resume or getattr(battle, 'native_session', None) is None)

        battle.capture_exam = lambda capture: _during_exam_capture(rt, capture, handle_retry=handle_retry)()
        try:
            discard_idle = False
            if (transaction is not None and position_path is not None and position_path.is_file()
                    and _pending_native_input(json.loads(position_path.read_bytes()), label, exam_entry)):
                raise ResumeBlocked('cultivation_exam_pending_receipt_unresolved')
            if position_path is not None and transaction is None:
                if not recommended:
                    battle.position_path = position_path
                    battle.position_owner = session.trace.produce_run_id
                if screen_resume and not recommended and battle.restore_committed_exam(label):
                    screen_resume = False
                    # Prefer this task chain's own verified native receipt to
                    # an explicit older deck-review recovery.
                    if getattr(battle, 'recovered_position', None) is not None:
                        battle.recovered_position = None
                elif screen_resume and not recommended and retry_hajime_opening:
                    raise ResumeBlocked('cultivation_hajime_resume_opening_unverified')
                elif position_path.is_file():
                    saved = json.loads(position_path.read_bytes())
                    if not isinstance(saved, dict) or saved.get('pending') is not None:
                        raise ResumeBlocked('cultivation_exam_pending_receipt_unresolved')
                    # Keep the idle checkpoint if the selected policy cannot resume.
                    discard_idle = getattr(battle, 'recovered_position', None) is None
            can_resume_opening = getattr(battle, 'can_resume_opening', None)
            if screen_resume and not recommended and transaction is None:
                from agent.live_decision.live_core.memory import ExamJournal

                if ExamJournal.opening_hold(session, label):
                    screen_resume = False
            if screen_resume and not recommended and can_resume_opening is not None:
                screen_resume = not can_resume_opening()
            if screen_resume and not recommended:
                from .chinai77 import current_campaign

                if getattr(current_campaign(), 'package_mode', False) is True:
                    raise ResumeBlocked('未核验策略包考试存档或开局，不能改用画面出牌')
            if screen_resume and not recommended and (label in ('r1', 'r2') or (
                    can_resume_opening is not None and os.environ.get('GKH_HIF_RESUME_CLI') == '1')):
                raise ResumeBlocked(f'HIF {algorithm} opening not confirmed and no native position restored')
            if screen_resume and algorithm == CHINAI_PROFILE:
                from .chinai77 import current_campaign

                # A hybrid campaign may switch its own model and solver.
                # A screen adviser is outside both of those choices.
                if getattr(current_campaign(), 'strict', False):
                    raise ResumeBlocked(f'ChinAI {label}：严格模式缺少同场原生存档，无法切换到画面策略。')
            if discard_idle:
                position_path.unlink(missing_ok=True)
            if transaction is not None:
                from agent.exam_tracker import untracked_exam

                untracked_exam(battle, label)
                result = transaction(rt, label, battle, resume=resume_exam)
            elif screen_resume or recommended:
                result = run_screen(battle, label, session, ended, 'recommended' if recommended else 'hiro-screen')
            else:
                result = battle.run_cultivation(hiro_session=session)
        except HandBack:
            # The route reclassifies and may resume the same exam. Rebind its
            # saved Maa action before choosing again, without forcing the next exam's label.
            if not recommended and transaction is None and position_path is not None and position_path.is_file():
                handed_back_label = session.state.exam_session.label or label
            raise
        except ResumeBlocked:
            raise
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
            # The shared executor can have submitted a click. An ordinary
            # Runtime handler exception would rerun the whole exam.
            raise ResumeBlocked(str(error)) from error
        if result is None:
            raise ResumeBlocked('Maa exam returned without a settlement')
        if position_path is not None and transaction is None:
            position_path.unlink(missing_ok=True)
        if resume_exam:
            rt.gkh_resume_exam = False
        actual = getattr(battle, 'result_exam', None)
        if actual is not None and actual != label:
            # Use the observed qualifier number for retries and advancement.
            session.state.exam_session.label = actual
            log(dict(event='hiro_qualifier_result_label', expected=label, actual=actual))
            label = actual
        log(dict(event='cultivation_exam_result', produce=entry.produce, idol=entry.idol, label=label,
                 rank=result.rank, score=result.score, failed=getattr(result, 'failed', False),
                 algorithm='hiro-screen' if screen_resume and not recommended else algorithm))
        return result

    return play
