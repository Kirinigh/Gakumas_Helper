"""Feed a pinned Hiro cultivation exam into the shared Maa policy host."""

import os
import json
from contextlib import contextmanager
from dataclasses import replace

from agent.live_decision.hiro_runtime import hiro_module, hiro_binding


def _bind_combat_deck_review(battle, runtime):
    from .hiro_exam_deck import review_combat_deck

    def read(plan_type, *, verify_offhand_forms=None):
        return review_combat_deck(runtime, plan_type, opening_seen=battle.opening_skip_visible,
                                  verify_offhand_forms=verify_offhand_forms)

    battle.review_hajime_deck = read


def update_exam_entry(entry, label, session):
    produce = session.state.produce or {}
    stats = produce.get('params') or {}
    parameters = tuple(stats.get(attr) for attr in ('Vo', 'Da', 'Vi'))
    stamina = produce.get('max_stamina')
    phase, _, detail = label.partition('#')
    if phase.startswith('hajime-lesson'):
        attr, kind = hiro_module('runtime.hajime').lesson_kind(phase)
        if attr is None:
            kind = None
        stage = None
    else:
        stage = phase.rsplit('-', 1)[-1]
        kind = None
    return replace(entry,
        parameters=parameters if all(type(value) is int and value > 0 for value in parameters) else entry.parameters,
        max_stamina=stamina if type(stamina) is int and stamina > 0 else entry.max_stamina,
        round_key=stage,
        audition_number=int(detail.removeprefix('audition-')) if detail.startswith('audition-') else None,
        lesson_kind=kind)


def _hajime_audition_resume_entry(entry, label, session):
    """Recover audition parameters from this run's last committed route observation."""
    blocked = hiro_module('runtime.loop').ResumeBlocked
    if label not in ('hajime-mid1', 'hajime-final'):
        raise blocked('cultivation_hajime_resume_opening_unverified')
    last = None
    try:
        for step in hiro_module('contracts.trace').read_steps(session.trace.dir):
            last = step
    except (OSError, ValueError):
        raise blocked('cultivation_hajime_resume_opening_unverified') from None
    # The examination stopped before creating a native decision or recording a battle action.
    if last is None or last.observation.page.area != 'produce' or last.observation.page.name in (
            'EXAM', 'HIF_EXAM', 'HIF_EXAM_RESULT', 'HAJIME_EXAM_RESULT', 'PRODUCE_END'):
        raise blocked('cultivation_hajime_resume_opening_unverified')
    produce = (last.state_after or last.state).produce or {}
    params = tuple((produce.get('params') or {}).get(attr) for attr in ('Vo', 'Da', 'Vi'))
    stamina = produce.get('max_stamina')
    if (produce.get('mode') != entry.produce or produce.get('idol_card_id', entry.idol) != entry.idol
            or any(type(value) is not int or value <= 0 for value in (*params, stamina))):
        raise blocked('cultivation_hajime_resume_opening_unverified')
    session.state.produce = {**(session.state.produce or {}), 'params': produce['params'], 'max_stamina': stamina}
    return replace(entry, parameters=params, max_stamina=stamina)


def recover_cultivation_title(rt):
    """Use Hiro's date-change count for the whole segment, including in-exam recovery."""
    play = hiro_module('runtime.play')
    if rt.session.recoveries.get('date_change', 0) >= play.MAX_DATE_CHANGES:
        raise hiro_module('runtime.loop').ResumeBlocked(f'一段里日切换超过 {play.MAX_DATE_CHANGES} 次，停机')
    play.recover_date_change(rt, rt.session)


def recover_exam_interrupt(rt, frame, *, reread_handled=False, handle_retry=False):
    """Resume a title interruption; capture callers also replace consumed dialog frames."""
    if not frame.has_dialog:
        return False
    interrupts = hiro_module('runtime.interrupts')
    date = hiro_module('loop.date_change').DateChanged
    try:
        interrupts.date_changed(frame, rt)
        message = hiro_module('loop.comm_error').comm_error(frame.boxes)
        if message and (handle_retry or message['kind'] != 'retry'):
            handled = interrupts.comm(frame, rt)
            # A changed dialog consumes this frame without resuming a save.
            # Only the capture loop should reread it; the outer exam must not restart.
            return handled is not None and reread_handled
    except date:
        with hiro_binding(rt):
            try:
                recover_cultivation_title(rt)
                hiro_module('runtime.finish').resume_produce(rt)
            except hiro_module('loop.date_change').DataLinkBlocked as error:
                raise hiro_module('runtime.loop').ResumeBlocked(str(error)) from error
        return True
    return False


def _during_exam_capture(rt, capture, *, handle_retry=False):
    frame_type = hiro_module('runtime.frame').Frame

    def read():
        image = capture()
        retry = handle_retry() if callable(handle_retry) else handle_retry
        if recover_exam_interrupt(rt, frame_type(image, rt.clock()), reread_handled=True, handle_retry=retry):
            return capture()
        return image

    return read


@contextmanager
def standalone_cultivation_exam(battle, log, *, screen=False):
    """Bind a direct Maa exam node to Hiro's same-save recovery before its first frame."""
    from agent.live_decision.hiro_maa_exam import maa_exam_session
    from agent.live_decision.hiro_maa_device import HiroMaaDevice, hiro_maa_route
    from agent.live_decision.cultivation_maa_exam import _HAJIME_MODES

    def authorize():
        if not battle._authorized():
            raise ValueError('the active Maa input endpoint changed')

    device = HiroMaaDevice(battle.base, authorize, log=log)
    with (maa_exam_session(log) as session,
          hiro_maa_route(device, battle.ocr, session=session) as rt):
        if not screen and getattr(getattr(battle, 'entry', None), 'produce', None) in _HAJIME_MODES:
            _bind_combat_deck_review(battle, rt)
        yield session, _during_exam_capture(rt, battle.capture,
            handle_retry=lambda: screen or battle.native_session is None)


def play_cultivation_exam(context, entry, algorithm, *, log, battle_type=None, transaction=None,
                          retry_hajime_opening=False, resume_audition_schedule=None):
    from custom.action.produce import _open_idol_road_maa
    from custom.action.live_decision import _ocr_live_score, _locate_live_self_rank

    from agent.live_decision.exam_loop import ExamSettlement
    from agent.live_decision.hiro_maa_exam import run_maa_screen_exam
    from agent.live_decision.cultivation_maa_exam import _HAJIME_MODES, CultivationMaaExam, read_lesson_result

    def read_score(ctx, image):
        result = _ocr_live_score(ctx, image, _locate_live_self_rank(ctx, image))
        return result.get('value') if result.get('accepted') else None

    def play(rt, label, session, ended):
        exam_entry = update_exam_entry(entry, label, session)
        position_path = getattr(getattr(session, 'trace', None), 'native_position', None)
        resume_exam = getattr(rt, 'gkh_resume_exam', False)
        recommended = algorithm == 'recommended'
        resume_opening = (resume_exam and not recommended and retry_hajime_opening and transaction is None
                          and (position_path is None or not position_path.is_file()))
        if resume_opening:
            if exam_entry.produce not in _HAJIME_MODES:
                raise hiro_module('runtime.loop').ResumeBlocked('cultivation_hajime_resume_opening_unverified')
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
        if label.startswith('hajime-lesson'):
            battle.hiro_lesson_ended = ended

            def inspect_lesson_hand_growth(plan_type, target):
                from .hiro_exam_deck import review_combat_deck

                return review_combat_deck(rt, plan_type, opening_seen=battle.opening_skip_visible,
                                          inspect_hand_growth=target)

            battle.inspect_lesson_hand_growth = inspect_lesson_hand_growth
        resume_blocked = hiro_module('runtime.loop').ResumeBlocked
        screen_resume = resume_exam and transaction is None and not resume_opening
        if resume_opening:
            battle.require_unplayed_hajime_opening = True
        if not recommended and exam_entry.produce in _HAJIME_MODES:
            _bind_combat_deck_review(battle, rt)
        # Only the native battle bridge and HIF transaction own their retry.
        # Recover the opening, the screen policy and a resumed screen in this runtime.
        battle.capture = _during_exam_capture(rt, battle.capture, handle_retry=lambda: transaction is None and (
            recommended or screen_resume or getattr(battle, 'native_session', None) is None))
        try:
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
                    raise resume_blocked('cultivation_hajime_resume_opening_unverified')
                elif position_path.is_file():
                    saved = json.loads(position_path.read_bytes())
                    if not isinstance(saved, dict) or saved.get('pending') is not None:
                        raise resume_blocked('cultivation_exam_pending_receipt_unresolved')
                    # A different exam or policy can discard only an idle checkpoint.
                    if getattr(battle, 'recovered_position', None) is None:
                        position_path.unlink(missing_ok=True)
            can_resume_opening = getattr(battle, 'can_resume_opening', None)
            if screen_resume and not recommended and can_resume_opening is not None:
                screen_resume = not can_resume_opening()
            if screen_resume and not recommended:
                from .chinai77 import current_campaign

                if getattr(current_campaign(), 'package_mode', False) is True:
                    raise resume_blocked('未核验策略包考试存档或开局，不能改用画面出牌')
            if screen_resume and not recommended and (label in ('r1', 'r2') or (
                    can_resume_opening is not None and os.environ.get('GKH_HIF_RESUME_CLI') == '1')):
                raise resume_blocked(f'HIF {algorithm} opening not confirmed and no native position restored')
            if transaction is not None:
                result = transaction(rt, label, battle, resume=resume_exam)
            elif screen_resume or recommended:
                lesson_score = None

                def read_result(image):
                    nonlocal lesson_score
                    if label.startswith('hajime-lesson'):
                        finished = ended(image)
                        # The gain may be visible before Hiro finishes waiting for the HUD to disappear.
                        if finished or not hiro_module('vision.hajime').lesson_turns_shown(image):
                            attr, _ = hiro_module('runtime.hajime').lesson_kind(label)
                            key = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}.get(attr)
                            if gain := read_lesson_result(battle.ocr(image), key):
                                lesson_score = gain['score']
                        else:
                            lesson_score = None
                        return ExamSettlement(None, lesson_score, None) if finished else None
                    if label.startswith('lesson-'):
                        return ExamSettlement(None, None, None) if ended(image) else None
                    if not battle.result_page_ready(image):
                        return None
                    result = battle.read_result_page(image)
                    return ExamSettlement(result['rank'], result['score'], None,
                                          failed=result.get('failed', False)) if result is not None else None

                result = run_maa_screen_exam(battle, read_result, label=label, session=session,
                                             capture=battle.capture, classify=rt.classify,
                                             policy='recommended' if recommended else 'hiro-screen')
            else:
                result = battle.run_cultivation(hiro_session=session)
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
            # The shared executor can have submitted a click. An ordinary
            # Runtime handler exception would rerun the whole exam.
            raise resume_blocked(str(error)) from error
        if result is None:
            raise resume_blocked('Maa exam returned without a settlement')
        if position_path is not None and transaction is None:
            position_path.unlink(missing_ok=True)
        if resume_exam:
            rt.gkh_resume_exam = False
        actual = getattr(battle, 'result_exam', None)
        if actual is not None and actual != label:
            # Hiro uses the observed qualifier number for retries and advancement.
            session.state.exam_session.label = actual
            log(dict(event='hiro_qualifier_result_label', expected=label, actual=actual))
            label = actual
        log(dict(event='cultivation_exam_result', produce=entry.produce, idol=entry.idol, label=label,
                 rank=result.rank, score=result.score, failed=getattr(result, 'failed', False),
                 algorithm='hiro-screen' if screen_resume and not recommended else algorithm))
        return result

    return play
