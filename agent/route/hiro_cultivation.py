"""Run the pinned Hiro page dispatcher inside the current Maa Produce task."""

import os
import json
import time
import logging
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import partial
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from agent.live_decision.hiro_runtime import HIRO_REVISION, hiro_module
from agent.live_decision.hiro_maa_device import hiro_maa_route


def _capture_sink(log):
    import cv2
    from utils.local_data import LocalDataError, get_runtime_store, get_runtime_config

    mode = get_runtime_config().mode
    if mode == 'off':
        return None
    store = get_runtime_store()
    session = None
    disabled = False

    def save(kind, seq, image):
        nonlocal session, disabled
        if disabled or image is None or (kind == 'screenshot' and mode != 'screenshot'):
            return None
        try:
            ok, data = cv2.imencode('.jpg', image)
            if ok:
                if session is None:
                    session = store.start_session('hiro-maa-cultivation')
                return str(store.write_image('failure' if kind == 'failure_scene' else 'normal',
                    session, data.tobytes(), capture_kind=kind, suffix='.jpg', metadata={'sequence': seq}))
        except (LocalDataError, OSError, ValueError, cv2.error) as error:
            disabled = True
            log(dict(event='hiro_capture_unavailable', reason=str(error)))
        return None

    save.screenshots_enabled = mode == 'screenshot'
    return save


def nia_fallback(context, authorize):
    """Use the local Maa handlers for NIA pages uncovered by the pinned router."""
    def advance(rt, frame, hit):
        if hit.name != 'unknown':
            return False
        for page, node in (('ProduceMirrorFlag', 'ProduceMirrorFlag'), ('ProduceGuideFlag', 'ProduceGuideExit')):
            recognized = context.run_recognition(page, frame.img)
            if not recognized or not recognized.hit:
                continue
            target = recognized if node == page else context.run_recognition(node, frame.img)
            if not target or not target.hit:
                return False
            authorize()
            box = target.best_result.box
            action = None
            try:
                action = context.run_action(node, box=box)
            except (OSError, RuntimeError) as error:
                # Hiro retries ordinary handler exceptions; a submitted SDK action may have reached the game.
                raise hiro_module('devices.base').DeviceError('Maa NIA fallback outcome is unknown') from error
            finally:
                success = getattr(action, 'success', None) is True
                rt.raw_device.log(dict(event='hiro_maa_input', operation='run_action', node=node, box=list(box),
                                       frame=rt.raw_device.sequence, action_id=getattr(action, 'action_id', None),
                                       sdk_success=True if success else None))
            if not success:
                raise hiro_module('devices.base').DeviceError('Maa NIA fallback outcome is unknown')
            return True
        return False

    return advance


def maa_next_nodes(context, name):
    """Maa expands each configured next target into a node descriptor."""
    targets = (context.get_node_data(name) or {}).get('next', ())
    return tuple(target['name'] if isinstance(target, dict) else target for target in targets)


def selected_reward_policy(context):
    settings = (context.get_node_data('ProduceHiroRewardSettings') or {}).get('attach') or {}
    policy = settings.get('policy', 'hiro')
    if policy not in ('hiro', 'recommended'):
        raise ValueError('unknown cultivation reward policy')
    return policy


@contextmanager
def _replace(module, name, value):
    missing = object()
    original = getattr(module, name, missing)
    setattr(module, name, value)
    try:
        yield
    finally:
        if original is missing:
            delattr(module, name)
        else:
            setattr(module, name, original)


@contextmanager
def _hiro_diagnostics(log):
    """Route the pinned runtime's Python logs through the same diagnostic sink."""
    upstream = logging.getLogger('hiro')

    class Handler(logging.Handler):
        def emit(self, record):
            log(dict(event='hiro_runtime_diagnostic', source=record.name,
                     level=record.levelname, message=record.getMessage()))

    handler = Handler()
    propagate = upstream.propagate
    upstream.addHandler(handler)
    upstream.propagate = False
    try:
        yield
    finally:
        upstream.removeHandler(handler)
        upstream.propagate = propagate


@contextmanager
def _hiro_captures(trace):
    """Keep Hiro's calibration paths valid and send their images to Maa's capture sink."""
    ops = hiro_module('produce.ops')
    imgio = hiro_module('imgio')
    review = hiro_module('produce.deck_review')
    card_ops = hiro_module('produce.card_ops')
    directory = trace.dir
    original_write = imgio.imwrite

    def write_image(path, image, params=None):
        if not Path(path).is_relative_to(directory):
            return original_write(path, image, params)
        return trace.save_frame(trace.next_seq(), image) is not None

    def snap(run, image, _tag):
        if run.calib is not None:
            trace.save_frame(trace.next_seq(), image)

    with ExitStack() as scope:
        scope.enter_context(_replace(ops, 'CALIB_DIR', directory / 'calib'))
        scope.enter_context(_replace(ops.Run, 'snap', snap))
        scope.enter_context(_replace(imgio, 'imwrite', write_image))
        scope.enter_context(_replace(review, 'SAVE_DIR', None))
        # Hiro launches each segment in a new process. Keep these native
        # counters with the segment when Maa runs successive jobs in-process.
        scope.enter_context(_replace(card_ops._change_run, 'run', None))
        scope.enter_context(_replace(card_ops._change_run, 't', 0.))
        scope.enter_context(_replace(card_ops, '_STAGE2_CANCELS', {}))
        scope.enter_context(_replace(card_ops, 'LAST_CHANGED', None))
        scope.enter_context(_replace(hiro_module('exec.exam'), 'SCHEDULE_PROBED', set()))
        yield


def _card_change_index(deck, args):
    old, new, upgrade = args.get('remove_card_id'), args.get('card_id'), args.get('remove_upgrade')
    if deck is not None and old and new and type(upgrade) is int:
        matches = [i for i, card in enumerate(deck)
                   if card.get('card_id') == old and card.get('upgrade') == upgrade]
        if matches and all(deck[i] == deck[matches[0]] for i in matches):
            return matches[0]
    return None


def _mark_deck_pending(state):
    # Hiro already reviews pending decks on a subsequent action page.
    if 'produce.deck' not in state.pending_review:
        state.pending_review.append('produce.deck')
    state.field_status['produce.deck'] = 'pending'


def _reward_discard_outline(region):
    """Center of the short white button in the detail sheet's first row."""
    import cv2

    if not region.size:
        return None
    edges = cv2.Canny(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), 35, 90)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if (100 <= w <= 136 and 32 <= h <= 55 and cv2.contourArea(contour) > .70 * w * h
                and region[y + h // 2, x + 12].min() >= 225):
            return x + w // 2, y + h // 2
    return None


@contextmanager
def _hiro_reward_drink_button():
    """Locate the discard button on the moving detail panel during Hiro's reward swap."""
    swap = hiro_module('produce.drink_swap')
    original = swap.discard_owned
    crop_ocr = hiro_module('vision.ocr').ocr_boxes

    def discard(run, slot, slots=None):
        wait, tap = run.until_text, run.tap_confirmed
        button = bottle = None

        def target(image, rows):
            point = swap.find_text(rows, swap.DISCARD_TEXT)
            if point is None:
                title = swap.find_text(rows, swap.DETAIL_TITLE)
                if title is None:
                    return None
                # The discard pill is on the right of the first row below the sheet header.
                left, top = 520, title[1] + 20
                region = image[top:top + 110, left:690]
                local = swap.find_text(crop_ocr(region), swap.DISCARD_TEXT) or _reward_discard_outline(region)
                if local is None:
                    return None
                point = left + local[0], top + local[1]
            # While sliding up, the discard pill crosses the footer. It is above the
            # footer in the complete detail sheet (Cancel / Use are below the body).
            return point if point[1] < swap.DIALOG_BUTTONS[1] else None

        def name_at(rows, point):
            if swap.find_text(rows, swap.DETAIL_TITLE) is None:
                return None
            return next((txt for txt, _, (x1, y1, x2, y2) in rows
                         if 160 <= (x1 + x2) // 2 < 510 and y1 <= point[1] <= y2), None)

        def locate(image):
            nonlocal button, bottle
            rows = run.ocr(image)
            button = target(image, rows)
            if button is None:
                return False
            bottle = name_at(rows, button)
            return True

        def wait_for_button(needles, timeout, **kwargs):
            if needles != swap.DISCARD_TEXT + swap.DETAIL_TITLE:
                return wait(needles, timeout, **kwargs)
            # The sheet header may appear before the button. Keep Hiro's original deadline.
            _, image = run.until(locate, timeout)
            return button, image

        def tap_button(point, done, timeout, *, what):
            if what != '捨てる' or button is None:
                return tap(point, done, timeout, what=what)
            retargeted = False

            def confirmed(image):
                nonlocal retargeted
                if done(image):
                    return True
                if not retargeted and bottle:
                    rows = run.ocr(image)
                    moved = target(image, rows)
                    # The same bottle is still open and the entire button moved
                    # above the original hit point. Keep the original acknowledgement deadline.
                    if moved and button[1] - moved[1] > 55 and name_at(rows, moved) == bottle:
                        retargeted = True
                        run.tap(moved)
                return False

            return tap(button, confirmed, timeout, what=what)

        with _replace(run, 'tap_confirmed', tap_button), _replace(run, 'until_text', wait_for_button):
            return original(run, slot, slots)

    with _replace(swap, 'discard_owned', discard):
        yield


@contextmanager
def _hiro_card_changes():
    """Adapt explicit selection conflicts and actual exchange receipts to the pinned Hiro flow."""
    card_ops = hiro_module('produce.card_ops')
    vision = hiro_module('vision.deck')
    ledger = hiro_module('loop.events')
    exam = hiro_module('exec.exam')
    prediction = hiro_module('state.events')
    session = hiro_module('loop.session').Session
    event_class = hiro_module('contracts').Event
    original_change = card_ops.change_stage2
    original_events = ledger.events_from_step
    original_apply = ledger._apply_deck
    original_r1_deck = exam.r1_deck_to_note
    original_predict = prediction.PREDICTORS['CARD_CHANGE']
    original_record = session.record
    logger = logging.getLogger(card_ops.__name__)

    class SelectionConflict(Exception):
        pass

    def change(*args, **kwargs):
        original_read = vision.read_card_dialog
        selected = None

        def read(*args, **kwargs):
            nonlocal selected
            result = original_read(*args, **kwargs)
            if kwargs.get('detail_box') == vision.CHANGE2_DETAIL_BOX:
                if result.get('agree') is False:
                    raise SelectionConflict
                selected = result.get('selected_card')
            return result

        try:
            with _replace(vision, 'read_card_dialog', read):
                changed = original_change(*args, **kwargs)
        except SelectionConflict:
            logger.warning('换卡阶段 2：卡格与详情栏冲突，取消这次选择')
            card_ops.device.click(*card_ops.CHANGE_CANCEL_TAP)
            return False
        actual = card_ops.LAST_CHANGED
        if changed and actual and selected and selected.get('card_id') == actual['card_id']:
            if type(selected.get('upgrade')) is int:
                actual['upgrade'] = selected['upgrade']
        return changed

    def events(page, action, ok, page_fields, produce, *, seq):
        observed = original_events(page, action, ok, page_fields, produce, seq=seq)
        for index, event in enumerate(observed):
            if event.kind != 'CARD_CHANGE':
                continue
            facts = dict(event.args)
            actual = card_ops.LAST_CHANGED or {}
            upgrade = actual.get('upgrade') if actual.get('card_id') == facts.get('remove_card_id') else None
            facts.pop('remove_upgrade', None)
            facts.pop('upgrade', None)
            if type(upgrade) is int:
                facts.update(remove_upgrade=upgrade, upgrade=upgrade)
            observed[index] = replace(event, args=facts)
        return observed

    def apply(state, event):
        if event.kind != 'CARD_CHANGE':
            return original_apply(state, event)
        deck = (state.produce or {}).get('deck')
        args = event.args
        index = _card_change_index(deck, args)
        if index is None:
            _mark_deck_pending(state)
        else:
            deck.pop(index)
            deck.append(dict(card_id=args['card_id'], upgrade=args['remove_upgrade']))

    def predict(produce, args, seq):
        if _card_change_index(produce.get('deck'), args) is None:
            return []
        return original_predict(produce, args, seq)

    def r1_deck(exam, session, context):
        if session is not None and 'produce.deck' in session.state.pending_review:
            return None
        return original_r1_deck(exam, session, context)

    def record(self, obs=None, *, execution=None, **kwargs):
        if execution is not None and execution.ok and execution.action.args.get('confirm_late'):
            ledger._CHANGE_IN.clear()
            _mark_deck_pending(self.state)
            self.emit(event_class(seq=(obs or self.last).seq, kind='UNMODELED_CHANGE', origin='action',
                                  args={'field': 'produce.deck'}, note='换卡已补发延迟确认，实际生效和实体待核'))
        return original_record(self, obs, execution=execution, **kwargs)

    with (
        _replace(ledger, '_CHANGE_IN', {}),
        _replace(card_ops, 'change_stage2', change),
        _replace(ledger, 'events_from_step', events),
        _replace(ledger, '_apply_deck', apply),
        _replace(exam, 'r1_deck_to_note', r1_deck),
        _replace(prediction, 'PREDICTORS', {**prediction.PREDICTORS, 'CARD_CHANGE': predict}),
        _replace(session, 'record', record),
    ):
        yield


@contextmanager
def _hiro_memory_indexes():
    """Keep Hiro's two asset indexes in the client's versioned local runtime."""
    from agent.utils.local_data import DEFAULT_RUNTIME_ROOT

    memory = hiro_module('vision.memory_icons')
    renderer = hiro_module('vision.card_icon_render')
    directory = DEFAULT_RUNTIME_ROOT / 'hiro-formation' / HIRO_REVISION
    with (
        _replace(memory, 'ART_CACHE', str(directory / 'memory-icons.npz')),
        _replace(renderer, 'CACHE', directory / 'card-icons.npz'),
    ):
        memory._art_index.cache_clear()
        memory._render_index.cache_clear()
        try:
            yield
        finally:
            memory._art_index.cache_clear()
            memory._render_index.cache_clear()


class _Trace:
    """Keep upstream state and events without creating its screenshot archive."""

    def __init__(self, directory, mode, log, save_frame):
        self.dir, self.log, self.save = Path(directory), log, save_frame
        self.mode = mode
        self.seq = 0
        self.r1_recorded = False
        self.exam_retries = {}

    def next_seq(self):
        self.seq += 1
        return self.seq

    def save_frame(self, seq, image):
        return self.save('screenshot', seq, image) if self.save else None

    def write(self, step):
        page = step.observation.page.name
        fields = step.observation.fields or {}
        if page == 'HIF_FINALS_RANKING' and fields.get('kind') == 'round_result':
            self.r1_recorded = True
        if step.events or step.decision is not None or step.execution is not None:
            events = []
            for observed in step.events:
                event = observed.to_dict()
                if observed.args.get('memory_effect'):
                    applied = [item for item in (step.state_after or step.state).ledger
                               if item.seq == observed.seq and item.kind == 'CARD_UPGRADE'
                               and item.args.get('source') == 'memory'
                               and item.args.get('card_id') == observed.args.get('card_id')]
                    if len(applied) == 1:
                        event['memory_upgrade_from'] = applied[0].args.get('upgrade')
                events.append(event)
            self.log(dict(event='hiro_cultivation_events', segment=self.mode, page=page, sequence=step.seq,
                          decision=step.decision.to_dict() if step.decision is not None else None,
                          execution=step.execution.to_dict() if step.execution is not None else None,
                          events=events))


def _retry_visible_failure(core, label, mode):
    """Use the current Hiro result page and its original retry rules."""
    image = hiro_module('devices.active').device.screenshot()
    texts = hiro_module('vision.ocr').screen_texts(image)
    if not any('不合格' in ''.join(t.text.split()) and 20 <= t.rect.center.x <= 260
               and 120 <= t.rect.center.y <= 200 for t in texts):
        return False
    button_text = hiro_module('produce.ops').button_text
    button = next((t for t in texts if button_text(t.text, '再挑戦') and t.rect.center.y > 900), None)
    if button is None or (kind := core._click_retry(label, button, texts)) is None:
        return False
    took_effect = getattr(core, '_retry_took_effect', None)
    if mode == 'nia' and took_effect is not None and not took_effect(label):
        return False
    core.exam_restarted = True
    core.exam_count -= 1
    type(core).exams_done = core.exam_count
    core.s.note(f'{label} 不合格，使用再挑戦（{kind}）')
    core.rec.log('exam_retry', exam=label, retry_kind=kind)
    return True


def _reject_hif_scenario_selection(frame):
    """Use Hiro's opening-page template to keep scenario selection out of resume."""
    opening = hiro_module('runtime.opening')
    if opening.nav.find(frame, 'Produce.LogoHif') is None:
        return
    # A resume dialog can cover the selector. Leave it to Hiro's resume flow.
    if (opening.nav.find(frame, 'Produce.ButtonResume') is not None
            or any('プロデュース再開' in row.text.replace(' ', '') for row in frame.texts)):
        return
    raise opening.ResumeBlocked('HIF 续跑回到剧本选择页，未显示「プロデュース再開」。')


def _resume_hiro_hif(rt):
    drive = rt.drive

    def drive_resume(step, *args, **kwargs):
        def check(frame):
            _reject_hif_scenario_selection(frame)
            return step(frame)

        return drive(check, *args, **kwargs)

    with _replace(rt, 'drive', drive_resume):
        return hiro_module('runtime.finish').resume_produce(rt)


def _hiro_consult_decision(core):
    """Give the pinned decider the service availability Hiro already observes."""
    decide = core.deciders.decide

    def with_services(page, state, **kwargs):
        if page == 'CONSULT' and (services := state.page_fields.get('services')):
            # The pinned version reads "交換済" and tracks completed services for
            # this visit, but its ordinary policy only checks "available".
            done = getattr(core, '_consult_done', ())
            unavailable = {name for name, service in services.items() if service.get('used') or name in done}
            if unavailable:
                state.page_fields = {**state.page_fields, 'services': {
                    name: {**service, 'available': False} if name in unavailable else service
                    for name, service in services.items()
                }}
        return decide(page, state, **kwargs)

    return with_services


def _hiro_interval_loop(core, loop):
    def with_decision_target(*args, hp_target, **kwargs):
        def target(max_hp):
            if (getattr(core.deciders, 'interval_target_hp', None) is not None
                    or getattr(core.profile, 'interval_hp_target', None)):
                return hp_target(max_hp)
            if not core.s.state.page_fields.get('interval'):
                return max_hp  # Hiro's unread-shelf rule asks for a full recovery.
            # The ordinary decider takes its budget and recovery target from the character rule.
            return hiro_module('state.knowledge').interval_hp_target(getattr(core.profile, 'idol_id', None), max_hp)

        return loop(*args, hp_target=target, **kwargs)

    return with_decision_target


def _advance_cultivation(advance, rt, frame, hit):
    if hit.name == 'DIALOG':
        dialog = frame.dialog or {}
        if not dialog.get('danger') and 'サポートイベント効果' in dialog.get('title', '').replace(' ', ''):
            guidance = hiro_module('produce.special_guidance')
            if guidance.dismiss_info_popup(SimpleNamespace(tap=lambda point: rt.device.tap(*point)), frame.boxes):
                return True
    return advance(rt, frame, hit)


def _new_runtime(rt, trace, *, mode, difficulty, skin, main_attr, play_exam, fallback, log, retry, reward_policy,
                 resume_exam_label=None, opening_submitted=None):
    play = hiro_module('runtime.play')
    nia = hiro_module('runtime.nia_sample')
    hif = hiro_module('produce.hif')
    session = hiro_module('loop.session').Session(trace, clock=rt.clock, sleep=rt.sleep)
    rt.session = session

    failed_exam = None

    def finish_nia_attempt():
        try:
            core.next_exam_file.unlink(missing_ok=True)
        except OSError as error:
            logging.getLogger(__name__).warning('NIA 选档记录清理失败：%s', error)

    def battle(_brain, label, _recorder, ended, *, session, advisor):
        nonlocal failed_exam
        failed_exam = None
        position = getattr(trace, 'native_position', None)
        if (getattr(rt, 'gkh_resume_exam', False) and label.startswith('hajime-lesson')
                and position is not None and position.is_file()):
            # The lesson HUD shows its attribute; SP / hard was selected on
            # the preceding screen. Keep the original kind for that lesson.
            saved = json.loads(position.read_bytes())['label']
            if saved.startswith('hajime-lesson-') and (getattr(rt, 'gkh_resume_panel_label', None) == saved
                    or hajime.lesson_kind(saved)[0] == hajime.lesson_kind(label)[0]):
                label = session.state.exam_session.label = saved
        result = play_exam(rt, label, session, ended)
        if getattr(result, 'failed', False):
            if mode == 'qualify':
                failed_exam = session.state.exam_session.label or label
            elif mode == 'nia' or result.score is None:
                failed_exam = label
        elif mode == 'nia' and result is not None:
            finish_nia_attempt()
        return result

    if mode == 'hajime':
        hajime = hiro_module('runtime.hajime')
        # The learning-page handler captures the upstream function when built.
        with _replace(hiro_module('exec.exam'), 'run_exam', battle):
            parent = hajime.hajime_core(hajime.MODES[difficulty])
        nia.set_mode(session, hajime.MODES[difficulty])
    elif mode == 'nia':
        parent = nia.nia_core(nia.MODES[difficulty])
        nia.set_mode(session, nia.MODES[difficulty])
    else:
        parent = hif.HifCore

    class Core(parent):
        def on_hif_round_interval(self, ctx=None):
            interval = hiro_module('produce.interval')
            with _replace(interval, 'interval_loop', _hiro_interval_loop(self, interval.interval_loop)):
                return super().on_hif_round_interval(ctx)

        def _battle_label(self, context):
            position = getattr(trace, 'native_position', None)
            label = None
            if getattr(rt, 'gkh_resume_exam', False) and position is not None and position.is_file():
                # A resumed task may have lost its exam counter. The native
                # callback verifies the same exam against a fresh frame.
                label = json.loads(position.read_bytes())['label']
            if mode == 'nia':
                selected = super()._battle_label(context)
                if not (label and label.startswith('nia-')):
                    label = selected
                stage, _, tier = label.partition('#audition-')
                if stage in nia.STAGES:
                    self.exam_count = type(self).exams_done = nia.STAGES.index(stage) + 1
                    # A confirmed retry skips the selection page. Keep Hiro's
                    # selection through the exam and the retry confirmation.
                    with _replace(self, 'nia_stage', stage.removeprefix('nia-')), \
                            _replace(self, 'nia_audition_number', int(tier) if tier else None):
                        nia_pages._save_next_exam()
                return label
            if label and not label.startswith('hajime-lesson-') and (
                    label.startswith(('qualify-', 'hajime-')) or label in ('r1', 'r2')):
                if label in ('r1', 'r2'):
                    self.exam_count = type(self).exams_done = int(label[-1])
                elif label.startswith('qualify-'):
                    self.exam_count = type(self).exams_done = int(label.rsplit('-', 1)[1])
                else:
                    if mode == 'hajime' and label == hajime.FINAL_LABEL:
                        # The final is the last exam. Its binding supersedes an
                        # older action-page header for the rest of this save.
                        self.last_exam_next = 'final'
                        self.exam_count = 1
                    super()._battle_label(context)
                return label
            if (mode == 'main' and getattr(rt, 'gkh_resume_exam', False)
                    and os.environ.get('GKH_HIF_RESUME_CLI') == '1'):
                from .hiro_hif_exam import finals_opening_round

                label = resume_exam_label
                if label is None and (opening := finals_opening_round(rt.screen.shot().img)) is not None:
                    label = f'r{opening}'
                if label is not None:
                    self.exam_count += 1
                    type(self).exams_done = self.exam_count
                    return label
            if mode == 'main' and opening_submitted is not None and opening_submitted():
                from .hiro_hif_exam import finals_opening_round

                vision = hiro_module('vision.hif')
                read_exam = vision.read_hif_exam

                def read_opening(image):
                    fields = read_exam(image)
                    # Hiro checks the saved R1 result before reading opponents. On a paid start,
                    # use the player's zero-score opening on this same frame to resolve a bad NPC digit.
                    if (fields.get('remaining_turns') == 9 and fields.get('finals_round') == 2
                            and finals_opening_round(image) == 1):
                        return {**fields, 'finals_round': 1}
                    return fields

                with _replace(vision, 'read_hif_exam', read_opening):
                    return super()._battle_label(context)
            return super()._battle_label(context)

        def _exam_advisor(self, llm):
            # The shared Maa battle adapter supplies the GKH policy.
            return None

        def _r1_done_in_trace(self):
            return trace.r1_recorded or super()._r1_done_in_trace()

        def _finals_retry(self, image, label):
            return retry and super()._finals_retry(image, label)

        def _retries_so_far(self, label):
            if getattr(trace, 'native_position', None) is not None:
                # The formal Produce trace keeps Hiro's notes across Maa restarts.
                return super()._retries_so_far(label)
            # The direct exam callback has no steps.jsonl after its notes are consumed.
            return trace.exam_retries.get(label, 0)

        def _retry_if_failed(self, label, **kwargs):
            nonlocal failed_exam
            if mode == 'nia' and label == failed_exam:
                failed_exam = None
                if retry and _retry_visible_failure(self, label, mode):
                    return True
                finish_nia_attempt()
                return False
            if retry and label == failed_exam:
                failed_exam = None
                if mode == 'hajime':
                    return _retry_visible_failure(self, label, mode)
                if mode == 'qualify' and label.startswith('qualify-'):
                    from .hiro_hif_exam import read_qualifier_result

                    vision = hiro_module('vision.hif')
                    template = vision.is_hif_result

                    def same_result(image):
                        if template(image):
                            return True
                        result = read_qualifier_result(image, title_only=True)
                        return result is not None and not result['passed'] and f"qualify-{result['exam']}" == label

                    with _replace(vision, 'is_hif_result', same_result):
                        return super()._retry_if_failed(label, **kwargs)
            return retry and super()._retry_if_failed(label, **kwargs)

    class Recorder:
        dir = trace.dir

        @staticmethod
        def log(event, *, image=None, **data):
            if event == 'finals_round_result' and data.get('exam') == 'r1' and data.get('page_kind') == 'round_result':
                trace.r1_recorded = True
            if event == 'exam_retry':
                label = data['exam']
                trace.exam_retries[label] = trace.exam_retries.get(label, 0) + 1
                # Hiro's finals note has no round. Its counter otherwise misses
                # the pending note and counts it for both rounds after restart.
                if data.get('finals') and session.notes and session.notes[-1].startswith('本战敗退'):
                    session.notes[-1] = label + ' ' + session.notes[-1].removeprefix('本战')
            log(dict(event=event, **data))

    Core.session = session
    Core.recorder = Recorder()
    Core.use_llm = False
    Core.exams_done = 0
    Core.lessons_done = 0
    Core.main_attr = main_attr
    core = Core(scenario='main' if mode == 'main' else 'qualify', idol=skin)
    if mode in ('qualify', 'main'):
        core.deciders.decide = _hiro_consult_decision(core)
    if reward_policy == 'recommended':
        original = core.deciders.select_card
        contracts = hiro_module('contracts')

        def select_card(state, *, change=False):
            choices = state.page_fields.get('candidates') or ()
            target = state.page_fields.get('recommended')
            if not change and type(target) is int and 0 <= target < len(choices):
                return contracts.Decision(contracts.Action.activate_effect(target), '游戏推荐奖励卡',
                                          'recommended', 1.0, decider='select_card')
            return original(state, change=change)

        core.deciders.select_card = select_card
    rt.handlers = hiro_module('produce.handlers').make_handlers(core)
    rt.advance = play.advance
    if mode in ('qualify', 'main'):
        def advance_hif(runtime, frame, hit):
            if hit.name == 'unknown':
                _reject_hif_scenario_selection(frame)
            return play.advance(runtime, frame, hit)

        rt.advance = advance_hif
    rt.idle_stop_s = play.IDLE_STOP_S
    rt.landscape = hiro_module('loop.landscape').LandscapeGuard(active=False)
    if mode in ('hajime', 'nia'):
        import cv2
        import numpy as np

        class Classifier(nia.Sampler):
            def __init__(self, classify):
                self.classify, self.nia = classify, mode == 'nia'
                self.out = trace.dir
                self.last_thumb, self.last_page = None, None
                self.screenshots = trace.save is not None and getattr(trace.save, 'screenshots_enabled', True)

            def save(self, img, hit, force=False):
                if not self.screenshots or img is None:
                    return
                # Sampler.save couples its frame filter to its own JPEG and JSONL files.
                # Keep its sampling rule, then send the frame to the configured Maa store.
                thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (90, 160)).astype(np.float32)
                if not force and self.last_page == hit.name and self.last_thumb is not None:
                    if np.abs(thumb - self.last_thumb).mean() < nia.FRAME_DIFF:
                        return
                trace.save_frame(trace.next_seq(), img)
                self.last_thumb, self.last_page = thumb, hit.name

        rt.classify = classifier = Classifier(rt.classify)
        if mode == 'nia':
            core.next_exam_file = trace.dir / 'next-exam.json'
            nia_pages = hiro_module('produce.nia').NiaPages(core, persist=core.next_exam_file)
            rt.handlers.update(nia_pages.handlers())
            original = nia.make_advance(classifier)

            def advance(runtime, frame, hit):
                if (fallback and hit.name == 'unknown' and not nia._connecting(frame.img)
                        and fallback(runtime, frame, hit)):
                    return True
                return original(runtime, frame, hit)

            rt.advance = advance
    rt.advance = partial(_advance_cultivation, rt.advance)
    return battle


def _resume_native_exam_page(rt, trace, device):
    """Hand a known in-exam overlay or result to Hiro before home recovery handles an unknown page."""
    from agent.live_decision.cultivation_maa_exam import pending_exam_panel

    path = getattr(trace, 'native_position', None)
    if path is None or not path.is_file():
        return False
    saved = json.loads(path.read_bytes())
    frame = rt.screen.shot()
    hit = rt.classify(frame.img)
    if hit.name == 'home':
        # Hiro rechecks the checkpoint after opening the save from home.
        return False
    label = saved['label']
    result = hit.name == 'HIF_EXAM_RESULT'
    if label.startswith('qualify-') and hit.name in ('unknown', 'commu'):
        from .hiro_hif_exam import read_qualifier_result

        result = read_qualifier_result(frame.img, title_only=True) is not None
    if hit.name == 'HIF_FINALS_RANKING' and label in ('r1', 'r2'):
        from .hiro_hif_exam import finals_round_score

        result = finals_round_score(device.context, frame.img, int(label[1])) is not None
    if not result and saved.get('pending'):
        result = pending_exam_panel(device.context, frame.img, saved)
    if (not result and label.startswith(('nia-', 'hajime-'))
            and hit.name in ('NIA_AUDITION_RESULT', 'unknown', 'commu', 'DIALOG')):
        from agent.live_decision.exam_hud import read_exam_ranking, exam_failed_header
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.cultivation_maa_exam import read_lesson_result

        def ocr(image, **kwargs):
            return _inventory_ocr(device.context, image, 'IdolRoadOCR', **kwargs)

        if label.startswith('hajime-lesson-'):
            attr, _ = hiro_module('runtime.hajime').lesson_kind(label)
            attribute = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}.get(attr)
            result = attribute and read_lesson_result(ocr(frame.img), attribute)
        else:
            stage = (hit.fields or {}).get('stage') if hit.name == 'NIA_AUDITION_RESULT' else None
            if not stage or label.partition('#')[0] == f'nia-{stage}':
                result = read_exam_ranking(frame.img, ocr) or exam_failed_header(frame.img, ocr)
    if not result:
        return False
    rt.gkh_resume_exam = True
    rt.gkh_resume_panel_label = label
    try:
        rt.handlers['PRACTICE' if label.startswith('hajime-lesson-') else 'HIF_EXAM'](rt, frame, hit)
    finally:
        rt.gkh_resume_panel_label = None
    return True


def run_hiro_cultivation(device, read_ocr, *, mode, skin, difficulty=None, main_attr=None, enter=None,
                         play_exam, log, fallback=None, save_frame=None, retry=True,
                         opening_submitted=None, reward_policy='hiro', resume_saved=False, entered_save=False,
                         resume_exam_label=None, settled_finals_round=None, trace_root=None, clock=time.monotonic, sleep=time.sleep):
    """Enter a mode and use its original handlers through settlement.

    The caller owns the confirmed opening and its AP receipt. An opening
    that reveals a live save returns 'resume' to use the same recovery path
    as a task launched in resume mode.
    """
    if mode not in ('qualify', 'main', 'hajime', 'nia'):
        raise ValueError('unknown Hiro cultivation mode')
    if reward_policy not in ('hiro', 'recommended'):
        raise ValueError('unknown cultivation reward policy')
    play = hiro_module('runtime.play')
    finish = hiro_module('runtime.finish')
    date = hiro_module('loop.date_change')
    nia = hiro_module('runtime.nia_sample')
    with ExitStack() as scope:
        directory = (scope.enter_context(TemporaryDirectory(prefix='gkh-hiro-')) if trace_root is None
                     else Path(trace_root) / mode)
        rt = scope.enter_context(hiro_maa_route(device, read_ocr, clock=clock, sleep=sleep))
        scope.enter_context(_hiro_diagnostics(log))
        if mode in ('qualify', 'main'):
            from .hiro_card_rewards import hif_reward_options

            scope.enter_context(_replace(hiro_module('vision.card_select'), 'select_card_options',
                                         hif_reward_options(skin)))
        trace = _Trace(directory, mode, log, save_frame)
        trace.r1_recorded = mode == 'main' and settled_finals_round in (1, 2)
        if trace_root is not None:
            # Let Hiro read its own steps, finals context and exam memory when
            # a new Maa task resumes this cultivation. Keep screenshots on the
            # existing Maa capture sink, which observes the user's settings.
            writer = hiro_module('contracts.trace').TraceWriter(Path(trace_root), mode)
            scope.callback(writer.close)
            trace.seq = writer.seq
            record = trace.write

            def write(step):
                writer.write(step)
                record(step)

            trace.write = write
            trace.native_position = Path(directory) / 'native-exam.json'
            trace.produce_run_id = getattr(device, 'produce_run_id', None)
        finals = hiro_module('state.finals_context')
        # Hiro's interval simulator imports the dictionary itself. Isolate
        # runs without detaching that reference from the R1 recorder.
        context = finals.CONTEXT
        scope.callback(context.update, context.copy())
        scope.callback(context.clear)
        context.clear()
        scope.enter_context(_hiro_captures(trace))
        scope.enter_context(_hiro_reward_drink_button())
        scope.enter_context(_hiro_card_changes())
        scope.enter_context(_hiro_memory_indexes())
        scope.enter_context(_replace(hiro_module('produce.schedule_probe'), 'enabled', lambda: False))
        # Keep the task's cultivation policy and retry ownership inside Maa.
        scope.enter_context(_replace(hiro_module('brain.plugin_gate'), 'produce_decide',
                                     lambda *args, **kwargs: (None, None)))
        scope.enter_context(_replace(hiro_module('runtime.retry_handoff'), 'enabled', lambda: False))
        scope.enter_context(_replace(nia, '_save_stop_frame', lambda rt, sampler, frame, hit:
            trace.save('failure_scene', trace.next_seq(), frame.img) if trace.save else None))
        battle = _new_runtime(rt, trace, mode=mode, difficulty=difficulty, skin=skin, main_attr=main_attr,
                              play_exam=play_exam, fallback=fallback, log=log, retry=retry, reward_policy=reward_policy,
                              resume_exam_label=resume_exam_label, opening_submitted=opening_submitted)
        scope.enter_context(_replace(hiro_module('produce.hif'), 'run_exam', battle))
        started = enter is None
        for attempt in range(play.MAX_DATE_CHANGES + 1):
            try:
                if attempt:
                    play.recover_date_change(rt, rt.session)
                should_resume = started
                if not started:
                    should_resume = enter(rt) == 'resume'
                    if should_resume:
                        resume_saved = True
                    started = True
                if should_resume:
                    position = getattr(trace, 'native_position', None)
                    from_saved = (resume_saved and not attempt
                                  or bool(attempt and position is not None and position.is_file()))
                    resumed_exam = from_saved and _resume_native_exam_page(rt, trace, device)
                    if not resumed_exam and (attempt or not entered_save):
                        opened = (_resume_hiro_hif(rt) if mode in ('qualify', 'main') else finish.resume_produce(rt))
                        if from_saved and opened == 'resumed':
                            resumed_exam = _resume_native_exam_page(rt, trace, device)
                    if from_saved and not resumed_exam:
                        scene = rt.classify(rt.screen.shot().img)
                        rt.gkh_resume_exam = (scene.name in ('EXAM', 'HIF_EXAM', 'TOWER_EXAM', 'unknown')
                                              or scene.name == 'PRACTICE' and position is not None and position.is_file())
                rt.run(until=lambda: getattr(rt, 'finished', False))
                return rt.screen.frame
            except date.DateChanged:
                # An interruption before the AP click may re-enter opening.
                # After a charged click, follow the same save.
                if opening_submitted is not None:
                    started = started or opening_submitted()
            except date.DataLinkBlocked as error:
                raise hiro_module('runtime.loop').ResumeBlocked(str(error)) from error
        raise hiro_module('runtime.loop').ResumeBlocked('Hiro cultivation date recovery exhausted')
