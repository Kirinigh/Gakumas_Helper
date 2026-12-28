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

from agent.route.chinai77 import current_campaign
from agent.live_decision.hiro_runtime import HIRO_REVISION, hiro_module
from agent.live_decision.hiro_maa_device import hiro_maa_route

from .hiro_exam import recover_cultivation_title
from .hiro_exam_deck import grid_upgrade_is_ambiguous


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


def selected_hajime_final_rank(context, mode):
    if mode != 'hajime':
        return None
    settings = (context.get_node_data('ProduceHajimeFinalRankSettings') or {}).get('attach') or {}
    rank = settings.get('rank')
    if rank is not None and (type(rank) is not int or rank != 1):
        raise ValueError('cultivation_hajime_final_rank_invalid')
    return rank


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


def _loading_footer(boxes):
    return any(x > 500 and y > 1100 and text.strip().upper() in ('LOADING', 'CONNECTING')
               for text, _, (x, y, _, _) in boxes)


def _pending_title(frame):
    """Re-enter Hiro's title recovery if a communication dialog hid the first title frame."""
    boxes = getattr(frame, 'boxes', ())
    if not boxes:
        return False
    date = hiro_module('loop.date_change')
    texts = [date._norm(text) for text, _, _ in boxes]
    if any('ゲームデータのダウンロード' in t for t in texts) and any(
            t.startswith('Ver') and y < 150 for t, _, (_, y, _, _) in boxes):
        # The blurred version label survives the mandatory download dialog,
        # but the producer ID used by finish.at_title generally does not.
        raise date.DateChanged('标题页游戏数据下载')
    if not _loading_footer(boxes):
        return False
    if hiro_module('runtime.finish').at_title(texts):
        raise date.DateChanged('通信重试后回到标题页')
    return True


@contextmanager
def _hiro_title_loading(date, nia, rt=None):
    """Keep Hiro's title recovery, but don't tap through a pending connection."""
    assist_step = date._safe_step
    recover_to_home = date.recover_to_home
    comm_error = hiro_module('loop.comm_error').comm_error
    download_words = hiro_module('runtime.loop').DOWNLOAD_WORDS

    def recover(shoot, click, ocr, at_home, *, home_button=None, **kwargs):
        def observe(image):
            boxes = ocr(image)
            if rt is not None and not comm_error(boxes) and any(
                    hint in date._norm(t) for t, _, _ in boxes for hint in download_words):
                # This path runs outside Runtime.run. Apply the same high-water
                # check on the same shot, including Hiro's recheck interval.
                frame = rt.screen.frame
                if frame.img is image:
                    rt._loading_download_moved(frame)
            return boxes

        def home(image):
            # The X of タイトルへ matches Hiro's home template. A retry belongs
            # to interrupts.comm, which rechecks the dialog on a fresh frame.
            point = home_button(image)
            if point is not None and rt is not None and comm_error(rt.screen.frame.boxes):
                return None
            return point

        return recover_to_home(shoot, click, observe, at_home, home_button=home if home_button else None, **kwargs)

    def handle(assist, image, boxes):
        # Only reached after Hiro has handled explicit dialogs and controls.
        # The moving title background can hide the orange CONNECTING template
        # while the white LOADING tile remains readable in the bottom right.
        if rt is not None and comm_error(boxes):
            # Keep the upstream re-read, retry budget and original device receipt.
            hiro_module('runtime.interrupts').comm(rt.screen.frame, rt)
            return True
        if _loading_footer(boxes) or nia._connecting(image):
            return True
        return assist_step(assist, image, boxes)

    with _replace(date, '_safe_step', handle), _replace(date, 'recover_to_home', recover):
        yield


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


def _exact_deck_review(event):
    if event.kind != 'DECK_REVIEW' or event.confirmed is not True or event.args.get('guessed'):
        return None
    deck, size = event.args.get('deck'), event.args.get('deck_size')
    if not isinstance(deck, list) or not deck or type(size) is not int or len(deck) != size:
        return None
    if any(not isinstance(card, dict) or not isinstance(card.get('card_id'), str) or not card['card_id']
           or type(card.get('upgrade')) is not int or card['upgrade'] < 0 for card in deck):
        return None
    return json.dumps(deck, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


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
    resolve = swap.resolve_overflow
    crop_ocr = hiro_module('vision.ocr').ocr_boxes

    def overflow(discard, *, held=None, incoming=None, **options):
        # Long reward descriptions can push every owned checkbox off screen.
        # Keep the actual incoming rows and let Hiro scroll for the old ones.
        checkboxes, fallback = swap.checkboxes, swap.overflow_rows
        visible = []

        def locate(image):
            visible[:] = checkboxes(image)
            return visible

        def rows(boxes):
            header = swap.find_text(boxes, swap.OVERFLOW_HEADER)
            if header and visible and all(y < header[1] for y, _ in visible):
                return [y for y, _ in visible], []
            if held and incoming and incoming.get('center') and all(h.get('center') for h in held):
                return [int(incoming['center'][1])], [int(h['center'][1]) for h in held]
            return fallback(boxes)

        with _replace(swap, 'checkboxes', locate), _replace(swap, 'overflow_rows', rows):
            return resolve(discard, **options)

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
            if point != button and point != swap.DISCARD_TAP:
                # Hiro may have read the final button position while the sheet settled.
                image = run.shoot()
                rows = run.ocr(image)
                if target(image, rows) == point and (bottle is None or name_at(rows, point) == bottle):
                    return tap(point, done, timeout, what=what)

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

        until = run.until

        def observe_confirmation(check, timeout, **kwargs):
            before = len(run.taps)
            ok, image = until(check, timeout, **kwargs)
            if ok or timeout != swap.DISCARD_TIMEOUT or len(run.taps) == before:
                return ok, image
            # Hiro's settled() may find and tap a late confirmation *inside*
            # the last poll. The image returned on timeout then predates the
            # tap. Observe the close once, without invoking settled() again.
            rows = run.ocr(image)
            yes = swap.find_text(rows, swap.CONFIRM_TEXTS, region=swap.DIALOG_BUTTONS)
            if not yes or list(yes) != run.taps[-1] or not swap.find_text(rows, swap.CONFIRM_TITLE):
                return False, image
            after = run.shoot()
            return swap.find_text(run.ocr(after), swap.DETAIL_TITLE + swap.CONFIRM_TITLE) is None, after

        with (_replace(run, 'tap_confirmed', tap_button), _replace(run, 'until_text', wait_for_button),
              _replace(run, 'until', observe_confirmation)):
            return original(run, slot, slots)

    with _replace(swap, 'discard_owned', discard), _replace(swap, 'resolve_overflow', overflow):
        yield


@contextmanager
def _hiro_card_changes():
    """Adapt explicit selection conflicts and actual exchange receipts to the pinned Hiro flow."""
    card_ops = hiro_module('produce.card_ops')
    vision = hiro_module('vision.deck')
    core = hiro_module('produce.hif').HifCore
    original_column = core._stage1_column
    original_mark = card_ops._stage1_mark
    original_row = vision._change1_row
    selected_mark = None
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

    def candidate_row(marks):
        row = original_row(marks)
        if len(row) < 2 or len(row) == len(marks):
            return row
        # Hiro keeps the leftmost hit per card. An effect icon can precede the
        # real letter inside ROW_TOL. Prefer the hit aligned with its peers.
        y = sorted(p[1] for p in row)[len(row) // 2]
        for i, (x, _) in enumerate(row):
            gap = vision.CHANGE1_MIN_GAP
            row[i] = min((p for p in marks if abs(p[0] - x) < gap
                          and (not i or p[0] - row[i - 1][0] >= gap)
                          and (i + 1 == len(row) or row[i + 1][0] - p[0] >= gap)),
                         key=lambda p: (abs(p[1] - y), abs(p[0] - x)))
        return row

    def column(self, pick, decision):
        nonlocal selected_mark
        selected_mark = None
        advisor = current_campaign()
        if getattr(advisor, 'strict', False):
            # Hiro defaults to column zero after its read retries run out.
            expected = advisor.planned.pop('SKILL_CARD_CHANGE_1', None)
            if expected is None or expected != decision.action or expected.args.get('pick_index') != pick:
                advisor.blocked('SKILL_CARD_CHANGE_1', '未取得 ChinAI 换入选择，未点击候选')
        candidates = self.s.state.page_fields.get('candidates') or []
        center = next((c.get('center') for c in candidates if c.get('index') == pick), None)
        if not center:
            return original_column(self, pick, decision)
        # Hiro's reader already located the card, including the extra event column.
        # Invert read_change_candidates' crop to recover the actual A/M mark.
        x = center[0] - vision.CHANGE1_DX - vision.CHANGE1_CELL // 2
        y = center[1] - vision.CHANGE1_DY - vision.CHANGE1_CELL // 2
        selected_mark = x, y
        return pick

    def mark(marks, index):
        if selected_mark is None:
            return original_mark(marks, index)
        x, y = selected_mark
        # Use fresh marks only. An effect icon on the same card can also match A/M.
        return min((m for m in marks if abs(m.rect.x1 - x) <= card_ops.CHANGE1_COL_TOL
                    and abs(m.rect.y1 - y) <= vision.ROW_TOL),
                   key=lambda m: abs(m.rect.x1 - x) + abs(m.rect.y1 - y), default=None)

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
        source = page
        if (page == 'SKILL_CARD_CHANGE_1' and current_campaign() is not None
                and (action or {}).get('kind') in ('Reroll', 'ExcludeCard')):
            source = 'SELECT_CARD'  # Same candidate indexes and Hiro reward events.
        observed = original_events(source, action, ok, page_fields, produce, seq=seq)
        if ok and action and current_campaign() is not None:
            from agent.route.chinai77_execution import receipt_events

            observed = receipt_events(page, action, produce, observed, seq=seq)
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
        if execution is not None and kwargs.get('decision') is not None and current_campaign() is not None:
            from agent.route.chinai77_execution import record_actual

            kwargs['decision'] = record_actual(self, obs or self.last, kwargs['decision'], execution)
        if execution is not None and execution.ok and execution.action.args.get('confirm_late'):
            ledger._CHANGE_IN.clear()
            _mark_deck_pending(self.state)
            self.emit(event_class(seq=(obs or self.last).seq, kind='UNMODELED_CHANGE', origin='action',
                                  args={'field': 'produce.deck'}, note='换卡已补发延迟确认，实际生效和实体待核'))
        return original_record(self, obs, execution=execution, **kwargs)

    with (
        _replace(ledger, '_CHANGE_IN', {}),
        _replace(vision, '_change1_row', candidate_row),
        _replace(core, '_stage1_column', column),
        _replace(card_ops, '_stage1_mark', mark),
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
        if (advisor := current_campaign()) is not None:
            advisor.observe(step)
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
    if button is None or (mode == 'nia' and not core.retry_allowed()):
        return False
    kind = (core._click_retry(label, button, texts, require_cost=True) if mode == 'nia'
            else core._click_retry(label, button, texts))
    if kind is None:
        return False
    if mode == 'nia':
        if not core._retry_took_effect(label):
            if core._retry_interrupted:
                core._arm_rerun(label)
            return False
        core._arm_rerun(label)
    else:
        core._retry_used(label)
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
    loop = hiro_module('runtime.loop')
    download = object()

    def downloading(frame):
        if loop.download_percent(frame) is None:
            return False
        rt._loading_download_moved(frame)
        return True

    def drive_resume(step, *args, **kwargs):
        def check(frame):
            _reject_hif_scenario_selection(frame)
            if _hif_defeat_exit_button(frame) is not None:
                return 'already'
            if _pending_title(frame):
                return None
            if downloading(frame):
                # A loading comic may be classified as a produce TRANSITION.
                # It does not prove that the saved cultivation has reopened.
                return download
            return step(frame)

        while (outcome := drive(check, *args, **kwargs)) is download:
            ready, _ = rt.wait_until(lambda f: not downloading(f),
                                     hiro_module('loop.date_change').MAX_RECOVER_S)
            if not ready:
                raise loop.ResumeBlocked('续跑时游戏数据仍在下载')
        return outcome

    with _replace(rt, 'drive', drive_resume):
        return hiro_module('runtime.finish').resume_produce(rt)


def _hif_defeat_exit_button(frame):
    if (getattr(frame, 'dialog', None) or {}).get('kind') != 'retry_confirm':
        return None
    # Hiro uses this same button after the result page has advanced to
    # "end cultivation or replay". It is distinct from a retry purchase.
    return hiro_module('runtime.nav').find(frame, 'InProduce.TextRechallengeEndProduce')


def _hiro_consult_decision(core):
    """Give the pinned decider the service availability Hiro already observes."""
    decide = core.deciders.decide

    def with_services(page, state, **kwargs):
        advisor = current_campaign()
        if getattr(advisor, 'strict', False):
            from .chinai77_menu_review import review_menu

            state = review_menu(core, advisor, page, state)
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
        decision = decide(page, state, **kwargs)
        if page == 'PDRINK_MAX' and current_campaign() is not None and getattr(decision, 'plugin', None):
            # The plugin gate returns before Hiro's normal overflow bookkeeping.
            with _replace(core.deciders, '_drink_overflow', lambda _: decision):
                return core.deciders.drink_overflow(state)
        return decision

    return with_services


def _handle_purchase_overflow(rt, frame, hit):
    if hit.name not in ('PDRINK_MAX', 'PDRINK_MAX_CONFIRM'):
        return False
    outcome = rt.handlers[hit.name](rt, frame, hit)
    if outcome.kind == 'stop':
        raise hiro_module('runtime.loop').ResumeBlocked(f'{hit.name}：{outcome.reason}')
    return True


def _hiro_purchase_runner(rt, runner):
    """Hiro shares shop._buy between consultation and the finals interval."""
    shop = hiro_module('produce.shop')
    pages = hiro_module('vision.pages')

    class Purchase(runner):
        def until(self, check, timeout, *, tick=None, min_checks=1):
            def advance(img):
                # shop._buy normally taps the animation here. A full drink
                # rack puts a selectable row under that exact tap instead.
                if pages.dialog_header(img) is not None:
                    frame = hiro_module('runtime.frame').Frame(img, rt.clock())
                    if _handle_purchase_overflow(rt, frame, rt.classify(img)):
                        return
                tick(img)

            settling = tick and list(shop.CONFIRM_TAP) in self.taps
            return super().until(check, timeout, tick=advance if settling else tick, min_checks=min_checks)

    return Purchase


def _hiro_interval_execution(rt, execute):
    """Recover an interrupted interval step with Hiro's normal dispatcher."""
    interval = hiro_module('produce.interval')
    shop = hiro_module('produce.shop')
    pages = hiro_module('vision.pages')
    confirm_exit = hiro_module('runtime.interrupts').interval_end_confirm
    kinds = hiro_module('contracts').ActionKind
    blocked = hiro_module('runtime.loop').ResumeBlocked
    logger = logging.getLogger(__name__)
    purchase = _hiro_purchase_runner(rt, interval.Run)

    def wait(predicate, timeout):
        def ready(frame):
            hit = rt.classify(frame.img)
            done = predicate(frame, hit)
            if hit.name == 'ACQUIRE':
                rt.advance(rt, frame, hit)
            return done

        return rt.wait_until(ready, timeout)

    def settle_purchase(result, item):
        acquired = False

        def purchased(frame, hit):
            nonlocal acquired
            if _handle_purchase_overflow(rt, frame, hit):
                return False
            if hit.name == 'ACQUIRE':
                fields = hit.fields or pages.acquire_over(frame.img) or {}
                acquired = acquired or any(item.get(key) and item[key] == fields.get(key)
                                           for key in ('card_id', 'drink_id'))
                return False
            return hit.name == interval.PAGE and shop.consult_idle(frame.img) and (
                acquired or shop.ocr_purchased(frame.img, item['center']))

        started = rt.clock()
        # The entry timeout only covers the shop opening. A committed purchase
        # can still be settling through Hiro's full communication recovery.
        ok, _ = wait(purchased, rt.idle_stop_s or interval.ENTER_TIMEOUT)
        if not ok:
            raise blocked(f'轮间第 {item["index"]} 格已提交交换确认，尚未核实到账')
        elapsed = rt.clock() - started
        logger.info('轮间：原交换确认由后续画面核实，第 %s 格（%s）', item['index'], result.error)
        return replace(result, ok=True, error=None, page_after=interval.PAGE,
                       waited_s=result.waited_s + elapsed, seconds=(result.seconds or 0) + elapsed)

    def finish(action, fields, result, *, retry=True):
        end_point = list(shop.END_TAP)
        # In Hiro's tap_end, clicks after 「終了」 are its 「本戦へ」 confirmation.
        submitted = end_point in result.taps[:-1]
        successor = {'commu', 'HIF_EXAM_BRIEFING', 'HIF_EXAM', 'HIF_FINALS_RANKING', 'HIF_EXAM_RESULT'}
        next_page = None

        def confirm(frame, runtime):
            nonlocal submitted
            previous = getattr(runtime, '_interrupt_tap', None)
            handled = confirm_exit(frame, runtime)
            submitted = submitted or getattr(runtime, '_interrupt_tap', None) != previous
            return handled

        def after_exit(frame, hit):
            nonlocal next_page
            if hit.name in successor:
                next_page = hit.name
                return True
            return not submitted and hit.name == interval.PAGE and shop.consult_idle(frame.img)

        started = rt.clock()
        with _replace(rt, 'interrupts', tuple(confirm if fn is confirm_exit else fn for fn in rt.interrupts)):
            ok, _ = wait(after_exit, interval.LEAVE_TIMEOUT)
        elapsed = rt.clock() - started
        result = replace(result, waited_s=result.waited_s + elapsed, seconds=result.seconds + elapsed)
        if next_page:
            return replace(result, ok=True, error=None, page_after=next_page)
        if not ok or not retry:
            if submitted:
                raise blocked('已派发轮间「本戦へ」，尚未核实转场')
            return replace(result, ok=False, error=result.error or '尚未核实离开轮间')
        # Hiro has confirmed a clean shop and no previous 「本戦へ」 submission.
        resumed = execute(action, fields)
        if not resumed.ok or end_point not in resumed.taps:
            resumed = finish(action, fields, resumed, retry=False)
        return replace(resumed, taps=[*result.taps, *resumed.taps], waited_s=result.waited_s + resumed.waited_s,
                       seconds=result.seconds + resumed.seconds)

    def execute_current(action, fields):
        if action.kind is kinds.INTERVAL_BUY:
            if action.args.get('service') == 'change' and (advisor := current_campaign()) is not None:
                from agent.route.chinai77_execution import change_interval

                result = change_interval(rt, execute, action, fields)
                if not result.ok:
                    advisor.issue('interval', result.error)
                return result
            if action.args.get('service') == 'customize' and (advisor := current_campaign()) is not None:
                from agent.route.chinai77_execution import customize_interval

                result = customize_interval(rt, action, fields)
                if not result.ok:
                    advisor.interval_custom = False
                    advisor.issue('interval', result.error)
                return result
            with _replace(interval, 'Run', purchase):
                result = execute(action, fields)
        else:
            result = execute(action, fields)
        if action.kind is kinds.INTERVAL_END and (not result.ok or list(shop.END_TAP) not in result.taps):
            return finish(action, fields, result)
        if result.ok:
            return result
        if action.kind is kinds.INTERVAL_BUY and list(shop.CONFIRM_TAP) in result.taps:
            index = action.args.get('index')
            if index is not None and (item := interval.find_item(fields, int(index))) is not None:
                return settle_purchase(result, item)
        return result

    return execute_current


def _hiro_interval_loop(core, loop, *, rt=None):
    def with_decision_target(*args, hp_target, **kwargs):
        advisor = current_campaign()
        if advisor is not None:
            advisor.interval_end = False

        def target(max_hp):
            if advisor is not None and advisor.interval_end:
                # The menu has already budgeted healing explicitly. Do not
                # spend the remaining P again in Hiro's normal shop cleanup.
                return 0
            if (getattr(core.deciders, 'interval_target_hp', None) is not None
                    or getattr(core.profile, 'interval_hp_target', None)):
                return hp_target(max_hp)
            if not core.s.state.page_fields.get('interval'):
                return max_hp  # Hiro's unread-shelf rule asks for a full recovery.
            # The ordinary decider takes its budget and recovery target from the character rule.
            return hiro_module('state.knowledge').interval_hp_target(getattr(core.profile, 'idol_id', None), max_hp)

        if rt is not None:
            kwargs['execute'] = _hiro_interval_execution(rt, kwargs['execute'])
        if getattr(advisor, 'strict', False):
            from .chinai77_strict import shop_action

            kwargs['execute'] = shop_action(advisor, 'HIF_ROUND_INTERVAL', kwargs['execute'])
        return loop(*args, hp_target=target, **kwargs)

    return with_decision_target


def _is_next_goal_talk(frame):
    """Recognize the in-produce NEXT dialogue without tapping during resume."""
    scenes = hiro_module('runtime.scenes')
    texts = [row.text.replace(' ', '') for row in frame.texts]
    return ('NEXT' in texts and any(scenes.NEXT_GOAL.search(row) for row in texts)
            and not any(word in row for row in texts for word in scenes.NEXT_GOAL_BLOCK)
            and not any(row in scenes.NEXT_GOAL_BUTTONS for row in texts))


def _advance_cultivation(advance, rt, frame, hit):
    if hit.name in ('unknown', 'LOADING', 'DIALOG') and _pending_title(frame):
        return False
    if hit.name == 'DIALOG':
        dialog = frame.dialog or {}
        finish = hiro_module('runtime.finish')
        texts = [row.text.replace(' ', '') for row in frame.texts]
        # A bright LIVE photo can supply a false orange dialog header.
        # Hiro's normal unknown-page path already finishes this same gallery.
        if finish.photo_pick.is_photo_confirm(texts) or (
                not dialog.get('danger') and finish.photo_pick.is_photo_page(texts)):
            finish.finish_produce_end(rt)
            rt.finished = True
            return True
        if not dialog.get('danger') and 'サポートイベント効果' in dialog.get('title', '').replace(' ', ''):
            guidance = hiro_module('produce.special_guidance')
            if guidance.dismiss_info_popup(SimpleNamespace(tap=lambda point: rt.device.tap(*point)), frame.boxes):
                return True
    return advance(rt, frame, hit)


def _new_runtime(rt, trace, *, mode, difficulty, skin, main_attr, play_exam, fallback, log, retry, reward_policy,
                 resume_exam_label=None, opening_submitted=None, review_hajime_deck=False, final_rank=None):
    play = hiro_module('runtime.play')
    nia = hiro_module('runtime.nia_sample')
    hif = hiro_module('produce.hif')
    session = hiro_module('loop.session').Session(trace, clock=rt.clock, sleep=rt.sleep)
    rt.session = session

    failed_exam = qualifier_result = qualifier_next = recorded_trial_result = None

    def remember_qualifier_next(wait, before, **options):
        nonlocal qualifier_next
        # Hiro's qualifier finisher calls this wait only after the guarded
        # button input returned. Keep that boundary across a return to title.
        if (qualifier_result is not None and options.get('timeout') == hif.EXAM_END_SETTLE
                and options.get('use_signature') is False and options.get('roi') is not None):
            qualifier_next = (before, options['roi'])
        return wait(before, **options)

    def finish_nia_attempt():
        try:
            core.next_exam_file.unlink(missing_ok=True)
        except OSError as error:
            logging.getLogger(__name__).warning('NIA 选档记录清理失败：%s', error)

    def battle(_brain, label, _recorder, ended, *, session, advisor, wrap=None):
        # Hiro passes its optional memory-farming advisor wrapper to lesson calls.
        # Maa cultivation continues to choose its advisor in play_exam.
        nonlocal failed_exam, qualifier_result, qualifier_next, recorded_trial_result
        failed_exam = None
        qualifier_result = None
        qualifier_next = None
        recorded_trial_result = None
        position = getattr(trace, 'native_position', None)
        if (getattr(rt, 'gkh_resume_exam', False) and label.startswith('hajime-lesson')
                and position is not None and position.is_file()):
            # The lesson HUD shows its attribute; SP / hard was selected on
            # the preceding screen. Keep the original kind for that lesson.
            saved = json.loads(position.read_bytes())['label']
            if saved.startswith('hajime-lesson-'):
                saved_attr, saved_kind = hajime.lesson_kind(saved)
                if (getattr(rt, 'gkh_resume_panel_label', None) == saved or saved_attr == hajime.lesson_kind(label)[0]
                        or (saved_kind == 'hard'
                            and hiro_module('vision.hajime').lesson_goal(rt.screen.frame.img) == 'perfect')):
                    # After CLEAR the rainbow bonus panel replaces the attribute icon.
                    # The native restore still reconciles the saved action on the fresh HUD.
                    label = session.state.exam_session.label = saved
        if mode == 'hajime' and (opening := getattr(rt, 'gkh_resume_lesson_opening', None)):
            rt.gkh_resume_lesson_opening = None
            if label.startswith('hajime-lesson') and hajime.lesson_kind(opening)[0] == hajime.lesson_kind(label)[0]:
                label = session.state.exam_session.label = opening
        result = play_exam(rt, label, session, ended)
        if mode == 'qualify' and result is not None:
            actual = session.state.exam_session.label or label
            qualifier_result = (actual, result.score, getattr(result, 'failed', False))
        if result is not None and (mode == 'nia' or mode == 'hajime' and not label.startswith('hajime-lesson')):
            recorded_trial_result = (label, result.rank, result.score)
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
        _hajime_review_generation = None

        def _seed_idol_item(self):
            # The pinned HIF core restores the trace first, then seeds an
            # empty ledger with beforeProduceItemId, even for an upgraded
            # idol. Correct only the inference made by this invocation.
            if mode not in ('qualify', 'main'):
                return super()._seed_idol_item()
            advisor = current_campaign()
            if advisor is None or (self.s.state.produce or {}).get('items'):
                return super()._seed_idol_item()
            result = super()._seed_idol_item()
            tracker = advisor.tracker
            if getattr(self.profile, 'idol_id', None) != tracker.idol_id or advisor.idol != tracker.idol_id:
                return result
            state = self.s.state
            source = state.sources.get('produce.items')
            if getattr(source, 'origin', None) != 'infer' or getattr(source, 'seq', None) != 0:
                return result
            items = (state.produce or {}).get('items')
            before = tracker.idol.get('beforeProduceItemId')
            if not before or items != [before]:
                return result
            potential = tracker.export_state()['account'].get('potential_rank')
            if potential is not None:
                expected = tracker.own_item(potential)
                if not expected:
                    advisor.blocked('HIF 编成', '无法按才能开花等级确定初始 P 道具')
                if expected != before:
                    state.produce = {**state.produce, 'items': [expected]}
            return result

        def _reroll(self, obs, d, t0):
            advisor = current_campaign()
            if getattr(advisor, 'strict', False) and advisor.planned.get('SELECT_CARD') != d.action:
                advisor.blocked('SELECT_CARD', '排除未完成，不替换为重抽')
            return super()._reroll(obs, d, t0)

        def _pick_index(self, d, n, fallback):
            advisor = current_campaign()
            if getattr(advisor, 'strict', False) and d.action.kind is not hiro_module('contracts').ActionKind.ACTIVATE_EFFECT:
                advisor.blocked('SELECT_CARD', '未完成原选择，不替换为领取')
            return super()._pick_index(d, n, fallback)

        def on_select_drink(self, ctx=None):
            if (advisor := current_campaign()) is None:
                return super().on_select_drink(ctx)
            from agent.route.chinai77_execution import full_bar_choices

            with full_bar_choices(self, advisor):
                return super().on_select_drink(ctx)

        def on_exam_entered(self, ctx=None):
            if mode != 'qualify':
                return super().on_exam_entered(ctx)
            wait = hif.ops.wait_change

            def wait_after_next(before, **options):
                return remember_qualifier_next(wait, before, **options)

            with _replace(hif.ops, 'wait_change', wait_after_next):
                return super().on_exam_entered(ctx)

        def on_action_select(self, ctx=None):
            observe = self.s.observe_complete

            def observe_current(scene, required, **kwargs):
                observation = observe(scene, required, **kwargs)
                if scene == 'ACTION_SELECT' and (current := self.s.left_page(scene, observation, ('options',))):
                    raise hif.PageLeft(current)
                return observation

            # Reuse Hiro's existing hand-back when a page changed during
            # observation, before the old handler opens the deck or chooses.
            with _replace(self.s, 'observe_complete', observe_current):
                try:
                    return super().on_action_select(ctx)
                except hif.PageLeft:
                    return hiro_module('runtime.loop').STAY

        def on_consult(self, ctx):
            if (advisor := current_campaign()) is None:
                return super().on_consult(ctx)
            shop = hiro_module('produce.shop')
            with (ExitStack() as consult, _replace(shop, 'Run', _hiro_purchase_runner(rt, shop.Run)),
                  _replace(advisor, 'shelf', 'CONSULT')):
                if getattr(advisor, 'strict', False):
                    from .chinai77_strict import shop_action
                    from .consult_discard import enabled

                    execute = shop.execute_shop
                    if enabled(advisor):
                        from .consult_discard_ui import wrap_execute

                        # Include a separate discard + purchase for each drink cell
                        # on the initial and refreshed shelves. Keep a finite cap.
                        consult.enter_context(_replace(self, 'MAX_SHOP_STEPS', self.MAX_SHOP_STEPS + 16))
                        execute = wrap_execute(rt, advisor, execute)
                    consult.enter_context(_replace(shop, 'execute_shop', shop_action(advisor, 'CONSULT', execute)))
                return super().on_consult(ctx)

        def _maybe_review_deck(self):
            if (advisor := current_campaign()) is not None:
                from .hiro_exam_deck import exam_deck_card_reader

                # A recovered Hiro session can retain the pre-story deck as an
                # inference but lose the outstanding review. Use its normal
                # once-per-day review, respecting the user's deck review setting.
                state = self.s.state
                if advisor.tracker.needs_story_review and state.field_status.get('produce.deck') not in ('verified', 'observed'):
                    _mark_deck_pending(state)
                deck = hiro_module('vision.deck')
                reader = exam_deck_card_reader(deck.match_grid_card, advisor.tracker.idol['planType'])
                with _replace(deck, 'match_grid_card', reader):
                    super()._maybe_review_deck()
                if self.s.state.page.name == 'DECK_LIST':
                    # Hiro's review returned to the day menu, but the last
                    # committed observation can still describe the deck grid.
                    self.s.observe_complete('ACTION_SELECT', hif.ACTION_REQUIRED)

                return
            if mode != 'hajime' or not review_hajime_deck:
                return super()._maybe_review_deck()

            state = self.s.state
            page = state.page if state.page.name == 'ACTION_SELECT' else state.pending_page
            if page is None or page.name != 'ACTION_SELECT' or page.since_seq == self._hajime_review_generation:
                return
            if (state.produce or {}).get('step') is None and 'produce.deck' in state.pending_review:
                # Hajime may leave produce.step empty throughout the weeks
                # before an audition. The accepted action page has a new epoch.
                self._pending_reviewed_at = None

            review = hiro_module('produce.deck_review')
            read, emit = review.review_deck, self.s.emit
            certificate = None
            read_complete = False

            def read_exact(*args, **kwargs):
                nonlocal read_complete
                self._hajime_review_generation = page.since_seq
                self.s.gkh_verified_hajime_deck = None
                result = read(*args, **kwargs)
                grid = (result.get('page') or {}).get('cards') or ()
                # Keep Hiro's route bookkeeping, but the audition must verify
                # any multigrade card that the list identified only by its badge.
                read_complete = (result['opened'] and result['closed']
                                 and not any(grid_upgrade_is_ambiguous(card) for card in grid))
                return result

            def emit_exact(event):
                nonlocal certificate
                emit(event)
                if read_complete and event.kind == 'DECK_REVIEW':
                    certificate = _exact_deck_review(event)

            with (_replace(review, 'review_deck', read_exact), _replace(review, 'SAVE_DIR', None),
                  _replace(hif.ops, 'CALIB_DIR', None),
                  _replace(hiro_module('vision.deck'), 'fill_vague_upgrades', lambda *_: None),
                  _replace(self.s.trace, 'save_frame', lambda *_: None), _replace(self.s, 'emit', emit_exact)):
                super()._maybe_review_deck()
            if certificate is not None:
                self.s.gkh_verified_hajime_deck = certificate

        def on_hif_round_interval(self, ctx=None):
            interval = hiro_module('produce.interval')
            with _replace(interval, 'interval_loop', _hiro_interval_loop(self, interval.interval_loop, rt=rt)):
                if (advisor := current_campaign()) is not None:
                    with _replace(advisor, 'shelf', 'HIF_ROUND_INTERVAL'):
                        return super().on_hif_round_interval(ctx)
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

        def retry_allowed(self):
            return retry and super().retry_allowed()

        def _finals_retry(self, image, label):
            return retry and super()._finals_retry(image, label)

        def _retries_so_far(self, label):
            if getattr(trace, 'native_position', None) is not None:
                # The formal Produce trace keeps Hiro's notes across Maa restarts.
                return super()._retries_so_far(label)
            # The direct exam callback has no steps.jsonl after its notes are consumed.
            return trace.exam_retries.get(label, 0)

        def _guard_package_retry(self, label):
            # The result-page free hint is not a fresh price on the confirmation
            # frame. Package selection never authorizes spending retry tickets.
            if mode in ('qualify', 'main') and getattr(advisor := current_campaign(), 'package_mode', False) is True:
                advisor.blocked(label, '本机策略包不自动再挑战，请核对费用后手动决定是否重试。')

        def _retry_if_failed(self, label, **kwargs):
            nonlocal failed_exam
            if label == failed_exam:
                # Do not let a missing retry button turn a failed exam into an automatic exit.
                self._guard_package_retry(label)
            if mode == 'nia' and label == failed_exam:
                failed_exam = None
                self._retry_interrupted = self._retry_comm_error = False
                if retry and _retry_visible_failure(self, label, mode):
                    return True
                if not (self._retry_interrupted or self._retry_comm_error):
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

        def _click_retry(self, label, button, texts, **kwargs):
            # Also covers the separate finals-ranking and recovered result paths.
            self._guard_package_retry(label)
            if mode == 'hajime' and self.final_rank is not None and label == hajime.FINAL_LABEL:
                # Retrying a passing result may use a ticket. Verify the cost in the live confirmation.
                kwargs['require_cost'] = True
                with _replace(self, 'RETRY_JEWEL', (*self.RETRY_JEWEL, 'マニー')):
                    return super()._click_retry(label, button, texts, **kwargs)
            return super()._click_retry(label, button, texts, **kwargs)

    ranking_events = set()

    class Recorder:
        dir = trace.dir

        @staticmethod
        def log(event, *, image=None, **data):
            if event == 'finals_round_result':
                key = tuple(data.get(name) for name in ('exam', 'page_kind', 'rank', 'score', 'round_score'))
                if key in ranking_events:
                    return
                ranking_events.add(key)
                if data.get('exam') == 'r1' and data.get('page_kind') == 'round_result':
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
    if mode == 'hajime':
        core.final_rank = final_rank if retry else None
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
    if mode == 'qualify':
        from .hiro_hif_exam import read_qualifier_result

        loop = hiro_module('runtime.loop')
        nav = hiro_module('runtime.nav')

        def wait_after_qualifier_next():
            nonlocal qualifier_next
            before, roi = qualifier_next
            hif.ops.wait_change(before, roi=roi, timeout=hif.EXAM_END_SETTLE, use_signature=False)
            hif.ops.wait_stable(timeout=hif.EXAM_END_SETTLE)
            qualifier_next = None

        def on_qualifier_result(runtime, frame, _hit):
            nonlocal qualifier_result, qualifier_next
            if qualifier_result is None:
                return loop.STAY
            # A known native checkpoint belongs to the existing exam recovery.
            position = getattr(trace, 'native_position', None)
            if position is not None and position.is_file():
                return loop.STAY
            if qualifier_next is not None:
                # Observe a previously dispatched button before deciding again.
                # The runtime classifies a new frame after these upstream waits.
                wait_after_qualifier_next()
                return loop.STAY
            label, _, failed = qualifier_result

            def matches(image):
                result = read_qualifier_result(image)
                return result is not None and (
                    f"qualify-{result['exam']}", result['score'], not result['passed']
                ) == qualifier_result

            if not matches(frame.img):
                return loop.STAY
            if failed:
                core._retry_interrupted = core._retry_comm_error = False
                if core._retry_if_failed(label):
                    qualifier_result = None
                    return loop.DONE
                if core._retry_interrupted or core._retry_comm_error:
                    return loop.STAY
                frame = runtime.screen.shot()
                if not matches(frame.img):
                    return loop.STAY
            button = nav.find(frame, 'Common.ButtonNext')
            if button is None and failed:
                button = nav.find(frame, 'InProduce.TextRechallengeEndProduce')
                if button is not None and (why := core._end_produce_blocked(label, frame.img)):
                    core._stop('HIF_EXAM_RESULT', why)
            if button is None:
                return loop.STAY
            nav.tap_match(runtime, button)
            qualifier_next = (frame.img, button.rect.xywh)
            wait_after_qualifier_next()
            return loop.DONE

        rt.handlers['HIF_EXAM_RESULT'] = on_qualifier_result
    if mode == 'main':
        pages = hiro_module('vision.pages')
        record_ranking = rt.handlers.get('HIF_FINALS_RANKING')
        seen = set()

        def record_final(runtime, frame, hit):
            fields = hit.fields or {}
            number = fields.get('finals_round')
            if fields.get('kind') in ('round_result', 'final') and number in (1, 2):
                core._record_round_result(frame.img, f'r{number}', seen)
            return record_ranking(runtime, frame, hit)

        if record_ranking is not None:
            rt.handlers['HIF_FINALS_RANKING'] = record_final
    rt.advance = play.advance
    if mode == 'hajime' and difficulty == 'legend':
        blank_advance = hiro_module('loop.advance')

        def advance_legend(runtime, frame, hit):
            if hit.name != 'unknown':
                return play.advance(runtime, frame, hit)
            # Keep Hiro's positive scene recognizers. The final blank-tap
            # fallback must leave an unrecognized Legend page to the watchdog.
            with _replace(blank_advance, 'burst', lambda *args, **kwargs: 0):
                return play.advance(runtime, frame, hit)

        rt.advance = advance_legend
    elif mode in ('qualify', 'main'):
        defeat_exit_submitted = False

        if mode == 'main' and core.retry_cap() == 0:
            # Hiro's in-exam exit honours a zero retry cap. On resume the
            # generic interrupt runs before both resume_produce and advance.
            # Hand only this same end button back to the guarded exit below.
            end_prompt = hiro_module('runtime.interrupts').retry_end_confirm

            def route_end_prompt(frame, runtime):
                if frame.has_dialog and _hif_defeat_exit_button(frame) is not None:
                    return None
                return end_prompt(frame, runtime)

            rt.interrupts = tuple(route_end_prompt if fn is end_prompt else fn for fn in rt.interrupts)

        def advance_hif(runtime, frame, hit):
            nonlocal defeat_exit_submitted
            if hit.name == 'unknown':
                _reject_hif_scenario_selection(frame)
            if mode == 'main' and hit.name == 'DIALOG' and (button := _hif_defeat_exit_button(frame)) is not None:
                if defeat_exit_submitted:
                    return False
                result = pages.read_finals_ranking_page(frame.img, pages._texts(frame.img))
                label = session.state.exam_session.label
                label = label if label in ('r1', 'r2') else None
                if result.get('kind') == 'round_result' and result.get('round_result') in (1, 2):
                    label = f"r{result['round_result']}"
                elif result.get('kind') == 'final' and (result.get('outcome') or result.get('round_score') is not None):
                    label = 'r2'
                if label == 'r2' and result.get('kind') == 'final' and result.get('score') is not None:
                    # The dialog covers only the footer of the already displayed ranking.
                    with _replace(pages, 'classify_page', lambda _: ('HIF_FINALS_RANKING', result)):
                        core._record_round_result(frame.img, label, seen)
                if why := core._end_produce_blocked(label or 'H.I.F 本戦', frame.img):
                    if core._declined_why(label):
                        core._stop('HIF_EXAM_RESULT', why, tail=hif.STOP_TAIL_WAIT)
                    core._stop('HIF_EXAM_RESULT', why)
                hiro_module('runtime.nav').tap_match(runtime, button)
                defeat_exit_submitted = True
                core.rec.log('exam_failed', exam=label)
                if core.retry_cap() == 0:
                    # As in HifCore's exam exit, let the confirmation slide
                    # away before the generic interrupt reads its fading text.
                    hif.ops.wait_change(frame.img, roi=button.rect.xywh, timeout=hif.EXAM_END_SETTLE, use_signature=False)
                    hif.ops.wait_stable(timeout=hif.EXAM_END_SETTLE)
                return True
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

        classify = rt.classify
        if mode == 'hajime':
            loop = hiro_module('runtime.loop')
            hv = hiro_module('vision.hajime')
            nia_vision = hiro_module('vision.nia')
            screen_texts = hiro_module('vision.ocr').screen_texts
            page_hit = hiro_module('vision.classify').PageHit
            produce_id = hajime.MODES[difficulty]
            idol_id = skin.replace('i_card-skin-', 'i_card-', 1)
            exam_labels = ('hajime-mid1', hajime.FINAL_LABEL)

            def last_trial_label():
                label = session.state.exam_session.label
                if label is not None:
                    return label if label in exam_labels else None
                for directory in reversed(core._prior_trace_dirs()):
                    try:
                        with (directory / 'steps.jsonl').open(encoding='utf-8') as steps:
                            last = None
                            for line in steps:
                                if line.strip():
                                    last = line
                        step = json.loads(last) if last is not None else None
                    except (OSError, ValueError):
                        return None
                    if step is not None:
                        page = (step.get('observation') or {}).get('page') or {}
                        state = step.get('state_after') or step.get('state') or {}
                        label = (state.get('exam_session') or {}).get('label')
                        if page.get('name') in ('EXAM', 'HIF_EXAM', 'HIF_EXAM_RESULT', 'HAJIME_EXAM_RESULT'):
                            return label if label in exam_labels else None
                        return None
                return None

            def classify_hajime(image):
                hit = classify(image)
                if hit.name not in ('TOWER_RANKING', 'HIF_EXAM_RESULT'):
                    return hit
                checkpoint = getattr(trace, 'native_position', None)
                if checkpoint is not None and checkpoint.is_file():
                    return hit  # Existing exam recovery owns the checkpoint and its result.
                label = last_trial_label()
                if label is not None and (result := nia_vision.read_exam_result(screen_texts(image), image)) is not None:
                    return page_hit('HAJIME_EXAM_RESULT', 'hajime_ocr', fields={**result, 'exam_label': label})
                return hit

            def on_hajime_result(runtime, frame, hit):
                nonlocal recorded_trial_result
                result = hit.fields
                label = result['exam_label']
                pass_rank = hiro_module('state.modes').mode(produce_id).pass_rank
                need = hajime.need_rank(label, pass_rank, getattr(core, 'final_rank', None))
                rank, score = result.get('rank'), result.get('score')
                key = (label, rank, score)
                if key != recorded_trial_result and (type(score) is int and score >= 0 or result.get('failed')):
                    log(dict(event='cultivation_exam_result', produce=produce_id, idol=idol_id, label=label,
                             rank=rank, score=score, failed=not hv.result_passed(result, pass_rank),
                             algorithm=None, result_source='hiro-result-page'))
                    recorded_trial_result = key
                if not hv.result_passed(result, need):
                    core._retry_interrupted = core._retry_comm_error = False
                    core.exam_count = type(core).exams_done = exam_labels.index(label) + 1
                    if core._retry_if_failed(label):
                        core.last_exam_next = label.removeprefix('hajime-')
                        return loop.DONE
                    if core._retry_interrupted or core._retry_comm_error:
                        return loop.STAY
                    if why := core._end_produce_blocked(label, frame.img):
                        core._stop('HAJIME_EXAM_RESULT', why)
                runtime.device.tap(*result['next'])
                return loop.DONE

            result_pages = hiro_module('produce.nia').NiaPages(core)
            core.on_exam_result_page = on_hajime_result
            rt.handlers['HAJIME_EXAM_RESULT'] = result_pages.on_exam_result
            rt.classify = Classifier(classify_hajime)
        else:
            rt.classify = classifier = Classifier(classify)
        if mode == 'nia':
            core.next_exam_file = trace.dir / 'next-exam.json'
            nia_pages = hiro_module('produce.nia').NiaPages(core, persist=core.next_exam_file)
            rt.handlers.update(nia_pages.handlers())
            nia_result_handler = rt.handlers['NIA_EXAM_RESULT']
            resolve_label = core._result_label
            idol = skin.replace('i_card-skin-', 'i_card-', 1)

            def on_nia_result(runtime, frame, hit):
                def record_visible_result():
                    nonlocal recorded_trial_result
                    label, basis = resolve_label()
                    fields = hit.fields or {}
                    rank, score = fields.get('rank'), fields.get('score')
                    failed = bool(fields.get('failed')) or rank != 1
                    key = (label, rank, score)
                    # Hiro's final label fallback is a guess from its exam count.
                    # Keep unbound results in its diagnostics while it advances normally.
                    if (type(score) is int and score >= 0 and key != recorded_trial_result
                            and not basis.startswith('画面读不到场次')):
                        log(dict(event='cultivation_exam_result', produce=nia.MODES[difficulty], idol=idol,
                                 label=label, rank=rank, score=score, failed=failed, algorithm=None,
                                 result_source='hiro-result-page', label_basis=basis))
                        recorded_trial_result = key
                    return label, basis

                with _replace(core, '_result_label', record_visible_result):
                    return nia_result_handler(runtime, frame, hit)

            rt.handlers['NIA_EXAM_RESULT'] = on_nia_result
            original = nia.make_advance(classifier)

            def advance(runtime, frame, hit):
                if (fallback and hit.name == 'unknown' and not nia._connecting(frame.img)
                        and fallback(runtime, frame, hit)):
                    return True
                return original(runtime, frame, hit)

            rt.advance = advance
    rt.advance = partial(_advance_cultivation, rt.advance)
    return battle, core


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
    nia_results = ('NIA_AUDITION_RESULT', 'NIA_EXAM_RESULT')
    if (not result and label.startswith(('nia-', 'hajime-'))
            and hit.name in (*nia_results, 'unknown', 'commu', 'DIALOG')):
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
            stage = (hit.fields or {}).get('stage') if hit.name in nia_results else None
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


def _resume_hajime_lesson_opening(trace, session, image, difficulty):
    """Reuse the committed course selection when resuming before the first play."""
    path = getattr(trace, 'native_position', None)
    if path is None or path.is_file() or not (trace.dir / 'steps.jsonl').is_file():
        return None
    last = None
    try:
        for step in hiro_module('contracts.trace').read_steps(trace.dir):
            last = step
    except (OSError, ValueError):
        return None
    if last is None or last.observation.page.name != 'ACTION_SELECT' or last.execution is None:
        return None
    execution = last.execution
    args = execution.action.args
    if not (execution.ok and execution.taps and execution.action.kind.value == 'ProduceNext'
            and args.get('option') == 'training' and args.get('attr') in ('Vo', 'Da', 'Vi')):
        return None
    vision, hajime = hiro_module('vision.hajime'), hiro_module('runtime.hajime')
    attribute = vision.lesson_attr(image)
    produce = (last.state_after or last.state).produce or {}
    if attribute != args['attr'] or produce.get('mode') != hajime.MODES[difficulty]:
        return None
    # The confirmed action belongs to this save. Keep its opening inputs,
    # with the actual HUD still responsible for identifying the live lesson.
    observed = {key: produce[key] for key in ('mode', 'max_stamina', 'params') if key in produce}
    current = {key: value for key, value in (session.state.produce or {}).items() if value is not None}
    session.state.produce = {**observed, **current}
    options = (last.observation.fields or {}).get('options') or []
    return hajime.lesson_label(attribute, SimpleNamespace(sp=args.get('sp')), options)


def _run_cultivation_steps(rt, mode, log):
    unavailable = hiro_module('devices.base').DeviceUnavailable
    while True:
        try:
            return rt.run(until=lambda: getattr(rt, 'finished', False))
        except unavailable as error:
            rotation = getattr(error, 'maa_rotation_before_dispatch', None)
            if mode != 'main' or not rotation:
                raise
            # Keep the same Hiro runtime. Its next tick captures and classifies
            # the new orientation without repeating the rejected point.
            log(dict(event='hiro_maa_performance_rotated', before=rotation[0], after=rotation[1]))


def run_hiro_cultivation(device, read_ocr, *, mode, skin, difficulty=None, main_attr=None, enter=None,
                         play_exam, log, fallback=None, save_frame=None, retry=True,
                         opening_submitted=None, reward_policy='hiro', resume_saved=False, entered_save=False,
                         resume_exam_label=None, settled_finals_round=None, trace_root=None, review_hajime_deck=False,
                         final_rank=None, retry_hajime_lesson_opening=False, clock=time.monotonic, sleep=time.sleep):
    """Enter a mode and use its original handlers through settlement.

    The caller owns the confirmed opening and its AP receipt. An opening
    that reveals a live save returns 'resume' to use the same recovery path
    as a task launched in resume mode.
    """
    if mode not in ('qualify', 'main', 'hajime', 'nia'):
        raise ValueError('unknown Hiro cultivation mode')
    if reward_policy not in ('hiro', 'recommended'):
        raise ValueError('unknown cultivation reward policy')
    finish = hiro_module('runtime.finish')
    date = hiro_module('loop.date_change')
    nia = hiro_module('runtime.nia_sample')
    with ExitStack() as scope:
        directory = (scope.enter_context(TemporaryDirectory(prefix='gkh-hiro-')) if trace_root is None
                     else Path(trace_root) / mode)
        rt = scope.enter_context(hiro_maa_route(device, read_ocr, clock=clock, sleep=sleep))
        scope.enter_context(_hiro_diagnostics(log))
        scope.enter_context(_hiro_title_loading(date, nia, rt))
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
        advisor = current_campaign() if mode in ('qualify', 'main') else None
        if advisor is not None:
            from agent.route.chinai77_execution import guidance, card_dialogs

            advisor.begin_segment(mode, trace=trace)
            scope.enter_context(card_dialogs(advisor))
            scope.enter_context(guidance(advisor))
        scope.enter_context(_replace(hiro_module('brain.plugin_gate'), 'produce_decide',
                                     advisor.produce_decide if advisor else lambda *args, **kwargs: (None, None)))
        scope.enter_context(_replace(hiro_module('runtime.retry_handoff'), 'enabled', lambda: False))
        scope.enter_context(_replace(nia, '_save_stop_frame', lambda rt, sampler, frame, hit:
            trace.save('failure_scene', trace.next_seq(), frame.img) if trace.save else None))
        resolve_main_attr = main_attr if callable(main_attr) else None
        starting_attr = resolve_main_attr() if resolve_main_attr else main_attr
        battle, core = _new_runtime(rt, trace, mode=mode, difficulty=difficulty, skin=skin, main_attr=starting_attr,
                              play_exam=play_exam, fallback=fallback, log=log, retry=retry, reward_policy=reward_policy,
                              resume_exam_label=resume_exam_label, opening_submitted=opening_submitted,
                              review_hajime_deck=review_hajime_deck, final_rank=final_rank)
        if advisor is not None:
            from .chinai77_briefing import observe_briefing

            scope.enter_context(_replace(rt, 'classify', observe_briefing(rt.classify, advisor)))
        scope.enter_context(_replace(hiro_module('produce.hif'), 'run_exam', battle))
        started = enter is None
        resuming_after_title = False
        while True:
            try:
                if resuming_after_title:
                    recover_cultivation_title(rt)
                should_resume = started
                if not started:
                    should_resume = enter(rt) == 'resume'
                    # Hiro copies main_attr into its decider before opening builds the formation.
                    if resolve_main_attr and (attribute := resolve_main_attr()) is not None:
                        core.main_attr = core.deciders.main_attr = attribute
                        state = core.s.state
                        core.s.state = replace(state, produce=dict(state.produce or {}, main_attr=attribute))
                    if should_resume:
                        resume_saved = True
                    started = True
                if should_resume:
                    position = getattr(trace, 'native_position', None)
                    from_saved = (resume_saved and not resuming_after_title
                                  or bool(resuming_after_title and position is not None and position.is_file()))
                    resumed_exam = from_saved and _resume_native_exam_page(rt, trace, device)
                    resumed_interval = False
                    if from_saved and mode == 'main' and advisor is not None and not resumed_exam:
                        from agent.route.chinai77_execution import resume_interval_customization

                        resumed_interval = resume_interval_customization(rt, advisor)
                    if not resumed_exam and not resumed_interval and (resuming_after_title or not entered_save):
                        if mode == 'hajime' and _is_next_goal_talk(rt.screen.shot()):
                            # The current in-produce dialogue belongs to the original live loop.
                            opened = 'already'
                        else:
                            opened = (_resume_hiro_hif(rt) if mode in ('qualify', 'main') else finish.resume_produce(rt))
                        if from_saved and opened == 'resumed':
                            resumed_exam = _resume_native_exam_page(rt, trace, device)
                    if from_saved and not resumed_exam:
                        frame = rt.screen.shot()
                        scene = rt.classify(frame.img)
                        opening_lesson = None
                        if mode == 'hajime' and scene.name == 'PRACTICE':
                            opening_lesson = _resume_hajime_lesson_opening(trace, rt.session, frame.img, difficulty)
                            rt.gkh_resume_lesson_opening = opening_lesson
                        if retry_hajime_lesson_opening and opening_lesson is None:
                            raise hiro_module('runtime.loop').ResumeBlocked('cultivation_hajime_resume_lesson_opening_unverified')
                        goal_dialogue = mode == 'hajime' and _is_next_goal_talk(frame)
                        rt.gkh_resume_exam = not goal_dialogue and (
                            scene.name in ('EXAM', 'HIF_EXAM', 'TOWER_EXAM', 'unknown')
                            or scene.name == 'PRACTICE' and position is not None and position.is_file())
                _run_cultivation_steps(rt, mode, log)
                return rt.screen.frame
            except date.DateChanged:
                # An interruption before the AP click may re-enter opening.
                # After a charged click, follow the same save.
                resuming_after_title = True
                if opening_submitted is not None:
                    started = started or opening_submitted()
            except date.DataLinkBlocked as error:
                raise hiro_module('runtime.loop').ResumeBlocked(str(error)) from error
