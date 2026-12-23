"""Bridge Hiro's exam driver to Maa perception, dispatch and the strategy factory."""

import re
import time
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import wraps
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from .upgrade import compact_ocr_text
from .exam_hud import battle_dialog_header, battle_choice_buttons
from .exam_hand import hiro_hand_click_box
from .exam_loop import ExamResult, ExamNoProgress, ExamReobserved, ExamSettlement, ExamCardConfirmation
from .hiro_runtime import hiro_module, hiro_binding, hiro_ui_templates
from .hif_card_retry import read_exam_select_markers
from .hif_upstream_ui import HIF_SKIP_RECOGNITION, upstream_drink_actions
from .hiro_maa_device import held_swipe, hiro_maa_ocr, hiro_maa_vision, maa_guard_screen
from .idol_road_status import VisibleStatus
from .high_score.contracts import ActionKind, DecisionKind


@contextmanager
def _perception(module, **providers):
    attributes = vars(module)
    inherited = providers.keys() - attributes.keys()
    original = {name: getattr(module, name) for name in providers}
    attributes.update(providers)
    try:
        yield
    finally:
        attributes.update(original)
        for name in inherited:
            del attributes[name]


def _exam_dialog_words(label):
    return hiro_module('runtime.tower').DIALOG_WORDS if label.startswith('tower-') else ()


@contextmanager
def _guard_exam_clicks(host, label):
    """Check the final Maa target before its original dispatch and receipt, including choice panels."""
    screen = hiro_module('runtime.frame').Screen(SimpleNamespace(screenshot=host.capture), time.monotonic)
    tap_screen = maa_guard_screen(screen, getattr(host, 'context', None))
    check_tap = hiro_module('runtime.guard').check_tap
    words = _exam_dialog_words(label)
    dispatch = host.click

    def click(point, *, purpose):
        check_tap(tap_screen, *point, words)
        return dispatch(point, purpose=purpose)

    click.hiro_tap_checked = True
    with _perception(host, capture=lambda: screen.shot().img, click=click):
        yield


def guarded_tower_result(handler):
    """Use the exam's tap check throughout a Maa settlement or retry handler."""
    @wraps(handler)
    def run(host, *args, **kwargs):
        with hiro_maa_ocr(host.ocr), _guard_exam_clicks(host, 'tower-result'):
            return handler(host, *args, **kwargs)
    return run


def recorded_tower_host(host):
    """Recorded tower steps use the Maa reader without a live strategy session."""
    return (getattr(host, 'algorithm', None) == 'recorded'
            and getattr(host, 'native_rules', None) is None and getattr(host, 'native_session', None) is None)


def confirmed_tower_job(result):
    """Maa normally returns the checked task ID. Never accept an unverified job object."""
    job_id = result if type(result) is int else (
        getattr(result, 'job_id', None) if getattr(result, 'succeeded', None) is True else None)
    if type(job_id) is not int or job_id <= 0:
        raise ValueError('偶像之路缺少点击回执')
    return job_id


def _check_sample_retry(host, frame, point, *, rebuild, confirm):
    """Exempt only the sample discard sentence. Read the point and the whole retry sheet."""
    from .idol_road_navigation import sample_retry_target

    dialog = frame.dialog
    tower = hiro_module('runtime.tower')
    if (getattr(host, 'algorithm', None) != 'recorded' or getattr(host, 'native_session', None) is not None
            or not dialog or dialog.get('kind') != 'retry_confirm' or dialog.get('title') != '再挑戦確認'
            or tower.retry_cost(dialog)):
        raise ValueError('无法确认免费再挑战，未点击')

    guard = hiro_module('runtime.guard')
    warning = '進行中のデータは破棄されます'
    body = ''.join((dialog.get('body') or '').split())
    forbidden = (*guard.HARD_WORDS, *tower.DIALOG_WORDS, 'コイン')

    def check_text(text):
        if any(guard.contains(text, word) for word in forbidden) or re.search(r'\dpt|[×x]\d', text, re.IGNORECASE):
            raise ValueError('再挑战包含消耗或其他危险操作，未点击')

    if body.count(warning) != 1:
        raise ValueError('再挑战警告与采样局不符，未点击')
    check_text(body.replace(warning, '', 1))
    check_text(''.join((guard.word_at(frame, *point) or '').split()))

    def read_sheet(image, *, roi):
        # The white body may end above the OK text. Include its footer for cost checks
        # even when the layout reader ignores those rows for locating the radio buttons.
        x, y, w, h = roi
        bottom = min(image.shape[0], max(y + h, 1240))
        rows = tuple(row for row in host.ocr(image, roi=(x, y, w, bottom - y))
                     if x < row.box[0] + row.box[2] and row.box[0] < x + w
                     and y < row.box[1] + row.box[3] and row.box[1] < bottom)
        text = ''.join(''.join((row.text or '').split()) for row in rows)
        check_text(text.replace(warning, '', 1))
        return rows

    target = sample_retry_target(frame.img, read_sheet, rebuild=rebuild, confirm=confirm,
                                 ok_box=host.target('IdolRoadSampleRetryConfirm', frame.img))
    if target is None or any(abs(a - b) > 5 for a, b in zip(point, target, strict=True)):
        raise ValueError('再挑战弹窗或选项发生变化，未点击')


@contextmanager
def guarded_sample_retry(host, rebuild):
    """Authorize the option and its confirmation once, only inside a tower sample retry."""
    if (type(rebuild) is not bool or not recorded_tower_host(host)
            or not callable(getattr(host, 'check_screen_retry_budget', None))):
        raise ValueError('未确认采样再挑战，未点击')
    host.check_screen_retry_budget()
    screen = hiro_module('runtime.frame').Screen(SimpleNamespace(screenshot=host.capture), time.monotonic)
    tap_screen = maa_guard_screen(screen, getattr(host, 'context', None))
    dispatch = host.click
    option = 'retry-rebuild-formation' if rebuild else 'retry-same-formation'
    expected, option_job = option, None

    def click(point, *, purpose):
        nonlocal expected, option_job
        if not expected or purpose != expected:
            raise ValueError('采样再挑战步骤与回执不符，未点击')
        expected = None
        _check_sample_retry(host, tap_screen.shot(), point, rebuild=rebuild, confirm=purpose == 'retry-confirm')
        job = confirmed_tower_job(dispatch(point, purpose=purpose))
        if purpose == option:
            expected, option_job = 'retry-confirm', job
        elif job == option_job:
            raise ValueError('采样再挑战点击回执重复')
        return job

    click.hiro_tap_checked = True
    with hiro_maa_ocr(host.ocr), _perception(host, click=click):
        try:
            yield
        finally:
            expected = None


@contextmanager
def maa_tower_ranking():
    """Keep Hiro's Tower geometry and use the DMM player outline as a fallback."""
    from .idol_road_battle import read_idol_road_live_ranking

    vision = hiro_module('vision.tower')
    original = vision.my_rank

    def player(image, white_frame=False):
        rank, confidence = original(image, white_frame=white_frame)
        if rank is None and (visible := read_idol_road_live_ranking(image, lambda *_: None)) is not None:
            rank = visible['rank']
        return rank, confidence

    with _perception(vision, my_rank=player):
        yield vision


def maa_tower_exam_hud(image, vision, context):
    """Confirm an obscured turn label inside an already known tower session."""
    if context is None or getattr(image, 'shape', ()) != (1280, 720, 3):
        return False
    if (not hiro_module('vision.hajime').lesson_turns_shown(image)
            or vision.my_rank(image, white_frame=True)[0] is None
            or hiro_module('vision.pages').dialog_header(image) is not None):
        return False
    health = context.run_recognition('ProduceRecognitionHealthFlag', image)
    if health is None or not health.hit:
        return False
    node = 'ProduceRecognitionSkipRound'
    skip = context.run_recognition(node, image, pipeline_override={node: HIF_SKIP_RECOGNITION})
    return skip is not None and skip.hit


def _key(action):
    if action.kind is ActionKind.PLAY_CARD:
        return f'play:{action.source_slot}'
    if action.kind is ActionKind.USE_DRINK:
        return f'drink:{action.source_slot}'
    return 'skip' if action.kind is ActionKind.END_TURN else None


def _hiro_text_boxes(rows):
    ocr = hiro_module('vision.ocr')
    boxes = []
    for row in rows:
        text = row.text.translate(ocr._SIMPLIFIED).strip()
        if text:
            x, y, width, height = row.box
            boxes.append(ocr.Text(text, ocr.Box(x, y, x + width, y + height), row.score))
    return boxes


_CONFIRM_TITLES = {ActionKind.PLAY_CARD: '使用確認', ActionKind.USE_DRINK: '使用確認', ActionKind.END_TURN: 'ターン終了'}


def skill_card_confirm_button(image):
    """Hiro's skill-card use confirmation requires both the title and the button template."""
    if getattr(image, 'size', 0):
        with hiro_ui_templates() as ui:
            if ui.tpl('InProduce.DialogSkillCardUseConfirm.Title').exists(image):
                return ui.tpl('InProduce.DialogSkillCardUseConfirm.ButtonConfirm').find(image)
    return None


def _action_dialog_phase(exam, kind, text):
    if any(exam.contains(text, word) for word in exam.DANGER_WORDS):
        return 'auxiliary'
    if kind is ActionKind.PLAY_CARD and 'ドリンク使用確認' in text:
        return None
    if (title := _CONFIRM_TITLES.get(kind)) and (title in text or (
            kind is ActionKind.PLAY_CARD and 'スキルカード使用の確認' in text)):
        return 'dialog-confirm'
    if kind is ActionKind.USE_DRINK and 'ドリンク詳細' in text:
        return 'drink-use'
    return None


def read_action_overlay(image, kind, ocr, *, slow=False, restoring=False):
    """Read the upper confirmation or cancel dialog before an underlying detail page."""
    if kind not in _CONFIRM_TITLES:
        return None
    header = battle_dialog_header(image)
    if header is None and not (slow or restoring and getattr(image, 'size', 0)):
        return None
    exam = hiro_module('exec.exam')
    top = header[0] if header else 0
    boxes = _hiro_text_boxes(ocr(image, roi=(0, top, image.shape[1], image.shape[0] - top)))
    text = compact_ocr_text(''.join(row.text for row in boxes))
    phase = _action_dialog_phase(exam, kind, text)
    if phase not in ('auxiliary', 'dialog-confirm'):
        if header is None:
            return None
        # Maa can resolve a split title in the header crop even when the whole dialog OCR missed it.
        title = _hiro_text_boxes(ocr(image, roi=(25, top, 670, header[1] - top)))
        text = compact_ocr_text(''.join(row.text for row in title))
        phase = _action_dialog_phase(exam, kind, text)
        if phase not in ('auxiliary', 'dialog-confirm'):
            return None
        boxes = boxes or title
    if restoring and header is None:
        # On an unclassified frame a card description can contain ターン終了.
        # Use the same button/height evidence as Hiro's full-frame _confirm_dialog.
        button, min_y = ('キャンセル', 600) if phase == 'auxiliary' else next(
            (button, y) for title, button, y in exam.HIF_DIALOGS if title == _CONFIRM_TITLES[kind])
        if not any(exam._button_text(row.text, button) and row.rect.center.y >= min_y for row in boxes):
            return None
    return phase, text, boxes


def communication_frame(host, image, *, retry_only=False):
    """Supply Hiro's interrupt handler with Maa's dialog and OCR coordinates."""
    empty = SimpleNamespace(img=image, has_dialog=False, boxes=(), texts=(), dialog=None)
    header = hiro_module('vision.pages').dialog_header(image) if getattr(image, 'size', 0) else None
    if header is None:
        return empty
    top, bottom = header
    comm = hiro_module('loop.comm_error')
    ocr = hiro_module('vision.ocr')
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
        title_y = hiro_module('runtime.interrupts')._comm_title_y(SimpleNamespace(img=image, texts=texts))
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
        frame = self.frame(image)
        return hiro_module('runtime.interrupts').comm(frame, self.runtime) if frame.has_dialog else None


def recover_communication(host, image):
    recovery = getattr(host, '_hiro_communication', None)
    if recovery is None:
        # Some callers do not expose OCR unless an interrupt is actually visible.
        recovery = host._hiro_communication = ExamCommunication(capture=host.capture,
            ocr=lambda frame, **kwargs: host.ocr(frame, **kwargs),
            tap=lambda x, y: host.click((x, y), purpose='hiro-network-retry'))
    detail = recovery.recover(image)
    if detail is None:
        return False
    host.log(dict(event='hiro_communication', detail=detail))
    return True


class MaaExam:
    def __init__(self, exam, host, box, legal):
        self.exam, self.host, self.box, self.legal = exam, host, box, legal
        self.frame = None
        self.feedback = None
        self.settlement = None
        self.action_taps = 0
        self.no_effect = False
        self.waiting_since = None
        self.action_applied = False
        self.executing = False
        self.dispatch_taps = None
        self.drink_point = None
        self.last_job = None
        self.end_turn_job = None
        self.reconciling = False
        self.stale_streak = 0
        self.card_dispatch = None
        self.card_target = None
        self.card_rejected = False
        self.resumed_panel = None
        self.retapping_card = False
        self.select_centers = ()
        self.upstream_confirm_dialog = getattr(exam, '_confirm_dialog', None)
        self.dialog_tap_phase = None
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
        self.feedback = self.host.action_feedback(self.box.request, action, hiro_ui=True)

    def rect(self, box):
        x, y, w, h = box
        return self.exam.Box(x, y, x + w, y + h)

    def screenshot(self):
        self.checkpoint()
        return SimpleNamespace(img=self.host.capture())

    def checkpoint(self):
        if self.host.context.tasker.stopping:
            raise ExamNoProgress('maa_exam_stopped')

    def swipe(self, x1, y1, x2, y2, duration=.3, *, hold=0.):
        # The exam context already maps Hiro's logical coordinates to the Maa capture.
        self.checkpoint()
        point = (x1, y1, x2, y2)
        duration_ms, hold_ms = round(duration * 1000), max(0, round(hold * 1000))
        if hold_ms:
            detail = held_swipe(self.host.context, point, duration_ms, hold_ms)
            success = getattr(detail, 'success', None) is True
            receipt = dict(operation='Swipe', action_id=getattr(detail, 'action_id', None))
        else:
            job = self.host.context.tasker.controller.post_swipe(*point, duration_ms).wait()
            success = job.succeeded
            receipt = dict(operation='post_swipe', job_id=job.job_id)
        self.host.log(dict(event='hiro_maa_input', point=point, sdk_success=success, **receipt))
        if not success:
            raise ExamNoProgress('maa_exam_swipe_failed')

    def recognize(self, image):
        if self.frame is not None and self.frame.img is image:
            return self.frame
        self.frame = self.recognized_frame(image, self.host.observe_live(image))
        return self.frame

    def in_exam(self, image):
        if self.recognize(image).screen is not None:
            return True
        action = self.box.pending_action
        if self.action_taps and action is not None:
            if self.feedback is not None and battle_choice_buttons(image) is not None:
                return True
            if action.kind is ActionKind.PLAY_CARD and skill_card_confirm_button(image) is not None:
                return True
            if (self.resumed_panel is not None
                    and read_action_overlay(image, action.kind, self.host.ocr, restoring=True) is not None):
                return True
            if (self.resumed_panel is not None and action.kind is ActionKind.USE_DRINK
                    and upstream_drink_actions(self.host.context, image).get('use')):
                return True
            if (action.kind is ActionKind.PLAY_CARD and self.host.card_confirmation is None
                    and self.exam._selects(image)):
                return True
        return _is_hiro_exam_page(image, hiro_module('vision.classify').classify,
                                  lesson=getattr(self.host, 'hiro_lesson_ended', None) is not None)

    def recognized_frame(self, image, screen):
        hud = screen.observation if screen is not None else None
        cards = [SimpleNamespace(rect=self.rect(box), card=SimpleNamespace(name=cid),
                                available=slot in hud.playable)
                 for slot, (box, cid) in enumerate(zip(screen.boxes, hud.hand, strict=True))] if hud else []
        drinks = [(SimpleNamespace(id=f'{slot}:{cid}', name=f'{slot}:{cid}'),
                   (*screen.drinks[slot]['center'], 1, 1)) for slot, cid in hud.drinks
                  if slot in screen.drinks] if hud else []
        return MaaExamFrame(image, screen, cards, drinks)

    def signature(self, image):
        screen = self.frame.screen if self.frame is not None and self.frame.img is image else None
        return self.host.read_progress_signature(image, screen=screen)

    def texts(self, image, y1, y2):
        if (y1, y2) == self.exam.SELECT_BAND:
            read_strip = getattr(self.host, 'read_hand_strip', None)
            if read_strip is None:
                marks, _ = read_exam_select_markers(self.host.context, image)
            else:
                marks, _ = read_exam_select_markers(self.host.context, image, read_strip=read_strip)
            labels = [self.exam.Text('SELECT', self.rect(box)) for box in marks]
            if self.executing:
                self.select_centers = tuple(label.rect.center.x for label in labels)
            return labels
        return _hiro_text_boxes(self.host.ocr(image, roi=(0, y1, image.shape[1], min(y2, image.shape[0]) - y1)))

    def dialog_top(self, image):
        header = battle_dialog_header(image)
        if header is not None:
            return header[0]
        return 100 if battle_choice_buttons(image) is not None else None

    def drink_detail(self, image):
        actions = upstream_drink_actions(self.host.context, image)
        use = actions.get('use')
        return bool(actions) or self.dialog_top(image) is not None, (
            self.exam.Text('使う', self.rect(use)) if use is not None else None)

    def confirm_dialog(self, boxes, texts):
        # _after_use calls this directly; _handle_dialogs also uses it after execution.
        action = self.box.pending_action
        title = compact_ocr_text(''.join(texts))
        phase = _action_dialog_phase(self.exam, action.kind if action is not None else None, title)
        if phase == 'auxiliary':
            texts = [title]  # Allow Hiro to recognize a split danger title and choose Cancel.
        if not self.action_taps or action is None:
            return self.upstream_confirm_dialog(boxes, texts)
        if (phase == 'dialog-confirm' and self.dialog_confirmation_sent
                or phase == 'drink-use' and self.drink_use_sent):
            return True
        if phase == 'dialog-confirm':
            # Only the upper dialog's button confirms it. A still-visible 使う belongs to the detail underneath.
            texts = [_CONFIRM_TITLES[action.kind]]
        self.dialog_tap_phase = phase or 'auxiliary'
        try:
            return self.upstream_confirm_dialog(boxes, texts)
        finally:
            self.dialog_tap_phase = None

    def pending_button(self, image, action, *, slow, expected=None):
        button = self.host.pending_dialog_button(image, action, slow=slow)
        if button is None or expected is not None and button[1] != expected:
            return False
        target, phase = button
        if (phase == 'dialog-confirm' and self.dialog_confirmation_sent
                or phase == 'drink-use' and self.drink_use_sent):
            return True
        self.tap(*self.rect(target).center, phase=phase)
        return True

    def confirm_skill_card(self, image):
        button = skill_card_confirm_button(image)
        if button is None:
            return False
        if not self.dialog_confirmation_sent:
            before = self.exam.device.screenshot()
            self.tap(*button.center, phase='dialog-confirm')
            self.exam.ops.wait_change(before, roi=button.rect.xywh, timeout=self.exam.DIALOG_SETTLE, use_signature=False)
        return True

    def dialogs(self, image=None, *, slow=False, select=True):
        image = self.screenshot().img if image is None else image
        if recover_communication(self.host, image):
            return True
        action = self.box.pending_action
        if self.action_taps and action is not None and action.kind in _CONFIRM_TITLES:
            if overlay := read_action_overlay(image, action.kind, self.host.ocr, slow=slow,
                                              restoring=self.resumed_panel is not None and not slow):
                phase, text, boxes = overlay
                if phase == 'dialog-confirm' and self.dialog_confirmation_sent:
                    return True
                # The title may have been read in the header crop while the button came from the full dialog.
                if self.confirm_dialog(boxes, [text]):
                    return True
                if self.pending_button(image, action, slow=slow, expected=phase):
                    return True
                return phase == 'dialog-confirm' and action.kind is ActionKind.PLAY_CARD and self.confirm_skill_card(image)
        if self.resumed_panel is not None and action is not None and action.kind is ActionKind.USE_DRINK:
            use = upstream_drink_actions(self.host.context, image).get('use')
            if use is not None:
                phases = {tap['phase'] for tap in self.resumed_panel['taps']}
                if phases == {'drink-open'} and not self.drink_use_sent:
                    self.tap(*self.rect(use).center, phase='drink-use')
                    return True
                return True  # The use tap was sent. Let the loop observe its result.
        if self.action_taps and action is not None and action.kind is ActionKind.PLAY_CARD and self.confirm_skill_card(image):
            return True
        if self.feedback is not None and self.action_taps and (self.dialog_top(image) is not None or slow):
            if self.feedback.read(image, choices_only=True):
                return True
            if battle_choice_buttons(image) is not None:
                if self.observe(image):
                    return True
                return False
        handled = self.exam._exam_dialogs(image, slow=slow, select=select and not self.card_rejected)
        action = self.box.pending_action
        if not handled and self.action_taps and action is not None:
            return self.pending_button(image, action, slow=slow)
        return handled

    def check_dispatch(self, upstream, frame, stale_limit):
        self.card_dispatch = None
        if self.stale_streak < stale_limit and (reason := upstream(frame)) is not None:
            self.stale_streak += 1
            return reason
        self.stale_streak = 0
        action = self.box.pending_action
        if action.kind is not ActionKind.PLAY_CARD:
            return None
        self.last_job = None
        self.exam.PLAY_RESULT['confirmed'] = False
        image = self.screenshot().img
        target = self.host.current_card_target(image, self.host.live_screen, action.source_slot)
        if target is None:
            self.card_rejected = True
            return '点牌前无法确认目标牌'
        fresh, slot, box = target
        dispatch = self.recognized_frame(image, fresh)
        dispatch.cards[slot].rect = self.rect(hiro_hand_click_box(image, box))
        self.card_dispatch = (frame, action, dispatch, slot)
        return None

    def execute(self, upstream, decision, frame):
        action = self.box.pending_action
        self.last_job = None
        if action.kind is ActionKind.PLAY_CARD:
            checked, self.card_dispatch = self.card_dispatch, None
            if checked is None or checked[0] is not frame or checked[1] != action:
                raise ExamNoProgress('maa_exam_card_dispatch_unverified')
            _, _, frame, slot = checked
            self.frame = frame
            self.card_target = frame.screen.boxes[slot]
            if slot != decision.slot:
                decision = replace(decision, action=f'play:{slot}')
        elif action.kind is ActionKind.USE_DRINK:
            self.drink_point = tuple(frame.drinks[decision.slot][1][:2])
        taps = []
        self.dispatch_taps = taps
        self.executing = True
        try:
            upstream(decision, frame)
        finally:
            self.executing = False
            self.dispatch_taps = None
            self.drink_point = None
        if action.kind is ActionKind.PLAY_CARD and self.exam.PLAY_RESULT.get('confirmed'):
            self.confirm(self.card_target)
        elif self.action_taps:
            self.feedback = self.host.action_feedback(self.box.request, action, hiro_ui=True)
        return taps

    def confirm(self, rect):
        if getattr(self.host, 'algorithm', None) == 'gakumas-engine':
            self.host.native_session.confirm_engine_card(
                self.box.request, self.box.pending_action, confirmed_tower_job(self.last_job),
                self.host.live_screen.observation, self.host.frame_id)
        self.waiting_since = time.monotonic()
        self.host.card_confirmation = ExamCardConfirmation(rect, self.waiting_since)
        if getattr(self.host, 'position_path', None) is not None:
            self.host.record_card_confirmation(self.last_job)
        self.feedback = self.host.action_feedback(self.box.request, self.box.pending_action, hiro_ui=True)

    def pending_tower_creation(self):
        return (getattr(self.host, 'algorithm', None) == 'gakumas-engine'
                and self.host.native_session.creation_receipt is not None)

    def persistent_select(self, upstream, marker):
        action = self.box.pending_action
        if action is None or action.kind is not ActionKind.PLAY_CARD or not self.action_taps:
            return upstream(marker)
        if self.pending_tower_creation():
            return False  # Wait for the generated card before retapping.
        if self.host.card_confirmation is not None or (self.resumed_panel is not None and
                any(tap['phase'] != 'card-open' for tap in self.resumed_panel['taps'])):
            return False
        point = marker.rect.center
        if abs(self.rect(self.card_target).center.x - point.x) > self.exam.SELECT_DX:
            # Follow Hiro's pre-check and deselect the other card.
            time.sleep(self.exam.SELECT_RECHECK_S)
            if not any(abs(row.rect.center.x - point.x) <= 30 and abs(row.rect.center.y - point.y) <= 30
                       for row in self.exam._selects(self.screenshot().img)):
                return False
            self.tap(*self.exam.DESELECT_TAP)
            time.sleep(self.exam.DESELECT_WAIT)
            self.no_effect = True
            return True
        job = self.last_job
        self.retapping_card = True
        try:
            handled = upstream(marker)
        finally:
            self.retapping_card = False
        if handled and self.exam.UNPLAYABLE.get('hit'):
            self.no_effect = True
        elif handled and self.last_job is not None and self.last_job != job:
            self.confirm(self.card_target)
        return handled

    def wait_change(self, upstream, signature):
        if not self.action_taps:
            # Hiro's executor lists its intended taps even when Maa's latest
            # slot check skipped dispatch. A later screen change cannot settle them.
            return False
        self.waiting_since = time.monotonic()
        changed = upstream(signature)
        self.no_effect |= not changed or bool(self.exam.UNPLAYABLE.get('hit'))
        return changed

    def tap(self, x, y, *, phase=None):
        point = int(x), int(y)
        phase = phase or self.dialog_tap_phase
        if phase == 'auxiliary':
            # For example, Hiro cancelled a dangerous dialog above the drink.
            self.host.click(point, purpose='hiro-exam')
            return
        action = self.box.pending_action
        deselect = (action is not None and action.kind is ActionKind.PLAY_CARD
                    and point == tuple(self.exam.DESELECT_TAP))
        bottle_open = point == self.drink_point
        skip_point = point == tuple(self.exam.SKIP_BUTTON.center)
        forced_skip = not self.executing and skip_point
        skip = None
        if forced_skip:
            image = self.host.image
            turns = self.box.request.state.turns_remaining
            if self.box.pending_action is not None:
                if not self.observe(image, allow_miss=True) or self.action_applied:
                    return
            live_frame = self.recognize(image)
            screen = live_frame.screen
            if (self.settlement is not None or screen is None or screen.observation.turns != turns
                    or self.refresh_live(live_frame, idle=True) is None):
                return
            from agent.route.chinai77 import current_campaign

            if getattr(advisor := current_campaign(), 'strict', False):
                advisor.blocked('exam', '连续无进展，未替 ChinAI 强制跳过')
            request = self.box.request
            legal = self.legal(request)
            skip = next((a for a in legal if a.kind is ActionKind.END_TURN), None)
            if skip is None:
                return
        if skip_point:
            target = self.host.current_skip(self.host.image, self.box.request.state.turns_remaining)
            if target is None:
                return
            point = tuple(self.rect(target).center)
        elif self.drink_point is not None:
            if point == self.drink_point:
                # Hiro reuses this coordinate after waiting for calm, including
                # the one retap. Use the actual bottle on that latest screen.
                action = self.box.pending_action
                target = self.host.current_drink_target(self.host.image, action, self.box.request.state.turns_remaining)
                if target is None:
                    return
                point = target
            elif not self.action_taps:
                return
            elif phase is None:
                phase = 'drink-use'
        if skip is not None:
            save = getattr(self.host, 'save_committed_exam', None)
            if save is not None:
                save(request, self.host.live_screen.observation)
            self.box.bind_host_action(request, skip, legal)
            action = skip
        if getattr(self.host, 'position_path', None) is not None:
            action = self.box.pending_action if not deselect and (
                self.executing or forced_skip or phase or self.retapping_card) else None
            self.host.dispatched_exam_action = action
            if action is not None:
                if phase == 'dialog-confirm':
                    self.host.exam_tap_phase = phase
                elif action.kind is ActionKind.USE_DRINK:
                    self.host.exam_tap_phase = phase or ('drink-open' if bottle_open else 'drink-use')
                elif action.kind is ActionKind.PLAY_CARD:
                    # Hiro may repeat the first tap while SELECT is absent.
                    # Only a tap on a matching SELECT is the confirmation.
                    confirms = self.retapping_card or any(abs(center - x) <= self.exam.SELECT_DX
                                                          for center in self.select_centers)
                    self.host.exam_tap_phase = 'card-confirm' if confirms else 'card-open'
                    self.host.dispatched_card_target = self.card_target
                else:
                    self.host.exam_tap_phase = 'primary'
        try:
            job = self.host.click(point, purpose='hiro-exam' if not forced_skip else 'hiro-forced-skip')
            if getattr(self.host, 'algorithm', None) == 'gakumas-engine':
                prior, self.last_job = self.last_job, None
                job = confirmed_tower_job(job)
                if job == prior:
                    raise ValueError('idol_road_native_receipt_mismatch')
            self.last_job = job
            if skip_point and action is not None and action.kind is ActionKind.END_TURN and self.last_job is not None:
                self.end_turn_job = self.last_job
            if self.dispatch_taps is not None and not deselect:
                self.dispatch_taps.append(list(point))
            if phase == 'dialog-confirm' and self.last_job is not None:
                self.dialog_confirmation_sent = True
            if phase == 'drink-use' and self.last_job is not None:
                self.drink_use_sent = True
                if getattr(self.host, 'native_session', None) is not None:
                    self.host.native_session.confirmed_drink = self.box.request.snapshot_id, self.box.pending_action
        finally:
            if getattr(self.host, 'position_path', None) is not None:
                self.host.dispatched_exam_action = None
                self.host.exam_tap_phase = None
                self.host.dispatched_card_target = None
        self.select_centers = ()
        if (self.executing or forced_skip or self.retapping_card) and not deselect:
            self.action_taps += 1
        if forced_skip:
            self.waiting_since = time.monotonic()
            self.feedback = self.host.action_feedback(self.box.request, self.box.pending_action, hiro_ui=True)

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
                self.stalled_until = time.monotonic() + self.exam.CHANGE_TIMEOUT if observed is None else None
        if isinstance(observed, ExamResult):
            if observed.terminal_step is None:
                self.box.finish_on_observed_result(request.state, action, observed.score)
            else:
                self.box.observe_transition(request.state, action, observed.terminal_step)
                self.box.record_final_score(observed.score)
            self.settlement = ExamSettlement(observed.rank, self.box.final_score, self.box.request.state.score,
                                             failed=observed.failed)
        elif isinstance(observed, ExamReobserved):
            self.box.reobserve_unsubmitted(request, action, observed.request)
        elif observed is not None:
            self.box.observe_transition(request.state, action, observed)
            self.action_applied = True
        elif fresh:
            if self.dispatched_effect_pending() or self.pending_tower_creation():
                return False
            # Hiro returns to its exam loop after a first tap without SELECT.
            # The fresh position can clear this intent without another effect wait.
            if self.action_taps and not allow_miss:
                return False
            if self.action_taps and not (unconfirmed or self.no_effect) and (
                    self.waiting_since is None
                    or time.monotonic() - self.waiting_since < self.exam.CHANGE_TIMEOUT):
                return False
            if self.host.same_live(fresh, self.host.live_screen):
                self.box.discard_unsubmitted(request, action)
                self.host.live_screen = fresh
            else:
                if not self.action_taps or (observed := self.host.reobserve_no_effect(
                        request, action, fresh, unconfirmed_image=image if unconfirmed else None)) is None:
                    return False
                self.box.reobserve_unsubmitted(request, action, observed.request)
        else:
            return False
        self.feedback, self.action_taps = None, 0
        self.no_effect = False
        self.waiting_since = None
        self.card_target = None
        self.card_rejected = False
        self.host.card_confirmation = None
        self.resumed_panel = None
        self.dialog_confirmation_sent = False
        self.drink_use_sent = False
        self.end_turn_job = None
        return True

    def recover_before_reentry(self, image):
        if not self.dispatched_effect_pending():
            return
        if self.observe(image, recover_stalled=True):
            return
        action = self.box.pending_action
        if (self.stalled_recovery is not None and self.stalled_recovery[0] == (self.box.request.snapshot_id, action)
                and self.stalled_until is not None and time.monotonic() < self.stalled_until):
            return
        if self.recognize(image).screen is None:
            # Another loop can finish a choice or confirmation on its recognized panel.
            if battle_choice_buttons(image) is not None:
                return
            overlay = read_action_overlay(image, action.kind, self.host.ocr, restoring=True)
            if overlay is not None and (overlay[0] == 'dialog-confirm' and not self.dialog_confirmation_sent
                                        or overlay[0] == 'drink-use' and not self.drink_use_sent):
                return
            if (action.kind is ActionKind.PLAY_CARD and not self.dialog_confirmation_sent
                    and skill_card_confirm_button(image) is not None):
                return
        self._stop_unreconciled()

    def _stop_unreconciled(self):
        self.host.log(dict(event='hiro_exam_dispatched_action_unreconciled', job=self.last_job,
                           snapshot_id=self.box.request.snapshot_id, action=_key(self.box.pending_action)))
        raise ExamNoProgress('hiro_exam_dispatched_action_unreconciled')

    def ended(self, image):
        if self.settlement is not None:
            return True
        hiro_lesson_ended = getattr(self.host, 'hiro_lesson_ended', None)
        lesson_finished = hiro_lesson_ended(image) if hiro_lesson_ended is not None else False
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
            self.box.record_final_score(result['score'], observed_result=True)
        self.settlement = ExamSettlement(result['rank'], result['score'], state.score, failed=result.get('failed', False))
        return True

    # Hiro ExamStateSource and ExamAdvisor contracts.
    def begin(self, context):
        self.session = context['session']
        self.stale_streak = 0

    def read(self, frame, memory):
        action = self.box.pending_action
        idle = action is None
        prior_recovery = self.stalled_recovery
        attempted, attempted_frame = prior_recovery or (None, None)
        evidence = None
        receipt = None
        if (action is not None and action.kind is ActionKind.PLAY_CARD and self.dispatched_effect_pending()
                and self.host.card_confirmation is not None and self.waiting_since is not None
                and time.monotonic() - self.waiting_since >= self.exam.CHANGE_TIMEOUT
                and getattr(self.host, 'recover_stalled_exam_action', None) is not None):
            receipt = self.box.request.snapshot_id, action
            if (frame.screen is not None and frame.screen.observation.frame_id != attempted_frame
                    and (receipt != attempted or self.stalled_until is not None
                         and time.monotonic() <= self.stalled_until and len(self.stalled_attempts) == 1)):
                evidence = self._stable_recovery_scene(frame, receipt)
        self.reconciling = frame.screen is not None and not self.observe(
            frame.img, allow_miss=True, recover_stalled=evidence is not None, recovery_evidence=evidence)
        if self.stalled_recovery != prior_recovery:
            # Inspection can change the active panel and capture fresh frames.
            # This frame predates it even if the pending action was reconciled.
            self.reconciling = True
        elif (self.reconciling and receipt is not None and receipt == attempted and self.stalled_until is not None
               and time.monotonic() >= self.stalled_until and frame.screen.observation.frame_id != attempted_frame
              and not self._recovery_interstitial(frame.img)):
            self._stop_unreconciled()
        if frame.screen is None or self.reconciling or self.settlement is not None:
            return None, 'maa_observation_pending'
        request = self.box.request
        if request.decision_kind is not DecisionKind.LIVE:
            return None, 'maa_choice_pending'
        request = self.refresh_live(frame, idle=idle)
        if request is None:
            return None, 'maa_idle_position_not_aligned'
        memory.observe_turn(frame.remaining)
        # Use the physical bottle slot as part of the identity Hiro maps.
        native = getattr(self.host, 'native_rules', None)
        drink_ids = native.drink_forms if native is not None else {}
        drinks = [SimpleNamespace(slot=slot, drink_id=drink_ids.get(cid), name=cid, binding=f'{slot}:{cid}')
                  for slot, cid in request.drink_slots]
        candidates = {key: action for action in self.legal(request)
                      if (key := _key(action)) is not None and key not in memory.blocked}
        save_position = getattr(self.host, 'save_committed_exam', None)
        if save_position is not None:
            save_position(request, frame.screen.observation)
        if not candidates:
            return None, 'maa_no_legal_visible_action'
        hud = frame.screen.observation
        if getattr(self, 'session', None) is not None:
            sink = getattr(getattr(self.session, 'trace', None), 'save', None)
            raw_score = hud.score if hud.rejected_score is None else hud.rejected_score
            observation = self.session.observe(scene='HIF_EXAM', img=frame.img, ready=True,
                save_frame=getattr(sink, 'screenshots_enabled', False), fields={
                'remaining_turns': hud.turns, 'hp': hud.stamina, 'genki': hud.genki,
                'score': raw_score,
                'hand': [{'slot': slot, 'card_id': cid, 'available': slot in hud.playable}
                         for slot, cid in enumerate(hud.hand)],
                'estimated_upgrade_slots': sorted(hud.estimated_upgrade_slots),
                'drinks': [{'slot': slot, 'drink_id': drink_ids.get(cid)} for slot, cid in hud.drinks],
                'buffs': dict(hud.statuses),
            })
            if path := getattr(observation, 'screenshot', None):
                self.host.log(dict(event='hiro_exam_frame_evidence', frame_id=hud.frame_id,
                                   screenshot=path, previous_job=self.last_job, raw_score=raw_score,
                                   strategy_score=request.state.score))
        return SimpleNamespace(hand=self.card_forms(request, hud.hand),
                               drinks=drinks, legal_actions=lambda: tuple(candidates), candidates=candidates), 'screen'

    def card_forms(self, request, visible):
        """Supply Hiro's effect check with the master form bound to each physical slot."""
        from .idol_road_battle import _wire_card

        if not visible:
            return []
        cards = {card.instance_id: card for card in request.state.deck.hand}
        slots = {slot: cards[guid] for guid, slot in request.card_slots}
        session = getattr(self.host, 'native_session', None)
        native_forms = ({guid: (identifier, upgrade) for guid, identifier, upgrade, _ in session.native.cards_info()}
                        if session is not None else None)
        hand = []
        for slot, identifier in enumerate(visible):
            card = slots.get(slot)
            form = (None, None)
            if card is not None and card.card_id == identifier:
                if native_forms is not None:
                    form = native_forms.get(card.instance_id, form)
                else:
                    try:
                        form = _wire_card(self.host.kernel, card.card_id, card.upgraded)
                    except ValueError:
                        pass  # Hiro uses its conservative effect check for an unknown form.
            hand.append(SimpleNamespace(card_id=form[0], upgrade=form[1]))
        return hand

    def screen_slot(self, upstream, frame, state, decision):
        if decision.kind != 'drink':
            return upstream(frame, state, decision)
        target = next((drink.binding for drink in state.drinks if drink.slot == decision.slot), None)
        slot = next((index for index, (drink, _) in enumerate(frame.drinks) if drink.id == target), None)
        if slot is None:
            # Hiro blocks the unlocatable action for this turn. Release the
            # Maa intent through the same hook as a rejected stale preflight.
            self.exam._not_executed(self, decision.action, '局面与画面对不上：飲料槽未定位')
        return slot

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
            frame.screen, frame.cards, frame.drinks = updated.screen, updated.cards, updated.drinks
        self.card_rejected = False
        return self.box.request

    def confidence(self):
        return 'screen'

    def animate(self, upstream, image):
        if self.card_rejected or (self.reconciling and self.recognize(image).screen is not None):
            return False
        action = self.box.pending_action if self.action_taps and self.last_job is not None else None
        if action is not None and self.stalled_recovery is not None and self.stalled_recovery[0] == (
                self.box.request.snapshot_id, action):
            return False
        if action is not None and action.kind is ActionKind.END_TURN and (progress := self.signature(image)) is not None:
            (turns, stamina, genki), positions = progress
            # An identity or score can be unreadable after the next hand has
            # landed. Let observation reconcile the receipt without stage taps.
            if positions and None not in (turns, stamina, genki) and turns < self.box.request.state.turns_remaining:
                return False
        return upstream(image)

    def previews(self, state):
        return None

    def executed(self, action, result=None):
        # The source receives (Action, ExecutionResult); the optional advisor
        # hook also receives the action key alone for the same move.
        if result is not None and self.action_taps:
            self.host.log(dict(event='hiro_maa_action', action=action.legal_key(),
                               job_id=self.last_job, observed_change=result.ok,
                               card_confirmation_sent=self.host.card_confirmation is not None))

    def not_executed(self, key, why):
        """Release Hiro's rejected intent before its next observation."""
        action = self.box.pending_action
        if (action is None or _key(action) != key or self.action_taps or self.resumed_panel is not None
                or self.dialog_confirmation_sent or self.drink_use_sent):
            return
        self.box.discard_unsubmitted(self.box.request, action)
        self.card_dispatch = None
        self.card_rejected = action.kind is ActionKind.PLAY_CARD
        self.host.log(dict(event='hiro_maa_unsubmitted_action_discarded', action=key, reason=why))

    def end(self, result):
        pass

    def on_round_start(self, number, context):
        pass

    def decide(self, state, memory, previews, legal):
        selected = self.box.choose(self.box.request, tuple(state.candidates.values()))
        contract = next(action for action in legal if action.legal_key() == _key(selected))
        return self.exam.DecisionContract(contract, source='bench')

    def on_round_end(self, result):
        pass


class MaaExamFrame:
    def __init__(self, image, screen, cards, drinks):
        self.img, self.screen, self.cards, self.drinks = image, screen, cards, drinks
        self.t = time.monotonic()
        hud = screen.observation if screen is not None else None
        self.remaining, self.hp, self.genki = (hud.turns, hud.stamina, hud.genki) if hud else (None, None, None)
        self.score = hud.score if hud else None

    @property
    def signature(self):
        return self.remaining, self.hp, self.genki, tuple((c.card.name, c.available) for c in self.cards), tuple(
            drink.id for drink, _ in self.drinks), self.score


@contextmanager
def maa_exam_session(log, session=None):
    if session is not None:
        yield session
        return
    plugins = hiro_module('plugin_record')
    with TemporaryDirectory(prefix='gkh-hiro-exam-') as directory:
        trace = SimpleNamespace(dir=Path(directory), seq=0)

        def next_seq():
            trace.seq += 1
            return trace.seq

        def write(step):
            if step.execution is not None:
                log(dict(event='hiro_exam_step', seq=step.seq, notes=step.notes,
                         timings_ms=step.timings_ms, execution=step.execution.to_dict()))

        trace.next_seq, trace.write, trace.save_frame = next_seq, write, lambda *_: None
        with _perception(plugins, RECORD=plugins.Record()):
            yield hiro_module('loop.session').Session(trace, clock=time.monotonic, sleep=time.sleep)


def _is_hiro_exam_page(image, classify, *, lesson=False):
    if lesson:
        # Hiro's practice handler also recognizes the turns HUD during a SELECT preview.
        vision = hiro_module('vision.hajime')
        return vision.lesson_goal(image) is not None or vision.lesson_turns_shown(image)
    hit = classify(image)
    return hit is not None and hit.name in ('EXAM', 'HIF_EXAM', 'TOWER_EXAM')


def _settled_exam_frame(screenshot):
    settle = hiro_module('produce.hif').EXAM_END_SETTLE
    return hiro_module('produce.ops').wait_stable(shoot=screenshot, timeout=settle).img


def _run_with_scene_reread(run, screenshot, ended, in_exam, settled, log, *, before_reentry=None):
    run()
    if settled():
        return
    image = screenshot()
    if ended(image):
        return
    if not in_exam(image):
        image = _settled_exam_frame(screenshot)
        if ended(image) or not in_exam(image):
            return
    if before_reentry is not None:
        before_reentry(image)
        if settled():
            return
    log(dict(event='hiro_exam_reentered', reason='current_exam_still_visible'))
    run()
    if not settled() and not ended(screenshot()):
        ended(_settled_exam_frame(screenshot))


def game_recommendation(host, *, opening_drinks=False):
    """Select from Hiro's observed slots using the game's visual recommendation."""
    from .exam_hand import anchor_exam_hand

    started = time.monotonic()

    def choose(frame, state):
        nonlocal opening_drinks
        if opening_drinks:
            bottle = next((key for drink in state.drinks if (key := f'drink:{drink.slot}') not in state.blocked),
                          None)
            if bottle is not None:
                return bottle
            opening_drinks = False
        visible = [(slot, card) for slot, card in enumerate(frame.cards)
                   if card is not None and card.available and f'play:{slot}' not in state.blocked]
        if not visible:
            return 'skip' if 'skip' not in state.blocked else None
        match = host.context.run_recognition('ProduceRecognitionCards', frame.img)
        rows = getattr(match, 'all_results', ()) if getattr(match, 'hit', False) else ()
        rows = anchor_exam_hand(frame.img, rows, host) or rows
        ranked = []
        for row in rows:
            if row.label not in ('suggestions', 'cards'):
                continue
            x, _, w, _ = row.box
            center = x + w / 2
            slot, card = min(visible, key=lambda pair: abs(pair[1].rect.center.x - center))
            if abs(card.rect.center.x - center) <= min(w, card.rect.x2 - card.rect.x1) / 2:
                ranked.append((row.label == 'suggestions', row.score, slot))
        if ranked:
            recommended, _, slot = max(ranked)
            if recommended or len(visible) == 1 or time.monotonic() - started >= 15.:
                return f'play:{slot}'
        if len(visible) == 1 or time.monotonic() - started >= 15.:
            return f'play:{visible[0][0]}'
        return None

    return choose


def run_maa_exam(host, box, legal, *, label, session=None, formation_max_stamina=None):
    exam = hiro_module('exec.exam')
    memory = hiro_module('brain.state').ExamMemory
    bridge = MaaExam(exam, host, box, legal)
    if (saved := getattr(host, 'resume_panel', None)) is not None:
        bridge.restore_panel(saved)
        host.resume_panel = None
    binding = SimpleNamespace(screen=SimpleNamespace(shot=bridge.screenshot), device=bridge,
                              checkpoint=bridge.checkpoint, clock=time.monotonic, sleep=time.sleep)
    def new_memory(name):
        state = memory(exam=name)
        if panel := getattr(host, 'opening_panel', None):
            hiro_module('exec.schedule_probe').apply_panel(panel, None, state)
        if formation_max_stamina is not None and state.set_max_hp(formation_max_stamina, 'tower_formation'):
            host.log(dict(event='exam_max_hp', exam=name, max_hp=state.max_hp, source=state.max_hp_source))
        return state

    brain = SimpleNamespace(profile=None, new_memory=new_memory, commit=lambda *_: None)
    def record(event, **data):
        data.pop('image', None)
        if event == 'exam_stalled' and bridge.frame is not None:
            trace = getattr(session, 'trace', None)
            sink = getattr(trace, 'save', None)
            if sink is not None:
                path = sink('failure_scene', trace.next_seq(), bridge.frame.img)
                if path is not None:
                    data.update(last_recognized_frame=path, previous_job=bridge.last_job)
        host.log(dict(event=event, **data))

    recorder = SimpleNamespace(log=record)
    strategy = hiro_module('strategy')
    config = strategy.Strategy()
    with (hiro_binding(binding), hiro_maa_vision(host.ocr), _guard_exam_clicks(host, label),
          maa_exam_session(host.log, session) as session,
          _perception(strategy, current=lambda: config)):
        execute, persistent_select, wait_change = exam._execute, exam._select_retap, exam._wait_change
        stale_before_tap, stale_limit = exam._stale_before_tap, exam.STALE_MAX
        screen_slot = exam._screen_slot
        animation = exam._anim_tap
        with _perception(exam, Frame=bridge.recognize, _lite_sig=bridge.signature, _roi_texts=bridge.texts,
                         _dialog_top=bridge.dialog_top, _drink_detail=bridge.drink_detail,
                         _handle_dialogs=bridge.dialogs, _confirm_dialog=bridge.confirm_dialog,
                         _usable=lambda frame: frame.screen is not None,
                         # Always run Maa's last check. The bridge keeps Hiro's own stale retry limit.
                         STALE_MAX=float('inf'),
                         _stale_before_tap=lambda frame: bridge.check_dispatch(stale_before_tap, frame, stale_limit),
                         _execute=lambda *args: bridge.execute(execute, *args),
                         _screen_slot=lambda *args: bridge.screen_slot(screen_slot, *args),
                         _select_retap=lambda marker: bridge.persistent_select(persistent_select, marker),
                         _wait_change=lambda signature: bridge.wait_change(wait_change, signature),
                         _anim_tap=lambda image: bridge.animate(animation, image),
                         SIG_FIELDS=(*exam.SIG_FIELDS, 'score'),
                         _RETAP={'pos': None, 'n': 0, 't0': 0.}, _STRIP={'img': None, 'sel': []}):
            def run():
                exam.run_exam(brain, label, recorder, bridge.ended, session=session, source=bridge, advisor=bridge)

            _run_with_scene_reread(run, lambda: bridge.screenshot().img, bridge.ended, bridge.in_exam,
                                    lambda: bridge.settlement is not None, host.log,
                                    before_reentry=bridge.recover_before_reentry)
    if bridge.settlement is None:
        raise ExamNoProgress('hiro_exam_ended_without_game_result')
    return bridge.settlement


def run_maa_screen_exam(host, read_result, *, label, retry=False, session=None, capture=None, classify=None,
                        policy='hiro-screen', opening_drinks=False):
    """Hiro's screen-only state source and offline rules on the existing Maa task."""
    from .hiro_maa_device import HiroMaaDevice, hiro_maa_route
    from .high_score.policy_factory import build_battle_policy

    exam = hiro_module('exec.exam')
    screen_exam = hiro_module('defaults.exam_state')
    base_source = screen_exam.ScreenExamStateSource
    drink_view = hiro_module('brain.cards').drink_view
    drink_columns = {x: slot for slot, (x, _) in enumerate(hiro_module('vision.items').DRINK_CENTERS)}
    screen_cache = getattr(host, '_screen_attempt_cache', None)
    brain, advisor, recommend = build_battle_policy(policy, backend='screen', host=host,
                                                   opening_drinks=opening_drinks)

    def physical_drinks(frame):
        # Hiro supplies one box per recognized bottle. Empty slots are absent
        # from that list, and two bottles may have the same master ID.
        return {slot: (index, drink) for index, (drink, (x, _, width, _)) in enumerate(frame.drinks)
                if drink is not None and (slot := drink_columns.get(x + width // 2)) is not None}

    class ScreenSource(base_source):
        exam_seen = False

        def read(self, frame, memory):
            raw = getattr(frame, 'raw', None) or screen_exam.read_screen(frame.img)
            frame.raw = host.fill_hiro_hand_slots(frame.img, raw, frame.cards)
            if frame.raw is not raw:
                frame._hand = frame.raw['hand']
            state, cause = super().read(frame, memory)
            if state is None:
                return state, cause
            if screen_cache is not None and not self.exam_seen:
                screen_cache.screen_exam_opened()
                self.exam_seen = True
            state.drinks = [drink_view(slot, drink) for slot, (_, drink) in physical_drinks(frame).items()]
            if recommend is None:
                return state, cause
            choice = recommend(frame, state)
            if choice is None:
                return None, 'game_recommendation_unread'
            state.legal_actions = lambda: (choice,)
            return state, cause

    def authorize():
        if not host._authorized():
            raise ValueError('the active Maa input endpoint changed')

    result = None

    def ended(image):
        nonlocal result
        result = read_result(image)
        return result is not None

    device = HiroMaaDevice(host.context if capture is not None else host.base, authorize, log=host.log)
    if capture is not None:
        device._capture = capture
    shot = device.screenshot

    def screenshot():
        image = shot()
        host.check_tower_date(image)
        return image

    device.screenshot = screenshot
    recorder = SimpleNamespace(log=lambda event, **data: host.log(dict(event=event, **{
        key: value for key, value in data.items() if key != 'image'})))
    with (hiro_maa_route(device, host.ocr, dialog_words=_exam_dialog_words(label)),
          maa_exam_session(host.log, session) as session,
          ExitStack() as providers):
        tower_vision = providers.enter_context(maa_tower_ranking()) if label.startswith('tower-') else None
        if hasattr(exam, 'pick_advisor'):
            strategy = hiro_module('strategy')
            config = strategy.Strategy()
            providers.enter_context(_perception(strategy, current=lambda: config))
        if retry:
            host.enter_same_formation_retry()
        source = ScreenSource()
        upstream_slot = exam._screen_slot

        def screen_slot(frame, state, decision):
            if decision.kind != 'drink':
                return upstream_slot(frame, state, decision)
            visible = physical_drinks(frame).get(decision.slot)
            intended = next((drink for drink in state.drinks if drink.slot == decision.slot), None)
            if visible is not None and intended is not None and visible[1].id == intended.drink_id:
                return visible[0]
            return None

        providers.enter_context(_perception(exam, _screen_slot=screen_slot))

        def run():
            exam.run_exam(brain, label, recorder, ended, session=session, source=source, advisor=advisor)

        def in_exam(image):
            classifier = classify or hiro_module('runtime.tower_play').tower_classify
            if tower_vision is not None:
                if tower_vision.is_tower_exam_in_run(image):
                    return True
                hit = classifier(image)
                if hit is not None and hit.name != 'unknown':
                    return hit.name in ('EXAM', 'HIF_EXAM', 'TOWER_EXAM')
                return maa_tower_exam_hud(image, tower_vision, getattr(host, 'context', None))
            return (_is_hiro_exam_page(image, classifier, lesson=label.startswith('hajime-lesson'))
                    or label == 'cultivation-recommended' and _is_hiro_exam_page(image, classifier, lesson=True))

        _run_with_scene_reread(run, screenshot, ended, in_exam, lambda: result is not None, host.log)
    if result is None:
        raise ExamNoProgress('hiro_exam_ended_without_game_result')
    return result
