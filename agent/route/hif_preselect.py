"""Read-only idol selection and a single guarded Step 1 advance for H.I.F. qualifying."""

import re
import unicodedata
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from agent.live_decision.hiro_runtime import hiro_module

from .hif_portrait import preview_portrait
from .hiro_cultivation import _replace

_MANUAL_SECONDS = 120
_INTERVAL = .6
_NEXT = 'Produce.Step1.ButtonNext'
_STEP1 = 'Produce.TextStepIndicator1'
_STEP2 = 'Produce.TextStepIndicator2'
_QUALIFY = 'Produce.ButtonHifQualify'
_LOGO = 'Produce.LogoHif'
_CONFIRM = 'Produce.IdolOverview.ButtonConfirm'
_HOME_HINT = '请从游戏首页启动任务，等进入 H.I.F. 选拔编成第 1 步再手选偶像。'


def _stop(message):
    raise hiro_module('runtime.loop').ResumeBlocked('HIF 选人：' + message)


def _emit(log, state, message, **fields):
    event = dict(event='hif_preselect', state=state, message=message, **fields)
    if log is not None:
        log(event)
    return event


def _shot(rt):
    # tick()/drive() also handle interruptions and may tap while the player is selecting.
    rt.checkpoint()
    previous = rt.screen.frame
    sequence = rt.raw_device.sequence
    frame = rt.screen.shot()
    if (rt.screen.frame is not frame or rt.raw_device.sequence <= sequence
            or previous is not None and (previous is frame or frame.t <= previous.t)):
        _stop('没有取得新的游戏画面，已停止。')
    return frame


def _page(opening, frame):
    if getattr(frame.img, 'shape', None) != (1280, 720, 3):
        return 'unknown'
    find = opening.nav.find
    if find(frame, 'Produce.TextAPInsufficient') is not None:
        return 'insufficient'
    if frame.has_dialog:
        return 'dialog'
    if find(frame, _CONFIRM) is not None:
        return 'list' if find(frame, 'Common.ButtonConfirmNoIcon') is not None else 'unknown'
    if opening.nav.at_home(frame):
        return 'home'
    if find(frame, _LOGO) is not None:
        return 'scenario'
    if any(find(frame, key) is not None for key in
           ('Produce.LogoHajime', 'Produce.LogoNia', 'Produce.ButtonHifFinalsStart',
            'Produce.TextStepIndicator3', 'Produce.TextStepIndicator4Or2')):
        return 'other'
    if find(frame, _STEP1) is not None:
        if find(frame, 'Common.ButtonConfirmNoIcon') is not None:
            return 'dialog'
        if opening.on_start_confirm(frame):
            return 'other'
        if find(frame, _STEP2) is not None:
            return 'unknown'
        return 'step1'
    if find(frame, _STEP2) is not None and not opening.on_start_confirm(frame):
        return 'step2'
    return 'unknown'


def _heading(frame):
    """Only the page heading can prove the mode on an already open Step 1."""
    labels = []
    for row in frame.texts:
        if row.rect.center.y >= 100:
            continue
        label = re.sub(r'[\s.・:：/／\-()（）【】]', '',
                       unicodedata.normalize('NFKC', row.text).upper()).replace('戰', '戦').replace('拔', '抜')
        if '本戦' in label or '開始確認' in label or 'NIA' in label:
            return 'conflict'
        if row.conf >= .8:
            labels.append((label, row.rect))
    if any(label in ('HIF選抜', 'HIF選抜編') for label, _ in labels):
        return 'qualify'
    if any(-5 <= right.x1 - left.x2 <= 35 and abs(left.center.y - right.center.y) <= 10
           for logo, left in labels if logo == 'HIF'
           for mode, right in labels if mode == '選抜'):
        return 'qualify'
    return 'unverified'


def _entry(opening, frame):
    page = _page(opening, frame)
    if page == 'home':
        return False
    if page == 'step1' and _heading(frame) == 'qualify':
        return True
    _stop('当前页面无法确认是 H.I.F. 选拔编成第 1 步。' + _HOME_HINT)


def preselect_entry(rt):
    """Before any home navigation, distinguish a proven direct entry from the home route."""
    return _entry(hiro_module('runtime.opening'), _shot(rt))


def verify_start_items(frame, segment, formation):
    """Check both boosts on the same frame used for the AP quote, without retapping."""
    import cv2

    opening = hiro_module('runtime.opening')
    ui = hiro_module('vision.ui_templates')
    explain = 'HIF 开局：未能确认两项加成道具的勾选状态，已在提交 AP 前停止。'
    if frame.has_dialog or frame.img.shape != (1280, 720, 3):
        raise ValueError(explain)
    if segment == 'main' and opening._finals_start(frame):
        start = opening.nav.find(frame, 'Produce.ButtonHifFinalsStart')
    elif segment in ('main', 'qualify') and opening.nav.find(frame, 'Produce.TextStepIndicator4Or2') is not None:
        start = opening.nav.find(frame, 'Produce.Step4.ButtonProduceStart')
    else:
        start = None
    if start is None:
        raise ValueError(explain)
    centers = []
    for kind, setting in (('Note', 'note_boost'), ('Pt', 'pt_boost')):
        matches = ui.tpl('Produce.Step4.Checkbox' + kind + 'Boost').find_all(frame.img, threshold=.60)
        if len(matches) != 1:
            raise ValueError(explain)
        box = matches[0]
        rect = box.rect
        if rect.y2 >= start.rect.y1:
            raise ValueError(explain)
        centers.append(tuple(rect.center))
        checked = ui.checkbox_checked(frame.img, box)
        if checked is False:
            # Hiro also returns False for partially obscured ticks. Require a clear empty box.
            roi = frame.img[rect.y1:rect.y2, rect.x1:rect.x2]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, (10, 50, 50), (25, 255, 255))
            if box.score < .80 or orange.mean() / 255 > .15 or hsv[..., 1].mean() > 45:
                raise ValueError(explain)
        if type(checked) is not bool or type(formation.get(setting)) is not bool:
            raise ValueError(explain)
        if checked is not formation[setting]:
            raise ValueError('HIF 开局：加成道具的勾选状态与设置不符，已在提交 AP 前停止。')
    (left, y1), (right, y2) = centers
    if abs(right - left - 88) > 6 or abs(y1 - y2) > 4:
        raise ValueError(explain)


@dataclass(frozen=True)
class _Target:
    title: str
    idol: str
    siblings: frozenset
    characters: frozenset


def _target(skin):
    selector = hiro_module('produce.idol_select')
    names = selector.card_names(skin)
    if names and all(names):
        target = _Target(*names, selector.sibling_titles(skin), selector._all_charas())
        if target.idol in target.characters and target.title not in target.siblings:
            return target
    return None


def _pair(frame, target):
    # Same upper-right selected-card panel as Hiro. Never combine text across
    # the overview, the carousel, different panels, or different frames.
    title_key = hiro_module('produce.idol_scan')._title_key
    fold = hiro_module('vision.textnorm').fold
    title = idol = None
    for row in frame.texts:
        rect = row.rect
        if not (rect.center.x > 300 and rect.center.y < 200):
            continue
        text = row.text.strip()
        key, character = title_key(text), fold(text)
        if key == target.title:
            if title is not None or not row.conf >= .8:
                return None
            title = rect
        elif character == target.idol:
            if idol is not None or not row.conf >= .8:
                return None
            idol = rect
        elif key in target.siblings or character in target.characters or text.startswith(('[', '【', '［', '「')):
            return None
    if title is None or idol is None:
        return None
    if (not 10 <= idol.center.y - title.center.y <= 60
            or min(title.x2, idol.x2) <= max(title.x1, idol.x1)
            or min(abs(title.x1 - idol.x1), abs(title.center.x - idol.center.x)) > 38):
        return None
    return (*title.center, *idol.center)


def _selection(opening, frame, target, direct):
    heading = _heading(frame)
    if heading == 'conflict' or direct and heading != 'qualify':
        return None
    pair = _pair(frame, target)
    if pair is None:
        return None
    button = opening.nav.find(frame, _NEXT)
    if (button is None or opening.step1_next_disabled(frame.img)
            or hiro_module('vision.ui_templates').primary_button_enabled(frame.img, button) is not True):
        return None
    return tuple(button.rect.center), pair


def _portrait(frame, skin):
    hint = preview_portrait(frame.img, skin)
    if hint['status'] == 'candidate':
        x, y, _, bottom = hint['box']
        column = 1 + round((x - 30) / 170)
        message = f'候选在当前画面第 {column} 列，距顶部约 {(y + bottom) / 2560:.0%}。头像仅供定位，尚未确认选中。'
    elif hint['reason'] == 'frame_clipped':
        message = '当前列表画面过曝，无法可靠定位头像。'
    elif hint['reason'] in ('reference_clipped', 'missing_reference', 'bad_reference'):
        message = '缺少清晰的参考头像，无法可靠定位。'
    else:
        message = '当前列表没有唯一可靠的头像候选。'
    return _emit(None, 'portrait', message, page='list', portrait=hint)


def preview_frame(frame, skin):
    """Inspect one Hiro frame. No selection is authorized by this result."""
    opening = hiro_module('runtime.opening')
    page = _page(opening, frame)
    if page == 'list':
        return _portrait(frame, skin)
    if page == 'home':
        return _emit(None, 'home', '当前为游戏首页，尚未选人。', page=page)
    if page == 'step1':
        target = _target(skin)
        if target is not None and _heading(frame) != 'conflict' and _pair(frame, target) is not None:
            return _emit(None, 'selected', '当前帧卡名和偶像名一致，仍须核实选拔场景和下一帧。',
                         page=page, heading=_heading(frame))
    return _emit(None, 'rejected', '当前画面无法确认目标卡和偶像。', page=page)


def preview_preselection(rt, skin, *, log=None):
    result = preview_frame(_shot(rt), skin)
    if log is not None:
        log(result)
    return result


def _dispatch_once(rt, point, check, send):
    """Hiro's guard can refresh the screen between deciding and dispatching."""
    dispatch = rt.raw_device.tap
    original, first_sequence = rt.screen.frame, rt.raw_device.sequence
    sent = False

    def checked(x, y):
        nonlocal sent
        current, seq = rt.screen.frame, rt.raw_device.sequence
        if (sent or point != (x, y) or current is None
                or current is original and seq != first_sequence
                or current is not original and (seq <= first_sequence or current.t <= original.t)
                or not check(current) or rt.screen.frame is not current or rt.raw_device.sequence != seq
                or not 0 <= rt.clock() - current.t <= 3):
            _stop('点击前页面或目标发生变化，已停止。')
        sent = True
        return dispatch(x, y)

    with _replace(rt.raw_device, 'tap', checked):
        send()
    if not sent:
        _stop('未确认本次点击已发出，已停止，不重试。')


def _qualifier(opening, frame):
    if _page(opening, frame) != 'scenario':
        return None
    if any(opening.nav.find(frame, name) is not None for name in
           ('Produce.LogoHajime', 'Produce.LogoNia', 'Produce.ButtonResume', 'Produce.BreakProduceDialog.Title')):
        return None
    button = opening.nav.find(frame, _QUALIFY)
    if button is not None:
        x, y = button.rect.center
        if 0 < x < 360 and 720 < y < 1100:  # Qualifying is the left choice. Finals are on the right.
            return button
    return None


def _choose_qualifier(opening, rt):
    # An enrolled route needs positive evidence of the H.I.F. logo and a
    # successfully dispatched qualifier tap. Requested mode alone proves neither.
    frame = _shot(rt)
    button = _qualifier(opening, frame)
    if button is None:
        _stop('无法同时确认 H.I.F. 剧本与选拔按钮。' + _HOME_HINT)
    point = tuple(button.rect.center)

    def unchanged(current):
        match = _qualifier(opening, current)
        return match is not None and tuple(match.rect.center) == point

    _dispatch_once(rt, point, unchanged, lambda: opening.nav.tap_match(rt, button))


def _stable(first, second):
    return (first is not None and second is not None and first[0] == second[0]
            and all(abs(a - b) <= 8 for a, b in zip(first[1], second[1])))


def _wait_for_choice(opening, rt, skin, target, direct, log):
    deadline = rt.clock() + _MANUAL_SECONDS
    last_observed = rt.clock()
    previous = None
    previous_time = None
    waiting = False
    seen_step = direct
    last_hint = None
    next_hint = 0.
    while rt.clock() < deadline:
        frame = _shot(rt)
        page = _page(opening, frame)
        if page == 'insufficient':
            _stop('AP 不足，已停止，不补充 AP。')
        if page == 'dialog':
            _stop('选人时出现弹窗，未自动确认。请检查游戏画面后重新启动任务。')
        if page in ('home', 'step2', 'other') or page == 'scenario' and seen_step:
            _stop('已离开选拔编成第 1 步，助手没有继续操作。' + _HOME_HINT)
        if page in ('step1', 'list'):
            last_observed = frame.t
        elif rt.clock() - last_observed > (4 if seen_step else opening.STEP_TIMEOUT):
            _stop('无法持续确认选拔编成画面，已停止。' + _HOME_HINT)
        if page == 'step1' and _heading(frame) == 'conflict':
            _stop('当前编成与 H.I.F. 选拔不符。' + _HOME_HINT)
        seen_step = seen_step or page in ('step1', 'list')
        choice = _selection(opening, frame, target, direct) if page == 'step1' else None
        if _stable(previous, choice) and 0 < frame.t - previous_time <= 4 and rt.clock() < deadline:
            _emit(log, 'verified', f'已连续两帧确认【{target.title}】{target.idol}，正在进入支援卡编成。')

            def unchanged(current):
                return (_page(opening, current) == 'step1'
                        and _stable(choice, _selection(opening, current, target, direct))
                        and rt.clock() < deadline)

            _dispatch_once(rt, choice[0], unchanged, lambda: opening._tap_step1_next(rt, frame))
            return
        previous, previous_time = choice, frame.t
        if not waiting and choice is None and page in ('step1', 'list'):
            waiting = True
            _emit(log, 'waiting', f'请手选【{target.title}】{target.idol} 并点「決定」，停在编成第 1 步。'
                  '助手等待期间只读画面，不点击或滑动。连续两帧核实成功后自动继续，最多等 120 秒。')
        if page == 'list' and log is not None and rt.clock() >= next_hint:
            result = _portrait(frame, skin)
            hint = result['portrait']
            key = (hint['reason'], hint['box'])
            if key != last_hint:
                log(result)
                last_hint = key
            next_hint = rt.clock() + 1
        rt.sleep(_INTERVAL)
    _stop('等待手选超时，未确认目标卡或「次へ」未启用。' + _HOME_HINT)


def _support_step(opening, rt, log):
    deadline = rt.clock() + opening.STEP_TIMEOUT
    while rt.clock() < deadline:
        rt.sleep(_INTERVAL)
        page = _page(opening, _shot(rt))
        if page == 'step2':
            _emit(log, 'advanced', '已确认进入支援卡编成。')
            return
        if page not in ('step1', 'unknown'):
            break
    _stop('点过一次「次へ」后未确认支援卡编成，已停止，不再补点。')


@contextmanager
def guard_preselected(opening, rt, skin, *, log=None, preview=False):
    """Scope the no-scroll selector to a single ordinary qualifying opening."""
    if preview:
        result = preview_preselection(rt, skin, log=log)
        _stop('只读预览结束。' + result['message'])
    target = _target(skin)
    if target is None:
        _stop('无法从主表唯一核对目标卡与偶像，已停止。')
    enter_produce, select_hif = opening.enter_produce, opening.select_hif
    direct = None
    chosen = False

    def enter(runtime, *, new, **kwargs):
        nonlocal direct
        if runtime is not rt or new is not True or direct is not None:
            _stop('选拔入口状态发生变化。')
        direct = _entry(opening, _shot(rt))
        return 'new' if direct else enter_produce(rt, new=True, **kwargs)

    def scenario(runtime, *args, **kwargs):
        if runtime is not rt or direct is None:
            _stop('未确认选拔入口。')
        if not direct:
            select_hif(rt, *args, **kwargs)

    def qualify(runtime, mode, **kwargs):
        nonlocal chosen
        if runtime is not rt or mode != 'qualify' or direct is None or chosen:
            _stop('未确认本次普通 H.I.F. 选拔入口。')
        if not direct:
            _choose_qualifier(opening, rt)
        chosen = True
        return True

    def step1(runtime, skin_id, *, scope=None):
        nonlocal chosen
        if runtime is not rt or skin_id != skin or scope != 'hif' or not chosen:
            _stop('编成对象或选拔入口发生变化。')
        chosen = False
        _wait_for_choice(opening, rt, skin, target, direct, log)
        _support_step(opening, rt, log)

    with ExitStack() as stack:
        for name, fn in (('enter_produce', enter), ('select_hif', scenario), ('choose_mode', qualify), ('step1', step1)):
            stack.enter_context(_replace(opening, name, fn))
        yield
