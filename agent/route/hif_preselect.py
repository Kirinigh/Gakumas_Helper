"""Read-only idol selection and a single guarded Step 1 advance for H.I.F. qualifying."""

import re
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass

from agent.production.runtime import opening as native_opening
from agent.live_decision.hiro_runtime import hiro_module

from .hif_portrait import preview_portrait

_MANUAL_SECONDS = 120
_INTERVAL = .6
_NEXT = 'Produce.Step1.ButtonNext'
_STEP1 = 'Produce.TextStepIndicator1'
_STEP2 = 'Produce.TextStepIndicator2'
_QUALIFY = 'Produce.ButtonHifQualify'
_LOGO = 'Produce.LogoHif'
_CONFIRM = 'Produce.IdolOverview.ButtonConfirm'
_HOME_HINT = '请从游戏首页或同时显示「選抜試験」「本戦」的 H.I.F. 剧本页启动。'
_TRANSITION_SECONDS = 5.
_STEP_REGION = (6, 17, 302, 61)
_SUPPORT_HINT = '已在支援卡第 2 步，还没核实偶像。请手动退回第 1 步并停留，不必重启任务。'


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
    if any(find(frame, name) is not None for name in ('Produce.ButtonResume', 'Produce.BreakProduceDialog.Title')):
        return 'resume'
    if find(frame, 'Produce.ButtonHifFinalsStart') is not None:
        return 'start_confirm'
    if find(frame, _CONFIRM) is not None:
        return 'list' if find(frame, 'Common.ButtonConfirmNoIcon') is not None else 'unknown'
    if opening.nav.at_home(frame):
        return 'home'
    if find(frame, _LOGO) is not None:
        return 'scenario'
    if any(find(frame, key) is not None for key in ('Produce.LogoHajime', 'Produce.LogoNia')):
        return 'other'
    if any(find(frame, key, region=_STEP_REGION) is not None for key in
           ('Produce.TextStepIndicator3', 'Produce.TextStepIndicator4Or2')):
        return 'later_step'
    # The Next buttons on all three steps look virtually identical. Only use
    # the step strip at the top. Ignore any matches on card artwork below it.
    first = find(frame, _STEP1, region=_STEP_REGION) is not None
    second = find(frame, _STEP2, region=_STEP_REGION) is not None
    if not (first or second):
        return 'unknown'
    if opening.on_start_confirm(frame):
        return 'start_confirm'
    if first and second or find(frame, 'Common.ButtonConfirmNoIcon') is not None:
        return 'transition'
    return 'step1' if first else 'step2'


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
        return page
    if page == 'scenario':
        if _qualifier(opening, frame) is not None:
            return page
        _stop('未同时确认 H.I.F. 和左侧选拔按钮，或已有存档需要处理。' + _HOME_HINT)
    if page == 'step1' and _heading(frame) == 'qualify':
        return page
    if page == 'step1':
        _stop('当前是偶像选择页，未能从标题确认选拔剧本。' + _HOME_HINT)
    if page == 'list':
        _stop('当前是一览页，请先退出一览。' + _HOME_HINT)
    if page == 'step2':
        _stop('已在支援卡页面，缺少本次选人核验。' + _HOME_HINT)
    if page == 'later_step' and opening.nav.find(frame, 'Produce.TextStepIndicator3', region=_STEP_REGION):
        _stop('已在回忆页，不能直接从这里开局。可以用「只读预览」检查当前回忆图标。' + _HOME_HINT)
    if page == 'insufficient':
        _stop('AP 不足，不自动补充。')
    if page == 'dialog':
        _stop('有弹窗遮挡，未进行操作。' + _HOME_HINT)
    _stop('无法确认当前入口。' + _HOME_HINT)


def preselect_entry(rt):
    """Inventory scans and automatic formation still require a verified home screen."""
    return _entry(hiro_module('runtime.opening'), _shot(rt)) != 'home'


_BOOSTS = {
    'Produce.Step4.CheckboxNoteBoost': 'note_boost',
    'Produce.Step4.CheckboxPtBoost': 'pt_boost',
}


def _read_start_items(frame, segment, *, setting=False):
    """Read the item row, independently of the requested values, before any input."""
    import cv2

    from .hiro_opening import _FINALS, _NORMAL, _unique_start

    opening = hiro_module('runtime.opening')
    ui = hiro_module('vision.ui_templates')
    explain = 'HIF 开局：未能确认两项加成道具的勾选状态，已在提交 AP 前停止。'
    if (frame.has_dialog or frame.img.shape != (1280, 720, 3)
            or opening.nav.find(frame, 'Produce.TextAPInsufficient') is not None):
        raise ValueError(explain)
    if segment == 'main' and opening._finals_start(frame):
        start = None if setting else _unique_start(frame, _FINALS)
    elif segment in ('main', 'qualify') and opening.nav.find(frame, 'Produce.TextStepIndicator4Or2') is not None:
        start = _unique_start(frame, _NORMAL)
    else:
        start = None
    if start is None:
        raise ValueError(explain)
    weak = []
    result = {}
    for name in _BOOSTS:
        matches = []
        for box in ui.tpl(name).find_all(frame.img, threshold=.60):
            rect = box.rect
            if rect.y1 >= start.rect.y1:
                continue  # 編成詳細 can match the Pt checkbox.
            if rect.y2 >= start.rect.y1:
                raise ValueError(explain)
            checked = ui.checkbox_checked(frame.img, box)
            if type(checked) is not bool:
                raise ValueError(explain)
            if not checked:
                # A partially obscured tick is neither an empty box nor background.
                roi = frame.img[rect.y1:rect.y2, rect.x1:rect.x2]
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                orange = cv2.inRange(hsv, (10, 50, 50), (25, 255, 255))
                if orange.mean() / 255 > .15 or hsv[..., 1].mean() > 45:
                    raise ValueError(explain)
                if box.score < .80:
                    weak.append(box)
                    continue
            matches.append((box, checked))
        if len(matches) != 1:
            label = '笔记' if name.endswith('NoteBoost') else '支援强化 Pt'
            issue = '有多个候选' if matches else '未识别到'
            raise ValueError(f'HIF 开局：{label}勾选框{issue}，已在提交 AP 前停止。')
        result[name] = matches[0]
    (left, y1), (right, y2) = (box.rect.center for box, _ in result.values())
    if abs(right - left - 88) > 6 or abs(y1 - y2) > 4:
        raise ValueError(explain)
    if weak:
        # A bright patch below the qualifier row can occupy the finals checkbox position.
        # Only discard weak grey hits outside the uniquely labelled pair and any other use row.
        if not all(opening._on_use_row(frame, box) for box, _ in result.values()):
            raise ValueError(explain)
        if any(opening._on_use_row(frame, box) or any(abs(box.rect.center.y - y) <= 4 for y in (y1, y2))
               for box in weak):
            raise ValueError(explain)
    return result


def verify_start_items(frame, segment, formation):
    """Check both settings again on the actual frame used for the AP quote."""
    for name, (_, checked) in _read_start_items(frame, segment).items():
        if checked is not formation.get(_BOOSTS[name]):
            raise ValueError('HIF 开局：加成道具的勾选状态与设置不符，已在提交 AP 前停止。')


def set_start_item(rt, segment, name, want, original):
    """Retain Hiro's single toggle and settle loop, but guard its target too."""
    blocked = hiro_module('runtime.loop').ResumeBlocked
    if name not in _BOOSTS or type(want) is not bool:
        raise blocked('HIF 开局：加成道具设置无效，未操作。')
    tap = rt.device.tap
    pending = None

    def locate(frame, key, **kw):
        nonlocal pending
        if key != name:
            raise blocked('HIF 开局：加成道具目标发生变化。')
        try:
            pair = _read_start_items(frame, segment, setting=True)
        except ValueError:
            # A new frame may arrive during the transition. An unresolved
            # setting cannot trigger a toggle. Payment still needs both reads.
            return None
        target, current = pair[name]
        if current is not want:
            pending = frame, tuple(target.rect.center), pair
        return target

    def checked(x, y):
        nonlocal pending
        if pending is None or pending[0] is not rt.screen.frame or pending[1] != (x, y):
            raise blocked('HIF 开局：加成道具位置变化，未操作。')
        frame, point, pair = pending
        pending = None

        def unchanged(current):
            if current is frame:
                return True
            try:
                fresh = _read_start_items(current, segment, setting=True)
            except ValueError as error:
                raise blocked(str(error)) from error
            if any(fresh[k][0].rect != pair[k][0].rect or fresh[k][1] is not pair[k][1] for k in pair):
                raise blocked('HIF 开局：点击前加成道具的位置或勾选状态发生变化，未操作。')
            return True

        _dispatch_once(rt, point, unchanged, lambda: tap(x, y))

    return original(rt, name, want, locate=locate, submit=checked)


@dataclass(frozen=True)
class _Target:
    title: str
    idol: str
    siblings: frozenset
    characters: frozenset


def _target(skin):
    identity = hiro_module('produce.idol_select')._identity(skin)
    if identity and all(identity[0]):
        names, siblings, characters = identity
        target = _Target(*names, frozenset(siblings), frozenset(characters))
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
    if title is None or idol is None or any(
            not 0 <= box.x1 < box.x2 <= 720 or not 0 <= box.center.y < 200 for box in (title, idol)):
        return None
    # DMM right-justifies the two lines near x=695. Different font sizes can put
    # both their centres and their left edges far apart even in a single panel.
    right_aligned = min(title.x2, idol.x2) >= 640 and abs(title.x2 - idol.x2) <= 12
    if (not 10 <= idol.center.y - title.center.y <= 60
            or min(title.x2, idol.x2) <= max(title.x1, idol.x1)
            or not right_aligned and min(abs(title.x1 - idol.x1), abs(title.center.x - idol.center.x)) > 38):
        return None
    return (*title.center, *idol.center)


def _selection(opening, frame, target, direct):
    heading = _heading(frame)
    if heading == 'conflict' or direct and heading != 'qualify':
        return None, 'wrong_mode' if heading == 'conflict' else 'unverified_mode'
    pair = _pair(frame, target)
    if pair is None:
        return None, 'unverified_card'
    button = opening.nav.find(frame, _NEXT)
    if button is None:
        return None, 'missing_next'
    if (opening.step1_next_disabled(frame.img)
            or hiro_module('vision.ui_templates').primary_button_enabled(frame.img, button) is not True):
        return None, 'disabled_next'
    return (tuple(button.rect.center), pair), 'matched'


def _selected_on_support(frame, target):
    """Never infer the chosen card from a list hint or a stale Step 1 read."""
    if not any(row.rect.center.y < 90 and row.conf >= .8 and
               re.fullmatch(r'(?:2[.、]?)?サ[ポボ]ート選択', re.sub(
                   r'\s', '', unicodedata.normalize('NFKC', row.text))) for row in frame.texts):
        return None
    pair = _pair(frame, target)
    return ('step2', pair) if pair is not None else None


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


def preview_frame(frame, skin, *, rental=None):
    """Inspect one Hiro frame. No selection is authorized by this result."""
    opening = hiro_module('runtime.opening')
    page = _page(opening, frame)
    if page == 'list':
        return _portrait(frame, skin)
    if page == 'home':
        return _emit(None, 'home', '当前为游戏首页，尚未选人。', page=page)
    if page == 'step2':
        from .hif_rental import preview_support

        return _emit(None, 'support', page=page, **preview_support(frame, rental))
    if page == 'later_step' and opening.nav.find(frame, 'Produce.TextStepIndicator3', region=_STEP_REGION):
        from .hif_preselect_memory import preview_memories

        return _emit(None, 'memory', page='step3', **preview_memories(frame))
    if page == 'scenario' and _qualifier(opening, frame) is not None:
        return _emit(None, 'scenario', '已确认 H.I.F. 剧本和左侧「選抜試験」。使用保存的套组时可从这里开始。', page=page)
    if page == 'step1':
        target = _target(skin)
        heading = _heading(frame)
        if target is not None and heading != 'conflict' and _pair(frame, target) is not None:
            hint = ('可从当前选拔页开始，正式运行时会复核。' if heading == 'qualify' else _HOME_HINT)
            return _emit(None, 'selected', '当前帧卡名和偶像名一致。' + hint, page=page, heading=heading)
    return _emit(None, 'rejected', '当前画面无法确认目标卡和偶像。', page=page)


def preview_preselection(rt, skin, *, log=None, rental=None):
    result = preview_frame(_shot(rt), skin, rental=rental)
    if log is not None:
        log(result)
    return result


def _dispatch_once(rt, point, check, send):
    """Hiro's guard can refresh the screen between deciding and dispatching."""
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

    bind = getattr(getattr(rt, 'device', None), 'check_plain_taps', None)
    if bind is not None:
        with bind(checked):
            send()
    else:
        # Standalone replay devices have only the raw tap interface.
        device = rt.raw_device
        dispatch, previous = device.tap, vars(device).get('tap')

        def verified_tap(x, y):
            checked(x, y)
            return dispatch(x, y)

        device.tap = verified_tap
        try:
            send()
        finally:
            if previous is None:
                del device.tap
            else:
                device.tap = previous
    if not sent:
        _stop('未确认本次点击已发出，已停止，不重试。')


def _qualifier(opening, frame):
    if _page(opening, frame) != 'scenario':
        return None
    find = opening.nav.find
    if any(find(frame, name) is not None for name in
           ('Produce.LogoHajime', 'Produce.LogoNia', 'Common.ButtonConfirmNoIcon')):
        return None
    if any(find(frame, name, region=_STEP_REGION) is not None for name in
           (_STEP1, _STEP2, 'Produce.TextStepIndicator3', 'Produce.TextStepIndicator4Or2')):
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


_UNSAFE_PAGES = {
    'insufficient': 'AP 不足，已停止，不补充 AP。',
    'dialog': '选人时出现弹窗，未自动确认。请先检查游戏画面。',
    'resume': '出现存档或重开提示，未做操作。',
    'start_confirm': '出现开始确认页，未提交 AP。',
    'later_step': '已到回忆或开始确认页，未继续操作。',
    'other': '当前剧本与 H.I.F. 不符。',
    'home': '识别到游戏首页，选拔入口已失效。',
}


class _SupportAppeared(Exception):
    """The guard refreshed to support selection before the SDK was called."""


def _view(log, rt, page, evidence):
    if log is not None:
        # The native error screenshot can be the initial calibration image.
        # Record only fixed state codes from the current corrected frame.
        log(dict(event='hif_preselect_view', frame=rt.raw_device.sequence, page=page, evidence=evidence))


def _wait_for_choice(opening, rt, skin, target, direct, log):
    """Return True only if Step 2 itself has already proved the selection twice."""
    deadline = rt.clock() + _MANUAL_SECONDS
    last_observed = rt.clock()
    previous = previous_time = None
    waiting = False
    seen_step = direct
    last_hint = last_view = None
    next_hint = 0.
    support_since = None
    support_prompted = False
    while rt.clock() < deadline:
        frame = _shot(rt)
        page = _page(opening, frame)
        choice, evidence = None, 'observed'
        if page == 'step1':
            choice, evidence = _selection(opening, frame, target, direct)
        elif page == 'step2' and seen_step:
            if _heading(frame) == 'conflict':
                evidence = 'wrong_mode'
            else:
                choice = _selected_on_support(frame, target)
                evidence = 'matched' if choice else 'unverified_support'
        if last_view != (page, evidence):
            _view(log, rt, page, evidence)
            last_view = (page, evidence)
        if page in _UNSAFE_PAGES:
            _stop(_UNSAFE_PAGES[page])
        if page == 'scenario' and seen_step:
            _stop('已回到剧本页，未重复点击选拔。' + _HOME_HINT)
        if evidence == 'wrong_mode':
            _stop('当前编成与 H.I.F. 选拔不符。' + _HOME_HINT)
        if page == 'step2' and not seen_step:
            _stop('未经过本次选人核验便进入支援卡页面。' + _HOME_HINT)
        if page in ('step1', 'list', 'step2'):
            seen_step = True
            last_observed = frame.t
        elif rt.clock() - last_observed > (_TRANSITION_SECONDS if seen_step else opening.STEP_TIMEOUT):
            _stop('页面切换后未能确认选人步骤，未点击。' + _HOME_HINT)

        if _stable(previous, choice) and 0 < frame.t - previous_time <= 4 and rt.clock() < deadline:
            if page == 'step2':
                _emit(log, 'advanced', f'已在支援卡页连续两帧核实【{target.title}】{target.idol}，直接接手，不再点「次へ」。',
                      page=page, already_advanced=True)
                return True

            def unchanged(current):
                current_page = _page(opening, current)
                if current_page == 'step2':
                    raise _SupportAppeared
                return (current_page == 'step1'
                        and _stable(choice, _selection(opening, current, target, direct)[0])
                        and rt.clock() < deadline)

            try:
                _dispatch_once(rt, choice[0], unchanged, lambda: opening._tap_step1_next(rt, frame))
            except _SupportAppeared:
                previous = previous_time = None
                rt.sleep(_INTERVAL)
                continue
            _emit(log, 'verified', f'已连续两帧确认【{target.title}】{target.idol}，已点一次「次へ」。', page=page)
            return False

        # A list, fade, mismatched page or missing field breaks the two-frame proof.
        previous, previous_time = choice, frame.t
        if page == 'step2':
            if support_since is None:
                support_since = frame.t
            elif not choice and not support_prompted and frame.t - support_since >= 1.2:
                _emit(log, 'return_to_step1', _SUPPORT_HINT, page=page)
                support_prompted = True
        else:
            support_since = None
            if page in ('step1', 'list'):
                support_prompted = False
        if not waiting and choice is None and page in ('step1', 'list'):
            waiting = True
            _emit(log, 'waiting', f'请手选【{target.title}】{target.idol} 并点「決定」，停在编成第 1 步。'
                  '若已选好请留在此页，不用点「次へ」。连续两帧核实后自动继续，最多等待 120 秒。')
        if page == 'list' and log is not None and rt.clock() >= next_hint:
            result = _portrait(frame, skin)
            hint = result['portrait']
            key = (hint['reason'], hint['box'])
            if key != last_hint:
                log(result)
                last_hint = key
            next_hint = rt.clock() + 1
        rt.sleep(_INTERVAL)
    if support_since is not None:
        _stop('已到支援卡页，但未能核实本次选中的卡名与姓名，等待返回第 1 步超时。')
    _stop('等待手选超时，未确认目标卡或「次へ」未启用。' + _HOME_HINT)


def _support_step(opening, rt, log):
    deadline = rt.clock() + opening.STEP_TIMEOUT
    previous = None
    while rt.clock() < deadline:
        rt.sleep(_INTERVAL)
        frame = _shot(rt)
        page = _page(opening, frame)
        if page != previous:
            _view(log, rt, page, 'after_next')
        if page == 'step2':
            if _heading(frame) == 'conflict':
                break
            if previous == page and rt.clock() < deadline:
                _emit(log, 'advanced', '已确认进入支援卡编成。', page=page)
                return
        elif page not in ('step1', 'unknown', 'transition'):
            break
        previous = page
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
    entry = None
    chosen = False

    def enter(runtime, mode, *, event=None, extra_ap=None):
        nonlocal entry, chosen
        if runtime is not rt or mode != 'qualify' or entry is not None or chosen:
            _stop('未确认本次普通 H.I.F. 选拔入口。')
        entry = _entry(opening, _shot(rt))
        if entry == 'home':
            if opening.enter_produce(rt, new=True) != 'new':
                _stop('未进入剧本选择页。')
            opening.select_hif(rt)
        if entry != 'step1':
            if event is not None:
                opening.set_event_mode(rt, event)
            _choose_qualifier(opening, rt)
        chosen = True
        return True

    def step1(runtime, skin_id, *, scope=None):
        nonlocal chosen
        if runtime is not rt or skin_id != skin or scope != 'hif' or not chosen:
            _stop('编成对象或选拔入口发生变化。')
        chosen = False
        if not _wait_for_choice(opening, rt, skin, target, entry == 'step1', log):
            _support_step(opening, rt, log)

    with native_opening.bind(hif_entry=enter, step1=step1):
        yield
