"""Verify saved support/memory sets and inspect the initial Step 3 selection.

Never click a list cell, reset filters, scroll, rent or use a fallback button.
A second tap on an already selected cell can commit it in the game.
"""
from __future__ import annotations

import re
import unicodedata
from contextlib import contextmanager

import cv2
import numpy as np

from .hif_preselect import _shot, _dispatch_once

STEP = 'Produce.TextStepIndicator3'
NEXT = 'Produce.Step3.ButtonNext'
READ_FAILURES = (LookupError, TypeError, ValueError, OSError, AttributeError, RuntimeError, cv2.error)
_STEP3_WAIT = 8.
_HEADING_REGION = (0, 0, 340, 100)


class MemoryReadError(ValueError):
    """Only fixed descriptions and validated set/slot numbers may be shown."""


class _Step3Transition(MemoryReadError):
    """May be watched only on entry, never during or after a page turn."""


def _set_view(rt, step, phase, evidence, headings=()):
    log = getattr(rt.raw_device, 'log', None)
    if log is not None:
        page = 'step' + headings[0] if len(headings) == 1 else 'unknown'
        log(dict(event='hif_preselect_view', frame=rt.raw_device.sequence, page=page,
                 evidence=evidence, expected_step=step, phase=phase, headings=list(headings)))


def _check_heading(rt, frame, step, phase):
    from agent.production.runtime import nav as runtime_nav

    if getattr(frame.img, 'shape', None) != (1280, 720, 3):
        _set_view(rt, step, phase, 'set_invalid_image')
        raise MemoryReadError('编成画面尺寸不正确。')
    if frame.has_dialog:
        _set_view(rt, step, phase, 'set_dialog')
        raise MemoryReadError('编成页出现弹窗，已停止。')
    find = runtime_nav.find
    if find(frame, 'Produce.TextAPInsufficient') is not None:
        _set_view(rt, step, phase, 'set_ap_insufficient')
        raise MemoryReadError('编成页检测到 AP 不足提示，已停止。')
    # Support's Next may be disabled until a rental is selected. Use the
    # actual step heading, never the shared position of the bottom button.
    headings = [name for name in ('1', '2', '3', '4Or2')
                if find(frame, 'Produce.TextStepIndicator' + name, region=_HEADING_REGION) is not None]
    if headings == [str(step)]:
        return
    if step == 3 and not headings:
        # Hiro waits on a full-screen match. A heading still sliding into
        # place must not authorize a tap outside the established header area.
        if find(frame, STEP) is not None:
            _set_view(rt, step, phase, 'set_heading_outside')
            raise _Step3Transition('回忆页标题仍在核对区域外。')
        _set_view(rt, step, phase, 'set_heading_missing')
        raise _Step3Transition('未识别到回忆页标题。')
    if step == 3 and headings == ['2']:
        _set_view(rt, step, phase, 'set_previous_step', headings)
        raise _Step3Transition('仍显示支援页标题。')
    if step == 3 and headings == ['2', '3']:
        _set_view(rt, step, phase, 'set_heading_overlap', headings)
        raise _Step3Transition('支援和回忆页标题同时命中。')
    _set_view(rt, step, phase, 'set_unexpected_heading', headings)
    raise MemoryReadError(f'当前标题与编成第 {step} 步不符，已停止。')


def _count_text(rows, *, allow_icon=False):
    # A full-frame read may include the small icon just left of "N/20"
    # (see Hiro read_support_formation). The cropped read may not.
    text = ' '.join(unicodedata.normalize('NFKC', value).strip() for _, value, _ in sorted(rows))
    if allow_icon:
        text = re.sub(r'^[-−]\s+', '', text)
    match = re.fullmatch(r'([1-9]|1[0-9]|20)\s*/\s*20', text)
    if match and all(.8 <= conf <= 1 for _, _, conf in rows):
        return int(match[1])
    return None


def _count_box():
    from agent.production.vision import ui_templates as vision_ui_templates

    return vision_ui_templates.box('Produce.BoxSetCountIndicator').xywh


def _cropped_count(frame, roi):
    from agent.production.vision import ocr as vision_ocr

    rows = vision_ocr.screen_texts(frame.img, roi)
    return _count_text([(row.rect.x1, row.text, row.conf) for row in rows])


def _whole_count(frame, roi):
    x, y, w, h = roi
    whole = [(left, raw, conf) for raw, conf, (left, top, right, bottom) in frame.boxes
             if x <= (left + right) / 2 <= x + w and y <= (top + bottom) / 2 <= y + h]
    return _count_text(whole, allow_icon=True)


def _saved_number(rt, frame, step, phase):
    _check_heading(rt, frame, step, phase)
    # This is the opening's count box, not the formation menu's bottom row.
    # Keep the slash and denominator. Never parse "920" as a page number.
    roi = _count_box()
    number = _cropped_count(frame, roi)
    if number is None:
        _set_view(rt, step, phase, 'set_number_unreadable', [str(step)])
        raise MemoryReadError('未能确认左侧套组编号和「/20」。')
    # Ignore unrelated counters (e.g. 親愛度). Full-frame OCR can miss the
    # numerator or include a leading icon, but a contradictory number blocks.
    if _whole_count(frame, roi) not in (None, number):
        _set_view(rt, step, phase, 'set_number_conflict', [str(step)])
        raise MemoryReadError('套组编号的两次识别结果冲突。')
    x, y, w, h = roi
    for raw, _, (left, top, right, bottom) in frame.boxes:
        if not (x <= (left + right) / 2 <= x + w and y <= (top + bottom) / 2 <= y + h):
            continue
        other = re.fullmatch(r'\D*([0-9]+)\s*/\s*([0-9]+)', unicodedata.normalize('NFKC', raw).strip())
        if other and (int(other[1]), int(other[2])) != (number, 20):
            _set_view(rt, step, phase, 'set_number_conflict', [str(step)])
            raise MemoryReadError('套组编号的两次识别结果冲突。')
    return number


def _enter_memory_set(rt):
    """Observe only. Require two consecutive, identical, fully verified reads."""
    deadline = rt.clock() + _STEP3_WAIT
    number, consecutive = None, 0
    reason = '未连续两帧确认回忆页。'
    for _ in range(22):
        if rt.clock() >= deadline:
            break
        try:
            current = _saved_number(rt, _shot(rt), 3, 'entry')
        except _Step3Transition as error:
            reason, consecutive = str(error), 0
        else:
            if number is not None and number != current:
                _set_view(rt, 3, 'entry', 'set_number_changed', ['3'])
                raise MemoryReadError('套组编号未稳定，已停止翻页。')
            number = current
            consecutive += 1
            reason = '未连续两帧确认回忆页。'
            if consecutive == 2 and rt.clock() <= deadline:
                _set_view(rt, 3, 'entry', 'set_ready', ['3'])
                return number
        remaining = deadline - rt.clock()
        if remaining <= 0:
            break
        rt.sleep(min(.25 if consecutive else .4, remaining))
    _set_view(rt, 3, 'entry', 'set_timeout')
    raise MemoryReadError('等待编成第 3 步超时，' + reason)


def _select_saved_set(rt, step, target):
    from agent.production.vision import ui_templates as vision_ui_templates

    def read():
        return _saved_number(rt, _shot(rt), step, 'turn' if step == 3 else 'support')

    def confirm(expected):
        rt.sleep(.25)
        if read() != expected:
            raise MemoryReadError('套组编号未稳定，已停止翻页。')

    if step == 3:
        number = _enter_memory_set(rt)
    else:
        number = read()
        confirm(number)
    direction = 1 if target > number else -1
    while number != target:
        name = 'Produce.PointProduceNextSet' if direction > 0 else 'Produce.PointProducePrevSet'
        point = tuple(vision_ui_templates.point(name))
        x, y = point
        if not (800 <= y <= 855 and (680 <= x < 720 if direction > 0 else 0 <= x <= 40)):
            raise MemoryReadError('未确认正确的套组翻页箭头。')
        # A guard refresh may show another page, even after two good reads.
        _dispatch_once(rt, point, lambda current: _saved_number(rt, current, step, 'dispatch') == number,
                       lambda: rt.device.tap(*point))
        rt.sleep(.6)
        for _ in range(3):
            actual = read()
            if actual != number:
                break
            rt.sleep(.3)  # A slow transition can be watched, never re-tapped.
        if actual == number:
            raise MemoryReadError('套组编号没有变化，已停止，不再补点。')
        if actual != number + direction:
            _set_view(rt, step, 'turn', 'set_unexpected_number', [str(step)])
            raise MemoryReadError(f'套组翻页方向或编号异常，预期第 {number + direction} 组，'
                                  f'读到第 {actual} 组。已停止，自动翻页时请勿同时点箭头。')
        confirm(actual)
        number = actual
    return True


@contextmanager
def guard_saved_sets(rt):
    """Limit the guarded selector to this opening's support and memory steps."""
    from agent.production.runtime import loop as runtime_loop
    from agent.production.runtime import opening

    blocked = runtime_loop.ResumeBlocked

    def select(runtime, step, index, original):
        if runtime is not rt:
            return original()
        if step not in (2, 3) or type(index) is not int or not 1 <= index <= 20:
            raise blocked('HIF 编成：套组编号或翻页请求无效。')
        try:
            return _select_saved_set(rt, step, index)
        except READ_FAILURES as error:
            reason = str(error) if isinstance(error, MemoryReadError) else '未能确认套组画面，已停止。'
            raise blocked('HIF 编成：' + reason) from None

    with opening.bind(select_set=select):
        yield


@contextmanager
def memory_guard(advisor):
    try:
        yield
    except READ_FAILURES as error:
        reason = str(error) if isinstance(error, MemoryReadError) else '未能安全确认回忆画面或详情，已停止。'
        advisor.blocked('HIF 回忆', reason)


def _safe_screen(frame):
    if getattr(frame.img, 'shape', None) != (1280, 720, 3) or frame.has_dialog:
        raise MemoryReadError('回忆画面失效或出现弹窗')


def _overview(frame):
    from agent.production.vision import ui_templates as vision_ui_templates
    from agent.production.runtime import nav

    _safe_screen(frame)
    if nav.find(frame, STEP, region=_HEADING_REGION) is not None:
        if nav.find(frame, 'Produce.TextAPInsufficient') is not None or any(
                nav.find(frame, 'Produce.TextStepIndicator' + other, region=_HEADING_REGION) is not None
                for other in ('1', '2', '4Or2')):
            raise MemoryReadError('第 3 步回忆标题与当前页面不一致。')
        button = nav.find(frame, NEXT)
        if button is not None and vision_ui_templates.primary_button_enabled(frame.img, button):
            return button
    return None


def _icon_view(rt, set_no, row, actual, evidence):
    """Never put pixels, OCR strings or the player's memory titles into the report."""
    device = getattr(rt, 'raw_device', None)
    log = getattr(device, 'log', None)
    if not callable(log):
        return
    data = dict(event='hif_memory_view', frame=device.sequence, set_no=set_no,
                slot=row['slot'] + 1, evidence=evidence)
    for prefix, sample in (('raw_', row), ('', actual)):
        for key in ('score', 'margin'):
            value = sample.get(key)
            if type(value) in (int, float) and 0 <= value <= 450:
                data[prefix + key] = round(value, 2)
    if actual.get('realigned'):
        data.update(dx=actual['dx'], dy=actual['dy'])
    log(data)


def _slots(frame, set_no, *, rt=None):
    from agent.production.vision import memory_icons as icons
    from agent.production.produce import formation_check as check

    if _overview(frame) is None:
        raise MemoryReadError('未确认第 3 步回忆编成页及「次へ」')
    numbers = {check.memory_set_number([(text, box)]) for text, _, box in frame.boxes} - {None}
    roi = _count_box()
    if (type(set_no) is not int or not 1 <= set_no <= 20 or numbers - {set_no}
            or _whole_count(frame, roi) != set_no or _cropped_count(frame, roi) != set_no):
        raise MemoryReadError('回忆套组号不明或与配置不符')
    seen = list(icons.read_step3_icons(frame.img))
    if [row.get('slot') for row in seen] != list(range(4)) or any(type(row['slot']) is not int for row in seen):
        raise MemoryReadError('未读齐四格回忆')
    found = set()
    from .hif_memory_icons import observe

    for pos, raw in enumerate(seen):
        row = observe(frame.img, raw, icons)
        seen[pos] = row
        card = row.get('card')
        if row.get('plan_mismatch'):
            _icon_view(rt, set_no, raw, row, 'plan_warning')
            raise MemoryReadError(f'第 {set_no} 组第 {pos + 1} 格检测到疑似「プラン不一致」红标，已停止。')
        if row.get('empty') is True and not card:
            continue
        if row.get('empty') or not card or not row.get('known'):
            _icon_view(rt, set_no, raw, row, 'unreadable')
            raise MemoryReadError(f'第 {set_no} 组第 {pos + 1} 格回忆的技能图标未能辨认，已停止。')
        if card in found:
            _icon_view(rt, set_no, raw, row, 'duplicate')
            raise MemoryReadError('回忆赠牌重复，无法确认实际副本')
        if row.get('realigned'):
            _icon_view(rt, set_no, raw, row, 'realigned')
        found.add(card)
    return seen


def confirm_step3(frame, set_no, reference, *, rt=None):
    """Check both the ordered skills and the illustrations before moving on."""
    from agent.production.produce import ops
    from agent.production.produce import formation_writer as produce_formation_writer

    seen = _slots(frame, set_no, rt=rt)
    original, cards = reference
    if tuple(row.get('card') for row in seen) != cards:
        raise MemoryReadError('回忆槽位或赠牌在核对期间发生变化')
    for i, (x, y) in enumerate(produce_formation_writer.STEP3_SLOTS):
        if cards[i] and ops.roi_diff(original, frame.img, (x - 80, y - 25, 160, 65)) >= ops.ROI_DIFF_THRESHOLD:
            raise MemoryReadError(f'第 {i + 1} 格回忆插图在核对期间发生变化')
    return seen


def preview_memories(frame):
    """Check the visible group only, without visiting the picker or authorizing a start."""
    try:
        number = _whole_count(frame, _count_box())
        rows = _slots(frame, number)
    except READ_FAILURES as error:
        reason = str(error) if isinstance(error, MemoryReadError) else '无法读取当前回忆页。'
        return dict(message='只读预览。' + reason, evidence='unverified')
    shifted = [row['slot']+1 for row in rows if row.get('realigned')]
    count = sum(not row.get('empty') for row in rows)
    message = f'只读预览。第 {number} 组已辨认 {count} 格回忆技能图标，空位 {4-count} 格。'
    if shifted:
        message += '已校准第 ' + '、'.join(map(str, shifted)) + ' 格。'
    message += '未打开详情或开始培育。'
    return dict(message=message, evidence='observed', set_no=number, occupied=count, aligned_slots=shifted)


@contextmanager
def guard_step3_next(rt, frame, set_no, reference):
    """Keep Hiro's debounce, checking the frame *after* any guard refresh."""
    from agent.production.runtime import opening

    verified = confirm_step3(frame, set_no, reference, rt=rt)
    receipt = []
    point = tuple(_overview(frame).rect.center)

    def unchanged(current):
        nonlocal verified
        if current is not frame:
            verified = confirm_step3(current, set_no, reference, rt=rt)
        return tuple(_overview(current).rect.center) == point

    def checked(runtime, match):
        if runtime is not rt:
            return opening.nav.tap_match(runtime, match)
        if receipt:
            raise MemoryReadError('回忆页「次へ」已经提交，不重复操作。')
        _dispatch_once(rt, point, unchanged, lambda: opening.nav.tap_match(rt, match))
        receipt.extend(verified)

    with opening.bind(next_dispatch=checked):
        yield receipt


def _check_illustration(overview, slot, image, picker):
    from agent.production.vision import memory_icons as vision_memory_icons

    from .hif_memory_selection import selected_position

    try:
        return selected_position(overview, slot, image, picker, vision_memory_icons)
    except ValueError as error:
        raise MemoryReadError('未能核实初始选中回忆的插图或列表位置。') from error


class _MovingControls(MemoryReadError):
    """Wait for the picker to settle, but never retry a dispatched action."""


def _cancel_target(boxes):
    # Recognition can join the X glyph and label, shifting the text centre
    # between frames. Use a common point only INSIDE a confirmed label.
    candidates, right = [], 0
    for raw, score, (left, top, end, bottom) in boxes:
        text = re.sub(r'\s+', '', unicodedata.normalize('NFKC', raw))
        if 'キャンセル' in text:
            if (not re.fullmatch(r'[×✕✖☓Xxメく]?キャンセル', text) or not .8 <= score <= 1.
                    or not (65 <= left <= 206 and 246 <= end <= 341 and 90 <= end-left <= 254
                            and 1090 <= top <= 1156 and 1164 <= bottom <= 1220 and 14 <= bottom-top <= 76)):
                raise _MovingControls('左下角「キャンセル」未稳定或位置不符。')
            candidates.append((220, 1160))
        if '決定' in text and top >= 1080:
            if not (.75 <= score <= 1. and 350 <= left < end <= 665 and 1100 <= (top+bottom)/2 <= 1210):
                raise _MovingControls('未能区分回忆页「キャンセル」与「決定」。')
            right += 1
    if len(candidates) != 1 or right != 1:
        raise _MovingControls('未确认回忆选择页唯一的左下角「キャンセル」和右侧「決定」。')
    return candidates[0]


def _page(frame, picker):
    _safe_screen(frame)
    boxes = frame.boxes
    if not picker.picker_open(boxes):
        return None, None
    return picker.detail_page(boxes), _cancel_target(boxes)


def _same_detail(a, b):
    """Compare text, values and the skill itself, independently of the list below."""
    diff = cv2.absdiff(a.img[158:505, 18:701], b.img[158:505, 18:701])
    # A small change to just one line matters even on an otherwise static panel.
    return all(block.mean() < 5.0 for band in np.array_split(diff, 6, axis=0)
               for block in np.array_split(band, 5, axis=1))


def _wait_page(rt, picker, target=None):
    previous, issue = None, None
    for _ in range(12):
        rt.sleep(0.35)
        frame = _shot(rt)
        try:
            page, cancel = _page(frame, picker)
        except _MovingControls as error:
            previous, issue = None, error
            continue
        if page not in (1, 2) or target is not None and page != target:
            previous = None
            continue
        if previous and previous[:2] == (page, cancel) and _same_detail(previous[2], frame):
            return frame, page, cancel
        previous, issue = (page, cancel, frame), None
    if issue is not None:
        raise issue
    raise MemoryReadError(f'未确认回忆选择页及详情页码{f" {target}/2" if target else ""}')


def _read_abilities(picker, frame, *, tracker=None):
    """Read a full-width HIF effect separately from the two-column ordinary tiles."""
    from agent.production.vision import memory

    boxes = frame.boxes
    details = memory.read_ability_page(frame.img, [(text, box) for text, _, box in boxes])
    if any(tile.get('truncated') for tile in details['stats']):
        raise MemoryReadError('回忆能力被截断。')
    if details.get('ability_truncated'):
        if tracker is None:
            raise MemoryReadError('回忆能力被截断。')
        from .hif_memory_banner import read_truncated_banner

        try:
            return read_truncated_banner(memory, picker, frame, details, tracker)
        except ValueError as error:
            raise MemoryReadError('「もっとみる」前的 H.I.F. 能力未能唯一核实。') from error
    banner = details.get('ability')
    body, tiles = [], []
    badge = False
    for text, score, box in boxes:
        x1, y1, x2, y2 = box
        cy = (y1 + y2) // 2
        value = re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))
        if not 120 <= cy <= 515:
            continue
        if not banner or not memory.PANEL_Y[0] <= cy <= memory.ABILITY_Y[1]:
            if re.search(r'試験[ごこ]とに|H\.?I\.?F|以降\d+回まで', value):
                raise MemoryReadError('HIF 能力缺少完整横幅或跨越了普通能力区域。')
            tiles.append((text, score, box))
            continue
        if (not .8 <= score <= 1 or not memory.PANEL_Y[0] <= y1 < y2 <= memory.ABILITY_Y[1]
                or not 0 <= x1 < x2 <= 720):
            raise MemoryReadError('HIF 能力横幅位置或读数不可靠。')
        if x1 < 140:
            if badge or x2 > 140 or value not in ('H.I.F', 'HIF', 'H.I.F専用'):
                raise MemoryReadError('HIF 能力标识不明确。')
            badge = True
        else:
            body.append((cy, value))
    abilities = picker.read_ability_page(tiles)
    if banner:
        body.sort()
        printed = ''.join(value for _, value in body)
        # Never complete a suffix from the master. The full text still has
        # to identify one HIF skill in MemorySkills.read before it is usable.
        if (any(not 12 <= b[0] - a[0] <= memory.LINE_PITCH_MAX for a, b in zip(body, body[1:]))
                or printed != re.sub(r'\s+', '', unicodedata.normalize('NFKC', banner))
                or not re.fullmatch(r'試験ごとに、以降[1-9][0-9]*回まで、.+使用後、.+', printed)
                or any(printed.count(mark) > 1 for mark in ('試験ごとに', 'H.I.F専用', '重複発動不可'))
                or re.search(r'もっとみる|\.\.\.|(?<!重複)発動不可', printed)
                or any(printed.endswith(row['text'].rstrip('.')) for row in abilities)):
            raise MemoryReadError('HIF 能力横幅不完整或内容冲突。')
        # Keep the effect in Hiro's content key as well as the independent
        # banner field. Do not pass split banner fragments to the tile parser.
        abilities = [dict(text=printed, disabled=False), *abilities]
    if not abilities:
        raise MemoryReadError('未读到回忆能力')
    return dict(abilities=abilities, ability=banner, ability_truncated=details.get('ability_truncated'))


def _custom_icon_matches(icons, memory, crop, read, expected):
    """A custom badge can cover part of the rendered icon's comparison window.

    Only recheck a unique first-place candidate that also matched the printed
    title and the physical slot. Do not correct a different candidate or use a
    lower score threshold. Every alternative artwork remains in the search.
    """
    if (read.get('method') != 'render' or read.get('card') != expected or not expected
            or crop.shape != (148, 148, 3) or crop.dtype != np.uint8):
        return False
    limit, margin = icons.THRESHOLDS['render']
    if (read.get('margin') or 0) < margin or cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < icons.MIN_STD:
        return False
    index = icons._render_index()
    if index is None:
        return False
    _, keys, templates, mask = index
    if len(keys) != len(templates) or len(keys) < 2 or mask.shape != (icons.ICON, icons.ICON):
        return False
    x1, y1, x2, y2 = memory.CARD_ICON
    top, bottom, left, right = memory.CUSTOM_BOX
    dx, dy = icons.DETAIL_ICON[:2]
    ys, xs = np.nonzero(mask)
    scale = crop.shape[0] / icons.ICON
    keep = (((ys + 1) * scale + dy <= y1 + top * (y2 - y1))
            | (ys * scale + dy >= y1 + bottom * (y2 - y1))
            | ((xs + 1) * scale + dx <= x1 + left * (x2 - x1))
            | (xs * scale + dx >= x1 + right * (x2 - x1)))
    if not len(keep) or keep.mean() < .70:
        return False
    query = icons._lab(crop, icons.ICON)[mask][keep]
    distance = np.linalg.norm(templates[:, keep] - query[None], axis=2).mean(axis=1)
    same = np.asarray(keys) == expected
    if not same.any() or same.all() or not np.isfinite(distance).all():
        return False
    best = float(distance[same].min())
    return best <= limit and float(distance[~same].min()) - best >= margin


def _entry(picker, pages, expected, *, tracker=None, overview_asset=None, overview_tile=None):
    from agent.production.vision import deck as vision_deck
    from agent.production.vision import memory
    from agent.production.vision import memory_icons as icons

    from .hif_memory_icons import detail_known, detail_pattern

    first, second = pages[1], pages[2]
    row = picker.read_card_page(first.boxes)
    # Require the exact printed name as well as the independent large icon.
    # Picker.read_card_page alone can accept a fuzzy match.
    name = row.get('card_text')
    card = vision_deck.card_from_name(name) if name else None
    if not card or card != row.get('card') or icons.card_key(card['card_id']) != expected:
        raise MemoryReadError('详情卡名或强化与回忆槽位不符')
    x1, y1, x2, y2 = icons.DETAIL_ICON
    crop = first.img[y1:y2, x1:x2]
    icon = icons.read_icon(crop)
    customized = memory._customized(first.img)
    if icon.get('known'):
        confirmed = detail_known(icons, crop, icon)
    elif customized is True:
        confirmed = _custom_icon_matches(icons, memory, crop, icon, expected)
    else:
        confirmed = customized is False and detail_pattern(icons, crop, icon, overview_asset, overview_tile)
    if icon.get('card') != expected or not confirmed:
        raise MemoryReadError('详情大图标与回忆槽位不符')
    if row.get('timing') not in ('start', 'mid'):
        raise MemoryReadError('未确认回忆赠牌发放时机')
    if customized is True:
        from .chinai77_formation import unbadged_effect

        if (proof := unbadged_effect(crop, icon, first.boxes)) is not None:
            row = dict(row, unbadged_effect=proof)
    return dict(**row, stats=picker.read_stats(first.boxes), customized=customized,
                **_read_abilities(picker, second, tracker=tracker))


def _inspect(rt, frame, row, set_no, reference, *, tracker=None):
    from agent.production.vision import memory_icons as vision_memory_icons
    from agent.production.produce import memory_picker as picker
    from agent.production.produce import formation_writer as produce_formation_writer

    slot = row['slot']
    point = produce_formation_writer.STEP3_SLOTS[slot]

    def same_set(current):
        return current is frame or bool(confirm_step3(current, set_no, reference, rt=rt))

    def same_page(current, previous, expected, button):
        if current is previous:
            return True
        return (_page(current, picker) == (expected, button)
                and _same_detail(current, previous)
                and _check_illustration(frame.img, slot, current.img, picker) == position)

    _dispatch_once(rt, point, same_set, lambda: rt.device.tap(*point))
    _icon_view(rt, set_no, row, row, 'detail_opened')
    first, page, button = _wait_page(rt, picker)
    position = _check_illustration(frame.img, slot, first.img, picker)
    _icon_view(rt, set_no, row, row, 'detail_page_' + str(page))
    arrow = picker.PAGE_NEXT if page == 1 else picker.PAGE_PREV
    _dispatch_once(rt, arrow, lambda cur: same_page(cur, first, page, button), lambda: rt.device.tap(*arrow))
    second, other, cancel = _wait_page(rt, picker, 3 - page)
    if _check_illustration(frame.img, slot, second.img, picker) != position:
        raise MemoryReadError('翻页时选中回忆发生变化')
    _icon_view(rt, set_no, row, row, 'detail_page_' + str(other))
    # Use the original verified frame, to which the observed offset belongs.
    x, y, right, bottom = vision_memory_icons.STEP3_ICONS[slot]
    dx, dy = row.get('dx', 0), row.get('dy', 0)
    tile = reference[0][y+dy:bottom+dy, x+dx:right+dx]
    entry = _entry(picker, {page: first, other: second}, row['card'], tracker=tracker,
                   overview_asset=row.get('asset'), overview_tile=tile)
    _dispatch_once(rt, cancel, lambda cur: same_page(cur, second, other, cancel), lambda: rt.device.tap(*cancel))
    for _ in range(12):
        rt.sleep(0.35)
        current = _shot(rt)
        if _overview(current) is not None:
            return current, entry
    raise MemoryReadError('取消后未回到第 3 步回忆编成页')


def read_step3_memories(rt, *, set_no, cached, validate, tracker=None):
    """Return a stable Step 3 reference and inventory rows, in physical order."""
    frame = _shot(rt)
    seen = _slots(frame, set_no, rt=rt)
    reference = frame.img.copy(), tuple(row.get('card') for row in seen)
    rt.sleep(0.35)
    frame = _shot(rt)
    second = confirm_step3(frame, set_no, reference, rt=rt)
    entries = []
    for row, checked in zip(seen, second, strict=True):
        if row.get('empty'):
            continue
        try:
            # If either observation needed position correction, also verify
            # the selected illustration, printed name and large detail icon.
            item = None if row.get('realigned') or checked.get('realigned') else cached(row)
            if item is None:
                frame, item = _inspect(rt, frame, row, set_no, reference, tracker=tracker)
                confirm_step3(frame, set_no, reference, rt=rt)
                validate(row, item)
                _icon_view(rt, set_no, row, row, 'detail_verified')
            entries.append(item)
        except READ_FAILURES as error:
            reason = str(error) if isinstance(error, MemoryReadError) else '回忆画面或详情未通过核对'
            raise MemoryReadError(f'第 {set_no} 组第 {row["slot"] + 1} 格，{reason}') from None
    return reference, entries
