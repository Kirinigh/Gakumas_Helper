"""Inspect the initially selected memory of an occupied Step 3 slot.

Never click a list cell, reset filters, scroll, rent or use a fallback button.
A second tap on an already selected cell can commit it in the game.
"""
from __future__ import annotations

from contextlib import contextmanager

import cv2

from agent.live_decision.hiro_runtime import hiro_module

from .hif_preselect import _shot, _dispatch_once
from .hiro_cultivation import _replace

STEP = 'Produce.TextStepIndicator3'
NEXT = 'Produce.Step3.ButtonNext'
READ_FAILURES = (LookupError, TypeError, ValueError, OSError, AttributeError, RuntimeError, cv2.error)


class MemoryReadError(ValueError):
    """Only fixed descriptions and validated set/slot numbers may be shown."""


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
    _safe_screen(frame)
    nav = hiro_module('runtime.nav')
    if nav.find(frame, STEP) is not None:
        return nav.find(frame, NEXT)
    return None


def _slots(frame, set_no):
    if _overview(frame) is None:
        raise MemoryReadError('未确认第 3 步回忆编成页及「次へ」')
    check = hiro_module('produce.formation_check')
    numbers = {check.memory_set_number([(text, box)]) for text, _, box in frame.boxes} - {None}
    if type(set_no) is not int or not 1 <= set_no <= 20 or numbers != {set_no}:
        raise MemoryReadError('回忆套组号不明或与配置不符')
    seen = hiro_module('vision.memory_icons').read_step3_icons(frame.img)
    if [row.get('slot') for row in seen] != list(range(4)) or any(type(row['slot']) is not int for row in seen):
        raise MemoryReadError('未读齐四格回忆')
    found = set()
    for row in seen:
        card = row.get('card')
        if row.get('empty') is True and not card and not row.get('plan_mismatch'):
            continue
        if row.get('empty') or row.get('plan_mismatch') or not card or not row.get('known'):
            raise MemoryReadError(f'第 {row["slot"] + 1} 格回忆图标不明或计划不一致')
        if card in found:
            raise MemoryReadError('回忆赠牌重复，无法确认实际副本')
        found.add(card)
    return seen


def confirm_step3(frame, set_no, reference):
    """Check both the ordered skills and the illustrations before moving on."""
    seen = _slots(frame, set_no)
    original, cards = reference
    if tuple(row.get('card') for row in seen) != cards:
        raise MemoryReadError('回忆槽位或赠牌在核对期间发生变化')
    ops = hiro_module('produce.ops')
    for i, (x, y) in enumerate(hiro_module('produce.formation_writer').STEP3_SLOTS):
        if cards[i] and ops.roi_diff(original, frame.img, (x - 80, y - 25, 160, 65)) >= ops.ROI_DIFF_THRESHOLD:
            raise MemoryReadError(f'第 {i + 1} 格回忆插图在核对期间发生变化')
    return seen


@contextmanager
def guard_step3_next(rt, frame, set_no, reference):
    """Keep Hiro's debounce, checking the frame *after* any guard refresh."""
    confirm_step3(frame, set_no, reference)
    point = tuple(_overview(frame).rect.center)
    tap = rt.device.tap

    def unchanged(current):
        if current is not frame:
            confirm_step3(current, set_no, reference)
        return tuple(_overview(current).rect.center) == point

    def checked(x, y):
        _dispatch_once(rt, point, unchanged, lambda: tap(x, y))

    with _replace(rt.device, 'tap', checked):
        yield


def _check_illustration(overview, slot, image, picker):
    """Match the orange-framed original to the illustration left of its skill icon."""
    cells = [cell for cell in picker.grid_cells(image) if picker.cell_selected(image, cell)]
    if len(cells) != 1:
        raise MemoryReadError('未识别到唯一且完整的初始选中框')
    cell, = cells
    x, y, w, h = cell['rect']
    # Use the same inset and thumbnail tolerance as Hiro's cross-page check.
    source = image[y + 8:y + h - 8, x + 8:x + w - 8]
    icons = hiro_module('vision.memory_icons')
    left, top, _, bottom = icons.STEP3_ICONS[slot]
    center = (top + bottom) // 2
    x0, y0 = left - 230, center - 66
    area = overview[y0:center + 66, x0:left]
    if picker.cell_thumb(image, cell).std() < icons.MIN_STD:
        raise MemoryReadError('选中回忆插图对比度不足')
    _, _, (dx, dy), _ = cv2.minMaxLoc(cv2.matchTemplate(area, source, cv2.TM_SQDIFF))
    matched = dict(rect=(x0 + dx - 8, y0 + dy - 8, w, h))
    if not picker.same_row([dict(thumb=picker.cell_thumb(image, cell))],
                           [dict(thumb=picker.cell_thumb(overview, matched))]):
        raise MemoryReadError('初始选中插图与当前套组格子不一致')
    return cell['row'], cell['col']


def _page(frame, picker):
    _safe_screen(frame)
    boxes = frame.boxes
    if not picker.picker_open(boxes):
        return None, None
    cancel = hiro_module('produce.ops').find_text(boxes, 'キャンセル', region=(50, 1080, 335, 1240), exact=True)
    if cancel is None:
        raise MemoryReadError('未确认回忆选择页左下角「キャンセル」')
    return picker.detail_page(boxes), cancel


def _wait_page(rt, picker, target=None):
    for _ in range(12):
        rt.sleep(0.35)
        frame = _shot(rt)
        page, cancel = _page(frame, picker)
        if page not in (1, 2) or target is not None and page != target:
            continue
        return frame, page, cancel
    raise MemoryReadError(f'未确认回忆选择页及详情页码{f" {target}/2" if target else ""}')


def _entry(picker, pages, expected):
    memory = hiro_module('vision.memory')
    icons = hiro_module('vision.memory_icons')
    first, second = pages[1], pages[2]
    row = picker.read_card_page(first.boxes)
    # Require the exact printed name as well as the independent large icon.
    # Picker.read_card_page alone can accept a fuzzy match.
    name = row.get('card_text')
    card = hiro_module('vision.deck').card_from_name(name) if name else None
    if not card or card != row.get('card') or icons.card_key(card['card_id']) != expected:
        raise MemoryReadError('详情卡名或强化与回忆槽位不符')
    x1, y1, x2, y2 = icons.DETAIL_ICON
    icon = icons.read_icon(first.img[y1:y2, x1:x2])
    if not icon.get('known') or icon.get('card') != expected:
        raise MemoryReadError('详情大图标与回忆槽位不符')
    if row.get('timing') not in ('start', 'mid'):
        raise MemoryReadError('未确认回忆赠牌发放时机')
    abilities = picker.read_ability_page(second.boxes)
    if not abilities:
        raise MemoryReadError('未读到回忆能力')
    details = memory.read_ability_page(second.img, [(text, box) for text, _, box in second.boxes])
    if any(tile.get('truncated') for tile in details['stats']):
        raise MemoryReadError('回忆普通能力被截断')
    return dict(**row, stats=picker.read_stats(first.boxes), customized=memory._customized(first.img),
                abilities=abilities, ability=details['ability'], ability_truncated=details['ability_truncated'])


def _inspect(rt, frame, row, set_no, reference):
    slot = row['slot']
    picker = hiro_module('produce.memory_picker')
    point = hiro_module('produce.formation_writer').STEP3_SLOTS[slot]

    def same_set(current):
        return current is frame or bool(confirm_step3(current, set_no, reference))

    def same_page(current, previous, expected, button):
        if current is previous:
            return True
        return (_page(current, picker) == (expected, button)
                and _check_illustration(frame.img, slot, current.img, picker) == position)

    _dispatch_once(rt, point, same_set, lambda: rt.device.tap(*point))
    first, page, button = _wait_page(rt, picker)
    position = _check_illustration(frame.img, slot, first.img, picker)
    arrow = picker.PAGE_NEXT if page == 1 else picker.PAGE_PREV
    _dispatch_once(rt, arrow, lambda cur: same_page(cur, first, page, button), lambda: rt.device.tap(*arrow))
    second, other, cancel = _wait_page(rt, picker, 3 - page)
    if _check_illustration(frame.img, slot, second.img, picker) != position:
        raise MemoryReadError('翻页时选中回忆发生变化')
    entry = _entry(picker, {page: first, other: second}, row['card'])
    _dispatch_once(rt, cancel, lambda cur: same_page(cur, second, other, cancel), lambda: rt.device.tap(*cancel))
    for _ in range(12):
        rt.sleep(0.35)
        current = _shot(rt)
        if _overview(current) is not None:
            return current, entry
    raise MemoryReadError('取消后未回到第 3 步回忆编成页')


def read_step3_memories(rt, *, set_no, cached, validate):
    """Return a stable Step 3 reference and inventory rows, in physical order."""
    frame = _shot(rt)
    seen = _slots(frame, set_no)
    reference = frame.img.copy(), tuple(row.get('card') for row in seen)
    rt.sleep(0.35)
    frame = _shot(rt)
    confirm_step3(frame, set_no, reference)
    entries = []
    for row in seen:
        if row.get('empty'):
            continue
        try:
            item = cached(row)
            if item is None:
                frame, item = _inspect(rt, frame, row, set_no, reference)
                confirm_step3(frame, set_no, reference)
                validate(row, item)
            entries.append(item)
        except READ_FAILURES as error:
            reason = str(error) if isinstance(error, MemoryReadError) else '回忆画面或详情未通过核对'
            raise MemoryReadError(f'第 {set_no} 组第 {row["slot"] + 1} 格，{reason}') from None
    return reference, entries
