"""培育满栏奖励的两种交易。只执行本次决策，事件和重试由所属培育会话记账。

布局、色阈值和反馈节拍对照 matto49/hiro-gakumas-hero df0d2ae9 的
produce/drink_swap.py (AGPL-3.0-or-later，KAA 派生部分 GPL-3.0)。
长说明、移动按钮和迟到确认沿用 GKH 培育路由的处理。
"""

import re

import cv2
import numpy as np

from agent.production.contracts import Action, ActionKind
from agent.production.vision.drinks import DIALOG_SLOT_Y, DIALOG_SLOTS_X
from agent.live_decision.drink_icons import ICON_SIZE, ROW_OFFSETS, EXAM_CENTERS, GREY_SAT_MAX
from agent.production.devices.active import clock as _clock
from agent.production.devices.active import sleep as _sleep
from agent.production.devices.active import device

from . import ops
from .ops import find_text

BAR_X = tuple(x for x, _ in EXAM_CENTERS)
BAR_Y = {'produce': EXAM_CENTERS[0][1] + ROW_OFFSETS[1], 'exam': EXAM_CENTERS[0][1]}
OFFER_CENTERS = tuple((x, DIALOG_SLOT_Y) for x in DIALOG_SLOTS_X)
RECEIVE_BTN, RECEIVE_TAP = ops.RECEIVE_ROI, ops.RECEIVE_TAP
BUTTON_TEXT_REGION = (200, 1060, 520, 1125)
SKIP_CHECKBOX = (253, 1006)
DETAIL_TITLE, DISCARD_TEXT = ('ドリンク詳細',), ('捨てる',)
CONFIRM_TITLE, CONFIRM_TEXTS = ('廃棄確認',), ('はい', '決定', 'OK')
DIALOG_BUTTONS = (360, 1080, 720, 1240)
OVERFLOW_HEADER, KEEP_TEXT = ('手持ち',), ('残す',)
SKIP_TITLE, CANCEL_TEXT = ('報酬スキップ',), ('キャンセル',)
DETAIL_TIMEOUT, STEP_TIMEOUT, DISCARD_TIMEOUT = 8., 3., 4.
LIT_TIMEOUT, TOGGLE_TIMEOUT, LEAVE_TIMEOUT = 3., 2., 5.
CONFIRM_RETAPS, SETTLE_TRIES, SETTLE_GAP, SETTLE_PX = 2, 4, .3, 4
OWNED_SCROLL, OWNED_SCROLL_TRIES, OWNED_SCROLL_SETTLE = (360, 900, 360, 650), 2, .6
LAST_ROWS = {}


def _run(action, page, shoot, click, clock, sleep, ocr, calib):
    label = '饮料溢出' if page == 'PDRINK_MAX' else '饮料替换'
    return ops.Run(action, page, shoot or device.screenshot, click or device.click, clock, sleep,
                   label=label, ocr=ocr, calib=calib)


def _orange(hsv):
    return cv2.inRange(hsv, (0, 90, 120), (20, 255, 255))


def checked(img, y):
    patch = img[max(0, y - 17):y + 17, 625:660]
    return bool(patch.size and cv2.countNonZero(_orange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))) >= 200)


def checkboxes(img):
    """按勾选方块定位，避免把多行说明的行中心当成勾选位置。容许一行像素断开。"""
    strip = img[250:1100, 612:648]
    if not strip.size:
        return []
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    grey = cv2.inRange(hsv, (0, 0, 151), (179, 29, 224))
    found = []
    for selected, mask in ((True, _orange(hsv)), (False, grey)):
        ys = np.flatnonzero(np.count_nonzero(mask, axis=1) >= 12)
        if ys.size:
            for group in np.split(ys, np.flatnonzero(np.diff(ys) > 2) + 1):
                if 20 <= group[-1] - group[0] <= 32:
                    found.append((250 + int(group[0] + group[-1]) // 2, selected))
    return sorted(found)


def select_left(boxes):
    for text, _, _ in boxes:
        if 'あと' in text and '選択' in text:
            match = re.search(r'あと\s*(\d+)', text.replace(' ', ''))
            return int(match[1]) if match else None
    return None


def _split_rows(ys, divider):
    return [y for y in ys if y < divider], [y for y in ys if y > divider]


def overflow_rows(boxes):
    header = find_text(boxes, OVERFLOW_HEADER)
    if header is None:
        return None
    keep = find_text(boxes, KEEP_TEXT)
    bottom = keep[1] - 30 if keep else 1280
    centers = []
    for text, _, (x1, y1, x2, y2) in boxes:
        x, y = (x1 + x2) // 2, (y1 + y2) // 2
        if 160 <= x <= 600 and abs(y - header[1]) > 20 and y < bottom and '受け取った' not in text and '手持ち' not in text:
            centers.append(y)
    rows = []
    for y in sorted(centers):
        if not rows or y - rows[-1] >= 45:
            rows.append(y)
    return _split_rows(rows, header[1])


def _visible(img, header):
    return _split_rows([y for y, _ in checkboxes(img)], header[1]) if header else ([], [])


def _toggle(run, y, want, what):
    if checked(run.shoot(), y) == want:
        return None
    run.tap((642, y))
    ok, image = run.until(lambda frame: checked(frame, y) == want, TOGGLE_TIMEOUT)
    run.snap(image, f'toggle-{what}')
    if not ok:
        return f'{what}的勾选框点了 {TOGGLE_TIMEOUT:.0f}s 未变为预期状态'


def _scroll(run, swipe, back=False):
    gesture = OWNED_SCROLL[2:] + OWNED_SCROLL[:2] if back else OWNED_SCROLL
    if swipe is None:
        device.swipe(*gesture, duration=.5)
    else:
        swipe(*gesture)
    run.sleep(OWNED_SCROLL_SETTLE)
    frame = run.shoot()
    header = find_text(run.ocr(frame), OVERFLOW_HEADER)
    return frame, _visible(frame, header)


def _keep(run, boxes):
    keep = find_text(boxes, KEEP_TEXT)
    if keep is None:
        return run.result(False, '没找到「残す」按钮')

    def changed(frame):
        nonlocal labels
        labels = run.ocr(frame)
        return find_text(labels, SKIP_TITLE) is not None or find_text(labels, OVERFLOW_HEADER) is None

    labels = []
    run.tap(keep)
    ok, image = run.until(changed, LEAVE_TIMEOUT)
    run.snap(image, 'after-keep')
    if find_text(labels, SKIP_TITLE):
        if cancel := find_text(labels, CANCEL_TEXT):
            run.tap(cancel)
        return run.result(False, '点「残す」后弹出「報酬スキップ」，新饮料未保留')
    if not ok:
        return run.result(False, f'点「残す」后 {LEAVE_TIMEOUT:.0f}s 仍在溢出页')
    return run.result(True, page_after=None)


def resolve_overflow(discard, *, receive_indexes=None, held=None, incoming=None, action=None, shoot=None, click=None,
                     clock=_clock, sleep=_sleep, ocr=None, calib=True, swipe=None):
    """奖励列表先让出容量，再勾指定的新饮料。可见行数给原决策器重新观测时使用。"""
    action = action or Action(ActionKind.CONTINUE, dict(pdrink_discard=discard))
    run = _run(action, 'PDRINK_MAX', shoot, click, clock, sleep, ocr, calib)
    LAST_ROWS.clear()
    frame = run.shoot()
    run.snap(frame, 'open')
    boxes = run.ocr(frame)
    header = find_text(boxes, OVERFLOW_HEADER)
    if header is None:
        return run.result(False, '认不出饮料溢出页（没读到「手持ちのドリンク」）')
    new, owned = _visible(frame, header)
    # 长说明可能盖住全部已有饮料。此时要滑动，不可拿旧行中心替换可见的新饮料。
    if not new:
        if held and incoming and incoming.get('center') and all(item.get('center') for item in held):
            new, owned = [int(incoming['center'][1])], [int(item['center'][1]) for item in held]
        else:
            new, owned = overflow_rows(boxes)
    LAST_ROWS.update(new=len(new), owned=len(owned))
    if not new:
        return run.result(False, '溢出页上没找到新饮料那一行（可能要往上滚）')
    remove = [discard] if isinstance(discard, int) else list(map(int, discard))
    take = [len(new) - 1] if receive_indexes is None else list(map(int, receive_indexes))
    if any(i < 0 or i >= len(BAR_X) for i in remove) or any(i < 0 or i >= len(new) for i in take):
        return run.result(False, '要领取或丢弃的饮料序号不在列表内')

    scrolled = False
    for _ in range(OWNED_SCROLL_TRIES):
        if all(i < len(owned) for i in remove):
            break
        frame, (_, owned) = _scroll(run, swipe)
        scrolled = True
    if scrolled:
        run.snap(frame, 'scrolled')
    if any(i >= len(owned) for i in remove):
        return run.result(False, f'滑动后只看到 {len(owned)} 瓶已有饮料，无法丢弃第 {remove} 瓶')
    for i in remove:
        if error := _toggle(run, owned[i], False, f'已有第 {i} 瓶'):
            return run.result(False, error)
    if scrolled:
        _, (new, owned) = _scroll(run, swipe, back=True)
        # 滑回后能看到的行数可能变了。策略未指定槽位时，取当前最下面一瓶。
        if receive_indexes is None:
            take = [len(new) - 1]
        if not new or any(i >= len(new) for i in take):
            return run.result(False, '滑回去后没找到新饮料那一行')
    for i in take:
        if error := _toggle(run, new[i], True, f'新饮料第 {i} 瓶'):
            return run.result(False, error)

    # 只在底栏明确提示尚有空位时补勾。最后优先恢复原定丢弃列表末尾的瓶子。
    spare = [y for i, y in enumerate(new) if i not in take]
    spare.extend(y for i, y in enumerate(owned) if i not in remove)
    spare.extend(owned[i] for i in reversed(remove) if i < len(owned))
    frame = run.shoot()
    boxes = run.ocr(frame)
    for y in spare:
        if not select_left(boxes):
            break
        if not checked(frame, y):
            if error := _toggle(run, y, True, '补勾饮料'):
                return run.result(False, error)
            frame = run.shoot()
            boxes = run.ocr(frame)
    if left := select_left(boxes):
        return run.result(False, f'勾完后仍是「あと{left}個選択」，没有选满')
    return _keep(run, boxes)


def overflow_page(img):
    from agent.production.vision.ui_templates import tpl

    header = find_text(ops.ocr_boxes(img), OVERFLOW_HEADER)
    return header is not None or tpl('InProduce.TextPDrinkMax').exists(img), header


def skip_incoming(*, sleep_s=_sleep):
    """仅负责溢出页的保留旧饮料动作，奖励跳过确认仍由所属页面处理。"""
    from agent.production.vision.pages import reward_skip_on_top
    from agent.production.vision.ui_templates import tpl, find_enabled, checkbox_checked

    first = device.screenshot()
    if reward_skip_on_top(first):
        return True
    if not overflow_page(first)[0]:
        return False
    frame = device.screenshot()
    visible, header = overflow_page(frame)
    if not visible or header and any(y < header[1] and selected for y, selected in checkboxes(frame)):
        return False
    leave = find_enabled('InProduce.ButtonLeave', frame)
    if leave is None:
        for mark in tpl('Common.CheckboxUnchecked').find_all(frame):
            if header and mark.rect.center[1] < header[1]:
                continue
            if checkbox_checked(frame, mark) is False:
                ops.dispatch(device.click, mark.rect.center)
                sleep_s(.2)
                leave = find_enabled('InProduce.ButtonLeave', device.screenshot())
                break
    if leave is None:
        return False
    ops.dispatch(device.click, leave.rect.center)
    return True


def bar_center(slot, slots=None, page='produce'):
    if not 0 <= slot < len(BAR_X):
        return None
    if slots and slot < len(slots) and slots[slot].get('center'):
        return tuple(map(int, slots[slot]['center']))
    return BAR_X[slot], BAR_Y[page]


def slot_empty(img, center):
    x, y = center
    half = ICON_SIZE // 2
    return ops.button_sv(img, (x - half, y - half, ICON_SIZE, ICON_SIZE))[0] < GREY_SAT_MAX


def occupied(img, slots=None):
    return sum(not slot_empty(img, bar_center(i, slots)) for i in range(len(BAR_X)))


def _discard_outline(region):
    """GKH 已标定的白色短按钮，仅在详情标题下方第一行右侧查找。"""
    if region.size:
        edges = cv2.Canny(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), 35, 90)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            x, y, w, h = cv2.boundingRect(contour)
            if (100 <= w <= 136 and 32 <= h <= 55 and cv2.contourArea(contour) > .7 * w * h
                    and region[y + h // 2, x + 12].min() >= 225):
                return x + w // 2, y + h // 2


def _detail(run, frame, rows=None, *, text_only=False):
    if rows is None:
        rows = run.ocr(frame)
    point = find_text(rows, DISCARD_TEXT)
    title = find_text(rows, DETAIL_TITLE)
    if not point and title and not text_only:
        from agent.production.vision.ocr import ocr_boxes

        top = title[1] + 20
        region = frame[top:top + 110, 520:690]
        # 注入读框器的离线回放同样只读取本次提供的像素。
        reader = ocr_boxes if run.ocr is ops.ocr_boxes else run.ocr
        local = find_text(reader(region), DISCARD_TEXT) or _discard_outline(region)
        if local:
            point = 520 + local[0], top + local[1]
    if not point or point[1] >= DIALOG_BUTTONS[1]:
        return None, None
    name = next((text for text, _, (x1, y1, x2, y2) in rows
                 if title and 160 <= (x1 + x2) // 2 < 510 and y1 <= point[1] <= y2), None)
    return point, name


def _settle(run, target, name, *, text_only=False):
    for _ in range(SETTLE_TRIES):
        run.sleep(SETTLE_GAP)
        current, label = _detail(run, run.shoot(), text_only=text_only)
        if not current:
            continue
        if name and label and label != name:
            return None
        if target and max(abs(a - b) for a, b in zip(target, current)) <= SETTLE_PX:
            return current
        target = current
    return target


def _discard_target(run):
    target = name = None

    def located(frame):
        nonlocal target, name
        target, name = _detail(run, frame)
        return target is not None

    found, frame = run.until(located, DETAIL_TIMEOUT)
    run.snap(frame, 'drink-detail')
    if not found:
        return None, None
    return _settle(run, target, name), name


def _yes(rows):
    return find_text(rows, CONFIRM_TEXTS, region=DIALOG_BUTTONS)


def _discard_press(run, button, name):
    moved = False

    def arrived(frame):
        nonlocal moved
        rows = run.ocr(frame)
        if find_text(rows, CONFIRM_TITLE) or _yes(rows) or not find_text(rows, DETAIL_TITLE):
            return True
        if name and not moved:
            point, label = _detail(run, frame, rows)
            if point and label == name and button[1] - point[1] > 55:
                moved = True
                run.tap(point)
        return False

    ok, frame = run.tap_confirmed(button, arrived, STEP_TIMEOUT, what='捨てる')
    if not ok:
        rows = run.ocr(frame)
        close = find_text(rows, ('閉じる',), region=(0, 1000, 720, 1280))
        if close and find_text(rows, DETAIL_TITLE) and not find_text(rows, DISCARD_TEXT):
            run.tap(close)
            run.sleep(SETTLE_GAP)
            # 效果说明退回详情时只点重新读出的「捨てる」，不能靠原按钮位置。
            point, label = _detail(run, run.shoot(), text_only=True)
            if name and label and label != name:
                return False, frame
            if point := _settle(run, point, name, text_only=True):
                ok, frame = run.tap_confirmed(point, arrived, STEP_TIMEOUT, what='捨てる')
    return ok, frame


def _confirm_discard(run, frame, before, slots):
    def closed(image):
        return find_text(run.ocr(image), DETAIL_TITLE + CONFIRM_TITLE) is None

    yes = _yes(run.ocr(frame))
    if yes:
        run.snap(frame, 'discard-confirm')
        ok, frame = run.tap_confirmed(yes, closed, STEP_TIMEOUT, what='はい')
        for _ in range(CONFIRM_RETAPS):
            if ok:
                break
            fresh = run.ocr(run.shoot())
            if not find_text(fresh, DETAIL_TITLE + CONFIRM_TITLE):
                ok = True
                break
            if not find_text(fresh, CONFIRM_TITLE) or not (point := _yes(fresh)):
                break
            run.tap(point)
            ok, frame = run.until(closed, STEP_TIMEOUT, min_checks=2)
        if not ok:
            return '点「廃棄確認」的「はい」后弹窗没关'

    # 饮料会向左压紧，已确认丢弃时以弹窗关闭为准。直接丢弃时必须少一瓶。
    confirmed = bool(yes)
    sent_now = False

    def removed(image):
        nonlocal confirmed, sent_now
        rows = run.ocr(image)
        sent_now = False
        if not find_text(rows, DETAIL_TITLE + CONFIRM_TITLE) and (confirmed or occupied(image, slots) == before - 1):
            return True
        # 迟到的确认框也会吞下第一次点击。按本帧仍在的按钮跟进，关框后在上面返回。
        if point := _yes(rows):
            sent_now = find_text(rows, CONFIRM_TITLE) is not None
            run.snap(image, 'discard-confirm')
            run.tap(point)
            confirmed = True
        return False

    ok, frame = run.until(removed, DISCARD_TIMEOUT)
    if not ok and sent_now:
        # 最后一次轮询才确认。返回的仍是点击前一帧，只再观察一次。
        frame = run.shoot()
        ok = closed(frame)
    run.snap(frame, 'after-discard')
    if not ok:
        return f'点「捨てる」后 {DISCARD_TIMEOUT:.0f}s 内饮料没少一瓶（之前 {before} 瓶，现在 {occupied(frame, slots)} 瓶）'


def discard_owned(r, slot, slots=None):
    center = bar_center(slot, slots)
    if center is None:
        return f'饮料栏没有第 {slot} 格'
    if slots and slot < len(slots) and slots[slot].get('state') == 'empty':
        return f'饮料栏第 {slot} 格是空的（识别）'
    frame = r.shoot()
    if slot_empty(frame, center):
        return f'饮料栏第 {slot} 格是空的'
    before = occupied(frame, slots)
    r.tap(center)
    point, name = _discard_target(r)
    if not point:
        return f'点饮料栏第 {slot} 格后未定位到详情中的「捨てる」'
    ok, frame = _discard_press(r, point, name)
    if not ok:
        return f'点「捨てる」后 {STEP_TIMEOUT:.0f}s 没出「廃棄確認」'
    return _confirm_discard(r, frame, before, slots)


def _receive(run, pick):
    baseline = ops.button_sv(run.shoot(), RECEIVE_BTN)[1]
    for tag in ('picked', 'picked-retry'):
        run.tap(OFFER_CENTERS[pick])
        lit, frame = run.until(lambda image: ops.orange_lit(image, RECEIVE_BTN, baseline), LIT_TIMEOUT)
        run.snap(frame, tag)
        if lit:
            break
    else:
        return run.result(False, f'已丢弃，选第 {pick} 个候选后「受け取る」未亮')

    def skipping(image):
        return find_text(run.ocr(image), ('受け取らない',), region=BUTTON_TEXT_REGION)

    if skipping(frame):
        run.tap(SKIP_CHECKBOX)
        ok, frame = run.until(lambda image: not skipping(image), LIT_TIMEOUT)
        run.snap(frame, 'unchecked-skip')
        if not ok:
            return run.result(False, '底部按钮仍为「受け取らない」，不按')

    def left(image):
        return ops.roi_diff(frame, image, RECEIVE_BTN, pad=0) >= ops.ROI_DIFF_THRESHOLD

    ok, after = run.tap_confirmed(RECEIVE_TAP, left, LEAVE_TIMEOUT, what='受け取る')
    run.snap(after, 'after-receive')
    if not ok:
        return run.result(False, f'点「受け取る」后 {LEAVE_TIMEOUT:.0f}s 画面没变')
    return run.result(True, page_after=None)


def swap_receive(pick, discard, *, slots=None, action=None, shoot=None, click=None, clock=_clock, sleep=_sleep, ocr=None, calib=True):
    run = _run(action or Action.activate_effect(pick), 'SELECT_DRINK', shoot, click, clock, sleep, ocr, calib)
    if not 0 <= pick < len(OFFER_CENTERS):
        return run.result(False, f'没有第 {pick} 个候选饮料')
    run.snap(run.shoot(), 'open')
    if error := discard_owned(run, discard, slots):
        return run.result(False, error)
    return _receive(run, pick)


def discard_then_receive(held_index, pick_slot, *, held, action=None, shoot=None, click=None, clock=_clock, sleep=_sleep, ocr=None, calib=True):
    """候选三选一只使用识别到的物理槽位，缺少目标或中心时不点底栏。"""
    slots = [dict(slot=i, state='drink') for i in range(len(BAR_X))]
    matches = 0
    half = ICON_SIZE // 2
    for item in held or ():
        if not isinstance(item, dict):
            continue
        i, center = item.get('index'), item.get('center')
        if type(i) is not int or not 0 <= i < len(slots):
            continue
        matches += int(i == held_index)
        if isinstance(center, (list, tuple)) and len(center) == 2 and all(isinstance(n, (int, float, np.integer)) for n in center):
            if half <= center[0] <= 720 - half and half <= center[1] <= 1280 - half:
                slots[i].update(center=center, drink_id=item.get('drink_id'), state=item.get('state', 'drink'))
    action = action or Action.activate_effect(pick_slot)
    if type(held_index) is not int or matches != 1 or not slots[held_index].get('center') or not 0 <= pick_slot < len(OFFER_CENTERS):
        run = _run(action, 'SELECT_DRINK', shoot, click, clock, sleep, ocr, calib)
        return run.result(False, '底栏饮料或领取候选位置未确定，不点')
    return swap_receive(pick_slot, held_index, slots=slots, action=action, shoot=shoot, click=click,
                        clock=clock, sleep=sleep, ocr=ocr, calib=calib)
