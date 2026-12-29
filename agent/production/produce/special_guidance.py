"""特别指导与 HIF 轮间共用的技能卡定制操作。

页面布局、日文识别和时序参照 matto49/hiro-gakumas-hero df0d2ae9
produce/special_guidance.py（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
选择哪张卡和购买几级由调用方决定，逐级返回菜单后才继续下一次。
"""

import re
import logging
import unicodedata
from dataclasses import dataclass
from collections.abc import Callable

from agent.production.contracts import Action, ActionKind
from agent.production.devices.active import clock as _clock
from agent.production.devices.active import sleep as _sleep
from agent.production.devices.active import device

from .ops import Run, button_sv, find_text, orange_lit

log = logging.getLogger(__name__)
PAGE = 'SPECIAL_GUIDANCE'
OPTION_CENTER = (442, 1009)
TITLE = ('特別指導',)
SELECTED_HINT = ('カスタマイズできます', 'スキルカードをカスタマイズ')
GRID_X0, GRID_Y0, GRID_STEP, GRID_COLS, GRID_ROWS = 140, 458, 147, 4, 3
SG_COLS, SG_ROW0, SG_PITCH = (119, 279, 438, 599), 707, 160
MENU_COLS, MENU_BLOCK_Y = (143, 364, 578), 845
CUSTOMIZE_TAP = (360, 1083)
CUSTOMIZE_BTN_ROI = (260, 1058, 200, 50)
BACK_TAP = (213, 1083)
EXEC_TAP = (497, 1083)
EXEC_BTN_ROI = (420, 1058, 170, 50)
EXEC_CONFIRM_TAP = END_CONFIRM_TAP = (500, 1160)
BOTTOM_RIGHT = (360, 1110, 720, 1220)
TOAST_TAP = (360, 1000)
TOAST_REGION = (0, 920, 720, 1130)
TOAST = ('カスタマイズしまし', 'をカスタマイズ', 'しました')
INFO_POPUP_TEXT = ('発揮されま', 'サポートイベント効果')
INFO_POPUP_OK = ('OK', '0K', 'ОK')
INFO_POPUP_OK_REGION = (180, 1100, 540, 1220)
ENTER_TIMEOUT, STEP_TIMEOUT, DONE_TIMEOUT = 5., 3., 8.
CONFIRM_APPEAR_S, CONFIRM_GONE_S, CONFIRM_TAPS = 8., 3., 2
LEAVE_FIND_S, LEAVE_RETAP_S, LEAVE_RETAPS = 5., 1.5, 3
MENU_NAME_REGION, MENU_NAME_WAIT_S, MENU_NAME_CHECKS = (150, 150, 720, 520), 2., 3
_END_REGION = (560, 940, 720, 1120)
_DASHES = str.maketrans('一－-―ｰ', 'ーーーーー', ' ')


def grid_center(index):
    """相談和轮间强化的三行小格。"""
    if 0 <= index < GRID_COLS * GRID_ROWS:
        return GRID_X0 + index % GRID_COLS * GRID_STEP, GRID_Y0 + index // GRID_COLS * GRID_STEP


def sg_grid_center(index):
    return SG_COLS[index % len(SG_COLS)], SG_ROW0 + index // len(SG_COLS) * SG_PITCH


def option_center(page_fields):
    for option in (page_fields or {}).get('options') or ():
        if option.get('option') == 'special_guidance' and option.get('center'):
            return tuple(option['center'])
    return OPTION_CENTER


def _runner(action, shoot, click, clock, sleep, ocr, calib):
    return Run(action, PAGE, shoot or device.screenshot, click or device.click, clock, sleep, label='特別指導', ocr=ocr, calib=calib)


def enter(page_fields=None, *, shoot=None, click=None, clock=_clock, sleep=_sleep, ocr=None, calib=True):
    action = Action(ActionKind.PRODUCE_NEXT, dict(step_type='SpecialGuidance', option='special_guidance'))
    run = _runner(action, shoot, click, clock, sleep, ocr, calib)
    run.page = 'ACTION_SELECT'
    x, y = option_center(page_fields)
    labels = (x-100, y+20, x+100, y+110)

    def transitioned(img):
        return find_text(run.ocr(img), TITLE, region=labels) is None

    img = run.shoot()
    run.snap(img, 'action-select')
    for attempt in range(3):
        # 末段仅等待慢切页，尚有选中说明时才需要补一次确认。
        if attempt != 2 or find_text(run.ocr(img), SELECTED_HINT):
            run.tap((x, y))
        ok, img = run.until(transitioned, ENTER_TIMEOUT if attempt == 2 else ENTER_TIMEOUT / 2)
        if ok:
            run.snap(img, 'entered')
            return run.result(True, page_after=PAGE)
    return run.result(False, f'点「特別指導」{len(run.taps)} 次后仍在选行动页')


def on_grid(boxes):
    return find_text(boxes, ('カスタマイズ可能スキルカード', 'カスタマイズするスキルカード')) is not None


def on_menu(boxes):
    return bool(find_text(boxes, 'カスタマイズメニュー') and find_text(boxes, '一覧に戻る'))


def has_toast(boxes):
    return find_text(boxes, TOAST, region=TOAST_REGION) is not None


def on_page(boxes):
    return on_grid(boxes) or has_toast(boxes) or find_text(boxes, 'カスタマイズメニュー') is not None


def dismiss_info_popup(r, boxes):
    if find_text(boxes, INFO_POPUP_TEXT):
        point = find_text(boxes, INFO_POPUP_OK, region=INFO_POPUP_OK_REGION, exact=True)
        if point:
            r.tap(point)
            return True
    return False


def _wait(r, check, timeout=STEP_TIMEOUT):
    """交回同一帧的图和文字；支援事件说明框不算业务回执。"""
    boxes = []

    def inspect(img):
        nonlocal boxes
        boxes = r.ocr(img)
        return not dismiss_info_popup(r, boxes) and check(boxes, img)

    ok, image = r.until(inspect, timeout)
    return ok, image, boxes


def _to_grid(r, tries=6, *, layout=None):
    layout = layout or SpecialGuidanceLayout()
    for _ in range(tries):
        image = r.shoot()
        boxes = r.ocr(image)
        if has_toast(boxes):
            r.snap(image, 'toast')
            r.tap(layout.toast_tap)
        elif on_grid(boxes):
            return True
        elif on_page(boxes):
            r.tap(layout.back_tap)
        else:
            r.snap(image, 'to-grid-lost')
            return False
        r.sleep(1.2)
    return False


def menu_items(boxes):
    """分三列读取余次、项目名、价格及上限。P 图标有时被认成圈号，不能作为十进制价格。"""
    items = [dict(item_index=i, name=None, price=None, left=None, maxed=False, center=[x, MENU_BLOCK_Y])
             for i, x in enumerate(MENU_COLS)]
    for raw, _, (left, top, right, bottom) in boxes:
        x, y = (left + right) // 2, (top + bottom) // 2
        entry = next((it for it in items if abs(it['center'][0] - x) <= 95), None)
        if entry is None:
            continue
        value = raw.replace(' ', '')
        if 785 <= y <= 812 and entry['left'] is None and (match := re.search(r'あと(\d+)回', value)):
            entry['left'] = int(match[1])
        if 815 <= y <= 860 and entry['name'] is None and not value.isdigit() and value not in ('+', 'P'):
            entry['name'] = value
        if 870 <= y <= 900 and entry['price'] is None and value.isdecimal():
            entry['price'] = int(value)
        if 895 <= y <= 920 and '上限' in value:
            entry['maxed'] = True
    return items


def _name_in(boxes, name, region):
    def normalize(text):
        return unicodedata.normalize('NFKC', text).translate(_DASHES)

    wanted = normalize(name)
    return any(wanted in normalize(text)
               for text, _, (l, t, r, b) in boxes
               if region[0] <= (l+r)//2 <= region[2] and region[1] <= (t+b)//2 <= region[3])


def _menu_name_ok(r, img, boxes, name, *, layout=None):
    name_in = layout.name_in if layout is not None else _name_in
    expected = name.rstrip('+')
    if name_in(boxes, expected, MENU_NAME_REGION):
        return True
    matched, img = r.until(lambda im: name_in(r.ocr(im), expected, MENU_NAME_REGION),
                           MENU_NAME_WAIT_S, min_checks=MENU_NAME_CHECKS)
    if not matched:
        r.keep(img, 'menu-name-mismatch')
    return matched


def _exec_confirm(r, level, *, fallback=EXEC_CONFIRM_TAP):
    """确认框先滑入。首次允许标题已明确、按钮文字缺失，补点必须同时读到按钮。"""
    def execute(boxes):
        return find_text(boxes, '実行する', region=BOTTOM_RIGHT)

    def closed(boxes, image):
        return has_toast(boxes) or not find_text(boxes, '実行確認')

    _, image, boxes = _wait(r, lambda b, im: find_text(b, '実行確認') and execute(b), CONFIRM_APPEAR_S)
    r.snap(image, f'exec-confirm-{level}')
    if not find_text(boxes, '実行確認'):
        return False
    for attempt in range(CONFIRM_TAPS):
        point = execute(boxes)
        if not point:
            if attempt:
                break
            if fallback is None:
                return False
            point = fallback
        r.tap(point)
        gone, image, boxes = _wait(r, closed, CONFIRM_GONE_S)
        if gone:
            break
        r.snap(image, f'exec-confirm-still-{level}-{attempt}')
    return True  # 只表示发过确认，是否完成由回到菜单决定。


@dataclass(frozen=True)
class SpecialGuidanceLayout:
    """一笔定制的布局和识别。轮间对话框可以替换位置、核价和确认回调。"""

    customize_tap: tuple = CUSTOMIZE_TAP
    customize_btn_roi: tuple = CUSTOMIZE_BTN_ROI
    back_tap: tuple = BACK_TAP
    toast_tap: tuple = TOAST_TAP
    exec_tap: tuple = EXEC_TAP
    exec_btn_roi: tuple = EXEC_BTN_ROI
    on_menu: Callable = on_menu
    name_in: Callable = _name_in
    menu_items: Callable = menu_items
    exec_confirm: Callable = _exec_confirm
    exec_confirm_tap: tuple | None = EXEC_CONFIRM_TAP


def _after_level(run, level, layout):
    # 关闭确认框和成功提示间可能短暂露出菜单，不能立即返回上一页。
    seen, img, _ = _wait(run, lambda b, im: has_toast(b), DONE_TIMEOUT)
    run.snap(img, f'after-{level}')
    if not seen:
        log.warning('定制第 %d 级未读到成功提示，继续观察菜单', level + 1)
    last = run.clock() - 1.
    boxes = []

    def menu(img):
        nonlocal boxes
        boxes = run.ocr(img)
        return layout.on_menu(boxes) and not has_toast(boxes)

    def dismiss(img):
        nonlocal last
        if run.clock() - last >= 1. and has_toast(boxes):
            run.tap(layout.toast_tap)
            last = run.clock()

    ready, _ = run.until(menu, DONE_TIMEOUT, tick=dismiss)
    return boxes if ready else None


def _buy_level(run, boxes, item_index, level, layout):
    # 调用方可逐级用实际价格与提案比对，核价失败返回空列表。
    options = layout.menu_items(boxes)
    if not 0 <= item_index < len(options):
        return None
    choice = options[item_index]
    if choice['maxed'] or choice['left'] == 0:
        return None
    run.tap(choice['center'])
    ready, image = run.until(lambda im: orange_lit(im, layout.exec_btn_roi), STEP_TIMEOUT)
    run.snap(image, f'item-{level}')
    if not ready:
        return None
    run.tap(layout.exec_tap)
    if layout.exec_confirm is _exec_confirm:
        accepted = _exec_confirm(run, level, fallback=layout.exec_confirm_tap)
    else:
        accepted = layout.exec_confirm(run, level)
    if accepted:
        return _after_level(run, level, layout)


def customize(card_index, item_index, *, levels=1, cards=None, card_name=None, shoot=None, click=None,
              clock=_clock, sleep=_sleep, ocr=None, calib=True, layout=None):
    layout = layout or SpecialGuidanceLayout()
    request = dict(card_index=card_index, item_index=item_index, levels=levels)
    run = _runner(Action(ActionKind.CONTINUE, dict(customize=request)), shoot, click, clock, sleep, ocr, calib)
    image = run.shoot()
    run.snap(image, 'grid')
    boxes = run.ocr(image)
    if dismiss_info_popup(run, boxes):
        run.sleep(1.)
        image = run.shoot()
        boxes = run.ocr(image)
    if not on_page(boxes):
        return run.result(False, '不在特別指導选卡页', page_after=None)
    if has_toast(boxes) or not on_grid(boxes):
        if not _to_grid(run, layout=layout):
            return run.result(False, '不在特別指導选卡页，没回到一览')
        image = run.shoot()
    entry = next((row for row in cards or () if row.get('index') == card_index), None)
    if card_index < 0 or (cards is not None and not entry):
        return run.result(False, f'没有第 {card_index} 张候选')
    name = card_name or (entry or {}).get('name')
    center = (entry or {}).get('center') or sg_grid_center(card_index)
    initial = button_sv(image, layout.customize_btn_roi)[1]
    run.tap(center)
    ready, image = run.until(lambda im: orange_lit(im, layout.customize_btn_roi, initial), STEP_TIMEOUT)
    run.snap(image, 'card-picked')
    if not ready:
        return run.result(False, f'点第 {card_index} 张卡后「カスタマイズ」没亮')
    run.tap(layout.customize_tap)
    opened, image, boxes = _wait(run, lambda b, im: layout.on_menu(b))
    run.snap(image, 'menu')
    if not opened:
        return run.result(False, '点「カスタマイズ」后没进定制菜单')
    if name and not _menu_name_ok(run, image, boxes, name, layout=layout):
        run.tap(layout.back_tap)
        return run.result(False, f'菜单页的卡不是「{name}」，已回到一览')
    count = 0
    while count < levels:
        boxes = _buy_level(run, boxes, item_index, count, layout)
        if boxes is None:
            break
        count += 1
    back = _to_grid(run, layout=layout)
    run.snap(run.shoot(), 'back-to-grid' if back else 'not-back')
    if count != levels:
        return run.result(False, f'定制只做了 {count}/{levels} 级' + ('' if back else '，没回到一览'))
    return run.result(True)


def _leave(r):
    frame = r.shoot()
    boxes = r.ocr(frame)
    if not on_page(boxes):
        return True
    for _ in range(4):
        if not has_toast(boxes):
            break
        r.tap(TOAST_TAP)
        r.sleep(1.2)
        boxes = r.ocr(r.shoot())
    deadline = r.clock() + LEAVE_FIND_S
    while not (point := find_text(boxes, '終了', region=_END_REGION)):
        if r.clock() >= deadline:
            r.snap(frame, 'leave-no-button')
            return False
        r.sleep(.5)
        frame = r.shoot()
        boxes = r.ocr(frame)
        if not on_page(boxes):
            return True
    r.tap(point)
    last, retries = r.clock(), 0

    def gone(texts, image):
        nonlocal last, retries
        elapsed = r.clock() - last
        dialog = find_text(texts, '終了確認')
        visible = on_page(texts)
        if elapsed >= .8 and (button := find_text(texts, '終了する', region=BOTTOM_RIGHT)):
            r.snap(image, 'leave-confirm')
        elif elapsed >= 1. and has_toast(texts):
            button = TOAST_TAP
        elif visible and not dialog and retries < LEAVE_RETAPS and elapsed >= LEAVE_RETAP_S:
            # 由菜单切回一览后按钮随之移动，旧位置可能落到卡上。
            button = find_text(texts, '終了', region=_END_REGION)
            if not button:
                return False
            retries += 1
        else:
            return not visible and not dialog
        r.tap(button)
        last = r.clock()
        return False

    done, frame, _ = _wait(r, gone, DONE_TIMEOUT)
    r.snap(frame, 'leave')
    return done


def leave(*, shoot=None, click=None, clock=_clock, sleep=_sleep, ocr=None, calib=True):
    run = _runner(Action(ActionKind.SHOP_END), shoot, click, clock, sleep, ocr, calib)
    ok = _leave(run)
    return run.result(ok, None if ok else '没能离开特別指導，未找到「終了」或操作无反应', page_after=None if ok else PAGE)
