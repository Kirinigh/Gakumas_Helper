"""三选一及轮间换牌的候选除去。候选和页面由当前决策的调用方提供。

按钮位置、观察窗口与变化阈值对照 matto49/hiro-gakumas-hero df0d2ae9
produce/card_exclude.py（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

from agent.production.contracts import Action
from agent.production.devices.active import clock as _clock
from agent.production.devices.active import sleep as _sleep
from agent.production.devices.active import device

from .ops import Run, roi_diff, button_sv, find_text, orange_lit

PAGE = 'SELECT_CARD'
SELECT_PROMPT = ('受け取るスキルカード',)
CANDIDATES = ((220, 880), (360, 880), (500, 880))
EXCLUDE_TAP = (133, 1096)
EXCLUDE_PILL, EXCLUDE_ON_VAL = (40, 1080, 150, 34), 210
CARDS_ROI = (140, 810, 440, 140)
MAIN_BTN = (260, 1062, 200, 50)
CONFIRM_TEXTS = ('除去する', '決定', 'はい', 'OK')
DIALOG_BUTTONS = (360, 1080, 720, 1240)
DONE_TEXTS = ('除去しました',)
LIT_TIMEOUT, DONE_TIMEOUT, RETURN_TIMEOUT = 3., 8., 15.


def exclude_enabled(img):
    return button_sv(img, EXCLUDE_PILL)[1] >= EXCLUDE_ON_VAL


def _resolve(run, selected, prompt):
    """选中边框本身会改变卡行。只和选中后的画面比，提示先于补牌也算已除去。"""
    returned = confirmed = False

    def observe(img):
        nonlocal returned, confirmed
        boxes = run.ocr(img)
        if find_text(boxes, DONE_TEXTS):
            return True
        if find_text(boxes, prompt) and roi_diff(selected, img, CARDS_ROI) > 12:
            returned = True
            return True
        if not confirmed and (button := find_text(boxes, CONFIRM_TEXTS, region=DIALOG_BUTTONS)):
            run.snap(img, 'confirm')
            run.tap(button)
            confirmed = True
        return False

    accepted, img = run.until(observe, DONE_TIMEOUT)
    run.snap(img, 'after')
    if not accepted:
        return run.result(False, '未观察到除去提示或补位后的候选', page_after=None)
    if not returned:
        returned, img = run.until(lambda im: find_text(run.ocr(im), prompt) is not None, RETURN_TIMEOUT)
        run.snap(img, 'returned' if returned else 'not-returned')
    return run.result(True, page_after=run.page if returned else None)


def exclude_card(pick_index, *, candidates=None, action=None, shoot=None, click=None, clock=_clock, sleep=_sleep,
                 ocr=None, calib=True, page=None, select_prompt=None):
    run = Run(action or Action.exclude_card(pick_index), page or PAGE, shoot or device.screenshot, click or device.click,
              clock, sleep, label='カード除去', ocr=ocr, calib=calib)
    points = CANDIDATES if candidates is None else list(candidates)
    if not 0 <= pick_index < len(points) or not points[pick_index]:
        return run.result(False, f'没有第 {pick_index} 张候选的中心')
    before = run.shoot()
    run.snap(before, 'open')
    brightness = button_sv(before, MAIN_BTN)[1]
    run.tap(points[pick_index])
    picked, selected = run.until(lambda im: exclude_enabled(im) or orange_lit(im, MAIN_BTN, brightness), LIT_TIMEOUT)
    run.snap(selected, 'picked')
    if not picked:
        return run.result(False, f'第 {pick_index} 张候选没选中')
    if not exclude_enabled(selected):
        return run.result(False, '「カード除去」仍是灰的')
    run.tap(EXCLUDE_TAP)
    return _resolve(run, selected, SELECT_PROMPT if select_prompt is None else select_prompt)
