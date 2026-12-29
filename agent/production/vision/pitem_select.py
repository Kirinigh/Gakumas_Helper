"""HIF 背包选择页。只观察外框，不推断袋中道具。

坐标与色域据 matto49/hiro-gakumas-hero df0d2ae9 vision/pitem_select.py，
识别接口及界面模板源自 kotones-auto-assistant (GPL-3.0)。
"""

import cv2

TITLE_BOX = (60, 560, 660, 700)
TITLE_MIN = 0.60
BAG_BOXES = ((40, 740, 250, 980), (255, 740, 465, 980), (470, 740, 690, 980))
COLORS = {'red': ((0, 10), (170, 180)), 'yellow': ((20, 35),), 'green': ((40, 80),)}
COLOR_MIN_PX = 1500
SELECTED_GROW = 1.08


def is_select_pitem(img) -> bool:
    from .hif import _match_white

    score, _ = _match_white(img, 'select_pitem_title', TITLE_BOX)
    return score >= TITLE_MIN


def _option(img, index, disabled):
    left, top, right, bottom = BAG_BOXES[index]
    row = dict(slot=index, color=None, rect=None, center=None, selected=None)
    pixels = img[top:bottom, left:right]
    if not pixels.size:
        return row, 0
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    best = COLOR_MIN_PX - 1
    area = 0
    for color, bands in COLORS.items():
        # 红色跨过色相零点，两段属于同一个外框。
        mask = None
        for lo, hi in bands:
            part = cv2.inRange(hsv, (lo, 121, 151), (hi, 255, 255))
            mask = part if mask is None else mask | part
        count = cv2.countNonZero(mask)
        if count > best:
            best = count
            x, y, w, h = cv2.boundingRect(mask)
            area = w * h
            row.update(color=color, rect=[left + x, top + y, w, h],
                       center=[left + x + w // 2, top + y + h // 2], selected=False if disabled else None)
    return row, area


def read_pitem_select(img, *, button_disabled: bool | None = None) -> dict:
    """禁用时为未选择。可领取时仅保留旧版面积差推断，选中帧仍待实测。"""
    if button_disabled is None:
        from .ui_templates import tpl

        button_disabled = tpl('InProduce.AcquireBtnDisabled').exists(img)
    readings = [_option(img, slot, button_disabled) for slot in range(len(BAG_BOXES))]
    options = [item for item, _ in readings]
    selected = None
    if not button_disabled:
        (largest, area), (_, second), _ = sorted(readings, key=lambda pair: pair[1], reverse=True)
        if area and area >= SELECTED_GROW * second:
            selected = largest['slot']
            for item in options:
                item['selected'] = item is largest
    return dict(options=options, selected=selected, confirm_enabled=not button_disabled)
