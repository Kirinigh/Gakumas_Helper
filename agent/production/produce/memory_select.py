"""本战确认页选拔回忆核对。坐标、读数容错和节拍对照
matto49/hiro-gakumas-hero df0d2ae9 produce/memory_select.py (AGPL-3.0-or-later)。
"""

import re
import logging

from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.active import sleep as _sleep

MEMORY_CHANGE_BTN = (636, 577)
MEMORY_SORT_BTN, MEMORY_SORT_NEWEST, MEMORY_SORT_OK = (527, 860), (413, 273), (500, 1160)
MEMORY_OK_BTN = (360, 1085)
MEMORY_CELLS = [(x, y) for y in (487, 627, 767) for x in (140, 360, 580)]
MEMORY_PAGES, MEMORY_CELL_WAIT, MEMORY_PAGE_READS = 12, .6, 3
MEMORY_HEADER_BAND = (100, 220)
_CONFUSIONS = {'35', '53', '68', '86', '08', '17', '71'}


class MemoryMismatch(ResumeBlocked):
    """核对后仍不是预定的选拔回忆，应交回开始确认页。"""


def memory_value_seen(value: str, texts: str) -> bool:
    """列表中优先找原值。仅数字容许一位已知的识别混淆，不跨分块。"""
    if value in texts:
        return True
    if not value.isdigit():
        return False
    for digits in re.findall(r'\d{' + str(len(value)) + '}', texts):
        errors = [a + b for a, b in zip(value, digits) if a != b]
        if len(errors) == 1 and errors[0] in _CONFUSIONS:
            return True
    return False


def _one_digit_off(value, tokens):
    for token in tokens:
        digits = re.sub(r'\D', '', str(token))
        for start in range(len(digits) - len(value) + 1):
            if sum(a != b for a, b in zip(value, digits[start:])) == 1:
                return True
    return False


def memory_missing_on_page(expect, *, shoot, texts=None, sleep=_sleep):
    """每次独立核对整页。三项中只缺一项才启用同一文字框内的单字误读容错。"""
    from agent.production.vision.ocr import screen_texts

    for attempt in range(MEMORY_PAGE_READS):
        if attempt:
            sleep(1.)
        image = shoot()
        tokens = list(texts(image)) if texts else [row.text for row in screen_texts(image)]
        values = ''.join(tokens).replace(',', '')
        missing = [v for v in expect if not memory_value_seen(v, values)]
        if not missing or (len(expect) >= 3 and len(missing) == 1 and _one_digit_off(missing[0], tokens)):
            return []
    return missing


def _memory_snap(img, tag):
    """排序和每页首格沿用本次任务绑定的记录器。"""
    from agent.production.produce.ops import save_frame

    if saved := save_frame(img):
        logging.getLogger(__name__).debug('选拔回忆 %s %s', tag, saved)


def select_memory(expect, *, shoot, click, swipe, texts_of=None, sleep=_sleep, boxes_of=None) -> bool:
    """按入手顺序逐格读选中栏。点击与确认全部交给宿主，耗尽时也要由它决定能否关闭。"""
    from agent.production.produce.ops import dispatch, find_text, ocr_boxes

    def tap(point, delay):
        dispatch(click, point)
        sleep(delay)

    def boxes(image):
        if boxes_of is not None:
            return boxes_of(image)
        return ocr_boxes(image) if image is not None else ()

    tap(MEMORY_CHANGE_BTN, 1.5)
    tap(MEMORY_SORT_BTN, 1.)
    image = shoot()
    _memory_snap(image, 'sort-dialog')
    rows = list(boxes(image))
    tap(find_text(rows, '入手', exact=True) or find_text(rows, '入手') or MEMORY_SORT_NEWEST, .5)
    image = shoot()
    _memory_snap(image, 'sort-picked')
    tap(find_text(boxes(image), '決定') or MEMORY_SORT_OK, 1.2)

    top, bottom = MEMORY_HEADER_BAND
    for page in range(MEMORY_PAGES):
        for index, point in enumerate(MEMORY_CELLS):
            tap(point, MEMORY_CELL_WAIT)
            image = shoot()
            if index == 0:
                _memory_snap(image, f'page{page:02d}')
            tokens = texts_of(image) if texts_of else [row[0] for row in ocr_boxes(image[top:bottom])]
            values = '|'.join(tokens).replace(',', '').replace(' ', '')
            if all(memory_value_seen(v, values) for v in expect):
                tap(MEMORY_OK_BTN, 2.)
                return True
        swipe(360, 900, 360, 620, 1.2)
        sleep(1.)
    tap(MEMORY_OK_BTN, 2.)
    return False
