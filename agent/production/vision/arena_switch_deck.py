"""Selected qualifying memory. Check every family against the same run before admitting a cut."""

import re
from datetime import date
from collections import Counter

import cv2
import numpy as np

from . import ocr, deck
from ..brain.memory_targets import compact, permanent_grade

_COLUMNS = tuple(round(27 + 90.6*i) for i in range(7))
_SIZE = 85


def saved_date(image):
    if image.shape != (1280, 720, 3):
        raise ValueError('选拔回忆尺寸不符。')
    rows = ocr.screen_texts(image, (10, 336, 488, 72))
    labels = [compact(t.text) for t in rows if t.conf >= .8]
    dates = [m[0] for text in labels if (m := re.match(r'20\d\d/\d\d/\d\d', text))]
    if '選抜試験' in labels and len(dates) <= 1:
        # A bright photo can join the first slash to the month. Read the
        # individual printed fields, never guess a digit or a separator.
        pieces = [compact(ocr.ocr_line(image[367:395, a:b])) for a, b in ((16, 75), (83, 115), (121, 155))]
        text = '/'.join(pieces)
        if re.fullmatch(r'20\d\d/\d\d/\d\d', text) and (not dates or text == dates[0]):
            date(*map(int, pieces))
            return text
    raise ValueError('无法核实选拔回忆的保存日期或类型。')


def _outlines(image):
    # The 7-column selected-memory grid has a dark blue-grey outer frame.
    b, g, r = cv2.split(image.astype(np.int16))
    return ((b > 69) & (b < 150) & (b-g > 5) & (b-g < 37) & (b-r >= 11) & (b-r < 46))


def _positions(image, label_y, *, bottom=1044):
    mask = _outlines(image)
    expected = label_y + 50
    result = []
    while expected + 78 < bottom:
        rows = []
        for x in _COLUMNS:
            band = mask[expected-10:expected+11, x+10:x+75]
            hits = np.where(band.mean(axis=1) >= .62)[0]
            if len(hits):
                rows.append(int(hits[0]) + expected - 10)
        if not rows:
            break
        y = round(float(np.median(rows)))
        if y+_SIZE > bottom:
            raise ValueError('选拔存档的技能卡区域被遮挡。')
        row = []
        for x in _COLUMNS:
            strip = mask[y+11:y+74]
            sides = (strip[:, x-1:x+4].mean(axis=0).max(), strip[:, x+81:x+87].mean(axis=0).max())
            cap = mask[y:y+4, x+11:x+73].mean(axis=1).max()
            if max(sides) > .57 and min(sides) > .25 or cap > .62:
                row.append((x, y))
        if not row or row != [(x, y) for x in _COLUMNS[:len(row)]]:
            raise ValueError('技能卡格有空洞。')
        result.extend(row)
        expected = y + 112
        if len(row) < 7:
            break
    return result


def _restricted(image, x, y):
    labels = [compact(t.text) for t in ocr.screen_texts(image, (x+22, y-24, 67, 58), scale=4)
              if t.conf >= .84]
    return labels.count('制限') == 1 and not any('重複' in t for t in labels)


def visible_grid(image, count, *, bottom=1044):
    """Only a full page with the heading and count is sufficient. No stitching by guess."""
    if image.shape != (1280, 720, 3) or not 0 < count <= 63:
        raise ValueError('选拔回忆画面或卡数无效。')
    rows = ocr.screen_texts(image, (5, 40, 267, bottom-40))
    starts = [t.rect.center.y for t in rows if compact(t.text) == 'スキルカード' and t.conf >= .85]
    if len(starts) != 1:
        raise ValueError('选拔存档技能卡标题不唯一。')
    cells = _positions(image, starts[0], bottom=bottom)
    if len(cells) != count:
        raise ValueError(f'选拔回忆牌组未读全，识别到 {len(cells)}/{count} 张。')
    return cells


def verify_grid(image, actual, read, *, original=None, excluded=()):
    """A positive badge only corroborates grade. Exact grades and provenance stay in Cards."""
    positions = visible_grid(image, len(actual))
    if not all(permanent_grade(row.get('upgrade')) for row in actual):
        raise ValueError('选拔牌组存在无法确认的永久强化等级。')
    expected = Counter((row['card_id'], bool(row['upgrade'])) for row in actual)
    if original is not None and len(original) != len(positions):
        raise ValueError('切换前后的选拔卡组张数不符。')
    result = []
    for index, (x, y) in enumerate(positions):
        tile = image[y:y+_SIZE, x:x+_SIZE]
        prior = original[index] if original is not None else None
        removing = prior is not None and prior[0] in excluded
        peak = np.percentile(tile.max(axis=2), 90)
        dark = peak < 218
        if removing:
            if not dark or not _restricted(image, x, y):
                raise ValueError(f'第 {index+1} 格缺少可核实的「制限」标记。')
            # Disabled copies remain in place. Cross-check the family under the dim
            # overlay rather than inferring a removal from a missing card.
            card = deck._dimmed_card(tile, 255/max(1, peak), read)
            if not card or card._id != prior[0]:
                raise ValueError('受限卡格与预计排除的卡名不符。')
            result.append(prior)
        else:
            if dark:
                raise ValueError(f'第 {index+1} 格额外变灰，未确认可带入。')
            card, grade = read(tile), deck.read_upgrade(tile)
            if not card or not permanent_grade(grade):
                raise ValueError(f'第 {index+1} 格的卡名或强化标记不明。')
            row = [card._id, bool(grade)]
            if prior is not None and row != prior:
                raise ValueError('切换前后的存档牌组顺序或强化状态改变。')
            result.append(row)
    if Counter(map(tuple, result)) != expected:
        raise ValueError('选拔存档牌组与末场核实的卡名或强化状态不一致。')
    return result
