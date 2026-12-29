"""授業、外出、初始选项的屏幕证据。框、阈值和预览排除规则参考
matto49/hiro-gakumas-hero df0d2ae9 vision/event.py (AGPL-3.0-or-later)。
"""

import re
import unicodedata
from difflib import SequenceMatcher

import cv2
import numpy as np

from .ocr import ocr_boxes
from .textnorm import fold

REGION = (75, 470, 720, 950)
ROW_Y = (698, 799, 901)
BADGE_X = 520
_EFFECT = re.compile(r'を選択して|獲得|上昇|[+＋]\s*\d')


def _grey_row(hsv, y):
    # 按钮尾部避开文字和右上代价角标。
    band = hsv[y - 12:y + 12, 330:560]
    if not band.size:
        return False
    sat = band[..., 1]
    return bool(125 <= np.median(band[..., 2]) <= 190 and (sat < 40).mean() >= .9 and np.median(sat) < 20)


def grey_rows(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return [i for i, y in enumerate(ROW_Y) if _grey_row(hsv, y)]


def _selected(hsv):
    saturation = [(float(hsv[y - 12:y + 12, 120:520, 1].mean()), i) for i, y in enumerate(ROW_Y)]
    (best, index), (second, _), _ = sorted(saturation, reverse=True)
    return index if best >= 100 and best - second >= 40 else None


def _strip_badge_icon(text, box):
    start = text.find('トラブル')
    if start not in (1, 2):
        return text, box
    x, y, right, bottom = box
    return text[start:], (x + round(start * (right - x) / len(text)), y, right, bottom)


def _split(img):
    """先用整块文字分行。边界相交处，正文优先于角标，确认文字不混入幻影行。"""
    left, top, right, bottom = REGION
    labels, badges, detail = [[] for _ in ROW_Y], [[] for _ in ROW_Y], []
    for text, _, (x, y, r, b) in ocr_boxes(img[top:bottom, left:right], scale=2):
        text, (x, y, r, b) = _strip_badge_icon(text, (x + left, y + top, r + left, b + top))
        cy = (y + b) / 2
        if 480 <= cy <= 640:
            detail.append((y, text))
            continue
        for index, anchor in enumerate(ROW_Y):
            if abs(cy - anchor) <= 26 and x < 560:
                labels[index].append((x, text))
                break
            if 22 <= anchor - cy <= 56 and x >= BADGE_X:
                badges[index].append((text, x, y, b))
                break
    return labels, badges, detail


def _cost_kind(hsv, left, top, bottom):
    icon = hsv[max(0, top - 4):bottom + 4, max(0, left - 34):max(1, left - 2)]
    hues = icon[..., 0][(icon[..., 1] > 90) & (icon[..., 2] > 120)]
    if len(hues) < 15:
        return None
    middle = np.median(hues)
    if 15 <= middle <= 32:
        return 'p'
    if 33 < middle <= 85:
        return 'hp'
    return None


def _read_cost(img, hsv, y, badges):
    values = {'cost_hp': None, 'cost_p': None, 'trouble': any('トラブル' in text for text, *_ in badges)}
    for text, x, top, bottom in badges:
        number = re.search(r'-\s*(\d{1,3})', text) or re.fullmatch(r'\s*(\d{1,3})\s*', text)
        if not number:
            continue
        kind = _cost_kind(hsv, x, top, bottom)
        if kind or '-' in text:
            key = 'cost_p' if kind == 'p' or 'P' in text or 'Ｐ' in text else 'cost_hp'
            values[key] = int(number[1])
    if values['trouble'] or values['cost_hp'] is not None or values['cost_p'] is not None:
        return values

    # 其他选项被压暗后常读不到小字。单独读右上角时仍要求图标或负号。
    for scale in (6, 3):
        for text, _, (x, top, _, bottom) in ocr_boxes(img[y - 56:y - 22, 560:700], languages=('en-US',), scale=scale):
            number = re.search(r'\d{1,3}', text)
            if number:
                kind = _cost_kind(hsv, x + 560, top + y - 56, bottom + y - 56)
                if kind or '-' in text:
                    values['cost_p' if kind == 'p' or 'P' in text else 'cost_hp'] = int(number[0])
                    return values
    return values


def _label(parts):
    joined = ''.join(t for _, t in sorted(parts)).strip()
    clean = re.sub(r'^[\d\s>＞]+(?!\d*\s*(?:パーセント|%))', '', joined)
    clean = re.sub(r'^\S\s+', '', clean)
    return re.sub(r'[>＞\s]+$', '', clean) or None


def _effect(lines):
    return unicodedata.normalize('NFKC', '\n'.join(row[-1] for row in sorted(lines)))


def read_event_choices(img):
    labels, badges, detail = _split(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    selected = _selected(hsv)
    rows = [
        dict(index=i, center=[360, y], selected=selected == i, text=_label(labels[i]),
             disabled=_grey_row(hsv, y), **_read_cost(img, hsv, y, badges[i])) for i, y in enumerate(ROW_Y)
    ]
    return dict(choices=rows, selected=selected, complete=all(c['text'] for c in rows),
                effect=_effect(detail) if selected is not None and detail else None)


def _plain_dialogue(hsv, box):
    text = hsv[box.y1 + 10:box.y2 - 10, box.x1 + 40:box.x1 + 500]
    if not text.size:
        return False
    dark = text[..., 2] < 90
    vivid = (text[..., 1] > 100) & (text[..., 2] > 120)
    return bool(dark.mean() >= .04 and vivid.mean() <= .02)


def _button_orange(hsv, box):
    x, y, right, bottom = (max(0, int(k)) for k in (box.x1, box.y1, box.x2, box.y2))
    crop = hsv[y:bottom, x:right]
    if not crop.size:
        return 0.
    return float((cv2.inRange(crop, (5, 120, 180), (25, 255, 255)) > 0).mean())


def read_event_choice_page(img):
    """初始二选一等按实际按钮排序。只有所有行都能肯定未选中才允许逐项预览。"""
    from .classify import option_regions

    raw = read_event_choices(img)
    buttons = sorted(option_regions(img), key=lambda b: b.center.y)
    rows, aligned = [], []
    for choice in raw['choices']:
        button = next((b for b in buttons if abs(b.center.y - choice['center'][1]) <= 30), None)
        if button is None and (not choice['text'] or _EFFECT.search(choice['text'])):
            continue
        center = [int(button.center.x), int(button.center.y)] if button is not None else choice['center']
        rows.append(dict(choice, center=center, index=len(rows)))
        if button is not None:
            aligned.append(button)
    selected = next((row['index'] for row in rows if row['selected']), None)
    aligned_all = len(rows) >= 2 and len(rows) == len(aligned)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dialogue = (aligned_all and all(_plain_dialogue(hsv, b) for b in aligned)
                and not any(row['cost_hp'] or row['cost_p'] or row['trouble'] for row in rows))
    clear = aligned_all and selected is None and all(_button_orange(hsv, b) < .30 for b in aligned)
    return dict(choices=rows, selected=selected, effect=raw['effect'] if selected is not None else None, dialogue_only=dialogue,
                none_selected=clear, complete=bool(rows) and all(c['text'] for c in rows))


def effect_above(boxes, sel_y, option_texts, option_ys=None):
    """按实际按钮位置取上一行效果框，排除露出的原按钮文案和相似错字。"""
    names = [fold(t).replace(' ', '') for t in option_texts if t]
    lines = []
    for text, _, (x, y, r, b) in boxes:
        cy = (y + b) / 2
        if x + r < 300 or not 45 <= sel_y - cy <= 260:
            continue
        label = fold(text).replace(' ', '')
        if len(label) < 2 or any(label in name or (len(name) >= 2 and name in label) for name in names):
            continue
        if option_ys and any(abs(cy - yy) <= 30 for yy in option_ys):
            if any(name and SequenceMatcher(None, label, name).ratio() >= .6 for name in names):
                continue
        lines.append((y, x, text.strip()))
    return _effect(lines)
