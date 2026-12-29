"""审查日程的行、过线条件和属性。只合并屏幕中出现过的回合。

面板几何、图标色相和 OCR 修正规则参考 matto49/hiro-gakumas-hero
df0d2ae9 vision/schedule.py 和 vision/action.py (AGPL-3.0-or-later)。
"""

import re
from itertools import pairwise

import cv2
import numpy as np

CLOSE = (360, 1160)
PERMIL_X = ((60, 260), (260, 460), (460, 660))
PERMIL_Y = (225, 280)
ATTR_WORDS = (('ボーカル', 'Vo'), ('ダンス', 'Da'), ('ビジュアル', 'Vi'))
PERMIL_RATIO_MAX = 5
PANEL_WHITE_MIN = .60
_PERCENT = re.compile(r'(\d{2,5})[%％]')
_FAINT = re.compile(r"""^\D?(\d{2,5})(?:[%％:：“”"']|$)""")


def text_centers(texts):
    """日程和 NIA 共用屏幕坐标，兼容整屏文本和框列表。"""
    for item in texts:
        if hasattr(item, 'rect'):
            point = item.rect.center
            yield item.text.replace(' ', ''), int(point.x), int(point.y)
        else:
            left, top, right, bottom = item[-1]
            yield item[0].replace(' ', ''), (left + right) // 2, (top + bottom) // 2


def panel_open(img):
    if getattr(img, 'shape', ())[:2] != (1280, 720):
        return False
    body = cv2.cvtColor(img[300:1100, 40:680], cv2.COLOR_BGR2HSV)
    white = cv2.inRange(body, (0, 0, 231), (179, 24, 255))
    return cv2.countNonZero(white) >= PANEL_WHITE_MIN * white.size


def visible_attribute(hsv, minimum):
    from agent.production.vision.action import ATTR_HUE

    hue = hsv[..., 0][(hsv[..., 1] > 120) & (hsv[..., 2] > 150)]
    histogram = np.bincount(hue, minlength=180)
    counts = {key: histogram[low:high + 1].sum() for key, (low, high) in ATTR_HUE.items()}
    key = max(counts, key=counts.get)
    return key.capitalize() if counts[key] >= minimum else None


def _attr_by_icon(hsv, y):
    return visible_attribute(hsv[max(y - 20, 0):y + 20, 205:258], 250)


def _row_offset(text):
    text = text.replace(' ', '')
    if '現在のターン' in text:
        return 0
    if match := re.search(r'([\dろ]{1,2})ターン後', text):
        return int(match[1].replace('ろ', '3'))


def sane_permil(permil):
    """两格冲突时不能推断哪格错了。三格可用中位数排除粘连数字。"""
    if not permil:
        return None
    ordered = sorted(permil.values())
    ref = ordered[len(ordered) // 2]
    if ref <= 0:
        return None
    valid = {key: n for key, n in permil.items() if ref / PERMIL_RATIO_MAX <= n <= ref * PERMIL_RATIO_MAX}
    if len(ordered) == 2 and len(valid) < 2:
        return None
    return valid or None


def fix_icon_digit(raw):
    values = sane_permil({attr: int(text) * 10 for attr, text in raw.items()}) or {}
    if len(values) == 2:
        for attr in raw.keys() - values.keys():
            if len(raw[attr]) >= 3:
                repaired = sane_permil({**values, attr: int(raw[attr][1:]) * 10})
                if repaired and attr in repaired:
                    values[attr] = repaired[attr]
    return values


def _multipliers(lines):
    strict, loose = {}, {}
    for text, x, y in lines:
        if not PERMIL_Y[0] <= y <= PERMIL_Y[1]:
            continue
        for (left, right), (_, attr) in zip(PERMIL_X, ATTR_WORDS, strict=True):
            if left <= x < right:
                if match := _PERCENT.search(text):
                    strict.setdefault(attr, match[1])
                elif match := _FAINT.match(text):
                    loose.setdefault(attr, match[1])
    # 没有任何百分号时，考试画面上同高度的零散数字不能当作倍率。
    return (fix_icon_digit(loose | strict) or None) if strict else None


def _effect(lines, start, stop):
    cells = sorted((y, x, text) for text, x, y in lines if x > 150 and start <= y <= stop
                   and not any(name in text for name, _ in ATTR_WORDS))
    groups = []
    previous = None
    for y, x, text in cells:
        if previous is None or y - previous > 12:
            groups.append([])
        groups[-1].append((x, text))
        previous = y
    return ''.join(text for group in groups for _, text in sorted(group))


def _pass_line(lines):
    text = next((s for s, _, _ in lines if '突破' in s), None)
    if not text:
        text = next((s for s, _, _ in lines if '位' in s and '以上' in s), None)
    rank = re.search(r'(\d{1,2})位(?:以上|以内|で)', text or '')
    points = re.search(r'スコア(\d[\d,]*)以上', text or '')
    return dict(pass_text=text, pass_rank=int(rank[1]) if rank else None,
                pass_score=int(points[1].replace(',', '')) if points else None)


def read_schedule_panel(img, texts=None):
    if getattr(img, 'shape', ())[:2] != (1280, 720):
        return None
    if texts is None:
        from agent.production.vision.ocr import screen_texts

        texts = screen_texts(img)
    lines = list(text_centers(texts))
    turn = next((int(m[1]) for text, _, _ in lines if (m := re.search(r'現在(\d{1,2})ターン目', text))), None)
    labels = [(y, idx) for text, x, y in lines if x < 200 and (idx := _row_offset(text)) is not None]
    if turn is None and not labels:
        return None
    labels.sort(key=lambda label: label[0])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    rows, effects = {}, {}
    for (y, offset), (next_y, _) in pairwise([*labels, (None, None)]):
        attribute = _attr_by_icon(hsv, y)
        if attribute is None:
            title = next((s for s, x, cy in lines if abs(cy - y) <= 20 and x > 240), '')
            attribute = next((attr for name, attr in ATTR_WORDS if name in title), None)
        rows[offset] = attribute
        end = next_y - 15 if next_y is not None else min(1130, y + 160)
        if effect := _effect(lines, y + 30, end):
            effects[offset] = effect
    return dict(current_turn=turn, rows=rows, effects=effects, permil=_multipliers(lines), close=list(CLOSE), **_pass_line(lines))


def _timeline(panels, total, field):
    current = next((page['current_turn'] for page in panels if page.get('current_turn')), None)
    if current is None:
        return None
    known = {}
    for page in panels:
        for offset, value in (page.get(field) or {}).items():
            turn = current + offset
            if value or (field == 'rows' and turn not in known):
                known[turn] = value
    if not any(known.values()):
        return None
    return [known.get(t) for t in range(1, (total or max(known)) + 1)]


def turn_effects(panels, total_turns):
    return _timeline(panels, total_turns, 'effects')


def turn_types(panels, total_turns):
    return _timeline(panels, total_turns, 'rows')
