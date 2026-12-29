"""培育周历，不从柱高推算审查权重。

日程几何和色相取自 matto49/hiro-gakumas-hero df0d2ae9
vision/schedule_list.py (AGPL-3.0-or-later)。
"""

import re
from itertools import pairwise

import cv2
import numpy as np

from .schedule import text_centers

CLOSE = (360, 1190)
LIST_Y = (285, 1075)
ICON_XS = (306, 406, 506, 606)
_OPTIONS = (
    (0, 9, 'present', None), (10, 19, 'allowance', None), (20, 30, 'training', 'Vi'),
    (65, 84, 'shop', None), (85, 94, 'outing', None), (95, 104, 'training', 'Da'),
    (105, 118, 'class', None), (125, 140, 'sales', None), (155, 175, 'training', 'Vo'),
)


def _choices(hsv, y):
    for x in ICON_XS:
        tile = hsv[y-30:y+30, x-30:x+30]
        for faded, sat, light in ((False, 90, 120), (True, 30, 150)):
            colored = (tile[..., 1] > sat) & (tile[..., 2] > light)
            if colored.mean() < .5:
                continue
            hue = int(np.median(tile[..., 0][colored]))
            for low, high, option, attr in _OPTIONS:
                if low <= hue <= high:
                    yield dict(option=option, attr=attr), faded
                    break
            break


def _fill_gaps(labels):
    # 只补两端周数和间隔都符合普通行的一个缺口。
    inserted = [(w - 1, (y + below) // 2) for (w, y), (other, below) in pairwise(labels)
                if w - other == 2 and abs(below - y - 290) <= 20]
    return sorted([*labels, *inserted], key=lambda label: label[1])


def _week_row(lines, hsv, y):
    right = [(s, cy - y) for s, x, cy in lines if x >= 260]
    title = next((s for s, dy in right if -90 <= dy <= 10 and '試験' in s), None)
    if title:
        stage = 'final' if '最終' in title else 'mid1' if '中間' in title else None
        line = next((int(m[0]) for s, dy in right if abs(dy) <= 60 and (m := re.match(r'\d{2,4}', s))), None)
        return dict(kind='exam', options=[], faded=[], exam=dict(stage=stage, line=line))
    if any('追い込み' in s and abs(dy) <= 70 for s, dy in right):
        return dict(kind='oikomi', options=[dict(option='training', attr=None, oikomi=True)], faded=[False])
    if LIST_Y[0] + 35 <= y <= LIST_Y[1] - 35:
        visible = list(_choices(hsv, y))
        return dict(kind='normal', options=[o for o, _ in visible], faded=[dim for _, dim in visible])


def read_schedule_list(img, texts=None):
    if getattr(img, 'shape', ())[:2] != (1280, 720):
        return None
    if texts is None:
        from agent.production.vision.ocr import screen_texts

        texts = screen_texts(img)
    lines = list(text_centers(texts))
    if not any('スケジュール' in s and y > 1070 for s, _, y in lines):
        return None
    labels = [(int(s[:-1].replace('ろ', '3')), y) for s, x, y in lines
              if x < 260 and LIST_Y[0] <= y <= LIST_Y[1] and re.fullmatch(r'[\dろ]{1,2}週', s)]
    if not labels:
        return None
    labels.sort(key=lambda label: label[1])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    current, weeks = None, {}
    for week, y in _fill_gaps(labels):
        marker = hsv[y-25:y+25, 40:130]
        if ((marker[..., 1] > 90) & (marker[..., 2] > 120)).mean() > .35:
            current = week
        if row := _week_row(lines, hsv, y):
            weeks[week] = row
    return dict(weeks=weeks, current_week=current, close=list(CLOSE))


def merge(screens, current_week=None):
    weeks = {}
    for screen in screens:
        current_week = current_week or screen.get('current_week')
        for week, row in (screen.get('weeks') or {}).items():
            if row['kind'] == 'exam' and weeks.get(week, {}).get('kind') == 'exam' and not (row.get('exam') or {}).get('line'):
                continue
            weeks[week] = row
    timeline = []
    for week in sorted(weeks):
        row = {'week': week, **weeks[week]}
        if current_week is not None:
            row['done'] = week < current_week
            faded = row.get('faded') or []
            if row['done'] and len(faded) > 1 and faded.count(False) == 1:
                row['chosen'] = row['options'][faded.index(False)]
        timeline.append(row)
    return dict(weeks=timeline, current_week=current_week, total=max(weeks, default=None))
