"""Verify an ellipsized 2/2 H.I.F. panel without completing missing effects."""

from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np

from .chinai77_roster import MemorySkills


def _require(condition):
    if not condition:
        raise ValueError('回忆横幅被截断或未能唯一核实完整效果。')


def _printed(text):
    _require(isinstance(text, str))
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))


def _has_frame(image):
    # The blue bar spans both columns, unlike regular memory effects.
    if not isinstance(image, np.ndarray) or image.shape != (1280, 720, 3) or image.dtype != np.uint8:
        return False
    hsv = cv2.cvtColor(image[165:276], cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (88, 65, 135), (145, 255, 255)) > 0
    return (blue[:17, 35:685].mean(1).max() >= .75 and blue[-14:, 35:685].mean(1).max() >= .75
            and blue[24:90, 12:27].mean(0).max() >= .75 and blue[24:90, 693:708].mean(0).max() >= .75
            and blue[24:90, 141:636].mean() < .3)


def read_truncated_banner(memory, picker, frame, details, tracker):
    """Accept only a full, unique printed effect with the visible もっとみる affordance.

    Match the exact body against both the current tracker's enchant table and
    the legal MemoryAbility records. Never infer a hidden clause from a title,
    gift or prefix, even when that prefix uniquely identifies a candidate.
    """
    _require(tracker is not None and details.get('ability_truncated') is True and _has_frame(frame.img))
    stats = details['stats']
    _require(not any(row.get('truncated') for row in stats))
    badge = cost = False
    more = None
    body, tiles = [], []
    for raw, score, box in frame.boxes:
        x1, y1, x2, y2 = box
        cy = (y1 + y2) // 2
        if not 120 <= cy <= 515:
            continue
        text = _printed(raw)
        if not memory.PANEL_Y[0] <= cy <= memory.ABILITY_Y[1]:
            _require(not re.search(r'試験[ごこ]とに|H\.?I\.?F|以降\d+回まで|もっとみる|\.{3}', text))
            tiles.append((raw, score, box))
            continue
        _require(.8 <= score <= 1. and memory.PANEL_Y[0] <= y1 < y2 <= memory.ABILITY_Y[1]
                 and 0 <= x1 < x2 <= 720)
        if x1 < 140:
            if text in ('H.I.F', 'HIF'):
                _require(not badge and x2 <= 105 and cy <= 195)
                badge = True
            else:
                # Ignore only a number printed on the upper-left of the card
                # miniature, not a trigger count or free text near the banner.
                _require(not cost and 18 <= x1 < x2 <= 85 and 196 <= cy <= 222
                         and re.fullmatch('[0-9]{1,2}', text))
                cost = True
        elif text == 'もっとみる':
            _require(more is None and 460 <= x1 < x2 <= 685 and 232 <= cy <= 263)
            more = (x1, cy)
        else:
            _require(x1 <= 183 and x2 <= 696 and text)
            body.append((cy, x2, text))

    body.sort()
    _require(badge and more and len(body) == 3 and abs(body[-1][0] - more[1]) <= 10
             and body[-1][1] <= more[0] and all(12 <= b[0] - a[0] <= memory.LINE_PITCH_MAX
                                               for a, b in zip(body, body[1:])))
    visible = ''.join(text for _, _, text in body)
    _require(visible == _printed(details.get('ability')) and visible.endswith('...'))
    effect = visible[:-3]
    _require(re.fullmatch(r'試験ごとに、以降[1-9][0-9]*回まで、.+?使用後、.+', effect)
             and not re.search(r'もっとみる|発動不可|H\.?I\.?F|\.{2}|[<>]', effect)
             and effect.count('試験ごとに') == effect.count('使用後、') == 1)
    _require(tracker.displayed_memory_ability(visible) == effect)
    _require(len(MemorySkills(tracker).by_text.get(effect, ())) == 1)
    abilities = picker.read_ability_page(tiles)
    _require(len(stats) == len(abilities) <= 3)
    for stat, row in zip(stats, abilities, strict=True):
        _require(stat.get('active') is (not row.get('disabled')) and row.get('text')
                 and not effect.endswith(row['text'].rstrip('.')))
    return dict(abilities=[dict(text=effect, disabled=False), *abilities], ability=effect, ability_truncated=True)
