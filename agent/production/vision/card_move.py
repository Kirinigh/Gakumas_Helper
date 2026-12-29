"""Evidence for a pending card move, separate from removal or enhancement panels.

Panel geometry, transparency thresholds and effect vocabulary adapted from
matto49/hiro-gakumas-hero df0d2ae9 vision/card_move.py (AGPL-3.0-or-later).
"""

import re

import cv2
import numpy as np

TITLE_BAND = (0, 25, 360, 90)
BUTTON_BAND = (220, 1110, 640, 1210)
FOOTER_BAND = (140, 1100, 660, 1220)
BUBBLE_BOX = (100, 42, 260, 72)
BUBBLE_TOP_BOX = (40, 32, 280, 42)
BUBBLE_STRIPS = ((100, 32, 250, 39), (100, 73, 250, 79))
BUBBLE_MIN = .60
BUBBLE_TOP_MIN = .78
MOVE = '移動'


def _light_ratio(img, box, s_max=40, v_min=215):
    x, y, end, bottom = box
    pixels = img[y:bottom, x:end]
    if not pixels.size:
        return 0.
    mask = cv2.inRange(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV), (0, 0, v_min + 1), (180, s_max - 1, 255))
    return cv2.countNonZero(mask) / mask.size


def bubble(img):
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[0] < max(1152, img.shape[1]):
        return False
    # Both narrow strips are needed over transparent orange or blue backgrounds.
    return (_light_ratio(img, BUBBLE_BOX) >= BUBBLE_MIN
            or _light_ratio(img, BUBBLE_TOP_BOX) >= BUBBLE_TOP_MIN
            or all(_light_ratio(img, band, 55, 208) >= .90 for band in BUBBLE_STRIPS))


def _band_text(img, band):
    from .ocr import ocr_boxes

    x, y, right, bottom = band
    return ''.join(word for word, _, _ in ocr_boxes(img[y:bottom, x:right]))


def title(img):
    return _band_text(img, TITLE_BAND) if bubble(img) else None


def is_card_move(img):
    return MOVE in (title(img) or '') and MOVE in _band_text(img, BUTTON_BAND)


def _footer(image):
    line = _band_text(image, FOOTER_BAND).replace(' ', '')
    counts = re.search(r'(\d+)/(\d+)', line)
    selected, limit = map(int, counts.groups()) if counts else (None, None)
    return 'キャンセル' in line, selected, limit


def footer_meta(img):
    cancel, _, limit = _footer(img)
    return cancel, limit


def footer_selected_count(img):
    return _footer(img)[1]


_CHOICE = re.compile(r'exam_card_move-p_card_search-([\w-]*?)-select-\d+_(\d+)')
_DESTINATIONS = dict(hand='hand', hold='hold', deck_first='deck_top', grave='grave', lost='lost')
# Maintain the pinned destination priority for effects mentioning several zones.
_TITLES = {'手札へ移動': 'hand', '保留へ移動': 'hold', '山札の一番上へ移動': 'deck_top',
           'ランダムな位置へ移動': 'deck_top', '山札へ移動': 'deck_top', '捨札へ移動': 'grave', '除外へ移動': 'lost'}
_EFFECTS = {'手札に移動': 'hand', '保留に移動': 'hold', '山札の一番上に移動': 'deck_top',
            '山札のランダムな位置に移動': 'deck_top', '捨札に移動': 'grave', '除外に移動': 'lost', '除外': 'lost'}


def spec_from_effects(effect_ids):
    for effect in effect_ids or ():
        if match := _CHOICE.search(str(effect)):
            fields = reversed(match[1].split('-'))
            target = next((_DESTINATIONS[key] for key in fields if key in _DESTINATIONS), None)
            return target, max(1, int(match[2]))
    return None


def _spec(text, phrases):
    for phrase, target in phrases.items():
        if phrase in text:
            count = re.search(r'(\d+)枚', text)
            return target, int(count[1]) if count else 1
    return None


def spec_from_title(title_text):
    return _spec((title_text or '').replace(' ', ''), _TITLES)


def spec_from_text(text):
    return _spec(text, _EFFECTS) if text and '選択' in text else None


def tops_alpha_pair(img):
    """Read-only recognition of the existing two-card prompt."""
    if title(img) != '選択' or _footer(img) != (True, 0, 2):
        return None
    from .deck import REMOVAL_GRID, read_card_dialog

    rows = read_card_dialog(img, REMOVAL_GRID, geometry='dialog')['cards']
    if len(rows) == 2 and all(not row.get('dimmed') and row.get('card_id') == 'p_card-01-ref-1_099' for row in rows):
        points = [tuple(row['center']) for row in rows]
        if points[0] != points[1]:
            return points
    return None
