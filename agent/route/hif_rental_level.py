"""A second, read-only check of the level label on a located support card.

Hiro's normal two-vote read can abstain when the white stroke is below 235
and the optional third engine is absent. Verify the glyphs with the bundled
numeric font and require independent OCR on the same tile. No target, cap,
previous board, or player information is an input to this decision.
"""

from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np

from agent.live_decision.hiro_runtime import hiro_module


def _canonical(image, rect):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (1280, 720, 3)
            or not isinstance(rect, (tuple, list)) or len(rect) != 4 or any(type(v) is not int for v in rect)):
        return None
    x, y, w, h = rect
    if (w not in (205, 211, 217) or h != round(118*w/211)
            or x < 0 or y < 0 or x+w > 720 or y+h > 1280):
        return None
    card = image[y:y+h, x:x+w]
    return cv2.resize(card, (211, 118), interpolation=cv2.INTER_LINEAR) if w != 211 else card


def _badges(card, screens):
    """Require the four icons to be well away from Hiro's light/dark boundary."""
    rank = screens._breaks(card, 0, 0)
    if type(rank) is not int or not 0 <= rank <= 4:
        return None
    for i in range(4):
        x = screens.BREAK_X0 + i*screens.BREAK_DX
        y, r = screens.BREAK_Y, screens.BREAK_R
        hsv = cv2.cvtColor(card[y-r-2:y+r+2, x-r-2:x+r+2], cv2.COLOR_BGR2HSV)
        # A flat highlight / empty strip is not four lit / unlit markers.
        if np.ptp(hsv[..., 2]) < 24:
            return None
        bright = (hsv[..., 2] >= 215) & (hsv[..., 1] <= 70)
        share = float(bright[2:-2, 2:-2].mean())
        if (i < rank and share < .52) or (i >= rank and share > .25):
            return None
    return rank


def _number(card, box):
    """Reject clipped, incomplete or uncertain digits, including isolated single digits."""
    x1, y1, x2, y2 = box
    crop = card[y1:y2, x1:x2]
    peak = float(np.percentile(crop.min(axis=2), 99))
    if peak < 190:
        return None
    # Normalize brightness for shape comparison only. The OCR sees the original exposure.
    adjusted = cv2.convertScaleAbs(card, alpha=255 / peak)
    digits = hiro_module('vision.digits')
    text, unsure, info = digits._read_glyphs(adjusted, box)
    if (unsure or not info or info['occluded'] or info['glyphs'] != 2
            or not re.fullmatch('[1-5][0-9]|60', text)):
        return None
    left, top, right, bottom = info['span']
    if not (0 < left < 18 and 29 <= right <= 50 and 15 <= bottom-top <= 27 and 83 <= (top+bottom)/2 <= 96):
        return None
    return text


def _agrees(crop, text):
    ocr = hiro_module('vision.ocr')
    # Recheck the same two views used by the normal reader. If either reports
    # conflicting digits we cannot distinguish a bad crop from a different card.
    accepted = False
    for binary in (False, True):
        if binary and not (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) > 235).any():
            continue
        pixels = ocr.digits_image(crop, white_min=235) if binary else crop
        rows = ocr.ocr(pixels, scale=3 if binary else 4, languages=('en-US',))
        if not rows:
            continue
        if len(rows) != 1:
            return False
        raw, score = rows[0]
        if not 0 <= score <= 1. or unicodedata.normalize('NFKC', raw).strip() != text:
            return False
        accepted |= score >= .90
    return accepted


def recover_level(image, tile) -> dict | None:
    """Return a fresh copy only for missing levels. Leave all contradictory reads unresolved."""
    from .hif_rental import _reliable

    if (not _reliable(tile) or tile.get('level') is not None
            or tile.get('attr') not in ('Vo', 'Da', 'Vi', 'HP') or tile.get('attr_icon') not in (None, tile['attr'])):
        return None
    card = _canonical(image, tile.get('rect'))
    if card is None:
        return None
    try:
        screens = hiro_module('vision.support_screens')
        icon = screens._attr_icon(card, 0, 0)
        if icon != tile['attr']:
            return None
        rank = _badges(card, screens)
        prior = tile.get('breaks')
        if rank is None or (not rank and prior is None) or prior is not None and (type(prior) is not int or prior != rank):
            return None
        box = screens.LEVEL_BOX
        text = _number(card, box)
        x1, y1, x2, y2 = box
        if not text or not _agrees(card[y1:y2, x1:x2], text):
            return None
        return dict(tile, level=int(text), breaks=rank, attr_icon=icon, level_recovered=True)
    except (AttributeError, ImportError, LookupError, OSError, TypeError, ValueError, cv2.error):
        return None
