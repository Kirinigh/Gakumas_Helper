"""Physical hand positions and transient cards in a single 720px portrait.

The letter locations, HLS metric and preview thresholds follow
matto49/hiro-gakumas-hero df0d2ae9, vision/hand_slots.py (AGPL-3.0-or-later),
including kotones-auto-assistant play_cards.ui conventions (GPL-3.0).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ocr import Box
from .ui_templates import box, tpl, normalize

CARD_OFFSET = (57, 148)
CARD_SCALE = 168 / 256
DISABLED_RGB = (122, 125, 125)
RAISED_MIN = 0.85
RAISED_REGION = (150, 760, 420, 100)
PREVIEW_PINK_MIN = 300


def letter_hits(image, region, *, kinds='AM', threshold=None):
    """Iterate without sorting. The caller chooses the physical ordering for its panel."""
    for kind in kinds:
        yield from tpl(f'InProduce.{kind}').find_all(image, region=region, threshold=threshold)


def card_letters(img):
    return [hit.rect for hit in letter_hits(normalize(img), box('InProduce.BoxCardLetter').xywh, kinds='AMT')]


def has_color(img, rect, rgb, threshold=0.95):
    pixels = normalize(img)[rect.y1:rect.y2, rect.x1:rect.x2]
    if not pixels.size:
        return False
    ref = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HLS)[0, 0]
    values = cv2.cvtColor(pixels, cv2.COLOR_BGR2HLS)
    h, light, sat = cv2.split(np.abs(values.astype(np.float32) - ref))
    # Hue wraps at 180. Twice the hue component has weight four in the squared distance.
    delta = np.minimum(h, 180 - h) / 45
    return bool(np.any(delta**2 + (light / 255)**2 + (sat / 255)**2 <= 6 * (1 - threshold)**2))


@dataclass(frozen=True)
class HandSlot:
    rect: Box
    letter: Box
    available: bool

    @property
    def center(self):
        return self.rect.center


def art_box(letter):
    x, y = letter.center.x, letter.y1
    width, height = CARD_OFFSET
    return Box(x - width, y - height, x, y)


def hand_slots(img):
    image = normalize(img)
    letters = sorted(card_letters(image), key=lambda r: r.center.x)
    return [HandSlot(art_box(mark), mark, not has_color(image, mark, DISABLED_RGB)) for mark in letters]


def raised_card(img):
    hits = letter_hits(normalize(img), RAISED_REGION, threshold=RAISED_MIN)
    hit = max(hits, key=lambda m: m.score, default=None)
    return tuple(hit.rect.center) if hit is not None else None


def played_card_floating(img):
    """A selected preview has a pink number above it. A card leaving the hand does not."""
    point = raised_card(img)
    if point is None:
        return False
    x, y = point
    band = normalize(img)[max(0, y - 215):y - 160, max(0, x - 95):x + 95]
    hue, sat, value = cv2.split(cv2.cvtColor(band, cv2.COLOR_BGR2HSV))
    pink = ((hue <= 5) | (hue >= 160)) & (sat >= 120) & (value >= 180)
    return np.count_nonzero(pink) < PREVIEW_PINK_MIN
