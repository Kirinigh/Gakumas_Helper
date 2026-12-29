"""Read reward choices, keeping each position even when its identity is unreadable.

Geometry and badge association follow matto49/hiro-gakumas-hero df0d2ae9
vision/card_select.py (AGPL-3.0-or-later), based on kotones-auto-assistant
CardSelectContext and badge.match (GPL-3.0).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .ocr import Box
from .hand_slots import letter_hits
from .ui_templates import box, tpl, normalize


@dataclass(frozen=True)
class CardOption:
    rect: Box
    card: object | None


def card_letters(img):
    region = box('InProduce.SkillCardSelect.CardsBox').xywh
    hits = letter_hits(normalize(img), region, threshold=.65)
    choices = []
    for rect in sorted((hit.rect for hit in hits), key=lambda b: (b.x1, b.y1)):
        if all(abs(rect.center.x - other.center.x) >= 30 for other in choices):
            choices.append(rect)
    return choices


def _dialog_card(crop):
    from .deck import match_grid_card

    return match_grid_card(crop)


_READERS = ContextVar('card_select_readers', default=(None, None))


@contextmanager
def readers(*, dialog_card=None, options=None):
    """Allow the active route to supply a cell matcher or a whole-panel supplement."""
    previous_cell, previous_panel = _READERS.get()
    token = _READERS.set((dialog_card or previous_cell, options or previous_panel))
    try:
        yield
    finally:
        _READERS.reset(token)


def base_card_options(img, *, reader=None):
    match = reader or _READERS.get()[0] or _dialog_card
    image = normalize(img)
    choices = []
    for letter in card_letters(image):
        x, y = letter.center.x, letter.y1
        crop = image[y - 105:letter.y2, x - 60:x + 60] if y >= 105 and x >= 60 else None
        choices.append(CardOption(letter, match(crop) if crop is not None else None))
    return choices


def select_card_options(img, *, reader=None):
    supplement = _READERS.get()[1]
    if supplement is not None and reader is None:
        # A supplement may first consult the normal panel reader.
        token = _READERS.set((_READERS.get()[0], None))
        try:
            return supplement(img)
        finally:
            _READERS.reset(token)
    return base_card_options(img, reader=reader)


def badge_match(objects, badges):
    """Assign each badge to at most one option, by proximity below its centre."""
    unused = list(badges)
    matches = []
    for obj in objects:
        x, y = obj.center
        distances = (((b.center.x - x)**2 + (b.center.y - y)**2, i)
                     for i, b in enumerate(unused) if obj.x1 <= b.center.x <= obj.x2 and b.center.y > y)
        closest = min(distances, default=None)
        matches.append(unused.pop(closest[1]) if closest is not None else None)
    return matches


def recommended_flags(img, options):
    if not options:
        return []
    marks = tpl('InProduce.TextRecommend').find_all(normalize(img))
    matched = badge_match((o.rect for o in options), (m.rect for m in marks))
    return [mark is not None for mark in matched]


def recommended_index(img, options):
    flags = recommended_flags(img, options)
    return flags.index(True) if any(flags) else None
