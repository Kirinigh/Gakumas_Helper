"""Read the acquisition dialog and the scrolled drink overflow list.

Slot geometry and matching criteria adapted from matto49/hiro-gakumas-hero
df0d2ae9 vision/{drinks,items}.py (AGPL-3.0-or-later, with parts based
on kotones-auto-assistant, GPL-3.0). Only installed game data is used.
"""

import re
import json
from difflib import SequenceMatcher
from functools import cache
from itertools import product

import cv2
import numpy as np

from agent.live_decision.upgrade import compact_ocr_text

from .textnorm import CHAR_VARIANTS

DIALOG_SLOTS_X = (222, 360, 498)
DIALOG_SLOT_Y = 880
SCALES = (1.05, 1.15, 1.25, 1.35)
_BOTTOM = 1075
_ICON_X = 104


@cache
def _templates():
    from .assets import source

    # The larger selection buttons use borderless versions of the KAA tiles.
    # These have a different scale and background from the exam HUD gallery.
    path = source().game_data('drinks')
    result = []
    if path:
        for file in sorted(path.iterdir(), key=lambda p: p.name):
            if not file.is_file():
                continue
            image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is not None and min(image.shape[:2]) > 12:
                inner = image[6:-6, 6:-6]
                result.append((file.stem, [cv2.resize(inner, None, fx=s, fy=s) for s in SCALES]))
    return result


def match_drink(slot):
    def peak(images):
        score = 0.
        for image in images:
            if image.shape[0] <= slot.shape[0] and image.shape[1] <= slot.shape[1]:
                score = max(score, float(cv2.matchTemplate(slot, image, cv2.TM_CCOEFF_NORMED).max()))
        return score

    ranking = sorted(((peak(sizes), key) for key, sizes in _templates()), reverse=True)
    if not ranking:
        return None, 0., 0.
    score, key = ranking[0]
    return key, score, score - (ranking[1][0] if len(ranking) > 1 else 0.)


def drink_info(asset_id):
    if asset_id is None:
        return None
    from agent.production.master import drink_by_asset

    result = dict(asset_id=asset_id)
    drink = drink_by_asset(asset_id)
    if drink is not None:
        result.update(name=drink.name, effect=getattr(drink, 'description', None) or getattr(drink, 'effect_display_text', None))
    return result


def read_drink_dialog(img):
    band = img[DIALOG_SLOT_Y - 50:DIALOG_SLOT_Y + 50]
    choices = []
    for slot, x in enumerate(DIALOG_SLOTS_X):
        key, score, margin = match_drink(band[:, x - 50:x + 50])
        choices.append(dict(slot=slot, score=round(score, 3), margin=round(margin, 3), **(drink_info(key) or {})))
    return choices


def _norm_effect(text):
    parts = text.replace('<nobr>', '').replace('</nobr>', '').translate(CHAR_VARIANTS)
    return re.sub(r'[\s（）()・%、。<>/a-zA-Z\[\]♥●★◆◇◎○•+＋\-ー.]', '', parts)


@cache
def _drink_effects():
    from agent.production.master import rows

    effects = {}
    for drink in rows('SELECT id, name, produceDescriptions FROM ProduceDrink;'):
        try:
            fragments = json.loads(drink['produceDescriptions'] or '[]')
        except ValueError:
            continue
        text = ''.join(fragment.get('text', '') for fragment in fragments)
        effects[drink['id']] = drink['name'], _norm_effect(text)
    return effects


def _similar(text, *, prefix=False):
    query = _norm_effect(text)
    if len(query) < (4 if prefix else 1):
        return []
    scores = []
    for key, (_, effect) in _drink_effects().items():
        ref = effect[:len(query)] if prefix else effect
        scores.append((SequenceMatcher(None, query, ref).ratio(), key))
    return sorted(scores, reverse=True)


def _scroll_complete(img):
    track = cv2.cvtColor(img[250:_BOTTOM, 676:684], cv2.COLOR_BGR2HSV)
    grey = cv2.inRange(track, (0, 0, 121), (180, 29, 214))
    lines = np.flatnonzero(np.count_nonzero(grey, axis=1) > grey.shape[1] / 2)
    return len(lines) < 50 or int(lines[-1]) + 250 >= 1050


def _blocks(boxes, top, divider, bottom):
    """Group by item, then reassemble OCR fragments horizontally inside a line."""
    pieces = []
    for text, (x, y, _, base) in boxes:
        center = (y + base) // 2
        if (150 <= x <= 620 and top < y and base < bottom and abs(center - divider) > 20
                and '手持ち' not in text and '受け取った' not in text):
            pieces.append((center, text, x))
    blocks = []
    for pos, text, left in sorted(pieces):
        if not blocks or pos - blocks[-1][-1][0] >= 50 or blocks[-1][0][0] < divider < pos:
            blocks.append([])
        blocks[-1].append((pos, text, left))
    for block in blocks:
        lines = []
        for part in block:
            if not lines or part[0] - lines[-1][0][0] > 12:
                lines.append([])
            lines[-1].append(part)
        ordered = [part for line in lines for part in sorted(line, key=lambda p: p[2])]
        yield ordered[0][0], ordered[-1][0], ''.join(p[1] for p in ordered)


def _overflow_icon(img, y, lib):
    from agent.production.master import drink_by_asset

    from .items import _best, _crop

    samples = []
    for size, dx, dy in product((56, 60, 64), range(-12, 13, 6), (-8, 0, 8)):
        tile = _crop(img, _ICON_X + dx - size // 2, y + dy - size // 2, size)
        if tile is not None:
            samples.append(cv2.resize(tile, (56, 56), interpolation=cv2.INTER_AREA))
    best = _best(lib, samples)
    if best:
        (score, key), (runner, _) = best
        if score >= .45 and score - runner >= .15 and (drink := drink_by_asset(key)) is not None:
            return dict(drink_id=drink.id, name=lib.names.get(key) or drink.name, method='icon',
                        score=round(score, 3), margin=round(score - runner, 3))
    return {}


def _row(img, lib, i, y, text):
    scores = _similar(text)
    score, key = scores[0] if scores else (0., None)
    gap = score - (scores[1][0] if len(scores) > 1 else 0.)
    data = dict(index=i, drink_id=None, name=None, y=y, center=[_ICON_X, y], method=None, score=round(score, 3), margin=round(gap, 3))
    if score >= .75 and gap >= .15:
        data.update(drink_id=key, name=_drink_effects()[key][0], method='effect')
    else:
        data.update(_overflow_icon(img, y, lib))
    return data


def read_overflow(img):
    from .ocr import ocr_boxes
    from .items import _library

    boxes = [(compact_ocr_text(text), rect) for text, _, rect in ocr_boxes(img)]
    header = next((rect for label, rect in boxes if '手持ち' in label), None)
    if not header:
        return None
    divider = (header[1] + header[3]) // 2
    start = next((rect[3] for label, rect in boxes if '受け取った' in label), 0)
    stop = next((rect[1] - 20 for label, rect in boxes if '残す' in label and rect[1] > divider), _BOTTOM)
    bottom = min(_BOTTOM, stop)
    incoming, held = [], []
    lib = _library('pdrink', 56)
    complete = _scroll_complete(img)
    for first, last, text in _blocks(boxes, start, divider, bottom):
        target = incoming if first < divider else held
        target.append(_row(img, lib, len(target), (first + last) // 2, text))
    if held and not complete and not held[-1]['drink_id'] and bottom - last < 60:
        # Only the final clipped line can be identified by a unique prefix.
        candidates = [key for score, key in _similar(text, prefix=True) if score >= .9]
        held[-1].update(partial=True, candidates=candidates)
        if len(candidates) == 1:
            key = candidates[0]
            held[-1].update(drink_id=key, name=_drink_effects()[key][0], method='effect_prefix')
    label = next((t for t, _ in boxes if 'あと' in t and '選択' in t), '')
    count = re.search(r'あと(\d+)', label)
    return dict(held=held, incoming=incoming[-1] if incoming else None, incomings=incoming,
                select_left=int(count[1]) if count else None, complete=complete)
