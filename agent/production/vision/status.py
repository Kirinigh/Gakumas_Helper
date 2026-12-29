"""Read the exam rail from the current 720×1280 frame and mounted artwork.

Geometry, icon comparisons and thresholds adapted from matto49/hiro-gakumas-hero
df0d2ae9, vision/status.py (AGPL-3.0-or-later, with kotones-auto-assistant
GPL-3.0 heritage). Effect labels come from the installed index and master.
"""

import re
import json
from functools import cache
from itertools import product

import cv2
import numpy as np

from agent.live_decision.upgrade import compact_ocr_text

from . import digits, layout
from .region_cache import cached

ICON_PREFIX = 'img_general_icon_exam-effect_'
_NODE = 'BuffListRoot/BuffList/ExamMainBuffView'
SLOT_X, SLOT_Y0 = map(round, layout.center(layout.EXAM, _NODE))
SLOT_PITCH = layout.node(layout.EXAM, _NODE)[1]['rect'][3]
SLOT_HALF = 28
MAX_SLOTS = 10
DIAMOND_MIN = .85
RED_MIN_RATIO = .15
BLUE = ((95, 120, 150), (110, 255, 255))
_SIMILAR = {'examstaminaconsumptiondown', 'examstaminarecoverrestriction'}
_TURN_DIGITS = str.maketrans('ろOolI|S', '3001115')
_ENCHANT_UNIT = {}


def _slot_y(k):
    return round(SLOT_Y0 + k * SLOT_PITCH)


def _slot(img, k, half=SLOT_HALF, dy=0):
    y = _slot_y(k) + dy
    return img[y - half:y + half, SLOT_X - half:SLOT_X + half]


@cache
def _sides():
    """Only three edges remain unobstructed when the value badge is visible."""
    y, x = np.mgrid[-32:32, -32:32] + .5
    sides = ((x < 0) & (y < 0), (x > 0) & (y < 0), (x < 0) & (y > 0))
    distance = abs(x) + abs(y)
    return {r: [np.flatnonzero(side & (abs(distance - r) <= .8)) for side in sides] for r in range(22, 31)}


def diamond_score_at(img, cx, cy):
    square = img[cy - 32:cy + 32, cx - 32:cx + 32]
    if square.shape[:2] != (64, 64):
        return 0., 0
    edges = cv2.Canny(cv2.cvtColor(square, cv2.COLOR_BGR2GRAY), 40, 120)
    hit = cv2.dilate(edges, None).ravel() != 0
    return max((min(float(hit[edge].mean()) for edge in sides), radius) for radius, sides in _sides().items())


def diamond_score(img, k):
    return diamond_score_at(img, SLOT_X, _slot_y(k))[0]


@cache
def _icon_index():
    from .assets import icon_dir

    directory = icon_dir('status')
    if directory is None:
        return {}, {}
    index = directory / 'index.json'
    data = json.loads(index.read_bytes()) if index.is_file() else {}
    unique, images = {}, {}
    for file in sorted(directory.glob('*.png')):
        alpha = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)[..., 3]
        key = file.stem.removeprefix(ICON_PREFIX)
        original = unique.setdefault(alpha.tobytes(), key)
        if original != key:
            data.setdefault(original, {}).setdefault('aliases', []).append(key)
            continue
        images[key] = [cv2.resize(alpha, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
                       for s in (30, 34, 38, 42)]
    return data, images


def _glyph(patch):
    return cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (0, 0, 215), (180, 70, 255)).astype(np.float32)


def _red_mask(hsv):
    h, s, v = cv2.split(hsv)
    return ((h <= 10) | (h >= 170)) & (s >= 120) & (v >= 150)


def _rank(ink, bank, keys, *, coarse=False):
    def scores(key):
        for shape in (bank[key][2:3] if coarse else bank[key]):
            if shape.shape[0] <= min(ink.shape):
                yield float(cv2.matchTemplate(ink, shape, cv2.TM_CCOEFF_NORMED).max())

    return sorted(((max(scores(key), default=0.), key) for key in keys), reverse=True)


def match_status_icon(patch):
    _, bank = _icon_index()
    if not bank:
        return [(0., ''), (0., '')]
    ink = _glyph(patch)
    leaders = _rank(ink, bank, bank, coarse=True)[:16]
    return _rank(ink, bank, (key for _, key in leaders))[:3]


def _split_pair(patch, top):
    # The two heart icons differ only by a tiny % or ×. Isolate the ink in
    # the coloured part of this same diamond before comparing those two.
    if {k for _, k in top[:2]} != _SIMILAR:
        return top
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    color = cv2.inRange(hsv, *BLUE)
    color[_red_mask(hsv)] = 255
    points = cv2.findNonZero(color)
    if points is None:
        return top
    hull = cv2.fillConvexPoly(np.zeros_like(color), cv2.convexHull(points), 1)
    return _rank(_glyph(patch) * hull, _icon_index()[1], _SIMILAR) + top[2:]


def _norm(gray):
    data = gray.astype(np.float32)
    data -= data.mean()
    return (data / (np.linalg.norm(data) + 1e-6)).ravel()


def _inner(bgr):
    h, w = bgr.shape[:2]
    r = h // 4
    center = bgr[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r]
    return cv2.resize(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY), (24, 24), interpolation=cv2.INTER_AREA)


@cache
def _card_index():
    from . import memory_icons
    from .assets import card_art_dir
    from .enchant_art import Sides

    folder = card_art_dir()
    if folder is None:
        from .prebuilt_card_art import gray, other_views, colour_views

        packed = gray('enchant')
        if packed is None:
            return [], np.empty((0, 576), np.float32), None
        labels, matrix = packed
        # Keep the side samples and centre rows in the same cache generation.
        return labels, matrix, Sides.build(labels, colour_views(other_views(labels)))
    vectors, colors = {}, []
    for path in sorted(folder.glob('*.png')):
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            h, w = image.shape[:2]
            side = min(h, w)
            x, y = (w - side) // 2, (h - side) // 2
            square = image[y:y + side, x:x + side]
            vectors[path.stem] = _norm(_inner(square))
            colors.append(memory_icons._art_feat(square, 0))
    names = list(vectors)
    sides = Sides.build(names, (names, np.stack(colors))) if names else None
    return names, np.asarray(list(vectors.values()), np.float32), sides


def match_enchant_card(img, k, *, strong_only=False):
    keys, matrix, sides = _card_index()
    if not keys:
        return 0., ''
    queries = [_norm(_inner(_slot(img, k, half, dy))) for half, dy in product((24, 26, 28), (-3, 0, 3))]
    scores = (matrix @ np.stack(queries, axis=1)).max(axis=1)
    best = scores.argmax()
    if sides is None:
        return (0., '') if strong_only else (float(scores[best]), keys[best])
    return sides.match(lambda half, dy: _slot(img, k, half, dy), keys[best], float(scores[best]),
                       strong_only=strong_only)


def _card_from_asset(key):
    from agent.production.master import card_by_asset

    stem = 'img_general_skillcard_'
    base = '-'.join(key.removeprefix(stem).split('-')[:2])
    return card_by_asset(stem + base) or card_by_asset(key)


def _turns_from_text(text):
    m = re.search(r'([0-9ろOolI|S]{1,2})ターン', compact_ocr_text(text))
    return int(m[1].translate(_TURN_DIGITS)) if m else None


def _label(img, y, above=False):
    from .ocr import ocr

    area = img[y - 36:y] if above else img[y - 2:y + 34]
    return compact_ocr_text(''.join(t for t, _ in ocr(area[:, SLOT_X + 14:SLOT_X + 130])))


def _bright_behind(img, k, above=False):
    y = _slot_y(k)
    line = img[y - 32:y - 4] if above else img[y + 2:y + 32]
    patch = line[:, SLOT_X + 12:SLOT_X + 60]
    return bool(patch.size and cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), *digits.WHITE).mean() >= 255 * .15)


def _turns_above(img, k):
    y = _slot_y(k)
    value, suffix = digits.read_leading_int(img, (SLOT_X + 12, y - 32, SLOT_X + 60, y - 4))
    if value is not None and suffix in ('text', None):
        return value
    if suffix == 'empty' and not _bright_behind(img, k, above=True):
        return None
    return _turns_from_text(_label(img, y, above=True))


def _unit(text):
    return next((unit for unit in ('%', 'ターン', '回') if unit in text), None)


def _value(img, k, kind, card_id=None, *, status_key=None):
    y = _slot_y(k)
    right = 78 if status_key == 'examlessonbuff' else 60
    # Suppress the white parts of the icon, preserving the number adjoining it.
    patch = img[y - 30:y + 50, SLOT_X - 40:SLOT_X + 140].copy()
    cv2.fillConvexPoly(patch, np.array([(40, 10), (60, 30), (40, 50), (20, 30)], np.int32), (0, 0, 0))
    value, suffix = digits.read_leading_int(patch, (52, 32, 40 + right, 62))
    if suffix == 'empty' and not _bright_behind(img, k):
        return None, None
    if value is not None:
        if suffix in ('%', None):
            return value, suffix
        if kind == 'enchant':
            unit = _ENCHANT_UNIT.get(card_id) or _unit(_label(img, y))
            if card_id is not None and unit is not None:
                _ENCHANT_UNIT[card_id] = unit
            return value, unit
    text = _label(img, y)
    if match := re.match(r'(\d+)(ターン|回|%)', text):
        return int(match[1]), match[2]
    value = digits.read_dddd(img, (SLOT_X + 12, y + 2, SLOT_X + right, y + 32))
    return value, _unit(text) if value is not None else None


def _status(k, ranked, *, debuff=False, inactive=False):
    score, key = ranked[0]
    meta = _icon_index()[0].get(key, {})
    margin = score - (ranked[1][0] if len(ranked) > 1 else 0.)
    if score < .6 or (meta.get('source') == 'capture' and (score < .72 or margin < .12)):
        return None
    row = dict(slot=k, kind='status', key=key, type=meta.get('type'), name=meta.get('name'),
               score=round(score, 3), margin=round(margin, 3))
    if inactive:
        return dict(row, inactive=True, value=0, unit=None)
    if debuff:
        row['debuff'] = True
        if key == 'examstaminaconsumptiondown':
            row.update(key='examstaminaconsumptionadd', type='ProduceExamEffectType_ExamStaminaConsumptionAdd', name='消費体力増加')
    others = [*meta.get('aliases', ()), *(name for other, name in ranked[1:] if score - other < .02)]
    if others:
        row['alternatives'] = others
    return row


def _identify(img, k, faint):
    patch = _slot(img, k)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, *BLUE).mean() >= .08 * 255
    ambiguous = None
    if blue or _red_mask(hsv).mean() >= RED_MIN_RATIO:
        ranked = _split_pair(patch, match_status_icon(patch))
        if row := _status(k, ranked, debuff=not blue):
            if row['score'] >= .72 or not row.get('alternatives'):
                return row
            ambiguous = row
    if ambiguous:
        # A blue illustration can barely match two white glyphs. Keep
        # the status unless the unbadged artwork identifies a known card.
        score, asset = match_enchant_card(img, k, strong_only=True)
        if score < .95 or not asset:
            return ambiguous
    else:
        score, asset = match_enchant_card(img, k)
    if blue and score < .75:
        return dict(slot=k, kind='status', key=None, score=round(ranked[0][0], 3), candidates=[key for _, key in ranked])
    card = _card_from_asset(asset) if asset and (blue or score >= (.7 if faint else .6)) else None
    if ambiguous and card is None:
        return ambiguous
    if not blue and card is None:
        if row := _status(k, match_status_icon(patch), inactive=True):
            return row
    return dict(slot=k, kind='enchant', asset=asset, score=round(score, 3),
                card_id=card._id if card else None, name=card.name if card else None)


def _read_slot(img, k, *, faint=False):
    row = _identify(img, k, faint)
    if row.get('inactive'):
        return row
    row['value'], row['unit'] = _value(img, k, row['kind'], row.get('card_id'), status_key=row.get('key'))
    if row['unit'] == '%' and (turns := _turns_above(img, k)) is not None:
        row['turns'] = turns
    if faint:
        row['faint'] = True
    return row


def read_status_column(img, *, cache=None):
    rows = []
    present = None
    for k in range(MAX_SLOTS):
        faint = not present if present is not None else diamond_score(img, k) < DIAMOND_MIN
        present = None
        if faint:
            if k + 1 == MAX_SLOTS or diamond_score(img, k + 1) < DIAMOND_MIN:
                break
            present = True
        y = _slot_y(k)
        region = img[y - 32:y + 36, SLOT_X - 32:SLOT_X + 130]
        rows.append(cached(cache, f'status{k}', region, lambda k=k, faint=faint: _read_slot(img, k, faint=faint)))
    return rows


def status_summary(entries):
    return {r['key']: r.get('value') for r in entries if r['kind'] == 'status' and r.get('key')}
