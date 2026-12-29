"""Anomaly rail for both exam and translated lesson crops.

Icon vocabulary, calibrated sizes, font spacing and thresholds adapted from
matto49/hiro-gakumas-hero df0d2ae9 vision/stance.py (AGPL-3.0-or-later).
"""

from functools import cache

import cv2
import numpy as np

REGION = (8, 225, 170, 305)
_NAMES = dict(Concentration='強気', Preservation='温存', OverPreservation='のんびり',
              FullPower='全力', StanceReset='指針解除')
_KINDS = {f'exam{name.lower()}': name for name in _NAMES}
_STAR = 'examfullpowerpoint'


@cache
def _icons():
    from .assets import icon_dir
    from .status import ICON_PREFIX

    folder = icon_dir('status')
    if folder is None:
        return {}, []
    bank = {}
    for key in (*_KINDS, _STAR):
        file = folder / f'{ICON_PREFIX}{key}.png'
        rgba = cv2.imread(str(file), cv2.IMREAD_UNCHANGED) if file.is_file() else None
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            return {}, []  # A missing competing icon can promote a false match.
        sizes = range(26, 35, 2) if key == _STAR else range(34, 43, 2)
        bank[key] = [cv2.resize(rgba[..., 3], (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
                     for s in sizes]
    star = bank.pop(_STAR)
    return bank, star


@cache
def _font():
    from PIL import ImageFont

    from .assets import font_path

    return ImageFont.truetype(str(font_path()), 200)


def _numeral(text):
    """Rasterize once per string. Pitch includes 4% extra spacing in the gauge."""
    from PIL import Image, ImageDraw

    font = _font()
    canvas = Image.new('L', (600, 300))
    pen = ImageDraw.Draw(canvas)
    x = 60
    for char in text:
        pen.text((x, 30), char, font=font, fill=255)
        x += font.getlength(char) + 8
    pixels = np.asarray(canvas)
    left, top, width, height = cv2.boundingRect((pixels > 127).astype('uint8'))
    return pixels[top:top + height, left:left + width]


def _resize(pixels, height):
    width = max(1, round(pixels.shape[1] * height / pixels.shape[0]))
    glyph = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
    return np.pad(glyph, 3).astype(np.float32)


def _render(text, height):
    return _resize(_numeral(text), height)


@cache
def _numbers(steps):
    """The coloured step diamond only supports the glyphs 1 and 2."""
    samples = []
    for number in ((1, 2) if steps else range(100)):
        pixels = _numeral(str(number))
        for height in (range(13, 17) if steps else range(14, 19)):
            glyph = _resize(pixels, height)
            mask = cv2.dilate(np.float32(glyph > 60), np.ones((5, 5), np.uint8)) if steps else None
            samples.append((number, glyph, mask))
    return samples


def _peak(area, template, mask=None):
    scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    if mask is not None:
        scores = scores[np.isfinite(scores)]
    return float(scores.max()) if scores.size else None


def _winner(scores, minimum, gap):
    if len(scores) >= 2:
        key, other = sorted(scores, key=scores.get, reverse=True)[:2]
        if scores[key] >= minimum and scores[key] - scores[other] >= gap:
            return key
    return None


def _read_number(img, *, steps):
    if steps:
        area = cv2.cvtColor(img[262:294, 56:84], cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        whites = img[246:277, 119:164].min(axis=2).astype(np.float32)
        area = np.clip((whites - 150) * (255 / 80), 0, 255)
    scores = {}
    for value, glyph, mask in _numbers(steps):
        sample = area
        if not steps:
            # Centre the full number on (141, 261), within three screen pixels.
            h, w = glyph.shape
            left, top = round(22 - w / 2), round(15 - h / 2)
            sample = area[max(0, top - 3):top + h + 3, max(0, left - 3):left + w + 3]
            if sample.shape[0] < h or sample.shape[1] < w:
                continue
        score = _peak(sample, glyph, mask)
        if score is not None:
            scores[value] = max(scores.get(value, -1), score)
    return _winner(scores, .60, .12) if steps else _winner(scores, .80, .02)


def read_stance(img):
    from .assets import font_path
    from .status import SLOT_X, SLOT_Y0, SLOT_HALF

    if img.shape[0] < REGION[3] or img.shape[1] < REGION[2]:
        return None
    icons, stars = _icons()
    if not icons:
        return None
    star = cv2.cvtColor(img[240:283, 79:123], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gauge = any(_peak(star, glyph) >= .75 for glyph in stars)
    r = SLOT_HALF - 3
    area = img[SLOT_Y0 - r:SLOT_Y0 + r, SLOT_X - r:SLOT_X + r].min(axis=2).astype(np.float32)
    scores = {key: max(_peak(area, g) for g in templates) for key, templates in icons.items()}
    key = _winner(scores, .60, .15) if gauge else _winner(scores, .66, .23)
    if not key and not gauge:
        return None
    kind = _KINDS.get(key)
    font = font_path() is not None
    if kind == 'StanceReset':
        kind, step = None, 0
    elif kind in ('Concentration', 'Preservation'):
        step = _read_number(img, steps=True) if font else None
    else:
        step = 1 if kind else None
    return dict(key=key, type=kind, step=step, score=round(scores[key], 3) if key else None,
                full_power_point=_read_number(img, steps=False) if font else None)


def merge_slot(statuses, stance):
    """A visible gauge owns slot zero even when the icon itself is covered."""
    if stance is None:
        return statuses
    rest = [s for s in statuses if s.get('slot') != 0]
    key = stance['key']
    if key:
        kind = _KINDS[key]
        value = dict(slot=0, kind='status', key=key, type=f'ProduceExamEffectType_Exam{kind}',
                     name=_NAMES[kind], score=stance['score'], value=stance['step'], unit=None)
        if stance['type'] is None:
            value['inactive'] = True
        rest.insert(0, value)
    return rest
