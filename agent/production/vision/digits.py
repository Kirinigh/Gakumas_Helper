"""Read a single field and retain its original-frame bounds for the exam host.

Glyph calibration and fallback rules adapted from matto49/hiro-gakumas-hero
df0d2ae9, vision/digits.py (AGPL-3.0-or-later, based in part on
kotones-auto-assistant, GPL-3.0). The original font is a separate local asset.
"""

import re
from functools import cache
from itertools import pairwise
from dataclasses import dataclass

import cv2
import numpy as np

WHITE = ((0, 0, 190), (180, 70, 255))
MIN_SCORE = .7
GLYPH_H = 40
_SMALL = np.ones((3, 3), np.uint8)
_RING = np.ones((9, 9), np.uint8)
_CORRECT = str.maketrans('oOlI', '0011')


def _scale(mask):
    h, w = mask.shape
    size = max(round(GLYPH_H * w / h), 1), GLYPH_H
    return cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 127


def _iou(a, b):
    """Centre both masks without creating two padded copies for each comparison."""
    if a.shape[1] < b.shape[1]:
        a, b = b, a
    start = (a.shape[1] - b.shape[1]) // 2
    overlap = np.count_nonzero(a[:, start:start + b.shape[1]] & b)
    return float(overlap / max(1, np.count_nonzero(a) + np.count_nonzero(b) - overlap))


@cache
def _templates():
    from .assets import font_path

    path = font_path()
    if path is None:
        return {}
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(path), 160)
    glyphs = {}
    for ch in '0123456789%':
        canvas = Image.new('L', (240, 240))
        ImageDraw.Draw(canvas).text((20, 20), ch, fill=255, font=font)
        ink = (np.asarray(canvas) > 127).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(ink)
        glyphs[ch] = _scale(ink[y:y + h, x:x + w])
    return glyphs


def _best_char(glyph):
    return max(((_iou(glyph, shape), ch) for ch, shape in _templates().items()), default=(0., None))


@dataclass(frozen=True, slots=True)
class _Part:
    label: int
    x: int
    y: int
    w: int
    h: int

    @property
    def end(self):
        return self.x + self.w

    @property
    def base(self):
        return self.y + self.h

    def match(self, labels):
        return _best_char(_scale(labels[self.y:self.base, self.x:self.end] == self.label))

    def outlined(self, labels, dark):
        roi = np.s_[max(0, self.y - 4):self.base + 4, max(0, self.x - 4):self.end + 4]
        ink = (labels[roi] == self.label).astype(np.uint8)
        rim = cv2.dilate(ink, _RING) > ink
        return rim.any() and dark[roi][rim].mean() >= .55


def _components(mask, minimum):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    parts = [_Part(i, *map(int, row[:4])) for i, row in enumerate(stats[1:], 1) if row[4] >= minimum]
    return labels, sorted(parts, key=lambda p: p.x)


class _Strip:
    """Use one segmentation for leading status numbers, groups and OCR evidence."""

    def __init__(self, img, box, threshold, *, leading=False):
        x, y, right, bottom = box
        self.x, self.y = max(0, x - 14), max(0, y - 7)
        self.left, self.right = 3 * (x - self.x), 3 * (right - self.x)
        top, base = 3 * (y - self.y), 3 * (bottom - self.y)
        self.height = base - top
        self.parts, self.noise = [], []
        crop = img[self.y:bottom + 7, self.x:right + 14]
        if not crop.size:
            return
        pixels = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
        dark = hsv[..., 2] < threshold
        mask = cv2.inRange(hsv, *WHITE)
        mask[cv2.dilate(dark.astype(np.uint8), _SMALL) != 0] = 0
        self.labels, parts = _components(cv2.morphologyEx(mask, cv2.MORPH_OPEN, _SMALL), 60)
        for part in parts:
            # A crossing final digit belongs to this column. A glyph starting
            # in the next column does not. Status suffixes can start further out.
            if part.end <= self.left or (not leading and part.x >= self.right):
                continue
            if top <= part.y + part.h / 2 <= base:
                (self.parts if part.outlined(self.labels, dark) else self.noise).append(part)
        self.matches = {}

    def match(self, part):
        if part not in self.matches:
            self.matches[part] = part.match(self.labels)
        return self.matches[part]

    def aligned(self):
        candidates = [p for p in self.parts if p.h <= 1.2 * self.height]
        readable = [p for p in candidates if self.match(p)[0] >= MIN_SCORE]
        if not readable:
            return self.parts

        def same_line(ref, p):
            return abs(ref.y - p.y) <= .25 * ref.h and .75 * ref.h <= p.h <= 1.25 * ref.h

        anchor = max(readable, key=lambda ref: sum(same_line(ref, p) for p in readable))
        return [p for p in candidates if same_line(anchor, p)]

    def group(self, align):
        row = self.aligned() if align and _templates() else self.parts
        height = max(p.h for p in row)
        threshold = height * .6
        groups = []
        for p in row:
            if p.h < threshold:
                continue
            if not groups or p.x - groups[-1][-1].end > .45 * height:
                groups.append([])
            groups[-1].append(p)
        chosen = max(groups, key=lambda g: sum(min(p.end, self.right) - max(p.x, self.left) for p in g))
        left = min(p.x for p in self.parts + self.noise if p.h >= threshold)
        span = (self.x + chosen[0].x // 3, self.y + min(p.y for p in chosen) // 3,
                self.x + (max(p.end for p in chosen) + 2) // 3, self.y + (max(p.base for p in chosen) + 2) // 3)
        missing = _occlusion(chosen, self.noise, [p for p in self.parts if p not in row])
        hits = [self.match(p) for p in chosen]
        parts = [(ch, round(score, 2), p.w, p.h) for (score, ch), p in zip(hits, chosen, strict=True)]
        text = ''.join(ch for score, ch in hits if score >= MIN_SCORE)
        return text, missing or len(chosen) != len(text), dict(
            span=span, left=self.x + left // 3, glyphs=len(chosen), parts=parts, occluded=missing)


def _middle(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _occlusion(group, noise, displaced):
    width, height = _middle(p.w for p in group), _middle(p.h for p in group)
    edge = max(p.base for p in group)

    def near(p):
        return p.end > group[0].x - width and p.x < group[-1].end + width

    # A flash can wash out an outline or merge with a digit's top. In the
    # latter case alignment alone can silently turn a ten into a one.
    return (any(near(p) and .75 * height <= p.h <= 1.35 * height and p.w <= 2 * width for p in noise)
            or any(near(p) and .75 * height <= p.h <= 1.6 * height and abs(edge - p.base) <= .25 * height
                   for p in displaced))


def _read_glyphs(img, box, *, align=False):
    def scan(threshold):
        strip = _Strip(img, box, threshold)
        return strip.group(align) if strip.parts else ('', False, None)

    first = scan(140)
    if (not first[0] or first[1]) and _templates():
        soft = scan(170)
        if soft[0] and not soft[1]:
            return soft
    return first


def read_text(img, box, *, align=False):
    return _read_glyphs(img, box, align=align)[:2]


def read_int(img, box, *, align=False):
    text, uncertain = read_text(img, box, align=align)
    return int(match[0]) if not uncertain and (match := re.search(r'\d+', text)) else None


def read_leading_int(img, box):
    """Distinguish an empty duration from an unreadable one and split its unit."""
    if not _templates():
        return None, None
    line = _Strip(img, box, 140, leading=True)
    digits = [p for p in line.parts if 36 <= p.h <= 60]
    if not digits:
        hidden = any(36 <= p.h <= 60 and p.w <= 60 for p in line.noise)
        return None, None if hidden else 'empty'
    h = max(p.h for p in digits)
    text, first, last, unit = '', None, None, None
    for part in digits:
        score, ch = line.match(part)
        if score < MIN_SCORE or not ch.isdigit() or (last is not None and part.x - last > .45 * h):
            if not text and part.x < line.left:
                continue
            unit = 'text'
            break
        if first is None:
            first = part.x
        last = part.end
        text += ch
    if not text or first > line.left + h:
        return None, None
    for part in line.noise:
        before = part.x >= line.left and first - h <= part.end <= first + 2
        if .75 * h <= part.h <= 1.35 * h and (before or last - 2 <= part.x <= last + h):
            return None, None
    for part in line.parts:
        if part.h <= .65 * h and last - 2 <= part.x <= last + .6 * h:
            score, char = line.match(part)
            if char == '0' and score >= MIN_SCORE:
                return int(text), '%'
    return int(text), unit


def _crop(img, box):
    x, y, right, bottom = box
    return img[y:bottom, x:right]


def read_pill_pct(img, box):
    """One decimal place is implicit in the growth badge, even if the dot vanishes."""
    crop = _crop(img, box)
    if not crop.size or not _templates():
        return None
    pixels = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    white = cv2.inRange(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV), (0, 0, 200), (180, 60, 255))
    labels, parts = _components(white, 45)
    height, width = labels.shape
    inner = [p for p in parts if p.x > 0 and p.y > 0 and p.end < width and p.base < height]
    full = [p for p in inner if p.h >= .35 * height]
    if not full:
        return None
    h = float(np.median([p.h for p in full]))
    line = [p for p in full if .8 * h <= p.h <= 1.2 * h]
    if not 3 <= len(line) <= 5 or line[0].x < h or any(b.x - a.end > h for a, b in pairwise(line)):
        return None
    start, end = line[0], line[-1]
    area = labels[min(p.y for p in line):max(p.base for p in line), max(0, int(start.x - 1.5 * start.w)):start.x]
    if np.isin(area, [p.label for p in parts if p not in inner]).sum() >= 2 * h:
        return None
    number = ''
    for part in line[:-1]:
        score, char = part.match(labels)
        if score < MIN_SCORE or not char.isdigit():
            return None
        number += char
    score, char = end.match(labels)
    if score >= MIN_SCORE:
        return int(number) / 10 if char == '%' else None
    if any(.3 * h <= p.h <= .7 * h and end.x - end.w <= p.x + p.w / 2 <= end.x + 2 * end.w for p in inner):
        return int(number) / 10
    return None


@cache
def _dddd():
    try:
        import ddddocr
    except ModuleNotFoundError as exc:
        if exc.name != 'ddddocr':
            raise
        return None
    return ddddocr.DdddOcr(show_ad=False)


def _recognize(pixels):
    model = _dddd()
    if model is None:
        return ''
    ok, png = cv2.imencode('.png', pixels)
    return (model.classification(png.tobytes()) or '') if ok else ''


def dddd_digits(crop):
    if crop is None or not crop.size:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, mono = cv2.threshold(cv2.resize(gray, None, fx=2, fy=2), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return [int(n) for n in re.findall(r'\d+', _recognize(mono))]


def read_dddd(img, box):
    pixels = _crop(img, box)
    if not pixels.size:
        return None
    text = _recognize(cv2.resize(pixels, None, fx=2, fy=2)).translate(_CORRECT)
    return int(m[0]) if (m := re.search(r'\d+', text)) else None


def read_percent_digits(img, box):
    """Second read of just the number, independent of the layout OCR boxes."""
    if img is None:
        return None
    if (value := read_dddd(img, box)) is not None:
        return value
    # GKH ships the line recognizer even when the optional digit model is absent.
    from .ocr import ocr_line

    try:
        text = ocr_line(_crop(img, box), scale=2.)
    except LookupError:  # No Maa OCR owner for an offline, boxes-only parse.
        return None
    match = re.fullmatch(r'[>＞›]?\s*(\d{2,5})\s*[%％]?', text.strip())
    return int(match[1]) if match else None


def read_white_digits(img, box):
    """Discard the health bar cap and specular highlights behind the stamina badge."""
    pixels = _crop(img, box)
    if not pixels.size:
        return None
    labels, parts = _components(cv2.inRange(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV), *WHITE), 1)
    if not parts:
        return None
    high = max(parts, key=lambda p: (p.h, -p.label))
    keep = [p.label for p in parts if p.h >= .7 * high.h and abs(p.y - high.y) <= .3 * high.h]
    ink = np.zeros_like(pixels)
    ink[np.isin(labels, keep)] = 255
    return read_dddd(ink, (0, 0, ink.shape[1], ink.shape[0]))


def _local_text(img, box, zoom):
    from .ocr import ocr

    return ''.join(t for t, _ in ocr(_crop(img, box), scale=zoom))


def read_number(img, box, *, align=False):
    number = read_int(img, box, align=align)
    if number is not None:
        return number
    full = read_dddd(img, box)
    if _templates() or not (info := _read_glyphs(img, box, align=align)[2]):
        return full
    start = max(box[0], info['left'] - 4)
    if start == box[0] or (inner := read_dddd(img, (start, *box[1:]))) == full:
        return full
    for zoom in (6., 3.):
        text = _local_text(img, box, zoom).translate(str.maketrans('⓪①②③④⑤⑥⑦⑧⑨', '0123456789'))
        digits = re.sub(r'\D', '', text)
        if digits and int(digits) in (full, inner):
            return int(digits)
    return None


def _result(value, confidence, note, method='dddd'):
    return value, dict(method=method if value is not None else None, confidence=confidence, note=note)


def _score_no_font(img, span, parts, number):
    text = _local_text(img, span, 9.).replace(',', '').replace(' ', '')
    alternative = int(text) if text.isdecimal() else None
    if number is not None and number == alternative:
        return _result(number, .8, '无数字字体：ddddocr 与 Vision 一致')
    h, w = _middle(p[3] for p in parts), _middle(p[2] for p in parts)
    count = sum(height >= .85 * h and width <= 1.6 * w for _, _, width, height in parts)
    note = f'无数字字体：ddddocr {number}、Vision {alternative}、整高字形 {count} 个'
    if number is not None and alternative is not None:
        short, long = sorted(map(str, (number, alternative)), key=len)
        if long.startswith(short) or long.endswith(short):
            return _result(int(long), .6, note)
    if number is not None and len(str(number)) == count:
        return _result(number, .6, note)
    return _result(None, None, note + '，对不上，丢弃')


def read_score(img, box):
    """Read the entire player column. Never let a shorter OCR result replace a digit."""
    text, uncertain, info = _read_glyphs(img, box)
    if text.isdecimal() and not uncertain:
        return _result(int(text), 1., None, 'digits')
    if not info:
        return _result(None, None, '没有找到数字字形')
    x, y, right, bottom = info['span']
    span = max(0, x - 4), max(0, y - 4), min(img.shape[1], right + 4), min(img.shape[0], bottom + 4)
    number = read_dddd(img, span)
    if not _templates():
        return _score_no_font(img, span, info['parts'], number)
    known = re.sub(r'\D', '', text)
    if number is None:
        return _result(None, None, f"字体比对不确定（认出 {known or '无'}），OCR 也读不出")
    noisy = sum(score < MIN_SCORE for _, score, _, _ in info['parts'])
    candidate = str(number)
    if candidate == known:
        return _result(number, .8 if noisy else .9, '字体比对与 OCR 一致')
    remaining = iter(candidate)
    if 0 < len(candidate) - len(known) <= noisy + info['occluded'] and all(c in remaining for c in known):
        return _result(number, .6, f"字体只认出 {known or '无'}，OCR 补出 {candidate}")
    return _result(None, None, f"字体认出 {known or '无'}、OCR 读到 {candidate}，对不上，丢弃")
