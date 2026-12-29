"""Single-frame glyph recognition for the live HUD and growth display."""

import cv2
import numpy as np

from .live_core.numbers import parse_cost, parse_percent

# White glyph masks from two archived Maa ranking strips (11-23 01:24 and
# 02:18), normalized to 16 x 20. Each hex word is one row, left bit first.
_GLYPH_ROWS = (
    '07e01ff83ffc7f7e781ff80ff00ff00ff00ff00f'
    'f00ff00ff00ff00ff80f781f7e3e3ffe1ff807e0',  # 0
    '038003f003fc03fc03fc03c403c003c003c003c0'
    '03c003c003c003c003c003c007e07fffffffffff',  # 1
    '07e03ff87ffc7c3ef81ff00ff00ff80078007c00'
    '3e001f000f8007e003e001f001fc3ffc7fff7fff',  # 2
    '7ffe3ffe1ffe0fc007c007e007e00ff03ff87ff8'
    '7c00fc00f800f800f800fc007f003ffc1fff03ff',  # 3
    '300038001c001c001e001f001f801fc01fc01fe0'
    '1ef01c783c783e7cfffeffff7fff3e003c001c00',  # 4
    '3ff03ff03ff800780038003c01fc0ffc1ffc3ffc'
    '7c007800f800f800f8007c007e003ffe1fff03ff',  # 5
    '0700078007c003e001e001f001f81ffc3ffc7ffe'
    'fc1ff00ff00ff00ff00ff81f7ffe3ffc1ff807e0',  # 6
    'ffffffff7ffe7e003e003e001e000f000f800780'
    '07c003c003e001e001f000f000f80078007c003c',  # 7
    '07e01ff83ffc7c3e781e781e781e3c3c3ffc1ff8'
    '3ffc7c3ef81ff80ff81ff81f7c3e7ffe1ff80ff0',  # 8
    '07e01ff83ffc7e7ef81ff00ff00ff00ff81ff81f'
    '7ffe3ffc3ff81fc00f800f8007c003e001f001f0',  # 9
)
_GLYPHS = np.array([
    [int(rows[offset:offset + 4], 16) for offset in range(0, len(rows), 4)]
    for rows in _GLYPH_ROWS
], dtype=np.uint16)
_GLYPHS = (_GLYPHS[:, :, None] & (1 << np.arange(16))) != 0
_OUTLINE = np.ones((9, 9), np.uint8)
_OPEN = np.ones((3, 3), np.uint8)


def _digit(mask):
    glyph = cv2.resize(mask.astype(np.float32), (16, 20), interpolation=cv2.INTER_AREA) >= .5
    overlap = np.count_nonzero(_GLYPHS & glyph, axis=(1, 2)) / np.count_nonzero(_GLYPHS | glyph, axis=(1, 2))
    other, best = np.argsort(overlap)[-2:]
    if overlap[best] < .72 or overlap[best] - overlap[other] < .10:
        return None
    return str(best)


def _components(image, roi, *, brightness=192, right_pad=0):
    x, y, width, height = roi
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or min(x, y) < 0 or min(width, height) <= 0
            or x + width > image.shape[1] or y + height > image.shape[0]):
        return None
    crop = image[y:y + height, x:x + width + right_pad]
    hsv = cv2.cvtColor(cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, brightness), (179, 65, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, _OPEN)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    return labels, stats, hsv[:, :, 2]


def read_ranking_digits(image, roi):
    """Return a score only when the outlined glyphs give a clear reading."""
    # Recover the shape of a glyph crossing the column edge, but never
    # start a new character in the next column.
    components = _components(image, roi, right_pad=14)
    if components is None:
        return None
    labels, stats, brightness = components
    dark = brightness < 170
    right_limit = roi[2] * 3
    parts = []
    for label, (left, top, w, h, area) in enumerate(stats[1:], 1):
        right, bottom = left + w, top + h
        if not (left < right_limit and 30 <= h <= 99 and 10 <= w <= h and area >= 135
                and 0 < top < bottom < labels.shape[0] and 0 < left < right < labels.shape[1]):
            continue
        neighborhood = np.s_[max(0, top - 4):bottom + 4, max(0, left - 4):right + 4]
        glyph = (labels[neighborhood] == label).astype(np.uint8)
        ring = (cv2.dilate(glyph, _OUTLINE) != 0) & (glyph == 0)
        if dark[neighborhood][ring].mean() >= .50:
            parts.append((left, bottom, h, label))
    if not parts:
        return None

    tallest = max(part[2] for part in parts)
    baseline = max(part[1] for part in parts)
    # Holes in large digits can expose small white artwork behind the score.
    line = sorted((part for part in parts if part[2] >= .78 * tallest and part[1] >= baseline - .13 * tallest),
                  key=lambda part: part[0])
    if not line or line[0][0] > .8 * tallest:
        return None
    if any(not .55 * tallest <= following[0] - current[0] <= 1.2 * tallest
           for current, following in zip(line, line[1:], strict=False)):
        return None

    # A bright border can wash out the outline of the final digit. A flash
    # can also stick to its top (10 -> 1). Check the next position on the
    # same baseline before accepting a shorter string. A partial or merged
    # glyph needs another reader, never a guessed digit.
    # A narrow rival column can have two digits over the bright color band.
    # Walk left to right so that neither component numbering nor a missing
    # outline can truncate the second of them.
    for label, (left, top, w, h, area) in sorted(enumerate(stats[1:], 1), key=lambda item: item[1][0]):
        gap = left - line[-1][0]
        if (left >= right_limit or not .55 * tallest <= gap <= 1.2 * tallest or abs(top + h - baseline) > .15 * tallest
                or not .72 * tallest <= h <= 1.6 * tallest or w > 1.2 * tallest or area < 135):
            continue
        if (top == 0 or left + w >= labels.shape[1] or top + h >= labels.shape[0]
                or not .78 * tallest <= h <= 1.2 * tallest):
            return None
        line.append((left, top + h, h, label))

    digits = []
    for left, bottom, h, label in line:
        rect = np.s_[bottom - h:bottom, left:left + stats[label, 2]]
        mask = labels[rect] == label
        digit = _digit(mask)
        if digit is None:
            # The orange stripe swells light strokes. Refit only the white
            # interior of this glyph, keeping the same count and match margins.
            inner = cv2.morphologyEx((mask & (brightness[rect] >= 200)).astype(np.uint8), cv2.MORPH_OPEN, _OPEN)
            x, y, width, height = cv2.boundingRect(inner)
            if height >= .8 * h and cv2.connectedComponents(inner)[0] == 2:
                digit = _digit(inner[y:y + height, x:x + width])
        if digit is None:
            return None
        digits.append(digit)
    return int(''.join(digits))


def _enclosed(labels, stats):
    """Exclude the bright backing touching the edge of a badge or pill."""
    height, width = labels.shape
    return sorted((x, y, w, h, i) for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
                  if area >= 20 and x > 0 and y > 0 and x + w < width and y + h < height)


def read_cost_digits(image, roi):
    """Recognize a printed hand cost. An unsigned nonzero is not a debit."""
    components = _components(image, roi, brightness=200)
    if components is None:
        return None
    labels, stats, _ = components
    height, width = labels.shape
    parts = _enclosed(labels, stats)
    numbers = [p for p in parts if .4 * height <= p[3] <= .8 * height]
    if not 1 <= len(numbers) <= 2:
        return None
    first_x, first_y, _, first_h, _ = numbers[0]
    last_x, _, last_w, _, _ = numbers[-1]
    # A cropped final zero starts after the visible digit. The white page
    # around a heart wraps underneath it and starts further left.
    if any(x >= last_x + last_w and .7 * first_h <= h <= 1.3 * first_h
           and abs(y + h - first_y - first_h) <= .2 * first_h for x, y, _, h, _ in stats[1:]):
        return None
    digits = []
    for x, y, w, h, i in numbers:
        if abs(y + h - first_y - first_h) > .2 * first_h or x - first_x > 1.2 * first_h:
            return None
        digit = _digit(labels[y:y + h, x:x + w] == i)
        if digit is None:
            return None
        digits.append(digit)
    x, y, w, h, _ = numbers[0]
    # The minus sits just below the vertical midpoint of the first digit.
    signs = [p for p in parts if 0 < x - p[0] - p[2] < .5 * h
             and .3 * h <= p[2] <= .65 * h and .08 * h <= p[3] <= .25 * h
             and .4 * h <= p[1] + p[3] / 2 - y <= .75 * h]
    if len(signs) == 1 and len(parts) == 1 + len(numbers):
        return parse_cost('-' + ''.join(digits))
    if len(parts) == 1 and digits == ['0'] and abs(x + w / 2 - width / 2) < .2 * h:
        return 0
    return None


def _percent_sign(ink, height):
    # The slash may touch either ring or neither. Check both holes together,
    # rather than treating either little circle as a zero.
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    holes = sorted(cv2.boundingRect(c) for c, link in zip(contours, hierarchy[0], strict=True) if link[3] >= 0)
    if len(holes) != 2:
        return False
    (left, top, w1, h1), (right, bottom, w2, h2) = holes
    return (all(.15 * height <= side <= .45 * height for side in (w1, h1, w2, h2))
            and right > left + w1 and bottom > top + h1
            and bool(ink[top + h1:bottom, left + w1:right].any()))


def read_growth_percent(image, roi):
    """Read one arrow pill. Require its decimal point and complete percent sign."""
    components = _components(image, roi, brightness=200)
    if components is None:
        return None
    labels, stats, _ = components
    parts = _enclosed(labels, stats)
    tall = [p for p in parts if p[3] >= labels.shape[0] * .35]
    if not 3 <= len(tall) <= 5:
        return None
    # The last tall component is either the percent sign or its slash.
    numbers = tall[:-1]
    height = float(np.median([p[3] for p in numbers]))
    if numbers[0][0] < height:
        return None  # Arrow outside the box. The leading digit may be cut.
    # Inside the colored arrow there is no white numeral. If a stroke
    # reaches in from above the pill, the first digit may have joined it.
    x, y, _, h, _ = numbers[0]
    before = labels[y:y + h, x - int(height):x]
    if (np.count_nonzero(before, axis=0) >= .5 * height).any():
        return None
    baseline = numbers[0][1] + numbers[0][3]
    digits = []
    for x, y, w, h, i in numbers:
        if not .8 * height <= h <= 1.2 * height or abs(y + h - baseline) > .2 * height:
            return None
        digit = _digit(labels[y:y + h, x:x + w] == i)
        if digit is None:
            return None
        digits.append(digit)
    last = numbers[-1]
    right = last[0] + last[2]
    dots = [x for x, y, w, h, _ in parts if x < right and max(w, h) <= .35 * height
            and abs(y + h - baseline) <= .2 * height]
    if len(dots) != 1 or not numbers[-2][0] + numbers[-2][2] < dots[0] < last[0]:
        return None
    for current, following in zip(numbers, numbers[1:], strict=False):
        if following[0] - current[0] - current[2] > height:
            return None
    tail = [i for x, _, _, _, i in parts if x >= right]
    ink = np.isin(labels[:, right:], tail).astype(np.uint8)
    if not _percent_sign(ink, height):
        return None
    return parse_percent(''.join(digits[:-1]) + '.' + digits[-1] + '%')
