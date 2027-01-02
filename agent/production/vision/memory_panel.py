"""Read only the scrolling portion of a generated memory, excluding floating controls."""

import re
from dataclasses import dataclass

import cv2
import numpy as np

from . import deck
from .ocr import Box, Text
from .memory_result import label, lines
from ..brain.memory_targets import compact, effect_key, permanent_grade


def active_tab(frame, page):
    def orange(point):
        x, y = point
        area = frame.img[y-18:y+18, x-85:x+85]
        return cv2.countNonZero(cv2.inRange(cv2.cvtColor(area, cv2.COLOR_BGR2HSV), (0, 115, 175), (26, 255, 255)))

    left, right = orange(page.produce), orange(page.stage)
    if left >= 40 and right < 20:
        return 'produce'
    if right >= 40 and left < 20:
        return 'stage'
    return None


def scroll_edges(frame, page):
    """The dark thumb and its light track end above the floating buttons."""
    strip = frame.img[page.top:page.bottom + 8, 708:716]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    thumb = np.where((gray < 185).sum(axis=1) >= 3)[0]
    if len(thumb) < 25 or np.diff(thumb).max() > 4:
        return None
    return bool(thumb[0] <= 18), bool(thumb[-1] >= page.bottom - page.top - 14)


def _overlap(previous, current):
    """Measure the actual scroll. Repeated printed names are not row identities."""
    if previous.shape != current.shape:
        return None
    size = max(84, previous.shape[0] // 4)
    before = cv2.cvtColor(previous[:, 32:684], cv2.COLOR_BGR2GRAY)
    start = cv2.cvtColor(current[:size, 32:684], cv2.COLOR_BGR2GRAY)
    if start.std() < 5:
        return None
    scores = cv2.matchTemplate(before, start, cv2.TM_CCOEFF_NORMED)[:, 0]
    shift = int(scores.argmax())
    if scores[shift] < .90 or (scores[np.abs(np.arange(len(scores)) - shift) > 5] >= scores[shift] - .035).any():
        return None
    return previous.shape[0] - shift


def _view(frame, page, offset):
    rows = []
    for row in frame.texts:
        box = row.rect
        if (page.top <= box.center.y < page.bottom and box.x2 < 708
                and not label(row).startswith('あと') and label(row) not in ('再生成', '次へ', 'メモリー一覧')):
            rows.append(Text(row.text, Box(box.x1, box.y1 - page.top + offset, box.x2, box.y2 - page.top + offset), row.conf))
    return rows


@dataclass
class Panel:
    image: np.ndarray
    rows: list[Text]
    complete: bool = False

    @classmethod
    def first(cls, frame, page):
        return cls(frame.img[page.top:page.bottom], _view(frame, page, 0))

    def append(self, frame, page):
        """Splice at one measured seam. Two identical cards on one side both survive."""
        view = frame.img[page.top:page.bottom]
        # OCR centres of the fixed tabs and footer can jitter a few pixels.
        # Align a common-height slice, never scale or pad the card graphics.
        height = min(len(self.image), len(view))
        overlap = _overlap(self.image[-height:], view[:height])
        if overlap is None:
            return None
        if height - overlap < 5:
            return False
        offset = len(self.image) - overlap
        incoming = _view(frame, page, offset)
        # Avoid splitting two OCR fragments of the same printed line between views.
        center = offset + overlap // 2
        candidates = range(offset + 18, len(self.image) - 17)
        seam = min(candidates, key=lambda y: (sum(r.rect.y1 - 2 <= y <= r.rect.y2 + 2 for r in self.rows + incoming), abs(y - center)))
        self.rows = ([r for r in self.rows if r.rect.center.y < seam]
                     + [r for r in incoming if r.rect.center.y >= seam])
        self.image = np.concatenate([self.image[:seam], view[seam - offset:]])
        return True

    def heading(self, text):
        rows = [r for r in self.rows if label(r) == text and r.rect.x1 < 255]
        return rows[0] if len(rows) == 1 and rows[0].conf >= .85 else None

    def inherited(self, book):
        header = self.heading('獲得可能スキルカード')
        if not header:
            return None, None
        y = header.rect.center.y
        title = [r for r in self.rows if r.rect.x1 >= 178 and 23 <= r.rect.center.y - y <= 75]
        timing = [label(r) for r in self.rows if r.conf >= .85 and abs(r.rect.center.y - y) <= 18 and '獲得' in label(r)
                  and r.rect.x1 >= header.rect.x2 - 10]
        # The icon and the printed name start on the same line. Its side is
        # the gap from the section's left edge to the text minus the gutter.
        left, top = header.rect.x1 + 3, y + 31
        side = min((r.rect.x1 for r in title), default=0) - left - 8
        if not 96 <= side <= 164:
            return None, None
        return _card(self.image[top:top+side, left:left+side], title, book), timing[0] if len(timing) == 1 else None

    def special(self, book):
        header = self.heading('H.I.F専用アビリティ')
        if not header:
            return None
        end = self.heading('アビリティ')
        y1 = header.rect.y2
        y2 = end.rect.y1 if end else min(len(self.image), y1 + 180)
        body = [r for r in self.rows if r.rect.x1 >= 176 and y1 < r.rect.center.y < y2]
        if any(r.conf < .85 for r in body):
            return None
        text = effect_key(''.join(lines(body)))
        return text if text in book.hif else None

    def abilities(self, book):
        heading = self.heading('アビリティ')
        if not self.complete or not heading:
            return None
        top = heading.rect.y2
        # The settlement is a single column with an icon for every passive.
        # The two-column formation reader would combine unrelated effects.
        icons = _squares(self.image, top, 39, 90, icons=True)
        icons = [r for r in icons if 35 <= r[0] <= 180]
        if not icons or icons[0][1] - top > 62:
            return None
        centers = [y + h // 2 for _, y, _, h in icons]
        if any(not 48 <= b - a <= 115 for a, b in zip(centers, centers[1:])):
            return None
        if _unread_art(self.image, top, icons, right=icons[0][0] + icons[0][2], color=True):
            return None
        values = []
        unread = [r for r in self.rows if r.rect.center.y > top and r.rect.x1 >= icons[0][0] + icons[0][2] - 3]
        for i, cy in enumerate(centers):
            rows = [r for r in unread if abs(r.rect.center.y - cy) <= 37]
            if not rows or cy + icons[i][3] // 2 >= len(self.image) - 3 or any(r.conf < .85 for r in rows):
                return None
            text = effect_key(''.join(lines(rows)))
            if text not in book.ordinary:
                return None
            values.append(text)
            unread = [r for r in unread if r not in rows]
        return None if unread else tuple(values)

    def stats(self):
        """The Stage row immediately above P items, left to right Vo/Da/Vi/max HP."""
        heading = self.heading('Pアイテム')
        if not self.complete or not heading:
            return None
        values = []
        for row in self.rows:
            x, y = row.rect.center
            if not 8 < heading.rect.y1 - y <= 118:
                continue
            text = label(row)
            if not any(c.isdecimal() for c in text):
                continue
            number = re.fullmatch(r'(?:[A-FS]{1,3}[+]?)?([1-9][0-9]{0,3})', text)
            if not number or row.conf < .92:
                return None
            values.append((x, y, int(number[1])))
        values.sort()
        if (len(values) != 4 or max(v[1] for v in values) - min(v[1] for v in values) > 19
                or not all(start <= v[0] <= stop for v, (start, stop) in zip(
                    values, ((55, 210), (221, 366), (378, 521), (538, 688)), strict=True))
                or values[-1][2] > 999):
            return None
        return tuple(v[2] for v in values)

    def cards(self, book, *, locations=None):
        header = self.heading('スキルカード')
        if not self.complete or not header:
            return None
        end = self.heading('Pアイテム')
        if end and end.rect.y1 > header.rect.y2:
            y = end.rect.y1
            return Panel(self.image[:y], [r for r in self.rows if r.rect.center.y < y], True).cards(book, locations=locations)
        top = header.rect.y2
        cells = _squares(self.image, top, 90, 158)
        if not cells or cells[0][1] > top + 50:
            return None
        # Cell positions, including repetitions, must form left-filled rows.
        rows = []
        for cell in cells:
            if not rows or cell[1] > rows[-1][0][1] + 10:
                rows.append([])
            rows[-1].append(cell)
        result = []
        previous = None
        for i, row in enumerate(rows):
            row.sort()
            if (len(row) > 4 or i < len(rows) - 1 and len(row) != 4 or row[0][0] > 145
                    or previous and not previous[3] + 12 <= row[0][1] - previous[1] <= previous[3] + 64):
                return None
            previous = row[0]
            for j, (x, y, w, h) in enumerate(row):
                if (i and abs(x - rows[0][j][0]) > 10 or j and not w <= x - row[j-1][0] <= w + 40
                        or y + h + 18 >= len(self.image)):
                    return None
                names = [r for r in self.rows if x-4 <= r.rect.center.x <= x+w+4 and y+h-1 <= r.rect.center.y <= y+h+28]
                card = _card(self.image[y:y+h, x:x+w], names, book)
                if card is None:
                    return None
                result.append(card)
                if locations is not None:
                    locations.append((x, y, w, h))
        # A lost last cell or missing row must not be counted as a smaller deck.
        if _unread_art(self.image, top, cells) or any(r.rect.center.y > top and not any(
                x-7 <= r.rect.center.x <= x+w+7 and y-4 <= r.rect.center.y <= y+h+30 for x, y, w, h in cells)
                for r in self.rows):
            return None
        return tuple(result)

    def pitems(self, book, *, unresolved=None):
        """Require one bounded row on this candidate's Stage page, independent of qualifier receipts."""
        header = self.heading('Pアイテム')
        cards = self.heading('スキルカード')
        if not self.complete or not header or not cards:
            return None
        top = header.rect.y2
        bottom = cards.rect.y1 if cards.rect.y1 > top else len(self.image)
        area = self.image[:bottom]
        cells = sorted(_squares(area, top, 54, 160))
        if (not cells or len(cells) > 4 or cells[0][0] > 178 or cells[0][1] - top > 55
                or _unread_art(area, top, cells, color=True)):
            return None
        captions = [r for r in self.rows if top < r.rect.center.y < bottom]
        result, variants, seen = [], [], set()
        for i, (x, y, w, h) in enumerate(cells):
            if (abs(y - cells[0][1]) > 9 or abs(w - cells[0][2]) > 10 or y + h + 4 >= bottom
                    or i and not w - 3 <= x - cells[i-1][0] <= w + 88):
                return None
            rows = [r for r in captions if x - 9 <= r.rect.center.x <= x+w+9 and y+h-3 <= r.rect.center.y <= y+h+51]
            if any(r.conf < .90 for r in rows):
                return None
            captions = [r for r in captions if r not in rows]
            names = _item_names(self.image[y:y+h, x:x+w], compact(''.join(lines(rows))), book)
            if not names or names & seen:
                return None
            seen.update(names)
            if len(names) == 1:
                result.append(next(iter(names)))
            elif (unresolved is not None and len({n.rstrip('+') for n in names}) == 1
                  and all(n in book.items and book.items[n].idol for n in names)
                  and len({book.items[n].idol for n in names}) == 1):
                # A confirmed personal icon need not identify its grade to
                # tell us whether a distinct support reward was present.
                variants.append(tuple(sorted(names)))
            else:
                return None
        if captions:
            return None
        if unresolved is not None:
            unresolved.extend(variants)
        return tuple(result)


def _item(crop, caption, book):
    names = _item_names(crop, caption, book)
    return next(iter(names)) if names and len(names) == 1 else None


def _item_names(crop, caption, book):
    from . import items

    # An item can share its image with a different grade. A matching caption must
    # disambiguate that case. A weak/conflicting picture never supplies negative evidence.
    size = items.PITEM_SIZE
    patch = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    (score, asset), (second, _) = items._library('pitem', size).match(patch)
    if not (score >= max(.86, items.MIN_SCORE) and score - second >= max(.08, items.MIN_MARGIN)):
        return None
    names = book.item_icons.get(asset, set())
    if caption:
        return {caption} if caption in names else None
    return names or None


def _unread_art(image, top, boxes, *, right=684, color=False):
    """Reject partial or missed icons even if their captions were also lost."""
    region = image[top:, :right]
    if color:
        mask = cv2.inRange(cv2.cvtColor(region, cv2.COLOR_BGR2HSV), (0, 75, 100), (180, 255, 255))
    else:
        mask = cv2.inRange(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), 0, 205)
    for x, y, w, h in boxes:
        mask[max(0, y-top-3):y-top+h+3, max(0, x-3):x+w+3] = 0
    # Erode small text strokes. A remaining patch of artwork, even without
    # a complete outline or a title, prevents an exact count.
    patches = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
    return cv2.countNonZero(patches) > (100 if color else 350)


def _squares(image, top, minimum, maximum, *, icons=False):
    crop = image[top:, :285 if icons else 700]
    if not crop.size:
        return []
    if icons:
        mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 75, 100), (180, 255, 255))
    else:
        mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 0, 205)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    found = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if (minimum <= w <= maximum and abs(h - w) <= .13 * w and cv2.contourArea(contour) > .68 * w * h):
            found.append((x, y + top, w, h))
    return sorted(found, key=lambda row: (row[1], row[0]))


def _card(crop, rows, book):
    if (not crop.size or min(crop.shape[:2]) < 85 or abs(crop.shape[0] - crop.shape[1]) > .14 * crop.shape[0]
            or crop.std() < 12):
        return None
    text = compact(''.join(lines(rows)))
    badge = deck.read_upgrade(crop)
    if not rows or not permanent_grade(badge) or text.count('+') > 1:
        return None  # Never trim a temporary upgrade into an apparent permanent one.
    if text in book.cards.values() and all(r.conf >= .90 for r in rows):
        return text if bool(badge) == text.endswith('+') else None
    # Weak text can corroborate the local artwork only when it leaves a
    # single possible grade. Never treat a missing plus as a plain card.
    art = deck.match_grid_card(crop)
    if art is None:
        return None
    if '+' in text and not badge:
        return None
    name = book.cards.get((art._id, badge))
    prefix = re.sub(r'[+…\.]+$', '', text)
    if name and len(prefix) >= 2 and name.startswith(prefix):
        return name
    return None
