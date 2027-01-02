"""Read only the currently visible Switch controls, in the native 720x1280 viewport."""

from dataclasses import dataclass

import cv2
import numpy as np

from . import ocr
from ..brain.arena_switch import BY_CARD, Pair
from ..brain.memory_targets import compact

_TITLE = 'スキルカードスイッチ'


def _hits(frame, predicate, area, confidence=.8):
    x1, y1, x2, y2 = area
    return [tuple(t.rect.center) for t in frame.texts if t.conf >= confidence
            and x1 <= t.rect.center.x < x2 and y1 <= t.rect.center.y < y2 and predicate(compact(t.text))]


def _one(matches):
    return matches[0] if len(matches) == 1 else None


def _page(frame):
    return frame.img.shape == (1280, 720, 3) and not frame.has_dialog


def scenario_button(frame):
    """Two-line label beside 編成. Whole-screen OCR may join the first line with P評価."""
    if not _page(frame):
        return None
    labels = _hits(frame, lambda t: t.startswith('スキルカード'), (89, 1092, 196, 1131))
    lower = _one(_hits(frame, lambda t: t == 'スイッチ', (110, 1124, 192, 1158)))
    if (lower and len(labels) == 1 and _one(_hits(frame, lambda t: t == '選抜試験', (90, 837, 297, 936)))
            and _one(_hits(frame, lambda t: t == '本戦', (445, 837, 667, 936)))
            and _one(_hits(frame, lambda t: t == 'プロデュース', (35, 10, 290, 92)))):
        # Aim at the centre of the round control, not a neighbouring text box.
        return lower[0], lower[1] - 66
    return None


def idol_button(frame):
    if not _page(frame):
        return None
    if (_one(_hits(frame, lambda t: 'プロデュース編成' in t and 'スキルカード' in t, (65, 760, 439, 890)))
            and _one(_hits(frame, lambda t: t.endswith('スキルカードスキン'), (83, 709, 365, 795)))):
        return _one(_hits(frame, lambda t: t.endswith(_TITLE), (93, 645, 370, 720)))
    return None


def save_button(frame):
    if not _page(frame) or not _one(_hits(frame, lambda s: s == _TITLE, (36, 25, 287, 87))):
        return None
    point = _one(_hits(frame, lambda s: s == '保存する', (280, 1040, 459, 1129)))
    if point and _one(_hits(frame, lambda s: s == '使い方', (20, 192, 150, 263))):
        # Do not mistake the batch switch immediately above for Save.
        band = frame.img[1068:1103, 294:313]
        if np.mean((band[:, :, 2] > 218) & (band[:, :, 0] < 111)) > .65:
            return point
    return None


@dataclass(frozen=True)
class Tile:
    pair: Pair
    current: str
    locked: bool
    x: int
    y: int

    def point(self, desired):
        if self.locked or self.pair.other(self.current) != desired:
            raise ValueError('Switch 目标锁定或已选择。')
        return self.x + (149 if desired == self.pair.right else 0), self.y


@dataclass(frozen=True)
class Panel:
    tiles: tuple[Tile, ...]
    thumb: int | None
    save: tuple[int, int]


def _rectangles(image):
    # Ignore partial tiles, including the blurred third row under the sticky footer.
    grey = cv2.inRange(image, (159, 159, 159), (191, 191, 191))
    contours = cv2.findContours(grey, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    seen = []
    for x, y, w, h in sorted((cv2.boundingRect(c) for c in contours), key=lambda r: (r[1], r[0])):
        if (min(abs(x-43), abs(x-369)) > 4 or y < 280 or y+h > 967
                or abs(w-308) > 5 or abs(h-236) > 5):
            continue
        if any(abs(x-a) < 5 and abs(y-b) < 5 for a, b in seen):
            continue
        seen.append((x, y))
        yield x, y


def _radio(img, x, y):
    center = np.median(img[y-4:y+5, x-4:x+5], axis=(0, 1))
    b, g, r = center
    field = np.median(img[y-6:y+6, x+27:x+40], axis=(0, 1))
    if r > 220 and b < 75 and 74 < g < 178 and field[2] - field[0] > 28:
        return 'on'
    if min(center) > 223 and min(field) > 215 and np.ptp(field) < 20:
        return 'off'
    if 120 < min(center) and max(center) < 199 and max(field) < 202 and np.ptp(field) < 20:
        return 'lock'
    return None


def _tile(frame, x, top, indexed):
    img = frame.img
    # The icon touching the name causes e.g. 器パンプアップ in the full-frame OCR.
    name = compact(ocr.ocr_line(img[top+6:top+38, x+43:x+261]))
    cid = indexed.get(name)
    if cid is None:
        return None
    pair = BY_CARD[cid]
    y, left = top+204, x+79
    selected = _radio(img, left, y), _radio(img, left+149, y)
    if selected not in (('on', 'off'), ('off', 'on'), ('on', 'lock')):
        return None
    if (cid == pair.right) != (selected[1] == 'on'):
        return None
    marks = [compact(t.text) for t in frame.texts if x+149 < t.rect.center.x < x+304
             and y-70 <= t.rect.center.y < y-18 and ('解放' in t.text or 'PLv' in t.text)]
    locked = selected[1] == 'lock'
    if marks and (not locked or marks != [f'PLv{pair.level}で解放']):
        return None
    return Tile(pair, cid, locked, left, y)


def read_panel(frame, indexed):
    save = save_button(frame)
    if not save:
        return None
    tiles = tuple(tile for x, top in _rectangles(frame.img) if (tile := _tile(frame, x, top, indexed)))
    if len({t.pair for t in tiles}) != len(tiles):
        return None
    # Scroll bar does not depend on the plan or on sorting.
    ys = np.where(frame.img[288:965, 712].max(axis=1) < 177)[0]
    thumb = int(ys[0])+288 if len(ys) > 12 else None
    return Panel(tiles, thumb, save)
