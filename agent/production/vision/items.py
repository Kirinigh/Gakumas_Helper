"""Read icons and held drinks without owning captures, clicks or inventory.

The panel geometry, limits and library format follow matto49/hiro-gakumas-hero
df0d2ae9 vision/items.py with GKH's compact P-item bank. Upstream is
AGPL-3.0-or-later with kotones-auto-assistant derived parts under GPL-3.0.
"""

import json
from zipfile import ZipFile
from functools import cache
from contextlib import nullcontext
from dataclasses import dataclass

import cv2
import numpy as np

from agent.live_decision import drink_icons

from .region_cache import cached

DRINK_SIZE = drink_icons.ICON_SIZE
DRINK_ROWS_DY = drink_icons.ROW_OFFSETS
DRINK_CENTERS = drink_icons.EXAM_CENTERS
GREY_SAT_MAX = drink_icons.GREY_SAT_MAX
EMPTY_MAX = drink_icons.EMPTY_MAX
MIN_SCORE = drink_icons.MIN_SCORE
MIN_MARGIN = drink_icons.MIN_MARGIN
PITEM_SIZE = 66
PITEM_TOP_LEFT = (634, 313)
PITEM_PITCH = 70
PITEM_MAX = 4
FULL_BADGE = (240, 1105, 480, 1160)
CUP_MIN = .55


def _highpass(bgr):
    return drink_icons._detail_pixels(bgr)


def _white_bg_to_alpha(bgr, tol=12):
    """Flood from near-white corners only. Enclosed highlights remain opaque."""
    h, w = bgr.shape[:2]
    outside = np.zeros((h + 2, w + 2), np.uint8)
    flags = cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 4
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if bgr[y, x].min() >= 255 - tol and not outside[y + 1, x + 1]:
            cv2.floodFill(bgr, outside, (x, y), 0, (tol,) * 3, (tol,) * 3, flags)
    alpha = cv2.erode((outside[1:-1, 1:-1] == 0).astype(np.uint8) * 255, None)
    return np.dstack((bgr, alpha))


def _icon_images(folder, size):
    loose = {p.stem: p for p in folder.glob('*.png')}
    archive = folder / 'pitem.library'
    with ZipFile(archive) if archive.is_file() else nullcontext() as bank:
        order = json.loads(bank.read('order.json')) if bank else []
        if len(set(order)) != len(order):
            raise ValueError('Invalid item order')
        for key in sorted(loose.keys() | set(order), key=lambda k: folder / (k + '.png')):
            data = loose[key].read_bytes() if key in loose else bank.read(f'{size}/{key}')
            icon = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if key in loose:
                if icon is None or icon.ndim != 3 or icon.shape[2] not in (3, 4):
                    continue
                if icon.shape[2] == 3:
                    icon = _white_bg_to_alpha(icon)
                icon = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
            elif icon is None or icon.shape != (size, size, 4):
                raise ValueError('Invalid item template')
            yield key, icon


@dataclass
class IconLibrary:
    """Asset-keyed arrays can be supplemented by the existing tower formation reader."""

    keys: list[str]
    templates: np.ndarray
    masks: np.ndarray
    counts: np.ndarray
    size: int
    names: dict[str, str]

    @classmethod
    def empty(cls, size):
        plane = np.zeros((0, 1), np.float32)
        return cls([], plane, plane.copy(), np.zeros(0, np.float32), size, {})

    @classmethod
    def load(cls, folder, size):
        keys, templates, masks = [], [], []
        for key, icon in _icon_images(folder, size):
            mask = np.repeat(icon[..., 3] > 128, 3).astype(np.float32)
            count = mask.sum()
            if not count:
                continue
            pixels = _highpass(icon[..., :3]).ravel()
            centered = (pixels - (pixels * mask).sum() / count) * mask
            keys.append(key)
            templates.append(centered / (np.linalg.norm(centered) + 1e-6))
            masks.append(mask)
        if not keys:
            return cls.empty(size)
        index = folder / 'index.json'
        names = json.loads(index.read_bytes()) if index.is_file() else {}
        weights = np.stack(masks)
        return cls(keys, np.stack(templates), weights, weights.sum(axis=1), size, names)

    def match(self, patch):
        return self.match_many([patch])[0]

    def match_many(self, patches):
        if not patches or not self.keys:
            return [[(0., ''), (0., '')] for _ in patches]
        # Each template has a different foreground. Compute both image moments
        # inside its mask over all proposed offsets together.
        pixels = np.stack([_highpass(patch).ravel() for patch in patches], axis=1)
        total = self.masks @ pixels
        power = self.masks @ np.square(pixels) - np.square(total) / self.counts[:, None]
        scores = (self.templates @ pixels) / np.sqrt(np.maximum(power, 1e-6))
        ranked = []
        for row in scores.T:
            pair = [(float(row[i]), self.keys[i]) for i in np.argsort(-row)[:2]]
            if len(pair) == 1:
                pair.append((0., ''))
            ranked.append(pair)
        return ranked


@cache
def _library(kind, size):
    from .assets import icon_dir

    path = icon_dir('drink' if kind == 'pdrink' else kind)
    return IconLibrary.load(path, size) if path is not None else IconLibrary.empty(size)


def _crop(img, x, y, size):
    if x >= 0 and y >= 0 and x + size <= img.shape[1] and y + size <= img.shape[0]:
        return img[y:y + size, x:x + size]
    return None


def _best(lib, crops):
    return max(lib.match_many(crops), key=lambda pair: pair[0][0], default=None)


def _read_pitems(img):
    x, y = PITEM_TOP_LEFT
    lib = _library('pitem', PITEM_SIZE)
    output = []
    for slot in range(PITEM_MAX):
        offsets = range(-12, 13, 4) if slot else (0,)
        crops = [_crop(img, x, y + slot * PITEM_PITCH + offset, PITEM_SIZE) for offset in offsets]
        pair = _best(lib, [crop for crop in crops if crop is not None])
        if pair is None:
            break
        (score, key), (other, _) = pair
        if score < MIN_SCORE or score - other < MIN_MARGIN:
            break
        output.append(dict(slot=slot, asset=key, name=lib.names.get(key), score=round(score, 3), margin=round(score - other, 3)))
    return output


def read_pitems(img, *, cache=None):
    x, y = PITEM_TOP_LEFT
    region = img[y:y + (PITEM_MAX - 1) * PITEM_PITCH + PITEM_SIZE + 12, x:x + PITEM_SIZE]
    return cached(cache, 'pitems', region, lambda: _read_pitems(img))


def _drink_row(img, lib, offset):
    half = DRINK_SIZE // 2
    centers = [(x, y + offset) for x, y in DRINK_CENTERS]
    crops = [_crop(img, x - half, y - half, DRINK_SIZE) for x, y in centers]
    pairs = lib.match_many(crops)
    return sum(pair[0][0] for pair in pairs), zip(centers, crops, pairs, strict=True)


def _slot_entry(lib, index, center, crop, pair):
    (score, key), (other, _) = pair
    margin, half = score - other, DRINK_SIZE // 2
    rect = [center[0] - half, center[1] - half, DRINK_SIZE, DRINK_SIZE]
    row = dict(slot=index, center=list(center), rect=rect, score=round(score, 3), margin=round(margin, 3),
               state='unknown', asset=None, drink_id=None, name=None, available=None, confidence=None)
    # Missing reference art produces a zero placeholder, not an observed
    # empty slot. Keep that distinction for pending drink acknowledgments.
    if not lib.keys:
        return row
    if drink_icons._accepted_icon(score, margin) or (score >= .63 and margin >= .08):
        from agent.production.master import drink_by_asset

        drink = drink_by_asset(key)
        saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1].mean()
        row.update(state='drink', asset=key, name=lib.names.get(key) or (drink.name if drink else None),
                   drink_id=drink.id if drink else None, available=bool(saturation >= GREY_SAT_MAX), confidence=row['score'])
    elif score < EMPTY_MAX:
        row.update(state='empty', confidence=round(1 - score, 3))
    return row


def _read_drink_slots(img):
    # Select a shared physical row first, keeping both the observed identity
    # and the separate dimmed flag for the upstream use/acknowledgment checks.
    lib = _library('pdrink', DRINK_SIZE)
    rows = (_drink_row(img, lib, offset) for offset in DRINK_ROWS_DY)
    _, slots = max(rows, key=lambda row: row[0])
    return [_slot_entry(lib, i, *slot) for i, slot in enumerate(slots)]


def read_drink_slots(img, *, cache=None):
    half = DRINK_SIZE // 2
    x, y = DRINK_CENTERS[0]
    right = DRINK_CENTERS[-1][0] + half
    region = img[y - half:y + half + max(DRINK_ROWS_DY), x - half:right]
    return cached(cache, 'drinks', region, lambda: _read_drink_slots(img))


def read_drinks(img, *, cache=None):
    keys = ('slot', 'asset', 'name', 'center', 'score', 'margin')
    return [{k: row[k] for k in keys} if row['state'] == 'drink' else None for row in read_drink_slots(img, cache=cache)]


def drink_full_badge(img):
    from .ocr import ocr_boxes

    x, y, right, bottom = FULL_BADGE
    badge = img[y:bottom, x:right]
    h, s, v = cv2.split(cv2.cvtColor(badge, cv2.COLOR_BGR2HSV))
    # 未达阈值时短路返回的 full 也要能写入 SELECT_DRINK 的 JSON 回执。
    pixels = int(np.count_nonzero(((h < 5) | (h >= 170)) & (s >= 120) & (v >= 170)))
    return pixels >= 1500 and any('上限' in text for text, _, _ in ocr_boxes(badge))


def read_held_drinks(img):
    visible = [dict(index=row['slot'], drink_id=row['drink_id'], name=row['name'], center=row['center'],
                    method='icon', confidence=row['confidence']) for row in read_drink_slots(img) if row['state'] != 'empty']
    return dict(held=visible, full=drink_full_badge(img))


def _grad(gray):
    image = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1))


@cache
def _cup_template():
    from .ui_templates import PACK

    path = PACK / 'InProduce.DrinkSlotEmptyCup.png'
    if path.is_file():
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            return _grad(gray)[4:-4, 4:-4]
    return None


def _empty_cup(img, center):
    template = _cup_template()
    x, y = center
    crop = img[max(0, y - 34):y + 34, max(0, x - 34):x + 34]
    if template is None or any(a < b for a, b in zip(crop.shape[:2], template.shape, strict=True)):
        return 0.
    edges = _grad(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    return float(cv2.matchTemplate(edges, template, cv2.TM_CCOEFF_NORMED).max())


def read_bar_drinks(img):
    slots = read_drink_slots(img)
    drinks = []
    for slot in slots:
        if slot['state'] == 'empty':
            continue
        if slot['state'] != 'drink' or not slot['drink_id']:
            return dict(drinks=None, drink_capacity=None)
        drinks.append(slot['drink_id'])
    # The missing fourth cup might be under an overlay. Never infer three.
    fourth = slots and (slots[-1]['state'] == 'drink' or _empty_cup(img, slots[-1]['center']) >= CUP_MIN)
    return dict(drinks=drinks, drink_capacity=len(slots) if fourth else None)


def read_pdrink_max(img):
    from .drinks import read_overflow

    return read_overflow(img)
