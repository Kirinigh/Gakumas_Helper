"""编成、租借、开始确认及本战编成详情共用的支援卡匹配。

参考 matto49/hiro-gakumas-hero df0d2ae9 vision/{support,support_screens,hif}.py
的区域与判据 (AGPL-3.0-or-later)。索引由 GKH compact_runtime.py 生成。
"""

import json
from pathlib import Path
from functools import cache
from itertools import product
from contextlib import contextmanager
from collections import Counter
from contextvars import ContextVar

import cv2
import numpy as np

from . import ocr, assets

STEP_BOX = (120, 25, 280, 75)
SUPPORT_LABEL_BOX = (40, 535, 170, 590)
PAGE_MIN = .6
CELLS = tuple((x, y) for y in (579, 677, 776) for x in (64, 235))
CARD_W = 163
ART_TOP = .55
VEC = (64, 20)
MIN_SCORE = .7
LEVEL_BOX = (1, 60, 40, 84)
LEVEL_WHITE = 235
ATTR = {'SupportCardType_Vocal': 'Vo', 'SupportCardType_Dance': 'Da', 'SupportCardType_Visual': 'Vi'}
_gallery = ContextVar('support_gallery', default=None)


@contextmanager
def inventory_gallery(folder):
    """扫描与自动编成固定到同一份包内图库，作用域外继续使用常规图库。"""
    token = _gallery.set(Path(folder))
    try:
        yield
    finally:
        _gallery.reset(token)


def is_start_confirm(img):
    from .hif import _match_white

    labels = (('start_confirm_step', STEP_BOX), ('start_confirm_support', SUPPORT_LABEL_BOX))
    return all(_match_white(img, name, area)[0] >= PAGE_MIN for name, area in labels)


def blank_corner(art, frac):
    if frac is None:
        return art
    masked = art.copy()
    h, w = art.shape[:2]
    masked[:int(h * frac[1]), int(w * frac[0]):] = 128
    return masked


def _normalize(gray):
    data = gray.astype(np.float32).ravel()
    data -= data.mean()
    data /= np.linalg.norm(data) + 1e-6
    return data


def _vec(bgr):
    # 紧凑包的普通和遮角两份特征都先缩放再转灰；选拔独立的 qualifier 列顺序相反。
    preview = cv2.resize(bgr, VEC, interpolation=cv2.INTER_AREA)
    return _normalize(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))


def _prepared(path, blank):
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as bank:
        if blank is not None and tuple(bank['badge_blank']) != blank:
            raise ValueError('Unexpected support badge area')
        names = bank['keys'].tolist()
        tiles = bank['hiro' if blank is None else 'masked']
        if (str(bank['opencv']) != cv2.__version__ or tiles.dtype != np.uint8
                or tiles.shape != (len(names), *VEC[::-1]) or len(set(names)) != len(names)):
            raise ValueError('Invalid support feature bank')
        return {key: _normalize(tile) for key, tile in zip(names, tiles, strict=True)}


@cache
def _read_library(folder, blank):
    if folder is None:
        folder = assets.support_dir()
    index, rows = {}, {}
    if folder:
        metadata = folder / 'index.json'
        if metadata.is_file():
            index = json.loads(metadata.read_bytes())
        rows = _prepared(folder / 'support_features.npz', blank)
        for path in folder.glob('*.png'):
            pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if pixels is not None:
                top = pixels[:int(ART_TOP * len(pixels)), :, :3]
                rows[path.stem] = _vec(blank_corner(top, blank))
    keys = sorted(rows, key=lambda key: folder / (key + '.png'))
    matrix = np.stack([rows[k] for k in keys]) if keys else np.empty((0, VEC[0] * VEC[1]), np.float32)
    return keys, matrix, index


def _library(blank=None):
    return _read_library(_gallery.get(), blank)


_library.cache_clear = _read_library.cache_clear


def _search(img, x, y, width, *, blank=None, spread=8, delta=6):
    """三种视图共用相同的画面投影；分差以命中位置的第二名计算。"""
    names, reference, _ = _library(blank)
    miss = (0., 0., '', (x, y))
    if not names:
        return miss
    offsets = range(-spread, spread + 1, 2)
    widths = range(width - delta, width + delta + 1, 3)
    origins, probes = [], []
    for w, dy, dx in product(widths, offsets, offsets):
        left, top = x + dx, y + dy
        crop = img[max(top, 0):top + int(w * ART_TOP / 2), max(left, 0):left + w]
        if crop.size and crop.shape[1] >= w - 1:
            origins.append((left, top))
            probes.append(_vec(blank_corner(crop, blank)))
    if not probes:
        return miss
    scores = reference @ np.stack(probes, axis=1)
    row, column = divmod(int(scores.argmax()), len(origins))
    peak = scores[row, column]
    second = np.partition(scores[:, column], -2)[-2] if len(names) > 1 else peak
    return float(peak), float(peak - second), names[row], origins[column]


def _match_cell(img, x, y):
    return _search(img, x, y, CARD_W, spread=6, delta=3)


def _identity(key, score, margin):
    card = _library()[2].get(key) if score is not None and score >= MIN_SCORE else None
    data = card or {}
    return dict(support_card_id=data.get('id'), name=data.get('name'), type=data.get('type'), rarity=data.get('rarity'),
                score=round(score, 3) if score is not None else None, margin=round(margin, 3) if margin is not None else None)


def _confirm_level(img, x, y):
    from .digits import read_dddd

    a, b, c, d = LEVEL_BOX
    rect = (x + a, y + b, x + c, y + d)
    value = ocr.ocr_digits(img[y+b:y+d, x+a:x+c], white_min=LEVEL_WHITE)
    if ocr.engine() != 'vision':
        digit = read_dddd(img, rect)
        if digit is not None and 1 <= digit <= 70:
            return digit
    return value if value is not None and 1 <= value <= 70 else None


def read_supports(img):
    slots = []
    for slot, origin in enumerate(CELLS):
        score, gap, key, located = _match_cell(img, *origin)
        slots.append(dict(slot=slot, level=_confirm_level(img, *located), **_identity(key, score, gap)))
    leaders = Counter(ATTR[s['type']] for s in slots if s['type'] in ATTR).most_common(2)
    main = leaders[0][0] if leaders and (len(leaders) == 1 or leaders[0][1] > leaders[1][1]) else None
    return {'supports': slots, 'main_attr': main}
