# 图标坐标、Lab 距离与阈值标定参考 matto49/hiro-gakumas-hero
# df0d2ae9 vision/memory_icons.py (AGPL-3.0-or-later)。
"""编成菜单与开局第三步共用的图标识别。按卡键合并多份角色插画后再计算分差。"""

import re
from functools import cache
from contextlib import contextmanager
from contextvars import ContextVar

import cv2
import numpy as np

STEP3_ICONS = tuple((x, y, x + 87, y + 87) for y in (744, 875) for x in (261, 587))
DETAIL_ICON = (44, 222, 192, 370)
ICON, SIZE_ART = 48, 24
KEEP_ART, INSET_ART = .60, .07
THRESHOLDS = {'render': (20., 10.), 'art': (22., 3.)}
MIN_STD, EMPTY_STD = 15., 20.
PLAN_RED_MIN, PLAN_BOOST = .30, 1.30
_KEY = re.compile(r'(?:acc|act|men|sup|ido)-\d+_\d+')
_observer = ContextVar('formation_memory_observer', default=None)


@contextmanager
def observe_step3(callback):
    """本局编成复用第三步核对结果，不额外抓帧或重复识别。"""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def card_key(name):
    match = _KEY.search(name)
    return match[0] if match else None


def _lab(image, side):
    square = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(square, cv2.COLOR_BGR2LAB).astype(np.float32)


def _art_feat(img, inset):
    h, w = img.shape[:2]
    x, y = int(w * inset), int(h * inset)
    return _lab(img[y:h - y, x:w - x], SIZE_ART).reshape(-1, 3)


def _index(names, pixels):
    return names, [card_key(name) or name for name in names], pixels


@cache
def _render_index():
    from . import card_icon_render

    pack = card_icon_render.templates()
    if pack is None:
        return None
    names, images = pack
    mask = card_icon_render.overlay_mask(ICON)
    # 只保留不会被费用、强化和定制章覆盖的像素。模板已是 48×48。
    visible = images[:, mask]
    lab = cv2.cvtColor(visible, cv2.COLOR_BGR2LAB).astype(np.float32)
    return (*_index(names, lab), mask)


@cache
def _art_index():
    """完整图库与只读的精简图库保持相同顺序，不把旧工作目录缓存混入当前任务。"""
    from . import assets, prebuilt_card_art

    folder = assets.card_art_dir()
    if folder is None:
        packed = prebuilt_card_art.art()
        if packed is not None:
            return _index(*packed)
    else:
        names, rows = [], []
        paths = (p for p in folder.iterdir() if p.name.endswith('.png') and '_mid-' not in p.name)
        for name, image in prebuilt_card_art.images(sorted(paths, key=lambda p: p.name)):
            names.append(name)
            rows.append(_art_feat(image, 0))
        if rows:
            return _index(names, np.stack(rows))
    return _index([], np.empty((0, SIZE_ART ** 2, 3), np.float32))


def method():
    return 'art' if _render_index() is None else 'render'


def rank_cards(icon):
    templates = _render_index()
    if templates is None:
        names, keys, pixels = _art_index()
        sample = _art_feat(icon, INSET_ART)
        keep = int(len(sample) * KEEP_ART)
    else:
        names, keys, pixels, mask = templates
        sample = _lab(icon, ICON)[mask]
        keep = len(sample)
    # 在同一浮点精度、同一求和顺序上与现有分差阈值比较。
    distances = np.linalg.norm(pixels - sample, axis=-1)
    distances.sort(axis=1)
    scores = distances[:, :keep].mean(axis=1)
    winners = {}
    for key, name, distance in zip(keys, names, scores, strict=True):
        if key not in winners or distance < winners[key][1]:
            winners[key] = key, float(distance), name
    return sorted(winners.values(), key=lambda row: row[1])


def _contrast(icon):
    gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY) if icon.ndim == 3 else icon
    return float(gray.std())


def _unknown():
    return dict(card=None, asset=None, score=None, second=None, margin=None, known=False, method=method())


def read_icon(icon, expect=None):
    ranked = rank_cards(icon)
    if not ranked:
        return dict(_unknown(), expect_scores={})
    key, score, name = ranked[0]
    second, runner = ranked[1][:2] if len(ranked) > 1 else (None, score)
    gap = runner - score
    mode = method()
    limit, separation = THRESHOLDS[mode]
    result = dict(card=key, asset=name, score=round(score, 2), second=second, margin=round(gap, 2), method=mode,
                  known=score <= limit and gap >= separation and _contrast(icon) >= MIN_STD)
    if expect:
        by_card = {card: round(distance, 2) for card, distance, _ in ranked}
        result['expect_scores'] = {ref: by_card[k] for ref in expect if (k := card_key(ref)) in by_card}
    return result


def _plan_mismatch(img, box):
    x, y, right, _ = box
    strip = img[max(0, y - 40):y - 4, max(0, x - 10):right + 20]
    h, s, v = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
    return float((((h <= 8) | (h >= 170)) & (s >= 120) & (v >= 180)).mean()) >= PLAN_RED_MIN


def _brighten(icon, gain=PLAN_BOOST):
    hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
    hsv[..., 1:] = np.clip(hsv[..., 1:].astype(np.float32) * gain, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _read_slot(img, box, expect):
    x, y, right, bottom = box
    icon = img[y:bottom, x:right]
    if _contrast(icon) < EMPTY_STD:
        return dict(_unknown(), empty=True)
    reading = read_icon(icon, expect)
    if _plan_mismatch(img, box):
        if not reading['known']:
            restored = read_icon(_brighten(icon), expect)
            if restored['known']:
                reading = restored
        reading['plan_mismatch'] = True
    return reading


def read_step3_icons(img, expect=None):
    result = [dict(_read_slot(img, box, expect), slot=i) for i, box in enumerate(STEP3_ICONS)]
    observer = _observer.get()
    if observer is not None:
        observer(result)
    return result
