"""HIF 背包定制。两阶段共用同一帧的候选框与毛绒颜色测量。

区域、判据和命名据 matto49/hiro-gakumas-hero df0d2ae9
vision/pitem_custom.py (AGPL-3.0-or-later)，DMM dmmw1、dmmt1、dmmt2、z6。
"""

from contextlib import contextmanager
from contextvars import ContextVar

import cv2

SLOTS_X = (147, 360, 573)
TOP_PLUSH_MIN = 5000
CANDIDATE_WHITE_MIN = 2000
PLUSH_MIN = 1500
# 次序用于复现同票时的优先级。淡紫毛绒在普通饱和度下会漏判。
_PLUSH = {
    'うさぎ': ((18, 111, 111), (35, 255, 255)),
    'インコ': ((40, 111, 111), (85, 255, 255)),
    'ロボ': ((90, 111, 111), (130, 255, 255)),
    'もじゃ': ((125, 51, 111), (165, 255, 255)),
}
_DECORATIONS = {
    'red': ('花', 800), 'white': ('羽', 3000), 'light_blue': ('リボン', 3500), 'gold': ('メダル', 1500),
}
_adjust = ContextVar('pouch_visibility', default=None)


@contextmanager
def readers(*, adjust):
    """ChinAI 可在本任务内用彩色外框、装饰补足被遮住的白框。"""
    token = _adjust.set(adjust)
    try:
        yield
    finally:
        _adjust.reset(token)


def _count(region, low, high):
    return cv2.countNonZero(cv2.inRange(region, low, high))


class _Pouches:
    def __init__(self, img):
        if img.shape[:2] != (1280, 720):
            img = cv2.resize(img, (720, 1280))
        self.hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    def decorated(self):
        bag = self.hsv[340:500, 290:430]
        strong = _count(bag, (0, 111, 111), (180, 255, 255))
        return max(strong, _count(bag, *_PLUSH['もじゃ'])) >= TOP_PLUSH_MIN

    def visible(self, img):
        slots = []
        for x in SLOTS_X:
            rim = self.hsv[760:1000, x - 90:x + 90]
            slots.append(_count(rim, (0, 0, 216), (180, 39, 255)) >= CANDIDATE_WHITE_MIN)
        adjust = _adjust.get()
        return slots if adjust is None else adjust(img, slots)

    def plush(self, x):
        patch = self.hsv[840:920, x - 40:x + 40]
        votes = {name: _count(patch, *bounds) for name, bounds in _PLUSH.items()}
        winner = max(votes, key=votes.get)
        return winner if votes[winner] > PLUSH_MIN else None

    def features(self, x):
        tile = self.hsv[770:1000, x - 105:x + 105]
        return {
            'red': _count(tile, (0, 120, 150), (8, 255, 255)) + _count(tile, (172, 120, 150), (180, 255, 255)),
            'white': _count(tile[:80], (0, 0, 235), (180, 35, 255)),
            'light_blue': _count(tile, (95, 40, 200), (115, 120, 255)),
            'gold': _count(tile[:110, :85], (15, 120, 150), (30, 255, 255)),
        }

    def decoration(self, x):
        counts = self.features(x)
        matches = [name for key, (name, threshold) in _DECORATIONS.items() if counts[key] >= threshold]
        return matches[0] if len(matches) == 1 else None


def is_decoration_stage(img) -> bool:
    return _Pouches(img).decorated()


def candidates_present(img) -> list[bool]:
    return _Pouches(img).visible(img)


def plush_kinds(img) -> list[str | None]:
    return list(map(_Pouches(img).plush, SLOTS_X))


def decoration_features(img) -> list[dict[str, int]]:
    return list(map(_Pouches(img).features, SLOTS_X))


def decoration_kinds(img) -> list[str | None]:
    return list(map(_Pouches(img).decoration, SLOTS_X))


def custom_names(img, pouch_kanji: str) -> list[str | None]:
    """蓝色入场背景和ロボ同色。只有出现白色外框的格子可提供身份。"""
    scene = _Pouches(img)
    candidates = {x: scene.plush(x) for x, ok in zip(SLOTS_X, scene.visible(img), strict=True) if ok}
    if scene.decorated():
        # 装饰会遮住候选的中心，第二段三格共享上一段已选的毛绒。
        base = next(filter(None, candidates.values()), None)
        for x in candidates:
            mark = scene.decoration(x)
            candidates[x] = mark + base if mark and base else None
    return [f'{candidates[x]}（{pouch_kanji}）' if candidates.get(x) else None for x in SLOTS_X]
