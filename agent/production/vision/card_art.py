"""半张手牌的灰度相关检索。仅在进程内保留已选图库。

沿用 matto49/hiro-gakumas-hero df0d2ae9 vision/card_art.py 的采样和相关标定
（AGPL-3.0-or-later），牌框几何源自 kotones-auto-assistant（GPL-3.0）。
预索引接口来自 GKH tools/deployment/hiro/card-readers.patch（AGPL-3.0-only）。
"""

from functools import cache

import cv2
import numpy as np

from . import assets, prebuilt_card_art

QUERY_SIZE = (28, 74)
CACHE = None  # 旧宿主仍会绑定此属性。读取随包索引无需访问工作目录缓存。


def _normalize(img: np.ndarray) -> np.ndarray:
    return prebuilt_card_art.gray_feature(img, QUERY_SIZE)


def illustration_vector(image: np.ndarray) -> np.ndarray:
    """原画中靠下、中心线左侧的一块，对应 A/M/T 字母左上方的可见区域。"""
    from .hand_slots import CARD_SCALE, CARD_OFFSET

    width, height = (int(length / CARD_SCALE) for length in CARD_OFFSET)
    bottom, middle = image.shape[0], image.shape[1] // 2
    return _normalize(image[bottom - height:bottom, middle - width:middle])


class _Evidence:
    """Use the packaged 24px illustration to check the exposed half of the hand."""

    def __init__(self, labels):
        from .memory_icons import card_key

        extra = prebuilt_card_art.other_views(labels)
        self.more = [(labels.index(key), illustration_vector(img)) for key, img in extra.items()]
        self.groups = {}
        source = prebuilt_card_art.colour_views(extra)
        if source is None:
            return
        names, lab = source
        # The region left of the A/M/T marker is 57x148 at a card width
        # of 168. It covers columns 4..11 and rows 3..23 of the 24px art.
        tiles = np.ascontiguousarray(lab.reshape(-1, 24, 24, 3)[:, 3:, 4:12], dtype=np.uint8)
        bgr = cv2.cvtColor(tiles.reshape(-1, 8, 3), cv2.COLOR_LAB2BGR).reshape(tiles.shape)
        for label, tile in zip(names, bgr, strict=True):
            self.groups.setdefault(card_key(label) or label, []).append(tile)

    def supports(self, key, crop):
        from .memory_icons import card_key

        refs = self.groups.get(card_key(key) or key)
        if not refs or crop.shape != (148, 57, 3):
            return True
        query = cv2.resize(crop, (8, 21), interpolation=cv2.INTER_AREA).astype(np.float32)
        refs = np.asarray(refs, np.float32)
        return self._fits(refs, query) or self._fits(refs[:, 1:-3, 1:-1], query[1:-3, 1:-1])

    @staticmethod
    def _fits(ref, seen):
        # Disabled cards are dimmed. Fit a single brightness factor for
        # all three channels. The independent interior ignores the border.
        axes = (1, 2, 3)
        scale = np.sum(ref * seen, axis=axes) / np.maximum(np.sum(ref * ref, axis=axes), 1.)
        delta = seen - ref * scale.clip(.22, 1.22)[:, None, None, None]
        # A translucent grey mask adds a single neutral offset to dimmed
        # cards. Only accept this fit with a small residual in all channels.
        if np.square(delta).mean(axis=axes).min() <= 26. ** 2:
            return True
        mean = ref.mean(axis=axes, keepdims=True)
        centered = ref - mean
        slope = np.sum(centered * seen, axis=axes) / np.maximum(np.sum(centered * centered, axis=axes), 1.)
        slope = slope.clip(.25, 1.)[:, None, None, None]
        level = (seen.mean() - mean * slope).clip(0., 48.)
        return bool(np.square(seen - (ref * slope + level)).mean(axis=axes).min() <= 12. ** 2)


def supported(key, crop):
    evidence = _index()[2]
    return evidence is None or evidence.supports(key, crop)


@cache
def _index() -> tuple[list[str], np.ndarray, _Evidence | None]:
    directory = assets.card_art_dir()
    if directory is None:
        packed = prebuilt_card_art.gray('hand')
        if packed is not None:
            return *packed, _Evidence(packed[0])
    else:
        files = sorted(directory.iterdir(), key=lambda p: p.name)
        vectors = [(key, illustration_vector(img)) for key, img in prebuilt_card_art.images(files)]
        if vectors:
            keys, rows = zip(*vectors, strict=True)
            return list(keys), np.stack(rows), None
    return [], np.empty((0, 1), np.float32), None


def match_card_art(crop: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    labels, vectors, evidence = _index()
    if not labels:
        # 位置偏移搜索会取榜首。无图库时留下原有的低分哨兵，交给卡名识别。
        return [('', 0.0)]
    query = _normalize(crop)
    scores = vectors @ query
    if evidence:
        # Different crops of the same asset share one slot in the ranking.
        for pos, extra in evidence.more:
            scores[pos] = max(scores[pos], extra @ query)
    return [(labels[index], float(scores[index])) for index in np.argsort(-scores)[:k]]
