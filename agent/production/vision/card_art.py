"""半张手牌的灰度相关检索。仅在进程内保留已选图库。

沿用 matto49/hiro-gakumas-hero df0d2ae9 vision/card_art.py 的采样和相关标定
（AGPL-3.0-or-later），牌框几何源自 kotones-auto-assistant（GPL-3.0）。
预索引接口来自 GKH tools/deployment/hiro/card-readers.patch（AGPL-3.0-only）。
"""

from functools import cache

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


@cache
def _index() -> tuple[list[str], np.ndarray]:
    directory = assets.card_art_dir()
    if directory is None:
        packed = prebuilt_card_art.gray('hand')
        if packed is not None:
            return packed
    else:
        files = sorted(directory.iterdir(), key=lambda p: p.name)
        vectors = [(key, illustration_vector(img)) for key, img in prebuilt_card_art.images(files)]
        if vectors:
            keys, rows = zip(*vectors, strict=True)
            return list(keys), np.stack(rows)
    return [], np.empty((0, 1), np.float32)


def match_card_art(crop: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    labels, vectors = _index()
    if not labels:
        # 位置偏移搜索会取榜首。无图库时留下原有的低分哨兵，交给卡名识别。
        return [('', 0.0)]
    scores = vectors @ _normalize(crop)
    return [(labels[index], float(scores[index])) for index in np.argsort(-scores)[:k]]
