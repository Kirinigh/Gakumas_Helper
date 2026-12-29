"""开局偶像缩略图检索。主图库只读，当局另传已确认的小图。

分块和距离约定参考 matto49/hiro-gakumas-hero df0d2ae9 vision/idols.py
(AGPL-3.0-or-later) 及 kotones-auto-assistant 的图像检索算法 (GPL-3.0)。
紧凑图库格式见 GKH tools/deployment/compact_runtime.py。
"""

from pathlib import Path
from functools import cache
from itertools import pairwise

import cv2
import numpy as np

from . import assets

BINS = 8
DIM = 9 * BINS ** 3
Extra = tuple[tuple[str, ...], np.ndarray]


def _slices(length):
    return [slice(start, end) for start, end in pairwise(i * length // 3 for i in range(4))]


def _unit(histogram):
    return cv2.normalize(histogram, None).ravel()


def descriptor(img: np.ndarray) -> np.ndarray:
    """每个区块独立归一化。边长除不尽时按累积边界切，保持旧缩略图可读。"""
    pixels = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    rows, cols = map(_slices, pixels.shape[:2])
    parts = []
    for y in rows:
        for x in cols:
            area = pixels[y, x]
            if not area.size:
                parts.append(np.zeros(BINS ** 3, dtype=np.float32))
                continue
            counts = cv2.calcHist([area], (0, 1, 2), None, (BINS,) * 3, (0, 180, 0, 256, 0, 256))
            parts.append(_unit(counts))
    return np.concatenate(parts)


def _prepared(file):
    if not file.is_file():
        return {}
    with np.load(file, allow_pickle=False) as bank:
        names = bank['keys'].tolist()
        counts = bank['counts']
        expected = (len(names), 9, BINS, BINS, BINS)
        if (str(bank['opencv']) != cv2.__version__ or expected != counts.shape
                or counts.dtype != np.uint16 or len(set(names)) != len(names)):
            raise ValueError('Invalid idol feature bank')
        return {key: np.concatenate([_unit(block) for block in item.astype(np.float32)])
                for key, item in zip(names, counts, strict=True)}


@cache
def _db() -> Extra:
    catalog = assets.source()
    base = catalog.game_data('idol_cards')
    more = catalog.game_data_extra('idol_cards')
    rows = _prepared(base / 'idol_hist.npz') if base else {}
    # 原图可以更新本包计算的特征，增补目录只能提供原本没有的图。
    for folder in dict.fromkeys((base, more)):
        if not folder:
            continue
        for png in folder.glob('*.png'):
            if folder != base and png.name in rows:
                continue
            art = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if art is not None:
                rows[png.name] = descriptor(art)
    ordered = tuple(sorted(rows, key=Path))
    return ordered, np.stack([rows[k] for k in ordered]) if ordered else np.empty((0, DIM), np.float32)


def _chi_square(matrix, feature):
    # 一览每格会查多次，只改写差值的临时数组。
    diff = matrix - feature
    np.square(diff, out=diff)
    diff /= matrix + feature + 1e-10
    return diff.sum(axis=1) * .5


def _distances(img, extra):
    names, bank = _db()
    feature = descriptor(img)
    scores = _chi_square(bank, feature)
    if extra and extra[0]:
        scores = np.concatenate((scores, _chi_square(extra[1], feature)))
        names += tuple(extra[0])
    return names, scores


def query(img, threshold: float | None = None, extra: Extra | None = None) -> tuple[str, float] | None:
    names, scores = _distances(img, extra)
    if names:
        index = int(scores.argmin())
        if threshold is None or scores[index] < threshold:
            return names[index], float(scores[index])
    return None


def query_margin(img, extra: Extra | None = None) -> tuple[str, float, float] | None:
    """第三项是另一张卡的最小距离。排除同一偶像卡的异图及已学缩略图。"""
    names, scores = _distances(img, extra)
    if not names:
        return None
    index = int(scores.argmin())
    winner = names[index].rsplit('_', 1)[0]
    different = (scores[i] for i, name in enumerate(names) if name.rsplit('_', 1)[0] != winner)
    return names[index], float(scores[index]), float(min(different, default=float('inf')))
