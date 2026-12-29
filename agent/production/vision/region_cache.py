"""每个字段只复用上一幅足够接近的灰度裁片。阈值对照
matto49/hiro-gakumas-hero df0d2ae9 vision/region_cache.py (AGPL-3.0-or-later)。
"""

from copy import deepcopy

import cv2
import numpy as np

MAX_CHANGED = 3
PIXEL_DIFF = 40


class RegionCache:
    def __init__(self, max_changed=MAX_CHANGED):
        self.max_changed = max_changed
        self._items = {}
        self.hits = self.misses = 0

    def get(self, key, crop):
        gray = crop.copy() if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        previous, value = self._items.get(key, (None, None))
        if previous is not None and previous.shape == gray.shape:
            # 整块平均值会漏掉小字中单笔画的变化。
            changed = np.count_nonzero(cv2.absdiff(previous, gray) > PIXEL_DIFF)
            if changed <= self.max_changed:
                self.hits += 1
                return True, value
        self.misses += 1
        return False, gray

    def put(self, key, thumb, value):
        self._items[key] = thumb, value

    def clear(self):
        self._items.clear()


def cached(cache, key, crop, compute):
    if cache is None:
        return compute()
    reused, entry = cache.get(key, crop)
    if reused:
        return deepcopy(entry)
    value = compute()
    cache.put(key, entry, value)
    return value
