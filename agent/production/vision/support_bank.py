"""The three production support views share keys, identity and generation.

A colour-first resize, badge mask and grey-first resize are different views.
Keep their pixels separate even when two views happen to be equal.
"""
from __future__ import annotations

import re
import json
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass

import cv2
import numpy as np

_OFFICIAL = re.compile(r'img_general_csprt-(\d+-\d+)_thumb-landscape')
VIEWS = ('hiro', 'masked', 'qualifier')
TILE_MIN = .70
TILE_GAP = .06
ART_MIN = .87


def confirms_tile(reference, probes, best):
    """Hold a weak match to the same portrait, not just its bright background.

    Cost and loan ribbons can hide the top right. Both visible halves and
    horizontal detail must agree at one offset. First try the winning crop.
    """
    truth = reference.reshape(1, 20, 64)

    def normalized(v):
        flat = v.reshape(len(v), -1)
        delta = flat - flat.mean(axis=1, keepdims=True)
        return delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.e-6)

    def correlation(a, b):
        return (normalized(a) @ normalized(b)[0]) >= TILE_MIN

    def matches(samples):
        frames = samples.reshape(-1, 20, 64)
        mask = correlation(frames[:, 7:, 10:32], truth[:, 7:, 10:32])
        mask &= correlation(frames[:, 10:, 32:54], truth[:, 10:, 32:54])
        if not mask.any():
            return False
        return bool(correlation(np.diff(frames[mask, 10:19, 12:52], axis=2),
                                np.diff(truth[:, 10:19, 12:52], axis=2)).any())

    return matches(probes[best]) or matches(np.asarray(probes))


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate support index entry')
    return value


def _revision(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_mtime_ns, info.st_size


@dataclass(eq=False, frozen=True)
class SupportBank:
    index: dict
    keys: tuple[str, ...]
    views: dict[str, np.ndarray]
    badge_blank: tuple[float, ...]
    opencv: str | None

    def rows(self, name, *, blank=None):
        if self.opencv is None:
            return {}
        if blank is not None and self.badge_blank != blank:
            raise ValueError('Unexpected support badge area')
        pixels = self.views.get(name)
        if (self.opencv != cv2.__version__ or pixels is None or pixels.dtype != np.uint8
                or pixels.shape != (len(self.keys), 20, 64)):
            raise ValueError(f'Invalid support feature bank ({name})')
        return dict(zip(self.keys, pixels, strict=True))


@lru_cache(maxsize=4)
def _open(folder, index_revision, feature_revision):
    index = {}
    if index_revision is not None:
        index = json.loads((folder / 'index.json').read_bytes(), object_pairs_hook=_unique)
        if not isinstance(index, dict):
            raise ValueError('Invalid support index')
        for key, row in index.items():
            official = _OFFICIAL.fullmatch(key)
            if not isinstance(row, dict) or (official and row.get('id') != f's_card-{official[1]}'):
                raise ValueError(f'Support identity does not match artwork: {key}')
    if feature_revision is None:
        return SupportBank(index, (), {}, (), None)
    with np.load(folder / 'support_features.npz', allow_pickle=False) as archive:
        names = archive['keys']
        if names.ndim != 1 or names.dtype.kind != 'U':
            raise ValueError('Invalid support keys')
        keys = tuple(names.tolist())
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate support feature key')
        views = {k: archive[k] for k in VIEWS if k in archive.files}
        for pixels in views.values():
            pixels.setflags(write=False)
        blank = tuple(archive['badge_blank']) if 'badge_blank' in archive.files else ()
        return SupportBank(index, keys, views, blank, str(archive['opencv']))


def load(folder: Path):
    """Read a compact generation once across opening, inventory, qualifier and rental."""
    return _open(folder, _revision(folder / 'index.json'), _revision(folder / 'support_features.npz'))


def clear():
    _open.cache_clear()
