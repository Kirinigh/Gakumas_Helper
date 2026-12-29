"""Match an exam enchantment using the three unbadged sides of the diamond.

The centre greyscale crop can include the value counter. Use the existing
24px memory illustration, never the card name, previous inventory or a
different role's pixels. Keep only the pixels needed by the rail.
"""
from __future__ import annotations

from itertools import product
from dataclasses import dataclass

import numpy as np

from . import memory_icons

_SIZE = memory_icons.SIZE_ART
_Y, _X = np.mgrid[:_SIZE, :_SIZE] - (_SIZE - 1) / 2
_KEEP = ((abs(_Y) + abs(_X) <= 9) & ((_Y < 0) | (_X < 0))).ravel()
_SAMPLES = tuple(product(range(24, 29), range(-3, 4)))
_MIN_TEXTURE, _GAP, _MAX_ERROR = .95, .10, 22.


def _texture(pixels):
    luma = pixels[:, :, 0].astype(np.float32)
    luma -= luma.mean(axis=1, keepdims=True)
    return luma / np.maximum(np.linalg.norm(luma, axis=1, keepdims=True), 1.e-6)


def _errors(seen, ref, peaks):
    delta = seen - ref
    errors = np.sqrt(np.square(delta).sum(axis=2).mean(axis=1))
    # A dimmed rail changes the lightness of the entire illustration.
    # Fit one attenuation, keeping the chroma and the pose fixed.
    luma = ref[:, :, 0]
    level = np.sum(seen[:, :, 0] * luma, axis=1) / np.maximum(1., np.sum(luma * luma, axis=1))
    delta[:, :, 0] += luma * (1 - level.clip(.75, 1.))[:, None]
    dim = np.sqrt(np.square(delta).sum(axis=2).mean(axis=1))
    return np.where((peaks >= .90) & (dim <= 14.), np.minimum(errors, dim), errors)


@dataclass(frozen=True)
class Sides:
    names: list[str]
    families: np.ndarray
    pixels: np.ndarray
    texture: np.ndarray

    @classmethod
    def build(cls, labels, illustrations):
        if not illustrations:
            return None
        names, rows = illustrations
        enabled = set(labels)
        take = [i for i, name in enumerate(names) if name in enabled]
        if not take:
            return None
        pixels = rows[np.ix_(take, _KEEP)].astype(np.uint8)
        names = [names[i] for i in take]
        families = np.asarray([memory_icons.card_key(name) or name for name in names])
        return cls(names, families, pixels, _texture(pixels))

    def match(self, slot, first, gray, *, strong_only=False):
        # Reuse the existing 24..28px and ±3px bounds. A one-pixel shift
        # can matter more here than in the partially occluded centre.
        views = np.stack([memory_icons._art_feat(slot(h, dy), 0)[_KEEP] for h, dy in _SAMPLES])
        scores = self.texture @ _texture(views).T
        row = scores.max(axis=1).argmax()
        family = self.families[row]
        same = self.families == family
        runner = scores[~same].max(initial=-1.)
        # Role variants can have nearly identical luminance but distinct
        # colours. A single variant and alignment must pass both tests.
        variants = np.flatnonzero(same)
        rows, poses = np.nonzero((scores[variants] >= .70) & (scores[variants] > runner + 1.e-6))
        if not len(rows):
            return 0., ''
        ids = variants[rows]
        ref = self.pixels[ids].astype(np.float32)
        seen = views[poses]
        peaks = scores[ids, poses]
        errors = _errors(seen, ref, peaks)
        # For unit vectors, 1 - correlation equals half the squared
        # distance. Require either a clear gap or half the rival's distance.
        clear = (peaks - runner >= _GAP) | (4 * (1 - peaks) < 1 - runner)
        strong = clear & (((peaks >= _MIN_TEXTURE) & (errors <= _MAX_ERROR))
                          | ((peaks >= .85) & (errors <= 10.)))
        agrees = (memory_icons.card_key(first) or first) == family
        if gray >= _MIN_TEXTURE and not agrees:
            return 0., ''
        if strong.any():
            win = np.where(strong, errors, np.inf).argmin()
            return float(min(peaks[win], 1.)), self.names[ids[win]]
        if agrees and not strong_only and errors.min() <= _MAX_ERROR:
            return gray, self.names[ids[errors.argmin()]]
        return 0., ''
