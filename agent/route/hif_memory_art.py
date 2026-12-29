"""HIF Step 3 evidence from the existing rendered skill gallery.

The shared reader's central pixels avoid cost, upgrade and effect badges.
For a weak HIF icon we can also compare the upper illustration. Never infer
a skill from the slot, policy, saved inventory or allowed list.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_SIDE = 48
_MAX_ERROR = 16.
_MIN_GAP = 5.
_REGION_SLACK = 2.
_MIN_VARIANT_GAP = 2.
_WIDE = np.zeros((_SIDE, _SIDE), dtype=bool)
_WIDE[3:15, 18:42] = True
_Y, _X = np.mgrid[:_SIDE, :_SIDE]
# Interior of the circular artwork, excluding the bevel on its right edge.
_INTERIOR = (_X >= 18) & (_Y < 15) & ((_X-23.5)**2 + (_Y-23.5)**2 <= 19**2)
_ARC = _INTERIOR[_WIDE]


@dataclass(frozen=True)
class Match:
    card: str
    asset: str | None
    position: int


def _distances(views, library):
    """RMS Lab error per pixel. Avoid an offsets x artwork x pixels tensor."""
    def vectors(pixels):
        flat = np.ascontiguousarray(pixels.reshape(len(pixels), -1), dtype=np.float32) - 128.
        return flat, np.einsum('ij,ij->i', flat, flat)

    a, a2 = vectors(views)
    b, b2 = vectors(library)
    sq = a @ b.T
    sq *= -2
    sq += a2[:, None]
    sq += b2[None, :]
    sq /= views.shape[1]
    return np.sqrt(np.maximum(sq, 0, out=sq), out=sq)


def _texture(observed, reference):
    a, b = observed[:, 0], reference[:, 0].astype(np.float32, copy=False)
    a, b = a - a.mean(), b - b.mean()
    sa, sb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / max(1., sa * sb)), float(min(sa, sb) / len(a)**.5)


def _consistent(center, upper):
    return (min(center[0], upper[0]) >= .70
            and any(correlation >= .85 and variation >= 8. for correlation, variation in (center, upper)))


def _adjusted(error, delta, exposure):
    # Remove one common shift of the L channel from both regions.
    sq = error * error + exposure * (exposure - 2. * delta)
    return np.sqrt(np.maximum(sq, 0, out=sq), out=sq)


class MemoryArt:
    def __init__(self, source, upper):
        self.source = source
        self.names, keys, self.center, self.mask = source
        self.keys = np.asarray(keys)
        # Reuse the central matrix and keep just the additional 288 Lab pixels.
        self.upper = upper

    def agrees(self, views, key, limit):
        """Veto a read only if every matching rendition and alignment disagrees."""
        idx = np.flatnonzero(self.keys == key)
        if not len(idx):
            return False
        center, upper = self.center[idx], self.upper[idx]

        def losses(block):
            return np.maximum(_distances(block[:, self.mask], center), _distances(block[:, _WIDE], upper))

        first = next(views)
        if losses(first[None]).min() <= limit:
            return True
        block = np.stack([first, *views])
        scores = losses(block)
        i, j = np.unravel_index(scores.argmin(), scores.shape)
        return (scores[i, j] <= limit or
                _consistent(_texture(block[i, self.mask], center[j]), _texture(block[i, _WIDE], upper[j])))

    def identify(self, views):
        central = views[:, self.mask]
        inner = _distances(central, self.center)
        match, best = self._probe(central, inner, views[:, _WIDE], self.upper)
        if match is not None:
            return match
        # A bright frame or badge can dominate the wide window. The inner
        # arc can confirm its leading skill but cannot nominate another one.
        hit, _ = self._probe(central, inner, views[:, _INTERIOR], self.upper[:, _ARC])
        if not hit or hit.card != self.keys[best]:
            return None
        return Match(hit.card, hit.asset if hit.asset == self.names[best] else None, hit.position)

    def _probe(self, central, inner, band, references):
        upper = _distances(band, references)
        hit, best = self._choose(central, inner, band, upper, references)
        if hit is not None:
            return hit, best
        # Brightness must explain both disjoint patches and all rivals receive
        # exactly the same opportunity. Never reverse a winning skill this way.
        a = central[:, :, 0].mean(axis=1)[:, None] - self.center[:, :, 0].mean(axis=1)
        b = band[:, :, 0].mean(axis=1)[:, None] - references[:, :, 0].mean(axis=1, dtype=np.float32)
        shift = np.clip((a + b) * .5, -10., 10.)
        c, u = _adjusted(inner, a, shift), _adjusted(upper, b, shift)
        cost = np.maximum(c, u)
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        if self.keys[j] != self.keys[best] or abs(a[i, j] - b[i, j]) > 3. or abs(shift[i, j]) < 2.:
            return None, best
        return self._choose(central, c, band, u, references)

    def _choose(self, central, inner, band, upper, references):
        worst = np.maximum(inner, upper)
        i, j = np.unravel_index(worst.argmin(), worst.shape)
        card = self.keys[j]
        rivals = self.keys != card
        score = worst[i, j]
        by_art = worst.min(axis=0)
        if (score > _MAX_ERROR or not rivals.any() or by_art[rivals].min() - score < _MIN_GAP
                or inner[i, j] > inner.min(axis=0)[rivals].min() + _REGION_SLACK
                or upper[i, j] > upper.min(axis=0)[rivals].min() + _REGION_SLACK
                or not _consistent(_texture(central[i], self.center[j]), _texture(band[i], references[j]))):
            return None, j
        # A unique skill does not imply a unique illustration.
        by_art[j] = np.inf
        asset = self.names[j] if by_art.min() - score >= _MIN_GAP else None
        return Match(str(card), asset, int(i)), j

    def variant(self, pixels, card):
        """Independently read a rendition in the overview and the detail panel."""
        idx = np.flatnonzero(self.keys == card)
        if len(idx) < 2:
            return None
        upper = self.upper[idx]
        wide = _distances(pixels[None, _WIDE], upper)[0]
        arc = _distances(pixels[None, _INTERIOR], upper[:, _ARC])[0]
        j = int(wide.argmin())
        if (arc.argmin() != j or any(d[j] > _MAX_ERROR or np.partition(d, 1)[1] - d[j] < _MIN_VARIANT_GAP
                                   for d in (wide, arc))):
            return None
        # A change of exposure can mimic the palette of a different rendition
        # in both windows. Require the chroma alone to support the same winner.
        for mask, refs in ((_WIDE, upper), (_INTERIOR, upper[:, _ARC])):
            chroma = _distances(pixels[None, mask, 1:], refs[:, :, 1:])[0]
            if np.partition(chroma, 1)[1] <= chroma[j]:
                return None
        center = _distances(pixels[None, self.mask], self.center[idx])[0]
        return self.names[idx[j]] if center[j] <= center.min() + _REGION_SLACK else None


_current = None


def for_gallery(source):
    """Bind the extra crop to the exact current index, including supplemental art."""
    global _current
    if source is None:
        return None
    cached = _current
    if cached is not None and cached.source is source:
        return cached
    names, keys, center, mask = source
    if mask.shape != _WIDE.shape or (mask & _WIDE).any() or len(set(keys)) < 2:
        return None
    from agent.production.vision import card_icon_render

    bank = card_icon_render.templates()
    if not bank or bank[0] != names:
        return None
    images = bank[1]
    if images.shape != (len(names), _SIDE, _SIDE, 3) or images.dtype != np.uint8:
        return None
    # A test, supplemental directory or update may have replaced a namesake.
    if not np.array_equal(cv2.cvtColor(images[:, mask], cv2.COLOR_BGR2LAB), center):
        return None
    index = MemoryArt(source, cv2.cvtColor(images[:, _WIDE], cv2.COLOR_BGR2LAB))
    _current = index
    return index
