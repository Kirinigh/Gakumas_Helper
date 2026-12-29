"""Match exposed illustration pixels on an exam diamond or deck cell.

The centre greyscale crop can include the value counter. Use the existing
24px memory illustration, never the card name, previous inventory or a
different role's pixels. Each reader retains only its unbadged pixels.
"""
from __future__ import annotations

from itertools import product
from dataclasses import dataclass

import cv2
import numpy as np

from . import memory_icons
from .prebuilt_card_art import unit_vector

_SIZE = memory_icons.SIZE_ART
_Y, _X = np.mgrid[:_SIZE, :_SIZE] - (_SIZE - 1) / 2
_KEEP = ((abs(_Y) + abs(_X) <= 9) & ((_Y < 0) | (_X < 0))).ravel()
# On a deck cell, leave out the frame, top-left cost, right upgrade
# marker and lower customization and category badges.
_ROW, _COL = np.mgrid[:_SIZE, :_SIZE]
CELL_MASK = ((_ROW >= 3) & (_ROW < 14) & (_COL >= 3) & (_COL < 17) & ((_COL >= 8) | (_ROW >= 8))).ravel()
_INTERIOR = _ROW.ravel()[CELL_MASK] >= 7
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


def _separated(peaks, runner):
    # For unit vectors, 1 - correlation is half the squared distance.
    return 4 * (1 - peaks) < 1 - runner


def _clear(peaks, runner):
    return (peaks - runner >= _GAP) | _separated(peaks, runner)


def _strong(peaks, errors):
    return ((peaks >= _MIN_TEXTURE) & (errors <= _MAX_ERROR)) | ((peaks >= .85) & (errors <= 10.))


def _cell_confirmation(seen, ref, peaks, runner):
    from .deck import DIM_GAIN_MAX

    # Deck review can amplify already bright channels. Estimate one gain
    # from non-clipped samples, then check all pixels including the whites.
    observed = cv2.cvtColor(seen.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    original = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    usable = observed < 249
    energy = np.sum(original * original * usable, axis=(1, 2))
    gain = np.sum(observed * original * usable, axis=(1, 2)) / np.maximum(energy, 1.)
    predicted = (original * gain.clip(.60, DIM_GAIN_MAX)[:, None, None]).clip(0., 255.)
    lab = cv2.cvtColor(predicted.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    # Apply the same Lab test after clipping. A fit to just a few
    # non-white channels cannot distinguish washed-out silhouettes.
    distance = np.square(seen - lab).sum(axis=2)
    errors = np.sqrt(distance.mean(axis=1))
    scores = (_texture(seen) * _texture(lab)).sum(axis=1)
    dark = gain < 1.
    strong = np.where(dark, (scores >= _MIN_TEXTURE) & (errors <= 14.), _strong(scores, errors))
    verified = strong & _clear(scores, runner) & (scores > runner + 1.e-6)
    # Some retained illustrations fade to white along the top. Require
    # the same winner and pose on the unfaded interior of a dimmed card.
    inside = (_texture(seen[:, _INTERIOR]) * _texture(lab[:, _INTERIOR])).sum(axis=1)
    inner = dark & (peaks >= .80) & (inside >= _MIN_TEXTURE) & (distance[:, _INTERIOR].mean(axis=1) <= 10. ** 2)
    support = usable.mean(axis=(1, 2))
    # A large gain can make two different silhouettes almost white. Require
    # evidence before projection as well as enough non-clipped channels.
    amplified = ((support >= .50) & (peaks >= .90)) | ((support >= .25) & (peaks >= _MIN_TEXTURE))
    # A mostly white fit still has to reproduce the remaining signal.
    signal = np.square(255. - observed).sum(axis=(1, 2))
    residual = np.square(observed - predicted).sum(axis=(1, 2))
    amplified |= (support >= .10) & (4 * residual < signal)
    plain = (support >= .10) | ((support >= .08) & (peaks >= .85) & (errors <= 5.))
    return np.where(gain > 1.25, amplified, plain) & (verified | inner)


def _centre(crop):
    """Reuse the rail's centre matrix without making its layout mandatory for the deck."""
    try:
        from . import status
    except (KeyError, OSError, ValueError):
        return None
    labels, matrix, _ = status._card_index()
    if not labels:
        return None
    return labels, matrix, status._inner(crop)


def _same_detail(centre, vector):
    # Use the very same pose and role. The badges can cover the outer
    # portions of the standard 24px crop on bright, near-identical cards.
    ref = vector.reshape(24, 24)
    return unit_vector(centre[3:17, 4:20]) @ unit_vector(ref[3:17, 4:20]) >= .85


def _same_centre(crop, key):
    result = _centre(crop)
    if result is None:
        return False
    labels, matrix, centre = result
    return key in labels and _same_detail(centre, matrix[labels.index(key)])


@dataclass(frozen=True)
class Sides:
    names: list[str]
    families: np.ndarray
    pixels: np.ndarray
    texture: np.ndarray

    @classmethod
    def build(cls, labels, illustrations, *, mask=_KEEP):
        if not illustrations:
            return None
        names, rows = illustrations
        enabled = set(labels)
        take = [i for i, name in enumerate(names) if name in enabled]
        if not take:
            return None
        pixels = rows[np.ix_(take, mask)].astype(np.uint8)
        names = [names[i] for i in take]
        families = np.asarray([memory_icons.card_key(name) or name for name in names])
        return cls(names, families, pixels, _texture(pixels))

    def match(self, slot, first, gray, *, strong_only=False):
        # Reuse the existing 24..28px and ±3px bounds. A one-pixel shift
        # can matter more here than in the partially occluded centre.
        views = np.stack([memory_icons._art_feat(slot(h, dy), 0)[_KEEP] for h, dy in _SAMPLES])
        return self._match(views, first, gray, strong_only=strong_only)

    def _centred_cell(self, crop, view, scores):
        from .deck import GRID_ART_MIN, GRID_ART_MARGIN, base_asset

        # Only the unshifted crop may supply a second opinion. Both views
        # must separate the same illustration from every other family.
        result = _centre(crop)
        if result is None:
            return ''
        keys, matrix, centre = result
        grey = matrix @ unit_vector(centre)
        winner = grey.argmax()
        key = keys[winner]
        if grey[winner] < .90 or self.names.count(key) != 1:
            return ''
        row = self.names.index(key)
        if scores[row] < GRID_ART_MIN:
            return ''
        family = base_asset(key)
        second = next((grey[i] for i in np.argsort(-grey) if base_asset(keys[i]) != family), -1.)
        runner = scores[self.families != self.families[row]].max(initial=-1.)
        if grey[winner] - second >= GRID_ART_MARGIN and scores[row] - runner >= GRID_ART_MARGIN:
            error = np.square(view - self.pixels[row]).sum(axis=1).mean()
            if error <= _MAX_ERROR ** 2:
                return key
        # Bright frames can have a close raw runner. A corrected fit may
        # confirm the very same top row in both views, never change it.
        if (scores[row] >= .85 and scores[row] == scores.max() and scores[row] > runner + 1.e-6
                and _clear(grey[winner], second) and _same_detail(centre, matrix[winner])):
            ref = self.pixels[row:row + 1].astype(np.float32)
            if _cell_confirmation(view[None], ref, scores[row:row + 1], runner)[0]:
                return key
        return ''

    def match_cell(self, views, crops):
        return self._match(views, '', 0., strong_only=True, crops=crops)[1]

    def _match(self, views, first, gray, *, strong_only, crops=None):
        scores = self.texture @ _texture(views).T
        row = scores.max(axis=1).argmax()
        family = self.families[row]
        same = self.families == family
        runner = scores[~same].max(initial=-1.)
        # Role variants can have nearly identical luminance but distinct
        # colours. A single variant and alignment must pass both tests.
        variants = np.flatnonzero(same)
        rows, poses = np.nonzero((scores[variants] >= .70) & (scores[variants] > runner + 1.e-6))
        if not len(rows) and crops is None:
            return 0., ''
        ids = variants[rows]
        ref = self.pixels[ids].astype(np.float32)
        seen = views[poses]
        peaks = scores[ids, poses]
        errors = _errors(seen, ref, peaks)
        clear = _clear(peaks, runner)
        strong = clear & _strong(peaks, errors)
        direct = strong.any()
        if crops is not None and not direct:
            if clear.any():
                strong = clear & _cell_confirmation(seen, ref, peaks, runner)
            if not strong.any():
                return 0., self._centred_cell(crops[0], views[0], scores[:, 0])
        agrees = (memory_icons.card_key(first) or first) == family
        if gray >= _MIN_TEXTURE and not agrees:
            return 0., ''
        if strong.any():
            win = np.where(strong, errors, np.inf).argmin()
            key = self.names[ids[win]]
            if crops is not None and direct and runner >= .85 and errors[win] > 10.:
                # A barely sufficient absolute gap can survive even when
                # the true card is absent. Trust a moderate colour error
                # only with clear relative separation for this exact row
                # or a dimming fit that brought it back within tolerance.
                raw = np.square(seen[win] - ref[win]).sum(axis=1).mean()
                separated = np.any(strong & (ids == ids[win]) & _separated(peaks, runner))
                review = errors[win] > 14. or (not separated and raw <= _MAX_ERROR ** 2)
                if review and not _same_centre(crops[poses[win]], key):
                    return 0., ''
            return float(min(peaks[win], 1.)), key
        if agrees and not strong_only and errors.min() <= _MAX_ERROR:
            return gray, self.names[ids[errors.argmin()]]
        return 0., ''
