"""Transparent P-item artwork shared by formation tiles and battle sidebars."""

import json
import zipfile
from functools import cached_property
from collections import defaultdict

import cv2
import numpy as np


def highpass(pixels):
    image = pixels.astype(np.float32)
    return image - cv2.GaussianBlur(image, (0, 0), 3)


def _colour_grid(bgr):
    # Compare broad areas of colour independently of high-frequency edges.
    smooth = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), bgr.shape[0] / 44)
    return cv2.resize(smooth, (16, 16), interpolation=cv2.INTER_AREA)


class IconTemplates(list):
    """Keep the original masked correlation templates and an aligned colour view."""

    def __init__(self, rows):
        super().__init__()
        silhouettes = defaultdict(set)
        grids, masks = [], []
        for asset, bgr, mask in rows:
            self.append((asset, highpass(bgr), mask))
            grids.append(_colour_grid(bgr))
            cells = cv2.resize(mask.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA)
            # The top right may carry a red plus or a counter, never identity evidence.
            cells[:4, -4:] = 0
            masks.append(cells >= .75)
            # A one-pixel alpha difference after scaling must not remove a
            # colour variant from a counter lookup restricted to owned items.
            silhouettes[masks[-1].tobytes()].add(asset)
        self.siblings = {asset: group for group in silhouettes.values() for asset in group}
        self.by_asset = {row[0]: i for i, row in enumerate(self)}
        if len(self.by_asset) != len(self) or len(self) < 2:
            raise ValueError('Live item icon source is incomplete or ambiguous')
        self.grids = np.stack(grids)
        self.masks = np.stack(masks)
        self.counts = self.masks.sum(axis=(1, 2))
        chroma = self.grids - self.grids.mean(axis=3, keepdims=True)
        self.energy = (np.square(chroma).sum(axis=3) * self.masks).sum(axis=(1, 2))

    def interior_leader(self, crop, asset):
        """Recheck a sidebar outline without the translucent rim or count badge."""
        indices = [self.by_asset[k] for k in sorted(self.siblings[asset])]
        mask = np.minimum.reduce([self[i][2] for i in indices])
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        side = len(mask) // 4
        mask[:side, -side:] = 0
        if mask.sum() < 64:
            return None
        keep = mask.astype(bool)
        patterns = np.stack([self[i][1][keep] for i in indices])
        patterns -= patterns.mean(axis=1, keepdims=True)
        pixels = highpass(crop)[keep]
        pixels -= pixels.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(patterns, axis=(1, 2)) * np.linalg.norm(pixels)
        scores = (patterns * pixels).sum(axis=(1, 2)) / np.maximum(norm, 1e-6)
        best = int(np.argmax(scores))
        if scores[best] >= .95 and np.count_nonzero(scores == scores[best]) == 1:
            return self[indices[best]][0]
        return None

    def _colour_errors(self, sample):
        delta = self.grids - sample
        delta[~self.masks] = 0
        rgb = np.sqrt(np.square(delta).sum(axis=(1, 2, 3)) / (3 * np.maximum(self.counts, 1)))
        return delta, rgb

    def supports_bound_icon(self, crop, asset):
        """Veto a partial match against the loadout when other art fits better."""
        if asset not in self.by_asset or crop.shape != self[self.by_asset[asset]][1].shape:
            return False
        _, rgb = self._colour_errors(_colour_grid(crop))
        i = self.by_asset[asset]
        return rgb[i] < np.min(np.delete(rgb, i))

    def _colour_pattern(self, grids):
        """Remove luminance and a uniform background tint inside each mask."""
        chroma = grids - grids.mean(axis=-1, keepdims=True)
        mask = self.masks[..., None]
        mean = (chroma * mask).sum(axis=(1, 2)) / np.maximum(self.counts[:, None], 1).astype(np.float32)
        return (chroma - mean[:, None, None, :]) * mask

    @cached_property
    def _patterns(self):
        patterns = self._colour_pattern(self.grids)
        return patterns, np.square(patterns).sum(axis=(1, 2, 3))

    def confirms_translucent(self, crop, asset):
        """Confirm only the unbadged sidebar art, never an identity or a count."""
        i = self.by_asset[asset]
        if self.counts[i] < 32:
            return False
        sample = _colour_grid(crop)
        patterns, energy = self._patterns
        observed = self._colour_pattern(sample)
        strength = np.square(observed).sum(axis=(1, 2, 3))
        dot = (patterns * observed).sum(axis=(1, 2, 3))
        correlation = dot / np.sqrt(np.maximum(energy * strength, 1))
        opacity = dot[i] / max(energy[i], 1)
        if not (.30 <= opacity <= .75 and strength[i] >= 3 * self.counts[i] * 6**2
                and correlation[i] >= .88 and correlation[i] - np.max(np.delete(correlation, i)) >= .15):
            return False
        # One opacity and one background must also explain the original
        # colours. Reject visible occlusion or a spatially varying overlay.
        mask = self.masks[i]
        background = sample[mask] - opacity * self.grids[i][mask]
        return bool(np.square(background - background.mean(axis=0)).mean() <= 10**2)

    def confirms_colour(self, crop, asset, competitor, *, interior_confirmed=False):
        """Corroborate the caller's leading artwork without assigning an ID."""
        if asset not in self.by_asset or competitor not in self.by_asset or asset == competitor:
            return False
        i = self.by_asset[asset]
        if crop.shape != self[i][1].shape:
            return False
        if self.counts[i] < 32:
            return False
        sample = _colour_grid(crop)
        # Keep both tests. Chroma rejects differently tinted copies of the
        # same outline. Absolute BGR error rejects dim or obscured artwork.
        delta, rgb = self._colour_errors(sample)
        light = delta.mean(axis=3)
        delta -= light[..., None]
        error = np.sqrt(np.square(delta).sum(axis=(1, 2, 3)) / np.maximum(self.energy, 1))
        colour_gap = np.min(np.delete(error, i)) - error[i]
        rgb_gap = np.min(np.delete(rgb, i)) - rgb[i]
        chromatic = (self.energy[i] >= 3 * self.counts[i] * 16**2 and error[i] <= .30
                     and colour_gap >= .15 and rgb[i] <= 16 and rgb_gap >= 5)
        if not chromatic:
            # Some badges differ mainly in the brightness of their base.
            # Require an independent interior match and an almost exact
            # tonal pattern, with the same winner in all three metrics.
            if not (interior_confirmed and error[i] <= .10 and colour_gap > 0 and rgb[i] <= 5 and rgb_gap >= 10):
                return False
            levels = np.sqrt(np.square(light).sum(axis=(1, 2)) / np.maximum(self.counts, 1))
            if np.min(np.delete(levels, i)) < max(2 * levels[i], levels[i] + 5):
                return False
        return True

    def is_transition(self, crop, asset):
        """Veto a two-icon blend before the caller narrows the candidate set."""
        siblings = sorted(self.siblings.get(asset, ()))
        if len(siblings) < 2:
            return False
        mask = self.masks[self.by_asset[asset]]
        reference = self.grids[[self.by_asset[k] for k in siblings]][:, mask].astype(np.float64)
        observed = _colour_grid(crop)[mask].astype(np.float64)
        # A uniform background contributes an unknown offset per channel.
        reference -= reference.mean(axis=1, keepdims=True)
        observed -= observed.mean(axis=0, keepdims=True)
        if _better_blend(reference, observed):
            return True
        # Brightness changes can hide a colour transition on a translucent rail.
        return _better_blend(reference - reference.mean(axis=2, keepdims=True),
                             observed - observed.mean(axis=1, keepdims=True))


def _better_blend(reference, observed):
    """Fit two partial opacities by least squares and compare to the best single icon."""
    library = reference.reshape(len(reference), -1)
    target = observed.ravel()
    gram = library @ library.T
    norm = gram.diagonal()
    dot = library @ target
    energy = target @ target
    single = energy - np.max(dot**2 / np.maximum(norm, 1))
    i, j = np.triu_indices(len(library), 1)
    cross = gram[i, j]
    determinant = np.maximum(norm[i] * norm[j] - cross**2, 1)
    a = (dot[i] * norm[j] - dot[j] * cross) / determinant
    b = (dot[j] * norm[i] - dot[i] * cross) / determinant
    opacity = a + b
    mixed = energy - a * dot[i] - b * dot[j]
    # Both components must be visible. Ignore small improvements due to
    # interpolation, and reject only a close fit to the observed pixels.
    return bool(np.any((opacity >= .22) & (opacity <= 1.08) & (np.minimum(a, b) >= .1 * opacity)
                       & (mixed < min(single / 2, 6**2 * target.size))))


def icon_templates(directory, sizes):
    """Reuse the same resized pixels and eroded masks in loose and compact packages."""
    rows = {size: [] for size in sizes}
    for path in sorted((directory / 'official-art').glob('*.webp')):
        pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError('Live item source must contain transparent art')
        for size, entries in rows.items():
            image = cv2.resize(pixels, (size, size), interpolation=cv2.INTER_AREA)
            mask = cv2.erode((image[:, :, 3] > 180).astype(np.uint8), np.ones((3, 3), np.uint8))
            if mask.sum() >= 20:
                entries.append((path.stem, image[:, :, :3], mask))
    bank = directory / 'hud.library'
    if bank.is_file():
        try:
            with zipfile.ZipFile(bank) as archive:
                _append_compact_templates(rows, archive)
        except (zipfile.BadZipFile, KeyError) as error:
            raise ValueError('Invalid item template archive') from error
    return {size: IconTemplates(entries) for size, entries in rows.items()}


def _append_compact_templates(rows, archive):
    order = json.loads(archive.read('order.json'))
    if (not isinstance(order, list) or not order or not all(isinstance(k, str) and k for k in order)
            or len(set(order)) != len(order)):
        raise ValueError('Invalid item template index')
    for size, entries in rows.items():
        raw = {row[0] for row in entries}
        for key in order:
            if key in raw:
                continue
            data = archive.read(f'{size}/{key}')
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (size, size, 4):
                raise ValueError('Invalid item template')
            mask = image[:, :, 3] // 255  # Already eroded in the compact package.
            if mask.sum() >= 20:
                entries.append((key, image[:, :, :3], mask))
        entries.sort(key=lambda row: (row[0] + '.webp').casefold())
