"""Verify a slightly displaced Step 3 skill icon against the full rendered gallery.

This is a same-frame observation, not a lookup by expected card or saved set.
It never selects a memory or authorizes Next by itself.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .hif_memory_art import for_gallery

_RADIUS = 4  # 720 x 1280 client pixels. Stay on the same 87 px skill tile.
_OFFSETS = sorted(((x, y) for y in range(-_RADIUS, _RADIUS + 1)
                   for x in range(-_RADIUS, _RADIUS + 1)), key=lambda pos: pos[0]**2 + pos[1]**2)
_CLOSE_DISTANCE, _CLOSE_GAP = 10., 3.
_MIN_TEXTURE, _MIN_CORRELATION, _CORRELATION_GAP = 8., .85, .25


def _winner(views, keys, features, limit, margin, *, required_ref=None):
    """Each competing skill gets its best artwork AND position, including the original.

    For Lab pixels, sum(L1) / (sqrt(3) * pixels) bounds the mean Euclidean
    distance from below. Discard only pairs guaranteed too far away to win
    or compromise the margin. Apply the original metric to all remaining pairs.
    """
    bound = float((limit + margin + .01) * math.sqrt(3) * views.shape[1])
    pairs = cv2.BFMatcher(cv2.NORM_L1).radiusMatch(
        views.reshape(len(views), -1), features.reshape(len(features), -1), bound)
    positions = np.asarray([m.queryIdx for group in pairs for m in group], dtype=np.intp)
    if not len(positions):
        return None
    refs = np.asarray([m.trainIdx for group in pairs for m in group], dtype=np.intp)
    best = np.full(len(keys), np.inf, dtype=np.float32)
    winner, position, score = None, None, math.inf
    for i in range(0, len(refs), 512):
        batch = slice(i, i+512)
        delta = features[refs[batch]] - views[positions[batch]]
        distances = np.linalg.norm(delta, axis=2).mean(axis=1)
        np.minimum.at(best, refs[batch], distances)
        j = int(distances.argmin())
        if distances[j] < score:
            winner, position, score = int(refs[i+j]), int(positions[i+j]), float(distances[j])
    if winner is None or score > limit or (required_ref is not None and winner != required_ref):
        return None
    key = keys[winner]
    others = np.asarray(keys) != key
    if not key or not others.any() or float(best[others].min()) - score < margin:
        return None
    return key, position


def _lightness(pixels):
    """Remove mean brightness, preserving the spatial pattern inside the badge-free mask."""
    light = pixels[..., 0]
    centered = light - light.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    return centered / np.maximum(norm, 1.)[:, None], norm / math.sqrt(light.shape[1])


def _pattern_match(views, gallery, row):
    """A pale illustration needs independent contrast and colour winners at the same offset."""
    names, keys, features, _ = gallery
    if not (row.get('asset') and 0 <= row['score'] <= _CLOSE_DISTANCE and row['margin'] >= _CLOSE_GAP):
        return None
    samples, sample_std = _lightness(views)
    library, library_std = _lightness(features)
    # Include every variant at every offset here, even those far away in Lab.
    scores = samples @ library.T
    position, ref = np.unravel_index(scores.argmax(), scores.shape)
    key = keys[ref]
    others = np.asarray(keys) != key
    best = float(scores[position, ref])
    if (key != row['card'] or names[ref] != row['asset'] or not others.any()
            or min(sample_std[position], library_std[ref]) < _MIN_TEXTURE
            or best < _MIN_CORRELATION or best - float(scores[:, others].max()) < _CORRELATION_GAP):
        return None
    match = _winner(views, keys, features, _CLOSE_DISTANCE, _CLOSE_GAP, required_ref=ref)
    return match if match == (key, position) else None


def _gallery(icons):
    gallery = icons._render_index()
    if gallery is None:
        return None
    names, keys, features, mask = gallery
    if (len(keys) < 2 or len(names) != len(keys) or mask.shape != (icons.ICON, icons.ICON)
            or mask.dtype != np.bool_ or not mask.any() or features.shape != (len(keys), int(mask.sum()), 3)
            or features.dtype != np.float32 or not np.isfinite(features).all()):
        return None
    return gallery


def detail_known(icons, crop, read):
    """A missing true family can create a spurious lead on the detail page too."""
    if not read.get('known'):
        return False
    if read.get('method') != 'render':
        return True
    index = for_gallery(_gallery(icons))
    if index is None:
        return True
    pixels = icons._lab(crop, icons.ICON)
    return index.agrees(iter([pixels]), read['card'], icons.THRESHOLDS['render'][0])


def detail_pattern(icons, crop, read, overview_asset, overview_tile=None):
    """The caller already verified the exact printed name and absence of a badge."""
    if (read.get('known') is not False or read.get('method') != 'render' or not read.get('asset')
            or crop.shape != (148, 148, 3) or crop.dtype != np.uint8
            or cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < icons.MIN_STD):
        return False
    gallery = _gallery(icons)
    if gallery is None:
        return False
    pixels = icons._lab(crop, icons.ICON)
    index = for_gallery(gallery)
    card = read.get('card')
    variant = index.variant(pixels, card) if index is not None else None
    small = observed = None
    if index is not None and overview_tile is not None:
        if overview_tile.shape != (87, 87, 3) or overview_tile.dtype != np.uint8:
            return False
        small = icons._lab(overview_tile, icons.ICON)
        observed = index.variant(small, card)
    same = (read['asset'] == overview_asset and variant in (None, overview_asset)
            and observed in (None, overview_asset))
    if same and _pattern_match(pixels[None, gallery[3]], gallery, read) is not None:
        return True
    if index is None:
        return False
    hit = index.identify(pixels[None])
    if not hit or hit.card != card:
        return False
    if same and hit.asset == overview_asset:
        return True
    # Some costumes differ only outside the central strokes. Compare both
    # full galleries and both palette votes without relying on a nearest name.
    if not variant or hit.asset not in (None, variant) or observed != variant:
        return False
    other = index.identify(small[None])
    return bool(other and other.card == card and other.asset in (None, variant))


def observe(image, raw, icons):
    """Read one slot without changing the shared gallery reader or its thresholds."""
    row = raw
    if not raw.get('known') and not raw.get('empty') and not raw.get('plan_mismatch'):
        row = realign(image, raw, icons) or raw
    if (row.get('empty') or row.get('plan_mismatch') or not row.get('card') or not row.get('asset')
            or row.get('method') != 'render' or type(row.get('slot')) is not int or row['slot'] not in range(4)
            or not isinstance(image, np.ndarray) or image.shape != (1280, 720, 3) or image.dtype != np.uint8):
        return row
    try:
        left, top, right, bottom = icons.STEP3_ICONS[row['slot']]
        if ((right-left, bottom-top) != (87, 87) or left < _RADIUS or top < _RADIUS
                or right+_RADIUS > 720 or bottom+_RADIUS > 1280):
            return row
        if icons._plan_mismatch(image, (left, top, right, bottom)):
            return dict(row, plan_mismatch=True, known=False)
        index = for_gallery(_gallery(icons))
        if index is None:
            return row
        limit, margin = icons.THRESHOLDS['render']

        def tile(dx, dy):
            return image[top+dy:bottom+dy, left+dx:right+dx]

        def views():
            if row.get('realigned'):
                yield icons._lab(tile(row['dx'], row['dy']), icons.ICON)
            for dx, dy in _OFFSETS:
                yield icons._lab(tile(dx, dy), icons.ICON)

        if row.get('known'):
            return row if index.agrees(views(), row['card'], limit) else dict(row, known=False)
        samples = np.stack(list(views()))
        match = index.identify(samples)
        if match is None or (row['card'] != match.card and row['margin'] >= margin):
            return row
        dx, dy = _OFFSETS[match.position]
        if icons._plan_mismatch(image, (left+dx, top+dy, right+dx, bottom+dy)):
            return dict(row, plan_mismatch=True, known=False)
        crop = tile(dx, dy)
        if icons._contrast(crop) < icons.EMPTY_STD:
            return row
        fresh = icons.read_icon(crop)
        if fresh.get('method') != 'render' or fresh.get('card') != match.card:
            return row
        name = match.asset if match.asset == fresh.get('asset') else None
        return dict(fresh, asset=name, known=True, slot=row['slot'], realigned=True, dx=dx, dy=dy)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OSError, cv2.error):
        return row


def realign(image, row, icons):
    """Only a genuinely unreadable rendered tile may be rechecked. Never erase a conflict."""
    if (row.get('known') is not False or row.get('method') != 'render'
            or row.get('empty') or row.get('plan_mismatch') or not row.get('card')
            or type(row.get('slot')) is not int or row['slot'] not in range(4)
            or not isinstance(image, np.ndarray) or image.shape != (1280, 720, 3)
            or image.dtype != np.uint8):
        return None
    try:
        left, top, right, bottom = icons.STEP3_ICONS[row['slot']]
        if ((right-left, bottom-top) != (87, 87) or left < _RADIUS or top < _RADIUS
                or right+_RADIUS > 720 or bottom+_RADIUS > 1280):
            return None
        gallery = _gallery(icons)
        if gallery is None:
            return None
        _, keys, features, mask = gallery
        limit, margin = icons.THRESHOLDS['render']
        views = []
        for dx, dy in _OFFSETS:
            crop = image[top+dy:bottom+dy, left+dx:right+dx]
            views.append(icons._lab(crop, icons.ICON)[mask])
        samples = np.stack(views)
        # Try the tighter colour radius first when the strokes are distinctive.
        # Otherwise keep the original full-distance search and its normal margin.
        pattern = _pattern_match(samples, gallery, row)
        match = pattern or _winner(samples, keys, features, limit, margin)
        if match is None:
            return None
        key, index = match
        dx, dy = _OFFSETS[index]
        if not (dx or dy or pattern) or (row['card'] != key and (row.get('margin') or 0) >= margin):
            return None
        corrected = (left+dx, top+dy, right+dx, bottom+dy)
        if icons._plan_mismatch(image, corrected):
            return dict(row, plan_mismatch=True)
        crop = image[top+dy:bottom+dy, left+dx:right+dx]
        if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < icons.EMPTY_STD:
            return None
        actual = icons.read_icon(crop)
        if actual.get('card') != key or actual.get('method') != 'render':
            return None
        if pattern:
            if not (actual.get('asset') == row['asset'] and 0 <= actual['score'] <= _CLOSE_DISTANCE
                    and actual['margin'] >= _CLOSE_GAP):
                return None
        elif not actual.get('known'):
            return None
        # A centered pattern match also requires fresh details instead of the saved inventory.
        return dict(actual, known=True, slot=row['slot'], realigned=True, dx=dx, dy=dy)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OSError, cv2.error):
        return None
