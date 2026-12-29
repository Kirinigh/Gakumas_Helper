"""Verify a slightly displaced Step 3 skill icon against the full rendered gallery.

This is a same-frame observation, not a lookup by expected card or saved set.
It never selects a memory or authorizes Next by itself.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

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


def detail_pattern(icons, crop, read, overview_asset):
    """Recheck the fixed, unbadged detail crop independently of the overview position."""
    if (read.get('known') is not False or read.get('method') != 'render'
            or not overview_asset or read.get('asset') != overview_asset
            or crop.shape != (148, 148, 3) or crop.dtype != np.uint8
            or cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < icons.MIN_STD):
        return False
    gallery = _gallery(icons)
    if gallery is None:
        return False
    sample = icons._lab(crop, icons.ICON)[gallery[3]]
    return _pattern_match(sample[None], gallery, read) is not None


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
