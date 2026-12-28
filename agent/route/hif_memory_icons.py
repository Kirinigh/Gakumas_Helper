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


def _winner(views, keys, features, limit, margin):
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
    if winner is None or score > limit:
        return None
    key = keys[winner]
    others = np.asarray(keys) != key
    if not key or not others.any() or float(best[others].min()) - score < margin:
        return None
    return key, position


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
        gallery = icons._render_index()
        if gallery is None:
            return None
        _, keys, features, mask = gallery
        if (len(keys) < 2 or mask.shape != (icons.ICON, icons.ICON) or mask.dtype != np.bool_
                or not mask.any() or features.shape != (len(keys), int(mask.sum()), 3)
                or features.dtype != np.float32 or not np.isfinite(features).all()):
            return None
        limit, margin = icons.THRESHOLDS['render']
        views = []
        for dx, dy in _OFFSETS:
            crop = image[top+dy:bottom+dy, left+dx:right+dx]
            views.append(icons._lab(cv2.resize(crop, mask.shape, interpolation=cv2.INTER_AREA))[mask])
        match = _winner(np.stack(views), keys, features, limit, margin)
        if match is None:
            return None
        key, index = match
        dx, dy = _OFFSETS[index]
        if not (dx or dy) or (row['card'] != key and (row.get('margin') or 0) >= margin):
            return None
        corrected = (left+dx, top+dy, right+dx, bottom+dy)
        if icons._plan_mismatch(image, corrected):
            return dict(row, plan_mismatch=True)
        crop = image[top+dy:bottom+dy, left+dx:right+dx]
        if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < icons.EMPTY_STD:
            return None
        actual = icons.read_icon(crop)
        if not actual.get('known') or actual.get('card') != key or actual.get('method') != 'render':
            return None
        return dict(actual, slot=row['slot'], realigned=True, dx=dx, dy=dy)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OSError, cv2.error):
        return None
