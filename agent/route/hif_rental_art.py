"""Recover a partly occluded Step 2 support illustration, without reading any controls."""

from __future__ import annotations

import re

import cv2
import numpy as np

from agent.production.vision import support_bank

# Smallest supported full bank. Never search just the current model's allowed subset.
_MIN_BANK = 215
_WIDTHS = (205, 211, 217)
_MIN_SCORE, _MIN_MARGIN = support_bank.ART_MIN, .10
_CARD = re.compile(r's_card-[123]-[0-9]{4}')


def _normalize(rows):
    rows = rows.reshape(len(rows), -1).astype(np.float32)
    rows -= rows.mean(axis=1, keepdims=True)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-6)


def _match(image, x, y, gallery, *, rental=False):
    keys, matrix, index = gallery
    if (len(keys) < _MIN_BANK or len(keys) != len(index) or set(keys) != set(index)
            or matrix.shape != (len(keys), 1280) or not np.isfinite(matrix).all()):
        return None
    ids = [index[key]['id'] for key in keys]
    if len(set(ids)) != len(keys) or not all(_CARD.fullmatch(sid) for sid in ids):
        return None

    # The native 64x20 vector describes the top .275 of a tile width. Omit the
    # outer columns and top strip where the rental badge or frame can appear.
    refs = matrix.reshape(len(keys), 20, 64)[:, 7:, 10:54]
    positions, patches = [], []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Only the equipped sixth position has a rental ribbon. It overlaps
    # the top-right of the search strip and can bias the width estimate.
    # Mask the same pixels in every candidate, including competing IDs.
    skip = 3 if rental else 0

    def visible(rows):
        if not skip:
            return rows
        left = rows[:, :, :22].reshape(len(rows), -1)
        right = rows[:, skip:, 22:].reshape(len(rows), -1)
        return np.concatenate((left, right), axis=1)

    def add(width, left, top):
        height = round(width * 118 / 211)
        if abs(left-x) > 12 or abs(top-y) > 18 or left < 0 or top < 0 or left+width > 720 or top+height > 1280:
            return
        if x == 44 and (top < 555 or top+height > 990):
            return
        strip = gray[top:top+int(width*.275), left:left+width]
        patch = cv2.resize(strip, (64, 20), interpolation=cv2.INTER_AREA)
        positions.append((left, top, width, height))
        patches.append(patch[7:, 10:54])

    for width in _WIDTHS:
        for left in range(x-12, x+13, 3):
            for top in range(y-18, y+19, 3):
                add(width, left, top)
    if not patches:
        return None
    library = _normalize(visible(refs))
    scores = library @ _normalize(visible(np.stack(patches))).T
    # Each competing ID gets its own best position. Comparing at the winner's
    # position alone overstates the margin when several tiles fit nearby.
    best = scores.max(axis=1)
    i = int(best.argmax())
    # Refine the centre and width before inferring a level ROI. A one-pixel
    # vertical miss can otherwise favour a wider tile and displace the digits.
    # The coarse grid only nominates a card. Test score AND margin on the
    # refined grid, keeping that original identity against every competitor.
    n = len(positions)
    for width in _WIDTHS:
        anchors = [j for j, r in enumerate(positions[:n]) if r[2] == width]
        if not anchors:
            continue
        left, top, _, _ = positions[max(anchors, key=scores[i].__getitem__)]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    add(width, left+dx, top+dy)
    if len(positions) > n:
        scores = np.hstack((scores, library @ _normalize(visible(np.stack(patches[n:]))).T))
    best = scores.max(axis=1)
    score = float(best[i])
    margin = score - float(np.max(np.delete(best, i)))
    if score < _MIN_SCORE or margin < _MIN_MARGIN:
        return None
    j = int(scores[i].argmax())
    if visible(patches[j][None]).std() < 6.:
        return None
    for top, part in ((0, slice(None, 22)), (skip, slice(22, None))):
        pair = np.stack((refs[i, top:, part], patches[j][top:, part]))
        a, b = _normalize(pair)
        if float(a @ b) < .70:
            return None
    return index[keys[i]], positions[j], round(score, 3), round(margin, 3)


def visible_art(image, x, y, gallery, *, rental=False):
    """Recheck a visible 211px support tile against its own full source bank."""
    from agent.production.vision import support_screens as screens

    if (not isinstance(image, np.ndarray) or image.shape != (1280, 720, 3)
            or image.dtype != np.uint8):
        return None
    match = _match(image, x, y, gallery, rental=rental)
    if match is None:
        return None
    meta, rect, score, margin = match
    attr = screens.TYPE_ATTR.get(meta['type'])
    left, top, width, _ = rect
    icon = screens._attr_icon(image, left + round(192*width/211) - 192, top + round(89*width/211) - 89)
    if not attr or icon not in (None, attr):
        return None
    return meta, rect, score, margin, attr, icon


def _registered(old, new):
    # The label and the breakthrough marks have different offsets. Keep them
    # only when their sampling regions still coincide with the original read.
    if not isinstance(old, (list, tuple)) or len(old) != 4 or tuple(old[2:]) != (211, 118):
        return False
    left, top, width, _ = new
    return (abs(old[0] - left) <= 2 and abs(old[0] + 136 - left - round(136*width/211)) <= 2
            and abs(old[1] + 95 - top - round(95*width/211)) <= 2)


def recover_tile(image, observed, x, y):
    """Return new visual evidence for one nominal slot, or None on ambiguity.

    The caller still verifies levels, the offer, repeat frames and the final
    slot. No previous identity or attribute may be silently replaced here.
    """
    from agent.production.vision import support as vision_support
    from agent.production.vision import support_screens as vision_support_screens

    if (not isinstance(image, np.ndarray) or image.shape != (1280, 720, 3) or image.dtype != np.uint8
            or type(x) is not int or type(y) is not int or observed is not None and not isinstance(observed, dict)):
        return None
    previous = observed if observed is not None else {}
    try:
        screens = vision_support_screens
        if ((x, y) not in (*screens.STEP2_TILES, screens.STEP2_RENTAL)
                and not (x == 44 and 555 <= y <= 872)):
            return None
        found = visible_art(image, x, y, vision_support._library(), rental=(x, y) == screens.STEP2_RENTAL)
        if found is None:
            return None
        meta, rect, score, margin, attr, icon = found
        left, top, width, height = rect
        facts = dict(support_card_id=meta['id'], name=meta['name'], type=meta['type'], attr=attr)
        if (any(previous.get(k) not in (None, v) for k, v in facts.items())
                or previous.get('attr_icon') not in (None, attr)):
            return None
        keep = _registered(previous.get('rect'), rect)
        return dict(**facts, rarity=meta.get('rarity'), attr_icon=icon or previous.get('attr_icon'),
                    level=previous.get('level') if keep else None, breaks=previous.get('breaks') if keep else None,
                    score=score, margin=margin, rect=list(rect), center=[left+width//2, top+height//2],
                    art_recovered=True)
    except (AttributeError, ImportError, LookupError, OSError, TypeError, ValueError, cv2.error):
        return None
