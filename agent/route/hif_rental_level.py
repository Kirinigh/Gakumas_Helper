"""A second, read-only check of the level label on a located support card.

Hiro's normal two-vote read can abstain when the white stroke is below 235
and the optional third engine is absent. Verify the glyphs with the bundled
numeric font and require independent OCR on the same tile. No target, cap,
previous board, or player information is an input to this decision.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import cv2
import numpy as np

_CONFLICTS = frozenset({'attribute_conflict', 'breaks_conflict', 'shape_conflict', 'ocr_conflict', 'art_conflict'})
LEVEL_CHECKS = _CONFLICTS | frozenset({
    'bad_tile', 'bad_geometry', 'bad_label_rect', 'attribute_missing', 'breaks_uncertain',
    'outline_uncertain', 'ocr_uncertain', 'font_ocr', 'outline_ocr', 'reader_error',
    'own_art_uncertain', 'own_markers', 'own_outline_ocr',
})


def _canonical(image, rect):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (1280, 720, 3)
            or not isinstance(rect, (tuple, list)) or len(rect) != 4 or any(type(v) is not int for v in rect)):
        return None
    x, y, w, h = rect
    if (w not in (205, 211, 217) or h != round(118*w/211)
            or x < 0 or y < 0 or x+w > 720 or y+h > 1280):
        return None
    card = image[y:y+h, x:x+w]
    return cv2.resize(card, (211, 118), interpolation=cv2.INTER_LINEAR) if w != 211 else card


def _badges(card, screens):
    """Require the four icons to be well away from Hiro's light/dark boundary."""
    rank = screens._breaks(card, 0, 0)
    if type(rank) is not int or not 0 <= rank <= 4:
        return None
    for i in range(4):
        x = screens.BREAK_X0 + i*screens.BREAK_DX
        y, r = screens.BREAK_Y, screens.BREAK_R
        hsv = cv2.cvtColor(card[y-r-2:y+r+2, x-r-2:x+r+2], cv2.COLOR_BGR2HSV)
        # A flat highlight / empty strip is not four lit / unlit markers.
        if np.ptp(hsv[..., 2]) < 24:
            return None
        bright = (hsv[..., 2] >= 215) & (hsv[..., 1] <= 70)
        share = float(bright[2:-2, 2:-2].mean())
        if (i < rank and share < .52) or (i >= rank and share > .25):
            return None
    return rank


def _number(card, box):
    """Reject clipped, incomplete or uncertain digits, including isolated single digits."""
    from agent.production.vision import digits

    x1, y1, x2, y2 = box
    crop = card[y1:y2, x1:x2]
    peak = float(np.percentile(crop.min(axis=2), 99))
    if peak < 190:
        return None
    # Normalize brightness for shape comparison only. The OCR sees the original exposure.
    adjusted = cv2.convertScaleAbs(card, alpha=255 / peak)
    text, unsure, info = digits._read_glyphs(adjusted, box)
    if (unsure or not info or info['occluded'] or info['glyphs'] != 2
            or not re.fullmatch('[1-5][0-9]|60', text)):
        return None
    left, top, right, bottom = info['span']
    if not (0 < left < 18 and 29 <= right <= 50 and 15 <= bottom-top <= 27 and 83 <= (top+bottom)/2 <= 96):
        return None
    return text


def _split_pair(rows, text, width):
    """Two glyph fragments on the same line can veto a read, never supply it."""
    if len(rows) != 2:
        return False
    left, right = sorted(rows, key=lambda row: row[2][0])
    if max(left[2][1], right[2][1]) >= min(left[2][3], right[2][3]):
        return False
    remaining = list(text)
    for index, (raw, score, (x, _, end, _)) in enumerate((left, right)):
        value = unicodedata.normalize('NFKC', raw).strip()
        if len(value) != 1 or not 0 <= score <= 1. or (x + end >= width) != bool(index):
            return False
        if value in remaining:
            if score >= .90 and value != text[index]:
                return False
            remaining.remove(value)
        elif not value.isalpha() or score >= .90:
            return False
    return len(remaining) < len(text)


def _font_check(card, box, text, *, anchor=None):
    from agent.production.vision import ocr

    x1, y1, x2, y2 = box
    crop = card[y1:y2, x1:x2]
    # Recheck the same two views used by the normal reader. If either reports
    # conflicting digits we cannot distinguish a bad crop from a different card.
    accepted = split = False
    for binary in (False, True):
        if binary and not (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) > 235).any():
            continue
        pixels = ocr.digits_image(crop, white_min=235) if binary else crop
        if not binary and anchor is not None:
            boxes = ocr.ocr_boxes(pixels, scale=4, languages=('en-US',))
            if len(boxes) > 1:
                if not _split_pair(boxes, text, crop.shape[1]):
                    return 'ocr_conflict'
                split = True
                continue
            rows = [(raw, score) for raw, score, _ in boxes]
        else:
            rows = ocr.ocr(pixels, scale=3 if binary else 4, languages=('en-US',))
        if not rows:
            continue
        if len(rows) != 1:
            return 'ocr_conflict'
        raw, score = rows[0]
        value = unicodedata.normalize('NFKC', raw).strip()
        if split:
            # The narrow binary crop can only contradict the proposed digits.
            # Require both whole-label views to read them without punctuation.
            if not .90 <= score <= 1. or value not in (text, text + '.'):
                return 'ocr_conflict'
            native, original = anchor
            label = _outline(card)
            if label is None or label[0] != text or _number(native, box) != text:
                return 'shape_conflict'
            if _view_check(label):
                return 'ocr_conflict'
            if (not all(np.array_equal(a, b) for a, b in zip(label[1:], original[1:], strict=True))
                    and _view_check(original)):
                return 'ocr_conflict'
            return None
        # Binarization can leave a speck after two complete digits. It gets
        # no vote. Require the strong original read and a separate contour
        # match on this card, without deleting punctuation from other text.
        if binary and accepted and 0 <= score < .90 and value == text + '.':
            label = _outline(card)
            if label is not None and label[0] == text:
                continue
        if not 0 <= score <= 1. or value != text:
            return 'ocr_conflict'
        accepted |= score >= .90
    if split:
        return 'ocr_conflict'
    return None if accepted else 'ocr_uncertain'


@lru_cache(maxsize=2)
def _outline_bank(templates):
    """Light interior and a local one-pixel shadow, generated from the installed digit font."""
    glyphs = templates()
    if not all(ch in glyphs for ch in '0123456789'):
        return ()
    bank = []
    for char in '0123456789':
        source = glyphs[char].astype(np.float32)
        sizes = []
        for h in range(18, 27):
            w = round(source.shape[1] * h / source.shape[0])
            glyph = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
            padded = np.pad(glyph, 2)
            rim = cv2.dilate(padded, np.ones((3, 3), np.uint8)) - padded
            if not (glyph.max() > .85 and rim.sum() > 0):
                return ()
            sizes.append((padded / padded.sum() - rim / rim.sum(), padded > .65, rim > .40))
        bank.append((char, sizes))
    return bank


def _locate(mask, bank, x0, x1):
    """All ten digits compete at every scale. Never consult a desired or permitted level."""
    roi = mask[69:116, x0:x1]
    scores = []
    for char, sizes in bank:
        best = None
        for kernel, core, rim in sizes:
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(roi, kernel, cv2.TM_CCOEFF_NORMED))
            if best is None or score > best[0]:
                best = (score, char, x+x0, y+69, core, rim)
        scores.append(best)
    scores.sort(key=lambda row: row[0], reverse=True)
    score, char, x, y, core, rim = scores[0]
    if score < .52 or score - scores[1][0] < .09:
        return None
    h, w = core.shape
    # A partly covered first digit can still win a correlation search. Check
    # both halves of both axes, not just the visible part of its outline.
    observed = mask[y:y+h, x:x+w]
    for axis in (0, 1):
        for side, stroke, edge in zip(*(np.array_split(part, 2, axis) for part in (observed, core, rim))):
            if not stroke.any() or not edge.any() or side[stroke].mean() - side[edge].mean() < .50*255:
                return None
    return char, x+2, y+2, w-4, h-4


def _outline(card):
    """Locate both complete numerals even when their shadow is too light for a dark-ring test."""
    from agent.production.vision import digits as vision_digits

    white = card.min(axis=2).astype(np.float32)
    peak = float(np.percentile(white[77:108, 3:46], 98))
    if peak < 190:
        return None
    bank = _outline_bank(vision_digits._templates)
    if not bank:
        return None
    clean = np.clip((white - peak + 25) * (255/25), 0, 255)
    left = _locate(clean, bank, 0, 29)
    right = _locate(clean, bank, 17, 49)
    if left is None or right is None:
        return None
    a, x, y, w, h = left
    b, xx, yy, ww, hh = right
    if (abs(h-hh) > 2 or abs(y-yy) > 2 or abs(y+h-yy-hh) > 2
            or not 0 <= xx-x-w <= 8 or not 15 <= xx+ww/2-x-w/2 <= 23):
        return None
    # Preserve the entire glyph pair. The old fixed ROI can cut off the
    # bottom of the digits and include the preceding "Lv" label instead.
    top, bottom = min(y, yy)-3, max(y+h, yy+hh)+3
    start, end = max(0, x-3), xx+ww+3

    # Keep both digits away from the detector boundary without importing
    # neighbouring letters or icons. The unfiltered crop needs more context.
    original = cv2.copyMakeBorder(card[top:bottom, start:end], 6, 6, 6, 6, cv2.BORDER_REPLICATE)
    separated = cv2.copyMakeBorder(clean[top:bottom, start:end].astype(np.uint8), 4, 4, 4, 4, cv2.BORDER_REPLICATE)
    return a+b, original, separated


def _view_check(label):
    from agent.production.vision import ocr

    text, original, separated = label
    if not re.fullmatch('[1-5][0-9]|60', text):
        return 'shape_conflict'
    uncertain = False
    # Keep the original view at a smaller scale to avoid splitting
    # a two-digit label. Never concatenate boxes, even if both are digits.
    for pixels, scale in ((original, 3), (separated, 4)):
        rows = ocr.ocr(pixels, scale=scale, languages=('en-US',))
        if not rows:
            uncertain = True
            continue
        if len(rows) != 1:
            return 'ocr_conflict'
        raw, score = rows[0]
        if unicodedata.normalize('NFKC', raw).strip() != text:
            return 'ocr_conflict'
        if not .90 <= score <= 1.:
            uncertain = True
    return 'ocr_uncertain' if uncertain else None


def _registered(screens, rect, slot):
    """The nominal panel can vote only if the printed markers overlap in both views."""
    x, y, width, _ = rect
    first = screens.BREAK_X0
    last = first + 3 * screens.BREAK_DX
    return (abs(y + round(screens.BREAK_Y*width/211) - slot[1] - screens.BREAK_Y) <= 6
            and all(abs(x + round(mark*width/211) - slot[0] - mark) <= 6 for mark in (first, last)))


def _visible_markers(card, screens):
    """All four marker locations must contain non-flat detail along both axes."""
    y, r = screens.BREAK_Y, screens.BREAK_R + 2
    for i in range(4):
        x = screens.BREAK_X0 + i*screens.BREAK_DX
        patch = cv2.cvtColor(card[y-r:y+r, x-r:x+r], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if patch.std() < 12 or any(np.abs(np.diff(patch, axis=axis)).mean() < 2.5 for axis in (0, 1)):
            return False
    return True


def _own_label(card, native, screens, tile, adjacent):
    """In a fixed own slot, prove identity and digits independently on both alignments.

    This does not establish a rank. The caller still has to verify the master
    limit for an unbroken copy and the rest of the team before using this result.
    """
    from agent.production.vision import support

    keys, vectors, index = support._library()
    if len(keys) < 2:
        return 'own_art_uncertain', None
    labels = []
    for view in (card, native):
        if not _visible_markers(view, screens):
            return 'own_markers', None
        scores = vectors @ support._vec(view[:int(211/2 * support.ART_TOP)])
        if not np.isfinite(scores).all():
            return 'own_art_uncertain', None
        i = int(scores.argmax())
        if scores[i] < .75 or scores[i] - np.partition(scores, -2)[-2] < .06:
            return 'own_art_uncertain', None
        if index[keys[i]]['id'] != tile['support_card_id']:
            return 'art_conflict', None
        label = _outline(view)
        if label is None and view is card and adjacent is not None:
            # The top artwork can move to the right while the level stays
            # fixed. Verify the art at both original positions, but let the
            # complete digit contour include the two-pixel UI border.
            if not _visible_markers(adjacent, screens) or screens._attr_icon(adjacent, 0, 0) != tile['attr']:
                return 'own_markers', None
            if _badges(adjacent, screens) not in (None, 0):
                return 'breaks_uncertain', None
            label = _outline(adjacent)
        if label is None:
            return 'outline_uncertain', None
        labels.append(label)
    if labels[0][0] != labels[1][0]:
        return 'shape_conflict', None
    for label in labels:
        if reason := _view_check(label):
            return reason, None
    return 'own_outline_ocr', labels[0][0]


def recover_level(image, tile, *, diagnostics=None, allow_unread_breaks=False) -> dict | None:
    """Read the same frame only. Optionally check the original Step 2 slot before resizing."""
    from agent.production.vision import support_screens as vision_support_screens

    from .hif_rental import _reliable

    def finish(reason, text=None):
        if diagnostics is not None:
            diagnostics['level_check'] = reason
            if reason in _CONFLICTS:
                diagnostics['conflict'] = True
        if text is not None:
            return dict(tile, level=int(text), breaks=rank, attr_icon=icon, level_recovered=True)
        return None

    if not _reliable(tile) or tile.get('level') is not None or tile.get('attr') not in ('Vo', 'Da', 'Vi', 'HP'):
        return finish('bad_tile')
    if tile.get('attr_icon') not in (None, tile['attr']):
        return finish('attribute_conflict')
    card = _canonical(image, tile.get('rect'))
    if card is None:
        return finish('bad_geometry')
    try:
        screens = vision_support_screens
        native = None
        if (rect := tile.get('label_rect')) is not None:
            native = _canonical(image, rect)
            x, y = tile['rect'][:2]
            if (native is None or tuple(rect[2:]) != (211, 118)
                    or tuple(rect[:2]) not in (*screens.STEP2_TILES, screens.STEP2_RENTAL)
                    or abs(rect[0]-x) > 12 or abs(rect[1]-y) > 18):
                return finish('bad_label_rect')
            if tuple(rect) == tuple(tile['rect']) or not _registered(screens, tile['rect'], rect):
                native = None
        views = (card,) if native is None else (card, native)
        facts = [(screens._attr_icon(view, 0, 0), _badges(view, screens)) for view in views]
        if any(value not in (None, tile['attr']) for value, _ in facts):
            return finish('attribute_conflict')
        icon = tile['attr']
        if all(value is None for value, _ in facts):
            return finish('attribute_missing')
        prior = tile.get('breaks')
        ranks = {value for _, value in facts if value is not None}
        if len(ranks) > 1 or prior is not None and (type(prior) is not int or ranks and prior not in ranks):
            return finish('breaks_conflict')
        # Require a single view proving the icon and badges together. An
        # apparent zero with no prior observation may be an obscured strip.
        rank = next(iter(ranks), None)
        if rank is None or (rank == 0 and prior is None):
            # Hiro can label a dark strip as zero. If neither alignment
            # confirms that zero, leave the rank unknown rather than using it.
            if (allow_unread_breaks is True and prior in (None, 0) and rect is not None
                    and tuple(rect[:2]) in screens.STEP2_TILES and all(value == icon for value, _ in facts)):
                if tuple(rect) == tuple(tile['rect']):
                    # Still require the match to survive a changed crop, not a duplicated vote.
                    native = _canonical(image, (x-1, y-1, 211, 118))
                    if native is None or screens._attr_icon(native, 0, 0) != icon or _badges(native, screens) not in (None, 0):
                        return finish('breaks_uncertain')
                if native is not None:
                    rank = None
                    adjacent = None
                    if x > rect[0]:
                        adjacent = _canonical(image, (rect[0]-2, rect[1]-2, 211, 118))
                    reason, text = _own_label(card, native, screens, tile, adjacent)
                    return finish(reason, text)
            return finish('breaks_uncertain')
        if (icon, rank) not in facts:
            return finish('breaks_uncertain')
        box = screens.LEVEL_BOX
        text = _number(card, box)
        if text:
            anchor = None
            if native is not None:
                original = _outline(native)
                if original is not None and original[0] != text:
                    return finish('shape_conflict')
                if original is not None and tuple(rect[:2]) in screens.STEP2_TILES:
                    anchor = native, original
            if reason := _font_check(card, box, text, anchor=anchor):
                return finish(reason)
            return finish('font_ocr', text)
        # The artwork alignment is optimized for the top illustration. A smaller
        # matched width can move a perfectly readable label outside the old crop.
        label = _outline(card)
        if native is not None:
            original = _outline(native)
            if original is not None:
                if label is not None and original[0] != label[0]:
                    return finish('shape_conflict')
                label = original
        if label is None:
            return finish('outline_uncertain')
        if reason := _view_check(label):
            return finish(reason)
        return finish('outline_ocr', label[0])
    except (AttributeError, ImportError, LookupError, OSError, TypeError, ValueError, cv2.error):
        return finish('reader_error')
