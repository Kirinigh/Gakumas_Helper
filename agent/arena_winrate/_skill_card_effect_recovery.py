"""Same-frame, error-only skill body repair; never choose text by card ID."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from collections.abc import Sequence

from .catalog import _TARGET_GROWTH_FIELD, _TARGET_GROWTH_SCOPE_ATOM, ArenaEntityCatalog, _normalise_text, _normalise_effect_text
from ._detail_text_layout import (
    NUMERIC_TOKEN_BOUNDARY,
    Box,
    Atom,
    _gaps,
    _inside_roi,
    _text_connected,
)
from ._effect_tier_evidence import _inside, _occupied, cleared_tier, _body_unchanged
from ._skill_card_title_recovery import _one_edit

# These are shared game terms, independent of the current card's allowed effects.
# Time conditions and numeric operands are deliberately not fuzzy vocabulary.
_STANCE_CLAUSES = ("強気に変更", "温存に変更", "全力に変更")
_VALUE_LABELS = (
    "元気", "集中", "好調", "絶好調", "好印象", "やる気", "全力値",
    "スコア", "スコア値増加", "消費体力減少", "好印象強化",
    "スキルカード使用数追加", "熱意追加",
)
_VALUE = re.compile(r"(?P<label>[^+\-\d%％]+)(?P<value>[+＋][0-9]+(?:[%％])?(?:[（(][0-9]+ターン[）)])?)\Z")
_DECORATION = re.compile(r"^[★☆✦◆◇・＊*+＋\s]*")
_LEADING_EFFECT_MARKER = re.compile(r"[★☆✦◆◇・]+")
_TIMED_PERCENT_LABEL = "好印象強化"
_TIMED_PERCENT_VALUE = re.compile(r"\+[0-9]+%\([0-9]+ターン\)")
_OPERAND_START = re.compile(r"^[0-9+\-−%.()×/％（）]")


def separate_source_caption(
    atoms: Sequence[Atom], title: Box, roi: Box, image, sources: tuple,
) -> str | None:
    """Keep a proven source heading from turning 元気 into the different effect 固定元気."""
    import numpy as np

    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or len(sources) != 3):
        return None
    for index, frame in enumerate(sources):
        if (not isinstance(frame, np.ndarray) or frame.shape != image.shape or frame.dtype != image.dtype
                or np.shares_memory(frame, image) or any(np.shares_memory(frame, old) for old in sources[:index])):
            return None
    lines = [text for text, _ in atoms]
    if (lines.count("固定") != 1 or lines.count("総合力") != 1
            or sum("固定" in line for line in lines) != 1 or sum("元気+" in line for line in lines) != 1):
        return None
    index = lines.index("固定")
    if (not 1 < index < len(lines) - 1 or atoms[index - 1][1] != title
            or not re.fullmatch(r"元気\+[1-9][0-9]*", lines[index + 1])):
        return None
    x, y, w, h = atoms[index][1]
    sx, sy, sw, sh = atoms[lines.index("総合力")][1]
    bx, by, bw, bh = atoms[index + 1][1]
    rx, ry, rw, rh = roi
    height, width = image.shape[:2]
    # A separate column, headed by the unchanged source score label. The
    # entire operand must lie under this title, with no adjoining fragments.
    if (min(w, h, sw, sh, bw, bh) <= 0 or not 0 <= sx <= x < x + w <= sx + sw
            or not 0 <= sy < sy + sh <= y or y - sy - sh > h or sx + sw >= rx
            or x + w + h >= rx or not y <= by < y + h or by < title[1] + title[3]
            or not rx <= title[0] <= bx < bx + bw <= min(width, rx + rw)
            or not ry <= by < by + bh <= min(height, ry + rh)):
        return None
    for i, (_, (ax, ay, aw, ah)) in enumerate(atoms):
        if i in (index, index + 1):
            continue
        if (ay < by + bh and ay + ah > by and ax < bx + bw + bh and ax + aw > bx - bh
                or ay < y + h and ay + ah > y and ax < x + w + h and ax + aw > x - h):
            return None
    margin = max(1, h // 3)
    if x < margin or y < margin or y + h + margin > height:
        return None
    caption = np.s_[y - margin:y + h + margin, x - margin:x + w + margin]
    score = np.s_[sy:sy + sh, sx:sx + sw]
    effect = np.s_[by:by + bh, bx:bx + bw]
    if any(np.ptp(image[region]) < 40 for region in (np.s_[y:y + h, x:x + w], score, effect)):
        return None
    if any(not np.array_equal(frame[caption], image[caption]) or not np.array_equal(frame[score], image[score])
           or np.count_nonzero(frame[effect] != image[effect]) < image[effect].size // 2 for frame in sources[-2:]):
        return None
    lines[index] += NUMERIC_TOKEN_BOUNDARY
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class EffectBodyRecovery:
    text: str
    reordered_indices: tuple[int, ...] = ()
    replacements: tuple[tuple[int, str, str], ...] = ()
    excluded_indices: tuple[int, ...] = ()
    deferred_indices: tuple[int, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.reordered_indices or self.replacements or self.excluded_indices or self.deferred_indices)


def superseded_effect_anchors(
    native: Sequence[Atom], derived: Sequence[Atom], title: Box, roi: Box, catalog: ArenaEntityCatalog, card_id: int,
) -> tuple[Atom, ...] | None:
    """A missing operand was supplied or one isolated competing field vanished."""
    incomplete = incomplete_timed_percent_anchor(native, derived, title, roi)
    if incomplete is not None:
        return (incomplete,)
    if not hasattr(catalog, "competing_effect_atoms"):
        return None
    return cleared_tier(native, derived, title, roi, catalog, card_id) or cleared_growth_row(
        native, derived, title, roi, catalog, card_id,
    )


def cleared_growth_row(
    native: Sequence[Atom], derived: Sequence[Atom], title: Box, roi: Box, catalog: ArenaEntityCatalog, card_id: int,
) -> tuple[Atom, ...] | None:
    """Clear only a whole, isolated duplicate missing from an aligned view."""
    if sum("増加" in text for text, _ in native) < 2 or not hasattr(catalog, "independent_growth_targets"):
        return None
    targets = catalog.independent_growth_targets(card_id)
    if not targets:
        return None

    def field(atom: Atom) -> tuple[str, str] | None:
        text, box = atom
        if not _inside(box, title, roi):
            return None
        match = _TARGET_GROWTH_FIELD.fullmatch(_normalise_effect_text(text))
        if match and match["value_label"] and re.fullmatch(r"\+[0-9]+", match["amount"]):
            for target in targets:
                if match[target]:
                    return target, match["amount"]
        return None

    missing = [(a, value) for a in native if (value := field(a)) and not _occupied(a[1], derived)]
    if len(missing) != 1:
        return None
    lost, (target, amount) = missing[0]
    _, y, _, height = lost[1]
    if any(a != lost and _inside(a[1], title, roi)
           and max(y, a[1][1]) < min(y + height, a[1][1] + a[1][3]) for a in native):
        return None
    if not _body_unchanged(native, derived, (lost,), title, roi, catalog, card_id):
        return None
    # The retained row may wrap. The lost one must have contained its own
    # target and amount in a single box, never just one end of the wrap.
    def amounts(items: Sequence[Atom]) -> list[str]:
        grouped = assemble_wrapped_target_growth(tuple(items), title, roi, separator="")
        return [v[1] for a in grouped if (v := field(a)) and v[0] == target]

    kept = amounts(derived)
    if len(kept) == 1 and kept[0] != amount and sorted(amounts(native)) == sorted([amount, *kept]):
        return (lost,)
    return None


def incomplete_timed_percent_anchor(
    native: Sequence[Atom], derived: Sequence[Atom], title: Box, roi: Box,
) -> Atom | None:
    """Find a bare native label superseded by one complete, same-position OCR field."""
    native_labels = [atom for atom in native if _TIMED_PERCENT_LABEL in _normalise_text(atom[0])]
    derived_labels = [atom for atom in derived if _TIMED_PERCENT_LABEL in _normalise_text(atom[0])]
    if len(native_labels) != 1 or len(derived_labels) != 1:
        return None
    native_label, derived_label = native_labels[0], derived_labels[0]
    if _normalise_text(native_label[0]) != _TIMED_PERCENT_LABEL:
        return None

    def in_body(box: Box) -> bool:
        return box[1] >= title[1] + title[3] and _inside_roi(box, roi)

    def overlap(a: Box, b: Box) -> bool:
        return (max(a[0], b[0]) < min(a[0] + a[2], b[0] + b[2])
                and max(a[1], b[1]) < min(a[1] + a[3], b[1] + b[3]))

    a, b = native_label[1], derived_label[1]
    if not (in_body(a) and in_body(b) and overlap(a, b)
            and abs(a[0] - b[0]) <= min(a[3], b[3]) / 2
            and abs(a[1] + a[3] / 2 - b[1] - b[3] / 2) <= min(a[3], b[3]) / 2):
        return None
    tail = _normalise_text(derived_label[0]).removeprefix(_TIMED_PERCENT_LABEL)
    if tail:
        if not _TIMED_PERCENT_VALUE.fullmatch(tail) or b[0] + b[2] <= a[0] + a[2]:
            return None
        operand_box = (a[0] + a[2], b[1], b[0] + b[2] - a[0] - a[2], b[3])
        field_atoms = (derived_label,)
    else:
        candidates = [
            (text, box) for text, box in derived
            if _TIMED_PERCENT_VALUE.fullmatch(_normalise_text(text)) and in_body(box)
            and _text_connected(b, box, title[0])
            and (
                (box[1] >= b[1] + b[3] and max(b[0], box[0]) < min(b[0] + b[2], box[0] + box[2]))
                or (
                    0 <= box[0] - b[0] - b[2] <= min(b[3], box[3]) / 2
                    and min(b[1] + b[3], box[1] + box[3]) - max(b[1], box[1]) >= min(b[3], box[3]) / 2
                )
            )
        ]
        if len(candidates) != 1:
            return None
        operand = candidates[0]
        operand_box = operand[1]
        field_atoms = (derived_label, operand)
    if any(atom not in field_atoms and overlap(atom[1], operand_box) for atom in derived):
        return None
    # Any native mark in the operand area might be an actual value or unit.
    # A close digit on either field row could extend it even without overlap.
    for text, box in native:
        if (text, box) == native_label:
            continue
        if overlap(box, operand_box):
            return None
        compact = _normalise_text(unicodedata.normalize("NFKC", text))
        unit = compact in {"ターン", "回", "倍"}
        starts_operand = unit or _OPERAND_START.match(compact.lstrip("★☆✦◆◇・＊*")) is not None
        may_be_operand = unit or any(char.isnumeric() or char in "+-−%.()×/" for char in compact)
        for field_box in (a, operand_box):
            x, y, w, h = field_box
            scale = min(h, box[3])
            if (may_be_operand and max(y, box[1]) < min(y + h, box[1] + box[3])
                    and _gaps(field_box, box)[0] <= scale):
                return None
            # The native value may wrap even when the derived engine joins
            # the whole effect into one box. Keep such a value attached to
            # its native label for the existing conflict check.
            if (starts_operand and 0 <= box[1] - y - h <= 2 * scale
                    and (max(x, box[0]) < min(x + w, box[0] + box[2]) or abs(title[0] - box[0]) <= scale)):
                return None
    return native_label


def order_next_turn_stance(atoms: tuple[Atom, ...], title: Box, roi: Box, *, spatial_rows=None) -> tuple[Atom, ...]:
    """Restore only an intact time prefix and stance on the same body line.

    The native reader sorts by the top edge, so the taller right half
    can precede its prefix even when the two baselines coincide.
    """
    prefixes = [i for i, (text, _) in enumerate(atoms) if text.strip() == "次のターン、"]
    if len(prefixes) != 1 or not (index := prefixes[0]):
        return atoms
    effect, right = atoms[index - 1]
    if effect != "温存に変更" or sum(effect in text for text, _ in atoms) != 1:
        return atoms
    if not any(box == title for _, box in atoms[:index - 1]):
        return atoms
    left = atoms[index][1]
    x, y, width, height = left
    a, b, w, h = right
    scale = min(height, h)
    if (min(width, w, scale) <= 0 or max(height, h) > 1.5 * scale
            or min(y, b) < max(roi[1], title[1] + title[3]) or abs(x - title[0]) > title[3]
            or abs(y + height / 2 - b - h / 2) > scale / 3
            or a <= x or a + w <= x + width or a - x - width > scale / 2
            or not (roi[0] <= x and a + w <= roi[0] + roi[2] and max(y + height, b + h) <= roi[1] + roi[3])):
        return atoms
    # Require a preceding connected body row. Reject a third word or
    # operand in the line, even when sorted outside the adjacent pair.
    previous = False
    for i, (text, box) in enumerate(atoms):
        if i in (index - 1, index) or not text.strip():
            continue
        u, v, dx, dy = box
        if u + dx < roi[0] or u > roi[0] + roi[2]:
            continue
        if min(v + dy, y + height, b + h) > max(v, y, b) and u + dx >= x - scale:
            return atoms
        if (i < index - 1 and v >= title[1] + title[3] and v + dy <= min(y, b)
                and sum(ch.isalpha() for ch in text) >= 2 and _inside_roi(box, roi)
                and _text_connected(box, left, title[0])):
            previous = True
    if not previous:
        return atoms
    ordered = atoms[:index - 1] + (atoms[index], atoms[index - 1]) + atoms[index + 1:]
    if x + width - a > scale / 2:
        # An icon can enlarge both OCR boxes into the same gap. For
        # overlaps beyond the simple pair, require the entire connected
        # paragraph to independently yield exactly this transposition.
        if (spatial_rows is None or x + width - a > (height + h) / 4
                or abs(y + height / 2 - b - h / 2) > 1 or h <= height or b >= y):
            return atoms
        upper = [i for i, (text, _) in enumerate(atoms) if text == "強気に変更"]
        lower = [i for i, (text, _) in enumerate(atoms) if text == "重複不可試験・ステージ中1回"]
        if len(upper) != 1 or len(lower) != 1 or not upper[0] < index - 1 < index < lower[0]:
            return atoms
        top, bottom = atoms[upper[0]][1], atoms[lower[0]][1]
        if (min(width, w, top[2]) < 4 * scale or top[0] > x + width
                or abs(bottom[0] - title[0]) > scale
                or not _inside_roi(top, roi) or not _inside_roi(bottom, roi)
                or not (0 <= b - top[1] - top[3] <= scale / 2 and 0 <= bottom[1] - b - h <= scale / 2)
                or not _text_connected(top, left, title[0]) or not _text_connected(left, bottom, title[0])):
            return atoms
        for i, (text, box) in enumerate(atoms):
            if not text.strip() or i in (upper[0], lower[0], index - 1, index):
                continue
            u, v, dx, dy = box
            if min(dx, dy) <= 0:
                return atoms
            if (u + dx <= roi[0] or u >= roi[0] + roi[2] or v + dy <= top[1] or v >= bottom[1] + bottom[3]):
                continue
            if not (text == "★" and max(dx, dy) < scale and u + dx <= top[0]
                    and top[1] <= v < v + dy <= top[1] + top[3]):
                return atoms
        proof = recover_skill_effect_body(atoms, title, roi, spatial_rows())
        if (proof.reordered_indices != (index, index - 1) or proof.replacements
                or proof.text != "\n".join(value for value, _ in ordered)):
            return atoms
    return ordered


def complete_wrapped_score(
    atoms: tuple[Atom, ...], title: Box, roi: Box, expected: tuple[str, ...],
) -> bool:
    """Check printed rows as intact atoms. Never join a split number to its neighbour."""
    titles = [i for i, (_, box) in enumerate(atoms) if box == title]
    if len(expected) != 7 or len(titles) != 1:
        return False
    groups = [[i for i, (text, _) in enumerate(atoms) if text == label] for label in expected]
    if any(len(group) != 1 for group in groups):
        return False
    indices = [group[0] for group in groups]
    if titles[0] >= indices[0] or indices != sorted(indices):
        return False
    boxes = [atoms[i][1] for i in indices]
    rx, ry, rw, rh = roi
    previous = title
    for x, y, w, h in boxes:
        if (min(h, w) <= 0 or not rx <= x < x + w <= rx + rw or not ry <= y < y + h <= ry + rh
                or not 0 <= y - previous[1] - previous[3] <= min(h, previous[3]) / 2
                or not _text_connected(previous, (x, y, w, h), title[0])):
            return False
        previous = x, y, w, h
    head, score = boxes[3:5]
    if (abs(score[0] - title[0]) > score[3] / 2 or not 0 <= head[0] - score[0] <= score[3]
            or head[0] + head[2] <= score[0] + score[2] or min(head[2], score[2]) < 4 * score[3]):
        return False
    left, top, _, height = boxes[5]
    bottom = boxes[-1][1] + boxes[-1][3]
    for index, (text, (x, y, w, h)) in enumerate(atoms):
        if index == titles[0] or index in indices or not text.strip():
            continue
        if re.search("[+＋]|消費|元気|ターン|スコア|重複不可|やる気|好印象|好調|強気|使用数|スキルカード|増加|増強|集中", text):
            return False
        if y >= bottom or y + h <= title[1] or x + w <= title[0] - title[3]:
            continue
        # A detached, non-numeric glyph at the left of the final bonus
        # cannot complete either formula. Otherwise require a clean column.
        if not (text in {"令", "中", "會"} and 0 < min(w, h) <= max(w, h) < height
                and top <= y < y + h <= top + height and x + w <= left - height / 2):
            return False
    return True


def _leading_growth_marker(atom: Atom, scope: Box) -> bool:
    text, (x, y, width, height) = atom
    sx, sy, _, sh = scope
    return bool(
        _LEADING_EFFECT_MARKER.fullmatch(text.strip()) and x < sx
        and x + width - sx <= min(sh, height) / 3
        and min(y + height, sy + sh) - max(y, sy) >= min(sh, height) / 2
    )


def touches_numeric_suffix(field: Box, fragment: Box) -> bool:
    """Can a detached box continue the right end of this numeric row?"""
    x, y, width, height = field
    a, b, _, h = fragment
    scale = min(height, h)
    overlap = min(y + height, b + h) - max(y, b)
    return scale > 0 and overlap >= 0.5 * scale and 0 <= a - x - width <= 0.75 * scale


def assemble_wrapped_target_growth(
    atoms: tuple[Atom, ...], title: Box, roi: Box, *, separator: str = "\n",
) -> tuple[Atom, ...]:
    """Bind one visible target to its own growth label in a single OCR view."""
    scopes = [i for i, (text, _) in enumerate(atoms) if _TARGET_GROWTH_SCOPE_ATOM.fullmatch(text.strip())]
    if not scopes:
        return atoms

    def in_body(box: Box) -> bool:
        return box[1] >= title[1] + title[3] and _inside_roi(box, roi)

    values: dict[int, str] = {}
    for i, (text, box) in enumerate(atoms):
        if "加" not in text or not in_body(box):
            continue
        field = _TARGET_GROWTH_FIELD.fullmatch(_normalise_effect_text(unicodedata.normalize("NFKC", text)))
        if not field or not field["value_label"] or any(field[k] for k in ("hand", "held", "all", "self", "other")):
            continue
        if re.fullmatch(r"\+[0-9]+", field["amount"]):
            values[i] = text
        elif (field["amount"] in ("", "+")
              and (i + 1 == len(atoms) or not _OPERAND_START.match(atoms[i + 1][0].strip()))):
            # A dangling label needs another observation. A number appended
            # from outside this crop must never supply its missing operand.
            values[i] = text + NUMERIC_TOKEN_BOUNDARY

    def connected(head: int, tail: int) -> bool:
        scope, value = atoms[head][1], atoms[tail][1]
        if not in_body(scope) or not _text_connected(scope, value, title[0]):
            return False
        sx, sy, sw, sh = scope
        vx, vy, vw, vh = value
        if vy >= sy + sh:
            # A return to the title indent alone cannot connect two columns.
            return max(sx, vx) < min(sx + sw, vx + vw)
        # A bullet physically to the left may sort between two words of one
        # row. Do not reorder a number, a different label or a second row.
        return (tail == head + 2 and _leading_growth_marker(atoms[head + 1], scope)
                and _text_connected(atoms[head + 1][1], scope, title[0])
                and 0 <= vx - sx - sw <= 2 * min(sh, vh)
                and min(sy + sh, vy + vh) - max(sy, vy) >= min(sh, vh) / 2)

    pairs = [(head, tail) for head in scopes for tail in values if connected(head, tail)]
    head_counts = Counter(head for head, _ in pairs)
    tail_counts = Counter(tail for _, tail in pairs)
    grouped: dict[int, int] = {}
    isolated: set[int] = set()
    for head, tail in pairs:
        if head_counts[head] != 1 or tail_counts[tail] != 1:
            continue
        scope, value = atoms[head][1], atoms[tail][1]
        sx, sy, sw, sh = scope
        vx, vy, vw, vh = value
        if vy < sy + sh:
            grouped[tail] = head
            continue
        left, right = min(sx, vx), max(sx + sw, vx + vw)
        first, last = sorted((head, tail))
        side_tokens: set[int] = set()
        single_only = False
        for i, (text, box) in enumerate(atoms):
            x, y, width, height = box
            # Keep an isolated 固, only if wholly outside the panel,
            # far from both lines and level with the amount.
            if text == "固" and head + 1 == i == tail - 1 and y < vy + vh and y + height > sy:
                if not (0 <= x and 0 < width <= height and vh / 1.5 <= height <= 1.5 * vh
                        and x + width < roi[0] and min(sx, vx) - x - width > 2 * max(sh, vh, height)
                        and abs(y - vy) <= vh / 2 and abs(y + height / 2 - vy - vh / 2) <= vh / 3):
                    break
                side_tokens.add(i)
                continue
            if i in (head, tail) or not sy <= y + height / 2 < vy + vh:
                continue
            text = text.strip()
            # Reading order can interleave background digits from either side.
            # Measure the gap to both rows and keep the digit's own boundaries.
            if re.fullmatch(r"[+＋−-]?[0-9]+", text):
                gap = max(left - x - width, x - right)
                if not (text.isdecimal() and gap > 2 * max(height, sh, vh)):
                    # For one interleaved box, check the actual operand,
                    # not the variable distance to the longer of the rows.
                    # Never move a possible suffix or choose among fragments.
                    if not first < i < last or gap < 0 or touches_numeric_suffix(value, box):
                        break
                    single_only = True
                side_tokens.add(i)
                continue
            # A leading bullet may overlap the scope's loose left edge.
            if _leading_growth_marker(atoms[i], scope):
                continue
            # Retain the existing treatment of an isolated Latin glyph at
            # the leading edge; it cannot be a continuation of the amount.
            if x + width <= sx and sy <= y and y + height <= sy + sh and re.fullmatch(r"[A-Za-z]", text):
                continue
            break
        else:
            if single_only and len(side_tokens) > 1:
                continue
            grouped[tail] = head
            isolated.update(i for i in side_tokens if first < i < last)

    if not grouped:
        return atoms
    heads = set(grouped.values())
    return tuple(
        (separator.join((atoms[grouped[i]][0], values[i])), box) if i in grouped
        else (f"{NUMERIC_TOKEN_BOUNDARY}{text}{NUMERIC_TOKEN_BOUNDARY}", box) if i in isolated
        else (text, box)
        for i, (text, box) in enumerate(atoms) if i not in heads
    )


def separate_cross_column_target_growth(atoms: tuple[Atom, ...]) -> tuple[Atom, ...]:
    """Preserve a clause boundary when reading order brings separate columns together."""
    scopes = [i for i, (text, _) in enumerate(atoms) if _TARGET_GROWTH_SCOPE_ATOM.fullmatch(text.strip())]
    if not scopes:
        return atoms

    # The catalog can cross a single numeric boundary before a short
    # postposed scope. Preserve a full break between separate columns.
    boundary = NUMERIC_TOKEN_BOUNDARY * 2
    protected: dict[int, Atom] = {}
    for index in scopes:
        text, scope = atoms[index]
        for neighbor in (index - 1, index + 1):
            if not 0 <= neighbor < len(atoms):
                continue
            candidate, box = atoms[neighbor]
            if max(scope[0], box[0]) < min(scope[0] + scope[2], box[0] + box[2]):
                continue
            gap_x, _ = _gaps(scope, box)
            scale = min(scope[3], box[3])
            overlap = min(scope[1] + scope[3], box[1] + box[3]) - max(scope[1], box[1])
            if overlap >= .5 * scale and gap_x <= 2 * scale:
                continue
            compact = _normalise_effect_text(unicodedata.normalize("NFKC", candidate))
            if neighbor < index:
                compact = compact.rstrip(NUMERIC_TOKEN_BOUNDARY)
                value = next((field for field in _TARGET_GROWTH_FIELD.finditer(compact)
                              if field.end() == len(compact)), None)
            else:
                value = _TARGET_GROWTH_FIELD.match(compact)
            if (value is None or not (value["value_label"] or not value["amount"])
                    or any(value[owner] for owner in ("hand", "held", "all", "self", "other"))):
                continue
            text = boundary + text if neighbor < index else text + boundary
        if text != atoms[index][0]:
            protected[index] = (text, scope)

    return tuple(protected.get(i, atom) for i, atom in enumerate(atoms)) if protected else atoms


def recover_overlapping_enthusiasm_operand(
    native: Sequence[Atom], derived: Sequence[Atom], title: Box, derived_title: Box,
) -> tuple[int, str] | None:
    """Reuse an intact native operand when the derived label repeats as a digit."""
    def overlaps(a: Box, b: Box) -> bool:
        return (max(a[0], b[0]) < min(a[0] + a[2], b[0] + b[2])
                and max(a[1], b[1]) < min(a[1] + a[3], b[1] + b[3]))

    if not overlaps(title, derived_title):
        return None
    fields = [(box, match[1]) for text, box in native
              if (match := re.fullmatch(r"熱意追加(\+[1-9][0-9]*)", _normalise_text(text)))
              and box[1] >= title[1] + title[3]]
    if len(fields) != 1:
        return None
    field, value = fields[0]
    x, y, width, height = field
    if height <= 0:
        return None
    # The full field must cover both pieces of the very same derived row.
    # OCR boxes can drift slightly between the two scales.
    margin = height / 4
    parts = [(index, _normalise_text(text), box) for index, (text, box) in enumerate(derived)
             if text.strip() and overlaps(field, box)]
    if len(parts) != 2:
        return None
    (head_index, label, head), (index, payload, operand) = sorted(parts, key=lambda part: part[2][0])
    if label != "熱意追加" or re.fullmatch(r"[0-9]" + re.escape(value), payload) is None:
        return None
    hx, hy, hw, hh = head
    ox, oy, ow, oh = operand
    overlap = hx + hw - ox
    glyph_width = min(ow / len(payload), hw / len(label))
    field_width_per_character = width / (len(label) + len(value))
    if (abs(hx - x) > margin or abs(ox + ow - x - width) > margin
            or not (y - margin <= min(hy, oy) and max(hy + hh, oy + oh) <= y + height + margin)
            or abs(hy + hh / 2 - oy - oh / 2) > margin
            or ox - hx < (len(label) - 1) * field_width_per_character
            or not .5 * glyph_width <= overlap <= 1.5 * glyph_width):
        return None

    # A fragment just outside the intact box may still extend the operand.
    # Require an isolated row in both views before reconciling the overlap.
    def adjacent(box: Box) -> bool:
        bx, by, bw, bh = box
        return (bx <= x + width + field_width_per_character
                and bx + bw >= x - field_width_per_character
                and by < y + height and by + bh > y)

    if (sum(adjacent(box) for text, box in native if text.strip()) != 1
            or any(adjacent(box) for i, (text, box) in enumerate(derived)
                   if text.strip() and i not in (head_index, index))):
        return None
    return index, value


def recover_wrapped_effect_decoration(
    atoms: tuple[Atom, ...], title_box: Box, search_roi: Box,
    rows: Sequence[tuple[str, Box, tuple[Atom, ...]]],
    *, background_parameter_left: int | None = None, corroborating_atoms: Sequence[Atom] = (),
) -> EffectBodyRecovery:
    """Recover the reading order of a complete field interrupted by an icon lane.

    Nothing supplies or edits an operand. Two nearby complete effect rows
    must establish the indented text column, and the continuation must return
    to the title's left margin. Unknown text and all numeric/sign/negation
    fragments remain evidence. A single ASCII digit moves out of the field
    only when the enlarged view reads the same complete field independently
    and its box does not touch either operand. The digit itself stays literal.
    """
    unchanged = EffectBodyRecovery("\n".join(text for text, _ in atoms))
    if len(set(atoms)) != len(atoms) or title_box not in [box for _, box in atoms]:
        return unchanged
    # Rows must come from these exact atoms, not a previous capture or crop.
    row_atoms = [atom for _, _, row in rows for atom in row]
    if len(row_atoms) != len(atoms) or set(row_atoms) != set(atoms):
        return unchanged
    physical_row = {atom: index for index, (_, _, row) in enumerate(rows) for atom in row}
    normalized = [_normalise_text(text) for text, _ in atoms]
    pairs: list[tuple[int, tuple[int, ...], bool]] = []
    for head, (label, box) in enumerate(atoms):
        if normalized[head] not in _VALUE_LABELS or not _inside_roi(box, search_roi):
            continue
        x, y, width, height = box
        if height <= 0 or y < title_box[1] + title_box[3]:
            continue
        supports = []
        for index, (text, other) in enumerate(atoms):
            match = _VALUE.fullmatch(normalized[index])
            if (match is not None and match['label'] in _VALUE_LABELS
                    and _inside_roi(other, search_roi)
                    and title_box[1] + title_box[3] <= other[1] < y
                    and y - other[1] <= 4 * height
                    and 0.7 * height <= other[3] <= 1.5 * height
                    and abs(other[0] - x) <= 0.65 * height):
                supports.append(index)
        if len({physical_row[atoms[index]] for index in supports}) < 2:
            continue
        values = []
        for index, (_, other) in enumerate(atoms):
            # Buff percentages require their entire duration in this one atom.
            # Other shared effects may have a complete simple signed value.
            grammar = (r"\+[0-9]+%\([0-9]+ターン\)" if normalized[head].endswith('強化')
                       else r"\+[0-9]+(?:%\([0-9]+ターン\))?")
            if (re.fullmatch(grammar, normalized[index]) is not None
                    and _inside_roi(other, search_roi)
                    and 0.7 * height <= other[3] <= 1.5 * height
                    and 0.8 * height <= other[1] - y <= 1.8 * height
                    and abs(other[0] - title_box[0]) <= 0.8 * height):
                values.append(index)
        if len(values) != 1 or values[0] <= head:
            continue
        value = values[0]
        value_box = atoms[value][1]
        # Inspect the entire wrapped band, including another possible header
        # or value beyond the left margin. None may silently disappear.
        band = [index for index, (_, other) in enumerate(atoms)
                if _inside_roi(other, search_roi)
                and y <= other[1] + other[3] / 2 <= value_box[1] + value_box[3]]
        background = tuple(index for index in band
                           if background_parameter_left is not None
                           and atoms[index][1][0] >= background_parameter_left
                           and (re.fullmatch(r"[0-9]+%?", normalized[index]) is not None
                                or normalized[index] in {'体力', 'ダンス', 'ビジュアル', 'ボーカル'}))
        fragments = [index for index in band if index not in (head, value, *background)]
        if len(fragments) != 1:
            continue
        icon = fragments[0]
        text, (a, b, w, h) = atoms[icon]
        glyph = text.strip()
        numeric = re.fullmatch(r"[0-9]", glyph) is not None
        if (len(glyph) != 1 or not (glyph.isalpha() or numeric)
                or (not numeric and any(char.isnumeric() for char in text))
                or text.strip() in '不無非未禁除'
                or not 0.35 * height <= w <= 0.85 * height
                or not 0.35 * height <= h <= 0.85 * height
                or not 0.6 <= w / h <= 1.6
                or abs((b + h / 2) - (y + height / 2)) > 0.35 * height
                or a < title_box[0] or a + w > x - 0.5 * height):
            continue
        if numeric and not _corroborates_wrapped_field(corroborating_atoms, atoms[head], atoms[value], atoms[icon][1]):
            continue
        pairs.append((icon, background, numeric))
    if len(pairs) != 1:
        return unchanged
    icon, background, numeric = pairs[0]
    excluded = background if numeric else tuple(sorted((icon, *background)))
    deferred = (icon,) if numeric else ()
    return EffectBodyRecovery(
        "\n".join([text for index, (text, _) in enumerate(atoms) if index not in (*excluded, *deferred)]
                  + [f"{NUMERIC_TOKEN_BOUNDARY}{atoms[index][0]}{NUMERIC_TOKEN_BOUNDARY}" for index in deferred]),
        excluded_indices=excluded,
        deferred_indices=deferred,
    )


def _corroborates_wrapped_field(atoms: Sequence[Atom], label: Atom, value: Atom, icon: Box) -> bool:
    def overlaps(a: Box, b: Box) -> bool:
        return (min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0])
                and min(a[1] + a[3], b[1] + b[3]) > max(a[1], b[1]))

    if overlaps(icon, label[1]) or overlaps(icon, value[1]) or any(overlaps(icon, box) for _, box in atoms):
        return False
    head, operand = (tuple(index for index, (text, box) in enumerate(atoms)
                           if _normalise_text(text) == _normalise_text(original) and overlaps(box, original_box))
                     for original, original_box in (label, value))
    if len(head) != 1 or len(operand) != 1:
        return False
    head_box, value_box = atoms[head[0]][1], atoms[operand[0]][1]
    top, bottom = head_box[1], value_box[1] + value_box[3]
    return (top < value_box[1] and not any(
        top <= box[1] + box[3] / 2 < bottom
        for index, (_, box) in enumerate(atoms) if index not in (head[0], operand[0])
    ))


def _unique_word(observed: str, words: Sequence[str]) -> str | None:
    if (_normalise_text(observed) in words or not observed.isalpha()
            or any(char.isnumeric() for char in observed)
            or any(token in observed for token in ("不", "無", "非", "未", "禁", "ない", "除", "以外"))):
        return None
    matches = [word for word in words if not observed.startswith(word) and _one_edit(observed, word)]
    return matches[0] if len(matches) == 1 else None


def _repair_atom(text: str, preceding: str) -> str:
    decoration = _DECORATION.match(text).group()
    body = text[len(decoration):]
    condition = ""
    if body.startswith("次のターン、"):
        condition, body = "次のターン、", body[len("次のターン、"):]
    # A circled digit directly between a complete time clause and a complete
    # stance clause is a damaged icon carrier, not a numeric effect operand.
    # Plain digits, numbers elsewhere, and an uncertain stance stay untouched.
    if (condition or _DECORATION.sub("", preceding, count=1) == "次のターン、") and (
        body.startswith("①") and body[1:] in _STANCE_CLAUSES
    ):
        return decoration + condition + body[1:]
    replacement = _unique_word(body, _STANCE_CLAUSES)
    if replacement is not None:
        return decoration + condition + replacement
    value = _VALUE.fullmatch(body)
    if value is not None:
        replacement = _unique_word(value["label"], _VALUE_LABELS)
        if replacement is not None:
            return decoration + condition + replacement + value["value"]
    return text


def recover_skill_effect_body(
    atoms: tuple[Atom, ...], title_box: Box, search_roi: Box,
    rows: Sequence[tuple[str, Box, tuple[Atom, ...]]],
) -> EffectBodyRecovery:
    """Reorder only title-connected body tokens and repair complete terms.

    The caller reuses its existing spatial row helper. Unassociated text,
    standalone integers, titles, signs and numeric values keep their original
    positions/content. This does not turn the wide search ROI into a paragraph.
    """
    lookup = {(text.strip(), box): index for index, (text, box) in enumerate(atoms)}
    if len(lookup) != len(atoms):
        return EffectBodyRecovery("\n".join(text for text, _ in atoms))
    body: list[int] = []
    components: list[list[int]] = []
    for _, _, row in rows:
        group: list[int] = []
        groups: list[list[int]] = []
        for atom in row:
            index = lookup[atom]
            text, box = atom
            if (box == title_box or not _inside_roi(box, search_roi)
                    or box[1] < title_box[1] + title_box[3] / 2
                    or sum(char.isalpha() for char in text) < 2):
                continue
            if group and _gaps(atoms[group[-1]][1], box)[0] > (
                atoms[group[-1]][1][3] + box[3]
            ):
                groups.append(group)
                group = []
            group.append(index)
        if group:
            groups.append(group)
        for group in groups:
            connected = any(
                _text_connected(atoms[previous][1], atoms[index][1], title_box[0])
                for previous in body for index in group
            ) if body else any(
                _text_connected(title_box, atoms[index][1], title_box[0], first_body=True)
                for index in group
            )
            if connected:
                body.extend(group)
                components.append(group)

    order = list(range(len(atoms)))
    values = [text for text, _ in atoms]
    moved: list[int] = []
    replacements: list[tuple[int, str, str]] = []
    for group in components:
        positions = sorted(group)
        span = list(range(positions[0], positions[-1] + 1))
        intruders = [index for index in span if index not in group]
        # A non-text fragment on another visual row can sort between two body
        # words by its top edge. Keep it verbatim behind a lexical boundary.
        # A real number, signed operand or another text clause cannot be moved.
        movable = all(
            not any(char.isalpha() for char in atoms[index][0])
            and re.fullmatch(r"[+\-−]?[0-9]+", unicodedata.normalize("NFKC", atoms[index][0]).strip()) is None
            and not any(atoms[index] in row for _, _, row in rows if atoms[group[0]] in row)
            # The preserved fragment must be beyond the complete line's right
            # edge. A detached operand to its left or between its words is not
            # licensed to move merely because its OCR height differs.
            and atoms[index][1][0] >= max(atoms[item][1][0] + atoms[item][1][2] for item in group)
            for index in intruders
        )
        if group != positions and movable:
            ordered = group + intruders
            for position, index in zip(span, ordered, strict=True):
                order[position] = index
            for index in intruders:
                values[index] = NUMERIC_TOKEN_BOUNDARY + values[index] + NUMERIC_TOKEN_BOUNDARY
            moved.extend(ordered)
        for index in group:
            position = order.index(index)
            previous = order[position - 1] if position else None
            preceding = values[previous] if previous in group else ""
            original = values[index]
            repaired = _repair_atom(original, preceding)
            if repaired != original:
                values[index] = repaired
                replacements.append((index, original, repaired))
    ordered = tuple((values[index], atoms[index][1]) for index in order)
    grouped = assemble_wrapped_target_growth(ordered, title_box, search_roi)
    grouped = separate_cross_column_target_growth(grouped)
    original_text = "\n".join(text for text, _ in ordered)
    grouped_text = "\n".join(text for text, _ in grouped)
    if grouped_text != original_text:
        moved.extend(index for index, atom in zip(order, ordered, strict=True) if atom not in grouped and index not in moved)
    return EffectBodyRecovery(grouped_text, tuple(moved), tuple(replacements))
