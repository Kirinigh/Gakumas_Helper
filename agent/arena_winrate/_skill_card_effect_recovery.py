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
from ._effect_tier_evidence import cleared_tier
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
    return cleared_tier(native, derived, title, roi, catalog, card_id)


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


def assemble_wrapped_target_growth(
    atoms: tuple[Atom, ...], title: Box, roi: Box, *, separator: str = "\n",
) -> tuple[Atom, ...]:
    """Group complete, uniquely connected growth rows within one OCR observation."""
    scopes = [i for i, (text, _) in enumerate(atoms) if _TARGET_GROWTH_SCOPE_ATOM.fullmatch(text.strip())]
    if not scopes:
        return atoms

    def in_body(box: Box) -> bool:
        return box[1] >= title[1] + title[3] and _inside_roi(box, roi)

    values = [
        i for i, (text, box) in enumerate(atoms)
        if "加" in text and in_body(box)
        and (field := _TARGET_GROWTH_FIELD.fullmatch(_normalise_effect_text(unicodedata.normalize("NFKC", text))))
        and field["value_label"] and not any(field[group] for group in ("hand", "held", "all", "self", "other"))
        and re.fullmatch(r"\+[0-9]+", field["amount"])
    ]
    pairs = [
        (head, tail) for head in scopes for tail in values
        if in_body(scope := atoms[head][1]) and (value := atoms[tail][1])[1] >= scope[1] + scope[3]
        # The generic row connector allows a return to the title's indent.
        # Ownership of a value also needs overlap within the same text column.
        and max(scope[0], value[0]) < min(scope[0] + scope[2], value[0] + value[2])
        and _text_connected(scope, value, title[0])
    ]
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
        side_numbers: set[int] = set()
        for i, (text, box) in enumerate(atoms):
            x, y, width, height = box
            if i in (head, tail) or not sy <= y + height / 2 < vy + vh:
                continue
            text = text.strip()
            # Independently boxed page numbers can span both rows in Y.
            # Keep them as numbers with their own lexical boundaries.
            if re.fullmatch(r"[0-9]+", text) and x - max(sx + sw, vx + vw) > 2 * max(height, sh, vh):
                if min(head, tail) < i < max(head, tail):
                    side_numbers.add(i)
                continue
            # A leading bullet may overlap the scope's loose left edge.
            if (_LEADING_EFFECT_MARKER.fullmatch(text) and x < sx
                    and x + width - sx <= min(sh, height) / 3
                    and min(y + height, sy + sh) - max(y, sy) >= min(sh, height) / 2):
                continue
            # Retain the existing treatment of an isolated Latin glyph at
            # the leading edge; it cannot be a continuation of the amount.
            if x + width <= sx and sy <= y and y + height <= sy + sh and re.fullmatch(r"[A-Za-z]", text):
                continue
            break
        else:
            grouped[tail] = head
            isolated.update(side_numbers)

    if not grouped:
        return atoms
    heads = set(grouped.values())
    return tuple(
        (separator.join((atoms[grouped[i]][0], text)), box) if i in grouped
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
