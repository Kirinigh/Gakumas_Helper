"""Compare complete, positioned skill effect fields on an already ambiguous read."""

from __future__ import annotations

import re
import unicodedata
from typing import NamedTuple
from collections.abc import Callable, Sequence

from .catalog import (
    _DIRECT_GROWTH_ATOM,
    _DIRECT_GROWTH_FIELDS,
    _PROPORTIONAL_SCORE_ATOM,
    _PROPORTIONAL_SCORE_LABELS,
    ArenaEntityCatalog,
    _numeric_effect_label_pattern,
)
from ._detail_text_layout import Box, Atom

_COUNTED_SCORE = re.compile(r"(スコア\+[1-9][0-9]*)\(([1-9][0-9]*)回\)")
_MARKERS = "★☆✦◆◇・"
_LABELS = tuple(label.removesuffix("+") for label in _DIRECT_GROWTH_FIELDS) + _PROPORTIONAL_SCORE_LABELS
_SPLIT_LABEL = re.compile(r"(?:^|\n)[★☆✦◆◇・ \t]*(" + "|".join(map(re.escape, _LABELS)) + r")[ \t]*\r?\n[ \t]*[+＋0-9]")
_FOOTERS = ("重複不可試験・ステージ中1回", "試験・ステージ中1回")


class _Field(NamedTuple):
    value: str
    box: Box
    atoms: tuple[Atom, ...]
    times: int | None = None
    wrapped: Box | None = None


def _signed(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().lstrip(_MARKERS).lstrip()


def _adjacent(a: Box, b: Box) -> bool:
    size = min(a[3], b[3])
    overlap = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return (size > 0 and max(a[3], b[3]) <= 1.5 * size
            and overlap >= size / 2 and 0 <= b[0] - a[0] - a[2] <= size / 2)


def possible_split_tiers(text: str) -> bool:
    """Skip positional validation unless a split label also occurs elsewhere."""
    return any(text.count(match[1]) > 1 for match in _SPLIT_LABEL.finditer(text))


def _conditional_wrap(fields: list[_Field], amount: Box, title: Box, roi: Box) -> bool:
    """A conditional row reaches the right margin and wraps at the title indent."""
    if len(fields) < 2 or not fields[-2].value.endswith("場合、"):
        return False
    context, label = fields[-2].box, fields[-1].box
    if not all(_inside(b, title, roi) for b in (context, label, amount)):
        return False
    x, y, w, h = label
    size = min(h, amount[3], context[3])
    return (
        max(h, amount[3], context[3]) <= size * 1.5
        and 0 <= x - context[0] - context[2] <= size
        and abs(y - context[1]) <= size / 2 and context[0] <= title[0] + title[2]
        and roi[0] + roi[2] - x - w <= size
        and 0 <= amount[1] - max(y + h, context[1] + context[3]) <= size / 2
        and abs(amount[0] - title[0]) <= size / 2
    )


def _fields(atoms: Sequence[Atom], catalog: ArenaEntityCatalog, card_id: int, title: Box, roi: Box) -> list[_Field]:
    """Only a label can take an adjacent amount. Never join two digits."""
    fields = []
    for item in atoms:
        text, box = item
        value = _signed(text)
        parts = (item,)
        wrapped = None
        if (fields and fields[-1].value in _LABELS and value
                and value[0] in "+0123456789"
                and (_adjacent(fields[-1].box, box) or _conditional_wrap(fields, box, title, roi))):
            combined = fields[-1].value + value
            scalar = _DIRECT_GROWTH_ATOM.fullmatch(combined)
            if ((scalar and (scalar[3] or "") == _DIRECT_GROWTH_FIELDS[scalar[1]][1])
                    or _COUNTED_SCORE.fullmatch(combined)
                    or (_adjacent(fields[-1].box, box) and _PROPORTIONAL_SCORE_ATOM.fullmatch(combined))):
                label = fields.pop()
                lead = label.box
                if _adjacent(lead, box):
                    x, y, _, h = lead
                    u, v, w, k = box
                    box = x, min(y, v), u + w - x, max(y + h, v + k) - min(y, v)
                else:
                    wrapped, box = box, lead
                value, parts = combined, (*label.atoms, item)
        count = None
        if match := _COUNTED_SCORE.fullmatch(value):
            if int(match[2]) == catalog.repeated_score_count(card_id):
                value, count = match[1], int(match[2])
        fields.append(_Field(value, box, parts, count, wrapped))
    return fields


def _inside(box: Box, title: Box, roi: Box) -> bool:
    x, y, w, h = box
    return (w > 0 and h > 0 and x >= roi[0] and y >= max(roi[1], title[1] + title[3])
            and x + w <= roi[0] + roi[2] and y + h <= roi[1] + roi[3])


def _same_position(a: Box, b: Box) -> bool:
    return (min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) >= max(a[2], b[2]) / 2
            and min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) >= max(a[3], b[3]) / 2)


def _initial_rows(fields: list[_Field], clause: str, title: Box, roi: Box) -> list[_Field] | None:
    """Recognize the full later clause even when it wraps at a word boundary."""
    starts = [i for i, f in enumerate(fields) if f.value.startswith("以降")]
    if len(starts) != 1:
        return None
    pos, = starts
    tail = [f for f in fields[pos:] if _inside(f.box, title, roi)]
    if not tail or tail[0] != fields[pos]:
        return None
    text = "".join(f.value for f in tail)
    if text != clause and text not in (clause + footer for footer in _FOOTERS):
        return None
    if any(f.box[1] + f.box[3] > tail[0].box[1] for f in fields[:pos] if _inside(f.box, title, roi)):
        return None
    return fields[:pos] + [f for f in fields[pos:] if not _inside(f.box, title, roi)]


def _post_footer_pair(first, second, title, roi, catalog, card_id):
    """Do not assign a trailing false box to an already complete later trigger."""
    a, b = ([f for f in rows if _inside(f.box, title, roi)] for rows in (first, second))
    if len(a) != len(b) + 1 or not b or b[-1].value not in _FOOTERS:
        return None
    if not _aligned(a[:-1], b):
        return None
    footer, extra = a[-2:]
    if extra.box[1] < footer.box[1] + footer.box[3]:
        return None
    match = _DIRECT_GROWTH_ATOM.fullmatch(extra.value)
    if not match or not match[1].endswith("+"):
        return None
    clause = catalog.end_turn_growth_clause(card_id)
    if clause is not None:
        if _initial_rows(b, clause, title, roi) is None:
            return None
    elif not catalog.has_separate_trigger_value(card_id, match[1], "\n".join(f.value for f in b)):
        return None
    pos = next((i for i, f in enumerate(b) if f.value.startswith("以降")), 0)
    candidates = [i for i in range(pos) if b[i].value.startswith(match[1])]
    if len(candidates) != 1:
        return None
    i, = candidates
    tiers = catalog.competing_effect_atoms(card_id, a[i].value + "\n" + extra.value)
    if len(tiers) == 2 and set(tiers) == {a[i].value, extra.value}:
        return [a[i], extra], [b[i]]
    return None


def _compare_fields(
    native: Sequence[Atom], derived: Sequence[Atom], title: Box, roi: Box, catalog: ArenaEntityCatalog, card_id: int,
) -> tuple[list[_Field], list[_Field]] | None:
    first = _fields(native, catalog, card_id, title, roi)
    second = first if native is derived else _fields(derived, catalog, card_id, title, roi)
    if any(f.value.startswith("以降") for f in (*first, *second)):
        if trailing := _post_footer_pair(first, second, title, roi, catalog, card_id):
            return trailing
        clause = catalog.end_turn_growth_clause(card_id)
        if clause is not None:
            first = _initial_rows(first, clause, title, roi)
            second = _initial_rows(second, clause, title, roi)
            if first is None or second is None:
                return None
    tiers = catalog.competing_effect_atoms(card_id, "\n".join(f.value for f in first))
    if len(tiers) != 2:
        return None
    disputed = [f for f in first if f.value in tiers]
    if (len(disputed) != 2 or {f.value for f in disputed} != set(tiers)
            or not all(_inside(f.box, title, roi) for f in disputed)):
        return None
    # Use the same longer-label guards as the catalog. A bare field is
    # still a dispute, but a different field sharing its suffix is not.
    prefix = re.split(r"[0-9]", tiers[0], maxsplit=1)[0]
    name = re.compile(_numeric_effect_label_pattern(prefix))
    bare = re.compile(_numeric_effect_label_pattern(prefix.removesuffix("+")) + r"\Z")
    same = [f for f in second if name.search(f.value) or bare.search(f.value)]
    if len(same) == 2 and catalog.has_separate_trigger_value(
        card_id, prefix, "\n".join(f.value for f in second),
    ):
        same = [f for f in same if f.value in tiers]
    if not all(_inside(f.box, title, roi) for f in same):
        return None
    return disputed, same


def split_tier_conflict(atoms, title, roi, catalog, card_id) -> bool:
    if not hasattr(catalog, "competing_effect_atoms"):
        return False
    pair = _compare_fields(atoms, atoms, title, roi, catalog, card_id)
    return pair is not None and any(len(field.atoms) > 1 for field in pair[0])


def _agrees(a: _Field, b: _Field) -> bool:
    return (a.value == b.value and a.times == b.times and _same_position(a.box, b.box)
            and ((a.wrapped is None and b.wrapped is None)
                 or (a.wrapped is not None and b.wrapped is not None and _same_position(a.wrapped, b.wrapped))))


def _body_unchanged(native, derived, removed, title, roi, catalog, card_id, *, new_title=None):
    before = [item for item in native if item not in removed and _inside(item[1], title, roi)]
    after = [item for item in derived if _inside(item[1], new_title or title, roi)]
    return _aligned(_fields(before, catalog, card_id, title, roi),
                    _fields(after, catalog, card_id, new_title or title, roi))


def cleared_tier(
    native: Sequence[Atom], derived: Sequence[Atom], title: Box, roi: Box, catalog: ArenaEntityCatalog, card_id: int,
) -> tuple[Atom, ...] | None:
    """Account for one vanished field, retaining the original OCR boxes as a unit."""
    pair = _compare_fields(native, derived, title, roi, catalog, card_id)
    if pair is None or len(pair[1]) != 1:
        return None
    (a, b), (observed,) = pair
    kept, lost = (a, b) if observed.value == a.value else (b, a)
    if not _agrees(kept, observed) or (lost.times is not None and lost.times != kept.times):
        return None
    if lost.wrapped is not None or _occupied(lost.box, derived):
        return None
    if len(lost.atoms) > 1:
        # Only a standalone, same-line label and adjacent amount qualify.
        # Do not discard a wrap, two separate numbers or part of a sentence.
        x, y, _, height = lost.box
        if (len(lost.atoms) != 2 or abs(x - kept.box[0]) > height
                or any(item not in lost.atoms and _inside(item[1], title, roi)
                       and max(y, item[1][1]) < min(y + height, item[1][1] + item[1][3])
                       for item in native)
                or not _body_unchanged(native, derived, lost.atoms, title, roi, catalog, card_id)):
            return None
    return lost.atoms


def _occupied(box: Box, atoms: Sequence[Atom]) -> bool:
    x, y, w, h = box
    return any(max(x, left) < min(x + w, left + width) and max(y, top) < min(y + h, top + height)
               for _, (left, top, width, height) in atoms)


def _aligned(first: Sequence[_Field], second: Sequence[_Field]) -> bool:
    return len(first) == len(second) and all(_agrees(a, b) for a, b in zip(first, second, strict=True))


def _scalar(field: _Field) -> bool:
    return bool(_DIRECT_GROWTH_ATOM.fullmatch(field.value) or _PROPORTIONAL_SCORE_ATOM.fullmatch(field.value))


_RowClearance = Callable[
    [Sequence[Atom], Sequence[Atom], Box, Box, ArenaEntityCatalog, int], tuple[Atom, ...] | None,
]


class TierDispute(NamedTuple):
    """One ambiguous exposure, not a vote for either level."""

    card_id: int
    title: Atom
    roi: Box
    original: tuple[Atom, ...]
    exterior: Atom | None
    clear_row: _RowClearance = cleared_tier

    def cleared_by(self, atoms: tuple[Atom, ...], catalog: ArenaEntityCatalog) -> tuple[Atom, ...] | None:
        text, title_box = self.title
        titles = [box for line, box in atoms if line.strip() == text.strip()]
        if len(titles) != 1 or not _same_position(titles[0], title_box):
            return None
        lost = ((self.exterior,) if self.exterior else
                self.clear_row(self.original, atoms, title_box, self.roi, catalog, self.card_id))
        if lost is None:
            return None
        # The new observation must independently show every other body field.
        # Do not turn the omission of *another* effect into a zero-level vote.
        if not _body_unchanged(self.original, atoms, lost, title_box, self.roi, catalog, self.card_id, new_title=titles[0]):
            return None
        if self.exterior:
            outside = [item for item in atoms if not _inside(item[1], titles[0], self.roi)]
            if _occupied(self.exterior[1], atoms) or any(
                _scalar(f) for f in _fields(outside, catalog, self.card_id, titles[0], self.roi)
            ):
                return None
        return lost


def tier_dispute(
    native: tuple[Atom, ...], derived: tuple[Atom, ...], title: Atom, roi: Box,
    catalog: ArenaEntityCatalog, card_id: int, *, growth_clearance: _RowClearance | None = None,
) -> TierDispute | None:
    """Only a matching pair of readings from one exposure can request a fresh frame."""
    text, box = title
    titles = [b for line, b in derived if line.strip() == text.strip()]
    if (len(titles) != 1 or not _same_position(titles[0], box)
            or sum(line.strip() == text.strip() for line, _ in native) != 1):
        return None
    local = [item for item in native if _inside(item[1], box, roi)]
    first = _fields(local, catalog, card_id, box, roi)
    second = _fields([item for item in derived if _inside(item[1], box, roi)], catalog, card_id, box, roi)
    if not first or not _aligned(first, second):
        return None
    outside = [f for f in _fields([item for item in native if item not in local], catalog, card_id, box, roi) if _scalar(f)]
    if not outside:
        if growth_clearance is not None:
            return TierDispute(card_id, title, roi, native, None, growth_clearance)
        pair = _compare_fields(native, derived, box, roi, catalog, card_id)
        if pair and any(f.wrapped is None for f in pair[0]):
            return TierDispute(card_id, title, roi, native, None)
        return None
    if len(outside) != 1:
        return None
    extra, = outside
    if len(extra.atoms) != 1 or extra.box[1] < roi[1] + roi[3] + max(extra.box[3], box[3]):
        return None
    # A distant extra level must never be erased on the original frame.
    # Identify its initial action independently of a later-use clause.
    initial = next((i for i, f in enumerate(first) if f.value.startswith("以降")), len(first))
    values = [f.value for f in first[:initial]]
    tiers = catalog.competing_effect_atoms(card_id, "\n".join((*values, extra.value)))
    if len(tiers) == 2 and extra.value in tiers and sum(value in tiers for value in values) == 1:
        return TierDispute(card_id, title, roi, native, extra.atoms[0])
    return None
