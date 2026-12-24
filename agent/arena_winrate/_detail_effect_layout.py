"""Spatial evidence for arena effect operands on a single bound detail frame.

Keep OCR scheduling in the reader. These checks only inspect text, geometry
and already captured source evidence.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any, NamedTuple
from collections import Counter
from collections.abc import Mapping, Sequence

from .catalog import (
    _TARGET_GROWTH_FIELD,
    _NUMERIC_EFFECT_LABELS,
    _ADDED_NUMERIC_EFFECT_MARKERS,
    ArenaCatalogError,
    ConflictingEffectTiers,
    _normalise_effect_text,
)
from ._reader_errors import ArenaReaderError
from ._reader_visual import _box, _text
from ._reader_evidence import _EffectRowText
from ._detail_text_layout import NUMERIC_TOKEN_BOUNDARY
from ._effect_tier_evidence import TierDispute, tier_dispute, _same_position, split_tier_conflict, possible_split_tiers
from ._detail_capture_evidence import _FullFrameOcrEvidence
from ._skill_card_effect_recovery import (
    _VALUE_LABELS,
    EffectBodyRecovery,
    cleared_growth_row,
    touches_numeric_suffix,
    superseded_effect_anchors,
    assemble_wrapped_target_growth,
    separate_cross_column_target_growth,
)

if TYPE_CHECKING:
    from ._detail_effect_ocr import DetailEffectOcrPort


_EFFECT_OPERAND_LABEL = "|".join(map(re.escape, dict.fromkeys((
    *_NUMERIC_EFFECT_LABELS, *_VALUE_LABELS, "コスト値減少", "コスト値増加", "消費",
))))
_LABELED_EFFECT_OPERAND = re.compile(rf"(?P<label>{_EFFECT_OPERAND_LABEL})[+\-−]?[0-9]+\Z")
_SPLIT_EFFECT_OPERAND_LABEL = re.compile(rf"(?:{_EFFECT_OPERAND_LABEL})[+\-−]?\Z")
_DETACHED_EFFECT_OPERAND = re.compile(r"[+\-−]?[0-9]+\Z")
_EFFECT_OPERAND_FRAGMENT = re.compile(r"不|未|非|無|なし|[0-9.%+\-−]+|回|囘|ターン|倍|以上|以下")
_ONCE_PER_STAGE_LABELS = ("試験・ステージ中", "試験·ステージ中", "試験ステージ中")


def _normalise_operand_atom(text: str) -> str:
    return _normalise_effect_text(unicodedata.normalize("NFKC", text))


def _is_symbol_fragment(text: str) -> bool:
    return bool(text) and all(unicodedata.category(char)[0] in {"P", "S"} for char in text)


def coalesce_omission_field_atoms(port: DetailEffectOcrPort, items, local_items, card_id):
    """Preserve a split cost or footer as one observed field on its own row."""
    card = getattr(port.catalog, "_cards_by_id", {}).get(card_id)
    if not isinstance(card, Mapping):
        return items
    labels = _ONCE_PER_STAGE_LABELS if card.get("limit") == 1 else ()
    cost = port.catalog._typed_cost_descriptor(card)
    if cost is not None:
        labels = (*labels, cost[0])
    if not labels:
        return items

    keys = tuple((_text(item).strip(), _box(item)) for item in items)
    counts = Counter(keys)
    replacements = {}
    for _, _, row in port._spatial_ocr_rows(local_items):
        start = 0
        while start < len(row):
            end = joined_omission_field_end(row, start, labels)
            group = row[start:end]
            start = end
            if len(group) < 2 or any(counts[atom] != 1 for atom in group):
                continue
            boxes = [box for _, box in group]
            left = min(x for x, _, _, _ in boxes)
            top = min(y for _, y, _, _ in boxes)
            right = max(x + width for x, _, width, _ in boxes)
            bottom = max(y + height for _, y, _, height in boxes)
            replacements[group[0]] = {
                "text": "".join(text for text, _ in group),
                "box": (left, top, right - left, bottom - top),
            }
            replacements.update((atom, None) for atom in group[1:])
    if not replacements:
        return items
    return tuple(value for item, key in zip(items, keys, strict=True)
                 if (value := replacements.get(key, item)) is not None)


def joined_omission_field_end(row, start, labels):
    # Begin inside the label. Once a digit is read, further bare digits
    # must stay separate, even when their boxes touch.
    partial = _normalise_operand_atom(row[start][0]).lstrip("(")
    if not partial or not any(label.startswith(partial) for label in labels):
        return start + 1
    end = start + 1
    for index in range(start + 1, len(row)):
        text, box = row[index]
        if not neighboring_effect_atoms(row[index - 1][1], box):
            break
        token = _normalise_operand_atom(text)
        candidate = partial + token
        prefix = next((label for label in labels if candidate.startswith(label)), None)
        if prefix is not None:
            payload = candidate[len(prefix):]
            if not payload:
                end = index + 1
            elif re.fullmatch(r"[+-]?[0-9]+", payload) and prefix in _ONCE_PER_STAGE_LABELS:
                # The recognised footer count can also have a separate unit.
                end = index + 1
            elif re.match(r"[+-]?[0-9]+", payload):
                return index + 1
            else:
                break
            if payload and (index + 1 == len(row) or _normalise_operand_atom(row[index + 1][0]) not in {"回", "囘"}):
                return end
        elif not any(label.startswith(candidate) for label in labels):
            break
        partial = candidate
    return end


def native_operand_effect_view_conflict() -> ArenaReaderError:
    return ArenaReaderError(
        "skill_card_detail_effect_view_conflict",
        "native detail has an adjacent sign, number or qualifier at a protected value",
    )


def native_omission_operand_conflicts(atoms, *, include_symbols=False):
    """Find adjoining modifiers only when a body label owns the observed value."""
    normalized = tuple((_normalise_operand_atom(text), box) for text, box in atoms)
    pairs = []
    for index, (value, value_box) in enumerate(normalized):
        x, y, width, height = value_box
        if _LABELED_EFFECT_OPERAND.search(value) is None:
            if not _DETACHED_EFFECT_OPERAND.fullmatch(value):
                continue
            # Bare numbers are common on the underlying screen. A detached
            # operand needs a label directly to its left on the same row.
            if not any(
                _SPLIT_EFFECT_OPERAND_LABEL.search(label)
                and min(y + height, ly + lh) - max(y, ly) >= .5 * min(height, lh)
                and 0 <= x - lx - lw <= .5 * min(height, lh)
                for label, (lx, ly, lw, lh) in normalized
            ):
                continue
        for other, (fragment, (fx, fy, fw, fh)) in enumerate(normalized):
            if other == index or fy >= y + height or fy + fh <= y:
                continue
            gap = fx - x - width if fx > x else x - fx - fw
            if (-.25 * min(height, fh) <= gap <= .5 * min(height, fh)
                    and (_EFFECT_OPERAND_FRAGMENT.fullmatch(fragment)
                         or (include_symbols and _is_symbol_fragment(fragment)))):
                pairs.append((index, other))
    return tuple(pairs)


def neighboring_effect_atoms(first, second):
    x, y, width, height = first
    next_x, next_y, _, next_height = second
    scale = min(height, next_height)
    overlap = min(y + height, next_y + next_height) - max(y, next_y)
    return scale > 0 and overlap >= .5 * scale and -.25 * scale <= next_x - x - width <= .5 * scale


def numeric_fragment_pairs(items: Sequence[Any]) -> tuple[tuple[Any, Any], ...]:
    """Keep spatially adjoining pieces of an operand subject to validation."""
    atoms = tuple((item, _text(item).strip()) for item in items)
    pairs = []
    for item, value in atoms:
        if re.search(r"[0-9]+$", value) is None:
            continue
        numeric_effect = _ADDED_NUMERIC_EFFECT_MARKERS.search(value)
        compact = _normalise_operand_atom(value) if "加" in value else ""
        growth = next((
            field for field in _TARGET_GROWTH_FIELD.finditer(compact)
            if field["value_label"] and field["self"] is None and field["other"] is None
            and field.end() == len(compact)
            and re.fullmatch(r"\+[0-9]+", field["amount"])
        ), None)
        if numeric_effect is None and growth is None:
            continue
        box = _box(item)
        for other, fragment in atoms:
            if other is item:
                continue
            if numeric_effect is None or re.fullmatch(r"[0-9]+", fragment) is None:
                if growth is None:
                    continue
                extended = _TARGET_GROWTH_FIELD.match(compact + _normalise_operand_atom(fragment), growth.start())
                if extended is None or extended.end("amount") <= len(compact):
                    continue
            other_box = _box(other)
            if (max(box[3], other_box[3]) <= 1.7 * min(box[3], other_box[3])
                    and touches_numeric_suffix(box, other_box)):
                pairs.append((item, other))
    return tuple(pairs)


def numeric_boundary_error() -> ArenaReaderError:
    return ArenaReaderError(
        "skill_card_detail_numeric_boundary_unconfirmed", "adjacent OCR atoms may split one numeric effect value",
    )


def assert_effect_numeric_atom_boundaries(items: Sequence[Any]) -> None:
    if numeric_fragment_pairs(items):
        raise numeric_boundary_error()


def validate_native_numeric_fragments(port: DetailEffectOcrPort, image, items, pairs, card_id, key, current_key):
    if (key != current_key or port._card_detail_images.get(key) is not image
            or port._card_detail_open_ids.get(key) != card_id):
        if pairs:
            raise numeric_boundary_error()
        return
    pattern = port._skill_card_frame_title_pattern(image, card_id)
    titles = [item for item in items if re.fullmatch(pattern, _text(item).strip())]
    if len(titles) != 1:
        if pairs:
            raise numeric_boundary_error()
        return
    height, width = image.shape[:2]
    title = _box(titles[0])
    roi = port._title_anchored_effect_roi_without_background_parameters(width, height, title, items)
    assert_scoped_numeric_fragments(port, items, image, title, roi, pairs=pairs)
    atoms = _atoms(items)
    if split_tier_conflict(atoms, title, roi, port.catalog, card_id):
        error = ArenaReaderError(
            "skill_card_detail_effect_view_conflict",
            "one initial effect has competing values across adjacent label and amount boxes",
            retry_whole_read=False,
        )
        source = _tier_source(port, image, card_id, atoms)
        if source is None:
            raise error
        # Preserve the native dispute before either crop. Two unreadable
        # crops may warrant a fresh frame but cannot remove either value.
        dispute = TierDispute(card_id, (_text(titles[0]), title), roi, atoms, None)
        raise SplitTierConflict(error, dispute, image, *source)


def unresolved_split_tiers(port, card_id, native, projected, title, roi):
    for items in (native, projected):
        if (possible_split_tiers("\n".join(_text(item) for item in items))
                and split_tier_conflict(_atoms(items), title, roi, port.catalog, card_id)):
            return True
    return False


def assert_native_view_numeric_fragments(port: DetailEffectOcrPort, items, image, title, roi, evidence):
    if native_view_numeric_fragment_conflicts(port, items, image, title, roi, evidence):
        raise numeric_boundary_error()


def native_view_numeric_fragment_conflicts(port: DetailEffectOcrPort, items, image, title, roi, evidence):
    conflicts = scoped_numeric_fragment_conflicts(port, items, image, title, roi)
    if (isinstance(evidence, _FullFrameOcrEvidence) and evidence.image is image and evidence.hit and evidence.kind != "derived_roi"
            and items is not evidence.all_items):
        conflicts += scoped_numeric_fragment_conflicts(port, evidence.all_items, image, title, roi)
    return conflicts


def assert_scoped_numeric_fragments(port: DetailEffectOcrPort, items, image, title, roi, *, pairs=None):
    if scoped_numeric_fragment_conflicts(port, items, image, title, roi, pairs=pairs):
        raise numeric_boundary_error()


def _action_row_spans(atoms):
    """Join adjacent fragments within one physical row, preserving columns."""
    spans = []
    for text, box in atoms:
        if spans and neighboring_effect_atoms(spans[-1][1], box):
            first, (x, y, _, h) = spans.pop()
            box = x, y, box[0] + box[2] - x, h
            text = first + text
        spans.append((text, box))
    return spans


def _distinct_addition(rows, literal):
    """Count each physical row once, including overlapping or nested boxes."""
    matches = []
    for row_index, (line, _, atoms) in enumerate(rows):
        if "重複不可" in line or any(label in line for label in _ONCE_PER_STAGE_LABELS):
            break
        for text, box in _action_row_spans(atoms):
            compact = _normalise_operand_atom(text)
            for token in literal.pattern.finditer(compact):
                if token[1] not in literal.base_values:
                    return False
                if token[0] == literal.token:
                    matches.append((row_index, box, compact.lstrip("★☆✦") == literal.token))

    # A base occurrence can end a conditional clause. For each possible
    # standalone addition, count only rows aligned to that operand. A second
    # column on the same line must neither supply nor displace a matching box.
    for index, (x, y, width, height), standalone in matches:
        if not standalone:
            continue
        aligned = {
            row for row, (left, top, w, h), _ in matches
            if left < x + width and x < left + w
            and (row >= index or top + h - y <= .25 * min(height, h))
        }
        if len(aligned) == literal.required_rows and max(aligned) == index:
            return True
    return False


def bind_repeated_action_rows(port, card_id, text, *, key=None, items=None, title=None, roi=None):
    """Use existing boxes only. Never infer multiplicity from serialized OCR."""
    describe = getattr(port.catalog, "repeated_action_literals", None)
    if describe is None or not (literals := describe(card_id)):
        return text
    if items is None:
        if key is None or getattr(port, "_card_detail_texts", {}).get(key) is not text:
            return text
        image = port._card_detail_images.get(key)
        if image is None:
            return text
        evidence = port._cached_full_frame_ocr_evidence(image)
        if (evidence is None or evidence.image is not image
                or evidence.kind != "detail_capture" or not evidence.hit):
            return text
        items = evidence.all_items
        pattern = port.catalog.skill_card_title_anchor_pattern(card_id)
        titles = [_box(item) for item in items if re.fullmatch(pattern, _text(item).strip())]
        if len(titles) != 1:
            return text
        title = titles[0]
        height, width = image.shape[:2]
        roi = port._title_anchored_effect_roi_without_background_parameters(width, height, title, items)
    body = tuple(item for item in items if inside_detail_body(_box(item), title, roi))
    rows = port._spatial_ocr_rows(body)
    confirmed = frozenset(
        (card_id, literal.customization_id) for literal in literals if _distinct_addition(rows, literal)
    )
    return _EffectRowText(text, confirmed) if confirmed else text


def inside_detail_body(box, title, roi):
    x, y, w, h = box
    left, top, width, height = roi
    return left <= x and max(top, title[1] + title[3]) <= y and x + w <= left + width and y + h <= top + height


def scoped_numeric_fragment_conflicts(port: DetailEffectOcrPort, items, image, title, roi, *, pairs=None):
    pairs = numeric_fragment_pairs(items) if pairs is None else pairs
    if not pairs:
        return ()
    height, width = image.shape[:2]
    right = roi[0] + roi[2]
    crop_x, _, crop_width, _ = port._title_anchored_effect_roi(width, height, title)
    proven_stat_column = right < crop_x + crop_width
    conflicts = []
    for effect, digit in pairs:
        # The exact digit must take part in the independent, title-adjacent
        # stat-column proof. The crop edge alone does not classify a digit.
        if (proven_stat_column and inside_detail_body(_box(effect), title, roi) and _box(digit)[0] >= right
                and port._background_parameter_column_left(
                    width, height, title, tuple(item for item in items if item is not digit),
                ) is None and cached_source_stat_matches(port, image, digit)):
            continue
        conflicts.append((effect, digit))
    return tuple(conflicts)


def overlaps_operand(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return (min(ax + aw, bx + bw) - max(ax, bx) >= .5 * max(aw, bw)
            and min(ay + ah, by + bh) - max(ay, by) >= .5 * max(ah, bh))


def compare_derived_numeric_fragment(field, fragment, projected):
    """Keep corroborated fragments, or omit an isolated number or symbol."""
    text, fragment_text = (_normalise_operand_atom(_text(item)) for item in (field, fragment))
    match = _LABELED_EFFECT_OPERAND.search(text)
    symbol_fragment = _is_symbol_fragment(fragment_text)
    if match is None or not (
        _DETACHED_EFFECT_OPERAND.fullmatch(fragment_text) or symbol_fragment
    ):
        return None
    atoms = tuple((_normalise_operand_atom(_text(item)), _box(item)) for item in projected)
    overlapping_fields = tuple(
        index for index, (value, box) in enumerate(atoms)
        if overlaps_operand(box, _box(field))
        and (derived_field := _LABELED_EFFECT_OPERAND.search(value)) is not None
        and derived_field["label"] == match["label"]
    )
    fields = tuple(index for index in overlapping_fields if atoms[index][0] == text)
    fragments = tuple(
        value for value, box in atoms
        if value == fragment_text and overlaps_operand(box, _box(fragment))
    )
    if len(fields) != 1 or len(overlapping_fields) != 1 or any(
        index == fields[0] for index, _ in native_omission_operand_conflicts(atoms, include_symbols=True)
    ):
        return None
    if len(fragments) == 1:
        return "separate"
    if not any(
        (_EFFECT_OPERAND_FRAGMENT.fullmatch(value) or _is_symbol_fragment(value) or re.search(r"[0-9]", value)
         or (symbol_fragment and any(char in value for char in fragment_text)))
        and overlaps_fragment_area(box, _box(fragment))
        for value, box in atoms
    ):
        return "absent"
    return None


def overlaps_fragment_area(box, fragment):
    x, y, w, h = box
    a, b, iw, ih = fragment
    overlap_x = max(0, min(x + w, a + iw) - max(x, a))
    overlap_y = max(0, min(y + h, b + ih) - max(y, b))
    # A sharper crop can box a real character much more tightly.
    smaller = min(w * h, iw * ih)
    return smaller > 0 and overlap_x * overlap_y >= .5 * smaller


def current_detail_sources(port: DetailEffectOcrPort, image: Any):
    """Use the page frozen at contact, which may be newer than the count frames."""
    keys = [key for key, frame in getattr(port, "_card_detail_images", {}).items() if frame is image]
    if len(keys) != 1:
        return None
    key = keys[0]
    token = getattr(port, "_card_transaction_tokens", {}).get(key)
    card_id = getattr(port, "_card_detail_open_ids", {}).get(key)
    frozen = getattr(port, "_card_detail_source_frames", None)
    sources = tuple(frozen.get(key, ())) if frozen is not None else ()
    if (type(token) is not int or card_id is None or len(sources) != 3
            or len({id(frame) for frame in sources}) != 3 or any(frame is image for frame in sources)):
        return None
    return key, token, card_id, sources


def _atoms(items):
    return tuple((_text(item), _box(item)) for item in items)


def superseded_native_effect_labels(port, image, native_items, projected, title_box, roi, card_id):
    """Use the actual numeric OCR once; never copy it into an independent vote."""
    native, derived = _atoms(native_items), _atoms(projected)
    anchors = superseded_effect_anchors(native, derived, title_box, roi, port.catalog, card_id)
    if not anchors:
        return ()
    evidence = port._cached_full_frame_ocr_evidence(image)
    if (not isinstance(evidence, _FullFrameOcrEvidence) or evidence.image is not image
            or not evidence.hit or evidence.kind == "derived_roi"):
        return ()
    raw = _atoms(evidence.all_items)
    if raw != native and superseded_effect_anchors(raw, derived, title_box, roi, port.catalog, card_id) != anchors:
        return ()
    if any(raw.count(atom) != 1 or native.count(atom) != 1 for atom in anchors):
        return ()
    return tuple(native_items[native.index(atom)] for atom in anchors)


def _captured_atoms(port, image):
    evidence = port._cached_full_frame_ocr_evidence(image)
    if (isinstance(evidence, _FullFrameOcrEvidence) and evidence.image is image
            and evidence.hit and evidence.kind == "detail_capture"):
        return _atoms(evidence.all_items)
    return ()


class GrowthObservation(NamedTuple):
    """Provenance retained only while confirming a missing growth amount."""

    image: Any
    sources: tuple[Any, ...]
    contacts: int
    captured: float
    title: tuple[int, int, int, int]

    @classmethod
    def current(cls, port, key, image, card_id, token, released, captured, *, binding=None):
        snapshot = current_detail_sources(port, image)
        contacts = getattr(port, "_card_transaction_contact_counts", {}).get(key)
        if (snapshot is None or snapshot[:3] != (key, token, card_id) or contacts not in (1, 2)
                or released is None or captured is None or captured <= released
                or getattr(port, "_card_detail_last_contact_released_at", {}).get(key) != released
                or getattr(port, "_card_detail_capture_started_at", {}).get(key) != captured):
            return None
        sources = snapshot[3]
        if binding is not None and (
            binding.detail_image is not image or (binding.key, binding.transaction_token, binding.card_id) != snapshot[:3]
            or len(binding.source_frames) != len(sources)
            or any(a is not b for a, b in zip(binding.source_frames, sources, strict=True))
        ):
            return None
        name = port.catalog.skill_card_title(card_id)
        titles = [box for text, box in _captured_atoms(port, image) if text.strip() == name]
        if len(titles) != 1:
            return None
        return cls(image, sources, contacts, captured, titles[0])

    def confirms(self, previous: GrowthObservation) -> bool:
        return (
            self.image is not previous.image and self.captured > previous.captured
            and self.contacts == previous.contacts and _same_position(self.title, previous.title)
            and all(a is b for a, b in zip(self.sources, previous.sources, strict=True))
        )


class TierConflict(ArenaReaderError):
    """A single exposure can be discarded, but never used as an independent vote."""

    def __init__(self, error, dispute: TierDispute, image, snapshot, contacts):
        super().__init__(error.code, error.detail, retry_whole_read=False)
        self.dispute = dispute
        self.images = [image]
        self.snapshot = snapshot
        self.contacts = contacts
        self.removed = None

    def same_opening(self, port, key, image, token, released):
        snapshot = current_detail_sources(port, image)
        return (
            snapshot is not None and snapshot[:3] == self.snapshot[:3] == (key, token, self.dispute.card_id)
            and all(a is b for a, b in zip(snapshot[3], self.snapshot[3], strict=True))
            and getattr(port, "_card_transaction_contact_counts", {}).get(key) == self.contacts
            and getattr(port, "_card_detail_last_contact_released_at", {}).get(key) == released
        )

    def clears(self, port, image):
        if any(image is previous for previous in self.images):
            return False
        lost = self.dispute.cleared_by(_captured_atoms(port, image), port.catalog)
        if lost is None or self.removed is not None and self.removed != lost:
            return False
        self.images.append(image)
        self.removed = lost
        return True


class SplitTierConflict(TierConflict):
    """Two complete, positioned values. An incomplete number never qualifies."""


def _tier_source(port, image, card_id, atoms):
    snapshot = current_detail_sources(port, image)
    if snapshot is None or snapshot[2] != card_id or not hasattr(port.catalog, "competing_effect_atoms"):
        return None
    contacts = getattr(port, "_card_transaction_contact_counts", {}).get(snapshot[0])
    if contacts not in (1, 2) or not atoms or _captured_atoms(port, image) != atoms:
        return None
    return snapshot, contacts


def refreshable_tier_conflict(port, error, image, card_id, title, roi, native, projected, observations):
    raw = _atoms(native)
    source = _tier_source(port, image, card_id, raw)
    if source is None:
        return None
    cause = error.__cause__
    growth_conflict = (
        isinstance(cause, ConflictingEffectTiers) and cause.customization_id is not None
        and cause.customization_id in port.catalog.independent_growth_targets(card_id).values()
    )
    dispute = tier_dispute(
        raw, _atoms(projected), (_text(title), _box(title)), roi, port.catalog, card_id,
        growth_clearance=cleared_growth_row if growth_conflict else None,
    )
    if dispute is None:
        return None
    if dispute.exterior is not None:
        if not observations:
            # Only the ordinary merge provides the independent full and local
            # agreement required for an exterior value.
            return None
        try:
            port.catalog.merge_compatible_effect_detail_views(card_id, observations)
        except ArenaCatalogError:
            return None
    return TierConflict(error, dispute, image, *source)


def check_enhanced_tiers(port, image, card_id, title, roi, native, projected):
    """An empty ordinary crop cannot turn two visible tiers into a single vote."""
    error = ArenaReaderError(
        "skill_card_detail_effect_view_conflict", "enhanced effect reading still has two competing values",
    )
    conflict = refreshable_tier_conflict(port, error, image, card_id, title, roi, native, projected, ())
    if conflict is not None:
        raise conflict
    if unresolved_split_tiers(port, card_id, native, projected, _box(title), roi):
        raise error


def cached_source_stat_matches(port: DetailEffectOcrPort, detail_image: Any, digit: Any) -> bool:
    snapshot = current_detail_sources(port, detail_image)
    if snapshot is None:
        return False
    _, _, _, sources = snapshot
    signature = (_text(digit).strip(), _box(digit))
    matches = 0
    for source in sources:
        evidence = port._cached_full_frame_ocr_evidence(source)
        if (isinstance(evidence, _FullFrameOcrEvidence) and evidence.image is source and evidence.hit
                and evidence.kind != "derived_roi"
                and sum((_text(item).strip(), _box(item)) == signature for item in evidence.all_items) == 1):
            matches += 1
    return matches >= 2


def repaired_full_effect_text(
    port: DetailEffectOcrPort, full_items: Sequence[Any], local_items: Sequence[Any], repair: EffectBodyRecovery, title_box, roi,
    *, excluded: Sequence[Any] = (), deferred: Sequence[Any] = (),
) -> str:
    """Preserve outer semantic evidence when replacing a failed local view.

    Only exact, unique local atoms licensed by the existing error recovery
    may change. Cropping must not erase a conflicting effect elsewhere.
    """
    signatures = [(_text(item), _box(item)) for item in full_items]
    replacements = {(_text(local_items[index]), _box(local_items[index])): value
                    for index, _, value in repair.replacements}
    separated = {(_text(item), _box(item)) for item in (*excluded, *deferred)}
    local_signatures = {(_text(item), _box(item)) for item in local_items}
    occurrences = Counter(signatures) if separated or replacements else None
    local, outer = [], []
    for item, signature in zip(full_items, signatures, strict=True):
        unique = occurrences is not None and occurrences[signature] == 1
        if unique and signature in separated:
            continue
        (local if signature in local_signatures else outer).append(
            {"text": replacements[signature], "box": _box(item)}
            if unique and signature in replacements else item)
    # Determine the reading region before ordering: a remote attribute
    # label must not be inserted between a local effect and its operand.
    # Outer atoms remain available to the same catalog conflict check.
    ordered = (*ordered_effect_atoms(port, local, title_box, roi), *ordered_effect_atoms(port, outer))
    return "\n".join((
        *(text for text, _ in separate_cross_column_target_growth(ordered)),
        *isolated_numeric_atom_lines(deferred),
    ))


def isolated_numeric_atom_lines(items: Sequence[Any]) -> tuple[str, ...]:
    return tuple(f"{NUMERIC_TOKEN_BOUNDARY}{_text(item)}{NUMERIC_TOKEN_BOUNDARY}" for item in items)


def ordered_effect_atom_text(port: DetailEffectOcrPort, items: Sequence[Any], title_box=None, roi=None) -> str:
    """Restore local reading order without concatenating numeric atoms.

    This is restricted to failed detail views already bound to one title.
    Keeping each atom on its own line lets the catalog retain its existing
    digit-to-digit lexical boundary protection.
    """
    ordered = ordered_effect_atoms(port, items, title_box, roi)
    return "\n".join(text for text, _ in separate_cross_column_target_growth(ordered))


def ordered_effect_atoms(port: DetailEffectOcrPort, items: Sequence[Any], title_box=None, roi=None):
    assert_effect_numeric_atom_boundaries(items)
    ordered = tuple(atom for _, _, atoms in port._spatial_ocr_rows(items) for atom in atoms)
    if title_box is not None:
        ordered = assemble_wrapped_target_growth(ordered, title_box, roi)
    return ordered
