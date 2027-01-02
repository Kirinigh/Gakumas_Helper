"""Independent effect rows must be visible in one card detail view."""

import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from agent.arena_winrate import ArenaReaderError, ArenaCatalogError, ArenaEntityCatalog
from agent.arena_winrate._reader_visual import (
    _spatial_ocr_rows,
    _title_anchored_effect_roi,
    _background_parameter_column_left,
)
from agent.arena_winrate._detail_effect_ocr import DetailEffectOcr
from agent.arena_winrate._detail_capture_evidence import _FullFrameOcrEvidence
from agent.arena_winrate._reader_card_customizations import CardCustomizationsReader
from agent.arena_winrate._skill_card_effect_recovery import recover_skill_effect_body

KEY = (0, 2)
BASE = ("集中+2", (95, 89, 110, 24))
EXTRA = ("集中+2", (111, 117, 74, 28))
HEADER = (
    ("のんびりすやすや+", (34, 25, 209, 26)),
    ("以降の3ターンの間、ターン終", (51, 59, 295, 23)),
    ("了時、", (35, 89, 70, 24)),
)
TAIL = (("好調2ターン", (111, 149, 116, 24)), ("重複不可試験・ステージ中1回", (35, 179, 280, 23)))
REAL = (*HEADER, BASE, EXTRA, ("★", (54, 122, 17, 17)), *TAIL)

# Controlled 890 layout using the bundled condition and literals, not live OCR.
CONDITION = ("集中が9以下の場合、好調2ターン", (35, 118, 308, 25))
GOOD = ("好調2ターン", (111, 149, 118, 24))
CONTROL = (
    ("競争原理+", (34, 25, 140, 28)), ("好調3ターン", (51, 58, 120, 24)),
    ("好調が4ターン以上の場合、集中+2", (35, 88, 310, 24)), CONDITION, GOOD,
    ("スコア+6", (111, 178, 91, 24)),
)


@pytest.fixture(scope="module")
def catalog():
    definitions = Path(__file__).resolve().parents[1] / "assets/data/customizations.json"
    additions = json.loads(definitions.read_bytes())
    base = dict(
        type="mental", limit=1, rarity="R", plan="sense", unlockPlv=2, upgraded=True,
        unique=False, sourceType="produce", pIdolId="", forceInitialHand=False,
        conditions="", cost="cost-=2", effects="",
    )
    cards = (
        dict(base, id=864, name=HEADER[0][0], rarity="SR", cost="cost-=0", availableCustomizations="83,18,14",
             actions="at:endOfTurn { concentration+=2; ttl:3 }", unique=True, sourceType="support"),
        dict(base, id=890, name=CONTROL[0][0], availableCustomizations="3,70,14",
             actions="goodConditionTurns+=3; if:goodConditionTurns>=4 { concentration+=2 }; "
                     "if:concentration<=9 { goodConditionTurns+=2 }"),
    )
    return ArenaEntityCatalog(cards, tuple(row for row in additions if row["id"] in (3, 14, 18, 70, 83)))


def test_base_literal_needs_a_separate_row_for_direct_positive_evidence(catalog):
    entities = catalog
    card = entities._cards_by_id[864]
    match = entities._effective_detail_matcher(card, 18)
    assert match("集中+2", 0) and match("集中+2", 1)
    assert not match("", 0) and not match("", 1)
    assert entities._customization_evidence_carrier(card, 18, 1, {"18": 1}) == "detail_positive"
    assert entities._customization_evidence_carrier(card, 18, 0, {}) == "badge_constraint_only"


def _growth_replay(catalog, card_id, records, original_value, derived_value):
    atoms = tuple({"text": text, "box": box} for text, box in records)
    title = next(atom for atom in atoms if atom["text"] == catalog.skill_card_title(card_id))
    raw = "\n".join(text for text, _ in records)
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    roi = _title_anchored_effect_roi(720, 1280, title["box"])
    cache = {id(image): _FullFrameOcrEvidence(image, "detail_capture", True, atoms, atoms)}
    port = SimpleNamespace(
        catalog=catalog,
        _card_detail_images={KEY: image},
        _card_detail_open_ids={KEY: card_id},
        _skill_detail_visual_ids=Mock(return_value=(card_id,)),
        _skill_card_frame_title_pattern=lambda _frame, card_id: catalog.skill_card_title_anchor_pattern(card_id),
        _skill_card_title_anchor_evidence=lambda _frame, _pattern: ([title], atoms),
        _cached_full_frame_ocr_evidence=lambda frame: cache.get(id(frame)),
        _with_full_frame_ocr_kind=lambda _kind, operation, frame, **kwargs: operation(frame, **kwargs),
        _title_anchored_effect_roi=_title_anchored_effect_roi,
        _background_parameter_column_left=_background_parameter_column_left,
        _spatial_ocr_rows=_spatial_ocr_rows,
        _check_cancelled=Mock(),
        _increment=Mock(),
        _add_timing=Mock(),
    )
    reader = DetailEffectOcr(
        port, clock=SimpleNamespace(perf_counter=lambda: 0.0), logger=Mock(),
        recover_distant_number_text=Mock(side_effect=AssertionError("unexpected numeric recovery")),
        recover_wrapped_signed_text=Mock(side_effect=AssertionError("unexpected signed recovery")),
        recover_skill_effect_body=recover_skill_effect_body,
    )
    port._title_anchored_effect_roi_without_background_parameters = reader._title_anchored_effect_roi_without_background_parameters
    port._merge_skill_card_effect_detail_views = reader._merge_skill_card_effect_detail_views
    reader._domain_for_frame = Mock(side_effect=AssertionError("wrapped text cannot require pixel attribution"))

    def observe(frame, **_kwargs):
        if frame is image:
            return raw
        # Reuse the logged atoms as controlled derived observations. This
        # checks the exact crop scale and projection, without running OCR.
        left, top, width, height = roi
        assert frame.shape[:2] == (height * 2, width * 2)
        projected = tuple(
            {
                "text": derived_value if text == original_value else text,
                "box": (2 * (x - left), 2 * (y - top), 2 * w, 2 * h),
            }
            for text, (x, y, w, h) in records
            if text != original_value or derived_value is not None
            if left <= x and top <= y and x + w <= left + width and y + h <= top + height
        )
        cache[id(frame)] = _FullFrameOcrEvidence(frame, "derived_roi", True, projected, projected)
        return "\n".join(atom["text"] for atom in projected)

    port._full_ocr_text = Mock(side_effect=observe)
    return reader, image, atoms, raw


def detail(catalog, card_id, records):
    reader, image, atoms, _ = _growth_replay(catalog, card_id, records, None, None)
    port = reader.port
    port._confirm_clicked_skill_card_id = lambda text, *_a, **_kw: catalog.confirm_clicked_skill_card_by_exact_title(
        text.splitlines()[0],
    )
    port._skill_card_source_box = Mock(return_value=None)
    port._measure_optional_card_face_generic_cost = Mock(return_value=None)
    port._card_detail_texts = {KEY: reader._skill_card_detail_ocr_text(image, phase="open", key=KEY)}
    return reader, image, atoms


def resolve(reader, card_id, *, count=None, text=None):
    workflow = CardCustomizationsReader(reader.port, logger=None, clock=None, validate_cost_fallback=None)
    return workflow._resolve_clicked_card_text(
        (card_id,), reader.port._card_detail_texts[KEY] if text is None else text,
        expected_customization_count=count, key=KEY,
        allow_zero_without_badge_count=True, allow_auxiliary_badge_glyph=False,
    )


@pytest.mark.parametrize(("card_id", "records", "expected"), (
    (864, REAL, {"18": 1, "14": 1}),
    (864, (*HEADER, ("M集中+2", (100, 89, 105, 24)), EXTRA, *TAIL), {"18": 1, "14": 1}),
    (864, (*HEADER[:2], ("了時、集中+2", (34, 86, 171, 27)), EXTRA, *TAIL), {"18": 1, "14": 1}),
    (864, (*REAL, ("集中+2", (401, 117, 74, 28))), {"18": 1, "14": 1}),
    (864, (*REAL, EXTRA), {"18": 1, "14": 1}),
    (890, CONTROL, {"3": 1, "14": 1}),
    (890, (*CONTROL[:2], ("集中+3", (111, 88, 74, 24)), *CONTROL[3:]), {"3": 1, "70": 1, "14": 1}),
))
def test_separate_rows_resolve_and_certify_from_one_observation(catalog, card_id, records, expected):
    reader, image, atoms = detail(catalog, card_id, records)
    assert reader._simd_detail_view_complete(image, atoms, (card_id,))
    for count in (None, sum(expected.values())):
        resolved = resolve(reader, card_id, count=count)
        assert resolved.customizations == expected
        assert resolved.detail_evidence_mode == "positive_unique"
    reader.port._full_ocr_text.assert_called_once()


@pytest.mark.parametrize(("card_id", "records"), (
    (864, (*HEADER, BASE, *TAIL)),
    (864, (*HEADER, BASE, BASE, *TAIL)),
    (864, (*HEADER, BASE, ("集中+2", (110, 92, 74, 21)), *TAIL)),
    (864, (*HEADER, ("集中+2集中+2", BASE[1]), *TAIL)),
    (864, (*HEADER, BASE, ("集中+2", (403, 117, 74, 28)), *TAIL)),
    (864, (*HEADER, BASE, ("集中+20", EXTRA[1]), *TAIL)),
    (864, (*HEADER, BASE, EXTRA, ("集中+20", (111, 148, 90, 24)), *TAIL)),
    (864, (*HEADER, BASE, *TAIL, ("集中+2", (111, 221, 74, 28)))),
    (890, (*CONTROL[:4], CONTROL[-1])),
    (890, (*CONTROL[:4], ("好調2ターン", (197, 119, 118, 24)), CONTROL[-1])),
    (890, (*CONTROL[:4], ("絶好調2ターン", GOOD[1]), CONTROL[-1])),
))
def test_one_row_does_not_prove_an_addition_even_with_a_second_view(catalog, card_id, records):
    reader, image, atoms = detail(catalog, card_id, records)
    assert not reader._simd_detail_view_complete(image, atoms, (card_id,))
    with pytest.raises(ArenaReaderError, match="skill_card_detail_ambiguous"):
        resolve(reader, card_id)
    assert resolve(reader, card_id, count=1).customizations == ({"14": 1} if card_id == 864 else {"3": 1})
    constrained = resolve(reader, card_id, count=2)
    assert constrained.resolution_source == "badge_constrained"
    if card_id == 864:
        assert constrained.detail_evidence_mode == "negative_dependent"
    else:
        # The score and unchanged concentration exclude both alternatives
        # only if an independent count of two has already been supplied.
        assert constrained.customizations == {"3": 1, "14": 1}
        assert constrained.detail_evidence_mode == "positive_unique"
    crop = reader._skill_card_title_anchored_effect_roi_text(image, card_id)
    merged = catalog.merge_compatible_effect_detail_views(card_id, (reader.port._card_detail_texts[KEY], crop))
    with pytest.raises(ArenaCatalogError):
        catalog.resolve_effective_customizations_unconstrained(card_id, merged)


@pytest.mark.parametrize("enhanced", (False, True))
def test_each_crop_can_supply_two_rows_without_borrowing_an_occurrence(catalog, enhanced):
    reader, image, _ = detail(catalog, 864, REAL)
    crop = (reader._skill_card_title_anchored_enhanced_effect_roi_text if enhanced
            else reader._skill_card_title_anchored_effect_roi_text)(image, 864)
    merged = catalog.merge_compatible_effect_detail_views(864, (str(crop), crop))
    assert resolve(reader, 864, text=merged).customizations == {"18": 1, "14": 1}
    assert resolve(reader, 864, text=merged, count=2).detail_evidence_mode == "positive_unique"


def test_boxes_cannot_certify_a_different_capture_or_unbound_ocr(catalog):
    reader, image, _ = detail(catalog, 864, REAL)
    with pytest.raises(ArenaReaderError, match="skill_card_detail_ambiguous"):
        resolve(reader, 864, text=reader.port._card_detail_texts[KEY] + "\n")
    reader.port._card_detail_images[KEY] = image.copy()
    with pytest.raises(ArenaReaderError, match="skill_card_detail_ambiguous"):
        resolve(reader, 864)


def test_weaker_crop_cannot_erase_two_complete_native_rows(catalog):
    # The base atom is prefixed on the native frame. The crop omits only the
    # standalone second occurrence. A merge must preserve the native proof.
    native = (*HEADER, ("M集中+2", BASE[1]), EXTRA, *TAIL)
    reader, image, _, _ = _growth_replay(catalog, 864, native, EXTRA[0], None)
    merged = reader._skill_card_title_anchored_effect_roi_text(image, 864)
    assert catalog.resolve_effective_customizations_unconstrained(864, merged) == {"18": 1, "14": 1}


def test_two_partial_views_supply_no_second_row(catalog):
    raw = "\n".join(text for text, _ in (*HEADER, BASE, *TAIL))
    crop = "\n".join(text for text, _ in (HEADER[0], EXTRA, *TAIL))
    combined = catalog.merge_compatible_effect_detail_views(864, (raw, crop))
    with pytest.raises(ArenaCatalogError):
        catalog.resolve_effective_customizations_unconstrained(864, combined)


@pytest.mark.parametrize(("card_id", "base", "extra"), (
    (864, (*HEADER, BASE), EXTRA),
    (890, CONTROL[:4], GOOD),
))
def test_zero_identity_probe_rejects_only_the_independently_repeated_positive(catalog, card_id, base, extra):
    reader, _, _ = detail(catalog, card_id, (*base, base[-1]))
    assert resolve(reader, card_id, count=0).customizations == {}
    reader, _, _ = detail(catalog, card_id, (*base, extra))
    assert resolve(reader, card_id).customizations == ({"18": 1} if card_id == 864 else {"14": 1})
    with pytest.raises(ArenaReaderError, match="skill_card_detail_ambiguous"):
        resolve(reader, card_id, count=0)
