from __future__ import annotations

import cv2
import numpy as np
import pytest

from agent.p_item_recognition import (
    PItemReferenceRuntime,
    PItemRenderedReferenceGallery,
    PItemReferenceAccelerationProfile,
)


def _reference(colour: tuple[int, int, int], *, marker: bool = False) -> np.ndarray:
    image = np.full((130, 130, 3), 250, dtype=np.uint8)
    cv2.rectangle(image, (7, 7), (122, 122), (45, 45, 45), 4)
    cv2.rectangle(image, (20, 20), (110, 110), colour, -1)
    cv2.circle(image, (65, 65), 27, (20, 20, 20), -1)
    if marker:
        cv2.rectangle(image, (100, 4), (126, 28), (30, 240, 30), -1)
    return image


def _frame(
    reference: np.ndarray,
    *,
    box: tuple[int, int, int, int],
    frame_size: tuple[int, int] = (240, 360),
) -> np.ndarray:
    frame_width, frame_height = frame_size
    image = np.full((frame_height, frame_width, 3), 245, dtype=np.uint8)
    x, y, width, height = box
    image[y : y + height, x : x + width] = cv2.resize(
        reference,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    return image


def _gallery(
    ids: tuple[int, ...] = (71, 72),
    references: tuple[np.ndarray, ...] | None = None,
) -> PItemRenderedReferenceGallery:
    references = references or (
        _reference((30, 80, 220)),
        _reference((220, 80, 30)),
    )
    return PItemRenderedReferenceGallery(
        ids,
        np.stack(references),
        runtime=PItemReferenceRuntime(
            content_generation_max_mean_abs_error=0.2,
            identity_minimum_similarity=0.60,
            identity_minimum_margin=0.01,
        ),
    )


@pytest.mark.parametrize("coarse_guard", [False, True])
@pytest.mark.parametrize(
    ("small_score", "small_size", "expected", "outcome"),
    [
        (.92, 54, 72, "accepted"),
        (.795, 54, 71, "threshold_unresolved"),
        (.92, 52, 71, "boundary_unresolved"),
    ],
)
def test_accepted_scale_review_needs_a_qualified_smaller_winner(
    monkeypatch, coarse_guard, small_score, small_size, expected, outcome,
):
    from dataclasses import replace

    from agent.p_item_recognition.reference import PItemReferenceHit, _PItemCoarseFineResult

    gallery = _gallery()
    gallery.runtime = replace(
        gallery.runtime,
        identity_minimum_similarity=.65,
        identity_minimum_margin=.01,
        coarse_fine_profiles=(PItemReferenceAccelerationProfile(240, 360, 64, 64, -6, 5, 5),),
    )
    box = (50, 90, 64, 64)
    image = _frame(gallery.rendered_bgr[0], box=box)
    baseline = (
        PItemReferenceHit(71, .79, (58, 58), (0, 0)),
        PItemReferenceHit(72, .778, (58, 58), (0, 0)),
    )
    monkeypatch.setattr(gallery, "_rank_full", lambda *a, **kw: baseline)
    monkeypatch.setattr(
        gallery, "_rank_coarse_fine", lambda *a, **kw: _PItemCoarseFineResult(baseline, coarse_guard),
    )
    calls = []

    def bounded(*args, **kwargs):
        calls.append((args, kwargs["deltas"], kwargs["candidate_indexes"]))
        return (PItemReferenceHit(72, small_score, (small_size, small_size), (4, 5)),)

    monkeypatch.setattr(gallery, "_rank_candidates", bounded)
    inputs = ((image,) * 3, box)
    options = {"plan": "sense", "eligible_p_item_ids": frozenset({71, 72})}
    original = gallery.classify(*inputs, **options)
    assert original.p_item_id == 71 and original.scale_fallback is None
    assert calls == []

    def review(decision):
        return decision.margin is not None and decision.margin <= .02

    result = gallery.classify(*inputs, **options, review_accepted_scale=review)
    assert result.p_item_id == expected
    assert result.scale_fallback["accepted_review"] is True
    assert result.scale_fallback["original_id"] == 71
    assert result.scale_fallback["outcome"] == outcome
    assert len(calls) == 1
    assert calls[0][0][0] is image and calls[0][0][1] == box
    assert calls[0][1:] == ((-12, -10, -8), (0, 1))

    blocked = gallery.classify(*inputs, **options, review_accepted_scale=review, allow_scale_fallback=False)
    assert blocked == original and len(calls) == 1
