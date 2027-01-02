"""No image archives or controller required."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.arena_winrate._p_item_detail_evidence import p_item_body_support, complete_p_item_body
from agent.arena_winrate._p_item_detail_decorations import _same_frame_mark_match


@pytest.mark.parametrize(("support", "body", "complete"), [
    ("title", False, False),
    ("reference_difference", True, False),
    ("complete_reference_positive", True, True),
])
def test_provisional_body_support_cannot_confirm_a_numeric_reread(support, body, complete):
    result = SimpleNamespace(status="unique", ids=(1,), diagnostics={"positive_support": {1: (support,)}})
    assert p_item_body_support(result) is body
    assert complete_p_item_body(result) is complete
    result.status = "ambiguous"
    assert not p_item_body_support(result) and not complete_p_item_body(result)


def test_marks_require_matching_pixels_in_the_same_frame():
    image = np.zeros((70, 60, 3), dtype=np.uint8)
    a, b = {"box": (10, 10, 10, 10)}, {"box": (10, 40, 10, 10)}
    assert _same_frame_mark_match(image, a, b, (60, 70)) is None
    image[12:18, 14:16] = 255
    image[42:48, 14:16] = 255
    assert _same_frame_mark_match(image, a, b, (60, 70)) is not None
    image[40:50, 10:20] = 0
    image[44:46, 12:18] = 255
    assert _same_frame_mark_match(image, a, b, (60, 70)) is None
