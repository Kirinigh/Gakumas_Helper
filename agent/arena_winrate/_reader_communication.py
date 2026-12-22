"""Communication overlays on card frames that normally require no text read."""

from __future__ import annotations

import re

import numpy as np

from agent.live_decision.simd_ocr import limit_ocr_deadline

from .recovery import ARENA_LOADING_TEXT, error_retry_box
from ._reader_io import read_screen_ocr
from ._reader_visual import _text

# A missing control or a broken OCR line must not make the blurred member
# behind the question evidence of recovery. These fragments NEVER authorize input.
_RETRY_FRAGMENT = re.compile(r"通信エラ|FBR_ERR_|リトライ|再試行|再接続|^はい$|^×?キャンセル$|^Retry$", re.I)


def possible_retry_panel(image) -> bool:
    """Cheap hint only. The bottom sheet is anchored to the width of the game."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
        return False
    h, w = image.shape[:2]
    if w < 16 or h < w:
        return False
    # The unobstructed right margin of the message is white, even when its
    # left side has a long error code. Most card frames end the check here.
    if min(image[h - round(w * 0.28), round(w * 0.86), :3]) < 210:
        return False
    # Look for a warm horizontal header above it. Leave the left (title)
    # and right (decoration) ends out. A match asks for OCR, never a tap.
    for offset in (0.48, 0.54, 0.42):
        y = h - round(w * offset)
        for x in (0.40, 0.62):
            blue, green, red = map(int, image[y, round(w * x), :3])
            if not (red >= 195 and green >= 110 and red - blue >= 75 and green - blue >= 25):
                break
        else:
            return True
    return False


def _has_blocking_text(items) -> bool:
    return any(
        _RETRY_FRAGMENT.search(_text(row).strip()) or re.match(ARENA_LOADING_TEXT, _text(row)) for row in items
    )


def confirm_reader_page(state, image, items=()) -> None:
    """Called only after the caller's positive page or multi-frame source proof."""
    if state is None or not state.communication_retry_attempted or image is None or getattr(image, "size", 1) == 0:
        return
    if possible_retry_panel(image) or _has_blocking_text(items):
        return
    state.communication_retry_attempted = False
    state.last_retry_dialog_seen = False


def card_communication_pending(backend, image, *, clock, deadline: float) -> bool:
    """Consume only this frame. Keep the caller's deadline and existing click guard."""
    if not possible_retry_panel(image):
        return False
    if clock.monotonic() >= deadline:
        return True
    backend._increment("arena_communication_panel_ocr_reads")
    with limit_ocr_deadline(deadline, clock=clock.monotonic):
        rows = read_screen_ocr(
            getattr(backend, "context", None), backend._ocr, image,
            lambda items: error_retry_box(items) is not None,
        )
    if clock.monotonic() >= deadline:
        return True
    if backend._retry_transient_communication_items(rows):
        return True
    # Ambiguous questions cannot be acted on or serve as a clean card frame.
    return not rows or _has_blocking_text(rows)
