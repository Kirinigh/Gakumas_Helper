"""Synthetic communication overlays and independent recovery incidents."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.arena_winrate.recovery import error_retry_box
from agent.arena_winrate._reader_communication import confirm_reader_page, card_communication_pending


def retry_rows():
    # The native reader drops the long vowel in the header of the idle timeout.
    return [
        SimpleNamespace(text=text, box=box)
        for text, box in (
            ("通信エラ", (50, 913, 136, 45)),
            ("リトライしますか?", (58, 1004, 214, 26)),
            ("(FBR_ERR_IDLE_TIMEOUT)", (55, 1041, 336, 27)),
            ("キャンセル", (164, 1142, 148, 34)),
            ("はい", (491, 1142, 63, 35)),
        )
    ]


def member_frame(*, dialog=False, height=1280, width=720):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if dialog:
        image[905:969, 27:693] = (70, 190, 255)
        image[975:1160, 27:693] = 255
        image[1118:1200, 370:628] = (60, 148, 255)
    return image


@pytest.mark.parametrize("change", ["none", "purchase", "exit", "double", "prefix", "overlap", "other_title", "two_yes"])
def test_simd_cancel_icon_stays_bound_to_one_explicit_retry_confirmation(change):
    rows = retry_rows()
    rows[-2] = SimpleNamespace(text="×キャンセル", box=(106, 1139, 209, 42))
    if change == "purchase":
        rows[1].text = "購入しますか？"
    elif change == "exit":
        rows[1].text = "終了しますか？"
    elif change == "double":
        rows.append(retry_rows()[-2])
    elif change == "prefix":
        rows[-2].text = "別の×キャンセル"
    elif change == "overlap":
        rows[-2].box = (350, 1139, 209, 42)
    elif change == "other_title":
        rows[0].text = "確認"
    elif change == "two_yes":
        rows.append(rows[-1])
    assert error_retry_box(rows) == (rows[-1].box if change == "none" else None)


def test_only_a_verified_clear_page_rearms_the_reader():
    state = SimpleNamespace(communication_retry_attempted=True, last_retry_dialog_seen=True)
    clear = member_frame()
    dialog = member_frame(dialog=True)
    for frame, items in ((None, ()), (dialog, ()), (clear, retry_rows())):
        confirm_reader_page(state, frame, items)
        assert state.communication_retry_attempted and state.last_retry_dialog_seen
    confirm_reader_page(state, clear)
    assert not state.communication_retry_attempted and not state.last_retry_dialog_seen


def test_expired_reader_does_not_ocr_or_retry():
    clock = SimpleNamespace(monotonic=lambda: 5)
    assert card_communication_pending(object(), member_frame(dialog=True), clock=clock, deadline=5)
    assert not card_communication_pending(object(), member_frame(), clock=clock, deadline=5)
