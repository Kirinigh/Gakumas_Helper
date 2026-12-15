from types import SimpleNamespace

import pytest

from agent.arena_winrate.rating_points import (
    rating_reward_roi,
    read_arena_rating,
    read_rating_reward,
    arena_rating_header_roi,
)


def _row(text, x, y, width, height):
    return SimpleNamespace(text=text, box=(x, y, width, height))


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # OCR output from the public Grade 7 reward page, scaled to 720×1600.
        ([_row("5,371 +90", 270, 838, 245, 56)], {"total": 5371, "delta": 90}),
        ([_row("5,371", 273, 840, 151, 49), _row("+90", 429, 845, 77, 39)],
         {"total": 5371, "delta": 90}),
        ([_row("５，３７１", 273, 840, 151, 49), _row("−", 429, 843, 20, 37),
          _row("９０", 453, 843, 52, 41)], {"total": 5371, "delta": -90}),
        ([_row("5,371 -0", 270, 838, 216, 56)], {"total": 5371, "delta": 0}),
    ],
)
def test_finish_reads_first_reward_row(rows, expected):
    surrounding_rows = [
        _row("Pt", 208, 840, 83, 52),
        _row("288", 259, 708, 197, 31),
        _row("860", 299, 946, 96, 48),
        _row("+10", 412, 950, 73, 41),
        _row("ファン数+1,023", 241, 1051, 255, 35),
    ]
    assert read_rating_reward(rows + surrounding_rows, width=720, height=1600) == expected


def test_finish_accepts_a_label_and_both_numbers_merged_into_one_ocr_row():
    rows = [_row("Ｐｔ ５，３７１ ＋９０", 208, 838, 306, 56)]
    assert read_rating_reward(rows, width=720, height=1600) == {"total": 5371, "delta": 90}


@pytest.mark.parametrize(
    "rows",
    [
        [_row("90,111Pt+", 272, 838, 160, 49), _row("+90", 429, 845, 77, 39)],
        [_row("5,371", 273, 840, 151, 49), _row("+10", 412, 950, 73, 41)],
        [_row("5,371", 273, 840, 151, 49), _row("+90", 429, 874, 77, 28)],
        [_row("5,371 90", 273, 840, 242, 49)],
        [_row("5,37 +90", 273, 840, 230, 49)],
        [_row("5,371 +90", 273, 840, 230, 49), _row("5,371 +80", 274, 840, 229, 49)],
        [_row("5,371 +90", 34, 840, 240, 49)],
        [_row("ファン数 +1,023", 241, 841, 255, 35)],
    ],
)
def test_finish_ignores_stage_scores_other_rewards_partial_and_ambiguous_rows(rows):
    assert read_rating_reward([_row("Pt", 208, 840, 83, 52), *rows], width=720, height=1600) is None


@pytest.mark.parametrize(
    "anchors",
    [
        [],
        [_row("Pt", 208, 946, 70, 49)],
        [_row("Pt", 260, 840, 45, 49)],
        [_row("Pt", 208, 840, 83, 52), _row("Pt", 212, 946, 50, 50)],
        [_row("Pt", 208, 840, 83, 52), _row("Pt", 215, 840, 55, 50)],
    ],
)
def test_finish_does_not_treat_an_unlabelled_amount_as_rating_reward(anchors):
    aligned_amount = _row("860 +10", 299, 840, 198, 49)
    assert read_rating_reward([*anchors, aligned_amount], width=720, height=1600) is None


@pytest.mark.parametrize(("width", "height", "offset"), [(720, 1280, 195), (720, 1600, 38), (1080, 1920, 38)])
def test_finish_roi_and_reader_share_frame_coordinates(width, height, offset):
    scale = width / 720
    x, y, w, h = rating_reward_roi(width, height)
    box = (round(208 * scale), round(height / 2 + offset * scale), round(307 * scale), round(56 * scale))
    assert x <= box[0] and box[0] + box[2] <= x + w
    assert y <= box[1] and box[1] + box[3] <= y + h
    assert read_rating_reward([{"text": "Pt 5,371 +90", "box": iter(box)}], width=width, height=height) == {
        "total": 5371, "delta": 90,
    }


_CARD_ANCHORS = ((76, 596, 121, 33), (76, 792, 121, 33), (76, 988, 121, 33))


def test_main_reads_synthetic_player_header_and_keeps_rating_fields_separate():
    rows = [
        _row("5/5", 582, 29, 58, 26),
        _row("2025/04/10 04:59 まで", 430, 113, 239, 28),
        _row("104", 542, 155, 129, 58),
        _row("(4,135Pt)", 533, 218, 143, 38),
        _row("3,559Pt", 523, 268, 111, 37),
        _row("4,870", 586, 333, 69, 23),
        _row("+142Pt", 563, 566, 98, 33),
        _row("+115Pt", 561, 764, 99, 32),
        _row("+79Pt", 569, 960, 93, 35),
    ]
    assert read_arena_rating(rows, width=720, height=1280, opponent_boxes=_CARD_ANCHORS) == {
        "total": 4135, "attempts": 5, "season_end": "2025/04/10 04:59",
        "win_previews": [142, 115, 79],
    }
    x, y, w, h = arena_rating_header_roi(720, 1280)
    for row in (rows[0], rows[1], rows[3]):
        row_x, row_y, row_w, row_h = row.box
        assert x <= row_x and row_x + row_w <= x + w
        assert y <= row_y and row_y + row_h <= y + h


@pytest.mark.parametrize(("text", "expected"), [("０／５", 0), ("５／５", 5), ("6/5", None), ("1/4", None)])
def test_main_attempt_bounds_and_no_opponents_on_last_round(text, expected):
    rows = [
        _row(text, 582, 29, 58, 26),
        _row("（３，２１３ Ｐｔ）", 531, 218, 143, 38),
    ]
    assert read_arena_rating(rows, width=720, height=1280) == {
        "total": 3213, "attempts": expected, "season_end": None, "win_previews": [],
    }


def test_main_reassembles_single_line_fragments_and_allows_equal_separate_previews():
    rows = [
        _row("２０２５／０４／１０", 429, 113, 131, 28),
        _row("０４：５９", 567, 113, 63, 28),
        _row("まで", 639, 113, 29, 28),
        _row("（４，１３５", 532, 218, 92, 38),
        _row("Ｐｔ）", 629, 219, 41, 36),
        _row("＋", 565, 566, 17, 33),
        _row("９０", 587, 566, 34, 33),
        _row("Ｐｔ", 627, 568, 28, 32),
        _row("+90Pt", 565, 764, 95, 32),
    ]
    assert read_arena_rating(rows, width=720, height=1280, opponent_boxes=_CARD_ANCHORS) == {
        "total": 4135, "attempts": None, "season_end": "2025/04/10 04:59",
        "win_previews": [90, 90, None],
    }


def test_main_rejects_same_card_conflict_and_does_not_promote_neighbor_rows():
    rows = [
        _row("3,559Pt", 523, 246, 111, 37),
        _row("2026/02/30 04:59", 430, 113, 220, 28),
        _row("+142Pt", 563, 566, 98, 33),
        _row("+115Pt", 562, 567, 99, 31),
        _row("+99Pt+", 561, 764, 99, 32),
        _row("+79Pt", 569, 960, 93, 35),
    ]
    assert read_arena_rating(rows, width=720, height=1280, opponent_boxes=_CARD_ANCHORS) == {
        "total": None, "attempts": None, "season_end": None, "win_previews": [None, None, 79],
    }
    assert read_arena_rating(rows, width=720, height=1280, opponent_boxes=_CARD_ANCHORS[::-1])[
        "win_previews"
    ] == [None, None, None]
