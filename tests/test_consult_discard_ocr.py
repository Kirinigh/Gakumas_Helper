"""Synthetic OCR boxes for the two different drink dialogs."""

import pytest

from agent.route.consult_discard_ocr import detail_button, confirm_button

NAME = '初星スペシャル青汁X'


def row(text, x, y, w=72, score=.98):
    return text, score, (x, y, x + w, y + 28)


def detail():
    return [
        row('相談', 55, 113, score=.6),
        row('Ｐドリンク 詳細', 63, 774, 219),
        row('初星スペシャル青汁Ｘ', 182, 873, 280),
        row('捨てる', 560, 875, 86),
        row('キャンセル', 135, 1144, 141),
        row('使う', 482, 1144),
    ]


def confirmation():
    return [
        row('相談', 64, 126, score=.77),
        row('廃棄確認', 65, 846, 145),
        row(f'本当に「{NAME}」を捨てますか？', 64, 947, 584),
        row('いいえ', 159, 1145, 96),
        row('はい', 492, 1146, 62),
    ]


def test_detail_follows_detected_text_not_use_or_previous_position():
    rows = detail()
    assert detail_button(rows, NAME) == (603, 889)
    assert confirm_button(rows, NAME) is None
    rows[1:4] = [row('Pドリンク詳細', 48, 823, 188), row(NAME, 191, 920, 264), row('捨てる', 575, 922, 88)]
    assert detail_button(rows[::-1], NAME) == (619, 936)
    rows[2:3] = [row('初星スペシャル', 179, 918, 190), row('青汁X', 371, 926, 110)]
    assert detail_button(rows, NAME) == (619, 936)
    assert detail_button(rows, NAME[:-1]) is None


def test_confirm_uses_only_exact_yes_for_complete_target_sentence():
    rows = confirmation()
    assert confirm_button(rows, NAME) == (523, 1160)
    assert detail_button(rows, NAME) is None
    rows[2] = row(f'本当に {NAME} を捨てますか?', 52, 949, 554)
    assert confirm_button(rows, NAME) == (523, 1160)
    rows[2:3] = [row('本当に『', 57, 949, 115), row(NAME + '』', 179, 946, 280), row('を捨てますか？', 60, 991, 212)]
    assert confirm_button(rows[::-1], NAME) == (523, 1160)
    assert confirm_button(rows, NAME[:-1]) is None


@pytest.mark.parametrize('find,screen', [(detail_button, detail), (confirm_button, confirmation)])
def test_requires_unique_strong_evidence_and_exact_bottle(find, screen):
    rows = screen()
    for invalid in ['', None, NAME[:-1], NAME + 'X', '他のドリンク']:
        assert find(rows, invalid) is None
    for i in range(1, 4 if screen is detail else 5):
        text, _, box = rows[i]
        assert find(rows[:i] + rows[i + 1:], NAME) is None
        assert find(rows + [rows[i]], NAME) is None
        for score in [.94, None, True, float('nan'), float('inf'), 100]:
            assert find([*rows[:i], (text, score, box), *rows[i + 1:]], NAME) is None
    for broken in [None, (), ['text'], ('ok', 1, (1, 2, 3)), ('ok', 1, (-1, 8, 3, 4)),
                   ('ok', 1, (0, 0, 721, 1280)), ('ok', 1, (False, 0, 2, 9))]:
        assert find(rows + [broken], NAME) is None
    assert find(None, NAME) is None


@pytest.mark.parametrize('caption', ['廃棄確認', '通信エラー', '相談終了確認', '報酬スキップ', '手持ちのドリンク',
                                     '閉じる', '残す', '使う 捨てる', 'いいえ', 'はい'])
def test_detail_refuses_second_sheet_or_ambiguous_action(caption):
    assert detail_button(detail() + [row(caption, 55, 1040)], NAME) is None


def test_rejects_discard_outside_bottle_row_and_incomplete_name():
    rows = detail()
    for button in [row('捨てる', 42, 876), row('捨てる', 558, 1020), row('捨てる', 560, 1146), row('捨て', 560, 875)]:
        rows[3] = button
        assert detail_button(rows, NAME) is None
    assert detail_button(detail() + [row('別の瓶', 140, 872)], NAME) is None
    assert detail_button(detail() + [row('X', 462, 879)], NAME) is None
    assert detail_button(detail() + [row('使う', 566, 995)], NAME) is None


@pytest.mark.parametrize('caption', ['Pドリンク詳細', '通信エラー', '捨てる', '使う', '残す', '決定', 'OK',
                                     'キャンセル', 'チケットを消費します', '別の項目'])
def test_confirm_rejects_other_layer_or_additional_instruction(caption):
    assert confirm_button(confirmation() + [row(caption, 511, 1055)], NAME) is None


def test_question_must_match_drink_not_a_partial_name_or_another_operation():
    for text in [f'本当に{NAME[:-1]}を捨てますか？', f'本当に{NAME}を使いますか？', f'本当に{NAME}を捨てますか？再挑戦',
                 f'{NAME}を捨てますか？', f'本当に{NAME}を捨てますか', f'本当に「{NAME}を捨てますか？']:
        rows = confirmation()
        rows[2] = row(text, 65, 953, 581)
        assert confirm_button(rows, NAME) is None


def test_require_separate_labelled_answers_below_the_prompt():
    rows = confirmation()
    for yes in [row('はい', 166, 1146), row('はい', 456, 1060), row('はい', 466, 1203),
                row('いいえ はい', 154, 1146, 450), row('決定', 480, 1146), row('はい', 333, 1146, 241),
                row('はい', 652, 1146, 60), row('はい', 523, 1146, 1), ('はい', 1., (421, 51, 501, 1261))]:
        rows[-1] = yes
        assert confirm_button(rows, NAME) is None


def test_never_splice_overlapping_or_disconnected_sentences():
    rows = confirmation()
    for left in (91, 401):
        rows[2:3] = [row('本当に', 56, 946, 90), row(NAME + 'を捨てますか？', left, 946, 236)]
        assert confirm_button(rows, NAME) is None
        rows = confirmation()
