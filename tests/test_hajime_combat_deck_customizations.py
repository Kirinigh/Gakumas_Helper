"""Opening deck customization evidence against the fixed native rules."""

from types import SimpleNamespace

import pytest

from agent.route import hiro_exam_deck
from agent.live_decision import inventory_customization
from agent.route.hiro_exam_deck import _customizations_from_detail, _exam_deck_detail_customizations


@pytest.mark.parametrize(('wire', 'grade', 'rows', 'expected'), [
    # Recording at 02:53:23.765 on 2026-12-08, including the weak tail read.
    ('p_card-01-act-3_185', 2, (
        (('脚光++', 108, .97368693), ('好調消費2ターン', 163, .99931747), ('集中+9', 193, .9997026),
         ('スキルカード使用数追加+1', 227, .9996662), ('以降、好調が20ターン以下の場合、スキ', 257, .9988225),
         ('ルカード使用後2回ごとに、スコア+7（集中効', 289, .99598926),
         ('果を4倍適用）・好調消費3', 321, .941073), ('試験・ステージ中1回', 353, .99962974)),
        (('脚光++', 108, .9772679), ('好調消費2ターン', 160, .9995056), ('集中+9', 193, .99977654),
         ('スキルカード使用数追加+1', 227, .9996545), ('以降、好調が20ターン以下の場合、スキ', 257, .9988611),
         ('ルカード使用後2回ごとに、スコア+7（集中効', 289, .99672216),
         ('果を4倍適用)・好調消費3', 321, .9500331), ('試験・ステージ中1回', 353, .99960554)),
    ), 'p_card_custom-wrapper-p_card-01-act-3_185-b-01'),
    # Recording at 02:54:28.437. A known first effect occupies the omitted cost row.
    ('p_card-01-men-2_037', 1, (
        (('存在感+', 109, .99996185), ('集中+5', 161, .99989384), ('スキルカード使用数追加+1', 200, .9997032)),
        (('存在感+', 109, .9999603), ('集中+5', 161, .9998923), ('E', 195, .8214686),
         ('スキルカード使用数追加+1', 200, .99972314)),
    ), 'p_card_custom-040-g_effect-cost_parameter_buff_reduce-1'),
])
def test_recorded_a27_detail_resolves_to_the_same_branch_as_a28(monkeypatch, wire, grade, rows, expected):
    frames = tuple(object() for _ in rows)
    witnesses = {frame: tuple(SimpleNamespace(text=text, box=(192, y, 80, 24), score=score)
                              for text, y, score in frame_rows)
                 for frame, frame_rows in zip(frames, rows, strict=True)}
    monkeypatch.setattr(inventory_customization, 'read_inventory_detail_text_rows', lambda _, frame: witnesses[frame])
    runtime = SimpleNamespace(raw_device=SimpleNamespace(context=object()))
    assert _exam_deck_detail_customizations(runtime, frames, wire, grade) == {expected: 1}


@pytest.mark.parametrize(('lines', 'expected'), [
    (('パラメータ+21', '好調3ターン', '集中+2'), {
        'p_card_custom-040_040_070-g_effect-lesson_add-6-g_effect-lesson_add-12-g_effect-lesson_add-30': 2,
        'p_card_custom-070-g_effect-effect_add-e_effect-exam_lesson_buff-0002': 1,
    }),
    (('パラメータ+9', '好調3ターン', '集中+2'), {
        'p_card_custom-070-g_effect-effect_add-e_effect-exam_lesson_buff-0002': 1,
    }),
    (('パラメータ+21', '好調3ターン'), None),  # An unseen second branch remains possible.
    (('パラメータ+9', '好調3ターン'), None),  # No affirmative customization evidence.
    (('パラメータ+28', '好調3ターン', '集中+2'), None),  # No matching numeric master level.
    (('パラメータ+21', 'スコア+28', '好調3ターン', '集中+2'), None),  # Conflicting direct reads.
])
def test_master_variants_resolve_a_different_family_with_multiple_levels(lines, expected):
    assert _customizations_from_detail('p_card-01-act-1_002', 1, lines) == expected  # 軽い足取り+


def test_low_confidence_competing_effect_cannot_prove_a_customization():
    assert _customizations_from_detail('p_card-01-act-1_002', 1, ('スコア+21', '好調3ターン', '集中+2'),
                                       corroborated=('スコア+21', '好調3ターン', '\n')) is None


@pytest.mark.parametrize('case', ('a34', 'different-branch', 'no-badge', 'wrong-count', 'incomplete-footer',
                                  'opposite-sign', 'opposite-property', 'unanchored-cost'))
def test_wrapped_complete_detail_distinguishes_cost_destination_and_added_effect(case):
    wire = 'p_card-03-men-1_050'
    body = ('温存に変更', '熱意追加+6', 'すベてのスキルカードの♡コスト值減', '少', '-1')
    first = body[:1]
    count = 2
    expected = None
    if case == 'a34':
        expected = {f'p_card_custom-wrapper-{wire}-{branch}-01': 1 for branch in 'ab'}
    elif case == 'different-branch':
        body += ('すべてのスキルカードのパラメータ値増加+1', 'レッスン中1回')
        expected = {f'p_card_custom-wrapper-{wire}-{branch}-01': 1 for branch in 'ac'}
    elif case == 'no-badge':
        count = None
    elif case == 'wrong-count':
        count = 1
    elif case == 'incomplete-footer':
        body = body[:-1]
    elif case == 'opposite-sign':
        body = (*body[:-1], '+1')
    elif case == 'opposite-property':
        body = (*body[:2], 'すべてのスキルカードのコスト値増加+1')
    elif case == 'unanchored-cost':
        first = ()
    assert _customizations_from_detail(wire, 1, body, first_lines=first, customization_count=count,
                                       complete_body=body) == expected


def test_combat_detail_requires_blank_pixels_beyond_the_read_tail(monkeypatch):
    import numpy as np

    frame = np.full((1280, 720, 3), 230, np.uint8)
    rows = tuple(SimpleNamespace(text=text, box=(192, y, 100, 22), score=.99) for text, y in (
        ('温存に変更', 161), ('熱意追加+6', 198), ('すべてのスキルカードのコスト値減', 234),
    ))
    tail = SimpleNamespace(text='少-1', rect=SimpleNamespace(y1=271, y2=297), conf=.99)
    monkeypatch.setattr(hiro_exam_deck, 'hiro_module',
                        lambda _: SimpleNamespace(screen_texts=lambda *args, **kwargs: [tail]))

    assert hiro_exam_deck._combat_detail_complete_body(frame, rows) == (
        (*tuple(row.text for row in rows), '少-1'), ('温存に変更',),
    )
    frame[320:328, 250:269] = 100  # Footer text OCR dropped.
    assert hiro_exam_deck._combat_detail_complete_body(frame, rows) is None
