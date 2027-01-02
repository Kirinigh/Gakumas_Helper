"""Synthetic text boxes and geometry only. No game imagery or input."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.production.vision import memory_panel as panels
from agent.production.vision import memory_result as result
from agent.production.vision.ocr import Box, Text
from agent.production.runtime.frame import Frame
from agent.production.brain.memory_targets import MemoryCatalog

ABILITY = '試験ごとに、以降2回まで、アドリブ使用後、スキルカード使用数追加+1'
STATS = ('初期ボーカル上昇+15', 'ボーカルレッスン開始時、50%の確率で消費体力減少1ターン')
CARDS = ('軌道修正', 'アドリブ', 'やる気は満点')


def catalog():
    return MemoryCatalog({(name, grade): name + '+' * grade for name in CARDS for grade in range(2)}, set(STATS), {ABILITY})


def word(text, x, y, width=90, conf=.99):
    return Text(text, Box(x-width//2, y-10, x+width//2, y+10), conf)


def display(*rows):
    frame = Frame(np.full((1280, 720, 3), 248, np.uint8), 1.)
    frame.texts = list(rows)
    frame.has_dialog = False
    return frame


def icon(img, x, y, side, plus):
    img[y:y+side, x:x+side] = (177, 124, 45)
    if plus:
        a, b = x + int(.86 * side), y + side//2
        cv2.line(img, (a-7, b), (a+7, b), (5, 5, 248), 4)
        cv2.line(img, (a, b-7), (a, b+7), (5, 5, 248), 4)


def generated(name='軌道修正+', *, index=None, left=2, tab='produce'):
    frame = display(word('ガラクタロード', 207, 506, 175), word('篠澤広', 175, 535),
                    word('プロデュース', 225, 620), word('ステージ', 494, 620),
                    word('メモリー変換', 110, 444), word('メモリー一覧', 584, 1160), word('次へ', 359, 1159))
    if left:
        frame.texts += [word('再生成', 123, 1160), word(f'あと{left}回可能', 98, 1117)]
    if index is not None:
        frame.texts.append(word(f'再生成{index}回目' if index else '再生成前', 360, 1054))
        for dx in (-1, 1):
            mid = 360 + dx*120
            cv2.polylines(frame.img, [np.array([(mid-dx*8, 1042), (mid+dx*8, 1054),
                                                (mid-dx*8, 1066)])], False, (70, 70, 70), 4)
    mid = 225 if tab == 'produce' else 494
    frame.img[615:625, mid-20:mid+20] = (40, 122, 255)
    if tab == 'produce':
        frame.texts += [word('獲得可能スキルカード', 164, 682, 240), word('開始時に獲得', 375, 683),
                        word(name, 262, 728, 128), word('センスのみ', 321, 783),
                        word('H.I.F専用アビリティ', 165, 867, 240),
                        word(ABILITY[:18], 412, 921, 340), word(ABILITY[18:], 410, 956, 340)]
        icon(frame.img, 47, 713, 143, name.endswith('+'))
    return frame


def quote(cost=1, stock=3, *, body=None):
    f = display(word('メモリー再生成', 360, 448), word(body or f'メモリー再生成チケットを{cost}枚使用しますか？', 360, 570),
                word(f'所持数：{stock}枚', 350, 670), word('キャンセル', 210, 891), word('決定', 504, 890))
    f.has_dialog = True
    f.dialog = dict(title='メモリー再生成', danger=False)
    return f


def test_footer_inheritance_and_complete_distinct_hif_body():
    frame = generated()
    book = catalog()
    page = result.read_page(frame)
    assert page.identity == 'ガラクタロード篠澤広' and page.remaining == 2 and page.index is None
    assert page.reroll == (123, 1160) and page.forward == (359, 1159)
    assert panels.active_tab(frame, page) == 'produce'
    panel = panels.Panel.first(frame, page)
    assert panel.inherited(book) == ('軌道修正+', '開始時に獲得')
    assert panel.special(book) == ABILITY and panel.abilities(book) is panel.cards(book) is None
    panel.rows.pop()
    assert panel.special(book) is None
    assert result.ticket_stock(frame.texts) is None


def test_incomplete_detail_conflict_and_ambiguous_buttons():
    frame = generated()
    frame.img[713:856, 47:190] = 180
    page = result.read_page(frame)
    assert panels.Panel.first(frame, page).inherited(catalog())[0] is None
    frame.texts.append(word('次へ', 357, 1158))
    assert result.read_page(frame) is None
    frame = generated()
    frame.texts.append(word('キャンセル', 125, 970))
    assert result.read_page(frame) is None
    assert result.read_page(display(word('獲得可能スキルカード', 220, 345), word('次へ', 350, 1160))) is None


@pytest.mark.parametrize('index', [0, 1, 2])
def test_identified_candidate_and_real_chevron_required(index):
    frame = generated(index=index, left=2-index)
    page = result.read_page(frame)
    assert page.index == index
    assert result.arrow_point(frame, page, -1) == (240, 1054)
    assert result.arrow_point(frame, page, 1) == (480, 1054)
    frame.img[1020:1090, 205:290] = 255
    assert result.arrow_point(frame, page, -1) is None
    frame.texts.append(word('再生成1回目', 361, 1054))
    assert result.read_page(frame) is None


def test_only_a_unique_same_line_price_and_stock_allow_ticket_quote():
    f = quote(2, 5)
    assert result.ticket_quote(f) == result.Quote(2, 5, (504, 890), (210, 891))
    f.texts[2] = word('所持数 5→3', 356, 672)
    assert result.ticket_quote(f).cost == 2
    f.texts[2] = word('所持数 5→4', 356, 672)
    assert result.ticket_quote(f) is None
    assert result.ticket_quote(quote(2, 1)) is None
    f = quote()
    f.dialog['danger'] = True
    assert result.ticket_quote(f) is None
    f.dialog['danger'] = False
    f.texts[1] = f.texts[1]._replace(conf=.68)
    assert result.ticket_quote(f) is None


@pytest.mark.parametrize('extra', ['ジュエル', 'シユェル×50', '購入', '有償', '課金', '無料', 'はい', 'キャンセル',
                                   '所持数:99', 'チケット1枚使用', '不足', 'ショップ'])
def test_conflict_on_another_line_blocks_payment(extra):
    frame = quote()
    frame.texts.append(word(extra, 380, 780))
    assert result.ticket_quote(frame) is None


@pytest.mark.parametrize('body', ['チケットを消費', '1枚使用します', '使用しますか？', '再生成可能', '無料',
                                  'ジュエルを1個使用します', 'チケットを0枚使用', 'チケットを１枚',
                                  '再生成チケットを1枚使用しません', 'チケットを1枚使用', '再生成チケットを1枚使用+50'])
def test_unknown_payment_or_free_offer_is_never_authorized_as_ticket(body):
    assert result.ticket_quote(quote(body=body)) is None


@pytest.mark.parametrize('bad', ['所持数:1,000', '所持数:12.5', '所持数:1枚または100', '所持数:11→10→9', '所持数:12所持数:1'])
def test_full_balance_must_be_read_even_on_the_post_reroll_page(bad):
    frame = quote()
    frame.texts[2] = word(bad, 350, 670)
    assert result.ticket_quote(frame) is None
    assert result.ticket_stock([word('メモリー再生成チケット' + bad, 350, 670)]) is None


def test_modal_header_body_and_single_resource_are_required():
    for body in ('ジュエルを使用', '購入', '無償', 'クレジット', '再生成チケットを2枚使用しますか？', '所持数2→1', '所持数3→1'):
        frame = quote()
        frame.dialog['body'] = body
        assert result.ticket_quote(frame) is None
    frame = quote()
    frame.texts.append(word('OK', 350, 893))
    assert result.ticket_quote(frame) is None
    frame = quote()
    frame.has_dialog = False
    assert result.ticket_quote(frame) is None
    frame = quote()
    frame.texts.append(word('50', 230, 730))
    assert result.ticket_quote(frame) is None
    frame = generated()
    frame.texts.append(word('ジュエル', 115, 1117))
    assert result.read_page(frame) is None


def test_ordinary_requires_all_rows_and_preserves_order_across_wraps():
    p = panels.Panel(np.full((320, 720, 3), 248, np.uint8),
                     [word('アビリティ', 104, 24), word(STATS[0], 300, 99, 175),
                      word(STATS[1][13:], 314, 211, 200), word(STATS[1][:13], 301, 180, 178)])
    for cy in (99, 195):
        icon(p.image, 84, cy-31, 62, False)
    assert p.abilities(catalog()) is None
    p.complete = True
    assert p.abilities(catalog()) == STATS
    p.rows[-1] = p.rows[-1]._replace(text='もっとみる…')
    assert p.abilities(catalog()) is None
    p.image[160:230] = 245
    assert p.abilities(catalog()) is None


def stage_frames():
    # One matching card is present on both frames. Four separate copies
    # have the same name. A text set or a concatenation gives the wrong count.
    a, b = generated(tab='stage'), generated(tab='stage')
    top = result.read_page(a)
    src = np.full((612, 720, 3), 248, np.uint8)
    src[200:253, 35:670] = np.random.default_rng(12).integers(207, 248, size=(53, 635, 3), dtype=np.uint8)
    names = ['アドリブ', 'アドリブ', 'やる気は満点', '軌道修正+', 'アドリブ', 'アドリブ', '軌道修正+']
    labels = [word('スキルカード', 137, 64)]
    for i, name in enumerate(names):
        x, y = 83 + i % 4 * 142, 99 + i // 4 * 160
        icon(src, x, y, 125, name.endswith('+'))
        labels.append(word(name, x+60, y+138))
    for f, start in [(a, 0), (b, 154)]:
        f.img[top.top:top.bottom] = src[start:start+top.bottom-top.top]
        for row in labels:
            rect = row.rect
            if start < rect.center.y < start+top.bottom-top.top:
                f.texts.append(row._replace(rect=Box(rect.x1, rect.y1+top.top-start, rect.x2, rect.y2+top.top-start)))
    return a, b, top, names


def test_stage_stitches_by_image_displacement_and_keeps_repeated_copies():
    a, b, top, names = stage_frames()
    first = panels.Panel.first(a, top)
    assert first.append(b, top) and first.cards(catalog()) is None
    first.complete = True
    assert first.cards(catalog()) == tuple(names)
    first.image[99:224, 225:350] = 248
    assert first.cards(catalog()) is None


def test_missed_last_cell_or_clipped_art_cannot_reduce_an_exact_count():
    a, b, page, _ = stage_frames()
    panel = panels.Panel.first(a, page)
    assert panel.append(b, page)
    panel.complete = True
    # Only a sliver of a further copy is visible, with no OCR caption.
    panel.image[259:281, 509:634] = (120, 72, 100)
    assert panel.cards(catalog()) is None
    assert panels._card(np.full((125, 125, 3), 215, np.uint8), [word('アドリブ', 60, 68)], catalog()) is None


def test_blank_and_periodic_overlap_cannot_authorize_a_count():
    blank = np.zeros((400, 720, 3), np.uint8)
    assert panels._overlap(blank, blank) is None
    band = np.random.default_rng(13).integers(0, 255, size=(100, 720, 3), dtype=np.uint8)
    repeated = np.tile(band, (4, 1, 1))
    assert panels._overlap(repeated, repeated) is None


def test_weak_card_title_can_only_use_unambiguous_grade_and_art(monkeypatch):
    book = catalog()
    cell = np.full((125, 125, 3), 220, np.uint8)
    icon(cell, 0, 0, 125, False)
    monkeypatch.setattr(panels.deck, 'match_grid_card', lambda _: SimpleNamespace(_id='軌道修正'))
    assert panels._card(cell, [word('軌道…', 60, 65)], book) == '軌道修正'
    icon(cell, 0, 0, 125, True)
    assert panels._card(cell, [word('軌道…', 60, 65)], book) == '軌道修正+'
    for text in ('軌道修正++', '軌道修正＋＋＋', '軌道++…'):
        assert panels._card(cell, [word(text, 60, 65)], book) is None
    assert panels._card(cell, [word('軌道修正', 60, 65)], book) is None
    monkeypatch.setattr(panels.deck, 'read_upgrade', lambda _: 2)
    assert panels._card(cell, [word('軌道修正+', 60, 65)], book) is None
