"""Screen-only move observations. All dispatches here are local test doubles."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent.live_decision import hif_choice_panel
from agent.production.state import catalog, knowledge
from agent.production.vision import deck, card_move
from agent.live_decision.live_core import visible_moves as moves
from agent.live_decision.live_core.session import TargetChanged

TEA = 'pdrink_03-2-007'
VINEGAR = 'pdrink_01-3-012'
DECLARATION = 'p_card-00-men-2_012'
FIRST = (80, 510, 118, 118)
NINTH = (80, 804, 118, 118)
OK = (300, 1130, 120, 60)
READ_CELLS = moves._cells
READ_CATALOG = catalog.catalog


def _effect(position, minimum, maximum, source='deck_grave'):
    return dict(effectType='ProduceExamEffectType_ExamCardMove', pickRangeType='ProducePickRangeType_Select',
                movePositionType='ProduceCardMovePositionType_' + position, pickCountMin=minimum,
                pickCountMax=maximum, produceCardSearchId='p_card_search-' + source)


@pytest.fixture
def page(monkeypatch):
    p = NS(title='保留へ移動', footer='移動', prompt='', button='決定', enabled=False, selected=None,
           cells={0: ('weak', 0, FIRST), 8: (DECLARATION, 1, NINTH)}, logs=[], taps=[], bubble=True, cover=False,
           frame_id='initial', position_owner='owner', image=NS(shape=(1280, 720, 3)),
           effects={'tea': _effect('Hold', 1, 1), 'vinegar': _effect('Hand', 1, 1)},
           plays={('hold', 1): ('tea',)})

    def one(table, key):
        if table == 'ProduceDrink':
            return {'produceDrinkEffectIds': [{TEA: 'tea', VINEGAR: 'vinegar'}[key]]}
        if table == 'ProduceDrinkEffect':
            return {'produceExamEffectId': key}
        assert table == 'ProduceExamEffect'
        return p.effects[key]

    def card(wire, grade):
        return dict(name=wire, playEffects=[dict(produceExamEffectId=k) for k in p.plays.get((wire, grade), ())])

    monkeypatch.setattr(card_move, 'bubble', lambda _: p.bubble)
    monkeypatch.setattr(catalog, 'catalog', lambda: NS(card=card, one=one))
    monkeypatch.setattr(knowledge, 'YARUKI_CARDS', {DECLARATION: dict(must=True)})
    for field in ('CORE_ROLES', 'CONFLICT_CARDS', 'CORE_CARDS', 'OFF_PLAN_CARDS'):
        monkeypatch.setattr(knowledge, field, ())
    monkeypatch.setattr(moves, 'battle_dialog_header', lambda _: 500 if p.cover else None)
    monkeypatch.setattr(moves, 'battle_choice_buttons', lambda _: (None, OK if p.enabled else None))
    monkeypatch.setattr(moves, '_cells', lambda _, **kw: p.cells.copy())
    monkeypatch.setattr(moves, '_choice_selected_slot',
                        lambda _, boxes: boxes.index(p.selected) if p.selected in boxes else None)

    def ocr(image, *, roi):
        assert image is p.image
        text = {(0, 25, 360, 65): p.title, (140, 1100, 520, 120): p.footer,
                (120, 780, 500, 420): p.prompt, (380, 1100, 280, 110): p.button}[roi]
        return [NS(text=text, box=(500, 1140, 46, 38))]

    def tap(x, y, *, phase):
        p.taps.append((phase, x, y))
        return getattr(p, 'reply', len(p.taps) + 40)

    def read(frame):
        p.frame_id = frame
        return p.moves.handle(p.image)

    p.ocr, p.log, p.read = ocr, p.logs.append, read
    p.moves = moves.VisibleMoves(p, tap)
    return p


def test_bottle_uses_physical_slot_and_waits_for_enabled_button(page):
    state = NS(drinks=[NS(slot=0, drink_id=VINEGAR), NS(slot=2, drink_id=TEA)])
    page.moves.remember(state, 'drink:2')
    state.drinks[1].drink_id = VINEGAR
    assert page.read('choose') and page.read('animating')
    assert page.taps == [('select-move-choice', 139, 863)]
    assert page.moves.panel.move == moves._Move(7, 1, 1, 'p_card_search-deck_grave')
    page.selected = NINTH
    assert page.read('disabled') and len(page.taps) == 1
    page.enabled = True
    assert page.read('ready') and page.read('still open')
    assert page.taps[-1] == ('confirm-move-choice', 360, 1160)
    assert [(t['frame'], t['job']) for t in page.moves.receipts] == [('choose', 41), ('ready', 42)]
    page.bubble = False
    assert not page.read('exam')


@pytest.mark.parametrize('counted', [False, True])
def test_missed_cell_rebinds_only_until_a_real_selection_and_keeps_the_jobs(page, counted):
    if counted:
        page.footer = '0/1 移動'
    assert page.read('send') and page.read('settling') and page.read('settling')
    assert len(page.taps) == 1
    assert page.read('still unselected') and len(page.taps) == 2
    _restart(page, page.moves.snapshot())
    page.selected = NINTH
    if counted:
        assert page.read('preview') and page.read('wait for tick') and page.read('still zero')
        assert len(page.taps) == 4
        page.footer = '1/1 移動'
    page.enabled = True
    assert page.read('commit')
    _restart(page, page.moves.snapshot())
    assert page.read('fading')
    assert [job['job'] for job in page.moves.receipts] == list(range(41, 46 if counted else 44))
    assert [name for name, *_ in page.taps].count('confirm-move-choice') == 1


@pytest.mark.parametrize('counted, bound', [(False, 3), (True, 4)])
def test_missed_cell_has_one_budget_across_reentry_and_never_confirms(page, counted, bound):
    if counted:
        page.footer = '0/1 移動'
    for index in range(2 * bound - 1):
        assert page.read(str(index))
        if index % 2 == 0:
            _restart(page, page.moves.snapshot())
    assert len(page.taps) == bound
    assert page.read('settle')
    with pytest.raises(ValueError, match='move_selection_unconfirmed'):
        page.read('not selected')
    assert len(page.taps) == bound and all('confirm' not in phase for phase, *_ in page.taps)


def test_one_fresh_miss_after_regular_exam_poll_can_retry_without_another_count_read(page, monkeypatch):
    from agent.live_decision.live_core import timing, choices

    now = [0.]
    monkeypatch.setattr(choices, 'monotonic', lambda: now[0])
    page.footer = '0/1 移動'
    assert page.read('sent')
    now[0] += timing.POLL
    assert page.read('sent') and len(page.taps) == 1
    assert page.read('miss') and len(page.taps) == 2
    page.selected, page.enabled, page.footer = NINTH, True, '1/1 移動'
    assert page.read('checked') and page.read('leaving')
    assert [t[0] for t in page.taps] == ['preview-move-choice'] * 2 + ['confirm-move-choice']


def test_missed_preview_is_not_permission_to_tap_a_changed_card(page):
    page.footer = '0/1 移動'
    assert page.read('preview') and page.read('waiting')
    page.cells[8] = ('other', 1, NINTH)
    with pytest.raises(ValueError, match='target_changed'):
        page.read('replacement')
    assert len(page.taps) == 1


def test_checked_cell_awaiting_a_button_cannot_be_retapped_after_restart(page):
    page.footer = '0/1 移動'
    assert page.read('preview')
    page.footer = '1/1 移動'
    assert page.read('waiting')
    _restart(page, page.moves.snapshot())
    page.footer = '0/1 移動'
    with pytest.raises(ValueError, match='selection_mismatch'):
        page.read('fading counter')
    assert len(page.taps) == 1


def test_unconfirmed_cell_retry_never_posts_another_click_or_confirm(page):
    assert page.read('first') and page.read('still')
    page.reply = None
    with pytest.raises(ValueError, match='回执'):
        page.read('retry')
    page.selected, page.enabled = NINTH, True
    with pytest.raises(ValueError, match='receipt_missing'):
        page.read('shown later')
    with pytest.raises(ValueError, match='receipt_missing'):
        _restart(page, page.moves.snapshot())
    assert len(page.taps) == 2


def test_play_binds_by_slot_upgrade_and_mixed_source(page):
    page.moves.remember(NS(hand=[NS(slot=3, card_id='hold', upgrade=1)]), 'play:3')
    page.title = '移動'
    assert page.read('generic')
    assert (page.logs[0]['destination'], page.logs[0]['source']) == (7, 'p_card_search-deck_grave')
    page.moves.remember(NS(hand=[]), 'skip')
    with pytest.raises(ValueError, match='destination_unknown'):
        page.read('no stale trigger')
    assert len(page.taps) == 1


def test_excluded_search_is_not_a_discard_destination(page):
    page.effects['vinegar'] = _effect('DeckRandom', 0, 1, 'lost')
    page.moves.remember(NS(drinks=[NS(slot=2, drink_id=VINEGAR)]), 'drink:2')
    page.title, page.footer = '山札のランダムな位置へ移動', 'キャンセル ０／１ 移動'
    assert page.read('preview') and page.read('still 0')
    assert page.moves.panel.move == moves._Move(4, 0, 1, 'p_card_search-lost')
    assert page.taps == [('preview-move-choice', 139, 863)]
    page.selected = NINTH
    assert page.read('ticked') and page.read('unchanged')
    assert page.taps[-1] == ('select-move-choice', 139, 863)
    page.footer, page.enabled = '１／１ 移動', True
    assert page.read('verified') and page.read('persisting')
    assert [r['job'] for r in page.moves.receipts] == [41, 42, 43]


def test_title_only_optional_move_waits_for_own_under_limit_prompt(page):
    page.title, page.footer = '山札の一番上へ移動', 'キャンセル 0/2 移動'
    del page.cells[0]
    assert page.read('no predecessor')
    assert page.moves.panel.move == moves._Move(2, 0, 2)
    assert page.logs[0]['action'] is None
    page.footer, page.enabled = '1/2 移動', True
    assert page.read('one tap selected') and page.read('awaiting close')
    page.bubble, page.prompt = False, 'スキルカード使用確認'
    assert not page.read('different dialog')
    page.prompt, page.button = '上限まで選択せず実行しますか？', '購入して決定'
    assert page.read('missing affirmative button') and len(page.taps) == 2
    page.button = '決定'
    assert page.read('limit') and page.read('still visible')
    assert page.taps == [('preview-move-choice', 139, 863), ('confirm-move-choice', 360, 1160),
                         ('confirm-move-limit', 523, 1159)]
    assert [r['frame'] for r in page.moves.receipts] == ['no predecessor', 'one tap selected', 'limit']


@pytest.mark.parametrize('dx', [2, 32])
def test_partial_limit_same_physical_button_read_twice_including_the_guard(page, dx):
    page.title, page.footer = '山札の一番上へ移動', 'キャンセル 0/2 移動'
    del page.cells[0]
    assert page.read('first')
    page.footer, page.enabled = '1/2 移動', True
    assert page.read('selected')
    page.bubble, page.prompt = False, '上限まで選択せず実行しますか？'
    ocr, tap = page.ocr, page.moves.tap

    def duplicate(image, *, roi):
        rows = ocr(image, roi=roi)
        if roi == (380, 1100, 280, 110):
            rows.append(NS(text='く決定', box=(500 + dx, 1141, 46, 38)))
        return rows

    def guarded(x, y, *, phase):
        assert page.moves.same_target(page.image, (x, y), phase)
        return tap(x, y, phase=phase)

    page.ocr, page.moves.tap = duplicate, guarded
    assert page.read('limit') and page.read('still visible')
    expected = [('confirm-move-limit', 523, 1159)] if dx == 2 else []
    assert page.taps[2:] == expected
    assert len(page.moves.receipts) == len(page.taps)


def test_same_face_cells_multi_select_and_overlay_resume(page):
    page.title, page.footer = '手札へ移動', '0/2 移動'
    page.cells[0] = (DECLARATION, 1, FIRST)
    assert page.read('first')
    page.cover = True
    assert not page.read('communication')
    page.cover, page.selected, page.footer = False, FIRST, '1/2 移動'
    assert page.read('second')
    page.selected, page.footer, page.enabled = NINTH, '2/2 移動', True
    assert page.read('move')
    assert page.taps == [('preview-move-choice', 139, 569), ('preview-move-choice', 139, 863),
                         ('confirm-move-choice', 360, 1160)]


@pytest.mark.parametrize('button, expected', [
    ('く決定', True), ('✓レ决定', True), ('', True), ('購入決定', False), ('購入して決定', False), ('決定する', False)])
def test_move_label_and_limit_prompt_keep_the_same_ocr_tolerance(page, button, expected):
    page.title, page.footer = '山札の一番上へ移动', 'キャンセル 0/2 移动'
    del page.cells[0]
    assert page.read('first')
    assert page.moves.panel is not None and page.moves.panel.move.destination == 2
    page.footer, page.enabled = '1/2 移動', True
    assert page.read('selected')
    page.bubble, page.prompt, page.button = False, 'スキルカード选择确认', button
    assert page.read('limit') and page.read('same dialog')
    assert len(page.taps) == 2 + expected
    assert [p for p, *_ in page.taps].count('confirm-move-limit') == expected


def test_two_different_moves_rebind_current_grid(page):
    page.plays['mixed', 1] = ('tea', 'vinegar')
    page.moves.remember(NS(hand=[NS(slot=1, card_id='mixed', upgrade=1)]), 'play:1')
    assert page.read('hold')
    page.selected, page.enabled = NINTH, True
    assert page.read('confirm') and page.read('still open')
    page.title, page.selected, page.enabled = '手札へ移動', None, False
    del page.cells[8]
    assert page.read('hand')
    assert page.taps[-1] == ('select-move-choice', 139, 569)
    assert [e['destination'] for e in page.logs if e['event'] == 'screen_move_choice'] == [7, 1]


def test_repeated_effect_needs_reset_and_a_new_observed_face(page):
    page.plays['repeat', 1] = ('tea', 'tea')
    page.moves.remember(NS(hand=[NS(slot=0, card_id='repeat', upgrade=1)]), 'play:0')
    page.footer = '0/1 移動'
    assert page.read('first')
    page.footer, page.enabled = '1/1 移動', True
    assert page.read('confirm') and page.read('still showing')
    page.footer, page.enabled = '0/1 移動', False
    assert page.read('same cells')
    del page.cells[8]
    assert page.read('unread cell') and len(page.taps) == 2
    page.cells[8] = ('weaker', 0, NINTH)
    assert page.read('new grid')
    assert page.taps[-1] == ('preview-move-choice', 139, 569)


def test_changed_form_before_confirmation_is_not_authorized(page):
    assert page.read('before')
    page.cells[8] = (DECLARATION, 0, NINTH)
    page.selected, page.enabled = NINTH, True
    with pytest.raises(ValueError, match='target_changed'):
        page.read('after')
    assert len(page.taps) == 1


@pytest.mark.parametrize('changed', [(DECLARATION, 0, NINTH), ('other', 1, NINTH)])
def test_quota_does_not_confirm_a_replaced_card_on_the_uninterrupted_path(page, changed):
    page.footer = '0/1 移動'
    assert page.read('preview')
    page.footer, page.selected, page.enabled = '1/1 移動', NINTH, True
    page.cells[8] = changed
    with pytest.raises(ValueError, match='target_changed'):
        page.read('replaced')
    assert page.taps == [('preview-move-choice', 139, 863)]
    assert [r['job'] for r in page.moves.receipts] == [41]


def test_quota_rechecks_only_selected_cells_when_button_lights(page, monkeypatch):
    page.footer = '0/1 移動'
    assert page.read('preview')
    page.footer, page.selected = '1/1 移動', NINTH
    assert page.read('button disabled')
    reads = []

    def target_cells(image, *, required, read_ocr):
        assert read_ocr is page.ocr
        reads.append(tuple(required))
        return {i: page.cells[i] for i in required}

    monkeypatch.setattr(moves, '_cells', target_cells)
    del page.cells[0]
    page.enabled = True
    assert page.read('ready') and page.read('closing')
    assert reads == [(8,)]
    assert [r['phase'] for r in page.moves.receipts] == ['preview-move-choice', 'confirm-move-choice']


def test_no_trigger_conflict_or_unread_page_is_approved(page):
    page.moves.remember(NS(drinks=[NS(slot=2, drink_id=TEA)]), 'drink:2')
    for title in ('削除', '強化', '選択', 'コピー'):
        page.title = title
        assert not page.read(title)
    page.title, page.footer = '保留へ移動', '削除'
    assert page.read('button mismatch')
    page.title, page.footer = '手札へ移動', '移動'
    with pytest.raises(ValueError, match='destination_mismatch'):
        page.read('conflict')
    page.title, page.footer = '保留へ移動', '0/2 移動'
    with pytest.raises(ValueError, match='quota_mismatch'):
        page.read('wrong quota')
    page.cells.clear()
    page.footer = '移動'
    with pytest.raises(ValueError, match='candidates_unread'):
        page.read('no cells')
    assert not page.taps


@pytest.mark.parametrize('reply', [None, 0, True, NS(succeeded=False, job_id=9)])
def test_unacknowledged_move_is_never_repeated(page, reply):
    page.reply = reply
    with pytest.raises(ValueError, match='回执'):
        page.read('sent')
    with pytest.raises(ValueError, match='receipt_missing'):
        page.read('same page')
    assert len(page.taps) == 1 and not page.moves.receipts


def test_already_selected_and_repeated_frame_do_not_add_taps(page):
    page.footer, page.enabled, page.selected = '1/1 移動', True, NINTH
    assert page.read('preselected') and page.read('preselected')
    assert page.taps == [('confirm-move-choice', 360, 1160)]


def test_existing_wrong_or_unbound_count_is_not_confirmed(page):
    page.footer, page.enabled, page.selected = '1/1 移動', True, FIRST
    with pytest.raises(ValueError, match='selection_unbound'):
        page.read('preselected')
    assert not page.taps


def test_optional_effect_can_show_a_smaller_quota_but_not_change_it_mid_selection(page):
    page.effects['tea'] = _effect('Hold', 0, 2)
    page.moves.remember(NS(drinks=[NS(slot=0, drink_id=TEA)]), 'drink:0')
    page.footer = 'キャンセル 0/1 移動'
    assert page.read('only one allowed')
    assert page.moves.receipts[0]['targets'] == [8]
    page.footer = 'キャンセル 1/2 移動'
    with pytest.raises(ValueError, match='quota_mismatch'):
        page.read('conflict')
    assert len(page.taps) == 1


def test_missing_count_cannot_consume_the_effect_or_split_the_action(page):
    page.effects['tea'] = _effect('Hold', 2, 2)
    page.moves.remember(NS(drinks=[NS(slot=0, drink_id=TEA)]), 'drink:0')
    page.title = '移動'
    assert page.read('quota unread') and not page.taps
    page.footer = '0/2 移動'
    assert page.read('observed')
    page.selected = NINTH
    assert page.read('observed') and len(page.taps) == 1
    assert page.read('previewed') and len(page.taps) == 2
    assert page.moves.panel.move.minimum == 2


def test_count_increase_with_a_different_highlight_never_confirms(page):
    page.footer = '0/1 移動'
    assert page.read('start')
    page.footer, page.enabled, page.selected = '1/1 移動', True, FIRST
    with pytest.raises(ValueError, match='selection_unbound'):
        page.read('different selection')
    assert len(page.taps) == 1


@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.parametrize('first, ninth', [(FIRST, NINTH), (moves.CHOICE_BOXES[0], moves.CHOICE_BOXES[8])])
def test_single_choice_checks_the_physical_mark_even_when_its_face_was_unread(page, restart, first, ninth):
    page.cells = {8: (DECLARATION, 1, ninth)}
    page.footer = '0/1 移動'
    assert page.read('original')
    if restart:
        _restart(page, page.moves.snapshot())
    page.footer, page.enabled = '1/1 移動', True
    page.cells[0] = ('another', 0, first)
    page.selected = first
    with pytest.raises(ValueError, match='selection_unbound'):
        page.read('other marker')
    assert len(page.taps) == 1
    page.selected = ninth
    assert page.read('target marker')
    assert [r['phase'] for r in page.moves.receipts] == ['preview-move-choice', 'confirm-move-choice']


def test_multi_preview_does_not_increase_the_checked_count(page):
    page.footer = '0/2 移動'
    assert page.read('preview first')
    page.selected = NINTH
    assert page.read('check first')
    page.footer, page.enabled = '1/2 移動', True
    assert page.read('preview second')
    page.selected = FIRST
    assert page.read('check second')
    assert page.moves.panel.selected == 1
    assert [(r['phase'], r['slot']) for r in page.moves.receipts] == [
        ('preview-move-choice', 8), ('select-move-choice', 8), ('preview-move-choice', 0), ('select-move-choice', 0)]
    page.footer = '2/2 移動'
    assert page.read('both checked')
    assert page.moves.receipts[-1]['phase'] == 'confirm-move-choice'


@pytest.mark.parametrize('conflict', ['form', 'count'])
def test_partial_quota_still_rejects_changed_target_or_extra_check(page, conflict):
    page.effects['tea'] = _effect('Hold', 0, 2)
    page.moves.remember(NS(drinks=[NS(slot=0, drink_id=TEA)]), 'drink:0')
    page.footer = '0/2 移動'
    del page.cells[0]
    assert page.read('preview')
    page.selected = NINTH
    assert page.read('select')
    page.selected, page.enabled = FIRST, True
    page.cells[0] = ('another', 0, FIRST)
    page.footer = '1/2 移動' if conflict == 'form' else '2/2 移動'
    if conflict == 'form':
        page.cells[8] = (DECLARATION, 0, NINTH)
    with pytest.raises(ValueError, match='target_changed' if conflict == 'form' else 'selection_mismatch'):
        page.read('explicit conflict')
    assert len(page.taps) == 2


def test_discard_ranking_is_reversed_without_assuming_a_future_draw(page):
    page.title, page.footer = '捨札へ移動', '0/1 移動'
    assert page.read('discard')
    assert page.taps == [('preview-move-choice', 139, 569)]
    assert page.moves.panel.move.destination == 5


def test_empty_grid_during_fade_returns_to_the_loop_but_unread_visible_cells_remain_unknown(monkeypatch):
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    monkeypatch.setattr(moves, 'load_formation_thumbnail_matcher', lambda: NS())
    with pytest.raises(TargetChanged, match='move-grid-loading'):
        moves._cells(image)
    monkeypatch.setattr(moves, 'hif_choice_grid', lambda *_a, **_kw: moves.CHOICE_BOXES)
    assert moves._cells(image) == {}


def test_observed_cells_keep_indices_across_missed_hidden_and_clipped_thumbnails(monkeypatch):
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    for slot, (x, y, w, h) in moves.visible_move_cells(20, 0):
        image[y:y+h, x:x+w] = 100 if slot == 1 else 200 + slot

    def grid(frame, *, target_slot, **kwargs):
        assert frame is image and kwargs['scroll_offset'] == 0
        if target_slot in (2, 5):
            raise ValueError('no rim')

    monkeypatch.setattr(moves, 'low_move_layout', lambda _: True)
    monkeypatch.setattr(moves, 'hif_choice_grid', grid)
    monkeypatch.setattr(deck, 'DIM_V_MAX', 160)
    monkeypatch.setattr(deck, '_plus', lambda _: 1)
    monkeypatch.setattr(moves, 'load_formation_thumbnail_matcher',
                        lambda: NS(identify_deck_family=lambda cell: DECLARATION if cell[0, 0, 0] > 200 else None))
    cells = moves._cells(image)
    assert set(cells) == set(range(16)) - {0, 1, 2, 5}
    assert cells[8] == (DECLARATION, 1, NINTH)


def _restart(page, raw):
    new = moves.VisibleMoves(page, page.moves.tap)
    new.restore(json.loads(json.dumps(raw)))
    assert new.snapshot() == raw
    page.moves = new


def _mark_card(image, box):
    x, y, w, h = box
    image[y-8:y+h+8, x-8:x+w+8] = 180
    image[y+13:y+h-13, x+13:x+w-13] = 255
    for u in (x - 12, x + w + 4):
        for v in (y - 12, y + h + 4):
            image[v:v+8, x-12:x+w+12] = image[y-12:y+h+12, u:u+8] = (0, 140, 255)


@pytest.mark.parametrize('footer', ['移動', '1/1 移動'])
def test_first_move_frame_can_already_have_a_shrunken_selected_card(page, monkeypatch, footer):
    page.image = np.zeros((1280, 720, 3), np.uint8)
    _mark_card(page.image, moves.CHOICE_BOXES[8])
    with pytest.raises(ValueError, match='not visible'):
        moves.hif_choice_grid(page.image, expected_count=20, target_slot=8)
    page.footer, page.enabled = footer, True
    monkeypatch.setattr(moves, '_cells', READ_CELLS)
    monkeypatch.setattr(moves, '_choice_selected_slot', hif_choice_panel._choice_selected_slot)
    monkeypatch.setattr(deck, '_plus', lambda _: 1)
    monkeypatch.setattr(moves, 'load_formation_thumbnail_matcher', lambda: NS(identify_deck_family=lambda _: DECLARATION))
    assert page.read('selected') and page.read('fading')
    assert page.taps == [('confirm-move-choice', 360, 1160)]


@pytest.mark.parametrize('box', [NINTH, moves.CHOICE_BOXES[8]])
@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.parametrize('lost', ['family', 'grade'])
def test_missing_selected_thumbnail_uses_the_current_detail_only(page, monkeypatch, box, restart, lost):
    page.cells = {8: (DECLARATION, 1, box)}
    page.footer = '0/1 移動'
    assert page.read('preview')
    if restart:
        _restart(page, page.moves.snapshot())
    page.image = np.zeros((1280, 720, 3), np.uint8)
    if box == NINTH:
        page.image[440:476] = 240
    _mark_card(page.image, box)
    page.footer, page.enabled = '1/1 移動', True
    monkeypatch.setattr(catalog, 'catalog', READ_CATALOG)
    monkeypatch.setattr(moves, '_cells', READ_CELLS)
    monkeypatch.setattr(moves, '_choice_selected_slot', hif_choice_panel._choice_selected_slot)
    monkeypatch.setattr(deck, '_plus', lambda _: None if lost == 'grade' else 1)
    matcher = NS(identify_deck_family=lambda _: None if lost == 'family' else DECLARATION)
    monkeypatch.setattr(moves, 'load_formation_thumbnail_matcher', lambda: matcher)
    detail, prior, tap = 'アイドル宣言＋', page.ocr, page.moves.tap

    def ocr(frame, *, roi):
        if roi == (170, 95, 550, 65):
            return [NS(text=detail, box=(191, 108, 160, 35))]
        return prior(frame, roi=roi)

    def guarded(x, y, *, phase):
        nonlocal detail
        assert phase == 'confirm-move-choice'
        for detail in ('巻き返し+', 'アイドル宣言', 'アイドル宣言++', '', 'アイドル'):
            assert not page.moves.same_target(page.image, (x, y), phase)
        detail = 'アイドル宣言＋'
        assert page.moves.same_target(page.image, (x, y), phase)
        return tap(x, y, phase=phase)

    page.ocr, page.moves.tap = ocr, guarded
    assert page.read('selected') and page.read('fading')
    assert [r['job'] for r in page.moves.receipts] == [41, 42]
    assert [r['phase'] for r in page.moves.receipts] == ['preview-move-choice', 'confirm-move-choice']


@pytest.mark.parametrize('box', [NINTH, moves.CHOICE_BOXES[8]])
@pytest.mark.parametrize('counted', [True, False])
@pytest.mark.parametrize('restart', [True, False])
def test_marked_shrunken_choice_rebinds_its_real_face_without_another_tap(
        page, monkeypatch, box, counted, restart):
    page.cells = {8: (DECLARATION, 1, box)}
    page.footer = '0/1 移動' if counted else '移動'
    assert page.read('first')
    if restart:
        _restart(page, page.moves.snapshot())
    page.image = image = np.zeros((1280, 720, 3), dtype=np.uint8)
    if box == NINTH:
        image[440:476] = 240
    x, y, w, h = box
    image[y:y+h, x:x+w] = 180
    image[y+13:y+h-13, x+13:x+w-13] = 255
    # Remove the unselected horizontal edges but leave a readable face.
    image[y-8:y, x:x+w] = image[y+h:y+h+8, x:x+w] = 180
    page.footer, page.enabled = ('1/1 移動' if counted else '移動'), True
    monkeypatch.setattr(moves, '_cells', READ_CELLS)
    monkeypatch.setattr(moves, '_choice_selected_slot', hif_choice_panel._choice_selected_slot)
    monkeypatch.setattr(deck, '_plus', lambda _: 1)
    matcher = NS(identify_deck_family=lambda _: DECLARATION)
    monkeypatch.setattr(moves, 'load_formation_thumbnail_matcher', lambda: matcher)
    assert not READ_CELLS(image, required=[8])
    for u in (x - 12, x + w + 4):
        for v in (y - 12, y + h + 4):
            image[v:v+8, x-12:x+w+12] = image[y-12:y+h+12, u:u+8] = (0, 140, 255)
    assert moves._choice_selected_slot(image, (box,)) == 0
    with pytest.raises(ValueError, match='not visible'):
        moves.hif_choice_grid(image, expected_count=20, target_slot=8, scroll_offset=0 if box == NINTH else None)
    dispatch = page.moves.tap

    def guarded(cx, cy, *, phase):
        assert phase == 'confirm-move-choice'
        def check():
            return page.moves.same_target(page.image, (cx, cy), phase)

        with monkeypatch.context() as change:
            change.setattr(matcher, 'identify_deck_family', lambda _: 'other')
            assert not check()
        with monkeypatch.context() as change:
            change.setattr(deck, '_plus', lambda _: 0)
            assert not check()
        assert check()
        return dispatch(cx, cy, phase=phase)

    page.moves.tap = guarded
    assert page.read('selected') and page.read('fading')
    assert [r['job'] for r in page.moves.receipts] == [41, 42]
    assert page.taps[-1] == ('confirm-move-choice', 360, 1160)


def test_restore_before_page_then_selected_and_confirmed_jobs(page):
    writes = []
    page.save_screen_pending = lambda: writes.append(page.moves.snapshot())
    assert page.moves.snapshot() is None
    page.moves.remember(NS(drinks=[NS(slot=2, drink_id=TEA)]), 'drink:2')
    _restart(page, page.moves.snapshot())
    page.title = '移動'  # The destination still has to come from the original bottle.
    assert page.read('first')
    before, after = writes
    assert before['sending']['slot'] == 8 and before['sending']['job'] is None and not before['receipts']
    assert after['sending'] is None and after['receipts'][0]['job'] == 41
    with pytest.raises(ValueError, match='receipt_missing'):
        _restart(page, before)
    _restart(page, after)
    assert page.read('unsettled') and len(page.taps) == 1
    page.selected, page.enabled = NINTH, True
    assert page.read('confirm')
    assert after['panel']['selected'] == 0 and len(after['receipts']) == 1
    _restart(page, writes[-1])
    page.cells.clear()  # A confirmed page is no longer a source of new targets.
    page.footer = '2/1 移動'  # The fading footer can be misread while the panel closes.
    assert page.read('await close')
    page.title = '手札へ移動'
    assert page.read('different title without a second effect')
    page.bubble = False
    assert not page.read('closed')
    assert [r['phase'] for r in page.moves.receipts] == ['select-move-choice', 'confirm-move-choice']
    assert len(page.taps) == 2 and len(writes) == 4


def test_restore_quota_preview_then_wait_for_real_count(page):
    page.moves.remember(NS(drinks=[NS(slot=0, drink_id=TEA)]), 'drink:0')
    page.footer = '0/1 移動'
    assert page.read('screen-1')
    _restart(page, page.moves.snapshot())
    # A reopened screen in the same trace can restart its local frame counter.
    page.selected = NINTH
    assert page.read('screen-1')
    _restart(page, page.moves.snapshot())
    assert page.read('pending count') and len(page.taps) == 2
    page.footer, page.enabled = '1/1 移動', True
    assert page.read('verified')
    assert [r['phase'] for r in page.moves.receipts] == [
        'preview-move-choice', 'select-move-choice', 'confirm-move-choice']


def test_recovered_limit_confirmation_cannot_be_sent_twice(page):
    page.effects['tea'] = _effect('Hold', 0, 2)
    page.moves.remember(NS(hand=[NS(slot=0, card_id='hold', upgrade=1)]), 'play:0')
    page.footer = '0/2 移動'
    del page.cells[0]
    assert page.read('first')
    _restart(page, page.moves.snapshot())
    page.footer, page.enabled = '1/2 移動', True
    assert page.read('confirm')
    _restart(page, page.moves.snapshot())
    page.bubble, page.prompt = False, '上限まで選択せず実行しますか？'
    assert page.read('limit')
    _restart(page, page.moves.snapshot())
    assert page.read('limit still open')
    assert [r['job'] for r in page.moves.receipts] == [41, 42, 43]
    assert len(page.taps) == 3


def test_restore_second_panel_keeps_earlier_receipts_without_reusing_cells(page):
    page.plays['mixed', 1] = ('tea', 'vinegar')
    page.moves.remember(NS(hand=[NS(slot=1, card_id='mixed', upgrade=1)]), 'play:1')
    assert page.read('first')
    page.selected, page.enabled = NINTH, True
    assert page.read('first confirm')
    _restart(page, page.moves.snapshot())
    page.selected, page.enabled, page.title = None, False, '手札へ移動'
    del page.cells[8]
    assert page.read('second')
    _restart(page, page.moves.snapshot())
    page.selected, page.enabled = FIRST, True
    assert page.read('second confirm')
    _restart(page, page.moves.snapshot())
    assert page.read('still here')
    assert [r['targets'] for r in page.moves.receipts] == [[8], [8], [0], [0]]
    page.moves.finish()
    assert page.moves.token is page.moves.panel is page.moves.view is page.moves.moves is None
    assert page.moves.snapshot() is None and len(page.moves.receipts) == 4
    page.moves.remember(NS(hand=[]), 'skip')
    assert page.moves.snapshot()['token'] == 'skip' and not page.moves.receipts


def test_unknown_card_remains_bound_to_its_token_after_restart(page):
    page.moves.remember(NS(hand=[NS(slot=1, card_id=None)]), 'play:1')
    _restart(page, page.moves.snapshot())
    assert page.read('explicit title')
    assert page.moves.receipts[0]['purpose'] == 'play:1'
    assert page.moves.panel.move.source is None


def test_restored_quota_does_not_confirm_a_different_visible_form(page):
    page.footer = '0/1 移動'
    assert page.read('original')
    _restart(page, page.moves.snapshot())
    page.cells[8] = (DECLARATION, 0, NINTH)
    page.footer, page.enabled = '1/1 移動', True
    with pytest.raises(ValueError, match='target_changed'):
        page.read('wrong form')
    assert len(page.taps) == 1


def test_restore_rejects_cross_action_and_conflicting_receipts(page):
    page.moves.remember(NS(drinks=[NS(slot=0, drink_id=TEA)]), 'drink:0')
    assert page.read('original')
    page.selected, page.enabled = NINTH, True
    assert page.read('confirm')
    for mutate in (lambda data: data.update(token='drink:1'),
                   lambda data: data['receipts'][0].update(slot=0),
                   lambda data: data['receipts'][0].update(frame=''),
                   lambda data: data['receipts'][1].update(job=41),
                   lambda data: data['receipts'].pop(),
                   lambda data: data['panel'].update(selected=0)):
        raw = page.moves.snapshot()
        mutate(raw)
        with pytest.raises(ValueError):
            _restart(page, raw)
    assert len(page.taps) == 2


def test_exam_memory_keeps_one_primary_and_each_substep_across_restart(page, tmp_path):
    from agent.live_decision.live_core.ports import Attempt, TurnMemory
    from agent.live_decision.live_core.memory import ExamJournal
    from agent.live_decision.live_core.receipts import tap_intent
    from agent.live_decision.live_core.screen_receipt import snapshot

    label = 'cultivation-recommended'
    memory = TurnMemory(label)
    journal = ExamJournal(None, label, page.log)
    journal.path = tmp_path / 'exam_memory.json'
    action = Attempt('drink:2', 0., NS(signature=(5, 31, 0, (('first', True),), ((2, TEA),))))
    for job, phase in enumerate(('drink-open', 'drink-use'), 11):
        intent = tap_intent(phase=phase, frame=phase, point=(502, 903), purpose=action.token, run='owner')
        action.receipts.append(dict(intent, job=job))
    writes = []

    def save():
        journal.save(memory, screen_pending=snapshot(action, page.moves.snapshot()))
        writes.append(json.loads(journal.path.read_bytes())['screen_pending'])

    def reopen():
        new = ExamJournal(None, label, page.log)
        new.path = journal.path
        new.open(TurnMemory(label))
        assert new.screen_pending['confirmed']['job'] == 12
        _restart(page, new.screen_pending['moves'])

    page.save_screen_pending = save
    page.moves.remember(NS(drinks=[NS(slot=2, drink_id=TEA)]), action.token)
    assert page.read('target')
    reopen()
    page.selected, page.enabled = NINTH, True
    assert page.read('commit')
    reopen()
    assert page.read('end of animation') and len(page.taps) == 2
    assert [entry['moves']['sending'] is not None for entry in writes] == [True, False, True, False]
    assert [row['job'] for row in writes[-1]['moves']['receipts']] == [41, 42]
    assert [row['job'] for row in writes[-1]['receipts']] == [11, 12]
    page.moves.finish()
    journal.save(memory, screen_pending=None)
    assert 'screen_pending' not in json.loads(journal.path.read_bytes())


def test_guard_rechecks_phase_count_and_actual_buttons_without_advancing(page, monkeypatch):
    page.capture = lambda: pytest.fail('the guard already supplied the frame')
    page.moves.remember(NS(drinks=[NS(slot=1, drink_id=TEA)]), 'drink:1')
    page.effects['tea'] = _effect('Hold', 0, 2)
    del page.cells[0]
    page.footer = '0/2 移動'
    dispatch = page.moves.tap

    def guarded(x, y, *, phase):
        page.image = NS(shape=page.image.shape)
        before = page.moves.snapshot()
        check = page.moves.same_target
        point = x, y
        assert check(page.image, point, phase)
        assert not check(page.image, (x + 1, y), phase)
        assert not check(page.image, point, 'other-phase')
        with monkeypatch.context() as change:
            if phase == 'preview-move-choice':
                change.setattr(page, 'selected', NINTH)
            elif phase == 'select-move-choice':
                change.setattr(page, 'footer', '1/2 移動')
            elif phase == 'confirm-move-choice':
                change.setattr(page, 'enabled', False)
            else:
                assert phase == 'confirm-move-limit'
                change.setattr(page, 'prompt', 'スキルカード使用確認')
            assert not check(page.image, point, phase)
        assert page.moves.snapshot() == before
        return dispatch(x, y, phase=phase)

    page.moves.tap = guarded
    assert page.read('open')
    page.selected = NINTH
    assert page.read('previewed')
    page.footer, page.enabled = '1/2 移動', True
    assert page.read('ready')
    page.bubble, page.prompt = False, '上限まで選択せず実行しますか？'
    assert page.read('limit') and page.read('unchanged')
    assert [r['phase'] for r in page.moves.receipts] == [
        'preview-move-choice', 'select-move-choice', 'confirm-move-choice', 'confirm-move-limit']
    assert not page.moves.same_target(page.image, (523, 1159), 'confirm-move-limit')


def test_guard_requires_the_same_single_selection_and_enabled_button(page, monkeypatch):
    assert page.read('choose')
    page.selected, page.enabled = NINTH, True
    dispatch = page.moves.tap

    def guarded(x, y, *, phase):
        assert phase == 'confirm-move-choice'
        page.image = NS(shape=page.image.shape)
        for key, value in [('selected', None), ('selected', FIRST), ('title', '手札へ移動'),
                           ('footer', '2/1 移動'), ('cover', True), ('bubble', False)]:
            with monkeypatch.context() as change:
                change.setattr(page, key, value)
                assert not page.moves.same_target(page.image, (x, y), phase)
        with monkeypatch.context() as change:
            change.setattr(moves, 'battle_choice_buttons', lambda _: (None, (450, 1120, 100, 50)))
            assert not page.moves.same_target(page.image, (x, y), phase)
        assert page.moves.same_target(page.image, (x, y), phase)
        return dispatch(x, y, phase=phase)

    page.moves.tap = guarded
    assert page.read('confirmed')
    assert len(page.taps) == 2


def test_screen_port_rejects_refresh_that_moved_the_card_before_dispatch(page, monkeypatch):
    from agent.live_decision.live_core import ports

    port = object.__new__(ports.ScreenPort)
    port.host, port.moves, port.attempt, port.last_image = page, page.moves, None, page.image
    port.device = NS(tap=lambda *_: pytest.fail('old target must not reach the device'), last_dispatch=None)
    monkeypatch.setattr(ports, 'resolve_overlay', lambda *a, **kw: NS(phase='choice'))

    def refresh(image, point):
        assert image is page.image and point == (139, 863)
        page.image = NS(shape=image.shape)
        page.cells[0], page.cells[8] = (DECLARATION, 1, FIRST), ('weak', 0, NINTH)
        return page.image

    port.guard = refresh
    writes = []
    page.save_screen_pending = lambda: writes.append(page.moves.snapshot())
    original, cells = page.moves.tap, page.cells.copy()
    page.moves.tap = port.tap
    with pytest.raises(TargetChanged, match='select-move-choice'):
        page.read('before refresh')
    assert writes[0]['sending']['phase'] == 'select-move-choice'
    assert writes[-1]['sending'] is None and writes[-1]['panel']['steps'] == []
    assert not page.moves.receipts and not page.taps
    page.moves.tap, page.cells = original, cells
    _restart(page, writes[-1])
    assert page.read('reobserved') and page.read('waiting')
    assert page.taps == [('select-move-choice', 139, 863)]
    assert page.moves.receipts[0]['frame'] == 'reobserved'


def test_guard_rewrites_frame_in_durable_intent_before_the_device_and_receipt(page, monkeypatch):
    from agent.live_decision.live_core import ports

    port = object.__new__(ports.ScreenPort)
    port.host, port.moves, port.attempt, port.last_image = page, page.moves, None, page.image
    monkeypatch.setattr(ports, 'resolve_overlay', lambda *a, **kw: NS(phase='choice'))
    writes = []
    page.save_screen_pending = lambda: writes.append(page.moves.snapshot())

    def refresh(image, point):
        assert writes[-1]['sending']['frame'] == 'screen-1'
        port.device.sequence = 2
        page.image = NS(shape=image.shape)
        return page.image

    def tap(x, y):
        assert writes[-1]['sending']['frame'] == 'screen-2'
        page.taps.append((x, y))
        port.device.last_dispatch = NS(status='succeeded', receipt_id=375)

    port.guard, port.device = refresh, NS(tap=tap, sequence=1, last_dispatch=None)
    page.moves.tap = port.tap
    assert page.read('screen-1')
    assert len(writes) == 3 and writes[-1]['sending'] is None
    assert [(r['frame'], r['job']) for r in writes[-1]['receipts']] == [('screen-2', 375)]
    assert page.logs[-1]['frame'] == 'screen-2'
    page.selected, page.enabled = NINTH, True
    assert page.read('screen-2') and page.taps == [(139, 863)]


def test_withdrawn_confirmation_requires_a_new_mark_and_keeps_prior_job(page):
    assert page.read('selected')
    prior = page.moves.receipts.copy()
    page.selected, page.enabled = NINTH, True
    dispatch = page.moves.tap

    def veto(x, y, *, phase):
        raise TargetChanged(phase)

    page.moves.tap = veto
    with pytest.raises(TargetChanged):
        page.read('stale mark')
    assert page.moves.snapshot()['sending'] is None and page.moves.receipts == prior
    page.moves.tap, page.selected = dispatch, None
    assert page.read('no mark') and len(page.taps) == 1
    page.selected = NINTH
    assert page.read('guarded') and page.read('still open')
    assert [row['job'] for row in page.moves.receipts] == [41, 42]


def test_ordinary_dispatch_error_is_not_a_guard_withdrawal(page):
    writes = []
    page.save_screen_pending = lambda: writes.append(page.moves.snapshot())

    def uncertain(x, y, *, phase):
        raise RuntimeError('target changed')

    page.moves.tap = uncertain
    with pytest.raises(RuntimeError, match='target changed'):
        page.read('maybe sent')
    assert len(writes) == 1 and writes[0]['sending']['job'] is None
    with pytest.raises(ValueError, match='receipt_missing'):
        page.read('do not resend')
    with pytest.raises(ValueError, match='receipt_missing'):
        _restart(page, writes[0])


@pytest.mark.parametrize('overlay', [None, NS(phase='covered', reason='dialog')])
def test_screen_port_refresh_defers_only_the_bound_limit_prompt(page, monkeypatch, overlay):
    from agent.live_decision.live_core import ports

    page.title, page.footer = '手札へ移動', '0/2 移動'
    del page.cells[0]
    assert page.read('initial')
    page.footer, page.enabled = '1/2 移動', True
    assert page.read('confirmed')
    page.bubble, page.prompt = False, '上限まで選択せず実行しますか？'
    port = object.__new__(ports.ScreenPort)
    port.host, port.moves, port.attempt = page, page.moves, None
    dispatch = page.moves.tap

    def guarded(x, y, *, phase):
        assert phase == 'confirm-move-limit'
        page.image = NS(shape=page.image.shape)
        monkeypatch.setattr(ports, 'resolve_overlay', lambda *a, **kw: overlay)
        assert port._same_target(page.image, (x, y), phase)
        with monkeypatch.context() as change:
            change.setattr(page, 'prompt', 'ドリンク使用確認')
            assert not port._same_target(page.image, (x, y), phase)
        monkeypatch.setattr(ports, 'resolve_overlay', lambda *a, **kw: NS(phase='communication', reason='network'))
        assert not port._same_target(page.image, (x, y), phase)
        return dispatch(x, y, phase=phase)

    page.moves.tap = guarded
    assert page.read('limit') and page.read('after')
    assert page.taps.count(('confirm-move-limit', 523, 1159)) == 1
