"""仅用离线像素和可推进的会话测试培育卡牌操作。"""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.production import master
from agent.production.vision import deck, pages, ui_templates
from agent.production.devices import active
from agent.production.produce import ops, shop, card_ops
from agent.production.vision.ocr import Box
from agent.production.devices.base import DeviceError


class Device:
    def __init__(self):
        self.now = 0.
        self.taps = []
        self.swipes = []
        self.read = lambda: 'grid'
        self.screen = SimpleNamespace(shot=lambda: SimpleNamespace(img=self.read()))
        self.device = self

    def clock(self):
        return self.now

    def sleep(self, duration):
        self.now += duration

    def checkpoint(self):
        pass

    def tap(self, x, y):
        self.taps.append((x, y))
        return len(self.taps)

    def swipe(self, x1, y1, x2, y2, **kw):
        self.swipes.append(y1 - y2)
        return len(self.swipes)


@pytest.fixture
def dev(monkeypatch):
    instance = Device()
    monkeypatch.setattr(card_ops, 'LAST_CHANGED', None)
    monkeypatch.setattr(card_ops, 'LAST_MISSING', None)
    with active.bound(instance), card_ops.segment_scope():
        yield instance


def _cell(cid, level=0, index=0):
    row, col = divmod(index, 4)
    return dict(index=index, card_id=cid, upgrade=level, name=cid, row=row, col=col,
                center=[140 + col * 147, 740 + row * 147])


def _text(text, x=510, y=1160):
    return text, 1., (x - 10, y - 10, x + 10, y + 10)


def _mark(x, y=947):
    return ui_templates.Match(Box(x, y, x + 18, y + 18), 1.)


def test_segment_resets_and_restores_on_exception(dev):
    outside = card_ops._change_run()
    card_ops._STAGE2_CANCELS['old', 1] = 2
    card_ops.LAST_CHANGED, card_ops.LAST_MISSING = dict(card_id='old'), 'missing'
    with pytest.raises(RuntimeError, match='hand back'), card_ops.segment_scope():
        assert not card_ops._STAGE2_CANCELS
        assert card_ops.LAST_CHANGED is card_ops.LAST_MISSING is None
        assert card_ops._change_run() is not outside
        raise RuntimeError('hand back')
    assert card_ops.LAST_CHANGED == dict(card_id='old')
    assert card_ops.LAST_MISSING == 'missing'
    assert card_ops._STAGE2_CANCELS == {('old', 1): 2}
    assert card_ops._change_run() is outside


@pytest.mark.parametrize('columns', [(213, 352, 491), (144, 283, 421, 560)])
def test_missing_column_does_not_reindex(columns):
    marks = [_mark(x) for x in columns]
    for i, mark in enumerate(marks):
        mixed = [_mark(306, 886), *reversed(marks)]
        assert card_ops._stage1_mark(mixed, i) == mark
        mixed.remove(mark)
        assert card_ops._stage1_mark(mixed, i, columns[i] + 9) is None
    assert card_ops._stage1_mark(marks[1:], 0) is None
    assert card_ops._stage1_mark(marks[1:], 1) == marks[1]
    assert card_ops._stage1_mark(marks, len(columns)) is None


def test_stage1_waits_for_letter_then_next_and_title(dev, monkeypatch):
    frames = iter(('empty', 'four', 'next', 'grid'))
    dev.read = lambda: next(frames)
    monkeypatch.setattr(ui_templates, 'tpl', lambda name: SimpleNamespace(exists=lambda frame: frame == 'grid'))
    monkeypatch.setattr(ui_templates, 'find_enabled', lambda name, frame: _mark(410, 1150) if frame == 'next' else None)
    monkeypatch.setattr(card_ops, 'find_card_marks',
                        lambda frame, *_: [_mark(x) for x in (144, 283, 421, 560)] if frame == 'four' else [])
    assert card_ops.change_stage1(None, 3, cancel=True, x=569)
    assert dev.taps == [(569, 956), (419, 1159)]


def test_copy_selection_keeps_slot_then_level_and_protection(monkeypatch):
    copies = [_cell('a', level, i) for i, level in enumerate((1, 0, 0))]
    assert card_ops.pick_change_target(copies, card_id='a', remove_index=2, remove_upgrade=0)[0] is copies[2]
    assert card_ops.pick_change_target(copies, card_id='a', remove_index=0, remove_upgrade=0)[0] is copies[1]
    assert card_ops.pick_change_target(copies, card_id='a', remove_upgrade=2)[0] is None
    copies[2]['upgrade'] = None
    assert card_ops.pick_change_target(copies, card_id='a', remove_upgrade=2)[0] is copies[2]
    monkeypatch.setattr(card_ops, 'PROTECTED_PROVIDER', lambda: {'a'})
    assert card_ops.pick_change_target(copies)[0] is None
    assert card_ops.pick_change_target([*copies, _cell(None), _cell('b')])[0]['card_id'] == 'b'


def test_loading_preserves_best_frame_and_geometry(dev, monkeypatch):
    seen = []
    frames = iter([2, 2, 1, 2, 1, 1])

    def read(frame, area, geometry):
        seen.append((frame, geometry))
        return dict(cards=[_cell(None)] * frame + [_cell('x')] * (2-frame))

    monkeypatch.setattr(deck, 'read_card_dialog', read)
    frame, dialog = card_ops.read_loaded(lambda: next(frames), (0, 0, 1, 1), geometry='dialog')
    assert (frame, dialog['cards'][1]['card_id']) == (1, 'x')
    assert seen == [(i, 'dialog') for i in (2, 2, 1, 2, 1, 1)]
    assert dev.now == pytest.approx(2.)


def _screens(dev, monkeypatch, *, overlap=True):
    def position():
        return int(bool(dev.swipes) and dev.swipes[-1] > 0)

    dev.read = position
    monkeypatch.setattr(deck, 'dialog_scroll', lambda frame, _: dict(scrollable=True, at_top=frame == 0))

    def grid(frame, _):
        shift = frame * (4 if overlap else 8)
        cards = [_cell(f'card-{shift+i}', index=i) for i in range(8)]
        return dict(cards=cards, selected_card=cards[1] if dev.taps else None)

    monkeypatch.setattr(deck, 'read_card_dialog', grid)


def test_full_deck_merges_global_slots_and_restores(dev, monkeypatch):
    _screens(dev, monkeypatch)
    result = card_ops.scan_dialog_deck(card_ops.CHANGE2_CARD_AREA, expected=12)
    assert result['screens'] == 3 and result['complete']
    assert [(c['index'], c['card_id']) for c in result['cards']] == [(i, f'card-{i}') for i in range(12)]
    assert dev.swipes == [160, 160, -160] and not dev.taps


def test_unmerged_deck_never_used_for_decision(dev, monkeypatch):
    _screens(dev, monkeypatch, overlap=False)
    monkeypatch.setattr(shop, 'cancel_visible', lambda _: False)
    assert not card_ops.enhance_card(None, None, choose=lambda _: pytest.fail('不应做决策'), ocr=lambda _: [])
    assert not dev.taps


def test_layout_excludes_thumbnail_and_finds_event(monkeypatch):
    monkeypatch.setattr(deck, '_marks', lambda img, region: img)
    assert not card_ops.change2_layout([(101, 395), (125, 527), (132, 738)])['event']
    assert card_ops.change2_layout([(132, 498), (279, 499)]) == dict(
        event=True, area=card_ops.CHANGE2_EVENT_CARD_AREA, detail_box=deck.DETAIL_BOX)


def _exchange(dev, monkeypatch, cells, selected, *, event=False):
    marks = [(132, 498), (279, 499)] if event else []
    monkeypatch.setattr(deck, '_marks', lambda *_: marks)
    monkeypatch.setattr(deck, 'dialog_scroll', lambda *_: dict(scrollable=False))
    monkeypatch.setattr(deck, 'read_card_dialog',
                        lambda frame, area, **kw: dict(cards=cells, **(selected() if 'detail_box' in kw else {})))
    monkeypatch.setattr(ui_templates, 'tpl', lambda name: SimpleNamespace(exists=lambda frame: frame == 'grid'))
    monkeypatch.setattr(card_ops, '_change_confirmation', lambda frame, run=None: (501, 1158) if frame == 'confirm' else None)
    monkeypatch.setattr(card_ops, '_change_button',
                        lambda frame, event: _mark(351 if event else 511, 1152) if frame in ('grid', 'covered') else None)


def test_exchange_late_confirmation_observes_two_new_frames_and_real_upgrade(dev, monkeypatch):
    cells = [_cell('a', 1), _cell('a', None, 1)]
    _exchange(dev, monkeypatch, cells, lambda: dict(selected_card=dict(card_id='a', upgrade=0)))
    timeline = iter(['grid', 'grid', 'picked', 'picked', 'grid', 'grid', 'gone', 'confirm', 'confirm', 'gone', 'gone'])
    dev.read = lambda: next(timeline)
    assert card_ops.change_stage2(None, card_id='a', remove_index=1, remove_upgrade=0)
    assert dev.taps == [(287, 740)] + [(520, 1161)] * 2 + [(501, 1158)] * 2
    assert card_ops.LAST_CHANGED == dict(card_id='a', upgrade=0)
    assert card_ops.LAST_MISSING is None and next(timeline, None) is None


@pytest.mark.parametrize('event', [True, False])
def test_detail_identifies_the_target_despite_conflicting_grid(dev, monkeypatch, event):
    card_ops.LAST_CHANGED = {'card_id': 'stale'}
    _exchange(dev, monkeypatch, [_cell('a')], lambda: dict(agree=False, detail=_cell('a')), event=event)
    dev.read = lambda: 'grid' if len(dev.taps) < 2 else 'gone'
    assert card_ops.change_stage2(None, card_id='a')
    assert dev.taps == [(140, 740), (360 if event else 520, 1161)]
    assert card_ops.LAST_CHANGED == dict(card_id='a', upgrade=0)


@pytest.mark.parametrize('alternative', ['confirmed', 'conflict', 'wrong'])
def test_lesson_wrong_detail_rechecks_the_twin_before_cancelling(dev, monkeypatch, alternative):
    cells = [_cell('a', 1), _cell('b', 0, 1)]
    first = dict(selected=0, agree=False, detail=_cell('b'))
    second = {
        'confirmed': dict(selected=1, agree=True, selected_card=_cell('a', 1, 1)),
        'conflict': dict(selected=1, agree=False, detail=_cell('a', 1, 1)),
        'wrong': dict(selected=1, agree=True, selected_card=_cell('b', 0, 1)),
    }[alternative]

    def read():
        if len(dev.taps) == 1:
            return first
        if alternative == 'confirmed':
            cells[1] = second['selected_card']
        return second

    _exchange(dev, monkeypatch, cells, read)
    dev.read = lambda: 'grid' if len(dev.taps) < 3 else 'gone'
    accepted = alternative != 'wrong'
    assert card_ops.change_stage2(None, card_id='a', remove_upgrade=1) is accepted
    assert dev.taps == [(140, 740), (287, 740), (520, 1161) if accepted else card_ops.CHANGE_CANCEL_TAP]
    assert card_ops.LAST_CHANGED == (dict(card_id='a', upgrade=1) if accepted else None)
    assert card_ops._STAGE2_CANCELS == ({} if accepted else {('a', 1): 1})
    assert card_ops.LAST_MISSING == (None if accepted else 'a')


def test_matching_detail_does_not_require_an_extra_cell(dev, monkeypatch):
    cells = [_cell('a'), _cell('b', 0, 1), _cell(None, None, 2)]
    reads = iter([dict(selected=0, agree=False, detail=_cell('b')),
                  dict(selected=1, agree=False, detail=_cell('a')),
                  dict(selected=2, selected_card=_cell('a'))])
    _exchange(dev, monkeypatch, cells, lambda: next(reads))
    dev.read = lambda: 'grid' if len(dev.taps) < 3 else 'gone'
    assert card_ops.change_stage2(None, card_id='a')
    assert dev.taps == [(140, 740), (287, 740), (520, 1161)]
    assert next(reads)['selected'] == 2
    assert card_ops.LAST_CHANGED == dict(card_id='a', upgrade=0)


@pytest.mark.parametrize('locating', [True, False])
def test_unresolved_preview_never_counts_as_a_missing_copy(dev, monkeypatch, locating):
    cells = [_cell(None, None)] if locating else [_cell('a'), _cell(None, None, 1)]
    reads = iter([dict(agree=False, detail={}), dict(agree=False, detail=None)])
    _exchange(dev, monkeypatch, cells, lambda: next(reads))
    assert not card_ops.change_stage2(None, card_id='a')
    assert dev.taps[-1] == card_ops.CHANGE_CANCEL_TAP
    assert not card_ops._STAGE2_CANCELS and card_ops.LAST_MISSING is None
    assert card_ops.LAST_CHANGED is None


def test_unresolved_outing_does_not_tap_cancel(dev, monkeypatch):
    _exchange(dev, monkeypatch, [_cell('b')], lambda: {}, event=True)
    assert not card_ops.change_stage2(None, card_id='a')
    assert dev.taps == [] and card_ops.LAST_MISSING == 'a'
    assert card_ops._STAGE2_CANCELS == {('a', None): 1}


@pytest.mark.parametrize('remainder', ['grid', 'covered'])
def test_stuck_exchange_repeats_only_visible_change_and_returns_unconfirmed(dev, monkeypatch, remainder):
    _exchange(dev, monkeypatch, [_cell('a')], lambda: dict(selected_card=_cell('a')))
    dev.read = lambda: 'grid' if len(dev.taps) < 2 else remainder
    assert not card_ops.change_stage2(None, card_id='a')
    assert dev.taps == [(140, 740)] + [(520, 1161)] * int(card_ops.CHANGE_STAGE_TIMEOUT / card_ops.CHANGE_POLL)
    assert card_ops.LAST_CHANGED is None


@pytest.mark.parametrize('event', [False, True])
def test_actual_exchange_records_visible_grade_or_marks_deck_pending(dev, monkeypatch, event):
    from agent.production.loop import events

    cells = [_cell('a', 1), _cell('a', None, 1)]
    _exchange(dev, monkeypatch, cells, lambda: dict(selected_card=dict(card_id='a', upgrade=0)), event=event)
    timeline = iter(['grid', 'grid', 'picked', 'picked', 'grid', 'confirm', 'gone', 'gone'])
    dev.read = lambda: next(timeline)
    # 轮间换卡在设备回调侧取确认的点击，实际执行器仍持有选中等级。
    recorded = []
    before = [dict(card_id='a', upgrade=1), dict(card_id='a', upgrade=0)]
    state = SimpleNamespace(produce={'deck': before.copy()}, pending_review=[], field_status={})
    with events.exchange_scope(), active.record_click(lambda x, y: recorded.append((x, y))):
        first = dict(kind='ChangeCard', args=dict(stage=1, pick_index=0))
        events.events_from_step('SKILL_CARD_CHANGE_1', first, True, dict(candidates=[_cell('b')]), state.produce, seq=1)
        assert card_ops.change_stage2(None, card_id='a', remove_index=1, remove_upgrade=0)
        assert dev.taps == recorded == [(287, 740), (360 if event else 520, 1161), (501, 1158)]
        # 故意让动作中的旧计划等级与实际不同，账本只能信本次执行。
        action = dict(kind='ChangeCard', args=dict(stage=2, remove_card_id='a', remove_upgrade=1))
        change, = events.events_from_step('SKILL_CARD_CHANGE_2', action, True, {}, state.produce, seq=2)
        events._apply_deck(state, change)
    if event:
        assert 'remove_upgrade' not in change.args and state.produce['deck'] == before
        assert state.pending_review == ['produce.deck']
    else:
        assert change.args == dict(card_id='b', upgrade=0, remove_card_id='a', remove_upgrade=0)
        assert state.produce['deck'] == [before[0], dict(card_id='b', upgrade=0)]
        assert not state.pending_review


def test_art_guess_requires_unique_candidate_and_matching_grade(monkeypatch):
    frame = np.zeros((32, 32, 3), np.uint8)
    monkeypatch.setattr(master, 'card_by_asset', lambda key: SimpleNamespace(_id=key, name='目标'))
    monkeypatch.setattr(deck, 'grid_art_scores', lambda _: [('a', .44), ('b', .41)])
    monkeypatch.setattr(deck, '_plus', lambda _: 1)
    first = dict(_cell(None), rect=(0, 0, 16, 16))
    second = dict(_cell(None, index=1), rect=(16, 0, 16, 16))
    assert card_ops.guess_unread_target(frame, [first, second], 'a', 1) is None
    assert card_ops.guess_unread_target(frame, [first], 'b', 1) is None
    assert card_ops.guess_unread_target(frame, [first], 'a', 0) is None
    assert card_ops.guess_unread_target(frame, [first], 'a', 1)['guessed']
    with deck.readers(plus=lambda _: 0):
        assert card_ops.guess_unread_target(frame, [first], 'a', 0)['upgrade'] == 0
        assert card_ops.guess_unread_target(frame, [first], 'a', 1) is None
    assert card_ops.guess_unread_target(frame, [first], 'a', 1)['upgrade'] == 1


def test_confirm_ocr_uses_original_coordinates_and_propagates_bad_receipts(dev, monkeypatch):
    frame = np.zeros((1280, 720, 3), np.uint8)
    monkeypatch.setattr(ui_templates, 'tpl', lambda _: SimpleNamespace(exists=lambda _: False))
    monkeypatch.setattr(pages, 'dialog_header', lambda _: (410, 440))
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: [_text('決定', 506, 755)])
    assert not card_ops.confirm_change_dialog(frame) and not dev.taps
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: [_text('チェンジ確認', 100, 20), _text('決定', 506, 755)])
    assert card_ops.confirm_change_dialog(frame)
    assert dev.taps == [(506, 1155)]
    monkeypatch.setattr(dev, 'tap', lambda *a: False)
    with pytest.raises(DeviceError):
        card_ops.confirm_change_dialog(frame)


def _edit(monkeypatch, cells, selected, *, cancelable=False):
    monkeypatch.setattr(shop, 'cancel_visible', lambda frame: cancelable and frame != 'closed')
    monkeypatch.setattr(deck, 'dialog_scroll', lambda *_: dict(scrollable=False))
    monkeypatch.setattr(deck, 'read_card_dialog',
                        lambda frame, area: dict(cards=[] if frame == 'closed' else cells, **selected(frame)))


@pytest.mark.parametrize('kind', ['remove', 'enhance'])
def test_missing_target_on_mandatory_page_does_not_click(dev, monkeypatch, kind):
    _edit(monkeypatch, [_cell('a')], lambda _: {})
    assert not card_ops._card_op(kind, 'b', ocr=lambda _: [])
    assert dev.taps == []


def test_cancel_then_skip_uses_the_two_coordinate_callback(dev, monkeypatch):
    _edit(monkeypatch, [_cell('a')], lambda _: {}, cancelable=True)
    labels = iter([[], [_text('キャンセル', 165)], [_text('選択せず次へ')]])
    assert not card_ops.remove_card(None, None, ocr=lambda _: next(labels))
    assert dev.taps == [(165, 1160), (510, 1160)]


def test_selected_grade_conflict_never_submits_edit(dev, monkeypatch):
    _edit(monkeypatch, [_cell('a')], lambda _: dict(selected_card=_cell('a', 1)))
    assert not card_ops.enhance_card(None, 'a', ocr=lambda _: [])
    assert dev.taps == [(140, 740), (140, 740)]


@pytest.mark.parametrize('grid,detail', [(0, 0), (None, 1), (1, None), (1, 0)])
def test_training_exchange_cannot_take_another_grade_after_a_miss(dev, monkeypatch, grid, detail):
    cells = [_cell('goal', grid)]
    _exchange(dev, monkeypatch, cells, lambda: dict(selected_card=_cell('goal', detail)), event=True)
    card_ops._STAGE2_CANCELS['goal', 1] = card_ops.STAGE2_MAX_CANCELS
    assert not card_ops.change_stage2(None, card_id='goal', remove_upgrade=1, exact_grade=True)
    assert (360, 1161) not in dev.taps and card_ops.LAST_CHANGED is None


def test_training_exchange_keeps_known_source_and_rejects_missing_outgoing(dev, monkeypatch):
    from agent.production.contracts import Action, Decision, ActionKind
    from agent.production.loop.errors import ResumeBlocked
    from agent.production.produce.hif_deck import DeckPages

    _exchange(dev, monkeypatch, [_cell('material', 1)], lambda: dict(selected_card=_cell('material', 1)), event=True)
    dev.read = lambda: 'grid' if len(dev.taps) < 2 else 'gone'
    assert card_ops.change_stage2(None, card_id='material', remove_upgrade=1, exact_grade=True)
    assert dev.taps == [(140, 740), (360, 1161)] and card_ops.LAST_CHANGED == dict(card_id='material', upgrade=1)
    core = DeckPages()
    core._arena_training = object()
    core.s = SimpleNamespace(state=SimpleNamespace(produce={'step': 4}))
    core._change_missing_key, core._change_missing = 4, {'material': 1}
    decision = Decision(Action(ActionKind.CHANGE_CARD, dict(remove_card_id='material', remove_upgrade=1)))
    with pytest.raises(ResumeBlocked, match='其他卡'):
        core._exchange_target(None, decision, False)
    assert core._exchange_target(None, decision, True) == {'cancel': True}
    with pytest.raises(ResumeBlocked, match='保护牌'):
        core._exchange_target(None, decision, True)


def test_training_removal_needs_the_requested_copy_even_when_same_name_is_visible(dev, monkeypatch):
    _edit(monkeypatch, [_cell('card', 1)], lambda _: {})
    assert not card_ops.remove_card(None, 'card', exact_grade=0, ocr=lambda _: [])
    assert not dev.taps
    _edit(monkeypatch, [_cell('card', 1), _cell('card', 0, 1)], lambda _: dict(selected_card=_cell('card', None, 1)))
    assert not card_ops.remove_card(None, 'card', exact_grade=0, ocr=lambda _: [])
    assert dev.taps == [(287, 740), (287, 740)]


def test_reselect_preview_and_close_once(dev, monkeypatch):
    _edit(monkeypatch, [_cell('a')], lambda _: dict(selected_card=_cell('a') if len(dev.taps) >= 2 else None))
    dev.read = lambda: 'closed' if len(dev.taps) == 3 else 'grid'
    assert card_ops.enhance_card(None, 'a', ocr=lambda _: [_text('再タップで選択')] if len(dev.taps) == 1 else [])
    assert dev.taps == [(140, 740), (140, 740), (364, 1160)]


@pytest.mark.parametrize('stuck', [False, True])
def test_same_label_edit_confirmation_uses_one_second_spacing(dev, monkeypatch, stuck):
    _edit(monkeypatch, [_cell('a')], lambda _: dict(selected_card=_cell('a') if dev.taps else None), cancelable=True)
    def read():
        if len(dev.taps) < 3:
            return 'grid'
        return 'dialog' if stuck or dev.taps[-1][0] != 518 else 'closed'

    dev.read = read

    def remove():
        return card_ops.remove_card(None, 'a', ocr=lambda img: [] if img == 'closed' else [_text('削除', 518 if img == 'dialog' else 520)])

    sent_at = []
    tap = dev.tap
    def record(x, y):
        if len(dev.taps) >= 2:
            sent_at.append(dev.clock())
        return tap(x, y)
    dev.tap = record
    assert remove() is not stuck
    assert len(sent_at) == (10 if stuck else 2)
    assert all(t1 - t0 >= 1. for t0, t1 in zip(sent_at, sent_at[1:]))
    assert dev.taps == [(140, 740), (520, 1160), (520, 1160)] + [(518, 1160)] * (len(sent_at) - 1)


def test_choose_reads_all_cards_then_returns_to_current_visible_slot(dev, monkeypatch):
    _screens(dev, monkeypatch)
    current = deck.read_card_dialog
    monkeypatch.setattr(shop, 'cancel_visible', lambda _: False)
    monkeypatch.setattr(deck, 'read_card_dialog', lambda img, area: current(img, area) if len(dev.taps) < 2 else dict(cards=[]))
    seen = []

    def choose(rows):
        seen.extend(row['card_id'] for row in rows)
        return 'card-1'

    assert card_ops.enhance_card(None, None, choose=choose, expected_size=12, ocr=lambda _: [])
    assert seen == [f'card-{i}' for i in range(12)]
    assert dev.swipes == [160, 160, -160]
    assert dev.taps == [(287, 740), (364, 1160)]


def _reward_image(lit):
    result = np.zeros((1280, 720, 3), np.uint8)
    result[1045:1115, 240:480] = (35, 145, 250) if lit else (125, 125, 125)
    return result


@pytest.mark.parametrize('index', [0, 1, 2])
def test_bag_uses_lit_button_and_observed_transition(dev, index):
    images = [_reward_image(lit) for lit in (False, True, False)]
    dev.read = lambda: images[len(dev.taps)]
    assert card_ops.pitem_commit(None, index)
    assert dev.taps == [card_ops.PITEM_CENTERS[index], (360, 1080)]


def test_bag_rechecks_selection_and_receive_with_a_shared_attempt_budget(dev):
    gray, bright = _reward_image(False), _reward_image(True)
    dev.read = lambda: gray
    assert not card_ops.pitem_commit(None, 1)
    assert dev.taps == [(341, 870)] * card_ops.PITEM_TRIES
    dev.read = lambda: bright
    assert not card_ops.pitem_commit(None, 1)
    assert dev.taps.count((360, 1080)) == card_ops.PITEM_TRIES


@pytest.mark.parametrize('drink', [False, True])
@pytest.mark.parametrize('gray_rounds', [0, 1, 8])
def test_slow_reward_uses_visible_gray_button_then_returns_to_host(dev, monkeypatch, drink, gray_rounds):
    disabled = SimpleNamespace(center=(356, 1092))
    monkeypatch.setattr(ui_templates, 'tpl', lambda _: SimpleNamespace(
        find=lambda _: disabled if len(dev.taps) <= 2 * gray_rounds else None))
    if drink:
        selected = card_ops.drink_select_commit(1)
    else:
        selected = card_ops.card_select_commit(Box(251, 630, 289, 670))
    assert selected is (gray_rounds < 8)
    target = (360, 884) if drink else (270, 650)
    assert dev.taps == [target, disabled.center] * gray_rounds + ([target] if selected else [])
    assert dev.clock() == pytest.approx(gray_rounds * 2.5)


@pytest.mark.parametrize('remains', [True, False])
def test_receive_relocates_visible_label_and_stops_when_gone(dev, monkeypatch, remains):
    dev.read = lambda: _reward_image(False)
    monkeypatch.setattr(ops, 'find_receive', lambda _: (350 + len(dev.taps), 1092) if remains or len(dev.taps) < 2 else None)
    count = ops.confirm_acquire(timeout=.15)
    assert count == (3 if remains else 2)
    assert dev.taps == [(350 + i, 1092) for i in range(count)]


def test_drink_skip_requires_visible_choice(dev, monkeypatch):
    found = {}
    monkeypatch.setattr(ui_templates, 'tpl', lambda name: SimpleNamespace(find=lambda _: found.get(name)))
    assert not card_ops.drink_select_commit(None) and not dev.taps
    found.update({'InProduce.TextDontClaim': _mark(350, 997), 'InProduce.ButtonDontClaim': _mark(348, 1087)})
    assert card_ops.drink_select_commit(None)
    assert dev.taps == [(359, 1006), (357, 1096)]


@pytest.mark.parametrize('fn', [lambda: card_ops.drink_select_commit(-1), lambda: card_ops.pitem_commit(None, 3)])
def test_invalid_reward_slot_cannot_click(dev, fn):
    with pytest.raises(ValueError):
        fn()
    assert not dev.taps
