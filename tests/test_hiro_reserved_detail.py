"""Offline formation slot selection and optional inventory detail reads."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.route import support_detail as detail
from agent.route import inventory_supports
from agent.route import cultivation_formation as form
from agent.production.brain import formation_plan as planner
from agent.production.vision import support_screens
from agent.production.devices.base import DeviceError


def test_reserved_slots_rotate_per_idol_and_tab(tmp_path, monkeypatch):
    def pick(idol, kind='support', rows=()):
        return planner.pick_reserved(tmp_path, 'hif', kind, idol, rows)

    clock = iter([10, 20, 30, 40])
    monkeypatch.setattr(planner, 'time', SimpleNamespace(time_ns=lambda: next(clock)))
    assert pick('A') == 18
    planner.record_slots(tmp_path, 'hif', {'support': 18}, idol='A')
    assert pick('A') == 18 and pick('B') == 19 and pick('B', 'memory') == 18
    assert pick('A', rows=[dict(mode='hif', kind='support', set=20, filled=0)]) == 20
    assert pick('A', rows=[dict(mode='hif', kind='support', set=20, filled=0, carried=True)]) == 18
    for who, number in [('B', 19), ('C', 20)]:
        planner.record_slots(tmp_path, 'hif', {'support': number}, idol=who)
    assert pick('B') == 19 and pick('D') == 18
    planner.record_slots(tmp_path, 'hif', {'support': 18}, idol='D')
    assert pick('A') == 19
    assert planner.pick_reserved(tmp_path, 'nia', 'support', 'A') == 18
    assert planner.pick_reserved(None, 'hif', 'support', 'B') == 18


@pytest.fixture
def inventory(monkeypatch):
    known = dict(support_card_id='A', level=50, partial=False, col=0, row_y=600, center=(138, 659))
    tile = dict(support_card_id=None, level=None, partial=False, col=1, row_y=600, center=(360, 659), attr='Vo')
    board = SimpleNamespace(tile=tile, actions=[], scene='list', open=True, name='楽しく悩もう', lv='Lv20/40', fail=False)
    picture = np.zeros((1280, 720, 3), np.uint8)
    data = dict(id='B', name=board.name, type='SupportCardType_Vocal', rarity='SupportCardRarity_Sr')
    monkeypatch.setattr(detail.master, 'rows', lambda _: [data])

    board.stationary = False

    def read(img):
        if img is picture:
            return None
        return dict(controls=dict(cancel=(640, 1150)), cards=[known, tile] if img == 0 or board.stationary else [known], page=1)

    def swipe(*xy, duration, hold):
        board.actions.append((xy, duration, hold))
        if xy[:2] == xy[2:] and board.open:
            board.scene = 'detail'

    def click(*xy):
        board.actions.append(xy)
        if board.scene == 'detail':
            assert xy == (300, 1212)
            board.scene = 'list'

    def shoot():
        if board.scene == 'detail':
            return picture
        return sum(a[0] == inventory_supports.LIST_SWIPE for a in board.actions)

    def boxes(image):
        if image is not picture:
            return []
        return [('上限解放', 1., (400, 1040, 580, 1120)), ('Lv強化', 1., (100, 1040, 280, 1120)),
                (board.name, 1., (450, 10, 698, 42)), (board.lv, 1., (113, 342, 281, 390))]

    def crop(_, box, scale):
        if board.fail:
            raise ValueError('unreadable')
        return board.name if box == detail.TITLE else board.lv

    monkeypatch.setattr(detail, '_crop', crop)
    monkeypatch.setattr(support_screens, 'read_support_list', read)
    board.dev = SimpleNamespace(shoot=shoot, swipe=swipe, click=click, ocr=boxes, sleep=lambda _: None)
    return board


@pytest.mark.parametrize('identity,level', [(None, 20), ('B', None), (None, None)])
def test_one_long_press_on_unread_card_then_return_and_scan_to_tail(inventory, identity, level):
    inventory.tile.update(support_card_id=identity, level=level)
    result = form.scan_support_inventory(inventory.dev)
    assert result['scan_finished'] and result['cards']['B']['level'] == 20
    assert result['scan_diagnostics']['detail_recovered'] == 1
    assert inventory.actions[:2] == [((360, 659, 360, 659), .2, 1.3), (300, 1212)]
    assert inventory.actions[-1] == (640, 1150)
    assert len(inventory.actions) == 5


@pytest.mark.parametrize('case', ['unreadable', 'wrong_title', 'not_open', 'no_level', 'wrong_slot'])
def test_failed_detail_does_not_block_remaining_cards(inventory, case):
    if case == 'unreadable':
        inventory.fail = True
    if case == 'wrong_title':
        inventory.name = '別のカード'
    if case == 'not_open':
        inventory.open = False
    if case == 'no_level':
        inventory.lv = 'Lv 60/80'
    if case == 'wrong_slot':
        inventory.tile['support_card_id'] = 'C'
    result = form.scan_support_inventory(inventory.dev)
    assert result['scan_finished'] and not result['complete']
    assert list(result['cards']) == ['A']
    assert inventory.actions[-1] == (640, 1150)
    assert inventory.actions.count((300, 1212)) == int(case != 'not_open')


def test_no_detail_when_complete_or_partial(inventory):
    inventory.tile.update(support_card_id='B', level=10)
    form.scan_support_inventory(inventory.dev)
    inventory.tile.update(support_card_id=None, partial=True)
    form.scan_support_inventory(inventory.dev)
    assert not any(a[0] == (360, 659, 360, 659) for a in inventory.actions)


def test_stationary_tail_does_not_retry_the_same_unread_detail(inventory):
    inventory.stationary = True
    inventory.fail = True
    result = form.scan_support_inventory(inventory.dev)
    assert result['scan_finished'] and not result['complete']
    assert inventory.actions.count((300, 1212)) == 1
    assert inventory.actions[-1] == (640, 1150)


def test_input_failure_is_not_an_ocr_miss(inventory):
    def failed(*args, **kwargs):
        raise DeviceError('lost input')
    inventory.dev.swipe = failed
    with pytest.raises(DeviceError, match='lost input'):
        form.scan_support_inventory(inventory.dev)
