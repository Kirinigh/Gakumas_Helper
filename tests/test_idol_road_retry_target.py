"""A missed first tap is not permission to reselect by position alone."""

from types import SimpleNamespace

import pytest

from agent.live_decision.idol_road_maa import TowerScreen, IdolRoadMaaBattle
from agent.live_decision.idol_road_runtime import TowerFrame


@pytest.mark.parametrize('case', ['stable', 'swapped', 'disabled', 'missing', 'selected', 'no_skip', 'ordinary'])
def test_recorded_retry_rechecks_same_card_in_the_same_slot(case):
    host = object.__new__(IdolRoadMaaBattle)
    host.sequence = 2
    host.algorithm = 'recommended' if case == 'ordinary' else 'recorded'
    host.native_session = None
    host.context = SimpleNamespace()
    boxes = ((155, 884, 192, 248), (373, 884, 192, 248))
    previous = TowerFrame('first', 8, 'visual', 1200, 50, 12, ('a', 'b'), (), (0, 1))
    first = TowerScreen(previous, boxes, (620, 740, 80, 80), {})
    hand = {'swapped': ('b', 'a'), 'missing': ('a', None)}.get(case, previous.hand)
    host.hand_boxes = lambda _: (boxes, (0,) if case == 'disabled' else (0, 1))
    host.remaining_turns = lambda _: previous.turns
    host.read_stamina = lambda _: previous.stamina
    host.read_genki = lambda _: previous.genki
    host.current_skip = lambda *_: None if case == 'no_skip' else first.skip
    host._hif_has_select = lambda *_: case == 'selected'
    host.live_hand_titles = lambda *_: ({}, frozenset(), {})
    host.is_trouble_card = lambda _: False
    host.read_overlapping_forms = lambda _, screen, _known: screen
    host.log = lambda _: None
    reads = []

    def lookup(_image, box, index, **_):
        reads.append(index)
        return hand[index]

    host.card_id = lookup
    host.read_live_hand_form = lambda _image, _box, _slot, art, _title: art
    assert host.retry_selection_target(object(), first, 1) == (boxes[1] if case in ('stable', 'ordinary') else None)
    if case in ('ordinary', 'selected', 'no_skip'):
        assert not reads
    if case == 'stable':
        assert reads == [1]


@pytest.mark.parametrize('hand, expected', [
    (('a', 'b', None), 1), (('a', None, 'c'), 1), (('b', 'a', None), 0),
    (('d', 'b', None), None),
    (('a', 'z', 'c'), None), (('a', None, None), None), (('b', 'a', 'b'), None),
])
def test_ordinary_retry_does_not_need_a_complete_neighbour_read(hand, expected):
    from dataclasses import replace

    host = object.__new__(IdolRoadMaaBattle)
    host.algorithm = 'uinet-2.1'
    host.context, host.native_session = SimpleNamespace(), SimpleNamespace()
    boxes = tuple((x, 884, 180, 248) for x in (90, 280, 470))
    before = TowerFrame('first', 8, 'visual', 1200, 50, 12, ('a', 'b', 'c'), (), (0, 1, 2))
    first = TowerScreen(before, boxes, (620, 740, 80, 80), {})
    host.retry_selection_boxes = lambda *_: boxes
    host._hif_has_select = lambda *_: False
    host.observe_live = lambda _: replace(first, observation=replace(before, hand=hand))
    host.read_overlapping_forms = lambda _, screen, known: screen
    assert host.retry_selection_target(object(), first, 1) == (boxes[expected] if expected is not None else None)
