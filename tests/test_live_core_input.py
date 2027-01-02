"""Exercise the complete click sequences without a controller, a real clock or Hiro."""

from types import SimpleNamespace
from itertools import count
from dataclasses import dataclass

import numpy as np
import pytest

from agent.live_decision.live_core.actions import ExamActions, ActionResult

CARD = (295, 988)
BOTTLE = (233, 1200)
USE = (532, 1162)
SKIP = (629, 887)
HAND = ((27, 145), (37, 145), (48, 145))
HUD = ((5, 19, 8), HAND)


@dataclass(frozen=True)
class Screen:
    hud: tuple | None = HUD
    markers: tuple = ()
    dialog: int | None = None
    detail: tuple = (False, None)


READY = Screen()
SELECTED = Screen(markers=((CARD[0], 1107),))
DETAIL = Screen(dialog=743, detail=(True, USE))


class Port:
    def __init__(self, frame=lambda p: READY, jobs=None):
        self.now = 0.
        self.frame = frame
        self.jobs = iter(jobs) if jobs is not None else iter(range(7001, 7100))
        self.taps = []
        self.times = []
        self.actions = ExamActions(self, clock=lambda: self.now, sleep=self.sleep)

    def sleep(self, seconds):
        assert seconds > 0
        self.now += seconds

    def capture(self):
        return self.frame(self)

    def tap(self, x, y, *, phase):
        job = next(self.jobs)
        self.taps.append((phase, (x, y), job))
        self.times.append(self.now)
        return job

    def selects(self, image):
        return image.markers

    def signature(self, image):
        return image.hud

    def selection_turn(self, image):
        return image.hud[0][0] if image.hud else None

    def dialog_top(self, image):
        return image.dialog

    def drink_detail(self, image):
        return image.detail


@pytest.mark.parametrize('dx', [-70, 0, 70])
def test_first_target_marker_confirms_the_original_point_and_returns(dx):
    port = Port(lambda p: Screen(markers=((CARD[0] + dx, 1107),)))
    assert port.actions.play(READY, CARD) == ActionResult(True, False, 'card-confirm')
    assert port.taps == [('card-open', CARD, 7001), ('card-confirm', CARD, 7002)]
    assert port.now == .2


def test_multiple_markers_need_a_single_physical_target():
    other = (CARD[0] + 151, 1107)
    port = Port(lambda p: Screen(markers=(SELECTED.markers[0], other)))
    assert not port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001)]
    # Overlapping OCR boxes on the very same marker do not defer confirmation.
    port = Port(lambda p: Screen(markers=(SELECTED.markers[0], (CARD[0] + 2, 1106))))
    assert port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001), ('card-confirm', CARD, 7002)]


@pytest.mark.parametrize('offsets', [(-22, 0, 22), (22, 0, -22), (0, 22, -22)])
def test_initial_select_uses_the_card_not_the_first_ocr_fragment(offsets):
    port = Port(lambda p: Screen(markers=tuple((CARD[0] + dx, 1107) for dx in offsets)))
    assert port.actions.play(READY, CARD).confirmed
    assert [phase for phase, *_ in port.taps] == ['card-open', 'card-confirm']


@pytest.mark.parametrize('hud', [
    ((4, 19, 8), HAND),
    ((4, None, None), None),
])
def test_same_select_cannot_confirm_on_a_new_turn(hud):
    port = Port(lambda p: Screen(hud=hud, markers=SELECTED.markers))
    result = port.actions.play(READY, CARD)
    assert not result.confirmed and not result.unavailable
    assert port.taps == [('card-open', CARD, 7001)]
    assert port.now == .2


@pytest.mark.parametrize('hud', [
    ((5, 19, 8), ((24, 145), (37, 145), (51, 145))),
    ((None, 19, 8), HAND[:-1]),
    ((5, 19, 8), ()),
])
def test_retained_select_cannot_confirm_a_rearranged_hand(hud):
    port = Port(lambda p: Screen(hud=hud, markers=SELECTED.markers))
    assert not port.actions.play(SELECTED, CARD).confirmed
    assert not port.taps


@pytest.mark.parametrize('turn,point,marker,after', [
    (8, (547, 1009), (574, 1130), ((17, 141), (44, 141), (72, 138))),
    (7, (115, 1010), (139, 1129), ((17, 138), (44, 141), (71, 141))),
])
def test_target_select_confirms_on_first_hit_even_when_badges_cross_cells(turn, point, marker, after):
    counters = (turn, 41, 6)
    before = ((18, 141), (45, 141), (72, 141))
    initial = Screen(hud=(counters, before))
    selected = Screen(hud=(counters, after), markers=(marker,))
    port = Port(lambda p: selected)
    reads = []
    port.signature = lambda image: reads.append(image) or image.hud
    assert port.actions.play(initial, point).confirmed
    assert reads == [initial]
    assert port.taps == [('card-open', point, 7001), ('card-confirm', point, 7002)]
    assert port.now == .2
    # A SELECT already on screen still takes the original recovery path.
    port = Port(lambda p: selected)
    assert port.actions.play(Screen(hud=initial.hud, markers=(marker,)), point).confirmed
    assert port.taps == [('card-confirm', point, 7001)]
    assert port.now == .8


@pytest.mark.parametrize('hud', [
    None,
    ((None, 19, 8), HAND),
    ((5, 18, 12), None),
    ((5, 18, 12), HAND),
    ((5, 19, 8), (HAND[0], HAND[2])),
    ((5, 19, 8), (HAND[0], (37, 101), HAND[2])),
])
def test_matching_select_does_not_wait_for_unread_hud_or_the_raised_card(hud):
    port = Port(lambda p: Screen(hud=hud, markers=SELECTED.markers))
    assert port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001), ('card-confirm', CARD, 7002)]
    assert port.now == .2


def test_stale_marker_can_also_arrive_after_the_missed_selection_retry():
    next_turn = Screen(hud=((4, 19, 8), HAND), markers=SELECTED.markers)
    port = Port(lambda p: READY if len(p.taps) < 2 else next_turn)
    assert not port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001), ('card-open', CARD, 7002)]


@pytest.mark.parametrize('old, current, expected', [
    (('11', '11', '52'), ('11', '11', '52'), 1),
    (('11', '52', '11'), ('11', '11', '52'), 2),
    (('11', '11', '52'), ('11', '52', '11'), None),
    (('11', '52', '56'), (None, '11', '52'), 2),
    (('11', '52', '56'), ('11', None, '56'), 1),
    (('11', '52', '56'), ('11', '57', '56'), None),
    (('11', '52', '56'), (None, None, '56'), None),
    (('11', '52', '56'), ('57', '11', '52'), None),
    (('11', '52', '56'), ('52', '11', '52'), None),
])
def test_host_rebinds_the_current_card_or_refuses_an_ambiguous_swap(old, current, expected):
    from agent.live_decision.idol_road_maa import TowerScreen, IdolRoadMaaBattle
    from agent.live_decision.idol_road_runtime import TowerFrame

    boxes = tuple((x, 910, 150, 240) for x in (110, 285, 460))
    before = TowerFrame('before', 5, 'vocal', 4200, 19, 8, old, (), (0, 1, 2))
    screen = TowerScreen(before, boxes, SKIP, {})
    host = SimpleNamespace(current_skip=lambda img, turns: SKIP, hand_boxes=lambda img: (boxes, before.playable),
                           live_hand_titles=lambda img, row: ({}, (), ()), card_id=lambda img, box, i, **kw: current[i],
                           read_overlapping_forms=lambda img, screen, expected: screen,
                           read_live_hand_form=lambda img, box, i, cid, title: cid, frame_id='now', log=lambda event: None)
    target = IdolRoadMaaBattle.current_card_target(host, READY, screen, 1)
    if expected is None:
        assert target is None
        return
    fresh, slot, (x, y, w, h) = target
    assert slot == expected and fresh.observation.hand[slot] == old[1]
    point = (x + w // 2, y + h // 2)
    port = Port(lambda p: Screen(markers=((point[0], 1107),)))
    assert port.actions.play(READY, point).confirmed
    assert port.taps == [('card-open', point, 7001), ('card-confirm', point, 7002)]


def test_other_selected_card_is_cleared_without_recording_an_open():
    port = Port(lambda p: SELECTED if len(p.taps) == 2 else READY)
    initial = Screen(markers=((CARD[0] + 110, 1107),))
    assert port.actions.play(initial, CARD).confirmed
    assert port.taps == [('auxiliary', (360, 330), 7001), ('card-open', CARD, 7002), ('card-confirm', CARD, 7003)]
    assert port.times == pytest.approx([0, .6, .8])


@pytest.mark.parametrize('image', [READY, None, Screen(markers=((CARD[0], 1076),)), Screen(dialog=830),
                                   Screen(hud=((4, 19, 8), HAND), markers=SELECTED.markers)])
def test_old_select_that_disappears_or_moves_is_not_retapped(image):
    port = Port(lambda p: image)
    assert not port.actions.play(SELECTED, CARD).confirmed
    assert port.now == .8
    assert port.taps == []


@pytest.mark.parametrize('first', [SELECTED, Screen(markers=((CARD[0] - 38, 1107), *SELECTED.markers))])
def test_old_select_is_rechecked_once_then_only_confirmed(first):
    port = Port(lambda p: Screen(markers=((CARD[0] + 30, 1077),)))
    assert port.actions.play(first, CARD).confirmed
    assert port.taps == [('card-confirm', CARD, 7001)]
    assert port.now == .8


@pytest.mark.parametrize('after', [
    Screen(hud=((4, 19, 8), HAND)),
    Screen(hud=((5, 18, 8), HAND)),
    Screen(hud=((5, None, 9), HAND)),
    Screen(hud=((5, 19, 8), HAND[:-1])),
    Screen(hud=None),
    Screen(hud=((None, 19, 8), HAND)),
    Screen(dialog=800, markers=SELECTED.markers),
    None,
])
def test_changed_or_unknown_screen_leaves_the_first_tap_pending(after):
    port = Port(lambda p: after)
    result = port.actions.play(READY, CARD)
    assert not result.confirmed and not result.unavailable
    assert port.taps == [('card-open', CARD, 7001)]


def test_transient_neighbor_marker_does_not_authorize_an_extra_open():
    port = Port(lambda p: Screen(markers=((CARD[0] + 71, 1107),)) if p.now < .5 else READY)
    assert not port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001)]


def test_missed_open_may_retry_once_with_partially_readable_resources():
    port = Port(lambda p: SELECTED if len(p.taps) == 2 else Screen(hud=((5, None, 8), HAND)))
    assert port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001), ('card-open', CARD, 7002), ('card-confirm', CARD, 7003)]
    assert port.times == pytest.approx([0, 1.6, 1.8])


def test_select_on_final_poll_confirms_instead_of_opening_again():
    port = Port(lambda p: SELECTED if p.now >= 1.6 else READY)
    assert port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001), ('card-confirm', CARD, 7002)]


def test_two_missed_opens_still_do_not_prove_the_effect():
    port = Port()
    assert port.actions.play(READY, CARD) == ActionResult(False, False, 'select-not-confirmed')
    assert port.taps == [('card-open', CARD, 7001), ('card-open', CARD, 7002)]
    assert port.now == pytest.approx(3.2)


@pytest.mark.parametrize('hud', [None, ((None, 19, 8), HAND), ((5, 19, 8), ())])
def test_two_unread_turns_or_empty_hands_do_not_authorize_a_retry(hud):
    initial = Screen(hud=hud)
    port = Port(lambda p: initial)
    assert not port.actions.play(initial, CARD).confirmed
    assert port.taps == [('card-open', CARD, 7001)]


@pytest.mark.parametrize('job', [None, True, 0, -1])
def test_missing_job_never_produces_a_confirm_or_an_extra_tap(job):
    port = Port(lambda p: SELECTED, [job])
    assert not port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, job)]
    port = Port(lambda p: SELECTED, [17, job])
    assert not port.actions.play(READY, CARD).confirmed
    assert port.taps == [('card-open', CARD, 17), ('card-confirm', CARD, job)]


def test_drink_waits_for_calm_and_hands_back_after_use():
    def frame(p):
        if p.taps:
            return DETAIL
        return Screen(dialog=659) if p.now < .55 else READY

    port = Port(frame)
    assert port.actions.drink(READY, BOTTLE) == ActionResult(True, False, 'drink-use')
    assert port.times == pytest.approx([.9, 1.2])
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-use', USE, 7002)]


def test_same_icon_after_an_empty_slot_is_targeted_by_physical_index():
    from agent.live_decision.drink_icons import EXAM_CENTERS, DrinkIconRecognizer
    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle
    from agent.live_decision.high_score.contracts import ActionKind, GameAction

    rng = np.random.default_rng(275)
    icons = {key: rng.integers(0, 256, (56, 56, 4), dtype=np.uint8) for key in ('14', '17')}
    for icon in icons.values():
        icon[:, :, 3] = 255
    host = SimpleNamespace(drink_reader=DrinkIconRecognizer(icons, catalog_ids=icons),
                           current_skip=lambda img, turns: SKIP, live_screen=None)
    pixels = np.zeros((1280, 720, 3), dtype=np.uint8)
    for slot in (0, 2):
        x, y = EXAM_CENTERS[slot]
        pixels[y-28:y+28, x-28:x+28] = icons['17'][:, :, :3]
    visible = IdolRoadMaaBattle.read_live_drinks(host, pixels)
    assert [(i, row['drink_id'], row['available']) for i, row in visible.items()] == [(0, '17', True), (2, '17', True)]
    action = GameAction(ActionKind.USE_DRINK, source_slot=2, drink_id='17')
    point = IdolRoadMaaBattle.current_drink_target(host, pixels, action, 5)
    assert point == BOTTLE
    port = Port(lambda p: DETAIL if p.taps else READY)
    assert port.actions.drink(READY, point).confirmed
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-use', USE, 7002)]
    x, y = BOTTLE
    pixels[y-28:y+28, x-28:x+28] = 0
    assert IdolRoadMaaBattle.current_drink_target(host, pixels, action, 5) is None


def test_one_missed_bottle_open_retries_the_same_slot_after_calm():
    port = Port(lambda p: DETAIL if len(p.taps) == 2 else READY)
    assert port.actions.drink(READY, BOTTLE).confirmed
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-open', BOTTLE, 7002), ('drink-use', USE, 7003)]
    assert port.times == pytest.approx([.3, 3.3, 3.6])


@pytest.mark.parametrize('cleared', [1.8, 3.2, 4.5])
def test_vanished_cover_does_not_classify_a_bottle_as_unusable(cleared):
    def frame(p):
        if not p.taps:
            return READY
        if len(p.taps) == 2:
            return DETAIL
        return Screen(dialog=743, detail=(True, None)) if p.now < cleared else READY

    port = Port(frame)
    assert port.actions.drink(READY, BOTTLE) == ActionResult(True, False, 'drink-use')
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-open', BOTTLE, 7002), ('drink-use', USE, 7003)]
    assert port.times[1] >= max(2.8, cleared) + .29


def test_open_retry_never_pairs_a_signature_from_behind_a_cover():
    def frame(p):
        if 3.1 < p.now < 3.5:
            return Screen(dialog=743, detail=(True, None))
        return DETAIL if p.now > 3.7 else READY

    port = Port(frame)
    assert port.actions.drink(READY, BOTTLE).confirmed
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-use', USE, 7002)]


def test_late_detail_during_calm_recheck_preempts_the_second_open():
    port = Port(lambda p: DETAIL if p.now > 3.1 else READY)
    assert port.actions.drink(READY, BOTTLE).confirmed
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-use', USE, 7002)]


@pytest.mark.parametrize('later, retry', [(None, True), (18, True), (17, False)])
def test_open_retry_uses_hiro_lite_same_for_the_latest_digit_pair(later, retry):
    def frame(p):
        if not p.taps:
            return READY
        if p.now < 3.1:
            return Screen(hud=((5, 18, 8), HAND))
        return Screen(hud=((5, later, 8), HAND)) if p.now < 3.5 else DETAIL

    port = Port(frame)
    assert port.actions.drink(READY, BOTTLE).confirmed
    if retry:
        assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-open', BOTTLE, 7002), ('drink-use', USE, 7003)]
    else:
        assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-use', USE, 7002)]


def test_visible_detail_without_use_is_distinct_from_two_missed_opens():
    port = Port(lambda p: Screen(dialog=743, detail=(True, None)) if p.taps else READY)
    assert port.actions.drink(READY, BOTTLE) == ActionResult(False, True, 'drink-use-unavailable')
    assert port.taps == [('drink-open', BOTTLE, 7001)]
    # Hiro df0d2ae9 _confirm_drink_use tests "not shown", not "not seen".
    # Keep the original transient trace and check both openings, never Use.
    port = Port(lambda p: Screen(dialog=743, detail=(True, None)) if p.taps and p.now < 2 else READY)
    assert port.actions.drink(READY, BOTTLE) == ActionResult(False, True, 'drink-use-unavailable')
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-open', BOTTLE, 7002)]
    port = Port()
    assert port.actions.drink(READY, BOTTLE) == ActionResult(False, True, 'drink-detail-missing')
    assert port.taps == [('drink-open', BOTTLE, 7001), ('drink-open', BOTTLE, 7002)]
    assert port.now == pytest.approx(8.3)


@pytest.mark.parametrize('after', [None, Screen(hud=None), Screen(hud=((4, 19, 8), HAND)), Screen(dialog=620)])
def test_bottle_is_not_reopened_on_a_changed_unknown_or_covered_screen(after):
    port = Port(lambda p: after if p.taps else READY)
    result = port.actions.drink(READY, BOTTLE)
    assert not result.confirmed and not result.unavailable
    assert port.taps == [('drink-open', BOTTLE, 7001)]


@pytest.mark.parametrize('hud', [((5, 18, 11), HAND), ((5, 19, 8), HAND[1:])])
def test_open_retry_uses_the_current_calm_screen_on_the_same_turn(hud):
    port = Port(lambda p: DETAIL if len(p.taps) > 1 else Screen(hud=hud) if p.taps else READY)
    assert port.actions.drink(READY, BOTTLE).confirmed
    assert [tap[0] for tap in port.taps] == ['drink-open', 'drink-open', 'drink-use']


@pytest.mark.parametrize('case', ['weak', 'empty', 'other', 'grey', 'no-previous', 'different-turn', 'catalog'])
def test_native_bottle_refresh_reuses_only_the_known_occupied_slot(case):
    import numpy as np

    from agent.live_decision.drink_icons import EXAM_CENTERS
    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle

    center = EXAM_CENTERS[1]
    pixels = np.zeros((1280, 720, 3), dtype=np.uint8)
    if case != 'grey':
        pixels[1172:1228, center[0]-28:center[0]+28, 1] = 250
    row = dict(state='UNKNOWN', reason='weak_icon', drink_id=None, available=None, center=center)
    if case == 'empty':
        row.update(state='EMPTY')
    if case == 'other':
        row.update(state='OCCUPIED', available=True, drink_id='22')
    if case == 'catalog':
        row['reason'] = 'incomplete_icon_catalog'
    first = SimpleNamespace(observation=SimpleNamespace(turns=4 if case == 'different-turn' else 5),
                            drinks={1: dict(state='OCCUPIED', drink_id='14', available=True)})
    host = SimpleNamespace(live_screen=first if case != 'no-previous' else None,
                           drink_reader=SimpleNamespace(read_slots=lambda _: [{}, row]),
                           current_skip=lambda img, turn: SKIP)
    action = SimpleNamespace(source_slot=1, drink_id='14')
    target = IdolRoadMaaBattle.current_drink_target(host, pixels, action, 5)
    assert target == (center if case == 'weak' else None)


@pytest.mark.parametrize('current, consumed', [
    (((0, '22'), (1, None)), True), (((0, None), (1, '31')), False),
    (((0, '22'), (1, '35')), False), (((0, '22'), (1, None), (2, '31')), False),
    (((0, '14'), (1, '31')), False),
    (((1, '22'), (2, None)), True), (((1, '88'), (2, '31')), False),
])
def test_drink_use_acknowledges_visible_shift_without_needing_every_neighbour(current, consumed):
    from agent.live_decision.live_core.receipts import drink_consumed

    assert drink_consumed(((0, '14'), (1, '22'), (2, '31')), current, 0) is consumed


@pytest.mark.parametrize('jobs, detail', [([None], True), ([7, None], True), ([7, None], False)])
def test_drink_attempt_stops_at_the_missing_job(jobs, detail):
    port = Port(lambda p: DETAIL if p.taps and detail else READY, jobs)
    result = port.actions.drink(READY, BOTTLE)
    assert not result.confirmed and not result.unavailable
    assert [job for _, _, job in port.taps] == jobs


@pytest.mark.parametrize('job', [901, None])
def test_skip_sends_one_primary_and_never_handles_the_follow_up_dialog(job):
    port = Port(jobs=[job])
    assert port.actions.skip(READY, SKIP).confirmed is (job is not None)
    assert port.taps == [('primary', SKIP, job)]
    assert port.now == 0


def test_host_stop_escapes_without_fallback_input():
    def stopping(port):
        raise RuntimeError('stopped')

    port = Port(stopping)
    with pytest.raises(RuntimeError, match='stopped'):
        port.actions.play(READY, CARD)
    assert port.taps == [('card-open', CARD, 7001)]


@pytest.mark.parametrize('method, point, expected', [('play', CARD, [('card-open', CARD, 7001)]), ('drink', BOTTLE, [])])
def test_elapsed_wait_without_a_capture_cannot_reuse_the_decision_frame(method, point, expected):
    port = Port()
    port.actions.clock = count(step=30.).__next__
    assert not getattr(port.actions, method)(READY, point).confirmed
    assert port.taps == expected


@pytest.mark.parametrize('method', ['play', 'drink', 'skip'])
def test_unknown_or_covered_initial_frame_is_read_only(method):
    port = Port()
    act = getattr(port.actions, method)
    assert not act(None, CARD).confirmed
    assert not act(Screen(dialog=770), CARD).confirmed
    assert not act(READY, None).confirmed
    assert port.taps == []
