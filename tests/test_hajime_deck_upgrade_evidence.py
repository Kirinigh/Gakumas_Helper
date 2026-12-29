"""Strict Hajime deck review requires evidence for each exact enhancement."""

from types import SimpleNamespace as Obj

import numpy as np
import pytest

from agent.route import hiro_exam_deck
from agent.production.loop import comm_error
from agent.production.vision import ocr, deck
from agent.production.vision import pages as dialog_pages
from agent.production.devices import active
from agent.production.produce import ops
from agent.production.produce import deck_review as review
from agent.production.runtime import frame as frames_module
from agent.production.runtime import interrupts
from agent.route.hiro_cultivation import _Trace, _new_runtime

_REHEARSAL = 'p_card-02-men-2_054'
_GESTURE = 'p_card-02-act-0_009'
_BASIC = 'p_card-00-act-0_001'
_IDOL_SOUL = 'p_card-00-men-3_003'


@pytest.mark.parametrize(('positive', 'printed_suffix', 'title_right', 'expected'), [
    ((None, None), False, 320, 0),
    ((None, None), True, 320, None),
    ((None, None), False, 579, None),
    ((1, 1), True, 320, 1),
    ((1, None), True, 320, None),
    ((1, 2), True, 320, None),
])
def test_disputed_offhand_base_needs_readable_unprinted_suffix(monkeypatch, positive, printed_suffix,
                                                               title_right, expected):
    image = np.full((1280, 720, 3), 248, dtype=np.uint8)
    if printed_suffix:
        image[113:136, 326:331] = (220, 140, 10)
    frames = image, image.copy()
    readings = iter(positive)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_read_positive_detail', lambda *_: next(readings))
    title = Obj(y1=109, y2=139, x2=title_right)
    monkeypatch.setattr(deck, 'card_from_name', lambda _: {'card_id': _BASIC, 'upgrade': 0})
    monkeypatch.setattr(ocr, 'screen_texts', lambda *_, **kw: [Obj(text='アピールの基本', rect=title, conf=.99)])

    assert hiro_exam_deck._exam_deck_offhand_grade(frames, _BASIC, 0) == expected


def test_exact_offhand_grade_confirmation_survives_a_zone_merge():
    exact = {'card_id': _BASIC, 'name': 'base', 'upgrade': 0, 'customized': False,
             'row': 0, 'col': 0, 'offhand_grade_verified': True, 'identity_verified_by_detail': True}
    uncertain = {**exact, 'upgrade': None, 'offhand_grade_verified': False, 'identity_verified_by_detail': False}
    merged = {'new_rows': [1, 0], 'cards': [{'row': 0, 'col': 0}]}
    assert hiro_exam_deck._verify_merged_cells([[uncertain], [exact]], merged) == []
    assert merged['cards'][0]['offhand_grade_verified'] is True
    remapped, conflicts = hiro_exam_deck._exam_deck_merge_viewports(
        ({(0, 0): [(uncertain, 1), (exact, 2)]}, [1, 0], [152]))
    assert not conflicts
    assert remapped['cards'][0]['offhand_grade_verified'] is True


@pytest.fixture
def combat_deck_footer():
    import cv2

    icon = deck._white(deck._tpl('owned_cards_button'))

    def draw(*centers, scale=1.1):
        frame = np.full((1280, 720, 3), (45, 75, 120), dtype=np.uint8)
        mask = cv2.resize(icon, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        height, width = mask.shape
        for x, y in centers:
            left, top = x - width // 2, y - height // 2
            frame[top:top + height, left:left + width][mask != 0] = 255
        return frame

    return draw


@pytest.mark.parametrize('case', ['stock', 'scaled', 'duplicate', 'without-HUD', 'open-panel', 'empty'])
def test_combat_deck_button_recognizes_scale_without_accepting_an_ambiguous_footer(
        monkeypatch, combat_deck_footer, case):
    point = (557, 1203)
    centers = () if case == 'empty' else (point, (652, 1215)) if case == 'duplicate' else (point,)
    image = combat_deck_footer(*centers, scale=1.0 if case == 'stock' else 1.1)
    monkeypatch.setattr(deck, 'is_deck_list', lambda _: case == 'open-panel')
    original = deck.find_deck_button(image)

    assert original == (point if case == 'stock' else None)
    assert hiro_exam_deck._combat_deck_button(image, lambda _: case != 'without-HUD', deck.find_deck_button) == (
        point if case in ('stock', 'scaled') else None)


@pytest.mark.parametrize('changed', [False, True])
def test_strict_combat_deck_open_rechecks_the_discovered_footer_point(monkeypatch, combat_deck_footer, changed):
    point = (555, 1211)
    frames = iter((combat_deck_footer(point), combat_deck_footer((573, 1211) if changed else point)))
    taps = []

    def run_review(shoot, click, find_button, **_):
        assert find_button(shoot()) == point
        click(*point)
        return dict(opened=False, closed=False, problems=[])

    monkeypatch.setattr(review, 'review_deck', run_review)
    runtime = Obj(screen=Obj(shot=lambda: Obj(img=next(frames))), device=Obj(tap=lambda *xy: taps.append(xy)))
    if changed:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_control_changed'):
            hiro_exam_deck.review_combat_deck(runtime, 'ProducePlanType_Plan1', opening_seen=lambda _: True)
        assert not taps
    else:
        hiro_exam_deck.review_combat_deck(runtime, 'ProducePlanType_Plan1', opening_seen=lambda _: True)
        assert taps == [point]


def test_combat_deck_open_uses_the_fresh_location_of_a_jittering_button(monkeypatch, combat_deck_footer):
    seen, fresh = (555, 1211), (556, 1210)
    images = iter(map(combat_deck_footer, (seen, fresh)))
    taps = []

    def review_once(shoot, click, find_button, **_):
        click(*find_button(shoot()))
        return dict(opened=False, closed=False, problems=[])

    monkeypatch.setattr(review, 'review_deck', review_once)
    runtime = Obj(screen=Obj(shot=lambda: Obj(img=next(images))), device=Obj(tap=lambda *xy: taps.append(xy)))
    hiro_exam_deck.review_combat_deck(runtime, 'ProducePlanType_Plan1', opening_seen=lambda _: True)
    assert taps == [fresh]


def test_combat_hand_growth_rejects_a_moved_footer_point(combat_deck_footer):
    frames = iter((combat_deck_footer((555, 1211)), combat_deck_footer((573, 1211))))
    runtime = Obj(screen=Obj(shot=lambda: Obj(img=next(frames))),
                  device=Obj(tap=lambda *_: pytest.fail('pressed stale combat deck control')))

    result = hiro_exam_deck.review_combat_deck(runtime, 'ProducePlanType_Plan1', opening_seen=lambda _: True,
                                               inspect_hand_growth=(_BASIC, 0, 1, lambda _: None))

    assert not result['opened'] and not result['closed']


def test_strict_deck_panel_action_window_stops_even_without_retries(monkeypatch, combat_deck_footer):
    frame = combat_deck_footer((555, 1211))
    now = [0.]
    events = []

    def run_review(shoot, click, find_button, **_):
        target = find_button(shoot())
        assert target == (555, 1211)
        now[0] = interrupts.COMM_RETRY_MAX_S + 1
        click(*target)

    monkeypatch.setattr(review, 'review_deck', run_review)
    runtime = Obj(screen=Obj(shot=lambda: Obj(img=frame)), clock=lambda: now[0], raw_device=Obj(log=events.append),
                  device=Obj(tap=lambda *_: pytest.fail('pressed a control beyond the scan deadline')))

    with pytest.raises(ValueError, match='cultivation_hajime_deck_panel_changed'):
        hiro_exam_deck.review_combat_deck(runtime, 'ProducePlanType_Plan1', opening_seen=lambda _: True)
    assert [event['reason'] for event in events] == ['scan_panel_deadline']


@pytest.fixture
def combat_deck_retry_frame(monkeypatch):
    import cv2

    def header(image):
        offset = int(image[0, 0, 0]) + 256 * int(image[0, 0, 1])
        return 869 + offset, 933 + offset

    monkeypatch.setattr(dialog_pages, 'dialog_header', header)
    template = cv2.GaussianBlur(deck._tpl('deck_list_title'), (9, 9), 0)

    def draw(*, right=579, label='リトライ', cover=True, cause='(E209)', offset=0):
        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        image[0, 0, :2] = offset % 256, offset // 256
        if cover:
            y, x = 57, 66
            image[y:y + template.shape[0], x:x + template.shape[1]] = template
        boxes = [('通信エラー', .99, (53, 881, 219, 919))]
        cause_box = (58, 968, 277, 992) if cause == 'アセット取得に失敗' else (55, 1039, 139, 1069)
        boxes.append((cause, .99, cause_box))
        if label is not None:
            boxes.append((label, .99, (right - 114, 1141, right, 1176)))
        if label == 'はい':
            boxes.append(('リトライしますか？', .99, (55, 1059, 239, 1089)))
        shifted = [(text, score, (x1, y1 + offset, x2, y2 + offset))
                   for text, score, (x1, y1, x2, y2) in boxes if y2 + offset <= 1280]
        return Obj(img=image, has_dialog=True, boxes=shifted,
                   dialog=dict(kind='comm_error', title='通信エラー', y=901 + offset))

    return draw


@pytest.mark.parametrize('change', ['same', 'horizontal', 'yes', 'no-title', 'different-error'])
def test_combat_deck_retry_requires_fresh_direct_button_on_the_same_covered_panel(combat_deck_retry_frame, change):
    from copy import deepcopy

    before = combat_deck_retry_frame()
    second = combat_deck_retry_frame(right=609 if change == 'horizontal' else 579,
                                    label='はい' if change == 'yes' else 'リトライ',
                                    cover=change != 'no-title', cause='(E201)' if change == 'different-error' else '(E209)')
    taps = []
    screen = Obj(shot=lambda: deepcopy(second))
    rt = Obj(screen=screen, device=Obj(tap=lambda *point: taps.append(point)),
             session=None, clock=lambda: 3., sleep=lambda _: None)
    point = hiro_exam_deck._combat_deck_retry_point(before)

    assert point == (522, 1158)
    assert hiro_exam_deck._retry_combat_deck_dialog(before, rt, point) == ('retry' if change == 'same' else 'no_input')
    assert taps == ([point] if change == 'same' else []) and rt.screen is screen


@pytest.mark.parametrize('after_retry', ['same-panel', 'moved-card', 'changed-total', 'another-modal'])
def test_combat_deck_scan_resumes_only_on_the_same_panel_after_asset_retry(monkeypatch, combat_deck_retry_frame, after_retry):
    panel, restored = object(), object()
    modal = combat_deck_retry_frame()
    frames = iter((Obj(img=panel), Obj(img=panel), modal, combat_deck_retry_frame(),
                   combat_deck_retry_frame() if after_retry == 'another-modal' else Obj(img=restored)))
    taps, swipes = [], []

    def read_page(image, _):
        moved = image is restored and after_retry == 'moved-card'
        cells = [dict(row=0, col=0, card_id='hand', upgrade=0, customized=False, center=(118, 768 + 20 * moved))]
        zones = {'hand': dict(count=1, cards=cells), 'deck': dict(count=0, cards=[]), 'grave': dict(count=0, cards=[])}
        headings = [dict(zone=name, count=zone['count'], y=645 + 215 * idx)
                    for idx, (name, zone) in enumerate(zones.items())]
        return dict(total_cards=2 if image is restored and after_retry == 'changed-total' else 1,
                    zones=zones, physical_zones=zones, headings=headings)

    def do_review(shoot, swipe, read_page, **_):
        assert shoot() is panel and shoot() is panel
        read_page(panel)
        swipe(*review.LIST_SWIPE, .6)
        return dict(opened=True, closed=False, problems=[])

    # Even when the obscured panel still scores positive, the dialog takes priority.
    monkeypatch.setattr(deck, 'is_deck_list', lambda _: True)
    monkeypatch.setattr(review, 'review_deck', do_review)
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', read_page)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', lambda *_: [(645, 665, 'hand', 1)])
    rt = Obj(screen=Obj(shot=lambda: next(frames)), device=Obj(tap=lambda *xy: taps.append(xy),
             swipe=lambda *points: swipes.append(points)), clock=lambda: 3., sleep=lambda _: None, session=None)

    if after_retry == 'same-panel':
        hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan3', opening_seen=lambda _: True)
        assert len(swipes) == 1
    else:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_panel_changed'):
            hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan3', opening_seen=lambda _: True)
        assert not swipes
    assert taps == [(522, 1158)]


@pytest.mark.parametrize('after_swipe', ['forward', 'emerging', 'moved-button', 'ocr-gap', 'entry-gap', 'blank-gap',
                                         'turned-to-hud', 'unchanged', 'backward', 'count-changed', 'unstable',
                                         'recurring', 'not-dispatched', 'budget'])
def test_combat_deck_still_recovers_a_second_popup_only_for_proven_forward_scroll(
        monkeypatch, combat_deck_retry_frame, after_swipe):
    top, fresh, later = [object() for _ in range(3)]
    late_error = combat_deck_retry_frame(offset=64)
    partial = combat_deck_retry_frame(offset=287, cause='アセット取得に失敗', label=None)
    unreadable = combat_deck_retry_frame(offset=131, cause='unreadable', label=None)
    blank = Obj(img=object(), has_dialog=False)
    exact = (late_error, combat_deck_retry_frame(offset=64))
    modal_frames = {
        'emerging': (partial, *exact),
        'moved-button': (partial, late_error, combat_deck_retry_frame(), combat_deck_retry_frame()),
        'ocr-gap': (partial, unreadable, *exact),
        'entry-gap': (blank, partial, *exact),
        'blank-gap': (partial, blank, *exact),
        'turned-to-hud': (partial, *(blank,) * 6),
    }.get(after_swipe, exact)
    shots = iter((Obj(img=top), Obj(img=top), combat_deck_retry_frame(), combat_deck_retry_frame(), Obj(img=top),
                  Obj(img=top), *modal_frames, Obj(img=fresh), Obj(img=later),
                  late_error if after_swipe == 'recurring' else Obj(img=later)))
    taps, swipes, events = [], [], []

    def swipe(*gesture):
        swipes.append(gesture)
        return after_swipe != 'not-dispatched'

    def read(image, _):
        shift = 0 if image is top else {'unchanged': 0, 'backward': -40}.get(after_swipe, 215)
        if image is later and after_swipe == 'unstable':
            shift += 22
        card = dict(row=0, col=0, card_id=_BASIC, customized=False, upgrade=None if image is top else 0,
                    center=(118, 768 - shift), rect=(48, 698 - shift, 141, 141))
        zones = {'hand': dict(count=3, cards=[card]), 'deck': dict(count=5, cards=[])}
        full_count = 28 if image is not top and after_swipe == 'count-changed' else 27
        headings = [dict(zone=name, count=zone['count'], y=645 + 215 * idx - shift)
                    for idx, (name, zone) in enumerate(zones.items())]
        return dict(total_cards=full_count, zones=zones, physical_zones=zones, headings=headings)

    def do_review(shoot, swipe, read_page, **_):
        assert shoot() is top and shoot() is top
        read_page(top)
        swipe(*review.LIST_SWIPE, .6)
        assert review._still(shoot, lambda _: None, lambda: 3.) is later
        read_page(later)
        return dict(opened=True, closed=False, problems=[])

    monkeypatch.setattr(deck, 'is_deck_list', lambda image: any(image is known for known in (top, fresh, later)))
    monkeypatch.setattr(review, 'review_deck', do_review)
    monkeypatch.setattr(review, '_view_diff', lambda *_: 0)
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', read)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', lambda *_: [(645, 665, 'hand', 3)])
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_thumbnail_upgrade', lambda *_: 0)
    if after_swipe == 'budget':
        monkeypatch.setattr(interrupts, 'COMM_RETRY_MAX', 1)
    rt = Obj(screen=Obj(shot=lambda: next(shots)), device=Obj(tap=lambda *xy: taps.append(xy), swipe=swipe),
             clock=lambda: 3., sleep=lambda _: None, session=None, raw_device=Obj(log=events.append))

    def review_deck():
        return hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan3', opening_seen=lambda _: True)

    if after_swipe in ('forward', 'emerging', 'moved-button', 'ocr-gap', 'entry-gap', 'blank-gap'):
        review_deck()
        assert [(row['forward'], row['viewport']) for row in events if row['event'] == 'hiro_combat_deck_comm_retry'] == [
            (False, 0), (True, 1)]
    else:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_panel_changed'):
            review_deck()
        reasons = [row['reason'] for row in events if row['event'] == 'hiro_combat_deck_comm_stop']
        assert reasons == [{
            'turned-to-hud': 'dialog_unverified', 'unchanged': 'restored_forward_unverified',
            'backward': 'restored_forward_unverified', 'count-changed': 'restored_total_changed',
            'unstable': 'restored_layout_changed', 'recurring': 'viewport_retry_used',
            'not-dispatched': 'viewport_retry_used', 'budget': 'scan_retry_budget',
        }[after_swipe]]
    assert len(swipes) == 1
    expected_taps = [(522, 1158)]
    if after_swipe not in ('not-dispatched', 'budget', 'turned-to-hud'):
        expected_taps.append((522, 1158 if after_swipe == 'moved-button' else 1222))
    assert taps == expected_taps


@pytest.mark.parametrize(('case', 'read_count'), [('clipped', 6), ('room-for-button', 0), ('yes', 1), ('wrong-body', 0)])
def test_emerging_asset_dialog_settle_does_not_click_or_wait_for_unproven_dialogs(combat_deck_retry_frame, case, read_count):
    initial = combat_deck_retry_frame(offset=0 if case == 'room-for-button' else 287, label=None,
                                     cause='different' if case == 'wrong-body' else 'アセット取得に失敗')
    delayed = combat_deck_retry_frame(label='はい') if case == 'yes' else initial
    waits, reads = [], []

    def shot():
        reads.append(delayed)
        return delayed

    assert hiro_exam_deck._settle_combat_deck_retry(initial, Obj(screen=Obj(shot=shot), sleep=waits.append)) is None
    assert len(reads) == read_count and waits == [.25] * read_count


@pytest.mark.parametrize(('case', 'stop'), [
    ('returns-prior', None), ('selects-target', None), ('missing-prior-cursor', 'viewport_retry_used'),
    ('unacknowledged-tap', 'viewport_retry_used'), ('wrong-detail', 'restored_detail_unverified'),
    ('unstable-detail', 'restored_detail_unstable'), ('same-attempt-repeats', 'detail_retry_used'),
    ('next-without-progress', 'viewport_retry_used'), ('progress-renews-streak', None),
    ('clipped-prior', None), ('clipped-no-custom', 'viewport_retry_used'),
    ('clipped-no-pair', 'viewport_retry_used'), ('clipped-cursor-conflict', 'viewport_retry_used'),
    ('clipped-changed-custom', 'restored_detail_unstable'),
])
def test_a55_detail_retry_requires_immediately_preceding_verified_selection_and_one_distinct_tap(
        monkeypatch, combat_deck_retry_frame, case, stop):
    wires = ['p_card-03-act-3_065', 'p_card-00-men-2_012', 'p_card-03-act-3_057', 'p_card-03-ido-3_209']
    clipped = case.startswith('clipped-')
    if clipped:
        wires[2] = 'p_card-03-men-1_050'
    if case == 'next-without-progress':
        wires.append('p_card-03-act-1_044')
    stations = [('deck', 0, 0, 118, 545), ('deck', 1, 0, 119, 699), ('grave', 0, 0, 118, 913),
                ('grave', 0, 1, 279, 913), ('grave', 0, 2, 440, 913)]
    slots = [(*station[:3], wire) for station, wire in zip(stations, wires, strict=False)]
    images = {None: object(), **{index: object() for index in range(len(wires))}}
    selected_by_image = {scene: index for index, scene in images.items()}
    def image(index):
        return Obj(img=images[index])

    old = images[None]
    returned = 3 if case == 'selects-target' else 0 if case == 'wrong-detail' else 2
    stable = 3 if case == 'unstable-detail' else returned
    frames = iter((image(None), image(None), combat_deck_retry_frame(), combat_deck_retry_frame(), image(None),
                   image(0), image(0), image(1), image(1), image(2), image(2),
                   combat_deck_retry_frame(), combat_deck_retry_frame(), image(returned), image(stable),
                   combat_deck_retry_frame() if case == 'same-attempt-repeats' else image(stable),
                   combat_deck_retry_frame()))
    taps, events = [], []
    scanned, custom_reads = [], []

    def read(_, _counts):
        zones = {'deck': dict(count=5, cards=[]), 'grave': dict(count=14, cards=[])}
        for (zone, row, col, x, y), wire in zip(stations, wires, strict=False):
            zones[zone]['cards'].append(dict(row=row, col=col, card_id=wire, upgrade=None,
                                            customized=clipped and wire == wires[2],
                                            center=(x, y), rect=(x - 70, y - 70, 141, 141)))
        return dict(total_cards=27, zones=zones, physical_zones=zones,
                    headings=[dict(zone='grave', count=14, y=789)])

    def cursor(scene, _layout):
        index = selected_by_image[scene]
        if index == 2 and case == 'clipped-cursor-conflict':
            return ((*slots[0], 1),)
        if index is None or index == 2 and (case == 'missing-prior-cursor' or clipped):
            return ()
        return ((*slots[index], 1),)

    def title(scene):
        index = selected_by_image[scene]
        return None if index is None else (wires[index], 1)

    def tap(*point):
        taps.append(point)
        return point != (279, 913) or case != 'unacknowledged-tap'

    def customization(_runtime, _frames, wire, grade):
        assert wire == wires[2] and grade == 1
        custom_reads.append(wire)
        if case == 'clipped-no-custom':
            return None
        return ({'a': 1, 'c': 1} if case == 'clipped-changed-custom' and len(custom_reads) > 1
                else {'a': 1, 'b': 1})

    def run_review(shoot, read_page, **_):
        assert shoot() is old and shoot() is old
        scanned.append(read_page(old))
        return dict(opened=True, closed=False, problems=[])

    monkeypatch.setattr(deck, 'is_deck_list', lambda scene: any(scene is x for x in images.values()))
    monkeypatch.setattr(deck, 'read_deck_size', lambda _: 27)
    monkeypatch.setattr(review, 'review_deck', run_review)
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', read)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', lambda *_: [(645, 665, 'hand', 3)])
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_thumbnail_upgrade', lambda *_: None)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_detail_form', title)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_cursor_cells', cursor)
    monkeypatch.setattr(hiro_exam_deck, '_combat_deck_clipped_cursor',
                        lambda scene, _layout, slot: title(scene) == (slot[3], 1) and case != 'clipped-no-pair')
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_detail_customizations', customization)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_new_selection',
                        lambda views, target: title(views[0]) == title(views[1]) and title(views[0]) != (target, 1))
    clock = lambda: 3.
    rt = Obj(screen=Obj(shot=lambda: next(frames)), device=Obj(tap=tap), clock=clock, sleep=lambda _: None,
             session=None, raw_device=Obj(log=events.append))
    if case == 'progress-renews-streak':
        monkeypatch.setattr(interrupts, 'COMM_RETRY_MAX', 1)

    def scan():
        hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan3', opening_seen=lambda _: True)

    if stop is None:
        scan()
        target = scanned[0]['physical_zones']['grave']['cards'][1]
        assert target['upgrade'] == (1 if case == 'selects-target' else None)
        assert bool(target.get('identity_verified_by_detail')) is (case == 'selects-target')
        if case == 'clipped-prior':
            prior = scanned[0]['physical_zones']['grave']['cards'][0]
            assert prior['customizations'] == {'a': 1, 'b': 1} and not prior.get('identity_verified_by_detail')
    else:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_panel_changed'):
            scan()
        assert [event['reason'] for event in events if event['event'] == 'hiro_combat_deck_comm_stop'] == [stop]
    expected = [(522, 1158), (118, 545), (119, 699), (118, 913), (279, 913)]
    if stop != 'viewport_retry_used' or case == 'next-without-progress':
        expected.append((522, 1158))
    if case == 'next-without-progress':
        expected.append((440, 913))
    assert taps == expected
    if case in ('returns-prior', 'selects-target', 'same-attempt-repeats', 'next-without-progress',
                'progress-renews-streak', 'clipped-prior'):
        details = [event for event in events if event['event'] == 'hiro_combat_deck_comm_retry' and 'detail_target' in event]
        assert [(event['detail_previous'], event['detail_target'], event['detail_selected']) for event in details] == [
            (slots[2], slots[3], slots[returned])]
    if case == 'progress-renews-streak':
        resets = [event for event in events if event['event'] == 'hiro_combat_deck_retry_progress']
        assert [(event['source'], event['retry_credits']) for event in resets] == [('detail', 1)]
        assert rt._comm_retry[2] == 1


@pytest.mark.parametrize(('case', 'stop'), [
    ('unread-top', None), ('wrapper-only-conflict', None), ('known-stock-conflict', 'restored_stock_identity_conflict'),
    ('accepted-title-conflict', 'restored_stock_identity_conflict'), ('weak-anchors', 'restored_stock_layout_unverified'),
    ('moved-cell', 'restored_cells_changed'),
])
def test_a57_restores_an_unlabelled_detail_view_without_promoting_unread_thumbnails(
        monkeypatch, combat_deck_retry_frame, case, stop):
    stock = deck.match_grid_card
    labelled, original, selected, recovered = [object() for _ in range(4)]
    previous, target = 'p_card-03-men-2_080', 'p_card-03-men-2_112'
    identities = ('clip1', 'clip2', 'clip3', 'clip4', 'grave1', 'grave2', 'grave3', 'grave4',
                  previous, target, 'grave5', 'grave6', 'grave7', 'grave7')
    shots = iter((Obj(img=labelled), Obj(img=labelled), Obj(img=original), Obj(img=selected), Obj(img=selected),
                  combat_deck_retry_frame(), combat_deck_retry_frame(), Obj(img=recovered),
                  Obj(img=recovered), Obj(img=recovered)))
    taps, events, pages = [], [], []

    def read(image, _counts):
        cells = []
        assert deck.match_grid_card is stock
        original_stock = deck._readers.get().match is stock
        for i, wire in enumerate(identities):
            row, col = divmod(i, 4)
            x, y = (118 + col * 161 + int(row >= 2), 462 + row * 154)
            if image is labelled and i >= 8:
                break
            if image is not labelled and row == 0 and col != 1:
                wire = None
            if image is recovered and row == 0:
                wire = 'weak-wrapper-only' if case == 'wrapper-only-conflict' and col == 1 and not original_stock else None
            if case == 'known-stock-conflict' and image is recovered and i == 4:
                wire = 'different-stock-card'
            if case == 'accepted-title-conflict' and original_stock and i == 8:
                wire = 'different-from-exact-title' if image is recovered else None
            if case == 'weak-anchors' and original_stock and image is selected and i >= 4 and i != 8:
                wire = None
            if case == 'moved-cell' and image is recovered and i == 2:
                x += 12
            grade = None if i in (8, 9) or wire is None else 0
            cells.append(dict(row=row, col=col, card_id=wire, upgrade=grade, customized=False if wire else None,
                              center=(x, y), rect=(x - 70, y - 70, 141, 141)))
        if image is labelled:
            zones = {'grave': dict(count=14, cards=cells)}
            return dict(total_cards=27, zones=zones, physical_zones=zones,
                        headings=[dict(zone='grave', count=14, y=342)])
        return dict(total_cards=27, zones={}, physical_zones={}, headings=[], unlabelled_cards=cells)

    def run_review(shoot, read_page, **_):
        assert shoot() is labelled and shoot() is labelled
        read_page(labelled)
        pages.append(read_page(original))
        return dict(opened=True, closed=False, problems=[])

    def title(image):
        return (previous, 1) if image in (selected, recovered) else None

    monkeypatch.setattr(deck, 'is_deck_list', lambda image: any(image is pane for pane in
                                                                 (labelled, original, selected, recovered)))
    monkeypatch.setattr(deck, 'read_deck_size', lambda _: 27)
    monkeypatch.setattr(review, 'review_deck', run_review)
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', read)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', lambda *_: [(645, 665, 'hand', 3)])
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_thumbnail_upgrade', lambda *_: None)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_detail_form', title)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_new_selection',
                        lambda views, wire: title(views[0]) == title(views[1]) and title(views[0]) != (wire, 1))
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_cursor_cells',
                        lambda image, _: ((None, 2, 0, previous, 1),) if title(image) else ())
    rt = Obj(screen=Obj(shot=lambda: next(shots)), device=Obj(tap=lambda *xy: taps.append(xy)),
             clock=lambda: 3., sleep=lambda _: None, session=None, raw_device=Obj(log=events.append))

    def scan():
        hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan3', opening_seen=lambda _: True)

    if stop is None:
        scan()
        cells = pages[0]['unlabelled_cards']
        assert cells[1]['card_id'] == 'clip2' and cells[9]['card_id'] == target and cells[9]['upgrade'] is None
        nav_reads = [event for event in events if event['event'] == 'hiro_combat_deck_restore_nav_only']
        assert len(nav_reads) == 2
        assert nav_reads[0]['mismatches'][0]['restored_stock'] is None
        assert [event['detail_selected'] for event in events if 'detail_selected' in event] == [(None, 2, 0, previous)]
    else:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_panel_changed'):
            scan()
        recorded, = [event for event in events if event['event'] == 'hiro_combat_deck_comm_stop']
        assert recorded['reason'] == stop and recorded['mismatches'][0]['slot'] is not None
        if 'conflict' in case:
            assert recorded['mismatches'][0]['restored_stock'].startswith('different')
    assert taps == [(119, 770), (280, 770), (522, 1158)]


@pytest.mark.parametrize(('case', 'failure'), [
    ('rebound', None), ('translated', None), ('known-conflict', 'restored_forward_unverified'),
    ('unstable', 'rebound_panel_unstable'), ('repeats', 'reissued_swipe_forward_unverified'),
    ('another-dialog', 'viewport_retry_used'), ('swipe-failed', 'rebound_swipe_not_dispatched'),
])
def test_a53_reissues_only_the_interrupted_swipe_after_the_same_stock_viewport_returns(
        monkeypatch, combat_deck_retry_frame, case, failure):
    stock = deck.match_grid_card
    before, rebound, second, moved = [object() for _ in range(4)]
    final = rebound if case == 'repeats' else moved
    after_repeat = combat_deck_retry_frame() if case == 'another-dialog' else Obj(img=final)
    frames = iter((Obj(img=before), Obj(img=before), Obj(img=before), combat_deck_retry_frame(),
                   combat_deck_retry_frame(), Obj(img=rebound), Obj(img=second), after_repeat,
                   Obj(img=final), Obj(img=final), Obj(img=final)))
    taps, swipes, events = [], [], []

    def read(image, _):
        assert deck.match_grid_card is stock
        is_stock = deck._readers.get().match is stock
        shift = -223 if image is moved else 20 if image is not before and case == 'translated' else 0
        col_one = None if is_stock else 'detail-verified-id'
        if image in (rebound, second):
            if not is_stock:
                col_one = 'weak-wrapper-conflict'
            elif case == 'known-conflict':
                col_one = 'different-stock-family'

        def row(cards, y, *, row=0):
            return [dict(row=row, col=col, card_id=card, center=(x, y + shift),
                         upgrade=1 if card else None, customized=False if card else None)
                    for col, (card, x) in enumerate(zip(cards, (118, 279, 440, 600), strict=False))]

        draw = row([None, 'draw-1', 'draw-2', 'draw-3'], 535) + row(['draw-4'], 689, row=1)
        grave = row(['grave-0', col_one, 'grave-2', 'grave-3'], 903)
        if image is second and case == 'unstable':
            grave[2]['center'] = (450, 903)
        zones = {'deck': dict(count=5, cards=draw), 'grave': dict(count=14, cards=grave)}
        return dict(total_cards=27, zones=zones, physical_zones=zones,
                    headings=[dict(zone='grave', count=14, y=(779 if image is before else 780) + shift)])

    def swipe(*gesture):
        swipes.append(gesture)
        return case != 'swipe-failed' or len(swipes) == 1

    def run_review(shoot, swipe, read_page, **_):
        assert shoot() is before and shoot() is before
        read_page(before)
        swipe(*review.LIST_SWIPE, .6)
        assert review._still(shoot, lambda _: None, lambda: 3.) is moved
        return dict(opened=True, closed=False, problems=[])

    monkeypatch.setattr(deck, 'is_deck_list', lambda image: any(image is known for known in (before, rebound, second, moved)))
    monkeypatch.setattr(review, 'review_deck', run_review)
    monkeypatch.setattr(review, '_view_diff', lambda *_: 0)
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', read)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', lambda *_: [(645, 665, 'hand', 3)])
    rt = Obj(screen=Obj(shot=lambda: next(frames)), device=Obj(tap=lambda *xy: taps.append(xy), swipe=swipe),
             clock=lambda: 3., sleep=lambda _: None, session=None, raw_device=Obj(log=events.append))

    def scan():
        return hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan3', opening_seen=lambda _: True)

    if failure is None:
        scan()
        assert [event['viewport'] for event in events if event['event'] == 'hiro_combat_deck_swipe_reissued'] == [0]
        assert [event['viewport'] for event in events if event['event'] == 'hiro_combat_deck_comm_retry'] == [1]
    else:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_panel_changed'):
            scan()
        assert [event['reason'] for event in events if event['event'] == 'hiro_combat_deck_comm_stop'] == [failure]
    assert taps == [(522, 1158)]
    assert len(swipes) == (1 if case in ('known-conflict', 'unstable') else 2)
    assert swipes == [(360, 950, 360, 797, .6)] * len(swipes)


@pytest.mark.parametrize('end', ['hud', 'new-modal', 'count-changed'])
def test_recover_held_combat_deck_confirms_unoccluded_close(monkeypatch, combat_deck_retry_frame, end):
    fixture_frames = [combat_deck_retry_frame() for _ in range(3)]
    cover, confirm, next_modal = (frame.img for frame in fixture_frames)
    panel, close_view, hud = object(), object(), object()
    images = iter((cover, confirm, panel, close_view, next_modal if end == 'new-modal' else hud))
    modal_by_id = {id(frame.img): frame for frame in fixture_frames}
    monkeypatch.setattr(frames_module, 'Frame',
                        lambda image, _: modal_by_id.get(id(image), Obj(img=image, has_dialog=False)))
    monkeypatch.setattr(comm_error, 'RETRY_SETTLE', 0)
    monkeypatch.setattr(deck, 'is_deck_list', lambda image: image is panel or image is close_view)
    monkeypatch.setattr(deck, 'read_deck_size', lambda image: 26 if image is close_view and end == 'count-changed' else 27)
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: [('閉じる', .99, (330, 1148, 390, 1172))])
    taps = []
    device = Obj(screenshot=lambda: next(images), tap=lambda *point: taps.append(point))

    if end == 'hud':
        assert hiro_exam_deck.close_open_hajime_combat_deck(device, lambda _: [], recover_retry=True)
    else:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_(panel|control)_changed'):
            hiro_exam_deck.close_open_hajime_combat_deck(device, lambda _: [], recover_retry=True)
    assert taps == ([(522, 1158)] if end == 'count-changed' else [(522, 1158), (360, 1160)])


@pytest.mark.parametrize('source', ['page', 'button'])
def test_combat_deck_close_with_icon_obeys_the_visible_button_and_total(monkeypatch, source):
    image = object()
    monkeypatch.setattr(deck, 'is_deck_list', lambda frame: frame is image)
    monkeypatch.setattr(deck, 'read_deck_size', lambda _: 24)
    hits = [('× 閉じる', .99, (310, 1148, 390, 1172))]
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: hits if source == 'page' else [])
    monkeypatch.setattr(ocr, 'screen_texts', lambda *_: [
        ocr.Text(text, ocr.Box(*box), score) for text, score, box in hits])
    point = hiro_exam_deck._deck_close_point
    assert point(image, total=24) == (350, 1160)
    assert point(object(), total=24) is None
    assert point(image, total=25) is None
    assert point(image, total=24, proposed=(100, 1160)) is None
    hits.append(('閉じる', .99, (390, 1148, 450, 1172)))
    assert point(image, total=24) is None
    hits[:] = [('× 閉じる', .99, (310, 530, 390, 554))]
    assert point(image, total=24) is None


@pytest.mark.parametrize('outcome', ['miss', 'changed', 'failed', 'covered'])
def test_held_deck_retries_only_the_visible_close_on_the_same_list(monkeypatch, outcome):
    ticks, taps = [0.], []
    first, second, hud = object(), object(), object()
    clock = Obj(monotonic=lambda: ticks[0], sleep=lambda dt: ticks.__setitem__(0, ticks[0] + dt))
    monkeypatch.setattr(hiro_exam_deck, 'time', clock)
    monkeypatch.setattr(frames_module, 'Frame', lambda img, _: Obj(has_dialog=img is second and outcome == 'covered'))
    monkeypatch.setattr(deck, 'is_deck_list', lambda img: img is not hud)
    monkeypatch.setattr(deck, 'read_deck_size', lambda img: 25 if img is second and outcome == 'changed' else 24)
    monkeypatch.setattr(ops, 'ocr_boxes', lambda img: [('閉じる', 1., (330, 1148, 394 if img is second else 390, 1172))])

    def tap(*point):
        taps.append(point)
        return False if outcome == 'failed' else len(taps)

    device = Obj(screenshot=lambda: (first, second, hud)[len(taps)], tap=tap)
    if outcome == 'miss':
        assert hiro_exam_deck.close_open_hajime_combat_deck(device, lambda _: [], recover_retry=True)
        assert taps == [(360, 1160), (362, 1160)] and ticks[0] == pytest.approx(1.6)
    elif outcome == 'failed':
        with pytest.raises(ops.DeviceError):
            hiro_exam_deck.close_open_hajime_combat_deck(device, lambda _: [], recover_retry=True)
        assert len(taps) == 1
    else:
        with pytest.raises(ValueError, match='cultivation_hajime_deck_(panel|control)_changed'):
            hiro_exam_deck.close_open_hajime_combat_deck(device, lambda _: [], recover_retry=True)
        assert len(taps) == 1


@pytest.mark.parametrize('second_y,score,expected', [(291, .999, True), (310, .999, False), (290, .94, False)])
def test_deck_empty_preview_uses_two_stable_labels_inside_the_panel(monkeypatch, second_y, score, expected):
    blank = 'スキルカードが選択されていません'
    frames = object(), object()
    labels = {
        frames[0]: ocr.Text(blank, ocr.Box(170, 290, 551, 312), .9996875),
        frames[1]: ocr.Text(blank, ocr.Box(170, second_y, 551, second_y + 22), score),
    }

    def read(frame, roi):
        x, y, width, height = roi
        label = labels[frame]
        return [label] if (x <= label.rect.x1 <= label.rect.x2 <= x + width
                           and y <= label.rect.y1 <= label.rect.y2 <= y + height) else []

    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_detail_form', lambda _: None)
    monkeypatch.setattr(ocr, 'screen_texts', read)
    assert hiro_exam_deck._exam_deck_new_selection(frames, _BASIC) is expected


@pytest.mark.parametrize('case', ('exact', 'duplicate-hand', 'wrong-heading', 'preselected', 'different-selected',
                                  'different-no-title', 'partial-hand', 'partial-no-hud', 'conflicting-hud',
                                  'wrong-cursor', 'wrong-title', 'conflicting-value', 'unclosed', 'late-total',
                                  'unsigned-magnitude', 'magnitude-conflict', 'mixed-sign-evidence',
                                  'noncanonical', 'list-evidence', 'bool-evidence', 'bool-magnitude',
                                  'miss-opening', 'miss-close'))
def test_combat_hand_growth_requires_the_exact_current_hand_cell(monkeypatch, case):
    opening, choose, close = (558, 1200), (120, 630), (360, 1160)
    wire = 'p_card-00-acc-0_002'
    images = [np.full((8, 8, 3), i * 30, dtype=np.uint8) for i in range(6)]
    current, elapsed, selected_reads = 0, 0.0, 0
    taps = []
    events = []
    total_reads = 0

    def sleep(duration):
        nonlocal elapsed
        elapsed += duration

    def tap(x, y):
        nonlocal current
        point = (x, y)
        taps.append(point)
        if (case == 'miss-opening' and taps == [opening]
                or case == 'miss-close' and point == close and taps.count(close) == 1):
            return
        current = {opening: 1, choose: 2, close: 5 if case == 'unclosed' else 0}[point]

    def shot():
        nonlocal selected_reads
        if current == 2:
            selected_reads += 1
            return Obj(img=images[2] if selected_reads == 1 else images[3])
        return Obj(img=images[current])

    def read_page(image):
        def cell(cid, x, y, col):
            return dict(row=0, col=col, card_id=cid, upgrade=0, rect=(x - 59, y - 59, 118, 118), center=(x, y))

        other = {
            'duplicate-hand': wire, 'partial-hand': None, 'partial-no-hud': None, 'conflicting-hud': _GESTURE,
        }.get(case, _BASIC)
        hand = [cell(wire, *choose, 0), cell(other, 272, 630, 1)]
        draw = [cell(wire, 120, 825, 0)]  # A non-hand twin can never supply the reading.
        headings = [dict(zone='hand', count=3 if case == 'wrong-heading' else 2), dict(zone='deck', count=1)]
        return dict(headings=headings, physical_zones={'hand': {'cards': hand}, 'deck': {'cards': draw}})

    def detail(image):
        if case == 'preselected' and image is images[1]:
            return wire, 0
        if case == 'different-selected' and image is images[1]:
            return _BASIC, 0
        if image is images[2] or image is images[3]:
            return (_BASIC if case == 'wrong-title' else wire), 0
        return None

    def cursor(hsv, rect):
        if hsv[0, 0, 2] == 30 and case in ('different-selected', 'different-no-title'):
            return 1200 if rect[:2] == (213, 571) else 0
        selected = hsv[0, 0, 2] in (60, 90) or case == 'preselected' and hsv[0, 0, 2] == 30
        target = (61, 766) if case == 'wrong-cursor' else (61, 571)
        return 1200 if selected and rect[:2] == target else 0

    def read_value(image):
        readings = {
            'conflicting-value': (-2, -1),
            'unsigned-magnitude': ((-2, 2), (-2, 2)),
            'magnitude-conflict': ((-2, 2), (-1, 1)),
            'mixed-sign-evidence': ((-2, 2), -2),
            'noncanonical': ((2, -2), (2, -2)),
            'list-evidence': ([-2, 2], [-2, 2]),
            'bool-evidence': (True, True),
            'bool-magnitude': ((-1, 1), (-1, True)),
        }
        return readings.get(case, (-2, -2))[image is images[3]]

    def total(_):
        nonlocal total_reads
        total_reads += 1
        return None if case == 'late-total' and total_reads == 1 else 3

    monkeypatch.setattr(active, 'sleep', sleep)
    monkeypatch.setattr(deck, 'is_deck_list', lambda image: any(image is f for f in images[1:4]))
    monkeypatch.setattr(deck, 'find_deck_button', lambda image: opening if image is images[0] else None)
    monkeypatch.setattr(deck, 'read_deck_size', total)
    monkeypatch.setattr(deck, '_cursor_px', cursor)
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', read_page)
    monkeypatch.setattr(hiro_exam_deck, '_deck_close_point', lambda *args, **kwargs: close)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_new_selection', lambda *_: True)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_detail_form', detail)
    monkeypatch.setattr(ocr, 'screen_texts',
                        lambda *_: [ocr.Text('確認', ocr.Box(15, 100, 90, 120), .99)] * 20)
    rt = Obj(screen=Obj(shot=shot), device=Obj(tap=tap), clock=lambda: elapsed, raw_device=Obj(log=events.append))
    expected = (wire, _BASIC) if case in ('partial-hand', 'conflicting-hud') else 2
    result = hiro_exam_deck.review_combat_deck(
        rt, 'ProducePlanType_Plan3', opening_seen=lambda image: image is images[0],
        inspect_hand_growth=(wire, 0, expected, read_value))
    expected_growth = (-2, 2) if case == 'unsigned-magnitude' else None
    if case in ('exact', 'preselected', 'different-selected', 'partial-hand', 'late-total', 'miss-opening', 'miss-close'):
        expected_growth = -2
    assert result == dict(opened=True, closed=case != 'unclosed', hand_growth=expected_growth)
    expected_taps = ([opening, close] if case in ('duplicate-hand', 'wrong-heading', 'preselected',
                                                'partial-no-hud', 'conflicting-hud', 'different-no-title')
                     else [opening, choose, close])
    if case == 'miss-opening':
        expected_taps.insert(0, opening)
    if case == 'miss-close':
        expected_taps.append(close)
    assert taps == expected_taps
    assert events[0]['stage'] == 'before'
    assert all(len(view['upper_text']) == 16 and len(view['section_text']) == 12
               for event in events for view in event['views'])
    if expected_growth is not None:
        assert events[-1]['stage'] == 'selected' and events[-1]['reason'] == 'read'


@pytest.mark.parametrize(('grade', 'jitter', 'missed_heading', 'changed_family', 'zoom_grade'), [
    (0, 0, False, False, 0), (0, 0, False, False, 1),
    (1, 0, False, False, 0), (2, 0, False, False, 0),
    (2, 2, False, False, 0), (2, 2, True, False, 0), (2, 12, False, False, 0), (2, 0, False, True, 0),
])
def test_combat_list_checks_multigrade_badges_with_the_selected_title(
        monkeypatch, grade, jitter, missed_heading, changed_family, zoom_grade):
    opening, close = (558, 1213), (360, 1160)
    hand_center, draw_center = (104, 531), (104, 748)
    images = [np.full((1280, 720, 3), i * 20, dtype=np.uint8) for i in range(6)]
    current, elapsed = 0, 0.0
    opening_frames = 0
    taps, events = [], []

    def sleep(duration):
        nonlocal elapsed
        elapsed += duration

    def tap(x, y):
        nonlocal current
        point = (x, y)
        taps.append(point)
        current = {opening: 1, hand_center: 2, draw_center: 3, close: 0}[(x, y - jitter)
                    if point not in (opening, close) else point]

    def frame():
        nonlocal opening_frames
        if current != 1 or not (jitter or changed_family):
            return images[current]
        opening_frames += 1
        if opening_frames <= 2:
            return images[1]
        if missed_heading and opening_frames == 3:
            return images[5]
        return images[4]

    def offset(frame):
        return jitter if any(frame is image for image in images[2:5]) else 0

    def rows(frame, roi, *, scale=None):
        if roi[0] <= 170 and roi[1] <= 233 and roi[0] + roi[2] >= 551 and roi[1] + roi[3] >= 255:
            label = ocr.Text('スキルカードが選択されていません', ocr.Box(170, 233, 551, 255), .999)
            return [label] if frame is images[1] or frame is images[4] else []
        elif roi == (170, 95, 530, 140):
            title = ('本番前夜' + '+' * (zoom_grade if scale == 3.0 else grade) if frame is images[2]
                     else '可愛い仕草+++' if frame is images[3] else None)
            result = [(title, 202)] if title else []
        elif roi[0] < 100:
            result = [] if frame is images[5] else [
                ('手札 (1)', 413 + offset(frame)), ('山札 (2)', 629 + offset(frame)), ('捨札 (0)', 901 + offset(frame))]
        else:
            result = []
        return [ocr.Text(text, ocr.Box(40, y, 230, y + 20), .999) for text, y in result]

    def cell(family, upgrade, center, column=0):
        x, y = center
        return dict(card_id=family, upgrade=upgrade, row=0, col=column,
                    customized=False, center=center, rect=(x - 60, y - 60, 120, 120))

    def grid(frame, roi, _kind):
        delta = offset(frame)
        if roi[1] < 600:
            family = _BASIC if changed_family and frame is images[4] else _REHEARSAL
            return [cell(family, 1, (hand_center[0], hand_center[1] + delta))]
        # This is exactly the legacy recognizer's output for any positive badge.
        return [cell(_GESTURE, 1, (draw_center[0], draw_center[1] + delta)), cell(_BASIC, 0, (256, 748 + delta), 1)]

    monkeypatch.setattr(review, 'MAX_SCREENS', 1)
    monkeypatch.setattr(active, 'sleep', sleep)
    monkeypatch.setattr(deck, 'is_deck_list', lambda frame: frame is not images[0])
    monkeypatch.setattr(deck, 'find_deck_button', lambda frame: opening if frame is images[0] else None)
    monkeypatch.setattr(deck, 'read_deck_size', lambda _: 3)
    monkeypatch.setattr(deck, 'read_card_grid', grid)
    monkeypatch.setattr(ocr, 'screen_texts', rows)
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: [('閉じる', 1.0, (335, 1148, 385, 1172))])
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_thumbnail_upgrade', lambda *_: pytest.fail('binary badge reread'))
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_cursor_cells',
                        lambda frame, _: (('hand', 0, 0, _REHEARSAL, None),)
                        if frame is images[2] and grade == 1 else ())
    rt = Obj(screen=Obj(shot=lambda: Obj(img=frame())), device=Obj(tap=tap, swipe=lambda *_: None),
             clock=lambda: elapsed, raw_device=Obj(log=events.append))

    result = hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan2',
                                               opening_seen=lambda frame: frame is images[0])

    assert result['opened'] and result['closed']
    assert [event['card_id'] for event in events if event.get('identity_verified_by_detail')] == (
        [_REHEARSAL] if grade == 1 else [])
    if jitter == 12:
        assert taps == [opening, close]
        assert result['deck'] is None
    elif changed_family:
        assert taps == [opening, draw_center, close]
        assert result['deck'] is None
    elif grade == 0 and zoom_grade == 0:
        assert taps == [opening, hand_center, draw_center, close]
        assert result['deck'] is None
    else:
        assert taps == [opening, (hand_center[0], hand_center[1] + jitter), (draw_center[0], draw_center[1] + jitter), close]
        assert [(card['card_id'], card['upgrade']) for card in result['deck']] == [
            (_REHEARSAL, grade or zoom_grade), (_GESTURE, 3), (_BASIC, 0)]


@pytest.mark.parametrize('crosses, spacing, vertical_offset, expected', [
    (0, 6, 0, None), (1, 6, 0, 1), (2, 6, 0, 2), (1, 29, 0, None), (1, 6, 9, None),
])
def test_missing_ocr_suffix_can_only_use_inline_printed_crosses(
        monkeypatch, crosses, spacing, vertical_offset, expected):
    frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
    frame[120:140, 216:227] = 40
    frame[120:140, 234:248] = 40
    target = 'p_card-01-act-2_042'
    for i in range(crosses):
        x, y = 248 + spacing + 18 * i, 124 + vertical_offset
        frame[y + 5:y + 8, x:x + 13] = (100, 50, 50)
        frame[y:y + 13, x + 5:x + 8] = (100, 50, 50)
    monkeypatch.setattr(ocr, 'screen_texts', lambda *_a, **_k: [
        ocr.Text('祝福', ocr.Box(215, 118, 248, 142), .999)])

    assert hiro_exam_deck._exam_deck_read_positive_detail(frame, target) == expected


@pytest.mark.parametrize(('exact', 'expected'), [(0, None), (1, 1), (2, 2), (3, 3)])
def test_overlap_preserves_exact_grades_and_refuses_a_positive_badge_against_zero(exact, expected):
    def page(part, *, include_hand):
        zones = {'deck': {'count': 1, 'cards': [part]}}
        if include_hand:
            zones = {'hand': {'count': 1, 'cards': [dict(part, card_id=_BASIC, upgrade=0)]}, **zones}
        return {'total_cards': 2, 'zones': {**zones, 'grave': {'count': 0, 'cards': []}}}

    part = dict(card_id=_GESTURE, row=0, col=0, upgrade=exact, customized=False)
    positive = dict(part, upgrade=None, positive_upgrade_badge=True)
    result = hiro_exam_deck.finish_exam_deck([page(part, include_hand=True),
                                             page(positive, include_hand=False)], strict=True)

    if expected is None:
        assert result['deck'] is None
        assert result['merged']['zones']['deck']['conflicting_cells'] == [dict(row=0, column=0, field='upgrade')]
    else:
        assert [row['upgrade'] for row in result['deck']] == [0, expected]


@pytest.mark.parametrize(('overlap', 'last_total', 'witnessed'), [
    (True, 12, {'hand', 'deck', 'grave', 'lost'}),
    (False, 12, {'hand', 'grave', 'lost'}),
    (False, 13, set()),
])
def test_unlabelled_page_only_reviews_a_grade_after_its_rows_have_been_bound(
        monkeypatch, overlap, last_total, witnessed):
    opening, close, hand_target, draw_target = (558, 1213), (360, 1160), (104, 531), (104, 748)
    images = [np.full((1280, 720, 3), i * 20, dtype=np.uint8) for i in range(5)]
    current, elapsed, selected = 0, 0.0, None
    first_page_frames = 0
    taps = []

    def sleep(duration):
        nonlocal elapsed
        elapsed += duration

    def tap(x, y):
        nonlocal current, selected
        point = (x, y)
        taps.append(point)
        if point == opening:
            current = 1
        elif point == close:
            current = 0
        else:
            assert (current, point) in ((1, (hand_target[0], hand_target[1] + 2)), (2, draw_target))
            selected = _IDOL_SOUL if current == 1 else _GESTURE

    def frame():
        nonlocal first_page_frames
        if current == 1:
            first_page_frames += 1
            if first_page_frames > 2:
                return images[4]
        return images[current]

    def swipe(*_):
        nonlocal current
        current = min(3, current + 1)

    def cells(families, row):
        return [dict(card_id=family, upgrade=int(family == _GESTURE), row=row, col=col, customized=False,
                     center=(104 + col * 153, 595 + row * 153), rect=(44 + col * 153, 535 + row * 153, 120, 120))
                for col, family in enumerate(families)]

    first = [_BASIC, _REHEARSAL, 'a', 'b']
    last = [_GESTURE, 'c', 'd', 'e']

    def read(image, _):
        if image is images[1] or image is images[4]:
            shift = 2 if image is images[4] else 0
            hand = [dict(cells([_IDOL_SOUL], 0)[0], upgrade=None, center=(104, 531 + shift),
                         rect=(44, 471 + shift, 120, 120))]
            zones = {'hand': dict(count=1, cards=hand), 'deck': dict(count=8, cards=cells(first, 0))}
            headings = [dict(zone='hand', count=1, y=413 + shift), dict(zone='deck', count=8, y=630 + shift)]
        elif image is images[2]:
            leading = first if overlap else ['different', *first[1:]]
            return dict(total_cards=12, headings=[], zones={}, physical_zones={}, pieces={},
                        unlabelled_cards=[*cells(leading, 0), *cells(last, 1)])
        else:
            zones = {'deck': dict(count=8, cards=cells(last, 0)), 'grave': dict(count=0, cards=[]),
                     'lost': dict(count=3, cards=cells(['lost-a', 'lost-b', 'lost-c'], 0))}
            headings = [dict(zone='grave', count=0, y=774), dict(zone='lost', count=3, y=813)]
            return dict(total_cards=last_total, headings=headings, zones=zones, physical_zones=zones, pieces={})
        return dict(total_cards=12, headings=headings, zones=zones, physical_zones=zones, pieces={})

    def thumbnail(frames, card, _):
        assert card['card_id'] == _IDOL_SOUL and card['rect'] == (44, 471, 120, 120)
        assert frames[0] is images[1] and frames[1] is images[4]
        assert card['fresh_rect'] == (44, 473, 120, 120)
        return None

    monkeypatch.setattr(active, 'sleep', sleep)
    monkeypatch.setattr(deck, 'is_deck_list', lambda frame: frame is not images[0])
    monkeypatch.setattr(deck, 'find_deck_button', lambda frame: opening if frame is images[0] else None)
    monkeypatch.setattr(deck, 'read_deck_size', lambda _: 12)
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: [('閉じる', 1.0, (335, 1148, 385, 1172))])
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', lambda *_: [(413, 435, 'hand', 1)])
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', read)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_thumbnail_upgrade', thumbnail)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_new_selection',
                        lambda _, card: current in (1, 2) and card != selected)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_detail_upgrade',
                        lambda _, card: {_IDOL_SOUL: 0, _GESTURE: 3}.get(card) if card == selected else None)
    rt = Obj(screen=Obj(shot=lambda: Obj(img=frame())), device=Obj(tap=tap, swipe=swipe),
             clock=lambda: elapsed)

    result = hiro_exam_deck.review_combat_deck(rt, 'ProducePlanType_Plan2',
                                               opening_seen=lambda image: image is images[0])

    expected_taps = [opening, (hand_target[0], hand_target[1] + 2), *([draw_target] if overlap else []), close]
    assert taps == expected_taps
    assert result['zone_witness'].keys() == witnessed
    if 'lost' in witnessed:
        assert [row['card_id'] for row in result['zone_witness']['lost']['cards']] == ['lost-a', 'lost-b', 'lost-c']
    if overlap:
        assert [(row['card_id'], row['upgrade']) for row in result['page']['zones']['hand']['cards']] == [(_IDOL_SOUL, 0)]
        assert [row['upgrade'] for row in result['deck'] if row['card_id'] == _GESTURE] == [3]
    else:
        assert result['deck'] is None


def test_combat_deck_preserves_verified_zones_when_draw_pile_has_an_overlap_conflict(monkeypatch):

    def cells(*ids):
        return [dict(row=index // 4, col=index % 4, card_id=card_id,
                     upgrade=0 if card_id is not None else None,
                     customized=False if card_id is not None else None) for index, card_id in enumerate(ids)]

    def zone(count, cards):
        return dict(count=count, cards=cards)

    def page(physical, visible, *, unlabelled=()):
        return dict(total_cards=23, zones=physical, physical_zones=physical,
                    headings=[dict(zone=name, count=physical[name]['count'], y=645 + index * 214)
                              for index, name in enumerate(visible)], unlabelled_cards=unlabelled)

    hand, grave, lost = [zone(3, cells(*(f'{name}-{i}' for i in range(3))))
                         for name in ('hand', 'grave', 'lost')]
    draw = [f'draw-{i}' for i in range(14)]
    bad_first = [*draw[:2], 'conflicting-identity', *draw[3:12]]
    bad_second = [None, 'wrong-5', None, 'wrong-7', *draw[8:]]
    pages = [
        page(dict(hand=hand, deck=zone(14, [])), ('hand', 'deck')),
        page(dict(hand=hand, deck=zone(14, cells(*draw[:8]))), ('deck',)),
        page({}, (), unlabelled=cells(*bad_first)),
        page(dict(deck=zone(14, cells(*bad_second)), grave=zone(3, [])), ('grave',)),
        page(dict(deck=zone(14, cells(*draw[12:])), grave=grave, lost=zone(3, [])), ('grave', 'lost')),
        page(dict(grave=grave, lost=lost), ('grave', 'lost')),
    ]
    panel = pages[0]

    def run_review(shoot, read_page, merge_pages, **_):
        assert shoot() is panel  # The initial panel animation has started.
        assert shoot() is panel  # The top hand heading is readable.
        merged = merge_pages([read_page(frame) for frame in pages])
        return dict(opened=True, closed=True, page=merged, deck=merged['deck'],
                    deck_size=merged['deck_size'], problems=merged['problems'])

    monkeypatch.setattr(review, 'review_deck', run_review)
    monkeypatch.setattr(deck, 'is_deck_list', lambda _: True)
    monkeypatch.setattr(hiro_exam_deck, 'read_exam_deck_page', lambda frame, _: frame)
    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', lambda *_: [(645, 664, 'hand', 3)])
    runtime = Obj(screen=Obj(shot=lambda: Obj(img=panel)))

    result = hiro_exam_deck.review_combat_deck(runtime, 'ProducePlanType_Plan3', opening_seen=lambda _: True)

    assert result['deck'] is None and result['deck_size'] is None
    assert result['page']['merged']['unassigned'] == []
    pile = result['page']['merged']['zones']['deck']
    assert (pile['cells'], pile['count'], pile['new_rows']) == (22, 14, [2, 1, 3, 0])
    assert pile['conflicting_cells'] == [dict(row=0, column=2, field='card_id')]
    assert set(result['zone_witness']) == {'hand', 'grave', 'lost'}
    assert [row['card_id'] for row in result['zone_witness']['lost']['cards']] == ['lost-0', 'lost-1', 'lost-2']


@pytest.mark.parametrize(('case', 'complete', 'positioned'), [
    ('exact-titles', True, True),
    ('different-exact-title', False, True),
    ('different-exact-grade', False, True),
    ('unverified-title', False, True),
    ('repeated-row', False, False),
    ('changed-center', False, False),
])
def test_strict_deck_recovers_a45_interior_overlap_only_with_exact_cell_evidence(case, complete, positioned):
    def cells(ids, ys, *, exact=(), unread=(), grades=None):
        return [dict(row=index // 4, col=index % 4, card_id=card,
                     center=(118 + 161 * (index % 4), ys[index // 4]),
                     customized=False if card else None,
                     upgrade=None if not card or index in unread else (grades or {}).get(index, 1),
                     identity_verified_by_detail=index in exact) for index, card in enumerate(ids)]

    def zone(count, cards=()):
        return dict(count=count, cards=list(cards))

    def page(zones, markers, *, unlabelled=()):
        return dict(total_cards=23, zones=zones,
                    headings=[dict(zone=name, count=zones[name]['count'], y=y) for name, y in markers],
                    unlabelled_cards=unlabelled)

    # Centers/headings and coverage come from a45. Identities outside its
    # recorded selected cards are fixture values (including P4's weak reads).
    draw = [f'draw-{i}' for i in range(14)]
    first_wrong = list(draw[:12])
    if case == 'repeated-row':
        draw[4:8] = draw[8:12]
        first_wrong = list(draw[:12])
    if case != 'different-exact-grade':
        first_wrong[2] = 'weak-title'
    first_exact = (2,) if case == 'different-exact-title' else ()
    second = [None, 'unverified-cover-1', None, 'unverified-cover-3', *draw[8:]]
    if case == 'repeated-row':
        second = second[:8]  # The short tail is not yet visible to resolve the two pitches.
    y4 = [477, 631, 785] if case != 'changed-center' else [477, 638, 785]
    hand, grave, lost = [zone(3, cells([f'{name}-{i}' for i in range(3)], [800]))
                         for name in ('hand', 'grave', 'lost')]
    candidate = [
        page(dict(hand=hand, deck=zone(14)), [('hand', 645), ('deck', 859)]),
        page(dict(hand=hand, deck=zone(14, cells(draw[:8], [758, 911],
                                                  exact=(5, 7) if case == 'unverified-title' else (2, 5, 7)))),
             [('deck', 634)]),
        page({}, [], unlabelled=cells(first_wrong, [539, 693, 847], exact=first_exact,
                                      unread=() if first_exact or case == 'different-exact-grade' else (2,),
                                      grades={2: 2} if case == 'different-exact-grade' else {})),
        page(dict(deck=zone(14, cells(second, y4, unread=(1, 3))), grave=zone(3)), [('grave', 875)]),
        page(dict(deck=zone(14, cells(draw[12:], [561])), grave=grave, lost=zone(3)),
             [('grave', 651), ('lost', 867)]),
        page(dict(grave=grave, lost=lost), [('grave', 527), ('lost', 743)]),
    ]

    result = hiro_exam_deck.finish_exam_deck(candidate, strict=True)

    pile = result['merged']['zones']['deck']
    assert (result['deck_size'] == 23) is complete
    assert ('scroll_shifts' in pile) is positioned
    if positioned:
        assert (pile['cells'], pile['new_rows'], pile['scroll_shifts']) == (14, [2, 1, 1, 0], [218, 216, 224])
    if complete:
        assert [card['card_id'] for card in result['zones']['deck']['cards']] == draw
    elif positioned:
        field = 'upgrade' if case == 'different-exact-grade' else 'card_id'
        assert pile['conflicting_cells'] == [dict(row=0, column=2, field=field)]


@pytest.mark.parametrize('case', ['complete', 'insufficient-anchors', 'known-conflict', 'unobserved-cell'])
def test_a58_brackets_partial_unlabelled_grave_and_preserves_native_card_forms(case):
    from agent.live_decision.cultivation_maa_exam import CultivationMaaExam

    grave_ids = [
        'p_card-03-act-3_057', 'p_card-03-ido-3_209', 'p_card-03-act-1_044', 'p_card-03-act-0_014',
        'p_card-03-act-0_020', 'p_card-03-men-3_063', 'p_card-03-men-2_074', 'p_card-03-men-2_075',
        'p_card-03-men-2_080', 'p_card-03-men-2_112', 'p_card-03-men-1_050', 'p_card-03-men-0_015',
        'p_card-00-men-0_003', 'p_card-00-men-0_003',
    ]
    custom = {'p_card_custom-wrapper-p_card-03-men-1_050-a-01': 1,
              'p_card_custom-wrapper-p_card-03-men-1_050-b-01': 1}

    def cells(ids, ys, *, skip=(), grades=None):
        output = []
        for i, wire in enumerate(ids):
            if i in skip:
                continue
            row, col = divmod(i, 4)
            output.append(dict(row=row, col=col, card_id=wire, center=(118 + col * 161, ys[row]),
                               upgrade=None if wire is None else (grades or {}).get(wire, 1),
                               customized=wire == grave_ids[10] if wire is not None else None))
        return output

    def zone(count, cards=()):
        return dict(count=count, cards=list(cards))

    def page(zones, labels=(), *, unlabelled=()):
        return dict(total_cards=27, zones=zones, physical_zones=zones,
                    headings=[dict(zone=name, count=zones[name]['count'], y=y) for name, y in labels],
                    unlabelled_cards=unlabelled)

    draw = [f'draw-{i}' for i in range(5)]
    lost = [f'lost-{i}' for i in range(5)]
    # Only the two left and three right logged families carry identity here.
    # P5 centers are from a57's equivalent visible portion, not a58 pixels.
    bridge_ids = [None, 'occluded-thumbnail', None, None, None, grave_ids[5], None, grave_ids[7],
                  *grave_ids[8:11], None, None, None]
    if case == 'insufficient-anchors':
        bridge_ids[10] = None
    if case == 'known-conflict':
        bridge_ids[11] = 'contradictory-unoccluded-title'
    headless = cells(bridge_ids, [462, 616, 770, 923], skip=[13],
                     grades={wire: None for wire in grave_ids[4:11]})
    headless[1]['preview_occluded'] = True
    grave_tail = cells(grave_ids[8:], [557, 711], skip=[5] if case == 'unobserved-cell' else [])
    grave_tail[2].update(customizations=custom, identity_verified_by_detail=True)
    grave_last = cells([None, grave_ids[-1]] if case != 'unobserved-cell' else [grave_ids[-2]], [500])
    scans = [
        page(dict(hand=zone(3, cells(['hand-0', 'hand-1', 'hand-2'], [769])), deck=zone(5)),
             [('hand', 645), ('deck', 860)]),
        page(dict(deck=zone(5, cells(draw, [767, 921]))), [('deck', 643)]),
        page(dict(deck=zone(5, cells(draw, [541, 695])), grave=zone(14, cells(grave_ids[:4], [910]))), [('grave', 786)]),
        page(dict(deck=zone(5, cells([None], [480])), grave=zone(14, cells(grave_ids[:8], [695, 849]))), [('grave', 571)]),
        page({}, unlabelled=headless),
        page(dict(grave=zone(14, grave_tail), lost=zone(5, cells(lost[:4], [925]))), [('lost', 801)]),
        page(dict(grave=zone(14, grave_last), lost=zone(5, cells(lost, [714, 868]))), [('lost', 590)]),
    ]

    prefix = hiro_exam_deck.finish_exam_deck(scans[:5], strict=True)
    without_bridge = hiro_exam_deck.finish_exam_deck([*scans[:4], *scans[5:]], strict=True)
    result = hiro_exam_deck.finish_exam_deck(scans, strict=True)
    assert prefix['merged']['unassigned'][0]['screen'] == 5
    assert without_bridge['merged']['zones']['grave']['cells'] == (13 if case == 'unobserved-cell' else 14)
    assert not without_bridge['merged']['zones']['grave']['complete']
    if case != 'complete':
        assert result['deck'] is None and not result['zones']['grave']['complete']
        if case == 'known-conflict':
            assert result['merged']['zones']['grave']['conflicting_cells'] == [dict(row=2, column=3, field='card_id')]
        return

    assert result['deck_size'] == 27 and not result['merged']['unassigned']
    assert result['merged']['zones']['deck']['new_rows'] == [2, 0, 0]
    assert result['merged']['zones']['grave']['scroll_shifts'] == [215, 233, 212, 211]
    assert [card['card_id'] for card in result['zones']['grave']['cards']] == grave_ids
    assert result['zones']['grave']['cards'][10]['customizations'] == custom
    assert all('customizations' not in card for card in result['deck'] if not card['customized'])
    catalog = {(card['card_id'], card['upgrade']): (i + 1,) for i, card in enumerate(result['deck'])}
    host = Obj(native_rules=Obj(cards=catalog))
    assert len(CultivationMaaExam._hajime_deck_ids(host, result['deck'], allow_customizations=True)) == 27
    assert CultivationMaaExam._hajime_deck_ids(host, [dict(result['zones']['grave']['cards'][10], customizations={})],
                                               allow_customizations=True) is None


def test_action_page_keeps_hiros_ledger_without_certifying_its_binary_badge(monkeypatch, tmp_path):
    from agent.production.produce import hif
    from agent.production.contracts.game_state import PageState

    form = dict(card_id=_REHEARSAL, upgrade=1, customized=False)
    image = np.zeros((1280, 720, 3), np.uint8)
    result = dict(opened=True, closed=True, deck=[form], deck_size=1, problems=[],
                  page={'cards': [dict(form, row=0, col=0)]})
    monkeypatch.setattr(review, 'review_deck', lambda **_: result)
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: image, click=None, swipe=None))
    rt = Obj(clock=lambda: 0., sleep=lambda _: None, classify=lambda _: None)
    trace = _Trace(tmp_path, 'hajime', lambda _: None, None)
    _, core = _new_runtime(rt, trace, mode='hajime', difficulty='master', skin='i_card-skin-hski-3-018',
                           main_attr=None, play_exam=None, fallback=None, log=lambda _: None, retry=False,
                           reward_policy='hiro', review_hajime_deck=True)
    rt.session.shoot = lambda: image
    rt.session.state.page = PageState('ACTION_SELECT', 'produce', 10, True, 3)
    rt.session.state.pending_review = ['produce.deck']

    core._maybe_review_deck()

    assert rt.session.state.produce['deck'] == [form]
    assert rt.session.state.pending_review == []
    assert rt.session.gkh_verified_hajime_deck is None
