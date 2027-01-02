"""Offline replay of the retained move grid plus counterexamples. No device."""

import json
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import idol_road_choice as choice
from agent.live_decision.live_core import maa_host
from agent.live_decision.live_core.rules import NativeChoice
from agent.live_decision.live_core.choices import MoveFooter, rank_move_targets, equivalent_instances
from agent.live_decision.high_score.contracts import CardRef, ActionKind

# 2026-12-26 22:03:31.45, observed cells, not native deck order.
GREEN = ('656', '698', '703', '437', '433', '439', '850', '852',
         '99', '591', '591', '590', '418', '518', '555', '422')
FORMS = (
    ('p_card-03-act-0_042', 0), ('p_card-03-act-1_072', 0), ('p_card-03-act-2_102', 1),
    ('p_card-03-act-3_055', 1), ('p_card-03-act-3_056', 1), ('p_card-03-act-3_065', 1),
    ('p_card-03-ido-3_197', 1), ('p_card-03-ido-3_210', 1), ('p_card-00-men-2_012', 1),
    ('p_card-03-men-1_050', 1), ('p_card-03-men-1_050', 1), ('p_card-03-men-1_050', 0),
    ('p_card-03-act-2_073', 0), ('p_card-03-men-2_074', 0), ('p_card-03-men-2_076', 1),
    ('p_card-03-men-2_077', 0),
)
TEA = NativeChoice('e_effect-exam_card_move-p_card_search-deck_grave-hold-select-1_1', 9, 7, 1, 1,
                   tuple(CardRef(f'g{i}', cid, bool(FORMS[i][1])) for i, cid in enumerate(GREEN)),
                   ('Deck',) * len(GREEN), FORMS)
MOVE = NativeChoice('move', 9, 7, 0, 1, (CardRef('a', '11'), CardRef('b', '22')), ('Deck', 'Deck'))
CONFIRM = (310, 1130, 100, 60)


@pytest.fixture
def host(monkeypatch):
    # A successful job alone never increments the UI count. Each test
    # specifies exactly what was observed by the next read.
    events, snapshots = [], []
    image = SimpleNamespace(size=1)
    battle = SimpleNamespace(
        algorithm='recorded', frame_id='frame0', context=None, client_size=(720, 1280),
        pending_record={'pending': {}}, position_owner='run', checked=0, quota=1,
        state={}, events=events, snapshots=snapshots, image=image, visible=('22', '11'),
        kernel=SimpleNamespace(cards={'11': SimpleNamespace(name='A'), '22': SimpleNamespace(name='B+')}),
        loadout=SimpleNamespace(idol=SimpleNamespace(plan='logic')),
    )

    def click(point, *, purpose):
        events.append((purpose, point))
        return SimpleNamespace(succeeded=True, job_id=100 + len(events))

    def read_ocr(frame, *, roi):
        if roi == (0, 25, 360, 65):
            assert frame is image
            title = 'コピー' if events and events[0][0] == 'preview-recorded-copy' else getattr(battle, 'title', '保留へ移動')
            return [SimpleNamespace(text=title, box=(20, 25, 145, 45))]
        assert frame is image and roi == (140, 1100, 520, 120)
        if battle.quota is None:
            return [SimpleNamespace(text='移動', box=(340, 1130, 100, 50))]
        text = f'{battle.checked} ／ {battle.quota}'
        return [SimpleNamespace(text=text, box=(232, 1125, 65, 45)),
                SimpleNamespace(text='キャンセル', box=(86, 1127, 112, 44))]

    def poll(probe, phase):
        for attempt in range(2):  # Copy preview binds two matching grids.
            battle.frame_id = f'frame-{phase}-{attempt}'
            answer = probe(image)
            if answer is not None:
                return answer
        raise TimeoutError(phase)

    battle.click = click
    battle.ocr = read_ocr
    battle.poll = poll
    battle.capture = lambda: image
    battle.choice_card_id = lambda frame, box, slot, faces: battle.visible[slot]
    battle.write_pending_record = lambda: snapshots.append(json.loads(json.dumps(battle.pending_record)))
    battle.formation_matcher = SimpleNamespace(
        identify_visible_target=lambda frame, box, plan: battle.visible[choice.CHOICE_BOXES.index(box)])
    monkeypatch.setattr(choice, 'hif_choice_grid', lambda frame, **kw: choice.CHOICE_BOXES[:kw['expected_count']])
    monkeypatch.setattr(choice, 'battle_choice_buttons', lambda _: ((90, 1140, 100, 40), CONFIRM))
    def marker(_frame, boxes):
        # A resumed confirmation also probes the other visible cells for
        # a contradictory marker. Only the touched physical cell is marked.
        if events:
            return next((i for i, box in enumerate(boxes) if choice._center(box) == events[-1][1]), None)
        return None

    monkeypatch.setattr(choice, '_choice_selected_slot', marker)
    monkeypatch.setattr(choice, '_choice_selected_title_rows', lambda *_: [SimpleNamespace(text='B＋')])
    return battle


def run(host, menu=MOVE, requested=('b',), *, confirm=lambda _: CONFIRM, kind=ActionKind.MOVE_CARD, **kwargs):
    return choice.execute_native_choice(host, host.image, menu, kind, requested=requested, confirm=confirm, **kwargs)


def test_green_tea_ninth_physical_slot_and_moved_face_without_external_decision(host, monkeypatch):
    from agent.production.paths import root as rule_root
    from agent.production.state import catalog, knowledge
    from agent.live_decision.live_core.device import maa_vision

    if not rule_root().is_dir():
        pytest.skip('requires the pinned data')
    # Verify the local ranker receives the same two pinned data sources.
    rank = Mock(wraps=rank_move_targets)
    monkeypatch.setattr(choice, 'rank_move_targets', rank)
    host.visible = GREEN
    host.quota = None  # The retained mandatory page has no k/N counter.
    with maa_vision(lambda _: ()):
        assert run(host, TEA, None).slots == ((8, 'g8'),)
        host.pending_record = {'pending': {}}
        host.visible = (*GREEN[1:], GREEN[0])
        assert run(host, TEA, None).slots == ((7, 'g8'),)
        host.pending_record = {'pending': {}}
        # Replayed and policy choices must override the default rank.
        assert run(host, TEA, ('g0',)).slots == ((15, 'g0'),)
        assert rank.call_count == 2
        for call in rank.call_args_list:
            assert call.kwargs == dict(knowledge=knowledge, base_card=catalog.catalog().card)


@pytest.mark.parametrize('text, expected', [
    ('キャンセル　０ ／ １　移動', MoveFooter(True, 0, 1)),
    ('移動 2/3', MoveFooter(False, 2, 3)),
    ('移動', MoveFooter(False)),
    ('キャンセル', MoveFooter(True)),
])
def test_footer_reads_cancel_and_both_counts_together(text, expected):
    assert MoveFooter.parse(text) == expected


@pytest.mark.parametrize('text', ['0/0', '2 / 1', '0/1 選択 1/2'])
def test_bad_quota_is_not_a_zero_count(text):
    with pytest.raises(ValueError, match='quota'):
        MoveFooter.parse(text)


@pytest.mark.parametrize('destination, wanted', [(7, 8), (1, 8), (2, 8), (4, 8), (5, 17), (6, 17)])
def test_preference_uses_actual_destination_not_lost_in_source(destination, wanted):
    knowledge = SimpleNamespace(YARUKI_CARDS={'loop': {'role': 'loop'}}, CORE_ROLES={'loop'},
                                CORE_CARDS=set(), OFF_PLAN_CARDS=set(), CONFLICT_CARDS=set())
    cards = tuple(CardRef(guid, cid) for guid, cid in [('one', 'a'), ('two', 'b'), ('three', 'c')])
    menu = replace(MOVE, effect='lost-deck_random-select-0_1', destination=destination, cards=cards,
                   source_zones=('Lost',) * 3, forms=(('basic', 0), ('loop', 0), ('trouble', 0)))
    rows = {'basic': {'name': '基本'}, 'loop': {}, 'trouble': {'category': 'ProduceCardCategory_Trouble'}}
    picks = rank_move_targets(menu, [(17, 'c', 'three'), (8, 'b', 'two'), (3, 'a', 'one')],
                              knowledge=knowledge, base_card=lambda wire, _: rows[wire])
    assert [slot for slot, _, _ in picks] == [wanted]
    assert menu.destination == destination


def test_ties_use_physical_order_and_upgrades_precede_base():
    data = SimpleNamespace(YARUKI_CARDS={}, CORE_ROLES=(), CORE_CARDS=set(), OFF_PLAN_CARDS=set(),
                           CONFLICT_CARDS=set())
    visible = [(12, '22', 'b'), (4, '11', 'a')]
    menu = replace(MOVE, forms=(('base', 0), ('base', 0)))
    assert rank_move_targets(menu, visible, knowledge=data, base_card=lambda *_: {}) == [visible[1]]
    plus = replace(menu, forms=(('base', 0), ('base', 1)))
    assert rank_move_targets(plus, visible, knowledge=data, base_card=lambda *_: {}) == [visible[0]]


def test_unread_or_clipped_cells_do_not_renumber_the_visible_target(host, monkeypatch):
    host.quota = None
    host.visible = ('11',) + (None,) * 7 + ('22',)
    menu = replace(MOVE, minimum=1)
    real = choice.hif_choice_grid

    def grid(image, **kwargs):
        if kwargs['target_slot'] == 0:
            raise ValueError('clipped edge')
        return real(image, **kwargs)

    monkeypatch.setattr(choice, 'hif_choice_grid', grid)
    assert run(host, menu, observed_slots=(0, 8)).slots == ((8, 'b'),)
    assert host.events[0][1] == choice._center(choice.CHOICE_BOXES[8])


def test_observed_slot_map_cannot_be_swapped_before_dispatch(host):
    host.pending_record['pending']['move_cards'] = {'0': '11', '1': '22'}
    with pytest.raises(ValueError, match='slot_changed'):
        run(host, observed_slots=(0, 1))
    assert not host.events


def test_rank_includes_later_viewport_even_when_first_page_fills_quota(host, monkeypatch):
    host.quota = None
    host.visible = ('11',) + (None,) * 15 + ('22',)
    menu = replace(MOVE, minimum=1, forms=(('basic', 0), ('loop', 0)))
    data = SimpleNamespace(YARUKI_CARDS={'loop': {'role': 'loop'}}, CORE_ROLES={'loop'},
                           CORE_CARDS=set(), OFF_PLAN_CARDS=set(), CONFLICT_CARDS=set())

    def pages(context, frame, count, *, target_slot=None, **kwargs):
        assert count == 17
        for slot, offset in ((0, 0), (16, 147)):
            if target_slot is None or target_slot == slot:
                yield frame, offset, [(slot, choice.CHOICE_BOXES[slot])]

    monkeypatch.setattr(choice, 'low_move_layout', lambda _: True)
    monkeypatch.setattr(choice, 'scan_move_viewports', pages)
    monkeypatch.setattr(choice, '_hiro_move_targets',
                        lambda menu, visible: rank_move_targets(menu, visible, knowledge=data, base_card=lambda *_: {}))
    assert run(host, menu, None, observed_slots=(0, 16)).slots == ((16, 'b'),)


def test_obscured_scroll_retains_job_without_guessing_position_or_swiping_again(monkeypatch):
    from agent.utils import maa_input
    from agent.live_decision import hif_choice_scroll as scroll

    image, covered = object(), object()
    job = SimpleNamespace(succeeded=True, job_id=28)
    controller = SimpleNamespace(info='offline', post_swipe=Mock(return_value=SimpleNamespace(wait=lambda: job)))
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=controller))
    journals = []
    monkeypatch.setattr(maa_input, 'verify_maa_input_endpoints', lambda *_args, **kw: ('offline',))
    monkeypatch.setattr(scroll, '_move_control', lambda _, frame: frame is image)
    monkeypatch.setattr(scroll, '_still', lambda *_: True)
    monkeypatch.setattr(scroll, 'time', SimpleNamespace(monotonic=lambda: 1, sleep=lambda _: None))
    views = scroll.scan_move_viewports(context, image, 17, capture=lambda: covered,
                                       identify_frame=lambda *_: 'before',
                                       journal=lambda _, row: journals.append(json.loads(json.dumps(row))))
    assert [slot for slot, _ in next(views)[2]] == list(range(16))
    with pytest.raises(ValueError, match='not visible'):
        next(views)
    assert journals[0]['choice_scrolls'][0]['state'] == 'dispatch_pending'
    step, = journals[-1]['choice_scrolls']
    assert step['job'] == 28 and step['offset_after'] is None
    controller.post_swipe.assert_called_once()


def test_resume_after_cover_uses_the_recorded_viewport_without_a_new_swipe(monkeypatch):
    from agent.live_decision import hif_choice_scroll as scroll

    image = object()
    monkeypatch.setattr(scroll, '_move_control', lambda _, frame: frame is image)
    history = [{'job': 41, 'state': 'dispatched', 'offset_after': 147}]
    views = scroll.scan_move_viewports(object(), image, 17, capture=None, identify_frame=None, journal=None,
                                       previous=history, target_slot=16)
    assert next(views) == (image, 147, [(16, (80, 951, 118, 118))])


def test_next_prompt_after_close_has_an_independent_grid_and_job(host):
    from agent.live_decision.live_core.rules import NativeRuleSession
    from agent.live_decision.cultivation_maa_exam import CultivationMaaExam

    session = object.__new__(NativeRuleSession)
    session.choice_receipts = []
    session.move_deck = SimpleNamespace(effect='move', physical_slots={0: '22'})
    battle = object.__new__(CultivationMaaExam)
    battle.pending_record = host.pending_record
    battle.native_session = session
    battle.write_pending_record = host.write_pending_record
    battle.log = lambda _: None
    host.quota = None
    menu = replace(MOVE, minimum=1)
    battle.pending_record['pending']['move_cards'] = {'0': '22'}
    first = run(host, menu, observed_slots=(0,))
    battle.record_native_choice(menu, first)
    assert 'choice_progress' not in battle.pending_record['pending']
    battle.choice_closed()
    second = run(host, menu, requested=('a',))
    battle.record_native_choice(menu, second)
    assert [r.slots for r in session.choice_receipts] == [((0, 'b'),), ((1, 'a'),)]
    assert [r.job_id for r in session.choice_receipts] == [102, 104]


def test_mixed_deck_and_grave_keeps_known_instances_without_guessing_unknown_origin():
    from agent.live_decision.idol_road_native import NativeTowerSession

    session = object.__new__(NativeTowerSession)
    session.native = SimpleNamespace(current_turn=1, exam_card_play_count=0, zone=lambda _: ['old-grave'])
    session.choice_receipts = []
    session.unread_formation_cards = 1
    session.rules = SimpleNamespace(master=SimpleNamespace(
        effect=lambda _: {'produceCardSearchId': 'p_card_search-deck_grave'}))
    known = replace(MOVE, source_zones=('Grave', 'Deck'))
    session.pending_choice = lambda *_: known
    action = SimpleNamespace(kind=ActionKind.USE_DRINK)
    session.confirmed_drink = 'start', action
    menu = session.bind_observed_move_cards(SimpleNamespace(snapshot_id='start'), action, {'0': '11', '3': '99'})
    assert menu is known and session.move_deck is None


def test_policy_instance_order_wins_over_grid_order(host, monkeypatch):
    monkeypatch.setattr(choice, '_chinai_targets', lambda *_: (object(), ('a', 'b')))
    menu = replace(MOVE, minimum=2, maximum=2)
    host.quota = 2
    click = host.click

    def one_tap(point, *, purpose):
        if purpose == 'preview-move-choice':
            host.checked += 1
        return click(point, purpose=purpose)

    host.click = one_tap
    receipt = run(host, menu, requested=None)
    assert receipt.slots == ((1, 'a'), (0, 'b'))
    assert [event[1] for event in host.events[:2]] == [choice._center(choice.CHOICE_BOXES[i]) for i in (1, 0)]


def test_one_tap_shrunken_cell_restores_by_reading_marker_without_retapping(host, monkeypatch):
    host.quota = None
    menu = replace(MOVE, minimum=1)
    with pytest.raises(TimeoutError, match='choice-confirm'):
        run(host, menu, confirm=lambda _: None)
    host.pending_record = host.snapshots[-1]
    monkeypatch.setattr(choice, 'hif_choice_grid', Mock(side_effect=ValueError('selected border shrunk')))
    receipt = run(host, menu)
    assert receipt.job_id == 102 and receipt.slots == ((0, 'b'),)
    assert [event[0] for event in host.events] == ['select-move-choice', 'confirm-move-choice']


def test_identical_art_with_distinct_native_growth_or_cost_cannot_be_swapped(host):
    cards = (CardRef('a', '22'), CardRef('b', '22'))
    menu = replace(MOVE, effect_type=30, cards=cards, instance_keys={'a': (1, 3), 'b': (1, 4)})
    assert equivalent_instances(menu) == {}
    with pytest.raises(ValueError, match='ambiguous'):
        run(host, menu, kind=ActionKind.CHOOSE_TARGET)
    assert not host.events
    assert equivalent_instances(replace(menu, instance_keys={'a': (1, 3), 'b': (1, 3)})) == {'22': ['a', 'b']}


def test_same_art_plus_and_double_plus_are_not_interchangeable(host):
    cards = (CardRef('a', '22', True), CardRef('b', '22', True))
    menu = replace(MOVE, cards=cards, forms=(('wire', 1), ('wire', 2)))
    with pytest.raises(ValueError, match='ambiguous'):
        run(host, menu)
    assert not host.events
    assert equivalent_instances(replace(menu, forms=(('wire', 1), ('wire', 1)))) == {'22': ['a', 'b']}


@pytest.mark.parametrize('effect', [21, 30])
def test_copy_in_flight_reuses_preview_then_confirm_receipt(host, effect):
    host.title = 'コピー'
    menu = replace(MOVE, effect_type=effect, effect='copy')
    with pytest.raises(TimeoutError, match='copy-title'):
        run(host, menu, kind=ActionKind.CHOOSE_TARGET, confirm=lambda _: None)
    assert host.events == [('preview-recorded-copy', choice._center(choice.CHOICE_BOXES[0]))]
    host.pending_record = host.snapshots[-1]
    result = run(host, menu, kind=ActionKind.CHOOSE_TARGET)
    host.pending_record = host.snapshots[-1]
    assert run(host, menu, kind=ActionKind.CHOOSE_TARGET) == result
    assert result.job_id == 102 and result.slots == ((0, 'b'),)
    assert [purpose for purpose, _ in host.events] == ['preview-recorded-copy', 'confirm-recorded-copy']


@pytest.mark.parametrize('already_counted', [False, True])
def test_interrupted_preview_consumes_only_remaining_steps(host, already_counted):
    def stop(*args):
        raise TimeoutError('preview-interrupted')

    poll = host.poll
    host.poll = stop
    with pytest.raises(TimeoutError, match='preview-interrupted'):
        run(host)
    host.pending_record = host.snapshots[-1]
    before = host.snapshots[0]['pending']['choice_progress']['steps']['preview-0']
    assert before['job'] is None and before['point'] == list(host.events[0][1])
    assert before['purpose'] == 'preview-move-choice'
    host.checked = int(already_counted)
    host.poll = poll
    click = host.click

    def select(point, *, purpose):
        if purpose == 'select-move-choice':
            host.checked = 1
        return click(point, purpose=purpose)

    host.click = select
    receipt = run(host)
    host.pending_record = host.snapshots[-1]
    assert run(host) == receipt
    assert [purpose for purpose, _ in host.events] == (
        ['preview-move-choice'] + ([] if already_counted else ['select-move-choice']) + ['confirm-move-choice'])
    assert receipt.job_id == 100 + len(host.events)


@pytest.mark.parametrize('result', [None, True, 0, -1, SimpleNamespace(job_id=44, succeeded=False)])
def test_missing_job_stays_pending_and_is_never_sent_twice(host, result):
    host.click = Mock(return_value=result)
    for _ in range(2):
        with pytest.raises(ValueError, match='receipt_missing'):
            run(host)
    host.click.assert_called_once()


@pytest.mark.parametrize('minimum', [0, 1])
def test_nonzero_unbound_count_does_not_toggle_or_confirm(host, minimum):
    host.checked = 1
    with pytest.raises(ValueError, match='quota_mismatch'):
        run(host, replace(MOVE, minimum=minimum))
    assert not host.events


@pytest.mark.parametrize('minimum', [0, 1])
def test_one_selected_on_correct_observed_instance_only_needs_confirm(host, monkeypatch, minimum):
    host.checked = 1
    target = choice.CHOICE_BOXES[0]
    monkeypatch.setattr(choice, '_choice_selected_slot', lambda _, boxes: 0 if boxes == (target,) else None)
    receipt = run(host, replace(MOVE, minimum=minimum))
    assert receipt.slots == ((0, 'b'),) and receipt.job_id == 101
    assert host.events == [('confirm-move-choice', choice._center(CONFIRM))]
    assert set(host.pending_record['pending']['choice_progress']['steps']) == {'confirm'}


def _selected_grid(box):
    image = np.zeros((1280, 720, 3), np.uint8)
    x, y, w, h = box
    image[y+12:y+h-12, x+12:x+w-12] = 220
    for u in (x - 12, x + w + 4):
        for v in (y - 12, y + h + 4):
            image[v:v+8, x-12:x+w+12] = image[y-12:y+h+12, u:u+8] = (0, 140, 255)
    return image


@pytest.mark.parametrize('algorithm', ['uinet-2.1', 'recorded'])
@pytest.mark.parametrize('slot, box', [(0, choice.CHOICE_BOXES[0]), (8, (80, 804, 118, 118)),
                                     (20, (80, 804, 118, 118))])
def test_move_reader_binds_the_selected_title_to_the_exact_cell(host, monkeypatch, algorithm, slot, box):
    from agent.live_decision import idol_road_maa as tower
    from agent.production.vision import deck

    image = _selected_grid(box)
    if slot:
        image[440:476] = 240
    host.algorithm = algorithm
    host.native_rules = SimpleNamespace(cards={FORMS[8]: ['99'], FORMS[9]: ['591']})
    host._move_thumbnail = tower.IdolRoadMaaBattle._move_thumbnail.__get__(host)
    host.card_id = Mock(return_value=None)
    matcher = SimpleNamespace(identify_deck_family=Mock(return_value=None), identify_target=Mock(return_value=None))
    monkeypatch.setattr(maa_host, 'load_formation_thumbnail_matcher', lambda: matcher)
    monkeypatch.setattr(deck, '_plus', lambda _: 1)
    read = tower.IdolRoadMaaBattle.choice_card_id.__get__(host)
    host.ocr = Mock(return_value=[SimpleNamespace(text='アイドル宣言＋', box=(190, 105, 230, 35))])
    assert read(image, box, slot, {'99', '591'}) == '99'
    host.ocr.assert_called_once_with(image, roi=(170, 95, 550, 65))
    host.ocr.reset_mock()
    other = box[0] + 147, *box[1:]
    assert read(image, other, slot + 1, {'99', '591'}) is None
    assert not host.ocr.called
    assert read(image, box, slot, {'591'}) is None
    assert read(image | _selected_grid(other), box, slot, {'99', '591'}) is None
    matcher.identify_deck_family.return_value = FORMS[9][0]
    assert read(image, box, slot, {'99'}) is None


@pytest.mark.parametrize('counted', [False, True])
def test_prechecked_move_no_longer_needs_its_unselected_rim(host, monkeypatch, counted):
    from agent.live_decision import hif_choice_panel as panel

    pixels = _selected_grid(choice.CHOICE_BOXES[0])
    host.checked, host.quota = 1, 1 if counted else None
    monkeypatch.setattr(choice, 'hif_choice_grid', lambda _, **kw: panel.hif_choice_grid(pixels, **kw))
    monkeypatch.setattr(choice, '_choice_selected_slot', lambda _, boxes: panel._choice_selected_slot(pixels, boxes))
    receipt = run(host, replace(MOVE, minimum=1))
    assert receipt.slots == ((0, 'b'),)
    assert host.events == [('confirm-move-choice', choice._center(CONFIRM))]
    assert set(host.pending_record['pending']['choice_progress']['steps']) == {'confirm'}


def test_an_already_marked_single_move_without_a_counter_is_not_toggled(host, monkeypatch):
    host.quota = None
    marker = choice.CHOICE_BOXES[0]
    monkeypatch.setattr(choice, '_choice_selected_slot',
                        lambda _, cells: cells.index(marker) if marker in cells else None)
    receipt = run(host, replace(MOVE, minimum=1))
    assert receipt.slots == ((0, 'b'),)
    assert host.events == [('confirm-move-choice', choice._center(CONFIRM))]


@pytest.mark.parametrize('minimum', [0, 1])
def test_quota_above_rule_maximum_is_a_different_menu(host, minimum):
    host.quota = 2
    with pytest.raises(ValueError, match='quota_mismatch'):
        run(host, replace(MOVE, minimum=minimum))
    assert not host.events


def test_counter_missing_on_one_capture_reobserves_before_acting(host, monkeypatch):
    reads = iter(['1/1', '', '1/1', '1/1'])
    host.ocr = lambda frame, *, roi: [
        SimpleNamespace(text='保留へ移動' if roi[1] == 25 else next(reads), box=(232, 1125, 65, 45))]
    monkeypatch.setattr(choice, '_choice_selected_slot', lambda *_: 0)
    assert run(host, replace(MOVE, minimum=1)).job_id == 101
    assert host.events == [('confirm-move-choice', choice._center(CONFIRM))]


def test_incompatible_counter_appearing_at_confirm_cannot_authorize_a_different_menu(host):
    host.quota = None

    def wrong_panel(_):
        host.quota = 2
        return CONFIRM

    with pytest.raises(ValueError, match='quota_mismatch'):
        run(host, replace(MOVE, minimum=1), confirm=wrong_panel)
    assert [purpose for purpose, _ in host.events] == ['select-move-choice']


@pytest.mark.parametrize('quota', [None, 1])
def test_mandatory_single_keeps_one_selection_tap_with_or_without_counter(host, quota):
    host.quota = quota
    click = host.click

    def toggle(point, *, purpose):
        if purpose == 'select-move-choice':
            host.checked = 1 - host.checked
        return click(point, purpose=purpose)

    host.click = toggle
    receipt = run(host, replace(MOVE, minimum=1), confirm=lambda _: CONFIRM if host.checked else None)
    assert receipt.job_id == 102 and host.checked == 1
    assert [purpose for purpose, _ in host.events] == ['select-move-choice', 'confirm-move-choice']


@pytest.mark.parametrize('effect', [21, 30])
@pytest.mark.parametrize('outcome', ['miss', 'late', 'changed', 'receipt-missing', 'never'])
def test_copy_missed_preview_on_the_ordinary_exam_entry(host, monkeypatch, effect, outcome):
    from itertools import count

    host.title, host.quota, host.algorithm = 'コピー', None, 'uinet-2.1'
    menu = replace(MOVE, minimum=1, effect_type=effect, effect='copy')
    now = count()
    selected = [False]
    monkeypatch.setattr(choice, 'monotonic', lambda: next(now), raising=False)
    monkeypatch.setattr(choice, '_choice_selected_slot', lambda frame, boxes:
                        boxes.index(choice.CHOICE_BOXES[0]) if selected[0] and choice.CHOICE_BOXES[0] in boxes else None)
    monkeypatch.setattr(choice, '_choice_selected_title_rows', lambda *_: [])
    monkeypatch.setattr(choice, 'battle_choice_buttons', lambda _: (None, CONFIRM if selected[0] else None))
    click = host.click

    def deliver(point, *, purpose):
        result = click(point, purpose=purpose)
        if len(host.events) == 2 and outcome == 'receipt-missing':
            return None
        if outcome == 'miss' and len(host.events) == 2:
            selected[0] = True
        if outcome == 'changed':
            host.visible = ('11', '22')
        if outcome == 'late':
            selected[0] = True
        return result

    host.click = deliver
    host.poll = _cell_poll(host)
    if outcome in ('miss', 'late'):
        result = run(host, menu, requested=None, kind=ActionKind.CHOOSE_TARGET)
        assert result.slots == ((0, 'b'),)
        assert result.job_id == (103 if outcome == 'miss' else 102)
        assert [purpose for purpose, _ in host.events].count('confirm-move-choice') == 1
    else:
        for _ in range(2):
            with pytest.raises(ValueError if outcome == 'receipt-missing' else (TimeoutError, ValueError)):
                run(host, menu, requested=None, kind=ActionKind.CHOOSE_TARGET)
        assert len(host.events) == (1 if outcome == 'changed' else 2)
        assert all('confirm' not in purpose for purpose, _ in host.events)


def _missed_move(host, monkeypatch, *, counted):
    host.quota = 1 if counted else None
    host.marked = False
    monkeypatch.setattr(choice, '_choice_selected_title_rows', lambda *_: [])
    monkeypatch.setattr(choice, '_choice_selected_slot', lambda _, boxes:
                        boxes.index(choice.CHOICE_BOXES[0]) if host.marked and choice.CHOICE_BOXES[0] in boxes else None)
    host.poll = _cell_poll(host)


def _cell_poll(host):
    seq = iter(range(100))

    def poll(probe, phase):
        for _ in range(12):
            host.frame_id = f'cell-{next(seq)}'
            if (result := probe(host.image)) is not None:
                return result
        raise TimeoutError(phase)

    return poll


@pytest.mark.parametrize('counted', [False, True])
def test_native_missed_preview_and_tick_keep_each_job_and_one_final_commit(host, monkeypatch, counted):
    _missed_move(host, monkeypatch, counted=counted)
    click = host.click

    def respond(point, *, purpose):
        out = click(point, purpose=purpose)
        if len(host.events) == 2:
            host.marked = True
        if len(host.events) == 4:
            host.checked = 1
        return out

    host.click = respond
    receipt = run(host, confirm=lambda _: CONFIRM if (host.checked if counted else host.marked) else None)
    assert receipt.slots == ((0, 'b'),)
    assert receipt.job_id == (105 if counted else 103)
    assert run(host) == receipt
    assert [name for name, _ in host.events].count('confirm-move-choice') == 1
    steps = host.pending_record['pending']['choice_progress']['steps']
    assert sorted(r['job'] for r in steps.values()) == list(range(101, receipt.job_id + 1))


@pytest.mark.parametrize('counted, limit', [(False, 3), (True, 4)])
def test_native_missed_move_never_exceeds_its_per_cell_limit_on_resume(host, monkeypatch, counted, limit):
    _missed_move(host, monkeypatch, counted=counted)
    for _ in range(2):
        with pytest.raises(ValueError, match='move_selection_unconfirmed'):
            run(host, confirm=lambda _: None)
    assert len(host.events) == limit and not any('confirm' in phase for phase, _ in host.events)


def test_native_move_fading_empty_grid_reobserves_without_posting_a_tap(host, monkeypatch):
    host.image.shape = (1280, 720, 3)
    with monkeypatch.context() as patch:
        def missing(*args, **kwargs):
            raise ValueError('HIF choice target is not visible in its bound slot')
        patch.setattr(choice, 'hif_choice_grid', missing)
        patch.setattr(choice, 'low_move_layout', lambda _: False)
        with pytest.raises(choice.TargetChanged, match='move-grid-loading'):
            run(host)
    assert not host.events and not host.snapshots
    host.checked = 1
    del host.image.shape
    monkeypatch.setattr(choice, '_choice_selected_slot', lambda frame, boxes:
                        boxes.index(choice.CHOICE_BOXES[0]) if choice.CHOICE_BOXES[0] in boxes else None)
    assert run(host).job_id == 101 and len(host.events) == 1


def test_native_move_missing_retry_job_never_accepts_a_later_count_as_its_receipt(host, monkeypatch):
    _missed_move(host, monkeypatch, counted=True)
    click = host.click

    def lost(point, *, purpose):
        result = click(point, purpose=purpose)
        return result if len(host.events) == 1 else None

    host.click = lost
    with pytest.raises(ValueError, match='receipt_missing'):
        run(host, confirm=lambda _: None)
    host.marked, host.checked, host.click = True, 1, click
    with pytest.raises(ValueError, match='receipt_missing'):
        run(host)
    assert len(host.events) == 2


@pytest.mark.parametrize('repeat_source', [False, True])
def test_native_move_reuses_one_fresh_poll_after_the_screen_has_settled(host, monkeypatch, repeat_source):
    from agent.live_decision.live_core import choices

    _missed_move(host, monkeypatch, counted=True)
    now = [0.]
    monkeypatch.setattr(choices, 'monotonic', lambda: now[0])
    checks = []

    def poll(probe, label):
        if repeat_source and label == 'move-choice-selected':
            now[0] += .4
            assert probe(host.image) is None  # No second tap from the dispatch image.
        for _ in range(5):
            now[0] += .4
            checks.append(label)
            host.frame_id = f'frame-{len(checks)}'
            if len(host.events) == 2:
                host.checked = 1
            if (answer := probe(host.image)) is not None:
                return answer
        raise TimeoutError(label)

    host.poll = poll
    receipt = run(host, confirm=lambda _: CONFIRM if host.checked else None)
    assert receipt.job_id == 103
    assert checks.count('move-choice-selected') == 2  # one miss, one accepted
    assert [purpose for purpose, _ in host.events] == ['preview-move-choice'] * 2 + ['confirm-move-choice']


def test_native_move_late_counter_ends_missed_cell_poll_before_retap(host, monkeypatch):
    _missed_move(host, monkeypatch, counted=True)
    poll = host.poll

    def retry(probe, phase):
        if phase == 'move-choice-selected':
            host.frame_id = 'settling'
            assert probe(host.image) is None
            host.checked = 1
        return poll(probe, phase)

    host.poll = retry
    assert run(host, confirm=lambda _: CONFIRM if host.checked else None).job_id == 102
    assert [event[0] for event in host.events] == ['preview-move-choice', 'confirm-move-choice']


def test_native_move_cannot_uncheck_a_cell_after_positive_count_on_prior_run(host, monkeypatch):
    _missed_move(host, monkeypatch, counted=True)
    click = host.click

    def checked(point, *, purpose):
        host.checked = 1
        return click(point, purpose=purpose)

    host.click = checked
    with pytest.raises(TimeoutError, match='move-choice-confirm'):
        run(host, confirm=lambda _: None)
    host.pending_record = host.snapshots[-1]
    host.checked = 0
    host.click = lambda *args, **kwargs: pytest.fail('an already checked cell cannot be tapped again')
    with pytest.raises(TimeoutError, match='move-choice-count'):
        run(host, confirm=lambda _: None)
    assert len(host.events) == 1


@pytest.mark.parametrize('node,label', [
    ('IdolRoadChoiceHeading', '強化'), ('IdolRoadChoiceCommit', '決定'),
    ('IdolRoadChoiceFinish', 'キャンセル'), ('IdolRoadBattleConfirm', 'はい'),
])
@pytest.mark.parametrize('dx', [0, 3, 45, 140])
def test_maa_choice_text_is_bound_to_one_physical_control(node, label, dx):
    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle

    roi = (20, 1100, 680, 150)
    first = (320, 1130, 78, 36)
    rows = [SimpleNamespace(text=label, box=box) for box in (first, (320 + dx, 1130, 78, 36))]
    battle = SimpleNamespace(recognition=Mock(return_value=SimpleNamespace(filtered_results=rows)))
    image = object()
    box = IdolRoadMaaBattle.choice_text(battle, image, node, label, roi)
    assert box == (first if dx <= 3 else None)
    battle.recognition.assert_called_once_with(node, image, dict(
        recognition='OCR', roi=list(roi), expected=f'^(?:{label})$'))


def test_cancel_and_limit_have_distinct_receipts_and_no_external_executor(host, monkeypatch):
    from agent.production.vision import card_move

    result = run(host, requested=())
    assert not result.slots and host.events == [('cancel-move-choice', (140, 1160))]
    # A second prompt belongs to a different, partial confirmation.
    host.pending_record = {'pending': {'move_limit': {'move_job': 110}}}
    pending = host.pending_record['pending']
    host.ocr = lambda *_args, **_kwargs: [SimpleNamespace(text='上限まで 選択せず 実行しますか？')]
    host.choice_text = Mock(return_value=(488, 1150, 64, 34))

    bubble = Mock(return_value=False)
    monkeypatch.setattr(card_move, 'bubble', bubble)
    assert choice.confirm_move_limit(host, host.image, pending)
    assert choice.confirm_move_limit(host, host.image, pending)
    assert pending['move_limit']['move_job'] == 110 and pending['move_limit']['job'] == 102
    assert host.events[1:] == [('confirm-move-limit', (520, 1167))]
    host.choice_text.assert_called_once()
    bubble.assert_called_with(host.image)


@pytest.mark.parametrize('effect, kind', [(11, ActionKind.CHOOSE_TARGET), (156, ActionKind.CHOOSE_TARGET),
                                          (24, ActionKind.FREE_PLAY), (187, ActionKind.PAID_PLAY)])
def test_target_menu_preserves_real_effect_and_strategy_selection(host, effect, kind):
    host.title = {11: '強化', 156: '成長', 24: '発動', 187: '使用'}[effect]
    menu = replace(MOVE, effect_type=effect, effect=f'rule-{effect}', minimum=1)
    receipt = run(host, menu, requested=('a',), kind=kind)
    assert receipt.effect == menu.effect and receipt.slots == ((1, 'a'),)
    assert receipt.owner == 'run' and receipt.job_id == 102


@pytest.mark.parametrize('effect', [11, 156])
@pytest.mark.parametrize('counted', [False, True])
@pytest.mark.parametrize('outcome', ['miss', 'late', 'lost-job', 'swapped', 'no-change'])
def test_edit_rechecks_an_unselected_cell_once_and_keeps_the_real_jobs(
        host, monkeypatch, effect, counted, outcome):
    from agent.production.produce.card_ops import CARD_OP_TIMEOUT
    from agent.live_decision.live_core.receipts import verify_choice_confirmation

    _missed_move(host, monkeypatch, counted=counted)
    host.title = '強化' if effect == 11 else '成長'
    menu = replace(MOVE, effect=host.title, effect_type=effect, maximum=2 if counted else 1)
    if counted:
        host.quota = 2
    tick = iter(range(100))
    monkeypatch.setattr(choice, 'monotonic', lambda: next(tick))
    click = host.click

    def deliver(point, *, purpose):
        result = click(point, purpose=purpose)
        if len(host.events) == 1:
            if outcome == 'swapped':
                host.visible = ('11', '22')
            elif outcome == 'late':
                host.marked, host.checked = True, 1
        if len(host.events) == 2 and outcome == 'lost-job':
            return None
        if len(host.events) == 2 and outcome == 'miss':
            assert choice.monotonic() >= CARD_OP_TIMEOUT
            host.marked, host.checked = True, 1
        return result

    host.click = deliver

    def execute():
        return run(host, menu, kind=ActionKind.CHOOSE_TARGET, confirm=lambda _: CONFIRM if host.marked else None)

    if outcome in ('miss', 'late'):
        receipt = execute()
        verify_choice_confirmation(menu, host.pending_record['pending']['choice_progress'], receipt)
        assert receipt.slots == ((0, 'b'),) and receipt.job_id == (103 if outcome == 'miss' else 102)
        assert execute() == receipt
        assert sum(p == 'confirm-move-choice' for p, _ in host.events) == 1
        return
    for _ in range(2):
        with pytest.raises((TimeoutError, ValueError)):
            execute()
        host.pending_record = host.snapshots[-1]
    assert len(host.events) == (1 if outcome == 'swapped' else 2)
    assert all(p != 'confirm-move-choice' for p, _ in host.events)


@pytest.mark.parametrize('restart', [False, True])
def test_growth_preview_and_missed_check_have_separate_receipts(host, monkeypatch, restart):
    _missed_move(host, monkeypatch, counted=True)
    host.title, host.quota = '成長', 2
    menu = replace(MOVE, effect='grow', effect_type=156, maximum=2)
    tick = iter(range(100))
    monkeypatch.setattr(choice, 'monotonic', lambda: next(tick))
    click, poll = host.click, host.poll

    def interrupt(probe, phase):
        if phase == 'move-choice-count':
            raise TimeoutError('between check and observation')
        return poll(probe, phase)

    def deliver(point, *, purpose):
        result = click(point, purpose=purpose)
        host.marked = True
        if len(host.events) == 3:
            host.checked = 1
        return result

    def execute():
        return run(host, menu, kind=ActionKind.CHOOSE_TARGET, confirm=lambda _: CONFIRM if host.checked else None)

    host.click = deliver
    if restart:
        host.poll = interrupt
        with pytest.raises(TimeoutError, match='between check'):
            execute()
        host.pending_record, host.poll = host.snapshots[-1], poll
    receipt = execute()
    assert receipt.job_id == 104 and receipt.slots == ((0, 'b'),)
    assert [p for p, _ in host.events] == [
        'preview-move-choice', 'select-move-choice', 'select-move-choice', 'confirm-move-choice']
    assert execute() == receipt and len(host.events) == 4


@pytest.mark.parametrize('effect, title', [(11, '強化'), (156, '成長')])
def test_empty_edit_grid_reobserves_without_a_speculative_preview(host, monkeypatch, effect, title):
    host.title = title
    host.image.shape = (1280, 720, 3)
    menu = replace(MOVE, effect_type=effect, effect=title)
    monkeypatch.setattr(choice, 'hif_choice_grid', Mock(side_effect=ValueError('not visible yet')))
    with pytest.raises(choice.TargetChanged):
        run(host, menu, kind=ActionKind.CHOOSE_TARGET)
    assert not host.events and not host.snapshots
