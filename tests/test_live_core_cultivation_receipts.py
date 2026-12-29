"""Hajime and NIA through the production observer, master, Rust and decision box.

Fake captures replace the controller. Numeric and card recognitions are supplied
by the fixture. Physical customization badges are read from the current pixels.
"""

import json
from types import SimpleNamespace as Obj
from functools import lru_cache
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from agent.live_decision import idol_road_maa
from agent.live_decision import cultivation_maa_exam as host
from agent.live_decision.live_core import cultivation
from agent.live_decision.hiro_runtime import hiro_module
from agent.live_decision.idol_road_native import NativeTowerRules, TowerCardCatalog
from agent.live_decision.live_core.timing import schedule_scope
from agent.live_decision.idol_road_runtime import TowerFrame, tower_opening
from agent.live_decision.high_score.contracts import PlanType, ActionKind, DeckKnowledge
from agent.live_decision.high_score.decision_box import DecisionBox


@lru_cache
def _catalog(plan, mode):
    return Obj(cards=host._cultivation_card_catalog(plan, mode),
               drinks=host.compile_drink_catalog(host._data('p_drinks.csv'), plan_type=plan).drinks,
               ruleset_id='cultivation-receipts')


def _battle(plan, deck, *, partial=False, drink=False, items=None, statuses=(), nia_mode='produce-004'):
    lesson = plan != PlanType.LOGIC
    mode = 'produce-003' if lesson else nia_mode
    idol = {PlanType.SENSE: 'i_card-jsna-3-020', PlanType.ANOMALY: 'i_card-atbm-3-015',
            PlanType.LOGIC: 'i_card-jsna-3-017'}[plan]
    turns = 6 if lesson else 9
    battle = object.__new__(host.CultivationMaaExam)
    battle.entry = host.CultivationEntry(mode, idol, 45, (550, 684, 1020))
    battle.label = 'hajime-lesson-da-sp' if lesson else 'nia-mid1#audition-2'
    battle.lesson = dict(goal='clear', left=45, parameter=242) if lesson else None
    battle.loadout = Obj(idol=Obj(plan=plan, idol_card_id=idol), exam_type=0 if lesson else 1,
                         overview=Obj(turns=turns, max_stamina=45, multiplier_permils=(1000,) * 3))
    battle.observed_types, battle.timeline = [2], {}
    battle.kernel = _catalog(plan, mode)
    battle.native_rules = rules = NativeTowerRules(battle.kernel, None, items=items or {})
    battle.deck_ids = deck
    battle.sequence = 1
    previous = TowerFrame(battle.frame_id, turns, 'dance', 0, 30 if lesson else 38, 0 if lesson else 20,
                          deck[:3], ((2, '14'),) if drink else (), (0, 1, 2), statuses=statuses)
    before = tower_opening(battle.kernel, battle.loadout, previous, deck, native=True, partial_deck=partial)
    battle.native_session = rules.open(before, battle.loadout, None, battle.observed_types,
                                       item_uses=dict.fromkeys(items or (), 1), statuses=statuses)
    battle.native_session.exam = dict(step=5 if lesson else 'AUDITION_MID1', produce=mode, idol=idol,
                                      lesson=lesson, plan=host.PLAN_CODES[plan.value])
    battle.live_screen = host.TowerScreen(previous, (), None, {})
    battle._live_reads = {}
    battle.algorithm = 'uinet-2.1'
    battle.ocr = lambda *_a, **_kw: []
    battle.read_overlapping_forms = lambda image, screen, *args, **kw: screen
    battle.log = lambda _: None
    battle.click = pytest.fail
    return battle, DecisionBox(battle.native_session, before), previous


def _restore_history(session, prepare):
    from gakumas_exam.native import master_path

    raw = json.loads(session.native.export_json())
    prepare(raw)
    session.native = type(session.native)(master_path(session.rules.master), json.dumps(raw))


def _bind(session, box, previous, slot, kind=ActionKind.PLAY_CARD):
    legal = session.legal_actions(box.request, previous)
    action = next(action for action in legal if action.kind is kind and action.source_slot == slot)
    box.bind_host_action(box.request, action, legal)
    box.mark_dispatched(box.request, action, confirmed=True)
    if kind is ActionKind.USE_DRINK:
        session.confirmed_drink = box.request.snapshot_id, action
    return action


def _capture(battle, hud, *, marked=None):
    image = np.full((1280, 720, 3), 197, dtype=np.uint8)
    stride = 128 if len(hud.hand) > 3 else 216
    left = (720 - 192 - stride * (len(hud.hand) - 1)) // 2
    boxes = tuple((left + slot * stride, 884, 192, 248) for slot in range(len(hud.hand)))
    if marked is not None:
        x = boxes[marked][0]
        image[1041:1094, x + 78:x + 115] = (0, 255, 0)
    battle._capture_image = lambda: image
    return battle.capture(), boxes


def _observe(battle, box, action, previous, hud, **kwargs):
    image, boxes = _capture(battle, hud)
    fresh = host.TowerScreen(replace(hud, frame_id=battle.frame_id), boxes, None, {})
    return battle.observe_native_successor(image, box.request, action, fresh, previous, confirmed=True, **kwargs)


@pytest.mark.parametrize('proof', [-1, -2, (-1, 1)])
def test_course_cost_growth_survives_support_expiry_and_reshuffle(proof):
    # There are two identical appeal cards in the draw pile. Only formation:6
    # carries the cost reduction. The lesson's other boosted draw is unseen.
    # This exact native grade now has a numbered screen ID. Resolve it
    # through the same lookup as the exam and require one unique match.
    player = TowerCardCatalog(_catalog(PlanType.ANOMALY, 'produce-003'))
    opening_card, = player.cards['p_card-03-ido-3_222', 1]
    battle, box, opening = _battle(PlanType.ANOMALY, (opening_card, '376', '13', '745', '1', '368', '1'),
                                  partial=True, statuses=(('full_power', 4),))
    session = battle.native_session
    growth = session.rules.master.get('ProduceCardGrowEffect', 'g_effect-cost_reduce-1')

    def prepare(state):
        state['counters']['fullPowerPointGetSumCount'] = 4
        for card in state['cards']:
            if card['guid'] in ('formation:3', 'formation:6'):
                card['grow_after'] = [growth]

    _restore_history(session, prepare)
    battle._opening_temporary_upgrade_slots = lambda image, fresh: fresh.observation.explicit_upgrade_slots
    battle._confirmed_lesson_copies = Counter({('p_card-03-men-0_015', 0): 2})
    action = _bind(session, box, opening, 0)
    before = session.native.export_json()
    draw = replace(opening, turns=5, stamina=26, hand=('746', '377', '1'), explicit_upgrade_slots=frozenset((0, 1)))
    assert _observe(battle, box, action, opening, draw, confirmed_draw_cost_growth={2: proof}) is None
    step = _observe(battle, box, action, opening, draw, confirmed_draw_cost_growth={2: proof})
    assert session.native.export_json() == before
    if proof == -2:
        assert step is None and box.pending_action == action
        return
    assert step
    box.observe_transition(box.request.state, action, step)
    first, learned, last = session.native.zone('hand')
    assert (first, last) == ('formation:3', 'formation:6')
    assert learned.startswith('gen-') and len(session.native.cards_info()) == 8
    assert [session.native.card_info(guid)[1] for guid in (first, learned)] == [1, 1]
    assert box.request.state.deck.knowledge is DeckKnowledge.UNKNOWN
    assert session.native.zone('lost') == [action.card_instance_id]
    previous = battle.live_screen.observation
    skip = _bind(session, box, previous, None, ActionKind.END_TURN)
    # The next frame after the manual end has a new row. Neither temporary
    # upgrade may be turned into another permanent card during the reshuffle.
    next_hud = replace(previous, hand=('1', '368', '13'), turns=4, stamina=28, attribute='vocal',
                       explicit_upgrade_slots=frozenset())
    next_step = _observe(battle, box, skip, previous, next_hud)
    assert next_step
    box.observe_transition(box.request.state, skip, next_step)
    cards = {row['guid']: row for row in json.loads(session.native.export_json())['cards']}
    assert len(cards) == 8 and box.request.state.deck.conservation_valid
    assert {first, learned, last} <= set(session.native.zone('deck'))
    assert [session.native.card_info(guid)[1] for guid in (first, learned)] == [0, 0]
    assert all(not cards[g]['support_upgrades'] for g in (first, learned))
    assert {g for g, row in cards.items() if row['grow_after']} == {first, last}
    for guid in (first, last):
        assert cards[guid]['grow_after'][0]['id'] == growth['id']
        assert session._ordinary_draw_cost_growth(session.native, cards[guid]) == -1
    assert session.native.exam_card_play_count == 1


def test_lesson_item_draws_a_different_copy_and_spends_its_charge_once():
    item = 'pitem_01-3-163-0'
    battle, box, opening = _battle(PlanType.SENSE, ('13', '1', '3', '13', '7', '8'),
                                  items={'gift': item}, statuses=(('concentration', 13),))
    session = battle.native_session
    action = _bind(session, box, opening, 0)

    def charges():
        effects = json.loads(session.native.export_json())['status']['effects']
        return [row['trig']['limit_count'] for row in effects
                if row.get('trig') and row['trig']['source'].get('item') == item]

    after = replace(opening, hand=('1', '3', '13'), genki=6)
    step = _observe(battle, box, action, opening, after)
    assert step and charges() == [1]
    previous = box.request.state
    box.observe_transition(previous, action, step)
    assert charges() == [0] and session.native.zone('hand') == ['formation:1', 'formation:2', 'formation:3']
    assert session.native.zone('lost') == [action.card_instance_id] and session.native.remaining_actions == 1
    with pytest.raises(ValueError):
        box.observe_transition(previous, action, step)
    assert charges() == [0] and box.request.state.deck.conservation_valid


def test_nia_actual_extra_turn_consumes_buff_without_inventing_next_attribute():
    battle, box, opening = _battle(PlanType.LOGIC, ('13', '1', '170', '521', '521', '1'),
                                  statuses=(('good_impression_turns', 6),))
    session = battle.native_session
    battle.native_rules.public_turn_types = ('Da',) + (None,) * 8
    battle.timeline[1] = host.TowerTurnHint(1, 'dance')
    action = _bind(session, box, opening, 2)
    assert session.native.card_info(action.card_instance_id)[0] == 'p_card-02-men-3_002'
    after = replace(opening, hand=('13', '1'), turns=10, playable=(0, 1), statuses=(('good_impression_turns', 4),))
    step = _observe(battle, box, action, opening, after)
    assert step and session.native.review == 6
    box.observe_transition(box.request.state, action, step)
    assert (session.native.review, session.native.remain_turn, session.native.current_turn) == (4, 10, 1)
    assert session.native.zone('lost') == [action.card_instance_id]
    assert battle.loadout.public_turn_types == ('Da',) + (None,) * 9


def _read_board(monkeypatch, battle, hud, *, marked=None):
    image, boxes = _capture(battle, hud, marked=marked)
    battle.target = lambda *args: (621, 739, 85, 85)
    battle.recognition = lambda *args: True
    battle.hand_boxes = lambda _: (boxes, tuple(range(len(boxes))))
    battle.read_exam_position = lambda frame: (hud.attribute, hud.score)
    battle.remaining_turns = lambda frame: hud.turns
    battle.read_stamina = lambda frame: hud.stamina
    battle.read_genki = lambda frame: hud.genki
    battle.card_id = lambda frame, box, slot, **kwargs: hud.hand[slot]
    battle.live_hand_titles = lambda frame, boxes: ({}, (), {})
    battle.read_live_hand_form = lambda frame, box, slot, card, title: card
    battle.estimate_occluded_upgrades = lambda frame, boxes, cards, count: (cards, frozenset())
    battle.numbers = lambda *args, **kwargs: None
    battle.read_live_drinks = lambda *args: {}
    monkeypatch.setattr(idol_road_maa, 'read_tower_status_values', lambda image, read: dict(hud.statuses))
    monkeypatch.setattr(idol_road_maa, 'read_hiro_statuses', lambda *a, **kw: ())
    fresh = battle.observe_live(image)
    assert fresh.hud.frame_id == fresh.observation.frame_id == battle.frame_id
    assert fresh.observation.hand == hud.hand
    return image, fresh


@pytest.mark.parametrize('marked,expected', [(True, 'formation:3'), (False, 'formation:4')])
def test_nia_same_face_draw_uses_the_badge_of_the_new_frame(monkeypatch, marked, expected):
    battle, box, before = _battle(PlanType.LOGIC, ('13', '1', '757', '521', '521', '1'))
    session = battle.native_session
    wire = 'p_card-02-men-3_040'
    branch = session.rules.master.card(wire, 1)['produceCardCustomizeIds'][0]
    assert session.rules._opening_customization(wire, 1, {branch: 1}) == {branch: 1}

    def prepare(state):
        custom = next(row for row in state['cards'] if row['guid'] == 'formation:3')
        custom['custom_override'] = [[branch, 1]]

    _restore_history(session, prepare)
    action = _bind(session, box, before, 2)
    old = session.native.export_json()
    after = replace(before, hand=('13', '1', '521'), score=16, stamina=37)
    old_image, old_hand = _read_board(monkeypatch, battle, after, marked=None if marked else 2)
    image, hand = _read_board(monkeypatch, battle, after, marked=2 if marked else None)
    assert battle.observe_native_successor(old_image, box.request, action, old_hand, before, confirmed=True) is None
    assert session.native.export_json() == old and session.candidate is None
    step = battle.observe_native_successor(image, box.request, action, hand, before, confirmed=True)
    assert step and session.native.export_json() == old
    box.observe_transition(box.request.state, action, step)
    assert session.native.zone('hand') == ['formation:0', 'formation:1', expected]
    assert session.native.zone('lost') == [action.card_instance_id]
    assert len(session.native.cards_info()) == 6 and box.request.state.deck.conservation_valid
    cards = {row['guid']: row for row in json.loads(session.native.export_json())['cards']}
    assert cards['formation:3']['custom_override'] == [[branch, 1]]
    assert not cards['formation:4']['custom_override']


@pytest.mark.parametrize('fault', [None, 'old-image', 'old-frame', 'both-old', 'unresolved-customization'])
def test_nia_drink_learns_only_newly_visible_forms_from_the_matching_frame(monkeypatch, fault):
    battle, box, before = _battle(PlanType.LOGIC, ('13', '1', '757', '11', '1', '13'), partial=True, drink=True)
    session = battle.native_session
    action = _bind(session, box, before, 2, ActionKind.USE_DRINK)
    old = session.native.export_json()
    shown = replace(before, hand=(*before.hand, '3', '521'), stamina=36, drinks=())
    earlier, prior = _read_board(monkeypatch, battle, shown)
    image, fresh = _read_board(monkeypatch, battle, shown, marked=4 if fault == 'unresolved-customization' else None)
    if fault in ('old-image', 'both-old'):
        image = earlier
    if fault in ('old-frame', 'both-old'):
        fresh = prior
    step = battle.observe_native_successor(image, box.request, action, fresh, before, confirmed=True)
    assert session.native.export_json() == old
    if fault:
        assert step is None and session.candidate is None
        assert box.pending_action == action and session.native.drinks == [session.rules.drink_forms['14']]
        assert battle.live_screen.observation is before
        return
    assert step
    box.observe_transition(box.request.state, action, step)
    deck = box.request.state.deck
    assert deck.conservation_valid and deck.knowledge is DeckKnowledge.UNKNOWN
    assert not session.native.drinks and not box.request.drink_slots
    assert tuple(card.card_id for card in deck.hand) == shown.hand
    assert session.native.zone('hand')[:3] == ['formation:0', 'formation:1', 'formation:2']
    assert all(guid.startswith('gen-') for guid in session.native.zone('hand')[3:])
    assert len(deck.all_cards) == 8 and deck.known_top_count == 0
    assert battle.live_screen.hud.frame_id == box.request.snapshot_id


@pytest.mark.parametrize('mode', ['produce-004', 'produce-005'])
@pytest.mark.parametrize('draw_pile,hand,accept', [
    (('11', '1', '13'), ('13', '1', '757', '3'), False),
    (('11', '1', '13'), ('13', '1', '3'), False),
    (('11', '1', '13'), ('13', '1', '3', '11', '521'), False),
    (('11',), ('13', '1', '757', '3', '521'), True),
    ((), ('13', '1', '757', '3', '521'), True),
])
def test_nia_partial_drink_preserves_the_native_hand_and_minimum_draw(monkeypatch, mode, draw_pile, hand, accept):
    battle, box, before = _battle(PlanType.LOGIC, ('13', '1', '757', *draw_pile),
                                  partial=True, drink=True, nia_mode=mode)
    session = battle.native_session
    action = _bind(session, box, before, 2, ActionKind.USE_DRINK)
    old = session.native.export_json()
    image, fresh = _read_board(monkeypatch, battle, replace(before, hand=hand, stamina=36, drinks=()))
    trial = session._fork(box.request, action, fresh.observation)
    retained = session.native.zone('hand')
    assert trial.zone('hand')[:3] == retained
    assert len(trial.zone('hand')) == 3 + min(len(draw_pile), 2)
    step = battle.observe_native_successor(image, box.request, action, fresh, before, confirmed=True)
    assert session.native.export_json() == old
    if not accept:
        assert step is None and session.candidate is None and box.pending_action == action
        return
    assert step
    box.observe_transition(box.request.state, action, step)
    assert session.native.zone('hand')[:3] == retained
    assert tuple(ref.card_id for ref in box.request.state.deck.hand) == hand
    assert box.request.state.deck.conservation_valid and not session.native.drinks


def _customize_521(session, index, *, counts=False):
    wire = 'p_card-02-men-3_040'
    branches = session.rules.master.card(wire, 1)['produceCardCustomizeIds']
    branch = branches[0]
    assert session.rules._opening_customization(wire, 1, {branch: 1}) == {branch: 1}

    def prepare(state):
        custom = next(row for row in state['cards'] if row['guid'] == f'formation:{index}')
        if counts:
            custom['customize_counts'] = [1] + [0] * (len(branches) - 1)
        else:
            custom['custom_override'] = [[branch, 1]]

    _restore_history(session, prepare)
    return branch


@pytest.mark.parametrize('mode', ['produce-004', 'produce-005'])
@pytest.mark.parametrize('known,custom,draw', [
    (0, False, ('3', '521')),       # the old hand already has this face
    (0, True, ('3', '521')),        # its customization cannot move to the new copy
    (3, False, ('3', '521')),       # one ordinary copy in the pile
    (3, False, ('1', '521')),       # all faces known, no partial-deck fallback
    (3, False, ('521', '521')),     # one ordinary and one newly learned copy
])
def test_nia_partial_drink_cannot_reuse_a_face_as_a_customization_receipt(monkeypatch, mode, known, custom, draw):
    deck = ['13', '1', '757', '11', '1', '13']
    deck[known] = '521'
    battle, box, before = _battle(PlanType.LOGIC, tuple(deck), partial=True, drink=True, nia_mode=mode)
    session = battle.native_session
    if custom:
        _customize_521(session, known)
    action = _bind(session, box, before, 2, ActionKind.USE_DRINK)
    old = session.native.export_json()
    battle._restored_exam_box = box
    pending = dict(confirmed=True, job=71)
    shown = replace(before, hand=(*before.hand, *draw), stamina=36, drinks=())
    image, fresh = _read_board(monkeypatch, battle, shown, marked=4)
    with pytest.raises(ValueError, match='71 已派发'):
        battle.observe_dispatched_exam_action(image, fresh, before, pending)
    assert session.native.export_json() == old and session.candidate is None
    assert box.pending_action == action and session.confirmed_drink == (before.frame_id, action)
    assert battle.live_screen.observation is before
    # A new capture can settle this same successful job. No second drink tap.
    image, fresh = _read_board(monkeypatch, battle, shown, marked=0 if custom else None)
    battle.observe_dispatched_exam_action(image, fresh, before, pending)
    assert not session.native.drinks and box.pending_action is None
    assert box.request.state.deck.conservation_valid and box.request.state.deck.knowledge is DeckKnowledge.UNKNOWN
    assert session.native.zone('hand')[:3] == ['formation:0', 'formation:1', 'formation:2']
    assert not hasattr(session, 'draw_customization_badge')


@pytest.mark.parametrize('mode', ['produce-004', 'produce-005'])
@pytest.mark.parametrize('marked,counts', [(3, False), (4, False), (4, True), (None, False), ('unknown', False)])
def test_nia_partial_drink_binds_known_and_new_copies_to_their_own_slots(monkeypatch, mode, marked, counts):
    battle, box, before = _battle(PlanType.LOGIC, ('13', '1', '757', '521', '1', '13'),
                                  partial=True, drink=True, nia_mode=mode)
    session = battle.native_session
    if counts:
        session.unread_formation_cards = 1
    branch = _customize_521(session, 3, counts=counts)
    action = _bind(session, box, before, 2, ActionKind.USE_DRINK)
    old = session.native.export_json()
    shown = replace(before, hand=(*before.hand, '521', '521'), stamina=36, drinks=())
    image, fresh = _read_board(monkeypatch, battle, shown, marked=None if marked == 'unknown' else marked)
    if marked == 'unknown':
        fresh = replace(fresh, boxes=())
    step = battle.observe_native_successor(image, box.request, action, fresh, before, confirmed=True)
    assert session.native.export_json() == old
    if marked is None:
        assert step is None and session.candidate is None and box.pending_action == action
        return
    assert step
    box.observe_transition(box.request.state, action, step)
    slot = 3 if marked == 'unknown' else marked
    hand = session.native.zone('hand')
    assert hand[slot] == 'formation:3' and hand[7 - slot].startswith('gen-')
    assert dict(box.request.card_slots)[hand[slot]] == slot
    assert [c.instance_id for c in box.request.state.deck.hand] == hand
    cards = {row['guid']: row for row in json.loads(session.native.export_json())['cards']}
    assert len(cards) == 7 and box.request.state.deck.conservation_valid
    assert not cards[hand[7 - slot]]['custom_override'] and not any(cards[hand[7 - slot]]['customize_counts'])
    if counts:
        assert cards[hand[slot]]['customize_counts'][0] == 1
        assert session.unread_formation_cards == 0
        assert box.request.state.deck.knowledge is DeckKnowledge.KNOWN_COMPOSITION
    else:
        assert cards[hand[slot]]['custom_override'] == [[branch, 1]]
        assert session.unread_formation_cards is None


@pytest.mark.parametrize('wrong', [None, 'stage', 'row', 'tower', '選抜', '選拔', 'return-turn', 'return-score'])
def test_hajime_opening_schedule_belongs_to_the_bound_exam_and_returned_hud(monkeypatch, wrong):
    schedule = hiro_module('exec.schedule_probe')
    ocr = hiro_module('vision.ocr')
    battle = object.__new__(host.CultivationMaaExam)
    battle.entry = host.CultivationEntry('produce-002', 'i_card-jsna-3-020', 45,
                                         (550, 684, 1020), round_key='mid1')
    battle.label = 'hajime-mid1'
    battle.session = Obj(state=Obj(sources={}, seq=7, exam_session=Obj(panel=None), exam={}))
    battle.timeline = {}
    battle.log = lambda _: None
    panel = np.full((1280, 720, 3), 250, dtype=np.uint8)
    first, returned = object(), object()
    battle.capture = iter([returned]).__next__
    battle.current_audition_multiplier = lambda _: 2200
    battle.opening_skip_visible = lambda image: image is returned
    battle._audition_attribute = lambda image: 'dance'
    battle.remaining_turns = lambda image: 8 if wrong == 'return-turn' and image is returned else 9
    battle.read_exam_position = lambda image: ('dance', int(wrong == 'return-score' and image is returned))
    battle.read_lesson_goal = pytest.fail
    bound = []
    battle.configure_resources = lambda *args: bound.append(args)
    condition = '3位以上またはスコア1700以上で中間試験突破'
    if wrong == 'stage':
        condition = '3位以上で最終試験突破'
    if wrong == 'tower':
        condition = '1位以上でアイドルへの道第20階突破'
    if wrong in ('選抜', '選拔'):
        condition = f'16位以上で{wrong}試験3突破'
        assert schedule.exam_from_panel('qualify-2', {'pass_text': condition}) == 'qualify-3'
    cells = [('現在1ターン目', 165, 143), (condition, 240, 189),
             ('210%', 160, 250), ('220%', 365, 250), ('230%', 550, 250),
             ('現在のターン', 120, 380), ('ボーカル' if wrong == 'row' else 'ダンス', 390, 380),
             ('1ターン後', 130, 580), ('ボーカル', 375, 580), ('×', *schedule.CLOSE_X)]
    rows = [ocr.Text(text, ocr.Box(x-10, y-8, x+10, y+8)) for text, x, y in cells]

    def probe(image, *, read_panel, exam, total_turns, **kwargs):
        assert image is first and exam == battle.label and total_turns == 9
        return dict(opened=True, closed=True, panel=read_panel(panel))

    monkeypatch.setattr(ocr, 'screen_texts', lambda *_a, **_kw: rows)
    monkeypatch.setattr(schedule, 'probe', probe)
    monkeypatch.setattr(schedule, 'enabled', lambda: True)
    with schedule_scope():
        if wrong:
            with pytest.raises(ValueError, match='opening_schedule_unverified'):
                battle.bind_opening(first)
            assert not bound and not battle.session.state.exam and not battle.timeline
            return
        exam = battle.bind_opening(first)
        assert exam['step'] == 'AUDITION_MID1' and exam['produce'] == 'produce-002'
        assert bound[0][:4] == (returned, PlanType.SENSE, 9, (2100, 2200, 2300))
        assert battle.timeline[1].attribute == 'dance' and battle.timeline[2].attribute == 'vocal'
        assert battle.session.state.exam['pass_line'] == dict(rank=3, score=1700, stage=condition)
        assert battle.opening_panel['current_turn'] == 1


@pytest.mark.parametrize('background,primary,lesson,expected,reads', [
    (119, None, 6, True, 2), (133, None, 3, True, 2), (242, None, 6, False, 0),
    (119, 0, 6, False, 1), (119, 3, None, True, 1), (119, None, None, False, 2),
])
def test_active_lesson_countdown_uses_its_own_crop_on_a_missed_audition_digit(
        monkeypatch, background, primary, lesson, expected, reads):
    # Archived Da SP and HARD frames have dark countdowns with an unread
    # narrower audition crop. NEXT has a bright white label in that area.
    calls = []

    def read(image, field, **kwargs):
        calls.append(field)
        return primary if 'primary' in kwargs else lesson

    monkeypatch.setattr(cultivation, 'lesson_digit', read)
    image = np.full((1280, 720, 3), background, dtype=np.uint8)
    assert cultivation.lesson_hud_visible(image) is expected
    assert calls == ['BoxRemainingTurns'] * reads
