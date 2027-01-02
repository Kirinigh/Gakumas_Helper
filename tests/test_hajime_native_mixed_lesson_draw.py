"""Conserve tracked cards and observed support grades in a partial lesson deck."""

import json
from types import SimpleNamespace
from collections import Counter
from dataclasses import replace

import pytest

from agent.production.paths import root as rule_root
from agent.live_decision.idol_road_maa import read_exam_card_catalog
from agent.live_decision.idol_road_native import NativeTowerRules
from agent.live_decision.idol_road_runtime import TowerFrame, tower_opening
from agent.live_decision.high_score.contracts import PlanType, ActionKind
from agent.live_decision.high_score.decision_box import DecisionBox

HUSTLE = ('p_card-03-act-1_043', 0)
IMAGE = ('p_card-03-men-0_015', 0)


@pytest.fixture(scope='module')
def rules():
    if not rule_root().is_dir():
        pytest.skip('requires the pinned Hiro runtime')
    kernel = SimpleNamespace(cards=read_exam_card_catalog(PlanType.ANOMALY, native=True), drinks={},
                             ruleset_id='hajime-mixed-draw')
    return NativeTowerRules(kernel, None, items={})


@pytest.mark.parametrize('case', ['all-evidence', 'already-base', 'missing-opening-proof', 'wrong-opening-proof',
                                 'insufficient-copies', 'two-tracked-candidates', 'unconfirmed',
                                 'estimated', 'wrong-stamina', 'gauge-confirmed', 'gauge-stale', 'gauge-wrong',
                                 'gauge-impossible-cumulative', 'unproved-tracked-copy', 'proved-tracked-copy',
                                 'cost-reduced', 'cost-unmatched', 'cost-ambiguous'])
def test_confirmed_mixed_lesson_draw_commits_only_proven_cards_and_effects(rules, case):
    plan, idol = PlanType.ANOMALY, 'i_card-atbm-3-015'
    loadout = SimpleNamespace(idol=SimpleNamespace(plan=plan, idol_card_id=idol), exam_type=0,
        overview=SimpleNamespace(turns=6, max_stamina=40, multiplier_permils=(1000,) * 3))
    other = '745' if case in ('unproved-tracked-copy', 'proved-tracked-copy') else '13'
    # The same upgraded form has a numeric screen ID in the expanded card table.
    opening_card, = rules.cards['p_card-03-ido-3_222', 1]
    hand = (opening_card, '376', other)
    known_draw = ('745' if case == 'already-base' else '746', '1', '368')
    if case == 'two-tracked-candidates':
        known_draw += ('745',)
    if case.startswith('cost-'):
        known_draw += ('1',)
    before = TowerFrame('before', 6, 'dance', 0, 30, 0, hand, (), (0, 1, 2), statuses=(('full_power', 4),))
    opening = tower_opening(rules.kernel, loadout, before, (*hand, *known_draw), native=True, partial_deck=True)
    session = rules.open(opening, loadout, None, [2], item_uses={}, statuses=before.statuses)
    session.exam = {'produce': 'produce-003', 'idol': idol, 'plan': 4, 'step': 5, 'lesson': True}
    session.unread_formation_cards = None
    costs = None
    if case.startswith('cost-'):
        from gakumas_exam.master import E
        from gakumas_exam.native import master_path

        # Of two otherwise identical copies only the second has a reduced cost.
        state = json.loads(session.native.export_json())
        for row in state['cards']:
            if row['guid'] == 'formation:6' or case == 'cost-ambiguous' and row['guid'] == 'formation:4':
                row['grow_after'] = [dict(effectType=E('ProduceCardGrowEffectType')['CostReduce'], value=1)]
        session.native = type(session.native)(master_path(rules.master), json.dumps(state))
        costs = {2: -2 if case == 'cost-unmatched' else -1}
    if case.startswith('gauge-') and case != 'gauge-impossible-cumulative':
        from gakumas_exam.native import master_path

        # Five points were gained before the saved frame, and one was already spent.
        state = json.loads(session.native.export_json())
        state['counters']['fullPowerPointGetSumCount'] = 5
        session.native = type(session.native)(master_path(rules.master), json.dumps(state))
    prior_hand = tuple(session.native.zone('hand'))
    prior_deck = tuple(session.native.zone('deck'))
    legal = session.legal_actions(opening, before)
    action = next(act for act in legal if act.kind is ActionKind.PLAY_CARD and act.source_slot == 0)
    box = DecisionBox(session, opening)
    box.bind_host_action(opening, action, legal)
    committed = session.native.export_json()

    post = replace(before, frame_id='after', turns=5, stamina=26, hand=('746', '377', '1'),
                   explicit_upgrade_slots=frozenset((0, 1)))
    proof = {'formation:3': HUSTLE}
    if case in ('missing-opening-proof', 'already-base'):
        proof = None
    elif case == 'wrong-opening-proof':
        proof = {'formation:4': HUSTLE}
    counts = Counter({IMAGE: 1 if case == 'insufficient-copies' else 2})
    if case == 'proved-tracked-copy':
        counts[HUSTLE] = 1
    if case == 'estimated':
        post = replace(post, estimated_upgrade_slots=frozenset((1,)))
    if case == 'wrong-stamina':
        post = replace(post, stamina=27)
    gauge = None
    if case.startswith('gauge-'):
        post = replace(post, statuses=(('full_power', 5),))
        gauge = ('stale' if case == 'gauge-stale' else post.frame_id, 6 if case == 'gauge-wrong' else 5)
    played = session.observe_frame(opening, action, post, previous_frame=before, confirmed_card=case != 'unconfirmed',
                                  confirmed_draw_copies=counts, confirmed_support_draw=frozenset((0, 1)),
                                  confirmed_opening_bases=proof, confirmed_full_power=gauge,
                                  confirmed_draw_cost_growth=costs)
    assert session.native.export_json() == committed
    if case not in ('all-evidence', 'already-base', 'gauge-confirmed', 'proved-tracked-copy', 'cost-reduced'):
        assert played is None and session.candidate is None
        return

    assert played is not None
    box.observe_transition(opening.state, action, played)
    first, second, third = session.native.zone('hand')
    assert (first, third) == ('formation:3', 'formation:6' if case == 'cost-reduced' else 'formation:4')
    assert second not in {*prior_hand, *prior_deck}
    assert session.native.zone('deck') == [guid for guid in prior_deck if guid not in (first, third)]
    assert session.native.zone('grave') == list(prior_hand[1:])
    assert session.native.zone('lost') == [prior_hand[0]]
    resolved = json.loads(session.native.export_json())
    cards = {row['guid']: row for row in resolved['cards']}
    for guid in (first, second):
        assert cards[guid]['base_upgrade'] == 0
        assert len(cards[guid]['support_upgrades']) == 1
    assert box.request.state.full_power == (5 if gauge else 4)
    assert session.observed_delta == ({'full_power': 1} if gauge else {})
    if case == 'gauge-confirmed':
        assert resolved['counters']['fullPowerPointGetSumCount'] == 5
