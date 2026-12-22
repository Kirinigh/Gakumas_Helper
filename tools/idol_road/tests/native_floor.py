"""Synthetic tower stage and immutable action receipts for offline simulations."""

from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace

from agent.live_decision.idol_road_native import NativeTowerRules
from agent.live_decision.idol_road_runtime import TowerFrame, tower_opening
from agent.live_decision.high_score.contracts import PlanType
from agent.live_decision.idol_road_card_rules import tower_stage_rules, tower_card_definitions
from agent.live_decision.high_score.catalog_v2 import compile_skill_card_catalog
from agent.live_decision.high_score.decision_box import DecisionBox


def make_floor(variant, model, *, layer=16, deck=('13', '13', '1', '1', '13', '11', '13', '1'),
               extra_items=(), extra_free=(), profile=None, drinks=(), hand_size=3):
    path = Path('assets/data/skill_cards.csv')
    cards = compile_skill_card_catalog(path, plan_type=PlanType.LOGIC, include_free_card_ids=('1', '13', *extra_free)).cards
    definitions = tower_card_definitions()
    cards = cards | {cid: definitions[cid] for cid in deck if cid not in cards}
    kernel = SimpleNamespace(cards=cards, drinks={}, ruleset_id='native-tower-test')
    stage = tower_stage_rules(layer, f'p_exam_gimmick-tower_001-exam_review-{variant:04}-stage_{layer:03d}')
    items = {item['id']: item['name'] for item in stage.fixed_items} | dict.fromkeys(extra_items)
    rules = NativeTowerRules(kernel, stage, items=items)
    loadout = SimpleNamespace(idol=SimpleNamespace(plan=PlanType.LOGIC, idol_card_id='i_card-jsna-3-017'),
        overview=SimpleNamespace(turns=18, max_stamina=57, multiplier_permils=(1000, 1000, 1000)))
    frame = TowerFrame('open', 18, 'vocal', 0, 57, 0, deck[:hand_size], drinks, tuple(range(hand_size)))
    uses = dict.fromkeys(items)
    opening = tower_opening(kernel, loadout, frame, deck, item_uses=uses, native=True)
    if profile is not None:
        from agent.live_decision.high_score.decision_box import open_native_decision_box

        box, session = open_native_decision_box(profile, rules, opening, loadout, [1], item_uses=uses, statuses={})
        return session, box, frame
    session = rules.open(opening, loadout, model, [1], item_uses=uses)
    return session, DecisionBox(session, opening), frame


def synthetic_receipt(session, box, frame, *, predicate=None, arrange_draws=None, displayed=None, confirmed=False):
    before = box.request
    legal = session.legal_actions(before, frame)
    if predicate:
        session.model.token = next(token for token, action in session.actions.items() if predicate(action))
    old = session.native.export_json()
    action = box.choose(before, legal)
    assert session.native.export_json() == old
    token, = [token for token, choice in session.actions.items() if choice == action]
    oracle = session.native.clone()
    if arrange_draws:
        arrange_draws(oracle)
    oracle.step(token)
    oracle.advance()
    assert session.native.export_json() == old
    if oracle.ended:
        return None, oracle
    refs = session._cards(oracle, before.state)
    types = oracle.turn_types
    index = oracle.current_turn - 1
    if index >= len(types):
        oracle.turn_types = types + [types[-1]] * (index + 1 - len(types))
    shown = replace(frame, frame_id=f'feedback:{before.snapshot_id}', turns=oracle.remain_turn,
                    score=oracle.score, stamina=oracle.stamina, genki=oracle.block,
                    attribute=('vocal', 'dance', 'visual')[oracle.turn_types[oracle.current_turn - 1] - 1],
                    hand=tuple(refs[guid].card_id for guid in oracle.zone('hand')),
                    statuses=(('good_impression_turns', oracle.review), ('motivation', oracle.aggressive)),
                    playable=tuple(t[1] for t in oracle.legal_actions() if t[0] == 'play'))
    if callable(displayed):
        displayed = displayed(shown)
    if displayed:
        shown = replace(shown, **displayed)
    if confirmed:
        assert session.observe_frame(before, action, shown) is None
        step = session.observe_frame(before, action, shown, confirmed_card=True)
    else:
        step = session.observe_frame(before, action, shown)
    assert step is not None
    assert session.native.export_json() == old
    box.observe_transition(before.state, action, step)
    if not (arrange_draws or displayed):
        assert session.native.export_json() == oracle.export_json()
    if session.native.current_turn > len(session.observed_types):
        session.observed_types.append(('vocal', 'dance', 'visual').index(shown.attribute) + 1)
    return shown, oracle
