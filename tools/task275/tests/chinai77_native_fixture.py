from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace

import pytest

from agent.route.chinai77 import prepare
from agent.route.chinai77_policy import IDOL, PROFILE, resource_root
from agent.live_decision.hiro_runtime import hiro_runtime_root
from agent.live_decision.idol_road_native import NativeTowerRules
from agent.live_decision.idol_road_runtime import TowerFrame, tower_opening
from agent.live_decision.high_score.contracts import PlanType
from agent.live_decision.high_score.catalog_v2 import compile_drink_catalog, compile_skill_card_catalog
from agent.live_decision.high_score.tower_gnrpa import load_native_tower
from agent.live_decision.high_score.decision_box import open_native_decision_box


@pytest.fixture(scope='module')
def runtime():
    root = resource_root() / 'solver77'
    if not root.is_dir() or not hiro_runtime_root().is_dir():
        pytest.skip('requires the reviewed offline Rule 77 and pinned Hiro runtimes')
    return exam_runtime(prepare(full=True, idol=IDOL, qualifier=PROFILE, finals=PROFILE, settings={}))


def exam_runtime(advisor):
    _, tables = load_native_tower()
    cards = compile_skill_card_catalog(Path('assets/data/skill_cards.csv'), plan_type=PlanType.SENSE,
                                       include_free_card_ids=('1', '3', '13')).cards
    drinks = compile_drink_catalog(Path('assets/data/p_drinks.csv'), plan_type=PlanType.SENSE).drinks
    kernel = SimpleNamespace(cards=cards, drinks=drinks, ruleset_id='chinai77-native-test')
    return advisor, kernel, tables


@pytest.fixture
def campaign(runtime):
    agent = runtime[0]
    with agent.bind({}, None, None):
        yield agent


def _opening(runtime, produce, phase, campaign, *, partial=False, model=None, drinks=(), draw=('5', '3', '7', '1', '13'),
             hand=('1', '7', '13')):
    from agent.production.search.exam_env import audition_row
    from agent.production.bench_bridge.screen import exam_fields

    _, kernel, tables = runtime
    row = audition_row(IDOL, produce, phase, None)
    config = tables.master().battle_config(row['produceExamBattleConfigId'])
    label = ({'mid1': 'qualify-1', 'mid2': 'qualify-2', 'final': 'qualify-3'} if produce == 'produce-007'
             else {'mid1': 'r1', 'final': 'r2'})[phase]
    exam = exam_fields(label, idol=IDOL, plan=2, produce=produce, crit=[config[k] for k in ('vocal', 'dance', 'visual')])
    items = {'pitem_01-3-174-1': None}
    stage = SimpleNamespace(identity=row['produceExamGimmickEffectGroupId'])
    rules = NativeTowerRules(kernel, stage, items=items)
    overview = SimpleNamespace(turns=config['turn'], max_stamina=50, multiplier_permils=(1400, 1800, 1290))
    loadout = SimpleNamespace(idol=SimpleNamespace(plan=PlanType.SENSE, idol_card_id=IDOL), overview=overview)
    frame = TowerFrame('first', overview.turns, 'vocal', 0, 50, 0, hand, drinks, (0, 1, 2))
    deck = frame.hand if partial else frame.hand + draw
    opening = tower_opening(kernel, loadout, frame, deck, item_uses=items, native=True, partial_deck=partial)
    box, session = open_native_decision_box(PROFILE, rules, opening, loadout, [1], item_uses=items,
                                             statuses={}, exam=exam, model=model,
                                             unknown_deck=None if partial else 0)
    assert campaign.battle is box._policy
    return box, session, frame, campaign.details['battle'][f"{produce}/{exam['step']}"]


def _receipt(session, request, action, frame):
    token, = [t for t, a in session.actions.items() if a == action]
    oracle = session.native.clone()
    oracle.step(token)
    oracle.advance()
    if oracle.ended:
        result, _ = session.observe_result(request, action, {'score': oracle.score, 'rank': 1})
        assert result.score == oracle.score
        return None, result, None
    refs = session._cards(oracle, request.state)
    attr = oracle.turn_types[oracle.current_turn - 1]
    shown = replace(frame, frame_id=f'after-{frame.frame_id}', turns=oracle.remain_turn, score=oracle.score,
                    stamina=oracle.stamina, genki=oracle.block, attribute=('vocal', 'dance', 'visual')[attr - 1],
                    hand=tuple(refs[guid].card_id for guid in oracle.zone('hand')),
                    playable=tuple(t[1] for t in oracle.legal_actions() if t[0] == 'play'))
    step = session.observe_frame(request, action, shown, confirmed_card=True)
    assert step is not None
    return step, shown, attr
