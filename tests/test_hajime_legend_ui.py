"""Legend uses the existing cultivation task and Hiro's full opening route."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
def test_legend_selects_hiros_full_route_from_the_start_cultivation_task(variant):
    base = load('assets/tasks/produce.json')
    selected = load(f'assets/tasks/{variant}.json')
    options = base['option'] | selected['option']
    task = selected['task'][0]
    assert task['entry'] == 'Produce'
    assert '培育难度' in task['option']

    modes = options['培育难度']
    assert modes['default_case'] == '初'
    legend = next(case for case in modes['cases'] if case['name'] == '初 LEGEND')
    overrides = legend['pipeline_override']
    assert overrides['ProduceCultivationScenarioSettings']['attach']['produce'] == 'produce-006'
    assert overrides['LocalDataConfigureProduce']['next'] == ['ProduceHiroCampaignEntry']
    assert overrides['ProduceHiroStartSettings']['attach']['mode'] == 'new'
    assert {'HIF 编成方式', '初 LEGEND 出牌策略'} <= set(legend['option'])
    assert {'Hiro 开局方式', 'Hiro 从主页开始', '初／NIA 出牌策略', '跳过准备阶段'}.isdisjoint(legend['option'])

    from agent.live_decision.high_score.policy_factory import policy_options

    extra = {'gkh-policy-' + key: key for key, spec in policy_options() if spec.label and 'legend' in spec.modes}
    battle = options['初 LEGEND 出牌策略']
    assert battle['default_case'] == '游戏推荐'
    assert {
        case['name']: case['pipeline_override']['ProduceCultivationBattleSettings']['attach']['algorithm']
        for case in battle['cases']
    } == {'游戏推荐': 'recommended', 'UINet 2.1': 'uinet-2.1', **extra}
    assert len(battle['cases']) == 2 + len(extra)

    for language in ('zh-CN', 'zh-Hant'):
        labels = load(f'assets/lang/{language}.json')
        assert labels[legend['label'][1:]]
        assert '花海咲季「ガラクタロード」' in labels[legend['description'][1:]]
        assert labels[battle['label'][1:]]


def test_legend_preserves_the_existing_difficulty_and_preset_defaults():
    options = load('assets/tasks/produce.json')['option']
    normal_modes = options['「初」难度']
    assert normal_modes['default_case'] == 'REGULAR'
    assert {
        case['name']: case['pipeline_override']['ProduceCultivationScenarioSettings']['attach']['produce']
        for case in normal_modes['cases']
    } == {'REGULAR': 'produce-001', 'PRO': 'produce-002', 'MASTER': 'produce-003'}
    presets = load('assets/tasks/preset.json')['preset']
    one_click = next(preset for preset in presets if preset['name'] == '一键培育')
    assert all(task['option']['培育难度'] == '初' and task['option']['「初」难度'] == 'PRO'
               and task['option']['培育次数'] == {'produce_times': '3'} and task['option']['使用体力药'] == 'No'
               for task in one_click['task'])


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
def test_hajime_final_rank_is_optional_for_all_hajime_difficulties(variant):
    options = load('assets/tasks/produce.json')['option'] | load(f'assets/tasks/{variant}.json')['option']
    key = '初最终试镜目标'
    assert {case['name'] for case in options['培育难度']['cases'] if key in case.get('option', [])} == {'初', '初 LEGEND'}
    target = options[key]
    assert target['default_case'] == 'pass'
    assert {case['name']: case['pipeline_override']['ProduceHajimeFinalRankSettings']['attach']['rank']
            for case in target['cases']} == {'pass': None, 'first': 1}

    for language in ('zh-CN', 'zh-Hant'):
        labels = load(f'assets/lang/{language}.json')
        for label in [target['label'], target['description'], *(case['label'] for case in target['cases'])]:
            assert labels[label.removeprefix('$')]
