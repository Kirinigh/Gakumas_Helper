"""Language resources for the shipped cultivation strategy selectors."""

import pytest
from test_hif_formation_ui import load, active_settings


def _case(options, option, name):
    return next(case for case in options[option]['cases'] if case['name'] == name)


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
def test_cultivation_debug_is_opt_in_even_with_a_saved_capture_mode(variant):
    from agent.utils.local_data import config_from_action_params

    options = load('tasks/produce.json')['option']
    parent, capture = '高级调试设置', '本地画面采集'
    assert options[parent]['default_case'] == 'No' and options[capture]['default_case'] == '关闭'
    base = load('resource/base/pipeline/LocalData.json')['LocalDataConfigureProduce']
    initial = base['action']['param']['custom_action_param']
    assert config_from_action_params(initial).mode == 'off'
    disabled = _case(options, parent, 'No')['pipeline_override']
    assert disabled == {'LocalDataConfigureProduce': {'custom_action_param': initial}}
    assert _case(options, parent, 'Yes')['option'] == [capture, '详细识别核对']
    assert options['详细识别核对']['default_case'] == 'No'
    for route in options['培育难度']['cases']:
        saved = {'培育难度': route['name'], capture: '截图ROI与失败现场'}
        visible, _ = active_settings(variant, saved)
        assert capture not in visible
        if route['name'] == 'HIF 選抜試験':  # Preparation has no LocalDataConfigureProduce step.
            assert parent not in visible
            continue
        assert parent in visible and capture not in route['option']
        expanded, _ = active_settings(variant, saved | {parent: 'Yes'})
        assert capture in expanded
    for name, mode in [('关闭', 'off'), ('仅失败现场', 'failure'), ('ROI与失败现场', 'roi'), ('截图ROI与失败现场', 'screenshot')]:
        patch = _case(options, capture, name)['pipeline_override']['LocalDataConfigureProduce']
        assert set(patch) == {'custom_action_param'}  # Do not replace the selected route's next node.
        assert config_from_action_params(patch['custom_action_param']).mode == mode
    preset = next(p for p in load('tasks/preset.json')['preset'] if p['name'] == '一键培育')
    task = next(t for t in preset['task'] if t['name'] == load(f'tasks/{variant}.json')['task'][0]['name'])
    assert task['option'][parent] == 'No' and capture not in task['option']


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
def test_performance_defaults_to_skip_only_on_routes_with_the_selector(variant):
    setting = '培育演出方式'
    for route in ('初', 'NIA', '初 LEGEND', 'HIF 選抜試験自动', 'HIF Hiro 全流程', 'HIF（提前支持）'):
        selected = {'培育难度': route, 'Hiro 从主页开始': 'Hiro 全流程', 'HIF 推进模式': 'HIF UINet 2.1'}
        visible, nodes = active_settings(variant, selected)
        assert setting in visible
        assert nodes['ProduceHiroLiveSettings']['mode'] == 'auto'
        assert 'default' not in {c['name'] for c in load('tasks/produce.json')['option'][setting]['cases']}
    for route in ('HIF 選抜試験', 'HIF（提前支持）'):
        visible, nodes = active_settings(variant, {'培育难度': route, setting: 'skip'})
        assert setting not in visible and nodes['ProduceHiroLiveSettings']['mode'] == 'default'


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
@pytest.mark.parametrize('language', ['zh-CN', 'zh-Hant'])
def test_cultivation_display_labels_do_not_leak_legacy_identifiers(variant, language):
    task = load(f'tasks/{variant}.json')
    options = load('tasks/produce.json')['option'] | task['option']
    labels = load(load('interface.json')['languages'][language])
    assert labels[options['培育演出方式']['label'][1:]] == '培育演出'
    assert labels['卡片选择优先级'] in labels['Hiro 培育选卡说明']
    assert labels['Hiro 培育选卡'] in labels['卡片选择优先级说明']
    visited = set()

    def check(names):
        for name in names:
            if name in visited:
                continue
            visited.add(name)
            option = options[name]
            for item in [dict(option, name=name), *option.get('cases', ()), *option.get('inputs', ())]:
                for text in (item.get('label', item['name']), item.get('description', '')):
                    value = labels[text[1:]] if text.startswith('$') else text
                    assert 'hiro' not in value.lower(), (name, value)
                check(item.get('option', ()))

    check(task['task'][0]['option'])
    assert all(name in visited for name in options if 'Hiro' in name)


@pytest.mark.parametrize('language,expected', [('zh-CN', '游戏推荐出牌'), ('zh-Hant', '遊戲推薦出牌')])
def test_recommended_option_keeps_its_saved_name_and_displays_in_both_languages(language, expected):
    options = load('tasks/produce.json')['option']
    labels = load(load('interface.json')['languages'][language])
    recommended = _case(options, '初／NIA 出牌策略', '游戏推荐')
    assert options['初／NIA 出牌策略']['default_case'] == recommended['name']
    assert recommended['label'] == _case(options, '初 LEGEND 出牌策略', '游戏推荐')['label']
    assert recommended['label'] == _case(options, 'HIF 全程选拔出牌策略', 'recommended')['label']
    assert labels[recommended['label'].removeprefix('$')] == expected


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
def test_optional_models_leave_cultivation_defaults_intact(variant):
    for route in ('初', 'NIA', '初 LEGEND'):
        settings = {'培育难度': route}
        visible, nodes = active_settings(variant, settings)
        assert nodes['ProduceCultivationBattleSettings']['algorithm'] == 'recommended'
        assert 'HIF 本战网络模型' not in visible
        _, selected = active_settings(variant, settings | {'初／NIA 出牌策略': 'UINet 2.1hn'})
        assert selected['ProduceCultivationBattleSettings']['algorithm'] == (
            'recommended' if route == '初 LEGEND' else 'uinet-2.1hn')
    visible, nodes = active_settings(variant, {'培育难度': 'HIF Hiro 全流程'})
    assert 'HIF 本战网络模型' in visible and 'HIF 支援借卡' in visible
    assert nodes['ProduceHiroHifFinalsSettings']['battle_policy'] == 'uinet-2.1'
    assert nodes['ProduceHifQualifierBattleSettings'] == {'algorithm': 'uinet-2.1'}
    _, solo = active_settings(variant, {'培育难度': 'HIF 選抜試験自动'})
    assert solo['ProduceHifQualifierBattleSettings'] == {'algorithm': 'recommended'}
    assert nodes['ProduceHifTrackerSettings']['shadow'] is False


@pytest.mark.parametrize('language', ['zh-CN', 'zh-Hant'])
def test_optional_model_labels_and_tracking_scope(language):
    options = load('tasks/produce.json')['option']
    labels = load(load('interface.json')['languages'][language])
    tracking = labels[options['HIF 锁种跟踪']['description'].removeprefix('$')]
    hn = _case(options, '初／NIA 出牌策略', 'UINet 2.1hn')
    assert '2.1hn' in labels[hn['label'].removeprefix('$')]
    assert 'LEGEND' in labels[hn['description'].removeprefix('$')]
    for name, title in [('shuki-v1', '薯ki'), ('daishuki-v1', '大薯ki')]:
        qualifier = _case(options, 'HIF 全程选拔出牌策略', name)
        finals = _case(options, 'HIF 本战网络模型', name)
        assert qualifier['label'] == finals['label'] and qualifier['description'] == finals['description']
        assert labels[finals['label'].removeprefix('$')].startswith(title)
        assert title in tracking
