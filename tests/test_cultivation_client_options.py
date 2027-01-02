"""Exercise client choices with offline inventory, the real planner and opening set selection.

The device, visible slots and final start are the offline formation fixture's.
The same exercise accepts the Maa Resource node map from the headless client.
"""

import re

import pytest
from test_hif_formation_ui import load, active_settings
from test_live_core_formation import entry as entry

from agent.route import campaign_entry, cultivation_formation
from agent.production import preferences
from agent.route.cultivation_request import CultivationRequest
from agent.production.produce.hif_retry import RetryPages


def exercise_sets(entry, nodes, *, automatic, selected):
    """Use the values the task provides, including hidden and explicitly manual sides."""
    entry.context.get_node_data = nodes.get
    entry.options.clear()
    entry.options.update(nodes['ProduceHifAutoFormationSettings']['attach'])
    request = CultivationRequest.read(entry.context, campaign=True, segment='qualify', chain={})
    _, _, formation = request.opening(entry.context, campaign_entry.load_native_tower()[1].master())
    entry.base.update(formation)
    entry.run()
    plan = entry.report['formation_plan']
    observed = entry.report.get('formation_inventory', {})
    assert tuple(k for k in ('support', 'memory') if k in plan) == automatic
    assert entry.writes == (['hif'] if automatic else []) + [v for k in automatic for v in (k, 18)]
    assert {k for k, changes in entry.report['formation_changes'].items() if changes} == set(automatic)
    assert entry.selected == [(2, selected[0]), (3, selected[1])]
    assert entry.started == [4]
    for kind in ('support', 'memory'):
        assert observed.get(kind + '_source') == ('cache' if kind in automatic else None)
    assert not preferences.active()
    return dict(writes=entry.writes, selected=entry.selected, main_attr=plan['main_attr'],
                sources={k: observed[k + '_source'] for k in automatic})


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
@pytest.mark.parametrize('parts, selected', [
    (('support', 'memory'), (18, 18)), (('support',), (18, 5)), (('memory',), (14, 18)), ((), (14, 5)),
])
def test_qualifier_respects_each_active_side_from_client_settings(entry, variant, parts, selected, monkeypatch):
    # The client keeps both the previous manual set and the hidden overwrite choice.
    _, fields = active_settings(variant, {
        '培育难度': 'HIF 選抜試験自动', 'HIF 编成方式': '自动编成',
        'Hiro 自动选择主属性': 'No', 'Hiro 编成主属性': 'Vi',
        'Hiro 自动选择支援卡': 'Yes' if 'support' in parts else 'No',
        'Hiro 自动选择回忆': 'Yes' if 'memory' in parts else 'No',
        'Hiro 支援编成号': {'hiro_support_set': '14'}, 'Hiro 回忆编成号': {'hiro_memory_set': '5'},
        'Hiro 支援编成覆盖授权': {'hiro_overwrite_support': '0' if 'support' in parts else '20'},
        'Hiro 回忆编成覆盖授权': {'hiro_overwrite_memory': '0' if 'memory' in parts else '19'},
    })
    if not parts:
        monkeypatch.setattr(cultivation_formation, 'formation_account', lambda _: pytest.fail('profile visit'))
    result = exercise_sets(entry, {k: dict(attach=v) for k, v in fields.items()}, automatic=parts, selected=selected)
    assert result['main_attr'] == 'Vi'


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
@pytest.mark.parametrize('value', [None, '0', '1', '7', '10', '17'])
def test_client_number_fields_reach_consumers_without_rounding_to_menu_choices(variant, value):
    settings = {'培育难度': 'HIF Hiro 全流程', 'HIF 编成方式': '自动编成', '培育高级偏好': 'Yes'}
    options = load('tasks/produce.json')['option']
    target = int(value or '3')
    for name in ('整局培育次数', '普通租借刷新次数', '每场再挑战上限'):
        field, = options[name]['inputs']
        assert field['default'] == '3' and field['pipeline_type'] == 'int'
        assert re.fullmatch(field['verify'], str(target))
        assert not any(re.fullmatch(field['verify'], bad) for bad in ('', '-1', '1.5', '00', '∞', ' 0', '３'))
        if value is not None:
            settings[name] = {field['name']: value}
    _, nodes = active_settings(variant, settings)
    assert int(nodes['ProduceCampaignCountSettings']['runs']) == target
    with preferences.bind(preferences.task_options(nodes['ProduceTaskPreferences'], finals=True)):
        assert RetryPages().retry_cap() == target
        opts = preferences.formation_options(nodes['ProduceFormationPreferences'], support=True, memory=True)
        assert opts['GKH_RENTAL_REFRESHES'] == str(target)
    _, inactive = active_settings(variant, settings | {'培育高级偏好': 'No', 'Hiro 自动选择支援卡': 'No'})
    assert 'refreshes' not in inactive['ProduceFormationPreferences']
    assert 'retries' not in inactive['ProduceTaskPreferences']


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
@pytest.mark.parametrize('route', ['初', 'NIA', '初 LEGEND', 'HIF 選抜試験', 'HIF 選抜試験自动', 'HIF Hiro 全流程'])
def test_import_is_applied_only_in_advanced_auto_formation(variant, route):
    opts = {'培育难度': route, 'Hiro 从主页开始': 'Hiro 全流程', 'HIF 编成方式': '自动编成',
            '导入编成方案': {'blueprint': 'e30='}}
    for patch, expected in [({}, False), ({'高级编成设置': 'Yes'}, True),
                            ({'高级编成设置': 'Yes', 'HIF 编成方式': '游戏套组'}, False),
                            ({'高级编成设置': 'Yes', '培育难度': 'HIF（提前支持）'}, False)]:
        shown, fields = active_settings(variant, opts | patch)
        assert ('导入编成方案' in shown) == expected
        assert fields['ProduceHifPlanImport']['blueprint'] == ('e30=' if expected else '')
