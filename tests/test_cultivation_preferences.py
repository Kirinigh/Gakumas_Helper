"""A real task option tree and offline decisions. No window, controller or live inputs."""

import os
from types import SimpleNamespace as Obj

import pytest
from test_live_core_entry import task as task
from test_hif_formation_ui import active_settings
from test_hif_repeat_and_defeat import _harness, _options

from agent.route import hif_campaign, campaign_entry
from agent.production import memory_scan, preferences
from agent.production.exec import schedule_probe
from agent.production.brain import guides, idol_know, formation_plan, cultivation_policy
from agent.production.state import schedule_templates
from agent.production.search import turn_align
from agent.production.produce import hif, card_search_filter
from agent.production.runtime import live_mode, photo_pick, unread_story
from agent.route.cultivation_run import selected_cultivation_policy
from agent.production.produce.hif_retry import RetryPages
from agent.production.produce.hif_resume import _starting_cards
from agent.production.brain.decision_common import _sim_ready

SENA = 'i_card-jsna-3-017'
PREFS = 'ProduceTaskPreferences'
FORMATION = 'ProduceFormationPreferences'
ADVANCED = {
    '本战再挑战分差': '20', '饮料满栏无法判断': 'manual', '培育高级偏好': 'Yes', '未读剧情': 'stop', '手动等待时间': '180', '每场再挑战上限': {'exam_retries': '1'},
    '牌组复核时机': 'first', '额外读取审查日程': 'Yes', '使用已知回合属性': 'No',
}
AUTO = {
    'HIF 编成方式': '自动编成', '按头像筛选偶像': 'Yes', '按类型筛选支援卡': 'Yes',
    '扫描中断后继续': 'No', '编成排序依据': 'value',
}


def fields(**settings):
    return active_settings('produce', {'培育难度': 'HIF Hiro 全流程', **settings})[1]


@pytest.mark.parametrize('key,live,photo', [
    ('skip', 'auto', 'auto'), ('play', 'play', 'auto'), ('play_pick', 'play', 'stop'),
    ('watch', 'watch', 'stop'), ('pick', 'pick', 'stop'),
])
def test_manual_presentation_combinations_override_old_launcher(monkeypatch, key, live, photo):
    monkeypatch.setenv('GKH_PRODUCE_LIVE', 'watch')
    monkeypatch.setenv('GKH_PHOTO_PICK', 'stop')
    nodes = fields(**{'培育演出方式': key})
    ctx = Obj(get_node_data=lambda name: dict(attach=nodes[name]))
    with campaign_entry.presentation_mode(campaign_entry.selected_presentation_mode(ctx)):
        assert (live_mode.mode(), photo_pick.mode()) == (live, photo)
        assert live_mode.driver().preference == live
    assert os.getenv('GKH_PRODUCE_LIVE') == 'watch'


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
@pytest.mark.parametrize('route', ['HIF 選抜試験自动', 'HIF Hiro 全流程', 'HIF（提前支持）', '初', 'NIA', '初 LEGEND'])
def test_shared_advanced_settings_obey_active_branch_and_do_not_grant_retry(variant, route):
    chosen = {**ADVANCED, '培育难度': route, 'HIF 推进模式': 'HIF UINet 2.1',
              'Hiro 从主页开始': 'Hiro 全流程', '初／NIA 出牌策略': 'UINet 2.1', '启用培育失败重试': 'No'}
    main = route in ('HIF Hiro 全流程', 'HIF（提前支持）')
    parent = '培育高级偏好' if main else '通用培育高级偏好'
    chosen[parent] = chosen.pop('培育高级偏好')
    visible, nodes = active_settings(variant, chosen)
    assert parent in visible and (ADVANCED.keys() - {'培育高级偏好', '本战再挑战分差'}) <= visible
    assert ('本战再挑战分差' in visible) == main
    active = preferences.task_options(nodes[PREFS])
    assert active['GKH_RETRY_MAX'] == '1'
    assert active['GKH_DECK_REVIEW'] == '1'
    hidden, original = active_settings(variant, chosen | {parent: 'No'})
    assert (ADVANCED.keys() - {'培育高级偏好'}).isdisjoint(hidden)
    assert preferences.task_options(original[PREFS]) == preferences.task_options({})
    assert original['ProduceHifAcceptDefeatSettings'] == nodes['ProduceHifAcceptDefeatSettings']
    # Hidden data on an old saved task must also be inert.
    assert preferences.task_options(nodes[PREFS] | {'custom': False}) == preferences.task_options({})


def test_campaign_keeps_choices_on_both_segments_and_releases_on_exit(task, monkeypatch):
    argv = _options(task, 'HIF Hiro 全流程', count='1', accept=True)
    monkeypatch.setenv('GKH_RETRY_MAX', '0')
    monkeypatch.setenv('GKH_UNREAD_STORY', 'skip')
    monkeypatch.setenv('GKH_SEARCH_KNOWN_TURNS', '1')
    active = fields(**ADVANCED, **{'高级调试设置': 'Yes', '详细识别核对': 'Yes'})
    for key in (PREFS, 'ProduceRecognitionChecks'):
        task.nodes[key] = dict(attach=active[key])
    visits, paid = _harness(task, monkeypatch, end='defeat')
    run = hif_campaign.run_cultivation_segment
    seen = []

    def segment(*a, **kw):
        seen.append(kw['mode'])
        assert unread_story.stopping()
        assert unread_story.timeout_s() == photo_pick.timeout_s() == 180
        assert RetryPages().retry_cap() == 1
        assert RetryPages()._retry_gap_max() == .2
        assert not hif.drink_full_auto()
        assert schedule_probe.enabled() and not turn_align.known_turns_on()
        assert _starting_cards() == ()
        from agent.production.loop.session import Session
        assert Session(None).debug_recog
        assert os.environ['GKH_RETRY_MAX'] == '0'
        return run(*a, **kw)

    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', segment)
    monkeypatch.setattr(campaign_entry, 'run_cultivation_segment', segment)
    task.hif.ProduceRunHiroCampaign().run(task.ctx, argv)
    assert seen == paid == ['qualify', 'main'] and len(visits) == 2
    assert not preferences.active() and not unread_story.stopping()
    assert RetryPages().retry_cap() == 0 and turn_align.known_turns_on()


@pytest.mark.parametrize('cap', [0, 1, 2, 3, 7, 12])
def test_cap_uses_actual_history_before_input(monkeypatch, cap):
    monkeypatch.setattr(hif, 'screen_retries_left', lambda labels: None)
    host = RetryPages()
    host.s = Obj(note=lambda _: None)
    with preferences.bind(preferences.task_options(dict(custom=True, retries=cap))):
        assert host.retry_cap() == cap
        host._retries_so_far = lambda label: cap
        assert host._click_retry('r1', None, []) is None
        if cap:
            host._retries_so_far = lambda label: cap - 1
            assert host._budget_available('r1', [])


def test_auto_formation_suboptions_do_not_replace_cache_or_overwrite_consent(monkeypatch):
    monkeypatch.setenv('GKH_MEMORY_SCAN_RESUME', '1')
    values = fields(**AUTO)
    assert values['ProduceHifAutoFormationSettings'] == fields(**{'HIF 编成方式': '自动编成'})['ProduceHifAutoFormationSettings']
    with preferences.bind(preferences.formation_options(values[FORMATION], support=True, memory=True)):
        assert not memory_scan.resume_enabled()
        assert not formation_plan._by_rate({'x': 1})
        assert all(card_search_filter.enabled(key) for key in ('idol', 'support'))
        assert not guides.ranking_stats('hif', 'selection', SENA, 'formation.memory')[0]
    assert memory_scan.resume_enabled()
    saved = fields(**(AUTO | {'HIF 编成方式': '游戏套组'}))
    assert saved[FORMATION] == {}
    for part in ('支援卡', '回忆'):
        hidden = fields(**(AUTO | {f'Hiro 自动选择{part}': 'No'}))[FORMATION]
        assert ('filter_support' if part == '支援卡' else 'scan_resume') not in hidden


def test_custom_strategy_keeps_flow_when_no_guides_and_does_not_leak(monkeypatch, tmp_path):
    def policy(**options):
        data = fields(**options)
        return selected_cultivation_policy(Obj(get_node_data=lambda k: dict(attach=data[k])), idol=SENA, arena=False)

    template = tmp_path / 'local.json'
    monkeypatch.setenv('GKH_SCHEDULE_TEMPLATES', str(template))
    monkeypatch.setenv('GKH_HIF_GUIDES', '1')
    monkeypatch.setenv('GKH_R1_TURN_PROXY', '0')
    data = {'HIF 培育策略': 'custom', 'HIF 选牌依据': 'flow_builtin', 'HIF 日程来源': 'builtin', 'HIF 培育估值': 'rules'}
    with cultivation_policy.bind(policy(**data)) as own:
        assert own.adaptive and not own.use_guides and not _sim_ready()
        assert preferences.rules_enabled()
        assert not idol_know.hif_on() and idol_know.hif_other('produce-008', SENA)
        assert schedule_templates.user_paths() == []
        assert os.environ['GKH_SCHEDULE_TEMPLATES'] == str(template)
    with pytest.raises(LookupError), cultivation_policy.bind(policy(**(data | {'HIF 培育估值': 'estimate'}))):
        assert preferences.get('GKH_R1_TURN_PROXY') == '1'
        raise LookupError
    assert not preferences.active() and preferences.get('GKH_R1_TURN_PROXY') == '0'
    assert schedule_templates.user_paths() == [template]
    original = policy(**(data | {'HIF 培育策略': 'auto'}))
    assert original.use_guides and original.schedule == 'auto' and original.valuation == 'simulate'


def test_formation_choices_are_scoped_for_deferred_scan_and_same_game(monkeypatch):
    monkeypatch.setenv('GKH_MEMORY_SCAN_RESUME', '1')
    chosen = fields(**AUTO)
    ctx = Obj(get_node_data=lambda key: dict(attach=chosen[key]))
    for what in [('support', 'memory'), ('memory',)]:
        with campaign_entry._formation_preferences(ctx, what):
            assert not memory_scan.resume_enabled()
            assert card_search_filter.enabled('support') is ('support' in what)
        assert memory_scan.resume_enabled()


def test_only_active_task_choices_override_process_values(monkeypatch):
    for name, value in [('GKH_UNREAD_STORY', 'stop'), ('GKH_DECK_REVIEW', '0'), ('GKH_RETRY_MAX', '0'),
                        ('GKH_HAJIME_NIA_CARD_PICK', '0'), ('GKH_NIA_RETRY', '0'), ('GKH_DRINK_FULL_AUTO', '0')]:
        monkeypatch.setenv(name, value)
    hidden = fields(**(ADVANCED | {'培育高级偏好': 'No'}))
    with preferences.bind(preferences.task_options(hidden[PREFS])):
        assert not unread_story.stopping() and hif.drink_full_auto()
        assert RetryPages().retry_cap() == 3 and RetryPages()._retry_gap_max() == .3
        assert preferences.get('GKH_DECK_REVIEW') == 'auto'
        assert preferences.enabled('GKH_NIA_RETRY') and preferences.enabled('GKH_HAJIME_NIA_CARD_PICK')
    assert unread_story.stopping() and not hif.drink_full_auto()
    assert RetryPages().retry_cap() == 0


@pytest.mark.parametrize('seconds', [30, 60, 120, 180, 300])
def test_selected_wait_only_applies_to_manual_choices(seconds, monkeypatch):
    monkeypatch.setattr(unread_story, 'notify', lambda *args: None)
    chosen = fields(**(ADVANCED | {'手动等待时间': str(seconds)}))
    with preferences.bind(preferences.task_options(chosen[PREFS])):
        assert unread_story.timeout_s() == photo_pick.timeout_s() == seconds
        now = [0.]
        with pytest.raises(live_mode.LiveWatchTimeout):
            live_mode.watch_wait(items=lambda: (1280, 720, [('TAP TO START', (700, 503))]), clock=lambda: now[0],
                                 sleep=lambda delay: now.__setitem__(0, now[0] + delay))
        assert now[0] == seconds
