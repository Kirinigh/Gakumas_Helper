"""Start Produce, including the existing launcher and repeated legacy games, without a controller."""

import re
import json
from types import SimpleNamespace as Obj
from contextlib import contextmanager

import pytest
from test_memory_result import word, display, generated
from test_live_core_entry import (
    data,
    apply,
    pipeline,
)
from test_live_core_entry import (
    task as task,
)
from test_hif_display_host import host as host
from test_memory_settlement import Replay, after

from agent.route import ownership, campaign_entry, memory_settings
from agent.route.ownership import write_hif_record as save_record
from agent.production.loop.errors import ResumeBlocked
from agent.live_decision.live_core import device as maa_device
from agent.production.brain.memory_targets import configured

NODE = 'ProduceMemorySettlementSettings'
IDOL = 'i_card-hski-3-018'
GAME = dict(pid=31, created_at_100ns=310)


def choose(task, **settings):
    options = data('tasks/produce_cn.json')['option']
    case = apply(task.nodes, options, '花海咲季卡片-zh_CN', '花海咲季(荆棘之路)')
    param = case['pipeline_override']['ProduceChooseIdol']['custom_recognition_param']
    task.nodes['ProduceChooseIdol'] = dict(recognition=dict(param=dict(custom_recognition_param=json.dumps(param))))
    task.nodes[NODE]['attach'].update(settings)


def test_options_are_available_on_final_routes_with_separate_zero_limits():
    opts = data('tasks/produce.json')['option']
    for filename in ('produce', 'produce_cn'):
        assert '培育难度' in data(f'tasks/{filename}.json')['task'][0]['option']
    for case in opts['培育难度']['cases']:
        if case['name'] in ('初', '初 LEGEND', 'NIA'):
            assert '回忆结算' in case['option']
        else:
            assert ('HIF 回忆结算' in case.get('option', ())) == (case['name'] == 'HIF Hiro 全流程')
    for case in opts['HIF 推进模式']['cases']:
        assert ('HIF 回忆结算' in case.get('option', ())) == (case['name'] != 'HIF 关闭')
    nodes = pipeline('Produce', 'ProduceHifAdvance')
    defaults = nodes[NODE]['attach']
    assert not configured(defaults) and defaults['attempts'] == defaults['tickets'] == '0'
    for parent in ('回忆结算', 'HIF 回忆结算'):
        assert opts[parent]['default_case'] == 'off'
        assert {c['name'] for c in opts[parent]['cases']} == {'off', 'all', 'any'}
        for case in opts[parent]['cases']:
            fields = case.get('option', ())
            if case['name'] == 'off':
                assert not fields
                continue
            assert ('回忆专用能力' in fields) == parent.startswith('HIF')
            for name in fields:
                if name == '回忆选留':
                    assert [case['name'] for case in opts[name]['cases']] == ['manual', 'best']
                elif opts[name]['type'] == 'select':
                    assert [case['name'] for case in opts[name]['cases']] == ['exact', 'minimum']
                else:
                    for entry in opts[name]['inputs']:
                        assert entry['default'] == defaults[entry['name'].removeprefix('memory_')]
                        assert re.fullmatch(entry['verify'], entry['default'])
    assert nodes['ProduceGeneration']['next'][0] == 'ProduceGeneratedMemory'
    assert nodes['ProduceGeneratedMemory']['enabled'] is False
    apply(nodes, opts, '回忆结算', 'any')
    assert nodes['ProduceGeneratedMemory']['enabled'] and not configured(nodes[NODE]['attach'])
    assert nodes['ProduceGeneratedMemory']['next'] == nodes['ProduceFinished']['next']
    assert nodes['ProduceGeneratedMemory']['on_error'] == ['ProduceHifAdvanceStop']
    assert nodes['ProduceHifAdvanceStop']['action'] == 'StopTask'


def test_off_and_empty_settings_skip_master_load_and_binding(task, monkeypatch):
    monkeypatch.setattr(memory_settings.MemoryCatalog, 'load', pytest.fail)
    for fields in (dict(mode='off', stage='bad'), dict(mode='any', stage='', attempts=2, tickets=2)):
        choose(task, **fields)
        assert not memory_settings.prepare_classic(task.ctx)
        assert not memory_settings.prepare(task.ctx, None, None, hif=True)
        with memory_settings.direct_report(task.ctx, None, pytest.fail, {}, '', '', '', '', pytest.fail) as device:
            assert not hasattr(device, 'memory_settlement')
    assert not task.records


def test_invalid_goal_fails_before_original_launcher_click(task):
    choose(task, mode='all', inherited='不是游戏中的技能卡')
    argv = Obj(task_detail=task.detail, node_name='ProduceLauncher')
    assert not task.produce.ProduceBindCultivationExam().run(task.ctx, argv)
    assert not task.records


def test_package_preview_does_not_read_or_validate_final_memory_settings(host, monkeypatch):
    host.nodes['ProduceHifDisplaySettings'] = dict(attach=dict(mode='preview'))
    host.nodes[NODE] = dict(attach=dict(mode='all', inherited='未配置'))
    monkeypatch.setattr(memory_settings, 'prepare', pytest.fail)
    result = host.run()
    assert result['status'] == 'preview' and 'memory_settlement' not in result
    assert not result['inputs'] and not result['starts']


def archive(target, monkeypatch):
    """Deliver a completed memory using the same target instance the task owns."""
    replay = Replay(monkeypatch)
    replay.memory_settlement = target
    replay.report = target.receipts.report
    target.receipts.device = replay
    persist = target.receipts.persist

    def save():
        persist()
        replay.persist()

    target.receipts.persist = save
    page = generated()
    page.texts[1] = word('花海咲季', 176, 535)
    assert replay.see(page) and not replay.see(after())
    assert replay.calls == [(359, 1159)]


@pytest.mark.parametrize('difficulty', ['初', 'NIA', '初 LEGEND', 'HIF Hiro 全流程', 'HIF（提前支持）', 'HIF 選抜試験自动'])
def test_production_route_binds_only_the_final_cultivation(task, monkeypatch, difficulty):
    nodes, options = task.nodes, data('tasks/produce.json')['option']
    apply(nodes, options, '培育难度', difficulty)
    if difficulty in ('初', 'NIA'):
        apply(nodes, options, f'「{difficulty}」难度')
        apply(nodes, options, '初／NIA 出牌策略', '游戏推荐')
        apply(nodes, options, 'Hiro 从主页开始', 'Hiro 全流程')
    elif difficulty == '初 LEGEND':
        apply(nodes, options, '初 LEGEND 出牌策略', 'UINet 2.1')
    elif difficulty == 'HIF Hiro 全流程':
        apply(nodes, options, 'HIF 全程方案')
        apply(nodes, options, 'HIF Hiro 本战策略')
    elif difficulty == 'HIF（提前支持）':
        apply(nodes, options, 'HIF 推进模式', 'HIF UINet 2.1')
    choose(task, mode='all', inherited='軌道修正+', hif='アドリブ' if difficulty.startswith('HIF') else '',
           attempts='1', tickets='2')
    name, = nodes['LocalDataConfigureProduce']['next']
    node = nodes[name]
    argv = Obj(node_name=name, task_detail=task.detail, custom_action_name=node['custom_action'],
               custom_action_param=json.dumps(node.get('custom_action_param', {})))
    skip = difficulty == 'HIF 選抜試験自动'

    def dispatch(device, ocr, **kwargs):
        if skip:
            assert not hasattr(device, 'memory_settlement')
        else:
            target = device.memory_settlement
            assert target.state['identity'] == 'ガラクタロード花海咲季'
            assert target.plan.attempts == 1 and target.plan.tickets == 2
            archive(target, monkeypatch)
        return 0

    def stop(ctx, phase, error):
        raise error

    monkeypatch.setattr(campaign_entry, 'run_cultivation_segment', dispatch)
    monkeypatch.setattr(campaign_entry, 'run_hif_campaign', dispatch)
    monkeypatch.setattr(task.hif, '_report_cultivation_stop', stop)
    assert not getattr(task.hif, node['custom_action'])().run(task.ctx, argv)
    report = task.records[-1]
    assert report['status'] == 'settled'
    if skip:
        assert 'memory_settlement' not in report
    else:
        state = report['memory_settlement']
        assert state['retained'] == 0 and not state['attempts']
        assert state['results'][0]['hits'] == (2 if difficulty.startswith('HIF') else 1)


def test_legacy_generation_uses_existing_callbacks_and_returns_at_rewards(task, monkeypatch):
    choose(task, mode='any', inherited='軌道修正+')
    task.nodes['ProduceCultivationScenarioSettings'] = dict(attach=dict(produce='produce-001'))
    argv = Obj(node_name='ProduceGeneratedMemory', task_detail=task.detail, custom_action_name='ProduceSettleMemory',
               reco_detail=Obj(reco_id=44))
    from agent.production.runtime import nav

    @contextmanager
    def offline(device, read):
        target = device.memory_settlement
        replay = Replay(monkeypatch)
        replay.report, replay.memory_settlement = target.receipts.report, target
        target.receipts.device, target.receipts.persist = replay, replay.persist

        def drive(step, timeout, what):
            tap = display(word('メモリー生成完了', 358, 268), word('TAP', 358, 1110))
            page = generated()
            page.texts[1] = word('花海咲季', 176, 535)
            for f in [tap, tap, page, page, after()]:
                replay.frame = f
                f.t = replay.now
                if step(f):
                    return True
            pytest.fail('legacy handoff did not return at rewards')

        replay.rt.drive = drive
        yield replay.rt
        assert replay.calls == [(358, 1110), (359, 1159)]

    monkeypatch.setattr(maa_device, 'maa_route', offline)
    monkeypatch.setattr(nav, 'at_home', lambda _: False)
    assert task.produce.ProduceSettleMemory().run(task.ctx, argv)
    assert task.records[-1]['status'] == 'memory_checked'
    assert task.records[-1]['memory_settlement']['retained'] == 0


def test_each_loop_resets_limits_but_unsettled_task_restores_the_original_request(task, monkeypatch, tmp_path):
    monkeypatch.setattr(ownership, 'write_hif_record', save_record)
    choose(task, mode='all', inherited='軌道修正+', attempts='2', tickets='2')
    endpoint = dict(game=GAME, maa=dict(created_at_100ns=20))

    def run(occurrence):
        argv = Obj(task_detail=task.detail, node_name='ProduceGeneratedMemory', reco_detail=Obj(reco_id=occurrence))
        return memory_settings.direct_report(task.ctx, argv, pytest.fail, endpoint,
                                             'produce-001', IDOL, 'recommended', 'hajime', lambda _: None)

    with run(20) as first:
        archive(first.memory_settlement, monkeypatch)
    with pytest.raises(ValueError, match='未核对'):
        with run(21) as second:
            state = second.memory_settlement.state
            assert not state['attempts'] and not state['results']
            assert first.route_receipts.report['run_id'] != second.route_receipts.report['run_id']
            state.update(phase='quoting', attempts=[dict(before=2, effective=None)])
    with pytest.raises(ValueError, match='未核对'):
        with run(22) as resumed:
            assert resumed.route_receipts.report['trace_run'] == second.route_receipts.report['run_id']
            assert resumed.memory_settlement.state['attempts'] == state['attempts']
            assert not resumed.memory_settlement.live_open
    last, prior = campaign_entry._latest_cultivation(tmp_path, GAME)
    assert last.name.endswith('-loop-22.json') and prior['status'] == 'stopped'
    with pytest.raises(FileExistsError):
        with run(22):
            pytest.fail('the same Maa recognition was accepted twice')
    choose(task, tickets='1')
    with pytest.raises(ResumeBlocked, match='同局'):
        with run(23):
            pytest.fail('the same cultivation received a new ticket allowance')
    report = dict(run_id='separate', produce='produce-001', idol=IDOL, exam_policies=dict(hajime='recommended'))
    assert campaign_entry._trace_run(tmp_path, GAME, report, 'hajime', False) == 'separate'
    assert 'memory_settlement' not in report
    assert campaign_entry._trace_run(tmp_path, GAME, report, 'hajime', True) == second.route_receipts.report['run_id']
    with pytest.raises(ValueError, match='未完成'):
        memory_settings.bind(Obj(route_receipts=Obj(report=report)), None, pytest.fail)
