"""Exercise shipped Maa entries with real options and a controller that cannot capture or click."""

import sys
import json
import importlib.util
from types import SimpleNamespace as Obj
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from produce_action_stub import load_produce_module

from agent import utils
from agent.route import bootstrap, ownership, qualifier, exam_handoff, campaign_entry
from agent.utils import local_data
from agent.exam_tracker import _task_setting
from agent.live_decision import idol_road_navigation
from agent.route.battle_policy import UINET21_PROFILE, cultivation_algorithm
from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.live_core import tower, maa_exam
from agent.live_decision.idol_road_maa import IdolRoadMaaBattle
from agent.live_decision.live_core.ports import NativePort, ScreenPort
from agent.live_decision.cultivation_maa_exam import CultivationEntry, CultivationMaaExam, read_cultivation_entry

ASSETS = Path(__file__).resolve().parents[1] / 'assets'


def data(name):
    return json.loads((ASSETS / name).read_bytes())


def pipeline(*names):
    return {key: row for name in names for key, row in data(f'resource/base/pipeline/{name}.json').items()}


def apply(nodes, options, name, selection=None):
    opt = options[name]
    selected = selection if selection is not None else opt['default_case']
    case, = [row for row in opt['cases'] if row['name'] == selected]
    for node, patch in case.get('pipeline_override', {}).items():
        nodes.setdefault(node, {}).update(patch)
    return case


@pytest.fixture
def task(monkeypatch, tmp_path):
    """Bind the actual task callbacks to one offline task, with no SDK or controller operations."""
    produce = load_produce_module()
    monkeypatch.setitem(sys.modules, 'custom.action.produce', produce)
    monkeypatch.setitem(sys.modules, '_entry.produce', produce)
    score = Obj(_ocr_live_score=pytest.fail, _locate_live_self_rank=pytest.fail)
    monkeypatch.setitem(sys.modules, 'custom.action.live_decision', score)
    monkeypatch.setitem(sys.modules, 'agent.custom.action.live_decision', score)
    monkeypatch.setitem(sys.modules, 'maa.context', Obj(Context=Obj))
    monkeypatch.setitem(sys.modules, 'maa.custom_action', Obj(CustomAction=Obj))
    monkeypatch.setitem(sys.modules, 'maa.agent.agent_server', Obj(AgentServer=Obj(custom_action=lambda name: lambda cls: cls)))
    monkeypatch.setattr(utils, 'diagnostic_only', nullcontext)
    monkeypatch.setattr(utils, 'logger', produce.logger)
    monkeypatch.setattr(utils, 'log_diagnostic', produce.log_diagnostic)
    spec = importlib.util.spec_from_file_location('_entry.hif', ASSETS.parent / 'agent/custom/action/hif.py')
    hif = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hif)
    nodes = pipeline('Produce', 'ProduceNIA', 'ProduceHifAdvance', 'IdolRoad')
    controller = Obj(info=dict(type='win32', hwnd=123), set_screenshot_target_long_side=lambda size: size == 1280,
                     post_click=pytest.fail, post_screencap=pytest.fail, post_swipe=pytest.fail)
    ctx = Obj(get_node_data=nodes.get, tasker=Obj(controller=controller, stopping=False), run_action=pytest.fail,
              get_task_job=lambda: Obj(job_id=7, status=Obj(running=True)), override_pipeline=Mock(return_value=True))
    endpoint = dict(maa=dict(created_at_100ns=20), game=dict(pid=31, created_at_100ns=310, observed_client_size=(720, 1280)))
    monkeypatch.setattr(bootstrap, '_product_paths', lambda: (tmp_path / 'owner.json', tmp_path, tmp_path / 'MaaGakumasu.exe'))
    monkeypatch.setattr(bootstrap, '_endpoint', lambda *args, **kwargs: endpoint)
    monkeypatch.setattr(bootstrap, '_instance_endpoint', lambda value: value)
    monkeypatch.setattr(bootstrap, '_process_instance', lambda pid: endpoint['game'])
    monkeypatch.setattr(local_data, 'DEFAULT_RUNTIME_ROOT', tmp_path)
    monkeypatch.setattr(ownership, 'locked_hif_record', nullcontext)
    records = []
    monkeypatch.setattr(ownership, 'write_hif_record', lambda path, record, **kw: records.append(json.loads(json.dumps(record))))
    monkeypatch.setattr(campaign_entry, '_capture_sink', lambda log: None)
    monkeypatch.delenv('GKH_HIF_RESUME_CLI', raising=False)
    detail = Obj(entry='Produce', task_id=7, status=Obj(running=True))
    return Obj(ctx=ctx, nodes=nodes, hif=hif, produce=produce, detail=detail, records=records)


def test_localized_and_original_tasks_resolve_same_unique_cards():
    from agent.live_decision.live_core.master import read_master_tables

    tables = read_master_tables('Character', 'IdolCard', 'IdolCardSkin')
    master = Obj(rows=tables.__getitem__)
    cards = {}
    for file in ('produce', 'produce_cn'):
        task = data(f'tasks/{file}.json')
        assert task['task'][0]['entry'] == 'Produce'
        for option in task['option'].values():
            for case in option.get('cases', ()):
                params = case.get('pipeline_override', {}).get('ProduceChooseIdol')
                if not params:
                    continue
                key = params['custom_recognition_param']
                ctx = Obj(get_node_data=lambda _: dict(recognition=dict(param=params)))
                skin, idol = campaign_entry._selected_skin(ctx, master)
                assert skin == 'i_card-skin-' + idol.removeprefix('i_card-')
                cards[key['idol_name'], key['song_name']] = idol
    rows = [row for group in data('data/idols_cards.json').values() if isinstance(group, list) for row in group]
    for row in rows:
        original = row['偶像名称'], row['歌曲名称']
        translated = row['偶像中文'], row['歌曲中文'] or row['歌曲名称']
        assert cards[original] == cards[translated]
    assert len(set(cards.values())) == len(rows)
    assert cards['花海咲季', '荆棘之路'] == 'i_card-hski-3-018'


def test_localized_identity_rejects_unknown_or_ambiguous_titles(monkeypatch, tmp_path):
    from agent.live_decision import cultivation_maa_exam

    path = tmp_path / 'catalog.json'
    cards = [dict(偶像名称='花海咲季', 歌曲名称=name, 偶像中文='花海咲季', 歌曲中文='同名')
             for name in ('Agitato', 'ガラクタロード')]
    path.write_text(json.dumps(dict(SSR=cards)), encoding='utf-8')
    monkeypatch.setattr(cultivation_maa_exam, '_data', lambda name: path)
    for song in ('同名', '未知'):
        with pytest.raises(ValueError, match='cultivation_exam_launch_idol_unread'):
            campaign_entry._localized_idol('花海咲季', song, {})


def test_existing_launch_uses_only_a_unique_visible_pair_in_the_same_frame():
    _, tables = campaign_entry.load_native_tower()
    master = tables.master()
    rows = {key: master.rows(key) for key in ('Character', 'IdolCard')}

    def identity(*texts):
        return read_cultivation_entry(tuple(Obj(text=text) for text in texts), 'produce-001', rows).idol

    assert identity('花海咲季', '【荆棘之路】') == identity('花海咲季', 'ガラクタロード') == 'i_card-hski-3-018'
    assert identity('藤田琴音', 'GO MY WAY!!') == identity('藤田ことね', 'GO MY WAY!!')
    with pytest.raises(ValueError, match='cultivation_exam_launch_idol_unread'):
        campaign_entry._localized_idol('荆棘之路', '花海咲季', rows)
    for invalid in [('荆棘之路',), ('花海咲季', '荆棘'), ('花海咲季', '荆棘之路', '全力以赴！'),
                    ('花海咲季', '荆棘之路', 'Agitato'), ('花海咲季', 'ガラクタロード', 'Agitato')]:
        with pytest.raises(ValueError, match='cultivation_exam_launch_idol_unread'):
            identity(*invalid)


@pytest.mark.parametrize('difficulty,mode,policy,labels,expected', [
    ('初', 'hajime', '游戏推荐', ['hajime-final'], [('produce-001', 'recommended')]),
    ('NIA', 'nia', 'UINet 1.1', ['nia-final'], [('produce-004', 'uinet-1.1')]),
    ('初', 'hajime', 'UINet 2.1hn', ['hajime-final'], [('produce-001', 'uinet-2.1hn')]),
    ('NIA', 'nia', 'UINet 2.1hn', ['nia-final'], [('produce-004', 'uinet-2.1hn')]),
    ('初 LEGEND', 'hajime', 'UINet 2.1', ['hajime-final'], [('produce-006', 'uinet-2.1')]),
    ('HIF 選抜試験自动', 'qualify', None, ['qualify-1'], [('produce-007', 'recommended')]),
    ('HIF（提前支持）', 'main', 'HIF UINet 2.1', ['r1', 'r2'], [('produce-008', UINET21_PROFILE)] * 2),
    ('HIF Hiro 全流程', 'full', None, ['qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2'],
     [('produce-007', 'uinet-2.1')] * 3 + [('produce-008', UINET21_PROFILE)] * 2),
    ('HIF Hiro 全流程', 'full', ('shuki-v1', 'daishuki-v1'), ['qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2'],
     [('produce-007', 'shuki-v1')] * 3 + [('produce-008', 'daishuki-v1')] * 2),
    ('HIF Hiro 全流程', 'full', ('daishuki-v1', 'shuki-v1'), ['qualify-1', 'r1', 'r2'],
     [('produce-007', 'daishuki-v1'), ('produce-008', 'shuki-v1'), ('produce-008', 'shuki-v1')]),
])
def test_start_task_binds_selected_card_policy_and_exam_host(task, monkeypatch, difficulty, mode, policy, labels, expected):
    from agent.production.runtime import live_mode, photo_pick

    monkeypatch.setenv('GKH_PRODUCE_LIVE', 'watch')
    monkeypatch.setenv('GKH_PHOTO_PICK', 'stop')
    nodes, options = task.nodes, data('tasks/produce.json')['option']
    apply(nodes, options, '培育难度', difficulty)
    if difficulty in ('初', 'NIA'):
        apply(nodes, options, f'「{difficulty}」难度')
        apply(nodes, options, '初／NIA 出牌策略', policy)
        apply(nodes, options, 'Hiro 从主页开始', 'Hiro 全流程')
        if policy == 'UINet 2.1hn':
            from agent.live_decision.high_score import exam_models

            monkeypatch.setattr(exam_models, 'require_hn', lambda: None)
    elif difficulty == '初 LEGEND':
        apply(nodes, options, '初 LEGEND 出牌策略', policy)
    elif mode == 'main':
        apply(nodes, options, 'HIF 推进模式', policy)
    elif mode == 'full':
        apply(nodes, options, 'HIF 全程方案')
        apply(nodes, options, 'HIF Hiro 本战策略')
        if policy is not None:
            from agent.live_decision.high_score import exam_models

            apply(nodes, options, 'HIF 选拔出牌策略', policy[0])
            apply(nodes, options, 'HIF 本战网络模型', policy[1])
            # This test drives the task and routing. Separate provider tests
            # exercise the weight and the actual simulator without Maa input.
            monkeypatch.setattr(exam_models, 'require_shuki', lambda: None)
    if mode in ('main', 'qualify', 'full'):
        apply(nodes, options, 'HIF 锁种跟踪', 'Yes')
    apply(nodes, options, '高级调试设置')
    apply(nodes, options, 'Hiro 培育演出')
    assert local_data.config_from_action_params(nodes['LocalDataConfigureProduce']['custom_action_param']).mode == 'off'
    name, = nodes['LocalDataConfigureProduce']['next']
    node = nodes[name]
    choose = apply(nodes, data('tasks/produce_cn.json')['option'], '花海咲季卡片-zh_CN', '花海咲季(荆棘之路)')
    params = choose['pipeline_override']['ProduceChooseIdol']['custom_recognition_param']
    nodes['ProduceChooseIdol'] = dict(recognition=dict(param=dict(custom_recognition_param=json.dumps(params))))
    argv = Obj(node_name=name, task_detail=task.detail, custom_action_name=node['custom_action'],
               custom_action_param=json.dumps(node.get('custom_action_param', {})))
    observed = []

    def accept(host, label, policy):
        assert host.entry.idol == 'i_card-hski-3-018'
        assert _task_setting(host, 'hif') is (True if mode in ('main', 'qualify', 'full') else None)
        assert host._authorized()
        observed.append((label, host.entry.produce, policy))
        return ExamSettlement(1, 12345, None)

    def screen(host, read_result, *, label, policy, **kwargs):
        return accept(host, label, policy)

    def native(host, *, exam_label, **kwargs):
        return accept(host, exam_label, host.algorithm)

    def dispatch(device, ocr, **kwargs):
        assert (live_mode.mode(), photo_pick.mode()) == ('auto', 'auto')
        assert kwargs['skin'] == 'i_card-skin-hski-3-018'
        assert kwargs.get('mode', 'full') == mode
        sessions = {}
        for label in labels:
            segment = ('qualify' if label.startswith('qualify') else 'main') if mode == 'full' else mode
            session = sessions.setdefault(segment, Obj(trace=Obj(seq=0, mode=segment),
                                                       state=Obj(produce={}, pending_review=set())))
            kwargs['play_exam'](Obj(), label, session, pytest.fail)
        return 0

    monkeypatch.setattr(campaign_entry, 'run_cultivation_segment', dispatch)
    monkeypatch.setattr(campaign_entry, 'run_hif_campaign', dispatch)
    monkeypatch.setattr(maa_exam, 'run_maa_screen_exam', screen)
    monkeypatch.setattr(CultivationMaaExam, 'poll', lambda *args: dict(step='AUDITION_FINAL'))
    monkeypatch.setattr(CultivationMaaExam, 'bind_opening_cards', lambda *args: None)
    monkeypatch.setattr(CultivationMaaExam, 'run_live_exam', native)
    def stop(ctx, phase, error):
        raise error

    monkeypatch.setattr(task.hif, '_report_cultivation_stop', stop)
    assert not getattr(task.hif, node['custom_action'])().run(task.ctx, argv)
    assert (live_mode.mode(), photo_pick.mode()) == ('watch', 'stop')
    assert observed == [(label, produce, algorithm) for label, (produce, algorithm) in zip(labels, expected, strict=True)]
    report = task.records[-1]
    assert report['live_performance_mode'] == 'auto'
    assert report['status'] == 'settled' and report['inputs'] == [] and report['starts'] == {}
    assert [row['score'] for row in report['exams'] if row['event'] == 'cultivation_exam_result'] == [12345] * len(labels)


def test_prepare_only_runs_the_selected_formation_without_opening(task, monkeypatch):
    from agent.route import ownership as route_ownership
    from agent.route import campaign_entry as route_product

    nodes, options = task.nodes, data('tasks/produce.json')['option']
    apply(nodes, options, '培育难度', 'HIF 選抜試験')
    apply(nodes, options, 'HIF 编成方式', '自动编成')
    name, = nodes['Produce']['next']
    node = nodes[name]
    argv = Obj(node_name=name, task_detail=task.detail, custom_action_name=node['custom_action'],
               custom_action_param=node.get('custom_action_param'))
    monkeypatch.setitem(sys.modules, 'maa.custom_action', Obj(CustomAction=Obj(RunArg=Obj)))
    monkeypatch.setattr(route_ownership, 'locked_hif_record', nullcontext)
    monkeypatch.setattr(route_ownership, 'write_hif_record', ownership.write_hif_record)
    monkeypatch.setattr(qualifier.QualifierUi, 'need', lambda *args: Obj())
    monkeypatch.setattr(qualifier, 'label', lambda *args, **kw: True)
    monkeypatch.setattr(qualifier, 'qualifier_certificate', lambda frame: False)
    prepare = Mock(return_value=dict(status='prepared', paid_start=False))
    monkeypatch.setattr(route_product, 'prepare_auto_qualifier', prepare)
    monkeypatch.setattr(qualifier, 'start_qualifier_exams', pytest.fail)
    monkeypatch.setattr(qualifier, 'play_qualifier_exams', pytest.fail)
    assert not getattr(task.hif, node['custom_action'])().run(task.ctx, argv)
    prepare.assert_called_once()
    assert task.records[-1]['status'] == 'prepared' and task.records[-1]['paid_start'] is False


def test_full_resume_keeps_the_qualifier_memory_and_selected_finals_round(task, tmp_path):
    options = data('tasks/produce.json')['option']
    apply(task.nodes, options, 'Hiro 开局方式', 'resume')
    resume = task.nodes['ProduceHiroStartSettings']['attach']['mode'] == 'resume'
    policies = dict(qualify='uinet-2.1', main=UINET21_PROFILE)
    report = dict(run_id='new', produce='produce-007', idol='i_card-hski-3-018', exam_policies=policies)
    prior = dict(report, trace_run='old', resume_segment='main', qualifier_memory=[901, 675, 1001])
    trace = campaign_entry._trace_run(tmp_path, dict(pid=31), report, 'qualify', resume, full_hif=True, prior=(None, prior))
    assert trace == 'old' and report['resume_segment'] == 'main'
    assert report['qualifier_memory'] == prior['qualifier_memory']
    assert 'starts' not in report


@pytest.mark.parametrize('selection', [None, '', 'recommended', 'uinet-1.1', 'uinet-2.1'])
def test_direct_pc_exam_uses_the_same_native_or_screen_session(task, monkeypatch, selection):
    module = task.produce
    session = Obj()
    argv = Obj(task_detail=task.detail, node_name='ProduceCardsFlag', custom_action_param='{}')
    task.nodes['ProduceCultivationBattleSettings']['attach']['algorithm'] = selection
    module._cultivation_entries[7] = CultivationEntry('produce-001', 'i_card-hski-3-018', 42)
    selected = cultivation_algorithm(selection)
    monkeypatch.setattr(exam_handoff, 'standalone_cultivation_exam', lambda *a, **kw: nullcontext((session, pytest.fail)))
    screen = Mock(return_value=ExamSettlement(3, 6500, None))
    native = Mock(return_value=ExamSettlement(1, 9600, None))
    monkeypatch.setattr(maa_exam, 'run_maa_screen_exam', screen)
    monkeypatch.setattr(CultivationMaaExam, 'run_cultivation', native)
    assert module.ProduceCardsAuto().run(task.ctx, argv)
    if selected == 'recommended':
        native.assert_not_called()
        screen.assert_called_once()
        assert screen.call_args.kwargs['session'] is session
        assert screen.call_args.kwargs['policy'] == selected and screen.call_args.kwargs['opening_drinks'] is True
    else:
        screen.assert_not_called()
        native.assert_called_once_with(exam_session=session)


@pytest.mark.parametrize('algorithm', ['gakumas-engine', 'rust-gnrpa', 'typo', ['uinet-2.1']])
def test_bad_cultivation_policy_never_opens_or_falls_back_to_advice(task, monkeypatch, algorithm):
    module = task.produce
    task.nodes['ProduceCultivationBattleSettings']['attach']['algorithm'] = algorithm
    monkeypatch.setattr(module.ProduceCardsAuto, '_run_recommended_exam', pytest.fail)
    argv = Obj(task_detail=task.detail, node_name='ProduceLauncher', custom_action_param='{}')
    assert not module.ProduceBindCultivationExam().run(task.ctx, argv)
    assert not module.ProduceCardsAuto().run(task.ctx, argv)
    with pytest.raises(ValueError, match='cultivation_exam_policy_unknown'):
        campaign_entry.run_campaign(task.ctx, argv, campaign=False, log=pytest.fail)
    assert task.records == []


def test_tower_all_targets_policies_and_explicit_retries_keep_their_route(task):
    opts = data('interface.json')['option']
    assert opts['偶像之路目标偶像']['default_case'] == 'current'
    targets = [row['name'] for row in opts['偶像之路目标偶像']['cases']]
    assert targets == ['current', '花海咲季', '月村手毬', '藤田ことね', '有村麻央', '葛城リーリヤ', '倉本千奈',
                       '紫雲清夏', '篠澤広', '姫崎莉波', '花海佑芽', '秦谷美鈴', '十王星南', '雨夜燕']
    for target in targets:
        apply(task.nodes, opts, '偶像之路目标偶像', target)
        # Maa expands short overrides into action.param before exposing get_node_data.
        node = task.nodes['IdolRoadNavigate']
        if 'custom_action_param' in node:
            node['action']['param']['custom_action_param'] = node.pop('custom_action_param')
        assert task.produce._tower_engine_target(task.ctx) == ('' if target == 'current' else target)
    policy = opts['偶像之路出牌策略']
    assert policy['default_case'] == '推荐出牌' and policy['cases'][0]['pipeline_override'] == {}
    from agent.live_decision.high_score.policy_factory import policy_options

    algorithms = ['uinet-1.1', 'uinet-2.1', 'rust-gnrpa', 'gakumas-engine']
    algorithms.extend(key for key, spec in policy_options() if spec.label and 'tower' in spec.modes)
    for case, expected in zip(policy['cases'][1:], algorithms, strict=True):
        apply(task.nodes, opts, '偶像之路出牌策略', case['name'])
        for name in ('IdolRoadStart', 'IdolRoadRetryConfirm'):
            node = task.nodes[name]['action']['param']
            assert node['custom_action'] == 'IdolRoadPolicyBattle'
            params = node['custom_action_param']
            assert params['hiro'] is True and params.get('retry', False) == (name == 'IdolRoadRetryConfirm')
            assert task.produce._tower_algorithm(params) == expected
        assert task.produce._tower_resume_options(task.ctx) == dict(algorithm=expected, resume=True)
    assert opts['偶像之路失败重试次数']['inputs'][0]['default'] == '2'
    apply(task.nodes, opts, '偶像之路必须三星', 'No')
    task.nodes['IdolRoadRetryConfirm']['max_hit'] = 4
    attempts = task.produce._tower_attempts(task.ctx)
    assert (attempts.limit, attempts.target_stars) == (5, 1)


def test_automatic_floor_and_progress_keep_the_prior_settings(task, monkeypatch):
    module = task.produce
    settings = dict(hiro=True, advanced_floors=[8, 12], progress_day='today', existing={'preserved': True})
    task.nodes['IdolRoadFloorOverview']['custom_action_param'] = settings
    enter = Mock()
    monkeypatch.setattr(idol_road_navigation, 'tower_game_day', lambda: 'today')
    monkeypatch.setattr(IdolRoadMaaBattle, 'enter_challengeable_floor', enter)
    assert module.IdolRoadChooseFloor().run(task.ctx, Obj(custom_action_param=json.dumps(settings)))
    run, = enter.call_args.args
    attempts = enter.call_args.kwargs['attempts']
    assert type(run) is tower.TowerRun and run.gave_up_three == [8, 12]
    assert attempts.limit == tower.MAX_TRIES == 3 and attempts.target_stars == 3
    for day, expected in [('today', [8, 10, 12]), ('tomorrow', [10])]:
        monkeypatch.setattr(idol_road_navigation, 'tower_game_day', lambda: day)
        assert module._advance_tower_floor(task.ctx, 10, 'today')
        latest = task.ctx.override_pipeline.call_args.args[0]['IdolRoadFloorOverview']['custom_action_param']
        assert latest == dict(settings, advanced_floors=expected, progress_day=day)
    assert settings['advanced_floors'] == [8, 12]


@pytest.mark.parametrize('algorithm', ['recorded', 'unknown-policy', 'chinai-77'])
def test_tower_resume_cannot_use_an_unknown_or_wrong_mode_policy(task, monkeypatch, algorithm):
    monkeypatch.setattr(task.produce, 'open_exam_host', pytest.fail)
    params = dict(resume=True, algorithm=algorithm)
    assert not task.produce.IdolRoadPolicyBattle.run_challenge(task.ctx, 'IdolRoadResumeBattle', params)


@pytest.mark.parametrize('resume', [False, True])
def test_tower_screen_reuses_the_same_exam_and_its_own_identity(task, monkeypatch, resume):
    module = task.produce
    result = ExamSettlement(2, 8700, None)
    screen = Mock(wraps=maa_exam.run_maa_screen_exam)
    settle = Mock(return_value='next')
    monkeypatch.setattr(ScreenPort, '_capture', lambda self: 'ranking')
    monkeypatch.setattr(ScreenPort, 'overlay', lambda self, frame, **kw: False)
    monkeypatch.setattr(IdolRoadMaaBattle, 'read_hiro_tower_settlement', lambda self, frame: result)
    monkeypatch.setattr(maa_exam, 'run_maa_screen_exam', screen)
    monkeypatch.setattr(IdolRoadMaaBattle, 'settle_hiro_tower', settle)
    cache = idol_road_navigation.TowerLoadoutCache
    if resume:
        active = Obj(overview=Obj(layer=17, idol_name='花海咲季'), idol=Obj(idol_card_id='i_card-hski-3-018'))
        monkeypatch.setattr(cache, 'active_loadout', lambda self: active)
        apply(task.nodes, data('interface.json')['option'], '偶像之路出牌策略', 'UINet 2.1')
        params = module._tower_resume_options(task.ctx)
        assert module.IdolRoadPolicyBattle.run_challenge(task.ctx, 'IdolRoadResumeBattle', params)
    else:
        monkeypatch.setattr(cache, 'screen_challenge', lambda self: dict(layer=17, idol='花海咲季', count=0))
        node = task.nodes['IdolRoadAuto']['action']['param']
        argv = Obj(node_name='IdolRoadAuto', custom_action_param=node['custom_action_param'])
        assert getattr(module, node['custom_action'])().run(task.ctx, argv)
    screen.assert_called_once()
    host = screen.call_args.args[0]
    assert host.last_settled_layer == 17 and host.screen_idol_name == '花海咲季'
    assert screen.call_args.kwargs['policy'] == ('hiro-screen' if resume else 'recommended')
    assert screen.call_args.kwargs['opening_drinks'] is not resume
    settle.assert_called_once()
    assert settle.call_args.args[0] is result and type(settle.call_args.kwargs['screen_run']) is tower.TowerRun


def test_offline_search_does_not_borrow_a_controller(task, monkeypatch):
    from agent.idol_road_search import workflow

    options = data('interface.json')['option']
    apply(task.nodes, options, '偶像之路运行模式', 'auto')
    apply(task.nodes, options, '偶像之路高分操作')
    name, = task.nodes['IdolRoad']['next']
    node = task.nodes[name]
    store = Mock()
    store.get.return_value = Obj(number=1, document={})
    store.seed.return_value = 17
    plan = Mock()
    monkeypatch.setattr(workflow, 'Archive', lambda _: store)
    monkeypatch.setattr(workflow, '_plan', plan)
    monkeypatch.setattr(workflow, 'TowerEngine', Mock())
    monkeypatch.setattr(task.produce, 'open_exam_host', pytest.fail)
    argv = Obj(custom_action_param=node['custom_action_param'])
    assert getattr(task.produce, node['custom_action'])().run(task.ctx, argv)
    assert plan.call_count == 1 and plan.call_args.args[3].mode == 'search'


def test_tower_native_restore_and_result_share_the_selected_floor(task, monkeypatch):
    module = task.produce
    apply(task.nodes, data('interface.json')['option'], '偶像之路出牌策略', 'UINet 1.1')
    active = Obj(overview=Obj(layer=19, max_stamina=45, idol_name='花海咲季'), idol=Obj(idol_card_id='i_card-hski-3-018'))
    restored = Obj(pending_action=None, request=Obj(state=Obj(score=9999)), record_final_score=Mock())

    def restore(battle, algorithm, size, cache):
        battle._restored_exam_box = restored
        battle.loadout = active
        battle.algorithm = algorithm
        return True

    result = ExamSettlement(1, 12345, None)
    native = Mock(wraps=maa_exam.run_maa_exam)
    settle = Mock(return_value='next')
    monkeypatch.setattr(NativePort, '_capture', lambda self: 'ranking')
    monkeypatch.setattr(NativePort, 'overlay', lambda self, frame, **kw: False)
    monkeypatch.setattr(IdolRoadMaaBattle, 'result_page_ready', lambda self, frame: frame == 'ranking')
    monkeypatch.setattr(IdolRoadMaaBattle, 'read_result_page', lambda self, frame: dict(rank=1, score=12345))
    monkeypatch.setattr(IdolRoadMaaBattle, 'restore_tower_position', restore)
    monkeypatch.setattr(IdolRoadMaaBattle, 'settle_hiro_tower', settle)
    monkeypatch.setattr(maa_exam, 'run_maa_exam', native)
    monkeypatch.setattr(maa_exam, 'run_maa_screen_exam', pytest.fail)
    assert module.IdolRoadPolicyBattle.run_challenge(task.ctx, 'IdolRoadResumeBattle', module._tower_resume_options(task.ctx))
    native.assert_called_once()
    assert native.call_args.args[1] is restored and native.call_args.kwargs['label'] == 'tower-19'
    assert settle.call_args.args[0].score == 12345
    restored.record_final_score.assert_called_once_with(12345, observed_result=True)
    monkeypatch.setattr(idol_road_navigation.TowerLoadoutCache, 'active_loadout', lambda self: active)
    monkeypatch.setattr(IdolRoadMaaBattle, 'capture', lambda self: 'ranking')
    monkeypatch.setattr(IdolRoadMaaBattle, 'read_hiro_tower_settlement', lambda self, frame: result)
    assert module.IdolRoadResultContinue().run(task.ctx, Obj(node_name='IdolRoadResumeRanking'))
    assert type(settle.call_args.kwargs['screen_run']) is tower.TowerRun
    assert settle.call_args.args[0] is result and native.call_count == 1


@pytest.mark.parametrize('name,source,profile,label', [
    ('HIF 锁种跟踪', 'tasks/produce.json', 'produce-007', 'qualify-1'),
    ('HIF 锁种跟踪', 'tasks/produce.json', 'produce-008', 'r2'),
    ('偶像之路锁种跟踪', 'interface.json', 'tower', 'tower-17'),
])
def test_tracker_switch_reaches_native_session_without_changing_strategy(task, monkeypatch, name, source, profile, label):
    from agent.exam_tracker import shadow, observe_exam

    opts = data(source)['option']
    assert opts[name]['default_case'] == 'No'
    native = Obj(exam=dict(produce=profile), tracker=None)
    host = Obj(context=task.ctx, native_session=native, loadout=Obj(overview=Obj(layer=17)), algorithm='uinet-2.1')
    observer = Mock()
    monkeypatch.setattr(shadow.Observer, 'notice', observer)
    policy = Mock(return_value=('only-legal-action',))
    bridge = maa_exam.MaaExam(Obj(), host, None, policy)
    for setting in ('No', 'Yes', 'No'):
        enabled = setting == 'Yes'
        monkeypatch.setenv('GKH_EXAM_TRACKER', '' if enabled else 'shadow')
        apply(task.nodes, opts, name, setting)
        observer.reset_mock()
        with observe_exam(bridge, label, Obj()):
            assert (native.tracker is not None) is enabled
            assert native.tracker is bridge.tracker
            assert bridge.legal(Obj()) == ('only-legal-action',)
            assert host.algorithm == 'uinet-2.1'
        assert native.tracker is bridge.tracker is None and bridge.legal is policy
        assert any(call.args[0] == 'visible' for call in observer.call_args_list) is enabled


def test_entry_text_and_defaults_are_available_in_both_shipped_languages():
    interface = data('interface.json')
    assert set(interface['languages']) == {'zh-CN', 'zh-Hant'}
    opts = {key: value for key, value in interface['option'].items() if key.startswith('偶像之路')}
    opts.update(data('tasks/produce.json')['option'])
    opts.update(data('tasks/produce_cn.json')['option'])
    assert opts['培育难度']['default_case'] == '初'
    assert opts['初／NIA 出牌策略']['default_case'] == '游戏推荐'
    assert opts['HIF 推进模式']['default_case'] == 'HIF 关闭'
    assert opts['HIF 编成方式']['default_case'] == '游戏套组'
    assert opts['Hiro 开局方式']['default_case'] == 'new'
    assert opts['偶像之路运行模式']['default_case'] == 'climb'
    assert opts['偶像之路重新锁种']['default_case'] == 'No'
    keys = set()
    for option in opts.values():
        for item in [option, *option.get('cases', ()), *option.get('inputs', ())]:
            for key in ('label', 'description', 'doc', 'pattern_msg'):
                if item.get(key, '').startswith('$'):
                    keys.add(item[key][1:])
        assert not any('model_path' in item['name'] for item in option.get('inputs', ()))
    for language in interface['languages'].values():
        labels = data(language)
        assert keys and all(labels[key] for key in keys)


@pytest.mark.parametrize('manual', [False, True])
def test_existing_nia_start_respects_manual_auditions(task, monkeypatch, manual):
    from agent.route import cultivation_run

    nodes = task.nodes
    opts = data('tasks/produce.json')['option']
    apply(nodes, opts, '培育难度', 'NIA')
    apply(nodes, opts, '「NIA」难度', 'MASTER')
    apply(nodes, opts, '初／NIA 出牌策略', 'UINet 2.1')
    if manual:
        apply(nodes, opts, '启用试镜手动接管', '三镜')
    name, = nodes['ProduceLauncher']['next']
    entry = CultivationEntry('produce-005', 'i_card-hski-3-018', 42)
    task.produce._cultivation_entries[7] = entry
    run = Mock()
    monkeypatch.setattr(cultivation_run, '_capture_sink', lambda log: None)
    monkeypatch.setattr(cultivation_run, 'run_cultivation_segment', run)
    action = getattr(task.hif, nodes[name]['custom_action'])()
    assert action.run(task.ctx, Obj(task_detail=task.detail)) is manual
    if manual:
        run.assert_not_called()
        assert task.produce._cultivation_entries[7] is entry
    else:
        run.assert_called_once()
        args = run.call_args.kwargs
        assert args['mode'] == 'nia' and args['skin'] == entry.idol
        assert callable(args['play_exam']) and 7 not in task.produce._cultivation_entries


@pytest.mark.parametrize('controller', ['adb', 'playcover'])
def test_other_controller_recommendation_keeps_the_maa_scheduler(task, monkeypatch, controller):
    from agent.live_decision import exam_loop

    scheduler = Mock(wraps=exam_loop.run_exam_session)
    monkeypatch.setattr(exam_loop, 'run_exam_session', scheduler)
    monkeypatch.setattr(task.produce, 'open_exam_host', pytest.fail)
    task.ctx.tasker.controller.info['type'] = controller
    task.ctx.tasker.stopping = True
    argv = Obj(task_detail=task.detail, node_name='ProduceCardsFlag', custom_action_param=None)
    task.produce.ProduceCardsAuto().run(task.ctx, argv)
    scheduler.assert_called_once()


@pytest.mark.parametrize('node', ['IdolRoadResumeSaved', 'IdolRoadResumeBattle', 'IdolRoadResumeRanking'])
@pytest.mark.parametrize('previous,selected', [('uinet-2.1', 'gakumas-engine'), ('gakumas-engine', 'UINet 2.1'),
                                                ('gakumas-engine', '推荐出牌')])
def test_pending_tower_receipt_routes_to_original_owner_first(task, monkeypatch, tmp_path, node, previous, selected):
    module = task.produce
    apply(task.nodes, data('interface.json')['option'], '偶像之路出牌策略', selected)
    chosen = module._tower_resume_options(task.ctx)
    cache = idol_road_navigation.TowerLoadoutCache(tmp_path / 'idol-road', 310)
    raw = dict(version=3 if previous == 'gakumas-engine' else 2, active='one',
               committed_position=dict(algorithm=previous, receipt='one', pending=dict(job=22)))
    cache.path.parent.mkdir(exist_ok=True)
    cache.path.write_text(json.dumps(raw))
    calls = []

    class Reached(BaseException):
        pass

    def before_io(kind):
        def stop(*a, **kw):
            calls.append(a[1] if kind == 'battle' else kind)
            raise Reached
        return stop

    monkeypatch.setattr(IdolRoadMaaBattle, 'restore_tower_position', before_io('battle'))
    monkeypatch.setattr(module, '_prepare_engine_resume', before_io('engine'))
    monkeypatch.setattr(IdolRoadMaaBattle, 'tap_visible_control', before_io('dialog'))
    monkeypatch.setattr(idol_road_navigation.TowerLoadoutCache, 'active_loadout', before_io('ranking'))
    with pytest.raises(Reached):
        if node == 'IdolRoadResumeBattle':
            if selected == '推荐出牌':
                module.ProduceCardsAuto()._run_recommended_tower(task.ctx, 'IdolRoadAuto')
            else:
                module.IdolRoadPolicyBattle.run_challenge(task.ctx, node, chosen)
        elif node == 'IdolRoadResumeSaved':
            module.IdolRoadTap().run(task.ctx, Obj(node_name=node))
        else:
            module.IdolRoadResultContinue().run(task.ctx, Obj(node_name=node))
    want = 'engine' if previous == 'gakumas-engine' else ('dialog' if node == 'IdolRoadResumeSaved' else 'ranking')
    assert calls == [previous if node == 'IdolRoadResumeBattle' else want]
    assert json.loads(cache.path.read_bytes()) == raw
    assert module._tower_resume_options(task.ctx) == chosen
