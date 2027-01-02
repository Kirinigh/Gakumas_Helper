"""Exercise the real Produce callback with in-memory payments and no display."""

import json
from types import SimpleNamespace as Obj
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import pytest
from test_live_core_entry import data, apply
from test_live_core_entry import task as task
from test_hif_formation_ui import active_settings

from agent.route import hif_campaign, campaign_entry
from agent.production.runtime import opening
from agent.production.loop.errors import ResumeBlocked


@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
@pytest.mark.parametrize('route', ['初', 'NIA', '初 LEGEND', 'HIF 選抜試験自动', 'HIF Hiro 全流程', 'HIF（提前支持）'])
def test_count_and_ap_keep_separate_scopes_and_presets(variant, route):
    options = data('tasks/produce.json')['option']
    selection = {'培育难度': route, 'HIF 推进模式': 'HIF UINet 2.1'}
    classic = route in ('初', 'NIA')
    key = '培育次数' if classic else '整局培育次数'
    hidden = '整局培育次数' if classic else '培育次数'
    selection[hidden] = {'produce_times': '0'}
    choices = options['HIF 推进模式' if route == 'HIF（提前支持）' else '培育难度']['cases']
    row = next(c for c in choices if c['name'] == ('HIF UINet 2.1' if route == 'HIF（提前支持）' else route))
    assert row['option'][row['option'].index(key) + 1] == '使用体力药'
    assert options[key]['type'] == 'input' and '手动输入培育次数' not in options
    for choice, expected in [(None, 3), ('1', 1), ('2', 2), ('6', 6), ('0', None), ('17', 17)]:
        settings = selection | ({key: {'produce_times': choice}} if choice is not None else {})
        visible, fields = active_settings(variant, settings)
        assert {'使用体力药', key} <= visible and hidden not in visible
        assert ('允许战败' in visible) == route.startswith('HIF')
        assert fields['ProduceHifAcceptDefeatSettings']['accept'] is False
        context = Obj(get_node_data=lambda name: dict(attach=fields[name]))
        assert campaign_entry.cultivation_count(context) == expected


@pytest.mark.parametrize('mode', ['HIF 選抜試験', 'HIF（提前支持）'])
def test_no_count_for_inactive_or_preparation_routes(mode):
    visible, fields = active_settings('produce', {'培育难度': mode, '整局培育次数': {'produce_times': '0'}, '允许战败': 'Yes'})
    assert not visible.intersection({'整局培育次数', '允许战败', '使用体力药'})
    assert fields['ProduceCampaignCountSettings']['runs'] == 1
    assert fields['ProduceHifAcceptDefeatSettings']['accept'] is False


@pytest.mark.parametrize('value', [False, True, '00', '-1', -2, None, 0.0, 2.5, '∞', '', 'invalid'])
def test_unlimited_is_never_inferred_from_a_bad_count(value):
    with pytest.raises(ValueError, match='培育次数'):
        campaign_entry.cultivation_count(Obj(get_node_data=lambda _: dict(attach={'runs': value})))


def _set_count(nodes, route, value):
    key = '培育次数' if route in ('初', 'NIA') else '整局培育次数'
    _, fields = active_settings('produce', {'培育难度': route, 'HIF 推进模式': 'HIF UINet 2.1',
                                            key: {'produce_times': value}})
    resolved = fields['ProduceCampaignCountSettings']['runs']
    assert int(resolved) == int(value)
    nodes['ProduceCampaignCountSettings']['attach'] = {'runs': int(resolved)}


def _options(task, route, *, count, accept, resume=False):
    n, opts = task.nodes, data('tasks/produce.json')['option']
    apply(n, opts, '培育难度', route)
    if route in ('初', 'NIA'):
        apply(n, opts, f'「{route}」难度')
        apply(n, opts, '初／NIA 出牌策略', 'UINet 2.1')
        apply(n, opts, 'Hiro 从主页开始', 'Hiro 全流程')
    if route == '初 LEGEND':
        apply(n, opts, '初 LEGEND 出牌策略', 'UINet 2.1')
    if route == 'HIF（提前支持）':
        apply(n, opts, 'HIF 推进模式', 'HIF UINet 2.1')
    if route.startswith('HIF'):
        apply(n, opts, '允许战败', 'Yes' if accept else 'No')
    if resume:
        apply(n, opts, 'Hiro 开局方式', 'resume')
    _set_count(n, route, count)
    apply(n, opts, '使用体力药', 'No')
    card = apply(n, data('tasks/produce_cn.json')['option'], '花海咲季卡片-zh_CN', '花海咲季(荆棘之路)')
    params = card['pipeline_override']['ProduceChooseIdol']['custom_recognition_param']
    n['ProduceChooseIdol'] = dict(recognition=dict(param=dict(custom_recognition_param=json.dumps(params))))
    name, = n['LocalDataConfigureProduce']['next']
    node = n[name]
    return Obj(task_detail=task.detail, node_name=name, custom_action_name=node['custom_action'],
               custom_action_param=json.dumps(node.get('custom_action_param', {})))


def _harness(task, monkeypatch, *, end='settled', refill=False, scene='HIF_ROUND_INTERVAL'):
    landing = Obj()
    rt = Obj(screen=Obj(shot=lambda: landing), clock=lambda: 0.,
             classify=lambda _: Obj(name=scene, fields={}))
    # A resumed, paid final checks the real AP-dialog template even on
    # ordinary frames. Keep that check active and supply a non-dialog image.
    landing.img = np.full((1280, 720, 3), 73, dtype=np.uint8)
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(rt))
    monkeypatch.setattr(opening, 'on_finals_page', lambda f: f is landing and bool(visits) and visits[-1][0] == 'qualify')
    monkeypatch.setattr(opening, 'on_finals_step1', lambda _: False)
    monkeypatch.setattr(opening, 'at_finals_entry', lambda _: True)
    monkeypatch.setattr(hif_campaign, '_memory_columns', lambda *a, **kw: (2111, 1333, 999))
    monkeypatch.setattr(campaign_entry.finish, 'finish_produce_end', lambda *_a, **_kw: True)
    monkeypatch.setattr(campaign_entry, 'at_produce_scenario', lambda _: True)
    visits, paid = [], []

    def opened(self, runtime, mode, **kw):
        assert callable(self.refill) is refill and mode not in self.starts
        paid.append(mode)
        self.starts[mode] = dict(job_id=len(paid), sdk_success=True, quoted_ap=dict(cost=20))
        self.persist(self.starts)

    def segment(device, ocr, *, enter, mode, log, **kw):
        device.authorise()
        visits.append((mode, bool(enter), getattr(device, 'accept_hif_defeat', False)))
        assert len(visits) <= 12, 'unexpected repeated entry'
        if enter:
            enter(rt)
        if end == 'blocked':
            raise ResumeBlocked('已提交，等待实际结果')
        if end == 'quit':
            task.ctx.tasker.stopping = True
        if end == 'unconfirmed':
            device.route_receipts.report['route_pending'] = dict(page='HIF_EXAM_RESULT')
        if end == 'eliminated' and mode == 'qualify':
            log(dict(event='exam_failed', exam='qualify-3'))
        if mode == 'main':
            log(dict(event='exam_retry', exam='r2', retry_kind='free'))
            log(dict(event='finals_round_result', exam='r2', page_kind='final',
                     finals_round=2, score=810486, rank=3, round_score=358288, outcome='defeat'))
            if end == 'defeat':
                log(dict(event='exam_failed', exam='r2'))

    monkeypatch.setattr(campaign_entry.CultivationOpening, 'enter', opened)
    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', segment)
    monkeypatch.setattr(campaign_entry, 'run_cultivation_segment', segment)
    return visits, paid


@pytest.mark.parametrize('expanded', [True, False])
def test_infinite_keeps_refill_opt_in_and_account_scope(task, monkeypatch, expanded):
    from agent.production.state import idol_locks

    args = _options(task, 'HIF Hiro 全流程', count='0', accept=False)
    apply(task.nodes, data('tasks/produce.json')['option'], '使用体力药', 'Yes')
    if expanded:
        node = task.nodes['ProduceLackAP']
        node['next'] = [dict(name=node['next'])]
    visits, paid = _harness(task, monkeypatch, refill=True)
    observed = []

    def log(row):
        if row['event'] == 'cultivation_batch':
            if row['index'] == 1:
                idol_locks.remember_profile('profile-of-current-task')
            observed.append(idol_locks.current_account())
        if len(observed) == 2 and row['event'] == 'finals_round_result':
            task.ctx.tasker.stopping = True

    with idol_locks.cultivation_profile():
        idol_locks.remember_profile('outer')
        campaign_entry.run_campaign(task.ctx, args, campaign=True, log=log)
        assert idol_locks.current_account() == 'outer'
    assert observed == ['profile-of-current-task'] * 2
    assert len(visits) == 4 and paid == ['qualify', 'main'] * 2


@pytest.mark.parametrize('route,segments', [
    ('初', ['hajime']), ('NIA', ['nia']), ('初 LEGEND', ['hajime']),
    ('HIF 選抜試験自动', ['qualify']), ('HIF（提前支持）', ['main']), ('HIF Hiro 全流程', ['qualify', 'main']),
])
def test_entries_repeat_complete_runs_and_keep_separate_receipts(task, monkeypatch, route, segments):
    args = _options(task, route, count='2', accept=True)
    visits, paid = _harness(task, monkeypatch, end='defeat')
    assert task.hif.ProduceRunHiroCampaign().run(task.ctx, args) is False
    assert visits == [(s, True, route.startswith('HIF')) for s in segments] * 2
    assert paid == segments * 2
    rows = [r for r in task.records if r['status'] == 'settled']
    assert [r['batch'] for r in rows] == [dict(index=1, limit=2), dict(index=2, limit=2)]
    assert len({r['trace_run'] for r in rows}) == 2
    assert [[j['job_id'] for j in r['starts'].values()] for r in rows] == [
        list(range(1, len(segments) + 1)), list(range(len(segments) + 1, 2 * len(segments) + 1))]
    if 'main' in segments:
        for row in rows:
            assert row['defeat'] == {'exam': 'r2'}
            assert [e['score'] for e in row['exams'] if e['event'] == 'finals_round_result'] == [810486]


def test_qualifier_only_follows_live_rotation_without_losing_the_task_owner(task, monkeypatch):
    from agent.route import bootstrap

    args = _options(task, 'HIF 選抜試験自动', count='1', accept=True)
    visits, paid = _harness(task, monkeypatch)
    endpoint = bootstrap._endpoint
    size = (720, 1280)
    created = 310

    def verified(*args, **kwargs):
        current = endpoint(*args, **kwargs)
        return dict(current, game=dict(current['game'], observed_client_size=size, created_at_100ns=created))

    def rotate(device, ocr, *, mode, **kwargs):
        nonlocal size, created
        assert mode == 'qualify'
        for size in ((720, 1280), (1280, 720), (720, 1280)):
            device.authorise()
            if size[0] > size[1]:
                assert device._window_size() == size
        created += 1
        with pytest.raises(ValueError, match='endpoint changed'):
            device.authorise()
        created -= 1
        visits.append(mode)

    monkeypatch.setattr(bootstrap, '_endpoint', verified)
    monkeypatch.setattr(bootstrap, '_maa_client_size', lambda _: size)
    monkeypatch.setattr(campaign_entry, 'run_cultivation_segment', rotate)
    campaign_entry.run_campaign(task.ctx, args, campaign=True, hif_segment='qualify', log=lambda _: None)
    assert visits == ['qualify'] and not paid


@pytest.mark.parametrize('allow', [True, False])
def test_eliminated_qualifier_never_starts_finals(task, monkeypatch, allow):
    args = _options(task, 'HIF Hiro 全流程', count='2', accept=allow)
    visits, paid = _harness(task, monkeypatch, end='eliminated')
    task.hif.ProduceRunHiroCampaign().run(task.ctx, args)
    assert paid == ['qualify'] * (2 if allow else 1)
    assert task.records[-1]['status'] == ('settled' if allow else 'stopped')
    assert not any(s == 'main' for s, _, _ in visits)


@pytest.mark.parametrize('end', ['blocked', 'unconfirmed', 'quit'])
def test_unlimited_never_restarts_after_a_technical_stop(task, monkeypatch, end):
    args = _options(task, 'HIF 選抜試験自动', count='0', accept=True)
    visits, paid = _harness(task, monkeypatch, end=end)
    if end == 'blocked':
        with pytest.raises(ResumeBlocked):
            campaign_entry.run_campaign(task.ctx, args, campaign=True, hif_segment='qualify', log=lambda _: None)
    else:
        result = campaign_entry.run_campaign(task.ctx, args, campaign=True, hif_segment='qualify', log=lambda _: None)
        if end == 'unconfirmed':
            assert result['status'] == 'stopped' and '回执' in result['reason']
            assert task.records[-1]['status'] == 'stopped'
    assert len(visits) == 1 and paid == ['qualify']


def test_unlimited_has_no_synthetic_cap_and_stops_between_runs(task, monkeypatch):
    args = _options(task, 'HIF Hiro 全流程', count='0', accept=True)
    visits, paid = _harness(task, monkeypatch)
    progress = []

    def log(row):
        if row['event'] == 'cultivation_batch':
            progress.append(row['index'])
        if len(progress) == 3 and row['event'] == 'finals_round_result':
            task.ctx.tasker.stopping = True

    report = campaign_entry.run_campaign(task.ctx, args, campaign=True, log=log)
    assert progress == [1, 2, 3] and report['batch']['limit'] is None
    assert len(visits) == 6 and paid == ['qualify', 'main'] * 3


def test_resume_of_confirmed_qualifier_defeat_does_not_look_for_finals(task, monkeypatch, tmp_path):
    args = _options(task, 'HIF Hiro 全流程', count='2', accept=True, resume=True)
    visits, paid = _harness(task, monkeypatch, scene='HIF_EXAM_RESULT')
    monkeypatch.setattr(hif_campaign, '_resume_entry', lambda *a: None)
    chained = hif_campaign._chained_finals_page
    monkeypatch.setattr(hif_campaign, '_chained_finals_page', lambda rt: pytest.fail('defeat has no finals page')
                        if len(visits) == 1 else chained(rt))
    key = 'hiro-31-310-5-maa-19'
    old = dict(run_id=key, produce='produce-007', trace_run=key, status='stopped', batch=dict(index=1, limit=2),
               defeat=dict(exam='qualify-2'), starts=dict(qualify=dict(job_id=10, sdk_success=True)),
               idol='i_card-hski-3-018', exam_policies=dict(qualify='uinet-2.1'))
    (tmp_path / f'result-{key}.json').write_text(json.dumps(old), encoding='utf-8')
    campaign_entry.run_campaign(task.ctx, args, campaign=True, log=lambda _: None)
    assert visits == [('qualify', False, True), ('qualify', True, True), ('main', True, True)]
    assert paid == ['qualify', 'main']
    assert [r.get('finals_skipped') for r in task.records if r['status'] == 'settled'] == [
        'qualifier_eliminated', None]


def test_resume_counts_current_game_and_does_not_repay_qualifier(task, monkeypatch, tmp_path):
    args = _options(task, 'HIF Hiro 全流程', count='3', accept=False, resume=True)
    visits, paid = _harness(task, monkeypatch)
    key = 'hiro-31-310-5-maa-19-loop-2'
    starts = {m: dict(job_id=n, sdk_success=True, quoted_ap=dict(cost=20))
              for n, m in enumerate(('qualify', 'main'), 41)}
    old = dict(run_id=key, produce='produce-007', trace_run=key, status='stopped', batch=dict(index=2, limit=3),
               idol='i_card-hski-3-018', starts=starts, exam_policies=dict(main='hif-gkms-uinet21-trial-v1'))
    path = Path(tmp_path) / f'result-{key}.json'
    path.write_text(json.dumps(old), encoding='utf-8')
    campaign_entry.run_campaign(task.ctx, args, campaign=True, log=lambda _: None)
    settled = [row for row in task.records if row['status'] == 'settled']
    assert [row['batch']['index'] for row in settled] == [2, 3]
    assert settled[0]['starts'] == starts and settled[0]['trace_run'] == key
    assert settled[1]['trace_run'] != key
    assert visits == [('main', False, False), ('qualify', True, False), ('main', True, False)]
    assert paid == ['qualify', 'main']


@pytest.mark.parametrize('choice', ['1', '2', '0'])
@pytest.mark.parametrize('mode', ['初', 'NIA'])
def test_classic_launcher_returns_to_its_own_loop_after_the_last_exam(task, monkeypatch, mode, choice):
    from agent.route import cultivation_run
    from agent.live_decision.cultivation_maa_exam import CultivationEntry

    n, opts = task.nodes, data('tasks/produce.json')['option']
    apply(n, opts, '培育难度', mode)
    apply(n, opts, f'「{mode}」难度', 'MASTER')
    apply(n, opts, '初／NIA 出牌策略', 'UINet 2.1')
    _set_count(n, mode, choice)
    name, = n['ProduceLauncher']['next']
    produce = n['ProduceCultivationScenarioSettings']['attach']['produce']
    task.produce._cultivation_entries[7] = CultivationEntry(produce, 'i_card-hski-3-018', 42)
    reached = []
    monkeypatch.setattr(cultivation_run, '_capture_sink', lambda log: None)
    monkeypatch.setattr(cultivation_run, 'run_cultivation_segment', lambda *a, **kw: reached.append(kw['mode']))
    action = getattr(task.hif, n[name]['custom_action'])()
    assert action.run(task.ctx, Obj(task_detail=task.detail, node_name=name)) is (choice != '1')
    assert reached == ['hajime' if mode == '初' else 'nia']
    if choice == '1':
        task.ctx.override_pipeline.assert_not_called()
    else:
        task.ctx.override_pipeline.assert_called_once_with({name: {'next': ['ProduceLoop', 'ProduceComplete']}})


@pytest.mark.parametrize('bad', [
    {'score': 800000}, {'round_score': 358200}, {'rank': 2}, {'outcome': '合格'}, {'finals_round': 1}, {'rank': None},
])
def test_blurred_final_uses_only_a_matching_last_result_and_never_changes_visible_numbers(bad):
    from agent.route.hif_exam import covered_final_score

    prior = dict(event='finals_round_result', exam='r2', page_kind='final', finals_round=2, rank=3,
                 score=810486, round_score=358288, outcome='defeat')
    covered = dict(kind='final', finals_round=2, score=810486, rank=3, round_score=None, outcome='敗退')
    assert covered_final_score(prior, covered) == dict(prior, result_source='same-save-ranking')
    assert covered_final_score(prior, dict(covered, **bad)) is None
    assert covered_final_score(dict(prior, event='exam_retry'), covered) is None
    assert covered['round_score'] is None and 'result_source' not in prior


@pytest.mark.parametrize('phase', ['retrying', 'ordinary'])
def test_end_confirmation_never_replays_a_pending_retry(tmp_path, monkeypatch, phase):
    from agent.route import cultivation_run
    from agent.production.runtime import interrupts

    row = dict(page='HIF_FINALS_RANKING', phase='retrying') if phase == 'retrying' else None
    receipts = Obj(report={}, pending=row)
    rt = Obj(clock=lambda: 0., sleep=lambda _: None, interrupts=(interrupts.retry_end_confirm,),
             raw_device=Obj(route_receipts=receipts, accept_hif_defeat=True))
    _, core = cultivation_run._new_runtime(
        rt, cultivation_run._Trace(tmp_path, 'main', lambda _: None, None), mode='main', difficulty=None,
        skin='i_card-skin-amao-3-000', main_attr='Vo', play_exam=pytest.fail,
        fallback=None, log=lambda _: None, retry=True, reward_policy='hiro',
    )
    assert bool(core._end_produce_blocked('r2', None)) == (phase == 'retrying')
    assert receipts.pending is row
