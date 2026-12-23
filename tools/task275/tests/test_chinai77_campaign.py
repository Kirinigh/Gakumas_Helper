from __future__ import annotations

import sys
import json
from types import SimpleNamespace as NS
from pathlib import Path

import pytest

from agent.route import chinai77 as campaign
from agent.route.chinai77_policy import IDOL, PROFILE, MenuPolicy, resource_root
from agent.live_decision.hiro_runtime import hiro_module


@pytest.fixture(scope='module')
def policy():
    if not (resource_root() / 'menu.onnx').is_file():
        pytest.skip('the reviewed optional rule 77 pack is not present')
    return MenuPolicy(resource_root())


def _nodes():
    options = json.loads(Path('assets/tasks/produce.json').read_bytes())['option']
    case, = (row for row in options['HIF 全程方案']['cases'] if row['name'] == PROFILE)
    card, = (row for row in options['倉本千奈卡片']['cases'] if '空と約束' in row['name'])
    settings = options['HIF 千奈资料']
    choices = {'limit_rank': '6', 'potential_rank': '1', 'dearness_level': '37', 'panel_04': '5', 'panel_06': '0'}
    override = settings['pipeline_override']
    attach = override['ProduceHiroHifFinalsSettings']['attach']
    for key in attach:
        if attach[key].startswith('{'):
            attach[key] = choices[attach[key][1:-1]]
    nodes = {**card['pipeline_override'], **case['pipeline_override'], **override}
    # The Maa SDK expands the shorthand recognition override in get_node_data.
    nodes['ProduceChooseIdol'] = {'recognition': {'param': nodes['ProduceChooseIdol']}}
    assert nodes['ProduceHifQualifierBattleSettings']['attach']['algorithm'] == PROFILE == attach['battle_policy']
    return nodes


def _opening(advisor):
    from agent.route.chinai77_formation import _team

    ids = {'s_card-3-0030': 60, 's_card-3-0069': 55, 's_card-2-0007': 50,
           's_card-3-0070': 55, 's_card-3-0099': 40, 's_card-3-0064': 60}
    slots = [dict(support_card_id=card, level=level) for card, level in ids.items()]
    support = _team({}, {'slots': slots[:5]}, slots[-1])
    memories = [dict(card_id=cid, upgrade=1, timing=timing, abilities=[]) for cid, timing in (
        ('p_card-01-men-1_025', 'start'), ('p_card-01-act-2_059', 'start'), ('p_card-01-act-2_001', 'mid'))]
    advisor.tracker.bind_formation(dict(supports=support, memories=memories))
    state = hiro_module('contracts').GameState(mode='produce', produce=dict(
        mode='produce-007', step=1, stamina=40, max_stamina=40, produce_point=230, star=30,
        params=dict(Vo=275, Da=355, Vi=255), growth_permil=dict(Vo=1230, Da=1603, Vi=1484),
        drink_capacity=4, drinks=[]))
    state.page.name = 'ACTION_SELECT'
    state.page_fields = {'complete': True, 'options': [
        dict(option=o) for o in ('special_guidance', 'rest', 'shop', 'gift')]}
    if advisor.hif8:
        from agent.route.chinai77_roster import issued

        icons = hiro_module('vision.memory_icons')
        entries = [dict(card=m, timing=m['timing'], abilities=[], customized=False) for m in memories]
        seen = [dict(slot=i, card=icons.card_key(m['card_id']), known=True) for i, m in enumerate(memories)]
        form = issued(advisor.tracker, support, entries, seen + [dict(slot=3, empty=True)], [], icons)
        advisor.policy.confirm_formation(form)
        # This test roster has no ordinary memory bonuses or ending bonuses.
        # The start-phase active skill gives +3 Da through s_card-3-0030.
        state.produce.update(stamina=37, max_stamina=37, produce_point=30, star=0,
                             params=dict(Vo=75, Da=205, Vi=80), growth_permil=dict(Vo=1100, Da=1374, Vi=1275))
    return state


@pytest.mark.parametrize('engine,strict,menu', [
    ('solver', False, 'legacy'), ('v2', False, 'legacy'), ('v2', True, 'legacy'), ('hybrid', True, 'legacy'),
    ('v3', True, 'legacy'), ('v3', True, 'hif8')])
def test_produce_callback_full_campaign_real_profile_and_five_observed_results(tmp_path, monkeypatch, policy, engine, strict, menu):
    from chinai77_native_fixture import _opening as open_exam
    from chinai77_native_fixture import _receipt, exam_runtime

    from agent.route import hiro_hif, bootstrap, ownership, hiro_product, hiro_hif_exam
    from agent.live_decision.exam_loop import ExamSettlement
    from agent.live_decision.hif_gkms_runtime import load_uinet21

    nodes = _nodes()
    options = json.loads(Path('assets/tasks/produce.json').read_bytes())['option']
    engines = options['HIF 千奈出牌方式']
    assert engines['default_case'] == 'solver'
    cases = [row for opt in options.values() for row in opt.get('cases', ())
             if row['name'] in ('chinai-77', 'HIF ChinAI 77')]
    assert len(cases) == 2 and all('HIF 千奈出牌方式' in c['option'] for c in cases)
    if engine in ('v2', 'hybrid') and not (resource_root() / 'opening-v2').is_dir():
        pytest.skip('requires the optional V2 pack')
    if engine == 'v3' and not (resource_root().parent / 'chinai-hif8/Chinai-GKH').is_dir():
        pytest.skip('requires the optional local HIF8/V3 pack')
    nodes.update(next(c['pipeline_override'] for c in engines['cases'] if c['name'] == engine))
    if menu == 'hif8':
        menus = options['HIF 千奈培育菜单']['cases']
        nodes.update(next(c['pipeline_override'] for c in menus if c['name'] == menu))
    if strict:
        nodes['ProduceChinaiBattleSettings']['attach']['strict'] = True
    task = NS(entry='Produce', status=NS(running=True), task_id=30)
    controller = NS(info={'hwnd': 123}, set_screenshot_target_long_side=lambda width: width == 1280)
    context = NS(tasker=NS(stopping=False, controller=controller), get_node_data=nodes.get,
                 get_task_job=lambda: NS(job_id=30, status=task.status))
    argv = NS(task_detail=task, node_name='ProduceHiroCampaignEntry', custom_action_name='ProduceRunHiroCampaign')
    monkeypatch.setattr(bootstrap, '_product_paths', lambda: (tmp_path / 'hif.json', tmp_path, Path('Maa.exe')))
    monkeypatch.setattr(bootstrap, '_endpoint', lambda *a, **kw: dict(
        game=dict(pid=10, created_at_100ns=20), maa=dict(created_at_100ns=24)))
    monkeypatch.setattr(bootstrap, '_instance_endpoint', lambda value: value)
    writes = []
    monkeypatch.setattr(ownership, 'write_hif_record', lambda path, report, **kw: writes.append(json.loads(json.dumps(report))))
    calls, scores = [], []
    host_model = None if strict else load_uinet21(native_rules=True)
    if strict:
        monkeypatch.setattr('agent.live_decision.high_score.policy_factory._native_network',
                            lambda *a, **kw: pytest.fail('ChinAI acceptance must not use a host decision model'))

    def no_input(*a, **kw):
        pytest.fail('no controller input or captures are permitted')

    def open_host(context, log, *, factory, **kwargs):
        return factory(context, no_input, log=log, client_size=(720, 1280)), {}

    def simulated_exam(battle, *, hiro_session):
        assert battle.session is hiro_session and battle.algorithm == PROFILE
        advisor = campaign.current_campaign()
        entry = battle.entry
        if engine == 'v3':
            label = ('qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2')[len(calls)]
            advisor.details.setdefault('exam_inputs', {})[label] = dict(panel=dict(Vo=1400, Da=1800, Vi=1290))
        calls.append((entry.produce, entry.idol, entry.round_key))
        # Use distinct V2 action embeddings for this handoff test. A separate
        # test exercises collisions that require 77 from the first choice.
        options = dict(hand=('25', '27', '13')) if engine == 'hybrid' else {}
        box, session, frame, counters = open_exam(exam_runtime(advisor), entry.produce, entry.round_key,
                                                  advisor, model=host_model, **options)
        for _ in range(frame.turns):
            before = box.request
            legal = session.legal_actions(before, frame)
            action = box.choose(before, legal)
            assert action in legal
            step, frame, attribute = _receipt(session, before, action, frame)
            if step is None:
                box.finish_on_observed_result(before.state, action, frame.score)
                assert box.final_score == frame.score
                if engine == 'v3':
                    assert counters['opening_v3'] > 0 and counters['gkms77'] == counters['host'] == 0
                    assert counters['last']['rates'] == 'matched'
                    assert counters['last']['model_phase'] == 'late_policy'
                    assert counters['progress']['observed_transitions'] == counters['opening_v3'] - 1
                    assert not counters['progress'].get('dispatched')
                    assert counters['combination'] + counters['late_policy'] == counters['opening_v3']
                    assert counters['handoff'] == 'no_verified_unique_state_or_replay'
                elif engine == 'v2':
                    assert counters['opening_v2'] > 0 and counters['gkms77'] == counters['host'] == 0
                elif engine == 'hybrid':
                    assert counters['opening_v2'] == 1 and counters['gkms77'] > 0 and not counters['host']
                    assert counters['progress']['displayed_score'] == frame.score
                else:
                    assert counters['gkms77'] > 0 and 'opening_v2' not in counters
                scores.append(frame.score)
                return ExamSettlement(1, frame.score, None)
            box.observe_transition(before.state, action, step)
            session.observed_types.append(attribute)
        pytest.fail('simulation failed to settle')

    monkeypatch.setitem(sys.modules, 'custom.action.produce', NS(_open_idol_road_maa=open_host))
    monkeypatch.setitem(sys.modules, 'custom.action.live_decision',
                        NS(_ocr_live_score=no_input, _locate_live_self_rank=no_input))
    monkeypatch.setattr(hiro_hif_exam.HifMaaExam, 'run_cultivation', simulated_exam)
    monkeypatch.setattr(hiro_hif, '_read_hiro_memory', lambda *_: (2222, 837, 1591))

    def run(device, ocr, *, mode, play_exam, **kw):
        assert kw['reward_policy'] == 'hiro'
        advisor = campaign.current_campaign()
        advisor.begin_segment(mode)
        if mode == 'main':
            assert writes[-1]['qualifier_memory'] == [2222, 837, 1591]
            session = NS(state=NS(pending_review=[], produce={'mode': 'produce-008'}),
                         trace=NS(mode='main', seq=2))
            for label in ('r1', 'r2'):
                play_exam(None, label, session, None)
            return
        assert mode == 'qualify'
        state = _opening(advisor)
        from agent.route.hiro_cultivation import _replace

        deciders = hiro_module('brain.deciders')
        invalid = deciders._invalid_decision
        with _replace(hiro_module('brain.plugin_gate'), 'produce_decide', advisor.produce_decide):
            engine = deciders.ProduceDeciders(NS(idol_id=IDOL, playbook=None))
            decision = engine.decide('ACTION_SELECT', state)
        assert decision and decision.plugin == PROFILE, advisor.details['issues']
        assert 'idol_card_id' not in state.produce
        state.page_fields['complete'] = False
        if strict:
            from agent.route.chinai77_strict import ChinaiAcceptanceError
            with _replace(hiro_module('brain.plugin_gate'), 'produce_decide', advisor.produce_decide):
                with pytest.raises(ChinaiAcceptanceError, match='ACTION_SELECT'):
                    engine.decide('ACTION_SELECT', state)
            assert writes[-1]['chinai77']['unresolved']['area'] == 'ACTION_SELECT'
        else:
            assert advisor.produce_decide('ACTION_SELECT', state, None, {}, context=None, invalid=invalid,
                                          mode='hif', idol=IDOL)[0] is None
        session = NS(state=NS(pending_review=[], produce=state.produce), trace=NS(mode='qualify', seq=3))
        for label in ('qualify-1', 'qualify-2', 'qualify-3'):
            play_exam(None, label, session, None)

    monkeypatch.setattr(hiro_hif, 'run_hiro_cultivation', run)
    report = hiro_product.run_hiro_product(context, argv, campaign=True, log=lambda _: None)
    assert report['status'] == 'settled' and campaign.current_campaign() is None
    assert report['chinai77']['engine'] == engine
    if menu == 'hif8':
        detail = report['chinai77']['hif8']
        assert detail['calls'] == 1 and detail['stages'] == dict(selection=1)
        assert detail['last']['model'] == 'sora.hif8.events.v2'
        assert detail['roster']['supports'][-1]['rental'] and len(detail['roster']['memories']) == 3
    else:
        assert 'hif8' not in report['chinai77']
    assert report['exam_policies'] == {'qualify': PROFILE, 'main': PROFILE}
    assert calls == [('produce-007', IDOL, phase) for phase in ('mid1', 'mid2', 'final')] + [
        ('produce-008', IDOL, phase) for phase in ('mid1', 'final')]
    actual = [x for x in report['exams'] if x['event'] == 'cultivation_exam_result']
    assert [x['label'] for x in actual] == ['qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2']
    assert [x['score'] for x in actual] == scores and len(report['chinai77']['battle']) == 5
    assert all(x['algorithm'] == PROFILE for x in actual)
    print('Simulated HIF results', scores, report['chinai77']['battle'])
    assert report['chinai77']['menus']['ACTION_SELECT'] == dict(chinai=1, hiro=int(not strict))
    if strict:
        assert report['chinai77']['strict'] is True
        source = 'opening_v3' if engine == 'v3' else 'opening_v2'
        assert all(row[source] and bool(row['gkms77']) == (engine == 'hybrid') and not row['host']
                   for row in report['chinai77']['battle'].values())
    assert writes[-1]['chinai77']['state']['exams']['r1']['score'] == actual[-2]['score']
    assert not report['inputs']
    assert not any(k.startswith(('qualify-', 'r1:', 'r2:')) for k in report['chinai77']['issues'])
