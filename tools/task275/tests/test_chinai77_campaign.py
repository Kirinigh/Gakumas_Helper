from __future__ import annotations

import sys
import json
from types import SimpleNamespace as NS
from pathlib import Path

import pytest

from agent.route import chinai77 as campaign
from agent.production import contracts
from agent.production.brain import deciders, plugin_gate
from agent.route.chinai77_policy import IDOL, PROFILE, MenuPolicy, resource_root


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
    state = contracts.GameState(mode='produce', produce=dict(
        mode='produce-007', step=1, stamina=40, max_stamina=40, produce_point=230, star=30,
        params=dict(Vo=275, Da=355, Vi=255), growth_permil=dict(Vo=1230, Da=1603, Vi=1484),
        drink_capacity=4, drinks=[]))
    state.page.name = 'ACTION_SELECT'
    state.page_fields = {'complete': True, 'options': [
        dict(option=o) for o in ('special_guidance', 'rest', 'shop', 'gift')]}
    return state


@pytest.mark.parametrize('engine,strict', [
    ('solver', False), ('v2', False), ('v2', True), ('hybrid', True)])
def test_produce_callback_full_campaign_real_profile_and_five_observed_results(tmp_path, monkeypatch, policy, engine, strict):
    from chinai77_native_fixture import _opening as open_exam
    from chinai77_native_fixture import _receipt, exam_runtime

    from agent.route import hif_exam, bootstrap, ownership, hif_campaign, campaign_entry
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
    nodes.update(next(c['pipeline_override'] for c in engines['cases'] if c['name'] == engine))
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

    def simulated_exam(battle, *, exam_session):
        assert battle.session is exam_session and battle.algorithm == PROFILE
        advisor = campaign.current_campaign()
        entry = battle.entry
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
                if engine == 'v2':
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

    monkeypatch.setattr('agent.live_decision.live_core.device.open_exam_host', open_host)
    monkeypatch.setitem(sys.modules, 'custom.action.live_decision',
                        NS(_ocr_live_score=no_input, _locate_live_self_rank=no_input))
    monkeypatch.setattr(hif_exam.HifMaaExam, 'run_cultivation', simulated_exam)
    # A chained campaign uses the same confirmation frame and does not open the selector.
    from agent.production.vision import ocr

    frame = NS(img=None, texts=[ocr.Text(value, ocr.Box(x - 24, 480, x + 24, 504))
                                for x, value in zip((400, 520, 650), ('2222', '837', '1591'), strict=True)])
    monkeypatch.setattr(hif_campaign, '_chained_finals_page', lambda _: frame)
    monkeypatch.setattr(hif_campaign.opening, 'on_finals_step1', lambda _: False)
    monkeypatch.setattr(hif_campaign, '_read_qualifier_memory', no_input)

    def run(device, ocr, *, mode, play_exam, **kw):
        assert kw['reward_policy'] == 'hiro'
        advisor = campaign.current_campaign()
        advisor.begin_segment(mode)
        if mode == 'main':
            observed, = (row for row in writes[-1]['exams'] if row['event'] == 'hiro_hif_selected_qualifier_memory')
            assert observed['memory'] == [2222, 837, 1591]
            assert 'qualifier_memory' not in writes[-1]  # A same-frame read must not select a memory a second time.
            session = NS(state=NS(pending_review=[], produce={'mode': 'produce-008'}),
                         trace=NS(mode='main', seq=2))
            for label in ('r1', 'r2'):
                play_exam(None, label, session, None)
            return
        assert mode == 'qualify'
        state = _opening(advisor)
        invalid = deciders._invalid_decision
        with plugin_gate.bind(produce_decide=advisor.produce_decide):
            engine = deciders.ProduceDeciders(NS(idol_id=IDOL, playbook=None))
            decision = engine.decide('ACTION_SELECT', state)
        assert decision and decision.plugin == PROFILE, advisor.details['issues']
        assert 'idol_card_id' not in state.produce
        state.page_fields['complete'] = False
        if strict:
            from agent.route.chinai77_strict import ChinaiAcceptanceError
            with plugin_gate.bind(produce_decide=advisor.produce_decide):
                with pytest.raises(ChinaiAcceptanceError, match='ACTION_SELECT'):
                    engine.decide('ACTION_SELECT', state)
            assert writes[-1]['chinai77']['unresolved']['area'] == 'ACTION_SELECT'
        else:
            assert advisor.produce_decide('ACTION_SELECT', state, None, {}, context=None, invalid=invalid,
                                          mode='hif', idol=IDOL)[0] is None
        session = NS(state=NS(pending_review=[], produce=state.produce), trace=NS(mode='qualify', seq=3))
        for label in ('qualify-1', 'qualify-2', 'qualify-3'):
            play_exam(None, label, session, None)

    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', run)
    report = campaign_entry.run_campaign(context, argv, campaign=True, log=lambda _: None)
    assert report['status'] == 'settled' and campaign.current_campaign() is None
    assert report['chinai77']['engine'] == engine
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
        source = 'opening_v2'
        assert all(row[source] and bool(row['gkms77']) == (engine == 'hybrid') and not row['host']
                   for row in report['chinai77']['battle'].values())
    assert writes[-1]['chinai77']['state']['exams']['r1']['score'] == actual[-2]['score']
    assert not report['inputs']
    assert not any(k.startswith(('qualify-', 'r1:', 'r2:')) for k in report['chinai77']['issues'])
