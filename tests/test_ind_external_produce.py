"""Offline page advice. No client discovery, process, network or input device."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_ind_hifshop
import test_ind_hifrewards

from agent.production.brain import plugin_gate
from agent.production.contracts import Action, Source, Decision, GameState
from agent.production.contracts import ActionKind as K
from agent.production.brain.state import CAMPUS_HIRO
from agent.route.hiro_cultivation import _Trace, _route_deciders
from agent.production.brain.deciders import ProduceDeciders
from agent.production.brain.external_produce import ProducePolicy

shop_core = test_ind_hifshop.core
reward_page = test_ind_hifrewards.page


class Client:
    def __init__(self, *answers, begin=None, end=None):
        self.calls = []
        self.answers = iter(answers)
        self.begin, self.end = begin, end

    def call(self, method, params, timeout_s):
        self.calls.append((method, json.loads(json.dumps(params, allow_nan=False)), timeout_s))
        if method == 'produce.begin':
            result = self.begin
        elif method == 'produce.decide':
            result = next(self.answers)
        elif method == 'produce.end':
            result = self.end
        else:
            pytest.fail('unexpected method')
        if isinstance(result, Exception):
            raise result
        return result(params) if callable(result) else result

    def close(self):
        pytest.fail('client belongs to caller')

    @property
    def methods(self):
        return [call[0] for call in self.calls]


def _reply(action, **extra):
    return {'action': action.to_dict(), **extra}


def _reward():
    return GameState(produce=dict(mode='produce-008', deck=[dict(card_id='held')]), seq=27,
                     page_fields=dict(recommended=0, candidates=[
                         dict(slot=0, card_id='same', upgrade=0), dict(slot=1, card_id='same', upgrade=1)]))


def _host():
    return _route_deciders(SimpleNamespace(), 'main', 'recommended', CAMPUS_HIRO, main_attr='Da')


def _shop_state(page, **extra):
    fields = dict(produce_point=60, stamina=32, max_stamina=32)
    fields.update(extra)
    state = GameState(produce=dict(idol_card_id='i_card-shro-3-001', mode='produce-008', step=8,
                                   stamina=32, max_stamina=32, star=1, params={}, produce_point=900),
                      page_fields=fields)
    state.page.name = page
    return state


def _bind(client, *pages, **kwargs):
    return plugin_gate.bind(produce_decide=None, policy=ProducePolicy(client, pages, **kwargs))


def test_scoped_calls_keep_instance_and_public_snapshot(tmp_path):
    host, state = _host(), _reward()
    state.hidden = {'owner': 'private'}
    state.page_fields['misc'] = [object(), float('inf'), 1]
    settings = {'weights': [9, 5]}

    def begin(params):
        params['context']['options']['weights'].clear()

    def propose(params):
        params['state']['produce']['deck'].clear()
        params['state']['page_fields']['candidates'].reverse()
        return _reply(Action(K.ACTIVATE_EFFECT, dict(pick_indexes=[1], card_id='same', upgrade=1)),
                      confidence=0.9, source='rule', plugin='forged', warnings=['牌组未识别'])

    client = Client(propose, None, begin=begin)
    trace = _Trace(tmp_path, 'main', lambda row: None, None)
    with _bind(client, 'SELECT_CARD', modes={'hif'}, options=settings, timeout_s=3.5) as session:
        trace.produce_session = session
        first = host.decide('SELECT_CARD', state, n_options=2)
        second = host.decide('SELECT_CARD', state, n_options=2)
        assert first.action == Action.activate_effect(1)
        assert (first.source, first.plugin, first.confidence, first.warnings) == ('plugin', 'external', 0.9, [])
        assert second.source == 'recommended' and not second.warnings
        for page, fields in [
            ('HIF_EXAM_RESULT', dict(exam_no=1, score=150, rank=None)),
            ('HIF_EXAM_RESULT', dict(rank=3)),
            ('ACTION_SELECT', {}),
            ('HIF_FINALS_RANKING', dict(finals_round=2, score=310, entries=['private'])),
            ('home', {}),
        ]:
            obs = SimpleNamespace(page=SimpleNamespace(name=page), fields=fields)
            trace.write(SimpleNamespace(observation=obs, events=[], decision=None, execution=None))
    assert client.methods == ['produce.begin', 'produce.decide', 'produce.decide', 'produce.end']
    assert all(t == 3.5 for _, _, t in client.calls)
    context = client.calls[0][1]['context']
    assert (context['mode'], context['family'], context['difficulty']) == ('produce-008', 'hif', 'finals')
    assert context['idol'] == CAMPUS_HIRO.idol_id and context['main_attr'] == 'Da'
    assert context['options'] == settings == {'weights': [9, 5]}
    request = client.calls[1][1]
    assert set(request) == {'page', 'state', 'n_options', 'kw'} and request['n_options'] == 2
    assert request['state']['seq'] == 27 and 'hidden' not in request['state']
    assert request['state']['page_fields']['misc'] == [None, None, 1]
    assert state.produce['deck'] == [{'card_id': 'held'}] and state.page_fields['candidates'][1]['upgrade'] == 1
    tail = client.calls[-1][1]['result']
    assert tail['final_page'] == 'home'
    assert tail['results'] == [dict(page='HIF_EXAM_RESULT', exam_no=1, score=150, rank=3),
                               dict(page='HIF_FINALS_RANKING', finals_round=2, score=310)]
    assert tail['last_result'] == tail['results'][-1]
    assert host.decide('SELECT_CARD', state, n_options=2).source == 'recommended'


@pytest.mark.parametrize('answer', [
    TimeoutError('timeout'), RuntimeError('牌组未识别'), 'no', [], {}, {'error': 'bad'},
    {'action': {'kind': 'ActivateEffect', 'args': {'pick_indexes': [True]}}},
    _reply(Action.activate_effect(2)), _reply(Action.activate_effect(-1)),
    _reply(Action.activate_effect(1, 0)), _reply(Action(K.ACTIVATE_EFFECT, dict(pick_indexes=[1], upgrade=0))),
    _reply(Action(K.ACTIVATE_EFFECT, dict(pick_indexes=[1], tap=[1, 2]))),
    _reply(Action(K.REROLL)), _reply(Action.play_card(1)), _reply(Action(K.SHOP_BUY, {'index': 1})),
])
def test_errors_use_existing_choice_once_without_replaying_old_suggestion(answer):
    host, state = _host(), _reward()
    client = Client(_reply(Action.activate_effect(1)), answer, None)
    with _bind(client, 'SELECT_CARD'):
        assert host.decide('SELECT_CARD', state, n_options=2).source == 'plugin'
        fallback = host.decide('SELECT_CARD', state, n_options=2)
        assert fallback.action == Action.activate_effect(0) and fallback.source == 'recommended'
        assert len(fallback.warnings) == 1 and '牌组未识别' not in fallback.warnings[0]
        assert not host.decide('SELECT_CARD', state, n_options=2).warnings
    assert client.methods == ['produce.begin', *(['produce.decide'] * 3), 'produce.end']


def test_failed_begin_disables_only_this_scope_and_failed_end_cannot_replace_host_error():
    client, host, state = Client(None, begin=TimeoutError(), end=RuntimeError()), _host(), _reward()
    with _bind(client, 'SELECT_CARD'):
        assert host.decide('SELECT_CARD', state).warnings
        assert host.decide('SELECT_CARD', state).source == 'recommended'
    assert client.methods == ['produce.begin']
    client.begin = None
    with pytest.raises(LookupError, match='host receipt'), _bind(client, 'SELECT_CARD'):
        assert host.decide('SELECT_CARD', state).source == 'recommended'
        raise LookupError('host receipt')
    assert client.methods == ['produce.begin', 'produce.begin', 'produce.decide', 'produce.end']
    assert client.calls[-1][1]['result']['last_result'] is None


def test_campaign_has_priority_even_when_declining_or_stopping_and_nested_binding_restores_parent():
    client, host, state = Client(_reply(Action.activate_effect(1))), _host(), _reward()
    policy = ProducePolicy(client, {'SELECT_CARD'})
    with plugin_gate.bind(produce_decide=None, policy=policy):
        with plugin_gate.bind(produce_decide=lambda *a, **kw: (None, None), policy=policy):
            assert host.decide('SELECT_CARD', state).source == 'recommended'
        with plugin_gate.bind(produce_decide=Mock(side_effect=RuntimeError('strict')), policy=policy):
            with pytest.raises(RuntimeError, match='strict'):
                host.decide('SELECT_CARD', state)
        assert not client.calls
        assert host.decide('SELECT_CARD', state).source == 'plugin'
    assert client.methods == ['produce.begin', 'produce.decide', 'produce.end']


def test_only_explicit_pages_and_modes_no_opening_or_battle_access():
    host, state = _host(), _reward()
    client = Client()
    with _bind(client, 'STUDY'), _bind(client, 'SELECT_CARD', modes={'produce-007', 'nia'}):
        assert host.decide('SELECT_CARD', state).source == 'recommended'
    with _bind(client, 'STUDY'):
        assert host.decide('SELECT_CARD', state).source == 'recommended'
    assert not client.calls
    for page in ('FORMATION', 'QUALIFY_MEMORY', 'EXAM_RETRY', 'HIF_EXAM', 'PDRINK_MAX_CONFIRM', 'TOPS'):
        with pytest.raises(ValueError):
            ProducePolicy(client, {page})


def test_optional_client_restart_budget_is_per_started_segment_not_per_page():
    client = Client(None, None, None)
    client.reset_budget = Mock()
    policy = ProducePolicy(client, {'SELECT_CARD'})
    host, state = _host(), _reward()
    with plugin_gate.bind(produce_decide=None, policy=policy):
        client.reset_budget.assert_not_called()
        host.decide('SELECT_CARD', state)
        host.decide('SELECT_CARD', state)
        client.reset_budget.assert_called_once_with()
    with plugin_gate.bind(produce_decide=None, policy=policy):
        host.decide('SELECT_CARD', state)
    assert client.reset_budget.call_count == 2
    assert client.methods == ['produce.begin', 'produce.decide', 'produce.decide', 'produce.end',
                              'produce.begin', 'produce.decide', 'produce.end']


@pytest.mark.parametrize('page,key,mode', [
    ('STUDY', 'choices', 'produce-007'), ('OUTING', 'choices', 'produce-008'),
    ('EVENT_CHOICE', 'choices', 'produce-001'), ('NIA_SALES_PLACE', 'places', 'produce-004'),
    ('NIA_SALES_EVENT', 'choices', 'produce-005'),
])
def test_uses_visible_event_index_not_order(page, key, mode):
    state = GameState(produce={'mode': mode}, page_fields={key: [{'index': 2}, {'index': 0, 'disabled': True}]})
    host = ProduceDeciders(None)
    fallback = Decision(Action.event_select(1))
    setattr(host, {'STUDY': 'study', 'OUTING': 'outing', 'EVENT_CHOICE': 'event_choice',
                   'NIA_SALES_PLACE': 'sales_place', 'NIA_SALES_EVENT': 'sales_event'}[page],
            Mock(return_value=fallback))
    client = Client(*[_reply(Action.event_select(i)) for i in (2, 0, 1, 3)])
    with _bind(client, page, modes={mode}):
        assert host.decide(page, state, n_options=3).action == Action.event_select(2)
        for _ in range(3):
            assert host.decide(page, state, n_options=3) is fallback


def test_daily_advice_observes_only_current_host_options_and_cannot_restore_rejected_choices():
    rows = [dict(option='rest'), dict(option='class', attr='Da'), dict(option='outing')]
    state = GameState(produce={'mode': 'produce-008'}, page_fields=dict(options=rows, declined_options=['rest']))
    original = deepcopy(state)
    host = ProduceDeciders(None, unavailable_options={'outing'})
    host.action_select = Mock(return_value=Decision(Action.produce_next('class', attr='Da')))
    client = Client(*[_reply(a) for a in (Action.produce_next('class', attr='Da'), Action.produce_next('outing'),
                                          Action.produce_next('rest'), Action.produce_next('class', attr='Vi'))])
    with _bind(client, 'ACTION_SELECT'):
        assert host.decide('ACTION_SELECT', state).source == 'plugin'
        for _ in range(3):
            assert host.decide('ACTION_SELECT', state).source == 'rule'
    assert host.action_select.call_count == 3
    assert client.calls[1][1]['state']['page_fields']['options'] == rows[1:2]
    assert original == state


@pytest.mark.parametrize('page,kind', [('CONSULT', K.SHOP_BUY), ('HIF_ROUND_INTERVAL', K.INTERVAL_BUY)])
def test_shop_targets_current_unique_affordable_good_only(page, kind):
    host = ProduceDeciders(None)
    host.consult = host.interval = Mock(side_effect=lambda state: Decision(Action(K.WAIT)))
    row = dict(index=2, kind='card', price=60, card_id='c')
    shelf = [row]
    fields = dict(shelf=shelf) if page == 'CONSULT' else dict(interval=dict(cards=shelf))
    state = _shop_state(page, **fields)
    fields = state.page_fields
    state.sources['produce.produce_point'] = Source('screen', 0)
    state.seq = 1
    client = Client(*[_reply(Action(kind, args)) for args in (
        dict(index=2, price=60, card_id='c'), dict(index=2), dict(index=2), dict(index=2),
        dict(index=2), dict(index=2), dict(index=2), dict(index=1), dict(index=2, card_id='d'),
        dict(index=2, price=30), dict(service='delete'), dict(index=2, target_hp=50),
    )])
    with _bind(client, page):
        assert host.decide(page, state).action == Action(kind, {'index': 2})
        fields['produce_point'] = 59
        assert host.decide(page, state).source == 'rule'
        del fields['produce_point']
        assert host.decide(page, state).source == 'rule'
        fields['produce_point'] = 60
        for key in ('purchased', 'blocked', 'exchanged'):
            row[key] = True
            assert host.decide(page, state).source == 'rule'
            del row[key]
        shelf.append(dict(row))
        assert host.decide(page, state).source == 'rule'
        shelf.pop()
        for _ in range(5):
            assert host.decide(page, state).source == 'rule'
    assert host.consult.call_count == 11
    assert row == dict(index=2, kind='card', price=60, card_id='c')


def test_shop_end_cannot_supply_service_hints_or_secondary_actions():
    client = Client(_reply(Action(K.SHOP_END), warnings=['牌组未识别'], reason='external',
                           candidates=[{'action': Action(K.SHOP_BUY, {'service': 'delete'}).to_dict()}]))
    host = ProduceDeciders(None)
    with _bind(client, 'CONSULT'):
        decision = host.decide('CONSULT', GameState())
    assert decision.source == 'plugin' and decision.action == Action(K.SHOP_END)
    assert not decision.candidates and not decision.warnings and decision.reason != 'external'


def test_real_reward_actor_owns_physical_slot_and_receipt(reward_page):
    from agent.production.produce import ops

    page = reward_page
    page.deciders = _host()
    client = Client(_reply(Action.activate_effect(2)))
    with _bind(client, 'SELECT_CARD'):
        page.on_select_card()
    assert client.methods == ['produce.begin', 'produce.decide', 'produce.end']
    ops.fast_acquire.assert_called_once_with((470, 650))
    ops.confirm_acquire.assert_not_called()
    assert page.last.ok and page.last.action == Action.activate_effect(2)
    assert page.last.taps == [[470, 650]] and page.deciders.farm_picked == {'c': 1}


def test_real_shop_actor_reuses_receipt_even_if_same_offer_is_still_displayed(shop_core):
    from agent.production.produce import shop

    item = dict(index=3, card_id='card', price=40, center=[300, 400])
    core = shop_core
    core.deciders = _host()
    core.deciders.consult = Mock(return_value=Decision(Action(K.SHOP_END)))
    core.s.state.produce = _shop_state('CONSULT').produce
    core.s.state.page_fields = {'shelf': [item]}
    buy = Action(K.SHOP_BUY, {'index': 3})
    client = Client(_reply(buy), _reply(buy))
    with _bind(client, 'CONSULT'):
        core.on_consult(None)
    assert [call.args[0] for call in shop.execute_shop.call_args_list] == [buy, Action(K.SHOP_END)]
    assert [c.kwargs['execution'].action for c in core.s.record.call_args_list] == [buy, Action(K.SHOP_END)]
    assert core.s.record.call_args_list[0].kwargs['decision'].plugin == 'external'
    assert client.calls[2][1]['state']['page_fields']['shelf'][0]['purchased'] is True
    assert 'purchased' not in item


def test_selection_reserve_and_pending_purchase_until_new_points():
    page = 'CONSULT'
    host = ProduceDeciders(None)
    host._guidance_reserve = Mock(return_value=(30, 'reserved'))
    host.consult = Mock(side_effect=lambda state: Decision(Action(K.SHOP_END)))
    item = dict(index=2, card_id='c', price=31)
    state = _shop_state(page, shelf=[item])
    state.produce.update(mode='produce-007', produce_point=60)
    buy = _reply(Action(K.SHOP_BUY, dict(index=2)))
    client = Client(buy, buy, _reply(Action(K.SHOP_END)))
    with _bind(client, page):
        assert host.decide(page, state).source == 'rule'
        item['price'] = 30
        assert host.decide(page, state).source == 'plugin'
        assert host._consult_state['spent'] == 0 and host._consult_state['last']['index'] == 2
        state.page_fields['produce_point'] = 30
        assert host.decide(page, state).source == 'plugin'
    assert host._consult_state['spent'] == 30 and host._consult_state['last'] is None


def test_interval_requires_this_header_and_preserves_recovery_and_ledger():
    page = 'HIF_ROUND_INTERVAL'
    host = ProduceDeciders(None)
    host.interval = Mock(side_effect=lambda state: Decision(Action(K.INTERVAL_END)))
    state = _shop_state(page, interval={'cards': [dict(index=1, card_id='c', price=60)]})
    buy = _reply(Action(K.INTERVAL_BUY, dict(index=1)))
    client = Client(buy, buy, buy, _reply(Action(K.INTERVAL_END)))
    with _bind(client, page):
        del state.page_fields['stamina']
        assert host.decide(page, state).source == 'rule'
        state.page_fields['stamina'] = 1
        assert host.decide(page, state).source == 'rule'
        state.page_fields['stamina'] = 32
        assert host.decide(page, state).source == 'plugin'
        assert host._interval_ledger['cards'] == [] and host._interval_ledger['pending']['p'] == 60
        state.page_fields['produce_point'] = 0
        assert host.decide(page, state).source == 'plugin'
    assert host._interval_ledger['cards'] == [('c', 0)] and host._interval_ledger['pending'] is None


@pytest.mark.parametrize('mode,produce,difficulty', [
    ('qualify', 'produce-007', None), ('main', 'produce-008', None),
    ('hajime', 'produce-002', 'pro'), ('nia', 'produce-004', 'pro'),
])
def test_route_reuses_segment_across_paid_title_return(monkeypatch, mode, produce, difficulty):
    from contextlib import nullcontext

    from test_live_core_routes import Device

    from agent.route import hiro_cultivation as route
    from agent.production.loop import date_change
    from agent.production.runtime import loop, finish

    device = Device()
    runtime = loop.Runtime(device, pytest.fail, interrupts=(), sleep=lambda _: None)
    calls = []
    client = Client(_reply(Action.activate_effect(1)), _reply(Action.activate_effect(0)))
    original = route._new_runtime
    cores = []

    def build(*args, **kwargs):
        battle, core = original(*args, **kwargs)
        cores.append(core)
        return battle, core

    def steps(rt, segment, log):
        assert rt is runtime and mode == segment
        state = _reward()
        state.produce['mode'] = produce
        chosen = cores[0].deciders.decide('SELECT_CARD', state, n_options=2)
        calls.append(chosen.action.args['pick_indexes'][0])
        if len(calls) == 2:
            raise date_change.DateChanged('interrupted')

    def resume(rt):
        calls.append('resume')
        return 'already'

    monkeypatch.setattr(route, 'hiro_maa_route', lambda *a, **k: nullcontext(runtime))
    monkeypatch.setattr(route, '_new_runtime', build)
    monkeypatch.setattr(route, '_run_cultivation_steps', steps)
    monkeypatch.setattr(route, 'recover_cultivation_title', lambda _: calls.append('title'))
    monkeypatch.setattr(route, '_resume_hiro_hif', resume)
    monkeypatch.setattr(finish, 'resume_produce', resume)
    monkeypatch.setattr(route, '_is_next_goal_talk', lambda _: False)
    monkeypatch.setattr(runtime.screen, 'shot', lambda: SimpleNamespace(img=None))
    policy = ProducePolicy(client, {'SELECT_CARD'})
    route.run_hiro_cultivation(device, lambda *_: [], mode=mode, difficulty=difficulty,
                               skin='i_card-skin-hski-3-018', enter=lambda _: calls.append('paid'),
                               play_exam=pytest.fail, opening_submitted=lambda: True, log=lambda _: None,
                               produce_policy=policy)
    assert calls == ['paid', 1, 'title', 'resume', 0]
    assert len(cores) == 1 and not device.taps
    assert client.methods == ['produce.begin', 'produce.decide', 'produce.decide', 'produce.end']
    assert client.calls[0][1]['context']['mode'] == produce


def test_skip_and_drink_capacity_follow_host_and_pitem_identity_is_required():
    host = ProduceDeciders(None)
    host.select_drink = Mock(side_effect=lambda state, **kw: Decision(Action(K.WAIT)))
    host.select_pitem = Mock(side_effect=lambda state: Decision(Action(K.WAIT)))
    pick, skip = _reply(Action.activate_effect(1)), _reply(Action.exclude_card(0))
    client = Client(skip, skip, pick, pick, pick, pick)
    state = GameState(page_fields={'candidates': [{'drink_id': 'a'}, {'drink_id': 'b'}]})
    with _bind(client, 'SELECT_DRINK', 'SELECT_PITEM'):
        assert host.decide('SELECT_DRINK', state, can_skip=False).source == 'rule'
        assert host.decide('SELECT_DRINK', state, can_skip=True).source == 'plugin'
        assert host.overflow_skip
        assert host.decide('SELECT_DRINK', state, n_options=2).action == Action.activate_effect(1)
        assert not host.overflow_skip
        state.page_fields['full'] = True
        assert host.decide('SELECT_DRINK', state, n_options=2).source == 'rule'
        state.page_fields = {'pitems': [{'index': 1, 'custom': True}, {'index': 2, 'id': 'other'}]}
        assert host.decide('SELECT_PITEM', state, n_options=3).source == 'rule'
        state.page_fields['pitems'][0]['item_id'] = 'pitem'
        assert host.decide('SELECT_PITEM', state, n_options=3).source == 'plugin'
    assert client.calls[1][1]['kw'] == {'can_skip': False}
