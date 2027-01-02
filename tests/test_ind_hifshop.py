"""HIF 相談与轮间。只给内存观测和回执，禁止访问实际设备。"""

from types import SimpleNamespace as NS
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest

from agent.production.produce import hif, shop, interval, interval_exit
from agent.production.contracts import Action, Source, PageObs, Decision, GameState, ActionKind, Observation, ExecutionResult
from agent.route.chinai77_strict import shop_action
from agent.production.loop.session import Session
from agent.production.produce.shop import Run, execute_shop, dialog_mismatch
from agent.route.chinai77_execution import PROFILE, record_actual

K = ActionKind
INTERVAL = 'HIF_ROUND_INTERVAL'


@pytest.fixture
def core(monkeypatch):
    class Core(hif.HifCore):
        op_failed = {}

    def page(scene, required, *, tries, interval):
        assert (required, tries, interval) == (('shelf' if scene == 'CONSULT' else 'interval',), 4, 0.8)
        state.seq += 1
        return Observation(state.seq, 0, PageObs(scene), state.page_fields.copy())

    deck = [{'card_id': str(i)} for i in range(9)]
    state = GameState(produce={'step': 12, 'produce_point': 150, 'deck': deck}, page_fields={'shelf': [{'index': 0}]})
    obj = Core.__new__(Core)
    obj.s = NS(state=state, observe_complete=page, left_page=Mock(return_value=None), record=Mock(), recover=Mock(), note=Mock())
    obj.rec = NS(log=Mock())
    obj.deciders = NS(decide=Mock(return_value=Decision(Action(K.SHOP_END))), _consult_state={'last': {}})
    obj._stop = Mock()
    execute = Mock(side_effect=lambda a, *args, **kwargs: ExecutionResult(a, True))
    monkeypatch.setattr(hif, 'sleep', Mock())
    monkeypatch.setattr(hif, 'device', NS(screenshot=lambda: 'frame'))
    monkeypatch.setattr(shop, 'execute_shop', execute)
    return obj


def test_missing_shelf_cannot_reuse_retained_fields(core):
    core.s.observe_complete = Mock(return_value=Observation(1, 0, PageObs('CONSULT'), {}))
    core.s.left_page.return_value = 'TRANSITION'
    core.on_consult(None)
    shop.execute_shop.assert_not_called()
    core.s.left_page.return_value = None
    core.on_consult(None)
    assert core.s.observe_complete.call_count == 4
    assert hif.sleep.call_count == 2
    core.deciders.decide.assert_not_called()
    assert shop.execute_shop.call_args.args[0] == Action(K.SHOP_END)
    assert shop.execute_shop.call_count == 1


@pytest.mark.parametrize(('initial', 'pending', 'reads'), [(None, False, 2), (99, True, 2), (99, False, 0)])
def test_consult_rereads_only_missing_or_unsettled_points(core, initial, pending, reads):
    state = core.s.state
    state.produce['produce_point'] = initial
    state.sources['produce.produce_point'] = Source('infer', -1)
    if pending:
        core.deciders._consult_state['last'] = {'cost': 51}

    def reread(*, scene):
        state.seq += 1
        if state.seq == 3:
            state.produce['produce_point'] = 0
            state.sources['produce.produce_point'] = Source('screen', state.seq)
        return Observation(state.seq, 0, PageObs(scene), state.page_fields)

    core.s.observe = reread
    core.on_consult(None)
    assert hif.sleep.call_count == reads
    assert core.s.record.call_args.args[0].seq == 1 + reads
    assert core.deciders.decide.call_args.args[1].produce['produce_point'] == (0 if reads else 99)
    assert not core._consult_p_stale()


def test_failed_slots_are_per_shelf_and_do_not_modify_original_read(core):
    shelf = core.s.state.page_fields['shelf']
    seen = []
    buy = Action(K.SHOP_BUY, {'index': 0})
    actions = iter([buy, buy, Action(K.REROLL), buy, Action(K.SHOP_END)])
    mismatch = dialog_mismatch({'card_id': 'a'}, {'item': {'card_id': 'b'}})
    errors = iter(['未收到交换', '未收到交换', None, mismatch, None])

    def decide(page, state):
        seen.append(state.page_fields['shelf'][0].get('purchased', False))
        return Decision(next(actions))

    def execute(action, fields, **kwargs):
        core.s.state.page_fields = {'shelf': shelf}
        error = next(errors)
        return ExecutionResult(action, not error, error=error)

    core.deciders.decide = decide
    shop.execute_shop.side_effect = execute
    core.on_consult(None)
    assert seen == [False, False, True, False, True]
    assert core._consult_fails == {0: 2}
    assert shelf == [{'index': 0}]
    core.s.state.produce['step'] += 1
    core.s.left_page.return_value = 'ACTION_SELECT'
    core.on_consult(None)
    assert core._consult_fails == {}


def test_dialog_receipt_records_actual_card_without_mutating_proposal(core):
    plan = Decision(Action(K.SHOP_BUY, {'service': 'delete', 'card_index': 1}), '删第一张。保留费用')
    available = [{'card_id': 'x'}, {'card_id': 'y', 'upgrade': 0, 'name': '眠気'}]
    core.op_failed['remove'] = {'x'}
    core.deciders.decide.side_effect = [plan, Decision(Action(K.REMOVE_CARD, {'card_id': 'y'})), Decision(Action(K.SHOP_END))]

    def execute(action, fields, *, choose_card, deck_size):
        assert deck_size == 9
        if action.kind is K.SHOP_BUY:
            assert choose_card('remove', available) == 'y'
        return ExecutionResult(action, True)

    shop.execute_shop.side_effect = execute
    core.on_consult(None)
    page, dialog = core.deciders.decide.call_args_list[1].args
    assert page == 'SKILL_CARD_REMOVAL' and dialog.page_fields['cards'] == available[1:]
    assert 'cards' not in core.s.state.page_fields
    recorded = core.s.record.call_args_list[0].kwargs
    assert recorded['decision'].action.args == {'service': 'delete', 'card_index': 1, 'card_id': 'y', 'upgrade': 0}
    assert recorded['execution'].action is plan.action and 'card_id' not in plan.action.args
    assert core.deciders._consult_state['last']['label'] == '删 眠気'
    assert '删第一张' in core.s.note.call_args.args[0]
    assert core._consult_done == {'delete'} and 'remove' not in core.op_failed

    # 用实际会话入账。原计划的索引指向别的牌，另有同名强化副本。
    session = Session(NS(write=Mock()), shoot=lambda: pytest.fail('不采集设备画面'))
    session.state = GameState(produce={'deck': [{'card_id': 'y', 'upgrade': 1}, {'card_id': 'x'}, available[1]]})
    step = session.record(core.s.record.call_args_list[0].args[0], **recorded)
    assert [(e.kind, e.args['card_id'], e.args['upgrade']) for e in step.events] == [('CARD_DELETE', 'y', 0)]
    assert session.state.produce['deck'] == [{'card_id': 'y', 'upgrade': 1}, {'card_id': 'x'}]


def test_dialog_fallback_honors_availability_budget_and_reserve(core):
    finish = Decision(Action(K.SHOP_END), '离开', warnings=['牌组未识别'])
    services = {'upgrade': {'price': 150}, 'delete': {'price': 100}}
    core.s.state.page_fields['services'] = services
    assert core._consult_open_dialog(finish, set()).action == Action(K.SHOP_UPGRADE_CARD)
    assert core._consult_open_dialog(finish, {'upgrade'}).action == Action(K.SHOP_BUY, {'service': 'delete'})
    assert core._consult_open_dialog(finish, {'upgrade', 'delete'}) is finish
    services['delete']['available'] = False
    core.s.state.produce['produce_point'] = 149
    assert core._consult_open_dialog(finish, set()) is finish
    finish.reason = '给轮间留 P'
    core.s.state.produce['produce_point'] = 400
    assert core._consult_open_dialog(finish, set()) is finish
    assert finish.warnings == ['牌组未识别']


@pytest.mark.parametrize('opened', [True, False])
def test_service_failure_and_remove_failure_have_different_reentry_scope(core, opened):
    delete = Action(K.SHOP_BUY, {'service': 'delete'})
    core.deciders.decide.side_effect = [Decision(delete), Decision(Action(K.SHOP_END))]
    core.op_failed['enhance'] = {'old'}

    def execute(action, fields, **kwargs):
        if action.kind is K.SHOP_BUY:
            core.last_dialog_pick = ('remove', 'x')
            return ExecutionResult(action, False, error='无变化' if opened else '没打开选卡页')
        return ExecutionResult(action, False, error='尚未离开')

    shop.execute_shop.side_effect = execute
    core.on_consult(None)
    assert core.deciders._consult_state['last'] == ({'card_failed': True} if opened else {'exec_failed': True})
    assert core._consult_done == (set() if opened else {'delete'})
    assert core.op_failed.get('remove', set()) == ({'x'} if opened else set())
    core.s.left_page.return_value = 'ACTION_SELECT'
    core.on_consult(None)
    assert core.op_failed == {'enhance': {'old'}}


def test_consult_executor_does_not_retry_unopened_service(core):
    """人工构造商店主画面。执行器只上报一次打开尝试，宿主收到失败后按新页退出。"""
    frame = np.zeros((1280, 720, 3), np.uint8)
    frame[1062:1108, 600:690] = 225
    frame[1050:1120, 250:470] = (94, 180, 180)
    sent, delays = [], []
    core._shop_executor = lambda: partial(
        execute_shop, runner=Run, shoot=lambda: frame, click=lambda x, y: sent.append([x, y]),
        clock=lambda: sum(delays), sleep=delays.append, ocr=lambda _: [], calib=False,
    )
    core.s.left_page.side_effect = [None, 'ACTION_SELECT']
    core.deciders.decide.return_value = Decision(Action(K.SHOP_UPGRADE_CARD))
    core.on_consult(None)
    record = core.s.record.call_args.kwargs['execution']
    assert sent == record.taps == [[220, 968]] and not record.ok
    assert '没打开选卡页' in record.error and core._consult_done == {'upgrade'}
    assert core.deciders._consult_state['last'] == {'exec_failed': True}


def test_strict_stop_is_not_retried_or_converted_to_end(core):
    core.op_failed['remove'] = {'x'}
    core.deciders.decide.return_value = Decision(Action(K.DISCARD_DRINK, {'scope': 'consult', 'discard': [2]}))
    shop.execute_shop.side_effect = RuntimeError('未决')
    with pytest.raises(RuntimeError, match='未决'):
        core.on_consult(None)
    assert shop.execute_shop.call_count == 1 and core.op_failed == {}
    core.s.record.assert_not_called()


def test_one_executor_per_visit_and_keep_discard_separate(core):
    actions = [Action(K.DISCARD_DRINK, {'scope': 'consult', 'discard': [2]}), Action(K.SHOP_BUY, {'index': 5}), Action(K.SHOP_END)]
    advisor = NS(strict=True, planned={}, blocked=Mock(side_effect=AssertionError('未收到对应指令')))
    pending = iter(actions)

    def decide(page, state):
        advisor.planned[page] = next(pending)
        return Decision(advisor.planned[page])

    core._shop_executor = Mock(side_effect=lambda: shop_action(advisor, 'CONSULT', shop.execute_shop))
    core.deciders.decide.side_effect = decide
    core.on_consult(None)
    core._shop_executor.assert_called_once_with()
    assert advisor.planned == {}
    assert [call.kwargs['execution'].action for call in core.s.record.call_args_list] == actions


def test_strict_exit_cannot_reuse_consumed_authorization(core):
    advisor = NS(strict=True, planned={}, blocked=Mock(side_effect=RuntimeError('未授权收尾')))
    core._shop_executor = lambda: shop_action(advisor, 'CONSULT', shop.execute_shop)

    def decide(page, state):
        advisor.planned[page] = Action(K.SHOP_END)
        return Decision(advisor.planned[page], plugin=PROFILE)

    core.deciders.decide = decide
    shop.execute_shop.side_effect = lambda action, *args, **kwargs: ExecutionResult(action, False, error='未能确认离店')
    with pytest.raises(RuntimeError, match='未授权收尾'):
        core.on_consult(None)
    assert shop.execute_shop.call_count == 1 and advisor.planned == {}
    assert not core.s.record.call_args.kwargs['execution'].ok


def test_step_limit_executes_end_and_keeps_original_decision_for_receipt(core):
    core.MAX_SHOP_STEPS = 1
    proposal = Decision(Action(K.SHOP_BUY, {'index': 0}), plugin=PROFILE)
    core.deciders.decide.return_value = proposal
    core.on_consult(None)
    record = core.s.record.call_args.kwargs
    assert record['decision'] is proposal and record['execution'].action == Action(K.SHOP_END)
    actual = record_actual(core.s, core.s.record.call_args.args[0], proposal, record['execution'])
    assert actual.action == Action(K.SHOP_END)
    session = Session(NS(write=Mock()), shoot=lambda: pytest.fail('不采集设备画面'))
    session.state = core.s.state
    session.state.page_fields['shelf'][0]['card_id'] = 'must-not-buy'
    step = session.record(core.s.record.call_args.args[0], **record)
    assert step.events == [] and len(session.state.produce['deck']) == 9


def test_interval_bindings_and_cleanup_receipts(core, monkeypatch):
    core.op_failed.update(remove={'x'}, enhance={'y'})
    core.s.state.produce.update(stamina=7, max_stamina=22, produce_point=0)
    core.s.state.page_fields = {'interval': {'drinks': [{'index': 4}]}}
    core.deciders.interval_target_hp = 18
    core.deciders.decide.return_value = Decision(Action(K.INTERVAL_BUY, {'index': 4}))

    def run(observe, decide, record, *, execute, status, hp_target, max_steps):
        fields = observe()
        assert fields is not core.s.state.page_fields and max_steps == 12
        modified = {'interval': {'drinks': [{'index': 4, 'purchased': True}]}}
        choice = decide(modified)
        assert core.s.state.page_fields is modified
        assert hp_target(22) == 18 and status() == (7, 22, 0)
        record(choice, execute(choice.action, fields))
        record(None, ExecutionResult(Action(K.INTERVAL_END), True))
        return True

    def execute(action, fields, *, deck_size):
        assert deck_size == 9
        return ExecutionResult(action, False, error='尚未成交', seconds=0.25)

    monkeypatch.setattr(interval, 'interval_loop', run)
    monkeypatch.setattr(interval, 'screen_status', lambda fallback, **_: fallback())
    monkeypatch.setattr(interval, 'execute_interval', execute)
    core.on_hif_round_interval()
    core.rec.log.assert_called_once_with('round_interval', image='frame')
    assert core.op_failed == {'enhance': {'y'}}
    first, last = core.s.record.call_args_list
    assert first.args[0].seq == 1 and first.kwargs['timings_ms']['execute'] == 250
    assert set(first.kwargs['timings_ms']) == {'observe', 'decide', 'execute', 'total'}
    assert last.args == (None,) and last.kwargs['decision'] is None
    assert set(last.kwargs['timings_ms']) == {'execute', 'total'}
    assert '尚未成交' in core.s.recover.call_args.args[1]


def test_interval_loop_suppresses_stale_slot_and_reports_recovery_once(core, monkeypatch):
    state = core.s.state
    state.produce.update(stamina=14, max_stamina=30, produce_point=20)
    state.page_fields = {'interval': {'cards': [{'index': 0, 'card_id': 'x'}]}}
    core.deciders.interval_target_hp = 18
    buy, end = Action(K.INTERVAL_BUY, {'index': 0}), Action(K.INTERVAL_END)
    actions, visible = iter([buy, buy, end]), []

    def decide(page, current):
        assert page == INTERVAL
        visible.append(current.page_fields['interval']['cards'][0].get('purchased', False))
        return Decision(next(actions))

    def execute(action, fields, *, deck_size):
        assert deck_size == 9
        if action.args.get('service') == 'recover':
            state.produce.update(stamina=18, produce_point=0)
        return ExecutionResult(action, True)

    core.deciders.decide = decide
    monkeypatch.setattr(interval, 'screen_status', lambda fallback, **_: fallback())
    monkeypatch.setattr(interval, 'execute_interval', execute)
    core.on_hif_round_interval()
    assert visible == [False, True, True]
    steps = core.s.record.call_args_list
    assert [c.kwargs['execution'].action for c in steps] == [buy, Action(K.INTERVAL_BUY, {'service': 'recover', 'target_hp': 18}), end]
    assert [c.kwargs['decision'] for c in steps] == [Decision(buy), None, None]


@pytest.mark.parametrize('post', ['full', 'partial', 'unknown', 'stale', 'split'])
def test_resumed_interval_records_each_cleanup_read_once(core, monkeypatch, post):
    # 麻央 397–400 的转场和首次货架。回体后的数字只用于合成对照，原回执未留后读数。
    from agent.production.produce.hif_shop import _Interval

    seq = iter(range(397, 420))
    receipts = []
    trace = NS(next_seq=seq.__next__, write=receipts.append)
    session = core.s = Session(trace, shoot=lambda: pytest.fail('不增加状态截图'))
    session.state.produce = dict(stamina=10, max_stamina=45, produce_point=326)
    session.state.page.name = INTERVAL
    for _ in range(2):
        session.observe(scene='UPGRADE_RESULT', fields={}, save_frame=False)
        assert session.state.page.name == 'UPGRADE_RESULT'
    session.observe(scene=INTERVAL, fields=False, save_frame=False)
    shelf = dict(interval=dict(upgrade=dict(left=0)), stamina=10, produce_point=226)
    session.observe(scene=INTERVAL, fields=shelf, ready=True, save_frame=False)
    assert session.state.page.name == INTERVAL and session.state.page_fields['interval'] == shelf['interval']
    assert session.state.produce['produce_point'] == 226

    before = ((10, 45), 226)
    readings = {'full': [((45, 45), 46)], 'partial': [((20, 45), 176), ((45, 45), 46)],
                'unknown': [(None, None)] * 3, 'stale': [before], 'split': [((45, 45), None), (None, 0)]}
    frames = iter([before, *readings[post]])
    monkeypatch.setattr(interval, 'read_hp', lambda image, _: image[0])
    monkeypatch.setattr(shop, 'read_p', lambda image, _: image[1])
    monkeypatch.setattr(interval, 'screen_status', partial(interval.screen_status, shoot=frames.__next__, ocr=pytest.fail))
    visit = _Interval(core)
    actions = []

    def perform(action, _):
        actions.append(action.kind)
        return ExecutionResult(action, True, page_before=INTERVAL)

    assert interval.finish_interval(perform, visit.status, visit.record)
    assert actions == [K.INTERVAL_BUY] * (2 if post == 'partial' else 1) + [K.INTERVAL_END]
    assert len(receipts) == len(actions) and all(step.decision is None for step in receipts)
    assert all(step.seq == step.state.seq == step.observation.seq for step in receipts)
    assert receipts[0].seq > 400 and all(b.seq > a.seq for a, b in zip(receipts, receipts[1:], strict=False))
    assert receipts[0].state.produce['produce_point'] == 226
    last = receipts[-1]
    if post == 'unknown':
        assert not last.observation.known()
        assert last.state.sources['produce.produce_point'].seq == receipts[0].seq
    elif post == 'split':
        assert last.observations_before[-1].fields == dict(stamina=45, max_stamina=45)
        assert last.observation.fields == dict(produce_point=0)
        assert last.state.produce['stamina'] == 45 and last.state.produce['produce_point'] == 0
    else:
        assert last.observation.fields['produce_point'] == readings[post][-1][1]
        assert last.state.produce['produce_point'] == readings[post][-1][1]
        assert last.state.produce['stamina'] == readings[post][-1][0][0]
    assert not any(step.events for step in receipts)


@pytest.mark.parametrize(('gone', 'fallback', 'stop'), [('HIF_EXAM', False, False), (None, True, False), (None, False, True)])
def test_interval_left_page_and_timeout(core, monkeypatch, gone, fallback, stop):
    core.s.left_page.return_value = gone
    finish = Mock(return_value=fallback)
    monkeypatch.setattr(interval, 'interval_loop', lambda observe, *args, **kwargs: observe() and False)
    monkeypatch.setattr(interval, 'execute_interval', Mock())
    monkeypatch.setattr(interval_exit, 'TIMEOUT', 15)
    monkeypatch.setattr(interval_exit, 'end_interval', finish)
    core.on_hif_round_interval()
    interval.execute_interval.assert_not_called()
    assert finish.call_count == int(gone is None)
    assert core._stop.call_count == int(stop)
    if stop:
        core._stop.assert_called_once_with(INTERVAL, '轮间 15s 内没结束')


@pytest.mark.parametrize('resuming', [False, True])
def test_uncertain_consult_purchase_excludes_only_its_own_slot(core, resuming):
    from agent.route.cultivation_dispatch import RouteReceipts

    state = core.s.state
    state.page_fields['shelf'] = [dict(index=0), dict(index=1)]
    unchanged = state.page_fields['shelf']
    pending = dict(page='CONSULT', segment='main', job_id=25, item=dict(index=0, drink_id='x'))
    report = {'route_pending': pending} if resuming else {}
    core.route_receipts = RouteReceipts(None, report, lambda: None)
    actions = []

    def choose(page, state):
        available = [row['index'] for row in state.page_fields['shelf'] if not row.get('purchased')]
        return Decision(Action(K.SHOP_BUY, {'index': available[0]}) if available else Action(K.SHOP_END))

    def execute(action, fields, **kw):
        slot = action.args.get('index')
        actions.append(slot)
        state.page_fields = {'shelf': unchanged}
        return ExecutionResult(action, slot != 0, taps=[list(shop.CONFIRM_TAP)] if slot is not None else [])

    core.deciders.decide = choose
    shop.execute_shop.side_effect = execute
    core.on_consult(None)
    assert actions == ([1, None] if resuming else [0, 1, None])
    assert core.route_receipts.pending is None and unchanged == [dict(index=0), dict(index=1)]
    assert state.produce['produce_point'] == 150
