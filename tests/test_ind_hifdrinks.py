"""饮料奖励离线回归。只向替身提交动作，不连接游戏。"""

from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from agent.production.brain import drinks
from agent.production.produce import hif, card_ops, drink_swap
from agent.production.contracts import Action, Decision, GameState, PageState, ActionKind, ExecutionResult
from agent.production.vision.ocr import Box, Text
from agent.production.brain.state import CAMPUS_HIRO
from agent.production.loop.errors import DriveTimeoutError
from agent.production.loop.events import events_from_step
from agent.production.brain.deciders import ProduceDeciders
from agent.production.produce.drink_swap import resolve_overflow


def _choice(receive=False, discard=(), *, source='rule', **extra):
    action = Action(ActionKind.DISCARD_DRINK, dict(receive=receive, discard=list(discard), **extra))
    return Decision(action, '保留组合', source)


def _dialog(confirmed=False):
    return Decision(Action(ActionKind.DIALOG, dict(kind='reward_skip', confirm=confirmed)))


def _rows():
    return [
        Text('Pドリンク所持上限', Box(0, 10, 10, 30)),
        Text('受け取らない', Box(100, 980, 200, 1020)),
        Text('決定', Box(310, 1080, 410, 1120)),
    ]


@pytest.fixture
def core(monkeypatch):
    def stop(page, reason, **_):
        raise RuntimeError(f'{page} {reason}')

    def verify(action, **data):
        return ExecutionResult(action, ok=True, page_before=data['page_before'])

    fields = dict(candidates=[dict(slot=0, drink_id='A'), dict(slot=2, drink_id='B')], held=[dict(index=0, drink_id='C')])
    session = SimpleNamespace(state=GameState(page_fields=fields), observe=Mock(), record=Mock(),
                              verify=Mock(side_effect=verify), note=Mock(), recover=Mock())
    app = hif.HifCore.__new__(hif.HifCore)
    app.s = session
    app.deciders = SimpleNamespace(decide=Mock(), overflow_skip=None)
    app._stop = stop
    app._confirm_acquire = Mock()
    monkeypatch.setattr(hif, 'device', SimpleNamespace(screenshot=Mock(return_value=object()), click=Mock(return_value=None)))
    monkeypatch.setattr(hif, 'time', SimpleNamespace(monotonic=Mock(return_value=8.0)))
    monkeypatch.setattr(hif, 'sleep', Mock())
    monkeypatch.setattr(hif, 'screen_texts', Mock(return_value=[]))
    monkeypatch.setattr(hif, '_confirm_on_top', Mock(return_value=False))
    monkeypatch.setattr(hif, '_tap_reward_skip_confirm', Mock(return_value=True))
    monkeypatch.setattr(hif.ops, 'fast_acquire', Mock(return_value=True))
    monkeypatch.setattr(card_ops, 'drink_select_can_skip', Mock(return_value=True))
    monkeypatch.setattr(card_ops, 'drink_select_commit', Mock(return_value=True))
    monkeypatch.setattr(drink_swap, 'skip_incoming', Mock(return_value=True))
    monkeypatch.setattr(drink_swap, 'overflow_page', Mock(return_value=(True, None)))
    monkeypatch.setattr(drink_swap, 'resolve_overflow', Mock())
    monkeypatch.setattr(drink_swap, 'discard_then_receive', Mock())
    monkeypatch.setattr(drink_swap, 'LAST_ROWS', {})
    monkeypatch.setenv('HIRO_DRINK_FULL_AUTO', '1')
    return app


def test_fresh_candidates_and_fast_receipt_do_not_confirm_the_next_menu(core):
    core._skip_incoming_drink = True
    state = core.s.state

    def observe(**_):
        core.s.state = GameState() if core.s.observe.call_count == 1 else state
        return core.s.observe.call_count

    core.s.observe.side_effect = observe
    card_ops.drink_select_can_skip.side_effect = [True, False]
    core.deciders.decide.return_value = Decision(Action.activate_effect(1))
    core.on_select_drink()
    core.deciders.decide.assert_called_once_with('SELECT_DRINK', state, can_skip=False, n_options=3)
    hif.ops.fast_acquire.assert_called_once_with((360, 884))
    card_ops.drink_select_commit.assert_not_called()
    core._confirm_acquire.assert_not_called()
    assert core.s.record.call_args.args == (2,)
    assert not core._skip_incoming_drink
    assert core.s.record.call_args.kwargs['execution'].ok


def test_missed_skip_restores_both_permissions(core):
    def skip(*args, **kwargs):
        core.deciders.overflow_skip = True
        return Decision(Action.exclude_card(0))

    core.deciders.decide.side_effect = skip
    card_ops.drink_select_commit.return_value = False
    core.on_select_drink()
    card_ops.drink_select_commit.assert_called_once_with(None)
    assert core.s.verify.call_args.kwargs['left_ok'] is False
    assert core.deciders.overflow_skip is None and not core._skip_incoming_drink
    outcome = core.s.record.call_args.kwargs['execution']
    assert not outcome.ok and '受け取らない' in outcome.error


@pytest.mark.parametrize('received,lit', [(True, 1), (False, 1), (False, 0)])
def test_slow_path_checks_for_the_receive_button_after_selection(core, received, lit):
    core.deciders.decide.return_value = Decision(Action.activate_effect(2))
    hif.ops.fast_acquire.return_value = False
    card_ops.drink_select_commit.return_value = received
    core._confirm_acquire.return_value = lit
    core.on_select_drink()
    card_ops.drink_select_commit.assert_called_once_with(2)
    core._confirm_acquire.assert_called_once()
    assert core.s.verify.call_args.kwargs['left_ok'] is bool(received or lit)
    assert core.s.record.call_args.kwargs['execution'].ok is bool(received or lit)


def test_pending_fast_claim_rechecks_only_the_receive_button(core):
    core.deciders.decide.return_value = Decision(Action.activate_effect(1))
    hif.ops.fast_acquire.return_value = None
    core.on_select_drink()
    card_ops.drink_select_commit.assert_not_called()
    core._confirm_acquire.assert_called_once()
    core.s.verify.assert_called_once()


@pytest.mark.parametrize('fast', [True, False])
def test_unresolved_acquisition_is_verified_once_without_redispatch(core, fast):
    core.deciders.decide.return_value = Decision(Action.activate_effect(2))
    hif.ops.fast_acquire.return_value = False
    commit = hif.ops.fast_acquire if fast else card_ops.drink_select_commit
    commit.side_effect = TimeoutError('已提交，未确认')
    core.s.verify.side_effect = None
    core.s.verify.return_value = ExecutionResult(Action.activate_effect(2), False, error='页面没变')
    core.on_select_drink()
    assert hif.ops.fast_acquire.call_count == 1 and card_ops.drink_select_commit.call_count == int(not fast)
    core._confirm_acquire.assert_not_called()
    assert core.s.verify.call_count == 1 and not core.s.record.call_args.kwargs['execution'].ok


@pytest.mark.parametrize('fast', [True, False])
def test_dispatched_acquisition_timeout_is_handed_back_without_another_action(core, fast):
    core.deciders.decide.return_value = Decision(Action.activate_effect(1))
    hif.ops.fast_acquire.return_value = False
    commit = hif.ops.fast_acquire if fast else card_ops.drink_select_commit
    commit.side_effect = DriveTimeoutError('未见关窗')
    with pytest.raises(DriveTimeoutError, match='未见关窗'):
        core.on_select_drink()
    assert hif.ops.fast_acquire.call_count == 1 and card_ops.drink_select_commit.call_count == int(not fast)
    core._confirm_acquire.assert_not_called()
    core.s.record.assert_not_called()


def test_missing_mandatory_choice_never_defaults_to_first_slot(core):
    core.s.state.page_fields = {}
    card_ops.drink_select_can_skip.return_value = False
    core.deciders.decide.return_value = Decision(Action.ui(ActionKind.WAIT))
    with pytest.raises(RuntimeError, match='不能跳过'):
        core.on_select_drink()
    assert core.s.observe.call_count == 5
    assert core.s.recover.call_args.args[0] == 'missing_fields'
    hif.ops.fast_acquire.assert_not_called()
    card_ops.drink_select_commit.assert_not_called()


@pytest.mark.parametrize('marked,ok', [(True, True), (False, True), (False, False)])
def test_chinai_dispatches_exactly_one_swap_and_records_before_handing_back(core, monkeypatch, marked, ok):
    from agent.route import chinai77_execution as route

    class Campaign(route.ChinaiPages, hif.HifCore):
        pass

    app = Campaign.__new__(Campaign)
    app.profile = CAMPUS_HIRO
    app.s = core.s
    app.deciders = ProduceDeciders(app.profile, None)
    app.s.state.produce = dict(drink_capacity=1)
    fields = app.s.state.page_fields
    fields.update(full=marked, candidates=[dict(slot=i, drink_id=key) for i, key in enumerate('ABD')])
    hif.screen_texts.return_value = _rows() if marked else []
    choice = _choice(True, [0], source='plugin', pick_index=1)
    receipt = ExecutionResult(choice.action, ok, error=None if ok else '未见换入')
    drink_swap.discard_then_receive.return_value = receipt

    def blocked(page, reason):
        assert app.s.record.call_args.kwargs['execution'] is receipt
        raise RuntimeError(reason)

    advisor = SimpleNamespace(strict=True, produce_decide=Mock(return_value=(choice, None)), blocked=blocked)
    monkeypatch.setattr(route, 'current_campaign', lambda: advisor)
    if ok:
        app.on_select_drink()
    else:
        with pytest.raises(RuntimeError, match='未见换入'):
            app.on_select_drink()
    assert advisor.produce_decide.call_count == 1 and app._pending_drink is None
    assert app.deciders.overflow_skip is False and not getattr(app, '_skip_incoming_drink', False)
    drink_swap.discard_then_receive.assert_called_once_with(0, 1, held=fields['held'], **({} if marked else {'action': choice.action}))
    card_ops.drink_select_commit.assert_not_called()
    assert app.s.record.call_count == 1 and app.s.record.call_args.kwargs['execution'] is receipt


@pytest.mark.parametrize('source', ['rule', 'sim', 'llm', 'plugin'])
def test_swap_uses_observed_slot_and_does_not_overwrite_the_offer(core, monkeypatch, source):
    hif.screen_texts.return_value = _rows()
    core.DRINK_FULL_SOURCES += ('plugin',)
    state = core.s.state
    state.produce = dict(mode='produce-007', drink_capacity=4)
    core.deciders.produce_state = Mock(return_value='profile')
    core.deciders._drink_flow = Mock(return_value=dict(buff='focus'))
    offers, held = state.page_fields['candidates'], state.page_fields['held']
    monkeypatch.setattr(drinks, 'best_incoming', Mock(return_value=offers[1]))
    decision = _choice(True, [0], source=source)
    core.deciders.decide.return_value = decision
    receipt = ExecutionResult(decision.action, True)
    drink_swap.discard_then_receive.return_value = receipt
    core.on_select_drink()
    drinks.best_incoming.assert_called_once_with(offers, held, drinks.stage_of('produce-007'), 4, buff='focus')
    page, view = core.deciders.decide.call_args.args
    assert page == 'PDRINK_MAX' and view.page_fields == dict(incoming=offers[1], held=held)
    assert core.s.state is state and 'incoming' not in state.page_fields
    drink_swap.discard_then_receive.assert_called_once_with(0, 2, held=held)
    assert core.s.record.call_count == 1 and core.s.record.call_args.kwargs['execution'] is receipt
    hif.device.click.assert_not_called()


def test_disabled_auto_reports_llm_advice_without_swapping(core, monkeypatch):
    monkeypatch.setenv('HIRO_DRINK_FULL_AUTO', '0')
    hif.screen_texts.return_value = _rows()
    monkeypatch.setattr(drinks, 'best_incoming', Mock(return_value=None))
    core.deciders.decide.return_value = _choice(source='llm')
    with pytest.raises(RuntimeError, match='HIRO_DRINK_FULL_AUTO.*保留组合'):
        core.on_select_drink()
    hif.device.click.assert_not_called()
    drink_swap.discard_then_receive.assert_not_called()


@pytest.mark.parametrize('changed', [True, False])
def test_default_decline_needs_evidence_and_does_not_toggle_twice(core, monkeypatch, changed):
    monkeypatch.setattr(drinks, 'best_incoming', Mock(return_value=None))
    core.deciders.decide.return_value = _choice(True, [0], source='fallback')
    final = [Text('報酬スキップ', Box(0, 0, 10, 20))] if changed else _rows()
    hif.screen_texts.side_effect = [_rows(), _rows(), [], _rows(), final]
    if changed:
        core.on_select_drink()
    else:
        with pytest.raises(RuntimeError, match='画面没变'):
            core.on_select_drink()
    assert hif.device.click.call_args_list == [call(150, 1000), call(360, 1100), call(360, 1100)]
    assert hif.sleep.call_args_list == [call(0.8), call(1.5), call(1.5)]
    assert getattr(core, '_skip_incoming_drink', False) is changed
    event = core.s.record.call_args.kwargs
    assert event['execution'].ok is changed and not event['decision'].action.args['receive']
    drink_swap.discard_then_receive.assert_not_called()


def test_no_retry_after_rejected_checkbox_dispatch(core, monkeypatch):
    from agent.production.devices.base import DeviceError

    monkeypatch.setattr(drinks, 'best_incoming', Mock(return_value=None))
    hif.screen_texts.return_value = _rows()
    core.deciders.decide.return_value = _choice()
    hif.device.click.return_value = False
    with pytest.raises(DeviceError):
        core.on_select_drink()
    hif.device.click.assert_called_once_with(150, 1000)
    assert not getattr(core, '_skip_incoming_drink', False)


def test_page_stability_wait_and_multiple_incoming_with_free_slot(core):
    active = GameState(page=PageState('PDRINK_MAX'), page_fields=dict(held=[], incoming=dict(drink_id='B')))
    stale = GameState(page=PageState('DECK_LIST'), pending_page=active.page)
    frames = iter([stale, active, active])

    def read(scene):
        assert scene == 'PDRINK_MAX'
        core.s.state = next(frames)
        return core.s.observe.call_count

    core.s.observe.side_effect = read
    pick = _choice(True, receive_indexes=[1])
    core.deciders.decide.side_effect = [Decision(Action.ui(ActionKind.WAIT)), pick]
    drink_swap.resolve_overflow.return_value = ExecutionResult(pick.action, True)
    core.on_pdrink_max()
    assert core.deciders.decide.call_args_list == [call('PDRINK_MAX', active)] * 2
    drink_swap.resolve_overflow.assert_called_once_with([], receive_indexes=[1], action=pick.action, **active.page_fields)
    assert core.s.record.call_args.args == (3,)
    assert hif.sleep.call_args_list == [call(0.5), call(0.5)]
    drink_swap.skip_incoming.assert_not_called()


def test_unresolved_decision_never_discards(core):
    core.deciders.decide.return_value = Decision(Action.ui(ActionKind.WAIT))
    with pytest.raises(RuntimeError, match='重试 2 次'):
        core.on_pdrink_max()
    assert core.s.observe.call_count == core.deciders.decide.call_count == 3
    drink_swap.resolve_overflow.assert_not_called()
    drink_swap.skip_incoming.assert_not_called()


@pytest.mark.parametrize('second_ok', [True, False])
def test_failed_swap_reconsiders_visible_rows_without_editing_original(core, second_ok):
    old = core.s.state
    old.page_fields['held'] = [dict(index=0), dict(index=3)]
    drink_swap.LAST_ROWS['owned'] = 2
    first, second = _choice(True, [3]), _choice(True, [0])
    core.deciders.decide.side_effect = [first, second]
    drink_swap.resolve_overflow.side_effect = [ExecutionResult(first.action, False, error='视口外'),
                                               ExecutionResult(second.action, second_ok)]
    if second_ok:
        core.on_pdrink_max()
    else:
        with pytest.raises(RuntimeError, match='2 次都没完成'):
            core.on_pdrink_max()
    assert [c.args[0] for c in drink_swap.resolve_overflow.call_args_list] == [[3], [0]]
    assert old.page_fields['held'] == [dict(index=0), dict(index=3)]
    assert core.s.state.page_fields['held'] == [dict(index=0), dict(index=3, visible=False)]
    assert [c.kwargs['execution'].ok for c in core.s.record.call_args_list] == [False, second_ok]
    drink_swap.skip_incoming.assert_not_called()


@pytest.mark.parametrize('handler', ['on_select_drink', 'on_pdrink_max'])
def test_reentry_uses_confirm_prompt_instead_of_a_second_drink_decision(core, handler):
    core.deciders.decide.side_effect = [_choice(), _dialog()]
    core.on_pdrink_max()
    drink_swap.skip_incoming.assert_called_once()
    assert core._skip_incoming_drink
    hif._confirm_on_top.side_effect = ([False, False] if handler == 'on_pdrink_max' else []) + [True, True, True]
    getattr(core, handler)()
    assert [c.args[0] for c in core.deciders.decide.call_args_list] == ['PDRINK_MAX', 'PDRINK_MAX_CONFIRM']
    hif._tap_reward_skip_confirm.assert_called_once()
    record = core.s.record.call_args.kwargs
    assert record['decision'].action == record['execution'].action == _dialog(True).action
    assert not core._skip_incoming_drink


def test_recent_skip_can_close_without_a_dialog(core):
    core._skip_incoming_drink = True
    drink_swap.overflow_page.return_value = (False, None)
    core.on_pdrink_max()
    assert not core._skip_incoming_drink and hif.sleep.call_count == 6
    core.deciders.decide.assert_not_called()
    drink_swap.skip_incoming.assert_not_called()


@pytest.mark.parametrize('reentered', [True, False])
def test_missing_leave_only_counts_as_closed_after_prior_skip(core, reentered):
    core._skip_incoming_drink = reentered
    core.deciders.decide.return_value = _choice()
    drink_swap.skip_incoming.return_value = False
    drink_swap.overflow_page.side_effect = [(True, None), (False, None)]
    if reentered:
        core.on_pdrink_max()
        assert not core._skip_incoming_drink
    else:
        with pytest.raises(RuntimeError, match='離れる'):
            core.on_pdrink_max()
        drink_swap.overflow_page.assert_not_called()
    assert drink_swap.skip_incoming.call_count == 3


def test_cancel_only_visible_unknown_prompt_and_wait_for_close(core):
    core.deciders.decide.return_value = _dialog()
    hif._confirm_on_top.side_effect = [False, True, True, True, False]
    core.on_pdrink_max_confirm(None)
    assert core._confirm_unknown == 0
    hif.device.click.assert_not_called()
    core.on_pdrink_max_confirm(None)
    hif.device.click.assert_called_once_with(218, 1160)
    assert hif.sleep.call_count == 3
    with pytest.raises(RuntimeError, match='连续出现'):
        core.on_pdrink_max_confirm(None)
    hif._tap_reward_skip_confirm.assert_not_called()
    assert hif.device.click.call_count == 1


def test_confirm_must_still_be_visible_on_second_frame(core):
    core.deciders.decide.return_value = _dialog(True)
    hif._confirm_on_top.side_effect = [True, False]
    core.s.verify.side_effect = None
    core.s.verify.return_value = ExecutionResult(_dialog(True).action, False, error='未改变')
    core.on_pdrink_max_confirm(None)
    hif._tap_reward_skip_confirm.assert_not_called()
    assert core.s.verify.call_count == 1 and not core.s.record.call_args.kwargs['execution'].ok


def test_real_rules_choose_physical_slot_and_keep_the_original_list(core):
    core.deciders = ProduceDeciders(CAMPUS_HIRO, None)
    held = [dict(index=0, drink_id='pdrink_00-2-008'), dict(index=1, drink_id='pdrink_01-2-005')]
    fields = dict(held=held, candidates=[dict(slot=0), dict(slot=1, drink_id='pdrink_01-2-005'), dict(slot=2, drink_id='pdrink_00-2-010')])
    core.s.state = GameState(page_fields=fields)
    hif.screen_texts.return_value = _rows()
    receipt = ExecutionResult(Action.activate_effect(2), False, error='未确认移除')
    drink_swap.discard_then_receive.return_value = receipt
    with pytest.raises(RuntimeError, match='未确认移除'):
        core.on_select_drink()
    drink_swap.discard_then_receive.assert_called_once_with(1, 2, held=held)
    assert core.s.record.call_args.kwargs['execution'] is receipt
    assert core.s.state.page_fields is fields and core.deciders.overflow_skip is False
    drink_swap.skip_incoming.assert_not_called()


def test_rule_to_pixel_row_to_discard_event(core):
    """真实决策、识别复选框和事件转换，使用合成色块与标签替代游戏。"""
    core.deciders = ProduceDeciders(CAMPUS_HIRO, None)
    fields = dict(held=[dict(index=0, drink_id='pdrink_00-2-008'), dict(index=1, drink_id='pdrink_01-2-005')],
                  incoming=dict(index=0, drink_id='pdrink_00-2-010'))
    core.s.state = GameState(page_fields=fields)
    rows = {424: False, 742: True, 905: True}
    taps = []

    def frame():
        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        for y, checked in rows.items():
            image[y - 12:y + 13, 619:646] = (0, 100, 240) if checked else (180, 180, 180)
        return image

    def click(x, y):
        taps.append([x, y])
        if y in rows:
            rows[y] = not rows[y]
        else:
            assert (x, y) == (360, 1150)
            assert rows == {424: True, 742: True, 905: False}

    def labels(_):
        if taps and taps[-1] == [360, 1150]:
            return []
        return [('手持ちのドリンク', 1., (80, 600, 310, 640)), ('残す', 1., (310, 1130, 410, 1170))]

    def resolve(*args, **kwargs):
        return resolve_overflow(*args, **kwargs, shoot=frame, click=click, ocr=labels, calib=False,
                                clock=iter(range(100)).__next__, sleep=hif.sleep)

    drink_swap.resolve_overflow.side_effect = resolve
    core.on_pdrink_max()
    record = core.s.record.call_args.kwargs
    result = record['execution']
    assert result.ok and result.action == record['decision'].action
    assert result.taps == taps == [[642, 905], [642, 424], [360, 1150]]
    events = events_from_step('PDRINK_MAX', result.action.to_dict(), result.ok, fields, None, seq=17)
    assert [(event.kind, event.args) for event in events] == [('DRINK_DISCARD', {'index': 1})]
