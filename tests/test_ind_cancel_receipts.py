"""Exercise the actual day menu, interrupt and receipt path with offline Maa jobs."""

from copy import deepcopy
from types import SimpleNamespace as Obj

import pytest
from test_live_core_daily import Daily

from agent.production.vision import pages, action_buttons
from agent.production.runtime import interrupts
from agent.production.contracts import Action, Decision, Candidate
from agent.production.vision.ocr import Box, Text
from agent.production.loop.errors import ResumeBlocked
from agent.live_decision.live_core.device import DispatchReceipt


@pytest.fixture
def day(tmp_path, monkeypatch):
    monkeypatch.setenv('HIRO_DECK_REVIEW', '0')
    monkeypatch.setattr(action_buttons, 'available_actions', lambda _: [])
    monkeypatch.setattr(pages, 'dialog_header', lambda _: None)

    def create(mode='qualify', report=None):
        sim = Daily(tmp_path, mode, report)
        sim.rt.interrupts = ()
        monkeypatch.setattr(sim.core.deciders, 'decide', sim.decide)
        return sim

    return create


def _menu(mode):
    fields = dict(stamina=12, max_stamina=32, p_points=210, complete=True,
                  params=dict(vo=900, da=800, vi=700), param_caps={'vo': 1800},
                  options=[dict(kind='consult', center=(150, 900)), dict(kind='lesson', attr='vo', center=(280, 840)),
                           dict(kind='lesson', attr='da', center=(400, 840))])
    if mode in ('hajime', 'nia'):
        return dict(fields, exam_next='mid1', weeks_left=8)
    return dict(fields, exam='本戦1' if mode == 'main' else '選抜試験1', days_left=6)


def _choose(sim, option='shop'):
    sim.actions['ACTION_SELECT'] = Action.produce_next(option, attr='Vo' if option == 'training' else None)
    assert sim.observe('ACTION_SELECT', _menu(sim.mode), after='DIALOG') == 'done'
    assert len(sim.inputs.taps) == 3
    assert sim.inputs.route_receipts.pending['job_id'] == 3


def _cancel(sim, title='相談開始確認'):
    dialog = Obj(has_dialog=True, dialog=dict(title=title), texts=[Text('キャンセル', Box(120, 1100, 280, 1160))])
    return interrupts.check(dialog, sim.rt, (interrupts.decision_confirm, interrupts.lesson_param_cap))


@pytest.mark.parametrize('mode', ['hajime', 'nia', 'qualify', 'main'])
def test_same_day_cancel_rechecks_visible_dialog_then_alternative_consumes_it(day, mode):
    sim = day(mode)
    _choose(sim)
    _cancel(sim)
    assert sim.inputs.writes[-2]['route_pending']['cancel']['job_id'] is None
    assert sim.inputs.writes[-1]['route_pending']['cancel']['job_id'] == 4
    _cancel(sim)
    assert sim.inputs.taps == [(150, 900)] * 3 + [(200, 1130)]
    sim.sleep(4.)
    _cancel(sim)
    assert sim.inputs.taps == [(150, 900)] * 3 + [(200, 1130)] * 2
    assert sim.inputs.writes[-1]['route_pending']['cancel']['job_id'] == 5

    def alternative(state):
        assert state.page_fields['declined_options'] == ['shop']
        assert all(item['option'] != 'shop' for item in state.page_fields['options'])
        return Action.produce_next('training', attr='Da')

    sim.actions['ACTION_SELECT'] = alternative
    assert sim.observe('ACTION_SELECT', _menu(mode), after='TRANSITION') == 'done'
    assert sim.inputs.taps[-1] == (400, 840)
    assert sim.observe('ACTION_SELECT', _menu(mode)) == 'stay'
    assert sim.inputs.taps == [(150, 900)] * 3 + [(200, 1130)] * 2 + [(400, 840)] * 3


def test_cap_follows_actual_alternative_through_restart_and_fresh_reread(day, monkeypatch):
    sim = day('hajime')
    # The preferred option is absent. Attribute ownership belongs to the actual Vo lesson.
    monkeypatch.setattr(sim.core.deciders, 'decide', lambda *_: Decision(
        Action.produce_next('rest'), candidates=[Candidate(Action.produce_next('training', attr='Vo'))]))
    _choose(sim)
    assert sim.inputs.taps == [(280, 840)] * 3
    _cancel(sim, interrupts.PARAM_CAP_TITLE)
    assert sim.s.state.produce['params']['Vo'] == 1800
    resumed = day('hajime', sim.inputs.writes[-1])

    def alternative(state):
        assert state.produce['params']['Vo'] == 1800
        assert [row.get('attr') for row in state.page_fields['options'] if row['option'] == 'training'] == ['Da']
        return Action.produce_next('training', attr='Da')

    resumed.actions['ACTION_SELECT'] = alternative
    assert resumed.observe('ACTION_SELECT', _menu('hajime'), after='TRANSITION') == 'done'
    assert resumed.inputs.taps == [(400, 840)] * 3


@pytest.mark.parametrize('option', ['training', 'class'])
def test_cancel_resumed_lesson_returns_to_day_without_declining_the_class(day, option):
    initial = day('hajime')
    _choose(initial, 'training')
    report = initial.inputs.writes[-1]
    report['route_pending']['option'] = option
    sim = day('hajime', report)
    _cancel(sim, 'レッスン開始確認')
    assert sim.inputs.taps == [(200, 1130)]
    assert sim.inputs.route_receipts.pending['cancel']['job_id'] == 1
    assert not sim.s.state.produce.get('declined_options')
    resumed = day('hajime', sim.inputs.writes[-1])
    _choose(resumed, 'training')
    assert resumed.inputs.taps == [(280, 840)] * 3
    assert not resumed.s.state.produce.get('declined_options')
    assert 'cancel' not in resumed.inputs.route_receipts.pending


def test_unknown_lesson_cancellation_does_not_allow_another_action(day):
    initial = day('hajime')
    _choose(initial, 'training')
    sim = day('hajime', initial.inputs.writes[-1])
    sim.inputs.tap = lambda *point: sim.inputs.taps.append(point)
    with pytest.raises(ResumeBlocked, match='回执'):
        _cancel(sim, 'レッスン開始確認')
    _cancel(sim, 'レッスン開始確認')
    assert sim.observe('ACTION_SELECT', _menu('hajime')) == 'stay'
    assert sim.inputs.taps == [(200, 1130)] and not sim.decisions


@pytest.mark.parametrize('broken', ['stale', 'same_job', 'failed', 'wrong_point', 'invalid_job'])
def test_unmatched_cancel_job_cannot_release_or_resend(day, broken):
    sim = day()
    _choose(sim)
    attempts = []

    def send(x, y):
        attempts.append((x, y))
        if broken != 'stale':
            job = {'invalid_job': 0, 'same_job': 3}.get(broken, 4)
            sim.inputs.last_dispatch = DispatchReceipt('failed' if broken == 'failed' else 'succeeded', 2,
                'post_click', (1, 2) if broken == 'wrong_point' else (x, y), job)

    sim.inputs.tap = send
    with pytest.raises(ResumeBlocked, match='回执'):
        _cancel(sim)
    assert not sim.s.state.produce.get('declined_options')
    _cancel(sim)
    assert attempts == [(200, 1130)]
    assert sim.observe('ACTION_SELECT', _menu(sim.mode)) == 'stay'
    assert sim.decisions == ['ACTION_SELECT']


def test_menu_recovery_needs_current_day_not_cached_state_or_a_covered_menu(day, monkeypatch):
    sim = day()
    _choose(sim)
    _cancel(sim)
    assert sim.observe('ACTION_SELECT', dict(_menu(sim.mode), days_left=None)) == 'stay'
    monkeypatch.setattr(pages, 'dialog_header', lambda _: '相談開始確認')
    assert sim.observe('ACTION_SELECT', _menu(sim.mode)) == 'stay'
    assert sim.inputs.taps == [(150, 900)] * 3 + [(200, 1130)]


def test_visible_cancelled_icon_cannot_be_dispatched_again_by_stale_policy(day, monkeypatch):
    sim = day()
    _choose(sim)
    _cancel(sim)
    saved = deepcopy(sim.inputs.route_receipts.pending)
    button = action_buttons.ActionButton('shop', None, None, Box(100, 880, 200, 920), '')
    monkeypatch.setattr(action_buttons, 'available_actions', lambda _: [button])
    sim.observe('ACTION_SELECT', _menu(sim.mode), after='TRANSITION')
    assert sim.inputs.taps == [(150, 900)] * 3 + [(200, 1130)]
    assert sim.inputs.route_receipts.pending == saved
    # This cancellation is scoped to one day and must not remove tomorrow's shop.
    assert sim.observe('ACTION_SELECT', dict(_menu(sim.mode), days_left=5), after='TRANSITION') == 'done'
    assert sim.inputs.taps == [(150, 900)] * 3 + [(200, 1130)] + [(150, 900)] * 3


@pytest.mark.parametrize('completed', [1, 2])
def test_rejected_later_press_retains_real_menu_receipt(day, completed):
    sim = day()
    send = sim.inputs.tap

    def reject_later(x, y):
        if len(sim.inputs.taps) == completed:
            sim.inputs.last_dispatch = DispatchReceipt('not_sent', 1, 'post_click', (x, y))
            raise ResumeBlocked('not sent')
        return send(x, y)

    sim.inputs.tap = reject_later
    sim.actions['ACTION_SELECT'] = Action.produce_next('shop')
    with pytest.raises(ResumeBlocked, match='not sent'):
        sim.observe('ACTION_SELECT', _menu(sim.mode))
    assert sim.inputs.taps == [(150, 900)] * completed
    assert sim.inputs.writes[-1]['route_pending']['job_id'] == completed
    assert sim.observe('ACTION_SELECT', _menu(sim.mode)) == 'stay'
    assert sim.decisions == ['ACTION_SELECT']


def test_rejected_replacement_keeps_original_cancel_without_an_empty_checkpoint(day):
    sim = day()
    _choose(sim)
    _cancel(sim)
    prior = deepcopy(sim.inputs.route_receipts.pending)
    sim.actions['ACTION_SELECT'] = Action.produce_next('training', attr='Da')

    def rejected(x, y):
        sim.inputs.last_dispatch = DispatchReceipt('not_sent', 3, 'post_click', (x, y))
        raise ResumeBlocked('not sent')

    sim.inputs.tap = rejected
    with pytest.raises(ResumeBlocked, match='not sent'):
        sim.observe('ACTION_SELECT', _menu(sim.mode))
    assert sim.inputs.route_receipts.pending == prior
    assert all('route_pending' in report for report in sim.inputs.writes)
    assert sim.inputs.route_receipts.reconsidering is None


@pytest.mark.parametrize('case', ['legacy', 'wrong_option', 'unresolved'])
def test_unrelated_cancel_cannot_rearm_the_original_choice(day, case):
    sim = day()
    _choose(sim)
    report = deepcopy(sim.inputs.writes[-1])
    row = report['route_pending']
    if case == 'legacy':
        row.pop('option')
    elif case == 'wrong_option':
        row['option'] = 'training'
    else:
        row.update(job_id=None, sdk_success=None)
    resumed = day(report=report)
    _cancel(resumed)
    assert resumed.observe('ACTION_SELECT', _menu(sim.mode)) == 'stay'
    assert not resumed.decisions and 'cancel' not in resumed.inputs.route_receipts.pending
