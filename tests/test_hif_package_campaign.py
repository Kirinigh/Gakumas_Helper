"""Offline contract tests for the campaign lifecycle. No game or trained weights."""
import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from agent.route import chinai77, hif_package, hif_package_menu

CARD = 'i_card-kcna-3-014'


class Replies:
    def __init__(self):
        self.messages = []
        self.closed = False

    def send(self, request):
        assert not self.closed
        self.messages.append(deepcopy(request))
        if request.get('restore'):
            return {'ready': True, 'model': 'example'}
        if 'preflight' in request:
            return {'verified': True}
        slots = request['row']['slots']
        return dict(slot=slots[1], slots=slots, logits=[-1.0, 1.0], blocked_slots=[],
                    model='example', prior={'receipt': len(self.messages)})

    def close(self):
        self.closed = True


def package():
    return NS(package_id='local-a', identity='a' * 64, idol=CARD, menu_model='example',
              exam='public91-v1', master='b' * 40, allow_consult_discard=True,
              open_menu=Replies, open_exam=Replies)


class Tracker:
    def __init__(self):
        self.account = {}
        self.facts = dict(memory_cards={'1': ['issued'], '2': []})

    def export_state(self):
        return deepcopy(dict(account=self.account, facts=self.facts))

    def restore_state(self, state):
        self.account = deepcopy(state['account'])
        self.facts = deepcopy(state['facts'])

    def update(self, **values):
        self.account.update(values)

    def observe_item_icons(self, state, icons):
        return {}


def session(pkg):
    return chinai77.Campaign(hif_package_menu.PackageMenu(pkg), Tracker(), {'potential_rank': 1}, package=pkg)


def report():
    return dict(trace_run='test-run', idol=CARD, exam_policies={'qualify': chinai77.PROFILE, 'main': chinai77.PROFILE})


def row():
    return dict(stage='selection', slots=[0, 2], quotes={}, options=[dict(do='x'), dict(disabled=True), dict(do='y')],
                state=dict(idol=CARD, produce_id='produce-007', step=1, queue=[dict(t='day')], memory_cards={'1': [], '2': []}))


def test_start_restore_and_cleanup(monkeypatch):
    from agent.route import chinai77_roster

    monkeypatch.setattr(chinai77_roster, 'preflight_formation', lambda tracker, form: tracker.facts)
    pkg = package()
    previous = report()
    advisor = session(pkg)
    menu = advisor.policy
    sample = row()
    game = NS(s=sample['state'], options=lambda: sample['options'])
    with advisor.bind(previous, None, lambda: None):
        assert advisor.strict and advisor.engine == 'package' and advisor.idol == CARD
        assert chinai77.current_campaign() is advisor
        menu.confirm_formation(dict(idol={'id': CARD}))
        old_worker = menu.worker
        assert menu.choose('selection', game, [0, 2]) == 2
        assert old_worker.messages[-1]['start']['state']['memory_cards']['1'] == ['issued']
        assert game.s['memory_cards']['1'] == []
        assert menu.choose('selection', game, [0, 2]) == 2
        assert old_worker.messages[-1]['prior'] is None
        # Another public day on a different page cannot reuse the opening as its prior.
        menu.begin_page()
        game.s['step'] = 2
        assert menu.choose('selection', game, [0, 2]) == 2
        assert old_worker.messages[-1]['prior'] == {'receipt': 3}
        advisor.save()
    assert old_worker.closed and chinai77.current_campaign() is None
    previous = json.loads(json.dumps(previous))
    resumed = session(pkg)
    with resumed.bind(dict(report(), start_mode='resume'), previous, lambda: None):
        message, = resumed.policy.worker.messages
        assert message['restore'] and message['prior'] == {'receipt': 4}
    assert resumed.policy.worker is None and resumed.exam_provider is None


@pytest.mark.parametrize('mutation', ['revision', 'digest', 'idol', 'new_trace', 'account', 'counter', 'engine'])
def test_resume_rejects_incompatible_records(mutation):
    pkg = package()
    previous = report()
    with session(pkg).bind(previous, None, lambda: None):
        pass
    old = previous['chinai77']
    if mutation == 'revision':
        old['revision'] = 100
    elif mutation == 'digest':
        pkg.identity = 'c' * 64
    elif mutation == 'idol':
        previous['idol'] = 'i_card-hski-3-018'
    elif mutation == 'new_trace':
        previous['trace_run'] = 'another-game'
    elif mutation == 'account':
        old['state']['account']['potential_rank'] = 2
    elif mutation == 'engine':
        old['engine'] = 'v3'
    else:
        old['package']['calls'] += 1
    with pytest.raises(ValueError), session(pkg).bind(dict(report(), start_mode='resume'), previous, lambda: None):
        pytest.fail('accepted an unverified save')


@pytest.mark.parametrize('change', [
    {'model': 'older'}, {'slot': True}, {'slot': 0}, {'slot': 1}, {'slots': [2, 0]}, {'slots': [False, 2]},
    {'logits': [1.]}, {'logits': [0, float('nan')]}, {'logits': [0, float('inf')]}, {'logits': [0, True]},
    {'prior': {}}, {'blocked_slots': [0, 2]}, {'blocked_slots': [2]}, {'blocked_slots': [1]}, {'blocked_slots': [0, 0]},
])
def test_bad_reply_never_becomes_a_click(change):
    reply = dict(slot=2, slots=[0, 2], logits=[0., 1.], blocked_slots=[], model='example', prior={'ok': 1})
    reply.update(change)
    with pytest.raises(ValueError):
        hif_package_menu._checked_choice(reply, [0, 2], 'example')


@pytest.mark.parametrize('mutation', ['wrong_ordinal', 'disabled', 'future', 'off', 'wrong_bottle', 'wrong_scene'])
def test_unsupported_request_fails_before_worker(mutation):
    pkg, item = package(), row()
    item['state'].update(drinks=['d'], queue=[dict(t='shop')])
    item['options'][2] = dict(drop_drink=True, i=0, id='d')
    if mutation == 'wrong_ordinal':
        item['slots'] = [0, 0]
    elif mutation == 'disabled':
        item['slots'] = [0, 1]
    elif mutation == 'future':
        item['state']['queue'].append({'t': 'tomorrow'})
    elif mutation == 'off':
        pkg.allow_consult_discard = False
    elif mutation == 'wrong_bottle':
        item['options'][2]['id'] = 'other'
    elif mutation == 'wrong_scene':
        item['state']['queue'][0]['t'] = 'discard'
    pkg.open_menu = lambda: pytest.fail('started a worker before validating the request')
    with pytest.raises(ValueError):
        hif_package_menu.PackageMenu(pkg).decide(item)


@pytest.mark.parametrize('full,qualifier,menu,engine', [
    (False, None, 'package', 'package'), (True, 'uinet-2.1', 'package', 'package'),
    (True, chinai77.PROFILE, 'package', 'v3'), (True, chinai77.PROFILE, 'legacy', 'package'),
])
def test_never_mix_old_and_new_policies(monkeypatch, full, qualifier, menu, engine):
    monkeypatch.setattr(hif_package, 'load_package', lambda *a: pytest.fail('should not load a package'))
    with pytest.raises(ValueError):
        chinai77.prepare(full=full, idol=CARD, qualifier=qualifier, finals=chinai77.PROFILE,
                         settings=dict(chinai_menu=menu, chinai_opening=engine, hif_package_id='local-a'))


def test_preview_avoids_reopening_cancelled_targets():
    guard = hif_package_menu._MenuPreview()
    parent = NS(s={'queue': [{'t': 'target', 'purpose': 'change'}]})
    child = NS(s={'queue': [{'t': 'offer'}]})
    choices = [{'pick': 0}, {'back': True}]
    for i in (0, 1):
        valid, tag = guard.allowed(parent, [], [0, 1])
        assert valid[0] == i
        guard.remember(tag, i, {})
        valid, tag = guard.allowed(child, choices, [0, 1])
        assert valid == [0, 1]
        guard.remember(tag, 1, choices[1])
    valid, tag = guard.allowed(parent, [], [0, 1])
    guard.remember(tag, 0, {})
    assert guard.allowed(child, choices, [0, 1])[0] == [0]


def test_resume_only_restores_private_state_for_the_chosen_menu():
    pkg = package()
    previous = report()
    with session(pkg).bind(previous, None, lambda: None):
        pass
    saved = previous['chinai77']
    saved['consult_discard'] = dict(phase='in_flight', jobs=[12])
    previous['exam_policies']['main'] = 'uinet-2.1'
    original = deepcopy(previous)
    with session(pkg).bind(dict(report(), start_mode='resume'), previous, lambda: None) as resumed:
        assert resumed.details['consult_discard'] == saved['consult_discard']
        assert resumed.details['package'] == saved['package']
    builtin = chinai77.Campaign(NS(), Tracker(), {})
    with builtin.bind(dict(report(), start_mode='resume'), previous, lambda: None):
        assert 'package' not in builtin.details and 'consult_discard' not in builtin.details
    assert previous == original


def test_legacy_empty_tool_report_does_not_require_a_trace():
    advisor = chinai77.Campaign(NS(), Tracker(), {})
    with advisor.bind({}, None, None):
        assert chinai77.current_campaign() is advisor


@pytest.mark.parametrize('field', ['seed', 'rng', 'npcs', 'schedule', 'next_task'])
def test_even_nested_hidden_state_never_reaches_menu_worker(field):
    pkg, item = package(), row()
    pkg.open_menu = lambda: pytest.fail('unexpected request')
    item['options'][0]['inner'] = [{field: 1}]
    with pytest.raises(ValueError, match='未公开'):
        hif_package_menu.PackageMenu(pkg).decide(item)


def test_completion_checks_all_five_receipts_and_both_segments():
    advisor = session(package())
    advisor.details = {'issues': {}}
    results = {label: {} for label in ('qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2')}
    advisor.tracker.export_state = lambda: {'exams': results}
    advisor.policy.data = {'stages': {'selection': 1, 'main': 1, 'interval': 1}}

    def incomplete():
        advisor.verify_completion()
        assert advisor.details.pop('verified_outcomes') is False and advisor.details['issues']

    for label in list(results):
        del results[label]
        incomplete()
        results[label] = {}
    for key in ('consult_discard', 'last_consult_discard'):
        advisor.details[key] = {'phase': 'in_flight', 'jobs': [8]}
        incomplete()
        assert advisor.details.pop(key)['jobs'] == [8]
    advisor.policy.data['stages'].pop('interval')
    incomplete()
    advisor.policy.data['stages']['interval'] = 1
    advisor.verify_completion()
    assert advisor.details['verified_outcomes'] is True
    advisor.details.update(verified_outcomes=False, last_consult_discard={'phase': 'verified'})
    advisor.verify_completion()
    assert advisor.details['verified_outcomes'] is False


def test_between_exams_only_the_active_worker_stays_open(monkeypatch):
    from agent.route import chinai77_roster

    monkeypatch.setattr(chinai77_roster, 'preflight_formation', lambda tracker, form: tracker.facts)
    pkg = package()
    advisor = session(pkg)
    with advisor.bind(report(), None, lambda: None):
        menu = advisor.policy
        menu.confirm_formation(dict(idol={'id': CARD}))
        sample = row()
        game = NS(s=sample['state'], options=lambda: sample['options'])
        menu.choose('selection', game, [0, 2])
        initial = menu.worker
        exam = advisor.exam_provider._get()
        assert initial.closed and menu.worker is None
        assert advisor.exam_provider._get() is exam
        menu.begin_page()
        game.s['step'] = 2
        assert menu.choose('selection', game, [0, 2]) == 2
        assert exam._stream is None
        restore, update = menu.worker.messages
        assert restore['restore'] and restore['prior'] == update['prior']
        menu.suspend()
        menu.data['prior'] = {'receipt': -1}
        with pytest.raises(ValueError, match='策略包历史'):
            menu.choose('selection', game, [0, 2])
