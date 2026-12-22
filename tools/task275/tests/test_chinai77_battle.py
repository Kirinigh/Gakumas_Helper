"""Only current host actions can leave the rule-77 adapter."""
import sys
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.live_decision.high_score import chinai77_battle as battle
from agent.live_decision.high_score.contracts import (
    CardRef,
    PlanType,
    ActionKind,
    DeckBelief,
    GameAction,
    DecisionKind,
    DeckKnowledge,
    StrategyState,
    DecisionRequest,
    CapabilityReport,
)
from agent.live_decision.high_score.chinai77_battle_worker import Unsupported, _phase_counts, _bundled_paths


@pytest.mark.parametrize('phase,field', [(23, 'phase_count'), (25, 'phase_count'), (44, 'interval44_count'),
                                          (52, 'interval52_count'), (53, 'interval53_count')])
def test_import_settled_trigger_phase_counts(phase, field):
    row = SimpleNamespace()
    _phase_counts(row, {phase}, dict(phases=[[phase, 3]], after_seen=3 if phase == 44 else 0))
    assert getattr(row, field) == 3 and row.has_interval44 is (phase == 44)
    _phase_counts(row, {phase}, dict(phases=[], after_seen=0))
    assert getattr(row, field) == 0 and not row.has_interval44


@pytest.mark.parametrize('phases,pairs', [({44}, [[44, 1]]), ({44}, [[23, 2]]), ({23, 25}, []),
                                         ({25}, [[25, -1]]), ({52}, [[52, 1], [52, 1]]), ({54}, [[54, 1]])])
def test_do_not_guess_incompatible_or_unsettled_trigger_count(phases, pairs):
    with pytest.raises(Unsupported, match='unknown_trigger_counter'):
        _phase_counts(SimpleNamespace(), phases, dict(phases=pairs, after_seen=0))


def test_embedded_python_site_is_local_to_this_solver(tmp_path):
    home = tmp_path / 'python'
    home.mkdir()
    exe = home / 'python.exe'
    solver = tmp_path / 'data' / 'chinai77' / 'solver77'
    entries = [str(home), str(home / 'Lib' / 'site-packages')]
    assert not _bundled_paths(solver, exe, entries)
    (home / f'python{sys.version_info.major}{sys.version_info.minor}._pth').write_text('import site\n')
    assert _bundled_paths(solver, exe, entries)
    assert not _bundled_paths(solver, exe, entries + [str(tmp_path / 'unrelated')])
    assert not _bundled_paths(solver, exe, entries + [''])
    assert not _bundled_paths(tmp_path / 'other', exe, entries)


@pytest.fixture
def observed():
    first, second = CardRef('copy-a', '1'), CardRef('copy-b', '1')
    hand = (second, first)
    state = StrategyState(2, 1, 100, 24, 40, 3, 1, 5, 1., DeckBelief(hand, hand, ()),
                          drinks=('d', 'd'), turn_attributes=('vocal',))
    request = DecisionRequest('frame', PlanType.SENSE, DecisionKind.LIVE, state, CapabilityReport(True, True, True, True, True),
                              card_slots=(('copy-a', 0), ('copy-b', 1)), drink_slots=((0, 'd'), (3, 'd')))
    actions = {('drink', 0): GameAction(ActionKind.USE_DRINK, drink_id='d', source_slot=0),
               ('drink', 1): GameAction(ActionKind.USE_DRINK, drink_id='d', source_slot=3),
               ('play', 0): GameAction(ActionKind.PLAY_CARD, 'copy-b', source_slot=1),
               ('play', 1): GameAction(ActionKind.PLAY_CARD, 'copy-a', source_slot=0),
               ('end',): GameAction(ActionKind.END_TURN)}
    host = SimpleNamespace(unread_formation_cards=0, choice_receipts=[], candidate=None, move_deck=None,
                           native=SimpleNamespace(zone=lambda _: ['copy-b', 'copy-a']), actions=actions,
                           choose=Mock(return_value=actions[('end',)]))
    return host, request, tuple(actions.values())


@pytest.mark.parametrize('token,slot', [(('play', 0), 1), (('play', 1), 0), (('drink', 1), 3), (('end',), None)])
def test_same_form_copies_and_drinks_bind_by_physical_occurrence(observed, monkeypatch, token, slot):
    host, request, legal = observed
    monkeypatch.setattr(battle, '_position', lambda *_: {})
    worker = Mock()
    worker.search.return_value = dict(action=list(token), worlds=5, expansions=100)
    logs = []
    policy = battle.Chinai77Battle(host, None, report=logs.append)
    policy._worker = worker
    action = policy.choose(request, legal)
    assert action is host.actions[token] and action.source_slot == slot
    assert logs[0]['source'] == 'gkms77' and logs[0]['scope'] == 'known_composition'
    host.choose.assert_not_called()
    policy.on_final_score(123)
    policy.close()
    worker.close.assert_called_once_with()


@pytest.mark.parametrize('cause', ['no_visible_majority', 'search_timeout', 'unbound_hand', 'proposal_not_visible'])
def test_strict_solver_never_hands_an_unresolved_decision_to_the_host(observed, monkeypatch, cause):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    host, request, legal = observed
    monkeypatch.setattr(battle, '_position', lambda *_: {})
    records = []
    policy = battle.Chinai77Battle(host, None, strict=True, report=records.append)
    worker = policy._worker = Mock()
    if cause == 'unbound_hand':
        host.native.zone = lambda _: ['copy-a', 'copy-b']
    elif cause == 'proposal_not_visible':
        worker.search.return_value = dict(action=['play', 9], worlds=5, expansions=3)
    else:
        worker.search.side_effect = battle._Unavailable(cause)
    with pytest.raises(ChinaiAcceptanceError, match=cause):
        policy.choose(request, legal)
    assert records == [policy.last_report]
    assert records[0]['source'] == 'blocked' and records[0]['engine'] == 'solver'
    assert records[0]['reason'] == cause
    assert worker.search.call_count == int(cause != 'unbound_hand')
    host.choose.assert_not_called()


def test_strict_solver_can_itself_select_skip(observed, monkeypatch):
    host, request, legal = observed
    monkeypatch.setattr(battle, '_position', lambda *_: {})
    policy = battle.Chinai77Battle(host, None, strict=True)
    worker = policy._worker = Mock()
    worker.search.return_value = dict(action=['end'], worlds=5, expansions=3)
    assert policy.choose(request, legal) is host.actions['end',]
    assert policy.last_report['source'] == 'gkms77'
    host.choose.assert_not_called()


@pytest.mark.parametrize('token', [['play', 4], ['play', True], ['select', [0]], ['play', 0], ['drink', 0]])
def test_invisible_or_compound_proposal_goes_back_to_original_host(observed, monkeypatch, token):
    host, request, legal = observed
    legal = tuple(a for a in legal if a.source_slot not in (0, 1))
    monkeypatch.setattr(battle, '_position', lambda *_: {})
    policy = battle.Chinai77Battle(host, None)
    policy._worker = Mock()
    policy._worker.search.return_value = dict(action=token, worlds=5, expansions=100)
    assert policy.choose(request, legal) is host.actions[('end',)]
    host.choose.assert_called_once_with(request, legal)
    assert policy.last_report['source'] == 'host'


@pytest.mark.parametrize('failure', ['pending', 'wrong_hand', 'unread_rule', 'stale_intent', 'order'])
def test_no_search_without_a_current_bound_position(observed, monkeypatch, failure):
    host, request, legal = observed
    if failure == 'pending':
        host.choice_receipts.append(object())
    elif failure == 'wrong_hand':
        host.native.zone = lambda _: ['copy-a', 'copy-b']
    elif failure == 'unread_rule':
        request = replace(request, capabilities=replace(request.capabilities, model_supported=False))
    elif failure == 'stale_intent':
        host.candidate = object()
    else:
        deck = replace(request.state.deck, knowledge=DeckKnowledge.KNOWN_ORDER)
        request = replace(request, state=replace(request.state, deck=deck))
    monkeypatch.setattr(battle, '_Worker', lambda *_: pytest.fail('unexpected search'))
    policy = battle.Chinai77Battle(host, None)
    assert policy.choose(request, legal) == host.choose.return_value
    host.choose.assert_called_once_with(request, legal)
    assert policy.last_report['source'] == 'host'


def test_missing_or_wrong_runtime_is_explicit_and_stopped(observed, monkeypatch):
    host, request, legal = observed
    monkeypatch.setattr(battle, '_position', lambda *_: {})
    policy = battle.Chinai77Battle(host, sys.executable)
    assert policy.choose(request, legal) is host.choose.return_value
    assert policy.last_report['reason'] == 'runtime_unavailable'
    assert policy._worker is None and policy._stopped


def test_native_opening_must_not_assign_a_branch_to_one_arbitrary_copy():
    cards = [SimpleNamespace(card_id='C', base_upgrade=1, custom_override=None) for _ in range(2)]
    rows = [dict(card_id='C', upgrade=1, customized=True, customize=[['branch', 1]]),
            dict(card_id='C', upgrade=1, customized=False)]
    battle.prepare_opening_deck(SimpleNamespace(chinai77_deck=rows), cards)
    assert all(card.custom_override is None for card in cards)
    battle.prepare_opening_deck(SimpleNamespace(chinai77_deck=[rows[0]] * 2), cards)
    assert all(card.custom_override == [dict(id='branch', count=1)] for card in cards)


def _mixed_copies():
    cards = [dict(guid=g, card_id=key, base_upgrade=1, custom_override=None, customize_counts=[])
             for g, key in (('a', 'x'), ('b', 'x'), ('c', 'y'))]
    raw = dict(current_turn=1, exam_card_play_count=0, cards=cards,
               zones=dict(deck=[1, 0], hand=[2], grave=[], lost=[], hold=[]))
    deck = [dict(card_id='x', upgrade=1, customize={'branch': 2}),
            dict(card_id='x', upgrade=1, customized=False), dict(card_id='y', upgrade=1, customize={'other': 1})]
    groups, explicit = battle._confirmed_customizations(deck)
    assert explicit
    return raw, groups


def test_mixed_deck_uses_receipt_multiset_not_draw_order_or_hidden_hand_identity():
    raw, groups = _mixed_copies()
    badge = Mock(side_effect=AssertionError('no mixed form in hand'))
    expected = {'b': (('branch', 2),), 'c': (('other', 1),)}
    assert battle._observed_customizations(raw, groups, {'c': 0}, badge) == expected
    raw['zones']['deck'].reverse()
    groups['x', 1].reverse()
    assert battle._observed_customizations(raw, groups, {'c': 0}, badge) == expected
    raw['current_turn'] = 2
    with pytest.raises(battle._Unavailable, match='customization_conflict'):
        battle._observed_customizations(raw, groups, {'c': 0}, badge)


def test_mixed_draw_obeys_physical_slot_without_moving_used_copies():
    raw, groups = _mixed_copies()
    raw['cards'][1]['custom_override'] = [['branch', 2]]
    raw['cards'][2]['custom_override'] = [['other', 1]]
    raw['current_turn'] = 2
    raw['zones'].update(deck=[1], hand=[2, 0])
    slots = {'a': 1, 'c': 0}
    for mark, edits in [(True, {'a': (('branch', 2),), 'b': ()}), (False, {})]:
        badge = Mock(return_value=mark)
        assert battle._observed_customizations(raw, groups, slots, badge) == edits
        badge.assert_called_once_with(1)
    with pytest.raises(battle._Unavailable, match='customization_ambiguous'):
        battle._observed_customizations(raw, groups, slots, lambda _: None)
    raw['zones'].update(deck=[], grave=[1])
    assert battle._observed_customizations(raw, groups, slots, lambda _: pytest.fail('already unique')) == {}


def test_simultaneous_mixed_draw_keeps_two_real_marks_distinct():
    raw, groups = _mixed_copies()
    raw['zones'].update(deck=[2], hand=[1, 0])
    slots = {'a': 1, 'b': 0}
    edits = battle._observed_customizations(raw, groups, slots, [False, True].__getitem__)
    assert edits == {'a': (('branch', 2),), 'c': (('other', 1),)}
    with pytest.raises(battle._Unavailable, match='customization_ambiguous'):
        battle._observed_customizations(raw, groups, slots, lambda _: True)
    groups['x', 1] = [(('branch', 1),), (('branch', 2),)]
    with pytest.raises(battle._Unavailable, match='customization_ambiguous'):
        battle._observed_customizations(raw, groups, slots, lambda _: True)


def test_confirmation_can_bind_only_interchangeable_copies_without_a_physical_marker():
    card = dict(id='x', u=1, tmp=0, supports=[])
    observation = dict(hand=[card.copy()], deck=[card.copy()])
    assert battle._bind_customizations(observation, None) == ('unverified', 0)
    confirmed = dict(card_id='x', upgrade=1, customized=True, customize={'custom': 2})
    assert battle._bind_customizations(observation, [confirmed, confirmed]) == ('confirmed', 2)
    assert observation['hand'][0]['c'] == observation['deck'][0]['c'] == [['custom', 2]]
    observation['deck'][0]['c'] = [['custom', 1]]
    assert battle._bind_customizations(observation, [dict(confirmed, customize={'custom': 1}), confirmed]) == ('confirmed', 2)
    assert observation['hand'][0]['c'] == [['custom', 2]]


@pytest.mark.parametrize('rows,reason', [
    ([dict(card_id='x', upgrade=1, customized=True)], 'customization_unresolved'),
    ([dict(card_id='x', upgrade=1, cz=[['branch', 0]])], 'customization_unresolved'),
    ([dict(card_id='x', upgrade=1, customized=False, customize={'branch': 1})], 'customization_conflict'),
    ([dict(card_id='x', upgrade=1, customize={'branch': 1}), dict(card_id='x', upgrade=1)], 'customization_ambiguous'),
    ([dict(card_id='wrong', upgrade=1, customize={'branch': 1})], 'customization_ambiguous'),
])
def test_missing_conflicting_or_nonunique_customs_are_reported_before_search(observed, monkeypatch, rows, reason):
    host, request, legal = observed
    host.rules = SimpleNamespace(chinai77_deck=rows)
    card = dict(id='x', u=1, tmp=0, supports=[])
    monkeypatch.setattr(battle, '_position', lambda *_: dict(hand=[card.copy(), card.copy()]))
    monkeypatch.setattr(battle, '_Worker', lambda *_: pytest.fail('unexpected search'))
    policy = battle.Chinai77Battle(host, None)
    assert policy.choose(request, legal) == host.choose.return_value
    assert policy.last_report['source'] == 'host' and policy.last_report['reason'] == reason
    assert policy.last_report['customization'] == 'unresolved'
