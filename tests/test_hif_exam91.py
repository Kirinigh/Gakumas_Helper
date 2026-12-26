"""Device-free, public-screen checks for the registered rule 91 route."""
import sys
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.route import chinai77, chinai77_briefing
from agent.live_decision.high_score import policy_factory
from agent.live_decision.high_score import chinai77_battle as battle
from agent.live_decision.high_score.contracts import (
    CardRef,
    PlanType,
    ActionKind,
    DeckBelief,
    GameAction,
    DecisionKind,
    StrategyState,
    DecisionRequest,
    CapabilityReport,
)
from agent.live_decision.high_score.chinai91_battle import ExamProvider91

CARD = 'i_card-test-3-007'
RATES = (1150, 4920, 3700)
SCREEN = [115, 492, 370]
SUPPORTS = [dict(support_card_id=f's_card-{i}', permil=40 + i) for i in range(6)]


def result(**updates):
    return dict(dict(action=['play', 0], worlds=5, expansions=128, targets=[],
                     evaluation=dict(rules=91, objective='raw_score')), **updates)


def observation(phase='AUDITION_MID1', produce='produce-007'):
    return dict(v='uiobs.v2', exam=dict(idol=CARD, turn=1, limit=1, plan=2, permil=list(RATES),
                                        step=phase, produce=produce, types=[1]),
                num=dict(score=0, stamina=10, max_stamina=30, block=0),
                hand=[dict(id='face', u=0)], deck=[], grave=[], lost=[], hold=[],
                legal=[['play', 0], ['end']], drinks=[], seed='must-not-be-sent')


@pytest.fixture
def worker():
    stream = Mock()
    stream.send.side_effect = lambda r: {**r, 'result': result()}
    package = SimpleNamespace(exam='public91-v1', idol=CARD, master='test-catalogue', open_exam=lambda: stream)
    return ExamProvider91(package), stream


def test_hello_bound_to_registered_solver():
    package = SimpleNamespace(exam='other', open_exam=Mock())
    with pytest.raises(ValueError, match='unsupported_exam_provider'):
        ExamProvider91(package)
    package.open_exam.assert_not_called()


@pytest.mark.parametrize('bad', [dict(seq=True), dict(seq=2), dict(rules=77), dict(master='other'),
                                 dict(idol=battle.IDOL), dict(op='select'), dict(v=True)])
def test_rejects_stale_or_cross_package_replies(worker, bad):
    engine, stream = worker
    stream.send.side_effect = lambda r: {**r, 'result': result(), **bad}
    with pytest.raises(ValueError, match='worker_protocol'):
        engine.search(observation())
    with pytest.raises(ValueError, match='worker_stopped'):
        engine.search(observation())
    stream.close.assert_called_once()


@pytest.mark.parametrize('malformed', [
    dict(action=['play', True]), dict(action=['play', 1]), dict(action=['drink', 0]),
    dict(action=['select', [0]]), dict(action=['end', 0]), dict(worlds=0), dict(expansions=-2),
    dict(evaluation={}), dict(targets=[dict(effect='e', cards=[dict(zone='deck', card={'id': 'ghost'})])]),
])
def test_rejects_malformed_or_offscreen_action(worker, malformed):
    engine, stream = worker
    stream.send.side_effect = lambda r: {**r, 'result': result(**malformed)}
    with pytest.raises(ValueError):
        engine.search(observation())


def test_briefing_and_selection_use_campaign_worker(worker):
    engine, stream = worker
    results = iter([dict(permil=list(RATES)), dict(rule='greedy_select_policy', numbers=[11]),
                    dict(rule='greedy_select_policy', numbers=[12])])
    stream.send.side_effect = lambda r: {**r, 'result': next(results)}
    assert engine.exam_bonuses(dict(idol=CARD)) == RATES
    menu = dict(cards=[dict(number=11)], minimum=1, maximum=1, effect='test')
    assert engine.select_cards(menu)['numbers'] == [11]
    with pytest.raises(ValueError, match='invalid_choice_response'):
        engine.select_cards(menu)
    assert [call.args[0]['seq'] for call in stream.send.call_args_list] == [1, 2, 3]


def _host(snapshot):
    card = CardRef('instance', 'face')
    state = StrategyState(1, 1, 0, 10, 30, 0, 1, 5, 1., DeckBelief((card,), (card,), ()), turn_attributes=('vocal',))
    request = DecisionRequest('frame', PlanType.SENSE, DecisionKind.LIVE, state, CapabilityReport(True, True, True, True, True),
                              card_slots=(('instance', 2),))
    actions = {('play', 0): GameAction(ActionKind.PLAY_CARD, 'instance', source_slot=2),
               ('end',): GameAction(ActionKind.END_TURN)}
    raw = dict(ended=False, playing=None, pending_start=False, exam_card_play_count=0, remaining_actions=1,
               zones=dict(hand=[0]), status=dict(create_count=0, effects=[]),
               counters=dict(totalConsumeStamina=4, currentTurnTotalConsumeStamina=2,
                             currentTurnTotalAddParameter=0, blockConsumptionSumCount=0),
               cards=[dict(tmp_upgrade=0, support_upgrades=[], move_used_in_turn=False,
                           stamina_specify=False, affect_grow=False)])
    ui = SimpleNamespace(card_spec=lambda *_: dict(id='face', u=0))
    session = SimpleNamespace(actions=actions, choose=Mock(), unread_formation_cards=0, observation_version=2,
                              choice_receipts=[], candidate=None, move_deck=None, multipliers=RATES,
                              rules=SimpleNamespace(uiobs=ui), _observation=lambda _: snapshot,
                              native=SimpleNamespace(zone=lambda z: ['instance'] if z == 'hand' else [],
                                                     export_json=lambda: json.dumps(raw)))
    return session, request


@pytest.mark.parametrize("start, end, gain, expected", [
    ((1, 20, "dance"), (1, 60, "dance"), 60, [0, 60, 0]),
    ((1, 20, "dance"), (2, 60, "visual"), 13, [0, 47, 13]),
    ((1, 20, "dance"), (2, 60, "dance"), None, [0, 60, 0]),
    ((1, 20, "dance"), (2, 60, "visual"), None, None),
    ((1, 20, "dance"), (2, 60, "visual"), 41, None),
    ((1, 20, "dance"), (2, 60, "visual"), True, None),
    ((1, 20, "dance"), (3, 60, "visual"), 5, None),
    ((2, 20, "dance"), (3, 60, "visual"), 5, None),
])
def test_committed_turn_boundary_never_charges_next_turn_twice(start, end, gain, expected):
    def state(values):
        turn, score, attr = values
        return SimpleNamespace(turn=turn, score=score, turn_attributes=(attr,))

    assert battle.score_parts91(None, state(start), state(end), gain) == expected


def test_native_commit_reads_new_turn_effects_only_after_receipt():
    before = SimpleNamespace(turn=3, score=100, turn_attributes=('vocal', 'dance'))
    after = SimpleNamespace(turn=4, score=150, turn_attributes=('dance',), pending_choice=False, terminal=False)
    native = SimpleNamespace(current_turn=4, score=150,
                             export_json=lambda: json.dumps({'counters': {'currentTurnTotalAddParameter': 30}}))
    action = GameAction(ActionKind.END_TURN)
    policy = battle.Chinai77Battle(SimpleNamespace(native=native), None, exam_provider=object(), progress={'parts': [50, 20, 30]})
    policy.committed(before, action, after)
    assert policy.progress['parts'] == [70, 50, 30]
    native.current_turn = 3
    policy.progress['parts'] = [50, 20, 30]
    policy.committed(before, action, after)
    assert policy.progress['parts'] is None


def test_five_exams_share_one_provider_and_use_real_visible_slots(worker, monkeypatch):
    engine, stream = worker
    monkeypatch.setattr(battle, '_Worker', lambda *_: pytest.fail('unexpected legacy worker'))
    for seq, (kind, phase) in enumerate([('007', 'MID1'), ('007', 'MID2'), ('007', 'FINAL'),
                                         ('008', 'MID1'), ('008', 'FINAL')], 1):
        session, request = _host(observation('AUDITION_' + phase, 'produce-' + kind))
        policy = battle.Chinai77Battle(session, None, exam_provider=engine, screen_percent=SCREEN, support_cards=SUPPORTS)
        token = policy.choose(request, tuple(session.actions.values()))
        assert token is session.actions['play', 0] and token.source_slot == 2
        assert policy.last_report['source'] == 'gkms91'
        assert policy.last_report['rates'] == 'matched'
        policy.on_final_score(123)
        assert stream.send.call_args.args[0]['seq'] == seq
        data = stream.send.call_args.args[0]['data']
        assert data['counters']['currentTurnTotalConsumeStamina'] == 2
        assert data['support_cards'] == SUPPORTS and data['turn_used_supports'] is None
        assert 'seed' not in data and data['playable_base'] == 1
        stream.close.assert_not_called()
        session.choose.assert_not_called()
    engine.close()
    engine.close()
    stream.close.assert_called_once()


@pytest.mark.parametrize('fault', ['missing_screen', 'rates', 'unknown_deck', 'wrong_idol', 'missing_supports'])
def test_never_falls_back_to_another_policy(worker, monkeypatch, fault):
    engine, stream = worker
    snapshot = observation()
    session, request = _host(snapshot)
    if fault == 'unknown_deck':
        session.unread_formation_cards = 1
    elif fault == 'wrong_idol':
        snapshot['exam']['idol'] = battle.IDOL
    rates = None if fault == 'missing_screen' else [0, 0, 0] if fault == 'rates' else SCREEN
    policy = battle.Chinai77Battle(session, None, exam_provider=engine, screen_percent=rates,
                                   support_cards=None if fault == 'missing_supports' else SUPPORTS)
    monkeypatch.setitem(sys.modules, 'agent.route.chinai77_strict', SimpleNamespace(ChinaiAcceptanceError=RuntimeError))
    with pytest.raises(RuntimeError, match='solver91'):
        policy.choose(request, tuple(session.actions.values()))
    assert policy.last_report['source'] == 'blocked'
    stream.send.assert_not_called()
    session.choose.assert_not_called()


def test_native_factory_requires_registered_idol(worker, monkeypatch):
    engine, _ = worker
    profile = SimpleNamespace(idol=CARD, package_mode=True, strict=True, open_battle=Mock(), exam_provider=engine)
    monkeypatch.setattr(chinai77, 'current_campaign', lambda: profile)
    exam = dict(produce='produce-007', idol=CARD)
    opened = policy_factory._native_chinai(None, exam=exam)
    assert opened.open_session_strategy == profile.open_battle and opened.model is None
    with pytest.raises(ValueError):
        policy_factory._native_chinai(None, exam=dict(exam, idol=battle.IDOL))


def test_opening_briefing_avoids_rule77_even_when_panel_is_complete(worker, monkeypatch):
    engine, stream = worker
    stream.send.side_effect = lambda r: {**r, 'result': dict(permil=list(RATES))}
    tracker = SimpleNamespace(audition_effect=0, exam_resources=lambda *_: {},
                              _supports=lambda *_: ([dict(id=r['support_card_id'], permil=r['permil']) for r in SUPPORTS], {}))
    advisor = SimpleNamespace(engine='package', exam_provider=engine, package_mode=True, tracker=tracker, save=Mock(), issue=Mock(),
        details=dict(briefing=dict(exam_no=1, parameters=[200, 400, 300], star=20)))
    host = SimpleNamespace(label='qualify-1', entry=SimpleNamespace(), opening_panel=dict(
        permil=dict(zip(('Vo', 'Da', 'Vi'), RATES, strict=True))),
        session=SimpleNamespace(state=SimpleNamespace(produce={}, sources={}, seq=1)))
    monkeypatch.setattr(chinai77_briefing, 'hiro_module', lambda _: SimpleNamespace(Source=Mock()))
    monkeypatch.setattr(battle, '_Worker', lambda *_: pytest.fail('old rule for briefing'))
    chinai77_briefing.opening_inputs(host, advisor)
    assert host.opening_bonus == RATES
    assert stream.send.call_args.args[0]['data']['idol'] == CARD
    assert advisor.details['exam_inputs']['qualify-1']['support_cards'] == SUPPORTS
    stream.close.assert_not_called()
