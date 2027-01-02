"""External advice is a proposal. Physical jobs and observed results stay with GKH."""

import json
from types import SimpleNamespace as NS
from dataclasses import replace
from unittest.mock import Mock

import pytest
from gkms_release_fixtures import initial, request
from test_live_core_screen import bottle, visible  # noqa: F401

from agent.production import exam_advisor
from agent.live_decision.high_score import policy_factory as factory
from agent.live_decision.live_core.hud import ExamHud, Reading
from agent.live_decision.live_core.loop import Effect
from agent.live_decision.live_core.ports import NativePort, ScreenPort, token_for
from agent.live_decision.live_core.screen import ScreenReader
from agent.live_decision.idol_road_runtime import TowerFrame
from agent.live_decision.high_score.contracts import ActionKind, BattleStep, GameAction
from agent.live_decision.live_core.advisor_view import native_view
from agent.live_decision.high_score.decision_box import open_native_decision_box

END = GameAction(ActionKind.END_TURN)


class Client:
    def __init__(self, reply, failure=None):
        self.reply, self.failure = reply, failure
        self.history = []

    def _event(self, method, params):
        self.history.append((method, json.loads(json.dumps(params, allow_nan=False))))
        if method == self.failure:
            raise TimeoutError('local')

    def call(self, method, params, timeout_s):
        assert timeout_s == 30.
        self._event(method, params)
        if method == 'exam.decide':
            params['legal'].clear()  # Never shares the host's mutable data.
            return self.reply

    def notify(self, method, params):
        self._event(method, params)

    @property
    def methods(self):
        return [k for k, _ in self.history]


def position():
    state = initial()
    cards = list(state.deck.hand)
    cards[1] = replace(cards[1], card_id=cards[0].card_id)
    state = replace(state, deck=replace(state.deck, hand=tuple(cards),
                                        all_cards=tuple(cards) + state.deck.draw_pile), drinks=('22', '22'))
    req = request(state, card_slots=(('hand-0', 1), ('hand-1', 0), ('hand-2', 2)), drink_slots=((0, '22'), (3, '22')))
    req.validate()
    frame = TowerFrame('fresh', 9, 'visual', 0, 36, 0, ('343', '343', '862'), req.drink_slots,
                       (0, 1, 2), (3,), estimated_upgrade_slots=frozenset({0}), explicit_upgrade_slots=frozenset({1}))
    hud = ExamHud(frame.frame_id, 'r2', {
        'score': Reading(0, 'ranking'), 'genki': Reading(0, 'genki_hud'),
        'stamina': Reading(36, 'stamina_hud'), 'remaining_turns': Reading(9, 'countdown'),
        'attribute': Reading('visual', 'attribute_hud'), 'visible_permil': Reading(3815, 'hud'),
        'statuses': Reading((('concentration', 6),), 'status_values'),
        'drink_slots': Reading((('UNKNOWN', None, None), ('EMPTY', None, None),
                                ('EMPTY', None, None), ('OCCUPIED', '22', True)), 'drink_icons'),
        'max_stamina': Reading(80, 'loadout', True), 'plan': Reading('private'),
    })
    rules = NS(cards={('same', 1): ['343'], ('other', 1): ['862']}, drink_forms={'22': 'vinegar'})
    legal = (GameAction(ActionKind.PLAY_CARD, 'hand-0', source_slot=1),
             GameAction(ActionKind.PLAY_CARD, 'hand-1', source_slot=0),
             GameAction(ActionKind.USE_DRINK, drink_id='22', source_slot=3), END)
    return req, NS(observation=frame, hud=hud), rules, legal


def scenario(reply, *, failure=None, misses=False, blocked=()):
    req, screen, rules, choices = position()
    client = Client(reply, failure)
    chosen = Mock(return_value=END)
    session = NS(choose=chosen, exam={'produce': 'produce-008', 'seed': 'private'}, observe_transition=Mock())
    rules.open = lambda *_a, **_kw: session
    with factory.use_exam_advisor(client, modes=['hif']):
        box, same = open_native_decision_box('uinet-2.1', rules, req, None, [], model=NS(version=2),
                                             item_uses={}, statuses={}, exam=session.exam)
    assert same is session
    host = NS(native_session=session, native_rules=rules, log=Mock(), action_feedback=Mock(),
              current_card_target=Mock(return_value=(screen, 1, (9, 10, 11, 12))),
              current_drink_target=Mock(return_value=(4, 5)), current_skip=Mock(return_value=(9, 10, 20, 30)),
              live_screen=screen, position_owner='private', context=NS(tasker=NS(stopping=False)))
    from agent.live_decision.live_core.maa_exam import MaaExam

    bridge = MaaExam(None, host, box, lambda _: choices)
    bridge.refresh_live = Mock(return_value=req)
    bridge.recognized_frame = lambda image, current: NS(screen=current, img=image, remaining=9)
    port = NativePort(bridge, 'r2', pytest.fail, None)
    port.memory.turn = req.state.turn
    port.memory.blocked = list(blocked)
    port.capture = Mock(return_value=None if misses else object())
    port.dialog_top = Mock(return_value=None)
    port.recognize = Mock(return_value=NS(img=None))
    port._execute = Mock(return_value=True)
    return NS(client=client, chosen=chosen, box=box, host=host, port=port, req=req,
              screen=screen, legal=choices, frame=NS(screen=screen, remaining=9, img=None))


def test_filters_hidden_order_and_unknown_or_estimated_reads():
    req, screen, rules, legal = position()
    keys = tuple(map(token_for, legal))
    first = native_view(screen, rules, keys)
    assert first['hand'] == [dict(slot=0, card_id='same', upgrade=None, available=True),
                             dict(slot=1, card_id='same', upgrade=1, available=True),
                             dict(slot=2, card_id='other', upgrade=None, available=False)]
    assert first['drinks'] == [dict(slot=0, drink_id=None, available=False),
                               dict(slot=3, drink_id='vinegar', available=True)]
    assert first['genki'] == first['score'] == 0 and first['multiplier_permil'] == 3815
    rules.cards[('same', 2)] = ['344']
    rules.seed = 'private'
    rules.deck = req.state.deck.draw_pile[::-1]
    screen.hud.schedule[1] = Reading('private')
    screen.observation = replace(screen.observation, hand=('344', '343', '862'))
    assert first == native_view(screen, rules, keys)
    assert 'private' not in json.dumps(first)
    screen.hud.fields['score'] = Reading(12345, 'score_fallback')
    assert native_view(screen, rules, keys)['score'] is None
    screen.hud.fields['score'] = Reading(12345, 'prior_accepted', True)
    screen.hud.fields['drink_slots'] = Reading()
    second = native_view(screen, rules, keys)
    assert second['score'] is None and second['drinks'] is None
    screen.hud.frame_id = 'stale'
    assert native_view(screen, rules, keys) is None


def test_verified_same_frame_digits_can_survive_an_occluded_percent_sign():
    _, screen, rules, legal = position()
    keys = tuple(map(token_for, legal))
    fields = screen.hud.fields
    fields.update(visible_permil=Reading(), verified_permil=Reading(21700, 'attribute_hud'))
    assert native_view(screen, rules, keys)['multiplier_permil'] == 21700
    fields.update(verified_permil=Reading(), current_permil=Reading(18500, 'base', True))
    assert native_view(screen, rules, keys)['multiplier_permil'] is None


def test_visible_turn_dial_and_extra_badge_share_one_frame():
    _, screen, rules, legal = position()
    fields = screen.hud.fields
    fields.update(remaining_turns=Reading(2, 'dial_plus_badge', True), turn_dial=Reading(1, 'turn_dial'),
                  extra_turns=Reading(1, 'turn_badge'))
    keys = tuple(map(token_for, legal))
    assert native_view(screen, rules, keys)['remaining_turns'] == 2
    fields['extra_turns'] = Reading()
    assert native_view(screen, rules, keys)['remaining_turns'] is None


@pytest.mark.parametrize('bad', [None, False, [], {}, {'pick': True}, {'pick': -1}, {'pick': 4},
                                {'pick': 0.0}, {'pick': '0'}, {'pick': 1, 'hidden': ['seed']}])
def test_bad_or_deferred_advice_only_runs_the_original_policy_once(bad):
    s = scenario(bad)
    assert s.port.dispatch(s.frame, force_skip=False)
    assert s.box.pending_action == END and not s.port.attempt.advised
    s.chosen.assert_called_once_with(s.req, s.legal)
    s.box.finish_on_observed_result(s.req.state, END, 0)
    assert s.client.methods == ['exam.round_start', 'exam.decide', 'exam.round_end']
    assert s.client.history[-1][1] == {'result': {'score': 0}}


@pytest.mark.parametrize('failure', ['exam.round_start', 'exam.decide'])
def test_handshake_and_per_step_failures_do_not_repeat_failing_local_strategy(failure):
    s = scenario({'pick': 1}, failure=failure)
    s.chosen.side_effect = RuntimeError('original solver')
    with pytest.raises(RuntimeError, match='original solver'):
        s.port.dispatch(s.frame, force_skip=False)
    s.chosen.assert_called_once()
    s.port._execute.assert_not_called()
    if failure == 'exam.round_start':
        assert s.box.advisor.broken
        assert s.client.methods == [failure]


def test_only_filtered_legal_index_can_select_bottle_and_notify_after_settlement():
    s = scenario({'pick': 1, 'reason': 'untrusted'}, blocked=['play:0'])
    assert s.port.dispatch(s.frame, force_skip=False)
    assert s.box.pending_action is s.legal[2] and s.port.attempt.advised
    s.host.current_drink_target.assert_called_once_with(s.port.capture.return_value, s.legal[2], 9)
    assert s.client.methods == ['exam.round_start', 'exam.decide']
    assert s.client.history[0][1]['round_no'] == 2
    payload = s.client.history[1][1]
    assert [(r['kind'], r['args']) for r in payload['legal']] == [
        ('PlayCard', {'slot': 1}), ('UseDrink', {'slot': 3}), ('Skip', {})]
    assert payload['memory'] is None and payload['previews'] is None
    assert not any(k in json.dumps(payload) for k in ('private', 'hand-0', 'future_', 'draw_pile', 'snapshot'))
    s.box.mark_dispatched(s.req, s.legal[2], confirmed=True)
    assert 'exam.executed' not in s.client.methods
    s.box.finish_on_observed_result(s.req.state, s.legal[2], 8172)
    # The synthetic request is still non-terminal. Only the observed result can settle it.
    s.box.record_final_score(8172, observed_result=True)
    s.box.close()
    assert s.client.methods == ['exam.round_start', 'exam.decide', 'exam.executed', 'exam.round_end']
    assert s.client.history[2][1] == {'pick': 1}
    assert s.client.history[3][1] == {'result': {'score': 8172}}
    s.chosen.assert_not_called()


@pytest.mark.parametrize('pick', [0, 1])
def test_duplicate_faces_bind_original_instance_not_play_order(pick, monkeypatch):
    from agent.live_decision.live_core import ports
    monkeypatch.setattr(ports, 'hiro_hand_click_box', lambda _image, box: box)
    s = scenario({'pick': pick})
    target = s.legal[pick]
    s.host.current_card_target.return_value = (s.screen, target.source_slot, (5, 6, 7, 8))
    assert s.port.dispatch(s.frame, force_skip=False)
    assert s.box.pending_action is target
    assert target.card_instance_id == f'hand-{pick}' and target.source_slot == 1 - pick
    assert s.host.current_card_target.call_args.args[2] == 1 - pick
    after = replace(s.req, snapshot_id='next', state=replace(s.req.state, score=13))
    step = BattleStep(after, 13, False, ())
    with pytest.raises(ValueError, match='feedback_inconsistent'):
        s.box.observe_transition(s.req.state, target, replace(step, reward=99))
    assert 'exam.executed' not in s.client.methods
    s.box.observe_transition(s.req.state, target, step)
    s.host.native_session.observe_transition.assert_called_once()
    assert s.client.methods.count('exam.executed') == 1
    with pytest.raises(ValueError, match='does_not_match'):
        s.box.observe_transition(s.req.state, target, step)
    s.box.close()
    assert s.client.methods.count('exam.executed') == 1
    s.chosen.assert_not_called()


@pytest.mark.parametrize('reason', ['changed', 'miss', 'restored', 'force', 'indeterminate'])
def test_no_extra_proposal_or_claim_for_recovery(reason):
    s = scenario({'pick': 2}, misses=reason == 'changed')
    if reason == 'restored':
        s.box.bind_restored_action(s.req, s.legal[2], s.legal, confirmed=True)
        s.box.finish_on_observed_result(s.req.state, s.legal[2], 39)
        assert not s.client.history
    else:
        sent = s.port.dispatch(s.frame, force_skip=reason == 'force')
        if reason == 'changed':
            assert not sent and s.box.pending_action is None
            assert s.client.methods[-1] == 'exam.not_executed'
            s.port._execute.assert_not_called()
        elif reason == 'force':
            assert s.box.pending_action == END and s.client.history == []
        else:
            assert sent
            s.box.mark_dispatched(s.req, s.legal[2], confirmed=True)
            with pytest.raises(ValueError, match='requires_observation'):
                s.box.discard_unsubmitted(s.req, s.legal[2])
            if reason == 'miss':
                s.box.reobserve_unsubmitted(s.req, s.legal[2], replace(s.req, snapshot_id='seen'))
                assert s.client.methods[-1] == 'exam.not_executed'
            else:
                s.box.close()
                assert s.client.methods == ['exam.round_start', 'exam.decide', 'exam.round_end']
                assert s.client.history[-1][1] == {'result': None}
    s.chosen.assert_not_called()


def test_notification_timeout_does_not_roll_back_host_receipt():
    s = scenario({'pick': 2}, failure='exam.executed')
    assert s.port.dispatch(s.frame, force_skip=False)
    s.box.finish_on_observed_result(s.req.state, s.legal[2], 404)
    assert s.box.final_score == 404 and s.box.pending_action is None
    assert s.client.methods.count('exam.executed') == 1


def test_scope_and_existing_providers_are_preserved():
    assert factory.exam_advisor_for('uinet-2.1', 'native') is None
    with factory.use_exam_advisor(Client({'pick': 0}), modes=['tower']):
        for alg in ('recorded', 'joint-search', factory.CHINAI_PROFILE, 'strong', 'unknown'):
            assert factory.exam_advisor_for(alg, 'native') is None
        assert factory.exam_advisor_for('recommended', 'screen') is not None
        assert factory.exam_advisor_for('uinet-2.1', 'native') is not None
        assert factory.exam_advisor_for('uinet-2.1', 'python') is None
    assert exam_advisor.current() is None


def test_an_existing_campaign_also_owns_any_screen_or_model_fallback(monkeypatch):
    from agent.route import chinai77

    monkeypatch.setattr(chinai77, 'current_campaign', lambda: NS(strict=False))
    with factory.use_exam_advisor(Client({'pick': 0}), modes=['hif']):
        assert factory.exam_advisor_for('recommended', 'screen') is None
        assert factory.exam_advisor_for('uinet-2.1', 'native') is None


def test_screen_advice_without_card_names_preserves_sparse_physical_slots(visible):  # noqa: F811
    visible.bottles = [bottle(3)]
    client = Client({'pick': 1})
    reader = ScreenReader(visible.host, policy='recommended')
    memory = reader.new_memory('tower-18')
    # A first read starts a turn and clears blocks from the preceding turn.
    memory.observe_turn(visible.turns)
    memory.block('play:2')
    with factory.use_exam_advisor(client, modes=['tower']):
        advisor = factory.exam_advisor_for('recommended', 'screen')
    frame = reader.frame(visible.image)
    token = reader.decide(frame, memory, advisor=advisor)
    assert token == 'play:3'
    assert [row['args'] for row in client.history[1][1]['legal']] == [
        {'slot': 1}, {'slot': 3}, {'slot': 3}, {}]
    reader.commit(memory, token)
    assert len(memory.history) == 1
    advisor.resolve(True)
    assert client.history[-1] == ('exam.executed', {'pick': 1})


def test_same_screen_correction_replaces_the_preliminary_upgrade(visible, monkeypatch):  # noqa: F811
    from agent.production.vision import cards

    client = Client({'pick': 0})
    reader = ScreenReader(visible.host, policy='hiro-screen')
    memory = reader.new_memory('tower-16')
    frame = reader.frame(visible.image)
    frame.raw['hand'][3].update(card_id='family', upgrade=2, plus=2)
    card = NS(_id='family', name='名前+', upgrade_count=1, produce_descriptions=None, effect_display_text='',
              play_move_position_type=None, cost_value=None, category='ProduceCardCategory_Active', stamina=0,
              force_stamina=0)
    monkeypatch.setattr(cards, 'card_version', lambda wire, grade: card if (wire, grade) == ('family', 1) else None)

    def correct(image, raw, controls):
        assert image is visible.image and len(controls) == 4
        hand = list(raw['hand'])
        hand[3] = dict(hand[3], upgrade=1, plus=1)
        return dict(raw, hand=hand)

    visible.host.fill_hiro_hand_slots = correct
    with factory.use_exam_advisor(client, modes=['tower']):
        assert reader.decide(frame, memory, advisor=exam_advisor.current()) == 'play:3'
    assert reader.last_state.hand[3].upgrade == 1
    assert client.history[1][1]['state']['hand'][3]['upgrade'] == 1


@pytest.mark.parametrize('attr,values,expected', [('score', [328, 328], None), ('stance', [328, 328],
                         {'type': 'full_power', 'step': 2, 'full_power_point': 0}),
                         ('multiplier_permil', [328, 328], 3280), ('multiplier_permil', [328, 388], None)])
def test_screen_only_observed_score_multiplier_and_stance(visible, attr, values, expected):  # noqa: F811
    client = Client({'pick': 0})
    reader = ScreenReader(visible.host, policy='recommended')
    memory = reader.new_memory('tower-16')
    memory.last_score = 8629
    frame = reader.frame(visible.image)
    frame.raw.update(my_score=29, attr='visual', multiplier_pct=328, multiplier_votes=values,
                     stance={'type': 'full_power', 'step': 2, 'full_power_point': 0, 'seed': 'private'})
    with factory.use_exam_advisor(client, modes=['tower']):
        reader.decide(frame, memory, advisor=exam_advisor.current())
    assert reader.last_state.score is None
    assert client.history[1][1]['state'][attr] == expected


def test_hif_lesson_uses_actual_produce_id_and_generic_unbound_lesson_does_not(visible):  # noqa: F811
    client = Client({'pick': 0})
    for produce in (None, 'produce-007'):
        visible.host.entry = NS(produce=produce)
        reader = ScreenReader(visible.host, policy='recommended')
        with factory.use_exam_advisor(client, modes=['hif']):
            reader.decide(reader.frame(visible.image), reader.new_memory('lesson-1'), advisor=exam_advisor.current())
        if produce is None:
            assert client.history == []
    assert client.methods == ['exam.round_start', 'exam.decide']


@pytest.mark.parametrize('outcome', ['accepted', 'missed', 'reread', 'changed', 'abort', 'forced'])
def test_screen_port_resolves_only_observed_attempts(visible, outcome):  # noqa: F811
    client = Client({'pick': 0})
    host = visible.host
    host.log = Mock()
    reader = ScreenReader(host, policy='recommended')
    with factory.use_exam_advisor(client, modes=['tower']):
        port = ScreenPort(host, 'tower-16', pytest.fail, None, reader, NS(sequence=0), lambda _: None,
                          guard=pytest.fail, communication=pytest.fail, source='recommended')
    frame = reader.frame(visible.image)
    port.capture = Mock(return_value=visible.image)
    port.dialog_top = Mock(return_value=None)
    port._point = Mock(return_value=None if outcome == 'changed' else (95, 1044))
    port._execute = Mock(return_value=True)
    port.journal.record = Mock()
    assert port.dispatch(frame, force_skip=outcome == 'forced') == (outcome != 'changed')
    if outcome == 'forced':
        assert client.history == [] and port.attempt.token == 'skip'
        return
    if outcome == 'changed':
        port._execute.assert_not_called()
        assert client.methods[-1] == 'exam.not_executed'
        return
    assert port.attempt.token == 'play:1'
    assert client.methods == ['exam.round_start', 'exam.decide']
    if outcome == 'accepted':
        port._accept()
        assert len(port.memory.history) == 1
        assert client.methods[-1] == 'exam.executed'
    elif outcome == 'missed':
        port._complete(Effect.MISSED)
        assert client.methods[-1] == 'exam.not_executed'
    elif outcome == 'reread':
        port._complete(Effect.REREAD)
        assert len(client.history) == 2
    if outcome == 'abort':
        port.finish()
        assert client.methods == ['exam.round_start', 'exam.decide', 'exam.round_end']
        assert client.history[-1][1] == {'result': None}
    else:
        assert port.journal.record.call_args.kwargs['source'] == 'plugin'
        port.advisor.finish(0)
        assert client.history[-1][1] == {'result': {'score': 0}}


@pytest.mark.parametrize('mode,label', [('nia', 'r2'), ('tower', 'hajime-final'), ('hif', 'tops-9')])
def test_unselected_mode_never_reads_a_payload_or_starts_a_worker(mode, label):
    client = Client({'pick': 0})
    with factory.use_exam_advisor(client, modes=[mode]):
        advisor = factory.exam_advisor_for('uinet-2.1', 'native')
        assert advisor.decide(label, ('skip',), pytest.fail) is None
        advisor.finish(45)
    assert client.history == []


def test_bind_is_local_to_owner_and_nested_exams():
    from concurrent.futures import ThreadPoolExecutor

    client = Client({'pick': 0})
    nested = Client({'pick': 0})
    with factory.use_exam_advisor(client, modes=['nia']):
        assert exam_advisor.current().client is client
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(exam_advisor.current).result() is None
        with factory.use_exam_advisor(nested, modes=['hif']):
            assert exam_advisor.current().client is nested
        assert exam_advisor.current().client is client
    assert exam_advisor.current() is None


def test_repeated_skip_reports_last_observed_miss_before_the_host_stops(visible):  # noqa: F811
    from agent.live_decision.exam_loop import ExamNoProgress

    client = Client({'pick': 3})  # three playable cards, then skip
    host = visible.host
    host.log = Mock()
    reader = ScreenReader(host, policy='recommended')
    with factory.use_exam_advisor(client, modes=['tower']):
        port = ScreenPort(host, 'tower-16', pytest.fail, None, reader, NS(sequence=0), lambda _: None,
                          guard=pytest.fail, communication=pytest.fail, source='recommended')
    frame = reader.frame(visible.image)
    port.capture = Mock(return_value=visible.image)
    port.dialog_top = Mock(return_value=None)
    port._point = Mock(return_value=(660, 774))
    port._execute = Mock(return_value=True)
    for miss in range(3):
        assert port.dispatch(frame, force_skip=False)
        assert port.attempt.token == 'skip'
        port.attempt.phases.add('primary')
        port.attempt.start -= 100
        if miss < 2:
            assert port.reconcile(frame) is Effect.MISSED
        else:
            with pytest.raises(ExamNoProgress, match='repeated_skip_no_effect'):
                port.reconcile(frame)
    port.finish()
    assert client.methods == ['exam.round_start'] + ['exam.decide', 'exam.not_executed'] * 3 + ['exam.round_end']
    assert port._execute.call_count == 3
