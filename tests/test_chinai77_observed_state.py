"""Synthetic HIF adapter checks. No game files, operator data or native engine required."""
import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.live_decision.high_score import chinai77_battle_worker as worker


def test_moved_flags_clear_stale_bits_without_aliasing_the_second_word():
    old = SimpleNamespace(cards=range(64), d_move_fired=23)
    new = SimpleNamespace(cards=range(256), d_move_fired=(ctypes.c_uint64 * 4)(1, 2, 3, 4))
    worker._restore_moves(old, [63])
    worker._restore_moves(new, [63, 64, 66, 255])
    assert old.d_move_fired == 1 << 63
    assert list(new.d_move_fired) == [1 << 63, 5, 0, 1 << 63]
    worker._restore_moves(new, [])
    assert not any(new.d_move_fired)


@pytest.mark.parametrize('slot', [-1, 256, 1.5, True])
def test_bad_move_slot_is_rejected(slot):
    state = SimpleNamespace(cards=range(256), d_move_fired=(ctypes.c_uint64 * 4)())
    with pytest.raises(worker.Unsupported, match='wrong_card_slot'):
        worker._restore_moves(state, [slot])


def test_do_not_mix_layouts():
    state = SimpleNamespace(cards=range(256), d_move_fired=0)
    with pytest.raises(worker.Unsupported, match='unsupported_move_layout'):
        worker._restore_moves(state, [1])


@pytest.mark.parametrize('grade, temporary, supports', [
    (True, 0, []), (1.0, 0, []), (1, -1, []), (1, 0, 'id'), (1, 0, [None]),
])
def test_invalid_upgrade_evidence_fails_before_master_lookup(grade, temporary, supports):
    card = dict(id="card", u=grade, tmp=temporary, supports=supports)
    with pytest.raises(worker.Unsupported, match='invalid_card_grade'):
        worker._deck(None, dict(hand=[card]))


def test_rule77_hand_keeps_observed_upgrade_without_a_support_roster():
    master = SimpleNamespace(cards={('card', 0): {}, ('card', 1): {}})
    card = dict(id='card', u=1, tmp=0, supports=[''])
    position = dict(hand=[card], deck=[], grave=[], lost=[], hold=[])
    assert worker._deck(master, position) == [
        dict(produce_card_id='card', base_upgrade_count=0, customizes=[]),
    ]

    with pytest.raises(worker.Unsupported, match='invalid_card_grade'):
        worker._deck(master, dict(position, hand=[], deck=[card]))


def test_stock_and_passing_are_not_the_displayed_total():
    state = SimpleNamespace()
    worker._restore_actions(state, dict(num=dict(playable=3), playable_base=1, playable_add_passing=True))
    assert (state.turn_playable_base, state.playable_add_stock, state.playable_add_passing) == (1, 2, True)
    with pytest.raises(worker.Unsupported, match='invalid_playable_count'):
        worker._restore_actions(state, dict(num=dict(playable=1), playable_base=2))


def test_phase59_has_an_independent_sparse_counter():
    record = SimpleNamespace()
    worker._phase_counts(record, {59, 52}, dict(phases=[[59, 7], [52, 2]]))
    assert (record.phase_count, record.interval52_count) == (7, 2)
    for phases in ({23, 59}, {25, 59}):
        with pytest.raises(worker.Unsupported, match='unknown_trigger_counter'):
            worker._phase_counts(record, phases, dict(phases=[]))


def test_permanent_enchant_and_card_repeat_use_distinct_native_sentinels():
    missing = -(2**63)
    assert worker._enchant_duration(-1, missing) == missing
    assert worker._enchant_duration(2, missing) == 2
    row = SimpleNamespace()
    state = SimpleNamespace(turn=6, play_card_cost_changes=[], effect_play_count_buffs=[row],
                            effect_timer_queue=SimpleNamespace(turn=[]), end_turn_timer_queue=SimpleNamespace(turn=[]))
    view = SimpleNamespace(g=SimpleNamespace(st=state), deck=SimpleNamespace(_ctx=SimpleNamespace(sid=str)))
    worker._modifiers(view, dict(costs=[], pcount=[['search', 1, 1, -1]], timers=[]))
    assert row.until_turn == -1
    assert worker._repeat_expiry(6, 1) == 6
    assert worker._repeat_expiry(6, 2) == 7
    for bad in (False, -2, missing):
        with pytest.raises(worker.Unsupported, match='invalid_enchant_duration'):
            worker._enchant_duration(bad, missing)
        with pytest.raises(worker.Unsupported, match='invalid_repeat_duration'):
            worker._repeat_expiry(6, bad)


def test_timed_gain_layers_keep_their_own_value_expiry_and_grant_turn():
    def blank():
        return [[None] * 2 for _ in range(2)]

    target = SimpleNamespace(name=[None]*2, nl=[0]*2, value=[[{}, {}], [{}, {}]], expire=blank(), fresh=blank())
    state = SimpleNamespace(timed_gain_layers=target)
    view = SimpleNamespace(g=SimpleNamespace(st=state), deck=SimpleNamespace(_ctx=SimpleNamespace(sid=str)))
    layout = SimpleNamespace(_num_pack=lambda value, out: out.update(value=value))
    gains = {'parameter_buff_gain_fix': [(2.0, 5, 0), (1.0, 6, 4)],
             'lesson_buff_gain_multiple': [(0.25, 4, 0)]}
    worker._timed_gains(view, gains, layout)
    assert (target.n, target.nl) == (2, [2, 1])
    assert target.name == ['parameter_buff_additive_fix', 'lesson_buff_additive_multiple']
    assert target.expire[0] == [5, 6] and target.fresh[0] == [0, 4]
    assert type(target.value[0][0]['value']) is int
    assert (state.parameter_buff_additive_fix, state.lesson_buff_additive_multiple) == (3, 1.25)
    with pytest.raises(worker.Unsupported, match='invalid_gain_amount'):
        worker._timed_gains(view, {'parameter_buff_gain_fix': [(1.3, 1, 1)]}, layout)


def test_supplied_planner_never_loads_legacy_worker(monkeypatch):
    battle = Mock()
    battle.legal_actions.return_value = [('play', 0), ('end',)]
    importer = Mock(return_value=battle)
    monkeypatch.setattr(worker, '_battle', importer)
    monkeypatch.setattr(worker, '_planner', lambda: pytest.fail('unexpected legacy planner'))
    planner = Mock()
    planner.decide.return_value = {'action': ['end']}
    position = dict(exam=dict(turn=1), exam_plays=0, num=dict(score=0), legal=[['end']])
    assert worker.search(None, None, position, idol='chosen-card', planner=planner) == {'action': ['end']}
    importer.assert_called_once_with(None, position, idol='chosen-card')
    planner.load.assert_not_called()
    assert planner.decide.call_args.args[-1] == {('end',)}
    position['legal'] = [['drink', 0]]
    with pytest.raises(worker.Unsupported, match='host_rule_disagreement'):
        worker.search(None, None, position, idol='chosen-card', planner=planner)
    planner.decide.assert_called_once()


def _support_case():
    cards = [dict(support_card_id=f's{i}', permil=i+1) for i in range(6)]
    resolved = [dict(support_row_id=row['support_card_id'], permil=row['permil']) for row in cards]
    hif = SimpleNamespace(resolve_support_cards=Mock(return_value=(resolved, [])))
    return hif, dict(support_cards=cards, turn_used_supports=['s1'], hand=[dict(supports=['s1'])])


def test_support_usage_distinguishes_confirmed_empty_from_unread():
    hif, position = _support_case()
    _, used = worker._support_plan(None, position, hif)
    assert used == ['s1']
    position['hand'] = []
    position['turn_used_supports'] = []
    assert worker._support_plan(None, position, hif)[1] == []
    position['turn_used_supports'] = None
    assert worker._support_plan(None, position, hif)[1] == [f's{i}' for i in range(6)]
    position.update(hand=[dict(supports=[''])], turn_used_supports=[])
    assert worker._support_plan(None, position, hif)[1] == [f's{i}' for i in range(6)]
    assert worker._support_plan(None, {}, hif) == ([], None)


@pytest.mark.parametrize('bad', ['roster', 'permil', 'master', 'duplicate', 'unknown', 'conflict'])
def test_corrupt_support_bindings_stop_before_opening(bad):
    hif, position = _support_case()
    if bad == 'roster':
        position['support_cards'].pop()
    elif bad == 'permil':
        position['support_cards'][0]['permil'] = 1001
    elif bad == 'master':
        hif.resolve_support_cards.return_value = ([], ['unknown'])
    elif bad == 'duplicate':
        position['turn_used_supports'] = ['s1', 's1']
    elif bad == 'unknown':
        position['hand'][0]['supports'] = ['s8']
    else:
        position['turn_used_supports'] = []
    with pytest.raises(worker.Unsupported):
        worker._support_plan(None, position, hif)


def test_support_rates_only_activate_on_the_new_round():
    hif, position = _support_case()
    resolved, _ = worker._support_plan(None, position, hif)
    zero = [dict(row, permil=0) for row in resolved]
    desc = SimpleNamespace(n_supports=6, supports=[SimpleNamespace(row=i, permil=0) for i in range(6)])
    ctx = SimpleNamespace(sid=lambda s: int(s[1:]))
    battle = SimpleNamespace(_round=SimpleNamespace(rd=desc, ctx=ctx),
                             config=SimpleNamespace(eligible_supports=[dict(row) for row in zero]),
                             deck=SimpleNamespace(eligible_supports=[dict(row) for row in zero]))
    worker._enable_supports(battle, resolved)
    assert battle.config.eligible_supports == battle.deck.eligible_supports == resolved
    assert [s.permil for s in desc.supports] == list(range(1, 7))
    assert all(row['permil'] == 0 for row in zero)
