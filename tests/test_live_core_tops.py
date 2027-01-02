"""Offline TOPS counterexamples. No screenshots, controller, real jobs or entry into a run."""

from types import SimpleNamespace

import pytest

from agent.production.paths import MASTER_REVISION
from agent.production.paths import root as rule_root
from tools.task275.live_core_tops import Move, panel_source, inspect_catalog

WHITEBOARD = 'pitem_01-1-099-refine'
SCHEDULE = 'pitem_01-2-170-refine'
DRAGON = 'pitem_01-3-365-refine'
ALPHA = 'p_card-01-ref-1_099'
TEA = 'pdrink_03-2-007'


@pytest.fixture(scope='module')
def catalog():
    path = rule_root() / 'vendor/gakumas-player/data/master' / MASTER_REVISION / 'catalog.tables'
    if not path.is_file():
        pytest.skip('requires the packed Hiro master')
    data = inspect_catalog(path)
    assert data['revision'] == MASTER_REVISION
    return data


def test_only_configured_route_has_ten_sections_and_item_moves_do_not_go_to_hold(catalog):
    assert catalog['minimum_cards'] == {'Sense': 6}
    assert set(catalog['rules']) == {WHITEBOARD, SCHEDULE, DRAGON}
    assert all(row.move.destination != 'Hold' for row in catalog['rules'].values())
    assert catalog['green_tea'] == Move('e_effect-exam_card_move-p_card_search-deck_grave-hold-select-1_1',
                                        'DeckGrave', 'Hold', 1, 1)


def test_whiteboard_is_before_the_first_card_and_refills_only_the_shortage(catalog):
    rules = catalog['rules']
    opening = dict(mode='tops', phase='StartExamPlay', destination='Grave', turn=1,
                   visible_items=[WHITEBOARD], plays=(), used=())
    board = panel_source(rules, **opening)
    assert board.name == 'ミニホワイトボード'
    assert board.move == Move('e_effect-exam_card_move-p_card_search-hand-grave-select-0_3', 'Hand', 'Grave', 0, 3)
    assert (board.exam_limit, board.turn_limit) == (1, 0)
    assert [board.refill_shortage(3, n) for n in range(4)] == [0, 1, 2, 3]
    assert board.refill_shortage(4, 1) == 0
    assert board.refill_shortage(2, 1) == 2
    with pytest.raises(ValueError):
        board.refill_shortage(2, 3)
    for change in (dict(turn=2), dict(plays=[(1, ALPHA)]), dict(plays=None), dict(used=[(WHITEBOARD, 1)]),
                   dict(visible_items=[]), dict(visible_items=[WHITEBOARD, WHITEBOARD]), dict(mode='hif'),
                   dict(visible_items=[TEA]), dict(destination='Hold'), dict(phase='ExamStartTurn')):
        assert panel_source(rules, **(opening | change)) is None


def test_schedule_at_turn_start_has_one_use_per_exam(catalog):
    rules = catalog['rules']
    start = dict(mode='tops', visible_items=[SCHEDULE, WHITEBOARD], turn=1, plays=(), used=(),
                 phase='ExamStartTurn', destination='DeckFirst')
    schedule = panel_source(rules, **start)
    assert schedule.name == 'TOPS計画表'
    assert schedule.move == Move('e_effect-exam_card_move-p_card_search-deck_grave-deck_first-select-0_1',
                                 'DeckGrave', 'DeckFirst', 0, 1)
    assert (schedule.exam_limit, schedule.turn_limit, schedule.refill_to) == (1, 0, None)
    for change in (dict(turn=2, used=[(SCHEDULE, 1)]), dict(plays=[(1, ALPHA)]), dict(destination='Hold'), dict(phase='StartExamPlay'),
                   dict(visible_items=[TEA]), dict(mode='hif')):
        assert panel_source(rules, **(start | change)) is None


def test_dragon_counts_only_alpha_across_turns_with_one_use_per_turn(catalog):
    rules = catalog['rules']
    four = [(1, ALPHA)] * 4
    five = four + [(2, ALPHA)]
    fifth = dict(mode='tops', phase='ExamPlayCountInterval', destination='Hand', visible_items=[DRAGON],
                 turn=2, plays=five, used=())
    dragon = panel_source(rules, **fifth)
    assert dragon.name == '龍の置物（紫）'
    assert panel_source(rules, **(fifth | dict(plays=[list(row) for row in five]))) == dragon  # JSON replay
    assert (dragon.target, dragon.interval, dragon.exam_limit, dragon.turn_limit) == (ALPHA, 5, 0, 1)
    assert dragon.move == Move('e_effect-exam_card_move-p_card_search-deck_grave-hand-select-0_1', 'DeckGrave', 'Hand', 0, 1)
    other = 'p_card-01-ido-100_039'
    for plays in ([], four, [(1, other)] + five[1:], five + [(2, other)], five + [(2, ALPHA)], [(1, None)] + five):
        assert panel_source(rules, **(fifth | dict(plays=plays))) is None
    tenth = fifth | dict(plays=five + [(2, other)] + [(2, ALPHA)] * 5, used=[(DRAGON, 2)])
    assert panel_source(rules, **tenth) is None
    assert panel_source(rules, **(tenth | dict(turn=3))) is None  # stale fifth or tenth on the previous turn
    new_turn = tenth | dict(turn=3, plays=tenth['plays'][:-1] + [(3, ALPHA)])
    assert panel_source(rules, **new_turn) == dragon
    for change in (dict(mode='hif'), dict(visible_items=[TEA]), dict(destination='Hold'), dict(phase='ExamStartTurn')):
        assert panel_source(rules, **(fifth | change)) is None


def test_no_predecessor_or_previous_drink_can_bind_an_unseen_hold_pile():
    from agent.live_decision.idol_road_native import NativeTowerSession
    from agent.live_decision.cultivation_maa_exam import pending_exam_panel
    from agent.live_decision.high_score.contracts import ActionKind, GameAction

    # A visible menu alone is not a saved primary action. Do not seek a previous
    # drink by name or use a receipt belonging to another snapshot or bottle.
    assert pending_exam_panel(None, None, {'pending': None}) is None
    tea = GameAction(ActionKind.USE_DRINK, drink_id='17', source_slot=1)
    other = GameAction(ActionKind.USE_DRINK, drink_id='17', source_slot=0)
    loadout = SimpleNamespace(idol=SimpleNamespace(idol_card_id='i_card-hski-3-018'),
                              overview=SimpleNamespace(multiplier_permils=(5460, 9260, 7820)))
    session = NativeTowerSession(None, None, None, loadout, [])
    session.unread_formation_cards = None
    before = SimpleNamespace(snapshot_id='current')
    for stale in (None, ('previous', tea), ('current', other)):
        session.confirmed_drink = stale
        assert not session.can_observe_move(before, tea, None)
    session.confirmed_drink = ('current', tea)
    assert session.can_observe_move(before, tea, None)
    assert session.move_deck is None and not session.choice_receipts


@pytest.mark.parametrize('outcome', ('APPLIED', 'MISSED', 'REREAD'))
def test_screen_completion_forgets_the_previous_bottle_but_keeps_receipts(monkeypatch, outcome):
    from agent.live_decision.live_core import visible_moves
    from agent.live_decision.live_core.ports import Effect, Attempt, ScreenPort, TurnMemory

    port = object.__new__(ScreenPort)
    port.advisor = None  # This isolated completion uses no external exam advisor.
    port.journal = SimpleNamespace(record=lambda *a, **kw: None, save=lambda _, **kw: None)
    port.memory = TurnMemory('offline')
    port.same_misses, port.missed_token, port.clock = 0, None, lambda: 10
    port.attempt = Attempt('drink:1', 1, phases={'drink-open', 'drink-use'})
    port.moves = visible_moves.VisibleMoves(port, lambda *a, **kw: pytest.fail('no input'))
    port.moves.remember(SimpleNamespace(drinks=[SimpleNamespace(slot=1, drink_id=TEA)]), 'drink:1')
    receipt = {'frame': 'earlier-panel'}
    port.moves.receipts.append(receipt)
    assert port.moves.view.drink_id == TEA
    port._complete(Effect[outcome])
    assert not port.pending
    assert port.moves.receipts == [receipt]
    assert port.moves.token is port.moves.view is port.moves.moves is port.moves.panel is None
    # A new generic title cannot borrow the previous tea's Hold destination.
    monkeypatch.setattr(visible_moves, '_cells', lambda _: pytest.fail('no source for the new panel'))
    with pytest.raises(ValueError, match='screen_move_destination_unknown'):
        port.moves._move(None, '移動', visible_moves.MoveFooter(False), None)


def test_tops_is_not_a_standalone_hif_segment(monkeypatch):
    from agent.route import campaign_entry

    monkeypatch.delenv('GKH_HIF_RESUME_CLI', raising=False)
    monkeypatch.setattr(campaign_entry, 'resource', lambda _: SimpleNamespace(is_file=lambda: True))
    monkeypatch.setattr(campaign_entry, 'load_native_tower', lambda: pytest.fail('must reject before loading a host'))
    with pytest.raises(ValueError, match='unknown standalone HIF segment'):
        campaign_entry.run_campaign(SimpleNamespace(get_node_data=lambda _: {}), (), campaign=True, log=None, hif_segment='tops')
