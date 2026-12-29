"""First input timing after a recorded tower play, before any recovery is needed."""

from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_idol_road_playback import Engine
from test_idol_road_route_skip import Replay

from agent.idol_road_search import playback
from agent.idol_road_search.engine import Move
from agent.live_decision.high_score.contracts import ActionKind, GameAction


@pytest.fixture
def scoring(monkeypatch):
    b = Replay()
    player = playback.Playback(b, Engine(), Mock(), Mock())
    monkeypatch.setattr(playback, "time", SimpleNamespace(monotonic=lambda: b.now))
    monkeypatch.setattr(playback, "official_cards", lambda: {
        ("left", 1): {"category": "ProduceCardCategory_MentalSkill"},
        ("right", 1): {"category": "ProduceCardCategory_ActiveSkill"},
    })
    b.submit = Mock(return_value=100)
    player.dispatch(b.state, Move(("play", 1)), (), b.before)
    b.same_turn = replace(b.before, observation=replace(b.before.observation, score=10))
    b.expected = replace(b.state.frame, score=10)
    return b, player


def test_score_settles_before_the_next_action_without_a_blind_sleep(scoring):
    b, player = scoring
    b.batches = [[(3.4, b.same_turn), (3.9, b.same_turn), (4.6, b.same_turn), (5., b.same_turn)]]
    screen = player.wait("feedback", expected=[b.expected])
    assert b.now == 5. and b.events == []
    assert screen.observation.frame_id == b.frame_id
    assert b.log.call_args.args[0]["reads"] == 4
    player.dispatch(replace(b.state, frame=b.expected), Move(("end",)), (), screen)
    assert b.events == [(5., "tower-route-skip", (644, 760))]


def test_slow_reads_count_toward_settle_without_an_extra_delay(scoring):
    b, player = scoring
    b.batches = [[(.5, b.same_turn), (2.1, b.same_turn)]]
    assert player.wait("feedback", expected=[b.expected]).observation.score == 10
    assert b.now == 2.1 and b.events == []


def test_stale_frame_cannot_finish_score_feedback(scoring, monkeypatch):
    b, player = scoring
    monkeypatch.setattr(Replay, "frame_id", property(lambda host: "same" if host.now < 3 else "next"))
    b.batches = [[(.1, b.same_turn), (2., b.same_turn), (3., b.same_turn)]]
    player.wait("feedback", expected=[b.expected])
    assert b.now == 3. and b.events == []


def test_no_receipt_replay_during_a_stalled_animation(scoring, monkeypatch):
    b, player = scoring
    monkeypatch.setattr(playback, "_played_card_floating", lambda _: True)
    b.batches = [[(.1, b.same_turn), (2., b.same_turn), (32., b.same_turn)]]
    with pytest.raises(ValueError, match="不符"):
        player.wait("feedback", expected=[b.expected])
    assert b.events == [] and b.live_screen is b.before and b.durations == [32]


@pytest.mark.parametrize("change", ["unread", "score", "playable", "floating", "dialog"])
def test_animation_or_changed_observation_restarts_confirmation(scoring, change, monkeypatch):
    b, player = scoring
    mid = b.same_turn
    if change == "unread":
        mid = None
    if change == "score":
        mid = b.before
    if change == "playable":
        mid = replace(mid, observation=replace(mid.observation, playable=(1,)))
    if change == "floating":
        monkeypatch.setattr(playback, "_played_card_floating", lambda _: b.now == 1.4)
    if change == "dialog":
        b.pending_dialog_button = lambda *_, **kw: ((20, 35, 20, 30), "dialog-confirm") if b.now == 1.4 else None
    b.batches = [[(.1, b.same_turn), (1.4, mid), (1.9, b.same_turn), (2.7, b.same_turn), (3.5, b.same_turn)]]
    player.wait("feedback", expected=[b.expected])
    assert b.now == 3.5
    assert b.taps() == (["tower-confirm-action"] if change == "dialog" else [])


@pytest.mark.parametrize("case", ["new_turn", "passive", "no_score", "no_actions", "drink", "resume", "skip"])
def test_other_transitions_keep_two_fresh_matching_reads(scoring, case):
    b, player = scoring
    after, expected = b.same_turn, b.expected
    if case == "new_turn":
        after = b.after
        expected = replace(expected, turn=2, remaining=4, attribute="Da")
    if case == "passive":
        player.pending_action = replace(player.pending_action, source_slot=0)
    if case == "no_score":
        after, expected = b.before, b.state.frame
    if case == "no_actions":
        expected = replace(expected, actions=0)
    if case == "drink":
        player.pending_action = GameAction(ActionKind.USE_DRINK, drink_id="item", source_slot=1)
    if case == "resume":
        player.pending_action = None
    if case == "skip":
        player.pending_action = GameAction(ActionKind.END_TURN)
    b.batches = [[(.0, after), (.15, after), (.2, after)]]
    player.wait("feedback", expected=[expected])
    assert b.now == .2 and b.events == []
    b.log.assert_not_called()
