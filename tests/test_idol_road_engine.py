"""Offline contract tests for the high-score process and native replay format."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.idol_road_search import engine, worker
from tools.idol_road.pack_master import tower_effects
from agent.idol_road_search.engine import Move, Route, Selection, TowerEngine, action_index, action_token
from agent.idol_road_search.search import search


def frame(ended):
    hand = [] if ended else [["second", "lip", 1, 0, "[]", 0], ["other", "copy", 1, 0, "[]", 0]]
    return dict(turn=2 if ended else 1, remaining=int(not ended), attribute=3, hand=hand, ended=ended,
                stamina=50, block=5, plays=1, review=3, aggressive=1, score=200 if ended else 50)


@pytest.fixture
def native(monkeypatch):
    settings = dict(order=[3, 2, 1], counts=[4, 4, 3], npc_draws=70,
                    opening=dict(deck=[dict(id="copy", upgradeCount=1)]))
    monkeypatch.setattr(engine, "build_setup", lambda doc: (settings, (False,)))
    monkeypatch.setattr(engine, "_effect_info", lambda effect: (30, 3))
    menu = dict(effect="copy", minimum=0, maximum=1, slots=[1], targets=["second"],
                cards=[["first", "lip", 1, "hand"], ["second", "lip", 1, "hand"]])
    reply = dict(frames=[frame(False), frame(True)], menus=[[menu]], stars=3)
    process = Mock(return_value=reply)
    monkeypatch.setattr(worker, "request", process)
    return TowerEngine({}), process


def test_replay_projects_slot_to_instance_and_reuses_frames(native):
    game, process = native
    commands = [dict(action=1, selects=[[1]])]
    route = game.from_commands(12, commands)
    assert route == Route(200, 3, (Move(("play", 1), (Selection("copy", ("second",)),)),))
    assert game.verify(12, Route.decode(route.encode())) == tuple(commands)
    first = game.open(12)
    assert first.frame.attribute == "Vi"
    last, menus = game.advance(first, route.moves[0])
    assert menus[0][-1][1] == ("second", "lip", 1, "hand")
    assert last.ended and game.finish(last, route.moves) == route
    process.assert_called_once()


def test_reading_sample_replays_only_observed_skips_and_keeps_planned_line(native):
    game, process = native
    saved = game.from_commands(12, [dict(action=1, selects=[[1]])])
    original = game.trace
    process.return_value = dict(frames=[dict(frame(False), turn=i) for i in range(1, 5)],
                                menus=[[], [], []], stars=0)
    assert game.sample_frame(12, 3).turn == 4
    process.assert_called_with("replay", game.setup, 12, moves=[{"action": -1}] * 3)
    assert game.trace is original
    game.verify(12, saved)
    assert process.call_count == 2
    with pytest.raises(ValueError, match="采样回合"):
        game.sample_frame(12, game.turns)


@pytest.mark.parametrize("wrong", [
    Route(201, 3, (Move(("play", 1), (Selection("copy", ("second",)),)),)),
    Route(200, 2, (Move(("play", 1), (Selection("copy", ("second",)),)),)),
    Route(200, 3, (Move(("play", 1), (Selection("copy", ("first",)),)),)),
    Route(200, 3, (Move(("play", 1), (Selection("wrong", ("second",)),)),)),
])
def test_replay_rejects_score_star_or_instance_drift(native, wrong):
    game, _ = native
    with pytest.raises(ValueError, match="存档不符"):
        game.verify(12, wrong)


def test_cached_commands_and_thread_limit_reach_worker(native, monkeypatch):
    game, _ = native
    commands = [dict(action=1, selects=[[1]])]
    old = game.from_commands(12, commands)
    received = []

    def events(request, **kwargs):
        received.append(request)
        yield dict(event="route", stage="opening", moves=commands, score=200, stars=3)
        yield dict(event="complete", score=200, rollouts=100, tail_nodes=13)

    monkeypatch.setattr(worker, "events", events)
    publish = Mock(side_effect=AssertionError("must not overwrite equal score"))
    result = search(game, 12, "stars", 2, 3, previous=old, publish=publish, check=Mock(), report=Mock())
    assert result == old
    budget = received[0]["budget"]
    assert budget["workers"] == 3 and budget["seconds"] == 2 and budget["stars"]
    assert budget["previous"] == tuple(commands)
    publish.assert_not_called()


def test_timer_mapping_only_changes_exam_entry():
    effect = dict(id="delayed", effectType="ProduceExamEffectType_ExamEffectTimer", effectValue1=3, effectTurn=0)
    tables = {
        "ProduceExamEffect": [effect],
        "ProduceExamTrigger": [dict(id="start", phaseTypes=["ProduceExamPhaseType_ExamStartExam"])],
        "ProduceExamStatusEnchant": [
            dict(produceExamTriggerId="start", produceExamEffectIds=["delayed"]),
            dict(produceExamTriggerId="skip", produceExamEffectIds=["delayed"]),
        ],
        "ProduceExamGimmickEffectGroup": [],
    }
    before = deepcopy(tables)
    out = tower_effects(SimpleNamespace(rows=tables.__getitem__, _gimmicks=lambda: {}))
    assert before == tables
    initial, on_skip = out["ProduceExamStatusEnchant"]
    assert initial["produceExamEffectIds"] == ["tower-start-delayed"]
    assert on_skip["produceExamEffectIds"] == ["delayed"]
    assert [row["effectValue1"] for row in out["ProduceExamEffect"]] == [3, 2]


@pytest.mark.parametrize("token", [("play", 0), ("drink", 2), ("end",)])
def test_action_codes_round_trip(token):
    assert action_token(action_index(token)) == token
