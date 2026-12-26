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
    return TowerEngine({"mechanic": "exam_parameter_buff"}), process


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


@pytest.mark.parametrize("opening", ["deep", "mixed", "legacy"])
def test_cached_commands_and_thread_limit_reach_worker(native, monkeypatch, opening):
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
    result = search(game, 12, "stars", 2, 3, opening=opening, previous=old, publish=publish, check=Mock(), report=Mock())
    assert result == old
    budget = received[0]["budget"]
    assert budget["workers"] == 3 and budget["seconds"] == 2 and budget["stars"]
    assert budget["opening"] == opening
    assert budget["mechanic"] == "exam_parameter_buff"
    assert budget["previous"] == tuple(commands)
    publish.assert_not_called()


@pytest.mark.parametrize("stage,label", [("beam", "流派引导搜索"), ("edit", "全局改牌"), ("reorder", "相邻回合重排")])
def test_final_search_reports_only_a_replayed_improvement(native, monkeypatch, stage, label):
    game, _ = native
    commands = [dict(action=1, selects=[[1]])]
    expected = game.from_commands(12, commands)
    messages = []
    publish = Mock(side_effect=lambda route: route)

    def events(request, **kwargs):
        assert request["budget"]["seconds"] == 30
        yield dict(event="route", stage=stage, moves=commands, score=200, stars=3)
        yield dict(event="complete", score=200, rollouts=100, tail_nodes=13)

    monkeypatch.setattr(worker, "events", events)
    best = search(game, 12, "score", 30, 3, previous=None, publish=publish, check=Mock(), report=messages.append)
    assert best == expected
    publish.assert_called_once_with(expected)
    assert [m for m in messages if label in m] == [f"{label}，已复演最高分 200，预计 3 星"]


@pytest.mark.parametrize("stage", ["beam", "edit", "reorder"])
def test_unverified_final_search_result_cannot_replace_saved_moves(native, monkeypatch, stage):
    game, _ = native
    commands = [dict(action=1, selects=[[1]])]
    old = game.from_commands(12, commands)
    publish = Mock()

    def events(request, **kwargs):
        yield dict(event="route", stage=stage, moves=commands, score=201, stars=3)

    monkeypatch.setattr(worker, "events", events)
    with pytest.raises(ValueError, match="终分或星数不符"):
        search(game, 12, "score", 30, 3, previous=old, publish=publish, check=Mock(), report=Mock())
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


def test_preview_replays_exact_instances_and_enforces_the_terminal_score(native, monkeypatch):
    from tools.idol_road.manage import preview

    game, _ = native
    monkeypatch.setattr(game, "name", lambda face: face[0])
    saved = game.from_commands(12, [dict(action=1, selects=[[1]])])
    assert preview(game, 12, saved) == ["01  T1 Vi  模拟手牌 2 · copy → lip  50 → 200"]
    with pytest.raises(ValueError, match="存档不符"):
        preview(game, 12, Route(5000, 3, saved.moves))


@pytest.mark.parametrize("seed", [0, -1, 2 ** 32, True, 0.5])
def test_invalid_synthetic_seed_never_reaches_native_search(seed, monkeypatch):
    from tools.idol_road import manage

    monkeypatch.setattr(manage, "TowerEngine", Mock(side_effect=AssertionError("Invalid seed sent to native search")))
    with pytest.raises(ValueError, match="种子"):
        manage.simulate({}, seed, 1, 1, "score")


def test_simulate_file_opens_no_local_archive(tmp_path, monkeypatch):
    import sys
    import json

    from tools.idol_road import manage

    doc = {"idol_card_id": "demo"}
    path = tmp_path / "deck.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(manage, "Archive", Mock(side_effect=AssertionError("Must not touch the daily record")))
    simulate = Mock()
    monkeypatch.setattr(manage, "simulate", simulate)
    monkeypatch.setattr(sys, "argv", ["manage", "--formation", str(path), "--simulate", "45", "--seconds", "4"])
    manage.main()
    simulate.assert_called_once_with(doc, 45, 4, 0, "score")


@pytest.mark.parametrize("action", [-66, 64, False, 1.0])
def test_malformed_worker_commands_are_not_mapped_to_live_actions(action):
    with pytest.raises(ValueError, match="出牌参数"):
        action_index(action_token(action))


@pytest.mark.parametrize("attribute,expected", [(1, "Vo"), (2, "Da"), (3, "Vi")])
def test_worker_attribute_matches_the_visible_column(attribute, expected):
    assert engine.Position.decode(100, 0, dict(frame(False), attribute=attribute)).frame.attribute == expected
