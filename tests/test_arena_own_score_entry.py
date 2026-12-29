"""The explicit own-only task must have no route into real challenges."""

import ast
import json
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import ANY, Mock, call
from collections.abc import Mapping

import pytest

from agent.arena_winrate import ArenaRuntimeConfig
from agent.arena_winrate.task_log import ArenaTaskLog

ROOT = Path(__file__).resolve().parents[1]


def _load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _action_namespace():
    """Execute the real action with inert dependencies, without Maa IPC."""
    path = ROOT / "agent/custom/action/challenge.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [
        node
        for node in tree.body
        if getattr(node, "name", None)
        in {"_resolved_own_score_params", "_failure_location", "_arena_scoring", "ArenaOwnScoreRecalculate"}
    ]
    for node in body:
        if isinstance(node, ast.ClassDef):
            node.decorator_list = []
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    method.decorator_list = []
    namespace = {
        "Context": object,
        "CustomAction": type("CustomAction", (), {"RunArg": object}),
        "Mapping": Mapping,
        "json": json,
        "ArenaRuntimeConfig": ArenaRuntimeConfig,
        "DualArenaAdapter": type("DualArenaAdapter", (), {}),
        "logger": Mock(),
        "user_logger": Mock(),
        "arena_task_log": ArenaTaskLog(),
        "DEFAULT_OWN_SCORE_CACHE": "unused-cache",
    }
    for name in (
        "ArenaComponentError", "ArenaReaderError", "AdapterError", "OwnScoreCacheError"
    ):
        namespace[name] = type(name, (Exception,), {})
    for name in (
        "resolve_task_component", "resolve_arena_component", "reset_failed_arena_component_checks",
        "arena_adapter", "OwnScoreCacheStore",
        "reset_prepared_own_score_cache", "MaaArenaReaderBackend", "ArenaLineupReader",
        "ArenaOwnScoreService", "_log_cost_customization_fallbacks",
        "_log_own_score_evaluation", "own_score_user_status", "_publish_status",
        "_stop_with_error",
        "cancellation_for",
    ):
        namespace[name] = Mock()
    namespace["_stop_with_error"].return_value = False
    namespace["resolve_task_component"].return_value = SimpleNamespace(
        bundle_dir="fixed-test-bundle", status="active", commit="a" * 40,
        season=SimpleNamespace(season=51, preview=False), warnings=(), season_view=None,
    )
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


class OwnContext:
    def __init__(self, nodes):
        self.nodes = nodes
        self.requested = []

    def get_node_data(self, name):
        self.requested.append(name)
        assert name in {"ArenaOwnScoreRun", "ChallengeSeasonConfig", "ChallengeEngineConfig"}
        return self.nodes.get(name)


def _context():
    nodes = _load("assets/resource/base/pipeline/ArenaOwnScore.json")
    nodes["ChallengeSeasonConfig"] = {"attach": {"season": 51}}
    return OwnContext(nodes)


@pytest.mark.parametrize("engine", ["ris", "gka"])
def test_own_score_task_preserves_defaults_and_forwards_only_its_engine(engine):
    interface = _load("assets/interface.json")
    task = next(t for t in interface["task"] if t["name"] == "arena_recalculate_own_score")
    assert task["entry"] == "ArenaOwnScore" and task["default_check"] is False
    assert sorted(task["option"]) == sorted(["竞技场期数", "竞技场模拟引擎", "arena_recalculate_own_score_parameters"])
    params = interface["option"]["arena_recalculate_own_score_parameters"]
    assert {v["name"]: v["default"] for v in params["inputs"]} == {
        "arena_own_score_simulations": "2000", "arena_own_score_timeout_seconds": "300",
    }
    assert set(params["pipeline_override"]) == {"ArenaOwnScoreRun"}
    context = _context()
    cases = interface["option"]["竞技场模拟引擎"]["cases"]
    context.nodes.update(next(c for c in cases if c["name"] == engine)["pipeline_override"])
    resolve = _action_namespace()["_resolved_own_score_params"]
    config = ArenaRuntimeConfig.from_mapping(resolve(context))
    assert config.engine == engine and config.season == 51
    assert config.simulations == 2000 and config.timeout_seconds == 300


def test_own_task_routes_are_statically_disconnected_from_challenge():
    nodes = {}
    for path in (ROOT / "assets/resource/base/pipeline").glob("*.json"):
        nodes.update(json.loads(path.read_text(encoding="utf-8")))
    entry = next(
        task["entry"] for task in _load("assets/interface.json")["task"]
        if task["name"] == "arena_recalculate_own_score"
    )
    reached, pending = set(), [entry]
    while pending:
        name = pending.pop().removeprefix("[JumpBack]")
        if name in reached:
            continue
        reached.add(name)
        node = nodes[name]
        for key in ("next", "on_error"):
            pending.extend(node.get(key, []))
    assert not reached & {
        "Challenge", "ChallengeChoose", "ChallengeSelector", "ChallengeAuto",
        "ChallengeStart", "ChallengeIndex", "ChallengePrepareOwnScore",
    }
    assert {"ArenaOwnScoreRun", "ArenaOwnScoreStop"} <= reached
    assert nodes["ArenaOwnScoreRun"]["next"] == []
    assert nodes["ArenaOwnScoreStop"]["next"] == []
    assert nodes[entry]["action"]["param"]["custom_action_param"]["capture_mode"] == "off"


def test_home_navigation_preserves_existing_recognition_click_and_wait_parameters():
    own = _load("assets/resource/base/pipeline/ArenaOwnScore.json")
    challenge = _load("assets/resource/base/pipeline/Challenge.json")
    for suffix in ("HomeFlag", "Click", "Enter"):
        left = deepcopy(own[f"ArenaOwnScore{suffix}"])
        right = deepcopy(challenge[f"Challenge{suffix}"])
        left.pop("next")
        right.pop("next")
        assert left == right
    assert own["ArenaOwnScoreReady"]["recognition"] == {
        "type": "Custom", "param": {
            "custom_recognition": "ArenaPipelineText",
            "custom_recognition_param": {"expected": ["リハーサル"]},
        },
    }
    assert own["ArenaOwnScoreReady"]["next"] == ["ArenaOwnScoreRun"]
    assert "challenge_battle_total.png" not in json.dumps(own)
    assert own["ArenaOwnScoreRun"]["action"]["param"]["custom_action"] == "ArenaOwnScoreRecalculate"


@pytest.mark.parametrize("status", ["calculated", "incomplete_input", "adapter_failure", "cache_failure"])
def test_own_action_calls_own_service_and_terminates_for_every_business_result(status):
    namespace = _action_namespace()
    context = _context()
    evaluation = SimpleNamespace(
        status=status, error="detail" if status != "calculated" else None,
        error_detail=None, summary_error_detail=None,
    )
    service = namespace["ArenaOwnScoreService"].return_value
    service.calculate.return_value = evaluation
    reader = namespace["ArenaLineupReader"].return_value
    read_metrics = {
        "member_count": 9 if status == "calculated" else 0,
        "duration_percentiles_seconds": {
            "skill_card_detail_transaction": {"count": 36, "p50": 2.1, "p95": 2.9}
        },
    }
    reader.last_read_metrics_summary.return_value = read_metrics
    result = namespace["ArenaOwnScoreRecalculate"]().run(context, object())
    assert result is (status == "calculated")
    assert context.requested == ["ArenaOwnScoreRun", "ChallengeSeasonConfig", "ChallengeEngineConfig"]
    assert namespace["arena_adapter"].call_args.args[0].engine == "gka"
    backend = namespace["MaaArenaReaderBackend"]
    backend.assert_called_once_with(
        context, namespace["resolve_task_component"].return_value.season, "fixed-test-bundle",
        standalone_own_score=True, resolve_own_preparation_season=ANY,
    )
    # No known_grade is injected: read_own retains its fresh Grade-first contract.
    service.calculate.assert_called_once_with(
        reader, before_cache_save=namespace["cancellation_for"].return_value.check,
    )
    reader.last_read_metrics_summary.assert_called_once_with()
    records = [
        json.loads(call.args[0])
        for call in namespace["logger"].info.call_args_list
        if isinstance(call.args[0], str) and call.args[0].startswith("{")
    ]
    assert records == [{"event": "arena_own_read_metrics", "status": status, **read_metrics}]
    namespace["_publish_status"].assert_called_once()
    namespace["_log_own_score_evaluation"].assert_called_once()
    namespace["reset_prepared_own_score_cache"].assert_called_once()
    namespace["reset_failed_arena_component_checks"].assert_called_once_with()


@pytest.mark.parametrize("injected", [{"mode": "fixed"}, {"index": 1}, {"grade_override": 7}])
def test_own_action_rejects_mode_and_grade_injection_before_component_or_read(injected):
    namespace = _action_namespace()
    context = _context()
    context.nodes["ArenaOwnScoreRun"]["attach"].update(injected)
    assert namespace["ArenaOwnScoreRecalculate"]().run(context, object()) is False
    namespace["resolve_task_component"].assert_not_called()
    namespace["ArenaOwnScoreService"].assert_not_called()


def test_own_action_component_failure_stops_before_reader():
    namespace = _action_namespace()
    namespace["resolve_task_component"].side_effect = namespace["ArenaComponentError"]("offline")
    assert namespace["ArenaOwnScoreRecalculate"]().run(_context(), object()) is False
    namespace["ArenaOwnScoreService"].assert_not_called()
    namespace["_stop_with_error"].assert_called_once()
    namespace["user_logger"].info.assert_not_called()
    namespace["user_logger"].warning.assert_not_called()


def test_own_recalculation_reports_confirmed_regular_season_before_member_read():
    namespace = _action_namespace()
    context = _context()
    context.nodes["ChallengeSeasonConfig"] = {"attach": {"season": "latest"}}
    namespace["resolve_task_component"].return_value.season = SimpleNamespace(season=52, preview=True)

    def first_read(*_args, **_kwargs):
        reader = namespace["ArenaLineupReader"]
        reader.call_args.kwargs["report_own_season"](namespace["resolve_task_component"].return_value.season, False)
        namespace["user_logger"].warning.assert_called_once()
        assert "第52期（RIS预览，latest）" in namespace["user_logger"].warning.call_args.args[0]
        raise namespace["ArenaReaderError"]("first member read failed")

    service = namespace["ArenaOwnScoreService"].return_value
    service.calculate.side_effect = first_read
    assert not namespace["ArenaOwnScoreRecalculate"]().run(context, None)
    namespace["MaaArenaReaderBackend"].assert_called_once()
    namespace["resolve_task_component"].assert_called_once()
    namespace["user_logger"].warning.assert_called_once()


def test_confirmed_preparation_missing_local_preview_can_use_new_complete_catalog():
    env = _action_namespace()
    local = env["resolve_task_component"].return_value
    local.status = "local_pinned"
    upcoming = SimpleNamespace(season=52, preview=True)
    checked = SimpleNamespace(bundle_dir="new-complete", status="updated", commit="b" * 40,
                              season=upcoming, warnings=(), season_view=None)
    env["resolve_arena_component"].return_value = checked
    env["ArenaLineupReader"].return_value.last_read_metrics_summary.return_value = {}
    svc = env["ArenaOwnScoreService"].return_value
    failed = SimpleNamespace(
        status="incomplete_input", error="preview unavailable", error_detail=None,
        provider_error_code="arena_own_preparation_season_unconfirmed",
    )

    def attempt(reader, **kwargs):
        if svc.calculate.call_count == 1:
            return failed
        backend = env["MaaArenaReaderBackend"]
        assert backend.call_args.args[2] == checked.bundle_dir
        assert backend.call_args.kwargs["resolve_own_preparation_season"]() is upcoming
        assert env["arena_adapter"].call_args.args[1].bundle_dir == checked.bundle_dir
        env["ArenaLineupReader"].call_args.kwargs["report_own_season"](upcoming, True)
        return SimpleNamespace(status="calculated", summary_error_detail=None, error_detail=None, error=None)

    svc.calculate.side_effect = attempt
    assert env["ArenaOwnScoreRecalculate"]().run(_context(), None)
    assert svc.calculate.call_count == 2
    env["resolve_arena_component"].assert_called_once()


def test_own_recalculation_resolves_only_the_pinned_component_for_preparation():
    namespace = _action_namespace()
    context = _context()
    resolver = namespace["resolve_task_component"]
    current = resolver.return_value
    preview = SimpleNamespace(season=52, preview=True)
    resolver.side_effect = [current, SimpleNamespace(**{**vars(current), "season": preview})]
    service = namespace["ArenaOwnScoreService"].return_value

    def first_read(*_args, **_kwargs):
        backend = namespace["MaaArenaReaderBackend"]
        reader = namespace["ArenaLineupReader"]
        selection = backend.call_args.kwargs["resolve_own_preparation_season"]()
        assert selection is preview
        reader.call_args.kwargs["report_own_season"](selection, True)
        namespace["user_logger"].info.assert_called_once()
        assert "自动使用第52期" in namespace["user_logger"].info.call_args.args[0]
        raise namespace["ArenaReaderError"]("end of entry check")

    service.calculate.side_effect = first_read
    assert not namespace["ArenaOwnScoreRecalculate"]().run(context, None)
    bundle = resolver.call_args_list[0].args[0]
    assert resolver.call_args_list == [call(bundle, 51), call(bundle, "latest")]
