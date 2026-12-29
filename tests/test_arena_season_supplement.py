"""Offline contract for the official RIS component and the data-only contest supplement."""

from __future__ import annotations

import ast
import json
from types import SimpleNamespace
from pathlib import Path
from threading import Event
from unittest.mock import Mock
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.arena_winrate import season_supplement as supplement
from agent.arena_winrate import upstream_component as component
from agent.arena_winrate.stages import CATALOG_RELATIVE_PATH, ContestStageCatalog
from agent.arena_winrate.adapter import OwnScoreBatch
from agent.arena_winrate.service import ArenaOwnScoreService, prepare_own_score_cache
from agent.arena_winrate.own_cache import OwnScoreCacheStore
from agent.arena_winrate.season_ui import ArenaSeasonUiSynchronizer

BASE_COMMIT = "a" * 40
REMOTE_COMMIT = "b" * 40
STAGE_IDS = (163, 164, 165)
_CHECK_STAGES = supplement._check_stages
HEADER = "id,type,season,stage,preview,plan,criteria,turnCounts,firstTurns,effects"
ROWS = [
    '221,contest,58,1,TRUE,sense,"0.35,0.45,0.2","4,6,2","0,1,0","at:cardUsed { if:cardSourceType==pIdol { setConcentrationBuff(0.5,3) }; limit:4 }"',
    '222,contest,58,2,TRUE,logic,"0.2,0.45,0.35","2,4,2","0,1,0",at:cardUsed { if:cardSourceType==pIdol & motivation>=12 { motivation+=7 }; limit:4 }',
    '223,contest,58,3,TRUE,anomaly,"0.2,0.45,0.35","2,6,4","0,1,0","at:stanceChanged { if:isFullPower & fullPowerTimes>=2 { setScoreBuff(0.8,2); nullifyGenkiTurns+=1; target:effect(fullPowerCharge) { g.score+=20 }; limit:4 } }"',
]


def table(rows=ROWS):
    return ("\n".join([HEADER, *rows]) + "\n").encode("utf-8-sig")


def primary_rows(latest):
    return [
        {
            "id": 47 + i * 3 + j, "name": "fixture", "type": "contest", "season": i, "stage": j + 1,
            "preview": False, "plan": "logic", "effects": "official",
            "criteria": "0.45,0.35,0.2", "turnCounts": "6,4,2", "firstTurns": "1,0,0",
        }
        for i in range(56, latest + 1) for j in range(3)
    ]


class FakeSource:
    def __init__(self, commit, latest):
        self.commit = commit
        self.latest = latest
        self.discovery_calls = 0

    def discover_production_commit(self):
        self.discovery_calls += 1
        return self.commit

    def fetch_stage_rows(self, commit):
        assert commit == self.commit
        return primary_rows(self.latest)

    def materialize_source(self, commit, destination):
        assert commit == self.commit
        destination.mkdir(parents=True)


def inspect_validator(path, expected_commit):
    info = component._inspect_bundle(path)
    assert info.commit == expected_commit
    return info


def primary(path, commit, latest, host=None):
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "project": "gakumas-tools", "commit": commit,
        "adapter_protocol_version": component.PROTOCOL_VERSION,
    }
    if host is not None:
        manifest["component_update"] = {"schema_version": 1, "host_revision": host}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name in ("node.exe", "runner.mjs", "scoring.mjs"):
        (path / name).write_text("fixture", encoding="utf-8")
    file = path / CATALOG_RELATIVE_PATH
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(primary_rows(latest)), encoding="utf-8")


def write_interface(root):
    interface = json.loads((Path(__file__).resolve().parents[1] / "assets/interface.json").read_bytes())
    path = root / "interface.json"
    path.write_text(json.dumps(interface), encoding="utf-8")
    return path


def read_period(path):
    return json.loads(path.read_bytes())["option"]["竞技场期数"]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    baseline = tmp_path / "bundle"
    primary(baseline, BASE_COMMIT, 57)
    source = FakeSource(BASE_COMMIT, 57)
    probe = Mock(return_value=False)
    fetch = Mock(return_value=table())
    monkeypatch.setattr(supplement, "_check_stages", probe)
    monkeypatch.setattr(component, "_log_component_failure", Mock())
    monkeypatch.setattr(component, "_log_component_update_notice", Mock())

    def build(source_root, output, baseline_bundle, *, upstream_commit, host_revision):
        primary(output, upstream_commit, source.latest, host_revision)

    manager = component.ArenaComponentManager(
        cache_root=tmp_path / "cache", source=source, host_revision="host", season_fetch=fetch,
        builder=build, validator=inspect_validator,
    )
    ui = ArenaSeasonUiSynchronizer(write_interface(tmp_path))
    monkeypatch.setattr(component, "_DEFAULT_MANAGER", manager)
    monkeypatch.setattr(component, "_DEFAULT_SEASON_UI", ui)
    monkeypatch.setattr(component, "DEFAULT_BUNDLE_DIR", baseline)
    return SimpleNamespace(base=baseline, source=source, fetch=fetch, probe=probe, manager=manager, ui=ui)


@pytest.mark.parametrize("outcome", ["updated", "offline", "incompatible"])
def test_scoring_does_not_wait_for_refresh_or_change_an_inflight_catalog(setup, monkeypatch, outcome):
    a = setup
    started, release = Event(), Event()
    a.source.commit, a.source.latest = REMOTE_COMMIT, 58
    a.manager.include_packaged_seasons = True

    def slow():
        started.set()
        assert release.wait(5)
        if outcome == "offline":
            raise OSError("offline")
        return REMOTE_COMMIT

    monkeypatch.setattr(a.source, "discover_production_commit", slow)
    if outcome == "incompatible":
        a.source.materialize_source = Mock(side_effect=component.ArenaPItemCoverageError("new item rules"))
    resolve = component.resolve_task_component
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            pinned = pool.submit(resolve, a.base, 58).result(timeout=2)
            assert started.wait(2)
            assert pinned.commit == BASE_COMMIT and pinned.status == "local_pinned"
            assert pinned.season.packaged
            # Even a second task starting during the HTTP request must not join it.
            pool.submit(component.reset_failed_arena_component_checks).result(timeout=1)
            assert pool.submit(resolve, a.base, "latest").result(timeout=1) == pinned
            assert resolve(a.base, 57).bundle_dir == pinned.bundle_dir
        finally:
            release.set()
            a.manager._refresh.join(timeout=5)
    assert not a.manager._refresh.is_alive()
    assert resolve(a.base, 58) == pinned
    component.reset_failed_arena_component_checks()
    if outcome == "incompatible":
        with pytest.raises(component.ArenaComponentError):
            resolve(a.base, 58)
        assert resolve(a.base, 57).commit == BASE_COMMIT
    else:
        result = resolve(a.base, "latest")
        assert result.season.season == 58
        assert result.commit == (REMOTE_COMMIT if outcome == "updated" else BASE_COMMIT)


def test_explicit_cached_unoeins_selection_does_not_wait_for_production(setup, monkeypatch):
    a = setup
    cache = a.manager.cache_root / "unoeins-contest.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(table())
    release = Event()

    def slow():
        assert release.wait(5)
        return BASE_COMMIT

    monkeypatch.setattr(a.source, "discover_production_commit", slow)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            local = pool.submit(component.resolve_task_component, a.base, 58).result(timeout=2)
            assert local.season_cached and local.season.preview and local.season.supplemental
            assert local.season.stage_ids == (221, 222, 223) and local.formal_season is None
            assert local.remote_commit is None
        finally:
            release.set()
            if a.manager._refresh is not None:
                a.manager._refresh.join(timeout=5)


def test_no_local_season_does_not_silently_use_an_older_one(setup):
    a = setup
    a.fetch.return_value = b""
    with pytest.raises(component.ArenaComponentError):
        component.resolve_task_component(a.base, 59)
    assert a.source.discovery_calls == 1
    assert a.manager._refresh is None
    assert component.resolve_task_component(a.base, 57).season.season == 57


def test_supplement_is_private_and_official_update_reclaims_its_ids_next_task(setup):
    a = setup
    old = a.base / CATALOG_RELATIVE_PATH
    original = old.read_bytes()
    manifest = (a.base / "manifest.json").read_bytes()
    a.fetch.return_value = table([
        ROWS[0].replace("221,contest,58", "218,contest,57"), *reversed(ROWS),
        ROWS[0].replace("221,contest,58", "224,contest,59"),
    ])
    with ThreadPoolExecutor(max_workers=4) as pool:
        current, latest, fixed, second = pool.map(
            lambda x: component.resolve_arena_component(a.base, x), (57, "latest", 58, "latest"),
        )
    assert current.season.stage_ids == (218, 219, 220) and not current.season.supplemental
    assert latest.season == fixed.season == second.season
    assert latest.season.stage_ids == (221, 222, 223) and latest.season.preview and latest.season.supplemental
    assert latest.remote_latest_season == 57 and latest.remote_commit == latest.commit == BASE_COMMIT
    assert latest.bundle_dir == current.bundle_dir != a.base
    assert (latest.bundle_dir / "runner.mjs").read_bytes() == (a.base / "runner.mjs").read_bytes()
    assert json.loads((latest.bundle_dir / CATALOG_RELATIVE_PATH).read_text("utf8"))[:-3] == json.loads(original)
    assert ContestStageCatalog.from_bundle(current.bundle_dir).resolve_upcoming_preview() == latest.season
    assert not (a.manager.cache_root / "active.json").exists() and not latest.update_activated
    assert a.source.discovery_calls == a.fetch.call_count == a.probe.call_count == 1
    assert read_period(a.ui.interface_path)["cases"][0]["replacement_case"] == "season-58"
    assert a.manager.resolve_local(a.base, 58).season == latest.season
    assert a.manager.resolve(a.base, "latest", check_updates=False).season.season == 57

    a.source.commit, a.source.latest = REMOTE_COMMIT, 58
    assert component.resolve_arena_component(a.base, 58).season.preview
    component.reset_failed_arena_component_checks()
    official = component.resolve_arena_component(a.base, 58)
    assert official.season_view is None and not official.season.preview and official.update_activated
    assert official.commit == REMOTE_COMMIT and official.remote_latest_season == 58
    assert official.season.stages[2].effects == "official"
    assert json.loads((a.manager.cache_root / "active.json").read_text("utf8"))["commit"] == REMOTE_COMMIT
    assert a.source.discovery_calls == 2 and a.probe.call_count == 1
    assert old.read_bytes() == original and (a.base / "manifest.json").read_bytes() == manifest
    component.reset_failed_arena_component_checks()
    assert component.resolve_arena_component(a.base, "latest").season == official.season
    assert a.source.discovery_calls == 2


@pytest.mark.parametrize("data", [
    b"invalid", table(ROWS[:2]), table(ROWS + ROWS[:1]), table().replace(b"222,", b"221,"),
    table().replace(b"222,", b"218,"), table().replace(b"2,TRUE", b"2,FALSE"),
    table().replace(b"1,TRUE", b"1,"), table().replace(b",58,", b",59,"),
    table().replace(b"4,6,2", b"4,-1,2"), table().replace(b"0.35", b"NaN"),
    table().replace(b"0,1,0", b"0,0,0"), table().replace(b"logic", b"unknown"),
    table().replace(b"0,1,0", b"0,1,1"), table().replace(b"1,TRUE", b"1,TRUE,extra"),
])
def test_bad_or_irrelevant_rows_cannot_change_official_selection(setup, data):
    setup.fetch.return_value = data
    current = setup.manager.resolve(setup.base, "latest")
    assert current.bundle_dir == setup.base and current.season.season == 57 and current.status == "current"
    assert not (setup.manager.cache_root / "unoeins-contest.csv").exists()
    with pytest.raises(component.ArenaComponentError):
        setup.manager.resolve(setup.base, 58)
    setup.probe.assert_not_called()


@pytest.mark.parametrize("weights", ["0.33,0.33,0.33", "0.44,0.33,0.33"])
def test_judging_multipliers_are_not_normalized_as_first_turn_probabilities(setup, weights):
    setup.fetch.return_value = table().replace(b"0.35,0.45,0.2", weights.encode()).replace(b"sense", b"free")
    result = setup.manager.resolve(setup.base, 58)
    assert result.season.stages[0].criteria == tuple(map(float, weights.split(",")))
    assert result.season.stages[0].plan == "free"


def test_parser_failure_cannot_publish_or_erase_original(setup):
    setup.probe.side_effect = ValueError("unsupported stage effect")
    assert setup.manager.resolve(setup.base, "latest").season.season == 57
    assert not (setup.manager.cache_root / "unoeins-contest.csv").exists()
    assert not list(setup.manager.cache_root.glob(".contest-view-*"))


def test_offline_reuses_three_checked_rows_without_making_them_production(setup):
    setup.fetch.return_value = table().replace(b"TRUE", b"FALSE")
    active = setup.manager.resolve(setup.base, 58)
    assert not active.season.preview and not active.season_cached
    setup.manager.begin_task()
    setup.fetch.side_effect = TimeoutError
    saved = setup.manager.resolve(setup.base, 58)
    assert saved.season_cached and saved.season == active.season and saved.remote_latest_season == 57
    assert "缓存" in saved.warnings[-1]
    setup.manager.begin_task()
    setup.source.commit, setup.source.latest = REMOTE_COMMIT, 58
    assert setup.manager.resolve(setup.base, 58).season_view is None


def test_deadline_cannot_allow_late_table_to_change_completed_task(setup):
    release = Event()
    # Cover the table deadline independently of any one-time host gallery validation.
    assert setup.manager.resolve_local(setup.base, 57).status == "local_unchecked"
    setup.manager.update_timeout_seconds = 0.2
    setup.fetch.side_effect = lambda: (release.wait(4), table())[1]
    try:
        first = setup.manager.resolve(setup.base, 57)
    finally:
        release.set()
    assert first.status == "current" and setup.manager.resolve(setup.base, "latest").season.season == 57
    assert setup.fetch.call_count == 1 and not (setup.manager.cache_root / "unoeins-contest.csv").exists()


def test_known_missing_newer_production_cannot_be_bypassed_with_fork(setup):
    setup.source.commit, setup.source.latest = REMOTE_COMMIT, 58
    setup.manager.builder = Mock(side_effect=ValueError("incompatible engine"))
    with pytest.raises(component.ArenaComponentError, match="could not be activated"):
        setup.manager.resolve(setup.base, "latest")
    setup.probe.assert_not_called()
    assert setup.manager.resolve(setup.base, 57).season.season == 57


def test_correct_previous_count_only_for_exact_rule_and_keep_cached_input_raw(setup, monkeypatch):
    monkeypatch.setattr(supplement, "_check_stages", _CHECK_STAGES)
    execute = Mock(return_value=SimpleNamespace(stdout=b"0,0,1,2,3,4"))
    monkeypatch.setattr(supplement.subprocess, "run", execute)
    current = setup.manager.resolve(setup.base, 58)
    assert current.season_view.count_adjusted
    effective = current.season.stages[2].effects
    assert "fullPowerTimes>=1" in effective
    assert "target:effect(fullPowerCharge) | effect(setFullPowerEffectBuff)" in effective
    assert ContestStageCatalog.from_bundle(current.bundle_dir).resolve(58) == current.season
    raw = (setup.manager.cache_root / "unoeins-contest.csv").read_text("utf8")
    assert "fullPowerTimes>=2" in raw and "setFullPowerEffectBuff" not in raw
    assert execute.call_args.args[0][-1] == "check-count"
    setup.manager.begin_task()
    execute.return_value = SimpleNamespace(stdout=b"0,1,2,3,4,4")
    updated = setup.manager.resolve(setup.base, 58)
    assert not updated.season_view.count_adjusted and "fullPowerTimes>=2" in updated.season.stages[2].effects
    assert updated.season.stages[2].effects.count("effect(setFullPowerEffectBuff)") == 1
    setup.manager.begin_task()
    setup.fetch.return_value = table().replace(b"score+=20", b"score+=21")
    execute.return_value = SimpleNamespace(stdout=b"")
    unrelated = setup.manager.resolve(setup.base, 58)
    assert execute.call_args.args[0][-1] == "check"
    assert not unrelated.season_view.count_adjusted and "fullPowerTimes>=2" in unrelated.season.stages[2].effects
    assert "setFullPowerEffectBuff" not in unrelated.season.stages[2].effects


def loadout() -> dict[str, object]:
    return {
        "params": [1500, 1500, 1500, 50],
        "pItemIds": [0, 0, 0, 0],
        "skillCardIdGroups": [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        "customizationGroups": [[{}, {}, {}, {}, {}, {}], [{}, {}, {}, {}, {}, {}]],
    }


def team(team_id: str, *, member_count: int = 3, support_bonus: float = 0.04) -> dict[str, object]:
    return {
        "team_id": team_id,
        "supportBonus": support_bonus,
        "stages": [
            {
                "stage_number": stage_number,
                "stageId": stage_id,
                "members": [
                    {"slot": slot, "loadout": loadout()}
                    for slot in range(1, member_count + 1)
                ],
            }
            for stage_number, stage_id in enumerate(STAGE_IDS, start=1)
        ],
    }


def snapshot() -> dict[str, object]:
    return {
        "schema_version": "2.0",
        "capture_id": "fixture-001",
        "source": "frozen_replay",
        "season": 47,
        "stageIds": list(STAGE_IDS),
        "own_team": team("self"),
        "opponents": [team(f"opponent-{index}") for index in range(3)],
    }


def own_snapshot() -> dict[str, object]:
    value = snapshot()
    del value["opponents"]
    return value


def distribution(count: int, value: float = 100) -> dict[str, float | int]:
    return {
        "count": count,
        "min": value,
        "q1": value,
        "median": value,
        "mean": value,
        "q3": value,
        "max": value,
    }


class SequenceProvider:
    def __init__(self, values: list[dict[str, object]]) -> None:
        self.values = values
        self.calls = 0

    def read(self) -> dict[str, object]:
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        return value


class OwnSequenceProvider(SequenceProvider):
    def read_own(self) -> dict[str, object]:
        return self.read()


class FakeOwnAdapter:
    def __init__(
        self,
        error: Exception | None = None,
        upstream_commit: str = BASE_COMMIT,
    ) -> None:
        self.error = error
        self.upstream_commit = upstream_commit
        self.requests: list[dict[str, object]] = []

    def simulate_own(self, request: dict[str, object]) -> OwnScoreBatch:
        self.requests.append(request)
        if self.error:
            raise self.error
        return OwnScoreBatch(
            request_id=str(request["request_id"]),
            upstream_commit=self.upstream_commit,
            stage_distributions=tuple(
                {
                    "stage_number": number,
                    "stage_id": stage_id,
                    "own_member_distributions": tuple(
                        distribution(int(request["simulations"])) for _ in range(3)
                    ),
                    "own_member_scores": tuple(
                        tuple(100 + member for _ in range(int(request["simulations"])))
                        for member in range(3)
                    ),
                    "own_raw_team_distribution": distribution(int(request["simulations"]), 300),
                }
                for number, stage_id in enumerate(STAGE_IDS, start=1)
            ),
            parallelism={"selected_workers": 8},
        )


def test_cache_resimulates_rules_not_lineup_when_ids_and_engine_were_reused(tmp_path):
    path = tmp_path / "own.json"
    adapter = FakeOwnAdapter()
    view = SimpleNamespace(score_rules={STAGE_IDS[-1]: {"effects": "preview"}})
    store = OwnScoreCacheStore(path, season_view=view)
    ArenaOwnScoreService(adapter, simulations=1000, cache_store=store).calculate(OwnSequenceProvider([own_snapshot()]))
    provider = OwnSequenceProvider([])
    for current, calls in [(view, 1), (SimpleNamespace(score_rules={STAGE_IDS[-1]: {"effects": "updated"}}), 2),
                           (None, 3), (None, 3)]:
        store = OwnScoreCacheStore(path, season_view=current)
        _, cached = prepare_own_score_cache(
            adapter, provider, store, season=47, stage_ids=STAGE_IDS, simulations=1000, seed=400,
            expected_upstream_commit=adapter.upstream_commit, force_recalculate=False,
        )
        assert cached is not None and len(adapter.requests) == calls and provider.calls == 0
    assert store.needs_season_refresh(47, (221, 222, 223))
    assert not store.needs_season_refresh(47, STAGE_IDS)


@pytest.mark.parametrize(
    ("selected", "preview", "offline", "expected"),
    [(57, True, False, 57), (57, False, False, 58), (57, False, True, 57), (56, True, False, 57),
     (56, False, True, 57), (58, True, False, 58), ("latest", True, False, 58)],
)
def test_only_fresh_nonpreview_supplement_can_advance_daily(selected, preview, offline, expected):
    """Execute the actual period chooser without creating a Maa task or controller."""
    name = "_resolve_daily_challenge_component"
    path = Path(__file__).resolve().parents[1] / "agent/custom/action/challenge.py"
    node = next(item for item in ast.parse(path.read_bytes()).body if getattr(item, "name", None) == name)
    extra = SimpleNamespace(season=58, preview=preview, stage_ids=(221, 222, 223), supplemental=True)
    view = SimpleNamespace(season=extra)

    def resolve(bundle, selection):
        number = 58 if selection == "latest" else selection
        season = extra if number == 58 else SimpleNamespace(
            season=number, preview=False, stage_ids=tuple(47 + 3 * number + i for i in range(3)),
        )
        return component.ArenaComponentResolution(
            bundle_dir=bundle, season=season, commit=BASE_COMMIT, remote_commit=BASE_COMMIT,
            remote_latest_season=57, status="current", update_activated=False, season_view=view,
            season_cached=offline,
        )

    state = SimpleNamespace(daily_formal_component=None)
    save = Mock()
    context = Mock()
    context.get_node_data.return_value = {"attach": {"advance_formal_season": True}}
    env = {
        "Mapping": Mapping, "json": json, "resolve_task_component": resolve, "user_logger": Mock(),
        "arena_task_log": SimpleNamespace(current=lambda context: state), "cancellation_for": Mock(),
        "_save_daily_challenge_season": save,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
    config = SimpleNamespace(bundle_dir="fixed", season=selected)
    for _ in range(2):
        current = env[name](context, config)
        assert current.season.season == expected
        assert current.season.stage_ids == ((221, 222, 223) if expected == 58 else (218, 219, 220))
    if selected != "latest" and expected > selected:
        save.assert_called_once_with(context, selected, expected)
    else:
        save.assert_not_called()


def issued_actions():
    """Use the production selectors without importing the game or any controller."""
    names = {"_resolve_daily_challenge_component", "_preparation_preview"}
    path = Path(__file__).resolve().parents[1] / "agent/custom/action/challenge.py"
    nodes = [item for item in ast.parse(path.read_bytes()).body if getattr(item, "name", None) in names]
    state = SimpleNamespace(daily_formal_component=None)
    env = {
        "Mapping": Mapping, "json": json, "resolve_task_component": component.resolve_arena_component,
        "ContestStageCatalog": ContestStageCatalog, "ArenaComponentError": component.ArenaComponentError,
        "user_logger": Mock(), "arena_task_log": SimpleNamespace(current=lambda context: state),
        "cancellation_for": Mock(), "_save_daily_challenge_season": Mock(),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return SimpleNamespace(daily=env["_resolve_daily_challenge_component"], upcoming=env["_preparation_preview"],
                           save=env["_save_daily_challenge_season"])


def test_bundled_58_is_live_offline_before_discovery_with_no_fork_or_cached_tables(setup):
    a = setup
    a.manager.include_packaged_seasons = True
    old = (a.base / CATALOG_RELATIVE_PATH).read_bytes()
    latest = a.manager.resolve_local(a.base, "latest")
    assert latest.season.packaged and not latest.season.preview
    assert latest.formal_season == latest.season.season == 58 and latest.remote_latest_season is None
    assert latest.season.stage_ids == (221, 222, 223)
    assert [(stage.plan, sum(stage.turn_counts), stage.criteria) for stage in latest.season.stages] == [
        ("sense", 12, (0.35, 0.45, 0.2)), ("logic", 8, (0.2, 0.45, 0.35)), ("anomaly", 12, (0.2, 0.45, 0.35)),
    ]
    assert set(latest.season_view.score_rules) == {221, 222, 223}
    assert latest.commit == BASE_COMMIT and latest.remote_commit is None
    assert a.source.discovery_calls == a.fetch.call_count == 0
    assert not (a.manager.cache_root / "unoeins-contest.csv").exists()
    assert json.loads((latest.bundle_dir / "manifest.json").read_bytes())["season_supplement"]["source"] == "gkh"
    assert (a.base / CATALOG_RELATIVE_PATH).read_bytes() == old
    with pytest.raises(supplement.StageCatalogError):
        issued_actions().upcoming(latest)


@pytest.mark.parametrize(
    ("selected", "advance", "offline", "expected"),
    [(57, True, False, 58), (57, True, True, 58), (57, False, False, 57), (57, False, True, 57),
     (58, True, False, 58), ("latest", False, True, 58)],
)
def test_daily_upgrade_is_opt_in_and_points_use_the_resolved_period(setup, selected, advance, offline, expected):
    from agent.arena_winrate.task_log import ArenaTaskLog
    from agent.arena_winrate.rating_strategy import RatingStrategy

    a = setup
    a.manager.include_packaged_seasons = True
    if offline:
        a.source.discover_production_commit = Mock(side_effect=TimeoutError("offline"))
        a.manager.season_fetch = None
    actions = issued_actions()
    context = Mock()
    context.get_node_data.return_value = {"attach": {"advance_formal_season": advance}}
    cfg = SimpleNamespace(bundle_dir=a.base, season=selected)
    for _ in range(2):
        result = actions.daily(context, cfg)
        assert result.season.season == expected and not result.season.preview
        assert result.remote_latest_season == (None if offline else 57)
    if selected == 57 and advance:
        actions.save.assert_called_once_with(context, 57, 58)
    else:
        actions.save.assert_not_called()
    assert component.resolve_arena_component(a.base, 57).season.stage_ids == (218, 219, 220)
    assert not (a.manager.cache_root / "active.json").exists()
    log = Mock()
    ArenaTaskLog().season_selected(context, result.season, selected, log, standalone=True)
    assert ("随包舞台" in log.info.call_args.args[0]) == (expected == 58)
    store = Mock()
    store.rating_history.return_value = []
    policy = RatingStrategy("expected_pt", contest_day="2026-12-24", season=result.season.season, store=store)
    policy.observe({"total": 3122, "attempts": 4, "season_end": "2026/12/31 04:59", "win_previews": [151, 124, 88]})
    store.rating_history.assert_called_once_with("2026-12-24", expected, "2026/12/31 04:59")


def test_future_preview_is_only_for_explicit_selection_or_confirmed_preparation(setup):
    a = setup
    a.manager.include_packaged_seasons = True
    a.fetch.return_value = table([
        row.replace(f"{221 + i},contest,58", f"{224 + i},contest,59") for i, row in enumerate(ROWS)
    ])
    # A complete fresh table is available while the checked RIS component still ends at S57.
    ready = component.Future()
    ready.set_result(a.fetch.return_value)
    a.manager._start_season_check = Mock(return_value=ready)
    latest = component.resolve_arena_component(a.base, "latest")
    fixed = component.resolve_arena_component(a.base, 59)
    assert latest.formal_season == latest.season.season == 58 and latest.season.packaged
    assert fixed.season.preview and fixed.season.stage_ids == (224, 225, 226)
    assert issued_actions().upcoming(latest) == fixed.season
    assert set(latest.season_view.score_rules) == set(range(221, 227))
    assert latest.remote_latest_season == 57
    assert "随包" in latest.warnings[-1] and "unoeins" in fixed.warnings[-1]


def test_ris_formal_58_reclaims_the_same_ids_and_later_ris_preview_is_not_latest(setup):
    a = setup
    a.manager.include_packaged_seasons = True
    active = component.resolve_arena_component(a.base, "latest")
    assert active.season.packaged
    a.source.commit, a.source.latest = REMOTE_COMMIT, 58
    component.reset_failed_arena_component_checks()
    official = component.resolve_arena_component(a.base, "latest")
    assert official.season.stage_ids == active.season.stage_ids and not official.season.supplemental
    assert official.season.stages[2].effects == "official" and official.commit == REMOTE_COMMIT
    assert official.remote_latest_season == 58 and official.season_view is None
    rows = [dict(row, preview=row["season"] == 59) for row in primary_rows(59)]
    preview = a.base.parent / "ris-preview"
    primary(preview, BASE_COMMIT, 59)
    (preview / CATALOG_RELATIVE_PATH).write_text(json.dumps(rows), encoding="utf-8")
    other = component.ArenaComponentManager(
        cache_root=a.base.parent / "isolated", include_packaged_seasons=True, validator=inspect_validator,
    )
    latest = other.resolve_local(preview, "latest")
    assert latest.season.season == 58 and not latest.season.preview and not latest.season.supplemental
    assert issued_actions().upcoming(latest) == other.resolve_local(preview, 59).season


def test_ris_58_preview_cannot_downgrade_the_local_live_season(setup):
    a = setup
    a.manager.include_packaged_seasons = True
    preview = [dict(row, preview=row["season"] == 58) for row in primary_rows(58)]
    path = a.base / CATALOG_RELATIVE_PATH
    path.write_text(json.dumps(preview), encoding="utf-8")
    current = component.resolve_arena_component(a.base, "latest")
    assert current.season.packaged and current.season.season == 58 and not current.season.preview
    assert json.loads(path.read_bytes()) == preview
    assert current.remote_latest_season == 58 and current.season.stages[2].effects != "official"
    with pytest.raises(supplement.StageCatalogError):
        issued_actions().upcoming(current)


def test_bad_local_rules_cannot_run_a_daily_58_request_as_57_or_as_a_preview(setup):
    setup.manager.include_packaged_seasons = True
    setup.probe.side_effect = ValueError("unsupported rule")
    assert component.resolve_arena_component(setup.base, 57).season.season == 57
    for requested in (58, "latest"):
        with pytest.raises(component.ArenaComponentError):
            component.resolve_arena_component(setup.base, requested)
    context = Mock()
    context.get_node_data.return_value = {"attach": {"advance_formal_season": True}}
    with pytest.raises(component.ArenaComponentError):
        issued_actions().daily(context, SimpleNamespace(bundle_dir=setup.base, season=57))


@pytest.mark.parametrize("situation", ["preview57", "missing57", "mixed58", "occupied"])
def test_incompatible_58_does_not_overwrite_or_run_the_wrong_formal_season(setup, situation):
    a = setup
    a.manager.include_packaged_seasons = True
    rows = primary_rows(58 if situation in {"missing57", "mixed58"} else 57)
    for row in rows:
        if situation == "preview57" and row["season"] == 57:
            row["preview"] = True
        if situation == "missing57" and row["season"] == 58:
            row["preview"] = True
        if situation == "mixed58" and row["id"] == 223:
            row["preview"] = True
    if situation == "occupied":
        rows.append({"type": "idolRoad", "id": 221})
    if situation == "missing57":
        rows = [row for row in rows if row["season"] != 57]
    path = a.base / CATALOG_RELATIVE_PATH
    path.write_text(json.dumps(rows), encoding="utf-8")
    for selected in ["latest", 58]:
        with pytest.raises(component.ArenaComponentError):
            component.resolve_arena_component(a.base, selected)
    assert json.loads(path.read_bytes()) == rows and not (a.manager.cache_root / "active.json").exists()


def test_offline_58_obeys_process_retry_budget_and_official_release_can_reclaim_after_reset(setup):
    a = setup
    a.manager.include_packaged_seasons = True
    a.manager.season_fetch = None
    a.source.discover_production_commit = Mock(side_effect=TimeoutError("offline"))
    first = component.resolve_arena_component(a.base, "latest")
    assert first.season.packaged and first.remote_commit is None
    attempts = a.source.discover_production_commit.call_count
    assert attempts == 1 + component.FAILED_CHECK_RETRIES
    component.reset_failed_arena_component_checks()
    offline = component.resolve_arena_component(a.base, "latest")
    assert offline.bundle_dir == first.bundle_dir and a.source.discover_production_commit.call_count == attempts
    a.manager.reset_failed_checks()
    a.source.commit, a.source.latest = REMOTE_COMMIT, 59
    a.source.discover_production_commit = Mock(return_value=REMOTE_COMMIT)
    component.reset_failed_arena_component_checks()
    newer = component.resolve_arena_component(a.base, "latest")
    assert newer.season.season == newer.formal_season == newer.remote_latest_season == 59
    assert newer.season_view is None and newer.commit == REMOTE_COMMIT
    assert component.resolve_arena_component(a.base, 58).season.stages[0].effects == "official"
    assert first.season.packaged and first.bundle_dir.is_dir()


@pytest.fixture
def upgraded(setup, monkeypatch):
    """An independent RIS 57 survives a host upgrade that ships a complete RIS 58."""
    a = setup
    manager = a.manager
    monkeypatch.setattr(component, "_check_stages", a.probe)
    manager.include_packaged_seasons = True
    active = "c" * 40
    version = manager.cache_root / "versions" / component._component_version_key(active, "host")
    primary(version, active, 57, "host")
    manager._activate(inspect_validator(version, active))
    manifest = a.base / "manifest.json"
    manifest.write_text(json.dumps({
        **json.loads(manifest.read_bytes()),
        "component_update": {"schema_version": 1, "host_revision": "host"},
    }), encoding="utf-8")
    rows = [dict(row, preview=row["season"] == 58) for row in primary_rows(58)]
    (a.base / CATALOG_RELATIVE_PATH).write_text(json.dumps(rows), encoding="utf-8")
    a.source.commit, a.source.latest = REMOTE_COMMIT, 58
    a.download = a.source.materialize_source
    a.source.materialize_source = Mock(side_effect=component.ArenaComponentError("EffectManager.js unavailable"))
    a.pointer = manager.cache_root / "active.json"
    a.active = inspect_validator(version, active)
    return a


@pytest.mark.parametrize("first", [58, "latest", 57])
def test_failed_download_can_use_the_matching_whole_bundle_without_replacing_active(upgraded, first):
    a = upgraded
    records = [a.pointer, a.base / CATALOG_RELATIVE_PATH, a.active.path / CATALOG_RELATIVE_PATH]
    before = [p.read_bytes() for p in records]
    actions = issued_actions()
    context = Mock()
    context.get_node_data.return_value = {"attach": {"advance_formal_season": False}}

    def daily(number):
        return actions.daily(context, SimpleNamespace(bundle_dir=a.base, season=number))

    initial = daily(first)
    assert initial.season.season == (57 if first == 57 else 58)
    if first == 57:
        a.probe.assert_not_called()
        assert a.manager.resolve_local(a.base, 57).commit == a.active.commit
        a.probe.assert_not_called()
        assert a.manager.resolve_local(a.base, 58).commit == BASE_COMMIT
    component.reset_failed_arena_component_checks()
    selected = daily(58)
    assert selected.season.season == selected.formal_season == selected.remote_latest_season == 58
    assert selected.season.stage_ids == (221, 222, 223) and not selected.season.preview
    assert selected.season.packaged and selected.season.stages[0].effects != "official"
    assert selected.commit == BASE_COMMIT and selected.remote_commit == REMOTE_COMMIT
    assert not selected.update_activated and selected.status == "update_failed_using_packaged"
    assert json.loads((selected.bundle_dir / "manifest.json").read_bytes())["commit"] == BASE_COMMIT
    assert any(BASE_COMMIT[:12] in message for message in selected.warnings)
    assert not any(a.active.commit[:12] in message for message in selected.warnings)
    if first != 57:
        notice = component._log_component_update_notice.call_args.args[0]
        assert BASE_COMMIT[:12] in notice and a.active.commit[:12] not in notice
    assert daily("latest").bundle_dir == a.manager.resolve_local(a.base, 58).bundle_dir == selected.bundle_dir
    historical = daily(57)
    assert historical.season.stage_ids == (218, 219, 220)
    assert historical.commit == a.active.commit and historical.bundle_dir == a.active.path
    assert a.manager.resolve_local(a.base, 57).bundle_dir == a.active.path
    assert [p.read_bytes() for p in records] == before
    assert a.source.discovery_calls == a.source.materialize_source.call_count == a.probe.call_count == 1
    actions.save.assert_not_called()
    with pytest.raises(component.ArenaComponentError):
        daily(59)


def test_valid_production_can_reclaim_after_packaged_fallback(upgraded):
    a = upgraded
    first = component.resolve_arena_component(a.base, 58)
    assert first.commit == BASE_COMMIT
    a.manager.reset_failed_checks()
    a.source.materialize_source = a.download
    new = component.resolve_arena_component(a.base, "latest")
    assert new.update_activated and new.commit == new.remote_commit == REMOTE_COMMIT
    assert new.season.season == 58 and not new.season.supplemental
    assert a.manager._load_active().commit == REMOTE_COMMIT
    assert first.bundle_dir.is_dir()


@pytest.mark.parametrize("failure", ["older", "newer", "preview", "mixed", "wrong_host", "rules", "p_item"])
def test_packaged_fallback_cannot_mask_a_missing_or_incompatible_season(upgraded, failure):
    a = upgraded
    before = a.pointer.read_bytes()
    catalog = a.base / CATALOG_RELATIVE_PATH
    if failure == "older":
        catalog.write_text(json.dumps(primary_rows(57)), encoding="utf-8")
    elif failure == "newer":
        a.source.latest = 59
    elif failure == "preview":
        a.source.latest = 59
        rows = [dict(row, preview=row["season"] == 59) for row in primary_rows(59)]
        catalog.write_text(json.dumps(rows), encoding="utf-8")
    elif failure == "mixed":
        rows = [dict(row, preview=row["id"] == 223) for row in primary_rows(58)]
        catalog.write_text(json.dumps(rows), encoding="utf-8")
    elif failure == "wrong_host":
        path = a.base / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["component_update"]["host_revision"] = "incompatible"
        path.write_text(json.dumps(manifest), encoding="utf-8")
    elif failure == "rules":
        a.probe.side_effect = ValueError("unusable stage")
    elif failure == "p_item":
        a.source.materialize_source.side_effect = component.ArenaPItemCoverageError("incompatible P-item catalog")
    for selected in [a.source.latest, "latest"]:
        with pytest.raises(component.ArenaComponentError):
            component.resolve_arena_component(a.base, selected)
    assert component.resolve_arena_component(a.base, 57).commit == a.active.commit
    assert a.pointer.read_bytes() == before
    assert a.probe.call_count == (1 if failure == "rules" else 0)


@pytest.mark.parametrize("loadable", [False, True])
def test_native_packaged_season_must_load_without_changing_its_rules(upgraded, loadable):
    a = upgraded
    path = a.base / CATALOG_RELATIVE_PATH
    path.write_text(json.dumps(primary_rows(58)), encoding="utf-8")
    if loadable:
        resolved = component.resolve_arena_component(a.base, 58)
        assert resolved.commit == BASE_COMMIT and resolved.season_view is None
        assert resolved.season.stages[0].effects == "official"
    else:
        a.probe.side_effect = OSError("missing engine module")
        for selected in (58, "latest"):
            with pytest.raises(component.ArenaComponentError):
                component.resolve_arena_component(a.base, selected)
    a.probe.assert_called_once()
    assert component.resolve_arena_component(a.base, 57).commit == a.active.commit


def test_failed_download_still_rejects_incompatible_packaged_p_items(upgraded, monkeypatch):
    a = upgraded
    a.manager._uses_default_validator = True
    checks = []

    def coverage(path, *, enforce_p_item_reverse_compatibility=True):
        checks.append((path, enforce_p_item_reverse_compatibility))
        if enforce_p_item_reverse_compatibility:
            raise component.ArenaPItemCoverageError("unknown gallery id")
        return ()

    monkeypatch.setattr(component, "_validate_component_reference_coverage", coverage)
    with pytest.raises(component.ArenaComponentError):
        component.resolve_arena_component(a.base, 58)
    assert checks == [(a.active.path, False), (a.base, True)]
    assert component.resolve_arena_component(a.base, 57).commit == a.active.commit
    a.probe.assert_not_called()


@pytest.mark.parametrize("cached", [False, True])
def test_unchanged_or_installed_version_does_not_acquire_a_tree_dependency(setup, cached):
    a = setup
    source = component.GitHubProductionSource()
    commit = REMOTE_COMMIT if cached else BASE_COMMIT
    source.discover_production_commit = Mock(return_value=commit)
    source.fetch_stage_rows = Mock(return_value=primary_rows(57))
    source._request_json = Mock(side_effect=AssertionError("unexpected metadata download"))
    source.materialize_source = Mock(side_effect=AssertionError("unexpected component download"))
    a.manager.source = source
    if cached:
        name = component._component_version_key(REMOTE_COMMIT, "host")
        primary(a.manager.cache_root / "versions" / name, REMOTE_COMMIT, 57, "host")
    for _ in range(5):
        result = a.manager.resolve(a.base, 57)
        assert result.commit == commit and result.season.season == 57
    source.discover_production_commit.assert_called_once()
    assert source.fetch_stage_rows.call_count == int(cached)
    source._request_json.assert_not_called()
    source.materialize_source.assert_not_called()


def formal_rows():
    rows = supplement.released_58_rows()
    for row in rows:
        del row["seasonSource"]
        row["name"] = "production-" + str(row["id"])
    rows[0]["effects"] = "at:cardUsed { if:cardSourceType==pIdol { concentrationMultiplier+=0.5; ttl:3 }; limit:4 }"
    rows[2]["effects"] = (
        "at:stanceChanged { if:isFullPower & fullPowerTimes>=2 { setScoreBuff(0.8,2); "
        "nullifyGenkiTurns+=1; target:effect(fullPowerCharge) { g.score+=20 }; limit:4 } }"
    )
    return primary_rows(57) + rows


@pytest.mark.parametrize("lagged_count", [True, False])
def test_known_live_effects_are_translated_without_replacing_the_formal_release(setup, lagged_count):
    a = setup
    a.manager.include_packaged_seasons = True
    a.probe.return_value = lagged_count
    path = a.base / CATALOG_RELATIVE_PATH
    rows = formal_rows()
    path.write_text(json.dumps(rows), encoding="utf-8")
    original = path.read_bytes(), (a.base / "manifest.json").read_bytes()
    result = a.manager.resolve(a.base, "latest")
    assert result.season.season == result.formal_season == 58 and not result.season.supplemental
    assert result.commit == BASE_COMMIT and result.bundle_dir != a.base
    assert result.season_view.score_rules.keys() == {221, 223}
    first, second, third = result.season.stages
    assert "setConcentrationBuff(0.5,3)" in first.effects
    assert "effect(fullPowerCharge) | effect(setFullPowerEffectBuff)" in third.effects
    assert ("fullPowerTimes>=1" if lagged_count else "fullPowerTimes>=2") in third.effects
    assert second.effects == rows[-2]["effects"]
    effective = json.loads((result.bundle_dir / CATALOG_RELATIVE_PATH).read_bytes())
    for before, after in zip(rows, effective, strict=True):
        expected = dict(before)
        if before["id"] in (221, 223):
            expected.update(effects=result.season_view.score_rules[before["id"]]["effects"], seasonSource="gkh")
        assert expected == after
    assert original == (path.read_bytes(), (a.base / "manifest.json").read_bytes())
    a.manager.begin_task()
    assert a.manager.resolve_task(a.base, 58).bundle_dir == result.bundle_dir
    assert a.manager.resolve_task(a.base, 57).season == ContestStageCatalog.from_rows(primary_rows(57)).resolve(57)
    a.probe.assert_called_once()


@pytest.mark.parametrize("change, affected", [
    ({"effects": "fixed upstream"}, {223}),
    ({"criteria": "0.25,0.45,0.3"}, set()),
    ({"id": 301}, set()),
])
def test_formal_rules_are_scoped_to_known_effects_and_schedule(setup, change, affected):
    a = setup
    a.manager.include_packaged_seasons = True
    rows = formal_rows()
    rows[-3].update(change)
    (a.base / CATALOG_RELATIVE_PATH).write_text(json.dumps(rows), encoding="utf-8")
    result = a.manager.resolve_local(a.base, 58)
    assert (set(result.season_view.score_rules) if result.season_view else set()) == affected
    assert result.season.stages[0].effects == rows[-3]["effects"]
    assert a.probe.call_count == int(bool(affected))


def test_failed_translation_keeps_historical_requests_and_never_scores_known_wrong_rules(setup):
    a = setup
    a.manager.include_packaged_seasons = True
    a.probe.side_effect = ValueError("unexpected full power transitions")
    (a.base / CATALOG_RELATIVE_PATH).write_text(json.dumps(formal_rows()), encoding="utf-8")
    assert a.manager.resolve(a.base, 57).season.season == 57
    for selection in ("latest", 58):
        with pytest.raises(component.ArenaComponentError, match="validated formal rules"):
            a.manager.resolve(a.base, selection)
    a.probe.assert_called_once()
