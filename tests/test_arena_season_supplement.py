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
        "Mapping": Mapping, "json": json, "resolve_arena_component": resolve, "user_logger": Mock(),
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
