"""Offline dual-engine regressions. No game, installed runtime, downloads or native calculator required."""
from __future__ import annotations

import sys
import json
import time
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent.arena_winrate import gka_adapter as bridge
from agent.arena_winrate.config import ArenaRuntimeConfig
from agent.arena_winrate.stages import ContestStageCatalog
from agent.arena_winrate.adapter import AdapterError, SubprocessArenaAdapter
from agent.arena_winrate.service import prepare_own_score_cache
from agent.arena_winrate.own_cache import OwnScoreCacheStore, OwnScoreResimulationRequired
from agent.arena_winrate._gka_scores import own_batch, match_batch, _stage_result
from agent.arena_winrate._gka_worker import _PRESERVATION_NOW, Translation
from agent.arena_winrate.progressive import ProgressiveArenaService
from agent.arena_winrate.cancellation import ArenaTaskCancelled
from agent.arena_winrate.challenge_flow import ArenaChallengeRecordStore
from agent.arena_winrate.rating_strategy import RatingStrategy

RIS = "a" * 40
ENGINE = "c" * 40
MASTER = "b" * 64
GK = f"gka-v1:1.0.52:{ENGINE}:{MASTER}"
IDS = (221, 222, 223)
ROOT = Path(__file__).resolve().parents[1]


def team(name):
    loadout = {
        "params": [2100, 2100, 1500, 48], "pItemIds": [0] * 4,
        "skillCardIdGroups": [[0] * 6 for _ in range(2)],
        "customizationGroups": [[{} for _ in range(6)] for _ in range(2)],
    }
    return {
        "team_id": name, "supportBonus": .05,
        "stages": [
            {"stage_number": i + 1, "stageId": sid,
             "members": [{"slot": j + 1, "loadout": deepcopy(loadout)} for j in range(3)]}
            for i, sid in enumerate(IDS)
        ],
    }


def snapshot():
    return {"source": "frozen_replay", "capture_id": "local", "season": 58, "stageIds": list(IDS),
            "arena_grade": 7, "schema_version": "2.0", "own_team": team("self")}


def matrix(value, count=1000):
    return tuple(((value,) * count,) * 3 for _ in IDS)


class Backup:
    expected_upstream_commit = RIS
    timeout_seconds = 6
    cancel_check = None

    def __init__(self):
        self.calls = []
        self.fail = False

    def validate_loadout_customizations(self, loadout):
        pass

    def simulate_own(self, request):
        self.calls.append("own")
        return own_batch(request, RIS, matrix(20, request["simulations"]), 1)

    def simulate(self, request):
        position, = request["opponent_positions"]
        self.calls.append(position)
        if self.fail:
            raise AdapterError("RIS unavailable")
        cache = request["own_score_cache"]
        assert cache["upstream_commit"] == RIS
        assert cache["stages"][0]["member_scores"][0][0] == 20
        return match_batch(request, RIS, matrix(20), [matrix([40, 10, 40][position])], 1)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    store = OwnScoreCacheStore(tmp_path / "own.json")
    failed = []
    calls = []
    notes = []
    runtime = bridge.GKRuntime(tmp_path, ENGINE, GK, 58, IDS)
    backup = Backup()

    def exchange(self, request, timeout, check):
        check()
        side = request["team"]["team_id"]
        calls.append(side)
        if side in failed:
            raise AdapterError("injected GK failure")
        return {"revision": ENGINE, "request_id": request["request_id"], "workers": 1,
                "scores": [[100 if side == "self" else 90] * request["simulations"] for _ in range(9)]}

    def new():
        return bridge.DualArenaAdapter(runtime, backup, store, (), notes.append)

    monkeypatch.setattr(bridge.OpponentSimulator, "exchange", exchange)
    return SimpleNamespace(new=new, store=store, calls=calls, failed=failed, notes=notes, ris=backup, own=snapshot())


def prepare(rig, adapter, fresh=False, require=False):
    provider = Mock()
    provider.read_own.return_value = rig.own
    ev, hit = prepare_own_score_cache(
        adapter, provider, rig.store, season=58, stage_ids=IDS, simulations=1000, seed=400,
        expected_upstream_commit=adapter.expected_upstream_commit, force_recalculate=fresh, require_prepared=require,
    )
    assert provider.read_own.call_count == int(fresh)
    assert ev is None or ev.status == "calculated"
    assert hit[0] == rig.own
    return hit


class Replay:
    def __init__(self, policy=None):
        self.rows = [team(f"opponent-{i}") for i in range(3)]
        self.backend = SimpleNamespace(finish_progressive_read=Mock(), rating_strategy=policy)
        self.reads = []

    def read_opponent(self, own, position):
        self.reads.append(position)
        return {**own, "capture_id": f"replay-{position}", "opponent": self.rows[position],
                "opponent_position": position}


def run(rig, ad, hit, replay):
    return ProgressiveArenaService(ad, simulations=1000, threshold=1.0).evaluate(
        replay, hit[0], own_score_cache=hit[1], allow_click=True,
    )


def test_engine_choice_is_available_for_both_manual_tasks_and_only_the_win_rate_mode():
    ui = json.loads((ROOT / "assets/interface.json").read_bytes())
    name = "竞技场模拟引擎"
    tasks = {t["name"]: t for t in ui["task"]}
    assert "挑战模式" in tasks["每日挑战"]["option"]
    assert {key: task["entry"] for key, task in tasks.items() if name in task.get("option", [])} == {
        "arena_win_rate_manual_challenge": "Challenge",
        "arena_recalculate_own_score": "ArenaOwnScore",
    }
    modes = ui["option"]["挑战模式"]["cases"]
    assert [case["name"] for case in modes if name in case.get("option", [])] == ["胜率选敌"]
    selector = ui["option"][name]
    assert selector["default_case"] == ArenaRuntimeConfig.from_mapping({}).engine == "gka"
    assert sorted(case["name"] for case in selector["cases"]) == ["gka", "ris"]
    for case in selector["cases"]:
        raw = case["pipeline_override"]["ChallengeEngineConfig"]["attach"]
        assert ArenaRuntimeConfig.from_mapping(raw).engine == case["name"]


def test_manual_ris_skips_gk_and_unavailable_gk_falls_back(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        ArenaRuntimeConfig.from_mapping({"engine": "auto"})
    (tmp_path / "manifest.json").write_text(json.dumps({"project": "gakumas-tools", "commit": RIS, "schema_version": 1}))
    load = Mock(side_effect=FileNotFoundError("missing calculator"))
    monkeypatch.setattr(bridge.GKRuntime, "load", load)
    c = SimpleNamespace(bundle_dir=tmp_path, season=None)
    notes = []
    for key in ("ris", "gka"):
        ad = bridge.arena_adapter(ArenaRuntimeConfig(engine=key), c, None, cancel_check=lambda: None,
                                  load_catalog=None, notify=notes.append)
        assert isinstance(ad, SubprocessArenaAdapter) and ad.expected_upstream_commit == RIS
        assert load.call_count == len(notes) == int(key == "gka")


def test_runtime_compares_three_formal_stages_and_turns(tmp_path):
    data = tmp_path / "data/runtime/node/catalog"
    data.mkdir(parents=True)
    binary = tmp_path / "portable/arena-cpp/arena.exe"
    binary.parent.mkdir(parents=True)
    binary.touch()
    release = {"workbench_version": "1.0.52", "data": {"engine": ENGINE, "master": MASTER}, "engine_api": 3}
    (tmp_path / "release.json").write_text(json.dumps(release))
    (data.parent / "manifest.json").write_text(json.dumps({"revision": ENGINE, "master": MASTER}))
    rows = [{"id": sid, "type": "contest", "season": 58, "stage": i + 1, "preview": False, "plan": plan,
             "criteria": "0.4,0.4,0.2", "turnCounts": "4,6,2", "firstTurns": "1,0,0", "effects": ""}
            for i, (sid, plan) in enumerate(zip(IDS, ("sense", "logic", "anomaly")))]
    (data / "stages.json").write_text(json.dumps(rows))
    season = ContestStageCatalog.from_rows(rows).resolve(58)
    assert bridge.GKRuntime.load(tmp_path, season).identity == GK
    for change in ({"preview": True}, {"id": 998}, {"turnCounts": "6,4,2"}, {"criteria": "0.2,0.3,0.5"}):
        (data / "stages.json").write_text(json.dumps([rows[0], {**rows[1], **change}, rows[2]]))
        with pytest.raises(bridge.GKUnavailable):
            bridge.GKRuntime.load(tmp_path, season)


def test_499_joins_native_form_and_real_enhancement_not_display_alias():
    t = object.__new__(Translation)
    wire = "p_card-03-sup-2_093"
    key = wire + ":1"
    t.cards = {499: {"id": 499, "name": "愛情レインボー+", "upgraded": True}}
    t.forms = {499: {"internal_id": wire, "name": "愛情レインボー＋", "upgraded": True}}
    choices = [_PRESERVATION_NOW]
    t.runtime = SimpleNamespace(
        mapping={"cards": {wire: {"1": 818}}, "customizations": {_PRESERVATION_NOW: 89, "next": 42}},
        cards={818: key}, catalog=SimpleNamespace(cards={key: {"produceCardCustomizeIds": choices}}),
        info={"skill_cards": {818: dict(t.cards[499])}},
    )
    for mods, expected in (({"42": 1}, "89x1"), ({"57": 1, "42": 1}, "57x1e89x1"),
                           ({"42": 1, "83": 1}, "89x1e83x1")):
        assert t.card(499, mods) == (818, expected)
        assert "89" not in mods
    choices.append("next")
    assert t.card(499, {"42": 1})[1] == "42x1"
    t.runtime.info["skill_cards"][818]["name"] = "other"
    with pytest.raises(ValueError, match="identity"):
        t.card(499, {})
    t.runtime.info["skill_cards"][818].update(name="愛情レインボー+", upgraded=False)
    with pytest.raises(ValueError, match="identity"):
        t.card(499, {})


def test_bonus_invariant_and_unresolved_ties():
    outcome, ties, a, b = _stage_result(((100, 100, 100, 60), (0, 21, 0, 60)),
                                        ((100, 100, 100, 100), (0, 0, 21, 0)))
    assert outcome == [0, 1, -1, 0]
    assert ties == 3 and a == [100, 121, 100, 120] and b == [120, 120, 141, 120]


@pytest.mark.parametrize("start_gk", [True, False])
def test_saved_engine_tracks_score_source_without_recapturing_the_lineup(rig, start_gk):
    first, other = (rig.new(), rig.ris) if start_gk else (rig.ris, rig.new())
    key, label = ("gka", "GKArenaTool") if start_gk else ("ris", "RIS")
    other_key, other_label = ("ris", "RIS") if start_gk else ("gka", "GKArenaTool")
    saved = prepare(rig, first, fresh=True)
    record = json.loads(rig.store.path.read_bytes())
    assert record["engine"] == key
    assert f"第 58 期 · {label} · 9 名成员" in rig.store.summary_path.read_text("utf-8")

    # Existing installations only have a revision. Loading and switching must
    # not require a new snapshot, discard Grade or trust a label as a cache key.
    del record["engine"]
    rig.store.path.write_text(json.dumps(record), encoding="utf-8")
    assert f"第 58 期 · {label} · 9 名成员" in rig.store.ensure_summary()
    assert prepare(rig, first) == saved
    rig.store.set_grade_override(6)
    second = prepare(rig, other)
    assert second[0] == saved[0]
    assert second[1]["stages"] != saved[1]["stages"]
    record = json.loads(rig.store.path.read_bytes())
    assert record["engine"] == other_key
    assert f"第 58 期 · {other_label} · 9 名成员" in rig.store.ensure_summary()
    assert rig.store.get_grade_state().effective_grade == 6
    before = rig.store.path.read_bytes()
    assert prepare(rig, first) == saved
    assert prepare(rig, other) == second
    assert rig.store.path.read_bytes() == before
    assert rig.calls == ["self"] and rig.ris.calls == ["own"]


def test_fallback_and_legacy_display_always_use_the_actual_score_revision(rig):
    rig.failed.append("self")
    hit = prepare(rig, rig.new(), fresh=True)
    record = json.loads(rig.store.path.read_bytes())
    assert record["engine"] == "ris" and hit[1]["upstream_commit"] == RIS
    assert "第 58 期 · RIS · 9 名成员" in rig.store.ensure_summary()
    record["engine"] = "gka"
    rig.store.path.write_text(json.dumps(record), encoding="utf-8")
    assert "第 58 期 · RIS · 9 名成员" in rig.store.refresh_summary()
    assert prepare(rig, rig.ris) == hit
    assert rig.calls == ["self"] and rig.ris.calls == ["own"]
    assert "member_scores" not in rig.store.ensure_summary()


def test_switch_reuses_one_capture_and_separate_scores_preserving_grade(rig):
    first = prepare(rig, rig.new(), fresh=True)
    rig.store.set_grade_override(6)
    with pytest.raises(OwnScoreResimulationRequired):
        rig.store.load_for_match(season=58, stage_ids=IDS, simulations=1000, seed=400, expected_upstream_commit=RIS)
    second = prepare(rig, rig.ris, require=True)
    assert first[1]["upstream_commit"] == GK and second[1]["upstream_commit"] == RIS
    assert first[1]["stages"] != second[1]["stages"]
    assert prepare(rig, rig.new(), require=True) == first
    assert prepare(rig, rig.ris, require=True) == second
    assert rig.calls == ["self"] and rig.ris.calls == ["own"]
    assert rig.store.get_grade_state().grade_override == 6
    for rev in (GK.replace(MASTER, "1"*64), GK.replace(ENGINE, "2"*40), GK.replace("v1:", "v2:")):
        with pytest.raises(OwnScoreResimulationRequired):
            rig.store.load_for_match(season=58, stage_ids=IDS, simulations=1000, seed=400, expected_upstream_commit=rev)
    rig.own["capture_id"] = "changed"
    prepare(rig, rig.new(), fresh=True)
    with pytest.raises(OwnScoreResimulationRequired):
        rig.store.load_for_match(season=58, stage_ids=IDS, simulations=1000, seed=400, expected_upstream_commit=RIS)


@pytest.mark.parametrize("item", [406, 407, 408])
def test_charms_in_own_preparation_do_not_recompute_or_reopen(rig, item):
    rig.own["own_team"]["stages"][0]["members"][0]["loadout"]["pItemIds"][0] = item
    saved = prepare(rig, rig.new(), fresh=True)
    assert saved[1]["upstream_commit"] == RIS
    assert prepare(rig, rig.new(), require=True) == saved
    assert rig.ris.calls == ["own"] and not rig.calls


@pytest.mark.parametrize("position", [0, 1, 2])
def test_gk_failure_discards_all_results_but_preserves_reads_and_budget(rig, position):
    ad = rig.new()
    hit = prepare(rig, ad, fresh=True)
    rig.failed.append(f"opponent-{position}")
    r = Replay()
    out = run(rig, ad, hit, r)
    assert out.status == "selected" and out.safe_to_click
    assert out.decision.selected_position == 1
    assert [row["wins"] for row in out.decision.estimates] == [0, 1000, 0]
    assert rig.calls == ["self", *[f"opponent-{i}" for i in range(position + 1)]]
    assert r.reads == [0, 1, 2] and len(rig.notes) == 1
    assert rig.ris.calls == ["own", 0, 1, 2]
    assert out.distribution_summary["engine"] == "ris"
    assert out.distribution_summary["simulation_seconds"] < rig.ris.timeout_seconds
    assert prepare(rig, rig.new(), require=True) == hit


def test_incompatible_second_opponent_replays_with_cached_backup(rig):
    prepare(rig, rig.ris, fresh=True)
    hit = prepare(rig, rig.new())
    r = Replay()
    r.rows[1]["stages"][0]["members"][0]["loadout"]["pItemIds"][0] = 406
    out = run(rig, rig.new(), hit, r)
    assert out.decision.selected_position == 1 and r.reads == [0, 1, 2]
    assert rig.calls == ["self", "opponent-0"]
    assert rig.ris.calls == ["own", 0, 1, 2]


def test_no_fallback_for_mismatched_cache_or_cancellation(rig, monkeypatch):
    ad = rig.new()
    hit = prepare(rig, ad, fresh=True)
    wrong = deepcopy(hit)
    wrong[1]["upstream_commit"] = RIS
    out = run(rig, ad, wrong, Replay())
    assert out.status == "adapter_failure" and not out.safe_to_click and out.decision is None
    monkeypatch.setattr(bridge.OpponentSimulator, "exchange", Mock(side_effect=ArenaTaskCancelled()))
    with pytest.raises(ArenaTaskCancelled):
        run(rig, ad, hit, Replay())
    assert not rig.notes and not rig.ris.calls


def test_failed_both_never_resurrect_gk_point_recommendation(rig, tmp_path):
    policy = RatingStrategy("expected_pt", contest_day="2026-12-14", season=58, store=ArenaChallengeRecordStore(tmp_path))
    board = {"total": 3122, "attempts": 5, "season_end": "2026/12/22 04:59", "win_previews": [88, 124, 151]}
    policy.observe(board)
    rig.failed.append("opponent-1")
    rig.ris.fail = True
    hit = prepare(rig, rig.new(), fresh=True)
    out = run(rig, rig.new(), hit, Replay(policy))
    assert rig.calls == ["self", "opponent-0", "opponent-1"]
    assert out.status == "adapter_failure" and not out.safe_to_click and out.decision is None
    assert policy.board == board and not policy.summary
    assert policy.optional_failure("missing") is None


def test_malformed_results_and_timeout_use_same_own_snapshot(rig, monkeypatch):
    monkeypatch.setattr(bridge.OpponentSimulator, "exchange", Mock(return_value={
        "request_id": "local", "revision": ENGINE, "workers": 2, "scores": [[False] * 1000] * 9,
    }))
    hit = prepare(rig, rig.new(), fresh=True)
    assert hit[1]["upstream_commit"] == RIS and len(rig.notes) == 1
    assert rig.ris.calls == ["own"]


def test_stalled_calculator_reserves_time_and_closes_process(tmp_path, monkeypatch):
    state = SimpleNamespace(gka_timed_out=False)
    ad = bridge.DualArenaAdapter(
        bridge.GKRuntime(tmp_path, ENGINE, GK, 58, IDS), Backup(), None,
        (sys.executable, "-I", "-c", "import time; time.sleep(15)"), Mock(), run_state=state,
    )
    ad.timeout_seconds = 1
    started = time.monotonic()
    result = ad.simulate_own({**snapshot(), "request_id": "local", "seed": 400, "simulations": 1000})
    assert time.monotonic() - started < 2.5
    assert result.upstream_commit == RIS and ad.ris.calls == ["own"]
    assert state.gka_timed_out
    probe = Mock(return_value=ad.runtime)
    monkeypatch.setattr(bridge.GKRuntime, "load", probe)
    monkeypatch.setattr(bridge.SubprocessArenaAdapter, "from_bundle", Mock(return_value=ad.ris))
    component = SimpleNamespace(bundle_dir=tmp_path, season=None)
    args = dict(cancel_check=lambda: None, load_catalog=None, notify=Mock())
    for _ in range(4):
        assert bridge.arena_adapter(ArenaRuntimeConfig(), component, None, run_state=state, **args) is ad.ris
    probe.assert_not_called()
    next_run = SimpleNamespace(gka_timed_out=False)
    assert bridge.arena_adapter(ArenaRuntimeConfig(), component, None, run_state=next_run, **args).using_gk
    probe.assert_called_once()
