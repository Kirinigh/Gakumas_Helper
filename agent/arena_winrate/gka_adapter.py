"""One selected simulator per comparison, sharing only the captured lineup across engines."""

from __future__ import annotations

import os
import sys
import json
import time
from copy import copy
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass

from .config import RIS_ENGINE, PROJECT_ROOT
from .stages import ContestStageCatalog
from .adapter import AdapterError, SubprocessArenaAdapter
from .own_cache import OwnScoreResimulationRequired, valid_score_revision
from ._gka_scores import own_batch, match_batch, checked_scores
from .challenge_flow import contest_day_key
from ._opponent_simulator import SimulatorTimeout, OpponentSimulator

DEFAULT_GKA_ROOT = PROJECT_ROOT / "assets/arena-gka"


class GKUnavailable(AdapterError):
    """No trusted GK result. The selection must discard every prior GK estimate."""


@dataclass(frozen=True)
class GKRuntime:
    root: Path
    revision: str
    identity: str
    season: int
    stage_ids: tuple[int, ...]

    @classmethod
    def load(cls, root, season):
        release = json.loads((root / "release.json").read_bytes())
        data = root / "data/runtime/node"
        catalog = json.loads((data / "manifest.json").read_bytes())
        revision = catalog["revision"]
        # v1 identifies the input translation, seeded streams and scoring convention.
        identity = f"gka-v1:{release['workbench_version']}:{revision}:{catalog['master']}"
        if (not valid_score_revision(identity) or release["engine_api"] != 3
                or release["data"]["engine"] != revision or release["data"]["master"] != catalog["master"]
                or not (root / "portable/arena-cpp/arena.exe").is_file()):
            raise GKUnavailable("本地计算组件不完整或版本不匹配")
        rows = json.loads((data / "catalog/stages.json").read_bytes())
        available = ContestStageCatalog.from_rows(rows).resolve(season.season)

        def layout(selected):
            # GK compiles stage effects separately. Compare the concrete schedule,
            # not the different languages used to express stage effects.
            return [(s.stage_id, s.stage_number, s.plan, s.criteria, s.turn_counts, s.first_turns)
                    for s in selected.stages]

        if season.preview or available.preview or layout(available) != layout(season):
            raise GKUnavailable(f"本地 GK 资料不支持第 {season.season} 期的三个正式舞台")
        return cls(root, revision, identity, season.season, season.stage_ids)


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AdapterError("竞技场模拟累计超时")
    return remaining


def _parallelism():
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 2
    return {"mode": "fixed", "workers": min(16, max(1, count // 2)), "reader_concurrent": True}


def _has_teacher_charm(team):
    return any(i in (406, 407, 408) for stage in team["stages"] for member in stage["members"]
               for i in member["loadout"]["pItemIds"])


class DualArenaAdapter:
    """The default engine and its same-season fallback. Never runs network or device operations."""

    def __init__(self, runtime, ris, cache_store, command, notify, *, run_state=None):
        self.runtime = runtime
        self.ris = ris
        self.cache_store = cache_store
        self.command = command
        self.notify = notify
        self.run_state = run_state
        self.timeout_seconds = ris.timeout_seconds
        self.cancel_check = ris.cancel_check or (lambda: None)
        self._session = None
        self._fallback = False
        self._snapshot = None
        self._backup_cache = None
        self._day = None

    @property
    def expected_upstream_commit(self):
        return self.ris.expected_upstream_commit if self._fallback else self.runtime.identity

    @property
    def using_gk(self):
        return not self._fallback

    def validate_loadout_customizations(self, loadout):
        # Input remains in GKH's catalog until it reaches the isolated GK bridge.
        self.ris.validate_loadout_customizations(loadout)

    def switch_to_ris(self, reason):
        if self._fallback:
            raise AdapterError("本轮已使用 RIS 兜底")
        self.cancel_check()
        self._fallback = True
        # A hung process must not spend half of every remaining ticket's budget.
        # Unsupported lineups, on the other hand, affect this comparison only.
        if (self.run_state is not None and isinstance(reason, GKUnavailable)
                and isinstance(reason.__cause__, SimulatorTimeout)):
            self.run_state.gka_timed_out = True
        self.notify(str(reason))

    def select_cached_lineup(self, snapshot):
        if self.using_gk and _has_teacher_charm(snapshot["own_team"]):
            self.switch_to_ris("己方老师护符没有唯一的 GK 偶像版本")
        return self.expected_upstream_commit

    @contextmanager
    def progressive_session(self, snapshot):
        # Populate RIS's cached property on the caller thread. Its loader may
        # consult the Maa context, which is forbidden in the simulation worker.
        if isinstance(self.ris, SubprocessArenaAdapter):
            _ = self.ris._catalog
        self._snapshot = snapshot
        self._day = contest_day_key()
        with OpponentSimulator(self.command) as session:
            self._session = session
            try:
                yield
            finally:
                self._session = self._snapshot = self._backup_cache = None

    def _score(self, session, request, team, stream, deadline):
        self.cancel_check()
        ids = list(self.runtime.stage_ids)
        if (request["season"] != self.runtime.season or request["stageIds"] != ids
                or [s["stageId"] for s in team["stages"]] != ids):
            raise GKUnavailable("GK 舞台与本次编成不一致")
        try:
            for stage in team["stages"]:
                for member in stage["members"]:
                    self.validate_loadout_customizations(member["loadout"])
        except (KeyError, TypeError, ValueError) as error:
            raise AdapterError(f"invalid skill-card customizations in simulation input: {error}") from error
        if _has_teacher_charm(team):
            raise GKUnavailable("老师护符无法唯一确定 GK 偶像版本")
        payload = {
            "team": team, "request_id": request["request_id"], "revision": self.runtime.revision,
            "season": request["season"], "simulations": request["simulations"], "seed": request["seed"], "stream": stream,
        }
        try:
            response = session.exchange(payload, _remaining(deadline), self.cancel_check)
            if (not isinstance(response, dict) or response.get("request_id") != payload["request_id"]
                    or response.get("revision") != self.runtime.revision
                    or type(response.get("workers")) is not int or not 1 <= response["workers"] <= 16):
                raise AdapterError("GK 请求或版本不匹配")
            flat = response.get("scores")
            if not isinstance(flat, list):
                raise AdapterError("GK 未返回分数")
            start = 0
            matrices = []
            for stage in team["stages"]:
                end = start + len(stage["members"])
                matrices.append(flat[start:end])
                start = end
            if start != len(flat):
                raise AdapterError("GK 成员数量不匹配")
            return checked_scores(team, matrices, request["simulations"]), response["workers"]
        except AdapterError as error:
            self.cancel_check()
            raise GKUnavailable(str(error)) from error

    def _ris(self, deadline):
        self.cancel_check()
        fallback = copy(self.ris)
        fallback.cancel_check = self.cancel_check
        fallback.timeout_seconds = _remaining(deadline)
        return fallback

    def simulate_own(self, request):
        start = time.monotonic()
        if self.using_gk:
            try:
                with OpponentSimulator(self.command) as session:
                    scores, workers = self._score(session, request, request["own_team"], 0, start + self.timeout_seconds / 2)
                self.cancel_check()
                return own_batch(request, self.runtime.identity, scores, workers)
            except GKUnavailable as error:
                self.switch_to_ris(error)
        return self._ris(start + self.timeout_seconds).simulate_own({**request, "parallelism": _parallelism()})

    def _fallback_own(self, request, deadline):
        from .adapter import OWN_SCORE_AGGREGATION

        if self._backup_cache is not None:
            return self._backup_cache
        if self._snapshot is None or self._snapshot["own_team"] != request["own_team"]:
            raise AdapterError("兜底计算缺少本轮己方编成")
        meta = dict(season=request["season"], stage_ids=tuple(request["stageIds"]))
        params = dict(**meta, simulations=request["simulations"], seed=request["seed"],
                      expected_upstream_commit=self.ris.expected_upstream_commit)
        try:
            saved = self.cache_store.load_for_match(**params)
        except OwnScoreResimulationRequired:
            saved = None
        if saved is not None:
            if saved[0] != self._snapshot:
                raise AdapterError("本轮己方编成已变更")
            self._backup_cache = saved[1]
        else:
            req = {k: request[k] for k in ("schema_version", "request_id", "season", "stageIds", "simulations", "seed", "own_team")}
            req.update(operation="arena_own_score", score_aggregation=OWN_SCORE_AGGREGATION, parallelism=_parallelism())
            batch = self._ris(deadline).simulate_own(req)
            self.cancel_check()
            if self.cache_store.load_snapshot_for_resimulation(**meta) != self._snapshot:
                raise AdapterError("兜底计算期间己方编成已变更")
            self.cancel_check()
            if self._day != contest_day_key():
                raise AdapterError("兜底计算期间竞技场已跨日，未保存缓存")
            self.cache_store.save(self._snapshot, batch, simulations=req["simulations"], seed=req["seed"], preserve_grade_override=True)
            saved = self.cache_store.load_for_match(**params)
            if saved is None or saved[0] != self._snapshot:
                raise AdapterError("兜底缓存与本轮己方编成不符")
            self._backup_cache = saved[1]
        return self._backup_cache

    def simulate(self, request):
        start = time.monotonic()
        cache = request.get("own_score_cache")
        if not self.using_gk:
            deadline = start + self.timeout_seconds
            if cache is None or cache["upstream_commit"] != self.ris.expected_upstream_commit:
                cache = self._fallback_own(request, deadline)
            return self._ris(deadline).simulate({**request, "own_score_cache": cache, "parallelism": _parallelism()})
        if (not cache or cache.get("upstream_commit") != self.runtime.identity
                or any(cache.get(k) != request[k] for k in ("season", "stageIds", "seed", "simulations"))
                or [s["stage_id"] for s in cache["stages"]] != request["stageIds"]):
            raise AdapterError("GK 己方分数来源不符")
        ours = checked_scores(request["own_team"], [s["member_scores"] for s in cache["stages"]], request["simulations"])
        if self._session is None or len(request["opponents"]) != 1:
            raise AdapterError("GK requires a progressive opponent session")
        other, workers = self._score(self._session, request, request["opponents"][0],
                                     request["opponent_seed_offset"], start + self.timeout_seconds / 2)
        self.cancel_check()
        return match_batch(request, self.runtime.identity, ours, [other], workers)


def arena_adapter(config, component, cache_store, *, cancel_check, load_catalog, notify, root=DEFAULT_GKA_ROOT,
                  run_state=None):
    """One selection for manual recalculation, automatic preparation and opponent evaluation."""
    ris = SubprocessArenaAdapter.from_bundle(
        component.bundle_dir, timeout_seconds=config.timeout_seconds,
        cancel_check=cancel_check, load_catalog=load_catalog,
    )
    if config.engine == RIS_ENGINE or (run_state is not None and run_state.gka_timed_out):
        return ris
    try:
        runtime = GKRuntime.load(root, component.season)
    except (GKUnavailable, OSError, KeyError, ValueError, TypeError, AttributeError) as error:
        cancel_check()
        notify(str(error))
        return ris
    data = PROJECT_ROOT / "data"
    if not (data / "skill_card_classification.json").is_file():
        data = PROJECT_ROOT / "assets/data"
    command = (sys.executable, "-I", "-B", "-u", "-X", "utf8", str(Path(__file__).with_name("_gka_worker.py")),
               str(root), str(data), str(component.bundle_dir / "node_modules/gakumas-data/json"))
    return DualArenaAdapter(runtime, ris, cache_store, command, notify, run_state=run_state)
