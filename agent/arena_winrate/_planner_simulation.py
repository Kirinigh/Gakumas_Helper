"""Arena planner simulation. No device, updater, task queue or persistent score cache."""

from __future__ import annotations

import json
import time
import subprocess
from pathlib import Path
from dataclasses import dataclass

from .config import ArenaRuntimeConfig
from .schema import _validate_loadout
from .adapter import AdapterError
from .decision import wilson_interval
from .own_cache import score_engine, _summarize_scores
from ._gka_scores import _raw_totals, match_batch, _stage_result
from .gka_adapter import DEFAULT_GKA_ROOT, arena_adapter, _has_teacher_charm
from ._planner_catalog import Library, PlannerError
from ._opponent_simulator import OpponentSimulator

SEED = 400
TIMEOUT = 180
MAX_PLANS = 6


@dataclass(frozen=True)
class Job:
    stage: int
    stream: int
    bonus: float
    loadout: dict


def _selected(request):
    mode, stage, slot = request["mode"], request["stage"], request["slot"]
    if mode not in ("member", "stage", "team") or any(
        type(n) is not int or not 1 <= n <= 3 for n in (stage, slot)
    ):
        raise PlannerError("请选择要比较的舞台和位置。")
    return [
        (s, m)
        for s in (range(3) if mode == "team" else [stage - 1])
        for m in ([slot - 1] if mode == "member" else range(3))
    ]


def _jobs(library, adapter, plans, selected, reference):
    """Keep each physical slot's seed stream, even when only one card is being compared."""
    jobs, indices, roster = [], {}, []
    season = library.component.season

    def remember(stage, slot, bonus, loadout, offset=0):
        stream = 3 * stage + slot + offset
        key = stream, bonus, json.dumps(loadout, sort_keys=True)
        if key not in indices:
            indices[key] = len(jobs)
            jobs.append(Job(season.stage_ids[stage], stream, bonus, loadout))
        return indices[key]

    for i, plan in enumerate(plans):
        group = []
        bonus = plan["supportBonus"]
        if type(bonus) not in (int, float) or not 0 <= bonus <= 1:
            raise PlannerError(f"方案 {i + 1} 的支援加成应在 0% 到 100% 之间。")
        for s, m in selected:
            where = f"方案 {i + 1} · 舞台 {s + 1} · 第 {m + 1} 位"
            loadout = plan["stages"][s][m]
            issues = []
            _validate_loadout(loadout, "$", issues)
            if issues:
                raise PlannerError(f"{where} 尚未填完整，请检查属性、体力、卡片和道具。")
            try:
                library.check(loadout, season.stages[s], adapter)
            except PlannerError as exc:
                raise PlannerError(f"{where}　{exc}") from exc
            except ValueError as exc:
                raise PlannerError(f"{where}　请检查卡片的强化项目和次数。") from exc
            group.append(remember(s, m, bonus, loadout))
        roster.append(group)

    # The raw comparison uses common random numbers. For head-to-head estimates
    # roll the reference a second time, using the first opponent's independent streams.
    opponent = []
    if any(group != roster[reference] for group in roster):
        plan = plans[reference]
        opponent = [
            remember(s, m, plan["supportBonus"], plan["stages"][s][m], 9) for s, m in selected
        ]
    return jobs, roster, opponent


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise PlannerError("试算超时，请减少方案数或模拟次数。")
    return seconds


def _validate(rows, size, samples):
    if (
        not isinstance(rows, list) or len(rows) != size
        or any(not isinstance(row, list) or len(row) != samples
               or any(type(score) is not int or score < 0 for score in row) for row in rows)
    ):
        raise AdapterError("模拟分数不完整")
    return rows


def _gka(adapter, jobs, samples, deadline):
    """The production worker accepts a consecutive run of members with a starting stream."""
    rows = []
    with OpponentSimulator(adapter.command) as session:
        while len(rows) < len(jobs):
            start = len(rows)
            first = jobs[start]
            stages = []
            for index, job in enumerate(jobs[start:]):
                if job.bonus != first.bonus or job.stream != first.stream + index:
                    break
                if not stages or stages[-1]["stageId"] != job.stage:
                    stages.append({"stageId": job.stage, "members": []})
                stages[-1]["members"].append({"loadout": job.loadout})
            size = sum(len(s["members"]) for s in stages)
            payload = {
                "team": {"stages": stages, "supportBonus": first.bonus},
                "request_id": f"planner-{start}", "revision": adapter.runtime.revision,
                "season": adapter.runtime.season, "simulations": samples, "seed": SEED, "stream": first.stream,
            }
            response = session.exchange(payload, _remaining(deadline), adapter.cancel_check)
            if (not isinstance(response, dict) or response.get("request_id") != payload["request_id"]
                    or response.get("revision") != payload["revision"]
                    or type(response.get("workers")) is not int or not 1 <= response["workers"] <= 16):
                raise AdapterError("GK 试算响应不匹配")
            rows.extend(_validate(response.get("scores"), size, samples))
    return rows


def _ris(bundle, jobs, samples, deadline):
    payload = {
        "samples": samples, "seed": SEED,
        "jobs": [
            {"stream": j.stream, "loadout": dict(j.loadout, stageId=j.stage, supportBonus=j.bonus)}
            for j in jobs
        ],
    }
    try:
        result = subprocess.run(
            [bundle / "node.exe", Path(__file__).with_name("_planner_ris.mjs"), bundle / "runner.mjs"],
            input=json.dumps(payload).encode(), capture_output=True, timeout=_remaining(deadline),
            check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return _validate(json.loads(result.stdout), len(jobs), samples)
    except (subprocess.SubprocessError, OSError, AdapterError, json.JSONDecodeError) as exc:
        raise PlannerError("RIS 未能完成试算，请检查本机组件、期数和编成。") from exc


def _results(rows, roster, opponent, reference, season, selected, samples):
    def split(group):
        return [[rows[i] for i in group[j:j + 3]] for j in range(0, len(group), 3)]

    def duel(ours, theirs):
        if len(ours) == 3:
            request = {"request_id": "planner", "stageIds": season.stage_ids, "simulations": samples,
                       "opponents": [{"team_id": "reference"}]}
            estimate = match_batch(request, "planner", ours, [theirs], 1).estimates[0]
            return estimate.wins, estimate.ties, [s.wins for s in estimate.stages]
        outcomes, *_ = _stage_result(ours[0], theirs[0])
        return outcomes.count(1), outcomes.count(0), [outcomes.count(1)]

    rival = split(opponent)
    result = []
    for index, group in enumerate(roster):
        matrices = split(group)
        totals = [_raw_totals(stage) for stage in matrices]
        summary = _summarize_scores(_raw_totals(totals))
        stages = []
        for i, stage in enumerate(matrices):
            stages.append({"number": selected[i * 3][0] + 1,
                           "mean": sum(totals[i]) / samples,
                           "members": [sum(scores) / samples for scores in stage]})
        record = {"summary": summary, "stages": stages, "same": index != reference and group == roster[reference]}
        if group != roster[reference]:
            wins, ties, stage_wins = duel(matrices, rival)
            record.update(wins=wins, ties=ties, interval=wilson_interval(wins, samples))
            for stage, count in zip(stages, stage_wins, strict=True):
                stage["wins"] = count
        result.append(record)
    return result


def compare(request, library: Library, *, gk_root=DEFAULT_GKA_ROOT):
    component = library.component
    if request.get("catalog") != component.commit or request.get("season") != component.season.season:
        raise PlannerError("本机赛程或卡池已变更，请重新打开试算。")
    engine, samples = request["engine"], request["samples"]
    plans, reference = request["plans"], request["reference"]
    if (engine not in ("gka", "ris") or type(samples) is not int or samples not in (1000, 2000, 5000)
            or not isinstance(plans, list) or not 1 <= len(plans) <= MAX_PLANS
            or type(reference) is not int or not 0 <= reference < len(plans)):
        raise PlannerError("请核对试算引擎、次数与对照方案。")
    settings = ArenaRuntimeConfig.from_mapping({"engine": engine, "season": component.season.season})
    adapter = arena_adapter(
        settings, component, None, cancel_check=lambda: None, load_catalog=lambda: library.catalog,
        notify=lambda _: None, root=gk_root,
    )
    selected = _selected(request)
    jobs, roster, opponent = _jobs(library, adapter, plans, selected, reference)
    deadline = time.monotonic() + TIMEOUT
    notice = ""
    rows = None
    if getattr(adapter, "using_gk", False) and _has_teacher_charm({
        "stages": [{"members": [{"loadout": job.loadout} for job in jobs]}]
    }):
        notice = "老师护符无法确定 GK 角色版本，本次统一使用 RIS。"
        adapter.switch_to_ris(notice)
    elif getattr(adapter, "using_gk", False):
        try:
            rows = _gka(adapter, jobs, samples, deadline - TIMEOUT / 2)
        except AdapterError as exc:
            adapter.switch_to_ris(exc)
            notice = "GK 未能确认全部编成，本次统一使用 RIS。"
    elif engine == "gka":
        notice = "本机 GK 未覆盖所选赛程或组件不可用，本次统一使用 RIS。"
    if rows is None:
        rows = _ris(component.bundle_dir, jobs, samples, deadline)
    revision = adapter.expected_upstream_commit
    if score_engine(revision) == "ris" and any(library.main_first(job.loadout) is not job.loadout for job in jobs):
        notice += "有方案的主回忆在下排。RIS 采用上排固有卡的出牌偏好，可复制后互换两排对照。"
    return {
        "engine": score_engine(revision), "revision": revision, "notice": notice,
        "samples": samples, "seed": SEED, "jobs": len(rows),
        "results": _results(rows, roster, opponent, reference, component.season, selected, samples),
    }
