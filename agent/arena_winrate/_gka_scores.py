"""Score GK member samples using GKH's arena rules (see tools/task400-engine/scoring.mjs)."""
from __future__ import annotations

from .adapter import AdapterError, OwnScoreBatch, SimulationBatch
from .decision import StageEstimate, OpponentEstimate
from .own_cache import _summarize_scores


def checked_scores(team, stages, samples):
    if not isinstance(stages, (list, tuple)) or len(stages) != 3:
        raise AdapterError("GK did not return three stages")
    result = []
    for stage, scores in zip(team["stages"], stages, strict=True):
        if not isinstance(scores, (list, tuple)) or not 1 <= len(scores) == len(stage["members"]) <= 3:
            raise AdapterError("GK score member count mismatch")
        members = []
        for row in scores:
            if (not isinstance(row, (list, tuple)) or len(row) != samples
                    or any(type(v) is not int or v < 0 for v in row)):
                raise AdapterError("invalid GK member scores")
            members.append(tuple(row))
        result.append(tuple(members))
    return tuple(result)


def _raw_totals(matrix):
    return [sum(row) for row in zip(*matrix, strict=True)]


def _stage(index, stage_id, matrix):
    return {
        "stage_number": index + 1, "stage_id": stage_id,
        "own_member_distributions": [_summarize_scores(row) for row in matrix],
        "own_raw_team_distribution": _summarize_scores(_raw_totals(matrix)),
    }


def own_batch(request, revision, matrices, workers):
    stages = tuple(
        dict(_stage(i, request["stageIds"][i], matrix), own_member_scores=matrix)
        for i, matrix in enumerate(matrices)
    )
    return OwnScoreBatch(request["request_id"], revision, stages, {"engine": "gka", "selected_workers": workers})


def _stage_result(ours, theirs):
    """Award 20% of the single highest score. Ambiguous cross-side firsts count only invariant wins."""
    outcomes, own_totals, other_totals = [], [], []
    tied_first = 0
    for left, right in zip(zip(*ours, strict=True), zip(*theirs, strict=True), strict=True):
        a, b = sum(left) * 5, sum(right) * 5
        x, y = max(left), max(right)
        if x == y:
            tied_first += 1
            outcome = 1 if a > b + y else -1 if a + x < b else 0
            b += y
        else:
            if x > y:
                a += x
            else:
                b += y
            outcome = (a > b) - (a < b)
        own_totals.append(a / 5)
        other_totals.append(b / 5)
        outcomes.append(outcome)
    return outcomes, tied_first, own_totals, other_totals


def match_batch(request, revision, own, opponents, workers):
    positions = request.get("opponent_positions", range(len(opponents)))
    estimates = []
    stages = [_stage(i, sid, own[i]) for i, sid in enumerate(request["stageIds"])]
    for position, team, matrices in zip(positions, request["opponents"], opponents, strict=True):
        per_stage, results = [], []
        for i, (left, right) in enumerate(zip(own, matrices, strict=True)):
            wins, first_ties, a, b = _stage_result(left, right)
            results.append(wins)
            per_stage.append(StageEstimate(
                i + 1, request["stageIds"][i], wins.count(1), wins.count(-1), wins.count(0),
                len(wins), first_place_ties=first_ties,
            ))
            stages[i].setdefault("opponents", []).append({
                "opponent_id": team["team_id"], "position": position,
                "own_effective_team_distribution": _summarize_scores(a),
                "member_distributions": [_summarize_scores(row) for row in right],
                "opponent_raw_team_distribution": _summarize_scores(_raw_totals(right)),
                "opponent_effective_team_distribution": _summarize_scores(b),
            })
        wins = losses = 0
        for trial in zip(*results, strict=True):
            wins += trial.count(1) >= 2
            losses += trial.count(-1) >= 2
        count = request["simulations"]
        estimates.append(OpponentEstimate(team["team_id"], position, wins, losses, count - wins - losses, count, tuple(per_stage)))
    return SimulationBatch(
        request["request_id"], revision, tuple(estimates), stage_distributions=tuple(stages),
        parallelism={"engine": "gka", "selected_workers": workers},
    )
