"""Settled ordinary H.I.F. results shared by opt-in menu policies.

Scores are battle scores here. Only the host-side result callback accepts
ranking points. The qualifier's Star reward is separate from its balance.
"""

from collections.abc import Mapping

from .chinai77_state_master import MAIN, SELECTION, number

_QUALIFIERS = {"mid1": 7, "mid2": 13, "final": 20}
_RESULTS = {
    "qualify-1": (SELECTION, "mid1"),
    "qualify-2": (SELECTION, "mid2"),
    "qualify-3": (SELECTION, "final"),
    "r1": (MAIN, "mid1"),
    "r2": (MAIN, "final"),
}

# Ordinary H.I.F. qualifier segments in Hiro's gakumas_produce.community_rules.
# Keep the running base exact until rounding, then apply the bonus only once.
_STAR = {
    "mid1": ((3000, 20), (7000, 32), (15000, 40)),
    "mid2": ((30000, 55), (70000, 88), (150000, 110)),
    "final": ((100000, 55), (200000, 88), (400000, 110)),
}


def selection_gain(phase, score, bonus):
    """bonus is additive in permille. Do not substitute a default multiplier."""
    score = number(score, "qualifier score")
    rate = 1000 + number(bonus, "star_permil")
    start, base = 0, 0
    for end, cap in _STAR[phase]:
        if score <= end:
            width = end - start
            base += ((score - start) * (cap - base) + width - 1) // width
            break
        start, base = end, cap
    return base * rate // 1000


def final_scores(label, points, estimate=None):
    """The host passes the displayed *round increment*, never the cumulative total."""
    if label not in ('r1', 'r2') or type(points) is not int or points < 0:
        raise ValueError('invalid HIF round points')
    raw, source = points, 'round_increment'
    if label == 'r1':
        # floor(6s/5) is injective but not surjective. Do not round an invalid reading.
        raw, source = (points * 5 + 5) // 6, 'inverted_exact'
        if raw * 6 // 5 != points:
            raw, source = None, 'inconsistent'
    return dict(ranking_points=points, raw_score=raw, raw_source=source, model_estimate=estimate,
                raw_minus_estimate=None if estimate is None or raw is None else raw - estimate)


def _record(label, thresholds, bonus, score, rank, star_gain):
    mode, phase = _RESULTS[label]
    threshold = number(thresholds[mode, "Audition" + phase.capitalize()], "rank threshold")
    row = dict(score=number(score, "score"), threshold=threshold)
    # The third qualifier and the final result do not feed the current
    # segment's rank feature. A scrolling result can lack the rank.
    if rank is not None or phase != "final":
        row["rank"] = number(rank, "rank", 1)
    if mode == SELECTION:
        # The UI's full leaderboard and the policy's compact rank threshold
        # have different denominators. The actual outcome controls retries.
        if star_gain is None:
            row.update(star_gain=selection_gain(phase, score, bonus), star_source="calculated")
        else:
            row.update(star_gain=number(star_gain, "star_gain"), star_source="observed")
    else:
        result = final_scores(label, score)
        if result["raw_score"] is None:
            raise ValueError("invalid HIF round increment")
        row.update(score=result["raw_score"], ranking_points=score)
    return row


def note_result(records, thresholds, bonus, label, *, score, rank, failed, star_gain):
    """Register a successful attempt once. Failed retries do not consume a slot."""
    if label not in _RESULTS or type(failed) is not bool:
        raise ValueError("unknown HIF result or outcome")
    prior = records.get(label)
    if prior is None and (len(records) >= len(_RESULTS) or label != tuple(_RESULTS)[len(records)]):
        raise ValueError("out-of-order HIF result")
    if failed:
        if prior is not None:
            raise ValueError("failure after a settled HIF result")
        return
    if prior is not None and prior.get("star_source") == "observed" and star_gain is None:
        star_gain = prior["star_gain"]
    row = _record(label, thresholds, bonus, score, rank, star_gain)
    if prior is not None:
        if prior.get("star_source") == "calculated" and star_gain is not None:
            if row["star_gain"] != prior["star_gain"]:
                raise ValueError("HIF Star receipt conflicts with earlier estimate")
            prior = dict(prior, star_source="observed")
        if prior != row:
            raise ValueError("conflicting HIF result")
    records[label] = row


def validate_results(records, thresholds, bonus):
    """Recheck the stored prefix before allowing a menu after recovery."""
    if not isinstance(records, Mapping) or set(records) != set(tuple(_RESULTS)[:len(records)]):
        raise ValueError("incomplete HIF exam history")
    for label, row in records.items():
        if not isinstance(row, Mapping):
            raise ValueError("invalid HIF exam record")
        observed = row.get("star_source") == "observed"
        expected = _record(label, thresholds, bonus, row.get("ranking_points", row.get("score")),
                           row.get("rank"), row.get("star_gain") if observed else None)
        if row != expected or any(type(row[k]) is not type(v) for k, v in expected.items()):
            raise ValueError("invalid saved HIF result")


def _phase_result(record, phase, *, qualifier):
    if not isinstance(record, Mapping):
        raise ValueError("missing HIF result " + phase)
    row = dict(score=number(record.get("score"), "score"), threshold=number(record.get("threshold"), "threshold"))
    if record.get("rank") is not None or phase != "final":
        row["rank"] = number(record.get("rank"), "rank", 1)
    if qualifier:
        row["star_gain"] = number(record.get("star_gain"), "star_gain")
        if "star_source" in record:
            if record["star_source"] not in ("observed", "calculated"):
                raise ValueError("unknown Star source")
            row["star_source"] = record["star_source"]
    return row


def project(stage, state):
    """Only already-settled rows may cross the menu boundary, never simulation internals."""
    if stage not in ("selection", "main", "interval"):
        raise ValueError("invalid HIF stage")
    day = number(state.get("step"), "day", 1, 20 if stage == "selection" else 9)
    current = state.get("auditions", {})
    if not isinstance(current, Mapping):
        raise ValueError("invalid HIF history")
    if stage == "selection":
        phases = [key for key, start in _QUALIFIERS.items() if day >= start]
        return {"auditions": {key: _phase_result(current.get(key), key, qualifier=True) for key in phases}}
    past = state.get("selection_auditions")
    if not isinstance(past, Mapping):
        raise ValueError("missing selection_auditions")
    out = {key: _phase_result(past.get(key), key, qualifier=True) for key in _QUALIFIERS}
    rounds = {}
    if stage == "interval" or day >= 8:
        rounds["mid1"] = _phase_result(current.get("mid1"), "mid1", qualifier=False)
    return {"auditions": rounds, "selection_auditions": out}


def tracked_history(records, stage, day):
    """An earlier page after settlement is stale, not an invitation to act again."""
    selection = {}
    rounds = {}
    for label, row in records.items():
        mode, phase = _RESULTS[label]
        if mode == SELECTION:
            selection[phase] = row
        else:
            rounds[phase] = row
    if stage == "selection":
        snapshot = project(stage, dict(step=day, auditions=selection))
    else:
        snapshot = project(stage, dict(step=day, auditions=rounds, selection_auditions=selection))
    if sum(map(len, snapshot.values())) != len(records):
        raise ValueError("menu precedes a settled HIF result")
    return snapshot
