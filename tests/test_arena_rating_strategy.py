"""Offline decisions and stored payouts for all three opponent selection modes."""

import json
from unittest.mock import Mock, patch

import pytest

from agent.arena_winrate.config import ArenaRuntimeConfig
from agent.arena_winrate.decision import FULL_READ_PT_RULE, OpponentEstimate, select_first_qualified
from agent.arena_winrate.challenge_flow import ArenaChallengeRecordStore
from agent.arena_winrate.rating_strategy import RatingStrategy

DAY = "2026-12-14"
END = "2026/12/22 04:59"


def board(total=3122, attempts=5, previews=(151, 124, 88)):
    return {"total": total, "attempts": attempts, "season_end": END, "win_previews": list(previews)}


def policy(tmp_path, before, mode="expected_pt"):
    p = RatingStrategy(mode, contest_day=DAY, season=57, store=ArenaChallengeRecordStore(tmp_path))
    p.observe(before)
    return p


def baseline(*wins, threshold=.7, ties=0):
    return select_first_qualified([
        OpponentEstimate(f"opponent-{i}", i, w, 2000-w-ties, ties, 2000) for i, w in enumerate(wins)
    ], threshold=threshold, allow_fallback=threshold is None or len(wins) == 3)


@pytest.mark.parametrize("invalid", ["", "max", None, True, 1, [], {}])
def test_invalid_strategy_is_rejected(invalid):
    with pytest.raises(ValueError):
        ArenaRuntimeConfig.from_mapping({"rating_strategy": invalid})


def test_highest_pt_ignores_stale_gate_inputs_but_not_simulation_settings():
    saved = {"threshold_percent": "bad", "lower_threshold_percent": 200, "simulations": 3000, "timeout_seconds": 97}
    config = ArenaRuntimeConfig.from_mapping({**saved, "rating_strategy": "expected_pt"})
    assert config.threshold is config.lower_threshold is None
    assert (config.simulations, config.timeout_seconds) == (3000, 97)
    for mode in ("first_qualified", "pt_after_three"):
        with pytest.raises(ValueError):
            ArenaRuntimeConfig.from_mapping({**saved, "rating_strategy": mode})
    for invalid in ({"simulations": 999}, {"timeout_seconds": 0}):
        with pytest.raises(ValueError):
            ArenaRuntimeConfig.from_mapping({**saved, **invalid, "rating_strategy": "expected_pt"})


def test_retired_shadow_setting_uses_the_unchanged_first_qualified_path():
    params = {"threshold_percent": 80, "lower_threshold_percent": 10, "simulations": 3000}
    assert ArenaRuntimeConfig.from_mapping({**params, "rating_strategy": "shadow"}) == ArenaRuntimeConfig.from_mapping(params)
    with pytest.raises(ValueError):
        RatingStrategy("shadow", contest_day=DAY, season=57, store=Mock())


@pytest.mark.parametrize("condition", ["tie", "missing", "overlap", "only_third_qualified", "first_qualified"])
def test_pt_after_three_distinguishes_equal_choices_from_missing_evidence(tmp_path, condition):
    original = baseline(1200, 1230, 1250, ties=int(condition == "tie"))
    if condition == "only_third_qualified":
        original = baseline(1420, 1250, 1450)
    if condition == "first_qualified":
        original = baseline(1500, 1980, 1910)
    previews = (125, 125, None if condition == "missing" else 125)
    p = policy(tmp_path, board(previews=previews), "pt_after_three")
    chosen = p.choose(original)
    assert chosen.selected_position == original.selected_position and not p.reorders
    if condition in ("overlap", "only_third_qualified"):
        assert chosen.decision_rule == FULL_READ_PT_RULE and p.summary["reason"] == "maximum"
    else:
        assert chosen is original


def test_pt_after_three_distinguishes_timing_from_the_other_two_modes(tmp_path):
    # Early success: only highest Pt can read on.
    home = board(previews=(140, 130, 90))
    early = baseline(1500)
    assert policy(tmp_path, home, "pt_after_three").choose(early) is early
    assert policy(tmp_path, home).choose(early) is None
    # Full read: both Pt modes compare everyone.
    late = baseline(1300, 1100, 1520)
    assert policy(tmp_path, home).choose(late).selected_position == 0
    assert policy(tmp_path, home, "pt_after_three").choose(late).selected_position == 0


def test_pt_after_three_does_not_claim_unverified_pt_when_both_rules_pick_third(tmp_path):
    # The four full simulations from the recent ten matches all agreed on third.
    original = baseline(16, 609, 1787)
    home = board(total=3602, previews=(153, 127, 98))
    p = policy(tmp_path, home, "pt_after_three")
    assert p.confirm(original, {**home, "total": 3700}) is original
    assert p.summary["reason"] == "preclick_changed"
    assert p.summary["proposed_position"] is None and p.summary["unconfirmed_position"] == 2


@pytest.mark.parametrize("mode", ["expected_pt", "pt_after_three"])
@pytest.mark.parametrize(("previews", "wins"), [
    ((135, 114, 89), (0, 1436, 1882)),
    ((135, 115, 92), (0, 1419, 1791)),
])
def test_highest_pt_selects_the_reported_90_31_even_when_only_third_qualified(tmp_path, mode, previews, wins):
    # Two synthetic inputs reproduce the screenshot, not the original match data.
    p = policy(tmp_path, board(4357, previews=previews), mode)
    old = baseline(*wins)
    assert [r["qualified"] for r in old.estimates] == [False, False, True]
    decision = baseline(*wins, threshold=None) if mode == "expected_pt" else old
    chosen = p.choose(decision)
    assert chosen.selected_position == 1 and chosen.selected_opponent_id == "opponent-1"
    assert p.summary["reason"] == "maximum"
    assert "1 号期望 30.00，2 号期望 90.31，3 号期望 85.52，推荐 2 号" in p.message()
    assert not any(word in p.message() for word in ("门槛", "下限", "达标", "重叠"))


def test_highest_pt_distinguishes_skipped_opponents_from_a_zero_win_rate(tmp_path):
    p = policy(tmp_path, board(previews=(151, 124, 88)))
    assert p.choose(baseline(0, 1960, threshold=None)).selected_position == 1
    assert p.summary["reason"] == "upper_bound_stop"
    assert "1 号期望 40.00" in p.message() and "3 号" not in p.message()


def test_example_uses_point_estimate_even_when_the_loss_range_changes_the_winner(tmp_path):
    p = policy(tmp_path, board())
    original = baseline(1500, 1960, 1980, threshold=None)
    assert original.selected_position == 2 and p.choose(original).selected_position == 0
    assert p.summary["loss_bounds"] == [30, 40]
    assert p.summary["loss_reference"] == 40
    assert p.summary["reason"] == "maximum"
    assert [row["expected_pt"] for row in p.summary["candidates"]] == pytest.approx([123.25, 122.32, 87.52])
    assert p.message().startswith("最高期望，") and p.message().endswith("推荐 1 号")
    assert "当前 3,122 Pt" in p.message() and "败局 +40 Pt（按档估算）" in p.message()


@pytest.mark.parametrize(("wins", "previews", "selected"), [
    ((1000, 1250, 1500), (140, 120, 90), 1),  # 90 Pt tie, higher win rate.
    ((1000, 1000, 1500), (140, 140, 90), 0),  # Same mean and rate, first position.
    ((1000, 1191, 1500), (140, 124, 90), 1),  # 90.022 beats 90, despite overlapping intervals.
])
def test_mean_ranking_breaks_ties_only_within_the_best_group(tmp_path, wins, previews, selected):
    p = policy(tmp_path, board(previews=previews))
    assert p.choose(baseline(*wins, threshold=None)).selected_position == selected


def test_only_an_unknown_loss_uses_the_whole_range(tmp_path):
    p = policy(tmp_path, board(attempts=4))
    original = baseline(1500, 1960, 1980, threshold=None)
    assert p.choose(original) is original and p.summary["reason"] == "unknown_loss_reward"
    assert p.choose(baseline(1800, 1960, 1980, threshold=None)).selected_position == 0
    assert all(row["expected_pt"] is None for row in p.summary["candidates"])


@pytest.mark.parametrize(("total", "reference", "bounds"), [
    (0, 50, [40, 50]), (1999, 50, [40, 50]), (2000, 40, [30, 50]),
    (3999, 40, [30, 40]), (4000, 30, [20, 40]), (4096, 30, [20, 30]),
    (6000, 20, [10, 30]), (6001, 20, [10, 20]),
])
def test_boundary_is_an_uncertainty_not_a_verified_payout(tmp_path, total, reference, bounds):
    p = policy(tmp_path, board(total))
    assert p.model["day_start_total"] == total
    assert p.model["loss_reference"] == reference
    assert p.model["loss_bounds"] == bounds
    assert p.model["loss_source"] == "community"


def save_game(tmp_path, before, actual, *, name="arena-20261214T011100Z-p2-a", outcome="WIN", direct=False):
    store = ArenaChallengeRecordStore(tmp_path)
    store.begin({"capture_id": name, "contest_day": DAY, "season": 57, "capture_rating_points": True,
                 "rating_strategy": {"mode": "expected_pt"}})
    store.note_rating_before(name, before)
    path = store.complete({"contest_day": DAY, "outcome": outcome})
    after = before["total"] + actual
    if direct:
        with patch("agent.arena_winrate.challenge_flow.contest_day_key", return_value=DAY):
            store.note_rating_reward(name, {"total": after, "delta": actual})
    store.complete_return(name, evidence={
        "rating_after": board(after, before["attempts"] - 1, ()), "rating_contest_day": DAY,
    })
    return path


def test_day_start_survives_restart_and_replays_only_prior_settled_results(tmp_path):
    save_game(tmp_path, board(4096), 89, name="arena-20261213T211100Z-p2-a")
    save_game(tmp_path, board(4185, 4), 30, outcome="LOSS", direct=True)
    early = policy(tmp_path, board(4185, 4))
    assert early.model == {"day_start_total": 4096, "loss_bounds": [20, 30], "loss_reference": 30, "loss_source": "community"}
    later = policy(tmp_path, board(4215, 3))
    assert later.model == {"day_start_total": 4096, "loss_bounds": [30, 30], "loss_reference": 30, "loss_source": "same_day_loss"}
    later.choose(baseline(27, 738, 1809))
    assert "当前 4,215 Pt，日初 4,096 Pt，败局 +30 Pt（同日实测）" in later.message()


def test_crossing_a_tier_does_not_replace_the_day_start_with_the_current_total(tmp_path):
    save_game(tmp_path, board(3996), 100)
    p = policy(tmp_path, board(4096, 4))
    assert p.model["day_start_total"] == 3996
    assert p.model["loss_reference"] == 40 and p.model["loss_bounds"] == [20, 40]


@pytest.mark.parametrize(("section", "key", "value"), [
    ("intent", "capture_id", "wrong"), ("intent", "season", 56), ("intent", "contest_day", "2026-12-13"),
    ("result", "contest_day", "2026-12-15"), ("result", "outcome", "UNKNOWN"),
    ("return_verification", "status", "pending"), ("return_verification", "evidence_origin", "replay"),
    ("lifecycle", "state", "RESULT_RECORDED_RETURN_UNVERIFIED"), ("rating_points", "actual", 29),
    ("rating_points", "reason", "conflicting_evidence"),
])
def test_weak_or_conflicting_history_cannot_supply_a_payout(tmp_path, section, key, value):
    path = save_game(tmp_path, board(4100), 30, outcome="LOSS")
    data = json.loads(path.read_bytes())
    data[section][key] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    p = policy(tmp_path, board(4130, 4))
    assert p.model["day_start_total"] is None
    assert p.model["loss_source"] == "range_only" and p.model["loss_reference"] is None
    assert p.model["loss_bounds"] == [20, 50]
    p.choose(baseline(1900))
    assert all(row["expected_pt"] is None for row in p.summary["candidates"])


@pytest.mark.parametrize("problem", ["duplicate", "broken_chain", "different_losses", "outlier"])
def test_conflicts_restore_the_original_rule(tmp_path, problem):
    save_game(tmp_path, board(4100), 30 if problem != "outlier" else 10, outcome="LOSS")
    current = board(4130, 4)
    if problem == "duplicate":
        save_game(tmp_path, board(4100), 30, name="arena-20261214T012100Z-p1-b", outcome="LOSS")
    if problem == "broken_chain":
        current = board(4140, 4)
    if problem == "different_losses":
        save_game(tmp_path, current, 20, name="arena-20261214T012100Z-p1-b", outcome="LOSS")
        current = board(4150, 3)
    if problem == "outlier":
        current = board(4110, 4)
    p = policy(tmp_path, current)
    original = baseline(1500, 1850, 1900, threshold=None)
    assert p.choose(original) is original
    assert p.summary["reason"] in ("loss_conflict", "history_conflict")


@pytest.mark.parametrize("bad", [
    {"total": None}, {"total": -1}, {"total": True}, {"attempts": None}, {"attempts": 0},
    {"win_previews": [151, None, 88]}, {"win_previews": [151, 88]}, {"win_previews": [151, True, 88]},
    {"season_end": "2026/12/14 04:59"}, {"season_end": None}, {"season_end": "2026/02/30 04:59"},
])
def test_missing_points_restore_original_stopping_behavior(tmp_path, bad):
    p = policy(tmp_path, {**board(), **bad})
    original = baseline(1500, 1850, 1900, threshold=None)
    assert p.choose(original) is original
    assert p.summary["reason"] == "missing_board"
    assert not p.reorders and p.confirm(original, None) is original
