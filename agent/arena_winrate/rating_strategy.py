"""Rank all simulated opponents by expected Pt, independently of qualification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping
from datetime import datetime
from fractions import Fraction
from dataclasses import replace

from .config import PT_AFTER_THREE, EXPECTED_PT_STRATEGY
from .decision import (
    EXPECTED_PT_RULE,
    FULL_READ_PT_RULE,
    FAMILYWISE_DECISION_RULE,
    HIGHEST_WIN_RATE_FALLBACK_RULE,
    ArenaDecision,
    wilson_interval,
)

if TYPE_CHECKING:
    from .challenge_flow import ArenaChallengeRecordStore


def _loss_band(total: int) -> int:
    # Community estimate, not a recorded settlement.
    return 50 - 10 * sum(total >= boundary for boundary in (2000, 4000, 6000))


def _loss_model(total: int, attempts: int, history: list[dict]) -> dict[str, Any]:
    """Follow unique prior balances backwards. Never use a future or unrelated result."""
    balance = total
    losses = set()
    remaining = attempts
    while remaining < 5:
        previous = [row for row in history if row["attempts"] == remaining + 1]
        if not previous:
            break
        if len(previous) != 1 or previous[0]["total"] + previous[0]["actual"] != balance:
            return {"reason": "history_conflict"}
        row = previous[0]
        if row["outcome"] == "LOSS":
            losses.add(row["actual"])
        balance = row["total"]
        remaining += 1

    opening = balance if remaining == 5 else None
    # Day-start and immediate-score rules can disagree after crossing a tier.
    # Include the older, ten-point-lower table and both sides of exact boundaries.
    low = _loss_band(total) - 10
    high = _loss_band(max(0, opening - 1)) if opening is not None else 50
    if len(losses) > 1 or any(not low <= loss <= high for loss in losses):
        return {"reason": "loss_conflict", "day_start_total": opening}
    observed = next(iter(losses), None)
    if observed is not None:
        reference = observed
        # Keep the wider comparison after a possible intraday tier change.
        if opening is not None and high == _loss_band(total):
            low = high = observed
    else:
        reference = _loss_band(opening) if opening is not None else None
    return {
        "day_start_total": opening, "loss_reference": reference, "loss_bounds": [low, high],
        "loss_source": "same_day_loss" if observed is not None else "community" if opening is not None else "range_only",
    }


def _valid_board(board: Mapping[str, Any], contest_day: str) -> bool:
    total, attempts = board.get("total"), board.get("attempts")
    previews = board.get("win_previews")
    try:
        end = datetime.strptime(board.get("season_end"), "%Y/%m/%d %H:%M")
    except (TypeError, ValueError):
        return False
    return (
        type(total) is int and total >= 0 and type(attempts) is int and 1 <= attempts <= 5
        and end.date().isoformat() > contest_day
        and isinstance(previews, list) and len(previews) == 3 and all(type(v) is int and v > 0 for v in previews)
    )


def _expected(win: int, rate: float | Fraction, loss: int) -> float | Fraction:
    return loss + rate * (win - loss)


def _compare(decision: ArenaDecision, previews: list[int], model: dict) -> tuple[int | None, str, list[dict]]:
    """Compare the displayed model's unrounded means. Confidence bounds are diagnostic only."""
    losses = model["loss_bounds"]
    reference = model["loss_reference"]
    payouts = (reference,) if reference is not None else losses
    rows = []
    confidence = 1 - (1 - decision.familywise_confidence) / decision.family_size
    estimates = {row["position"]: row for row in decision.estimates}
    rates = {}
    for position, win in enumerate(previews):
        entry = {"position": position, "win_pt": win, "qualified": None, "expected_pt": None, "bounds": None}
        rows.append(entry)
        estimate = estimates.get(position)
        if estimate is None:
            continue
        entry["qualified"] = estimate["qualified"]
        if estimate["ties"] or win <= max(payouts):
            continue
        rates[position] = Fraction(estimate["wins"], estimate["trials"])
        lower, upper = wilson_interval(estimate["wins"], estimate["trials"], confidence)
        if reference is not None:
            entry["expected_pt"] = float(_expected(win, rates[position], reference))
        entry["bounds"] = [[_expected(win, lower, loss), _expected(win, upper, loss)] for loss in losses]

    if min(previews) <= max(payouts):
        return None, "invalid_reward", rows
    if len(rates) != len(estimates) or not rates:
        return None, "unknown_tie_reward", rows

    unread = [win for position, win in enumerate(previews) if position not in estimates]
    # Without a payout estimate the mean is linear in the common loss payout.
    # Only use the range when no point estimate exists.
    winners = set()
    need_more = False
    for loss in payouts:
        score, _, neg_position = max(
            (_expected(previews[pos], rate, loss), rate, -pos) for pos, rate in rates.items()
        )
        if unread and score <= max(unread):
            # A perfect record against an unread opponent could still tie or beat this score.
            need_more = True
        winners.add(-neg_position)
    best = winners.pop() if len(winners) == 1 else None
    if need_more:
        return best, "need_more", rows
    if best is None:
        return None, "unknown_loss_reward", rows
    return best, "upper_bound_stop" if unread else "maximum", rows


class RatingStrategy:
    """Compare expected Pt only when the user opts into this selection rule."""

    def __init__(self, mode: str, *, contest_day: str, season: int, store: ArenaChallengeRecordStore):
        if mode not in (EXPECTED_PT_STRATEGY, PT_AFTER_THREE):
            raise ValueError("unsupported Pt selection mode")
        self.mode = mode
        self.after_three = mode == PT_AFTER_THREE
        self.contest_day = contest_day
        self.season = season
        self.store = store
        self.board: dict | None = None
        self.model: dict = {"reason": "missing_board"}
        self.summary: dict = {}
        self._baseline: ArenaDecision | None = None
        self._best_known: int | None = None

    def reset_comparison(self) -> None:
        """Keep the observed board and loss model, discard estimates from the previous engine."""
        self.summary = {}
        self._baseline = self._best_known = None

    @staticmethod
    def should_compare_three(decision: ArenaDecision) -> bool:
        # An in-flight read of the third team does not supply a third estimate.
        # Once all three were needed, even a qualifying third competes with both others.
        rows = decision.estimates
        return (
            decision.decision_rule in (FAMILYWISE_DECISION_RULE, HIGHEST_WIN_RATE_FALLBACK_RULE)
            and tuple(row["position"] for row in rows) == (0, 1, 2)
            and rows[0]["qualified"] is False and rows[1]["qualified"] is False
        )

    def observe(self, board: Mapping[str, Any]) -> None:
        if self.board is not None:
            return
        self.board = dict(board)
        if not _valid_board(self.board, self.contest_day):
            return
        self.board["win_previews"] = list(board["win_previews"])
        try:
            history = (
                self.store.rating_history(self.contest_day, self.season, board["season_end"])
                if board["attempts"] < 5 else []
            )
        except OSError:
            self.model = {"reason": "history_unavailable"}
            return
        self.model = _loss_model(board["total"], board["attempts"], history)

    def choose(self, original: ArenaDecision) -> ArenaDecision | None:
        """Return None only when the enabled policy needs another opponent."""
        if self.after_three and not self.should_compare_three(original):
            return original
        reason = self.model.get("reason")
        proposed, rows = None, []
        if not reason:
            proposed, reason, rows = _compare(original, self.board["win_previews"], self.model)
        self._best_known = proposed
        if reason == "need_more":
            proposed = None
        self.summary = {
            "mode": self.mode, "before": self.board, **self.model,
            "baseline_position": original.selected_position, "baseline_rule": original.decision_rule,
            "proposed_position": proposed, "reason": reason, "candidates": rows,
        }
        self._baseline = original
        if proposed is None and not self.after_three and len(original.estimates) < 3:
            # Without usable Pt the fallback is the best simulated win rate across all three.
            return None
        if proposed is None:
            return original
        return self._select(original, proposed)

    def _select(self, original: ArenaDecision, proposed: int) -> ArenaDecision:
        selected = next(row for row in original.estimates if row["position"] == proposed)
        return replace(original, selected_position=proposed, selected_opponent_id=selected["opponent_id"],
                       decision_rule=FULL_READ_PT_RULE if self.after_three else EXPECTED_PT_RULE)

    def optional_failure(self, reason: str) -> ArenaDecision | None:
        """Keep the best available evidence if a supplemental comparison fails."""
        if self._baseline is None or self.summary.get("reason") != "need_more":
            return None
        self.summary["reason"] = reason
        if len(self._baseline.estimates) > 1 and self._best_known is not None:
            self.summary["proposed_position"] = self._best_known
            return self._select(self._baseline, self._best_known)
        return self._baseline

    @property
    def reorders(self) -> bool:
        proposed = self.summary.get("proposed_position")
        return proposed is not None and proposed != self.summary["baseline_position"]

    @property
    def needs_preclick(self) -> bool:
        return self.after_three or self.reorders

    def confirm(self, decision: ArenaDecision, current: Mapping[str, Any] | None) -> ArenaDecision:
        """Withdraw only the Pt override when the guard cannot confirm its inputs."""
        if self.after_three and not self.summary:
            # The existing main-page check supplies the first board for this mode.
            decision = self.choose(decision) or decision
        if self._baseline is not None and self.summary.get("proposed_position") is not None and current != self.board:
            self.summary["unconfirmed_position"] = self.summary["proposed_position"]
            self.summary.update(proposed_position=None, reason="preclick_changed")
            return self._baseline
        return decision

    def message(self) -> str:
        summary = self.summary
        total = (self.board or {}).get("total")
        parts = ["快速期望", "已算满三人"] if self.after_three else ["最高期望"]
        if type(total) is int:
            parts.append(f"当前 {total:,} Pt")
        opening = summary.get("day_start_total")
        if opening is not None:
            parts.append(f"日初 {opening:,} Pt")
        loss = summary.get("loss_reference")
        if loss is not None:
            source = "同日实测" if summary["loss_source"] == "same_day_loss" else "按档估算"
            parts.append(f"败局 +{loss} Pt（{source}）")
        elif summary.get("loss_bounds"):
            low, high = summary["loss_bounds"]
            parts.append(f"日初未知，败局按 {low}～{high} Pt 比较")
        for row in summary["candidates"]:
            if row["expected_pt"] is not None:
                parts.append(f"{row['position'] + 1} 号期望 {row['expected_pt']:.2f}")
        if summary["proposed_position"] is not None:
            if summary["reason"] in ("additional_read_failed", "additional_simulation_failed"):
                parts.append("第三队未算完，仅比较前两队")
            parts.append(f"推荐 {summary['proposed_position'] + 1} 号")
        else:
            reason = {
                "need_more": "仍有对手未模拟", "unknown_loss_reward": "败局积分未知，无法确定最高期望",
                "unknown_tie_reward": "平局收益未知", "loss_conflict": "败局收益有冲突",
                "history_conflict": "累计分记录不一致",
                "preclick_changed": "选择前未能复核积分",
                "additional_read_failed": "额外读队未完成",
                "additional_simulation_failed": "额外模拟未完成",
            }.get(summary["reason"], "积分证据不足")
            fallback = "沿用原选择" if self.after_three else "按已模拟的最高胜率选择"
            parts.append(f"{reason}，{fallback}")
        return "，".join(parts)
