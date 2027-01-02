"""Member navigation component; no imports from the Maa facade."""

from __future__ import annotations

import re
import json
from typing import Any, NoReturn, Protocol
from datetime import datetime
from collections import Counter
from dataclasses import asdict
from collections.abc import Callable, Sequence

from agent.arena_winrate import (
    TeamTarget,
    MemberSlotState,
    ArenaReaderError,
    MemberSlotMetrics,
    stage_member_cap,
    infer_parameter_label_boxes,
)
from agent.arena_winrate import grade as grade_rules
from agent.arena_winrate.recovery import ARENA_LOADING_TEXT, error_retry_box
from agent.live_decision.simd_ocr import without_vulkan_cold_wait
from agent.arena_winrate._reader_io import read_navigation_ocr
from agent.arena_winrate.cancellation import ArenaTaskCancelled, ArenaReadSuperseded
from agent.arena_winrate._reader_errors import ArenaSessionInvalid
from agent.arena_winrate._reader_visual import _box, _text, _support_bonus_dialog_headings
from agent.arena_winrate._arena_page_flow import PageRecoveryState, SupportBonusToggle, member_detail_ocr_visible
from agent.arena_winrate._reader_evidence import _DetailIdentityProof
from agent.arena_winrate._preparation_page import preparation_start
from agent.arena_winrate._member_read_session import (
    MemberDetailRecovery,
    record_member_diagnostic,
    member_detail_recovery_state,
    consume_member_detail_recovery,
)
from agent.arena_winrate._reader_communication import _has_blocking_text, confirm_reader_page

_SUPPORT_FIRST_FRAME_SECONDS = 0.15


class MemberNavigationReaderPort(Protocol):
    """Only the state and callbacks needed by this responsibility."""

    def _add_timing(self, name: str, elapsed: float) -> None: ...
    def _assert_member_detail(self, timeout_seconds: float = ..., *, stage_number: int | None = ...) -> None: ...
    def _assert_support_bonus_closed(
        self, *, confirmed_bonus: float | None = ..., info_box: tuple[int, int, int, int] | None = ...,
    ) -> None: ...
    def _back(self, *, image: Any = ...) -> None: ...
    def _capture(self) -> Any: ...

    _card_stage_plan: Any

    def _check_cancelled(self) -> None: ...
    def _click(self, box: tuple[int, int, int, int], *, settle_seconds: float = ...) -> None: ...

    _detail_failure_frames: Any

    def _detail_identity_proof_matches(
        self, key: tuple[int, int], expected_card_id: int | None, source_card_box: tuple[int, int, int, int] | None
    ) -> bool: ...

    _detail_identity_proofs: Any

    def _full_ocr_text(self, image: Any, *, spatial_reading_order: bool = ...) -> str: ...

    _grade: Any
    _has_support_bonus_heading: Any

    def _increment(self, name: str) -> None: ...

    _last_detail_failure_location: Any

    def _long_press(self, box: tuple[int, int, int, int]) -> None: ...

    _matching_ocr_items: Any
    _member_boxes: Any
    _member_failure_frames: Any
    _member_metric_baseline: Any

    def _member_recovery_page_matches(self, items: Sequence[Any], stage_number: int, detail: dict[str, Any]) -> bool: ...

    _member_slot_observations: Any

    def _note_confirmed_detail_name(self, card_id: int) -> None: ...
    def _ocr(self, image: Any, expected: str, *, roi: tuple[int, int, int, int] | None = ..., only_rec: bool = ..., accept: Callable[[Sequence[Any]], bool] | None = ...) -> list[Any]: ...

    _pending_stage_preview: Any
    _page_recovery_state: PageRecoveryState

    def _read_enhanced_numeric_roi(self, image: Any, roi: tuple[int, int, int, int]) -> tuple[int | None, tuple[str, ...]]: ...
    def _read_member_recovery_page(self, image: Any = ...) -> tuple[Any, Sequence[Any]]: ...
    def _record_duration_sample(self, name: str, elapsed: float) -> None: ...
    def _save_failure_evidence(self, diagnostic: dict[str, Any], error: str, *, event: str) -> None: ...
    def _reset_member_card_state(self) -> None: ...
    def _retry_transient_communication_items(self, items: Sequence[Any]) -> bool: ...

    _runtime_counts: Any
    _runtime_duration_samples: Any
    _runtime_timing_seconds: Any

    def _same_proven_skill_card_title(self, first: str, second: str, card_id: int) -> bool: ...
    def _sleep(self, seconds: float) -> None: ...

    _spatial_ocr_rows: Any
    _support_bonus_from_overlay: Any
    _support_bonus_retried_teams: Any
    _support_first_frame_at: float | None

    def _team_stage_total_anchors(self, target: TeamTarget, image: Any) -> tuple[tuple[int, int, int, int], ...]: ...
    _own_preparation_start: datetime | None
    def _wait_for_stage_member_list(self, expected_total_counts: tuple[int, ...], timeout_seconds: float = ...,
                                    *, preparation_start: datetime | None = ...) -> None: ...
    def close_member(
        self, target: TeamTarget, stage_number: int, *, recovery_image: Any = ..., recovery_detail: dict[str, Any] | None = ...
    ) -> None: ...

    season: Any


class MemberNavigationReader:
    """Member navigation with live, reader-owned state."""

    def __init__(self, port: MemberNavigationReaderPort, *, classify_member_slot: Any, logger: Any, clock: Any) -> None:
        self.port = port
        self.classify_member_slot = classify_member_slot
        self.logger = logger
        self.clock = clock

    def member_slots(self, target: TeamTarget, stage_number: int) -> Sequence[int]:
        preview = getattr(self.port, "_pending_stage_preview", None)
        self.port._pending_stage_preview = None
        if preview is not None and preview[:2] == (target, stage_number):
            self.port._check_cancelled()
            _, _, image, captured_at, totals = preview
            self.port._increment("stage_preview_observation_reuses")
        else:
            image = self.port._capture()
            captured_at = self.clock.perf_counter()
            totals = self.port._team_stage_total_anchors(target, image)
        if self.port._grade is None:
            raise ArenaReaderError("arena_grade_missing", "contest Grade was not read from the arena main screen")
        slot_cap = stage_member_cap(self.port._grade, stage_number)
        key = (target.team_id, stage_number)
        self.port._member_boxes.pop(key, None)
        self.port._member_slot_observations.pop(key, None)
        observations, uncertain = self._observe_stage_slots(target, stage_number, image, totals, slot_cap)
        if uncertain and all(
            state is MemberSlotState.EMPTY for slot, (state, _, _) in observations.items() if slot > slot_cap
        ):
            # No member has been opened. Give a fading row one local sample,
            # never mixing a portrait or a click box from two different frames.
            remaining = 0.08 - (self.clock.perf_counter() - captured_at)
            if remaining > 0:
                self.port._sleep(remaining)
            fresh = self.port._capture()
            captured = self.clock.perf_counter()
            self.port._increment("member_slot_resamples")
            anchors = self._resample_preview_anchors(target, image, fresh, totals)
            reason = "stage preview not confirmed on the fresh frame"
            failed = min(uncertain)
            if anchors is not None:
                updated, unresolved = self._observe_stage_slots(target, stage_number, fresh, anchors, slot_cap)
                changed = {
                    slot for slot, (state, _, _) in observations.items()
                    if slot <= slot_cap and slot not in uncertain and updated[slot][0] is not state
                }
                if not changed and not unresolved:
                    self.port._check_cancelled()
                    image, totals, observations = fresh, anchors, updated
                    reason = ""
                else:
                    failed = min(changed or unresolved)
                    reason = "confirmed slot changed" if changed else "neither an explicit black blank nor a confirmed portrait"
            if reason:
                self._raise_member_slot_failure(
                    target, stage_number, image, totals, observations, slot_cap,
                    ArenaReaderError("member_slot_ambiguous",
                                     f"{target.team_id}/stage-{stage_number}/slot-{failed} after resample: {reason}"),
                    slot=failed, box=observations[failed][2], resample=(captured_at, captured, fresh),
                )
        occupied: dict[int, tuple[int, int, int, int]] = {}
        for slot, (state, metrics, box) in observations.items():
            if slot > slot_cap:
                if state is MemberSlotState.OCCUPIED:
                    self._raise_member_slot_failure(
                        target, stage_number, image, totals, observations, slot_cap,
                        ArenaReaderError(
                            "member_slot_outside_grade_cap_occupied",
                            f"{target.team_id}/stage-{stage_number}/slot-{slot} is occupied "
                            f"outside Grade {self.port._grade} cap {slot_cap}: {metrics}",
                        ),
                        slot=slot, box=box,
                    )
                if state is MemberSlotState.AMBIGUOUS:
                    self._raise_member_slot_failure(
                        target, stage_number, image, totals, observations, slot_cap,
                        ArenaReaderError(
                            "member_slot_outside_grade_cap_ambiguous",
                            f"{target.team_id}/stage-{stage_number}/slot-{slot} is not proven empty "
                            f"outside Grade {self.port._grade} cap {slot_cap}: {metrics}",
                        ),
                        slot=slot, box=box,
                    )
                continue
            if state is MemberSlotState.OCCUPIED:
                occupied[slot] = box
            elif state is MemberSlotState.AMBIGUOUS:
                self._raise_member_slot_failure(
                    target, stage_number, image, totals, observations, slot_cap,
                    ArenaReaderError(
                        "member_slot_ambiguous",
                        f"{target.team_id}/stage-{stage_number}/slot-{slot} is neither an explicit black blank nor a confirmed portrait: {metrics}",
                    ),
                    slot=slot, box=box,
                )
        if not occupied:
            self._raise_member_slot_failure(
                target, stage_number, image, totals, observations, slot_cap,
                ArenaReaderError(
                    "member_count_mismatch",
                    f"{target.team_id}/stage-{stage_number} has no occupied member within Grade {self.port._grade} cap {slot_cap}",
                ),
            )
        self.port._member_boxes[key] = occupied
        self.port._member_slot_observations[key] = observations
        if uncertain:
            self.port._increment("member_slot_resample_recoveries")
        return tuple(occupied)

    def _observe_stage_slots(self, target, stage_number, image, totals, slot_cap):
        boxes = grade_rules.stage_member_slot_boxes(
            image.shape, totals[stage_number - 1], own_team=target.is_own_team,
        )
        observations = {}
        uncertain = set()
        for slot, box in enumerate(boxes, start=1):
            x, y, width, height = box
            crop = image[y:y + height, x:x + width]
            if crop.shape[:2] != (height, width):
                self._raise_member_slot_failure(
                    target, stage_number, image, totals, observations, slot_cap,
                    ArenaReaderError("member_slot_roi_invalid", f"member slot exceeds frame: {box}"),
                    slot=slot, box=box,
                )
            state, metrics = self.classify_member_slot(crop)
            observations[slot] = (state, metrics, box)
            if slot <= slot_cap and (
                state is MemberSlotState.AMBIGUOUS
                or (state is MemberSlotState.EMPTY and grade_rules.possible_fading_portrait(crop, metrics))
            ):
                uncertain.add(slot)
        return observations, uncertain

    def _resample_preview_anchors(self, target, original, image, previous):
        if image.shape != original.shape:
            return None

        def aligned_anchors(rows):
            # The fast and fallback readers must satisfy the same layout.
            if not self._is_preview(rows, target):
                return None
            try:
                anchors = grade_rules.team_stage_total_anchors(
                    tuple(map(_box, self.port._matching_ocr_items(rows, r"^総合力$"))),
                    own_team=target.is_own_team,
                )
            except (ArenaReaderError, ValueError):
                return None
            # The last row moves up by as much as 16 px during fade-in.
            if any(abs(x - ax) > w / 2 or abs(y - ay) > h
                   for (x, y, w, h), (ax, ay, _, _) in zip(previous, anchors, strict=True)):
                return None
            return anchors

        items = read_navigation_ocr(
            getattr(self.port, "context", None), self.port._ocr, image,
            lambda rows: error_retry_box(rows) is not None or aligned_anchors(rows) is not None,
        )
        if (
            self.port._retry_transient_communication_items(items)
            or _has_blocking_text(items) or _support_bonus_dialog_headings(image, items)
            or self.port._matching_ocr_items(items, r"^閉じる$")
            or (not target.is_own_team and grade_rules.opponent_header_changed(original, image, previous[0]))
        ):
            return None
        anchors = aligned_anchors(items)
        if anchors and target.is_own_team and getattr(self.port, "_own_preparation_start", None) is not None:
            # Keep the season and time checks, reusing this frame's OCR.
            return self.port._team_stage_total_anchors(target, image)
        return anchors

    def _raise_member_slot_failure(
        self, target: TeamTarget, stage_number: int, image: Any,
        totals: Sequence[tuple[int, int, int, int]],
        observations: dict[int, tuple[MemberSlotState, MemberSlotMetrics, tuple[int, int, int, int]]],
        slot_cap: int, error: ArenaReaderError, *,
        slot: int | None = None, box: tuple[int, int, int, int] | None = None,
        resample: tuple[float, float, Any] | None = None,
    ) -> NoReturn:
        """Keep the rejected preview before recovery; never acquire another frame."""
        try:
            diagnostic = {
                "started": resample[0] if resample else self.clock.perf_counter(), "source": image,
                "frames": [(resample[1], resample[2])] if resample else [], "actions": [],
                "position": {
                    "team_id": target.team_id, "opponent_position": target.opponent_position,
                    "stage_number": stage_number, "member_slot": slot,
                    "phase": "member_slots", "kind": "member_slot",
                },
                "member_slot_observation": {
                    "frame_role": "stage_preview_before_recovery", "frame_shape": list(image.shape),
                    "grade": self.port._grade, "slot_cap": slot_cap,
                    "selected_total_anchor": list(totals[stage_number - 1]),
                    "team_total_anchors": [list(anchor) for anchor in totals],
                    "failed_slot": slot, "failed_box": list(box) if box is not None else None,
                    "slots": [
                        {"slot": number, "state": state.value, "box": list(slot_box), "metrics": asdict(metrics)}
                        for number, (state, metrics, slot_box) in observations.items()
                    ],
                    "metric_thresholds": {
                        name: getattr(grade_rules, name)
                        for name in (
                            "MEMBER_SLOT_MIN_GRAY_STDDEV", "MEMBER_SLOT_MIN_EDGE_DENSITY",
                            "EMPTY_SLOT_MAX_INNER_GRAY_MEAN", "EMPTY_SLOT_MIN_DARK_PIXEL_RATIO",
                            "EMPTY_PLACEHOLDER_MAX_INNER_GRAY_MEAN", "EMPTY_PLACEHOLDER_MAX_GRAY_STDDEV",
                            "EMPTY_PLACEHOLDER_MAX_EDGE_DENSITY",
                        )
                    },
                },
            }
            self.port._save_failure_evidence(diagnostic, str(error), event="arena_reader_failure")
        except Exception as diagnostic_error:
            self.logger.warning(json.dumps({
                "event": "arena_member_slot_evidence_save_failed", "error": str(error),
                "diagnostic_error": str(diagnostic_error),
            }, ensure_ascii=False))
        raise error

    def open_member(self, target: TeamTarget, stage_number: int, slot: int) -> None:
        self.port._last_detail_failure_location = None
        self.port._support_first_frame_at = None
        boxes = self.port._member_boxes.get((target.team_id, stage_number), {})
        box = boxes.get(slot)
        if box is None:
            raise ArenaReaderError("member_slot_missing", f"member slot {slot} has no recognized card")
        self.port._reset_member_card_state()
        self.port._card_stage_plan = self.port.season.stages[stage_number - 1].plan
        self.port._member_metric_baseline = (
            dict(self.port._runtime_timing_seconds),
            dict(self.port._runtime_counts),
            {key: len(values) for key, values in self.port._runtime_duration_samples.items()},
        )
        detail_options = {"stage_number": stage_number} if getattr(self.port, "_own_preparation_start", None) is not None else {}
        self.port._long_press(box)
        released_at = self.clock.perf_counter()
        try:
            self.port._assert_member_detail(**detail_options)
        except ArenaSessionInvalid:
            raise
        except ArenaReaderError as error:
            if error.code != "member_detail_anchor_missing":
                raise
            # A long-press may occasionally be dropped.  Retry it once only
            # while the complete team-preview anchors prove that the first
            # action did not navigate anywhere; never repeat on an ambiguous
            # or partially transitioned screen.
            self.port._sleep(0.5)
            image, items = self.port._read_member_recovery_page()
            if self._same_member_page(items, stage_number, require_stage=True):
                if len(self.port._ocr(image, r"^総合力$")) == 1:
                    return
                raise
            if not self._is_preview(items, target):
                raise
            self.port._team_stage_total_anchors(target, image)
            self.port._long_press(box)
            released_at = self.clock.perf_counter()
            self.port._assert_member_detail(**detail_options)
        self.port._support_first_frame_at = released_at + _SUPPORT_FIRST_FRAME_SECONDS

    @without_vulkan_cold_wait()
    def read_support_bonus(self, target: TeamTarget) -> float:
        # The member anchors can be readable before the info button is live.
        # Count both anchor queries and gallery setup before the fresh
        # capture. Never delay members that do not need this panel.
        start = getattr(self.port, "_support_first_frame_at", None)
        self.port._support_first_frame_at = None
        if start is not None:
            remaining = start - self.clock.perf_counter()
            if remaining > 0:
                self.port._sleep(remaining)
        image = self.port._capture()
        info_box = self._support_info_box(image)
        self._toggle_support_bonus(info_box, "opening")
        started = self.clock.perf_counter()
        deadline = self.clock.monotonic() + 2.0
        value: float | None = None
        last_text = ""
        last_close_count = 0
        recent_member_frames: list[bool] = []

        def read_overlay(*, reuse_close_label: bool = False) -> float | None:
            nonlocal last_text, last_close_count
            overlay = self.port._capture()
            def accept(rows):
                text = "\n".join(_text(row) for row in rows)
                closes = len(self.port._matching_ocr_items(rows, r"^閉じる$"))
                return (
                    error_retry_box(rows) is not None
                    or self.port._support_bonus_from_overlay(text, close_count=closes) is not None
                )

            items = read_navigation_ocr(getattr(self.port, "context", None), self.port._ocr, overlay, accept)
            try:
                last_text = self.port._full_ocr_text(overlay)
            except ArenaReaderError:
                last_text = ""
            # Preserve the original normal two-query cadence. Recovery reuses
            # the full frame so its three-read allowance stays three OCR calls.
            last_close_count = len(
                self.port._matching_ocr_items(items, r"^閉じる$") if reuse_close_label else self.port._ocr(overlay, r"^閉じる$")
            )
            communication_dialog = self.port._retry_transient_communication_items(items)
            recent_member_frames.append(
                bool(self.port._matching_ocr_items(items, r"^体力$"))
                and bool(self.port._matching_ocr_items(items, r"^総合力$"))
                and not self.port._has_support_bonus_heading(last_text)
                and last_close_count == 0
                and not communication_dialog
            )
            del recent_member_frames[:-2]
            self.port._increment("support_bonus_overlay_reads")
            result = self.port._support_bonus_from_overlay(last_text, close_count=last_close_count)
            return None if communication_dialog else result

        while self.clock.monotonic() < deadline:
            value = read_overlay()
            if value is not None:
                break
            self.port._sleep(0.08)
        self.port._add_timing("support_bonus_open_wait", self.clock.perf_counter() - started)
        # A slow OCR call can consume the original deadline on an animation
        # frame. Observe fresh captures before deciding to click or abort.
        if value is None and (self.port._has_support_bonus_heading(last_text) or any(recent_member_frames)):
            transition_deadline = self.clock.monotonic() + 8.0
            for _ in range(3):
                if self.clock.monotonic() >= transition_deadline:
                    break
                value = read_overlay(reuse_close_label=True)
                self.port._increment("support_bonus_transition_reads")
                if value is not None or recent_member_frames == [True, True]:
                    break
                self.port._sleep(0.12)
        retries = getattr(self.port, "_support_bonus_retried_teams", None)
        if retries is None:
            retries = set()
            self.port._support_bonus_retried_teams = retries
        if value is None and recent_member_frames == [True, True] and target.team_id not in retries:
            # This allowance belongs to the reader/backend, not member state;
            # a whole-provider retry cannot rearm it for the same team.
            retries.add(target.team_id)
            recovery_started = self.clock.perf_counter()
            recovery_deadline = self.clock.monotonic() + 8.0
            self.port._increment("support_bonus_open_retries")
            self._toggle_support_bonus(info_box, "opening")
            # A retry reuses one OCR per frame. Both recorded dropped closes
            # still had a moving but readable panel at +0.27 s, settled by
            # +0.50 s. Keep the immediate probe and time only its next capture.
            panel_ready_at = self.clock.perf_counter() + 0.50
            reads = 0
            while reads < 3 and self.clock.monotonic() < recovery_deadline:
                reads += 1
                value = read_overlay(reuse_close_label=True)
                if value is not None:
                    break
                if reads < 3:
                    delay = max(0.08, panel_ready_at - self.clock.perf_counter())
                    if self.clock.monotonic() + delay >= recovery_deadline:
                        break
                    self.port._sleep(delay)
            elapsed = self.clock.perf_counter() - recovery_started
            self.port._record_duration_sample("support_bonus_recovery", elapsed)
            self.logger.info(
                json.dumps(
                    {
                        "event": "arena_reader_recovery",
                        "team_id": target.team_id,
                        "action": "support_bonus_reclick",
                        "succeeded": value is not None,
                        "extra_ocr": reads,
                        "extra_clicks": 1,
                        "wall_seconds": round(elapsed, 6),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        if value is None:
            if recent_member_frames == [True, True]:
                # The ordinary dropped-open path already exhausted its
                # unchanged-member proof and retry allowance. Only an actual
                # interruption leaves an unobserved opening for cleanup.
                self.port._page_recovery_state.support_bonus_toggle = None
            bonuses = re.findall(
                r"(?<![0-9])\+([0-9]+(?:\.[0-9]+)?)%",
                last_text,
            )
            cleanup = "not attempted: overlay identity unproven"
            if self.port._has_support_bonus_heading(last_text) and last_close_count <= 1:
                try:
                    self._toggle_support_bonus(info_box, "closing")
                    self.port._assert_support_bonus_closed()
                    cleanup = "closed and member page confirmed"
                except ArenaSessionInvalid:
                    raise
                except ArenaReaderError as error:
                    cleanup = f"member return unconfirmed: {error}"
            raise ArenaReaderError(
                "support_bonus_missing",
                "support overlay did not reach one same-frame semantic decision: "
                f"bonuses={bonuses!r}, close_count={last_close_count}; cleanup={cleanup}",
            )
        # The same info icon is the stable toggle on both own and opponent
        # member pages.  OCR's visible 閉じる label belongs to overlay content
        # and is not a reliable hit target across these two layouts.
        self._toggle_support_bonus(info_box, "closing")
        self.port._assert_support_bonus_closed(confirmed_bonus=value, info_box=info_box)
        return value

    @staticmethod
    def _support_info_box(image: Any) -> tuple[int, int, int, int]:
        height, width = image.shape[:2]
        return int(width * 0.955), int(height * 0.022), 1, 1

    def _support_sheet_heading(
        self, image: Any, items: Sequence[Any], text: str, closes: Sequence[Any], confirmed_bonus: float,
    ) -> tuple[int, int] | None:
        """Require the original value between one dialog heading and its footer."""
        try:
            if len(closes) != 1 or self.port._support_bonus_from_overlay(text, close_count=1) != confirmed_bonus:
                return None
            headings = _support_bonus_dialog_headings(image, items)
            values = self.port._matching_ocr_items(items, r"^\s*\+[0-9]+(?:\.[0-9]+)?%\s*$")
            if len(headings) != 1 or len(values) != 1:
                return None
            height, width = image.shape[:2]
            title, value, close = map(_box, (headings[0], values[0], closes[0]))
            if close[1] < height * 0.7:
                return None
            bottom = 0
            for x, y, w, h in (title, value, close):
                if not (0 <= x < x + w <= width and bottom <= y < y + h <= height):
                    return None
                bottom = y + h
            return title[1], title[1] + title[3]
        except (ArenaReaderError, TypeError, ValueError, OverflowError):
            return None

    def _toggle_support_bonus(
        self, box: tuple[int, int, int, int], direction: str, *, deadline: float | None = None,
    ) -> SupportBonusToggle:
        # The existing completed-action counter distinguishes cancellation at
        # _click's pre-dispatch guard from its post-dispatch guard. No input or
        # cancellation boundary is deferred to finish the transition.
        self.port._check_cancelled()
        state = self.port._page_recovery_state
        previous = state.support_bonus_toggle
        toggle = SupportBonusToggle(direction, recovery_deadline=deadline)
        before = self.port._runtime_counts.get("click_actions", 0)
        state.support_bonus_toggle = toggle
        try:
            self.port._click(box, settle_seconds=0)
        except (ArenaTaskCancelled, ArenaReadSuperseded):
            if self.port._runtime_counts.get("click_actions", 0) == before:
                state.support_bonus_toggle = previous
            raise
        return toggle

    @without_vulkan_cold_wait()
    def _assert_support_bonus_closed(
        self, *, confirmed_bonus: float | None = None, info_box: tuple[int, int, int, int] | None = None,
    ) -> None:
        state = self.port._page_recovery_state
        toggle = state.support_bonus_toggle
        if toggle is None:
            toggle = SupportBonusToggle("closing")
            state.support_bonus_toggle = toggle
        if toggle.recovery_deadline is None:
            toggle.recovery_deadline = self.clock.monotonic() + 8.0
        # Only this uninterrupted, confirmed member read can retry. A new
        # member attempt gets its own allowance. Cleanup never inherits it.
        headings: list[tuple[int, int]] = []
        retried = False
        while toggle.recovery_reads < 3:
            if self.clock.monotonic() >= toggle.recovery_deadline:
                break
            toggle.recovery_reads += 1
            image = self.port._capture()
            items = read_navigation_ocr(
                getattr(self.port, "context", None), self.port._ocr, image,
                lambda rows: error_retry_box(rows) is not None or member_detail_ocr_visible(rows),
            )
            if self.clock.monotonic() >= toggle.recovery_deadline:
                break
            text = "\n".join(_text(item) for item in items)
            communication = self.port._retry_transient_communication_items(items)
            if self.clock.monotonic() >= toggle.recovery_deadline:
                break
            blocked = communication or _has_blocking_text(items)
            closes = self.port._matching_ocr_items(items, r"^\s*閉じる\s*$")
            if (
                not blocked
                and not self.port._matching_ocr_items(items, r"^\s*サポートボーナス\s*$")
                and not closes
                and self.port._matching_ocr_items(items, r"^体力$")
                and self.port._matching_ocr_items(items, r"^総合力$")
                and (not retried or (
                    member_detail_ocr_visible(items)
                    and not self.port._matching_ocr_items(items, r"^\s*\+[0-9]+(?:\.[0-9]+)?%\s*$")
                ))
            ):
                self.port._page_recovery_state.support_bonus_toggle = None
                confirm_reader_page(self.port._page_recovery_state, image, items)
                if retried:
                    self.port._increment("support_bonus_close_retry_recoveries")
                return
            if (
                not retried and not blocked and toggle.direction == "closing" and confirmed_bonus is not None
                and info_box is not None and info_box == self._support_info_box(image)
            ):
                heading = self._support_sheet_heading(image, items, text, closes, confirmed_bonus)
                if heading is not None:
                    headings.append(heading)
            if toggle.recovery_reads == 3:
                # A readable sheet sliding away must not be toggled back open.
                if retried or info_box is None or len(headings) != 3:
                    break
                if max(top for top, _ in headings) >= min(bottom for _, bottom in headings):
                    break
                self.port._check_cancelled()
                if self.clock.monotonic() + 0.12 >= toggle.recovery_deadline or state.support_bonus_toggle is not toggle:
                    break
                # The new close owns its three verification frames, sharing
                # the original deadline. Cleanup may finish them, never retry.
                retried = True
                toggle = self._toggle_support_bonus(info_box, "closing", deadline=toggle.recovery_deadline)
                self.port._increment("support_bonus_close_retries")
            if toggle.recovery_reads < 3 and self.clock.monotonic() + 0.12 < toggle.recovery_deadline:
                self.port._sleep(0.12)
            else:
                break
        raise ArenaReaderError(
            "support_bonus_close_unconfirmed",
            "support overlay did not disappear before returning to the member page",
        )

    def read_params(self, target: TeamTarget, stage_number: int, slot: int) -> Sequence[int]:
        del target, stage_number, slot
        failure = "parameter OCR did not run"
        previous_values: tuple[int, ...] | None = None
        for attempt in range(4):
            image = self.port._capture()
            height, width = image.shape[:2]
            def parameter_labels(rows):
                label_items: dict[str, list[Any]] = {}
                for item in rows:
                    label = _text(item)
                    if label in {"ボーカル", "ダンス", "ビジュアル", "体力"}:
                        label_items.setdefault(label, []).append(item)
                if any(len(items) != 1 for items in label_items.values()):
                    return (), "parameter labels were duplicated"
                try:
                    return infer_parameter_label_boxes(
                        {label: _box(items[0]) for label, items in label_items.items()},
                        frame_height=height,
                    ), ""
                except ValueError as error:
                    return (), f"parameter labels yielded {sorted(label_items)!r}: {error}"

            observations = self.port._ocr(
                image, r".+", roi=(0, 0, width, int(height * 0.25)),
                accept=lambda rows: bool(parameter_labels(rows)[0]),
            )
            label_boxes, failure = parameter_labels(observations)
            if label_boxes:
                values: list[int] = []
                failure = ""
                for label, label_box in zip(
                    ("ボーカル", "ダンス", "ビジュアル", "体力"),
                    label_boxes,
                    strict=True,
                ):
                    candidates = sorted(
                        (
                            item
                            for item in observations
                            if re.fullmatch(r"[0-9]{1,6}", _text(item))
                            and int(width * 0.55) <= _box(item)[0] < int(width * 0.68)
                            and label_box[1] + label_box[3] - 6 <= _box(item)[1] <= label_box[1] + label_box[3] + int(height * 0.04)
                        ),
                        key=lambda item: (_box(item)[0], _box(item)[1]),
                    )
                    if not candidates:
                        value_roi = (
                            int(width * 0.55),
                            max(0, label_box[1] + label_box[3] - 8),
                            int(width * 0.16),
                            int(height * 0.055),
                        )
                        candidates = sorted(
                            self.port._ocr(image, r"^[0-9]{1,6}$", roi=value_roi),
                            key=lambda item: (_box(item)[0], _box(item)[1]),
                        )
                    enhanced_value: int | None = None
                    enhanced_observations: tuple[str, ...] = ()
                    if not candidates:
                        enhanced_value, enhanced_observations = self.port._read_enhanced_numeric_roi(
                            image,
                            value_roi,
                        )
                        if enhanced_value is not None:
                            values.append(enhanced_value)
                            continue
                    if len(candidates) != 1:
                        numeric_observations = [(_text(item), _box(item)) for item in observations if re.fullmatch(r"[0-9]{1,6}", _text(item))]
                        failure = (
                            f"{label} yielded "
                            f"{[(_text(item), _box(item)) for item in candidates]!r}; "
                            f"numeric observations={numeric_observations!r}; "
                            f"enhanced observations={enhanced_observations!r}"
                        )
                        break
                    values.append(int(_text(candidates[0])))
                if not failure and len(values) == 4:
                    current_values = tuple(values)
                    if current_values == previous_values:
                        return current_values
                    previous_values = current_values
                    failure = f"parameter values have not stabilized: {current_values!r}"
            if attempt < 3:
                self.port._sleep(0.25)
        raise ArenaReaderError("param_value_ambiguous", f"stable in-memory reads failed: {failure}")

    def _read_enhanced_numeric_roi(
        self,
        image: Any,
        roi: tuple[int, int, int, int],
    ) -> tuple[int | None, tuple[str, ...]]:
        from collections import Counter

        import cv2

        x, y, width, height = roi
        crop = image[y : y + height, x : x + width]
        if crop.shape[:2] != (height, width):
            return None, ()
        enlarged_2x = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        enlarged_3x = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        enlarged_4x = cv2.resize(crop, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
        contrast = cv2.convertScaleAbs(enlarged_3x, alpha=1.5, beta=-20)
        gray = cv2.cvtColor(enlarged_3x, cv2.COLOR_BGR2GRAY)
        _, binary_gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = cv2.cvtColor(binary_gray, cv2.COLOR_GRAY2BGR)
        observed: list[str] = []
        votes: Counter[int] = Counter()
        for name, variant in (
            ("2x", enlarged_2x),
            ("3x", enlarged_3x),
            ("4x", enlarged_4x),
            ("contrast", contrast),
            ("binary", binary),
        ):
            results = self.port._ocr(variant, r"^[0-9]{1,6}$")
            texts = tuple(_text(item) for item in results if re.fullmatch(r"[0-9]{1,6}", _text(item)))
            observed.append(f"{name}:{','.join(texts) or '-'}")
            if len(texts) == 1:
                votes[int(texts[0])] += 1
        ranked = votes.most_common()
        if ranked and ranked[0][1] >= 2 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
            return ranked[0][0], tuple(observed)
        return None, tuple(observed)

    def _same_member_page(self, items, stage_number, *, require_stage=False):
        stages = self.port._matching_ocr_items(items, r"^ステージ\s*[123]$")
        if stages or require_stage:
            if len(stages) != 1 or not _text(stages[0]).strip().endswith(str(stage_number)):
                return False
        return member_detail_ocr_visible(items)

    def _is_preview(self, items, target):
        totals = self.port._matching_ocr_items(items, r"^総合力$")
        start = getattr(self.port, "_own_preparation_start", None) if target.is_own_team else None
        if start is not None:
            return len(totals) == 3 and preparation_start(items) == start
        stages = self.port._matching_ocr_items(items, r"^ステージ\s*[123]$")
        return (len(totals) in ((1, 2, 3) if target.is_own_team else (6,))
                and {_text(item).strip()[-1:] for item in stages} == {"1", "2", "3"})

    def close_member(
        self,
        target: TeamTarget,
        stage_number: int,
        *,
        recovery_image: Any = None,
        recovery_detail: dict[str, Any] | None = None,
    ) -> None:
        self.port._reset_member_card_state()
        if recovery_image is None:
            self.port._back()
        else:
            self.port._back(image=recovery_image)
        start = getattr(self.port, "_own_preparation_start", None) if target.is_own_team else None
        options = {"preparation_start": start} if start is not None else {}
        expected_totals = (3,) if start is not None else (1, 2, 3) if target.is_own_team else (6,)
        try:
            self.port._wait_for_stage_member_list(
                expected_totals,
                timeout_seconds=2.0,
                **options,
            )
        except ArenaSessionInvalid:
            raise
        except ArenaReaderError as error:
            if error.code != "stage_member_list_timeout":
                raise
            # A late return may have arrived between the last poll and now.
            # Check the whole frame once and bind the retry to that very frame.
            image, items = self.port._read_member_recovery_page()
            if self._is_preview(items, target):
                self.port._member_metric_baseline = None
                return
            if not (
                self._same_member_page(items, stage_number)
                if recovery_detail is None
                else self.port._member_recovery_page_matches(items, stage_number, recovery_detail)
            ):
                raise
            self.port._increment("close_member_retries")
            self.port._back(image=image)
            self.port._wait_for_stage_member_list(
                expected_totals,
                timeout_seconds=2.0,
                **options,
            )
        self.port._member_metric_baseline = None

    def _retain_failed_skill_detail_identity(self, key: tuple[int, int]) -> None:
        """Keep the failed transaction's proven title until its member recovery."""
        state = member_detail_recovery_state(self.port)
        proof = getattr(self.port, "_detail_identity_proofs", {}).get(key)
        if state.position is None or not isinstance(proof, _DetailIdentityProof):
            return
        if not self.port._detail_identity_proof_matches(key, proof.card_id, proof.source_card_box):
            return
        team_id, stage_number, member_slot = state.position
        detail: MemberDetailRecovery = {
            "team_id": team_id,
            "stage_number": stage_number,
            "member_slot": member_slot,
            "group_index": key[0],
            "card_slot": key[1],
            "card_id": proof.card_id,
            "title": proof.title,
        }
        state.detail = detail
        member = getattr(self.port, "_member_failure_frames", None)
        if isinstance(member, dict):
            # A compatibility view of this exact record, never a recovery source.
            member["skill_detail_recovery"] = detail
        diagnostic = getattr(self.port, "_detail_failure_frames", None)
        if isinstance(diagnostic, dict) and isinstance(diagnostic.get("position"), dict):
            diagnostic["position"].update(group_index=key[0], card_slot=key[1])
            record_member_diagnostic(self.port, self.logger, "_note_confirmed_detail_name", proof.card_id)

    def _member_recovery_page_matches(
        self,
        items: Sequence[Any],
        stage_number: int,
        detail: dict[str, Any],
    ) -> bool:
        """Recognize the member or its already confirmed skill detail on this frame."""
        stages = self.port._matching_ocr_items(items, r"^ステージ\s*[123]$")
        if len(stages) != 1 or not self.port._matching_ocr_items(stages, rf"^ステージ\s*{stage_number}$"):
            return False
        if len(self.port._matching_ocr_items(items, r"^総合力$")) != 1:
            return False
        if len(self.port._matching_ocr_items(items, r"^体力$")) == 1:
            return True
        title_matches = 0
        for row_text, _row_box, components in self.port._spatial_ocr_rows(items):
            atom_matches = sum(
                self.port._same_proven_skill_card_title(text, detail["title"], detail["card_id"]) for text, _component_box in components
            )
            title_matches += atom_matches or self.port._same_proven_skill_card_title(
                row_text,
                detail["title"],
                detail["card_id"],
            )
        return title_matches == 1

    def recover_member_preview(
        self,
        target: TeamTarget,
        stage_number: int,
        member_slot: int,
        *,
        error_code: str,
    ) -> None:
        """Use the existing back operation, stopping at this team's preview."""
        started = self.clock.perf_counter()
        before = dict(self.port._runtime_counts)
        succeeded = False
        try:
            # A close may already have returned to the preview. Check before
            # Back so that recovery cannot leave the current opponent.
            image, items = self.port._read_member_recovery_page()
            detail = consume_member_detail_recovery(self.port)
            detail_matches_member = bool(
                detail is not None
                and error_code == "skill_card_close_failed"
                and (detail["team_id"], detail["stage_number"], detail["member_slot"]) == (target.team_id, stage_number, member_slot)
            )
            if self._is_preview(items, target):
                self.port._reset_member_card_state()
                self.port._member_metric_baseline = None
            elif self._same_member_page(items, stage_number):
                self.port.close_member(target, stage_number, recovery_image=image)
            elif detail_matches_member and self.port._member_recovery_page_matches(items, stage_number, detail):
                self.port._increment("member_preview_open_detail_recoveries")
                self.port.close_member(
                    target,
                    stage_number,
                    recovery_image=image,
                    recovery_detail=detail,
                )
            else:
                raise ArenaReaderError(
                    "member_preview_recovery_unproven",
                    "current frame proves neither this team's preview nor a member detail; no back sent",
                )
            succeeded = True
        finally:
            elapsed = self.clock.perf_counter() - started
            self.port._record_duration_sample("member_preview_recovery", elapsed)
            self.logger.info(
                json.dumps(
                    {
                        "event": "arena_reader_recovery",
                        "action": "member_preview",
                        "team_id": target.team_id,
                        "stage_number": stage_number,
                        "member_slot": member_slot,
                        "error_code": error_code,
                        "succeeded": succeeded,
                        "wall_seconds": round(elapsed, 6),
                        "extra_counts": {
                            key: value - before.get(key, 0) for key, value in self.port._runtime_counts.items() if value > before.get(key, 0)
                        },
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )

    @without_vulkan_cold_wait()
    def _assert_member_detail(self, timeout_seconds: float = 2.0, *, stage_number: int | None = None) -> None:
        def stage_matches(rows):
            if stage_number is None:
                return True
            stages = self.port._matching_ocr_items(rows, r"^ステージ\s*[123]$")
            return len(stages) == 1 and _text(stages[0]).strip().endswith(str(stage_number))

        deadline = self.clock.monotonic() + timeout_seconds
        while self.clock.monotonic() < deadline:
            image = self.port._capture()
            items = read_navigation_ocr(
                getattr(self.port, "context", None), self.port._ocr, image,
                lambda rows: error_retry_box(rows) is not None or bool(self.port._matching_ocr_items(rows, ARENA_LOADING_TEXT))
                or (member_detail_ocr_visible(rows) and stage_matches(rows)),
            )
            communication_dialog = self.port._retry_transient_communication_items(items)
            # Keep the original two-query member cadence so P-item sampling
            # does not start earlier during the page transition.
            if (
                not communication_dialog
                and not self.port._matching_ocr_items(items, ARENA_LOADING_TEXT)
                and stage_matches(items)
                and self.port._matching_ocr_items(items, r"^体力$")
                and self.port._ocr(image, r"^総合力$")
            ):
                confirm_reader_page(self.port._page_recovery_state, image, items)
                return
            self.port._sleep(0.25)
        raise ArenaReaderError(
            "member_detail_anchor_missing",
            "体力/総合力 anchors did not become visible",
        )
