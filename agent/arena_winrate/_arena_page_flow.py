"""Bounded page navigation through explicit capture, recognition and input capabilities.

The reader owns the one PageRecoveryState. Each flow invocation keeps only its
original local observation counters and deadlines; no card/member state enters
this component, and input continues through the reader's cancellation guards.
"""

from __future__ import annotations

import json
from typing import Any, Protocol
from datetime import datetime
from dataclasses import dataclass
from collections.abc import Sequence

from agent.live_decision.simd_ocr import without_vulkan_cold_wait

from .grade import MemberSlotState, classify_member_slot, stage_member_slot_boxes, team_stage_total_anchors
from .reader import ArenaPageState, ArenaReaderError, arena_page_allows_team_entry
from .recovery import ARENA_LOADING_TEXT, error_retry_box, retry_question_visible
from ._reader_io import read_navigation_ocr
from ._reader_visual import (
    _box,
    _text,
    _value,
    check_game_session,
    _matching_ocr_items,
    _support_bonus_dialog_headings,
    _support_bonus_overlay_visible,
)
from ._preparation_page import preparation_start
from ._reader_communication import confirm_reader_page

MAX_READER_COMMUNICATION_RETRIES = 3


@dataclass
class SupportBonusToggle:
    """Outer recovery observes a sent toggle and never replays a close."""

    direction: str
    recovery_reads: int = 0
    recovery_deadline: float | None = None


@dataclass
class PageRecoveryState:
    """Input opportunities shared by member cleanup and outer page recovery."""

    communication_retry_attempted: bool = False
    contest_details_close_attempts: int = 0
    last_retry_dialog_seen: bool = False
    support_bonus_toggle: SupportBonusToggle | None = None
    communication_retry_count: int = 0


@dataclass(frozen=True)
class RecoveryPageObservation:
    """One current frame and its OCR, passed only before any intervening input."""

    image: Any
    items: Sequence[Any]


class PageFlowClock(Protocol):
    def monotonic(self) -> float: ...
    def perf_counter(self) -> float: ...


class PageFlowLogger(Protocol):
    def info(self, message: str) -> Any: ...


class ArenaPagePort(Protocol):
    @property
    def state(self) -> PageRecoveryState: ...

    def capture(self) -> Any: ...
    context: Any
    def ocr(self, image: Any, expected: str, **kwargs: Any) -> Any: ...
    def recognize(self, entry: str, image: Any) -> Any: ...
    def run_recognition(self, *args: Any, **kwargs: Any) -> Any: ...
    def click(self, box: Any, **kwargs: Any) -> Any: ...
    def sleep(self, seconds: float) -> Any: ...
    def check_cancelled(self) -> Any: ...
    def arena_page_state(self, image: Any, *, observations: Sequence[Any] | None = None) -> Any: ...
    def matching_ocr_items(self, items: Sequence[Any], expected: str) -> Any: ...
    def box_center_point(self, box: Any) -> Any: ...
    def increment(self, name: str) -> Any: ...
    def add_timing(self, name: str, elapsed: float) -> Any: ...
    def record_duration_sample(self, name: str, elapsed: float) -> Any: ...
    def back(self, *, image: Any = None) -> Any: ...
    def dismiss_known_blocking_overlay(self, image: Any, *, items: Sequence[Any] | None = None) -> Any: ...
    def dismiss_contest_details_items(self, image: Any, items: Sequence[Any]) -> Any: ...
    def retry_transient_communication_items(self, items: Sequence[Any]) -> Any: ...


def _has_first_opponent_stage_total(
    image: Any,
    items: Sequence[Any],
    exact_totals: Sequence[Any],
) -> bool:
    """Attribute the observed 截合力 misread to the first opponent score cell."""
    stage_tabs = tuple(_matching_ocr_items(items, rf"^ステージ\s*{stage}$") for stage in (1, 2, 3))
    candidate = _matching_ocr_items(items, r"^截合力$")
    support = _matching_ocr_items(items, r"^サポートボーナス$")
    start = _matching_ocr_items(items, r"^挑戦開始$")
    if any(len(matches) != 1 for matches in (*stage_tabs, candidate, support, start)):
        return False

    height, width = image.shape[:2]
    middle = width / 2
    tabs = tuple(_box(matches[0]) for matches in stage_tabs)
    first_tab, second_tab, third_tab = tabs
    recovered = _box(candidate[0])
    totals = (*map(_box, exact_totals), recovered)
    support_box, start_box = _box(support[0]), _box(start[0])
    if not all(
        0 <= x < x + w <= width and 0 <= y < y + h <= height
        for x, y, w, h in (*tabs, *totals, support_box, start_box)
    ):
        return False
    tab_tops = [box[1] for box in tabs]
    if not (
        first_tab[0] + first_tab[2] < second_tab[0] < middle < second_tab[0] + second_tab[2] < third_tab[0]
        and max(tab_tops) - min(tab_tops) <= min(box[3] for box in tabs) / 2
        and support_box[0] + support_box[2] < start_box[0] < middle < start_box[0] + start_box[2]
        and abs(support_box[1] - start_box[1]) <= max(support_box[3], start_box[3])
    ):
        return False

    try:
        opponent = team_stage_total_anchors(totals, own_team=False)
    except ValueError:
        return False
    own = tuple(sorted(set(totals).difference(opponent), key=lambda box: box[1]))
    tab_bottom = max(y + h for _, y, _, h in tabs)
    footer_top = min(support_box[1], start_box[1])
    if not (
        opponent[0] == recovered and len(own) == 3
        and all(x + w < middle for x, _, w, _ in own)
        and all(x > middle for x, _, _, _ in opponent)
        and all(tab_bottom < y < y + h < footer_top for _, y, _, h in totals)
    ):
        return False

    numbers = tuple(map(_box, _matching_ocr_items(items, r"^[0-9]{1,7}$")))
    for column, right_edge in ((own, middle), (opponent, width)):
        xs, tops, widths, heights = zip(*column)
        first_gap, second_gap = tops[1] - tops[0], tops[2] - tops[1]
        if not (
            max(xs) - min(xs) <= min(widths) / 2
            and max(widths) <= 1.5 * min(widths)
            and max(heights) <= 1.5 * min(heights)
            and min(first_gap, second_gap) > 2 * max(heights)
            and abs(first_gap - second_gap) <= min(heights)
        ):
            return False
        for x, y, w, h in column:
            score_count = sum(
                0 <= score_x - (x + w) <= w and score_x < score_x + score_w <= right_edge
                and 0 <= score_y < score_y + score_h <= height and h / 2 <= score_h <= 2 * h
                and abs((2 * y + h) - (2 * score_y + score_h)) <= h
                for score_x, score_y, score_w, score_h in numbers
            )
            if score_count != 1:
                return False
    return True


def _own_rehearsal_rows_ready(image, rows, stages, totals) -> bool:
    """Verify both the tabs and the corresponding rehearsal rows on this frame."""
    import numpy as np

    if (
        len(stages) != 6 or len(totals) != 3
        or not isinstance(image, np.ndarray) or image.dtype != np.uint8
        or image.shape not in ((1279, 720, 3), (1280, 720, 3), (1281, 720, 3))
        or _matching_ocr_items(rows, (
            r"通信|エラ[ー一]?|失敗|リトライ|再試行|再接続|閉じる|キャンセル|挑戦開始|挑戦権回復|購入|"
            r"コンテスト\s*詳細|開催準備期間|次シーズン情報|タイトルへ|^\s*(?:OK|はい|いいえ|確認|体力)\s*$"
        ))
        or len(_matching_ocr_items(rows, r"^\s*ステージ")) != 6
        or len(_matching_ocr_items(rows, r"^\s*総合力")) != 4
    ):
        return False
    summary = _matching_ocr_items(rows, r"^総合力合計$")
    header = _matching_ocr_items(rows, r"^\s*リハーサル\s*$")
    support = _matching_ocr_items(rows, r"^\s*サポートボーナス\s*$")
    if len(summary) != 1 or len(header) != 1 or len(support) != 1:
        return False

    def within(row, center_x, center_y, width, height):
        x, y, w, h = _box(row)
        return (
            0.90 <= _value(row, "score", 0) <= 1
            and 0 <= x < x + w <= 720 and 0 <= y < y + h <= image.shape[0]
            and abs(x + w / 2 - center_x) <= 12 and abs(y + h / 2 - center_y) <= 12
            and width * 0.75 <= w <= width * 1.25 and height * 0.70 <= h <= height * 1.30
        )

    try:
        if (
            _support_bonus_dialog_headings(image, rows)
            or not within(header[0], 172, 153, 239, 52)
            or not within(summary[0], 450, 265, 108, 28)
            or not within(support[0], 119, 1065, 162, 23)
        ):
            return False
        # On this layout each number appears exactly once above the list and
        # once beside its own total. Two hits in the same region are ambiguous.
        numbers = _matching_ocr_items(rows, r"^\s*[0-9]{1,7}\s*$")
        for i in range(3):
            labels = _matching_ocr_items(stages, rf"^ステージ\s*{i + 1}$")
            if len(labels) != 2:
                return False
            tab, side = sorted(labels, key=lambda row: _box(row)[1])
            top = 520 + i * 173
            if not within(tab, 123 + i * 206, 453, 100, 30) or not within(side, 202, top + 55, 200, 84):
                return False
            if sum(within(row, 374, top + 14, 68, 29) for row in totals) != 1:
                return False
            aligned = [row for row in numbers if 410 <= _box(row)[0] <= 540 and abs(_box(row)[1] - top) <= 20]
            if len(aligned) != 1 or not within(aligned[0], 485, top + 17, 105, 35):
                return False
        anchors = team_stage_total_anchors(tuple(map(_box, totals)), own_team=True)
    except (ArenaReaderError, TypeError, ValueError, OverflowError):
        return False
    for anchor in anchors:
        for x, y, w, h in stage_member_slot_boxes(image.shape, anchor, own_team=True):
            crop = image[y:y + h, x:x + w]
            if crop.shape[:2] != (h, w) or classify_member_slot(crop)[0] is not MemberSlotState.OCCUPIED:
                return False
    return True


_DIALOG_HEADING = r"^(?:コンテスト\s*詳細|サポートボーナス)$"


def member_detail_ocr_visible(items: Sequence[Any]) -> bool:
    return all(len(_matching_ocr_items(items, label)) == 1 for label in (r"^体力$", r"^総合力$"))


def recovery_ocr_visible(items: Sequence[Any]) -> bool:
    return bool(
        _matching_ocr_items(items, ARENA_LOADING_TEXT)
        or error_retry_box(items) is not None
        or (len(_matching_ocr_items(items, _DIALOG_HEADING)) == 1
            and len(_matching_ocr_items(items, r"^閉じる$")) == 1)
        or member_detail_ocr_visible(items)
        or all(len(_matching_ocr_items(items, label)) == 1 for label in (r"^プロフィール$", r"^設定$"))
        or (
            len(_matching_ocr_items(items, r"^ステージ\s*[123]$")) == 3
            and (len(_matching_ocr_items(items, r"^総合力$")) in (3, 6)
                 or len(_matching_ocr_items(items, r"^リハーサル$")) == 1)
        )
    )


class ArenaPageFlow:
    def __init__(self, port: ArenaPagePort, clock: PageFlowClock, logger: PageFlowLogger):
        self.port = port
        self.clock = clock
        self.logger = logger

    def _read_recovery_screen(self, image: Any) -> Sequence[Any]:
        return read_navigation_ocr(getattr(self.port, "context", None), self.port.ocr, image, recovery_ocr_visible)

    @without_vulkan_cold_wait()
    def read_member_recovery_page(self, image: Any = None) -> tuple[Any, Sequence[Any]]:
        deadline = self.clock.monotonic() + 2.0
        dialog_reads = loading_reads = 0
        while True:
            if image is None:
                image = self.port.capture()
            items = self._read_recovery_screen(image)
            communication = self.port.retry_transient_communication_items(items)
            # The full old member and Back button can remain visible behind
            # NOW LOADING. Never use them or a stale Close as a recovery cue.
            if not communication and self.port.matching_ocr_items(items, ARENA_LOADING_TEXT):
                loading_reads += 1
                self.port.increment("arena_recovery_loading_frames")
                if loading_reads >= 8 or self.clock.monotonic() + 0.25 >= deadline:
                    raise ArenaReaderError(
                        "arena_recovery_loading_timeout",
                        "member return still loading within the existing recovery window; no back sent",
                    )
                self._wait_while_loading()
                image = None
                continue
            contest_details = not communication and self.port.dismiss_contest_details_items(image, items)
            if not communication and not contest_details:
                return image, items
            dialog_reads += 1
            if dialog_reads == 3 or self.clock.monotonic() + 0.1 >= deadline:
                break
            self.port.sleep(0.1)
            image = None
        if contest_details:
            raise ArenaReaderError(
                "arena_contest_details_close_failed",
                "contest details did not return within the member recovery observations; no back sent",
            )
        raise ArenaReaderError(
            "arena_communication_retry_exhausted",
            "member recovery still sees a communication dialog after its existing Retry opportunity",
        )

    @without_vulkan_cold_wait()
    def recover_arena_main(
        self,
        *,
        maximum_steps: int,
        error_code: str,
        require_opponents: bool,
        initial_observation: RecoveryPageObservation | None = None,
    ) -> None:
        unavailable_reads = 0
        steps = 0
        loading_reads = 0
        loading_deadline: float | None = None
        while steps < maximum_steps:
            toggle = self.port.state.support_bonus_toggle
            if toggle is not None:
                self.port.check_cancelled()
                if toggle.recovery_deadline is None:
                    toggle.recovery_deadline = self.clock.monotonic() + 8.0
                if toggle.recovery_reads >= 3 or self.clock.monotonic() >= toggle.recovery_deadline:
                    raise ArenaReaderError(
                        "support_bonus_close_unconfirmed",
                        "interrupted support toggle exhausted its three-frame/eight-second confirmation; no back sent",
                    )
                toggle.recovery_reads += 1
            observation, initial_observation = initial_observation, None
            if observation is None:
                image = self.port.capture()
            else:
                # Replacing capture must retain its cancellation boundary. The
                # handoff is consumed before navigation, waits, or another loop.
                self.port.check_cancelled()
                image = observation.image
            self.port.state.last_retry_dialog_seen = False
            items = None
            if observation is None:
                if toggle is None:
                    state, _ = self.port.arena_page_state(image)
                else:
                    items = self._read_recovery_screen(image)
                    state, _ = self.port.arena_page_state(image, observations=items)
            else:
                state, _ = self.port.arena_page_state(image, observations=observation.items)
                self.port.check_cancelled()
            if toggle is not None:
                if items is None:
                    items = observation.items
                if self._finish_support_bonus_toggle(image, items, state):
                    continue
            if arena_page_allows_team_entry(
                state,
                require_opponents=require_opponents,
            ) or (state is ArenaPageState.PREPARATION and not require_opponents):
                confirm_reader_page(self.port.state, image, observation.items if observation is not None else items or ())
                return
            if items is None:
                items = self._read_recovery_screen(image) if observation is None else observation.items
            if toggle is None and self._finish_support_bonus_toggle(image, items, state):
                continue
            if self.port.matching_ocr_items(items, ARENA_LOADING_TEXT):
                loading_reads += 1
                self.port.increment("arena_recovery_loading_frames")
                if loading_deadline is None:
                    loading_deadline = self.clock.monotonic() + 5.0
                if loading_reads >= 12 or self.clock.monotonic() >= loading_deadline:
                    raise ArenaReaderError(
                        "arena_recovery_loading_timeout",
                        "arena recovery stayed in NOW LOADING within its 12-frame/5-second budget; no back sent",
                    )
                self._wait_while_loading()
                continue
            steps += 1
            if state is ArenaPageState.OPPONENTS_UNAVAILABLE:
                unavailable_reads += 1
                if unavailable_reads >= 3:
                    raise ArenaReaderError(
                        "arena_opponents_unavailable",
                        "opponent cards stayed absent on the arena main page; recovery will not navigate away",
                    )
                self.port.sleep(0.25)
                continue
            unavailable_reads = 0
            if self.port.dismiss_known_blocking_overlay(image, items=items):
                self.port.sleep(0.25)
                continue
            # Navigation must use the frame whose page/overlays were checked.
            try:
                self.port.back(image=image)
            except ArenaReaderError as error:
                if error.code != "maa_back_anchor_ambiguous" or "found 0 " not in error.detail:
                    raise
                if steps >= maximum_steps:
                    raise
                # A returned click/recognition can precede the next page's
                # render. Spend the existing recovery steps on new frames.
                self.port.sleep(0.1)
        if self.port.state.last_retry_dialog_seen:
            raise ArenaReaderError(
                "arena_communication_retry_exhausted",
                "the error dialog remained after its one retry and bounded recovery wait",
            )
        required_state = "with three opponents" if require_opponents else "with the rehearsal anchor"
        raise ArenaReaderError(
            error_code,
            f"back navigation did not reach an arena main page {required_state}",
        )

    def _wait_while_loading(self) -> None:
        started = self.clock.perf_counter()
        try:
            self.port.sleep(0.25)
        finally:
            self.port.add_timing("arena_recovery_loading_wait", self.clock.perf_counter() - started)

    def _finish_support_bonus_toggle(self, image: Any, items: Sequence[Any], state: ArenaPageState) -> bool:
        """Use the existing three-frame/eight-second support confirmation limit.

        A cancelled open may still be rendering over a bare member. A cancelled
        close may still show the old popup. Neither frame authorizes a toggle
        replay or navigation through the popup's visible background arrow.
        """
        titles = self.port.matching_ocr_items(items, r"^\s*サポートボーナス\s*$")
        toggle = self.port.state.support_bonus_toggle
        dialog_headings = _support_bonus_dialog_headings(image, items)
        overlay_visible = _support_bonus_overlay_visible(image, items)
        if toggle is None and not dialog_headings:
            return False
        self.port.check_cancelled()
        closes = self.port.matching_ocr_items(items, r"^閉じる$")
        if len(titles) > 1 or len(closes) > 1:
            raise ArenaReaderError(
                "support_bonus_close_ambiguous",
                "support recovery has non-unique title/close anchors; no toggle or back sent",
            )
        if toggle is None:
            if not overlay_visible:
                raise ArenaReaderError(
                    "support_bonus_close_unconfirmed",
                    "support dialog heading has no independent close/body evidence; no toggle or back sent",
                )
            toggle = SupportBonusToggle("opening", recovery_reads=1, recovery_deadline=self.clock.monotonic() + 8.0)
            self.port.state.support_bonus_toggle = toggle
        if self.clock.monotonic() >= toggle.recovery_deadline:
            raise ArenaReaderError(
                "support_bonus_close_unconfirmed",
                "interrupted support observation exceeded its eight-second confirmation; no toggle or back sent",
            )
        if overlay_visible and len(closes) == 1 and toggle.direction != "closing":
            # Consume before input: cancellation after dispatch must retain the
            # closing intent even while the next capture still shows the popup.
            self.port.state.support_bonus_toggle = SupportBonusToggle("closing")
            height, width = image.shape[:2]
            self.port.increment("support_bonus_recovery_closes")
            self.port.click((int(width * 0.955), int(height * 0.022), 1, 1), settle_seconds=0)
            return True
        member = (
            len(self.port.matching_ocr_items(items, r"^体力$")) == 1
            and len(self.port.matching_ocr_items(items, r"^総合力$")) == 1
            and len(self.port.matching_ocr_items(items, r"^ステージ\s*[123]$")) <= 1
        )
        preview = (
            len(self.port.matching_ocr_items(items, r"^挑戦開始$")) == 1
            and len(self.port.matching_ocr_items(items, r"^総合力$")) == 6
            and all(len(self.port.matching_ocr_items(items, rf"^ステージ\s*{number}$")) == 1 for number in (1, 2, 3))
        )
        if (
            toggle.direction == "closing" and not dialog_headings and not closes
            and (
                preview
                or not titles and (member or state in {ArenaPageState.READY, ArenaPageState.TEAM_PREVIEW, ArenaPageState.OPPONENTS_UNAVAILABLE})
            )
        ):
            self.port.state.support_bonus_toggle = None
            return False
        if toggle.recovery_reads >= 3 or self.clock.monotonic() >= toggle.recovery_deadline:
            raise ArenaReaderError(
                "support_bonus_close_unconfirmed",
                "interrupted support toggle did not reach a proven closed page within three frames/eight seconds; no back sent",
            )
        self.port.sleep(0.12)
        return True

    def dismiss_contest_details_items(self, image: Any, items: Sequence[Any]) -> bool:
        """Close a proven contest overlay using recovery's existing OCR frame."""
        self.port.check_cancelled()
        titles = self.port.matching_ocr_items(items, r"^コンテスト\s*詳細$")
        if not titles:
            return False
        height, width = image.shape[:2]
        closes = self.port.matching_ocr_items(items, r"^閉じる$")
        if (
            len(titles) != 1 or len(closes) != 1
            or not 0 <= _box(titles[0])[1] < height * 0.25
            or not height * 0.75 <= _box(closes[0])[1] < height
            or not 0 <= _box(closes[0])[0] < width
        ):
            raise ArenaReaderError(
                "arena_contest_details_close_ambiguous",
                "contest details is open but its title/close anchors are not unique; no back sent",
            )
        attempts = self.port.state.contest_details_close_attempts
        if attempts >= 2:
            raise ArenaReaderError(
                "arena_contest_details_close_failed",
                "contest details remains after two close attempts shared by member and arena recovery; no back sent",
            )
        # Consume before input. Member cleanup and outer recovery must not renew it.
        self.port.state.contest_details_close_attempts = attempts + 1
        self.port.increment("arena_contest_details_close_attempts")
        started = self.clock.perf_counter()
        sent = False
        try:
            self.port.click(_box(closes[0]), settle_seconds=0)
            sent = True
        finally:
            elapsed = self.clock.perf_counter() - started
            self.port.record_duration_sample("arena_contest_details_close", elapsed)
            self.logger.info(json.dumps({
                "event": "arena_reader_recovery", "action": "contest_details_close",
                "attempt": attempts + 1, "click_sent": sent,
                "extra_ocr": 0, "extra_clicks": 1,
                "wall_seconds": round(elapsed, 6),
            }, ensure_ascii=False, sort_keys=True))
        return True

    def dismiss_known_blocking_overlay(self, image: Any, *, items: Sequence[Any] | None = None) -> bool:
        """Dismiss only overlays proven by independent page-specific anchors."""

        # Recovery gets one full-frame problem check; reuse the same OCR boxes.
        if items is None:
            items = self._read_recovery_screen(image)
        if self.port.retry_transient_communication_items(items):
            return True
        if self.port.dismiss_contest_details_items(image, items):
            return True
        menu_profile = self.port.matching_ocr_items(items, r"^プロフィール$")
        menu_settings = self.port.matching_ocr_items(items, r"^設定$")
        if len(menu_profile) == 1 and len(menu_settings) == 1:
            height, width = image.shape[:2]
            # The upper-centre backdrop is outside the menu's functional grid
            # at every supported aspect ratio.  A click there dismisses the
            # proven menu without relying on a scale-sensitive close template.
            self.port.click((int(width * 0.50), int(height * 0.16), 1, 1))
            self.port.increment("arena_menu_overlays_dismissed")
            return True

        error_titles = self.port.matching_ocr_items(items, r"^通信エラ(?:ー)?$")
        failure_details = self.port.matching_ocr_items(items, r"^アセット取得に失敗$")
        if len(error_titles) != 1 or len(failure_details) != 1:
            return False
        close_buttons = self.port.recognize("CloseRoundButton", image)
        if len(close_buttons) != 1:
            raise ArenaReaderError(
                "arena_blocking_overlay_close_ambiguous",
                "a communication-error overlay is proven but its close button is not unique",
            )
        self.port.click(_box(close_buttons[0]))
        self.port.increment("arena_blocking_overlays_dismissed")
        return True

    def retry_transient_communication_items(self, items: Sequence[Any]) -> bool:
        """Return whether a proven dialog occupies this already-read frame."""
        self.port.check_cancelled()
        check_game_session(items)
        retry_box = error_retry_box(items)
        state = self.port.state
        state.last_retry_dialog_seen = retry_box is not None or retry_question_visible(items)
        if retry_box is None:
            return state.last_retry_dialog_seen
        if state.communication_retry_attempted or state.communication_retry_count >= MAX_READER_COMMUNICATION_RETRIES:
            # Only a proven usable page can retire the current question.
            # Member cleanup and outer navigation share the same total cap.
            return True
        state.communication_retry_attempted = True
        state.communication_retry_count += 1
        started = self.clock.perf_counter()
        succeeded = False
        try:
            self.port.click(retry_box, settle_seconds=0)
            self.port.increment("arena_communication_retries")
            succeeded = True
        finally:
            self.logger.info(json.dumps({
                "event": "arena_reader_recovery", "action": "communication_retry",
                "reader_attempt": state.communication_retry_count,
                "succeeded": succeeded, "extra_ocr": 0, "extra_clicks": 1,
                "wall_seconds": round(self.clock.perf_counter() - started, 6),
            }, ensure_ascii=False, sort_keys=True))
        return True

    def back(self, *, image: Any = None) -> None:
        if self.port.state.support_bonus_toggle is not None:
            self.port.check_cancelled()
            raise ArenaReaderError(
                "support_bonus_close_unconfirmed",
                "a support toggle is awaiting closed-page confirmation; no back sent",
            )
        if image is None:
            image = self.port.capture()
        height, width = image.shape[:2]
        detail = self.port.run_recognition(
            "ChallengeBack",
            image,
            pipeline_override={
                "ChallengeBack": {
                    "recognition": "TemplateMatch",
                    "template": "back.png",
                    "roi": [0, int(height * 0.8), int(width * 0.5), int(height * 0.2)],
                    "threshold": 0.7,
                    "order_by": "Score",
                }
            },
        )
        results = list((detail.filtered_results or detail.all_results or [])) if detail and detail.hit else []
        if len(results) != 1:
            raise ArenaReaderError("maa_back_anchor_ambiguous", f"found {len(results)} back-button anchors")
        self.port.click(self.port.box_center_point(_box(results[0])))

    @without_vulkan_cold_wait()
    def wait_for_stage_member_list(
        self,
        expected_total_counts: tuple[int, ...],
        timeout_seconds: float = 3.0,
        *,
        pre_start: bool = False,
        expected_preparation_start: datetime | None = None,
    ) -> None:
        deadline = self.clock.monotonic() + timeout_seconds
        last_stage_count = 0
        last_total_count = 0
        last_was_loading = False

        def is_ready(image, items, stages, totals):
            if expected_preparation_start is not None:
                return (
                    not self.port.matching_ocr_items(items, ARENA_LOADING_TEXT)
                    and len(totals) == 3
                    and preparation_start(items) == expected_preparation_start
                )
            return not self.port.matching_ocr_items(items, ARENA_LOADING_TEXT) and len(stages) >= 3 and (
                len(totals) in expected_total_counts
                or (
                    pre_start and expected_total_counts == (6,) and len(stages) == 3 and len(totals) == 5
                    and _has_first_opponent_stage_total(image, items, totals)
                )
            )

        def anchors(items):
            return (
                self.port.matching_ocr_items(items, r"^ステージ\s*[123]$"),
                self.port.matching_ocr_items(items, r"^総合力$"),
            )

        def accept_simd(image, rows):
            if error_retry_box(rows) is not None or self.port.matching_ocr_items(rows, ARENA_LOADING_TEXT):
                return True
            stages, totals = anchors(rows)
            if expected_preparation_start is not None:
                return is_ready(image, rows, stages, totals)
            if (
                last_was_loading and not pre_start and expected_total_counts == (1, 2, 3)
                and len(stages) == 6 and _own_rehearsal_rows_ready(image, rows, stages, totals)
            ):
                return is_ready(image, rows, stages, totals)
            if len(stages) != 3 or {_text(stage).strip()[-1:] for stage in stages} != {"1", "2", "3"}:
                return False
            if len(totals) == 6 and expected_total_counts == (6,):
                try:
                    team_stage_total_anchors(tuple(map(_box, totals)), own_team=False)
                except ValueError:
                    return False
            return is_ready(image, rows, stages, totals)

        while self.clock.monotonic() < deadline:
            image = self.port.capture()
            items = read_navigation_ocr(
                getattr(self.port, "context", None), self.port.ocr, image,
                lambda rows: accept_simd(image, rows),
            )
            stages, totals = anchors(items)
            last_stage_count, last_total_count = len(stages), len(totals)
            communication_dialog = self.port.retry_transient_communication_items(items)
            if not communication_dialog and is_ready(image, items, stages, totals):
                confirm_reader_page(self.port.state, image, items)
                return
            last_was_loading = not communication_dialog and bool(self.port.matching_ocr_items(items, ARENA_LOADING_TEXT))
            self.port.sleep(0.25)
        raise ArenaReaderError(
            "stage_member_list_timeout",
            f"stage anchors={last_stage_count}, total anchors={last_total_count}, "
            f"expected totals={expected_total_counts!r}",
        )
