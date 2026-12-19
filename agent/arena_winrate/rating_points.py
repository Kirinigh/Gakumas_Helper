"""Read rating points from OCR rows on confirmed arena pages."""

from __future__ import annotations

import re
from datetime import datetime
from itertools import pairwise
from dataclasses import dataclass
from unicodedata import normalize
from collections.abc import Mapping, Iterable, Sequence

_INTEGER = r"(?:[0-9]{1,3}(?:\s*,\s*[0-9]{3})+|[0-9]+)"
_TOTAL = re.compile(rf"({_INTEGER})")
_DELTA = re.compile(rf"([+-])\s*({_INTEGER})")
_REWARD = re.compile(rf"({_INTEGER})\s*([+-])\s*({_INTEGER})")
_LABELLED_TOTAL = re.compile(rf"Pt\s*({_INTEGER})", re.IGNORECASE)
_LABELLED_REWARD = re.compile(rf"Pt\s*({_INTEGER})\s*([+-])\s*({_INTEGER})", re.IGNORECASE)
_ARENA_TOTAL = re.compile(rf"\(\s*({_INTEGER})\s*Pt\s*\)", re.IGNORECASE)
_ATTEMPTS = re.compile(r"([0-5])\s*/\s*5")
_WIN_PREVIEW = re.compile(rf"\+\s*({_INTEGER})\s*Pt", re.IGNORECASE)
_SEASON_END = re.compile(
    r"([0-9]{4})\s*/\s*([0-9]{1,2})\s*/\s*([0-9]{1,2})"
    r"\s+([0-9]{1,2})\s*:\s*([0-9]{2})(?:\s*まで)?"
)

_Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class _Row:
    text: str
    box: _Box

    @property
    def x(self) -> int:
        return self.box[0]

    @property
    def right(self) -> int:
        return self.x + self.box[2]

    @property
    def center_x(self) -> float:
        return self.x + self.box[2] / 2

    @property
    def center_y(self) -> float:
        return self.box[1] + self.box[3] / 2


def _box(rect: Iterable[int]) -> _Box:
    x, y, width, height = rect
    return int(x), int(y), int(width), int(height)


def _observations(rows: Iterable[object]) -> tuple[_Row, ...]:
    observations: set[_Row] = set()
    for row in rows:
        if isinstance(row, Mapping):
            text, rect = row.get("text"), row.get("box")
        else:
            text, rect = getattr(row, "text", None), getattr(row, "box", None)
        if not isinstance(text, str) or rect is None:
            continue
        try:
            box = _box(rect)
        except (TypeError, ValueError, OverflowError):
            continue
        text = " ".join(normalize("NFKC", text).replace("−", "-").split())
        if text and box[2] > 0 and box[3] > 0:
            observations.add(_Row(text, box))
    return tuple(sorted(observations, key=lambda row: (row.x, row.center_y, row.text)))


def _fragments(rows: Sequence[_Row], scale: float) -> Iterable[_Row]:
    """Join adjacent OCR fragments while keeping distinct lines separate."""
    for first in rows:
        yield first
        previous = first
        pieces = [first]
        for _ in range(4):
            # A short gap permits split signs, units and parentheses. A blank
            # gap between reward columns is handled by the paired-column gate.
            next_rows = [
                row
                for row in rows
                if row.x > previous.x
                and -2 * scale <= row.x - previous.right <= 13 * scale
                and abs(row.center_y - first.center_y) <= 11 * scale
            ]
            if len(next_rows) != 1:
                break
            previous = next_rows[0]
            pieces.append(previous)
            top = min(row.box[1] for row in pieces)
            bottom = max(row.box[1] + row.box[3] for row in pieces)
            yield _Row(
                " ".join(row.text for row in pieces),
                (first.x, top, previous.right - first.x, bottom - top),
            )


def _number(text: str) -> int:
    return int(text.replace(",", "").replace(" ", ""))


def _signed_number(sign: str, text: str) -> int:
    return (-1 if sign == "-" else 1) * _number(text)


def _read_groups(
    rows: Sequence[_Row], pattern: re.Pattern[str], scale: float,
) -> tuple[str, ...] | None:
    readings = {
        (candidate.box, match.groups())
        for candidate in _fragments(rows, scale)
        if (match := pattern.fullmatch(candidate.text))
    }
    return next(iter(readings))[1] if len(readings) == 1 else None


def _read_number(rows: Sequence[_Row], pattern: re.Pattern[str], scale: float) -> int | None:
    groups = _read_groups(rows, pattern, scale)
    return _number(groups[0]) if groups else None


def rating_reward_roi(width: int, height: int) -> _Box:
    """Cover the reward table in full-frame (x, y, width, height) coordinates."""
    if width <= 0 or height <= 0:
        return 0, 0, 0, 0
    scale = width / 720
    left, right = round(194 * scale), round(550 * scale)
    top = round(height / 2)
    bottom = min(height, round(height / 2 + 270 * scale))
    return left, top, right - left, bottom - top


def read_rating_reward(
    rows: Iterable[object], *, width: int, height: int,
) -> dict[str, int] | None:
    """Read cumulative points and gain from the unique Pt row on the finish page."""
    if width <= 0 or height <= 0:
        return None
    left, top, roi_width, roi_height = rating_reward_roi(width, height)
    scale = width / 720
    reward_rows = tuple(
        row
        for row in _observations(rows)
        if left <= row.center_x <= left + roi_width
        and top <= row.center_y <= top + roi_height
    )
    anchors = [
        row
        for row in reward_rows
        if 194 * scale <= row.x <= 248 * scale
        and (
            row.text.casefold() == "pt"
            or _LABELLED_TOTAL.fullmatch(row.text)
            or _LABELLED_REWARD.fullmatch(row.text)
        )
    ]
    if len(anchors) != 1:
        return None
    anchor = anchors[0]
    points_rows = tuple(
        row
        for row in reward_rows
        if abs(row.center_y - anchor.center_y) <= 13 * scale
        and row.text.casefold() != "pt"
    )
    readings: set[tuple[_Box, int, int]] = set()
    totals: list[tuple[_Row, int]] = []
    deltas: list[tuple[_Row, int]] = []
    for row in _fragments(points_rows, scale):
        starts_in_total_column = 251 * scale <= row.x <= 323 * scale
        ends_in_delta_column = 445 * scale <= row.right <= 550 * scale
        in_label_column = 194 * scale <= row.x <= 248 * scale
        if starts_in_total_column and ends_in_delta_column:
            if match := _REWARD.fullmatch(row.text):
                readings.add((row.box, _number(match[1]), _signed_number(match[2], match[3])))
        if in_label_column and ends_in_delta_column:
            if match := _LABELLED_REWARD.fullmatch(row.text):
                readings.add((row.box, _number(match[1]), _signed_number(match[2], match[3])))
        if starts_in_total_column and row.right <= 425 * scale:
            if match := _TOTAL.fullmatch(row.text):
                totals.append((row, _number(match[1])))
        if in_label_column and row.right <= 425 * scale:
            if match := _LABELLED_TOTAL.fullmatch(row.text):
                totals.append((row, _number(match[1])))
        if row.x >= 414 * scale and ends_in_delta_column:
            if match := _DELTA.fullmatch(row.text):
                deltas.append((row, _signed_number(match[1], match[2])))
    for total_row, total in totals:
        for delta_row, delta in deltas:
            if total_row.right <= delta_row.x and abs(total_row.center_y - delta_row.center_y) <= 13 * scale:
                top = min(total_row.box[1], delta_row.box[1])
                bottom = max(total_row.box[1] + total_row.box[3], delta_row.box[1] + delta_row.box[3])
                combined_box = (total_row.x, top, delta_row.right - total_row.x, bottom - top)
                readings.add((combined_box, total, delta))
    if len(readings) != 1:
        return None
    _, total, delta = next(iter(readings))
    return {"total": total, "delta": delta}


def arena_rating_header_roi(width: int, height: int) -> _Box:
    """Cover the date, attempts and points counters on the arena main page."""
    if width <= 0 or height <= 0:
        return 0, 0, 0, 0
    left, right = round(width * 0.56), round(width * 0.97)
    return left, 0, right - left, round(height * 0.26)


def _season_end(rows: Sequence[_Row], scale: float) -> str | None:
    groups = _read_groups(rows, _SEASON_END, scale)
    if not groups:
        return None
    year, month, day, hour, minute = map(int, groups)
    try:
        datetime(year, month, day, hour, minute)
    except ValueError:
        return None
    return f"{year:04d}/{month:02d}/{day:02d} {hour:02d}:{minute:02d}"


def _preview_bands(boxes: Sequence[_Box], scale: float) -> list[tuple[float, float]]:
    bands = []
    for _, y, width, _ in boxes:
        if width >= 360 * scale:
            # A full card box begins near the overlaid points pill.
            bands.append((y - 20 * scale, y + 49 * scale))
        else:
            # ArenaReaderOpponentCards matches the power header inside each card.
            bands.append((y - 55 * scale, y + 10 * scale))
    return bands


def read_arena_rating(
    rows: Iterable[object],
    *,
    width: int,
    height: int,
    opponent_boxes: Sequence[Iterable[int]] = (),
) -> dict[str, int | str | None | list[int | None]]:
    """Read the arena main page using opponent boxes in display order."""
    win_previews: list[int | None] = [None] * len(opponent_boxes)
    result: dict[str, int | str | None | list[int | None]] = {
        "total": None, "attempts": None, "season_end": None, "win_previews": win_previews,
    }
    if width <= 0 or height <= 0:
        return result
    scale = width / 720
    items = _observations(rows)
    # Main-page counters are relative to the top of the viewport. The
    # cumulative points require parentheses, unlike the maintenance line.
    total_rows = tuple(
        row for row in items if row.x >= 480 * scale and 173 * scale <= row.center_y <= 280 * scale
    )
    attempt_rows = tuple(
        row for row in items if row.x >= 530 * scale and 13 * scale <= row.center_y <= 91 * scale
    )
    season_rows = tuple(
        row for row in items
        if row.x >= 407 * scale
        and 96 * scale <= row.center_y <= 164 * scale
        and row.text != "まで"
    )
    result["total"] = _read_number(total_rows, _ARENA_TOTAL, scale)
    result["attempts"] = _read_number(attempt_rows, _ATTEMPTS, scale)
    result["season_end"] = _season_end(season_rows, scale)
    try:
        boxes = [_box(rect) for rect in opponent_boxes]
    except (TypeError, ValueError, OverflowError):
        return result
    valid_boxes = all(0 <= y < height and w > 0 and h > 0 for _, y, w, h in boxes)
    if not valid_boxes or any(first[1] >= second[1] for first, second in pairwise(boxes)):
        return result
    preview_rows = tuple(
        row for row in items if row.x >= 501 * scale and row.right <= 684 * scale
    )
    bands = _preview_bands(boxes, scale)
    for index, (top, bottom) in enumerate(bands):
        if any(
            other_top <= bottom and top <= other_bottom
            for other_index, (other_top, other_bottom) in enumerate(bands)
            if other_index != index
        ):
            continue
        slot_rows = tuple(row for row in preview_rows if top <= row.center_y <= bottom)
        win_previews[index] = _read_number(slot_rows, _WIN_PREVIEW, scale)
    return result
