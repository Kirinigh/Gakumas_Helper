"""Evidence carried from the standalone next-season overview to member returns."""

import re
from datetime import datetime, timezone, timedelta
from collections.abc import Sequence

from .recovery import ARENA_LOADING_TEXT, error_retry_box
from ._reader_visual import _text, _matching_ocr_items

JAPAN_TIME = timezone(timedelta(hours=9))
_START = re.compile(r"^(開始)?\s*(\d{4}/\d{2}/\d{2})\s*(\d{1,2}:\d{2})$")


def preparation_visible(items: Sequence[object]) -> bool:
    return all(
        len(_matching_ocr_items(items, label)) == 1
        for label in (r"^開催準備期間$", r"^次シーズン情報$")
    )


def preparation_start(items: Sequence[object]) -> datetime | None:
    if (
        not preparation_visible(items)
        or error_retry_box(items) is not None
        or _matching_ocr_items(items, rf"{ARENA_LOADING_TEXT}|^閉じる$")
    ):
        return None
    dates = [match for item in items if (match := _START.fullmatch(_text(item).strip()))]
    if len(dates) != 1:
        return None
    label, day, clock = dates[0].groups()
    if label is None and len(_matching_ocr_items(items, r"^開始$")) != 1:
        return None
    try:
        return datetime.strptime(f"{day} {clock}", "%Y/%m/%d %H:%M").replace(tzinfo=JAPAN_TIME)
    except ValueError:
        return None
