"""Public schedule semantics from matto49/hiro-gakumas-hero df0d2ae9,
search/turn_align.py (AGPL-3.0-or-later). Never fill gaps with a forecast.
"""

from agent.production import preferences

KNOWN_TURNS_ENV = 'GKH_SEARCH_KNOWN_TURNS'


def known_turns_on() -> bool:
    setting = preferences.get(KNOWN_TURNS_ENV, '').strip().lower()
    return setting not in {'0', 'off', 'no', 'false'}


def known_schedule(session) -> list | None:
    if known_turns_on():
        exam = getattr(getattr(session, 'state', None), 'exam', None)
        cells = exam.get('turn_types') if isinstance(exam, dict) else getattr(exam, 'turn_types', None)
        if cells:
            return list(cells)
    return None


def align_known_types(known, table_len: int, *, actual: bool = False) -> list | None:
    """Only absolute turn numbers let a partial panel stand for the table prefix."""
    if not known:
        return None
    missing = table_len - len(known)
    if missing < 0 or (missing and not actual):
        return None
    return list(known) + [None] * missing
