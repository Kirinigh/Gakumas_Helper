"""Translate observed Hiro schedules at the cultivation host boundary."""


ATTRIBUTES = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}
_LABELS = {name: label for label, name in ATTRIBUTES.items()}


def _absolute(panel, total):
    from agent.production.search import turn_align as search_turn_align
    from agent.production.vision import schedule as vision_schedule

    known = panel.get('turn_types')
    if known is None and panel.get('rows'):
        known = vision_schedule.turn_types([panel], total)
    aligned = search_turn_align.align_known_types(known, total, actual=True)
    return tuple(attr if attr in ATTRIBUTES else None for attr in aligned) if aligned else (None,) * total


def public_types(panel, total):
    """Zero is T1. Missing rows and extra turns have no observed colour."""
    from agent.production.search import turn_align as search_turn_align

    if not panel or not search_turn_align.known_turns_on():
        return (None,) * total
    return _absolute(panel, total)


def bind_public(host, total):
    """Cultivation persists only read audition cells in binding.timeline.

    Do not take the model's turn_types, which also contains its forecast.
    Lesson attributes are fixed by the course, not a schedule reading.
    """
    timeline = getattr(host, 'timeline', {}) if host.lesson is None else {}
    labels = [None] * total
    for turn, hint in timeline.items():
        if not 1 <= turn <= total:
            labels = []
            break
        labels[turn - 1] = _LABELS.get(hint.attribute)
    known = public_types({'turn_types': labels}, total)
    host.loadout.public_turn_types = host.native_rules.public_turn_types = known


def current_panel(panel, pages, remaining):
    """Keep rows the probe already saw, even when it clipped at remaining instead of total."""
    from agent.production.vision import schedule as vision_schedule

    turn = panel.get('current_turn')
    if not pages or type(turn) is not int or turn < 1:
        return panel
    if any(page.get('current_turn') not in (None, turn) for page in pages):
        return {}
    types = vision_schedule.turn_types(pages, turn + remaining - 1)
    return {**panel, 'turn_types': types}


def receipt_types(panel, previous_turn, frame):
    """The native receipt expects the current row first, unlike Hiro's absolute table."""
    turn = panel.get('current_turn')
    if type(turn) is not int or turn not in (previous_turn, previous_turn + 1):
        return None
    rows = _absolute(panel, turn + frame.turns - 1)[turn - 1:]
    if rows[0] is not None and ATTRIBUTES[rows[0]] != frame.attribute:
        return None
    return list(rows)
