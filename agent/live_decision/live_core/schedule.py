"""Observed turns shared by tower and cultivation, separate from the rule forecast."""


ATTRIBUTES = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}
_LABELS = {name: label for label, name in ATTRIBUTES.items()}


def note_observed_turn(history, turn, current):
    """A matched frame establishes only its own absolute turn, including on resume."""
    if len(history) < turn:
        history.extend([None] * (turn - len(history)))
    if history[turn - 1] in (None, 0):
        history[turn - 1] = current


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
    total = turn + remaining - 1
    result = {**panel, 'turn_types': vision_schedule.turn_types(pages, total)}
    if effects := vision_schedule.turn_effects(pages, total):
        result['turn_effects'] = effects
    return result


def accept_review(host, screen, panel, total):
    """Attach an already-confirmed extra-turn review to the matching frame only."""
    from agent.production.exec.schedule_probe import apply_panel

    from .hud import Reading

    bind_public(host, total)
    rates = {k: n for k, n in (panel.get('permil') or {}).items()
             if k in ATTRIBUTES and type(n) is int and n > 0}
    hud = screen.hud
    if hud is not None and hud.frame_id == screen.observation.frame_id and hud.scene == host.label:
        for key, value in rates.items():
            hud.multipliers[ATTRIBUTES[key]] = Reading(value, 'schedule')
    # Keep old, measured cells where this scroll exposed only the suffix.
    labels = [_LABELS.get(host.timeline[t].attribute) if t in host.timeline else None
              for t in range(1, total + 1)]
    merged = dict(panel, permil=rates, turn_types=labels)
    session = getattr(host, 'session', None)
    if session is not None and (effects := panel.get('turn_effects')):
        prior = (session.state.exam or {}).get('turn_effects') or ()
        merged['turn_effects'] = [v if v is not None or i >= len(prior) else prior[i]
                                  for i, v in enumerate(effects)]
    apply_panel(merged, session, None)


def receipt_types(panel, previous_turn, frame):
    """The native receipt expects the current row first, unlike Hiro's absolute table."""
    turn = panel.get('current_turn')
    if type(turn) is not int or turn not in (previous_turn, previous_turn + 1):
        return None
    rows = _absolute(panel, turn + frame.turns - 1)[turn - 1:]
    if rows[0] is not None and ATTRIBUTES[rows[0]] != frame.attribute:
        return None
    return list(rows)
