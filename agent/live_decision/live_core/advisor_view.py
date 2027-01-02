"""Current screen fields for external advice, never an engine or save export."""


def _value(value):
    return value if type(value) in (str, int, bool) else None


def _stance(raw):
    if isinstance(raw, dict):
        return {key: _value(raw.get(key)) for key in ('type', 'step', 'full_power_point')}
    return None


def _drink(slot, wire, keys):
    return dict(slot=slot, drink_id=_value(wire), available=f'drink:{slot}' in keys)


def _card(slot, card, grade, keys):
    return dict(slot=slot, card_id=_value(card), upgrade=grade if type(grade) is int else None,
                available=f'play:{slot}' in keys)


def native_view(screen, rules, keys):
    """Keep each physical slot. A masked upgrade never exposes an estimated form."""
    frame, hud = screen.observation, screen.hud
    if hud is None or not hud.frame_id or hud.frame_id != frame.frame_id:
        return None

    def seen(key):
        reading = hud.read(key)
        if reading.kind == 'observed' and reading.source not in ('prior_accepted', 'score_fallback'):
            return reading.value
        return None

    visible = set(frame.hand)
    forms = {}
    for form, aliases in rules.cards.items():
        for alias in visible.intersection(aliases):
            forms.setdefault(alias, set()).add(form)
    hand = []
    for slot, cid in enumerate(frame.hand):
        candidates = forms.get(cid, ())
        bases = {wire for wire, _ in candidates}
        card = next(iter(bases)) if len(bases) == 1 else None
        grade = next(iter(candidates))[1] if len(candidates) == 1 else None
        if slot in frame.estimated_upgrade_slots or (grade and slot not in frame.explicit_upgrade_slots):
            grade = None
        hand.append(_card(slot, card, grade, keys))

    slots = seen('drink_slots')
    drinks = None if slots is None else []
    for slot, (status, cid, _) in enumerate(slots or ()):
        if status != 'EMPTY':
            wire = rules.drink_forms.get(cid) if status == 'OCCUPIED' else None
            drinks.append(_drink(slot, wire, keys))
    statuses = seen('statuses')
    remaining, dial, extra = seen('remaining_turns'), seen('turn_dial'), seen('extra_turns')
    if remaining is None and type(dial) is int and type(extra) is int:
        remaining = dial + extra
    return dict(hand=hand, drinks=drinks, hp=_value(seen('stamina')), genki=_value(seen('genki')),
                remaining_turns=_value(remaining), turn_dial=_value(dial),
                extra_turns=_value(extra), attr=_value(seen('attribute')),
                multiplier_permil=_value(seen('verified_permil') or seen('visible_permil')),
                score=_value(seen('score')) if frame.rejected_score is None else None,
                buffs=None if statuses is None else {k: _value(v) for k, v in statuses},
                stance=_stance(seen('stance')))


def screen_view(frame, state, keys):
    """Use the corrected screen hand, without the brain's retained or estimated values."""
    rows = {row['slot']: row for row in frame.hand or ()}
    hand = []
    for slot in range(len(frame.cards)):
        row = rows.get(slot, {})
        hand.append(_card(slot, row.get('card_id'), row.get('upgrade'), keys))
    # When votes disagree Hiro can retain a historical value. Do not export
    # that history as a new visual reading, even if a single vote matches it.
    pct = frame.raw.get('multiplier_pct')
    votes = frame.raw.get('multiplier_votes')
    permil = pct * 10 if type(pct) is int and votes and tuple(votes) == (pct, pct) else None
    return dict(hand=hand, drinks=[_drink(slot, wire, keys) for slot, wire in frame.drink_slots],
                hp=_value(frame.hp), genki=_value(frame.genki), remaining_turns=_value(frame.remaining),
                score=_value(frame.score) if frame.score == state.score else None,
                attr=_value(frame.raw.get('attr')), stance=_stance(frame.raw.get('stance')),
                multiplier_permil=permil)
