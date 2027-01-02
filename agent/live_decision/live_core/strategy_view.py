"""Device-free strategy input, derived from the same native view as model adapters.

The engine owns its complete position. In particular no RNG, raw card-array index,
unseen pile order, outstanding UI job or hypothetical rollout crosses this boundary.
"""
from __future__ import annotations

from dataclasses import fields, replace, dataclass

from ..high_score.contracts import DeckKnowledge, DecisionRequest
from ..high_score.policy_factory import mode_for_exam


def _values(rows):
    """Keep nested model rows immutable and detached from the live session."""
    return tuple(_values(value) if isinstance(value, (list, tuple)) else value for value in rows)


@dataclass(frozen=True, slots=True)
class CardFacts:
    instance: str
    wire: str
    grade: int
    permanent: int
    temporary: int
    support: int
    custom: tuple
    growth: tuple
    plays: int


@dataclass(frozen=True, slots=True)
class ExamFacts:
    mode: str | None
    produce: str | None
    label: str | None
    step: str | None
    idol: str | None
    layer: int | None
    stage: str | None
    criteria: tuple | None
    permil: tuple | None
    multiplier_sources: tuple | None
    # Absolute, one-based turns; None is unobserved. The forecast is a
    # distinct relative tail, starting at the current turn.
    observed_types: tuple
    forecast: tuple
    unread_cards: int | None
    cards: tuple[CardFacts, ...] | None = None
    played: tuple | None = None
    played_guids: tuple | None = None
    start_enchants: tuple | None = None
    enchants: tuple | None = None
    item_uses: tuple | None = None
    stance: tuple | None = None
    status: tuple | None = None
    timers: tuple | None = None
    costs: tuple | None = None
    play_counts: tuple | None = None
    memory: tuple | None = None
    resumed: bool = False


@dataclass(frozen=True, kw_only=True)
class StrategyRequest(DecisionRequest):
    """The host's v2 request plus public facts for algorithms that opt into the common interface."""

    facts: ExamFacts


def _request(request, facts):
    values = {field.name: getattr(request, field.name) for field in fields(DecisionRequest)}
    state = request.state
    deck = state.deck
    if deck.knowledge != DeckKnowledge.KNOWN_ORDER:
        n = deck.known_top_count
        tail = tuple(sorted(deck.draw_pile[n:], key=lambda card: card.instance_id))
        all_cards = tuple(sorted(deck.all_cards, key=lambda card: card.instance_id))
        if tail != deck.draw_pile[n:] or all_cards != deck.all_cards:
            deck = replace(deck, draw_pile=deck.draw_pile[:n] + tail, all_cards=all_cards)
    # These are displayed abilities, never engine setup instructions. Native
    # rules were already initialized once and restore their own trigger counts.
    if facts.memory is not None:
        abilities = tuple(dict.fromkeys(row[0] for row in facts.memory))
        if abilities:
            state = replace(state, memory_abilities=abilities, persistent_effects_initialized=True)
    if deck is not state.deck:
        state = replace(state, deck=deck)
    values['state'] = state
    if deck.knowledge is DeckKnowledge.UNKNOWN:
        cap = request.capabilities
        values['capabilities'] = replace(cap, reason_codes=tuple(dict.fromkeys((*cap.reason_codes, 'deck_composition_unknown'))))
    return StrategyRequest(**values, facts=facts)


def _item_counts(rules, snapshot):
    # A single item can have several independent triggers. Never add their
    # charges or promote a missing counter to unlimited use.
    result = []
    for local, wire in rules.items:
        rows = []
        for effect in snapshot['status']['effects']:
            trigger = effect.get('trig') or {}
            if (trigger.get('source') or {}).get('item') == wire:
                rows.append((trigger.get('enchant_id'), trigger.get('limit_count')))
        result.append((local, wire, tuple(rows) or None))
    return tuple(result)


def _memory(session, snapshot):
    if session.exam.get('produce') not in ('produce-007', 'produce-008'):
        return ()
    from .hif_memory import by_active

    skills = by_active()
    starts = set(session.rules.start_enchants or ())
    remaining = {}
    for row in snapshot['status']['effects']:
        trigger = row.get('trig') or {}
        if (key := trigger.get('enchant_id')) in skills:
            remaining[key] = trigger.get('limit_count')
    return tuple((skill.ability, skill.level, skill.card, skill.active, remaining.get(skill.active))
                 for skill in skills.values() if skill.opening in starts or skill.active in remaining)


def _cards(session, snapshot, request):
    refs = {ref.instance_id for ref in request.state.deck.all_cards}
    result = []
    for row in snapshot['cards']:
        if row['guid'] not in refs:
            continue
        c = session.rules.uiobs.card_spec(row, session.customize_ids)
        result.append(CardFacts(row['guid'], c['id'], c['u'], row['base_upgrade'], row['tmp_upgrade'],
                                len(row.get('support_upgrades') or ()), _values(c.get('c', ())),
                                tuple(c.get('g', ())), row.get('play_count', 0)))
    return tuple(sorted(result, key=lambda c: c.instance))


def observed_request(session, request):
    """Read only a committed native state, never a trial or the next random draw."""
    from ..high_score.exam_models import model_view

    snapshot, view = session.project_view((), version=2)
    exam = session.exam
    public = model_view(session, view, session.native.limit_turn)['exam']
    attrs = list(public['types'])
    state = request.state
    if not exam.get('lesson') and state.turn_attributes:
        from .schedule import ATTRIBUTES

        if len(attrs) < state.turn:
            attrs.extend([None] * (state.turn - len(attrs)))
        attrs[state.turn - 1] = tuple(ATTRIBUTES.values()).index(state.turn_attributes[0]) + 1
    stage = getattr(session.rules.stage, 'identity', None)
    layer = getattr(session, 'layer', None) if exam.get('produce') == 'tower' else None
    if exam.get('produce') == 'tower' and layer is None and stage and stage.rpartition('-stage_')[2].isdecimal():
        layer = int(stage.rpartition('-stage_')[2])
    facts = ExamFacts(
        mode=mode_for_exam(exam.get('produce')), produce=exam.get('produce'), label=session.exam_label,
        step=exam.get('step'), idol=exam.get('idol'), layer=layer, stage=stage,
        criteria=tuple(exam['crit']) if exam.get('crit') is not None else None,
        permil=None if exam.get('lesson') else tuple(public['permil']),
        multiplier_sources=session.multiplier_sources,
        observed_types=tuple(attrs), forecast=state.turn_attributes, unread_cards=session.unread_formation_cards,
        cards=_cards(session, snapshot, request),
        played=tuple((row['id'], row['u'], _values(row.get('c', ())), tuple(row.get('g', ()))) for row in view['played']),
        played_guids=tuple(snapshot['cards'][i]['guid'] for i in snapshot['play_log']),
        start_enchants=tuple(session.rules.start_enchants or ()), enchants=_values(view['ench']),
        item_uses=_item_counts(session.rules, snapshot), stance=_values(view['stance']),
        status=_values(view['status']), timers=_values(view['timers']), costs=_values(view['costs']),
        play_counts=_values(view['pcount']), memory=_memory(session, snapshot),
        resumed=getattr(session, 'from_checkpoint', False))
    return _request(request, facts)


def offline_request(request, context):
    """Keep an absent observation unknown. Python rules still expose their own typed effects."""
    if hasattr(request, 'facts'):
        return request
    produce = getattr(context, 'produce', None)
    criteria = getattr(context, 'criteria', None)
    permil = getattr(context, 'permil', None)
    state = request.state
    # The model's turn_types can include a prediction. Preserve only explicitly
    # observed positions and this turn's known attribute.
    size = max(state.turn, state.turn + state.turns_remaining - 1)
    schedule = getattr(context, 'observed_types', None)
    known = list(schedule[:size]) if schedule else []
    known.extend([None] * (size - len(known)))
    if state.turn_attributes:
        from .schedule import ATTRIBUTES

        known[state.turn - 1] = tuple(ATTRIBUTES.values()).index(state.turn_attributes[0]) + 1
    return _request(request, ExamFacts(
        mode=mode_for_exam(produce), produce=produce, label=getattr(context, 'label', None),
        step=getattr(context, 'step', None), idol=getattr(context, 'idol', None),
        layer=getattr(context, 'layer', None), stage=getattr(context, 'stage_id', None),
        criteria=tuple(criteria) if criteria is not None else None,
        permil=tuple(permil) if permil is not None else None,
        multiplier_sources=(getattr(context, 'source', None),) * 3 if permil is not None else None,
        observed_types=tuple(known), forecast=state.turn_attributes,
        unread_cards=None if state.deck.knowledge is DeckKnowledge.UNKNOWN else 0))
