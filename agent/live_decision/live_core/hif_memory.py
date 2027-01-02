"""HIF opening triggers, resolved once per real examination.

Uses Hiro df0d2ae9 search/loadout.start_skills, bench_bridge/advisor and
sim/screen_source opening semantics with GKH's physical card identities.
"""

import json
from functools import cache
from collections import Counter

from agent.production.search import loadout

from .finals import HIF_STAGES


@cache
def by_active():
    return {spec.active: spec for spec in loadout.hif_memory_skills().values()}


def active_memory(entry):
    trigger = entry.get('trig') or {}
    return by_active().get(trigger.get('enchant_id'))


def consumed_draw(native, trial, played):
    """Only the trigger belonging to the card just played can explain a memory draw."""
    info = native.card_info(played)
    effect = loadout.memory_by_card().get(info[0]) if info else None
    if not effect or not effect.draw:
        return 0

    def charges(engine):
        rows = json.loads(engine.export_json())['status']['effects']
        return sum(t['limit_count'] for row in rows if (t := row.get('trig')) and t.get('enchant_id') == effect.active)

    return max(0, charges(native) - charges(trial)) * effect.draw


def _exam_rows(path, label):
    """A retry can reuse an exam label and deal the very same hand.

    The retry note is durable, including on the unclassified frame between
    the ranking and the next attempt. A Maa process restart is not a retry.
    """
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            exam = ((row.get('state') or {}).get('exam_session') or {}).get('label')
            for note in row.get('notes') or ():
                if ('使用再挑戦' in note and '未确认重开' not in note
                        and (note.startswith(label + ' ') or label == exam and note.startswith('本战'))):
                    yield None
                    break
            if exam == label:
                yield row


def last_consumed_drink(path, label, prior, forms, *, appended=False):
    """Only the most recent successful action in this exam can explain an empty bottle."""
    last = None
    try:
        for entry in _exam_rows(path, label):
            if entry is None:
                last = None
                continue
            execution = entry.get('execution') or {}
            if execution.get('ok') is True and execution.get('page_before') == 'HIF_EXAM':
                last = (execution['action'], entry['observation']['fields'])
        if not last or last[0].get('kind') != 'UseDrink':
            return None
        action, fields = last
        hand = tuple(row['card_id'] for row in fields['hand'])
        if fields['remaining_turns'] != prior.turns:
            return None
        if appended:
            if (not hand or len(hand) >= len(prior.hand) or prior.hand[:len(hand)] != hand
                    or fields['score'] > prior.score):
                return None
        elif fields['score'] != prior.score or hand != prior.hand:
            return None
        bottles = {row['slot']: row['drink_id'] for row in fields['drinks']}
        wire = bottles.pop(action['args']['slot'])
        if wire and bottles == {i: forms[cid] for i, cid in prior.drinks}:
            return wire, fields['hp']
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def _opening_icons(slots):
    for row in slots:
        if row.kind == 'enchant' and not row.effect_type:
            if row.faint or row.alternatives:
                yield {}
            else:
                yield dict(card_id=row.card_id, value=row.value, unit=row.unit)


def bind_opening(battle):
    """Use the same native setup for the two HIF segments, including saved-set selections."""
    rules = getattr(battle, 'native_rules', None)
    screen = getattr(battle, 'live_screen', None)
    if rules is None or screen is None or battle.label not in HIF_STAGES:
        return
    frame = screen.observation
    plan = getattr(battle, 'memory_plan', None)
    plan = plan() if callable(plan) else plan
    registered = tuple(rules.start_enchants or ())
    skills = loadout.hif_memory_skills()
    outer = {spec.opening: key for key, spec in skills.items()}
    # ChinAI already carries verified outer enchants. Keep non-memory triggers
    # intact, including several grants of the same customized P item.
    planned = tuple(outer[key] for key in registered if key in outer) or loadout.memory_skills_from_plan(plan)
    other = [key for key in registered if key not in outer]
    run = battle.session.state
    exam = getattr(run, 'exam_session', None)
    first = (frame.turns == battle.loadout.overview.turns
             and (getattr(exam, 'label', None) != battle.label or (exam.turn or 1) <= 1)
             and (getattr(battle, 'opening_panel', None) or {}).get('current_turn') in (None, 1))
    selected = loadout.start_skills(planned, _opening_icons(frame.status_slots), first=first)
    if battle.entry.produce == 'produce-007':
        grants = loadout.next_exam_enchants(getattr(run, 'produce', None) or {}, battle.entry.idol)
        existing = Counter(other)
        for grant in grants:
            if existing[grant]:
                existing[grant] -= 1
            else:
                other.append(grant)
    if selected or other:
        rules.start_enchants = (*other, *(skills[key].opening for key in selected))


def _recorded_opening(path, saved, played, rules):
    """Read only this exam's first icons and its accepted physical plays."""
    opening = None
    logged = []
    last = None
    for entry in _exam_rows(path, saved['label']):
        if entry is None:
            opening = last = None
            logged.clear()
            continue
        state = entry.get('state') or {}
        exam = state.get('exam_session') or {}
        observation = entry.get('observation') or {}
        if ((observation.get('page') or {}).get('name') != 'HIF_EXAM'
                or (state.get('produce') or {}).get('mode') != saved['binding']['exam']['produce']):
            continue
        fields = observation.get('fields') or {}
        if opening is None and exam.get('turn') == 1 and fields.get('remaining_turns') == saved['binding']['turns']:
            opening = loadout.start_skills((), fields.get('statuses'), first=True)
        execution = entry.get('execution') or {}
        if execution.get('ok') is not True:
            continue
        action = execution.get('action') or {}
        last = None
        if action.get('kind') == 'PlayCard':
            hand = {c['slot']: c['card_id'] for c in fields['hand']}
            logged.append(hand.pop(action['args']['slot']))
            last = fields['remaining_turns'], [hand[slot] for slot in sorted(hand)]
    if not opening or last != (saved['frame'][0], saved['frame'][5]) or len(logged) != len(played):
        return ()
    forms = {cid: wire for (wire, _), ids in rules.cards.items() for cid in ids}
    return opening if [forms.get(cid) for cid in logged] == played else ()


def restore_late_memory(battle, saved, prior, fresh):
    """Repair a missing opener only on positive evidence of this turn's delayed draw.

    Work on the pending copy. The normal receipt path must still establish
    that no new play occurred before it can commit the resulting position.
    """
    if (saved.get('start_enchants') or not saved.get('run') or saved['run'] != getattr(battle, 'position_owner', None)
            or fresh is None
            or prior.stamina != fresh.observation.stamina or not battle._late_hif_deal(prior, fresh)):
        return saved
    data = json.loads(saved['native'])
    status = data['status']
    if not data['turn_card_play_count'] or not data['play_log'] or any(map(active_memory, status['effects'])):
        return saved
    played = [data['cards'][i]['card_id'] for i in data['play_log']]
    rules = battle.native_rules
    try:
        keys = _recorded_opening(battle.position_path.with_name('steps.jsonl'), saved, played, rules)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return saved
    skills = [loadout.hif_memory_skills()[key] for key in keys]
    counts = Counter(played)
    previous = next((skill for skill in skills if skill.card == played[-1]), None)
    if (not previous or counts[previous.card] > previous.uses
            or previous.draw != len(fresh.observation.hand) - len(prior.hand)):
        return saved

    # Materialize the triggers with the normal setup. No historical action
    # or random draw is executed on the live copy.
    opened = rules.new_exam(None, rules.master, 0, deck=[], skills=keys, max_stamina=data['max_stamina'],
                            stamina=data['stamina'], plan_type=data['plan_type'], turn_types=data['turn_types'],
                            exam_type=data['exam_type'])
    startup = rules.to_native(opened)
    startup.advance()
    for row in json.loads(startup.export_json())['status']['effects']:
        if skill := active_memory(row):
            row['trig']['limit_count'] = max(0, skill.uses - counts[skill.card])
            status['create_count'] += 1
            row['uid'] = status['create_count']
            status['effects'].append(row)
    data['counters']['totalDrawCardCount'] += previous.draw
    return dict(saved, native=json.dumps(data), start_enchants=[s.opening for s in skills])
