"""HIF admission, per-exam evidence and the handoff to the interval shop."""

import re
import json
from bisect import bisect_left, bisect_right

from ..hif_result import HIF_FINAL_OUTCOMES

ATTRS = ('Vo', 'Da', 'Vi')
HIF_STAGES = {
    'qualify-1': ('produce-007', 'mid1'),
    'qualify-2': ('produce-007', 'mid2'),
    'qualify-3': ('produce-007', 'final'),
    'r1': ('produce-008', 'mid1'),
    'r2': ('produce-008', 'final'),
}
HIF_MODES = frozenset(produce for produce, _ in HIF_STAGES.values())


def first_round_recorded(trace):
    """Maa resumes by appending to this run's main segment, never a sibling run."""
    if trace.r1_recorded:
        return True
    try:
        with (trace.dir / 'steps.jsonl').open('rb') as records:
            for line in records:
                if b'HIF_FINALS_RANKING' not in line or b'round_result' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                for obs in (row.get('observation') or {}, *(row.get('observations_before') or ()),
                            *(row.get('observations_after') or ())):
                    fields = obs.get('fields') or {}
                    if ((obs.get('page') or {}).get('name') == 'HIF_FINALS_RANKING'
                            and fields.get('kind') == 'round_result'
                            and fields.get('round_result') != 2 and fields.get('finals_round') != 2):
                        trace.r1_recorded = True
                        return True
    except OSError:
        pass
    return False


def qualifier_number(count, participants, briefing):
    """A live cutoff names the exam. A briefing only advances a lagging counter."""
    observed = {128: 1, 64: 2, 32: 3}.get(participants)
    if observed is not None:
        return observed
    if type(briefing) is int and count < briefing <= 3:
        return briefing
    return min(count, 3)


def schedule_label(label, panel):
    if not label.startswith('qualify-'):
        return label
    numbers = {int(n) for n in re.findall(r'選[抜拔]試験\s*([1-3１-３])', panel.get('pass_text') or '')}
    return f'qualify-{numbers.pop()}' if len(numbers) == 1 else label


def qualifier_result(fields):
    number, passed, score = fields.get('exam_no'), fields.get('passed'), fields.get('score')
    if type(number) is not int or number not in (1, 2, 3) or type(passed) is not bool:
        return None
    if score is None and passed:
        return None
    return dict(exam=number, rank=fields.get('rank'), passed=passed, score=score)


def observed_finals_round_score(page, number):
    """Only the player's displayed increment settles this round, including zero."""
    if type(number) is not int or number not in (1, 2):
        return None
    if page.get('kind') == 'final':
        if number != 2 or page.get('finals_round') != 2:
            return None
    elif (page.get('kind') != 'round_result' or page.get('round_result') != number
          or page.get('finals_round') not in (None, number)):
        return None
    score = page.get('round_score')
    if score is None:
        return None
    result = dict(rank=page.get('rank'), score=score)
    if page['kind'] == 'final':
        if page.get('score') is not None:
            result['cumulative_score'] = page['score']
        if outcome := HIF_FINAL_OUTCOMES.get(page.get('outcome')):
            result['outcome'] = outcome
    return result


def with_player_gain(page, gain):
    """Keep the three views read by the handoff, standings and retry in sync."""
    rows = [{**row, 'round_score': gain, 'gain': gain} if row.get('me') else row
            for row in page.get('entries') or ()]
    return {**page, 'my_gain': gain, 'round_score': gain, 'entries': rows}


def _positive(values):
    return {key: value for key, value in (values or {}).items()
            if key in ATTRS and type(value) is int and value > 0}


def restore_opening_briefing(session, label):
    """Restore the last pre-play briefing only for the same visible finals opening."""
    from agent.production.loop.ledger import steps_of

    trace = getattr(session, 'trace', None)
    current = getattr(getattr(session, 'state', None), 'exam_session', None)
    if (label not in ('r1', 'r2') or getattr(trace, 'mode', None) != 'main'
            or not getattr(trace, 'dir', None) or getattr(session, 'resume_broken', False)
            or current is None or getattr(current, 'label', None) not in (None, label)
            or getattr(current, 'brief_exam_no', None) is not None):
        return
    # The opening can fail before the first native checkpoint. Keep the
    # briefing from that exact segment, never a prior round or sibling run.
    last = None
    try:
        for last in steps_of([trace.dir]):
            pass
    except OSError:
        return  # An unavailable briefing still permits HUD-based rates.
    if not last or ((last.get('observation') or {}).get('page') or {}).get('name') != 'EXAM':
        return
    saved = ((last.get('state_after') or last.get('state') or {}).get('exam_session') or {})
    if (saved.get('label') == label and saved.get('turn') == 0 and saved.get('last_remaining') is None
            and saved.get('brief_exam_no') is None and isinstance(saved.get('brief_permil'), dict)):
        rates = _positive(saved['brief_permil'])
        if rates:
            current.brief_permil = rates | _positive(getattr(current, 'brief_permil', None))


def observed_multipliers(label, state, panel):
    """A schedule may fill or correct a briefing, never an earlier qualifier."""
    briefing = getattr(state, 'exam_session', None)
    number = getattr(briefing, 'brief_exam_no', None)
    brief = _positive(getattr(briefing, 'brief_permil', None))
    if number is not None and label != f'qualify-{number}':
        brief = {}
    schedule = _positive((panel or {}).get('permil'))
    sources = {key: 'briefing' for key in brief}
    sources.update({key: 'schedule' for key in schedule})
    return {**brief, **schedule}, sources


def _account_correction(rule, base, bonus, observed):
    # Percentage rounding can make multiple account values indistinguishable.
    # Intersect their exact inverse ranges. Do not select a midpoint or median.
    if len(observed) < 2:
        return None
    lower, upper = 0, rule.A_MAX + 1
    for key, value in observed.items():
        possible = range(lower, upper)

        def multiplier(account):
            return rule.effective(base[key], account, bonus)

        start = bisect_left(possible, value, key=multiplier)
        end = bisect_right(possible, value, key=multiplier)
        if start == end:
            return None
        lower, upper = lower + start, lower + end
    return lower if upper == lower + 1 else None


def resolve_multipliers(label, produce, base, observed, sources):
    """Retain the existing master fallback unless the missing factors are known."""
    values = dict(zip(ATTRS, base, strict=True))
    origins = dict.fromkeys(ATTRS, 'base')
    star = produce.get('star')
    account = produce.get('audition_bonus_permil')
    if type(account) is not int or account < 0:
        account = None
    correction = None
    if type(star) is int and star >= 0 and all(values.values()):
        from agent.production.bench_bridge import hif_permil as rule
        bonus = rule.star_bonus(label, star)
        correction = _account_correction(rule, values, bonus, observed)
        if correction is not None:
            account = correction
            # Before the star cap a stale star observation could explain the
            # difference. Never carry that adjustment into another exam.
            if bonus == rule.S_MAX:
                produce['audition_bonus_permil'] = correction
        if account is not None:
            values = {key: rule.effective(value, account, bonus) for key, value in values.items()}
            origins = dict.fromkeys(ATTRS, 'derived')
    values.update(observed)
    origins.update(sources)
    return tuple(values.values()), tuple(origins.values()), correction


def interval_purchase_origin(snapshot, current, observation, decision, execution, pending):
    """Recover only the original shelf input when a nested drink swap replaced it."""
    if (snapshot is None or observation is not snapshot[0] or not execution.ok or decision is None
            or not pending or pending.get('page') != 'HIF_ROUND_INTERVAL'
            or pending.get('segment') != 'main' or pending.get('sdk_success') is not True):
        return None
    _, original = snapshot
    if (current.page.name not in ('PDRINK_MAX', 'PDRINK_MAX_CONFIRM')
            or current.exam_session.label not in (None, 'r1')
            or original.exam_session.label != current.exam_session.label):
        return None
    # Preserve the real pre-purchase state as the decision input only. The
    # nested discard and any intervening observations remain in current.
    item = pending.get('item') or {}
    index = item.get('index')
    if not item.get('drink_id') or index is None:
        return None
    for action in (decision.action, execution.action):
        if action.kind.value != 'IntervalBuy' or action.args.get('index') != index:
            return None
    drinks = (original.page_fields.get('interval') or {}).get('drinks') or ()
    if any(row.get('index') == index and row.get('drink_id') == item['drink_id']
           and row.get('price') == item.get('price') and not row.get('purchased') for row in drinks):
        return original
    return None


def save_interval(session, *, drinks, permil, max_hp):
    """Use the campaign's existing context file and its already reviewed deck."""
    from agent.production.state import finals_context as finals
    context = finals.CONTEXT
    deck = None
    if not context.get('deck') and 'produce.deck' not in session.state.pending_review:
        rows = (session.state.produce or {}).get('deck') or ()
        deck = [(row['card_id'], int(row.get('upgrade') or 0)) for row in rows
                if isinstance(row, dict) and row.get('card_id')] or None
    if drinks is None:
        context.pop('drinks', None)
    finals.note_exam('r1', deck=deck, drinks=drinks, max_hp=max_hp,
                     permil={**_positive(permil), **(context.get('permil') or {})},
                     trace_dir=session.trace.dir)
    # The finals use a ranking page, which does not clear the qualification
    # briefing in the route reducer. Its readings belong to R1 alone.
    if (briefing := getattr(session.state, 'exam_session', None)) is not None:
        briefing.brief_permil = None


def note_exam(host, label, state, memory, result):
    """Pass the last actual R1 inventory to the shop only after settlement."""
    if label != 'r1' or result is None or state is None or (session := getattr(host, 'session', None)) is None:
        return
    bottles = getattr(state, 'drinks', None)
    drinks = None if bottles is None else [getattr(drink, 'drink_id', None) for drink in bottles]
    if drinks and not all(drinks):
        drinks = None
    measured, _ = observed_multipliers(label, session.state, getattr(host, 'opening_panel', None))
    observed = {**_positive(getattr(memory, 'attr_permil', None)), **measured}
    max_hp = getattr(memory, 'max_hp', None) or getattr(getattr(host, 'entry', None), 'max_stamina', None)
    save_interval(session, drinks=drinks, permil=observed, max_hp=max_hp)
    return (tuple(drinks) if drinks is not None else None, tuple(observed.get(key) for key in ATTRS), max_hp)
