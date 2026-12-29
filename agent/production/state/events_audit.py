"""按本段成功的行动与次日日程核对收益。审计口径参考 matto49/hiro-gakumas-hero
df0d2ae9 state/events_audit.py (AGPL-3.0-or-later)。
"""

from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import asdict

from agent.production.loop.ledger import steps_of, recorded_action

from .events import SUPPORT_SLACK, predict, make_event, check_value
from .produce import ATTRS, SELECTION

FIELDS = (*[f'produce.params.{attr}' for attr in ATTRS], 'produce.stamina', 'produce.produce_point', 'produce.star')
OPTION_EVENT = {'training': 'LESSON', 'class': 'STUDY', 'outing': 'OUTING', 'gift': 'GIFT', 'rest': 'REST'}


def _choice(page, fields, args):
    from agent.production.brain.event_choices import _event_roles

    index = args.get('select')
    if index is None or not fields.get('choices'):
        return None
    roles = _event_roles(fields['choices'])
    if index == roles['trouble']:
        return 'trouble'
    if page == 'OUTING':
        return 'paid' if index == roles['paid'] else 'free'
    return 'A' if roles['plain'] and index == roles['plain'][0] else 'B'


def _compare(trace, before, after, kind, args, receipts):
    for forecast in predict({'produce': before}, make_event(kind, args)):
        for key in FIELDS:
            if key not in forecast.fields or key == 'produce.produce_point' and receipts['CONSULT']:
                continue
            got = after
            for field in key.split('.')[1:]:
                got = got.get(field) if isinstance(got, dict) else None
            if got is None:
                continue
            expected = {name: val for name, val in asdict(forecast.fields[key]).items() if val is not None}
            cards = receipts['SELECT_CARD']
            if key == 'produce.star' and cards:
                low = expected.get('min', expected.get('value'))
                high = expected.get('max', expected.get('value'))
                expected.pop('value', None)
                expected.update(min=low + cards * 10, max=high + cards * 20, exact=False)
            if key.startswith('produce.params.') and 'max' in expected:
                expected['max'] += cards * SUPPORT_SLACK['card'] + receipts['SELECT_DRINK'] * SUPPORT_SLACK['drink']
            ok = check_value(expected, got)
            yield dict(trace=trace, day=before['step'], event=kind, args=args, field=key, expect=expected, observed=got,
                       verdict='consistent' if ok else 'mismatch', excess=got - (expected.get('value', expected.get('min')) or 0))


def _days(directory, until):
    # 只保留当前日程的决策与领取次数。重入同一日以最后完成的行动为准。
    active = None
    for step in steps_of([directory]):
        state = step.get('state') or {}
        page = (state.get('page') or {}).get('name')
        prod = state.get('produce') or {}
        day = prod.get('step')
        if prod.get('mode') not in (None, SELECTION):
            active = None
            continue
        if page == 'ACTION_SELECT' and active and day is not None and day != active[0]['step']:
            before, kind, arguments, receipts = active
            if day == before['step'] + 1:
                yield from _compare(directory.name, before, prod, kind, arguments, receipts)
            active = None
        if active and page == 'CONSULT':
            active[3]['CONSULT'] += 1
        receipt = step.get('execution') or {}
        planned = (step.get('decision') or {}).get('action') or {}
        if receipt.get('ok') is not True or not planned:
            continue
        action = recorded_action(planned, receipt.get('action'))
        args = action.get('args') or {}
        if page == 'ACTION_SELECT' and action['kind'] == 'ProduceNext':
            active = None
            kind = OPTION_EVENT.get(args.get('option'))
            if kind and day and (until is None or day <= until):
                active = dict(prod, mode=SELECTION), kind, dict(attr=args.get('attr'), sp=args.get('sp')), Counter()
        elif active and page in ('STUDY', 'OUTING'):
            if choice := _choice(page, state.get('page_fields') or {}, args):
                active[2]['choice' if page == 'STUDY' else 'tier'] = choice
        elif active and page in ('SELECT_CARD', 'SELECT_DRINK') and action['kind'] == 'ActivateEffect':
            active[3][page] += 1


def audit(trace_dirs, until=6):
    rows = [row for directory in trace_dirs for row in _days(Path(directory), until)]
    total = Counter(row['verdict'] for row in rows)
    report = dict(total=dict(total), rate=total['consistent'] / max(1, len(rows)), rows=rows)
    for key in ('field', 'event'):
        counts = defaultdict(Counter)
        for row in rows:
            counts[row[key]][row['verdict']] += 1
        report[key + 's'] = {name: dict(values) for name, values in counts.items()}
    return report
