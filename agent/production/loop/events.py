"""GKH 培育动作与观测入账。

事件与互验契约参照 matto49/hiro-gakumas-hero df0d2ae9 loop/events.py (AGPL-3.0-or-later)。
换卡采用 GKH 原培育宿主的实际换出回执，按同局范围分隔未完成的两阶段选择。
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace

from agent.production.contracts import Check, Event, Expect, Source, Prediction
from agent.production.state.produce import card_position, reviewed_deck
from agent.production.state.invariants import provisional, check_invariants

from .reduce import SECTION, MAX_CONFLICTS, reduce

LEDGER_KEEP = 200
PAIR_WINDOW = 8
CAP_NEAR = 0.8
_DECK = 'produce.deck'
_INCOMING = ContextVar('gkh_exchange_card', default=None)


class _PendingPick:
    def clear(self):
        _INCOMING.set(None)


_CHANGE_IN = _PendingPick()


@contextmanager
def exchange_scope():
    token = _INCOMING.set(None)
    try:
        yield
    finally:
        _INCOMING.reset(token)


def _at(rows, index):
    if isinstance(index, str) and index.isdecimal():
        index = int(index)
    if type(index) is int and rows and 0 <= index < len(rows):
        return rows[index] or {}
    return {}


def _pitem_selection(fields, args, old, emit):
    selected = _at(fields.get('pitems'), next(iter(args.get('pick_indexes') or ()), None))
    if not selected:
        return
    if selected.get('pitem_id'):
        emit('PITEM_ACQUIRE', item_id=selected['pitem_id'])
    elif selected.get('custom') and not selected.get('name'):
        if old:
            emit('PITEM_CUSTOMIZE', item_id=old, replaces=old, unread=True)
    else:
        from agent.production.brain import pitem

        if (parsed := pitem.parse(selected)) and (new := pitem.custom_id(parsed)):
            emit('PITEM_CUSTOMIZE', item_id=new, replaces=old)


def _shop(fields, args, prod, interval, emit):
    if not interval and args.get('service') == 'delete':
        # 对话框结束后，执行侧可能用实际删除对象修正了决策。
        row = args if args.get('card_id') else _at(prod.get('deck'), args.get('card_index'))
        emit('CARD_DELETE', source='consult', card_id=row.get('card_id'), upgrade=row.get('upgrade'))
        return
    if 'index' not in args:
        return
    if interval:
        shelf = fields.get('interval') or {}
        row = next((item for group in ('cards', 'drinks') for item in shelf.get(group) or ()
                    if item.get('index') == int(args['index'])), {})
        if not (row.get('card_id') or row.get('drink_id')):
            return
    else:
        row = _at(fields.get('shelf'), args['index'])
    emit('SHOP_BUY', kind='card' if row.get('card_id') else 'drink', source='interval' if interval else None,
         **{key: row.get(key) for key in ('card_id', 'upgrade', 'drink_id', 'price')})


def _exchange(args, emit):
    incoming = args.get('card_id') or _INCOMING.get()
    _CHANGE_IN.clear()
    if args.get('cancel') or not (old := args.get('remove_card_id')):
        return
    from agent.production.produce import card_ops

    actual = card_ops.LAST_CHANGED or {}
    level = actual.get('upgrade') if actual.get('card_id') == old else None
    if type(level) is not int:
        level = None
    # 第一页候选和决策中的等级都不能证明换出等级。缺回执时由牌组复核接手。
    emit('CARD_CHANGE', remove_card_id=old, remove_upgrade=level, card_id=incoming, upgrade=level)


def events_from_step(page, action, ok, page_fields, produce, *, seq):
    """只消费完成的动作。页内索引取自执行前的候选，后续货架可能已售空。"""
    if not ok or not action:
        return []
    from agent.route.chinai77 import current_campaign

    advisor = current_campaign()
    fields, prod = page_fields or {}, produce or {}
    kind, args = action.get('kind'), action.get('args') or {}
    candidates = fields.get('candidates') or ()
    events = []

    def emit(name, **facts):
        payload = {key: value for key, value in facts.items() if value is not None}
        events.append(Event(seq=seq, kind=name, origin='action', args=payload, ref={'decision_seq': seq}))

    if page in ('ACTION_SELECT', 'SELECT_PITEM'):
        bag = next((item for item in prod.get('items') or () if str(item).startswith('customize_pitem-')), None)
        if page == 'ACTION_SELECT' and kind == 'ProduceNext' and bag:
            from agent.production.brain.pitem import day_trigger

            day = prod.get('step')
            emit('PITEM_TRIGGER', trigger=day_trigger(args.get('step_type')), day=day if day is not None else f'seq{seq}')
        elif page == 'SELECT_PITEM' and kind == 'ActivateEffect':
            _pitem_selection(fields, args, bag, emit)
    elif page == 'SKILL_CARD_CHANGE_1' and kind == 'ChangeCard':
        choice = _at(candidates, args.get('pick_index'))
        _INCOMING.set(None if args.get('cancel') else choice.get('card_id'))
    elif page == 'SKILL_CARD_CHANGE_2' and kind == 'ChangeCard':
        _exchange(args, emit)
    elif page == 'SELECT_CARD' or (page == 'SKILL_CARD_CHANGE_1' and advisor is not None):
        if kind == 'Reroll':
            emit('CARD_REROLL')
        elif kind == 'ExcludeCard':
            row = _at(candidates, args.get('pick_index'))
            emit('CARD_EXCLUDE', card_id=row.get('card_id'))
        elif kind == 'ActivateEffect' and page == 'SELECT_CARD':
            for index in args.get('pick_indexes') or ():
                if row := _at(candidates, index):
                    emit('CARD_ACQUIRE', card_id=row.get('card_id'), upgrade=row.get('upgrade'))
    elif (page, kind) in {('CONSULT', 'ShopBuy'), ('HIF_ROUND_INTERVAL', 'IntervalBuy')}:
        _shop(fields, args, prod, page == 'HIF_ROUND_INTERVAL', emit)
    elif page in ('SKILL_CARD_REMOVAL', 'SKILL_CARD_ENHANCE') and args.get('card_id'):
        emit('CARD_DELETE' if page == 'SKILL_CARD_REMOVAL' else 'CARD_UPGRADE',
             card_id=args['card_id'], upgrade=args.get('upgrade'), source='event')
    elif page == 'SPECIAL_GUIDANCE' and kind == 'CustomizeCard' and args.get('customize_id'):
        emit('CARD_CUSTOMIZE', card_id=args.get('card_id'), deck_index=args.get('card_index'),
             customize_id=args['customize_id'], levels=int(args.get('levels') or 1))
    elif page == 'PDRINK_MAX' and kind == 'DiscardDrink' and args.get('receive') and args.get('discard'):
        emit('DRINK_DISCARD', index=args['discard'][0])
    if advisor is not None:
        from agent.route.chinai77_execution import receipt_events

        return receipt_events(page, action, produce, events, seq=seq)
    return events


def _apply_items(state, event):
    from agent.production.state.events import item_id

    args = event.args
    if event.kind == 'PITEM_TRIGGER':
        prod = state.produce if state.produce is not None else {}
        history = prod.get('pitem_triggers', ['unrecorded'])
        if history is None:
            return
        day = f"@{args.get('day')}"
        triggers = [trigger for trigger in history if not trigger.endswith(day)]
        if args.get('trigger'):
            triggers.append(args['trigger'] + day)
        prod['pitem_triggers'] = triggers
        state.produce = prod
        state.sources['produce.pitem_triggers'] = Source('infer', event.seq)
    elif event.kind in {'PITEM_ACQUIRE', 'PITEM_CUSTOMIZE'} and (item := item_id(args)):
        if state.produce is None:
            state.produce = {}
        items = list(state.produce.get('items') or ())
        if event.kind == 'PITEM_CUSTOMIZE':
            if args.get('replaces') in items:
                items.remove(args['replaces'])
            state.produce['pitem_triggers'] = None if args.get('unread') else []
            state.sources['produce.pitem_triggers'] = Source('infer', event.seq)
        elif item in items:
            return
        state.produce['items'] = [*items, item]
        state.sources['produce.items'] = Source('screen' if event.origin == 'observed' else 'infer', event.seq)


def _memory_upgrade(state, event):
    args = event.args
    if (event.kind, event.origin) != ('CARD_ACQUIRE', 'observed') or not args.get('memory_effect') or not args.get('card_id'):
        return event
    card, after = args['card_id'], int(args.get('upgrade') or 0)
    levels = [int(row.get('upgrade') or 0) for row in (state.produce or {}).get('deck') or () if row.get('card_id') == card]
    before = max((level for level in levels if level < after), default=None)
    if before is None:
        return event
    return replace(event, kind='CARD_UPGRADE', args=dict(card_id=card, upgrade=before, source='memory'),
                   note=f'回忆效果显示 {card}+{after}，已持有同名低等级牌')


def _pending(state, key):
    state.field_status[key] = 'pending'
    if key not in state.pending_review:
        state.pending_review.append(key)


def _apply_deck(state, event):
    kind, args = event.kind, event.args
    deck = (state.produce or {}).get('deck')
    if kind == 'DECK_REVIEW' and args.get('deck') is not None:
        if state.produce is None:
            state.produce = {}
        state.produce['deck'] = reviewed_deck(deck, args['deck'])
        state.pending_review = [name for name in state.pending_review if name != _DECK]
        state.field_status[_DECK] = 'verified'
    elif kind == 'CARD_CHANGE':
        index = card_position(deck, args, exchange=True)
        if index is None:
            _pending(state, _DECK)
        else:
            deck.pop(index)
            deck.append(dict(card_id=args['card_id'], upgrade=args['remove_upgrade']))
    elif kind in ('UNMODELED_CHANGE', 'CARD_AUTO_PROCESS') and 'deck' in str(args.get('field', 'deck')):
        _pending(state, _DECK)
    elif deck is None:
        return
    elif kind in {'CARD_ACQUIRE', 'SHOP_BUY'} and args.get('card_id'):
        deck.append(dict(card_id=args['card_id'], upgrade=int(args.get('upgrade') or 0)))
    elif kind in ('CARD_UPGRADE', 'CARD_DELETE', 'CARD_CUSTOMIZE'):
        if kind == 'CARD_CUSTOMIZE' and not args.get('customize_id'):
            return  # 完成横幅没有分支，不能替代动作明细
        if kind == 'CARD_UPGRADE' and event.origin == 'observed' and not args.get('source'):
            # 横幅显示强化后的形态，动作与回忆回执记录强化前的形态。
            args = dict(args, upgrade=max(0, int(args.get('upgrade') or 1) - 1))
        index = card_position(deck, args)
        if index is None:
            _pending(state, _DECK)
        elif kind == 'CARD_DELETE':
            deck.pop(index)
        elif kind == 'CARD_UPGRADE':
            deck[index]['upgrade'] = int(deck[index].get('upgrade') or 0) + 1
        else:
            branch = args['customize_id']
            levels = deck[index].setdefault('customize', {})
            levels[branch] = int(levels.get(branch) or 0) + int(args.get('levels') or 1)
            deck[index]['customized'] = True


def _pair_key(event):
    from agent.production.state.events import item_id

    if provisional(event):
        return None
    args = event.args
    if event.kind == 'PITEM_ACQUIRE':
        identity, effect = item_id(args), 'item'
    elif event.kind == 'DRINK_ACQUIRE' or (event.kind == 'SHOP_BUY' and args.get('drink_id')):
        identity, effect = args.get('drink_id'), 'drink'
    else:
        effect = {'CARD_ACQUIRE': 'add', 'SHOP_BUY': 'add', 'CARD_CHANGE': 'add',
                  'CARD_UPGRADE': 'upgrade', 'CARD_DELETE': 'delete'}.get(event.kind)
        identity = args.get('card_id')
    return (effect, identity) if identity and effect else None


def _same_form(left, right):
    def level(event):
        value = event.args.get('upgrade')
        if event.kind == 'CARD_UPGRADE' and event.origin == 'observed' and not event.args.get('source') and value:
            return value - 1
        return value

    a, b = level(left), level(right)
    return a is None or b is None or a == b


def find_pair(event, recent):
    key = _pair_key(event)
    if key:
        for other in reversed(recent):
            if other.origin == event.origin or other.ref.get('paired') is not None:
                continue
            if abs(event.seq - other.seq) <= PAIR_WINDOW and key == _pair_key(other) and _same_form(event, other):
                return other
    return None


def to_event(d):
    return d if isinstance(d, Event) else Event(**{k: v for k, v in d.items() if k in Event.__dataclass_fields__})


def _prediction(row):
    if isinstance(row, Prediction):
        return row
    fields = {key: val if isinstance(val, Expect) else Expect(**{k: v for k, v in val.items() if k in Expect.__dataclass_fields__})
              for key, val in (row.get('fields') or {}).items()}
    return Prediction(row.get('seq', 0), row.get('event_seq', 0), fields, row.get('due', 'any'), row.get('expires_after'))


def _record(state, event):
    result = deepcopy(state)
    result.ledger.append(event)
    del result.ledger[:-LEDGER_KEEP]
    return result


def apply_event(state, event, *, predictor=None):
    """真实明细改变牌和道具。体力、P 点、星数等预测只用于和下次读数核对。"""
    from agent.production.state.events import predict

    event = to_event(event)
    if provisional(event):
        # 满栏候选也属于换瓶过程的恢复依据。保留未确认的原始记录，不预测入手，也不与购买配对。
        if event.kind == 'DRINK_ACQUIRE' and event.confirmed is None and event.args.get('overflow'):
            return _record(state, event), []
        return state, []
    if (paired := event.ref.get('paired')) is not None and any(
        seen.seq == paired and seen.ref.get('paired') == event.seq and seen.origin != event.origin
        and _pair_key(seen) == _pair_key(event) and _same_form(event, seen) for seen in state.ledger
    ):
        return state, []  # 从含双向配对标记的原始步骤恢复
    event = _memory_upgrade(state, event)
    result = _record(state, event)
    _apply_deck(result, event)
    _apply_items(result, event)
    try:
        predictions = [_prediction(row) for row in (predictor or predict)(state, event.to_dict())]
    except Exception as exc:
        result.conflicts.append(f'seq {event.seq}: 预测 {event.kind} 失败：{type(exc).__name__}: {exc}')
        del result.conflicts[:-MAX_CONFLICTS]
        predictions = []
    for prediction in predictions:
        for path in prediction.fields:
            if result.field_status.get(path) != 'pending':
                result.field_status[path] = 'predicted'
    return result, predictions


def repair_capped_params(state, obs):
    params = obs.fields.get('params')
    prod = state.produce or {}
    cap = obs.fields.get('param_cap') or prod.get('param_cap')
    if not isinstance(params, dict) or not isinstance(cap, int) or cap <= 0:
        return obs
    old = prod.get('params') or {}
    changes = {}
    for attr, value in params.items():
        before = old.get(attr)
        if (type(value) is int and isinstance(before, (int, float)) and value < min(before, cap)
                and before >= CAP_NEAR * cap and str(cap).startswith(str(value))):
            changes[attr] = cap
    return replace(obs, fields={**obs.fields, 'params': {**params, **changes}}) if changes else obs


def _observed_fields(obs):
    if section := SECTION.get(obs.page.name):
        for key, value in obs.fields.items():
            if key == 'params' and isinstance(value, dict):
                for attr, reading in value.items():
                    yield f'{section}.params.{attr}', reading
            else:
                yield f'{section}.{key}', value


def check(state, obs, predictions):
    from agent.production.state.events import deck_keys

    checks = check_invariants(state, obs)
    bad = {item.field for item in checks if item.verdict == 'read_error'}
    values = dict(_observed_fields(obs))
    for forecast in predictions:
        if forecast.due not in ('any', obs.page.name):
            continue
        for field, exp in forecast.fields.items():
            if field in bad or (observed := values.pop(field, None)) is None:
                continue
            comparable = observed
            if field == _DECK and isinstance(observed, list) and all(isinstance(c, dict) for c in observed):
                if isinstance(exp.value, list) and all(isinstance(k, str) for k in exp.value):
                    comparable = deck_keys(observed)
            good = exp.admits(comparable)
            checks.append(Check(seq=obs.seq, field=field, observed=observed, predicted=asdict(exp), rule='prediction',
                                verdict='consistent' if good else 'model_gap', action='accept' if good else 'mark_pending'))
    checks.extend(Check(seq=obs.seq, field=field, observed=value, rule='prediction')
                  for field, value in values.items() if field not in bad and value is not None)
    return checks


def gate(obs, checks, state=None):
    """丢弃误读的键。只坏了一维属性时保留另两维，坏键沿用上一有效读数。"""
    errors = {item.field for item in checks if item.verdict == 'read_error'}
    if not errors:
        return obs
    values = deepcopy(obs.fields)
    for path in errors:
        section, _, rest = path.partition('.')
        key, _, attr = rest.partition('.')
        if attr and isinstance(values.get(key), dict):
            old = ((getattr(state, section, None) or {}).get(key) or {}).get(attr)
            if old is None:
                values[key].pop(attr, None)
            else:
                values[key][attr] = old
        else:
            values.pop(key, None)
    return replace(obs, fields=values)


def _mark(state, checks):
    for item in checks:
        key = item.field
        if item.verdict == 'model_gap':
            _pending(state, key)
        elif item.verdict == 'read_error':
            state.conflicts.append(f'seq {item.seq}: {key} 读数 {item.observed!r} 违反 {item.rule}（参考 {item.predicted!r}），丢弃')
        elif item.verdict == 'consistent':
            state.field_status[key] = 'verified'
        elif state.field_status.get(key) not in ('pending', 'verified'):
            state.field_status[key] = 'observed'
    del state.conflicts[:-MAX_CONFLICTS]
    return state


def mark(state, checks):
    return _mark(deepcopy(state), checks)


def reduce_checked(state, obs, predictions):
    verify = obs.source in ('dataset', 'replay', 'screen') or obs.source == 'plugin' and obs.trust in ('screen', 'infer')
    if not verify or not obs.fields:
        return reduce(state, obs), []
    repaired = repair_capped_params(state, obs)
    checks = check(state, repaired, predictions)
    return _mark(reduce(state, gate(repaired, checks, state)), checks), checks


def settle(predictions, checks):
    done = {item.field for item in checks if item.verdict in ('model_gap', 'consistent')}
    return [prediction for prediction in predictions if done.isdisjoint(prediction.fields)]
