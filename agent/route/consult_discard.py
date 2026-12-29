"""A single owned-drink discard in an ordinary H.I.F. consultation.

This is not an overflow reward. It spends no P points and never selects or
buys a replacement. A fresh, separate decision owns any subsequent purchase.
"""
from datetime import datetime, timezone, timedelta


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def game_day():
    # 05:00 in Japan, the same date boundary as the other game tasks.
    return (datetime.now(timezone.utc) + timedelta(hours=4)).date().isoformat()


def enabled(advisor):
    return (getattr(advisor, 'strict', False) is True and getattr(advisor, 'package_mode', False) is True
            and getattr(advisor.policy, 'allow_consult_discard', False) is True)


def _number(value):
    _check(type(value) is int and value >= 0, '咨询丢瓶读数无效')
    return value


def _key(value):
    _check(isinstance(value, str) and value.strip(), '咨询丢瓶缺少物品标识')
    return value


def _shelf(rows):
    _check(isinstance(rows, list) and len(rows) == 8, '咨询丢瓶缺少完整货架')
    result = []
    for i, row in enumerate(rows):
        kind = 'card' if i < 4 else 'drink'
        _check(isinstance(row, dict) and row.get('what') == kind and type(row.get('bought')) is bool,
               '咨询丢瓶货架类型或已购状态不明')
        if row['bought']:
            # Sold cells can lose both identity and price under their stamp.
            result.append(dict(what=kind, bought=True))
            continue
        price = _number(row.get('price'))
        _check(price > 0, '咨询丢瓶商品价格不明')
        result.append(dict(what=kind, bought=False, id=_key(row.get('id')), price=price,
                           up=_number(row.get('up') if kind == 'card' else row.get('up', 0))))
    return result


def snapshot(state):
    """Freeze the visible resource and shelf identity. Never retain a simulator handle."""
    _check(isinstance(state, dict) and state.get('produce_id') in ('produce-007', 'produce-008'),
           '咨询丢瓶缺少育成阶段')
    step = _number(state.get('step'))
    _check(step > 0, '咨询丢瓶缺少日号')
    stock, limit, shop = state.get('drinks'), _number(state.get('drink_limit')), state.get('shop')
    _check(isinstance(stock, list) and len(stock) <= limit and 1 <= limit <= 4 and isinstance(shop, dict),
           '咨询丢瓶持有栏不完整')
    return dict(produce_id=state['produce_id'], step=step, pp=_number(state.get('pp')),
                stamina=_number(state.get('stamina')), drinks=[_key(key) for key in stock],
                drink_limit=limit, shop=dict(refresh=_number(shop.get('refresh')), shelf=_shelf(shop.get('shelf'))))


def read_snapshot(fields, mode, step, limit):
    """Use this CONSULT frame's readings only. Never fill from a prior HUD."""
    _check(isinstance(fields, dict) and fields.get('complete') is True and not fields.get('dialog'),
           '咨询丢瓶未读到完整画面')
    if fields.get('drink_capacity') is not None:
        _check(_number(fields['drink_capacity']) == limit, '咨询丢瓶容量变化')
    shelf = fields.get('shelf')
    _check(isinstance(shelf, list) and len(shelf) == 8, '咨询丢瓶缺少货架')
    cells = []
    for i, cell in enumerate(shelf):
        _check(isinstance(cell, dict) and _number(cell.get('index')) == i, '咨询丢瓶货架格号不连续')
        kind = cell.get('kind')
        cells.append(dict(what=kind, bought=cell.get('purchased'), price=cell.get('price'),
                          id=cell.get('card_id' if kind == 'card' else 'drink_id'),
                          up=cell.get('upgrade') if kind == 'card' else 0))
    result = snapshot(dict(produce_id=mode, step=step, pp=fields.get('produce_point'), stamina=fields.get('stamina'),
                           drinks=fields.get('drinks'), drink_limit=limit,
                           shop=dict(refresh=fields.get('rerolls_left'), shelf=cells)))
    _check(not fields.get('drinks_full') or len(result['drinks']) == limit, '咨询满栏标记冲突')
    return result


def can_discard(state):
    return (len(state['drinks']) == state['drink_limit'] and any(
        not entry['bought'] and entry['price'] <= state['pp'] for entry in state['shop']['shelf'][4:]))


def validate_discard_receipt(before, after, slot):
    """Require one exact physical removal, including left compaction and duplicate bottles."""
    expected = snapshot(before)
    _check(can_discard(expected), '仅在饮料满栏且有可购买饮料时允许主动丢弃')
    _check(_number(slot) < len(expected['drinks']), '咨询丢瓶槽位越界')
    expected['drinks'].pop(slot)
    _check(snapshot(after) == expected, '咨询丢瓶后库存、P 点、体力、日期或货架不一致')


def discard_args(state, slot):
    before = snapshot(state)
    _check(can_discard(before) and _number(slot) < len(before['drinks']), '咨询暂不能主动丢弃该瓶')
    return dict(scope='consult', discard=[slot], drink_id=before['drinks'][slot], receive=False,
                before=before, game_day=game_day())


def validate_proposal(advisor, action, fields):
    """Additional allow-list for the package policy only. Hiro's global list is unchanged."""
    args = action.args
    _check(enabled(advisor) and advisor.shelf == 'CONSULT' and action.kind.value == 'DiscardDrink',
           '当前策略或页面不支持主动丢瓶')
    _check(isinstance(args, dict) and isinstance(args.get('discard'), list) and len(args['discard']) == 1,
           '咨询只允许一次丢一瓶')
    before = snapshot(args.get('before'))
    slot = _number(args['discard'][0])
    _check(args.get('receive') is False and args == discard_args(before, slot), '咨询丢瓶请求已变化')
    _check(read_snapshot(fields, before['produce_id'], before['step'], before['drink_limit']) == before,
           '咨询丢瓶时货架或持有栏与决策不符')
    return before, slot


def resume_check(advisor, page, state):
    """Reconcile an interrupted discard from normal observations. Never send it again."""
    record = advisor.details['consult_discard']
    produce = state.produce or {}
    if not isinstance(record, dict):
        return
    # No other menu needs to re-open this shelf. Unknown inputs stay in
    # the receipt and mask just the offered discard during this visit.
    before = record.get('before')
    if not isinstance(before, dict):
        return
    moved = (produce.get('mode') is not None and before.get('produce_id') not in (None, produce['mode'])
             or produce.get('step') is not None and before.get('step') not in (None, produce['step']))
    if moved:
        if record.get('phase') != 'verified':
            # A later, successful discard must not turn an earlier unknown into a verified outcome.
            advisor.details['verified_outcomes'] = False
    else:
        if (page != 'CONSULT' or advisor.shelf != page or state.page.name != page or state.pending_page is not None
                or produce.get('idol_card_id') not in (None, advisor.idol)):
            return
        jobs = record.get('jobs')
        if (record.get('trace') != advisor.run_trace or record.get('idol') != advisor.idol
                or record.get('segment') != advisor.segment or record.get('step') != produce.get('step')
                or not isinstance(jobs, list) or len(jobs) != 3
                or not all(type(job) is int and job > 0 for job in jobs) or len(set(jobs)) != 3):
            return
        try:
            after = read_snapshot(state.page_fields, produce['mode'], produce['step'], before['drink_limit'])
            validate_discard_receipt(before, after, record['slot'])
        except (KeyError, ValueError, TypeError, AttributeError):
            return
        record['phase'] = 'verified'
    advisor.details['last_consult_discard'] = advisor.details.pop('consult_discard')
    advisor.save(flush=True)
