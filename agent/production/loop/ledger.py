"""同局既有步骤的持牌与领取记录。对照 Hiro df0d2ae9 loop/ledger.py、loop/events.py (AGPL-3.0-or-later)。"""

import json
from pathlib import Path
from collections import Counter


def steps_of(trace_dirs):
    """只按宿主已匹配的目录顺序读取，不猜同局目录，也不改写中断的原件。"""
    for directory in trace_dirs:
        path = Path(directory) / 'steps.jsonl'
        if not path.is_file():
            continue
        # 意外中断可能恰好截断一个日文字符。按行解码，避免尾帧破坏此前完整的领取记录。
        with path.open('rb') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(row, dict):
                    yield row


def _same_guidance(details, request):
    """特別指導的 Continue 回执只带卡位、菜单项和完成级数，三者必须对应同一次请求。"""
    if not isinstance(request, dict):
        return False
    expected = (details.get('card_index', details.get('index')), details.get('item_index', 0), details.get('levels', 1))
    received = (request.get('card_index'), request.get('item_index'), request.get('levels'))
    return all(type(number) is int for number in (*expected, *received)) and expected == received


def recorded_action(planned, executed):
    """强制退出商店、实际领取格按执行结果。咨询删卡等同类服务保留对话框补记的实际卡号。"""
    if executed and planned.get('kind') == 'CustomizeCard' and executed.get('kind') == 'Continue':
        if _same_guidance(planned.get('args') or {}, (executed.get('args') or {}).get('customize')):
            return planned
    if executed and (executed.get('kind') != planned.get('kind') or executed.get('kind') == 'ActivateEffect'):
        return executed
    return planned


def _at(rows, index):
    if isinstance(index, str) and index.isdecimal():
        index = int(index)
    if rows and type(index) is int and 0 <= index < len(rows):
        return (rows[index] or {}).get('card_id')
    return None


def purchased_item(fields, index, *, interval):
    """Resolve the same pre-purchase slot for the live ledger and saved steps."""
    from agent.production.produce.shop import shelf_item

    if isinstance(index, str) and index.isdecimal():
        index = int(index)
    if type(index) is not int or index < 0:
        return {}
    if interval:
        shelf = fields.get('interval') or {}
        rows = [row for group in ('cards', 'drinks') for row in shelf.get(group) or ()]
    else:
        rows = fields.get('shelf') or ()
        # Hiro loop/ledger.py uses shelf order for an unnumbered consultation.
        # Once any explicit slot exists, never infer a missing number by offset.
        if rows and not any('index' in (row or {}) for row in rows):
            rows = [dict(row, index=i) for i, row in enumerate(rows) if row]
    item = shelf_item(rows, index)
    if not item or item.get('purchased') or not (item.get('card_id') or item.get('drink_id')):
        return {}
    return item


def _with_reviews(steps):
    """牌组复核没有独立决策时，会与前后动作写在同一步。按实际观察顺序处理。"""
    for step in steps:
        for frame in step.get('observations_before') or ():
            if (frame.get('page') or {}).get('name') == 'DECK_LIST':
                yield {'observation': frame}
        yield step
        for frame in step.get('observations_after') or ():
            if (frame.get('page') or {}).get('name') == 'DECK_LIST':
                yield {'observation': frame}


def _cards(steps, initial, *, picks_only):
    counts = Counter(initial)
    incoming = None
    for step in steps:
        obs = step.get('observation') or {}
        state = step.get('state') or {}
        page = (obs.get('page') or {}).get('name') or (state.get('page') or {}).get('name')
        fields = obs.get('fields') or {}
        if not picks_only and page == 'DECK_LIST' and fields.get('deck') and fields.get('complete') is not False:
            counts = Counter(card['card_id'] for card in fields['deck'] if card.get('card_id'))
            incoming = None
            continue
        receipt = step.get('execution') or {}
        decision = (step.get('decision') or {}).get('action')
        if receipt.get('ok') is not True or not decision:
            continue
        action = recorded_action(decision, receipt.get('action'))
        kind, args = action.get('kind'), action.get('args') or {}
        menu = state.get('page_fields') or {}
        if page == 'SELECT_CARD' and kind == 'ActivateEffect':
            for slot in args.get('pick_indexes') or ():
                if card := _at(menu.get('candidates'), slot):
                    counts[card] += 1
        elif page == 'SKILL_CARD_REMOVAL' or (page == 'CONSULT' and kind == 'ShopBuy' and args.get('service') == 'delete'):
            card = args.get('card_id')
            if not card and not picks_only and page == 'CONSULT':
                card = _at((state.get('produce') or {}).get('deck'), args.get('card_index'))
            if card and counts[card] > 0:
                counts[card] -= 1
        elif picks_only:
            # 刷回忆的删卡名单只来自当局主动领取，不能包含回忆、换入或商店购买的牌。
            continue
        elif (page, kind) in {('CONSULT', 'ShopBuy'), ('HIF_ROUND_INTERVAL', 'IntervalBuy')}:
            item = purchased_item(menu, args.get('index'), interval=page == 'HIF_ROUND_INTERVAL')
            if card := item.get('card_id'):
                counts[card] += 1
        elif page == 'SKILL_CARD_CHANGE_1' and kind == 'ChangeCard':
            incoming = None if args.get('cancel') else _at(menu.get('candidates'), args.get('pick_index'))
        elif page == 'SKILL_CARD_CHANGE_2' and kind == 'ChangeCard':
            removed = args.get('remove_card_id')
            if removed and not args.get('cancel'):
                if counts[removed] > 0:
                    counts[removed] -= 1
                if card := args.get('card_id') or incoming:
                    counts[card] += 1
            incoming = None
    return +counts


def owned_cards(steps, memory_cards=()):
    return _cards(_with_reviews(steps), memory_cards, picks_only=False)


def picked_cards(steps):
    return _cards(steps, (), picks_only=True)
