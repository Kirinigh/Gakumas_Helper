"""GKH 单帧事件。字段和来源遵循 matto49/hiro-gakumas-hero df0d2ae9
vision/events.py (AGPL-3.0-or-later)。此处只记画面事实，配对与推算归会话层。
"""

import json

from agent.production.contracts import Event

SELECTION_PAGES = {'SKILL_CARD_REMOVAL', 'SKILL_CARD_ENHANCE', 'SKILL_CARD_CHANGE_2'}


def _card(row):
    return dict(card_id=row.get('card_id'), upgrade=row.get('upgrade'))


def selection_args(obs):
    """选中格与详情栏有冲突时，不能把它归在此次派发上。"""
    row = obs.fields.get('selected_card')
    if obs.page.name in SELECTION_PAGES and row and obs.fields.get('agree') is not False:
        return dict(_card(row), deck_index=obs.fields.get('selected'))
    return None


def _receipt(obs, kind, args, confidence=1.0, note=None, *, pending=False):
    return Event(seq=obs.seq, origin='review' if kind == 'DECK_REVIEW' else 'observed', basis='observe_only',
                 kind=kind, args=args, confirmed=None if pending else True, confidence=confidence, note=note,
                 ref=dict(page=obs.page.name, observation_seq=obs.seq, screenshot=obs.screenshot))


def _grant(obs):
    f = obs.fields
    match f.get('kind'):
        case 'card' if f.get('card_id') is not None:
            args = _card(f)
            if f.get('memory_effect'):
                args['memory_effect'] = True
            confidence, note = {
                True: (1., None), False: (.5, '卡名和缩略图冲突，采用名称栏'), None: (.8, '仅从名称栏认出卡牌'),
            }[f.get('agree')]
            yield _receipt(obs, 'CARD_ACQUIRE', args, confidence, note)
        case 'drink' if f.get('drink_id') is not None:
            yield _receipt(obs, 'DRINK_ACQUIRE', dict(drink_id=f['drink_id']))
        case 'pitem':
            if f.get('pitem_id'):
                yield _receipt(obs, 'PITEM_ACQUIRE', dict(pitem_id=f['pitem_id']))
            else:
                ids = f.get('pitem_ids') or []
                yield _receipt(obs, 'PITEM_ACQUIRE', dict(pitem_id=None, pitem_ids=ids), .5, f'同名 P 道具候选 {len(ids)} 个')


def _proposal(obs):
    prompt = obs.fields.get('confirm') or {}
    kind = {'delete': 'CARD_DELETE', 'exchange': 'SHOP_BUY'}.get(prompt.get('kind'))
    if not kind:
        return
    item = prompt.get('item') or {}
    args = {key: prompt.get(key) for key in ('price', 'p_before', 'p_after', 'sale')}
    if item.get('kind') == 'drink':
        args['drink_id'] = item.get('drink_id')
    else:
        args.update(_card(item))
    if kind == 'CARD_DELETE':
        args['deck_index'] = obs.fields.get('selected') if obs.page.name == 'SKILL_CARD_REMOVAL' else None
    confidence, note = 1., None
    if not item:
        confidence, note = .3, '弹窗物品未读到'
    elif args['price'] is None:
        confidence, note = .6, '无法从 P 点变化核实价格'
    yield _receipt(obs, kind, args, confidence, note, pending=True)


def _visible(obs):
    f = obs.fields
    if not f:
        return
    match obs.page.name:
        case 'ACQUIRE':
            yield from _grant(obs)
        case 'DIALOG' | 'SKILL_CARD_REMOVAL':
            yield from _proposal(obs)
        case 'UPGRADE_RESULT':
            known = f.get('card_id') is not None
            yield _receipt(obs, 'CARD_UPGRADE', _card(f), 1. if known else None, None if known else f"未能确认强化卡名「{f.get('name')}」")
        case 'CUSTOMIZE_RESULT':
            yield _receipt(obs, 'CARD_CUSTOMIZE', _card(f), 1. if f.get('card_id') else None)
        case 'DELETE_RESULT':
            for card in f.get('cards') or ():
                yield _receipt(obs, 'CARD_DELETE', _card(card), note='画面已显示删除完成')
        case 'STAR_GAIN' if f.get('gain') is not None:
            # 累计星数还会滚动，只记左侧气泡的增量。
            yield _receipt(obs, 'WAPPEN_TRIGGER', dict(star_gain=f['gain']), None)
        case 'PDRINK_MAX':
            offered = (f.get('incoming') or {}).get('drink_id')
            held = [row.get('drink_id') for row in f.get('held') or ()] if f.get('complete') else None
            if offered is not None or held is not None:
                args = dict(drink_id=offered, overflow=True, held=held)
                yield _receipt(obs, 'DRINK_ACQUIRE', args, 1. if offered else None, '待确认换瓶或跳过', pending=True)
        case 'HIF_EXAM_RESULT' if f.get('score') is not None or f.get('passed') is not None:
            args = dict(exam=f.get('exam_no'), score=f.get('score'), rank=f.get('rank'), passed=f.get('passed'))
            yield _receipt(obs, 'EXAM_RESULT', args, getattr(obs.field_meta.get('score'), 'confidence', None))
        case 'DECK_LIST' if f.get('complete') and f.get('deck') is not None:
            yield _receipt(obs, 'DECK_REVIEW', dict(deck=f['deck'], deck_size=f.get('deck_size')),
                           note='列表只区分未强化与强化')


def event_key(ev):
    return ev.kind + json.dumps(ev.args, ensure_ascii=False, sort_keys=True)


def observed_events(obs, prev=None) -> list[Event]:
    """仅对相邻帧同页的同一事实去重。同帧多张同面删卡仍逐张记。"""
    if prev is None or prev.page.name != obs.page.name or not prev.fields:
        return list(_visible(obs))
    seen = {event_key(item) for item in _visible(prev)}
    return [item for item in _visible(obs) if event_key(item) not in seen]
