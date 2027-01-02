"""Read a local formation plan as preferences, never as a write or inventory receipt."""

import json
import base64

from agent.production.state import modes, context

from . import guides, formation_plan, support_select


def _ids(part, field, key, limit):
    rows = part.get(field) or (part.get('cards') if field == 'chosen' else None) or []
    if not isinstance(rows, list) or len(rows) > limit:
        raise ValueError('编成文件中的卡片数量不符合套组。')
    ids = [row.get(key) if isinstance(row, dict) else row for row in rows]
    if not all(isinstance(cid, str) and cid for cid in ids) or len(set(ids)) != len(ids):
        raise ValueError('编成文件存在重复或未标识的卡片。')
    return ids


def preview(document):
    """Keep portable intent only. File labels, paths and positions are not trusted."""
    source = document.get('formation_plan') or document
    idol = guides.norm_idol((source.get('idol') or {}).get('idol_card_id'))
    mode = source.get('mode') or source.get('family')
    if not idol or mode not in (*modes.MODES, modes.HIF, modes.NIA, modes.HAJIME):
        raise ValueError('请选择包含偶像与培育模式的编成方案。')
    info = context.catalog().one('IdolCard', idol)
    plan = dict(idol=idol, mode=mode)
    if source.get('main_attr') in ('Vo', 'Da', 'Vi'):
        plan['main_attr'] = source['main_attr']
    names, sets = {}, {}
    for key, attr, ident, size in [('support', 'own', 'support_card_id', 5), ('memory', 'chosen', 'card_id', 4)]:
        section = source.get(key) or {}
        ids = _ids(section, attr, ident, size)
        if not ids:
            continue
        names[key] = [context.catalog().one('SupportCard', cid)['name'] if key == 'support'
                      else context.card_name(cid, 0) for cid in ids]
        slot = section.get('set')
        if type(slot) is int and 1 <= slot <= 20:
            sets[key] = slot
        if key == 'support':
            plan[key] = ids
        else:
            plan[key] = []
            for cid, raw in zip(ids, section.get('chosen') or ids):
                item = {'card_id': cid}
                if isinstance(raw, dict):
                    if type(raw.get('upgrade')) is int:
                        item['upgrade'] = raw['upgrade']
                    if raw.get('timing') in ('start', 'mid'):
                        item['timing'] = raw['timing']
                    if isinstance(raw.get('abilities'), list) and all(isinstance(a, str) for a in raw['abilities']):
                        item['abilities'] = raw['abilities']
                plan[key].append(item)
    if not names:
        raise ValueError('方案没有可导入的支援卡或回忆卡。')
    character = context.catalog().one('Character', info['characterId'])
    title = f"{character['lastName']}{character['firstName']} · {info['name']}"
    return dict(targets=plan, names=names, sets=sets, title=title)


def targets(payload, skin, mode, what):
    if not payload:
        return {}, ''
    try:
        plan = json.loads(base64.b64decode(payload, validate=True))
        if plan['idol'] != guides.norm_idol(skin) or plan['mode'] not in (mode, modes.family(mode)):
            return {}, '编成方案与当前偶像或模式不符，保留当前选择。'
        intent = {}
        for side in what:
            rows = plan.get(side) or []
            if rows:
                if not isinstance(rows, list) or len(rows) > (5 if side == 'support' else 4):
                    raise ValueError
                if side == 'memory':
                    intent[side] = {row['card_id']: {k: row[k] for k in ('timing', 'upgrade', 'abilities') if k in row}
                                    for row in rows}
                    ids = list(intent[side])
                else:
                    ids = intent[side] = rows
                if not all(isinstance(k, str) and k for k in ids) or len(set(ids)) != len(rows):
                    raise ValueError
        if intent and plan.get('main_attr') in ('Vo', 'Da', 'Vi'):
            intent['main_attr'] = plan['main_attr']
        return intent, ''
    except (AttributeError, ValueError, TypeError, KeyError, RecursionError):
        return {}, '编成方案不可用，沿用现有自动编成。'


def compose(plan, intent, support_inventory, memory_inventory):
    """Rebuild requested sides with current copies, gear levels, prices and rental choices."""
    info = plan['idol']
    main = plan['main_attr']
    applied, notes = [], []
    if wanted := intent.get('support'):
        stock = support_select.normalize_inventory(support_inventory)
        for row in plan['support'].get('own') or ():
            if len(wanted) < 5 and row['support_card_id'] not in wanted:
                wanted = [*wanted, row['support_card_id']]
        available = {c['support_card_id']: c for c in stock.get('cards', []) if c.get('level')}
        if len(wanted) == 5 and all(key in available for key in wanted):
            # Four copies of the main attribute is a search preference, not a game
            # restriction on a specified team. The actual rental is read in step 2.
            with support_select.using(main, info['plan']):
                team = support_select.evaluate([available[key] for key in wanted])
            if team['valid']:
                plan['support'] = dict(set=plan['support']['set'], own=team['cards'], method='import',
                                       main_attr=main, counts=team['counts'], sp_lessons=team['sp_lessons'])
                applied.append('support')
    if wanted := intent.get('memory'):
        selected = formation_plan._memories(memory_inventory, plan['memory']['set'], info, main, plan['mode'],
                                           notes, targets=wanted)
        chosen = {row['card_id']: row for row in selected.get('chosen') or ()}
        if not selected.get('error') and set(chosen) == set(wanted):
            selected['chosen'] = [chosen[key] for key in wanted]
            selected['cards'] = list(wanted)
            plan['memory'] = selected
            applied.append('memory')
    if applied:
        check = plan.get('guide_check', {})
        plan['notes'] = [n for n in plan['notes'] if n not in check.get('notes', [])] + notes
        if plan.get('mode'):
            check = formation_plan.guide_check(plan['mode'], info['idol_card_id'], plan['support'], plan['memory'],
                                               support_inventory, memory_inventory)
            plan['guide_check'] = check
            plan['notes'].extend(check['notes'])
    unmatched = [side for side in ('support', 'memory') if side in intent and side not in applied]
    return dict(applied=applied, unmatched=unmatched)
