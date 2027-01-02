"""Plan only the support and memory presets requested by the Maa route.

Selection precedence, plan v2 fields and per-account slot format adapted from
matto49/hiro-gakumas-hero df0d2ae9 brain/formation_plan.py (AGPL-3.0-or-later).
"""

import json
import time
from pathlib import Path

from agent.production import preferences
from agent.production.state.modes import HIF, MODES, family
from agent.production.state.context import catalog
from agent.production.state.memory_priority import profile_for_idol

from . import guides, formation, idol_know, support_rank, support_select

PLAN_VERSION = 2
USED_SLOTS = 'formation-slots.json'
RESERVED_SETS = (18, 19, 20)
_ATTRIBUTES = {'Vo': 'Vocal', 'Da': 'Dance', 'Vi': 'Visual'}


def load(path=None):
    """Read an existing plan or slot map, with no writes on a missing or damaged file."""
    try:
        return json.loads(Path(path or 'conf/formation-plan.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def recorded_slots(root, fam, what):
    data = load(Path(root) / USED_SLOTS) or {}
    slots = (data.get(fam) or {}).get(what) or ()
    return sorted(set(map(int, slots)))


def pick_reserved(root, fam, kind, idol, rows=()):
    """Hiro cmd_run.pick_reserved. The two tabs have independent slot numbers."""
    history = (load(Path(root) / USED_SLOTS) or {}).get(fam, {}) if root else {}
    owners = history.get('owners', {}).get(kind, {})
    written = set(history.get(kind, ()))
    blanks = {row['set'] for row in rows if row.get('mode') == fam and row.get('kind') == kind
              and not row.get('carried') and row.get('filled') == 0}

    def rank(number):
        owner = owners.get(str(number))
        if number in blanks and not owner:
            return 0, 0, number
        if owner and owner['idol'] != idol:
            return 3, owner['at'], number
        return (1 if number in written else 2), 0, number

    return min(RESERVED_SETS, key=rank)


def record_slots(root, fam, sets, *, idol=None):
    """The route passes only changes confirmed by the formation writer for this account."""
    path = Path(root) / USED_SLOTS
    data = load(path) or {}
    record = data.setdefault(fam, {})
    for kind, number in sets.items():
        if number is not None:
            used = set(map(int, record.get(kind) or ()))
            used.add(int(number))
            record[kind] = sorted(used)
            if idol and number in RESERVED_SETS:
                owners = record.setdefault('owners', {}).setdefault(kind, {})
                owners[str(number)] = dict(idol=idol, at=time.time_ns())
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix('.tmp')
    scratch.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    scratch.replace(path)


def default_main(idol_card, mode=None):
    if idol_card.replace('i_card-skin-', 'i_card-') != 'i_card-shro-3-007':
        return None
    return 'Vo' if (family(mode) or mode) == 'hajime' else 'Da'


def idol_info(idol, main_attr=None, mode=None):
    cid = idol.replace('i_card-skin-', 'i_card-')
    row = catalog().one('IdolCard', cid)
    growth = {axis: row.get(f'produce{name}GrowthRatePermil') or 0 for axis, name in _ATTRIBUTES.items()}
    order = sorted(growth, key=growth.get, reverse=True)
    if main_attr:
        chosen, why = main_attr, '指定'
    elif recommendation := idol_know.main_attr(mode, cid):
        chosen, why = recommendation[0], f'攻略 {recommendation[1]}'
    elif preferred := default_main(cid, mode):
        chosen, why = preferred, '项目已定（按模式）'
    else:
        chosen, why = order[0], '成长率最高'
    profile, caveat = profile_for_idol(cid)
    return dict(idol_card_id=cid, name=row.get('name'), plan=row['planType'], effect=row.get('examEffectType'),
                profile=profile, profile_caveat=caveat, default_main=chosen, main_why=why,
                attr_order=[chosen, *(axis for axis in order if axis != chosen)], growth=growth)


def param_bases(attr_order):
    return dict(zip(attr_order, (2900, 1900, 950), strict=False)), dict(zip(attr_order, (3150, 2170, 1170), strict=False))


def _share(item):
    stat = item.fields.get('stat')
    return stat.get('share') if isinstance(stat, dict) else None


def guide_shares(mode, idol_card, decision):
    if not mode or preferences.get('GKH_PLAN_GUIDES') == '0':
        return {}
    result = {}
    for item in guides.merge(idol_know.lookup(mode, idol_card, decision)):
        if item.side == 'prefer':
            value = _share(item)
            if value is None:
                value = float(item.fields.get('weight') or 0) / 100
            if value:
                result[item.id] = round(float(value), 4)
    return result


def _by_rate(stats):
    return bool(stats) and preferences.get('GKH_PLAN_METHOD') != 'value'


def _supports(inventory, slot, info, mode, fixed, notes, sp_main, sp_sub, levels, hif_sp):
    if not inventory:
        return dict(set=slot, error='没有支援卡库存：先到「资料库 → 扫描」点「扫描支援卡」（或一键全收集）')
    inv = support_select.normalize_inventory(inventory)
    main, sub = info['attr_order'][:2]
    cid, plan = info['idol_card_id'], info['plan']
    estimate = not inv.get('rentals')
    if estimate:
        with support_select.using(plan=plan if hif_sp else None):
            inv = dict(inv, rentals=support_select.virtual_rentals())

    scenario = MODES.get(mode)
    stats, source = support_rank.ranking_shares(scenario.family, scenario.difficulty, cid) if scenario else ({}, '')
    ranked = _by_rate(stats)
    if ranked:
        need_main = support_rank.NEED_MAIN if sp_main is None else sp_main
        need_sub = support_rank.NEED_SUB if sp_sub is None else sp_sub
        with support_select.using(main, plan):
            selected = support_rank.choose_by_rate(inv, stats, main=main, sub=sub, need_main=need_main,
                                                   need_sub=need_sub, size=6, levels=levels, hif_sp=hif_sp)
        selected['main_attr_why'] = f"{info['main_why']} 主属性 {main}，副属性 {sub}（成长率第二）"
        if hif_sp:
            notes.append(f'支援卡按{source}的推荐率排，租借按实际等级折算推荐率，同分再看整队价值')
        else:
            notes.append(f'支援卡按{source}的推荐率排，再保证 SP 卡：{main} 至少 {need_main} 张、{sub} 至少 {need_sub} 张（全属性 SP 两边都算）')
            if levels == 'now':
                notes.append(f'支援卡没升级：按现在的等级排，补 SP 不用等级低（低于满级的 {support_rank.LOW_LEVEL:.0%}）的卡')
    else:
        guide = guide_shares(mode, cid, 'formation.support')
        if guide:
            notes.append(f'支援卡按攻略推荐加分（{len(guide)} 张有排行榜占比，占比 × {support_select.GUIDE_WEIGHT:g}）')
        if levels == 'now':
            notes.append('支援卡没升级：这次按估值选（没有排行榜统计或指定了估值选法），估值本来就按现在的等级算')
        if fixed or info['main_why'].startswith('攻略'):
            with support_select.using(main, plan, 4, guide=guide):
                selected = support_select.choose(inv, size=6, hif_sp=hif_sp)
            selected['main_attr_why'] = f"{'指定' if fixed else info['main_why']} 主属性 {main}（不比较逆练）"
        else:
            with support_select.using(guide=guide):
                selected = support_select.choose_main(inv, plan=plan, default_attr=main, size=6, main_count=4,
                                                      growth=info['growth'], hif_sp=hif_sp)

    if 'error' in selected:
        return dict(set=slot, error=selected['error'], main_attr_candidates=selected.get('main_attr_candidates'))
    keys = ('main_attr', 'value', 'own', 'rental', 'counts', 'sp_lessons', 'runner_up', 'excluded', 'main_attr_candidates', 'main_attr_why')
    result = dict(set=slot, **{key: selected.get(key) for key in keys})
    if ranked:
        result.update(method='rate', share_source=source, sub_attr=selected['sub_attr'], swaps=selected['swaps'])
        if levels != 'reach':
            result['levels'] = levels
        with support_select.using(result['main_attr'], plan):
            ids = {str(c.get('support_card_id')) for c in result['own']}
            result['missing'] = support_rank.missing(stats, inventory, ids)
    if hif_sp:
        result['sp_total'] = selected['sp_total']
        notes.append(f'含租借共需至少 {support_select.SP_TOTAL} 张 SP 卡，其中任一属性至少 {support_select.SP_SAME} 张。全属性卡计作 1 张。')
    if ranked or hif_sp:
        result.update(sp_cards=selected['sp_cards'], sp_need=selected['need'], shortages=selected['shortages'])
        notes.extend(result['shortages'])
    if estimate or selected.get('rental_estimated'):
        rent_attr = (result['rental'] or {}).get('attr') or result['main_attr']
        result.update(rental_estimated=True, rental_rule=dict(attr=rent_attr,
                      why='拟借卡按 Lv60 SSR 估算，开局按现有五张与实际候选重新评估。'))
    notes.extend(selected.get('notes') or ())
    if all(reason.startswith('事件') for row in result['own'] for reason in row.get('why') or ()):
        notes.append('支援卡技能数据缺失（只算到支援事件收益）：支援卡方案只按事件、属性、等级排，不可靠，建议手动挑')
    return result


def _memories(inventory, slot, info, main, mode, notes, *, targets=None):
    if not inventory:
        return dict(set=slot, cards=[], error='没有回忆库存：先到「资料库 → 扫描」点「扫描回忆」（或一键全收集）')
    # A support-driven change of the main attribute changes the value of memory bonuses.
    gains, finals = param_bases([main, *(axis for axis in info['attr_order'] if axis != main)])
    cid = info['idol_card_id']
    scenario = MODES.get(mode)
    stats, source = guides.ranking_stats(scenario.family, scenario.difficulty, cid, 'formation.memory') if scenario else ({}, '')
    ranked = _by_rate(stats)
    guide = {} if ranked else guide_shares(mode, cid, 'formation.memory')
    selected = formation.select_memories(inventory, gains=gains, finals=finals, plan=info['plan'], profile=info['profile'],
                                         guide=guide, rate=stats if ranked else None, targets=targets)
    keys = ('chosen', 'notes', 'farm', 'skipped', 'not_chosen', 'missing')
    result = dict(set=slot, **{key: selected.get(key) or [] for key in keys})
    result.update(total=selected.get('total'), runner_up=selected.get('runner_up'), unsure=selected.get('unsure') or 0,
                  scan_incomplete=bool(selected.get('scan_incomplete')), cards=[c['card_id'] for c in result['chosen']])
    if ranked:
        notes.append(f'回忆按{source}的使用率排（前排多半带强化过的、你这份没强化时打折），排行里没有的卡按流派表补位')
        result.update(method='rate', share_source=source)
    if not result['chosen']:
        result['error'] = '回忆库存里没有能用的回忆'
    return result


def _number(value):
    try:
        return float(value or 0)
    except (ValueError, TypeError):
        return 0.0


def _recommendations(mode, cid, decision):
    scenario = MODES.get(mode)
    if scenario and preferences.get('GKH_PLAN_GUIDES') != '0':
        try:
            hits = guides.lookup(mode=scenario.family, difficulty=scenario.difficulty, idol_card=cid, decision=decision)
        except (ValueError, LookupError, OSError, TypeError):
            return []
        return [item for item in guides.merge(hits) if item.side == 'prefer']
    return []


def guide_check(mode, idol_card, sup, mem, support_inventory, memory_inventory):
    """Compare the final picks with recommendations, without modifying either set."""
    report = {'notes': []}
    for key, group, label in [('support', sup, '支援卡'), ('memory', mem, '回忆')]:
        decision = f'formation.{key}'
        items = _recommendations(mode, idol_card, decision)
        report[decision] = []
        if not items:
            continue
        if key == 'support':
            selected = {s.get('support_card_id') for s in sup.get('own') or ()}
            owned = {s.get('support_card_id') for s in support_select.normalize_inventory(support_inventory or {}).get('cards') or ()}
            how = '按推荐率 / SP 数量没选'
        else:
            selected = set(mem.get('cards') or ())
            owned = formation.owned_memory_cards(memory_inventory) if memory_inventory else None
            how = '按使用率没选'
        rated = group.get('method') == 'rate'
        threshold = min((_number(c.get('share')) for c in mem.get('chosen') or ()), default=0)
        missed = []
        for item in items:
            cid, share = item.id, _share(item)
            have = cid in owned if owned is not None else None
            report[decision].append(dict(id=cid, chosen=cid in selected, owned=have, role=item.fields.get('role'), entry=item.entry.id, share=share))
            if not have or cid in selected or len(missed) >= 5:
                continue
            if key == 'memory' and rated and share is not None and _number(share) <= threshold:
                continue
            try:
                card = catalog().one('SupportCard', cid) if key == 'support' else catalog().card(cid)
                missed.append(card['name'])
            except KeyError:
                missed.append(cid)
        if missed:
            report['notes'].append(f"{label}：攻略推荐、库存里有但方案没选的：{'、'.join(missed)}（{how if rated else '按估值没选'}，人看一下）")
    return report


def build(idol, *, support_inventory, memory_inventory, support_set=None, memory_set=None, main_attr=None, fixed_main=False,
          mode=None, sp_main=None, sp_sub=None, support_levels='reach', dedicated_support=False):
    info = idol_info(idol, main_attr, mode)
    notes = [info['profile_caveat']] if info['profile_caveat'] else []
    hif_sp = family(mode) == HIF and not dedicated_support and sp_main is None and sp_sub is None
    support = _supports(support_inventory, support_set, info, mode, fixed_main, notes,
                        sp_main, sp_sub, support_levels, hif_sp)
    main = support.get('main_attr') or info['default_main']
    memory = _memories(memory_inventory, memory_set, info, main, mode, notes)
    result = dict(version=PLAN_VERSION, created=time.strftime('%Y-%m-%d %H:%M:%S'), idol=info, profile=info['profile'],
                  mode=mode, main_attr=main, support=support, memory=memory, notes=notes)
    if mode:
        result['guide_check'] = guide_check(mode, info['idol_card_id'], support, memory, support_inventory, memory_inventory)
        notes.extend(result['guide_check']['notes'])
    return result
