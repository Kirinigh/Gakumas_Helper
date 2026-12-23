"""Day-one public projection. Imported only by the site-free HIF8 encoder."""
from types import SimpleNamespace
from itertools import combinations
from collections import Counter

_PANEL = 'produce_growth_panel_sheet-hif-'
_EVENT_TYPES = {
    'SUPPORT_CARD_EVENT_PARAMETER_ADDITION_VALUE_UP': 'param',
    'SUPPORT_CARD_EVENT_PRODUCE_POINT_ADDITION_VALUE_UP': 'pp',
    'SUPPORT_CARD_EVENT_STAMINA_RECOVER_UP': 'stamina',
}


def event_bonus(skills):
    counts = Counter()
    for skill in skills:
        if skill.get('phase', 'PRODUCE_START') == 'PRODUCE_START' and skill['effect_type'] in _EVENT_TYPES:
            counts[_EVENT_TYPES[skill['effect_type']]] += skill['value']
    return dict(counts)


def _gift_gains(master, idol, supports, memories, *, actual_deck=None):
    import build8
    from GakumasCLI.produce.produce_effects import occasions_count

    # The HUD already includes the starting gifts. The model's opening vector
    # precedes them. Undo only deterministic, independently identifiable gains.
    gains, evidence = Counter(), {}
    gifts = [m['gift'] for m in memories if m['gift'] and m['gift']['phase'] == 1]
    # Sim._auto_memory_cards appends all opening gifts before _auto_fire.
    # The starting deck and own cards are inserted with fire=False.
    initial = master.exam_initial[master.initial_deck['produce-007', idol['focus']]]
    ids = initial['produceCardIds']
    levels = initial.get('produceCardUpgradeCounts') or [0] * len(ids)
    deck = [(key, up or 0) for key, up in zip(ids, levels, strict=True)]
    deck.extend((c['id'], c['up']) for c in [*idol['cards'], *gifts])
    events = [('GET_PRODUCE_CARD', dict(card=c['id'], upgrade=c['up'], deck=deck)) for c in gifts]
    for group, owners, attr in [('support', supports, 'skills'), ('memory', memories, 'ordinary')]:
        for i, owner in enumerate(owners):
            source = f"support:{i}:{owner['id']}" if group == 'support' else f'memory:{i}'
            for skill in owner[attr]:
                if skill['phase'] != 'GET_PRODUCE_CARD' or skill['effect_type'] not in build8._GAIN:
                    continue
                cond = skill['cond']
                if events and set(cond) - {'card_search', 'search_count', 'deck_min'}:
                    raise ValueError('HIF8: unknown opening gift condition')
                if events and actual_deck is not None and ('search_count' in cond or 'deck_min' in cond):
                    visible = Counter((c['id'], c['up']) for c in actual_deck if not c.get('deleted'))
                    if visible != Counter(deck):
                        raise ValueError('HIF8: opening deck differs from gift trigger evidence')
                count = occasions_count(SimpleNamespace(**skill), events, master.cs)
                if not count:
                    continue
                if skill['rate_permil'] != 1000 or skill['held'] or skill['value'] != skill['value_max']:
                    raise ValueError('HIF8: opening gift gain needs an independent receipt')
                gains[skill['effect_type']] += skill['value'] * count
                # Lower bounds on attributable uses, never a synthetic complete event log.
                evidence[source + '|' + skill['id']] = [count, False]
    return gains, evidence


def _check_start(master, idol, account, actual, expected):
    """Validate observable effects without guessing the user's unobserved unlocks."""
    import build8

    def panels(index):
        key = _PANEL + index
        yield Counter()
        if key not in account.get('growth_panel', {}):
            for (sid, _), row in master.panels.items():
                if sid == key:
                    effects = [build8._effect(master, eid) for eid in row['produceEffectIds']]
                    yield Counter({e['effect_type']: e['value'] for e in effects})

    # Each growth panel changes its axis and its growth together. A single
    # subset of ending bonuses must account for all axes and max stamina.
    endings = master.extra['true_end_bonus'].get(idol['character'], {})
    if 'true_ends' in account:
        endings = {}
    axes = [(axis, list(panels(f'{i:02d}'))) for i, axis in enumerate(build8.AXES, 1)]

    def matches(rows):
        bonus = Counter()
        for delta in rows:
            bonus.update(delta)
        if actual['max_stamina'] != expected['max_stamina'] + bonus['stamina']:
            return False
        for axis, choices in axes:
            a = actual['params'][axis] - expected['params'][axis] - bonus[axis]
            b = actual['growth'][axis] - expected['growth'][axis] - bonus['g_' + axis]
            if not any(p[axis.upper() + '_ADDITION'] == a and p[axis.upper() + '_GROWTH_RATE_ADDITION'] == b
                       for p in choices):
                return False
        return True

    if not any(matches(rows) for i in range(len(endings) + 1) for rows in combinations(endings.values(), i)):
        raise ValueError('HIF8: opening growth, stamina or parameter mismatch')
    if not any(actual['pp'] == expected['pp'] + p['PRODUCE_POINT_ADDITION_DISABLE_TRIGGER'] for p in panels('07')):
        raise ValueError('HIF8: opening points mismatch')
    for key in actual.keys() - {'params', 'growth', 'pp', 'max_stamina'}:
        if actual[key] != expected[key]:
            raise ValueError('HIF8: opening mismatch ' + key)


def _equipped(game, desc):
    """Validate the exact issued enchant chain, including an off-plan memory on a common card."""
    import enrich8
    import features8
    from GKMSPS.ps import exam, records
    from GakumasCLI.scenario.hif import resolve_hif_memory_abilities

    by_enchant = {}
    for memory in desc['memories']:
        for skill in memory['hif']:
            by_enchant.setdefault(skill['enchant'], skill)
    if list(by_enchant) != game.s['memory_enchants'] or len(by_enchant) > 4:
        raise ValueError('HIF8: actual memory abilities mismatch')
    aids = [skill['ability_id'] for skill in by_enchant.values()]
    plans = [records.hif_plan(aid) for aid in aids]
    if all(plan == '1' for plan in plans):
        return enrich8._equipped(game, desc), []
    # The simulator's example roster assumes every *target* belongs to Sense.
    # Actual carried HIF abilities can target another plan. Verify the exact
    # target against both masters. Never substitute a Sense card or infer a use.
    enchants, details = resolve_hif_memory_abilities(exam.master(), aids)
    equipped, off_plan = [], []
    for expected, plan, enchant, info in zip(by_enchant, plans, enchants, details, strict=True):
        target = by_enchant[expected]['target']
        card = game.d.card(target, 0)
        search = game.d.cs.rows.get(info['target_search_id']) or {}
        if (plan not in ('1', '2', '3') or card['planType']['name'] != 'PRODUCE_PLAN_TYPE_PLAN' + plan
                or enchant != expected or info['enchant_start'] != expected or not info['enchant_on_play']
                or info['uses'] <= 0 or search.get('produceCardIds') != [target]):
            raise ValueError('HIF8: unknown memory target or trigger')
        row = dict(enchant=enchant, target=target, effect_ids=list(info['effect_ids']))
        features8.ability_kind(row)
        equipped.append(row)
        if plan != '1':
            off_plan.append(target)
    return equipped, off_plan


def formation(game, form):
    """Check what can be bound to the actual team before the charged start."""
    import build8

    state, master = game.s, game.d
    if (form['idol']['id'] != 'i_card-kcna-3-014' or len(form['supports']) != 6
            or len({sc['id'] for sc in form['supports']}) != 6 or len(form['memories']) > 4
            or [i for i, sc in enumerate(form['supports']) if sc['rental']] != [5]):
        raise ValueError('HIF8: expected an observed Sora selection opening')
    idol, account = build8._identity(game, form)
    supports = [build8._support(master, row) for row in form['supports']]
    memories = [build8._memory(master, row) for row in form['memories']]
    for phase in (1, 2):
        issued = [(c['id'], c['up'], sorted(map(tuple, c.get('cz', ())))) for c in state['memory_cards'][str(phase)]]
        declared = [(g['id'], g['up'], sorted((x['id'], x['customize_count']) for x in g['customizes']))
                    for m in memories if (g := m['gift']) and g['phase'] == phase]
        if issued != declared:
            raise ValueError('HIF8: memory timing, upgrade or customization mismatch')
    return idol, account, supports, memories


def opening(game, form):
    """Use only the fields consumed by features8, with their real day-one checks."""
    import build8

    state, master = game.s, game.d
    if state['produce_id'] != 'produce-007' or state['step'] != 1 or form['idol']['id'] != state['idol']:
        raise ValueError('HIF8: missing selection opening')
    idol, account, supports, memories = formation(game, form)
    gains, evidence = _gift_gains(master, idol, supports, memories, actual_deck=state['deck'])
    initial = {k: state[k] for k in ('growth', 'sp_rate', 'max_stamina', 'star_permil', 'audition_bonus',
                                     'reroll', 'exclude', 'drink_limit')}
    initial['params'] = {k: state['params'][k] - gains[k.upper() + '_ADDITION'] for k in build8.AXES}
    initial['pp'] = state['pp'] - gains['PRODUCE_POINT_ADDITION'] - gains['PRODUCE_POINT_ADDITION_DISABLE_TRIGGER']
    initial['shop_refresh'] = state['shop']['refresh']
    _check_start(master, idol, account, initial, build8._initial(master, idol, account, supports, memories))
    shared = event_bonus([*idol['effects'], *account['effects'],
                          *(sk for panel in account['panels'] if not panel['final'] for sk in panel['effects']),
                          *(sk for m in memories for sk in m['ordinary'])])
    desc = dict(initial=initial, supports=supports, memories=memories)
    equipped, off_plan = _equipped(game, desc)
    return dict(desc=desc, equipped=equipped), shared, evidence, off_plan
