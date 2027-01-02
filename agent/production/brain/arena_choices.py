"""Re-rank legal HIF reward and exchange choices without controlling the UI."""

from dataclasses import replace

from agent.production.contracts import Action, ActionKind

from .memory_targets import permanent_grade


def _known(options, names):
    return (options and all(isinstance(r, dict) and r.get('card_id') in names
                            and permanent_grade(r.get('upgrade'))
                            and r.get('available') is not False and not r.get('disabled') for r in options))


def _decision(old, action, reason):
    return replace(old, action=action, reason='竞技场练卡：' + reason, source='rule', plugin=None)


def _guidance(run, fields, original):
    """Use the observed guidance grid. Only count a previous branch after its successful action."""
    cards = fields.get('cards') or []
    points = fields.get('produce_point')
    targets = getattr(run, 'custom', ())
    if not targets or original.action.kind not in (ActionKind.CUSTOMIZE_CARD, ActionKind.CUSTOMIZE_END):
        return original
    end = _decision(original, Action(ActionKind.CUSTOMIZE_END), '没有能核实的目标定制，保留 P 点')
    if (not cards or fields.get('view') != 'select' or type(points) is not int or fields.get('cards_left') == 0
            or run.state.get('uncertain_deck') or len({c.get('index') for c in cards}) != len(cards)):
        return end
    history = run.state.get('guidance', [])
    for target in targets:
        rows = [c for c in cards if c.get('card_id') == target.cid and c.get('upgrade') == target.grade]
        held = [c for c in run.cards.rows if c['card_id'] == target.cid]
        if (len(rows) != 1 or len(held) != 1 or held[0]['upgrade'] != target.grade
                or held[0]['source'] not in ('enhanced', 'changed')):
            continue
        card, = rows
        index = card.get('index')
        if card.get('available') is not True or type(index) is not int or index < 0:
            continue
        menu = run.branches[target.cid, target.grade]
        done = [h for h in history if h['card_id'] == target.cid]
        if card.get('customized') is not bool(done) or any(
                h.get('customize_id') not in menu or h.get('deck_index') != index for h in done):
            continue
        for i, key in enumerate(menu):
            already = sum(h['levels'] for h in done if h['customize_id'] == key)
            need = target.custom[i] - already
            if need <= 0:
                continue
            offers = [o for o in card.get('customizations') or () if o.get('id') == key and o.get('item_index') == i]
            if len(offers) != 1 or offers[0].get('available') is False:
                continue
            prices = run.prices.get(key, ())[already:already+need]
            if len(prices) != need or sum(prices) > points:
                continue
            if offers[0].get('source') == 'screen' and offers[0].get('price') != prices[0]:
                continue
            action = Action(ActionKind.CUSTOMIZE_CARD, dict(card_index=index, card_id=target.cid, customize_id=key,
                                                            item_index=i, levels=need))
            return _decision(original, action, f'{target.name} 第 {i+1} 项定制 +{need}（预计 {sum(prices)} P）')
    return end


def prefer_reward(run, host, page, state, decision, *, n_options=None):
    """Keep waits, uncertainty, explicit manual handling and non-reward actions intact."""
    action = decision.action
    fields, plan = state.page_fields, run.plan
    if action.kind == ActionKind.WAIT or action.args.get('cancel'):
        return decision
    if page == 'SPECIAL_GUIDANCE':
        return _guidance(run, fields, decision)
    if page == 'SELECT_PITEM' and action.kind == ActionKind.ACTIVATE_EFFECT:
        offers = fields.get('pitems') or []
        wanted = [i for i, o in enumerate(offers) if o.get('pitem_id') in plan.support
                  and o['pitem_id'] not in run.items and o.get('available') is not False]
        if len(wanted) == 1 and (n_options is None or wanted[0] < n_options):
            return _decision(decision, Action.activate_effect(wanted[0]), '优先尚未获得的目标 P 道具')
        return decision
    if not plan.goals:
        return decision
    if page == 'SKILL_CARD_ENHANCE' and action.kind == ActionKind.ENHANCE_CARD:
        # Let Hiro choose among the remaining legal rows, using original indices.
        keep_plain = {cid for cid, goals in plan.goals.items() if any(not g.either and not g.grade for g in goals)}
        if action.args.get('card_id') in keep_plain:
            cards = [c for c in fields.get('cards') or () if c.get('card_id') not in keep_plain]
            return host.enhance_card(replace(state, page_fields=dict(fields, cards=cards)))
        return decision
    if page in ('SKILL_CARD_CHANGE_2', 'SKILL_CARD_REMOVAL'):
        # An external policy might not have used the host's filtered cull pool.
        changing = page == 'SKILL_CARD_CHANGE_2'
        cid = action.args.get('remove_card_id' if changing else 'card_id')
        level = action.args.get('remove_upgrade' if changing else 'upgrade')
        if (action.kind in (ActionKind.REMOVE_CARD, ActionKind.CHANGE_CARD)
                and plan.protect(cid, level, run.cards.rows)):
            return _decision(decision, Action(action.kind, dict(cancel=True)), '保护目标牌，不删除或换出')
        return decision
    changing = page == 'SKILL_CARD_CHANGE_1'
    if not changing and page != 'SELECT_CARD':
        return decision
    offers = fields.get('candidates')
    if (not _known(offers, plan.names) or n_options is not None and n_options != len(offers)
            or fields.get('agree') is False):
        return decision
    if changing:
        if action.kind != ActionKind.CHANGE_CARD or action.args.get('stage') != 1:
            return decision
        slots = [c.get('index') for c in offers]
        if any(type(n) is not int or n < 0 for n in slots) or len(set(slots)) != len(slots):
            return decision
        original = action.args.get('pick_index')
    else:
        if action.kind not in (ActionKind.ACTIVATE_EFFECT, ActionKind.EXCLUDE_CARD, ActionKind.REROLL):
            return decision
        slots = list(range(len(offers)))
        picks = action.args.get('pick_indexes') or ()
        if action.kind == ActionKind.ACTIVATE_EFFECT and len(picks) != 1:
            return decision
        original = picks[0] if picks else None
    # On a change the second page supplies the grade. A candidate cannot be
    # credited until the actual outgoing form has a receipt.
    transfer = {c['upgrade'] for c in run.cards.rows if changing and permanent_grade(c['upgrade'])
                and c['card_id'] not in plan.ignored and not plan.protect(c['card_id'], c['upgrade'], run.cards.rows)}
    priorities = [max(plan.priority(c['card_id'], level, run.cards.rows)
                      for level in transfer or (c['upgrade'],)) for c in offers]
    best = max(priorities)
    if best[0] < 3 and action.kind in (ActionKind.REROLL, ActionKind.EXCLUDE_CARD):
        return decision
    choices = [i for i, rank in enumerate(priorities) if rank == best]
    # Grade, missing copies and existing arena priorities always outrank
    # personal preferences. Only break ties within that exact tier.
    from .cultivation_policy import current

    policy = current()
    if policy and policy.arena and len(choices) > 1:
        ranked = {i: policy.preference(offers[i]['card_id']) for i in choices}
        top = max(ranked.values())
        choices = [i for i in choices if ranked[i] == top]
    if original in slots and slots.index(original) in choices:
        index = slots.index(original)
    elif len(choices) == 1:
        index, = choices
    else:
        # Use the existing route's value comparison only within the tied tier.
        from .deck_value import card_value

        if policy and policy.arena and policy.adaptive:
            index = max(choices, key=lambda i: (policy.rank(offers[i]['card_id']) or (-1,), -i))
        else:
            index = max(choices, key=lambda i: (card_value(offers[i]['card_id'], offers[i]['upgrade']), -i))
    selected = offers[index]
    cid, slot = selected['card_id'], slots[index]
    if changing:
        host.change_target = cid
        result = Action(ActionKind.CHANGE_CARD, dict(stage=1, pick_index=slot))
    else:
        result = Action.activate_effect(slot)
    rank = ('普通唯一目标', '普通目标', '普通卡', '强化杂卡', '强化过渡卡', '强化目标')[best[0]]
    title = plan.names[cid] + '+' * selected['upgrade']
    return _decision(decision, result, f'{"换入候选" if changing else "选卡"} {title}（{rank}）')


def cull_pool(run, pool, op, incoming):
    """Never add an option that the normal route excluded as illegal or protected."""
    plan, rows = run.plan, run.cards.rows
    if not plan.goals:
        return pool
    kept = [r for r in pool if r.get('card_id') and not plan.protect(r['card_id'], r.get('upgrade'), rows)]
    if op == 'change' and incoming in plan.goals:
        # A plain outgoing card would create the very ordinary target we are avoiding.
        kept = [r for r in kept if type(r.get('upgrade')) is int
                and any(g.accepts(r['upgrade']) for g in plan.goals[incoming])]

    def order(row):
        cid = row['card_id']
        if cid in plan.goals:
            return 0  # Only risky ordinary-origin copies survived the protection test.
        return 3 if cid in plan.transition else 2 if cid in plan.ignored or cid in plan.switch_junk else 1

    return sorted(kept, key=order)
