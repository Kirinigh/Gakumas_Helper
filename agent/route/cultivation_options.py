"""Client view of the effective HIF base. No capture, device or input imports."""

from agent.production.brain import flows, guides, idol_know, guide_updates, cultivation_policy
from agent.production.state import context
from agent.production.state import schedule_templates as templates
from agent.production.state.produce import FINALS, SELECTION
from agent.production.state.memory_priority import PROFILES


def _describe(node, params):
    if isinstance(node, templates.Branch):
        conditions = []
        for test, limit in node.cond:
            name, op = templates.CONDITIONS[test]
            if isinstance(limit, str):
                limit = params.get(limit[1:], limit)
            label = {'stamina': 'HP', 'stamina_pct': 'HP %', 'produce_point': 'P'}[name]
            conditions.append(f"{label} {'<' if op == 'lt' else '≥'} {limit}")
        return dict(when=' + '.join(conditions), yes=_describe(node.then, params), no=_describe(node.other, params))
    return [spec.text for spec in node.specs] if node else []


def _days(idol, mode):
    book = templates.load()
    layers = book.layers(mode, idol, templates._plan_of(idol) if book.needs_plan and idol else None)
    params = book.parameters(layers)
    calendar = context.schedule(mode)
    for step in range(1, len(calendar.export()['stages']) + 1):
        options = calendar.stage(step).get('options') or []
        row = dict(key=f'{mode}/{step}', step=step, options=options, base=[], builtin=True)
        for _, doc, block in layers:
            found = block.node(step)
            if found and not templates.undefined_refs(found[0], params):
                row.update(base=_describe(found[0], params), builtin=doc.builtin)
                break
        yield row


def _cards(policy, hits, edited):
    profile = PROFILES.get(policy.flow, {})
    builtin = profile.get('by_id', {})
    loop = flows.loop_parts(policy.idol)
    rows = []
    base_ids = dict.fromkeys([*builtin, *loop, *(hits.prefer if hits else ()), *(hits.avoid if hits else ())])
    # A later guide may drop a card which still has a saved override. Let the
    # editor show and remove that override without folding it into the base.
    for cid in dict.fromkeys([*base_ids, *edited]):
        if not isinstance(cid, str) or not cid.startswith('p_card-'):
            continue
        base = builtin.get(cid, {})
        try:
            name = context.card_name(cid, 0)
        except (LookupError, ValueError):
            name = base.get('name')
        if not name:
            continue
        local = base.get('weight')
        online = hits.weight(cid) if hits and cid in hits.prefer else None
        rows.append(dict(id=cid, name=name, local=local, online=online, loop=cid in loop,
                         avoid=bool(hits and hits.avoided(cid)), edited_only=cid not in base_ids,
                         value=max(local or 0, online or 0) if cid in base_ids else None))
    return sorted(rows, key=lambda row: (row['edited_only'], row['avoid'], -(row['value'] or 0)))


def _publication(package, idol):
    """Original per-idol rows, distinct from effective defaults, eligibility and inventory."""
    if not idol:
        return {}
    result = {}
    for entry in package.rows:
        if entry.scope.get('idol_card') != idol or entry.raw.get('kind') != 'stat':
            continue
        key = entry.decision
        if key == 'params_target':
            targets = entry.content.get('targets') or {}
            if isinstance(targets, dict):
                result[key] = [dict(name=axis.capitalize(), value=str(values['p50']))
                               for axis in ('vo', 'da', 'vi') if isinstance(values := targets.get(axis), dict)
                               and type(values.get('p50')) in (float, int)]
            continue
        if key not in ('card_upgrade', 'card_remove', 'formation.support', 'formation.memory',
                       'formation.main_attr', 'formation.pitem'):
            continue
        table = {'formation.support': 'SupportCard', 'formation.pitem': 'ProduceItem'}.get(key)
        rows = result.setdefault(key, [])
        for item in guides.merge([guides.Hit(entry)]):
            try:
                if table:
                    name = context.catalog().one(table, item.id)['name']
                elif key == 'formation.main_attr':
                    name = {'vo': 'Vo', 'da': 'Da', 'vi': 'Vi'}[item.id.lower()]
                else:
                    name = context.card_name(item.id)
                stat = item.fields.get('stat') or {}
                ratio = stat.get('kept' if key == 'card_remove' else 'share')
                value = f'{float(ratio):.0%}' if ratio is not None else '—'
            except (LookupError, ValueError, TypeError, OverflowError):
                continue
            rows.append(dict(name=name, value=value, side=item.side))
    return {key: rows for key, rows in result.items() if rows}


def preview(idol, *, check=False, manual=False, edited=()):
    result = guide_updates.refresh(manual=manual) if manual or check else 'read'
    policy = cultivation_policy.build_cultivation_policy({'preset': 'online'}, idol=guides.norm_idol(idol))
    with cultivation_policy.bind(policy, refresh=False):
        package = guides.bound_snapshot()
        hits = idol_know.card_know(SELECTION, policy.idol) if policy.use_guides else None
        meta = dict(result=result, version=package.version, updated=package.updated, published=package.published,
                    checked=package.checked, stale=not guide_updates.fresh(package), source=package.source,
                    flow=policy.flow, adaptive=policy.adaptive, matches=len(hits.prefer) if hits else 0,
                    count=len(package.rows))
        return dict(meta=meta, cards=_cards(policy, hits, edited), qualify=list(_days(policy.idol, SELECTION)),
                    main=list(_days(policy.idol, FINALS)), publication=_publication(package, policy.idol))


def request(fields):
    if fields.get('action') == 'hif_guides':
        return preview(fields.get('idol'), check=fields.get('check') is True, manual=fields.get('manual') is True,
                       edited=fields.get('edited') or ())
    if fields.get('action') == 'formation_preview':
        from agent.production.brain.formation_import import preview as inspect_plan

        try:
            return inspect_plan(fields['document'])
        except (KeyError, TypeError, AttributeError, LookupError) as exc:
            raise ValueError('本机主表无法核对这份编成的偶像或卡片。') from exc
    raise ValueError('无法识别培育设置操作')
