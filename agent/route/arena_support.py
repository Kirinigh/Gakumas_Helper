"""Bind contest objectives to actual support events and existing formation controls."""

from collections import defaultdict

from agent.production.loop.errors import ResumeBlocked


def item_events(master, support):
    """Use the concrete reward, never the number or title of an unrelated story."""
    if not support:
        return {}
    wanted = set(support.values())
    details = {r['id']: r['produceEffectIds'] for r in master.rows('ProduceStepEventDetail')}
    rewards = {r['id']: [v['resourceId'] for v in r.get('produceRewards', ())
                          if v['resourceType'] == 'ProduceResourceType_ProduceItem']
               for r in master.rows('ProduceEffect')}
    matches = defaultdict(set)
    for row in master.rows('ProduceEventSupportCard'):
        sid = row['supportCardId']
        if sid not in wanted:
            continue
        for effect in details.get(row['produceStepEventDetailId'], ()):
            for item in rewards.get(effect, ()):
                if support.get(item) == sid:
                    matches[item].add((row['number'], row['supportCardLevel']))
    if any(len(matches[key]) != 1 for key in support):
        raise ValueError('竞技场练卡：无法唯一核对目标支援剧情和奖励。')
    return {item: next(iter(matches[item])) for item in support}


def _ready(levels, support, events):
    return {item for item, sid in support.items() if levels.get(sid, 0) >= events[item][1]}


def _stat_value(team, main, needs, base_hp):
    """Relative formation preference. Actual graduation stats must still be read on stage."""
    from agent.production.brain import support_select as select

    sp = select.sp_counts(team)
    weights = {axis: min(1, value / 3360) for axis, value in zip(('Vo', 'Da', 'Vi'), needs)}
    bonus, stamina = 0, 0
    for slot in team:
        for effect, amount, trigger, limit in slot.skills:
            if not amount:
                continue
            kind = effect.removeprefix('ProduceEffectType_')
            if kind == 'MaxStaminaAddition':
                stamina += amount
            for axis, label in (('Vo', 'Vocal'), ('Da', 'Dance'), ('Vi', 'Visual')):
                if kind == label + 'GrowthRateAddition':
                    bonus += weights[axis] * amount / 1000 * (1100 if axis == main else 450)
                elif kind == label + 'Addition':
                    count = select._trigger_count(trigger or '', sp)
                    bonus += weights[axis] * amount * (min(count, limit) if limit else count)
        for event in slot.events:
            if event[0] == 'param':
                bonus += weights[event[1]] * event[2]
    # Use a bounded preference for actual maximum HP. In-run healing doesn't
    # contribute to the inherited maximum, and excess HP adds no extra bias.
    return round(bonus + 25 * min(max(0, needs[3] - base_hp), stamina), 2)


def _excess(run, ids):
    limit = getattr(run, 'item_limit', None)
    return max(0, len(run.item_sources.intersection(ids)) - limit) if limit is not None else 0


def prioritize(plan, inventory, run):
    """Improve target coverage only through owned slots. Keep the existing rental as-is."""
    from agent.production.brain import support_select as select

    original = plan['support']
    needs = getattr(run, 'stats', (0, 0, 0, 0))
    extra = getattr(run, 'bonus_support', set())
    final = getattr(run, 'final_support', {})
    if original.get('error'):
        return
    own, rental = list(original.get('own') or ()), original.get('rental')
    if len(own) != 5 or not rental:
        return
    wanted = {sid: run.events[key][1] for key, sid in run.plan.support.items()}
    reserved = rental['support_card_id']
    over = _excess(run, [reserved, *(row.get('support_card_id') for row in own)])
    if not (run.plan.support or extra or any(needs) or over):
        return
    by_id = defaultdict(list)
    for row in select.normalize_inventory(inventory)['cards']:
        cid = row['support_card_id']
        if ((cid in wanted or cid in extra or any(needs) or over) and cid != reserved and not row.get('rental')
                and type(row.get('level')) is int and row['level'] >= wanted.get(cid, 1)):
            by_id[cid].append(row)
    candidates = [rows[0] for rows in by_id.values() if len(rows) == 1]
    main = plan['main_attr']
    swaps = []
    with select.using(main, plan['idol']['plan']):
        def value(team):
            required = sum(s.card_id in wanted and s.level >= wanted[s.card_id] for s in team)
            inherited = sum(s.card_id in final for s in team)
            reward = sum(s.card_id in extra for s in team)
            bias = _stat_value(team, main, needs, run.base_hp) if any(needs) else 0
            base, _ = select.formation_value(team)
            excess = _excess(run, (s.card_id for s in team))
            return -excess, min(required, run.plan.minimum_items), inherited, reward, required, round(bias + base, 2), bias

        team = [select.make_slot(o) for o in own] + [select.make_slot(rental, rental=True)]
        if not all(team) or not select._legal(team, rental=True, any_attr=True):
            return
        candidates = [s for c in candidates if (s := select.make_slot(c))]
        for _ in range(5):
            baseline = best_score = value(team)
            best_swap = None
            current = {slot.card_id for slot in team}
            for slot in candidates:
                if slot.card_id in current:
                    continue
                # The largest permanent HP sources are Assist cards without
                # a Vo/Da/Vi axis. Keep SP sources when using a flex slot.
                boosts_hp = needs[3] and any(kind.endswith('_MaxStaminaAddition') and amount
                                            for kind, amount, _, _ in slot.skills)
                for index, old in enumerate(team[:5]):
                    reducing = (baseline[0] < 0 and old.card_id in run.item_sources and slot.card_id not in run.item_sources)
                    if not reducing and slot.card_id not in wanted and slot.card_id not in extra and (
                            (old.attr != slot.attr and not boosts_hp) or not old.sp_rate.keys() <= slot.sp_rate.keys()):
                        continue
                    trial = team.copy()
                    trial[index] = slot
                    if not select._legal(trial, rental=True, any_attr=True):
                        continue
                    score = value(trial)
                    if score > best_score and (score[:-2] > baseline[:-2] or score[-1] > baseline[-1]):
                        best_score, best_swap = score, (index, slot)
            if not best_swap:
                break
            index, slot = best_swap
            swaps.append(dict(previous=team[index].card_id, selected=slot.card_id))
            team[index] = slot
        if _excess(run, (s.card_id for s in team)):
            raise ResumeBlocked(f'竞技场练卡：无法保留当前租借并将可继承支援 P 道具减至 {run.item_limit} 件。')
        if swaps:
            score, sp = select.formation_value(team)
            best = select.summary(team, score, sp)
            own = [select._describe(s, sp) for s in team[:5]]
    if swaps:
        # Cached SP/rate comparisons describe the previous five slots only.
        plan['support'] = {key: original[key] for key in
                           ('set', 'main_attr', 'rental', 'rental_rule', 'rental_estimated') if key in original}
        plan['support'].update(method='arena', own=own, arena_swaps=swaps,
                               **{key: best[key] for key in ('counts', 'sp_lessons', 'value')})
        plan.setdefault('notes', []).append(f'竞技场练卡：按目标剧情、支援奖励和属性需求调整自有支援 {len(swaps)} 次，保留原租借设置。')
        plan.pop('guide_check', None)


def _team(page):
    if not page or page.get('view') != 'step2':
        return None
    team = [*page.get('slots', ()), (page.get('rental') or {}).get('tile')]
    levels = {}
    for row in team:
        if not row or not row.get('support_card_id') or type(row.get('level')) is not int or row['level'] <= 0:
            return None
        levels[row['support_card_id']] = row['level']
    return levels if len(team) == len(levels) == 6 else None


def confirm_team(rt, run):
    from agent.production.vision.support_screens import read_support_formation

    if not run.plan.support and not run.bonus_support and getattr(run, 'item_limit', None) is None:
        return
    observed = []
    for _ in range(2):
        frame = rt.screen.shot()
        observed.append(None if frame.has_dialog else _team(read_support_formation(frame.img, notify=False)))
        if len(observed) == 1:
            rt.sleep(.20)
    if not observed[0] or observed[0] != observed[1]:
        raise ResumeBlocked('竞技场练卡：支援编成或等级无法复核，未提交选拔开始。')
    levels = observed[0]
    excess = _excess(run, levels)
    if excess:
        raise ResumeBlocked(f'竞技场练卡：当前编成可提供 {run.item_limit + excess} 件可继承支援 P 道具，'
                            f'上限 {run.item_limit} 件（含租借）。请调整编成。')
    eligible = _ready(levels, run.plan.support, run.events)
    run.save(team=levels, eligible=sorted(eligible))
    required = set(run.final_support) - set(levels)
    if required:
        missing = '、'.join(run.final_support[k] for k in sorted(required))
        if run.job.goals.mode == 'all':
            raise ResumeBlocked(f'竞技场练卡：当前编成缺少最终道具「{missing}」对应的支援，未提交选拔开局。')
        run.message(f'最终备选道具「{missing}」对应的支援不在当前编成。')
    if run.plan.support:
        names = '、'.join(run.item_names[item] for item in sorted(eligible))
        run.message(f'当前编成可触发「{names or "无"}」，选拔至少要拿到 {run.plan.minimum_items} 件。')
    if len(eligible) < run.plan.minimum_items:
        raise ResumeBlocked(f'竞技场练卡：当前编成只能提供 {len(eligible)} 个目标道具，低于要求，未提交开局。')


def confirmed_rewards(run, observed, pages):
    """The event pages must span the same six supports with no conflicting repeated row."""
    team = run.state.get('team')
    if not team or len(team) != 6 or observed != team:
        raise ResumeBlocked('竞技场练卡：选拔回忆中的支援与本局编成不符。')
    fired = {}
    for page in pages:
        for sid, numbers in page.items():
            if fired.setdefault(sid, numbers) != numbers:
                raise ResumeBlocked('竞技场练卡：同一支援的事件状态前后矛盾。')
    if fired.keys() != team.keys():
        raise ResumeBlocked('竞技场练卡：未读全选拔回忆的支援事件。')
    eligible = _ready(team, run.plan.support, run.events)
    rewards = {item for item in eligible if run.events[item][0] in fired[run.plan.support[item]]}
    if not run.items <= rewards:
        raise ResumeBlocked('竞技场练卡：支援剧情与道具入手记录不一致。')
    return rewards
