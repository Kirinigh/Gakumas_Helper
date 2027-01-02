"""Score the observed GKH inventory, preserving the identity of each memory.

Ranking policy, factors and selector fields adapted from matto49/hiro-gakumas-hero
df0d2ae9 brain/formation.py (AGPL-3.0-or-later).
"""

from bisect import bisect_right
from datetime import datetime
from itertools import combinations
from collections import Counter, defaultdict
from dataclasses import dataclass

from agent.production.state import memory_priority as priority
from agent.production.state.context import catalog

SLOTS = 4
RANKED_MIN_SHARE = 0.05
_ATTRIBUTES = {'Vo': 'Vocal', 'Da': 'Dance', 'Vi': 'Visual'}
_DAYDREAM = 'p_card-02-act-1_037'


def _support_skills(card_id, level, limit_rank=None, plan=None):
    from agent.production.defaults.assets import source

    return list(source().support_effects(card_id, level, limit_rank=limit_rank, plan=plan) or ())


def support_profile(cards, plan):
    from agent.production.state.knowledge import SUPPORT_MAIN_TARGET

    counts = dict.fromkeys(_ATTRIBUTES, 0)
    effects = {key: Counter() for key in _ATTRIBUTES}
    levels = 0
    types = {f'SupportCardType_{name}': attr for attr, name in _ATTRIBUTES.items()}
    for item in cards:
        try:
            cid = item['support_card_id']
            attr = types[catalog().one('SupportCard', cid)['type']]
        except KeyError:
            continue
        counts[attr] += 1
        level = item.get('level') or 0
        levels += level
        skills = _support_skills(cid, level or 1, item.get('limit_rank'), plan)
        kinds = {s['effect_type'] for s in skills}
        name = _ATTRIBUTES[attr]
        effects[attr].update(
            sp_rate=f'ProduceEffectType_Lesson{name}SpChangeRatePermilAddition' in kinds,
            sp_end=any((s.get('trigger_id') or '').endswith(f'lesson_{name.lower()}_sp') for s in skills),
            growth=f'ProduceEffectType_{name}GrowthRateAddition' in kinds,
        )
    main = max(counts, key=lambda a: (counts[a], effects[a]['sp_rate']))
    # Counter.update on the first card can store the boolean itself. The
    # profile exports counts, including when there is exactly one main card.
    stats = {k: int(effects[main][k]) for k in ('sp_rate', 'sp_end', 'growth')}
    key = (min(SUPPORT_MAIN_TARGET, counts[main]), *stats.values(), levels)
    return dict(main_attr=main, counts=counts, levels=levels, key=key, **stats)


def _custom_keys(row):
    if not row.get('customizations'):
        return ''
    from .deck_choices import _customize_text

    return '|'.join(map(_customize_text, row['customizations']))


def _swaps_hand(card_id):
    from .cards import description_text

    try:
        card = catalog().card(card_id)
    except KeyError:
        return False
    text = description_text(card.get('produceDescriptions')) or card.get('effectDisplayText') or ''
    return '手札をすべて入れ替える' in text


def memory_profile(memories):
    from agent.production.state.knowledge import MEMORY_WANT

    texts = {}
    opening = False
    for row in memories:
        cid, text = row.get('card_id'), _custom_keys(row)
        texts.setdefault(cid, text)
        opening |= cid == _DAYDREAM and 'initial_add' in text
    score, hits, conflicts = 0, [], []
    for cid, name, value, keys, _ in MEMORY_WANT:
        if cid in texts:
            matches = any(key in texts[cid] for key in keys)
            hits.append(name + ('（推荐定制）' if matches else ''))
            score += value + matches
    if opening and any(_swaps_hand(cid) for cid in texts if cid):
        score -= 2
        conflicts.append('仕切り直し 等换手牌卡与开局入手的 デイドリーミング 同在：开局容易把核心洗掉（-2）')
    return dict(score=score, hits=hits, conflicts=conflicts)


def star_rank(star):
    from agent.production.state.knowledge import STAR_RANK_LINES

    return None if star is None else bisect_right(STAR_RANK_LINES, star) - 1


def qualify_memory_profile(mem, idol_card_id):
    """A preset must match the idol and event before comparing its deck and stats."""
    from agent.production.state import knowledge as k

    problems, notes, musts, missing = [], [], [], []
    owner = mem.get('idol_card_id') or ''
    if idol_card_id is not None and owner.replace('i_card-skin-', 'i_card-') != idol_card_id.replace('i_card-skin-', 'i_card-'):
        problems.append(f"不是同一张偶像卡（{mem.get('idol_card_id')}）")
    if mem.get('event_mode'):
        problems.append('活动模式下生成的回忆，只能打活动模式的本战 [wiki]')
    ids = [item.get('card_id') for item in mem.get('deck') or ()]
    for cid, row in k.YARUKI_CARDS.items():
        if row.get('must'):
            (musts if cid in ids else missing).append(row['name'])
    counts = Counter(map(k.card_role, ids))
    core = {role: counts[role] for role in k.CORE_ROLES}
    missing_roles = [k.ROLES[role] for role, count in core.items() if not count]
    conflicts = sum(bool(k.is_conflict(cid)) for cid in ids)
    if missing:
        notes.append('缺必拿 ' + '、'.join(missing))
    if missing_roles:
        notes.append('缺本战核心：' + '、'.join(missing_roles))
    if conflicts:
        notes.append(f'带了 {conflicts} 张冲突牌（ハイテンション / 好印象系）')
    params, passed = mem.get('params') or {}, 0
    try:
        trend, order = k.idol_trend(idol_card_id or owner)
    except (KeyError, IndexError):
        trend, order = None, ()
    lines = k.FINALS_PARAM_LINES.get(trend, {})
    for pos, attr in enumerate(order, 1):
        low, high = lines.get(f'流{pos}', (None, None))
        line = high or low
        if line is not None and (value := params.get(attr)) is not None:
            if value >= line:
                passed += 1
            else:
                notes.append(f'{attr} {value} 低于本战流{pos}审查线 {line}')
    star, limit = mem.get('star'), k.FINALS_STAR_LINES['r1']
    if star is not None and star < limit:
        notes.append(f'星星 {star} 未到 R1 审查线 {limit}（本战课程和考试还能再拿）')
    strong = sum(k.YARUKI_CARDS.get(cid, {}).get('tier') in ('S', 'A') for cid in ids)
    sleep = ids.count('p_card-00-acc-0_002')
    exclusive = bool(mem.get('ichibanboshi'))
    gap = abs(len(ids) - k.FINALS_DECK_TARGET) if ids else 99
    key = (not problems, len(musts), -len(missing_roles), -conflicts, exclusive, star or 0, passed,
           strong, -sleep, -gap, sum(v or 0 for v in params.values()))
    return dict(index=mem.get('index'), usable=not problems, problems=problems, musts=musts, s_a=strong, sleep=sleep,
                star=star, star_rank=star_rank(star), params_ok=passed, deck_size=len(ids), ichibanboshi=exclusive,
                core=core, core_missing=missing_roles, conflicts=conflicts, notes=notes, key=key)


def _scan_record(row):
    return 'cell' in row and 'slot' in row and isinstance(row.get('stats'), dict)


def _core(row):
    card = row.get('card') or {}
    return (card.get('card_id') or row.get('card_text'), card.get('upgrade'), row.get('timing'))


def _core_counts(rows):
    # Count even suspect rows. A rejected copy may still appear in the picker.
    return dict(Counter(_core(row) for row in rows if _scan_record(row)))


def _slice_rivals(rows):
    from agent.production.produce.memory_sig import ability_numbers

    rivals = defaultdict(list)
    for row in rows:
        if row.get('slice') and _scan_record(row):
            rivals[row['slice'], _core(row)].append((id(row), ability_numbers(row.get('abilities'))))
    return rivals


def acquired_at(e):
    raw = e.get('acquired_at', e.get('shotTime'))
    if isinstance(raw, str):
        value = raw.strip()
        if not value.isdigit():
            try:
                return datetime.fromisoformat(value).timestamp()
            except ValueError:
                return None
        raw = int(value)
    if type(raw) in (int, float) and raw > 0:
        return raw / 1000 if raw > 1e11 else raw
    return None


def content_index(rows):
    """Imported records have no grid position. Retain every distinct competing signature."""
    from agent.production.produce.memory_sig import ability_numbers
    from agent.production.state.memory_slices import slice_of

    buckets, dated, positions = defaultdict(list), defaultdict(list), {}
    for row in rows:
        buckets[_core(row)].append(row)
    for copies in buckets.values():
        imported = [r for r in copies if not _scan_record(r) and (r.get('card') or {}).get('card_id')]
        if not imported:
            continue
        signatures = [dict(numbers=ability_numbers(r.get('abilities')), stats=r.get('stats')) for r in copies]
        for row in imported:
            signature = dict(numbers=ability_numbers(row.get('abilities')), stats=row.get('stats'))
            group = slice_of(row)
            positions[id(row)] = dict(slice=group, est=None, rivals=[s for s in signatures if s != signature], **signature)
    for row in rows:
        if (pos := positions.get(id(row))) and pos['slice'] and (time := acquired_at(row)) is not None:
            dated[pos['slice']].append((time, pos))
    for group in dated.values():
        for i, (_, pos) in enumerate(sorted(group, key=lambda x: -x[0])):
            pos['est'] = i
    return positions


def _inventory_position(raw, core_counts=None, content=None, rivals=None):
    if not _scan_record(raw) and not content:
        return {}
    from agent.production.produce.memory_sig import signature
    from agent.production.produce.memory_picker import entry_key

    result = dict(key=entry_key(raw))
    if not _scan_record(raw):
        result.update(locate='content', **content)
        if not result.get('slice'):
            result.pop('slice', None)
        if isinstance(raw.get('stats'), dict):
            result['signature'] = signature(raw)
        return result
    result['cell'] = list(raw['cell'])
    core = _core(raw)
    if core_counts is not None:
        result['core_unique'] = None not in core and core_counts.get(core) == 1
    if group := raw.get('slice'):
        result.update(slice=group, signature=signature(raw))
        if rivals is not None and core_counts is not None:
            result['rivals'] = [nums for key, nums in rivals.get((group, core), ()) if key != id(raw)]
    return result


def _from_scan(raw):
    card, page = raw['card'], raw.get('page')
    abilities = [a.get('text') or '' for a in raw.get('abilities') or () if not a.get('disabled')]
    cell = '-'.join(map(str, raw.get('cell') or ()))
    return dict(id=raw.get('id') or (f'p{page}-{cell}' if page is not None else raw.get('cell_hash')),
                card_id=card.get('card_id'), card_name=card.get('name'), upgrade=card.get('upgrade'),
                timing=raw.get('timing') or raw.get('timing_text'), param_texts=abilities, abilities=abilities,
                custom_text=raw.get('custom_text'), customized=raw.get('customized'), rank=raw.get('rank'))


def normalize_memory(m):
    """Keep the untouched scan row for locating the chosen copy at write time."""
    row = _from_scan(m) if isinstance(m.get('card'), dict) else m
    cid, upgrade = row.get('card_id'), row.get('upgrade')
    name = (row.get('card_name') or '').strip()
    if not cid and name:
        base = name.rstrip('+＋')
        upgrade = row.get('upgrade', len(name) - len(base))
        cid = next((c['id'] for c in catalog().rows('ProduceCard') if c['upgradeCount'] == 0 and c['name'] == base), None)
    phase = row.get('timing')
    if phase not in ('start', 'mid'):
        if isinstance(phase, str) and phase:
            phase = 'mid' if '中間' in phase or 'オーディション後' in phase else 'start'
        else:
            phase = None
    text = row.get('custom_text') or ''
    hints = [k for k, words in priority.CUSTOM_TEXT_KEYS.items() if any(word in text for word in words)]
    custom = row.get('customized')
    if custom is None and (text or row.get('customizations')):
        custom = True
    return dict(id=row.get('id', row.get('index')), card_id=cid, upgrade=upgrade, name=row.get('card_name') or cid,
                custom_keys='|'.join([_custom_keys(row), *hints]), customized=custom, timing=phase, rank=row.get('rank'),
                params=row.get('params') or priority.parse_param_texts(row.get('param_texts') or ()),
                abilities=list(row.get('abilities') or ()), raw=m)


def _bonuses(mem, rule, why):
    for key, points, label in rule.get('customs') or ():
        if key in mem['custom_keys']:
            why.append(f'推荐定制：{label}')
            yield points
            break
    else:
        if rule.get('customs'):
            why.append('定制过（读不出是哪项）' if mem['customized'] else '未定制')
            if mem['customized']:
                yield max(value for _, value, _ in rule['customs']) / 2
    phase = mem['timing']
    if phase == 'start' and rule.get('timing_bonus_start'):
        why.append('开局入手')
        yield rule['timing_bonus_start']
    elif rule.get('timing') == 'start':
        if phase == 'mid':
            penalty = rule.get('timing_penalty', 0)
            why.append(f'中间试验后才入手（这张要开局入手，-{penalty}）')
            yield -penalty
        elif phase is None:
            why.append('入手时机未读出')
    upgraded = (mem['upgrade'] or 0) >= 1
    if upgraded:
        yield 3 + rule.get('upgrade_bonus', 0)
    if rule.get('upgrade_bonus'):
        why.append('已强化（这张要强化）' if upgraded else '未强化（社区：这张要强化）')


def memory_quality(mem, gains=None, finals=None, profile=None):
    rule = priority.card_entry(mem['card_id'], profile) or {}
    why, abilities = [], []
    score = sum(_bonuses(mem, rule, why), 0.0)
    for text in mem['abilities']:
        value, key = priority.ability_value(text, profile)
        if value:
            score += value
            abilities.append((key or text, value))
            if value >= 4:
                why.append(f'能力：{text}')
    points = priority.param_points(mem['params'], gains, finals)
    if points:
        why.append(f'属性词条约 {points:.0f} 分')
    return score + min(points / 8, 8), why, abilities


@dataclass(slots=True)
class _Copy:
    memory: dict
    rule: dict
    weight: float
    quality: float
    why: list
    abilities: list
    params: float
    rates: dict

    @property
    def cid(self):
        return self.memory['card_id']

    @property
    def name(self):
        return self.rule.get('name') or self.memory['name']

    @property
    def total(self):
        return self.weight + self.quality * (0.25 if self.rates else 1)


def _rank(copy, stat):
    m = copy.memory
    share = float(stat['share']) if stat else None
    effective = share
    if share is None or share < RANKED_MIN_SHARE:
        reason = (f'排行榜前 100 里没有（按流派表 {copy.weight:g} 补位）' if share is None else
                  f'排行榜 {share:.1%}（同流派平均，太低：按流派表 {copy.weight:g} 补位）')
        copy.weight = copy.weight * 0.05 + (share or 0) * 100
    else:
        reason = f'排行榜 {share:.0%}'
        if stat.get('upgraded') and m['upgrade'] == 0:
            usage = float(stat['upgraded'])
            effective *= 1 - 0.3 * usage
            reason += f'（前排 {usage:.0%} 带强化过的，这份没强化，按 {effective:.0%} 算）'
        copy.weight = 50 + effective * 100
    if m['timing'] == 'mid':
        copy.weight -= 4
        reason += '；中间试验后才入手'
    copy.rates = dict(share=share, share_eff=effective if effective == share else round(effective, 4))
    copy.why.insert(0, reason)


def _evaluate(mem, profile, gains, finals, guide, rate):
    cid = mem['card_id']
    rule = priority.card_entry(cid, profile)
    quality, why, abilities = memory_quality(mem, gains, finals, profile)
    weight = rule['weight'] if rule else priority.fallback_weight(cid, profile)
    params = min(priority.param_points(mem['params'], gains, finals) / 8, 8)
    copy = _Copy(mem, rule or {}, weight, quality, why, abilities, params, {})
    if rate:
        _rank(copy, rate.get(cid))
    elif guide and (share := guide.get(cid)):
        copy.weight += 60 * share
        copy.why.insert(0, f'攻略推荐 {share:.0%}')
    return copy


def _group_value(combo, gains, finals, target, scale):
    """Score together so repeated abilities and capped parameters are counted only once."""
    notes, seen, bonuses = [], set(), defaultdict(float)
    total = 0.0
    for copy in combo:
        total += copy.total - copy.params * scale
        for key, value in copy.abilities:
            if key in seen:
                total -= value * scale / 2
                notes.append(f'能力重复（{key}），第二条按一半')
            seen.add(key)
        for attr, value in copy.memory['params'].items():
            if attr in gains:
                if isinstance(value, dict):
                    value = (value.get('fixed') or 0) + (value.get('pct') or 0) / 100 * gains[attr]
                bonuses[attr] += value or 0
    points = sum(min(value, max(0, priority.PARAM_CAP - finals.get(attr, 0))) for attr, value in bonuses.items())
    total += scale * min(points / 8, 8 * SLOTS)
    if any(c.cid == 'p_card-00-men-3_005' for c in combo) and any(c.cid == _DAYDREAM and c.memory['timing'] == 'start' for c in combo):
        total -= 5
        notes.append('仕切り直し 与开局入手的 デイドリーミング 同在：开局元気不够打不出时会被换手牌洗掉（-5）')
    if target and len(combo) == SLOTS:
        counts = Counter(c.rule.get('slot') for c in combo)
        for slot in 'AB':
            if not 1 <= counts[slot] <= 3:
                total -= priority.AB_PENALTY
                notes.append(f'{slot} 栏 {counts[slot]} 张，社区建议每栏 1–3 张（-{priority.AB_PENALTY}）')
        if (counts['A'], counts['B']) == tuple(target):
            total += priority.AB_BONUS
    return total, notes


def _best_sets(groups, gains, finals, profile, ranked):
    # Keep just the two strongest combinations for each distinct set of IDs.
    # A stable enumeration also preserves the input order on tied evaluations.
    target = None if ranked else priority.PROFILES.get(profile, {}).get('ab_target')
    pool = [candidate for copies in groups for candidate in copies[:3]]
    leaders = defaultdict(list)
    for order, combo in enumerate(combinations(pool, min(SLOTS, len(groups)))):
        ids = frozenset(c.cid for c in combo)
        if len(ids) != len(combo):
            continue
        score, notes = _group_value(combo, gains, finals, target, 0.25 if ranked else 1)
        choices = leaders[ids]
        choices.append((score, combo, notes, order))
        choices.sort(key=lambda c: -c[0])
        del choices[2:]
    return sorted(leaders.values(), key=lambda candidates: (-candidates[0][0], candidates[0][3]))


def _rows(inventory):
    if isinstance(inventory, dict):
        return inventory.get('memories') or inventory.get('entries') or []
    return inventory or []


def owned_memory_cards(inventory):
    return {cid for row in _rows(inventory) if not row.get('suspect') and (cid := normalize_memory(row)['card_id'])}


def _card_name(cid, fallback):
    try:
        return catalog().card(cid)['name']
    except KeyError:
        return fallback


def _describe(copy, copies, positions):
    counts, imports, rivals = positions
    m = copy.memory
    alt = next((other for other in copies if other is not copy), None)
    comparison = '库存里只有这一份'
    if alt:
        comparison = f"同卡另一份 {alt.memory['id']}：质量 {alt.quality:.1f}（{'；'.join(alt.why) or '无'}）"
    position = _inventory_position(m['raw'], counts, imports.get(id(m['raw'])), rivals)
    return dict(id=m['id'], card_id=copy.cid, name=copy.name, upgrade=m['upgrade'], timing=m['timing'],
                weight=copy.weight, quality=round(copy.quality, 1), role=copy.rule.get('role'), slot=copy.rule.get('slot'),
                sources=copy.rule.get('sources', []), why=copy.why, abilities=m['abilities'], **position, **copy.rates,
                vs_same_card=comparison)


def _farm(groups, profile):
    policy = priority.PROFILES.get(profile, {})
    triggers = policy.get('react', {})
    best = sorted(triggers, key=triggers.get, reverse=True)[:2]
    ability = (' / '.join(best) + ' 再动' if best and profile != 'yaruki'
               else '紙吹雪 / Wkwk 再动（[いおん15] 优先 紙吹雪）')
    for rule in policy.get('priority', priority.MEMORY_PRIORITY):
        if rule['weight'] < 68:
            continue
        cid = rule['card_id']
        owned = groups.get(cid, ())
        want = []
        if not owned:
            want.append('库存没有这张卡的回忆')
        else:
            copy = owned[0]
            m = copy.memory
            customs = rule.get('customs') or ()
            if customs and not any(key in m['custom_keys'] for key, _, _ in customs):
                want.append(f'推荐定制：{customs[0][2]}')
            if rule.get('timing') == 'start' and m['timing'] != 'start':
                want.append('开局入手（现有的是中间试验后入手）' if m['timing'] == 'mid' else '开局入手（入手时机未读出）')
            if rule.get('upgrade_bonus') and not m['upgrade']:
                want.append('强化过的（社区：这张要强化）')
            if not any(value >= 4 for _, value in copy.abilities):
                want.append('HIF 能力：' + ability)
        if want:
            yield dict(card_id=cid, name=rule['name'], weight=rule['weight'], owned=len(owned), want=want, sources=rule['sources'])


def _missing(rate, groups, chosen):
    selected = {row['card_id']: row for row in chosen}
    ranked = sorted((k for k, stat in rate.items() if stat['share'] >= RANKED_MIN_SHARE), key=lambda k: -rate[k]['share'])
    missing = {}
    for cid in ranked[:8]:
        stat = rate[cid]
        up = stat.get('upgraded')
        copies = groups.get(cid, [])
        if any(c.memory['timing'] != 'mid' and ((up or 0) < 0.5 or c.memory['upgrade'] != 0) for c in copies):
            continue
        best = selected.get(cid) or (copies[0].memory if copies else {})
        why = []
        if not best:
            why.append('库存没有这张卡的回忆')
        else:
            if (up or 0) >= 0.5 and best['upgrade'] == 0:
                why.append(f'你的没强化（前排 {up:.0%} 带强化过的）')
            if best['timing'] == 'mid':
                why.append('你的是中间试验后才入手（开局牌组里没有）')
        have = dict(count=len(copies), upgrade=best['upgrade'], timing=best['timing']) if best else None
        missing[cid] = dict(card_id=cid, name=_card_name(cid, best.get('name', cid)), share=stat['share'], upgraded=up,
                            have=have, why=why, in_plan=cid in selected)

    def weight(cid):
        return 50 + 100 * missing[cid]['share'] if cid in missing else selected[cid]['weight']

    def name(cid):
        return _card_name(cid, selected[cid]['name']) if cid else None

    # Allocate each empty position or weaker target at most once. Also keep
    # the replacement for the case where only this one card becomes available.
    fallback = sorted(selected, key=weight)
    free = fallback.copy()
    vacancies = SLOTS - len(selected)
    for cid, row in missing.items():
        fills = alone_fills = False
        replace = alone = None
        if cid not in selected:
            if vacancies:
                fills = True
                vacancies -= 1
            elif free and weight(free[0]) < weight(cid):
                replace = free.pop(0)
            elif len(selected) < SLOTS:
                alone_fills = True
            elif fallback and weight(fallback[0]) < weight(cid):
                alone = fallback[0]
        row.update(fills_empty=fills, alone_fills_empty=alone_fills, instead=name(replace), instead_id=replace,
                   alone_instead=name(alone), alone_instead_id=alone)
    return [row for cid, row in missing.items() if cid not in selected or cid in free]


def _manual_options(manual, limit):
    for copy in sorted(manual, key=lambda c: -round(c.total, 1)):
        score = round(copy.total, 1)
        m = copy.memory
        name = m['name']
        if not name or name == copy.cid:
            name = copy.rule.get('name') or _card_name(copy.cid, copy.cid)
        why = '赠送回忆，不在任何获得模式的筛选里' if m['raw'].get('gift') else '不知道是哪个获得模式（初 / N.I.A / H.I.F）的'
        yield dict(id=m['id'], card_id=copy.cid, name=name, why=why, score=score, would_choose=score > limit)


def _manual_message(rows):
    strong = [row for row in rows if row['would_choose']]
    rest = len(rows) - len(strong)
    tail = '要用的话请在游戏里手动放进编成'
    if not strong:
        return f'另有 {rest} 份导入的回忆算不出在选择页哪一片（赠送回忆等），不能自动编成，没参与选；{tail}'
    names = '、'.join(f"{row['name']}（{row['why']}）" for row in strong[:5])
    if len(strong) > 5:
        names += f'等 {len(strong)} 份'
    suffix = f'（另有 {rest} 份同样情况、分数不够进方案，没列）' if rest else ''
    return f'{names}分数够进方案，但导入的回忆算不出在选择页哪一片，不能自动编成，方案里没选；{tail}{suffix}'


def select_memories(inventory, *, gains=None, finals=None, plan='ProducePlanType_Plan2', profile=None, guide=None, rate=None,
                    targets=None):
    """Choose at most four distinct cards without losing the picker keys of their best copies."""
    rows = _rows(inventory)
    imports = content_index(rows)
    positions = _core_counts(rows), imports, _slice_rivals(rows)
    gains, finals = gains or priority.PARAM_GAINS, finals or priority.PARAM_FINALS
    skipped, manual, candidates = [], [], []
    for raw in rows:
        if raw.get('suspect'):
            skipped.append(f"{raw.get('id') or raw.get('cell')}：扫描记录可疑（{raw['suspect']}）")
            continue
        m = normalize_memory(raw)
        if m['card_id'] is None:
            skipped.append(f"{raw.get('id')}：卡名读不出（{raw.get('card_name')}）")
            continue
        try:
            actual = catalog().card(m['card_id'])['planType']
        except KeyError:
            actual = None
        if actual not in (None, plan, 'ProducePlanType_Common'):
            continue
        if targets is not None:
            # Filter after indexing the full inventory. Duplicate copies still
            # contribute their positions and comparison signatures.
            required = targets.get(m['card_id'])
            if required is None or any(m.get(k) != v for k, v in required.items()):
                continue
        copy = _evaluate(m, profile, gains, finals, guide, rate)
        where = imports.get(id(raw))
        (manual if where is not None and not where['slice'] else candidates).append(copy)
    grouped = defaultdict(list)
    for candidate in sorted(candidates, key=lambda c: -c.total):
        grouped[candidate.cid].append(candidate)
    # The input order breaks ties. Keep at most three copies per card and ten IDs.
    groups = list(grouped.values())[:10]
    choices = _best_sets(groups, gains, finals, profile, bool(rate))
    score, best, notes, _ = choices[0][0]
    chosen = [_describe(c, grouped[c.cid], positions) for c in sorted(best, key=lambda c: -c.weight)]
    best_ids = {c.cid for c in best}
    others = [g[0] for g in groups if g[0].cid not in best_ids]
    result = dict(chosen=chosen, total=round(score, 1), profile=profile or 'yaruki', notes=notes, skipped=skipped,
                  not_chosen=[dict(card_id=c.cid, name=c.name, best=round(c.total, 1)) for c in others[:5]])
    if len(choices) > 1:
        value, runner, _, _ = choices[1][0]
        other_ids = {c.cid for c in runner}
        before = '、'.join(c.name for c in best if c.cid not in other_ids)
        after = '、'.join(c.name for c in runner if c.cid not in best_ids)
        result['runner_up'] = dict(total=round(value, 1), gap=round(score - value, 1), swap=f'把 {before} 换成 {after}')
    if len(choices[0]) > 1:
        result['same_cards_other_copies'] = round(score - choices[0][1][0], 1)
    if manual:
        limit = round(min((c.total for c in best), default=0.0), 1)
        result['manual_only'] = list(_manual_options(manual, limit))
        notes.append(_manual_message(result['manual_only']))
    if rate:
        incomplete = isinstance(inventory, dict) and (inventory.get('complete') is False or bool(inventory.get('gaps')))
        result.update(method='rate', farm=[], unsure=len(skipped), scan_incomplete=incomplete, missing=_missing(rate, grouped, chosen))
    else:
        result['farm'] = list(_farm(grouped, profile))
    return result
