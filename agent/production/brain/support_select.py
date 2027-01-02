"""支援编成、ChinAI 参考队和可见租借行共用的估值。

路线频次、权重、编成约束和报告字段依据 matto49/hiro-gakumas-hero
df0d2ae9 brain/support_select.py (AGPL-3.0-or-later)。估值只在方案间比较。
"""

from __future__ import annotations

import re
from functools import cache, lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import field, dataclass

MAIN_COUNT = 4
SP_TOTAL = 3
SP_SAME = 2
GUIDE_WEIGHT = 400.0
RENTAL_LEVEL = 60
REVERSE_MIN_GAIN = 100
_LESSONS = 7
_SP_BONUS = 45
_AXES = {'Vo': 'Vocal', 'Da': 'Dance', 'Vi': 'Visual'}
ATTR_OF = {f'SupportCardType_{name}': axis for axis, name in _AXES.items()}
_COMMON = 'ProducePlanType_Common'
_PLANS = {
    alias: f'ProducePlanType_{kind}'
    for kind, aliases in (
        ('Plan1', ('センス', 'sense', 'plan1')), ('Plan2', ('ロジック', 'logic', 'plan2')),
        ('Plan3', ('アノマリー', 'anomaly', 'plan3')), ('Common', ('フリー', 'free', 'common')),
    )
    for alias in aliases
}


def _norm_plan(v) -> str | None:
    if not v:
        return None
    raw = str(v)
    return raw if raw.startswith('ProducePlanType_') else _PLANS.get(raw.strip().lower(), '?' + raw)


@dataclass(frozen=True)
class _Criteria:
    main: str = 'Da'
    plan: str = _PLANS['logic']
    count: int = MAIN_COUNT
    guide: dict = field(default_factory=dict)


_criteria = ContextVar('support_criteria', default=_Criteria())


@contextmanager
def using(main_attr=None, plan=None, main_count=None, guide=None):
    """同一库存可在不同方案下试算，内层比较和租借评估不改外层设置。"""
    current = _criteria.get()
    token = _criteria.set(_Criteria(main_attr or current.main, _norm_plan(plan) or current.plan,
                                    main_count or current.count, current.guide if guide is None else dict(guide)))
    try:
        yield
    finally:
        _criteria.reset(token)


def normalize_inventory(inventory: dict) -> dict:
    result = dict(inventory or {})
    for key in ('cards', 'rentals'):
        rows = result.get(key)
        if isinstance(rows, dict):
            result[key] = [dict({'support_card_id': cid}, **(row or {})) for cid, row in rows.items()]
    return result


def _catalog():
    from agent.production.state.context import catalog

    return catalog()


def _mismatch(entry, master):
    allowed = (_criteria.get().plan, _COMMON)
    if master not in allowed:
        return f'プラン不一致（master {master}）'
    if _norm_plan(entry.get('plan')) not in (*allowed, None):
        return f"プラン不一致（库存标 {entry.get('plan')}）"
    if entry.get('plan_mismatch'):
        return 'プラン不一致（识屏看到标记）'
    return None


def _lookup(entry):
    try:
        row = _catalog().one('SupportCard', entry.get('support_card_id'))
        master = row['planType']
    except (LookupError, RuntimeError, OSError):
        return None, 'master 查不到这张卡，无法确认方案'
    return row, _mismatch(entry, master)


def plan_mismatch(entry: dict) -> str | None:
    return _lookup(entry)[1]


def virtual_rentals() -> list[dict]:
    """仅供规划，开局时按实际租借行重新估值。"""
    return [dict(support_card_id=row['id'], level=RENTAL_LEVEL, estimated=True)
            for row in _catalog().rows('SupportCard')
            if row.get('rarity') == 'SupportCardRarity_Ssr' and row.get('planType') in (_criteria.get().plan, _COMMON)]


@dataclass
class Slot:
    card_id: str
    level: int
    limit_rank: str | None = None
    rental: bool = False
    rental_slot: int | None = None
    name: str = ''
    attr: str | None = None
    skills: tuple = ()
    events: tuple = ()
    sp_rate: dict = field(default_factory=dict)


@lru_cache(maxsize=2)
def _event_index(master):
    # 反复比较三种主属性时只遍历一遍同版支援事件，保留游戏表顺序。
    index = {}
    for row in master.rows('ProduceEventSupportCard'):
        index.setdefault(row['supportCardId'], []).append((row['supportCardLevel'], row['produceStepEventDetailId']))
    return index


def _event(effect):
    if match := re.search(r'produce_card-(p_card-[\w-]+?)-\d$', effect):
        return 'card', match[1]
    if match := re.search(r'(vocal|dance|visual)_addition-(\d+)_', effect):
        return 'param', ATTR_OF['SupportCardType_' + match[1].title()], int(match[2])
    if 'produce_item' in effect:
        return 'pitem', effect
    if 'produce_card_upgrade' in effect:
        return ('upgrade',)
    if match := re.search(r'produce_point_addition-(\d+)', effect):
        return 'p', int(match[1])
    return None


@lru_cache(maxsize=1024)
def _events(master, cid, level):
    return tuple(event for unlock, key in _event_index(master).get(cid, ()) if unlock <= level
                 for detail in master.by_id('ProduceStepEventDetail', key)
                 for effect in detail.get('produceEffectIds') or () if (event := _event(effect)))


@lru_cache(maxsize=2048)
def _skills(cid, level, rank, plan):
    from .formation import _support_skills

    return tuple((s['effect_type'], s.get('value'), s.get('trigger_id'), s.get('limit'))
                 for s in _support_skills(cid, level, rank, plan))


def make_slot(entry: dict, rental: bool = False) -> Slot | None:
    card, error = _lookup(entry)
    if error:
        return None
    cid, level = entry['support_card_id'], int(entry.get('level') or 1)
    rank = entry.get('limit_rank')
    skills = _skills(cid, level, rank or None, _criteria.get().plan)
    rates = {}
    for kind, amount, _, _ in skills:
        for axis, label in _AXES.items():
            if kind in ('ProduceEffectType_LessonSpChangeRatePermilAddition',
                        f'ProduceEffectType_Lesson{label}SpChangeRatePermilAddition'):
                rates[axis] = rates.get(axis, 0) + amount
    return Slot(cid, level, rank, rental, entry.get('slot'), card['name'], ATTR_OF.get(card['type']),
                skills, _events(_catalog(), cid, level), rates)


def event_card_value(card_id: str) -> float:
    from agent.production.state import knowledge

    from .cultivation_policy import active_flow

    if policy := active_flow():
        rank = policy.rank(card_id)
        if rank is None:
            return -25.0
        return 20.0 if any(rank[:3]) else 0.0
    if knowledge.is_conflict(card_id) or knowledge.small_deck_reject(card_id):
        return -25.0
    info = knowledge.YARUKI_CARDS.get(card_id) or {}
    if card_id in knowledge.SMALL_DECK_CORE or info.get('must') or info.get('tier') in ('S', 'A'):
        return 20.0
    return 0.0


# 选拔与本战的经验次数。带限定的触发要先于同名的宽泛触发。
_FREQUENCY = {
    'produce_start': 1, 'end_lesson_before_present-lesson': _LESSONS, 'end_lesson-lesson': _LESSONS,
    'start_present': 3, 'end_step_event_activity': 2, 'end_step_event_school': 5, 'end_audition': 5,
    'start_shop': 2, 'start_refresh': 4, 'customize_produce_card': 4, 'start_customize': 2,
    'upgrade_produce_card-0000_0000-p_card_search-mental': 2, 'upgrade_produce_card': 4,
    'delete_produce_card-0000_0000-p_card_search-mental': 1, 'delete_produce_card': 2,
    'change_produce_card': 2, 'exam_card_play_aggressive': 6, 'exam_review': 1, 'exam_block': 2,
    'p_card_search-ssr': 1, 'p_card_search-mental_skill': 7, 'p_card_search-active_skill': 7,
    'get_produce_card': 14, 'get_produce_item': 3, 'buy_shop_item_produce_drink': 1, 'get_produce_drink': 20,
}


@cache
def _frequency(trigger):
    return next((value for marker, value in _FREQUENCY.items() if marker in trigger), 0)


def _trigger_count(tid, sp):
    for axis, label in _AXES.items():
        key = 'lesson_' + label.lower()
        if key in tid:
            lessons = _LESSONS if axis == _criteria.get().main else 0
            if key + '_sp' in tid:
                return sp[axis]
            return lessons - sp[axis] if key + '_normal' in tid else lessons
    return sum(sp.values()) if 'end_lesson-lesson_sp' in tid else _frequency(tid)


def guide_full_level(card_id: str) -> int | None:
    parts = str(card_id).split('-', 2)
    return {'1': 40, '2': 50, '3': 60}.get(parts[1]) if len(parts) == 3 else None


def level_ratio(slot):
    full = guide_full_level(slot.card_id)
    return min(1.0, max(1, slot.level) / full) if full else 1.0


def sp_counts(slots):
    main = _criteria.get().main
    rate = 0.25 + sum(slot.sp_rate.get(main, 0) for slot in slots) / 1000
    return {axis: _LESSONS * min(1.0, rate) if main == axis else 0.0 for axis in _AXES}


def _contributions(slot, sp):
    settings = _criteria.get()
    if share := settings.guide.get(slot.card_id):
        ratio = level_ratio(slot)
        suffix = f'（Lv{slot.level}/{guide_full_level(slot.card_id)}）' if ratio < 1 else ''
        yield share * GUIDE_WEIGHT * ratio, f'攻略推荐 {share:.0%}{suffix}'
    for effect, amount, trigger, cap in slot.skills:
        kind = effect.removeprefix('ProduceEffectType_')
        n = _trigger_count(trigger or '', sp)
        if cap:
            n = min(n, cap)
        if match := re.fullmatch(r'(Vocal|Dance|Visual)(GrowthRate)?Addition', kind):
            axis = ATTR_OF['SupportCardType_' + match[1]]
            if match[2]:
                base = 1100 if axis == settings.main else 450
                yield amount / 1000 * base, f'{axis} 成长率 +{amount / 10:g}%'
            else:
                yield amount * n, f'{match[1]}+{amount}×{n:g}'
        elif kind == 'SupportCardEventParameterAdditionValueUp':
            base = sum(row[2] for row in slot.events if row[0] == 'param')
            yield base * amount / 1000, f'事件属性 +{amount / 10:g}%'
        elif kind == 'SupportCardProduceCardUpgradeProbabilityUp':
            yield amount / 10 * 0.08, '考试手牌强化率'
        elif kind == 'LessonPresentProducePointUp':
            yield amount / 1000 * 40 * n * 0.4, f'课程 P +{amount / 10:g}%×{n:g}'
        elif kind == 'ProducePointAdditionDisableTrigger':
            yield amount * n * 0.4, f'P+{amount}×{n:g}'
        elif kind == 'StaminaRecoverFix':
            yield amount * n * 1.5, f'体力+{amount}×{n:g}'
        elif kind == 'MaxStaminaAddition':
            yield amount * 3.0, f'体力上限+{amount}'
        elif kind == 'ShopProduceDrinkPriceDiscountMultiple':
            yield 30.0, '饮料折扣'
    for event in slot.events:
        match event:
            case ('param', axis, amount):
                yield amount, f'事件 {axis}+{amount}'
            case ('card', cid):
                yield event_card_value(cid), f'事件送卡 {cid}'
            case ('p', amount):
                yield amount * 0.4, f'事件 P+{amount}'


def card_value(slot: Slot, sp: dict) -> tuple[float, list[str]]:
    value = 0.0
    reasons = []
    for delta, label in _contributions(slot, sp):
        if delta:
            value += delta
            reasons.append(f'{label} {delta:+.0f}')
    return value, reasons


def formation_value(slots):
    sp = sp_counts(slots)
    return sum(card_value(slot, sp)[0] for slot in slots) + sum(sp.values()) * _SP_BONUS, sp


def _describe(slot, sp):
    value, reasons = card_value(slot, sp)
    return dict(support_card_id=slot.card_id, name=slot.name, attr=slot.attr, level=slot.level, limit_rank=slot.limit_rank,
                rental=slot.rental, rental_slot=slot.rental_slot, sp_rate=slot.sp_rate, value=round(value), why=reasons[:8])


def summary(slots, value, sp):
    return dict(value=round(value), counts={a: sum(s.attr == a for s in slots) for a in _AXES},
                sp_lessons={axis: round(n, 1) for axis, n in sp.items()})


def evaluate(cards: list[dict]) -> dict:
    """按原顺序返回已核实的行，保留参考队的租借标记及排除原因。"""
    rejected = []
    slots = []
    for row in cards:
        if slot := make_slot(row, rental=bool(row.get('rental'))):
            slots.append(slot)
        else:
            rejected.append(dict(support_card_id=row.get('support_card_id'), why=plan_mismatch(row)))
    value, sp = formation_value(slots)
    return dict(summary(slots, value, sp), valid=not rejected, plan_mismatch=rejected,
                cards=[_describe(s, sp) for s in slots])


def _legal(team, *, rental=False, any_attr=False):
    settings = _criteria.get()
    borrowed = sum(s.rental for s in team)
    return (len({s.card_id for s in team}) == len(team) and int(rental) <= borrowed <= 1
            and (any_attr or sum(s.attr == settings.main for s in team) == settings.count))


def sp_attrs(slot):
    return {axis for axis, rate in (slot.sp_rate or {}).items() if rate > 0}


def sp_coverage(team):
    """One SP slot counts once, even when it can trigger on several axes."""
    total = 0
    counts = dict.fromkeys(_AXES, 0)
    for card in team:
        axes = sp_attrs(card)
        total += bool(axes)
        for axis in axes:
            counts[axis] += 1
    return total, counts


def _coverage_fit(total, counts):
    # Stop rewarding coverage at the floor. If stock is insufficient, keep
    # the closest legal team instead of failing the opening.
    return min(SP_TOTAL, total), min(SP_SAME, max(counts.values()))


def sp_fit(team):
    return _coverage_fit(*sp_coverage(team))


def sp_details(team):
    total, counts = sp_coverage(team)
    shortages = []
    if total < SP_TOTAL:
        shortages.append(f'SP 卡 {total}/{SP_TOTAL} 张')
    same = max(counts.values())
    if same < SP_SAME:
        shortages.append(f'同一属性 SP 卡 {same}/{SP_SAME} 张')
    return dict(sp_total=total, sp_cards=counts, need=dict(total=SP_TOTAL, same_attr=SP_SAME), shortages=shortages)


def _rental_value(team, shares):
    """Use the same adjusted recommendation for projected and actual loans."""
    loan = team[-1]
    return shares.get(loan.card_id, 0.) * level_ratio(loan), formation_value(team)[0]


def _sp_indices(available, room, total, paired, axis):
    """Keep a higher-ranked card if the remaining places can still fill both floors.

    A card covering the selected axis is also an SP card, so reserving room
    for it never reduces the number of SP slots the same group can supply.
    """
    free = room.copy()
    sp = dict.fromkeys(free, 0)
    same = dict.fromkeys(free, 0)
    for _, group, tags in available:
        sp[group] += bool(tags)
        same[group] += axis in tags

    def possible(stock):
        return sum(min(n, stock[g]) for g, n in free.items())

    left = min(SP_TOTAL - total, possible(sp))
    pair = min(SP_SAME - paired, possible(same))
    for i, group, tags in available:
        if not free[group]:
            continue
        has_sp, matches = bool(tags), axis in tags
        sp[group] -= has_sp
        same[group] -= matches
        free[group] -= 1
        need, need_pair = left - has_sp, pair - matches
        if (need > 0 and possible(sp) < need) or (need_pair > 0 and possible(same) < need_pair):
            free[group] += 1
            continue
        yield i
        left, pair = need, need_pair
        if not any(free.values()):
            return


def hif_team(owned, loans, *, size, shares=None):
    """Keep the highest-ranked owned cards compatible with a real or estimated loan.

    Only effect-based teams have the separate 4+2 attribute quota. Try each
    possible shared SP attribute, without preferring the current main.
    """
    settings = _criteria.get()
    quota = {True: settings.count, False: size - settings.count} if shares is None else {False: size}
    slots = [(i, shares is None and s.attr == settings.main, sp_attrs(s)) for i, s in enumerate(owned)]
    best, answer = None, []
    for loan in loans or [None]:
        room = quota.copy()
        initial = [loan] if loan else []
        if loan:
            room[shares is None and loan.attr == settings.main] -= 1
            if min(room.values()) < 0:
                continue
        available = [s for s in slots if not loan or owned[s[0]].card_id != loan.card_id]
        total, counts = sp_coverage(initial)
        tried = set()
        for axis in _AXES:
            indices = tuple(_sp_indices(available, room, total, counts[axis], axis))
            if indices in tried:
                continue
            tried.add(indices)
            team = [owned[i] for i in indices] + initial
            if not _legal(team, any_attr=True):
                continue
            prefix = len(team), sp_fit(team), tuple(-i for i in indices)
            if best is not None and prefix < best[0]:
                continue
            key = (prefix, _rental_value(team, shares or {}) if loan else ())
            if best is None or key > best:
                answer, best = team, key
    return answer


def _best_team(pool, size, *, hif_sp=False):
    """按单卡价值初排，再按整队的 SP 触发收益逐格试换，平局保留原顺序。"""
    settings = _criteria.get()
    empty = sp_counts([])

    def priority(slot):
        bonus = sum(slot.sp_rate.values()) / 1000 * _LESSONS * _SP_BONUS
        return card_value(slot, empty)[0] + bonus

    ranked = sorted(pool, key=priority, reverse=True)
    first = next((s for s in ranked if s.rental), None) if size >= 6 else None
    team = [first] if first else []
    for match, target in ((True, settings.count), (False, size - settings.count)):
        for card in ranked:
            if sum((s.attr == settings.main) == match for s in team) >= target:
                break
            if (card.attr == settings.main) == match and _legal(team + [card], any_attr=True):
                team.append(card)
    if hif_sp and (len(team) < size or sp_fit(team) != (SP_TOTAL, SP_SAME)):
        team = hif_team([s for s in ranked if not s.rental], [s for s in ranked if s.rental], size=size)
    if len(team) < size or not _legal(team, rental=bool(first)):
        available = sum(s.attr == settings.main for s in pool)
        return dict(error=f'凑不出 {settings.count}-{size - settings.count} 编成（主属性 {settings.main} {available} 张）',
                    partial=[s.name for s in team])

    value, sp = formation_value(team)
    fit = sp_fit(team) if hif_sp else ()
    while True:
        start = fit, value
        for index in range(size):
            for card in pool:
                if card in team:
                    continue
                trial = team.copy()
                trial[index] = card
                if _legal(trial, rental=bool(first)):
                    candidate_fit = sp_fit(trial) if hif_sp else ()
                    if candidate_fit < fit:
                        continue
                    score, counts = formation_value(trial)
                    if candidate_fit > fit or score > value + 1e-6:
                        team, fit, value, sp = trial, candidate_fit, score, counts
        if start == (fit, value):
            break

    star = max(team, key=lambda s: card_value(s, sp)[0])
    rest = [s for s in team if s is not star]
    alternate = None
    for card in ranked:
        if card is not star and _legal(rest + [card], rental=bool(first)):
            if hif_sp and sp_fit(rest + [card]) < fit:
                continue
            score, _ = formation_value(rest + [card])
            alternate = dict(without=star.name, replace_with=card.name, value=round(score), gap=round(value - score))
            break
    return dict(summary(team, value, sp), **(sp_details(team) if hif_sp else {}),
                main_attr=settings.main, runner_up=alternate,
                own=[_describe(s, sp) for s in team if not s.rental],
                rental=next((_describe(s, sp) for s in team if s.rental), None))


def choose(inventory: dict, *, size=6, hif_sp=False) -> dict:
    inv = normalize_inventory(inventory)
    pool, excluded = [], []
    for section in ('cards', 'rentals'):
        rental = section == 'rentals'
        for entry in inv.get(section) or ():
            if slot := make_slot(entry, rental=rental):
                pool.append(slot)
            else:
                excluded.append(dict(support_card_id=entry.get('support_card_id'), rental=rental, why=plan_mismatch(entry)))
    result = _best_team(pool, size, hif_sp=hif_sp) if pool else {'error': '库存为空'}
    if 'partial' not in result:
        result['excluded'] = excluded
    return result


def choose_main(inventory: dict, *, plan=None, default_attr=None, size=6, main_count=None, min_gain=REVERSE_MIN_GAIN,
                growth=None, hif_sp=False) -> dict:
    choices, scores = {}, {}
    for axis in _AXES:
        with using(axis, plan, main_count):
            result = choose(inventory, size=size, hif_sp=hif_sp)
        scores[axis] = result.get('value', result.get('error'))
        if 'error' not in result:
            choices[axis] = result
    if not choices:
        return dict(error='三个属性都凑不出 4-2 编成', main_attr_candidates=scores)
    if hif_sp:
        fit = {axis: _coverage_fit(row['sp_total'], row['sp_cards']) for axis, row in choices.items()}
        best_fit = max(fit.values())
        choices = {axis: row for axis, row in choices.items() if fit[axis] == best_fit}
    best = pick = max(choices, key=scores.get)
    why = f'主属性 {best}：价值最高'
    if default_attr and default_attr not in choices:
        why = (f'默认主属性 {default_attr} 的编成离 SP 下限更远，改用 {best}' if isinstance(scores[default_attr], (int, float))
               else f'默认主属性 {default_attr} 凑不出 4 张（{scores[default_attr]}），改用价值最高的 {best}')
    elif default_attr and default_attr != best:
        gain = scores[best] - scores[default_attr]
        if gain < min_gain:
            pick, why = default_attr, f'不逆练：{best} 当主属性只高 {gain}，不到门槛 {min_gain:g} [ep02]'
        elif growth and (growth.get(best) or 0) < (growth.get(default_attr) or 0):
            pick = default_attr
            why = (f'不逆练：{best} 支援卡价值高 {gain}，但偶像 {best} 成长率 '
                   f'{growth.get(best)} < {default_attr} {growth.get(default_attr)}')
        else:
            why = f'逆练 {best}：比默认 {default_attr} 高 {gain}（门槛 {min_gain:g} [ep02]）'
    return dict(choices[pick], main_attr_candidates=scores, main_attr_why=why,
                notes=[f'4 张集中在 {pick}，其余属性靠课程和考试补：稳妥线 一属性 2000 / 二属性 1400 / 三属性 1100 [ep08]'])


def rental_scorer(own_entries: list[dict], main_attr=None, plan=None, *, any_attr=False, hif_shares=None):
    """只评价已经读出身份与等级的租借行。推荐率和参考编成可以不按 4+2。"""
    with using(main_attr, plan):
        own = [slot for entry in own_entries if (slot := make_slot(entry))]

    @cache
    def score_card(cid, level, rank):
        with using(main_attr, plan):
            candidate = make_slot(dict(support_card_id=cid, level=level, limit_rank=rank), rental=True)
            if candidate is None:
                return None
            team = [*own, candidate]
            if not _legal(team, any_attr=any_attr):
                return None
            if hif_shares is not None:
                return sp_fit(team), *_rental_value(team, hif_shares)
            return formation_value(team)[0]

    def score(row):
        card = row.get('card') or {}
        cid, level = card.get('support_card_id'), card.get('level')
        if cid and level:
            return score_card(cid, level, card.get('limit_rank') if hif_shares is not None else None)

    return score
