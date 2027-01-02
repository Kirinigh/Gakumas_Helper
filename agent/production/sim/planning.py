"""HIF 本战轮间的社区方案、配对评估和决策记录。

规则、参数、诊断文本与局部公式源于 matto49/hiro-gakumas-hero
df0d2ae9 src/hiro/sim/interval.py L495–650、704–1175 (AGPL-3.0-or-later)。
只预演轮间选择，真实成交由轮间执行器确认。
"""

from __future__ import annotations

import os
import math
import time
import statistics
from itertools import combinations
from collections import Counter
from dataclasses import dataclass

from agent.production.brain import drinks, deck_value, cultivation_policy
from agent.production.state import knowledge
from agent.production.state.context import catalog
from agent.production.state.finals_context import CONTEXT

from .playout import OUENBOU_SIZE, R2Setup, _with, evaluate, star_factor

INTERVAL_FILL_22 = os.environ.get('GKH_INTERVAL_FILL_22', '1') != '0'
INTERVAL_RECOVER_FIRST = os.environ.get('GKH_INTERVAL_RECOVER_FIRST') == '1'
INTERVAL_REFRESH_YIELD = os.environ.get('GKH_INTERVAL_REFRESH_YIELD') == '1'
RECOVER_HP = 29
SIGNIFICANT, CARD_SIGNIFICANT = 1.5, 2.0
DEVIATE_SE = 2.0
HP_ABOVE_TARGET_TEST = True
SCREEN_SEEDS = 48
PAIR_BATCHES = (32, 64, 128, 200)


def recover_cost(hp_from: int, hp_to: int, per2: int = 10) -> int:
    return ((max(0, hp_to - hp_from) + 1) // 2) * per2


def recover_target(max_hp: int) -> int:
    return min(max_hp - 1, RECOVER_HP)


def _card_rule_key(card_id: str, owned: set) -> tuple:
    policy = cultivation_policy.active_deck()
    if policy and policy.adaptive:
        return policy.rank(card_id, card_id in owned) or (-1,)
    required = knowledge.YARUKI_CARDS.get(card_id, {}).get('must') and card_id not in owned
    text = deck_value._text(card_id)
    repeat = knowledge.is_once(card_id) and any(term in text for term in ('使用数追加', '追加行動'))
    score = bool(required), bool(repeat), deck_value._card_priority(card_id)
    return (policy.preference(card_id), *score) if policy else score


def fill_order(card_ids: list[str], deck: list) -> list[tuple[str, int]]:
    """先选循环需要的牌和一次性牌，再考虑可复用牌。保留同种牌的每个货架格。"""
    counts = Counter(c[0] for c in deck)
    policy = cultivation_policy.active_deck()
    if policy and policy.adaptive:
        return policy.fill_order(card_ids, deck)
    preferred, spare = [], []
    for cid in card_ids:
        if not cid or deck_value._is_trouble_card(cid):
            continue
        if policy and policy.preference(cid):
            preferred.append(cid)
            continue
        if deck_value.conflict_like(cid) or deck_value._impression_main(cid):
            continue
        if deck_value.unwanted(cid, counts[cid]):
            spare.append(cid)
        else:
            preferred.append(cid)
    preferred.sort(key=lambda cid: _card_rule_key(cid, counts.keys()), reverse=True)
    spare.sort(key=lambda cid: deck_value._pollution_key(cid, False))
    return [(cid, tier) for tier, group in enumerate((preferred, spare)) for cid in group]


def upgrade_target(deck: list) -> tuple | None:
    pending = {c[0] for c in deck if c[1] == 0}
    policy = cultivation_policy.active_deck()
    fallback = (cid for cid, info in knowledge.YARUKI_CARDS.items() if info.get('must') or info.get('tier') in ('S', 'A'))
    if policy and policy.adaptive:
        ordered = sorted((cid for cid, level in deck if not level and policy.upgrade_score(cid)),
                         key=policy.upgrade_score, reverse=True)
    else:
        ordered = [*knowledge.UPGRADE_ORDER, *fallback]
    for cid in dict.fromkeys(ordered):
        if cid in pending:
            try:
                catalog().card(cid, 1)
            except (LookupError, RuntimeError, ValueError, TypeError):
                continue
            return cid, 0
    return None


@dataclass(frozen=True)
class Option:
    """描述一个货架格或服务。用数据保存模拟所需的变更，方案中不持有可执行回调。"""

    key: str
    label: str
    cost: int
    group: str = ''
    index: int | None = None
    card_id: str | None = None
    level: int = 0
    drink_id: str | None = None
    target: int = 0
    steps: int = 0

    @property
    def actions(self) -> list:
        if self.group == 'hp':
            return [('IntervalBuy', {'service': 'recover'}) for _ in range(self.steps)]
        if self.key == 'upgrade':
            return [('IntervalUpgradeCard', {'card_id': self.card_id})]
        return [('IntervalBuy', {'index': self.index})]

    def apply(self, setup: R2Setup) -> R2Setup:
        if self.group == 'hp':
            return _with(setup, hp=self.target)
        if self.drink_id:
            return _with(setup, drinks=[*setup.drinks, self.drink_id])
        card = self.card_id, self.level
        if self.key == 'upgrade':
            deck = list(setup.deck)
            deck[deck.index(card)] = (self.card_id, self.level + 1)
            return _with(setup, deck=deck)
        # 只计新卡进入牌组的收益，不按买卡加星。
        return _with(setup, deck=[*setup.deck, card])


def apply_all(setup: R2Setup, opts) -> R2Setup:
    for option in opts:
        setup = option.apply(setup)
    return setup


def options(shelf: dict, setup: R2Setup, p: int, *, upgrade_target=None, per2: int = 10) -> list[Option]:
    maximum, hp = setup.max_hp, setup.hp
    tiers = {maximum // 2 + 1, maximum // 2 + 3, maximum * 3 // 4, maximum}
    if cultivation_policy.recover_first(INTERVAL_RECOVER_FIRST):
        tiers.add(recover_target(maximum))
    choices = [
        Option(f'hp{t}', f'回体力到 {t}/{maximum}', recover_cost(hp, t, per2), 'hp', target=t, steps=(t - hp + 1) // 2)
        for t in sorted(tiers) if hp < t <= maximum
    ]
    for row in shelf.get('drinks') or ():
        if row.get('drink_id') and not row.get('purchased'):
            i = row['index']
            choices.append(Option(f'drink{i}', f"买饮料 {row.get('name')}", row['price'], index=i, drink_id=row['drink_id']))
    for row in shelf.get('cards') or ():
        if row.get('card_id') and not row.get('purchased'):
            i = row['index']
            choices.append(Option(f'card{i}', f"买卡 {row.get('name')}", row['price'], 'wappen', i, row['card_id'], row.get('upgrade') or 0))
    service = shelf.get('upgrade') or {}
    if upgrade_target and service.get('available', True) and (service.get('left') is None or service['left'] > 0):
        cid, level = upgrade_target
        choices.append(Option('upgrade', f'强化 {cid}+{level}→+{level + 1}', service.get('price') or 100, card_id=cid, level=level))
    return [o for o in choices if o.cost <= p]


def _cost(selected):
    return sum(o.cost for o in selected)


def _labels(selected):
    return [o.label for o in selected]


def _order_drinks(offers, held, capacity, points, reserve):
    bought = []
    while len(held) < capacity:
        best, rank = None, drinks.holding_key(held, 'r2', capacity)
        for offer in offers:
            if offer in bought or offer.cost > points:
                continue
            after = [*held, offer.drink_id]
            key = drinks.holding_key(after, 'r2', capacity)
            # 只有加入后仍属于优先档的饮料可动用回血预算。
            if key < rank and (offer.cost <= points - reserve or drinks.tag(after, 'r2')[-1][0] == 0):
                best, rank = offer, key
        if best is None:
            break
        bought.append(best)
        held = [*held, best.drink_id]
        points -= best.cost
    return bought, held


def _order_cards(cards, deck, room, wappen_left):
    size = len(deck)
    bought = []
    if cultivation_policy.fill_enabled(INTERVAL_FILL_22):
        need = max(0, OUENBOU_SIZE - size)
        tiers = dict(fill_order([o.card_id for o in cards], deck))
        rejected = '、'.join(o.label for o in cards if o.card_id not in tiers)
        labels = []
        for cid, tier in tiers.items():
            for offer in cards:
                if offer.card_id == cid and len(bought) < need and offer.cost <= room:
                    bought.append(offer)
                    labels.append(offer.label + ('（不够才补的可复用卡）' if tier else ''))
                    room -= offer.cost
        note = f"牌组 {size} 张：补到 {OUENBOU_SIZE} 张，买 {'、'.join(labels) or '无'}"
        if rejected:
            note += f'；不买冲突卡 {rejected}'
        return bought, note + f'（还差 {need - len(bought)} 张）'

    counts = Counter(c[0] for c in deck)
    core = [o for o in cards if not _unwanted(o.card_id) and _wanted(o, counts)]
    core.sort(key=lambda o: _card_rule_key(o.card_id, counts.keys()), reverse=True)
    for offer in core[:None if wappen_left is None else max(0, wappen_left)]:
        if offer.cost <= room:
            bought.append(offer)
            room -= offer.cost
    summary = '买 ' + '、'.join(_labels(bought)) if bought else '货架上没有'
    return bought, f'牌组 {size} 张：不为凑 22 张买卡（不满由応援棒补基础卡）；核心卡 {summary}'


def _wanted(offer, counts):
    policy = cultivation_policy.active_deck()
    if policy and (policy.adaptive or policy.preference(offer.card_id)):
        return policy.core(offer.card_id, counts[offer.card_id])
    return deck_value._is_core_card(offer.card_id) and deck_value.wants_copy(offer.card_id, counts[offer.card_id])


def _unwanted(cid):
    policy = cultivation_policy.active_deck()
    if policy and (policy.adaptive or policy.preference(cid)):
        return policy.rank(cid) is None
    return deck_value.unwanted(cid)


def rule_plan(shelf: dict, setup: R2Setup, opts: list[Option], p: int, *, target_hp: int, drink_capacity: int = 4,
              wappen_left: int | None = None) -> tuple[list[Option], list[str]]:
    """社区规则先预留饮料和体力，再用可支配的 P 补足牌数。"""
    if cultivation_policy.recover_first(INTERVAL_RECOVER_FIRST) and setup.hp < recover_target(setup.max_hp):
        target_hp = max(target_hp, recover_target(setup.max_hp))
    heals = sorted((o for o in opts if o.group == 'hp' and setup.hp < target_hp), key=lambda o: o.target)
    goal = next((o for o in heals if o.target >= target_hp), None)
    reserve = goal.cost if goal else 0
    offers = [o for o in opts if o.drink_id]
    cards = [o for o in opts if o.group == 'wappen' and o.card_id]
    room = p
    if cultivation_policy.fill_enabled(INTERVAL_FILL_22):
        forecast, _ = _order_drinks(offers, setup.drinks, drink_capacity, p, reserve)
        room -= reserve + _cost(forecast)
    chosen, summary = _order_cards(cards, setup.deck, room, wappen_left)
    bought, held = _order_drinks(offers, setup.drinks, drink_capacity, p - _cost(chosen), reserve)
    chosen.extend(bought)
    notes = [summary, f"R2 饮料：买 {'、'.join(_labels(bought)) or '无'}，持有 {drinks.describe(held, 'r2')}"]
    left = p - _cost(chosen)
    heal = goal if goal and goal.cost <= left else next((o for o in reversed(heals) if o.target < target_hp and o.cost <= left), None)
    if heal:
        left -= heal.cost
    upgrade = next((o for o in opts if o.key == 'upgrade' and o.cost <= left), None)
    if upgrade:
        chosen.append(upgrade)
        notes.append(f'P 还有剩：{upgrade.label}')
    if heal:
        chosen.append(heal)
        notes.append(f'回体力：{heal.label}（角色目标 {target_hp}）')
    elif setup.hp < target_hp:
        notes.append(f'P 不够回体力（目标 {target_hp}）')
    return chosen, notes


def _row(selected, score):
    summary = {key: value for key, value in score.items() if key != 'scores'}
    return dict(options=[o.key for o in selected], labels=_labels(selected) or ['什么都不做（直接结束）'], cost=_cost(selected), **summary)


def search(setup: R2Setup, opts: list[Option], p: int, *, drink_capacity: int = 4, wappen_left: int = 2, seeds=range(6),
           policy: str = 'community', workers: int = 4, combos_top: int = 5, log=None, **kw) -> dict:
    """初筛保留单项记录，再实测预计收益最高的组合。"""
    started = time.monotonic()
    seeds = list(seeds)

    def fits(group):
        return (_cost(group) <= p and sum(o.group == 'hp' for o in group) <= 1
                and sum(o.group == 'wappen' for o in group) <= max(wappen_left, 0)
                and sum(bool(o.drink_id) for o in group) + len(setup.drinks) <= drink_capacity)

    base, *singles = evaluate([setup, *(o.apply(setup) for o in opts)], seeds, policy, workers, **kw)
    baseline = _row([], base)
    rows, gains = [baseline], {}
    for option, result in zip(opts, singles, strict=False):
        gain, error = result['gain'], result['gain_se']
        if log:
            log(f'{option.label}：{gain:+,.0f} ± {error:,}（{option.cost}P）')
        if fits([option]):
            rows.append(_row([option], result))
        threshold = CARD_SIGNIFICANT if option.group == 'wappen' else SIGNIFICANT
        if gain > error * threshold:
            gains[option] = gain

    eligible = sorted(gains, key=gains.get, reverse=True)[:10]
    groups = [group for size in range(2, len(eligible) + 1) for group in combinations(eligible, size) if fits(group)]

    def estimate(group):
        return sum(gains[o] for o in group)

    shortlisted = sorted(groups, key=estimate, reverse=True)[:combos_top]
    if shortlisted:
        trials = [setup, *(apply_all(setup, group) for group in shortlisted)]
        scores = evaluate(trials, seeds, policy, workers, **kw)
        for group, score in zip(shortlisted, scores[1:], strict=False):
            rows.append(dict(_row(group, score), additive_est=round(base['mean'] + estimate(group))))
    rows.sort(key=lambda r: r['gain'], reverse=True)
    return dict(base=baseline, combos=rows, best=rows[0], policy=policy, seeds=seeds, seconds=round(time.monotonic() - started, 1))


def greedy_final(rows: list, opts: list, p: int, drinks_held: int, drink_capacity: int) -> list:
    by_key = {o.key: o for o in opts}
    selected = []
    healed = False
    for row in sorted(rows, key=lambda r: r['gain'], reverse=True):
        if row['gain'] < 0 or len(row['options']) != 1:
            continue
        offer = by_key.get(row['options'][0])
        if offer is None or offer.cost > p:
            continue
        if offer.drink_id:
            if drinks_held >= drink_capacity:
                continue
            drinks_held += 1
        elif offer.group == 'hp':
            if healed:
                continue
            healed = True
        elif offer.group == 'wappen' and _unwanted(offer.card_id):
            continue
        selected.append((offer, row))
        p -= offer.cost
    return selected


def _se(values):
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def _diff(before, after):
    delta = [b - a for a, b in zip(before, after, strict=False)]
    return statistics.fmean(delta), _se(delta)


def _compare(rule, sim):
    return sim['gain'] - rule['gain'], math.sqrt(sim['gain_se'] ** 2 + rule['gain_se'] ** 2)


def _pair_adaptive(setups: list, seeds: list, policy: str, workers: int, **kw) -> tuple[list[dict], int]:
    """共享基准和种子。相同方案只跑一批，差异确凿或后续批次预计无望才提前结束。"""
    limits = [n for n in PAIR_BATCHES if n <= len(seeds)] or [len(seeds)]
    samples = [[] for _ in setups]
    start = 0
    for end in limits:
        stats = []
        results = evaluate(setups, seeds[start:end], policy, workers, **kw)
        for setup, scores, result in zip(setups, samples, results, strict=False):
            scores.extend(result['scores'])
            gain, error = _diff(samples[0], scores)
            stats.append(dict(mean=round(statistics.fmean(scores)), se=round(_se(scores)), n=end,
                              gain=round(gain), gain_se=round(error), star_factor=round(star_factor(setup.star), 4)))
        if len(setups) < 3:
            break
        delta, error = _compare(stats[1], stats[2])
        ratio = delta / max(error, 1)
        if (end >= 32 and ratio > DEVIATE_SE) or ratio * math.sqrt(limits[-1] / end) < 0.75 * DEVIATE_SE:
            break
        start = end
    return stats, end


def _opening(hp, max_hp, star, extra_cards, extra_drinks, upgraded):
    deck = list(map(tuple, CONTEXT.get('deck') or ()))
    permil = {attr: value for attr, value in (CONTEXT.get('permil') or {}).items() if value}
    if not deck or not permil:
        return None
    for attr in ('Vo', 'Da', 'Vi'):
        permil.setdefault(attr, min(permil.values()))
    deck.extend(map(tuple, extra_cards))
    # 一条已确认的强化只消耗一张未强化副本。保留原始 R1 上下文，以供下一次重算。
    for cid in upgraded:
        for i, card in enumerate(deck):
            if card[:2] == (cid, 0):
                deck[i] = (cid, 1)
                break
    held = list(CONTEXT.get('drinks') or ()) + list(extra_drinks)
    return R2Setup(deck=deck, drinks=held, hp=hp, max_hp=max_hp, star=star, permil=permil)


def _selection(chosen, rule, hp, gain, gain_se):
    upgrade = next((o.card_id for group in (chosen, rule) for o in group if o.key == 'upgrade'), None)
    return dict(target_hp=max([hp, *(o.target for o in chosen)]), buy=[o.index for o in chosen if o.index is not None],
                upgrade=upgrade, labels=_labels(chosen), cost=_cost(chosen), gain=gain, gain_se=gain_se)


def _keys(chosen):
    return {o.key for o in chosen}


def _review_extras(setup, opts, rule, chosen, target, notes, deviation, stats, seeds, policy, workers, **kw):
    """组合显著仍需逐项比较强化和超目标回血。每次都基于上一项检验后的实际计划。"""
    gain = stats[2]['gain']
    for kind in ('upgrade', 'hp'):
        if kind == 'upgrade':
            if 'upgrade' not in _keys(chosen):
                continue
            alternate = [o for o in chosen if o.key != kind]
            label, keep, drop = '强化', '留在模拟方案里', '不进模拟方案，剩下的 P 按社区默认再强化'
        else:
            over = next((o.target for o in chosen if o.target > max(target, setup.hp)), None)
            if not HP_ABOVE_TARGET_TEST or not over:
                continue
            alternate = [o for o in chosen if o.group != kind]
            if target > setup.hp:
                alternate.extend(o for o in opts if o.group == kind and o.target == target)
            label, keep, drop = f'回体力到 {over}（比只回到 {target} 多）', '保留', f'只回到目标 {target}'

        before, after = evaluate([apply_all(setup, alternate), apply_all(setup, chosen)], seeds, policy, workers, **kw)
        delta, error = _diff(before['scores'], after['scores'])
        message = f'{label}单独 {delta:+,.0f} ± {error:,.0f}'
        if delta > DEVIATE_SE * max(error, 1):
            notes.append(f'{message}（> 2 个标准误：{keep}）')
            continue
        notes.append(f'{message}（不到 2 个标准误：{drop}）')
        chosen = alternate
        ignore = {'upgrade'} if kind == 'upgrade' else set()
        if _keys(chosen) - ignore == _keys(rule) - ignore:
            return rule, None, stats[1]['gain'], stats[1]['gain_se']
        gain -= round(delta)
        deviation.update(pick=_labels(chosen), gain=round(deviation['gain'] - delta))
    return chosen, deviation, gain, stats[2]['gain_se']


def _fill_remaining(chosen, rule, space, budget, notes):
    room = budget - _cost(chosen)
    need = space - sum(o.group == 'wappen' for o in chosen)
    extra = []
    for offer in rule:
        if need > 0 and offer.group == 'wappen' and offer not in chosen and offer.cost <= room:
            extra.append(offer)
            room -= offer.cost
            need -= 1
    if extra:
        notes.append(f"模拟方案没补卡：按社区默认补 {'、'.join(_labels(extra))}（补到 22 张，用户 11-18）")
    return chosen + extra


def plan_tiered(shelf: dict, *, hp: int, max_hp: int, p: int, star: int | None, target_hp: int, drink_capacity: int = 4,
                wappen_left: int | None = None, seeds=range(200), policy: str = 'community', workers: int = 4, log=None,
                extra_drinks=(), extra_cards=(), upgraded=(), **kw) -> dict | None:
    started = time.monotonic()
    setup = _opening(hp, max_hp, star, extra_cards, extra_drinks, upgraded)
    if setup is None:
        return None
    seeds = list(seeds)
    price = (shelf.get('recover') or {}).get('price_per_2hp') or 10
    counts = Counter(c[0] for c in setup.deck)
    candidates, fill = [], []
    for offer in options(shelf, setup, p, per2=price, upgrade_target=upgrade_target(setup.deck)):
        if offer.group == 'hp' and offer.target >= max_hp:
            continue
        if offer.group == 'wappen' and not _wanted(offer, counts):
            if cultivation_policy.fill_enabled(INTERVAL_FILL_22):
                fill.append(offer)
        else:
            candidates.append(offer)
    rule, notes = rule_plan(shelf, setup, candidates + fill, p, target_hp=target_hp, drink_capacity=drink_capacity, wappen_left=wappen_left)
    run = search(setup, candidates, p, drink_capacity=drink_capacity, wappen_left=OUENBOU_SIZE if wappen_left is None else wappen_left,
                 seeds=seeds[:SCREEN_SEEDS], policy=policy, workers=workers, log=log, **kw)
    sim = [o for o, _ in greedy_final(run['combos'], candidates, p, len(setup.drinks), drink_capacity)]
    trials = [setup, apply_all(setup, rule)]
    if _keys(rule) != _keys(sim):
        trials.append(apply_all(setup, sim))
    stats, used = _pair_adaptive(trials, seeds, policy, workers, **kw)
    chosen, gain, gain_se = rule, stats[1]['gain'], stats[1]['gain_se']
    deviation = unsure = alt = None
    if len(trials) == 2:
        notes.append('模拟方案与社区默认一致')
    else:
        delta, error = _compare(stats[1], stats[2])
        message = f"模拟方案 {'、'.join(_labels(sim)) or '不买'} 比社区默认 {delta:+,.0f} ± {error:,.0f}"
        if delta > DEVIATE_SE * max(error, 1):
            notes.append(message + '（> 2 个标准误：偏离社区默认）')
            sim_hp = {o.target for o in sim if o.group == 'hp'}
            deviation = dict(where='HIF_ROUND_INTERVAL', rule=_labels(rule), pick=_labels(sim), gain=round(delta), gain_se=round(error),
                             policy=policy, seeds=used, has_hp=bool(sim_hp) and sim_hp != {o.target for o in rule if o.group == 'hp'})
            chosen, deviation, gain, gain_se = _review_extras(
                setup, candidates, rule, sim, target_hp, notes, deviation, stats, seeds[:max(used, 32)], policy, workers, **kw
            )
            if cultivation_policy.fill_enabled(INTERVAL_FILL_22) and deviation:
                chosen = _fill_remaining(chosen, rule, OUENBOU_SIZE - len(setup.deck), p, notes)
        else:
            notes.append(message + '（不到 2 个标准误：按社区默认）')
            if delta > 0 and not any(o.target > max(hp, target_hp) for o in sim):
                unsure = message + '，在噪声内'
                alt = _selection(sim, rule, hp, stats[2]['gain'], stats[2]['gain_se'])
    return dict(_selection(chosen, rule, hp, gain, gain_se), significant=True, final=True, rule_labels=_labels(rule), rule_notes=notes,
                deviation=deviation, unsure=unsure, alt=alt, rows=run['combos'], seconds=round(time.monotonic() - started, 1),
                policy=policy, seeds=seeds[:used])
