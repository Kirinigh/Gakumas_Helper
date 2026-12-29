"""HIF 轮间的 R2 饮料边际分、货架估值与单步选择。

参数、判据及回执文字源自 matto49/hiro-gakumas-hero df0d2ae9
src/hiro/sim/interval.py L1176–1707 (AGPL-3.0-or-later)。
本模块只给出一个动作意图。货架和已购记录由轮间决策器维护。
"""

from __future__ import annotations

import json
import math
import random
import logging
import statistics
from typing import TYPE_CHECKING
from functools import cache
from itertools import product, combinations
from threading import Thread
from collections import Counter
from dataclasses import dataclass
from concurrent.futures import Future

from agent.production.paths import resource
from agent.production.state.knowledge import DRAW_CAP, BURST_MUST, DRAW_CLASSES, DRINK_CLASSES, drink_class

if TYPE_CHECKING:
    from .playout import R2Setup

# 顺序也用于固定种子的单次刷新抽样。连续刷新按各饮料的实测次数加一加权。
SHELF_COUNTS = {
    'pdrink_00-1-001': 2, 'pdrink_00-1-004': 5, 'pdrink_00-2-001': 3, 'pdrink_00-2-003': 8,
    'pdrink_00-2-004': 10, 'pdrink_00-2-008': 7, 'pdrink_00-2-009': 6, 'pdrink_00-2-010': 2,
    'pdrink_00-3-001': 12, 'pdrink_00-3-005': 8, 'pdrink_02-1-006': 3, 'pdrink_02-1-008': 5,
    'pdrink_02-2-006': 16, 'pdrink_02-3-006': 10, 'pdrink_02-3-007': 9, 'pdrink_02-3-010': 11,
}
SHOP_DRINK_POOL = tuple(SHELF_COUNTS)
INTERVAL_DRINK_SLOTS = 2
DRINK_PRICE = {'ProduceDrinkRarity_R': 50, 'ProduceDrinkRarity_Sr': 75, 'ProduceDrinkRarity_Ssr': 100}
GAIN_BATCHES = (32, 64, 100)
GAIN_SIG = 1.5
SPARE_P_VALUE = 20
REFRESH_STEP = 10
TARGET_MIN_PRICE = 75
REROLL_COMMUNITY_CAP = 3
TARGET_GAIN_SCALE_V2 = {'copy': 4.5, 'draw': 1.62, 'burst': 2.9, 'action': 1.3}
TARGET_GAIN_CAP_V2 = {'copy': 100_000, 'draw': 90_000, 'burst': 70_000, 'action': 40_000}
HP_TARGET_VALUE = False
HP_VALUE_LINE = 400


@cache
def drink_price(drink_id: str) -> int:
    from agent.production.state.context import catalog

    try:
        rarity = catalog().by_id('ProduceDrink', drink_id)[0]['rarity']
    except Exception:
        return 75
    return DRINK_PRICE.get(rarity, 75)


def _gain_of(scores, baseline):
    differences = [score - baseline[seed] for seed, score in scores.items()]
    if not differences:
        return 0, 0
    count = len(differences)
    error = statistics.stdev(differences) / math.sqrt(count) if count > 1 else 0
    return round(statistics.fmean(differences)), round(error)


def drink_gains(setup: R2Setup, pool=SHOP_DRINK_POOL, seeds=range(100), policy: str = 'community', workers: int = 4) -> dict:
    """同批种子求单瓶与不买的分差。只有置信区间仍跨越购买阈值的饮料进入下一批。"""
    from .playout import _with, evaluate

    seeds = list(seeds)
    end_points = [end for end in GAIN_BATCHES if end <= len(seeds)] or [len(seeds)]
    pending = list(pool)
    scores = {key: {} for key in pending}
    baseline = {}
    start = 0
    for end in end_points:
        batch = seeds[start:end]
        variants = [_with(setup, drinks=[*setup.drinks, key]) for key in pending]
        base, *rows = evaluate([setup, *variants], batch, policy, workers=workers)
        baseline.update(zip(batch, base['scores']))
        remaining = []
        for key, row in zip(pending, rows):
            scores[key].update(zip(batch, row['scores']))
            gain, se = _gain_of(scores[key], baseline)
            cost = SPARE_P_VALUE * drink_price(key)
            if gain + 2 * se >= cost and gain - 2 * se <= max(cost, GAIN_SIG * se):
                remaining.append(key)
        if not remaining:
            break
        start, pending = end, remaining
    return {key: _gain_of(samples, baseline) for key, samples in scores.items()}


_GAINS_BG: dict[tuple, Future] = {}


def _gains_key(setup: R2Setup) -> tuple:
    from .playout import _with

    # 只有查找键忽略当前体力，实际模拟仍从方案开局出发。
    return _with(setup, hp=setup.max_hp).key()


def start_gains(setup: R2Setup) -> None:
    result = Future()
    if _GAINS_BG.setdefault(_gains_key(setup), result) is not result:
        return

    def calculate():
        try:
            result.set_result(drink_gains(setup))
        except Exception as exc:
            result.set_exception(exc)

    Thread(target=calculate, daemon=True).start()


def take_gains(setup: R2Setup, wait_s: float = 60.0) -> dict | None:
    result = _GAINS_BG.get(_gains_key(setup))
    if result is None:
        return None
    try:
        return result.result(timeout=wait_s)
    except Exception:
        # 超时和计算失败都交回轮间决策器，它保留原有的同步计算路径。
        return None


@cache
def value_table_scale() -> dict:
    path = resource('data/value_tables/drink_scale.json')
    try:
        return json.loads(path.read_text(encoding='utf-8')).get('by_class', {})
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning('轮间饮料价值表读取失败，使用原有分类倍率和上限（%s，%s）', path, exc)
        return {}


def _calibrate(category, gain, se):
    row = value_table_scale().get(category)
    if not row:
        row = {'scale': TARGET_GAIN_SCALE_V2.get(category, 1.0), 'cap': TARGET_GAIN_CAP_V2.get(category)}
    floor = row.get('floor')
    if floor is not None and gain < floor:
        return floor, max(se, round(floor * 0.2))
    scale = float(row.get('scale', 1.0))
    if gain <= 0 or scale == 1:
        return gain, se
    estimate = gain * scale
    # 上限只限制放大的部分，不抹掉原本高于上限的模拟值。
    if scale > 1 and row.get('cap') is not None:
        estimate = min(estimate, max(gain, row['cap']))
    return round(estimate), round(se * (estimate / gain))


def calibrated_gains(gains: dict) -> dict:
    return {key: _calibrate(drink_class(key), *pair) for key, pair in gains.items()}


@cache
def _hp_table():
    try:
        data = json.loads(resource('data/value_tables/finals_expert.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    source = next(iter(data.get('sources', {}).values()), None)
    if not source:
        return None
    levels = {source['hp']: 0.0}
    levels.update({int(k[3:]): float(v['d_mean']) for k, v in data.get('summary', {}).items() if k.startswith('hp:')})
    return source['hp'], source['max_hp'], levels


def value_hp_target(max_hp: int, default: int, per2: int = 10) -> int:
    # 当前产品沿用角色目标。只读已存的分段价值表，不启动专家模拟。
    table = _hp_table() if HP_TARGET_VALUE else None
    if table is None or table[1] != max_hp:
        return default
    from .planning import recover_cost

    hp, _, levels = table
    for level in sorted(levels):
        if level <= hp:
            continue
        cost = recover_cost(hp, level, per2)
        if cost <= 0 or (levels[level] - levels[hp]) / cost < HP_VALUE_LINE:
            break
        hp = level
    return max(hp, default)


def _worth(pair, price):
    gain, se = pair
    return gain > GAIN_SIG * max(1, se) and gain > SPARE_P_VALUE * price


def shelf_value(shelf_drinks: list, gains: dict, free: int, spare: int) -> tuple[float, list]:
    """按实际标价选择当前可买的最高净值组合。同饮料在不同格可各买一瓶。"""
    options = [
        (index, price, gains[key][0] - price * SPARE_P_VALUE)
        for index, key, price in shelf_drinks if key in gains and _worth(gains[key], price)
    ]
    best, picks = 0.0, []
    for size in range(1, min(len(options), free) + 1):
        for rows in combinations(options, size):
            value = sum(net for _, _, net in rows)
            if value > best and sum(price for _, price, _ in rows) <= spare:
                best, picks = value, [index for index, _, _ in rows]
    return best, picks


def reroll_ev(gains: dict, free: int, spare: int, price: int, current_value: float, *,
              pool=SHOP_DRINK_POOL, n: int = 4000, seed: int = 0) -> dict:
    """只刷一次的均匀抽样。扣除刷新预算，刷新价的分值由调用方另计。"""
    if free <= 0 or spare < price:
        return dict(ev=-math.inf, se=0.0, p_good=0.0)
    rng = random.Random(seed)
    prices = {key: drink_price(key) for key in pool}
    values = []
    for _ in range(n):
        draw = (rng.choice(pool) for _ in range(INTERVAL_DRINK_SLOTS))
        shelf = [(i, key, prices[key]) for i, key in enumerate(draw)]
        values.append(shelf_value(shelf, gains, free, spare - price)[0])
    errors = [gains[key][1] for key in pool if _worth(gains[key], prices[key])]
    return dict(ev=statistics.fmean(values) - current_value, se=statistics.fmean(errors) if errors else 0.0,
                p_good=sum(v > 0 for v in values) / n)


def shelf_weight(d: str) -> float:
    return SHELF_COUNTS.get(d, 0) + 1


class RefreshDP:
    """按两格独立的加权分布，计算买零、一、两瓶后继续刷新的期望分。"""

    def __init__(self, gains: dict, pool=SHOP_DRINK_POOL, buyable=None):
        self.good = {}
        weights = {d: shelf_weight(d) for d in pool}
        for key in pool:
            if key in gains and _worth(gains[key], price := drink_price(key)) and (buyable is None or buyable(key)):
                self.good[key] = (gains[key][0] - price * SPARE_P_VALUE, price)
        # 合并只有顺序或无价值商品不同的货架，保留两格同款的重复数量。
        mass = Counter()
        for left, right in product(pool, repeat=2):
            ids = tuple(sorted(d for d in (left, right) if d in self.good))
            mass[ids] += weights[left] * weights[right]
        denominator = sum(weights.values()) ** 2
        self.shelves = [([self.good[key] for key in ids], weight / denominator) for ids, weight in mass.items()]
        self._w = {}

    def C(self, f: int, s: int, c: int) -> float:
        """看到旧货架时，刷新或停下所能保留的分值。"""
        if f < 1 or s < c:
            return 0.0
        return max(0.0, self.W(f, s - c, c + REFRESH_STEP) - c * SPARE_P_VALUE)

    def W(self, f: int, s: int, c: int) -> float:
        state = f, s, c
        if state in self._w:
            return self._w[state]
        skip = self.C(f, s, c)
        expected = 0.0
        for offers, probability in self.shelves:
            value = skip
            for gain, price in offers:
                if f > 0 and price <= s:
                    value = max(value, gain + self.C(f - 1, s - price, c))
            if f >= 2 and len(offers) == 2:
                (first, p1), (second, p2) = offers
                if p1 + p2 <= s:
                    value = max(value, first + second + self.C(f - 2, s - p1 - p2, c))
            expected += probability * value
        self._w[state] = expected
        return expected


def _profile(key):
    return DRINK_CLASSES.get(drink_class(key), DRINK_CLASSES['other'])


def _shortages(holding):
    counts = Counter(drink_class(key) for key in holding if key)
    # 换手会用掉抽牌名额，但它自己仍为二档；加行动优先买，却不单为它追加刷新。
    return {
        'copy': 1 - counts['copy'],
        'burst': BURST_MUST['r2'] - counts['burst'],
        'draw': DRAW_CAP['r2'] - sum(counts[key] for key in DRAW_CLASSES),
        'action': 1 - counts['action'],
    }


@dataclass(frozen=True)
class _Offer:
    index: int
    name: str
    tier: int
    gain: int
    error: int
    net: int
    after: float
    advantage: float

    def explain(self, priority, free, current):
        reason = ('社区目标饮料（复制 / 爆发 / 抽牌 / 加行动）', '比继续刷新划算', '刷新预算用尽，补位')[priority]
        detail = '（目标饮料按专家口径校准）' if self.tier <= 1 else ''
        return (
            f'买 {self.name}·{self.tier}档（{reason}；R2 增益 {self.gain:+,} ± {self.error:,}{detail}'
            f'；买：净值 {self.net:+,} + 剩 {free - 1} 格继续刷新 {round(self.after):+,}'
            f' 对 不买：剩 {free} 格继续刷新 {current:+,.0f}，差 {round(self.advantage):+,}）'
        )


def drink_step(
    shelf: list, gains: dict, holding: list, free: int, spare: int, price: int | None,
    dp: RefreshDP | None = None, rerolls: int = 0,
) -> dict:
    """在社区目标、继续刷新和最后补位之间选一个动作，保留诊断及偏离记录。"""
    gains = calibrated_gains(gains)
    if dp is None:
        dp = RefreshDP(gains, buyable=lambda key: _profile(key)['tier'] <= 2)
    need = _shortages(holding)
    affordable = price is not None and free > 0 and spare >= price
    current = dp.C(free, spare, price) if affordable else 0.0
    uncertainty = statistics.fmean(max(gains[d][1], 1) for d in dp.good) if dp.good and current > 0 else 0.0
    budget = affordable and spare >= price + TARGET_MIN_PRICE
    # 三次止损只限制模拟建议；目标仍缺且买得起时沿用社区找目标的例外。
    community = budget and any(need[k] > 0 for k in ('copy', 'burst', 'draw'))
    refresh = community or (rerolls < REROLL_COMMUNITY_CAP and current > 0)
    skipped = []
    choices = []
    for index, key, cost in shelf:
        if free <= 0 or key not in gains or cost > spare:
            continue
        gain, error = gains[key]
        error = max(error, 1)
        net = gain - SPARE_P_VALUE * cost
        remaining = dp.C(free - 1, spare - cost, price) if affordable else 0.0
        advantage = net + remaining - current
        category = drink_class(key)
        profile = _profile(key)
        name, tier = profile['label'], profile['tier']
        item = _Offer(index, name, tier, gain, error, net, remaining, advantage)
        sigma = math.sqrt(error**2 + uncertainty**2)
        if tier == 1 and need[category] > 0:
            # 社区续打会低估第一瓶复制，即使均值很低仍按目标优先。
            if category != 'copy' and advantage + 2 * sigma < 0:
                skipped.append(f'{name} {key} 模拟显著不划算（栏位机会成本后 {advantage:+,.0f} ± {sigma:,.0f}）')
            else:
                choices.append((0, -gain, item, None))
        elif _worth(gains[key], drink_price(key)):
            if tier <= 2:
                if advantage > 0:
                    choices.append((1, -advantage, item, None))
            elif not (refresh and budget):
                choices.append((2, -net, item, None))
            elif advantage > 2 * sigma:
                note = f'弱饮料（{name}·{tier}档）刷新预算没用尽就买：栏位机会成本后 {advantage:+,.0f} ± {sigma:,.0f} > 2 SE'
                choices.append((1, -advantage, item, note))

    result = dict(value=current, skipped=skipped, deviation=None)
    if choices:
        priority, _, selected, note = min(choices, key=lambda entry: entry[:2])
        result.update(kind='buy', index=selected.index, why=selected.explain(priority, free, current), deviation=note)
    elif refresh:
        reason = f'刷新估值：继续刷新的价值 {current:+,.0f}（剩 {free} 格、可花 {spare}P（不为强化预留）、刷新 {price}P）'
        if community:
            reason += '；社区默认：R2 目标没齐、P 够刷新 + 一瓶目标'
        else:
            result['deviation'] = f'R2 目标已齐 / P 不够目标饮料，按模拟继续刷新（价值 {current:+,.0f}）'
        result.update(kind='reroll', why=reason)
    else:
        reason = '饮料栏满'
        if free > 0:
            reason = (f'刷新不划算（价值 {current:+,.0f}）' if affordable else 'P 不够刷新') + '，货架上没有值得补位的饮料'
        result.update(kind='stop', why=reason)
    return result
