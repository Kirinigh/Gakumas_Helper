"""按换瓶后的整个饮料栏作排序和配对模拟。

规则、阈值与结果字段依据 matto49/hiro-gakumas-hero df0d2ae9
的 brain/drinks.py（AGPL-3.0-or-later）。
"""

from __future__ import annotations

import json
import time
import logging
from pathlib import Path
from dataclasses import field, dataclass

from agent.production.state.context import drink_name
from agent.production.state.produce import FINALS

EMPTY_TIER = 3.5
FLOW_MATCH_TIER, FLOW_CONFLICT_TIER = 2, 4
OVERRIDE_SE = 2.0
MAX_SIM_OPTIONS = 8
NOOP = ('keep', 'skip', 'none')
SIM = True
DEVIATIONS = 'reports/deviations.jsonl'


@dataclass
class Option:
    """动作及其预计持有。商店还会携带购买价格和后续步骤。"""

    key: str
    label: str
    drinks: list
    action: object = None
    cost: int = 0
    extra: dict = field(default_factory=dict)


def stage_of(mode: str | None, *, interval: bool = False, after_r1: bool = False) -> str:
    if mode == FINALS:
        return 'r2' if interval or after_r1 else 'r1'
    return 'selection'


def class_tier(k: str, buff: str | None = None) -> int | float:
    from agent.production.state.knowledge import CLASS_BUFFS, DRINK_CLASSES

    base = DRINK_CLASSES[k]['tier']
    effects = CLASS_BUFFS.get(k)
    if buff and effects:
        if buff in effects:
            return min(base, FLOW_MATCH_TIER)
        from .flows import OTHER_BUFFS

        if set(effects).intersection(OTHER_BUFFS.get(buff, ())):
            return FLOW_CONFLICT_TIER
    return base


def tag(drinks: list, stage: str, buff: str | None = None) -> list[tuple]:
    """保留槽号。复制和爆发各自计数，换手与抽牌共用限额。"""
    from agent.production.state.knowledge import DRAW_CAP, BURST_MUST, DRAW_CLASSES, DRINK_CLASSES, drink_class

    classes = [drink_class(bottle) for bottle in drinks]
    slots = [(class_tier(k, buff), DRINK_CLASSES[k]['order'], k) for k in classes]

    def retier(group, limit, tier, *, excess=False):
        positions = sorted((i for i, k in enumerate(classes) if k in group), key=lambda i: slots[i][:2])
        for pos in (positions[limit:] if excess else positions[:limit]):
            slots[pos] = tier, slots[pos][1], classes[pos]

    retier(('copy',), 1, 0)
    if 'burst' in classes:
        retier(('burst',), BURST_MUST[stage], 0)
    if any(k in DRAW_CLASSES for k in classes):
        retier(DRAW_CLASSES, DRAW_CAP[stage], 4, excess=True)
    return slots


def holding_key(drinks: list, stage: str, capacity: int, buff: str | None = None) -> tuple:
    # 未识别的瓶子占一格。空格只补在实际持有之后，不与持有一起排序。
    occupied = sorted(slot[:2] for slot in tag(drinks, stage, buff))
    return tuple(occupied) + ((EMPTY_TIER, 0),) * (capacity - len(occupied))


def tiers_of(key: tuple) -> tuple:
    return tuple(entry[0] for entry in key)


def _tiers_text(key):
    return '/'.join(format(tier, 'g') for tier in tiers_of(key))


def describe(drinks: list, stage: str, buff: str | None = None) -> str:
    from agent.production.state.knowledge import DRAW_CLASSES, DRINK_CLASSES

    parts = []
    for bottle, (tier, _, kind) in zip(drinks, tag(drinks, stage, buff)):
        rank = '优先' if tier == 0 else f'{tier:g}档'
        if tier == 4 and kind in DRAW_CLASSES:
            rank = '超限'
        parts.append(f"{drink_name(bottle)}〔{DRINK_CLASSES[kind]['label']}·{rank}〕")
    return '、'.join(parts) or '空'


def accident(drinks: list, stage: str, capacity: int) -> list[str]:
    """相談预算判断。只在选拔单独检查复制、爆发。"""
    from agent.production.state.knowledge import BURST_MUST

    held = tag(list(filter(None, drinks)), stage)
    missing = []
    if stage == 'selection':
        classes = [row[2] for row in held]
        if 'copy' not in classes:
            missing.append('复制')
        if classes.count('burst') < BURST_MUST[stage]:
            missing.append('爆发')
    if sum(row[0] <= 1 for row in held) < 2:
        missing.append('有用的饮料不到 2 瓶')
    return missing


def best_incoming(cands: list[dict], held: list | None, stage: str, capacity: int, buff: str | None = None) -> dict | None:
    """满栏的第一步只选新瓶。是否接收与可丢弃的实际槽位由溢出页决定。"""
    current = [row.get('drink_id') for row in held or ()]

    def value(candidate):
        bottle = candidate['drink_id']
        if not current:
            return holding_key([bottle], stage, 1, buff)
        return min(holding_key([*current[:i], bottle, *current[i + 1:]], stage, capacity, buff) for i in range(len(current)))

    return min((row for row in cands or () if row.get('drink_id')), key=value, default=None)


def _rank(options, stage, capacity, buff, take_on_tie):
    # 排序稳定，同一优先级沿用输入顺序。免费领取时，同档先拿再看类内顺序。
    def priority(entry):
        key, option = entry
        keep = option.key in NOOP
        return (tiers_of(key), keep, key) if take_on_tie else (key, not keep)

    return sorted(((holding_key(o.drinks, stage, capacity, buff), o) for o in options), key=priority)


def _distinct(ranked):
    unique = {}
    for key, option in ranked:
        inventory = tuple(sorted(filter(None, option.drinks)))
        unique.setdefault(inventory, (key, option))
        if len(unique) == 1 + MAX_SIM_OPTIONS:
            break
    return list(unique.values())


def _compare(result, pool, context, where, stage):
    from agent.production.sim import interval, resource

    base_key, rule = pool[0]
    settings = dict(context)
    exam = settings.pop('exam')
    setup, notes = resource.setup_for(exam, drinks=list(filter(None, rule.drinks)), **settings)
    if notes:
        # 缺实际牌组或倍率时，同档内才能比较。
        pool = [(key, opt) for key, opt in pool if tiers_of(key) == tiers_of(base_key)]
        if len(pool) == 1:
            result['why'] += f"；{'、'.join(notes)}：不跨档偏离，同档没有别的候选，不模拟"
            return
    trials = [setup] + [interval._with(setup, drinks=list(filter(None, option.drinks))) for _, option in pool[1:]]
    scores = resource.adaptive_eval(trials, threshold=OVERRIDE_SE, workers=4)
    by_key = {option.key: score for (_, option), score in zip(pool, scores, strict=True)}
    winner = max(range(1, len(pool)), key=lambda i: scores[i]['gain'])
    win_key, option = pool[winner]
    gain, se, count = scores[winner]['gain'], scores[winner]['gain_se'], scores[0]['n']
    delta = f'{gain:+,} ± {se:,}'
    detail = f"；{'、'.join(notes)}" if notes else ''
    tail = f"（模拟 {resource.POLICY} 续打 {count} 局配对（自适应，最多 {resource.BATCHES[-1]}），下一场 {exam}{detail}）"
    for row in result['rows']:
        if row['key'] in by_key:
            score = by_key[row['key']]
            row.update(sim_mean=score['mean'], sim_gain=score['gain'], sim_gain_se=score['gain_se'])
    result['sim'] = True
    if gain > OVERRIDE_SE * max(1, se):
        cross = tiers_of(base_key) != tiers_of(win_key)
        result['pick'] = option
        result['deviation'] = dict(where=where, stage=stage, rule=rule.label, rule_tiers=_tiers_text(base_key),
                                   pick=option.label, pick_tiers=_tiers_text(win_key), gain=gain, gain_se=se,
                                   cross_tier=cross, policy=resource.POLICY, seeds=count, notes=notes)
        result['why'] = (f"偏离社区默认（{'跨档' if cross else '同档'}）：选 {option.label}，比社区默认 {rule.label} {delta}"
                         f"（> {OVERRIDE_SE:g} 个标准误）{tail}")
        log_deviation(result['deviation'])
    else:
        result['why'] += f'；模拟里最好的其他候选 {option.label} 比它 {delta}，不到 {OVERRIDE_SE:g} 个标准误，不改{tail}'
        if gain > 0:
            result['unsure'] = f'模拟里 {option.label} 比社区默认 {delta}，在噪声内'


def choose(
    options: list[Option], stage: str, capacity: int, *, sim_context: dict | None = None, seeds=range(100),
    where: str = '', take_on_tie: bool = False, buff: str | None = None, decide_ties: bool = False,
) -> dict:
    """先给规则结果，再比较不同的持有组合。保留 seeds 接口，配对批次由自适应评估器统一分配。"""
    ranked = _rank(options, stage, capacity, buff, take_on_tie)
    key, rule = ranked[0]
    rows = [dict(key=o.key, label=o.label, tiers=_tiers_text(k), rule_rank=n, cost=o.cost)
            for n, (k, o) in enumerate(ranked, 1)]
    why = f'社区默认：{rule.label}（档位 {_tiers_text(key)}）'
    if buff:
        why += f'（按偶像拿手 {buff} 定档）'
    result = dict(pick=rule, rule=rule, rows=rows, why=why, sim=False, deviation=None, unsure=None, buff=buff)
    if take_on_tie and rule.key not in NOOP and any(o.key in NOOP and tiers_of(k) == tiers_of(key) for k, o in ranked):
        result['why'] += '；档位和不收打平，默认收新饮料（拿到饮料就得分的卡 / P 道具）'
        return result

    pool = _distinct(ranked)
    if len(pool) == 1:
        return result
    if SIM and sim_context is not None:
        try:
            _compare(result, pool, sim_context, where, stage)
        except Exception as exc:
            logging.getLogger(__name__).warning('饮料模拟失败，按社区默认：%s', exc)
            result['unsure'] = f'模拟失败（{exc}）'
            result['why'] += f"；{result['unsure']}，按社区默认"
    else:
        other_key, other = pool[1]
        if tiers_of(key) == tiers_of(other_key):
            if decide_ties and all(all(opt.drinks) for opt in options):
                result['why'] += f'；{other.label} 同档，按同档内的社区顺序定（没有饮料模拟）'
            else:
                result['unsure'] = f'{other.label} 和社区默认同档（{_tiers_text(key)}），没有模拟分开'
    return result


def log_deviation(rec: dict) -> None:
    """仅追加到已有报告目录，诊断写入失败不改变选择。"""
    try:
        target = Path(DEVIATIONS)
        if target.parent.is_dir():
            payload = json.dumps(dict(t=time.time(), kind='drink') | rec, ensure_ascii=False)
            with target.open('a', encoding='utf-8') as stream:
                stream.write(payload + '\n')
    except (OSError, ValueError, TypeError):
        return
