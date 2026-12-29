"""HIF 资源配对模拟的单步续打策略。

评分、时机与随机数顺序依据 matto49/hiro-gakumas-hero df0d2ae9
sim/policies.py 的社区策略 (AGPL-3.0-or-later)。
"""

import random

from agent.production.state.knowledge import STAT_DRINK_CLASSES, drink_class

_CASH = {'shield_score', 'shield_tick', 'delayed_shield_score'}
_FIXED = {'extra_action': 30, 'conditional_tick': 35, 'extra_turn': 40, 'permanent_score_boost': 20}
_PER_UNIT = {'draw': 8, 'next_turn_draw': 8, 'motivation': 3, 'mental_motivation': 3}
_DRINK_EFFECTS = (('repeat_card', 'copy'), ('extra_action', 'action'), ('draw', 'draw'), ('timed_score_boost', 'burst'))


def _item_ready(env, card_id: str) -> bool:
    for hook in env.hooks:
        if hook['phase'] != 'card_play' or card_id not in hook['card_ids']:
            continue
        if hook['limit'] and hook['uses'] >= hook['limit']:
            continue
        if 1000 * env.hp >= env.max_hp * hook['requires'].get('hp_permil_min', 0):
            return True
    return False


def _ops(defn) -> dict:
    return {effect['op']: effect for effect in defn['effects']}


def _support_value(env, card: dict) -> float:
    score = 0.0
    for effect in card['effects']:
        op = effect['op']
        if op == 'shield':
            gain = effect.get('value', 0) + env.motivation * effect.get('motivation_scale', 0)
            score += 1 + gain * 0.05
        elif op in _PER_UNIT:
            score += _PER_UNIT[op] * effect.get('value', 1)
        else:
            score += _FIXED.get(op, 0)
    if _item_ready(env, (card.get('provenance') or {}).get('card_id', '')):
        score += 40
    if (card.get('cost') or {}).get('hp') and any(t.get('kind') == 'conditional' for t in env.ticks) and env.hp * 2 > env.max_hp:
        score += 15
    return score


def _cash_value(env, card: dict, mult: int) -> float:
    score = 0.0
    for effect in card['effects']:
        if effect['op'] == 'shield_score':
            points = env.shield
        elif effect['op'] == 'resource_score' and effect.get('resource') == 'motivation':
            points = env.motivation
        else:
            continue
        score += points * effect['permil'] / 1000 * mult / 1000
    return score


def _pending_sustained(env) -> bool:
    return any(t.get('kind') is None and t['remaining'] > 0 for t in env.ticks)


def _score(env, card: dict, ops: dict, rem: int, bonuses: list) -> float:
    # 多效果牌按最后一条同类效果判定时机，实际得分则累计所有结算段。
    if 'delayed_shield_score' in ops:
        left = rem - ops['delayed_shield_score'].get('delay', 4)
        if left < 1:
            return 0.0
        return {1: 90.0, 2: 90.0, 3: 40.0}.get(left, 10.0)
    if 'shield_tick' in ops:
        tick = ops['shield_tick']
        duration = tick.get('ticks', 3)
        if env.shield < 60 and rem > duration + 2:
            return 6.0
        count = min(duration, max(rem - 1, 0))
        return 15.0 + count * env.shield * tick['permil'] / 1000 / 20
    if 'shield_score' not in ops:
        return _support_value(env, card)

    now = bonuses[0] if bonuses else 0
    cash = _cash_value(env, card, now)
    if ops['shield_score'].get('consume_permil', 0) >= 1000:
        # 清空元气前，先让剩余的逐回合结算生效。整场条件附魔不阻止终结。
        if rem > 2 or (rem == 2 and (now < bonuses[-1] or _pending_sustained(env))):
            return -1.0
        return 200.0 + cash / 1000
    if rem > 3 and now < 0.95 * max(bonuses):
        return 4.0 + cash / 5000
    return 60.0 + cash / 1000


def _bonuses(env) -> list:
    return [turn.get('bonus_permil') or 0 for turn in env.turns[env.turn:]]


def community_value(env, a: dict) -> float:
    card = env.definition(a['id'])
    return _score(env, card, _ops(card), len(env.turns) - env.turn, _bonuses(env))


def _drink_cls(env, d: dict) -> str:
    key = env.drinks[d['id']]
    kind = drink_class(key)
    if kind != 'other':
        return kind
    ops = {e['op'] for e in env.drink_definitions[key]['effects']}
    return next((category for op, category in _DRINK_EFFECTS if op in ops), kind)


def _active(card: dict) -> bool:
    return card.get('category') in ('active', 'ProduceCardCategory_ActiveSkill') or 'shield_score' in _ops(card)


def drink_timing_ok(env, d, rem: int, good: list, targets: list, cash_now: bool, real: list) -> bool:
    kind = _drink_cls(env, d)
    if kind in STAT_DRINK_CLASSES:
        return True
    if kind == 'fetch':
        return rem >= 8
    if kind == 'upgrade':
        return rem >= 10 or cash_now
    if kind == 'action':
        return rem <= 8 and len(good) > env.actions
    if kind == 'copy':
        if env.actions < 1:
            return False
        if targets and rem <= 6:
            return True
        return rem <= 2 and any(_active(env.definition(a['id'])) for a in real)
    if kind == 'draw':
        return env.actions >= 1 and rem <= (6 if good else 8)
    if kind == 'swap':
        return env.actions >= 1 and not good
    if kind == 'burst':
        return env.actions >= 1 and rem <= 3
    return rem <= 1


def _play_order(env, best, real, values, effects):
    """可连打时先叠干劲，不再为这次排序抽随机数。"""
    if not effects[best['id']].get('shield', {}).get('motivation_scale'):
        return best
    before = []
    for action in real:
        ops = effects[action['id']]
        if 'motivation' not in ops or 'shield' in ops or 'shield_score' in ops:
            continue
        if values[action['id']] > 0 and ('extra_action' in ops or env.actions >= 2):
            before.append(action)
    return max(before, key=lambda a: values[a['id']], default=best)


def community_action(env, rng: random.Random, allow_drinks: bool = True) -> dict:
    """只返回一个合法动作。每个普通出牌候选按原顺序消耗一次随机数，喝饮料不消耗。"""
    legal = env.legal_actions()
    rem = len(env.turns) - env.turn
    bonuses = _bonuses(env)
    real, good, targets, trouble = [], [], [], []
    values, effects = {}, {}
    cash_now = False
    for action in legal:
        if action['kind'] != 'play':
            continue
        key = action['id']
        card = env.definition(key)
        if card.get('trouble'):
            trouble.append(action)
            continue
        real.append(action)
        ops = effects[key] = _ops(card)
        value = values[key] = _score(env, card, ops, rem, bonuses)
        if value > 5:
            good.append(action)
        if value >= 60 and not _CASH.isdisjoint(ops):
            targets.append(action)
            cash_now |= 'shield_score' in ops

    if allow_drinks:
        for action in legal:
            if action['kind'] == 'drink' and drink_timing_ok(env, action, rem, good, targets, cash_now, real):
                return action

    if real:
        best = max(real, key=lambda a: values[a['id']] + rng.random() * 3)
        if values[best['id']] > 0:
            return _play_order(env, best, real, values, effects)
    if trouble and rng.random() < 0.5:
        return trouble[0]
    return {'kind': 'end_turn'}
