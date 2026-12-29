"""GKH 画面出牌的契约适配与局面约束。

依据 matto49/hiro-gakumas-hero df0d2ae9 defaults/advisor.py 与
produce/exam_policy.py (AGPL-3.0-or-later)。只使用已读局面和调用方的合法动作。
"""

import re
import time
from copy import copy

from agent.production.contracts import Decision
from agent.production.brain.rules import Decision as Choice
from agent.production.brain.rules import fallback
from agent.production.brain.battle import BattleBrain


def preview_rows(previews, legal):
    valid = {action.legal_key() for action in legal}
    rows = []
    for preview in sorted(previews, key=lambda p: p.expected or 0, reverse=True):
        token = preview.action.legal_key()
        if token is None or token not in valid:
            continue
        info = dict(preview.summary or {}, legal_action=token)
        info.setdefault('动作', token)
        info.setdefault('即时结果', preview.immediate or '无变化')
        if preview.expected is not None:
            info['期望终局分'] = round(preview.expected)
        if preview.vs_best_se is not None:
            info['比最佳标准误'] = preview.vs_best_se
        rows.append(info)
    return rows


def _hold_finisher(state, card):
    if card.card_id != 'p_card-02-act-3_039' or (state.remaining_turns or 0) <= 2:
        return False
    if state.piles is not None:
        from agent.production.brain.state import redraw_chance

        current = state.now_turn_permil or state.multiplier_permil
        best = max([state.final_turn_permil or 0, *(state.attr_permils or {}).values()])
        hand = [(item.name, item.tags.once) for item in state.hand]
        chance = redraw_chance(state.piles, card.name, hand, state.remaining_turns - 1)
        if current and best and chance * 1.3 * best < current:
            return False
    return True


def _save_bottle(state, bottle):
    turns, text = state.remaining_turns or 0, bottle.text
    if '手札をすべて入れ替える' in text or '引く' in text:
        return False
    if turns > 4 and re.search(r'パラメータ上昇量増加\d+%（\d+ターン）', text):
        return True
    return (turns > 1 and state.hp is not None and state.max_hp and state.hp * 4 > state.max_hp
            and re.fullmatch(r'体力回復\d+', text.strip()))


def _constraint(state, token):
    """只对画面可判定的规则重排。没有预演时不虚构行动后收益。"""
    legal = state.legal_actions()
    if token not in legal:
        return None
    cards = {f'play:{c.slot}': c for c in state.hand}
    drinks = {f'drink:{d.slot}': d for d in state.drinks}
    order = [token, *(action for action in legal if action != token)]
    stats = []
    reason = ''
    if drinks:
        from agent.production.state.knowledge import DRAW_CLASSES, STAT_DRINK_CLASSES, drink_class

        kinds = {key: drink_class(drinks[key].drink_id) for key in order if key in drinks}
        stats = [key for key, kind in kinds.items() if kind in STAT_DRINK_CLASSES]
        if (state.remaining_turns or 0) > 4 and any(str(x).startswith('喝') for x in state.this_turn or ()):
            stuck = not any(c.available and c.category != 'trouble' for c in state.hand)
            kept = [key for key in order if key not in drinks or (stuck and kinds[key] in DRAW_CLASSES)]
            if kept and kept[0] != order[0]:
                reason = 'drink_budget'
            order = kept or order
    kept = [key for key in order if key not in cards or not _hold_finisher(state, cards[key])]
    if kept and kept[0] != order[0]:
        reason = 'E3_cash_hold'
    order = kept or order
    if order[0] in drinks and _save_bottle(state, drinks[order[0]]):
        kept = [key for key in order if key not in drinks or not _save_bottle(state, drinks[key])]
        if kept:
            order, reason = kept, 'R3'
    if order[0] == 'skip' and (sleep := [key for key in order if key in cards and cards[key].tags.is_sleep]):
        order, reason = sleep, 'R6'
    if stats and stats[0] != order[0]:
        return None if stats[0] == token else ('S0_stat_drink', stats[0])
    return None if order[0] == token else (reason, None)


def _screen_choice(brain, state, memory):
    candidate = brain.decide(state, memory)
    limit = _constraint(state, candidate.action)
    if limit is None:
        return candidate
    rule, required = limit
    if required:
        result = Choice(required, f'硬规则 {rule}，优先使用纯加数值饮料', 'rule')
    else:
        # 禁用原选择只作用于这次本地重算，绝不污染宿主对不可派发动作的记忆。
        alternative = copy(state)
        alternative.blocked = [*state.blocked, candidate.action]
        result = brain.decide(alternative, memory)
        if result.action == candidate.action or _constraint(alternative, result.action):
            result = fallback(alternative)
    result.plan = []
    memory.plan = []
    result.warnings.append(f'{rule} 调整了 {candidate.source} 的 {candidate.action}，改为 {result.action}')
    return result


class RuleLLMAdvisor:
    """保留策略工厂的基类名，决策只经过本地规则，不加载外部模型。"""

    def __init__(self, profile=None):
        self.profile = profile
        self.brain = BattleBrain(profile)
        self.round_no = None

    def on_round_start(self, round_no, context):
        from agent.production.brain.state import profile_for

        self.round_no = round_no
        idol = (context or {}).get('idol')
        if idol and (not self.profile or self.profile.idol_id != idol) and (profile := profile_for(idol)):
            self.profile = profile
            self.brain = BattleBrain(profile)

    def on_round_end(self, result):
        self.round_no = None

    def decide(self, state, memory, previews, legal):
        started = time.monotonic()
        if previews:
            state.action_previews = preview_rows(previews, legal)
        choice = _screen_choice(self.brain, state, memory)
        allowed = {a.legal_key() for a in legal}
        if legal and choice.action not in allowed:
            rejected = choice.action
            alternative = fallback(state)
            if alternative.action in allowed:
                choice = alternative
            elif 'skip' in allowed:
                choice.action = 'skip'
            else:
                raise RuntimeError(f'决策 {rejected} 不在合法动作里，规则兜底也选不出，且不能结束回合：{sorted(allowed)}')
            choice.warnings.append(f'决策 {rejected} 不在合法动作里，改用 {choice.action}')
        return Decision.from_battle(choice, seconds=time.monotonic() - started)
