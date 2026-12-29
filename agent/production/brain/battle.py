"""GKH 画面考试的意图与回执分离。

计划和记忆语义对照 matto49/hiro-gakumas-hero df0d2ae9
brain/battle.py (AGPL-3.0-or-later)。
"""

from collections import Counter

from . import rules


def _planned_action(state, memory):
    """手牌必须符合上次确认后的预期，允许同名牌和槽位重排。"""
    if memory.expected_hand is None or Counter(memory.expected_hand) != Counter(c.name for c in state.hand):
        return None
    step = memory.plan[0]
    kind = step.get('action')
    if kind == 'skip':
        return kind
    if kind == 'play':
        return next((f'play:{c.slot}' for c in state.hand if c.available and c.name == step.get('card')), None)
    if kind == 'drink':
        return next((f'drink:{d.slot}' for d in state.drinks if d.name == step.get('drink')), None)
    return None


class BattleBrain:
    """只生成本地规则建议。宿主观察到实际效果后调用 commit。"""

    def __init__(self, profile):
        self.profile = profile

    def new_memory(self, exam):
        from .state import ExamMemory

        return ExamMemory(exam=exam, item_charges_left=self.profile.item_charges if self.profile else None)

    def decide(self, state, memory):
        if immediate := rules.trivial(state):
            return immediate
        choice = None
        if memory.plan and (token := _planned_action(state, memory)):
            proposal = rules.Decision(token, '按本回合计划继续', 'plan', plan=memory.plan)
            if not rules.violations(state, proposal):
                choice = proposal
        if choice is None:
            choice = rules.fallback(state)
        choice.warnings = rules.soft_warnings(state, choice)
        if revised := rules.final_turn_override(state, choice):
            revised.warnings = [*choice.warnings, f'覆盖了 {choice.source} 的 {choice.action}：{choice.reason[:80]}']
            choice = revised
        memory.plan = choice.plan
        return choice

    def commit(self, state, memory, d):
        names = [card.name for card in state.hand]
        if d.kind == 'play':
            card = next(card for card in state.hand if card.slot == d.slot)
            memory.record_play(card, hp_before=state.hp, profile=self.profile)
            names.remove(card.name)
            memory.expected_hand = None if card.tags.draws else names
        elif d.kind == 'drink':
            bottle = next(drink for drink in state.drinks if drink.slot == d.slot)
            memory.record_drink(bottle)
            swap = '入れ替える' in bottle.text
            memory.expected_hand = None if swap or '引く' in bottle.text else names
            if swap:
                memory.plan = []
        else:
            memory.record_skip()
            memory.expected_hand = None
        if d.source == 'plan':
            memory.plan = memory.plan[1:]
