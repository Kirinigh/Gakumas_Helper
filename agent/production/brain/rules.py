"""GKH 可见手牌规则。评分与限制取自 matto49/hiro-gakumas-hero
df0d2ae9 brain/rules.py (AGPL-3.0-or-later)，按画面决策流重新实现。
"""

from dataclasses import field, dataclass


@dataclass
class Decision:
    action: str
    reason: str
    source: str
    plan: list[dict] = field(default_factory=list)
    line: str = ''
    warnings: list[str] = field(default_factory=list)

    @property
    def kind(self):
        return self.action.partition(':')[0]

    @property
    def slot(self):
        _, separator, index = self.action.partition(':')
        return int(index) if separator else None


def trivial(state):
    if not state.drinks and not any(c.available and c.card_id for c in state.hand):
        return Decision('skip', '没有可打的牌，也没有饮料', 'rule')
    return None


def _playable(state):
    return [c for c in state.hand if c.available and c.card_id and not c.tags.is_sleep]


def _last(state):
    return state.remaining_turns is not None and state.remaining_turns <= 1


def _can_score(state, card):
    tags = card.tags
    if not (tags.genki_score_pct or tags.impression_score_pct):
        return False
    if state.genki is not None and tags.genki_min is not None and state.genki < tags.genki_min:
        return False
    reserve = state.genki if tags.genki_score_pct else state.impression
    return reserve is None or reserve > 0


def _preserve_charge(state, card):
    """エウレカ已装时保留最后两次道具。能直接进入半血区时可用。"""
    if (not state.max_hp or state.hp is None or (state.remaining_turns or 0) <= 4
            or state.item_charges_left is None or state.item_charges_left > 2
            or card not in state.item_trigger_in_hand()):
        return False
    active = (any(effect.kind == 'permanent' and '体力が50%以下' in effect.note for effect in state.installed)
              or any('エウレカ' in str(name) for name in state.buffs or ()))
    return active and state.hp - card.hp_cost - max(1, state.max_hp * 15 // 100) > state.half_line()


def _drink_violations(state, bottle):
    issues = []
    spent = state.actions_left == 0
    if bottle.repeats_card:
        available = [c for c in state.hand if c.available]
        if not any(c.category == 'active' for c in available):
            issues.append(f'{bottle.name} 无法复制，手中没有可用的主动卡')
        elif spent and not any(state.gives_action(c) for c in available):
            issues.append(f'{bottle.name} 无法在本回合接上复制，行动已用完')
    if spent and '引く' in bottle.text:
        issues.append(f'行动已用完，{bottle.name} 抽到的牌本回合无法使用')
    return issues


def violations(state, decision):
    legal = state.legal_actions()
    if decision.action not in legal:
        return [f'{decision.action} 不在合法动作里：{legal}']
    if decision.kind == 'drink':
        return _drink_violations(state, next(d for d in state.drinks if d.slot == decision.slot))
    if decision.kind == 'skip':
        return ['最后一回合还有可打的牌'] if state.remaining_turns == 1 and _playable(state) else []

    card = next(c for c in state.hand if c.slot == decision.slot)
    issues = []
    if not state.action_previews:
        if card.tags.clears_genki and not _last(state):
            for effect in state.installed:
                if effect.kind in ('sustained', 'delayed') and (effect.turns_left or 0) > 0:
                    issues.append(f'{effect.name} 还需按元气结算，{card.name} 会清空元气')
        if (state.remaining_turns == 1 and state.actions_left is not None and state.actions_left <= 1
                and not (state.gives_action(card) or card.tags.genki_score_pct or card.tags.impression_score_pct)
                and any(c.slot != card.slot and _can_score(state, c) for c in _playable(state))):
            issues.append(f'最后一次行动应先兑现，{card.name} 没有追加行动')
        if _preserve_charge(state, card):
            issues.append(f'剩余道具 {state.item_charges_left} 次，{card.name} 无法把体力降到半血线')
    if (state.copy_pending and card.category == 'active' and state.repeat_target and state.repeat_target != card.name
            and any(c.available and c.name == state.repeat_target for c in state.hand)):
        issues.append(f'复制待生效，应在 {card.name} 前使用 {state.repeat_target}')
    return issues


def _preference(state, card, cash_count):
    """延用画面策略权重。结算回合才奖励兑现牌，保留同分手牌顺序。"""
    tags = card.tags
    value = 3 * tags.extra_actions + 1.5 * tags.draws
    if tags.sustained_turns or (tags.permanent_trigger and '以降、ターン開始時' not in card.text):
        value += 2.5
    if _last(state):
        if state.gives_action(card):
            value += 12
        if tags.clears_genki:
            value += 7 if (state.actions_left or 0) > 1 and cash_count > 1 else 10
        elif _can_score(state, card):
            value += 6 + (tags.genki_score_pct or tags.impression_score_pct) / 100
    elif tags.clears_genki:
        value -= 20
    if tags.genki_score_pct and state.genki == 0 and '元気+' not in card.text:
        value -= 30
    return value - 0.2 * (card.cost + 2 * card.hp_cost)


def fallback(state):
    if state.action_previews:
        legal = set(state.legal_actions())
        for row in state.action_previews:
            if row.get('legal_action') in legal:
                return Decision(row['legal_action'], '按预演选择合法动作', 'fallback')
    choices = _playable(state)
    if not choices:
        return Decision('skip', '兜底：没有可打的牌', 'fallback')
    count = sum(_can_score(state, card) for card in choices)
    ranked = sorted(choices, key=lambda card: _preference(state, card, count), reverse=True)
    pick = Decision(f'play:{ranked[0].slot}', '兜底启发式', 'fallback')
    if not violations(state, pick):
        return pick
    for card in ranked[1:]:
        if not card.tags.clears_genki:
            return Decision(f'play:{card.slot}', '兜底启发式（避开终结牌）', 'fallback')
    return Decision('skip', '兜底：没有其他非终结牌', 'fallback')


def final_turn_plan(state):
    """比较不清空元气的最优组合，以及为一张清空牌保留末次行动的组合。"""
    if state.remaining_turns != 1:
        return None
    ordinary, finishers = [], []
    for card in _playable(state):
        if not _can_score(state, card) or state.gives_action(card):
            continue
        value = state.cash_formula(card) if card.badge_score is None else card.badge_score
        if value:
            (finishers if card.tags.clears_genki else ordinary).append((card, value))
    if not (ordinary or finishers):
        return None
    budget = max(state.actions_left or 1, 1)
    ordinary.sort(key=lambda pair: pair[1], reverse=True)
    selected = ordinary[:budget]
    if finishers:
        last = max(finishers, key=lambda pair: pair[1])
        if len(selected) < budget or last[1] > selected[-1][1]:
            selected = selected[:budget - 1] + [last]
    cards, values = zip(*selected)
    return dict(cards=list(cards), values=list(values), total=sum(values), actions=budget)


def final_turn_override(state, decision):
    if decision.kind == 'drink' or not (plan := final_turn_plan(state)):
        return None
    first, *rest = plan['cards']
    if decision.kind == 'play':
        card = next((c for c in state.hand if c.slot == decision.slot), None)
        if card is None or state.gives_action(card) or card.slot == first.slot or (card in rest and not card.tags.clears_genki):
            return None
    steps = [dict(action='play', card=card.name) for card in rest]
    return Decision(f'play:{first.slot}', f"最后一回合优先兑现 {first.name}，本组预计合计 {plan['total']:,}", 'rule', plan=steps)


def soft_warnings(state, decision):
    """提示不影响合法性，也不能触发第二次操作。"""
    if decision.kind == 'skip':
        return ['手里还有可打的牌却跳过回合（回复 2 体力）'] if _playable(state) else []
    playing = decision.kind == 'play'
    chosen = next(item for item in (state.hand if playing else state.drinks) if item.slot == decision.slot)
    warnings = []
    if playing:
        tags = chosen.tags
        if tags.clears_genki and not _last(state):
            warnings.append(f'{chosen.name} 在末回合前清空元气')
            if state.max_hp and state.hp is not None and (state.hp - chosen.hp_cost) * 2 <= state.max_hp:
                warnings.extend(f'{e.name} 下回合满足半血条件，清空元气会损失得分' for e in state.installed
                                if e.kind == 'permanent' and '体力が50%以下' in e.note)
        if tags.once and tags.genki_score_pct and not tags.clears_genki and (state.remaining_turns or 0) > 4:
            warnings.append(f'{chosen.name} 每场限用一次，当前还有 {state.remaining_turns} 回合')
    elif ((state.remaining_turns or 0) > 8 and '使用数追加' in chosen.text
          and not any(b is not chosen and (b.name == chosen.name or '使用数追加' in b.text) for b in state.drinks)):
        warnings.append(f'{chosen.name} 是最后一瓶追加行动饮料')
    if '手札をすべて入れ替える' in chosen.text:
        lost = [c.name for c in state.hand if c.name != chosen.name
                and (c.tags.sustained_turns or c.tags.delayed_turns or c.tags.clears_genki)]
        if lost:
            warnings.append(f"{chosen.name} 换牌会丢弃 {'、'.join(lost)}")
    return warnings
