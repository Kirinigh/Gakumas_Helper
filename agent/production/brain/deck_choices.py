"""GKH 培育改牌决策，返回本次要尝试的一个动作，执行与记账归宿主。

规则及动作、说明字段对照 matto49/hiro-gakumas-hero df0d2ae9
src/hiro/brain/deciders.py（AGPL-3.0-or-later）。
"""

from __future__ import annotations

from itertools import takewhile, accumulate
from collections import Counter

from agent.production.state import context
from agent.production.contracts import Action, Decision, Candidate, GameState, ActionKind
from agent.production.state.produce import FINALS, ProduceState

from .cultivation_policy import active_flow


def _customize_args(card: dict, opt: dict) -> dict:
    index = opt.get('item_index')
    if 'item_index' not in opt:
        options = card.get('customizations') or ()
        index = next((i for i, item in enumerate(options) if item is opt or item.get('id') == opt.get('id')), None)
    return dict(card_index=card['index'], card_id=card['card_id'], customize_id=opt['id'], item_index=index)


def _customize_rows(key):
    return context.catalog().by_id('ProduceCardCustomize', key)


def _customize_text(customize_id: str) -> str:
    """菜单键可能只表示外层效果，需要在各级实际成长效果里找关键词。"""
    try:
        rows = _customize_rows(customize_id)
    except Exception:
        return customize_id
    return '|'.join([customize_id, *(key for row in rows for key in row['produceCardGrowEffectIds'])])


def _customize_desc(customize_id: str) -> str:
    try:
        first = min(_customize_rows(customize_id), key=lambda row: row['customizeCount'])
        return str(first['description'] or customize_id)
    except Exception:
        return customize_id


def _customize_ids(card_id, upgrade):
    try:
        return context.catalog().card(card_id, upgrade)['produceCardCustomizeIds']
    except Exception:
        return ()


def _customize_cost(card_id: str, keys: list, levels: int) -> int | None:
    """相談预留按强化后优先，累计指定级数的主表价格。"""
    for upgrade in (1, 0):
        menu = _customize_ids(card_id, upgrade)
        for key in keys:
            for item in menu:
                if key in _customize_text(item):
                    prices = sorted(_customize_rows(item), key=lambda row: row.get('customizeCount') or 0)
                    if prices:
                        return sum(row['producePoint'] for row in prices[:levels])
    return None


def _master_customize_offers(ps: ProduceState) -> list[dict]:
    offers = []
    for position, card in enumerate(ps.deck):
        if card.customized:
            continue
        options = []
        for item in _customize_ids(card.card_id, card.upgrade):
            if rows := _customize_rows(item):
                options.append(dict(id=item, price=rows[0]['producePoint'], available=True))
        if options:
            offers.append(dict(index=position, card_id=card.card_id, upgrade=card.upgrade, customizations=options))
    return offers


def _levels(option, points, target, full, started):
    """一次选完同一张牌的各级。已开工的必满项允许补升。"""
    price = option.get('price')
    if option.get('available') is False or (price is not None and points is not None and price > points):
        return 0
    prices = (option.get('levels') or ())[:target] or [price] * target
    count = target
    if points is not None and all(prices):
        count = sum(1 for _ in takewhile(lambda cost: cost <= points, accumulate(prices)))
    if full and count < target:
        if not started:
            return 0
        return max(1, min(target, points // price if points and price else 1))
    return count


def _guidance_plan(mode, idol):
    """Use one card/effect list for shop reserves and the guidance menu."""
    from agent.production.state.knowledge import CUSTOMIZE_LEVELS, CUSTOMIZE_PRIORITY

    from .idol_know import customize_plan

    policy = active_flow()
    if plan := customize_plan(mode, idol or (policy and policy.idol)):
        return plan
    if policy:
        from agent.production.state.memory_priority import PROFILES

        rows = PROFILES[policy.flow]['priority']
        return [(r['card_id'], r['name'], [key for key, _, _ in r['customs']], r['role'])
                for r in rows if r['customs']], {}
    return CUSTOMIZE_PRIORITY, CUSTOMIZE_LEVELS


def _guidance_order(cards, plan, done):
    """先必须做满的卡，其余先新定制再升级。同档按攻略、画面、效果顺序排。"""
    priorities, levels = plan
    ranked = []
    for rank, (card_id, name, keys, why) in enumerate(priorities):
        target, full = levels.get(card_id, (1, False))
        for card in cards:
            if card.get('card_id') == card_id and (card.get('index'), card_id) not in done:
                group = 0 if full else 1 + bool(card.get('customized'))
                ranked.append(((group, rank), card, name, keys, why, target, full))
    return sorted(ranked, key=lambda row: row[0])


def _guidance_action(cards, plan, done, points):
    for _, card, name, keys, why, target, full in _guidance_order(cards, plan, done):
        for key in keys:
            for opt in card.get('customizations') or ():
                if key not in _customize_text(opt['id']):
                    continue
                count = _levels(opt, points, target, full, card.get('customized'))
                if not count:
                    continue
                amounts = (opt.get('levels') or [opt.get('price')] * count)[:count]
                reason = f"定制 {name}：{why}（{'+'.join(map(str, amounts))}P，{count} 级）"
                if card.get('customized'):
                    reason += '；已定制过，升级'
                return Action(ActionKind.CUSTOMIZE_CARD, dict(_customize_args(card, opt), levels=count)), reason
    return None


def _has_plus(card):
    from .deck_value import _is_trouble_card

    cid = card.get('card_id')
    if not cid or card.get('upgrade') or _is_trouble_card(cid):
        return False
    try:
        context.catalog().card(cid, 1)
    except Exception:
        return False
    return True


def _upgrade_score(card, guide):
    from agent.production.state import knowledge as rules

    from . import deck_value as value

    cid = card.get('card_id')
    if not cid or card.get('upgrade') or value._is_basic(cid):
        return None
    if guide is not None:
        if (cid in guide or '-ido-' in cid) and _has_plus(card):
            policy = active_flow()
            tie = (policy.rank(cid) or (-1,)) if policy else value.card_value(cid)
            return guide.get(cid, 1.0), tie, -card.get('index', 0)
        return None
    entry = rules.YARUKI_CARDS.get(cid) or {}
    ordered = rules.UPGRADE_ORDER
    core = cid in ordered or cid in rules.SMALL_DECK_CORE or '-ido-' in cid or entry.get('must') or entry.get('tier') in ('S', 'A')
    if not core or value.unwanted(cid) or not _has_plus(card):
        return None
    rank = len(ordered) - ordered.index(cid) if cid in ordered else 0
    return not rules.is_conflict(cid), rank, value._card_priority(cid), value.card_value(cid), -card.get('index', 0)


def _enhance(card, reason, confidence):
    action = Action(ActionKind.ENHANCE_CARD, dict(card_id=card['card_id'], index=card.get('index'), upgrade=0))
    return Decision(action, reason, 'rule', confidence, decider='enhance_card')


def _missing_cards(kind, page, reason, warning='识别未提供 cards'):
    return Decision(Action(kind, dict(cancel=True)), reason, 'rule', 0.6, warnings=[warning], decider=page)


def _mandatory_wait(why, reason, warning):
    return Decision(Action.ui(ActionKind.WAIT, why=why), reason, 'rule', 0.3, warnings=[warning], decider='enhance_card')


class DeckChoices:
    """消费决策宿主的本局状态与攻略。当前屏不能证明牌组完整。"""

    def special_guidance(self, state: GameState) -> Decision:
        ps = self.produce_state(state)
        recorded = state.produce or {}
        mode = ps.mode if ps is not None else recorded.get('mode')
        idol = ps.idol_card_id if ps is not None else recorded.get('idol_card_id') or getattr(self.profile, 'idol_id', None)
        plan = _guidance_plan(mode, idol)
        cards = state.page_fields.get('cards')
        warnings = []
        if cards is None and ps is not None and ps.deck and 'deck' not in self.unknown_fields(state, ps):
            cards = _master_customize_offers(ps)
            warnings.append('识别未提供特別指導页的 cards：按 master 定制项与基础价推出')
        end = Action(ActionKind.CUSTOMIZE_END)
        if not cards:
            return Decision(end, '可定制的卡未识别，不定制直接结束', 'fallback', 0.3,
                            warnings=[*warnings, '识别未提供 cards'], decider='special_guidance')

        points = state.page_fields.get('produce_point')
        if points is None:
            points = ps.produce_point if ps is not None else recorded.get('produce_point')
        candidates = [
            Candidate(Action(ActionKind.CUSTOMIZE_CARD, _customize_args(card, opt)), note=f"{opt['id']}（{opt.get('price')}P）")
            for card in cards for opt in card.get('customizations') or ()
        ]
        candidates.append(Candidate(end, note='结束'))
        done = getattr(self, '_customized_here', set())
        selected = _guidance_action(cards, plan, done, points)
        if selected:
            action, reason = selected
            self._customized_here = done | {(action.args['card_index'], action.args['card_id'])}
            return Decision(action, reason, 'rule', 0.8, candidates, warnings=warnings, decider='special_guidance')
        self._customized_here = set()
        self._guidance_asked = False
        return Decision(end, f'社区优先表里没有能定制的卡（P {points}）', 'rule', 0.6, candidates,
                        warnings=warnings, decider='special_guidance')

    def _deck_counts(self, state: GameState) -> tuple[dict | None, int | None]:
        ps = self.produce_state(state)
        if ps is None or not ps.deck or 'deck' in self.unknown_fields(state, ps):
            return None, None
        return dict(Counter(card.card_id for card in ps.deck)), len(ps.deck)

    def _note_seen_deck(self, cards: list[dict]) -> None:
        visible = Counter(c['card_id'] for c in cards or () if c.get('card_id'))
        if visible.total() >= 8:
            self.seen_deck = dict(Counter(getattr(self, 'seen_deck', {}) or {}) | visible)

    def _deck_dialog(self, state):
        cards = state.page_fields.get('cards') or []
        self._note_seen_deck(cards)
        return cards

    def remove_card(self, state: GameState) -> Decision:
        from agent.production.state.knowledge import FINALS_DELETE, FINALS_DECK_TARGET

        from . import deck_value as value

        cards = self._deck_dialog(state)
        if not cards:
            return _missing_cards(ActionKind.REMOVE_CARD, 'remove_card', '删卡页的卡格没读到：取消，不盲选')

        missing = sum(not card.get('card_id') for card in cards)
        warnings = [f'{missing} 格没认出，不选'] if missing else []
        finals = (state.produce or {}).get('mode') == FINALS
        counts, size = self._deck_counts(state)
        pool = self._cull(state, cards, 'delete', counts=counts, finals=finals, deck_size=size)

        lean = self.consult_delete_lean and not (pool and 'flow_tier' in pool[0])
        self.consult_delete_lean = False
        if lean:
            pool = [c for c in pool if value.qualify_consult_deletable(c['card_id'], c.get('upgrade') or 0)]
        if not pool:
            if lean:
                reason = '选拔相談只删 眠気 / 非一次性不带再動的牌 / 初始卡 / 不好用的牌：这里没有'
            elif self._hif_other(state):
                reason = '按流派 + 偶像卡攻略没有该删的卡（循环件 / 固有卡 / 定制卡 / 攻略保护的不删，没认出的格不选）'
            elif finals and (size is None or size <= FINALS_DECK_TARGET):
                total = size if size is not None else '张数未知'
                reason = f'本战牌组 {total}（≤ {FINALS_DECK_TARGET} 张时删了 R2 会补基础卡），只删 眠気 / 非一次性的非核心牌：这里没有'
            else:
                reason = '卡格里只剩核心 / 保护卡 / 定制卡（或都没认出）'
            return Decision(Action(ActionKind.REMOVE_CARD, dict(cancel=True)), f'{reason}：取消', 'rule', 0.8 if lean else 0.7,
                            warnings=warnings, decider='remove_card')

        card = pool[0]
        cid = card['card_id']
        action = Action(ActionKind.REMOVE_CARD, dict(card_id=cid, index=card.get('index'), upgrade=card.get('upgrade')))
        if 'flow_tier' in card:
            reason = f"删{value.FLOW_CULL[card['flow_tier']]} {value._card_label(card)}（按流派 + 偶像卡攻略）"
            confidence = 0.85
        else:
            tier = value.cull_tier(cid)
            label = '本战模拟删除收益最高的牌' if finals and tier >= 2 and cid in FINALS_DELETE else value.CULL_TIERS.get(tier, '价值最低的卡')
            reason = f'删{label} {value._card_label(card)}（换 / 删同序，用户 2026-11-03；保护卡不删）'
            confidence = 0.9
        return Decision(action, reason, 'rule', confidence, warnings=warnings, decider='remove_card')

    def enhance_card(self, state: GameState) -> Decision:
        from agent.production.state.knowledge import UPGRADE_ORDER

        from .deck_value import _card_label

        forced = state.page_fields.get('cancelable') is False or state.page_fields.get('trigger') == 'pitem'
        cards = self._deck_dialog(state)
        if not cards:
            if forced:
                return _mandatory_wait('必选强化页卡格没读到', '必选强化页（没有キャンセル）卡格没读到：等重新识别，不取消、不盲选', '识别未提供 cards')
            return _missing_cards(ActionKind.ENHANCE_CARD, 'enhance_card', '强化页的卡格没读到：取消，不盲选')

        guide = self._upgrade_guide(state) if self._hif_other(state) else None
        from .cultivation_policy import active_deck

        if policy := active_deck():
            if guide is not None:
                for card in cards:
                    cid = card.get('card_id')
                    if score := policy.upgrade_score(cid):
                        guide[cid] = max(guide.get(cid, 0), score)
        pool = ((score, card) for card in cards if (score := _upgrade_score(card, guide)) is not None)
        _, best = max(pool, key=lambda row: row[0], default=(None, None))
        if best is None:
            if forced:
                return self._forced_enhance(cards)
            return Decision(Action(ActionKind.ENHANCE_CARD, dict(cancel=True)),
                            '没有值得强化的卡（核心 / S·A 都已强化或没认出；基础卡、非核心不强化）：取消，相談接着删卡',
                            'rule', 0.7, decider='enhance_card')
        priority = 'UPGRADE_ORDER' if best['card_id'] in UPGRADE_ORDER else '社区评级 / 卡牌价值'
        if guide is not None:
            priority = '流派和偶像卡强化优先级'
        return _enhance(best, f'强化 {_card_label(best)}（按 {priority}）', 0.9)

    @staticmethod
    def _forced_enhance(cards: list[dict]) -> Decision:
        from agent.production.state.knowledge import is_conflict

        from .deck_value import _is_basic, card_value, _card_label

        policy = active_flow()

        def key(card):
            cid = card['card_id']
            if policy:
                rank = policy.rank(cid)
                return rank is not None, not _is_basic(cid), rank or (), -card.get('index', 0)
            return not is_conflict(cid), not _is_basic(cid), card_value(cid), -card.get('index', 0)

        best = max(filter(_has_plus, cards), key=key, default=None)
        if best is None:
            return _mandatory_wait('必选强化页没有能强化的卡', '必选强化页（没有キャンセル）认出的卡都不能强化：等重新识别', '必选强化页没有可强化的卡')
        kind = '基础卡' if _is_basic(best['card_id']) else '非核心里价值最高的卡'
        if not key(best)[0]:
            kind = '冲突卡'
        return _enhance(best, f'必选强化页（P 道具触发，没有キャンセル）、核心都已强化：强化{kind} {_card_label(best)}', 0.7)

    def change_pick(self, state: GameState) -> Decision:
        from .deck_value import cull_key, card_value, _card_label
        from .cultivation_policy import active_deck

        incoming = state.page_fields.get('candidates') or []
        if not incoming:
            return Decision(Action.ui(ActionKind.WAIT, why='换卡候选未识别'), '换卡候选未识别', 'fallback', 0.1, decider='card_change')

        finals = (state.produce or {}).get('mode') == FINALS
        scored = []
        policy = active_deck()
        copies = (self._deck_counts(state)[0] or {}) if policy else {}
        for card in incoming:
            cid, upgrade = card.get('card_id'), card.get('upgrade') or 0
            if policy and policy.adaptive:
                rank = policy.rank(cid, copies.get(cid, 0)) or (-1,)
                tie = upgrade
            else:
                rank = (policy.preference(cid) if policy else 0, cull_key(cid, upgrade, finals=finals))
                tie = card_value(cid, upgrade)
            scored.append((rank, tie, -card.get('index', 0), card))
        scored.sort(key=lambda entry: entry[:3], reverse=True)
        _, value, _, best = scored[0]
        self.change_target = best.get('card_id')
        if policy and policy.adaptive:
            return Decision(Action(ActionKind.CHANGE_CARD, dict(stage=1, pick_index=best.get('index'))),
                            f'按流派优先级换入 {_card_label(best)}', 'rule', 0.8, decider='card_change')
        notes = '、'.join(f"#{c.get('index')} {_card_label(c)} {score:g}" for _, score, _, c in scored)
        action = Action(ActionKind.CHANGE_CARD, dict(stage=1, pick_index=best.get('index')))
        return Decision(action, f'换入 {_card_label(best)}（价值 {value:g}；{notes}）', 'rule', 0.8, decider='card_change')

    def change_remove(self, state: GameState) -> Decision:
        from . import deck_value as value

        cards = self._deck_dialog(state)
        if not cards:
            return _missing_cards(ActionKind.CHANGE_CARD, 'card_change', '换卡阶段 2 的牌组没读到：取消换卡，不盲换', 'read_card_dialog 没给 cards')
        missing = sum(c.get('card_id') is None for c in cards)
        warnings = [f'有 {missing} 格没认出，不会选它们'] if missing else []
        counts, _ = self._deck_counts(state)
        if counts is None and any(c.get('card_id') for c in cards):
            warnings.append('牌组没记账：保护卡（えいえいおー 等）所有副本都不换（对话框只显示一屏，张数不可信）')
        finals = (state.produce or {}).get('mode') == FINALS
        pool = self._cull(state, cards, 'change', counts=counts, finals=finals)
        if not pool:
            return Decision(Action(ActionKind.CHANGE_CARD, dict(cancel=True)), '牌组里只剩核心 / 保护卡 / 定制卡，取消换卡',
                            'rule', 0.7, warnings=warnings, decider='card_change')

        card = pool[0]
        cid = card['card_id']
        label = value._card_label(card)
        incoming, self.change_target = self.change_target, None
        target = dict(stage=2, remove_card_id=cid, remove_index=card.get('index'), remove_upgrade=card.get('upgrade'))
        action = Action(ActionKind.CHANGE_CARD, target)
        if 'flow_tier' in card:
            reason = f"换出{value.FLOW_CULL[card['flow_tier']]} {label}（按流派）"
        else:
            price = value.card_value(cid, card.get('upgrade') or 0)
            if incoming and (offered := value.card_value(incoming, 0)) <= price:
                warnings.append(f'换入的卡（{offered:g}）不比换出的 {label}（{price:g}）强；取消会绕回换卡页，只能换')
            tier = value.CULL_TIERS.get(value.cull_tier(cid), '')
            reason = f'换出{tier} {label}（价值 {price:g}；换 / 删同序，用户 2026-11-03；保护卡不换）'
        return Decision(action, reason, 'rule', 0.8, warnings=warnings, decider='card_change')
