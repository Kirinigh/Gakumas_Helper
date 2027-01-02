"""相談的单步选择与同次到店记账。

规则、数值和提示语依据 matto49/hiro-gakumas-hero df0d2ae9
src/hiro/brain/deciders.py L2567–3233，AGPL-3.0-or-later。
"""

import logging
from itertools import combinations

from agent.production.contracts import Action, Decision, Candidate, GameState, ActionKind
from agent.production.state.produce import FINALS, ProduceState

log = logging.getLogger(__name__)
_DELETE_ORDER = '眠気 > 非一次性不带再動 > 初始卡 > 不好用的牌'


def _end(reason, confidence, warning=None, source='rule'):
    return Decision(Action(ActionKind.SHOP_END), reason, source, confidence, warnings=[warning] if warning else [], decider='consult')


def _deck_rows(ps):
    return [dict(index=i, card_id=c.card_id, upgrade=c.upgrade, customized=c.customized) for i, c in enumerate(ps.deck)]


def _delete_kind(row):
    from .deck_value import FLOW_CULL, CULL_TIERS, cull_tier

    if 'flow_tier' in row:
        return FLOW_CULL[row['flow_tier']]
    return CULL_TIERS.get(cull_tier(row['card_id']), '')


def missing_core(cards, owned):
    """Rank only affordable, unpurchased rows. Ties retain the original shelf order."""
    from agent.production.state.knowledge import YARUKI_CARDS

    from .deck_value import _card_label, _card_priority
    from .cultivation_policy import active_deck

    policy = active_deck()
    if policy:
        eligible = [item for item in cards if policy.core(item.get('card_id'), item.get('card_id') in owned)]
        if eligible:
            best = max(eligible, key=lambda item: policy.rank(item['card_id']))
            return best, f'买流派核心卡 {_card_label(best)}'
        if policy.adaptive:
            return None

    for row in sorted(cards, key=lambda item: _card_priority(item.get('card_id')), reverse=True):
        card = row.get('card_id')
        info = YARUKI_CARDS.get(card)
        if info and info.get('must') and card not in owned:
            return row, f"买缺的核心卡 {info['name']}"


def _core_offer(shelf, owned, points):
    from .decision_common import _items, _affordable

    selection = missing_core([r for r in _items(shelf, 'card') if _affordable(r, points)], owned)
    if selection:
        row, label = selection
        return Action(ActionKind.SHOP_BUY, {'index': row['index']}), label, row['price']


def _changed(last, ps, shelf, services):
    """点数漏读时才检查格子、服务涨价或已落实的牌数变化。整架漏读不算格子消失。"""
    if last.get('index') is not None:
        item = next((row for row in shelf if row.get('index') == last['index']), None)
        if item is None:
            return bool(shelf)
        return item.get('purchased') or not (item.get('card_id') or item.get('drink_id'))
    service = last.get('service')
    if not service:
        return False
    price = (services.get(service) or {}).get('price')
    if price is not None and last.get('price_before') is not None and price > last['price_before']:
        return True
    return service == 'delete' and last.get('deck_size') is not None and bool(ps.deck) and len(ps.deck) < last['deck_size']


def _settle(visit, last, points, ps, shelf, services):
    """核销上一次动作。执行器可将 last 的标注改成对话框实际选中的牌。"""
    name = last.get('service')
    before = visit.get('p_seen')
    if before is not None and visit['entry_p'] is not None and visit['spent'] > 0:
        before = min(before, visit['entry_p'] - visit['spent'])
    failed = last.get('exec_failed') and not last.get('card_failed')
    cost = last['cost']
    if failed:
        paid = False
    elif points is not None and before is not None:
        cost = before - points
        paid = cost > 0
    else:
        paid = _changed(last, ps, shelf, services)

    if paid:
        if name:
            visit.setdefault('unconfirmed', {}).pop(name, None)
        visit['log'].append(f"{last['label']}（{cost}P）")
        if points is None or visit['entry_p'] is None:
            visit['spent'] += cost
    elif name and not last.get('card_failed'):
        if points is None and not failed:
            counts = visit.setdefault('unconfirmed', {})
            counts[name] = counts.get(name, 0) + 1
            if counts[name] < 2:
                return
        visit['no_target'].add(name)


class ConsultChoices:
    """每次只提出一项，执行、重读与已用服务屏蔽由商店宿主负责。"""

    def consult(self, state: GameState) -> Decision:
        from .decision_common import _is_hajime_nia

        shelf = state.page_fields.get('shelf') or []
        services = state.page_fields.get('services') or {}
        ps = self.produce_state(state)
        if not shelf and not services:
            return _end('相談货架未识别，不买直接离开', 0.3, '识别未提供 shelf：删眠気 / 强化 / 换饮料都没做')
        if ps is None:
            return _end('P 点等局面未识别，不买', 0.3, 'ProduceState 不全', 'fallback')
        if _is_hajime_nia(ps.mode):
            return self._hajime_nia_consult(state, ps, services)
        if ps.mode == FINALS:
            return self._finals_consult(state, ps, shelf, services)
        return self._selection_consult(state, ps, shelf, services)

    def _hajime_nia_consult(self, state: GameState, ps: ProduceState, services: dict) -> Decision:
        from agent.production.state.modes import NIA, family

        from . import flows, hajime_nia_rules
        from .deck_value import cull_pool, _card_label, _flow_delete_pool, qualify_consult_deletable
        from .decision_common import _affordable

        unknown = self.unknown_fields(state, ps)
        if 'deck' in unknown or not ps.deck:
            return _end('相談：牌组没识别，不删卡', 0.5, '牌组未识别：没有做删卡')
        offer = services.get('delete') or {}
        if 'delete' in self.consult_used or offer.get('used') or offer.get('exchanged'):
            return _end(f"相談：这次已经删过一张（每种服务一次相談只能用一次；{offer.get('price')}P 是下一次的价），结束", 0.8)
        points = (state.page_fields.get('produce_point') or 0) if 'produce_point' in unknown else ps.produce_point
        if not offer.get('available', True) or not _affordable(offer, points):
            return _end(f'相談：删卡用不了或 P 点不够（{points}P），不买', 0.6)

        cards = _deck_rows(ps)
        counts, _ = self._deck_counts(state)
        if flows.flow(ps.idol_card_id) in (None, 'yaruki'):
            pool = cull_pool(cards, 'delete', counts=counts)
            card = next((c for c in pool if qualify_consult_deletable(c['card_id'], c.get('upgrade') or 0)), None)
        else:
            card = next(iter(_flow_delete_pool(cards, ps.idol_card_id, ps.mode)), None)
        if not card:
            return _end('相談：牌组里没有该删的卡（トラブル / 可复用的非核心卡 / 冲突卡 / 基本卡都没有了），不买', 0.7)
        self.consult_used.add('delete')
        rule = 'nia.delete_order' if family(ps.mode) == NIA else 'hajime.consult_price'
        reason = f"相談删{_delete_kind(card)} {_card_label(card)}（{offer['price']}P；{hajime_nia_rules.cite(rule)}）"
        return Decision(Action(ActionKind.SHOP_BUY, {'service': 'delete', 'card_index': card['index']}), reason, 'rule', 0.8, decider='consult')

    def _consult_visit(self, state: GameState, ps: ProduceState, shelf: list, services: dict) -> dict:
        key = ps.mode, ps.step
        visit = getattr(self, '_consult_state', None)
        if visit is None or visit['key'] != key:
            visit = self._consult_state = dict(key=key, entry_p=None, spent=0, last=None, log=[], no_target=set(), svc_price={})
        if visit['entry_p'] is None:
            visit['entry_p'] = visit['p_seen'] = ps.produce_point

        source = state.sources.get('produce.produce_point')
        points = ps.produce_point if source is None or source.seq >= state.seq else None
        last, visit['last'] = visit.get('last'), None
        if last is not None:
            _settle(visit, last, points, ps, shelf, services)

        entry = visit['entry_p']
        if points is not None:
            visit['p_seen'] = points
            if entry is not None:
                visit['spent'] = max(0, entry - points)
        visit['p'] = points if entry is None else entry - visit['spent']
        return visit

    def _consult_free_slots(self, state: GameState, ps: ProduceState) -> int:
        held, capacity, full, _ = self._drink_holding(state, ps)
        return 0 if full or state.page_fields.get('drinks_full') else capacity - len(held or [])

    def _consult_can_reroll(self, state: GameState, ps: ProduceState, shelf: list, v: dict) -> bool:
        left = state.page_fields.get('rerolls_left')
        if not isinstance(left, int) or left <= 0:
            return False
        signature = sorted((row.get('index'), code) for row in shelf if (code := row.get('card_id') or row.get('drink_id')))
        attempts = v.setdefault('rerolls', [])
        if len(attempts) >= 3 or (attempts and signature == attempts[-1]):
            return False
        attempts.append(signature)
        return True

    def _guidance_reserve(self, ps: ProduceState, deck_known: bool) -> tuple[int, str]:
        from agent.production.state.knowledge import SELECTION_GUIDANCE_DAY, selection_p_income

        from .deck_choices import _guidance_plan, _customize_cost

        if ps.step >= SELECTION_GUIDANCE_DAY:
            return 0, '第 19 天之后没有特別指導'
        owned = {c.card_id: c for c in ps.deck} if deck_known else None
        plan = []
        # 必做项在前，同组仍按优先表次序。没读到牌组时按表预留，读到则跳过已有定制的牌。
        priority, levels = _guidance_plan(ps.mode, ps.idol_card_id)
        order = sorted(priority, key=lambda x: not levels.get(x[0], (1, False))[1])
        for code, name, keys, _ in order:
            if owned is not None and (code not in owned or getattr(owned[code], 'customized', False)):
                continue
            cost = _customize_cost(code, keys, levels.get(code, (1, False))[0])
            if cost:
                plan.append((name, cost))
                if len(plan) == 2:
                    break
        income = selection_p_income(ps.step)
        total = sum(price for _, price in plan)
        reserve = max(0, total - income)
        names = '、'.join(f'{name} {price}P' for name, price in plan) or '无'
        return reserve, f'第 19 天特別指導计划 {names}（{total}P），第 {ps.step + 1}–18 天预计进账 {income:+}P → 预留 {reserve}P'

    def _selection_consult(self, state: GameState, ps: ProduceState, shelf: list, services: dict) -> Decision:
        from agent.production.state.knowledge import YARUKI_CARDS, SELECTION_CONSULT_DAYS

        from .decision_common import _shop_candidates

        known = 'deck' not in self.unknown_fields(state, ps) and bool(ps.deck)
        visit = self._consult_visit(state, ps, shelf, services)
        points = visit['p']
        reserve, explanation = self._guidance_reserve(ps, known)
        budget = points - reserve
        final_visit = not any(day > ps.step for day in SELECTION_CONSULT_DAYS)
        spent = '、'.join(visit['log']) or '无'
        summary = f"P {points}（入场 {visit['entry_p']}，本次已花 {visit['spent']}：{spent}）；{explanation}；可花 {budget}P"
        if final_visit:
            summary += '；选拔③ 前最后一次相談'
        candidates = _shop_candidates(shelf, services, points, ActionKind.SHOP_BUY)
        warnings = [] if known else ['牌组未识别：强化 / 删卡在对话框里选']

        def decide(action, reason, confidence=0.8):
            return Decision(action, reason, 'rule', confidence, candidates, warnings=warnings, decider='consult')

        def go(action, label, cost, tier, **track):
            visit['last'] = dict(label=label, cost=cost, **track)
            return decide(action, f'【{tier}】{label}（{cost}P）。{summary}', 0.85)

        owned = {c.card_id for c in ps.deck} if known else set(self.picked_musts)
        offer = _core_offer(shelf, owned, points)
        if offer:
            return go(*offer, '第一档：补全核心卡', index=offer[0].args['index'])
        drink = self._consult_drinks(state, ps, shelf, points, budget, stage='selection', only_accident=False, go=go)
        if drink is not None:
            return drink

        missing = 0
        if known and not self._hif_other(state, ps):
            missing = sum(1 for code, info in YARUKI_CARDS.items() if info.get('must') and code not in owned)
        if budget >= 50 and (self._consult_free_slots(state, ps) > 0 or missing) and self._consult_can_reroll(state, ps, shelf, visit):
            why = f"【刷新】免费刷新（あと {state.page_fields.get('rerolls_left')} 回）：当前货架上没有值得买的饮料 / 核心卡了"
            if missing:
                why += f'，还缺 {missing} 张必拿卡'
            return decide(Action(ActionKind.REROLL, {'scope': 'consult'}), f'{why}。{summary}')

        for service in ('delete', 'upgrade'):
            row = services.get(service) or {}
            price = row.get('price')
            if price is None or price > budget or not row.get('available', True) or service in visit['no_target']:
                continue
            choice = self._selection_service(state, ps, known, service)
            if choice:
                action, label, tier = choice
                return go(action, label, price, tier, service=service, price_before=price)

        if final_visit:
            fill = self._consult_drinks(state, ps, shelf, budget, budget, stage='selection', only_accident=False, go=go, fill=True)
            if fill is not None:
                return fill
        tail = '；剩下的留给第 19 天特別指導' if reserve else ''
        return decide(Action(ActionKind.SHOP_END), f'预算内没有要做的了。{summary}{tail}')

    def _selection_service(self, state, ps, known, service):
        from .deck_value import _card_label, _upgrade_target, qualify_consult_deletable

        if service == 'upgrade':
            tier = '第二档：强化核心卡'
            if not known:
                return Action(ActionKind.SHOP_UPGRADE_CARD), '打开「強化」对话框强化核心卡（牌组未识别，在对话框里选）', tier
            target = _upgrade_target(ps)
            if target is None:
                return None
            index, name = target
            return Action(ActionKind.SHOP_UPGRADE_CARD, {'card_index': index}), f'强化核心卡 {name}', tier

        tier = f'删卡（{_DELETE_ORDER}）'
        if not known:
            self.consult_delete_lean = True
            return Action(ActionKind.SHOP_BUY, {'service': 'delete'}), f'打开「削除」对话框删卡（{_DELETE_ORDER}；牌组未识别，没有就取消）', tier
        counts, _ = self._deck_counts(state)
        pool = self._cull(state, _deck_rows(ps), 'delete', counts=counts)
        if pool and 'flow_tier' not in pool[0]:
            pool = [c for c in pool if qualify_consult_deletable(c['card_id'], c['upgrade'])]
        if pool:
            card = pool[0]
            action = Action(ActionKind.SHOP_BUY, {'service': 'delete', 'card_index': card['index']})
            return action, f'删{_delete_kind(card)} {_card_label(card)}', tier

    def _finals_consult(self, state, ps, shelf, services):
        from agent.production.state.knowledge import FINALS_DECK_TARGET

        from .deck_value import cull_tier, _card_label
        from .decision_common import _affordable, _shop_candidates

        points = ps.produce_point
        known = 'deck' not in self.unknown_fields(state, ps) and bool(ps.deck)
        candidates = _shop_candidates(shelf, services, points, ActionKind.SHOP_BUY)
        visit = self._consult_visit(state, ps, shelf, services)

        def choose(action, reason):
            warnings = [] if known else ['牌组未识别：没有做删卡 / 强化']
            return Decision(action, reason, 'rule', 0.8, candidates, warnings=warnings, decider='consult')

        service = services.get('delete') or {}
        cash = visit['p'] if visit['p'] is not None else points
        pool = []
        if known and service.get('available', True) and _affordable(service, cash) and 'delete' not in visit['no_target']:
            counts, size = self._deck_counts(state)
            pool = self._cull(state, _deck_rows(ps), 'delete', counts=counts, finals=True, deck_size=size)
        # 先删トラブル，再补核心牌，随后才是其他删牌目标。
        tier = None
        if pool:
            card = pool[0]
            tier = card['flow_tier'] if 'flow_tier' in card else cull_tier(card['card_id'])
        if tier != 0:
            core = _core_offer(shelf, {c.card_id for c in ps.deck}, points)
            if core:
                action, label, price = core
                return choose(action, f'{label}（{price}P）')
        if pool:
            name = _card_label(card)
            cost = service['price']
            visit['last'] = dict(label=f'删 {name}', cost=cost, service='delete', price_before=cost, deck_size=len(ps.deck))
            detail = ''
            if 'flow_tier' not in card and tier >= 3:
                detail = f'；本战牌组 {len(ps.deck)} 张 > {FINALS_DECK_TARGET}，按模拟删除收益（A5）'
            action = Action(ActionKind.SHOP_BUY, {'service': 'delete', 'card_index': card['index']})
            return choose(action, f'删{_delete_kind(card)} {name}（{cost}P；换 / 删同序，用户 2026-11-03{detail}）')

        drink = self._finals_consult_drinks(state, ps, shelf, points)
        if drink is not None:
            return drink
        why = getattr(self, '_finals_drink_why', '')
        if self._consult_free_slots(state, ps) > 0 and points >= 50 and self._consult_can_reroll(state, ps, shelf, visit):
            left = state.page_fields.get('rerolls_left')
            reason = f'【刷新】本战相談免费刷新（あと {left} 回）：当前货架按价值没有值得买的饮料（{why}），刷新再估一次'
            return choose(Action(ActionKind.REROLL, {'scope': 'consult'}), reason)
        reason = f'本战相談给轮间留 P 点（{points}P）：轮间卡便宜，补卡、R2 饮料、回体力都要用钱 [もなみ][もりし]'
        return choose(Action(ActionKind.SHOP_END), reason + (f'；{why}' if why else ''))

    def _consult_drinks(self, state: GameState, ps: ProduceState, shelf: list, p: int, budget: int, *, stage: str,
                        only_accident: bool, go=None, fill: bool = False) -> Decision | None:
        from agent.production.state.context import drink_name

        from . import drinks
        from .decision_common import _items, _affordable

        held, capacity, full, warnings = self._drink_holding(state, ps)
        current = [row.get('drink_id') for row in held or []]
        if full or state.page_fields.get('drinks_full') or len(current) >= capacity:
            return None
        trouble = drinks.accident(current, stage, capacity)
        if only_accident and not trouble:
            return None

        limit = p if trouble else budget
        options = [drinks.Option('none', '不买', current, Action(ActionKind.SHOP_END))]
        for row in _items(shelf, 'drink'):
            code = row.get('drink_id')
            if not code or not _affordable(row, limit):
                continue
            index = row['index']
            action = Action(ActionKind.SHOP_BUY, {'index': index})
            label = f"买 {row.get('name') or drink_name(code)}"
            options.append(drinks.Option(f'drink{index}', label, [*current, code], action, row['price'], {'index': index}))
        if len(options) == 1:
            return None
        context = self._drink_sim_context(ps, stage, state=state)
        result = drinks.choose(options, stage, capacity, sim_context=context, where='CONSULT', **self._drink_flow(ps))
        pick = result['pick']
        if pick.key == 'none' or (fill and drinks.tag(pick.drinks, stage, result.get('buff'))[-1][0] > 3):
            return None

        sub = self._drink_decision(result, options, stage, 'consult', warnings, state)
        if go is None:
            sub.reason = f"【本战相談·饮料事故：{'、'.join(trouble)}】{sub.reason}（もなみ：事故时才在这里买，价格和轮间一样）"
            return sub
        tier = '最后一次相談收尾：空栏补饮料' if fill else '第一档：补全饮料'
        if trouble:
            tier = f"第一档：补全饮料（事故：{'、'.join(trouble)}）"
        chosen = go(pick.action, pick.label, pick.cost, tier, index=pick.extra['index'])
        chosen.reason += f'；{sub.reason}'
        chosen.candidates = chosen.candidates + sub.candidates
        chosen.warnings = chosen.warnings + sub.warnings
        chosen.source = sub.source
        return chosen

    def _finals_consult_drinks(self, state: GameState, ps: ProduceState, shelf: list, p: int) -> Decision | None:
        from .decision_common import _items, _affordable

        self._finals_drink_why = ''
        stock = _items(shelf, 'drink')
        key = ps.mode, ps.step, tuple(sorted((row.get('index'), row.get('drink_id')) for row in stock))
        plan = getattr(self, '_finals_drink_plan', None)
        # 买掉的格子可能从识别中消失。只要是同一批货，继续既定组合，逐瓶核对可用性和余款。
        if plan is None or plan['key'][:2] != key[:2] or not set(key[2]).issubset(plan['key'][2]):
            held, capacity, full, warn = self._drink_holding(state, ps)
            current = [item.get('drink_id') for item in held or []]
            free = 0 if full or state.page_fields.get('drinks_full') else capacity - len(current)
            items = [row for row in stock if row.get('drink_id') and _affordable(row, p)]
            if free <= 0 or not items:
                why = '饮料栏满（相談里换不了）' if free <= 0 else '货架没有买得起的饮料'
                plan = dict(key=key, buy=[], reason='', source='rule', cands=[], warnings=[], why_end=why)
            else:
                options = _combinations(current, items, free, p)
                deck_size = len(ps.deck) if ps.deck else None
                context = self._drink_sim_context(ps, 'r1', state=state)
                plan = _value_plan(key, options, capacity, p, deck_size, warn, context)
            self._finals_drink_plan = plan
        for index in plan['buy']:
            item = next((row for row in shelf if row.get('index') == index), None)
            if item and item.get('drink_id') and _affordable(item, p):
                action = Action(ActionKind.SHOP_BUY, {'index': index})
                return Decision(action, plan['reason'], plan['source'], 0.8, plan['cands'], warnings=plan['warnings'], decider='consult')
        self._finals_drink_why = plan['why_end']
        return None


def _combinations(current, items, free, points):
    from agent.production.state.context import drink_name

    from .drinks import Option

    options = [Option('none', '不买（留 P 给轮间）', current, extra={'buy': []})]
    for size in range(1, min(free, len(items)) + 1):
        for group in combinations(items, size):
            cost = sum(row['price'] for row in group)
            if cost > points:
                continue
            indices = [row['index'] for row in group]
            names = '、'.join(row.get('name') or drink_name(row['drink_id']) for row in group)
            after = current + [row['drink_id'] for row in group]
            options.append(Option('buy' + '-'.join(map(str, indices)), '买 ' + names, after, cost=cost, extra={'buy': indices}))
    return options


def _value_plan(key, options, capacity, points, deck_size, warn, context):
    """只给不占用轮间高价值点数、且新买每瓶均为 0–1 档的组合规则优先权。"""
    from agent.production.state.knowledge import FINALS_P_VALUE, interval_p_value

    from . import drinks

    available = points + FINALS_P_VALUE['r1_reward']
    saved = interval_p_value(available, deck_size)
    loss = {o.key: saved - interval_p_value(available - o.cost, deck_size) for o in options}
    count = len(options[0].drinks)
    allowed = [options[0]]
    for option in options[1:]:
        tags = drinks.tag(option.drinks, 'r1')[count:]
        if all(tier <= 1 for tier, _, _ in tags) and loss[option.key] <= FINALS_P_VALUE['low'] * option.cost + 1e-6:
            allowed.append(option)
    default = min(allowed, key=lambda o: (drinks.holding_key(o.drinks, 'r1', capacity), o.cost))
    rows = {
        o.key: {
            '选项': o.label, '持有': drinks.describe(o.drinks, 'r1'), '花 P': o.cost, '剩 P': points - o.cost,
            '留 P 损失（R2 分）': round(loss[o.key]), '社区默认': '是' if o is default else ('可选' if o in allowed else '否'),
        } for o in options
    }
    pick, warnings = default, list(warn)
    why = f'社区默认（もなみ先验 + 不挤占轮间需要量）：{default.label}'
    if drinks.SIM and context is not None:
        try:
            pick, why = _compare_r1(options, default, capacity, context, rows, loss, warnings, why)
        except Exception as exc:
            log.warning('本战相談饮料估值失败，按社区默认：%s', exc)
            why += f'；模拟失败（{exc}），按社区默认'
    candidates = []
    for option in options:
        row = rows[option.key]
        buy = option.extra['buy']
        action = Action(ActionKind.SHOP_BUY, {'index': buy[0]}) if buy else Action(ActionKind.SHOP_END)
        candidates.append(Candidate(action, preview=row, expected=row.get('总价值（R2 分）'), note=option.label))
    reason = f"【本战相談·饮料按价值】{why}；之后持有：{drinks.describe(pick.drinks, 'r1')}，剩 {points - pick.cost}P"
    return dict(key=key, buy=pick.extra['buy'], reason=reason, source='rule' if pick is default else 'sim',
                cands=candidates, warnings=warnings, why_end=why)


def _r1_trials(context, trials):
    from agent.production.sim import interval, resource

    from . import drinks

    settings = dict(context)
    settings.pop('exam')
    base, notes = resource.setup_for('r1', drinks=trials[0].drinks, **settings)
    setups = [base] + [interval._with(base, drinks=o.drinks) for o in trials[1:]]
    results = resource.adaptive_eval(setups, threshold=drinks.OVERRIDE_SE, workers=4)
    return results, notes, resource.POLICY


def _compare_r1(options, default, capacity, context, rows, loss, warnings, why):
    """按同一批开局比较，不买为基准。超过误差阈值时才偏离规则。"""
    from . import drinks

    ranked = sorted(options[1:], key=lambda o: drinks.holding_key(o.drinks, 'r1', capacity))
    trials = [options[0], *ranked[:drinks.MAX_SIM_OPTIONS]]
    results, notes, policy = _r1_trials(context, trials)
    values = {}
    for option, score in zip(trials, results):
        net = 1.2 * score['gain'] - loss[option.key]
        values[option.key] = net, 1.2 * score['gain_se']
        rows[option.key].update({
            'R1 期望': score['mean'], 'R1 比不买': f"{score['gain']:+,} ± {score['gain_se']:,}", '总价值（R2 分）': round(net)
        })
    best = max(trials, key=lambda option: values[option.key][0])
    value, error = values[best.key]
    baseline, ref_error = values.get(default.key, (0.0, 0.0))
    gain, se = value - baseline, (error ** 2 + ref_error ** 2) ** 0.5
    n = results[0]['n']
    details = ('；' + '、'.join(notes)) if notes else ''
    tail = f'（模拟 {policy} 续打 R1 {n} 局配对（自适应），价值 = 1.2 × R1 增益 − 留 P 损失{details}）'
    delta = f'{gain:+,.0f} ± {se:,.0f}'
    if best is default or gain <= drinks.OVERRIDE_SE * max(se, 1):
        return default, f'{why}；模拟里最好的是 {best.label}（比默认 {delta}），不到 {drinks.OVERRIDE_SE:g} 个标准误，按默认{tail}'

    drinks.log_deviation(dict(where='CONSULT(本战)', stage='r1', rule=default.label, pick=best.label, gain=round(gain),
                              gain_se=round(se), cross_tier=True, policy=policy, seeds=n, notes=notes))
    warnings.append(f'community_deviation：{default.label} → {best.label}（{delta}）')
    return best, f'偏离社区默认：{best.label} 比 {default.label} 价值高 {delta}（> {drinks.OVERRIDE_SE:g} 个标准误）{tail}'
