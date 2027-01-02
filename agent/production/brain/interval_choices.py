"""HIF 两轮之间的货架决策。执行层只消费当次返回的一个动作。

策略、字段、诊断及局部表达式源自 matto49/hiro-gakumas-hero
df0d2ae9 src/hiro/brain/deciders.py L3731–4452 (AGPL-3.0-or-later)。
"""

import logging
from collections import Counter
from dataclasses import MISSING, fields, replace

from agent.production.contracts import Action, Decision, Candidate, GameState, ActionKind
from agent.production.state.produce import FINALS, ProduceState

from . import cultivation_policy

_log = logging.getLogger(__name__)


def _header(state):
    page = state.page_fields
    maximum = page.get('max_stamina') or (state.produce or {}).get('max_stamina')
    return page.get('stamina'), maximum, page.get('produce_point')


def _stock(items):
    for kind in ('card', 'drink'):
        for row in items.get(kind + 's') or ():
            yield dict(row, kind=kind)


def _shelf_key(row):
    return row.get('index'), row.get('card_id') or row.get('drink_id')


def _recover():
    return Action(ActionKind.INTERVAL_BUY, {'service': 'recover'})


def _buy(row):
    return Action(ActionKind.INTERVAL_BUY, {'index': row['index']})


def _refresh():
    return Action(ActionKind.REROLL, {'scope': 'interval'})


def _paid(cache, key, points):
    before = cache['tried'].get(key)
    return before is not None and points < before


def _purchase(cache, ledger, key, row, points):
    if cache is not None:
        cache['tried'][key] = points
    drink = row.get('drink_id')
    ledger['pending'] = dict(kind='drink' if drink else 'card', id=drink or (row.get('card_id'), row.get('upgrade') or 0), p=points)
    return _buy(row)


def _start_refresh(cache, ledger, shelf, points, number):
    cache.update(rerolling=True, rerolls=number + 1, reroll_pending=dict(p=points, shelf=sorted(shelf)))
    ledger['rerolls'] = ledger.get('rerolls', 0) + 1
    return _refresh()


def _first_fill(cards, deck):
    from ..sim import interval as iv

    by_id = {}
    for card in cards:
        by_id.setdefault(card['card_id'], card)
    order = iv.fill_order([row['card_id'] for row in cards], deck)
    return next((by_id[cid] for cid, _ in order if cid in by_id), None)


def _deck_with_purchases(ledger):
    from ..sim import interval as iv

    return [tuple(card) for src in (iv.CONTEXT.get('deck') or (), ledger['cards']) for card in src]


def _preview(row):
    fields = {'组合': row['labels'], 'P': row['cost'], 'R2 期望分': row['mean'], '比不买': f"{row['gain']:+,} ± {row['gain_se']:,}"}
    return Candidate(Action(ActionKind.INTERVAL_END), preview=fields, expected=row['mean'])


def _plan_summary(res):
    source = '偏离社区默认，用模拟方案' if res.get('deviation') else '社区默认方案'
    return (f"{source}：{'、'.join(res['labels']) or '不买'}，比不买 {res['gain']:+,} ± {res['gain_se']:,}"
            f"（{res['cost']}P；模拟 R2 {res['policy']} {len(res['seeds'])} 个种子配对，{res['seconds']}s）。"
            + '；'.join(res.get('rule_notes') or []))


def _plan_warnings(cache):
    warnings = []
    if dev := cache['res'].get('deviation'):
        from .drinks import log_deviation

        if not cache.get('logged'):
            log_deviation(dict(dev, kind_detail='interval'))
            cache['logged'] = True
        warnings.append(f"community_deviation：{'、'.join(dev['rule']) or '不买'} → {'、'.join(dev['pick']) or '不买'}"
                        f"（{dev['gain']:+,} ± {dev['gain_se']:,}）")
        if dev.get('has_hp'):
            warnings.append('community_deviation 含体力档：社区续打对体力的估值偏高（第十七局专家核对只是噪声），请复核')
    return warnings


class IntervalChoices:
    """与培育决策器共享 profile、main_attr 和 unknown_fields。"""

    INTERVAL_SIM = True
    INTERVAL_REROLL = True
    INTERVAL_DRINK_STEP = True

    def interval(self, state: GameState) -> Decision:
        items = state.page_fields.get('interval')
        if not items:
            return self._interval_without_shelf(state)
        ps, unknown = self._interval_state(state)
        if ps is None:
            return Decision(Action(ActionKind.INTERVAL_END), '本页页头的体力 / P 点没读到，不买', 'fallback', 0.2,
                            warnings=['轮间页头 stamina / produce_point 未识别（ProduceState 里的是 R1 之前的旧值，不能用）'],
                            decider='interval')
        choice = self._interval_by_sim(state, ps, unknown, items)
        return choice if choice is not None else self._interval_rule(state, ps, unknown, items)

    def _interval_state(self, state: GameState) -> tuple[ProduceState | None, set[str]]:
        hp, maximum, points = _header(state)
        if hp is None or points is None or not maximum:
            return None, set()
        data = {k: v for k, v in (state.produce or {}).items() if v is not None}
        data.update(stamina=hp, max_stamina=maximum, produce_point=points)
        # 首轮前的饮料和填充的默认值都不能当作本次观测。
        unknown = {f.name for f in fields(ProduceState)} - data.keys() | {'drinks'}
        defaults = dict(idol_card_id=self.profile.idol_id if self.profile else '', mode=FINALS, step=8, params={}, growth_permil={}, star=0)
        for f in fields(ProduceState):
            if f.name == 'star' or (f.default is MISSING and f.default_factory is MISSING):
                data.setdefault(f.name, defaults.get(f.name))
        if self.main_attr and not data.get('main_attr'):
            data['main_attr'] = self.main_attr
        return replace(state, produce=data).produce_state(), unknown

    def _interval_without_shelf(self, state: GameState) -> Decision:
        from .hif_rules import interval_recover_price

        hp, maximum, points = _header(state)
        warnings = ['货架未识别：没有补卡 / 买饮料 / 用ワッペン（社区：轮间卡便宜，用来用完ワッペン、补卡）']

        def decide(action, reason, confidence):
            return Decision(action, reason, 'rule', confidence, warnings=warnings, decider='interval')

        if hp is None or points is None or not maximum:
            warnings.append('没有回复体力（社区：R1 消耗的体力只能在轮间回复）')
            return decide(Action(ActionKind.INTERVAL_END), f'轮间货架未识别，体力 / P 点也没读到（体力 {hp}，P {points}），直接结束', 0.2)
        known = getattr(self, 'interval_target_hp', None)
        goal = min(known, maximum) if known else maximum
        if known and hp >= goal:
            return decide(Action.ui(ActionKind.WAIT, why='货架未识别'), f'货架未识别；体力 {hp}/{maximum} 已到决策定的目标 {goal}，重新观测', 0.5)
        if hp < goal and points >= interval_recover_price(1):
            self.interval_target_hp = goal
            cost = interval_recover_price(goal - hp)
            return decide(_recover(), f'货架未识别，先回体力：{hp}/{maximum}，回到 {goal} 要 {cost}P、现有 {points}P'
                          '（R1 消耗的体力只能在轮间回复，R2 开局不会自动回）', 0.7)
        why = '体力已满' if hp >= maximum else f'P 点 {points} 不够回复（每 2 体力 10P）'
        return decide(Action(ActionKind.INTERVAL_END), f'货架未识别；{why}（体力 {hp}/{maximum}，P {points}），结束轮间', 0.6)

    def _interval_recovery(self, ps: ProduceState, rate):
        from ..sim import interval as iv
        from .deciders import _sim_ready
        from .hif_rules import interval_recover_price
        from ..state.knowledge import interval_hp_target

        hp, maximum = ps.stamina, ps.max_stamina
        target = interval_hp_target(self.profile.idol_id if self.profile else None, maximum)
        if _sim_ready():
            target = iv.value_hp_target(maximum, target)
        if cultivation_policy.recover_first(iv.INTERVAL_RECOVER_FIRST) and hp < iv.recover_target(maximum):
            target = max(target, iv.recover_target(maximum))
        missing = max(target - hp, 0)
        return target, rate * ((missing + 1) // 2) if rate else interval_recover_price(missing)

    def _interval_rule(self, state: GameState, ps: ProduceState, unknown: set, items: dict) -> Decision:
        from . import drinks
        from ..sim import interval as iv
        from .deck_value import _card_label, _upgrade_target
        from .consult_choices import missing_core
        from .decision_common import _items, _affordable, _shop_candidates
        from ..state.finals_context import CONTEXT

        hp, maximum, p = ps.stamina, ps.max_stamina, ps.produce_point
        shelf = list(_stock(items))
        recover, upgrade = (items.get(k) or {} for k in ('recover', 'upgrade'))
        rate = recover.get('price_per_2hp')
        target, need = self._interval_recovery(ps, rate)
        self.interval_target_hp = target
        candidates = _shop_candidates(shelf, dict(recover=recover, upgrade=upgrade), p, ActionKind.INTERVAL_BUY)

        def done(action, reason):
            return Decision(action, reason, 'rule', 0.8, candidates, decider='interval')

        budget = p - need
        can_heal = hp < target and recover.get('available', True) and p >= (rate or 10)
        if can_heal and cultivation_policy.recover_first(False):
            return done(_recover(), f'优先回体力到 {target}（{hp}/{maximum}）')
        if can_heal and not any(_affordable(row, budget) for row in shelf):
            return done(_recover(), f'体力 {hp}/{maximum}，回到目标 {target} 要 {need}P、现有 {p}P：P 点不够兼顾时先回体力（R1 消耗只能在轮间回复）')

        if 'drinks' in unknown or len(ps.drinks) < ps.drink_capacity:
            held = [] if 'drinks' in unknown else list(ps.drinks)
            current = drinks.holding_key(held, 'r2', ps.drink_capacity)
            best = None
            for row in _items(shelf, 'drink'):
                if row.get('drink_id') and _affordable(row, budget):
                    score = drinks.holding_key(held + [row['drink_id']], 'r2', ps.drink_capacity)
                    if score < current:
                        best, current = row, score
            if reason := self._interval_refresh_why(items, shelf, budget):
                return done(_refresh(), reason)
            if best is not None:
                after = drinks.describe(held + [best['drink_id']], 'r2')
                return done(_buy(best), f"买 R2 饮料（{best['price']}P，留足回体力的 {need}P）：买完持有 {after}（社区默认：两瓶爆发 + 两瓶抽牌）")

        observed = bool(ps.deck) and 'deck' not in unknown
        deck = [(c.card_id, c.upgrade) for c in ps.deck] if observed else list(map(tuple, CONTEXT.get('deck') or []))
        if deck:
            owned = {card[0] for card in deck}
            available = [row for row in _items(shelf, 'card') if row.get('card_id') and _affordable(row, budget)]
            if selected := missing_core(available, owned):
                row, label = selected
                return done(_buy(row), f"{label}（{row['price']}P）")
            if cultivation_policy.fill_enabled(iv.INTERVAL_FILL_22) and len(deck) < iv.OUENBOU_SIZE:
                if row := _first_fill(available, deck):
                    return done(_buy(row), f"补到 22 张：买 {_card_label(row)}（{row['price']}P；牌组 {len(deck)} 张，不拿冲突卡）")
        if observed and upgrade.get('available', True) and _affordable(upgrade, budget):
            if selected := _upgrade_target(ps):
                # The ledger index is not a screen cell. Use the same scrollable
                # identity lookup as the simulator's interval upgrade.
                return done(Action(ActionKind.INTERVAL_UPGRADE_CARD, {'card_id': ps.deck[selected[0]].card_id}),
                            f"强化核心卡 {selected[1]}（{upgrade['price']}P）")
        if can_heal:
            return done(_recover(), f'回体力到目标 {target}（{hp}/{maximum}）')
        return done(Action(ActionKind.INTERVAL_END), f'没有要买的（剩 {p}P，体力 {hp}/{maximum}，目标 {target}）')

    def _interval_refresh_why(self, items: dict, shelf: list, budget: int) -> str | None:
        from .drinks import tag
        from .decision_common import INTERVAL_REFRESH_MAX, INTERVAL_DRINK_RESERVE, _items

        service = items.get('refresh') or {}
        price = service.get('price')
        if service.get('available') is False or price is None or budget - price < INTERVAL_DRINK_RESERVE:
            return None
        rows = _items(shelf, 'drink')
        if not rows or any(row.get('purchased') for row in items.get('drinks') or ()):
            return None
        if any(not row.get('drink_id') or tag([row['drink_id']], 'r2')[0][0] == 0 for row in rows):
            return None
        history = getattr(self, '_interval_rerolls', None)
        if history is None or budget > history['budget_hint']:
            self._interval_rerolls = history = dict(sigs=[], budget_hint=budget)
        history['budget_hint'] = budget
        signatures = history['sigs']
        signature = tuple(sorted(map(_shelf_key, shelf)))
        if len(signatures) >= INTERVAL_REFRESH_MAX or signatures[-1:] == [signature]:
            return None
        signatures.append(signature)
        names = '、'.join(row.get('name') or row['drink_id'] for row in rows)
        return (f'【刷新】轮间货架饮料（{names}）没有复制 / 爆发（R2 优先档），刷新找一次（{price}P，第 {len(signatures)} 次，'
                f'最多 {INTERVAL_REFRESH_MAX} 次；刷完还剩 {budget - price}P）')

    def _interval_ledger_for(self, ps: ProduceState, p: int) -> dict:
        from ..sim import interval as iv

        key = (ps.mode, ps.step)
        ledger = getattr(self, '_interval_ledger', None)
        if ledger is None:
            saved = iv.load_interval_cache() or {}
            if (saved.get('ledger') or {}).get('key') == key:
                ledger = saved['ledger']
                if (saved.get('plan') or {}).get('visit') == key:
                    self._interval_plan = saved['plan']
                _log.info('轮间：读回落盘的账本 / 方案（%s）', key)
        if ledger is None or ledger['key'] != key:
            ledger = dict(key=key, cards=[], drinks=[], upgraded=[], rerolls=0)
        self._interval_ledger = ledger
        pending, ledger['pending'] = ledger.get('pending'), None
        if pending is not None and p < pending['p']:
            bucket = {'card': 'cards', 'drink': 'drinks', 'upgrade': 'upgraded'}[pending['kind']]
            ledger[bucket].append(pending['id'])
        return ledger

    def _interval_held(self, state: GameState, ps: ProduceState) -> list:
        from ..sim import interval as iv

        page = None if 'drinks' in self.unknown_fields(state, ps) else list(filter(None, ps.drinks))
        source = (state.sources or {}).get('produce.drinks')
        seq = source.get('seq') if isinstance(source, dict) else getattr(source, 'seq', None)
        status = (state.field_status or {}).get('produce.drinks')
        saved = iv.CONTEXT.get('drinks')
        prior = None if saved is None else list(filter(None, saved))
        self._interval_held_warn = None
        if page is not None and status in ('observed', 'verified') and seq is not None and state.seq == seq:
            # 只有当前帧才含轮间成交的瓶子，按数量扣除，不能把同款全部删掉。
            for drink in (getattr(self, '_interval_ledger', None) or {}).get('drinks') or ():
                if drink in page:
                    page.remove(drink)
            if prior is not None and Counter(page) != Counter(prior):
                self._interval_held_warn = f'轮间持有：画面 {page} 和 R1 结束剩余 {prior} 不一致，按画面'
            return page
        if prior is None:
            return page or []
        if page and Counter(page) != Counter(prior):
            self._interval_held_warn = f'轮间持有：produce.drinks {page}（未在本帧读到）和 R1 结束剩余 {prior} 不一致，按 R1 结束剩余'
        return prior

    @staticmethod
    def _gains_setup(ps: ProduceState, holding: list, res: dict):
        from ..sim import interval as iv

        deck = list(map(tuple, iv.CONTEXT.get('deck') or []))
        rates = {key: value for key, value in (iv.CONTEXT.get('permil') or {}).items() if value}
        if not (deck and rates):
            return None
        minimum = min(rates.values())
        for attr in ('Vo', 'Da', 'Vi'):
            rates.setdefault(attr, minimum)
        return iv.R2Setup(deck=deck, drinks=list(holding), hp=max(ps.stamina, res.get('target_hp') or ps.stamina),
                          max_hp=ps.max_stamina, permil=rates)

    def _interval_prefetch_gains(self, state: GameState, ps: ProduceState, items: dict, res: dict) -> None:
        from ..sim import interval as iv

        try:
            held = self._interval_held(state, ps) + list(self._interval_ledger['drinks'])
            slots = {r['index']: r.get('drink_id') for r in items.get('drinks') or ()}
            held.extend(slots[k] for k in res.get('buy') or () if slots.get(k))
            setup = self._gains_setup(ps, held, res)
            if setup is not None and len(setup.drinks) < ps.drink_capacity and (items.get('refresh') or {}).get('available') is not False:
                iv.start_gains(setup)
        except Exception as exc:
            _log.debug('增益表预取失败：%s', exc)

    def _interval_ask(self, state: GameState, cache: dict) -> None:
        """本机没有外部裁决器。两方案的增益差在噪声内时保留分层规划原选项。"""
        result = cache['res']
        if result.get('unsure') and result.get('alt'):
            _log.debug('轮间第 %s 帧沿用默认方案，%s', state.seq, result['unsure'])

    def _interval_prepare(self, state, ps, unknown, items, ledger):
        from ..sim import interval as iv
        from ..state.knowledge import interval_hp_target

        visible = {_shelf_key(row) for row in _stock(items) if not row.get('purchased') and (row.get('card_id') or row.get('drink_id'))}
        plan = getattr(self, '_interval_plan', None)
        strategy = cultivation_policy.current()
        preferences = strategy.describe() if strategy else None
        receipts = {}
        if plan is not None and plan.get('visit') == ledger['key']:
            if plan.get('rerolling'):
                plan['shelf'] = visible
            if visible <= plan['shelf']:
                if plan.get('preferences') == preferences:
                    return plan
                # Switching strategy invalidates estimates, never the purchase or refresh history.
                for key in ('tried', 'rerolls', 'reroll_pending', 'reroll_failed', 'rerolling'):
                    if key in plan:
                        receipts[key] = plan[key]
        self._interval_plan = None
        target = interval_hp_target(self.profile.idol_id if self.profile else None, ps.max_stamina)
        goal = iv.value_hp_target(ps.max_stamina, target)
        try:
            result = iv.plan_tiered(items, hp=ps.stamina, max_hp=ps.max_stamina, p=ps.produce_point, target_hp=goal,
                                    star=None if 'star' in unknown else ps.star, drink_capacity=ps.drink_capacity,
                                    wappen_left=None if 'wappen_left' in unknown else ps.wappen_left, extra_drinks=ledger['drinks'],
                                    extra_cards=ledger['cards'], upgraded=ledger['upgraded'])
        except Exception as exc:
            _log.warning('轮间模拟失败，改用兜底规则（%s: %s）', type(exc).__name__, exc)
            return None
        if result is None:
            return None
        plan = self._interval_plan = dict(visit=ledger['key'], res=result, shelf=visible, tried={}, preferences=preferences,
                                          replanned=any(ledger[k] for k in ('cards', 'drinks', 'upgraded'))) | receipts
        self._interval_ask(state, plan)
        self._interval_prefetch_gains(state, ps, items, result)
        iv.save_interval_cache(dict(plan=plan, ledger=ledger))
        return plan

    def _interval_by_sim(self, state: GameState, ps: ProduceState, unknown: set, items: dict) -> Decision | None:
        from .deciders import _sim_ready
        from .decision_common import _affordable

        if not self.INTERVAL_SIM or not _sim_ready():
            return None
        from ..sim import interval as iv
        from .deck_value import _card_label
        from .drink_choices import _drink_tier

        hp, maximum, p = ps.stamina, ps.max_stamina, ps.produce_point
        ledger = self._interval_ledger_for(ps, p)
        cache = self._interval_prepare(state, ps, unknown, items, ledger)
        if cache is None:
            return None
        res = cache['res']
        previews = [_preview(row) for row in res['rows'][:12]]
        if not res.get('significant', True):
            decision = self._interval_rule(state, ps, unknown, items)
            top = '；'.join(f"{'、'.join(r['labels'])} {r['gain']:+,}±{r['gain_se']:,}" for r in res['rows'][:5])
            decision.reason += f"（模拟 R2 {len(res['seeds'])} 个种子配对：没有选项显著好过不买，按规则。前几名：{top}）"
            decision.candidates = decision.candidates + previews
            return decision

        summary = _plan_summary(res)
        notes = _plan_warnings(cache)

        def done(action, reason):
            iv.save_interval_cache(dict(plan=cache, ledger=ledger))
            held_warn = getattr(self, '_interval_held_warn', None)
            warnings = [held_warn, *notes] if held_warn else notes
            return Decision(action, f'{reason}；{summary}', 'sim' if res.get('deviation') else 'rule', 0.8, previews,
                            warnings=warnings, decider='interval')

        self.interval_target_hp = res['target_hp']
        heal = items.get('recover') or {}
        if hp < self.interval_target_hp and heal.get('available', True) and p >= (heal.get('price_per_2hp') or 10):
            return done(_recover(), f'回体力 {hp} → 目标 {self.interval_target_hp}/{maximum}')

        shelf = {row['index']: row for row in _stock(items)}
        step_ready = (self.INTERVAL_DRINK_STEP and self.INTERVAL_REROLL and (items.get('refresh') or {}).get('available') is not False
                      and self._gains_setup(ps, self._interval_held(state, ps), res) is not None)

        def buy_planned(by_step, note=''):
            # 刷新后格号会被新商品复用。只在原货架按计划的下标买。
            if cache.get('rerolling'):
                return None
            for index in res['buy']:
                row = shelf.get(index)
                if row is None or _paid(cache, index, p) or not _affordable(row, p):
                    continue
                if self.INTERVAL_DRINK_STEP and row.get('drink_id') and (by_step or _drink_tier(row['drink_id']) >= 3):
                    continue
                return done(_purchase(cache, ledger, index, row, p), f"买 {row.get('name')}（{row.get('price')}P）{note}")
            return None

        if choice := buy_planned(step_ready):
            return choice
        if choice := self._interval_reroll(state, ps, items, cache, res, done):
            return choice
        if step_ready and cache.get('reroll_failed') and 'gains' not in cache:
            if choice := buy_planned(False, '（刷新估值失败，按方案买）'):
                return choice

        upgrade = items.get('upgrade') or {}
        cid = res.get('upgrade')
        if (cid and cid not in ledger['upgraded'] and 'upgrade' not in cache['tried'] and upgrade.get('available', True)
                and (upgrade.get('left') is None or upgrade['left'] > 0) and _affordable(upgrade, p)):
            cache['tried']['upgrade'] = p
            ledger['pending'] = dict(kind='upgrade', id=cid, p=p)
            label = _card_label(dict(card_id=cid))
            return done(Action(ActionKind.INTERVAL_UPGRADE_CARD, dict(card_id=cid)), f"强化 {label}（{upgrade.get('price')}P）")
        cache['ended'] = True
        note = f"；{cache['reroll_note']}" if cache.get('reroll_note') else ''
        return done(Action(ActionKind.INTERVAL_END), f'方案执行完（剩 {p}P，体力 {hp}/{maximum}）{note}')

    def _interval_fill_card(self, items: dict, ledger: dict, cache: dict, nrr: int, spare: int, p: int, done) -> Decision | None:
        from ..sim import interval as iv
        from .deck_value import unwanted, wants_copy, _is_core_card

        deck = _deck_with_purchases(ledger)
        if len(deck) >= iv.OUENBOU_SIZE:
            return None
        cards = [row for row in items.get('cards') or () if row.get('card_id') and not row.get('purchased')
                 and (row.get('price') or 0) <= spare and cache['tried'].get(('rc', nrr, row['index'])) is None]
        if cultivation_policy.fill_enabled(iv.INTERVAL_FILL_22):
            chosen, label = _first_fill(cards, deck), '补到 22 张'
        else:
            copies = Counter(c[0] for c in deck)
            policy = cultivation_policy.active_deck()
            def eligible_core(cid):
                if policy and (policy.adaptive or policy.preference(cid)):
                    return policy.core(cid, copies[cid])
                return not unwanted(cid) and _is_core_card(cid) and wants_copy(cid, copies[cid])

            eligible = (row for row in cards if eligible_core(row['card_id']))
            chosen = max(eligible, key=lambda row: iv._card_rule_key(row['card_id'], set(copies)), default=None)
            label = '核心卡'
        if chosen is None:
            return None
        action = _purchase(cache, ledger, ('rc', nrr, chosen['index']), chosen, p)
        return done(action, f"刷新后的货架：{label}，买 {chosen.get('name')}（{chosen.get('price')}P；牌组 {len(deck)} 张）")

    def _interval_spare(self, ps, items):
        from ..sim import interval as iv

        if not cultivation_policy.recover_first(iv.INTERVAL_REFRESH_YIELD):
            return ps.produce_point
        deck = _deck_with_purchases(self._interval_ledger)
        count = max(0, iv.OUENBOU_SIZE - len(deck))
        fill = (r.get('price') or 0 for r in items.get('cards') or () if not r.get('purchased') and r.get('card_id')
                and iv.fill_order([r['card_id']], deck))
        rate = (items.get('recover') or {}).get('price_per_2hp') or 10
        cost = iv.recover_cost(ps.stamina, max(ps.stamina, iv.recover_target(ps.max_stamina)), rate)
        return ps.produce_point - count * min(fill, default=0) - cost

    def _interval_reroll(self, state: GameState, ps: ProduceState, items: dict, cache: dict, res: dict, done) -> Decision | None:
        from ..sim import interval as iv

        service = items.get('refresh') or {}
        if not self.INTERVAL_REROLL or service.get('available') is False or service.get('price') is None or cache.get('reroll_failed'):
            return None
        price = int(service['price'])
        spare = self._interval_spare(ps, items)
        ledger = self._interval_ledger
        holding = self._interval_held(state, ps) + list(ledger['drinks'])
        free = ps.drink_capacity - len(holding)
        rows = [r for r in items.get('drinks') or () if not r.get('purchased')]
        if cache.get('rerolling') and any(not row.get('drink_id') for row in rows):
            cache['unread_waits'] = cache.get('unread_waits', 0) + 1
            if cache['unread_waits'] <= 3:
                return Decision(Action.ui(ActionKind.WAIT, why='刷新后货架未识别'), '刷新后的货架还没认出：重新观测', 'rule', 0.6, decider='interval')
        cache['unread_waits'] = 0
        if 'gains' not in cache:
            setup = self._gains_setup(ps, holding, res)
            if setup is None:
                return None
            try:
                cache['gains'] = iv.take_gains(setup) or iv.drink_gains(setup)
                iv.save_interval_cache(dict(plan=cache, ledger=ledger))
            except Exception:
                _log.warning('轮间刷新估值失败，不刷', exc_info=True)
                cache['reroll_failed'] = True
                return None
        shelf = [(r['index'], r['drink_id'], r.get('price') or iv.drink_price(r['drink_id'])) for r in rows if r.get('drink_id')]
        last = cache.pop('reroll_pending', None)
        if last is not None and ps.produce_point >= last['p'] and sorted(shelf) == last['shelf']:
            cache.update(reroll_failed=True, reroll_note='刷新没做成（P 和货架都没变），本次轮间不再刷')
            return None
        choose = self._interval_drink_step if self.INTERVAL_DRINK_STEP else self._interval_shelf_value
        return choose(ps, items, cache, res, done, cache['gains'], shelf, holding, free, spare, price, cache.get('rerolls', 0))

    def _interval_drink_step(self, ps, items, cache, res, done, gains, shelf, holding, free, spare, price, nrr) -> Decision | None:
        from ..sim import interval as iv
        from .drinks import describe

        ledger, p = self._interval_ledger, ps.produce_point
        available = [row for row in shelf if not _paid(cache, ('rr', nrr, row[0]), p)
                     and (cache.get('rerolling') or not _paid(cache, row[0], p))]
        step = iv.drink_step(available, gains, holding, free, spare, price, rerolls=nrr)
        why = f"{step['why']}；持有 {describe(holding, 'r2')}"
        if step.get('skipped'):
            why += '；不买：' + '、'.join(step['skipped'])
        if step['kind'] == 'buy':
            index = step['index']
            row = next(r for r in items['drinks'] if r.get('index') == index)
            action = _purchase(cache, ledger, ('rr', nrr, index), row, p)
            result = done(action, f"{row.get('name')}（{row.get('price')}P）：{why}")
        else:
            if cache.get('rerolling'):
                if fill := self._interval_fill_card(items, ledger, cache, nrr, spare, p, done):
                    return fill
            cache['reroll_note'] = '饮料：' + why
            if step['kind'] == 'stop':
                return None
            action = _start_refresh(cache, ledger, shelf, p, nrr)
            result = done(action, f'刷新货架（第 {nrr + 1} 次）：{why}')
        if step.get('deviation'):
            result.warnings = result.warnings + [f"community_deviation：轮间饮料 {step['deviation']}"]
        return result

    @staticmethod
    def _keep_last_slot(gains: dict, it: dict, spare: int, price: int) -> bool:
        from ..sim import interval as iv

        buy = gains[it['drink_id']][0] - iv.SPARE_P_VALUE * (it.get('price') or 0)
        refresh = iv.reroll_ev(gains, 1, spare, price, 0.0)['ev'] - iv.SPARE_P_VALUE * price
        return refresh > buy

    def _interval_shelf_value(self, ps, items, cache, res, done, gains, shelf, holding, free, spare, price, nrr):
        """关闭逐瓶决策时，保留先评估整架商品、再核算刷新成本的选项。"""
        from ..sim import interval as iv
        from .drinks import describe
        from .drink_choices import _r2_missing

        p, ledger = ps.produce_point, self._interval_ledger
        value, picks = iv.shelf_value(shelf, gains, free, spare)
        if cache.get('rerolling'):
            for index in picks:
                key = ('rr', nrr, index)
                if _paid(cache, key, p):
                    continue
                row = next(r for r in items['drinks'] if r.get('index') == index)
                if free == 1 and self._keep_last_slot(gains, row, spare, price):
                    cache['kept_slot'] = row.get('name')
                    break
                gain, se = gains[row['drink_id']]
                return done(_purchase(cache, ledger, key, row, p), f"刷新后的货架：买 {row.get('name')}（{row.get('price')}P，"
                            f"R2 增益 {gain:+,} ± {se:,}，> 价格 × 每 P {iv.SPARE_P_VALUE} 分）")
            if fill := self._interval_fill_card(items, ledger, cache, nrr, spare, p, done):
                return fill
        estimate = iv.reroll_ev(gains, free, spare, price, value)
        net = estimate['ev'] - iv.SPARE_P_VALUE * price
        default = spare >= price and bool({'复制', '爆发', '抽牌'}.intersection(_r2_missing(holding)))
        note = (f"刷新估值：新货架期望最优买法比现在 {net:+,.0f}（± {estimate['se']:,.0f}，至少一瓶值得买的概率 {estimate['p_good']:.0%}），"
                f"刷新 {price}P，可花 {spare}P（不为强化预留），已刷 {nrr} 次；持有 {describe(holding, 'r2')}")
        if cache.pop('kept_slot', None):
            note += '；最后一格留着：刷新的期望比买货架上这瓶弱饮料高'
        cache['reroll_note'] = note
        if not net > 0:
            if default:
                cache['reroll_note'] += '；社区默认会继续刷（R2 目标没达到），估值说不划算：不刷'
            return None
        if not default:
            note += '；R2 目标已达到，按估值仍刷（偏离社区默认）'
        result = done(_start_refresh(cache, ledger, shelf, p, nrr), f'刷新货架（第 {nrr + 1} 次）：{note}')
        if not default:
            result.warnings = result.warnings + [f'community_deviation：轮间刷新（R2 目标已达到仍刷，期望 {net:+,.0f}）']
        return result
