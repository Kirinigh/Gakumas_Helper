"""饮料奖励、溢出和跳过确认。只生成选择，不执行操作或改写已观测持有。

页面协议、规则和诊断依据 matto49/hiro-gakumas-hero df0d2ae9
的 brain/deciders.py（AGPL-3.0-or-later）。
"""

from __future__ import annotations

import logging
from itertools import combinations
from collections import Counter

from agent.production.contracts import Action, Decision, Candidate, GameState, ActionKind
from agent.production.state.context import catalog, drink_name

from . import drinks


def _resolve_held(held: list, state_drinks: list | None) -> tuple[list, list]:
    """先核对同槽，行序有变时只接受候选与剩余持有的唯一交集。"""
    inventory = state_drinks or []
    remaining = Counter(inventory) - Counter(row.get('drink_id') for row in held)
    rows = [row.copy() for row in held]
    warnings = []
    for row in rows:
        if row.get('drink_id'):
            continue
        index = row.get('index')
        i = index if isinstance(index, int) else -1
        old = inventory[i] if 0 <= i < len(inventory) else None
        possible = row.get('candidates') or []
        alternatives = remaining.keys() & set(possible)
        if old and old in possible:
            row.update(drink_id=old, method='state_match')
            warnings.append(f'第 {i + 1} 瓶没认全：按候选 ∩ 状态机持有（同一行）认成 {old}')
        elif len(alternatives) == 1:
            bottle, = alternatives
            row.update(drink_id=bottle, method='state_match_rest')
            warnings.append(f'第 {i + 1} 瓶没认全：按候选 ∩ 状态机持有里还没对上的瓶认成 {bottle}')
        else:
            row['visible'] = False
            warnings.append(f"第 {i + 1} 瓶没认出（候选 {possible or '无'}）：不作为丢弃对象")
    return rows, warnings


def _drink_tier(drink_id: str | None) -> int:
    from agent.production.state.knowledge import DRINK_CLASSES, drink_class

    return DRINK_CLASSES.get(drink_class(drink_id), DRINK_CLASSES['other'])['tier']


def _drink_rank(drink_id: str | None) -> float:
    from agent.production.state.knowledge import DRINK_CLASSES, drink_class

    info = DRINK_CLASSES[drink_class(drink_id)]
    return 10 * info['tier'] + info['order']


def _r2_missing(drinks: list) -> list[str]:
    from agent.production.state.knowledge import DRAW_CLASSES, drink_class

    counts = Counter(drink_class(d) for d in drinks if d)
    targets = (('复制', counts['copy'] < 1), ('爆发', counts['burst'] < 2), ('抽牌', sum(counts[k] for k in DRAW_CLASSES) < 2))
    return [label for label, missed in targets if missed]


def _best_drink(raw: list[dict]) -> int | None:
    """候选兜底保留原下标。同档同序再按计划和稀有度选择。"""
    rarity = {'ProduceDrinkRarity_R': 1, 'ProduceDrinkRarity_Sr': 2, 'ProduceDrinkRarity_Ssr': 3}

    def priority(index):
        bottle = raw[index]['drink_id']
        try:
            row = catalog().one('ProduceDrink', bottle)
        except Exception:
            row = {}
        suitable = row.get('planType') in ('ProducePlanType_Plan2', 'ProducePlanType_Common')
        return _drink_rank(bottle), not suitable, -rarity.get(row.get('rarity'), 0)

    return min((i for i, row in enumerate(raw) if row.get('drink_id')), default=None, key=priority)


def _name(item):
    return item.get('name') or drink_name(item.get('drink_id'))


def _discard(indices, **selection):
    return Action(ActionKind.DISCARD_DRINK, dict(discard=indices, receive=bool(indices), **selection))


def _replacements(held, incoming, pick_index=None):
    """三选一满栏与单瓶溢出都只能丢画面中可用的旧瓶，槽号与列表位置分开处理。"""
    current = [slot.get('drink_id') for slot in held]
    name = _name(incoming)
    for pos, old in enumerate(held):
        if old.get('visible') is False:
            continue
        slot = old['index']
        after = current.copy()
        after[pos] = incoming['drink_id']
        if pick_index is None:
            yield drinks.Option(f'drop{slot}', f'丢 {_name(old)}、收 {name}', after, _discard([slot]))
        else:
            yield drinks.Option(f'pick{pick_index}-drop{slot}', f'拿 {name}、丢 {_name(old)}', after,
                                _discard([slot], pick_index=pick_index))


def _combine(held, incoming, capacity):
    """保留画外旧瓶。画内旧瓶和全部新瓶组合，使用页面各自的下标。"""
    fixed = [r.get('drink_id') for r in held if r.get('visible') is False]
    visible = [r for r in held if r.get('visible') is not False]
    pool = visible + incoming
    for selected in combinations(range(len(pool)), min(len(pool), capacity - len(fixed))):
        removed = [r for pos, r in enumerate(visible) if pos not in selected]
        received = [pool[i] for i in selected if i >= len(visible)]
        after = fixed + [pool[i].get('drink_id') for i in selected]
        take = [r['index'] for r in received]
        discard = [r['index'] for r in removed]
        label = '收 ' + '、'.join(map(_name, received)) if take else '不收'
        if discard:
            label += '，丢 ' + '、'.join(map(_name, removed))
        key = 'take' + '-'.join(map(str, take)) if take else 'keep'
        action = Action(ActionKind.DISCARD_DRINK, dict(discard=discard, receive=bool(take), receive_indexes=take))
        yield drinks.Option(key, label, after, action)


def _preview(option, row, stage, buff):
    preview = {'选项': option.label, '持有': drinks.describe(option.drinks, stage, buff),
               '社区档位': row.get('tiers'), '社区排名': row.get('rule_rank')}
    if 'sim_gain' in row:
        preview['模拟期望'] = row['sim_mean']
        preview['比社区默认'] = f"{row['sim_gain']:+,} ± {row['sim_gain_se']:,}"
    return Candidate(option.action, preview=preview, expected=row.get('sim_mean'), note=option.label)


def _no_candidate(raw, can_skip):
    cands = [Candidate(Action.activate_effect(i), note=item.get('name')) for i, item in enumerate(raw)]
    if can_skip:
        return Decision(Action.exclude_card(0), '饮料都没认出：不拿' if raw else '候选为空：不拿', 'fallback',
                        0.3 if raw else 0.2, cands, decider='select_drink')
    why = '饮料候选都没认出' if raw else '饮料候选未识别'
    text = '饮料都没认出、这一页又不能不拿：停下等重新识别' if raw else '候选未识别、这一页又不能不拿：停下等重新识别（不盲选第 1 瓶）'
    warning = 'SELECT_DRINK 候选没有 drink_id' if raw else 'SELECT_DRINK candidates 为空'
    return Decision(Action.ui(ActionKind.WAIT, why=why), text, 'fallback', 0.1, cands, warnings=[warning], decider='select_drink')


class DrinkChoices:
    """复用宿主的 produce_state 和 unknown_fields。上一次跳过意图只供紧随的确认读取。"""

    def _drink_free(self, state: GameState) -> int | None:
        ps = self.produce_state(state)
        if ps is not None and 'drinks' not in self.unknown_fields(state, ps):
            return ps.drink_capacity - len(ps.drinks)
        return None

    def _drink_holding(self, state: GameState, ps) -> tuple[list | None, int, bool, list]:
        fields = state.page_fields
        held = fields.get('held')
        warnings = []
        inventory = list(ps.drinks or ()) if ps is not None else []
        if inventory and 'drinks' not in self.unknown_fields(state, ps):
            ledger = [dict(index=i, drink_id=bottle) for i, bottle in enumerate(inventory)]
            if held is None:
                held = ledger
            elif fields.get('complete') is False and len(held) < len(ledger):
                seen = {h['index']: h for h in held}
                if all(h.get('drink_id') in (None, inventory[i]) for i, h in seen.items() if i is not None and i < len(inventory)):
                    held = [dict(seen.get(i) or row, visible=i in seen) for i, row in enumerate(ledger)]
                    warnings.append(f'画面只读到 {len(seen)} 瓶持有：按状态机的 {len(ledger)} 瓶比较，只丢画面上能点到的')
        if held is None:
            warnings.append('持有饮料未识别：按空栏比较')
        else:
            if not inventory:
                inventory = [row.get('drink_id') if isinstance(row, dict) else row for row in (state.produce or {}).get('drinks') or ()]
            held, hints = _resolve_held(held, inventory)
            warnings.extend(hints)
            unknown = sum(not row.get('drink_id') for row in held)
            if unknown:
                warnings.append(f'持有饮料有 {unknown} 瓶没认出：按未知（其他类）算')
        capacity = getattr(ps, 'drink_capacity', None) or 3
        count = len(held or ())
        full = fields.get('full')
        if full is None:
            full = count >= capacity
        elif full and held:
            capacity = count
        return held, max(count, capacity), bool(full), warnings

    def _drink_flow(self, ps) -> dict:
        from .deck_value import _signature_buff
        from .decision_common import _is_hajime_nia

        if ps is not None and _is_hajime_nia(ps.mode):
            return dict(buff=_signature_buff(ps.idol_card_id), decide_ties=True)
        return {}

    def _drink_sim_context(self, ps, stage: str, *, state: GameState | None = None) -> dict | None:
        from .decision_common import _sim_ready, _is_hajime_nia

        if ps is None or _is_hajime_nia(ps.mode) or not _sim_ready() or not ps.max_stamina:
            return None
        saved = {}
        if stage != 'selection':
            from agent.production.sim.interval import CONTEXT

            saved = CONTEXT
        deck = [(card.card_id, card.upgrade) for card in ps.deck or ()] or [tuple(row) for row in saved.get('deck') or ()]
        permil = saved.get('permil') or self._predict_next_permil(ps, stage, state)
        hp = (ps.stamina or ps.max_stamina) if stage == 'r2' else ps.max_stamina
        return dict(exam=stage, deck=deck or None, hp=hp, max_hp=ps.max_stamina, permil=permil)

    def _predict_next_permil(self, ps, stage: str, state: GameState | None) -> dict | None:
        if stage == 'selection':
            last = getattr(getattr(state, 'exam_session', None), 'brief_exam_no', None)
            number = int(last or 0) + 1
            if number > 3:
                return None
            stage = f'qualify-{number}'
        elif stage not in ('r1', 'r2'):
            return None
        from agent.production.bench_bridge import hif_permil

        base = hif_permil.base_for(getattr(ps, 'idol_card_id', None), stage, getattr(ps, 'params', None))
        if base is None:
            return None
        produce = getattr(state, 'produce', None)
        bonus = produce.get('audition_bonus_permil') if isinstance(produce, dict) else None
        result = hif_permil.resolve(base, {}, star=getattr(ps, 'star', None), stage=stage, a=int(bonus or hif_permil.DEFAULT_A))
        if result.permil is None or result.source.startswith('估算'):
            return None
        return dict(result.permil)

    def _drink_resolve(self, res: dict, opts: list, stage: str, path: str, state: GameState | None) -> None:
        """相談也从此处读决策。保留原本地结果和不确定原因，不请求外部裁决。"""
        if res.get('unsure'):
            logging.getLogger(__name__).debug('%s %s，保留 %s，%s', path, stage, res['pick'].key, res['unsure'])

    def _drink_decision(self, res: dict, opts: list, stage: str, decider: str, warn: list, state: GameState | None = None) -> Decision:
        self._drink_resolve(res, opts, stage, decider, state)
        pick = res['pick']
        rows = {row['key']: row for row in res['rows']}
        candidates = [_preview(o, rows.get(o.key, {}), stage, res.get('buff')) for o in opts]
        why = f"{res['why']}；之后持有：{drinks.describe(pick.drinks, stage, res.get('buff'))}"
        warnings = list(warn)
        dev = res.get('deviation')
        if dev:
            warnings.append(f"community_deviation：{dev['rule']} → {dev['pick']}（{dev['gain']:+,} ± {dev['gain_se']:,}）")
        return Decision(pick.action, why, 'sim' if dev else 'rule', 0.85, candidates, warnings=warnings, decider=decider)

    def _free_drink_choice(self, state, ps, options, capacity, warnings, *, overflow):
        interval = overflow and bool(state.page_fields.get('interval'))
        stage = drinks.stage_of(getattr(ps, 'mode', None), interval=interval)
        result = drinks.choose(options, stage, capacity, sim_context=self._drink_sim_context(ps, stage, state=state),
                               where='PDRINK_MAX' if overflow else 'SELECT_DRINK', take_on_tie=True, **self._drink_flow(ps))
        return self._drink_decision(result, options, stage, 'drink_overflow' if overflow else 'select_drink', warnings, state)

    def select_drink(self, state: GameState, *, can_skip: bool = True) -> Decision:
        raw = state.page_fields.get('candidates') or []
        known = [i for i, item in enumerate(raw) if item.get('drink_id')]
        if not known:
            return _no_candidate(raw, can_skip)
        ps = self.produce_state(state)
        held, capacity, full, warn = self._drink_holding(state, ps)
        current = [row.get('drink_id') for row in held or ()]
        if full:
            index = min(known, key=lambda i: _drink_rank(raw[i]['drink_id']))
            keep = _discard([], pick_index=index)
            if held is None:
                reason = f"饮料栏满、持有饮料没识别：先不收 {raw[index].get('name')}（要识别持有饮料才能决定丢哪瓶）"
                candidates = [Candidate(Action.activate_effect(i), note=row.get('name')) for i, row in enumerate(raw)]
                return Decision(keep, reason, 'fallback', 0.3, candidates, warnings=['SELECT_DRINK 栏满但没有 held'], decider='select_drink')
            options = [option for i in known for option in _replacements(held, raw[i], i)]
            options.append(drinks.Option('keep', '不收（保持现有）', current, keep))
        else:
            options = [drinks.Option(f'pick{i}', f'拿 {_name(raw[i])}', current + [raw[i]['drink_id']], Action.activate_effect(i)) for i in known]
            if can_skip:
                options.append(drinks.Option('skip', '不拿', current, Action.exclude_card(0)))
        return self._free_drink_choice(state, ps, options, capacity, warn, overflow=False)

    def drink_overflow(self, state: GameState, *, decision: Decision | None = None) -> Decision:
        if decision is None:
            decision = self._drink_overflow(state)
        action = decision.action
        self.overflow_skip = action.kind is ActionKind.DISCARD_DRINK and not (action.args.get('receive') or action.args.get('discard'))
        return decision

    def drink_overflow_confirm(self, state: GameState) -> Decision:
        skip, self.overflow_skip = getattr(self, 'overflow_skip', None), None
        action = Action(ActionKind.DIALOG, dict(kind='reward_skip', confirm=bool(skip)))
        if skip:
            return Decision(action, '上一步决定不收新饮料：确认跳过奖励', 'rule', 0.9, decider='drink_overflow')
        warnings = [] if skip is False else ['PDRINK_MAX_CONFIRM 前没有 PDRINK_MAX 决策']
        reason = '上一步决定丢旧饮料收新的' if skip is False else '没有 PDRINK_MAX 的决策记录'
        return Decision(action, f'{reason}：不确认跳过，取消返回', 'rule', 0.8, warnings=warnings, decider='drink_overflow')

    def _drink_overflow(self, state: GameState) -> Decision:
        fields = state.page_fields or {}
        if not {'held', 'incoming', 'incomings'}.intersection(fields):
            return Decision(Action.ui(ActionKind.WAIT, why='溢出页字段还没进状态'),
                            '饮料溢出页的持有 / 新饮料还没读进状态：等重读，不兜底「不换」', 'rule', 0.3, decider='drink_overflow')
        ps = self.produce_state(state)
        held, capacity, _, warnings = self._drink_holding(state, ps)
        multiple = [row for row in fields.get('incomings') or () if row.get('drink_id')]
        if held and len(multiple) > 1:
            return self._drink_overflow_multi(state, ps, held, multiple, warnings)
        if held and not any(row.get('drink_id') for row in held):
            return Decision(Action.ui(ActionKind.WAIT, why='持有饮料全都没认出'),
                            '持有饮料全都没认出：不丢（丢错会让执行找不到那一行、KAA 默认「残す」），等滚动重读',
                            'rule', 0.3, warnings=warnings, decider='drink_overflow')
        incoming = fields.get('incoming') or {}
        if not held or not incoming.get('drink_id'):
            return Decision(_discard([]), '持有饮料或新饮料未识别：不换（保持现状）', 'fallback', 0.3,
                            warnings=['识别未提供 held / incoming'], decider='drink_overflow')
        keep = drinks.Option('keep', f'不收 {_name(incoming)}', [row.get('drink_id') for row in held], _discard([]))
        return self._free_drink_choice(state, ps, [keep, *_replacements(held, incoming)], capacity, warnings, overflow=True)

    def _drink_overflow_multi(self, state: GameState, ps, held: list, incomings: list, warn: list) -> Decision:
        left = state.page_fields.get('select_left')
        capacity = len(held) + (max(int(left), 0) if isinstance(left, int) else 0)
        options = list(_combine(held, incomings, capacity))
        warnings = warn + [f'新来 {len(incomings)} 瓶，按持有 + 新来的合起来挑']
        return self._free_drink_choice(state, ps, options, capacity, warnings, overflow=True)
