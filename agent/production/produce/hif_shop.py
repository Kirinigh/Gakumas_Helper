"""GKH 相談及轮间页。流程依据 Hiro df0d2ae9 produce/hif.py 2630–2896。

Hiro 为 AGPL-3.0-or-later，原文件注明部分培育流程源自 KAA（GPL-3.0）。
"""

import time
import logging
from functools import partial
from dataclasses import replace

from agent.production.contracts.action import Action, ActionKind
from agent.production.contracts.decision import Decision

log = logging.getLogger(__name__)
_CONSULT = 'CONSULT'
_INTERVAL = 'HIF_ROUND_INTERVAL'


def _read_page(session, page, field):
    """先核对当前页，避免把上一帧保留的货架当作仍在店内的证据。"""
    from . import hif

    required = (field,)
    observation = session.observe_complete(page, required, tries=4, interval=0.8)
    destination = session.left_page(page, observation, required)
    if destination is not None:
        raise hif.PageLeft(destination)
    return observation


def _service(action):
    if action.kind is ActionKind.SHOP_UPGRADE_CARD:
        return 'upgrade'
    if action.kind is ActionKind.SHOP_BUY:
        return action.args.get('service')


class _Interval:
    """单次轮间的回调。决策前写回已购标记，收尾的回体力和结束不冒用上一步决策。"""

    def __init__(self, core):
        self.core = core
        self.session = core.s
        self.observation = None
        self.cleanup_observation = None
        self.lookup_target = False
        self.started = None
        self.observe_ms = self.decide_ms = 0.0

    def observe(self):
        before = time.monotonic()
        self.observation = _read_page(self.session, _INTERVAL, 'interval')
        self.started = time.monotonic()
        self.observe_ms = 1000 * (self.started - before)
        return self.session.state.page_fields.copy()

    def decide(self, fields):
        self.session.state.page_fields = fields
        before = time.monotonic()
        decision = self.core.deciders.decide(_INTERVAL, self.session.state)
        self.lookup_target = decision.action.kind is ActionKind.INTERVAL_BUY and decision.action.args.get('service') == 'recover'
        self.decide_ms = 1000 * (time.monotonic() - before)
        log.info('轮间 %s ← %s：%s', decision.action, decision.source, decision.reason)
        return decision

    def record(self, decision, result):
        elapsed = 0.0 if self.started is None else time.monotonic() - self.started
        timings = dict(total=1000 * elapsed, execute=1000 * (result.seconds or 0.0))
        observation, self.cleanup_observation = self.cleanup_observation, None
        self.lookup_target = False
        if decision is not None:
            observation = self.observation
            timings.update(observe=self.observe_ms, decide=self.decide_ms)
        self.session.record(observation, decision=decision, execution=result, timings_ms=timings)
        if not result.ok:
            self.session.recover('tap_no_effect', f'轮间 {result.action} 未成功：{result.error}')

    def status(self):
        from . import interval

        def observed():
            produce = self.session.state.produce or {}
            return produce.get('stamina'), produce.get('max_stamina'), produce.get('produce_point')

        def remember(fields):
            # 收尾的回体和离开各用自己的状态读数，复用 screen_status 的画面，不重新取图。
            self.cleanup_observation = self.session.observe(scene=_INTERVAL, fields=fields, ready=True, save_frame=False)
            self.started = time.monotonic()

        # 普通轮间决策只查体力上限，仍以决策时的完整货架为输入。
        return interval.screen_status(fallback=observed, on_read=None if self.lookup_target else remember)

    def target(self, max_hp):
        from . import hif

        return hif.interval_hp_goal(self.core.deciders, max_hp)


class ShopPages:
    MAX_SHOP_STEPS = 8
    CONSULT_P_REREADS = 2
    MAX_INTERVAL_STEPS = 12
    # 培育宿主每局初始化。强化失败由本局共享，删卡失败由事件和本次访问各自清理。
    last_dialog_pick: tuple | None = None

    def on_consult(self, ctx):
        # 异常或离开后结束这次访问。仅在离开未成功且主循环会重新观察时保留失败卡。
        finished = True
        try:
            finished = self._consult_visit(ctx)
        finally:
            if finished:
                self._forget_remove_failures()

    def _shop_executor(self):
        """严格模式在首个决策前为这次访问绑定一次授权与回执。"""
        from . import shop

        return shop.execute_shop

    def _consult_visit(self, ctx):
        from . import hif, shop

        execute = self._shop_executor()
        day = (self.s.state.produce or {}).get('step')
        if getattr(self, '_consult_key', object()) != day:
            self._consult_key = day
            self._consult_fails = {}
            self._consult_bought = set()
            self._consult_done = set()
        receipts = getattr(self, 'route_receipts', None)
        if receipts and (slot := receipts.release_store(self.s, _CONSULT)) is not None:
            self._consult_fails[slot] = 2

        streak = 0
        for step in range(1, self.MAX_SHOP_STEPS + 1):
            start = time.monotonic()
            try:
                obs = _read_page(self.s, _CONSULT, 'shelf')
            except hif.PageLeft as left:
                log.warning('相談已转到 %s，交回主循环', left.page)
                return True
            if not obs.fields.get('shelf'):
                streak += 1
                if streak >= 3:
                    break
                hif.sleep(self.SELECT_RETRY_WAIT)
                continue

            for _ in range(self.CONSULT_P_REREADS):
                if (self.s.state.produce or {}).get('produce_point') is not None and not self._consult_p_stale():
                    break
                hif.sleep(self.SELECT_RETRY_WAIT)
                obs = self.s.observe(scene=_CONSULT)

            self._mask_failed_slots()
            proposed = self.deciders.decide(_CONSULT, self.s.state)
            decision = self._consult_open_dialog(proposed, self._consult_done)
            action = decision.action if step < self.MAX_SHOP_STEPS else Action(ActionKind.SHOP_END)
            log.info('相談第 %d 步 %s ← %s：%s', step, action, decision.source, decision.reason)
            self.last_dialog_pick = None
            result = execute(action, self.s.state.page_fields.copy(), choose_card=self._choose_dialog_card, deck_size=self._deck_size())
            service = _service(action)
            if service and result.ok:
                decision = self._consult_actual_card(decision, service)
            self.s.record(obs, decision=decision, execution=result, timings_ms={'total': 1000 * (time.monotonic() - start)})
            if action.kind is ActionKind.SHOP_END:
                if result.ok:
                    return True
                break
            if result.ok:
                streak = 0
                if service:
                    self._consult_done.add(service)
                elif action.kind is ActionKind.SHOP_BUY and 'index' in action.args:
                    self._consult_bought.add(action.args['index'])
                if action.kind is ActionKind.REROLL:
                    self._consult_fails.clear()
                    self._consult_bought.clear()
            else:
                self._consult_failure(action, service, result.error)
                if not service and 'index' in action.args and list(shop.CONFIRM_TAP) in result.taps:
                    self._consult_fails[action.args['index']] = 2
                streak += 1
                if streak >= 3:
                    break

        # 仍由同一商店执行器核实结束，不能通过旧上下文的提交动作离开。
        end = execute(Action(ActionKind.SHOP_END), self.s.state.page_fields.copy())
        if not end.ok:
            self.s.recover('tap_no_effect', f'相談离开失败：{end.error}，交回主循环重新判断')
        return end.ok

    def _mask_failed_slots(self):
        blocked = {index for index, count in self._consult_fails.items() if count >= 2}
        blocked.update(self._consult_bought)
        if blocked:
            fields = self.s.state.page_fields
            shelf = [dict(row, purchased=True) if row.get('index') in blocked else row for row in fields.get('shelf') or ()]
            self.s.state.page_fields = dict(fields, shelf=shelf)

    def _consult_last(self):
        visit = getattr(self.deciders, '_consult_state', None)
        if isinstance(visit, dict) and isinstance(visit.get('last'), dict):
            return visit['last']

    def _consult_failure(self, action, service, error):
        message = f'相談 {action} 未成功：{error}'
        if service:
            last = self._consult_last()
            pick = self.last_dialog_pick
            if pick and pick[1] and '没打开选卡页' not in (error or ''):
                kind, card_id = pick[:2]
                self.op_failed.setdefault(kind, set()).add(card_id)
                self.last_dialog_pick = None
                if last is not None:
                    last['card_failed'] = True
                message += f'，跳过 {card_id}，保留服务'
            else:
                self._consult_done.add(service)
                if last is not None:
                    last['exec_failed'] = True
                message += f'，本次相談不再开「{service}」'
        elif (index := action.args.get('index')) is not None:
            weight = 2 if '确认框里是' in (error or '') else 1
            count = self._consult_fails.get(index, 0) + weight
            self._consult_fails[index] = count
            message += f'（第 {index} 格失败 {count} 次）'
        else:
            return
        self.s.recover('tap_no_effect', message)

    def _consult_p_stale(self) -> bool:
        if not self._consult_last() or self.s is None:
            return False
        state = self.s.state
        source = state.sources.get('produce.produce_point')
        return source is not None and source.seq < state.seq

    def _consult_open_dialog(self, d: Decision, done: set) -> Decision:
        if d.action.kind is not ActionKind.SHOP_END or '轮间留' in (d.reason or ''):
            return d
        if not any('牌组未识别' in warning for warning in d.warnings):
            return d
        state = self.s.state
        points = (state.produce or {}).get('produce_point')
        services = state.page_fields.get('services') or {}
        for name, title in (('upgrade', '強化'), ('delete', '削除')):
            offer = services.get(name) or {}
            if name in done or offer.get('available') is False:
                continue
            cost = offer.get('price')
            if cost is not None and points is not None and points < cost:
                continue
            action = Action(ActionKind.SHOP_UPGRADE_CARD) if name == 'upgrade' else Action(ActionKind.SHOP_BUY, {'service': name})
            return replace(d, action=action, reason=f'牌组未识别：打开「{title}」对话框，在对话框里读整副牌组再由决策选卡（{d.reason}）',
                           warnings=[*d.warnings, f'总控兜底：打开 {name} 对话框选卡'])
        return d

    def _choose_dialog_card(self, kind: str, cards: list) -> str | None:
        page = 'SKILL_CARD_ENHANCE' if kind == 'enhance' else 'SKILL_CARD_REMOVAL'
        excluded = self.op_failed.setdefault(kind, set())
        eligible = [row for row in cards if row.get('card_id') not in excluded]
        state = self.s.state
        dialog = replace(state, page_fields=dict(state.page_fields, cards=eligible))
        choice = self.deciders.decide(page, dialog)
        card_id = choice.action.args.get('card_id')
        chosen = next((row for row in eligible if row.get('card_id') == card_id), {})
        self.last_dialog_pick = (kind, card_id, chosen.get('upgrade'), chosen.get('name'))
        log.info('相談 %s 选卡 %s ← %s：%s', kind, card_id, choice.source, choice.reason)
        return None if choice.action.args.get('cancel') else card_id

    def _consult_actual_card(self, d: Decision, service: str) -> Decision:
        pick = self.last_dialog_pick
        if d.action.args.get('card_id') or not pick or not pick[1]:
            return d
        card_id = pick[1]
        level = pick[2] if len(pick) > 2 else None
        name = (pick[3] if len(pick) > 3 else None) or card_id
        verb = '删' if service == 'delete' else '强化'
        self.s.note(f'相談{verb}实际是 {name}（{card_id}），决策写的是 {d.reason.partition("。")[0]}')
        last = self._consult_last()
        if last is not None:
            last['label'] = f'{verb} {name}'
        args = dict(d.action.args, card_id=card_id, upgrade=level)
        return replace(d, action=replace(d.action, args={key: val for key, val in args.items() if val is not None}))

    def _interval_loop(self, observe, decide, record, **kwargs):
        from . import interval

        receipts = getattr(self, 'route_receipts', None)
        if receipts and (slot := receipts.release_store(self.s, _INTERVAL)) is not None:
            kwargs['pending_slot'] = slot
        return interval.interval_loop(observe, decide, record, **kwargs)

    def on_hif_round_interval(self, ctx=None):
        from . import hif, interval

        self._forget_remove_failures()
        image = hif.device.screenshot()
        self.rec.log('round_interval', image=image)
        if interval.dismiss_upgrade_result(image):
            # The next observation owns the new balance. Do not issue an
            # upgrade or a purchase from the obscured, pre-debit shelf.
            return
        visit = _Interval(self)
        execute = partial(interval.execute_interval, deck_size=self._deck_size())
        try:
            left = self._interval_loop(visit.observe, visit.decide, visit.record, execute=execute, status=visit.status,
                                       hp_target=visit.target, max_steps=self.MAX_INTERVAL_STEPS)
        except hif.PageLeft as change:
            log.warning('轮间已转到 %s，交回主循环', change.page)
            return
        if not left:
            from . import interval_exit

            self.s.recover('tap_no_effect', '轮间执行器结束不了，点「終了」兜底')
            if not interval_exit.end_interval():
                self._stop(_INTERVAL, f'轮间 {interval_exit.TIMEOUT:.0f}s 内没结束')
