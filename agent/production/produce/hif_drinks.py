"""GKH 培育饮料页。选择、奖励溢出和跳过确认分别交回会话。

行为与动作契约对照 matto49/hiro-gakumas-hero df0d2ae9
src/hiro/produce/hif.py（AGPL-3.0-or-later，培育流程含 KAA
kotones-auto-assistant 的 GPL-3.0 派生逻辑）。
"""

import logging
from dataclasses import replace

from agent.production.contracts import Action, Decision, ActionKind, ExecutionResult

logger = logging.getLogger(__name__)

_MENU = 'SELECT_DRINK'
_OVERFLOW = 'PDRINK_MAX'
_CONFIRM = 'PDRINK_MAX_CONFIRM'


def _decline_full_menu(ui, rows, tries: int) -> str | None:
    """勾选一次。若画面未转移，只重查底部按钮，避免撤销已勾的选项。"""
    checked = False
    button = None
    for _ in range(tries):
        if not checked:
            label = next((row for row in rows if '受け取らない' in row.text), None)
            if label is not None:
                ui.ops.dispatch(ui.device.click, label.rect.center)
                checked = True
                ui.sleep(0.8)
        button = next((row for row in ui.screen_texts(ui.device.screenshot())
                       if row.text.strip() in ('受け取る', '決定', '受け取らない') and row.rect.center.y > 1050), None)
        if button is not None:
            ui.ops.dispatch(ui.device.click, button.rect.center)
        ui.sleep(1.5)
        rows = ui.screen_texts(ui.device.screenshot())
        if ui._drink_skip_done(rows):
            return None
    missing = []
    if not checked:
        missing.append('「受け取らない」勾选框')
    if button is None:
        missing.append('底部按钮')
    issue = '、'.join(missing) or '画面没变'
    return f'饮料已满，未能用「受け取らない」跳过这瓶（{issue}），请手动选一下'


class DrinkPages:
    """由 HifCore 提供当前会话、策略、计时和执行接口。"""

    DRINK_FULL_SOURCES = ('rule', 'sim')
    DRINK_SKIP_TRIES = 2
    PDRINK_SETTLE_TRIES = 5
    PDRINK_CONFIRM_WAIT_TRIES = 6
    PDRINK_DECIDE_RETRIES = 2
    PDRINK_SWAP_RETRIES = 1
    PDRINK_SKIP_TRIES = 3
    PDRINK_RETRIES = 3
    PDRINK_RETRY_WAIT = 0.5
    CONFIRM_CLOSE_TRIES = 12

    def _record_drink(self, start, obs, decision, **details):
        from . import hif

        self.s.record(obs, decision=decision, timings_ms=hif._elapsed(start), **details)

    def _incoming(self, state):
        """先比较换入各瓶后的持有组合，再以同一观测向溢出决策器询问去留。"""
        from agent.production.brain import drinks

        fields = state.page_fields
        offers = [row for row in fields.get('candidates') or () if row.get('drink_id')]
        held = fields.get('held')
        run = state.produce or {}
        capacity = run.get('drink_capacity') or max(3, len(held or ()))
        flow_of = getattr(self.deciders, '_drink_flow', None)
        flow = flow_of(self.deciders.produce_state(state)) if callable(flow_of) else None
        buff = flow.get('buff') if isinstance(flow, dict) else None
        best = drinks.best_incoming(offers, held, drinks.stage_of(run.get('mode')), capacity, **({'buff': buff} if buff else {}))
        view = replace(state, page_fields=dict(incoming=best, held=held)) if best else state
        return self.deciders.decide(_OVERFLOW, view), best, offers

    def _full_menu_decision(self, obs, decision, auto: bool):
        if decision.source in self.DRINK_FULL_SOURCES or (auto and decision.source == 'llm'):
            return decision
        if decision.source == 'llm':
            why = f'饮料已满（所持上限），规则未能判断。HIRO_DRINK_FULL_AUTO=0，未执行 LLM 建议「{decision.reason}」，请手动选一下'
        else:
            why = f'饮料已满（所持上限），持有或新饮料认不出，无法判断是否替换（{decision.reason}）'
        if not auto:
            return self._stop(_MENU, why, obs=obs, decision=decision)
        self.s.note(f'{why}。HIRO_DRINK_FULL_AUTO 默认跳过这瓶')
        logger.warning('%s，默认跳过', why)
        return Decision(
            Action(ActionKind.DISCARD_DRINK, dict(receive=False, discard=[])),
            f'饮料已满，默认跳过（原决策 {decision.source}，{decision.reason}）',
            source='fallback', confidence=0.3, warnings=['HIRO_DRINK_FULL_AUTO 默认跳过'], decider='drink_overflow',
        )

    def _drink_full_skip(self) -> bool:
        from . import hif

        rows = hif.screen_texts(hif.device.screenshot())
        if not any('所持上限' in row.text for row in rows):
            return False
        start = hif.time.monotonic()
        obs = self.s.observe(scene=_MENU)
        state = self.s.state
        proposal, best, offers = self._incoming(state)
        decision = self._full_menu_decision(obs, proposal, hif.drink_full_auto())
        args = decision.action.args
        if args.get('receive') and args.get('discard'):
            from . import drink_swap

            slot = best['slot'] if 'slot' in best else offers.index(best)
            result = drink_swap.discard_then_receive(int(args['discard'][0]), int(slot), held=state.page_fields.get('held'))
            self._record_drink(start, obs, decision, execution=result)
            if not result.ok:
                self._stop(_MENU, f'饮料已满，先丢再领未完成（{result.error}）', decision=decision)
        else:
            error = _decline_full_menu(hif, rows, self.DRINK_SKIP_TRIES)
            result = ExecutionResult(
                decision.action, ok=error is None, page_before=_MENU, expected_transition=True,
                retries=self.DRINK_SKIP_TRIES - 1 if error else 0, error=error, seconds=round(hif.time.monotonic() - start, 3),
            )
            self.s.record(obs, decision=decision, execution=result)
            if error:
                self._stop(_MENU, error, obs=obs, decision=decision)
            else:
                self._skip_incoming_drink = True
        return True

    def _drink_choice(self, state, can_skip, n_options):
        return self.deciders.decide(_MENU, state, can_skip=can_skip, n_options=n_options)

    def _commit_drink(self, commit, action):
        return self._act(commit, action, page_before=_MENU, taps=[])

    def on_select_drink(self, ctx=None):
        from . import hif, card_ops

        if self._drink_full_skip():
            return
        if getattr(self, '_skip_incoming_drink', False) and hif._confirm_on_top(hif.device.screenshot()):
            return self.on_pdrink_max_confirm(ctx)

        start = hif.time.monotonic()
        for attempt in range(self.SELECT_RETRIES + 1):
            if attempt:
                hif.sleep(self.SELECT_RETRY_WAIT)
            can_skip = card_ops.drink_select_can_skip(hif.device.screenshot())
            obs = self.s.observe(scene=_MENU)
            if self.s.state.page_fields.get('candidates'):
                break
        else:
            self.s.recover('missing_fields', f'{_MENU} 重读 {self.SELECT_RETRIES} 次后状态中仍无候选')

        boxes = card_ops.DRINK_SELECT_BOXES
        old_permission = getattr(self.deciders, 'overflow_skip', None)
        decision = self._drink_choice(self.s.state, can_skip, len(boxes))
        self._note_fallback(_MENU, decision)
        previous = getattr(self, '_skip_incoming_drink', False)
        action = decision.action
        index = None
        if action.kind is ActionKind.ACTIVATE_EFFECT:
            index = min(int(action.args['pick_indexes'][0]), len(boxes) - 1)
            action = Action.activate_effect(index)
        elif not can_skip:
            return self._stop(_MENU, f'不能跳过，但决策没选饮料（{action}，来源 {decision.source}）', obs=obs, decision=decision)

        self._skip_incoming_drink = index is None
        missed = False

        def commit():
            nonlocal missed
            if index is None:
                missed = card_ops.drink_select_commit(None) is False
                return not missed
            x1, y1, x2, y2 = boxes[index]
            selected = hif.ops.fast_acquire(((x1 + x2) // 2, (y1 + y2) // 2))
            if selected is True:
                return True
            if selected is False:
                selected = card_ops.drink_select_commit(index)
            confirmed = self._confirm_acquire()
            missed = selected is False and not confirmed
            return not missed

        # 满栏未显示红标时，ChinAI 在本次提交接管换瓶。保留原动作及唯一回执。
        result = self._commit_drink(commit, action)
        if missed and index is None:
            self._skip_incoming_drink = previous
            if hasattr(self.deciders, 'overflow_skip'):
                self.deciders.overflow_skip = old_permission
            result = replace(result, ok=False, error='未找到「受け取らない」，没有点击，交回主循环重新识别')
        elif missed and result.ok:
            result = replace(result, ok=False, error='「受け取る」未亮，未领取饮料')
        self._record_drink(start, obs, decision, execution=result)

    def _mark_offscreen_held(self, visible_rows: int | None) -> None:
        if visible_rows is None:
            return
        fields = self.s.state.page_fields
        held = list(fields.get('held') or ())
        hidden = [i for i, row in enumerate(held) if row.get('index', i) >= visible_rows]
        if hidden:
            for index in hidden:
                held[index] = dict(held[index], visible=False)
            self.s.state = replace(self.s.state, page_fields=dict(fields, held=held))
            self.s.note(f'{_OVERFLOW} 已有饮料只看得到前 {visible_rows} 行，其余标为点不到')

    def _reread_overflow(self):
        from . import hif

        hif.sleep(self.SELECT_RETRY_WAIT)
        hif.device.screenshot()
        return self.s.observe(scene=_OVERFLOW)

    def _leave_overflow(self, obs, decision, reentry):
        from . import hif, drink_swap

        self._skip_incoming_drink = True
        for _ in range(self.PDRINK_SKIP_TRIES):
            if drink_swap.skip_incoming():
                return
            hif.sleep(self.SELECT_RETRY_WAIT)
        if reentry and not drink_swap.overflow_page(hif.device.screenshot())[0]:
            self._skip_incoming_drink = False
            return
        self._stop(_OVERFLOW, f'决定不收新饮料，但 {self.PDRINK_SKIP_TRIES} 次都没点到「離れる」', obs=obs, decision=decision)

    def on_pdrink_max(self, ctx=None):
        from . import hif, drink_swap

        start = hif.time.monotonic()
        reentry = getattr(self, '_skip_incoming_drink', False)
        for poll in range(1 + (self.PDRINK_CONFIRM_WAIT_TRIES if reentry else 0)):
            if poll:
                hif.sleep(self.SELECT_RETRY_WAIT)
            if hif._confirm_on_top(hif.device.screenshot()):
                return self.on_pdrink_max_confirm(ctx)
        if reentry:
            self._skip_incoming_drink = False
            if not drink_swap.overflow_page(hif.device.screenshot())[0]:
                return

        obs = self.s.observe(scene=_OVERFLOW)
        for _ in range(self.PDRINK_SETTLE_TRIES):
            if not hif._pending_only(self.s.state, _OVERFLOW):
                break
            obs = self._reread_overflow()
        for attempt in range(self.PDRINK_DECIDE_RETRIES + 1):
            if attempt:
                obs = self._reread_overflow()
            decision = self.deciders.decide(_OVERFLOW, self.s.state)
            if decision.action.kind is ActionKind.DISCARD_DRINK:
                break
        else:
            why = f'决策重试 {self.PDRINK_DECIDE_RETRIES} 次仍没给出换 / 不换（{decision.action}，{decision.reason}）'
            return self._stop(_OVERFLOW, why, obs=obs, decision=decision)

        # 即使没有需要丢弃的旧瓶，也可能在多瓶奖励中只收取指定的几瓶。
        for attempt in range(self.PDRINK_SWAP_RETRIES + 1):
            args = decision.action.args
            if not args.get('receive'):
                self._record_drink(start, obs, decision)
                return self._leave_overflow(obs, decision, reentry)
            fields = self.s.state.page_fields
            result = drink_swap.resolve_overflow(
                [int(i) for i in args.get('discard') or ()], receive_indexes=args.get('receive_indexes'),
                action=decision.action, held=fields.get('held'), incoming=fields.get('incoming'),
            )
            self._record_drink(start, obs, decision, execution=result)
            if result.ok:
                return
            if attempt == self.PDRINK_SWAP_RETRIES:
                why = f'饮料替换 {attempt + 1} 次都没完成（{result.error}），不落到 KAA 默认（会丢新饮料）'
                return self._stop(_OVERFLOW, why, obs=obs, decision=decision)
            self.s.recover('tap_no_effect', f'饮料替换未完成（{result.error}），按可见的已有饮料重新决策')
            obs = self._reread_overflow()
            self._mark_offscreen_held(drink_swap.LAST_ROWS.get('owned'))
            decision = self.deciders.decide(_OVERFLOW, self.s.state)
            if decision.action.kind is not ActionKind.DISCARD_DRINK:
                why = f'替换失败后重新决策没给出换 / 不换（{decision.action}，{decision.reason}）'
                return self._stop(_OVERFLOW, why, obs=obs, decision=decision)

    def _cancel_unknown_skip(self, obs, decision):
        from . import hif

        self._confirm_unknown = getattr(self, '_confirm_unknown', 0) + 1
        if self._confirm_unknown >= 2:
            why = f'「報酬スキップ」确认连续出现且没有放弃新饮料的决策（{decision.reason}）'
            return self._stop(_CONFIRM, why, obs=obs, decision=decision)
        if not hif._confirm_on_top(hif.device.screenshot()):
            self._confirm_unknown = 0
            self.s.recover('dialog', '「報酬スキップ」确认框已经不在了，没点キャンセル')
            return
        hif.ops.dispatch(hif.device.click, hif.REWARD_SKIP_CANCEL)
        for poll in range(self.CONFIRM_CLOSE_TRIES):
            hif.sleep(self.SELECT_RETRY_WAIT)
            if not hif._confirm_on_top(hif.device.screenshot()):
                break
            if poll == self.CONFIRM_CLOSE_TRIES // 2:
                hif.ops.dispatch(hif.device.click, hif.REWARD_SKIP_CANCEL)
        self.s.recover('dialog', '没有对应的跳过决策，点キャンセル 回到饮料页重新决策')

    def on_pdrink_max_confirm(self, ctx):
        from . import hif

        start = hif.time.monotonic()
        obs = self.s.observe(scene=_CONFIRM)
        decision = self.deciders.decide(_CONFIRM, self.s.state)
        if not decision.action.args.get('confirm'):
            if not getattr(self, '_skip_incoming_drink', False):
                self._cancel_unknown_skip(obs, decision)
                return self._record_drink(start, obs, decision)
            decision = replace(
                decision, action=Action(ActionKind.DIALOG, dict(kind='reward_skip', confirm=True)),
                reason=f'已决定不拿新饮料（_skip_incoming_drink），确认跳过。原决策为「{decision.reason}」',
            )
        self._confirm_unknown = 0
        if hif._confirm_on_top(hif.device.screenshot()):
            image = hif.device.screenshot()
            if hif._confirm_on_top(image) and not hif._tap_reward_skip_confirm(image):
                logger.warning('「報酬スキップ」未找到「決定」，本次没有点击')
        self._skip_incoming_drink = False
        result = self.s.verify(decision.action, page_before=_CONFIRM, taps=[])
        self._record_drink(start, obs, decision, execution=result)
