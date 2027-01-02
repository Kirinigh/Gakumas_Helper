"""GKH 培育期间的牌组复核和改牌事务。

页面、重读节拍和动作约定对照 matto49/hiro-gakumas-hero df0d2ae9
produce/hif.py（AGPL-3.0-or-later，KAA 派生流程 GPL-3.0）。
"""

import time
import logging
from dataclasses import replace

from agent.production import preferences
from agent.production.contracts import Event, Action, ActionKind
from agent.production.loop.errors import HandBack, ResumeBlocked
from agent.production.devices.base import DeviceError
from agent.production.devices.active import NoActiveDevice

log = logging.getLogger(__name__)
_OFFER = 'SKILL_CARD_CHANGE_1'
_TARGET = 'SKILL_CARD_CHANGE_2'
_ENHANCE = 'SKILL_CARD_ENHANCE'
_REMOVE = 'SKILL_CARD_REMOVAL'
_CONTROL = (DeviceError, ResumeBlocked, HandBack)


def _timings(start):
    return {'total': 1000 * (time.monotonic() - start)}


def _receipt(session, start, page, obs, decision, **outcome):
    """一次改牌只有一个执行方。核对页面时不再点击，保留实际动作及原始转场字段。"""
    result = session.verify(decision.action, page_before=page, taps=[], retries=0)
    if outcome:
        result = replace(result, **outcome)
    session.record(obs, decision=decision, execution=result, timings_ms=_timings(start))


def _review_data(read, previous, *, allow_guesses=True):
    if read['deck'] is not None:
        args = dict(deck=read['deck'], deck_size=read['deck_size'])
        return args, dict(read.get('page') or args)
    if not allow_guesses or not read.get('page'):
        return None
    from agent.production.vision import deck

    filled = deck.fill_vague_upgrades(read['page'], previous)
    if filled is None:
        return None
    fields = dict(deck=filled['deck'], deck_size=filled['deck_size'])
    args = fields.copy()
    if indices := filled['guessed']:
        args['guessed'] = indices
        read['problems'].append(f'强化标记不清，参考已有牌组补全，推测下标 {indices}')
    return args, fields


class DeckPages:
    """和商店共用本局操作失败记录，和任务宿主共用会话与动作回执。"""

    _reviewed_at_exam = None
    _empty_review_fails = None
    _pending_reviewed_at = None
    _allow_guess_upgrades = True
    EMPTY_REVIEW_TRIES = 3
    CARD_OP_CANCEL_XY = (165, 1148)
    CARD_WAIT_REREADS = 3
    CARD_WAIT_INTERVAL = 1.0
    CHANGE_OBSERVE_TRIES = 4
    CHANGE_EMPTY_REREADS = 3
    CHANGE_FORCED_MAX = 2
    CHANGE1_DECIDE_RETRIES = 3
    CHANGE1_DECIDE_WAIT = .4
    CHANGE1_STABLE_TRIES = 3

    def _review_deck(self, **kwargs):
        """初、NIA 可在读牌时区分原始识别与之后补全的结果。"""
        from . import hif, deck_review

        if deck_review.SAVE_DIR is None and hif.ops.CALIB_DIR is not None:
            kwargs.setdefault('save_dir', hif.ops.CALIB_DIR.parent / 'deck-list')
        return deck_review.review_deck(**kwargs)

    def _maybe_review_deck(self):
        state = self.s.state
        produce = state.produce or {}
        visit = self.exam_count, produce.get('step')
        flag = preferences.get('GKH_DECK_REVIEW')
        pending = flag != '0' and 'produce.deck' in state.pending_review and visit != self._pending_reviewed_at
        first = self._reviewed_at_exam != self.exam_count
        empty = not produce.get('deck')
        if pending:
            self._pending_reviewed_at = visit
        elif not (first and (empty or flag == '1')):
            return

        from . import hif

        def labels(image):
            return [(box.text, tuple(box.rect.center)) for box in hif.screen_texts(image)]

        device = hif.device
        read = self._review_deck(shoot=device.screenshot, click=device.click,
                                 swipe=lambda *args: device.swipe(*args), ocr_texts=labels)
        self._reviewed_at_exam = self.exam_count
        data = _review_data(read, produce.get('deck'), allow_guesses=self._allow_guess_upgrades)
        seq = self.s.trace.next_seq()
        if data is not None:
            args, fields = data
            self.s.emit(Event(seq, 'DECK_REVIEW', 'review', args, basis='observe_only', confirmed=True))
            self.s.observe(scene='DECK_LIST', area='produce', img=None, fields=fields)
        elif first and empty:
            exam, failures = self._empty_review_fails or (None, 0)
            count = failures + 1 if exam == self.exam_count else 1
            self._empty_review_fails = self.exam_count, count
            if count < self.EMPTY_REVIEW_TRIES:
                self._reviewed_at_exam = None
            read['problems'].append(f'空牌组复核失败 {count}/{self.EMPTY_REVIEW_TRIES}')
        if not data or read['problems']:
            status = '已复核' if data else '未读全'
            self.s.note(f"牌组{status}，{'；'.join(read['problems'])}")
        if read['opened'] and not read['closed']:
            self._stop('DECK_LIST', '主动查看牌组后一览没关掉')

    def _scan_change_deck(self, region=None, page='换卡阶段 2'):
        """返回是否改用了整副序号。多屏拼接失败时只能用当前屏的原格号。"""
        fields = self.s.state.page_fields
        if not fields.get('cards'):
            return False
        from . import hif, card_ops

        if region is None:
            try:
                region = card_ops.change2_layout(hif.device.screenshot())['area']
            except _CONTROL:
                raise
            except Exception:
                region = card_ops.CHANGE2_CARD_AREA
        try:
            scan = card_ops.scan_dialog_deck(region, expected=self._deck_size())
        except _CONTROL:
            raise
        except Exception as error:
            log.warning('%s 整副扫描失败，保留当前屏。%s', page, error)
            return False
        screens = max(1, scan['screens'])
        complete = scan.get('complete', screens == 1)
        merged = dict(fields, deck_complete=complete, deck_screens=screens)
        if not complete:
            self.s.recover('missing_fields', f"{page} 拼接未通过，保留首屏 {len(fields['cards'])} 张。{scan['problems']}")
        elif screens > 1:
            merged['cards'] = scan['cards']
            self.s.note(f"{page} 共 {screens} 屏，合计 {len(merged['cards'])} 张")
        self.s.state.page_fields = merged
        return complete and screens > 1

    @staticmethod
    def _card_op_cancel():
        from . import hif

        try:
            for label in hif.screen_texts(hif.device.screenshot()):
                if 'キャンセル' in label.text and label.rect.center.y > 1050:
                    return label.rect.center
        except _CONTROL:
            raise
        except Exception as error:
            log.warning('取消按钮未读到。%s', error)
        return None

    @staticmethod
    def _cancel_card_op(point):
        from . import hif, card_ops

        hif.ops.dispatch(hif.device.click, point)
        card_ops.confirm_skip_after_cancel(shoot=hif.device.screenshot, click=hif.device.click)

    def _forget_remove_failures(self):
        self.op_failed.pop('remove', None)

    def on_skill_card_removal(self, ctx):
        self._card_event(_REMOVE, ctx, 'remove_card')

    def on_skill_card_enhance(self, ctx):
        self._card_event(_ENHANCE, ctx, 'enhance_card')

    def _card_event(self, page, ctx, executor_name):
        self._forget_remove_failures()
        try:
            return self._card_event_step(page, ctx, executor_name)
        finally:
            self._forget_remove_failures()

    def _read_card_op(self, page, region, failed):
        from . import hif

        for attempt in range(self.CARD_WAIT_REREADS + 1):
            for _ in range(self.CHANGE_OBSERVE_TRIES):
                obs = self.s.observe(scene=page)
                if self.s.state.page_fields.get('cards'):
                    break
                hif.sleep(.5)
            self._scan_change_deck(region, page)
            fields = self.s.state.page_fields.copy()
            if failed:
                fields['cards'] = [row for row in fields.get('cards') or () if row.get('card_id') not in failed]
            if fields.get('cancelable') is None:
                fields['cancelable'] = self._card_op_cancel() is not None
            self.s.state = replace(self.s.state, page_fields=fields)
            decision = self.deciders.decide(page, self.s.state)
            if decision.action.kind is not ActionKind.WAIT:
                return obs, decision, fields['cancelable']
            if attempt == self.CARD_WAIT_REREADS:
                return self._stop(page, f'必选页重读 {attempt} 次仍在等待，{decision.reason}', obs=obs, decision=decision)
            self.s.record(obs, decision=decision)
            hif.sleep(self.CARD_WAIT_INTERVAL)

    def _card_event_step(self, page, ctx, executor_name):
        from agent.production.brain import deciders

        from . import card_ops

        if page not in deciders.PAGES:
            return self._stop(page, '决策器不支持这张改牌页')
        kind = 'enhance' if page == _ENHANCE else 'remove'
        failed = self.op_failed.setdefault(kind, set())
        while True:
            start = time.monotonic()
            obs, decision, cancelable = self._read_card_op(page, card_ops.CARD_OP_REGION[kind], failed)
            args = decision.action.args
            target = args.get('card_id') or args.get('remove_card_id')
            if args.get('cancel') or not target:
                if not cancelable:
                    return self._stop(page, f'无操作对象且没有「キャンセル」，{decision.reason}', obs=obs, decision=decision)
                self._cancel_card_op(self._card_op_cancel() or self.CARD_OP_CANCEL_XY)
                return _receipt(self.s, start, page, obs, decision)

            execute = getattr(card_ops, executor_name, None)
            if execute is None:
                return self._stop(page, f'缺少执行器 {executor_name}', obs=obs, decision=decision)
            options = {}
            if kind == 'remove' and getattr(self, '_arena_training', None):
                if type(args.get('upgrade')) is not int:
                    raise ResumeBlocked('竞技场练卡：未确认要删除的强化等级，不按卡名替代。')
                options['exact_grade'] = args['upgrade']
            done = bool(execute(ctx, target, **options))
            _receipt(self.s, start, page, obs, decision, ok=done, error=None if done else f'{executor_name} 未完成')
            if done:
                return
            failed.add(target)
            if len(failed) <= 2:
                self.s.recover('tap_no_effect', f'{executor_name} 未完成，排除 {target} 后重新决策')
                continue
            cancel = self._card_op_cancel()
            if cancel is None:
                return self._stop(page, f'{executor_name}({target}) 没完成（读不出 / 选中不符）', decision=decision)
            self._cancel_card_op(cancel)
            self.s.recover('tap_no_effect', f'{executor_name} 无法完成，已取消。{sorted(failed)}')
            return

    def _stage1_x(self, pick):
        """根据识别序号查卡面中心，三列和四列共用同一规则。"""
        for row in self.s.state.page_fields.get('candidates') or ():
            if row.get('index') == pick:
                return float(row['center'][0]) if row.get('center') else None
        return None

    def _change1_key(self):
        offers = self.s.state.page_fields.get('candidates') or ()
        return tuple((row.get('card_id'), row.get('upgrade')) for row in offers)

    def _change_control(self, decision, pick):
        """策略可在提交前接管重抽或排除。返回 True 时不点击候选，不进入换出页。"""
        return False

    def _take_exchange_offer(self):
        from . import hif, card_ops

        start = time.monotonic()
        for attempt in range(self.CHANGE1_DECIDE_RETRIES + 1):
            obs = self.s.observe(scene=_OFFER)
            decision = self.deciders.decide(_OFFER, self.s.state)
            if decision.action.kind is ActionKind.CHANGE_CARD or attempt == self.CHANGE1_DECIDE_RETRIES:
                break
            self.s.record(obs, decision=decision, timings_ms=_timings(start))
            hif.sleep(self.CHANGE1_DECIDE_WAIT)

        # 只采纳能形成新换入决策的读数。复核失败时保留上一条已接受的指令。
        if decision.action.kind is ActionKind.CHANGE_CARD:
            key = self._change1_key()
            if key:
                for _ in range(self.CHANGE1_STABLE_TRIES):
                    hif.sleep(self.CHANGE1_DECIDE_WAIT)
                    check = self.s.observe(scene=_OFFER)
                    refreshed = self._change1_key()
                    if refreshed == key:
                        break
                    updated = self.deciders.decide(_OFFER, self.s.state)
                    if updated.action.kind is not ActionKind.CHANGE_CARD:
                        break
                    decision.warnings.append(f'换入候选变化，按新画面重新决策。{key} → {refreshed}')
                    self.s.record(obs, decision=decision, timings_ms=_timings(start))
                    key, obs, decision = refreshed, check, updated
            args = decision.action.args
        else:
            args = {}
            decision.warnings.append('未识别换入候选，沿用第 0 格，换出另行决策')

        pick = int(args.get('pick_index') or 0)
        if self._change_control(decision, pick):
            return None
        if getattr(self, '_arena_training', None):
            offers = self.s.state.page_fields.get('candidates') or ()
            if (decision.action.kind != ActionKind.CHANGE_CARD or args.get('pick_index') != pick
                    or not 0 <= pick < len(offers) or offers[pick].get('index') != pick
                    or not offers[pick].get('card_id') or self._change1_key() != key):
                raise ResumeBlocked('竞技场练卡：换入候选位置或卡名不稳定，不使用默认格。')
        entered = card_ops.change_stage1(None, pick, x=self._stage1_x(pick))
        error = dict(ok=False, error='阶段 1 超时没进入阶段 2') if entered is False else {}
        _receipt(self.s, start, _OFFER, obs, decision, **error)
        return bool(args.get('cancel'))

    def _exchange_grid(self, start):
        from agent.production.vision import scene

        from . import hif, card_ops

        for _ in range(self.CHANGE_OBSERVE_TRIES):
            try:
                current = scene.classify_current().scene
            except _CONTROL:
                raise
            except Exception:
                current = 'unknown'
            if current in (_TARGET, 'unknown'):
                obs = self.s.observe(scene=_TARGET)
                if self.s.state.page_fields.get('cards'):
                    return obs, False
            hif.sleep(.5)

        obs = self.s.observe(scene=_TARGET, fields=False)
        if self.s.state.page_fields.get('cards'):
            return obs, False
        try:
            late = card_ops.confirm_change_dialog(hif.device.screenshot())
        except NoActiveDevice:
            late = False
        if late:
            # 只有确认动作已发出。RouteSession 会清除旧候选并标记待复核，不生成第二笔换牌事件。
            self.s.recover('dialog', '已补发上次换牌的延迟确认')
            action = Action(ActionKind.CHANGE_CARD, dict(stage=2, confirm_late=True))
            checked = self.s.verify(action, page_before=_TARGET, taps=[], retries=0)
            self.s.record(obs, execution=checked, timings_ms=_timings(start))
            return obs, True
        for _ in range(self.CHANGE_EMPTY_REREADS):
            hif.sleep(1.)
            obs = self.s.observe(scene=_TARGET)
            if self.s.state.page_fields.get('cards'):
                break
        return obs, False

    def _exchange_after_cancel(self, obs, decision, args):
        """第一次允许退出。反复返回时让原策略在可见卡格和牌组中依次找非保护牌。"""
        self._change_cancels = getattr(self, '_change_cancels', 0) + 1
        if self._change_cancels == 1:
            return {'cancel': True}
        if getattr(self, '_arena_training', None):
            raise ResumeBlocked('竞技场练卡：取消后仍在换出页，不强制替换保护牌。')
        if self._change_cancels > self.CHANGE_FORCED_MAX + 1:
            return self._stop(_TARGET, f'强制换出 {self.CHANGE_FORCED_MAX} 次后仍回到换卡页', obs=obs, decision=decision)

        from agent.production.brain import deciders

        state = self.s.state
        chosen = deciders.choose_card_to_change(state.page_fields.get('cards') or [], None)
        if chosen is None:
            known = self.deciders.produce_state(state)
            if known is not None and known.deck:
                cards = list(known.deck)
            else:
                # 保留原始账本与已确认牌组的区别，前者不能按张数解除副本保护。
                cards = [c if isinstance(c, dict) else dict(card_id=getattr(c, 'card_id', None), upgrade=getattr(c, 'upgrade', 0))
                         for c in (state.produce or {}).get('deck') or ()]
            chosen = deciders.choose_card_to_change(cards, None) if cards else None
            if chosen is None:
                return self._stop(_TARGET, '取消后又回到换卡页，没有可换出的非保护卡', obs=obs, decision=decision)
            args['remove_index'] = None
            decision.warnings.append(f'首屏无法换出，采用账本中的 {chosen}')
        decision.warnings.append(f'取消后再次返回，改换出非保护卡 {chosen}')
        self.s.recover('tap_no_effect', f'取消未能离开，按规则换出 {chosen}')
        args.pop('cancel', None)
        return dict(args, remove_card_id=chosen)

    def _exchange_target(self, obs, decision, decline, *, allow_substitution=True):
        args = decision.action.args.copy() if decision.action.kind is ActionKind.CHANGE_CARD else {'cancel': True}
        if decline:
            decision.warnings.append('换入阶段已决定取消')
        if decline or args.get('cancel'):
            args = self._exchange_after_cancel(obs, decision, args)
        else:
            self._change_cancels = 0

        step = (self.s.state.produce or {}).get('step')
        if getattr(self, '_change_missing_key', object()) != step:
            self._change_missing_key, self._change_missing = step, {}
        missing = self._change_missing
        target = args.get('remove_card_id')
        if getattr(self, '_arena_training', None) and not args.get('cancel'):
            if not target or target in missing or type(args.get('remove_upgrade')) is not int:
                raise ResumeBlocked('竞技场练卡：未核实换出卡和强化等级，不换出其他卡。')
            return args
        if not allow_substitution or not target or target not in missing:
            return args
        if len(missing) > self.CHANGE_FORCED_MAX:
            return self._stop(_TARGET, f"换卡页找不到决策要换的卡（{', '.join(missing)}）", obs=obs, decision=decision)

        from agent.production.brain import deciders

        shown = self.s.state.page_fields.get('cards') or ()
        cell = deciders.choose_cell_to_change([c for c in shown if c.get('card_id') not in missing])
        if not cell or not cell.get('card_id'):
            return self._stop(_TARGET, f'换卡页找不到 {target}，没有别的可换出的非保护卡', obs=obs, decision=decision)
        decision.warnings.append(f"详情栏找不到 {target}，改换出 {cell['card_id']}")
        return dict(args, remove_card_id=cell['card_id'], remove_index=cell.get('index'), remove_upgrade=cell.get('upgrade'))

    def on_skill_card_change(self, ctx=None, *, stage=None):
        from . import card_ops

        stage = ctx.stage if stage is None else stage
        decline = stage == 1 and self._take_exchange_offer()
        if decline is None:
            return
        start = time.monotonic()
        obs, confirmed = self._exchange_grid(start)
        if confirmed:
            return
        whole = self._scan_change_deck()
        decision = self.deciders.decide(_TARGET, self.s.state)
        args = self._exchange_target(obs, decision, decline)
        cancel = bool(args.get('cancel'))
        target = args.get('remove_card_id')
        # 多屏序号不代表当前屏位置，同名牌仍按强化程度查找。
        changed = card_ops.change_stage2(None, 0, card_id=target, cancel=cancel,
                                         remove_index=None if whole else args.get('remove_index'),
                                         remove_upgrade=args.get('remove_upgrade'),
                                         **({'exact_grade': True} if getattr(self, '_arena_training', None) else {}))
        if cancel:
            if not decision.action.args.get('cancel'):
                decision = replace(decision, action=Action(ActionKind.CHANGE_CARD, args))
            return _receipt(self.s, start, _TARGET, obs, decision)
        if not changed:
            if target and target == card_ops.LAST_MISSING:
                self._change_missing[target] = self._change_missing.get(target, 0) + 1
            return _receipt(self.s, start, _TARGET, obs, decision, ok=False, error='换卡未完成（见 card_ops 日志与 stage2 帧）')

        self._change_missing = {}
        actual = card_ops.LAST_CHANGED or {}
        upgrade = args.get('remove_upgrade')
        if actual.get('card_id') == target and type(actual.get('upgrade')) is int:
            # 执行侧在连续找不到指定等级后可能选中同名的另一份。日志不能沿用原格号。
            if upgrade is not None and upgrade != actual['upgrade']:
                decision.warnings.append(f"计划换出 {target} +{upgrade}，实际换出 +{actual['upgrade']}")
                args.pop('remove_index', None)
                if 'upgrade' in args:
                    args['upgrade'] = actual['upgrade']
            upgrade = actual['upgrade']
        args.pop('cancel', None)
        args.update(stage=2, remove_card_id=target, remove_upgrade=upgrade)
        if decision.action.kind is not ActionKind.CHANGE_CARD or decision.action.args != args:
            decision = replace(decision, action=Action(ActionKind.CHANGE_CARD, args))
        _receipt(self.s, start, _TARGET, obs, decision, ok=True, error=None)
