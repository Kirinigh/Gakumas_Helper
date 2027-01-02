"""One opt-in Switch transaction per HIF side, including bounded retries and resume."""

from agent.production.vision import ocr, deck, arena_switch_deck
from agent.production.runtime import nav, opening
from agent.production.loop.errors import ResumeBlocked
from agent.production.brain.arena_switch import BY_CARD, SwitchPlan

from .inventory_account import formation_profile
from .arena_switch_panel import SwitchBoard, blocked
from .cultivation_formation import _inventory_store


class ReopenFinals(ResumeBlocked):
    """Exit the first, unpaid opening before leaving for the Switch panel."""


def _stats(frame):
    from .hif_campaign import _memory_sample

    if not opening.on_start_confirm(frame) or frame.has_dialog:
        blocked('无法核实本战开始确认页。')
    result = _memory_sample(frame.img, frame.boxes, lambda im: ocr.ocr_boxes(im, scale=1.5))
    if not result or len(result) != 3 or any(not 0 < n < 10000 for n in result):
        blocked('未读全选拔存档的三项属性。')
    return list(result)


def _selected(rt, run, expected, removing):
    from .exam_deck import exam_deck_card_reader
    from .arena_qualifier import review_selected

    stats = _stats(rt.screen.shot())
    if expected and expected['stats'] != stats:
        blocked('本战选中的回忆与切换前属性不同。')
    held, pages = review_selected(rt, run, deck=True)
    try:
        date = arena_switch_deck.saved_date(pages['basic'])
        if expected and expected['date'] != date:
            blocked('本战选中的回忆与切换前日期不同。')
        read = exam_deck_card_reader(deck.match_grid_card, run.job.plan_type)
        grid = arena_switch_deck.verify_grid(pages['cards'][-1], run.cards.rows, read,
                                            original=expected['grid'] if expected else None,
                                            excluded=removing)
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        blocked(f'未核实完整的选拔存档（{exc}）。')
    if _stats(rt.screen.shot()) != stats:
        blocked('回忆详情返回后属性已改变。')
    return held, dict(stats=stats, date=date, grid=grid)


def _restore(rt, store, level, names, saved):
    original = saved['original']
    if not isinstance(original, dict) or not saved.get('trace'):
        blocked('未找到可信的原始设置。')
    for key, cid in original.items():
        pair = BY_CARD.get(key)
        if (not pair or pair.left != key or pair.level > level or cid not in (key, pair.right)
                or key not in names or pair.right not in names):
            blocked('原始设置和当前账号可切换范围不一致。')
    if original:
        board = SwitchBoard(rt, names, level)
        current = board.read(original)
        board.apply(current, original)
    store.clear_arena_switch(saved['trace'])


class SwitchSession:
    def __init__(self, run, chain):
        self.run = run
        self.chain = chain
        self.report = run.receipts.report
        self.trace = self.report['trace_run']
        self.state = run.state.setdefault('switch', {})
        self.plan = None
        self.fresh_account = None
        if self.state and self.state.get('phase') != 'restored':
            self.plan = SwitchPlan.build(run.job, self.state['level'])
            if self.state.get('pending'):
                blocked('上一次保存回执未核实。回到首页后重新开始练卡，将先按原设置复核恢复。')
            active = self.plan.validate(self.state['active'])
            if self.state['phase'] == 'qualify' and 'main' not in self.report.get('starts', {}):
                run.plan.switch_junk = self.plan.disposable(active)

    def _record(self, **data):
        self.state.update(data)
        self.run.save()

    def _account(self, rt):
        account, level = formation_profile(rt)
        if not account or self.chain.setdefault('switch_account', account) != account:
            blocked('连续练卡的账号改变，不改动当前设置。')
        if level < self.state.get('level', 0):
            blocked('个人资料等级与之前的记录冲突。')
        return account, level

    def _apply(self, store, board, stage, current, desired):
        change = self.plan.changed(current, desired)
        if not current:
            self._record(active={}, phase=stage, pending=None)
            return
        if change:
            self.run.message(('选拔' if stage == 'qualify' else '本战') + '切换：' + change)
        changed = [k for k in current if current[k] != desired[k]]
        # Only the account store holds the player's original settings. No P-ID in a task report.
        store.bind_arena_switch(self.trace, current, changed)
        self._record(pending=dict(stage=stage, desired=desired))
        board.apply(current, desired)
        self._record(active=desired, phase=stage, pending=None)

    def qualify(self, rt):
        if self.report.get('starts') or self.state:
            blocked('选拔已开局或切换已有记录，不重复操作。')
        account, level = self._account(rt)
        self.fresh_account = account
        with _inventory_store(account) as store:
            prior = store.arena_switch_original()
            if prior:
                if prior.get('trace') == self.trace:
                    blocked('发现本次任务未完成的切换记录。')
                _restore(rt, store, level, self.run.plan.names, prior)
                self.run.message('已先恢复此账号上一次中断的 Switch 设置。')
            try:
                self.plan = SwitchPlan.build(self.run.job, level)
            except ValueError as exc:
                blocked(str(exc))
            self.run.message(f'PLv {level} · 当前方案可切换 {len(self.plan.pairs)} 组。')
            board = SwitchBoard(rt, self.plan.names, level)
            current = board.read(self.plan.pairs)
            chosen = self.plan.qualify(current)
            self._record(level=level)
            self._apply(store, board, 'qualify', current, chosen)
        self.run.plan.switch_junk = self.plan.disposable(chosen)

    def _original(self, store):
        saved = store.arena_switch_original()
        if not saved or saved.get('trace') != self.trace:
            blocked('没有找到当前账号的同局 Switch 原设，未操作。')
        return saved

    def prepare_final(self, rt, latest):
        """Before re-entry, save the actual identity. After it, require positive per-copy evidence."""
        from .arena_qualifier import review_selected

        phase = self.state.get('phase')
        cards = self.run.cards.rows
        if not self.plan or phase not in ('qualify', 'main') or self.state.get('pending'):
            blocked('缺少本局选拔切换回执。')
        if phase == 'main':
            removing = set(self.state['excluded'])
            enabled = self.plan.validate(self.state['active'])
            if (enabled != self.state.get('finals') or not removing or removing & (self.plan.protected | self.plan.bridge)
                    or not removing <= {r['card_id'] for r in cards}
                    or not removing <= {self.plan.pairs[key].other(cid) for key, cid in enabled.items()}):
                blocked('保存的排除卡与本战 Switch 方案不一致。')
            held, checked = _selected(rt, self.run, self.state['memory'], removing)
            if checked != self.state['memory'] or not self.run.cards.matches(latest):
                blocked('切换后存档与原选拔不一致。')
            effective = [c for c in cards if c['card_id'] not in removing]
            self._record(verified=True)
            self.run.message(f'已确认 {len(cards) - len(effective)} 张「制限」，'
                             f'实际带入 {len(effective)} 张，杂卡 {self.run.plan.count(effective)["junk"]} 张。')
            return held, effective
        if not self.run.plan.switch_junk or not self.run.plan.goals:
            return (review_selected(rt, self.run) if self.run.plan.minimum_items else self.run.items), cards
        if not self.run.cards.matches(latest):
            blocked('选拔末场牌组未读全，不按预计切换结果放行。')
        current = self.state['active']
        try:
            desired = self.plan.finals(current, cards)
        except ValueError as exc:
            blocked(str(exc))
        removing = sorted(current[k] for k in current if current[k] != desired[k])
        if not removing:
            return (review_selected(rt, self.run) if self.run.plan.minimum_items else self.run.items), cards
        held, memory = _selected(rt, self.run, None, ())
        remaining = [c for c in cards if c['card_id'] not in removing]
        possible = self.run.plan.evaluate(remaining, held, deck_known=True, events_known=True)
        if possible['passed'] is not True:
            # Removing only non-goal cards cannot rescue the run. Reject on actual evidence.
            return held, cards
        self.run.message(f'选拔杂卡 {self.run.plan.count(cards)["junk"]} 张，切换后预计 {possible["junk"]} 张，待回读。')
        self._record(memory=memory, excluded=removing, finals=desired, verified=False)
        raise ReopenFinals('等待在本战开始前切换并复核选拔存档。')

    def change_for_finals(self, rt):
        if ('main' in self.report['starts'] or self.run.receipts.pending or self.state.get('phase') != 'qualify'
                or not self.state.get('memory') or not self.state.get('excluded')):
            blocked('不满足切换前的选拔回执要求。')
        if _stats(rt.screen.shot()) != self.state['memory']['stats']:
            blocked('离开前选拔存档已改变。')
        account, level = self._account(rt)
        with _inventory_store(account) as store:
            self._original(store)
            # The HIF shortcut needs no AP. Mode selection is still owned by CultivationOpening.
            if opening.enter_produce(rt, new=True) != 'new':
                blocked('未确认培育剧本入口。')
            opening.select_hif(rt)
            board = SwitchBoard(rt, self.plan.names, level)
            current = board.read(self.plan.pairs)
            if current != self.state['active']:
                blocked('选拔期间已有手动修改，不覆盖当前设置。')
            self._apply(store, board, 'main', current, self.state['finals'])
        self.report['qualifier_memory'] = self.state['memory']['stats']
        self.run.plan.switch_junk.clear()
        self.run.save()
        return tuple(map(str, self.report['qualifier_memory']))

    def check_start(self, frame, segment):
        if not self.plan or self.state.get('pending') or self.state.get('phase') not in ('qualify', 'main'):
            blocked('缺少已核实的 Switch 设置，不开局。')
        if segment == 'qualify' and self.state['phase'] != 'qualify':
            blocked('当前设置不是选拔方案。')
        if segment == 'main' and self.state.get('excluded'):
            if (self.state['phase'] != 'main' or not self.state.get('verified')
                    or _stats(frame) != self.state['memory']['stats']):
                blocked('开局前未确认原存档和实际受限卡。')

    def started(self):
        self.run.plan.switch_junk.clear()
        if self.state.get('verified'):
            # Retain acquisition grades for survivors. Never convert a removed card to its mate.
            excluded = set(self.state['excluded'])
            rows = self.run.cards.rows
            rows[:] = [c for c in rows if c['card_id'] not in excluded]

    def finish(self, rt):
        if not self.state or self.state.get('phase') == 'restored':
            return
        if self.plan is not None and not self.plan.pairs and self.state.get('active') == {}:
            self._record(phase='restored')
            return
        if any(r.get('sdk_success') is not True or type(r.get('job_id')) is not int or r['job_id'] <= 0
               for r in self.report['starts'].values()):
            blocked('开局回执未核实，保留原设记录，未离开当前画面。')
        frame = rt.screen.shot()
        if (self.run.receipts.pending or frame.has_dialog or not (nav.at_home(frame)
                or opening.on_finals_page(frame) and nav.home_button(frame)
                or opening.at_produce_scenario(frame) and nav.home_button(frame))):
            blocked('未确认可返回首页，原设置已留存，暂缓恢复。')
        account, level = self._account(rt)
        with _inventory_store(account) as store:
            saved = self._original(store)
            _restore(rt, store, level, self.run.plan.names, saved)
        self._record(phase='restored', pending=None, active={**self.state.get('active', {}), **saved['original']})
        self.run.message(f'Switch 已恢复本次改动的 {len(saved["original"])} 组，其他组保持原状。')
