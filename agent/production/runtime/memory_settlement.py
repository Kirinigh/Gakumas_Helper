"""Final memory selection. The existing Maa run report owns every pending action."""

from ..brain import farm
from ..vision import memory_result as view
from .memory_scan import _unchanged, inspect_memory, same_candidate
from ..loop.errors import ResumeBlocked
from ..brain.memory_targets import temporary_title

_WAIT_SECONDS = 18.


def _after_memory(frame):
    if frame.has_dialog or view.busy(frame) or view.resembles_result(frame.texts):
        return False
    words = {view.label(row) for row in frame.texts if row.conf >= .85}
    return 'プロデュース完了' in words or {'ファン数', '獲得アイテム'} <= words


def _stop(reason):
    raise ResumeBlocked('回忆结算：' + reason)


def current(rt):
    mode = getattr(getattr(getattr(rt, 'session', None), 'trace', None), 'mode', None)
    if mode in ('main', 'hajime', 'nia'):
        return getattr(getattr(rt, 'raw_device', None), 'memory_settlement', None)


class MemorySettlement:
    def __init__(self, receipts, plan, book, identity, log):
        self.receipts, self.plan, self.book, self.log = receipts, plan, book, log
        self.state = receipts.report.setdefault('memory_settlement', dict(
            settings=plan.settings(), identity=identity, phase='ready', results=[], attempts=[], actions=[]))
        if self.state['settings'] != plan.settings() or self.state['identity'] != identity:
            _stop('同局已有回忆记录，请使用原目标、额度和选留规则续跑。')
        # Older results contain cached hit counts. Do not let a lesson-only
        # grade decide a future ticket or the winner among multiple candidates.
        if self.active and self.phase not in ('advancing', 'manual', 'review'):
            for result in self.state['results']:
                old = result.get('memory') or {}
                if temporary_title(old.get('inherited') or '') or any(map(temporary_title, old.get('stage') or ())):
                    _stop('旧候选含临时强化，无法自动用券或选留，请人工核对。')
        self.wait_since = None
        self.live_open = False

    @property
    def phase(self):
        return self.state['phase']

    @property
    def active(self):
        return self.phase not in ('ready', 'complete')

    def drive(self, rt, step, timeout, label):
        """The stock retry and popup handlers must not own a pending debit."""
        from . import interrupts

        original = getattr(rt, 'interrupts', ())

        def scoped(frame, runtime):
            if self.active or self.phase == 'ready' and view.resembles_result(frame.texts):
                interrupts.stop_notice(frame, runtime)
                if frame.img.shape[:2] != (1280, 720):
                    _stop('等待核对时画面方向已变化。')
                if frame.has_dialog and any('通信エラー' in view.label(r) for r in frame.texts):
                    _stop('等待核对时发生通信错误，不自动重试。')
                return None
            return interrupts.check(frame, runtime, original)

        scoped.streak_exempt = True
        rt.interrupts = (scoped,)
        try:
            return rt.drive(step, timeout, label)
        finally:
            rt.interrupts = original

    def _save(self, phase, **fields):
        self.state.update(phase=phase, **fields)
        try:
            self.receipts.persist()
        except (OSError, ValueError, TypeError) as exc:
            raise ResumeBlocked('回忆结算：无法保存当前操作，停止派发。') from exc
        self.wait_since = None

    def _message(self, text):
        self.log(dict(event='memory_settlement', message='回忆结算：' + text))

    def _wait(self, rt, reason):
        if self.wait_since is None:
            self.wait_since = rt.clock()
        if rt.clock() - self.wait_since >= _WAIT_SECONDS:
            _stop(reason + '，请人工核对。')
        rt.sleep(.25)

    def _send(self, rt, action, point, check, phase, **data):
        """Recheck the exact control after GuardedDevice's potential refresh."""
        if point is None:
            _stop('当前画面没有唯一的操作目标。')

        def submit(x, y, dispatch):
            if check(rt.screen.frame) != (x, y):
                _stop('发送前目标或费用已变化，未点击。')
            row = dict(action=action, job_id=None, sdk_success=None, dispatch='pending', **data)
            self.state['actions'].append(row)
            self._save(phase)
            device = self.receipts.device
            before = device.last_dispatch
            try:
                dispatch(x, y)
            finally:
                receipt = device.last_dispatch
                if receipt is not None and receipt is not before:
                    row['dispatch'] = receipt.status
                if row['dispatch'] != 'succeeded':
                    self.receipts.persist()
            self.receipts.accept(row, before, (x, y))

        rt.device.tap_with_receipt(*point, submit)

    def _on_page(self, rt, page, action, name, phase, **data):
        last = rt.screen.frame

        def check(frame):
            fresh = view.read_page(frame)
            if same_candidate(page, fresh) and (frame is last or _unchanged(last, frame, fresh)):
                return getattr(fresh, name)

        self._send(rt, action, getattr(page, name), check, phase, **data)

    def _dialog(self, rt, frame):
        attempt = self.state['attempts'][-1]
        if not self.live_open:
            _stop('上次再生成请求尚未核实，不自动确认或重发。')
        cancel = view.cancel_point(frame)
        if cancel is None:
            return self._wait(rt, '没有读到完整的再生成确认框')
        quote = view.ticket_quote(frame)
        if quote is not None:
            self._verify_stock(quote.owned)
        budget = self.plan.tickets - self._reserved()
        if quote is None or quote.cost > budget:
            attempt['cancel_reason'] = 'unverified_price_or_balance' if quote is None else 'ticket_limit'
            if quote is not None:
                attempt['quoted_cost'] = quote.cost
                attempt['owned'] = quote.owned
            self._send(rt, 'cancel', cancel, view.cancel_point, 'cancelling')
            self._message('券价、持有量或额度不满足，已请求取消。')
            return

        # Two fresh reads, including the same price, stock and button row.
        fresh = rt.screen.shot()
        if view.ticket_quote(fresh) != quote:
            _stop('券价或持有量变化，未确认。')
        attempt.update(cost=quote.cost, owned=quote.owned, charged=None)
        self._send(rt, 'ticket', quote.confirm,
                   lambda current: quote.confirm if view.ticket_quote(current) == quote else None,
                   'rerolling', cost=quote.cost, owned=quote.owned)
        self.live_open = False

    def _reserved(self):
        # The confirmed price stays reserved even without a later balance.
        return sum(a.get('cost', 0) for a in self.state['attempts'])

    def _verify_stock(self, stock):
        if stock is None:
            return
        for attempt in reversed(self.state['attempts']):
            if attempt.get('effective') is not True:
                continue
            # The next quote must corroborate an already observed balance,
            # too. A stale pre-charge modal can otherwise spend twice.
            if attempt['owned'] - stock != attempt['cost']:
                self._save('review', conflicting_stock=stock)
                _stop('券余额与上次费用不符，不再用券。')
            if attempt.get('charged') is None:
                attempt.update(charged=attempt['cost'], balance_after=stock)
                self.receipts.persist()
            return

    def _record(self, rt, frame, page):
        memory = inspect_memory(rt, frame, page, self.book, self.plan)
        evaluation = self.plan.evaluate(memory)
        results = self.state['results']
        index = page.index or 0
        if index > len(results):
            _stop('缺少先前候选记录。')
        if index < len(results) and results[index]['satisfied'] is None:
            old = results[index]['memory']
            if any(value is not None and evaluation['memory'].get(key) != value for key, value in old.items()):
                _stop('上次已核实的部分内容发生变化，请人工比对。')
        if index == len(results) or results[index]['satisfied'] is None:
            results[index:index+1] = [evaluation]
            self._save('evaluated')
            if self.plan.targets:
                self._message(f'第 {index + 1} 份命中 {evaluation["hits"]}/{len(self.plan.targets)} 项。')
            if self.plan.requested('pitems'):
                missing, pending = [], []
                for target, matched in zip(self.plan.targets, evaluation['matches'], strict=True):
                    if target.group == 'pitems' and matched is not True:
                        (pending if matched is None else missing).append(target.text)
                if pending:
                    self._message('舞台 P 道具待核实：' + '、'.join(pending))
                if missing:
                    self._message('舞台未继承：' + '、'.join(missing))
                if not (pending or missing):
                    self._message('指定的舞台 P 道具已全部继承。')
            if 'coverage' in evaluation:
                if self.plan.requested('stage'):
                    self._message(f'舞台目标已命中 {evaluation["coverage"]} 张，未满足或待核对 {evaluation["remaining"] or "无"}。')
                if evaluation['excess']:
                    self._message('超过精确张数：' + '、'.join(evaluation['excess']))
                if summary := evaluation.get('stats'):
                    result = evaluation["memory"]["stats"]
                    if summary["met"] is None:
                        self._message('本份属性或最大体力未读全。')
                    else:
                        total = f'，合计 {summary["combined"]}' if summary["combined"] else ''
                        self._message(f'本份 Vo / Da / Vi / 最大体力 {result}，最低 {summary["minimum"]}{total}。')
                        if not summary["met"]:
                            self._message('属性或体力未达标，再生成无法补齐，保留本局用券额度。')
        elif evaluation != results[index]:
            _stop('复读结果与之前的候选不一致。')
        if evaluation['satisfied'] is None:
            _stop('目标信息没有读全，不用券也不确认选留。')
        return evaluation

    def _decide(self, rt, page, result):
        attempts = self.state['attempts']
        if any(a.get('effective') is not True for a in attempts):
            _stop('上次操作尚未核实，不重新发起再生成。')
        limits = (len(attempts) < self.plan.attempts and self._reserved() < self.plan.tickets
                  and result.get('reroll_possible', True))
        if not result['satisfied'] and limits and bool(page.reroll) != bool(page.remaining):
            _stop('再生成按钮与剩余次数无法同时核实。')
        if not result['satisfied'] and limits and page.remaining and page.reroll:
            current = rt.screen.shot()
            actual = view.read_page(current)
            if not same_candidate(page, actual) or actual.reroll != page.reroll:
                _stop('再次核对时回忆页面已变化。')
            self._record(rt, current, actual)
            attempts.append(dict(before=page.remaining, effective=None))
            self._on_page(rt, actual, 'open', 'reroll', 'quoting')
            self.live_open = True
            return
        self._select(rt, page)

    def _select(self, rt, page):
        results = self.state['results']
        wanted = 0 if len(results) == 1 else self.plan.winner(results)
        if wanted is None:
            self._save('manual')
            self._message('请在游戏中选择要保留的回忆并按「次へ」，助手等待结算。')
            return
        self.state['wanted'] = wanted
        if (page.index or 0) == wanted:
            self._finish(rt, page)
        else:
            self._navigate(rt, page, wanted)

    def _navigate(self, rt, page, wanted, *, phase='switching'):
        if page.index is None:
            _stop('无法确认回忆候选编号。')
        direction = 1 if page.index < wanted else -1
        self.state['expected_index'] = page.index + direction

        def check(frame):
            actual = view.read_page(frame)
            if same_candidate(page, actual):
                return view.arrow_point(frame, actual, direction)

        self._send(rt, 'switch', check(rt.screen.frame), check, phase,
                   source=page.index, target=page.index + direction)

    def _finish(self, rt, page):
        # A candidate number alone does not prove that its content has caught
        # up with the selector animation. Re-read before committing Next.
        fresh = rt.screen.shot()
        actual = view.read_page(fresh)
        if not same_candidate(page, actual):
            _stop('选留前画面发生变化。')
        self._record(rt, fresh, actual)
        self._on_page(rt, actual, 'next', 'forward', 'advancing', index=self.state['wanted'])

    def _new_result(self, rt, frame, page):
        attempt = self.state['attempts'][-1]
        if page is None:
            point = view.completion_point(frame)
            if point and not attempt.get('completion_tapped'):
                attempt['completion_tapped'] = True
                self._send(rt, 'completion', point, view.completion_point, 'rerolling')
                return
        expected = len(self.state['results'])
        left = attempt['before'] - 1
        if not page or page.index is None or page.index != expected and (
                self.phase == 'revealing' or page.index != expected - 1 or page.remaining == attempt['before']):
            return self._wait(rt, '未核实再生成后的新候选，不重发')
        if page.remaining != left and not (left == 0 and page.remaining is None and not page.reroll):
            _stop('再生成后的剩余次数与记录不一致。')
        actions = [action for action in self.state['actions'] if action['action'] == 'ticket']
        if len(actions) != expected or actions[-1]['sdk_success'] is not True:
            _stop('上次用券缺少有效派发回执，不重新确认。')
        if page.index != expected:
            # Some selections can still be on the previous result. Only
            # advance a visible selector after the remaining count changed.
            return self._navigate(rt, page, expected, phase='revealing')
        attempt['effective'] = True
        stock = view.ticket_stock(frame.texts)
        if stock is None and any('再生成チケット' in s and ('所持' in s or '保有' in s) for s in view.lines(frame.texts)):
            self._save('review')
            _stop('券余额显示不完整或存在多项，不再用券。')
        self._verify_stock(stock)
        self._save('reading', remaining=page.remaining)
        self._message('已看到新的回忆候选。')

    def _manual_or_next(self, rt, frame, at_home):
        if _after_memory(frame):
            if self.phase == 'manual':
                self._save('complete', manual=True, retained=None)
            else:
                if self.state['actions'][-1].get('sdk_success') is not True:
                    _stop('未取得选留回执，结果需要人工核对。')
                self._save('complete', retained=self.state['wanted'])
            return False
        if at_home:
            _stop('已返回主页，但没有观察到回忆选留后的奖励页。')
        if self.phase == 'manual':
            # No automation, including a timeout default, while the user chooses.
            rt.sleep(.5)
        else:
            self._wait(rt, '尚未确认选留后的奖励画面，不重复点击')
        return True

    def handle(self, rt, frame, *, at_home=False):
        """Return True while this screen must stay out of the generic Next/OK path."""
        if self.phase == 'complete':
            if view.resembles_result(frame.texts):
                _stop('已确认结算后又出现回忆页。')
            return False
        if self.phase in ('advancing', 'manual'):
            return self._manual_or_next(rt, frame, at_home)
        if self.phase == 'review':
            _stop('本局的券余额仍有疑问，请人工核对。')
        resembles = view.resembles_result(frame.texts)
        if self.phase in ('ready', 'generated'):
            if self.phase == 'ready' and not resembles and not farm.open_regen_dialog(frame.texts)[0]:
                return False
            if any(view.label(r) == 'メモリー生成完了' for r in frame.texts):
                if self.phase == 'ready':
                    self._save('generated')
                if point := view.completion_point(frame, initial=True):
                    self._send(rt, 'generated', point, lambda f: view.completion_point(f, initial=True), 'identifying')
                else:
                    self._wait(rt, '等待「メモリー生成完了」的 TAP')
                return True
        if view.busy(frame):
            if self.phase == 'ready':
                self._save('identifying')
            self._wait(rt, '等待回忆页面加载超时')
            return True
        if self.phase == 'quoting':
            self._dialog(rt, frame)
            return True

        page = view.read_page(frame)
        if page and page.identity != self.state['identity']:
            _stop('回忆所属偶像或歌曲与本局不符。')
        if self.phase in ('rerolling', 'revealing'):
            self._new_result(rt, frame, page)
            return True
        if page is None:
            if self.phase == 'ready':
                if farm.open_regen_dialog(frame.texts)[0]:
                    _stop('发现没有本局申请记录的再生成确认框。')
                self._save('identifying')
            self._wait(rt, '无法确认最终回忆页面')
            return True
        if 'remaining' in self.state and self.state['remaining'] != page.remaining:
            _stop('候选的剩余次数与本局记录不符。')
        if self.phase == 'switching':
            if page.index != self.state['expected_index']:
                self._wait(rt, '没有切换到预期候选')
            elif page.index != self.state['wanted']:
                self._navigate(rt, page, self.state['wanted'])
            else:
                self._finish(rt, page)
            return True
        if self.phase == 'cancelling':
            attempt = self.state['attempts'][-1]
            if page.remaining != attempt['before'] or (page.index or 0) != len(self.state['results']) - 1:
                _stop('取消后的回忆或次数有变化。')
            attempt['effective'] = False
            self._select(rt, page)
            return True
        if self.phase in ('ready', 'identifying', 'generated'):
            if page.index is not None:
                _stop('已进入候选选择，但本局缺少原结果和用券记录。')
            self._save('reading', remaining=page.remaining)
        if self.phase not in ('reading', 'evaluated'):
            _stop('未识别的回忆结算进度。')
        expected = len(self.state['results']) - int(self.phase == 'evaluated')
        if (page.index or 0) != expected:
            _stop('候选与本局进度不一致。')
        result = self._record(rt, frame, page)
        self._decide(rt, page, result)
        return True
