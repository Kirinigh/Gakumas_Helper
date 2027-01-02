"""One store transaction per action for 相談 and the HIF interval.

The caller retains the original page Run and its actual taps. Only the
confirmation owns a charge. Waiting for a later receipt never starts a new buy.
"""

import logging
from dataclasses import replace

from agent.production.vision import pages
from agent.production.produce import shop, interval
from agent.production.contracts import ActionKind
from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.frame import Frame

from .chinai77 import current_campaign

logger = logging.getLogger(__name__)


def _handle_purchase_overflow(rt, frame, hit):
    if hit.name not in ('PDRINK_MAX', 'PDRINK_MAX_CONFIRM'):
        return False
    outcome = rt.handlers[hit.name](rt, frame, hit)
    if outcome.kind == 'stop':
        raise ResumeBlocked(f'{hit.name}：{outcome.reason}')
    return True


class Purchase:
    """Observe one concrete Run, including a same-dialog confirmation retry."""

    def __init__(self, rt, runner, *args, **kwargs):
        self.rt = rt
        self.operation = runner(*args, **kwargs)
        self.receipts = getattr(getattr(rt, 'raw_device', None), 'route_receipts', None)
        self._exchange = None
        self._cancel_observed = False
        self._in_settlement = False

    def __getattr__(self, name):
        # The underlying Run owns taps, observations, calibration and elapsed time.
        return getattr(self.operation, name)

    def tap(self, point):
        receipts = self.receipts
        tap = self.operation.tap
        args = self.action.args or {}
        index = args.get('index')
        if (receipts is None or index is None or args.get('service') or tuple(point) != shop.CONFIRM_TAP
                or list(shop.EXCHANGE_TAP) not in self.taps):
            return tap(point)
        if self._in_settlement and self._exchange is not None and self._exchange is receipts.pending:
            # Only this invocation of _buy can reach its retap.
            # It has already reread the item and the still-open dialog.
            before = receipts.device.last_dispatch
            result = tap(point)
            receipts.accept(self._exchange, before, point)
            return result
        fields = self.rt.session.state.page_fields
        if self.page == shop.PAGE:
            item = shop.shelf_item(fields.get('shelf') or (), index)
        else:
            item = interval.find_item(fields, index)
        result = receipts.submit(self.rt.session, self.page, lambda: tap(point), point=point, item=item)
        self._exchange = receipts.pending
        return result

    def until(self, check, timeout, *, tick=None, min_checks=1):
        def advance(img):
            # shop._buy normally taps the animation here. A full drink
            # rack puts a selectable row under that exact tap instead.
            if pages.dialog_header(img) is not None:
                frame = Frame(img, self.rt.clock())
                if _handle_purchase_overflow(self.rt, frame, self.rt.classify(img)):
                    return
            self._in_settlement = True
            try:
                tick(img)
            finally:
                self._in_settlement = False

        settling = tick and list(shop.CONFIRM_TAP) in self.taps
        ok, image = self.operation.until(check, timeout, tick=advance if settling else tick, min_checks=min_checks)
        # Watch for late delivery after closing a stuck dialog.
        # The cancel tap alone cannot release the pending exchange.
        if (ok and settling and self._exchange is not None
                and list(shop.CANCEL_TAP) in self.taps[self.taps.index(list(shop.CONFIRM_TAP)) + 1:]
                and shop.shelf_shown(image)):
            self._cancel_observed = True
        return ok, image

    def result(self, ok, *args, **kwargs):
        receipts = self.receipts
        result = self.operation.result(ok, *args, **kwargs)
        if not ok and self._cancel_observed and self._exchange is receipts.pending:
            receipts.clear()
        return result


class IntervalExecution:
    """Observe the current transaction to completion, with the original overall retry limit."""

    def __init__(self, rt, execute, *, runner=None):
        self.rt, self.execute, self.runner = rt, execute, runner

    def wait(self, predicate, timeout):
        def ready(frame):
            hit = self.rt.classify(frame.img)
            done = predicate(frame, hit)
            if hit.name == 'ACQUIRE':
                self.rt.advance(self.rt, frame, hit)
            return done

        return self.rt.wait_until(ready, timeout)

    def settle_purchase(self, result, item):
        acquired = False

        def purchased(frame, hit):
            nonlocal acquired
            if _handle_purchase_overflow(self.rt, frame, hit):
                return False
            if hit.name == 'ACQUIRE':
                fields = hit.fields or pages.acquire_over(frame.img) or {}
                acquired = acquired or any(item.get(key) and item[key] == fields.get(key)
                                           for key in ('card_id', 'drink_id'))
                return False
            return hit.name == interval.PAGE and shop.shelf_shown(frame.img)

        started = self.rt.clock()
        ok, frame = self.wait(purchased, interval.SETTLE_TIMEOUT)
        if not ok or not (acquired or shop.ocr_purchased(frame.img, item['center'])):
            return result
        elapsed = self.rt.clock() - started
        logger.info('轮间：原交换确认由后续画面核实，第 %s 格（%s）', item['index'], result.error)
        return replace(result, ok=True, error=None, page_after=interval.PAGE,
                       waited_s=result.waited_s + elapsed, seconds=(result.seconds or 0) + elapsed)

    def finish(self, action, fields, result, *, retry=True):
        end_point = list(shop.END_TAP)
        departure = list(result.taps)
        successor = {'commu', 'HIF_EXAM_BRIEFING', 'HIF_EXAM', 'HIF_FINALS_RANKING', 'HIF_EXAM_RESULT'}
        next_page = None

        def after_exit(frame, hit):
            nonlocal next_page
            if hit.name in successor:
                next_page = hit.name
                return True
            return hit.name == interval.PAGE and shop.shelf_shown(frame.img)

        started = self.rt.clock()
        previous = getattr(self.rt, 'interval_exit_wait', None)
        self.rt.interval_exit_wait = departure
        try:
            ok, _ = self.wait(after_exit, interval.LEAVE_TIMEOUT)
        finally:
            self.rt.interval_exit_wait = previous
        elapsed = self.rt.clock() - started
        result = replace(result, taps=departure, waited_s=result.waited_s + elapsed, seconds=result.seconds + elapsed)
        if next_page:
            return replace(result, ok=True, error=None, page_after=next_page)
        if not ok or not retry:
            return replace(result, ok=False, error=result.error or '尚未核实离开轮间')
        # A clean shop is visible with no previous 「本戦へ」 submission.
        resumed = self.execute(action, fields)
        if not resumed.ok or end_point not in resumed.taps:
            resumed = self.finish(action, fields, resumed, retry=False)
        return replace(resumed, taps=[*result.taps, *resumed.taps], waited_s=result.waited_s + resumed.waited_s,
                       seconds=result.seconds + resumed.seconds)

    def __call__(self, action, fields):
        if action.kind is ActionKind.INTERVAL_BUY:
            if action.args.get('service') == 'change' and (advisor := current_campaign()) is not None:
                from .chinai77_execution import change_interval

                result = change_interval(self.rt, self.execute, action, fields, runner=self.runner)
                if not result.ok:
                    advisor.issue('interval', result.error)
                return result
            if action.args.get('service') == 'customize' and (advisor := current_campaign()) is not None:
                from .chinai77_execution import customize_interval

                result = customize_interval(self.rt, action, fields)
                if not result.ok:
                    advisor.interval_custom = False
                    advisor.issue('interval', result.error)
                return result
            result = self.execute(action, fields, runner=self.runner) if self.runner is not None else self.execute(action, fields)
        else:
            result = self.execute(action, fields)
        if action.kind is ActionKind.INTERVAL_END and (not result.ok or list(shop.END_TAP) not in result.taps):
            return self.finish(action, fields, result)
        if result.ok:
            return result
        if action.kind is ActionKind.INTERVAL_BUY and list(shop.CONFIRM_TAP) in result.taps:
            receipts = getattr(getattr(self.rt, 'raw_device', None), 'route_receipts', None)
            if receipts is not None and receipts.pending is None and list(shop.CANCEL_TAP) in result.taps:
                return result
            index = action.args.get('index')
            if index is not None and (item := interval.find_item(fields, int(index))) is not None:
                return self.settle_purchase(result, item)
        return result
