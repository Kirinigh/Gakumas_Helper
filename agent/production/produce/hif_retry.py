"""考试结果页的重试报价、提交和重开观察。

行为和图像判据对照 matto49/hiro-gakumas-hero df0d2ae9 produce/hif.py
（AGPL-3.0-or-later，原文件的 KAA 培育部分为 GPL-3.0）。
"""

import re
from dataclasses import dataclass

import cv2

from agent.production import preferences

from ..vision.textnorm import contains, contains_any


def retry_button_greyed(img, rect):
    if rect is None or getattr(img, 'ndim', 0) != 3:
        return False
    if img.shape[:2] != (1280, 720):
        img = cv2.resize(img, (720, 1280))
    button = img[max(0, int(rect.y1) - 15):int(rect.y2) + 12,
                 max(0, int(rect.x1) - 62):int(rect.x2) + 36]
    if not button.size:
        return False
    _, saturation, brightness = cv2.split(cv2.cvtColor(button, cv2.COLOR_BGR2HSV))
    return bool(150 <= brightness.mean() <= 210 and ((brightness > 235) & (saturation < 25)).mean() < .05)


def retry_tickets(boxes):
    anchor = next((box.rect.center.y for box in boxes if '所持' in box.text), None)
    if anchor is None:
        return None
    row = sorted((b for b in boxes if abs(b.rect.center.y - anchor) <= 20), key=lambda b: b.rect.center.x)
    balances = [int(n) for box in row for n in re.findall(r'\d+', box.text.replace(',', ''))]
    if len(balances) >= 2:
        return tuple(balances[-2:])


def retry_cost(boxes):
    if pair := retry_tickets(boxes):
        return {0: 'free', 1: 'ticket'}.get(pair[0] - pair[1])


def screen_retries_left(texts):
    for item in texts or ():
        if match := re.search(r'あと\s*(\d)\s*回', getattr(item, 'text', '') or ''):
            return int(match[1])


def _forced_title(texts):
    from ..loop import date_change

    labels = [''.join(str(box.text).split()) for box in texts]
    if any(contains_any(t, date_change.TO_TITLE) for t in labels):
        for names, reason in ((date_change.DATE_TITLES, '日切换'), (date_change.DATA_UPDATE_TITLES, '数据更新')):
            if any(contains_any(t, names) for t in labels):
                return reason


def _dialog_on(image):
    from ..vision.pages import dialog_header

    return getattr(image, 'ndim', 0) == 3 and dialog_header(image) is not None


def _retry_button(labels):
    from . import hif

    return next((row for row in labels if hif.button_text(row.text, '再挑戦') and row.rect.center.y > 900), None)


def _cancel(boxes):
    from . import hif

    if target := next((b for b in boxes if 'キャンセル' in b.text), None):
        hif.ops.dispatch(hif.device.click, target.rect.center)


@dataclass
class _Quote:
    """结果页免费提示与确认框价目分开。只有后者可以满足 require_cost。"""

    kind: str | None = None
    tickets: tuple[int, int] | None = None

    def update(self, labels, text):
        from . import hif

        observed = hif.retry_cost(labels)
        if observed is not None:
            self.tickets = hif.retry_tickets(labels)
            self.kind = observed
        elif '無料' in text:
            self.kind = 'free'
        elif '券' in text or re.search('チ[ケヶ]ット', text):
            self.kind = 'ticket'

    def describe(self):
        item = '再挑戦チケット' if self.kind == 'ticket' else '免费'
        if self.tickets:
            before, after = self.tickets
            return f'{item}，再挑戦チケット {before} → {after} 张'
        return item + '（所持张数没读到）'


class RetryPages:
    RETRY_CONFIRM = ('再挑戦する', '決定', 'はい', 'OK')
    RETRY_JEWEL = ('ジュエル',)
    RETRY_CONFIRM_WAIT = RETRY_EFFECT_WAIT = 15.
    RETRY_CONFIRM_TAPS = MAX_RETRIES_PER_EXAM = 3
    RETRY_GAP_MAX = .3
    RANKING_REPEAT_MAX = 20
    exam_resume_label = _retry_pending = _retry_declined = _last_final_page = None
    exam_restarted = _retry_comm_error = _retry_interrupted = _handoff_in_exam = False
    _retry_declined_why = ''

    _handoff_page = None

    def _offer_retry(self, label, image, button, texts):
        from ..runtime import retry_handoff

        self._handoff_page = None
        if retry_handoff.enabled():
            if not self.retry_allowed():
                return False
            receipt = getattr(self, 'route_receipts', None)
            if receipt and (receipt.pending or {}).get('phase') == 'retrying':
                self._retry_interrupted = True
                return True
            if (not self._budget_available(label, texts) or retry_button_greyed(image, button.rect)
                    or (getattr(self, '_guard_package_retry', None) and self._guard_package_retry(label))):
                return False
        return self._handoff_retry(label)

    def _handoff_retry(self, label):
        from ..runtime import retry_handoff

        self._handoff_in_exam = False
        if not retry_handoff.enabled():
            return False

        def started():
            self.s.note(f'{label} 玩家手动使用再挑戦，费用未知')
            self.rec.log('exam_retry', exam=label, retry_kind='manual', manual=True)

        def finished(page):
            callback = getattr(self, '_manual_result', None)
            if callback:
                callback(label, page)
            if label.startswith('nia-') and 'passed' not in page.fields:
                self._record_rank_result(label, page.image, page.fields)
            elif label in ('r1', 'r2'):
                if not callback:
                    self._record_round_result(page.image, label, set())
            else:
                self.rec.log('exam_result', exam=label, image=page.image, result=page.fields, manual=True)
                self.s.observe(scene='HIF_EXAM_RESULT', img=page.image, fields=page.fields)
                if listener := getattr(self, '_on_exam_result', None):
                    listener(label, page.fields)
            return (page.kind == 'failed' and page.button is not None
                    and (page.fields.get('retry') or {}).get('left') != 0
                    and self._budget_available(label, page.texts)
                    and not retry_button_greyed(page.image, page.button.rect))

        page = retry_handoff.wait(label, look=lambda details: retry_handoff._read(self, label, details),
                                  on_start=started, on_result=finished)
        if page.kind == 'failed':
            self._handoff_page = page
            return False
        # The result or overlay changed. Let the normal loop read the new page
        # before considering any Next / end-of-produce target.
        self._retry_interrupted = True
        return True

    def retry_allowed(self):
        # 宿主再按分段开关及 NIA 选档收窄。
        return True

    def retry_cap(self):
        try:
            value = int(preferences.get('GKH_RETRY_MAX') or self.MAX_RETRIES_PER_EXAM)
        except ValueError:
            return self.MAX_RETRIES_PER_EXAM
        return max(0, min(value, self.MAX_RETRIES_PER_EXAM))

    def _retry_gap_max(self):
        try:
            return float(preferences.get('GKH_RETRY_GAP_MAX') or self.RETRY_GAP_MAX)
        except ValueError:
            return self.RETRY_GAP_MAX

    @staticmethod
    def _gap_to_first(f):
        leader = next((entry.get('score') for entry in f.get('entries') or ()
                       if entry.get('rank') == 1 and not entry.get('me')), None)
        total, gain = f.get('score') or f.get('my_score'), f.get('round_score')
        if leader and total and gain and leader > total:
            delta = leader - total
            return delta, delta / gain

    def _decline_retry(self, page_key, why, *, decided=True):
        self._retry_declined = page_key
        self._retry_declined_why = why if decided else ''

    def _declined_why(self, label):
        if self._last_final_page and self._last_final_page == self._retry_declined and self._last_final_page[0] == label:
            return self._retry_declined_why
        return ''

    def _end_produce_blocked(self, label, img):
        from . import hif
        from ..vision.ocr import screen_texts

        if not self.retry_allowed() or self._retries_so_far(label) >= self.retry_cap():
            return None
        remaining = hif.screen_retries_left(screen_texts(img))
        if remaining is None:
            remaining = hif.screen_retries_left(screen_texts(hif.device.screenshot()))
        if remaining == 0:
            return None
        status = '读不出画面上还剩几次再挑戦' if remaining is None else f'画面还能再挑戦（あと {remaining} 回）'
        reason = self._declined_why(label)
        why = f'程序已决定不再挑戦：{reason}' if reason else '没有点上再挑戦'
        return f'{label} {status}，{why}。「プロデュース終了」会结束这局培育，请手动选择重试或结束'

    def _budget_available(self, label, labels):
        from . import hif

        remaining = hif.screen_retries_left(labels)
        cap = self.retry_cap()
        # 当天的剩余次数不能反推出这一场用了几次。收紧本场上限时另查记录。
        if cap == self.MAX_RETRIES_PER_EXAM and remaining is not None and remaining <= self.MAX_RETRIES_PER_EXAM:
            used = self.MAX_RETRIES_PER_EXAM - remaining
        elif remaining == 0:
            self.s.note(f'{label} 当天的再挑戦次数用完（画面あと0回），不再挑戦')
            return False
        else:
            used = self._retries_so_far(label)
        if used >= cap:
            self.s.note(f'{label} 已再挑戦 {used} 次，到上限 {cap}，不再挑戦')
        return used < cap

    def _retry_network_error(self, label, words, *, submitted):
        if '通信' not in words or not ('エラー' in words or 'リトライ' in words):
            return False
        self._retry_comm_error = True
        if submitted:
            self._retry_interrupted = True
            self._retry_pending = None
            self.s.note(f'{label} 再挑戦确认后出现通信エラー，待核实重开')
        else:
            self.s.note(f'{label} 点再挑戦后出现通信エラー：这次不算再挑戦')
        return True

    def _confirm_retry(self, label, point, kind, receipt):
        from . import hif
        from ..loop.errors import ResumeBlocked

        def send():
            return hif.ops.dispatch(hif.device.click, point)

        receipts = getattr(self, 'route_receipts', None)
        if receipt is not None:
            # 仅本次确认循环可跟进仍在显示的按钮，续档不从旧报告取得补按权。
            if receipts.pending is not receipt:
                raise ResumeBlocked('再挑戦确认已经交回，不能继续本次点击')
            before = receipts.device.last_dispatch
            send()
            receipts.accept(receipt, before, point)
            return receipt
        if receipts and (self.s.trace.mode == 'main' or self.s.trace.mode == 'qualify' and receipts.pending):
            page = 'HIF_FINALS_RANKING' if self.s.trace.mode == 'main' else 'HIF_EXAM_RESULT'
            receipts.submit(self.s, page, send, point=point, retry=(label, kind))
            return receipts.pending
        send()

    def _click_retry(self, label, btn, texts, *, free_only=False, require_cost=False):
        from . import hif

        self._retry_pending = None
        if not self._budget_available(label, texts):
            return None
        if hif.retry_button_greyed(hif.device.screenshot(), btn.rect):
            self.s.note(f'{label} 「再挑戦」按钮是灰的，不再挑戦')
            return None
        quote = _Quote()
        hif.ops.dispatch(hif.device.click, btn.rect.center)
        deadline = hif.time.monotonic() + self.RETRY_CONFIRM_WAIT
        receipt = None
        submitted, last = 0, float('-inf')
        while hif.time.monotonic() < deadline:
            hif.sleep(.8)
            boxes = hif.screen_texts(hif.device.screenshot())
            words = ' '.join(box.text for box in boxes)
            if self._retry_network_error(label, words, submitted=bool(submitted)):
                return None
            confirm = next((b for b in boxes if any(hif.button_text(b.text, name) for name in self.RETRY_CONFIRM)
                            and b.rect.center.y > 600), None)
            if submitted and not confirm:
                break
            if submitted >= self.RETRY_CONFIRM_TAPS:
                # 已提交的确认只等关闭，不让后继页面的免费提示替换本次报价。
                continue
            jewel = any(contains(words, name) for name in self.RETRY_JEWEL)
            if jewel:
                _cancel(boxes)
                self.s.note(f'{label} 再挑戦要消耗ジュエル，已取消')
                if submitted:
                    break
                return None
            if submitted:
                # A ticket already debited is not a reason to confirm a new retry.
                pair = hif.retry_tickets(boxes)
                if quote.kind == 'ticket' and quote.tickets and pair and pair[0] == quote.tickets[1]:
                    break
                current = _Quote()
                current.update(boxes, words)
                if current.kind == 'ticket' and (free_only or quote.kind == 'free'):
                    _cancel(boxes)
                    break
            else:
                quote.update(boxes, words)
            if free_only and quote.kind == 'ticket':
                _cancel(boxes)
                self.s.note(f'{label} 再挑戦要用再挑戦チケット，已取消（只用免费次数）')
                return None
            if not confirm:
                continue
            if require_cost and not quote.kind:
                continue
            if hif.time.monotonic() - last < 1.5:
                continue
            receipt = self._confirm_retry(label, confirm.rect.center, quote.kind, receipt)
            submitted += 1
            last = hif.time.monotonic()
        if not submitted:
            current = hif.screen_texts(hif.device.screenshot())
            if require_cost:
                _cancel(current)
                why = '没找到确认键' if quote.kind else '读不出要用免费还是券'
                self.s.note(f'{label} 再挑戦确认框{why}，已取消')
                return None
            if _retry_button(current):
                self.s.note(f'{label} 点了「再挑戦」{self.RETRY_CONFIRM_WAIT:.0f}s 没弹确认框，没再挑戦')
                return None
        # 对只显示免费提示、无确认直接返回考试的旧版页面，仍由后续重开观察决定是否记账。
        kind = quote.kind or 'free'
        detail = quote.describe()
        self._retry_pending = (label, kind, detail)
        self.s.note(f'{label} 再挑戦：点了決定（{detail}），等考试重开再记账')
        return kind

    def _retry_used(self, label):
        pending, self._retry_pending = self._retry_pending, None
        if pending:
            _, kind, detail = pending
            counters = self.retries_used
            counters[kind] = counters.get(kind, 0) + 1
            self.s.note(f'{label} 再挑戦：用了{detail}')

    def _retry_took_effect(self, label, *, wait=None):
        from . import hif

        self._retry_interrupted = self._retry_title_reset = False
        deadline = hif.time.monotonic() + (self.RETRY_EFFECT_WAIT if wait is None else wait)
        missing, covered, texts = 0, False, ()
        while hif.time.monotonic() < deadline:
            hif.sleep(1.)
            frame = hif.device.screenshot()
            texts = hif.screen_texts(frame)
            if self._retry_network_error(label, ' '.join(t.text for t in texts), submitted=True):
                return False
            if why := hif._forced_title(texts):
                self._retry_title_reset = True
                self._retry_interrupted, self._retry_pending = True, None
                self.s.note(f'{label} {why}打断，再挑戦没生效（不记次数，回到结果页按画面重新判断）')
                return False
            button = _retry_button(texts)
            covered = button is None and hif._dialog_on(frame)
            missing = 0 if button or covered else missing + 1
            if missing == 2:
                self._retry_used(label)
                return True
        if covered:
            self._retry_interrupted = True
            if any('再挑戦確認' in t.text for t in texts):
                self._retry_pending = None
                self.s.note(f'{label} 再挑戦確認框还开着，这次不算，交回主循环')
            else:
                # 窗口遮挡时无法证明扣费没有发生。只保留预算占用，不公布重开成功。
                self._retry_used(label)
                self.s.note(f'{label} 使用再挑戦（未确认重开，按用了计入本场上限）')
                self.s.note(f'{label} 点了再挑戦后弹窗一直盖着，交回主循环')
        else:
            self._retry_pending = None
            self.s.note(f'{label} 点了再挑戦但考试没重开（结算页还在），按没过线收尾')
        return False

    def _retry_if_failed(self, label, *, timeout=10., is_result=None):
        from . import hif
        from ..vision import hif as results

        deadline = hif.time.monotonic() + timeout
        image = hif.device.screenshot()
        identify = is_result or results.is_hif_result
        while not identify(image):
            if hif.time.monotonic() >= deadline:
                return False
            hif.sleep(.5)
            image = hif.device.screenshot()
        row = results.read_hif_result(image)
        deadline = hif.time.monotonic() + 8.
        while row.get('passed') is None and hif.time.monotonic() < deadline:
            hif.sleep(1.)
            image = hif.device.screenshot()
            row = results.read_hif_result(image)
        fields = {k: row.get(k) for k in ('score', 'rank', 'passed', 'exam_no', 'rank_line')}
        self.rec.log('exam_result', image=image, exam=label, result=fields)
        self.s.observe(scene='HIF_EXAM_RESULT', img=image, fields=row)
        if listener := getattr(self, '_on_exam_result', None):
            listener(label, row)
        if row.get('passed') is not False:
            return False
        labels = hif.screen_texts(image)
        button = _retry_button(labels)
        if button is None:
            self.s.note(f"{label} 敗退（{row.get('score')} Pt），没有再挑戦按钮")
            return False
        if self._offer_retry(label, image, button, labels):
            return self._handoff_in_exam
        if fresh := self._handoff_page:
            self._handoff_page = None
            if label in ('r1', 'r2') and fresh.fields.get('kind') == 'final':
                self._retry_interrupted = True
                return False  # Let the ranking handler recompute the score gap.
            row, labels, button = fresh.fields, fresh.texts, fresh.button
            if button is None or (row.get('retry') or {}).get('left') == 0:
                return False
        kind = self._click_retry(label, button, labels)
        if kind is None or not self._retry_took_effect(label):
            return False
        self.s.note(f"{label} 敗退（{row.get('score')} Pt），使用再挑戦（{kind}）")
        self.exam_restarted = True
        self.exam_count = self.exam_count - 1
        self.rec.log('exam_retry', exam=label, retry_kind=kind)
        return True
