"""仅在既有培育任务允许时用 AP 药。画面规则对照 Hiro df0d2ae9 loop/ap_refill.py
(AGPL-3.0-or-later)，回执沿用 GKH cultivation_dispatch.RouteReceipts。
"""

import re
import time
from contextlib import contextmanager
from contextvars import ContextVar

from .errors import ResumeBlocked
from .pause_flag import active_clock

AP_PER_DRINK, MAX_DRINKS = 20, 3
PLUS_TAP = (584, 1033)
STEP_TIMEOUT, POLL = 6., .5
BUTTON_MIN_Y, CANCEL_MIN_Y = 1000, 600
JEWEL = 'ジュエル'
LATIN_FIX = str.maketrans('ÄÁÀÂÃÅＰＡ', 'AAAAAAPA')
HIF_BUTTON_TEXT = {'main': '本戦', 'qualify': '選抜試験'}
HIF_BUTTON_Y = (800, 1000)
OPEN_TIMEOUT = 8.
_policy = ContextVar('gkh_ap_refill', default=None)


def _texts(boxes):
    return [(s.replace(' ', '').translate(LATIN_FIX), (x + right) // 2, (y + bottom) // 2)
            for s, _, (x, y, right, bottom) in boxes]


def _lowest(texts, word, *, exact=False, min_y=0):
    points = ((x, y) for t, x, y in texts if y >= min_y and (t == word if exact else word in t))
    return max(points, key=lambda xy: xy[1], default=None)


def shortfall(texts):
    gaps = ((y, int(m[1])) for t, _, y in texts if (m := re.search(r'が(\d+)不足', t)))
    return max(gaps, default=(0, None))[1]


def drink_use_button(texts):
    names = [(x, y) for t, x, y in texts if t.startswith('APドリンク') and '消費' not in t]
    for left, line in sorted(names, key=lambda p: -p[1]):
        row = [(t, x, y) for t, x, y in texts if abs(line - y) <= 70]
        if any(JEWEL in t for t, _, _ in row):
            continue
        for text, x, y in row:
            if x > left and text == '使う':
                return x, y


def use_count(texts):
    if label := _lowest(texts, '使用数'):
        digits = ((x, int(t)) for t, x, y in texts if x > label[0] and abs(y - label[1]) <= 15 and t.isdigit())
        return max(digits, default=(0, None))[1]


def _offer(rows):
    return any('APドリンクを消費' in t for t, _, _ in rows)


def _confirm(rows):
    return _offer(rows) and _lowest(rows, '回復する', min_y=BUTTON_MIN_Y)


def _check(rows, count, limit):
    if not _offer(rows) or any(JEWEL in t for t, _, _ in rows):
        return '确认框不是「APドリンクを消費」或出现ジュエル'
    if count is not None and count > limit:
        return f'使用数读到 {count}，超过上限 {limit}'


@contextmanager
def refill_scope(handler):
    """绑定本段已授权的补剂策略，离开开局阶段立即恢复外层策略。"""
    token = _policy.set(handler)
    try:
        yield
    finally:
        _policy.reset(token)


def refill(shoot, click, ocr, **options):
    """开局入口。只有已选定本段处理器的任务才能发起实际补给。"""
    handler = _policy.get()
    if not callable(handler):
        raise ResumeBlocked('AP drink is disabled in the Produce task')
    return handler(shoot, click, ocr, **options)


def recorded_refill(receipts, segment):
    """同一份培育报告唯一持有确认记录。翻页、选药、加号都不占确认额度。"""
    def run(shoot, click, ocr, **options):
        records = receipts.report.setdefault('ap_refills', {})

        def check_pending():
            if segment in records or segment in receipts.report['starts']:
                raise ResumeBlocked('本段已提交补剂或开局，不重复使用 AP ドリンク')

        def submit(point, count):
            check_pending()
            record = dict(count=count, sdk_success=None, job_id=None)
            records[segment] = record
            receipts.persist()
            before = receipts.device.last_dispatch
            click(*point)
            receipts.accept(record, before, point)

        check_pending()
        return refill_drinks(shoot, click, ocr, submit=submit, **options)

    return run


def refill_drinks(shoot, click, ocr, *, extra_ap=0, sleep=time.sleep, clock=None, max_drinks=MAX_DRINKS, log=print, submit=None):
    """从当前不足提示推进到确认。submit 只接收最后一帧的按钮与实际读到的瓶数。"""
    clock = clock or active_clock
    result = dict(ok=False, drinks=0, shortfall=None, error=None)

    def scan():
        return _texts(ocr(shoot()))

    def wait_for(predicate):
        end = clock() + STEP_TIMEOUT
        while True:
            frame = scan()
            if predicate(frame):
                return frame
            if clock() >= end:
                return None
            sleep(POLL)

    def cancel(reason, frame=None):
        frame = frame or scan()
        for label in ('キャンセル', '閉じる'):
            if target := _lowest(frame, label, min_y=CANCEL_MIN_Y):
                click(*target)
                break
        result['error'] = reason
        log(f'AP 补充失败：{reason}')
        return result

    def add(amount):
        for _ in range(amount):
            click(*PLUS_TAP)
            sleep(.3)

    prompt = wait_for(lambda rows: shortfall(rows) is not None)
    if prompt is None:
        return cancel('没看到「AP不足」弹窗')
    if any(JEWEL in t for t, _, _ in prompt):
        return cancel('AP不足弹窗里有ジュエル字样', prompt)
    gap = result['shortfall'] = shortfall(prompt)
    bottles = (gap + max(0, extra_ap) + AP_PER_DRINK - 1) // AP_PER_DRINK
    wanted = min(max_drinks, max(1, bottles))
    if wanted <= 0:
        return cancel('AP ドリンク使用额度为零', prompt)
    if not (button := _lowest(prompt, '回復する')):
        return cancel('AP不足弹窗没有「回復する」', prompt)
    click(*button)
    medicine = wait_for(drink_use_button)
    if medicine is None:
        return cancel('AP回復列表里没找到 APドリンク 的「使う」')
    click(*drink_use_button(medicine))

    # 弹窗上滑时能先看到用量，底部确认还不可用。不可点淡出中的上层按钮。
    if wait_for(_confirm) is None:
        last = scan()
        return cancel('确认框没有「回復する」' if _offer(last) else '没看到「APドリンクを消費して…」确认框', last)
    add(wanted - 1)
    current = scan()
    count = use_count(current)
    if count is not None and count != wanted:
        add(wanted - count)
        current = scan()
        count = use_count(current)
    if reason := _check(current, count, max_drinks):
        return cancel(reason, current)
    if not _confirm(current):
        current = wait_for(_confirm)
        if current is None:
            return cancel('确认框没有「回復する」')
        if (observed := use_count(current)) is not None:
            count = observed
        if reason := _check(current, count, max_drinks):
            return cancel(reason, current)

    target = _confirm(current)
    if submit is None:
        click(*target)
    else:
        submit(target, use_count(current))
    result.update(ok=True, drinks=wanted if count is None else count)
    after = wait_for(lambda rows: not _offer(rows))
    if after and (close := _lowest(after, '閉じる')):
        click(*close)
    log(f"AP 补充：缺 {gap}，喝 APドリンク {result['drinks']} 瓶")
    return result


def open_hif(shoot, click, ocr, *, mode, try_template=None, sleep=time.sleep, clock=None):
    """仅定位既有的选拔或本战入口，不替代带报价的开局确认。"""
    from ..produce.ops import button_text

    clock = clock or active_clock
    deadline = clock() + OPEN_TIMEOUT
    want = HIF_BUTTON_TEXT[mode]
    while True:
        image = shoot()
        if try_template and try_template():
            return True
        for text, _, (x, y, right, bottom) in ocr(image):
            if HIF_BUTTON_Y[0] <= (y + bottom) / 2 <= HIF_BUTTON_Y[1] and button_text(text, want):
                click((x + right) // 2, (y + bottom) // 2)
                return True
        if clock() >= deadline:
            return False
        sleep(.8)
