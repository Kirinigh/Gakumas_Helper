"""相談和本战轮间共用的商店动作。一次只执行调用方交给的一个决定。

交互、坐标和视觉阈值参考 matto49/hiro-gakumas-hero df0d2ae9
src/hiro/produce/shop.py (AGPL-3.0-or-later，其中 KAA 派生逻辑 GPL-3.0)。
派发、未决交易和满瓶处理留给宿主传入的 Run。
"""

from functools import partial

import cv2

from .ops import Run, roi_diff, button_sv, find_text, orange_lit
from ..contracts import Action, ActionKind, ExecutionResult
from ..devices.active import clock as _clock
from ..devices.active import sleep as _sleep
from ..devices.active import device

PAGE = 'CONSULT'
CELL = 125
EXCHANGE_BTN, EXCHANGE_TAP = (250, 1050, 220, 70), (360, 1085)
CONFIRM_BTN, CONFIRM_TAP = (410, 1128, 180, 60), (500, 1158)
CANCEL_PILL, CANCEL_TAP = (110, 1138, 150, 44), (180, 1160)
CANCEL_TEXT_REGION = (90, 1110, 350, 1210)
END_PILL, END_TAP = (600, 1062, 90, 46), (640, 1085)
SERVICE_TAP = {'upgrade': (220, 968), 'delete': (535, 968)}
SERVICE_USED_REGION = {'upgrade': (40, 940, 345, 1012), 'delete': (360, 940, 690, 1012)}
SERVICE_USED = '本次相談已用过'
SKIP_TAP = (360, 700)
LIT_TIMEOUT = DIALOG_TIMEOUT = SERVICE_TIMEOUT = 3.0
SETTLE_TIMEOUT, SKIP_EVERY = 12.0, 1.0
CONFIRM_RETAP_EVERY, CONFIRM_RETAPS, CONFIRM_LAST_WAIT = 3.0, 3, 5.0
CANCELLED_WATCH = 2.0
P_BAND = (300, 90, 460, 140)
P_DIGIT_FIX = str.maketrans('ろるOo〇lISB', '330001158')
SELECT_ORANGE_MIN, CELL_CHANGED_MIN = 400, 20.0


def cancel_visible(img) -> bool:
    saturation, value = button_sv(img, CANCEL_PILL)
    return saturation <= 30 and value >= 215


def confirm_shown(img) -> bool:
    return cancel_visible(img) and orange_lit(img, CONFIRM_BTN)


def _footer(img):
    # 结束键在获得演出和半透明弹窗中会变暗或变亮。
    saturation, value = button_sv(img, END_PILL)
    return saturation <= 25 and 218 <= value <= 235 and not cancel_visible(img)


def consult_idle(img) -> bool:
    saturation, value = button_sv(img, EXCHANGE_BTN)
    return 100 <= saturation <= 145 and 155 <= value <= 200 and _footer(img)


def shelf_shown(img) -> bool:
    return consult_idle(img) or (_footer(img) and orange_lit(img, EXCHANGE_BTN))


def _cell(center):
    return int(center[0]) - CELL // 2, int(center[1]) - CELL // 2, CELL, CELL


def selected(img, center) -> bool:
    x, y, _, _ = _cell(center)
    count = 0
    for left in (x - 14, x + CELL - 16):
        for top in (y - 14, y + CELL - 16):
            corner = img[max(0, top):top+30, max(0, left):left+30]
            if corner.size:
                hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
                count += cv2.countNonZero(cv2.inRange(hsv, (8, 150, 180), (25, 255, 255)))
    return count >= SELECT_ORANGE_MIN


def ocr_purchased(img, center) -> bool:
    from ..vision.ocr import ocr_boxes
    from ..vision.shop import _purchased_mark

    x, y, _, _ = _cell(center)
    if _purchased_mark(img, x, y):
        return True
    labels = ocr_boxes(img[y:y+CELL, max(0, x-10):x+CELL+10], scale=2)
    return find_text(labels, '交換済') is not None


def read_p(img, ocr) -> int | None:
    left, top, right, bottom = P_BAND
    for word, _, (x, y, end_x, end_y) in ocr(img):
        if left <= (x + end_x) // 2 <= right and top <= (y + end_y) // 2 <= bottom:
            number = word.strip().translate(P_DIGIT_FIX)
            if number.isdecimal():
                return int(number)
    return None


def bought(before, img, center, p_before, purchased, ocr) -> str | None:
    if purchased(img, center):
        return '交換済'
    points = read_p(img, ocr)
    if points is not None and p_before is not None and points < p_before:
        return f'P {p_before}→{points}'
    delta = roi_diff(before, img, _cell(center))
    return f'格子变化 {delta:.0f}' if delta >= CELL_CHANGED_MIN else None


def clear_comm_error(r) -> ExecutionResult | None:
    from ..loop import comm_error
    from ..vision.pages import dialog_header

    image = r.shoot()
    if dialog_header(image) is None:
        return None
    labels = r.ocr(image)
    if comm_error.comm_error(labels) is None:
        return None
    r.snap(image, 'comm-error')
    result = comm_error.handle(labels, lambda x, y: r.tap((x, y)), sleep=r.sleep, recheck=lambda: r.ocr(r.shoot()))
    return r.result(False, '通信エラー：已点リトライ，重新观测' if result == 'retry' else '通信エラー：没读到按钮，没点')


def _read_dialog(img):
    from ..vision.deck import read_confirm_dialog

    return read_confirm_dialog(img, by_title=True)


def dialog_mismatch(item, dialog):
    seen = (dialog or {}).get('item') or {}
    want = item.get('card_id') or item.get('drink_id')
    actual = seen.get('card_id') or seen.get('drink_id')
    if want and actual and actual != want:
        return f"确认框里是 {seen.get('name') or actual}，要买的是 {item.get('name') or want}"
    return None


def dialog_unverified(item, dialog):
    if not dialog or dialog.get('kind') != 'exchange':
        return '没认出「交換確認」'
    seen = dialog.get('item') or {}
    expected = [key for key in ('card_id', 'drink_id') if item.get(key)]
    if not expected or not all(seen.get(key) for key in expected):
        return '没读出确认框里的商品'
    return dialog_mismatch(item, dialog)


def cancel_exchange_dialog(r, *, own=False) -> bool | None:
    """只有读到取消字样才可点击。通信错误框左侧的同一位置会返回标题。"""
    image = r.shoot()
    if not cancel_visible(image):
        return None
    if not own:
        from ..vision.deck import confirm_kind

        if confirm_kind(image, by_title=True) != 'exchange':
            return None
    for attempt in range(2):
        if attempt:
            image = r.shoot()
        if not find_text(r.ocr(image), ('キャンセル',), region=CANCEL_TEXT_REGION):
            # 入口已正面认出残留的交換確認时，不能让后续「終了」接手其右键。
            return None if own and not attempt else False
        r.snap(image, 'cancel-exchange-dialog')
        r.tap(CANCEL_TAP)
        closed, _ = r.until(lambda im: not cancel_visible(im), CONFIRM_RETAP_EVERY, min_checks=2)
        if closed:
            return True
    return False


class _Settlement:
    """独立跟踪确认、动画和到账。每次重试仍通过原 Run 的同一次 until 登记。"""

    def __init__(self, run, item, before, points, purchased, reader):
        self.run, self.item = run, item
        self.before, self.points = before, points
        self.purchased, self.reader = purchased, reader
        self.checked = self.sent = self.skipped = run.clock()
        self.attempts = 0
        self.reason = self.stuck = self.receipt = self.returned = None

    def delivered(self, image):
        if consult_idle(image):
            self.receipt = bought(self.before, image, self.item['center'], self.points, self.purchased, self.run.ocr)
        return bool(self.receipt)

    def cancelled(self, image):
        # 取消可能保留选中框，只有准确扣款或该格标记才证明延迟到账。
        if not shelf_shown(image):
            self.returned = None
            return False
        if self.returned is None:
            self.returned = self.run.clock()
        if self.purchased(image, self.item['center']):
            self.receipt = '交換済'
        elif self.points is not None and self.item.get('price'):
            after = read_p(image, self.run.ocr)
            if after is not None and self.points - after == self.item['price']:
                self.receipt = f'P {self.points}→{after}'
        return bool(self.receipt) or self.run.clock() - self.returned >= CANCELLED_WATCH

    def skip(self, image):
        r = self.run
        if r.clock() - self.skipped >= SKIP_EVERY and not cancel_visible(image) and not shelf_shown(image):
            r.tap(SKIP_TAP)
            self.skipped = r.clock()

    def advance(self, image):
        r = self.run
        if not confirm_shown(image):
            self.skip(image)
            return
        exhausted = self.attempts >= CONFIRM_RETAPS
        gap = CONFIRM_LAST_WAIT if exhausted and not self.reason else CONFIRM_RETAP_EVERY
        if r.clock() - self.checked < gap:
            return
        if exhausted:
            self.stuck = self.reason or '点「交換」没反应'
            return
        self.attempts += 1
        self.checked = r.clock()
        dialog = self.reader(image) if self.reader else None
        self.reason = dialog_unverified(self.item, dialog)
        if self.reason:
            self.stuck = dialog_mismatch(self.item, dialog)
        elif confirm_shown(r.shoot()):
            r.snap(image, 'confirm-retap')
            r.tap(CONFIRM_TAP)
            self.sent = self.checked = r.clock()

    def finish(self):
        r, index = self.run, self.item['index']
        remaining = SETTLE_TIMEOUT
        while remaining > 0:
            done, image = r.until(lambda im: self.delivered(im) or bool(self.stuck), remaining, tick=self.advance)
            if done:
                break
            remaining = SETTLE_TIMEOUT - (r.clock() - self.sent)
        r.snap(image, 'back')
        if self.receipt:
            return r.result(True)
        comm = clear_comm_error(r)
        if comm is not None:
            return comm
        closed = cancel_exchange_dialog(r, own=True)
        reason = self.stuck or self.reason or '没等到成交'
        if closed is False:
            return r.result(False, f'货架第 {index} 格「交換確認」没关掉，{reason}', page_after=None)
        if closed is None and cancel_visible(image := r.shoot()):
            return r.result(False, f'货架第 {index} 格的弹窗未识别，没点，{reason}', page_after=None)
        if closed or self.stuck:
            _, image = r.until(self.cancelled if closed else self.delivered, SETTLE_TIMEOUT, tick=self.skip)
            if self.receipt:
                return r.result(True)
            if closed:
                return r.result(False, f'货架第 {index} 格「交換確認」已取消，{reason}', page_after=None)
        if consult_idle(image):
            return r.result(False, f'货架第 {index} 格没有「交換済」，P 点没减少，格子也没变化')
        return r.result(False, f'确认交換后 {SETTLE_TIMEOUT:g}s 内没回到相談主画面', page_after=None)


def shelf_item(rows, index, *, default=None):
    """An index identifies a physical slot, even if its artwork is still unknown."""
    hits = [row for row in rows if row and row.get('index') == index]
    if not hits:
        return dict(index=index, center=list(default)) if default else None
    # Do not turn two observations of a slot into two different goods.
    first = hits[0]
    if any(row.get('purchased') for row in hits):
        return next(row for row in hits if row.get('purchased'))
    if any(row.get('card_id') for row in hits) and any(row.get('drink_id') for row in hits):
        return None
    if len(hits) > 1:
        for key in ('kind', 'card_id', 'drink_id', 'upgrade', 'price', 'center'):
            known = [row[key] for row in hits if row.get(key) is not None]
            if known and any(value != known[0] for value in known[1:]):
                return None
        first = {key: value for row in hits for key, value in row.items() if value is not None}
    return dict(first, center=list(default)) if default and not first.get('center') else first


def _buy(r, item, purchased, confirm_reader=_read_dialog):
    center, index = item.get('center'), item['index']
    if not center:
        return r.result(False, f'货架第 {index} 格没有坐标')
    if item.get('purchased'):
        return r.result(False, f'货架第 {index} 格已经换过')
    before = r.shoot()
    r.snap(before, 'open')
    points = read_p(before, r.ocr)
    baseline = button_sv(before, EXCHANGE_BTN)[1]
    # 货格来自本页读数。底栏颜色用于等回店，不是点选本格的前提。
    if not (selected(before, center) and orange_lit(before, EXCHANGE_BTN)):
        if cancel_visible(before):
            return r.result(False, '弹窗仍在，未选择货架格', page_after=None)
        r.tap(center)
    picked = r.wait(before, timeout=LIT_TIMEOUT, done=lambda im: selected(im, center) and orange_lit(im, EXCHANGE_BTN, baseline))
    r.snap(picked.img, 'picked')
    if not picked.changed:
        reason = '「交換する」没亮（P 点不足？）' if selected(picked.img, center) else '格子没有被选中'
        return r.result(False, f'货架第 {index} 格，{reason}')
    r.tap(EXCHANGE_TAP)
    opened, image = r.until(confirm_shown, DIALOG_TIMEOUT)
    r.snap(image, 'confirm')
    if not opened:
        return r.result(False, '没出现「交換確認」弹窗')
    if confirm_reader and (item.get('card_id') or item.get('drink_id')):
        # 首次已有货架选择框和按钮的正面证据。弹窗文字只排除冲突，
        # 再次派发则必须重新认出仍在的同一商品，见 _Settlement.advance。
        if why := dialog_mismatch(item, confirm_reader(image)):
            closed = cancel_exchange_dialog(r, own=True)
            outcome = {None: '没读到「キャンセル」，没点', False: '没关掉', True: '已取消'}[closed]
            return r.result(False, f'货架第 {index} 格，{why}，{outcome}')
    r.tap(CONFIRM_TAP)
    return _Settlement(r, item, before, points, purchased, confirm_reader).finish()


DONE_BUBBLE_REGION, DONE_BUBBLE_TAPS = (0, 930, 720, 1120), 3
END_TIMEOUT, END_IDLE_WAIT, END_LEFT_FRAMES, END_RETAPS = 5.0, 6.0, 2, 2
END_CONFIRM_TEXTS = ('決定', '本戦へ', 'はい', 'OK')
SHOP_MARKS = ('選んでください', '交換するもの', '強化や削除', '交換する')


def dismiss_done_bubble(r, *, words=('しました',)):
    point = find_text(r.ocr(r.shoot()), words, region=DONE_BUBBLE_REGION)
    if point is None:
        return False
    r.tap(point)
    return True


def settle_after_op(r, *, idle=None):
    idle = idle or consult_idle
    for _ in range(DONE_BUBBLE_TAPS):
        ok, image = r.until(idle, SETTLE_TIMEOUT / 3)
        if ok:
            return True, image
        if not dismiss_done_bubble(r):
            break
    return r.until(idle, SETTLE_TIMEOUT / 3)


def _service(r, name, services, card_id=None, choose_card=None, deck_size=None):
    from .card_ops import _card_op

    kind, label = ('remove', '削除') if name == 'delete' else ('enhance', '強化')
    offer = (services or {}).get(name) or {}
    if offer.get('available') is False:
        return r.result(False, f'「{label}」不可用')
    image = r.shoot()
    if offer.get('used') or find_text(r.ocr(image), ('交換済',), region=SERVICE_USED_REGION[name]):
        return r.result(False, f'「{label}」{SERVICE_USED}')
    if cancel_visible(image):
        return r.result(False, '弹窗仍在，未开启服务', page_after=None)
    r.tap(SERVICE_TAP[name])
    opened, image = r.until(cancel_visible, SERVICE_TIMEOUT)
    r.snap(image, f'{kind}-dialog')
    if not opened:
        return r.result(False, f'点「{label}」后没打开选卡页（P 点不足？）')
    done = _card_op(kind, card_id, shoot=r.shoot, click=lambda x, y: r.tap((x, y)), clock=r.clock,
                    sleep=r.sleep, ocr=r.ocr, calib=r.calib is not None, expected_size=deck_size,
                    choose=partial(choose_card, kind) if choose_card else None)
    back, image = settle_after_op(r)
    r.snap(image, f'{kind}-back')
    return r.result(done, None if done else f'「{label}」没做成', page_after=PAGE if back else None)


def shop_shown(boxes):
    return find_text(boxes, SHOP_MARKS) is not None


def _leave(r, *, interval):
    # 轮间的后继页由轮间宿主判定。相談需连续看不到商店标记，避免把演出遮挡当成离场。
    def gone(image):
        return not cancel_visible(image) and not shelf_shown(image) and (interval or not shop_shown(r.ocr(image)))

    if not interval:
        ready, _ = r.until(shelf_shown, END_IDLE_WAIT)
        if not ready and dismiss_done_bubble(r):
            r.until(shelf_shown, END_IDLE_WAIT)
    start = r.shoot()
    r.snap(start, 'end-open')
    # 已有明确的离店框时直接处理。购买或刷新残框不属于本次离店。
    in_dialog = cancel_visible(start)
    if in_dialog and not find_text(r.ocr(start), ('相談終了確認', 'インターバル終了確認')):
        return r.result(False, '上一确认框未关闭，未再次点「終了」', page_after=None)
    if not interval and gone(start) and gone(r.shoot()):
        return r.result(True, page_after=None)

    def left(image):
        nonlocal consecutive
        consecutive = consecutive + 1 if gone(image) else 0
        return consecutive >= (1 if interval else END_LEFT_FRAMES)

    def confirm(image):
        nonlocal next_press
        if r.clock() < next_press or not cancel_visible(image):
            return
        # 已按「終了」或已识别原结束框，左侧白色按钮就是 Hiro 的弹窗依据。
        point = find_text(r.ocr(image), END_CONFIRM_TEXTS, region=(360, 1080, 720, 1240))
        r.snap(image, 'end-confirm')
        r.tap(point or CONFIRM_TAP)
        next_press = r.clock() + SKIP_EVERY

    for attempt in range(1 if interval else 1 + END_RETAPS):
        if attempt or not in_dialog:
            r.tap(END_TAP)
        next_press = r.clock()
        consecutive = 0
        ok, image = r.until(left, END_TIMEOUT, tick=confirm)
        r.snap(image, 'end')
        if ok:
            return r.result(True, page_after=None)
        if not shelf_shown(image):
            break
    return r.result(False, '点「終了」后没离开商店')


def tap_end(r):
    return _leave(r, interval=True)


def _end(r):
    return _leave(r, interval=False)


REROLL_REGION = (0, 1020, 260, 1140)
REROLL_TAP = {'consult': (108, 1085), 'interval': (108, 1066)}
REROLL_CONFIRM = ('リフレッシュする', 'リフレッシュ', '更新する', '決定', 'はい', 'OK')
REROLL_DIALOG_BUTTONS = (300, 1080, 720, 1240)
REROLL_CANCEL_TAP, REROLL_OK_TAP = (220, 1160), (520, 1160)
REROLL_TITLES = ('リフレッシュ実行確認', '相談リフレッシュ確認', 'リフレッシュ確認')
REROLL_TIMEOUT, REROLL_GRACE, REROLL_CHANGED_FRAMES = 10.0, 10.0, 2
JEWEL_WORDS = ('ジュエル',)
SHELF_REGION = (30, 470, 690, 870)
SHELF_CHANGED_MIN, SHELF_CHANGED_WEAK = 12.0, 6.0


def refresh_badge(boxes):
    left, top, right, bottom = REROLL_REGION
    return ''.join(word.replace(' ', '') for word, _, (x, y, x2, y2) in boxes
                   if left <= (x + x2) / 2 <= right and top <= (y + y2) / 2 <= bottom)


def shelf_diff(a, b):
    x, y, right, bottom = SHELF_REGION
    return roi_diff(a, b, (x, y, right-x, bottom-y), pad=0)


def reroll_dialog(boxes):
    return find_text(boxes, REROLL_TITLES) is not None


def _cancel_refresh(r, labels):
    r.tap(find_text(labels, ('キャンセル',), region=(0, 1080, 400, 1240)) or REROLL_CANCEL_TAP)


def cancel_reroll_dialog(r):
    image = r.shoot()
    labels = r.ocr(image)
    if not reroll_dialog(labels):
        return None
    r.snap(image, 'stale-reroll-dialog')
    _cancel_refresh(r, labels)
    return r.until(lambda im: not reroll_dialog(r.ocr(im)), DIALOG_TIMEOUT)[0]


def _reroll(r, scope, info):
    if (info or {}).get('available') is False:
        return r.result(False, '「リフレッシュ」不可用（次数用完 / P 不够）')
    before = r.shoot()
    labels = r.ocr(before)
    r.snap(before, 'reroll-open')
    badge = refresh_badge(labels)
    if not reroll_dialog(labels):
        button = find_text(labels, ('リフレッ',), region=REROLL_REGION)
        if not button and scope == 'consult' and 'あと' not in badge:
            return r.result(False, '画面上没有「リフレッシュ」按钮')
        r.tap(button or REROLL_TAP[scope])
    streak, last = 0, r.clock() - SKIP_EVERY
    jewel = confirmed = False

    def tick(image):
        nonlocal jewel, confirmed, last
        # 货架已经变化时只等第二次观察，不能把后页的 OK 当成刷新确认。
        if streak or r.clock() - last < SKIP_EVERY:
            return
        boxes = r.ocr(image)
        if find_text(boxes, JEWEL_WORDS):
            jewel = True
            r.snap(image, 'reroll-jewel')
            _cancel_refresh(r, boxes)
        elif not jewel:
            # 已点过只决定是否延长等待。按 Hiro 跟进当前确认框，不重开刷新或改为接受钻石。
            button = find_text(boxes, REROLL_CONFIRM, region=REROLL_DIALOG_BUTTONS)
            if button or reroll_dialog(boxes):
                r.snap(image, 'reroll-confirm')
                r.tap(button or REROLL_OK_TAP)
                confirmed = True
        last = r.clock()

    def changed(image):
        nonlocal streak
        if not shelf_shown(image) or reroll_dialog(boxes := r.ocr(image)):
            streak = 0
            return False
        if jewel:
            return True
        delta = shelf_diff(before, image)
        # P 点读错和单帧动画都不能证明刷新。小差异还要看到次数或标价改变。
        replaced = delta >= SHELF_CHANGED_MIN or (delta >= SHELF_CHANGED_WEAK and refresh_badge(boxes) != badge)
        streak = streak + 1 if replaced else 0
        return streak >= REROLL_CHANGED_FRAMES

    ok, image = r.until(changed, REROLL_TIMEOUT, tick=tick)
    if not ok and confirmed and not jewel:
        ok, image = r.until(changed, REROLL_GRACE, tick=tick)
    r.snap(image, 'reroll-done' if ok else 'reroll-not-done')
    if jewel:
        return r.result(False, '刷新要花ジュエル，已请求取消', page_after=r.page if consult_idle(image) else None)
    if not ok:
        if reroll_dialog(r.ocr(image)):
            cancel_reroll_dialog(r)
        return r.result(False, '点「リフレッシュ」后货架没换', page_after=r.page if consult_idle(r.shoot()) else None)
    return r.result(True)


def execute_shop(action: Action, page_fields: dict, *, shoot=None, click=None, clock=_clock, sleep=_sleep,
                 purchased=ocr_purchased, ocr=None, calib=True, choose_card=None, deck_size=None, runner=None) -> ExecutionResult:
    r = (runner or Run)(action, PAGE, shoot or device.screenshot, click or device.click, clock, sleep, label='相談', ocr=ocr, calib=calib)
    kind, args = action.kind, action.args or {}
    comm = clear_comm_error(r)
    if comm is not None:
        return comm
    if kind is not ActionKind.REROLL and cancel_reroll_dialog(r) is False:
        return r.result(False, '刷新确认框未关闭', page_after=None)
    if cancel_exchange_dialog(r) is False:
        return r.result(False, '「交換確認」未关闭', page_after=None)
    if kind is ActionKind.SHOP_END:
        return _end(r)
    if kind is ActionKind.REROLL:
        left = page_fields.get('rerolls_left')
        return _reroll(r, 'consult', dict(available=left > 0 if isinstance(left, int) else None))
    service = 'upgrade' if kind is ActionKind.SHOP_UPGRADE_CARD else args.get('service')
    if kind in (ActionKind.SHOP_UPGRADE_CARD, ActionKind.SHOP_BUY) and service in SERVICE_TAP:
        return _service(r, service, page_fields.get('services'), args.get('card_id'), choose_card, deck_size)
    if kind is ActionKind.SHOP_BUY and 'index' in args and not service:
        item = shelf_item(page_fields.get('shelf') or (), args['index'])
        if item is None:
            return r.result(False, f"货架第 {args['index']} 格不存在或读数冲突")
        return _buy(r, item, purchased)
    return r.result(False, f'相談执行器不支持 {action}')
