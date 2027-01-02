"""HIF 两轮之间的货架、体力与强化。决策和交易登记由当前培育会话提供。

流程、动作参数与已标定的画面阈值参考 matto49/hiro-gakumas-hero
df0d2ae9 produce/interval.py (AGPL-3.0-or-later，其中 KAA 派生部分 GPL-3.0)。
货架格号按同版 vision/shop.py 的实际识别顺序，身份与回执交给共享商店核对。
"""

import re
from functools import partial
from collections import Counter

from . import shop
from .ops import Run, find_text, orange_lit
from ..contracts import Action, ActionKind
from ..loop.errors import DriveTimeoutError
from ..vision.shop import CELL, INTERVAL_COLS, INTERVAL_ROWS
from ..devices.active import clock as now
from ..devices.active import sleep as pause
from ..devices.active import device
from ..brain.hif_rules import interval_recover_price

PAGE = 'HIF_ROUND_INTERVAL'
ENTER_TIMEOUT, LEAVE_TIMEOUT, SETTLE_TIMEOUT = 8., 10., 10.
DIALOG_TIMEOUT, DECK_TIMEOUT, SKIP_EVERY = 3., 3., 1.
UPGRADE_TAP, RECOVER_TAP = (176, 928), (622, 930)
RECOVER_MINUS, RECOVER_PLUS = (135, 945), (585, 945)
RECOVER_HP, RECOVER_PRICE = 2, interval_recover_price(2)
RECOVER_MAX_TIMES, RECOVER_STEP_WAIT = 20, .25
MAX_BUY_FAILS, MAX_FAIL_STREAK = 2, 3
HP_BAND, RECOVER_AMOUNT_BAND = (320, 50, 440, 95), (300, 750, 420, 805)
DIALOG_BUTTONS = (360, 1080, 720, 1240)
RECOVER_CONFIRM = ('回復する', '回復', '決定', 'はい', 'OK')
UPGRADE_CONFIRM = ('強化する', '強化', '決定', 'はい', 'OK')
DIGIT_FIX = str.maketrans('ろるOo〇lI|SsB／', '33000111558/')
_GROUPS = ('cards', 'changes', 'drinks')
DEFAULT_CENTERS = {
    row * len(INTERVAL_COLS) + col: (x + CELL // 2, y + CELL // 2)
    for row, y in enumerate(INTERVAL_ROWS) for col, x in enumerate(INTERVAL_COLS)
}


def _numbers(boxes, region):
    left, top, right, bottom = region
    for text, _, (x, y, x2, y2) in boxes:
        if left <= (x + x2) // 2 <= right and top <= (y + y2) // 2 <= bottom:
            yield text.replace(' ', '').translate(DIGIT_FIX)


def read_hp(img, ocr):
    """全帧读不到完整上限时复用行动页的局部读数。读全却矛盾时不推断。"""
    conflict = False
    for text in _numbers(ocr(img), HP_BAND):
        if match := re.search(r'(\d+)/(\d+)', text):
            hp, cap = map(int, match.groups())
            if hp <= cap and 0 < cap < 100:
                return hp, cap
            conflict |= cap >= 10
    if conflict:
        return None
    from ..vision.action import read_stamina

    return read_stamina(img)


def screen_status(shoot=None, ocr=None, fallback=None, tries=3, *, on_read=None):
    from .ops import ocr_boxes

    read = ocr or ocr_boxes
    hp = points = None
    for attempt in range(tries):
        image = (shoot or device.screenshot)()
        fields = {}
        if hp is None:
            hp = read_hp(image, read)
            if hp is not None:
                fields.update(stamina=hp[0], max_stamina=hp[1])
        if points is None:
            points = shop.read_p(image, read)
            if points is not None:
                fields['produce_point'] = points
        # 不把不同帧拼成一帧，也不把账本补值标成新读数。全空时保留本次未读到的观察。
        if on_read is not None and (fields or (attempt == tries - 1 and hp is None and points is None)):
            on_read(fields)
        if hp is not None and points is not None:
            return *hp, points
    status = (*(hp or (None, None)), points)
    if fallback is None:
        return status
    carried = fallback() or (None, None, None)
    return tuple(value if value is not None else carried[i] for i, value in enumerate(status))


def on_interval(img, ocr):
    return find_text(ocr(img), 'インターバル', region=(30, 25, 200, 70)) is not None


def find_item(page_fields, index):
    """Use Hiro's numbered interval grid even when the slot has no readable card name."""
    if index not in DEFAULT_CENTERS:
        return None
    shelf = (page_fields or {}).get('interval') or {}
    rows = (item for group in _GROUPS for item in shelf.get(group) or ())
    return shop.shelf_item(rows, index, default=DEFAULT_CENTERS[index])


def mark_known(page_fields, bought, blocked):
    fields = dict(page_fields or {})
    if shelf := fields.get('interval'):
        skip = bought | blocked
        fields['interval'] = dict(shelf)
        for group in _GROUPS:
            fields['interval'][group] = [dict(row, purchased=True) if row.get('index') in skip else row
                                         for row in shelf.get(group) or ()]
    return fields


def _recover_dialog(boxes):
    return find_text(boxes, '体力回復確認') is not None


def _clear_recover_dialog(r, *, accept):
    image = r.shoot()
    boxes = r.ocr(image)
    if not _recover_dialog(boxes):
        return None
    r.snap(image, 'stale-recover-dialog')
    point = (find_text(boxes, '回復する', region=DIALOG_BUTTONS) if accept
             else find_text(boxes, 'キャンセル', region=shop.CANCEL_TEXT_REGION))
    r.tap(point or ((500, 1160) if accept else (220, 1160)))
    # 已经打开的回復框只等关框。体力和 P 点由下一次状态读取提供。
    closed, _ = r.until(lambda im: not _recover_dialog(r.ocr(im)), SETTLE_TIMEOUT)
    return closed


def _recover_times(hp0, p0, target_hp):
    if hp0 is None or target_hp is None:
        return 1
    cost = interval_recover_price(min(target_hp, hp0[1]) - hp0[0])
    if p0 is not None:
        cost = min(cost, p0)
    return max(1, min(RECOVER_MAX_TIMES, cost // RECOVER_PRICE))


def _set_amount(r, times):
    """首次从一格加量，随后最多三轮按当前 +N 修正。相同读数也可能是上一按没有生效。"""
    def move(steps):
        for _ in range(abs(steps)):
            r.tap(RECOVER_PLUS if steps > 0 else RECOVER_MINUS)
            r.sleep(RECOVER_STEP_WAIT)

    move(times - 1)
    for _ in range(3):
        amount = next((int(text[1:]) for text in _numbers(r.ocr(r.shoot()), RECOVER_AMOUNT_BAND)
                       if re.fullmatch(r'[+＋]\d+', text)), None)
        if amount is None or not (steps := (times * RECOVER_HP - amount) // RECOVER_HP):
            break
        move(steps)


def _confirm(r, labels, *, wait_first=False):
    next_press = r.clock() + (SKIP_EVERY if wait_first else 0)

    def tick(image):
        nonlocal next_press
        if r.clock() < next_press:
            return
        point = find_text(r.ocr(image), labels, region=DIALOG_BUTTONS)
        if point:
            r.snap(image, 'confirm')
            r.tap(point)
            next_press = r.clock() + SKIP_EVERY

    return tick


def _debited(r, image, points):
    return points is not None and (after := shop.read_p(image, r.ocr)) is not None and after < points


def _recover(r, info, target_hp=None):
    if (info or {}).get('available') is False:
        return r.result(False, '「回復」不可用')
    before = r.shoot()
    hp, points = read_hp(before, r.ocr), shop.read_p(before, r.ocr)
    if hp is not None and target_hp is not None and hp[0] >= min(target_hp, hp[1]):
        return r.result(False, f'体力已到目标 {target_hp}')
    times = _recover_times(hp, points, target_hp)
    r.tap(RECOVER_TAP)
    if times > 1 and r.until(lambda im: _recover_dialog(r.ocr(im)), DIALOG_TIMEOUT)[0]:
        _set_amount(r, times)

    def applied(image):
        if not shop.shelf_shown(image) or _recover_dialog(r.ocr(image)):
            return False
        after = read_hp(image, r.ocr)
        return (hp is not None and after is not None and after[0] > hp[0]) or _debited(r, image, points)

    ok, image = r.until(applied, SETTLE_TIMEOUT, tick=_confirm(r, RECOVER_CONFIRM))
    r.snap(image, 'back')
    return r.result(ok, None if ok else '回復后体力没增加、P 点也没减少', page_after=PAGE if ok or shop.shelf_shown(image) else None)


def dismiss_upgrade_result(image):
    """A resumed interval may still show the previous purchase's result over its shelf."""
    if not getattr(image, 'size', 0) or shop.shelf_shown(image):
        return False
    run = Run(Action(ActionKind.CONTINUE), PAGE, device.screenshot, device.click, now, pause)
    return shop.dismiss_done_bubble(run, words=('強化しました',))


def _upgrade(r, card_index, info, card_id=None, choose_card=None, deck_size=None):
    if (info or {}).get('available') is False:
        return r.result(False, '「強化」不可用')
    position = None
    if not card_id and choose_card is None:
        from .special_guidance import grid_center

        position = grid_center(card_index)
        if position is None:
            return r.result(False, f'第 {card_index} 张卡不在可见范围')
        points = shop.read_p(r.shoot(), r.ocr)
    r.tap(UPGRADE_TAP)
    opened, image = r.until(shop.cancel_visible, DECK_TIMEOUT)
    r.snap(image, 'deck')
    if not opened:
        return r.result(False, '点「強化」后没打开牌组选卡页')
    if position is None:
        from .card_ops import _card_op

        done = _card_op('enhance', card_id, shoot=r.shoot, click=lambda x, y: r.tap((x, y)), clock=r.clock,
                        sleep=r.sleep, ocr=r.ocr, calib=r.calib is not None, expected_size=deck_size,
                        choose=partial(choose_card, 'enhance') if choose_card else None)
        back, image = shop.settle_after_op(r, idle=shop.shelf_shown)
        r.snap(image, 'back')
        return r.result(done, None if done else '「強化」未确认', page_after=PAGE if back else None)

    r.tap(position)
    picked, image = r.until(lambda im: shop.selected(im, position) and orange_lit(im, shop.CONFIRM_BTN), DIALOG_TIMEOUT)
    r.snap(image, 'pick')
    if not picked:
        r.tap(shop.CANCEL_TAP)
        return r.result(False, f'第 {card_index} 张未选中或确认键未亮，已取消')
    r.tap(shop.CONFIRM_TAP)

    def upgraded(image):
        return (find_text(r.ocr(image), '強化しました') is not None
                or (shop.shelf_shown(image) and _debited(r, image, points)))

    done, image = r.until(upgraded, SETTLE_TIMEOUT, tick=_confirm(r, UPGRADE_CONFIRM, wait_first=True))
    r.snap(image, 'back')
    if not done:
        return r.result(False, '未见「強化しました」且未核实扣款', page_after=None)
    back = shop.shelf_shown(image) or shop.settle_after_op(r, idle=shop.shelf_shown)[0]
    return r.result(True, page_after=PAGE if back else None)


def _end(r):
    result = shop.tap_end(r)
    if not result.ok:
        return result
    # 货架消失得比左上角标题早。标题淡出前回主循环会再次进入轮间。
    left, image = r.until(lambda im: not on_interval(im, r.ocr), LEAVE_TIMEOUT)
    r.snap(image, 'left' if left else 'still-interval')
    return r.result(left, None if left else '点「本戦へ」后左上仍是「インターバル」', page_after=None if left else PAGE)


def execute_interval(action, page_fields, *, shoot=None, click=None, clock=now, sleep=pause, purchased=shop.ocr_purchased,
                     confirm_reader=shop._read_dialog, ocr=None, calib=True, choose_card=None, deck_size=None, runner=None):
    """一次只执行一个动作。宿主可按本次动作注入购买回执或换出选牌的 Run。"""
    r = (runner or Run)(action, PAGE, shoot or device.screenshot, click or device.click, clock, sleep,
                        label='轮间', ocr=ocr, calib=calib)
    kind, args = action.kind, action.args or {}
    shelf = (page_fields or {}).get('interval') or {}
    end = kind is ActionKind.INTERVAL_END
    recover = kind is ActionKind.INTERVAL_BUY and args.get('service') == 'recover'
    comm = shop.clear_comm_error(r)
    if comm is not None:
        return comm
    if kind is ActionKind.REROLL:
        if shop.reroll_dialog(r.ocr(r.shoot())):
            return shop._reroll(r, 'interval', shelf.get('refresh'))
    elif shop.cancel_reroll_dialog(r) is False:
        return r.result(False, '刷新确认框未关闭', page_after=None)
    if shop.cancel_exchange_dialog(r) is False:
        return r.result(False, '交换确认框未关闭', page_after=None)
    stale = _clear_recover_dialog(r, accept=recover)
    if stale is False:
        return r.result(False, '「体力回復確認」未关闭', page_after=None)
    if stale and recover:
        return r.result(True)
    if end and not on_interval(r.shoot(), r.ocr):
        return r.result(True, page_after=None)
    ready, image = r.until(shop.shelf_shown, ENTER_TIMEOUT)
    r.snap(image, 'open')
    if not ready:
        if end and not on_interval(r.shoot(), r.ocr):
            return r.result(True, page_after=None)
        return r.result(False, '轮间主画面没出现', page_after=None)
    if end:
        return _end(r)
    if kind is ActionKind.REROLL:
        return shop._reroll(r, 'interval', shelf.get('refresh'))
    if kind is ActionKind.INTERVAL_UPGRADE_CARD:
        return _upgrade(r, int(args.get('card_index', -1)), shelf.get('upgrade'), args.get('card_id'), choose_card, deck_size)
    if recover:
        return _recover(r, shelf.get('recover'), args.get('target_hp'))
    if kind is ActionKind.INTERVAL_BUY and 'index' in args:
        item = find_item(page_fields, int(args['index']))
        if item is None:
            return r.result(False, f"轮间第 {args['index']} 格不存在或读数冲突")
        return shop._buy(r, item, purchased, confirm_reader)
    return r.result(False, f'轮间执行器不支持 {action}')


def _goal(cap, hp_target):
    if cap is None or hp_target is None:
        return cap
    return min(cap, hp_target(cap))


def interval_loop(observe, decide, record=None, *, execute=execute_interval, status=screen_status, max_steps=12, hp_target=None,
                  pending_slot=None):
    """已到账和失败次数只属于当前货架。刷新成功后下一帧不能复用旧格。"""
    bought, failures = set(), Counter()
    if pending_slot is not None:
        failures[pending_slot] = MAX_BUY_FAILS
    cached, streak = None, 0
    for _ in range(max_steps):
        fields = dict(observe() or {})
        if fields.get('interval'):
            cached = fields['interval']
        elif cached is not None:
            fields['interval'] = cached
        blocked = {idx for idx, count in failures.items() if count >= MAX_BUY_FAILS}
        fields = mark_known(fields, bought, blocked)
        decision = decide(fields)
        action = decision.action
        if action.kind is ActionKind.INTERVAL_END:
            break
        buy = action.kind is ActionKind.INTERVAL_BUY
        args = action.args or {}
        slot = args.get('index') if buy else None
        streak += 1
        if action.kind is not ActionKind.WAIT and slot not in bought and slot not in blocked:
            if buy and args.get('service') == 'recover' and 'target_hp' not in args:
                target = _goal(status()[1], hp_target)
                if target is not None:
                    action = Action(action.kind, dict(args, target_hp=target))
            result = execute(action, fields)
            if record is not None:
                record(decision, result)
            if result.ok:
                streak = 0
                if action.kind is ActionKind.REROLL:
                    failures.clear()
                    bought.clear()
                    cached = None
                elif slot is not None:
                    bought.add(slot)
            elif slot is not None:
                if args.get('service') == 'change' and result.page_after is None:
                    from . import card_ops

                    # 换出已提交且观察到关闭，货架却未返回。不能重买或按旧余额进入收尾。
                    # change_interval 在每笔开始时清空此值，仅由本次确认过的实际换出牌填入。
                    if card_ops.LAST_CHANGED:
                        raise DriveTimeoutError('轮间换出已确认，尚未返回货架')
                if list(shop.CONFIRM_TAP) in result.taps:
                    failures[slot] = MAX_BUY_FAILS
                else:
                    failures[slot] += 1
        if streak >= MAX_FAIL_STREAK:
            break
    return finish_interval(execute, status, record, hp_target)


def finish_interval(execute, status=screen_status, record=None, hp_target=None):
    """给离场前的体力补足留下两次余量。每步用实际结果更新会话，再重新读取余额。"""
    def perform(action):
        result = execute(action, {})
        if record is not None:
            record(None, result)
        return result.ok

    hp, cap, points = status()
    target = _goal(cap, hp_target)
    if hp is not None and target is not None:
        failures = 0
        for _ in range(interval_recover_price(target - hp) // RECOVER_PRICE + 2):
            if hp is None or hp >= target or (points is not None and points < RECOVER_PRICE) or failures >= 2:
                break
            ok = perform(Action(ActionKind.INTERVAL_BUY, dict(service='recover', target_hp=target)))
            failures = 0 if ok else failures + 1
            before = hp
            hp, _, points = status()
            if ok and (hp is None or hp <= before):
                # 成交后仍是旧体力或缺读，不能按相同缺口再次付费。
                break
    return perform(Action(ActionKind.INTERVAL_END))
