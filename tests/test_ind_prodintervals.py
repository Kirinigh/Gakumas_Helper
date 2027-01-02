"""离线轮间流程。模拟归一化画面和 OCR 输入，不接入真机。"""

from types import SimpleNamespace as Obj

import cv2
import numpy as np
import pytest

from agent.production.vision import action as vision
from agent.production.produce import shop, handlers
from agent.production.produce import interval as iv
from agent.production.produce import interval_exit as leave
from agent.production.contracts import Action, Decision, ActionKind, ExecutionResult
from agent.production.vision.ocr import Box
from agent.production.loop.errors import HandBack, DriveTimeoutError
from agent.production.devices.base import DeviceError

BUY, END = ActionKind.INTERVAL_BUY, ActionKind.INTERVAL_END
TITLE = ('インターバル', 110, 48)
CELL = dict(index=2, card_id='p_card-01-act-3_049', price=50, center=[437, 560])


def _boxes(*labels):
    return [(word, 1., (x - 5, y - 6, x + 5, y + 6)) for word, x, y in labels]


def _frame(*, shelf=False, selected=None, dialog=False):
    image = np.zeros((1280, 720, 3), dtype=np.uint8)

    def paint(rect, hsv):
        x, y, width, height = rect
        image[y:y+height, x:x+width] = hsv

    if shelf:
        paint(shop.END_PILL, (0, 0, 225))
        paint(shop.EXCHANGE_BTN, (14, 120, 180))
    if selected:
        x, y = selected
        paint((x - 70, y - 70, 140, 140), (15, 220, 240))
        paint(shop.EXCHANGE_BTN, (15, 220, 240))
    if dialog:
        paint(shop.CANCEL_PILL, (0, 0, 235))
        paint(shop.CONFIRM_BTN, (15, 220, 240))
    return cv2.cvtColor(image, cv2.COLOR_HSV2BGR)


class Screen:
    def __init__(self):
        self.frame = 'idle'
        self.images = {'idle': _frame(shelf=True)}
        self.labels = {'idle': [TITLE, ('23/43', 383, 70), ('100', 382, 114)]}
        self.next = {}
        self.taps = []
        self.elapsed = 0

    def tap(self, x, y):
        self.taps.append((x, y))
        self.frame = self.next[self.frame, (x, y)]

    def sleep(self, seconds):
        self.elapsed += seconds

    def read(self, image):
        frame = next(key for key, current in self.images.items() if current is image)
        return _boxes(*self.labels.get(frame, []))

    def run(self, action, fields=None, **options):
        return iv.execute_interval(action, fields or {}, shoot=lambda: self.images[self.frame], click=self.tap,
                                   clock=lambda: self.elapsed, sleep=self.sleep, ocr=self.read, calib=False, **options)


def test_status_keeps_zero_and_rejects_conflict(monkeypatch):
    frames = iter([_boxes(('0', 382, 114), ('43/23', 370, 65)), _boxes(('110', 382, 114), ('♥2l／3ろ', 375, 60))])
    monkeypatch.setattr(vision, 'read_stamina', pytest.fail)
    assert iv.screen_status(shoot=lambda: next(frames), ocr=lambda x: x, fallback=pytest.fail) == (21, 33, 0)
    assert iv.read_hp(None, lambda _: _boxes(('33/21', 390, 64))) is None
    monkeypatch.setattr(vision, 'read_stamina', lambda _: (21, 33))
    assert iv.screen_status(shoot=lambda: None, ocr=lambda _: _boxes(('21/3', 370, 70)), fallback=lambda: (1, 55, 60)) == (21, 33, 60)


def test_actual_grid_and_missing_or_ambiguous_item():
    fields = dict(interval=dict(changes=[dict(index=2, card_id='A')], cards=[dict(index=5, card_id='B')]))
    assert iv.find_item(fields, 2)['center'] == [437, 560]
    assert iv.find_item(fields, 5)['center'] == [277, 754]
    assert 'center' not in fields['interval']['changes'][0]
    fields['interval']['changes'][0]['center'] = [450, 563]
    assert iv.find_item(fields, 2)['center'] == [450, 563]
    fields['interval']['cards'].append(CELL)
    screen = Screen()
    for data in (fields, dict(interval=dict(changes=[dict(CELL, purchased=True)]))):
        assert not screen.run(Action(BUY, dict(index=2)), data).ok
    assert not screen.taps


@pytest.mark.parametrize('items', [[], [dict(CELL, card_id=None)], [CELL, dict(CELL)]])
def test_numbered_slot_with_missing_or_repeated_art_uses_original_interval_grid(items):
    screen = _buy_screen()
    fields = dict(interval=dict(cards=items))
    item = iv.find_item(fields, 2)
    assert item['center'] == CELL['center'] and item['index'] == 2
    assert item.get('card_id') == (items[0].get('card_id') if items else None)
    assert iv.find_item(fields, 1000) is None
    result = screen.run(Action(BUY, dict(index=2)), fields, purchased=lambda *_: False, confirm_reader=None)
    assert result.ok and screen.taps == [tuple(CELL['center']), shop.EXCHANGE_TAP, shop.CONFIRM_TAP]


def _buy_screen():
    s = Screen()
    center = tuple(CELL['center'])
    s.images.update(picked=_frame(shelf=True, selected=center), confirm=_frame(dialog=True), back=_frame(shelf=True))
    s.labels.update(confirm=[('キャンセル', 180, 1160)], back=[TITLE, ('50', 382, 114)])
    s.next.update({('idle', center): 'picked', ('picked', shop.EXCHANGE_TAP): 'confirm',
                   ('confirm', shop.CONFIRM_TAP): 'back', ('confirm', shop.CANCEL_TAP): 'back'})
    return s


@pytest.mark.parametrize('wrong', [False, True])
def test_sale_uses_injected_runner_and_shared_item_check(wrong):
    s, submitted = _buy_screen(), []
    fields = dict(interval=dict(cards=[dict(CELL, index=0)]))

    class Purchase(iv.Run):
        def tap(self, point):
            if point == shop.CONFIRM_TAP:
                submitted.append(iv.find_item(fields, self.action.args['index']))
            return super().tap(point)

    dialog = dict(kind='exchange', item=dict(card_id='different' if wrong else CELL['card_id']))
    outcome = s.run(Action(BUY, dict(index=0)), fields, runner=Purchase, purchased=lambda *_: False, confirm_reader=lambda _: dialog)
    assert outcome.ok is not wrong
    assert outcome.page_before == iv.PAGE
    assert s.taps == [tuple(CELL['center']), shop.EXCHANGE_TAP, shop.CANCEL_TAP if wrong else shop.CONFIRM_TAP]
    assert submitted == ([] if wrong else [fields['interval']['cards'][0]])
    assert outcome.taps == list(map(list, s.taps))


@pytest.mark.parametrize('direct,readable,returned', [(True, True, True), (False, True, True), (False, False, True), (True, True, False)])
def test_exchange_grid_is_never_skipped_as_acquisition(monkeypatch, direct, readable, returned):
    from agent.production.vision import deck, ui_templates
    from agent.production.devices import active
    from agent.production.produce import card_ops
    from agent.route.cultivation_run import _purchase_runner
    from agent.route.chinai77_execution import change_interval

    s = _buy_screen()
    grid = s.images['grid'] = _frame(dialog=True)
    if not returned:
        s.images['back'] = _frame()
    s.next[('picked', shop.EXCHANGE_TAP) if direct else ('confirm', shop.CONFIRM_TAP)] = 'grid'
    s.next.update({('grid', (287, 740)): 'grid', ('grid', (520, 1161)): 'back'})
    cards = [dict(index=i, center=[140 + i * 147, 740], card_id='same', upgrade=1-i) for i in (0, 1)]

    def tap(x, y):
        s.tap(x, y)
        return len(s.taps)

    rt = Obj(clock=lambda: s.elapsed, sleep=s.sleep, checkpoint=lambda: None,
             screen=Obj(shot=lambda: Obj(img=s.images[s.frame])), device=Obj(tap=tap), classify=lambda _: Obj(name=iv.PAGE))

    def template(name):
        return Obj(exists=lambda frame: name == 'InProduce.DialogCardChange2.Title' and frame is grid,
                   find_all=lambda frame, **kw: [Obj(score=1., center=(520, 1161))] if frame is grid else [])

    def read(frame, area, **kw):
        return dict(cards=cards if readable else [], selected_card=cards[1] if readable else None)

    monkeypatch.setattr(ui_templates, 'tpl', template)
    monkeypatch.setattr(deck, 'confirm_kind', lambda *_a, **_kw: 'exchange')
    monkeypatch.setattr(deck, '_marks', lambda *_: [(132, 498), (279, 499)])
    monkeypatch.setattr(deck, 'dialog_scroll', lambda *_: dict(scrollable=False))
    monkeypatch.setattr(deck, 'read_card_dialog', read)
    fields = dict(interval=dict(changes=[CELL]))
    action = Action(BUY, dict(index=2, service='change', card_id=CELL['card_id'], price=50, remove_card_id='same', remove_upgrade=0))

    def execute(action, fields, *, runner):
        return s.run(action, fields, runner=runner, confirm_reader=lambda _: dict(kind='exchange', item=CELL))

    with active.bound(rt), card_ops.segment_scope():
        def change(action, fields):
            return change_interval(rt, execute, action, fields, runner=_purchase_runner(rt, iv.Run))

        if returned:
            result = change(action, fields)
            assert result.ok is readable
        else:
            receipts = []
            with pytest.raises(DriveTimeoutError, match='换出'):
                iv.interval_loop(lambda: fields, lambda _: Decision(action), lambda d, r: receipts.append(r),
                                 execute=change, status=pytest.fail)
            result, = receipts
            assert not result.ok and result.page_after is None
        assert card_ops.LAST_CHANGED == (dict(card_id='same', upgrade=0) if readable else None)
    expected = [tuple(CELL['center']), shop.EXCHANGE_TAP] + ([] if direct else [shop.CONFIRM_TAP])
    assert s.taps == expected + ([(287, 740), (520, 1161)] if readable else [])
    assert result.taps == list(map(list, s.taps))
    assert shop.SKIP_TAP not in s.taps


@pytest.mark.parametrize('delivered', [True, False])
def test_late_purchase_remains_one_dispatch_until_matching_acquisition(monkeypatch, delivered):
    from agent.route.cultivation_run import _purchase_runner, _interval_execution
    from agent.route.cultivation_dispatch import RouteReceipts

    s = _buy_screen()
    s.labels['back'] = s.labels['idle']
    fields = dict(interval=dict(cards=[dict(CELL, index=0)]))
    session = Obj(state=Obj(page_fields=fields, produce={}), trace=Obj(mode='main'))
    device = Obj(last_dispatch=None)
    device.route_receipts = RouteReceipts(device, {}, lambda: None)
    original = s.tap

    def dispatch(x, y):
        original(x, y)
        device.last_dispatch = Obj(operation='post_click', status='succeeded', point=(x, y), receipt_id=len(s.taps))

    s.tap = dispatch
    acquired = object()
    monkeypatch.setattr(shop, 'ocr_purchased', lambda *_: False)

    def classify(image):
        if image is acquired:
            return Obj(name='ACQUIRE', fields=dict(card_id=CELL['card_id'] if delivered else 'other'))
        return Obj(name=iv.PAGE)

    def wait_until(check, timeout):
        assert not check(Obj(img=acquired))
        frame = Obj(img=s.images['back'])
        return check(frame), frame

    rt = Obj(raw_device=device, session=session, clock=lambda: s.elapsed, idle_stop_s=5, classify=classify,
             wait_until=wait_until, advance=lambda *_: True)

    def execute(action, fields, *, runner):
        return s.run(action, fields, runner=runner, confirm_reader=lambda _: dict(kind='exchange', item=CELL), purchased=lambda *_: False)

    run = _interval_execution(rt, execute, runner=_purchase_runner(rt, iv.Run))
    action = Action(BUY, dict(index=0))
    if delivered:
        result = run(action, fields)
        assert result.ok and result.page_after == iv.PAGE
    else:
        assert not run(action, fields).ok
    assert s.taps == [tuple(CELL['center']), shop.EXCHANGE_TAP, shop.CONFIRM_TAP]
    # 会话 record 收到结果后才可清除，执行器本身不会删掉原交易。
    assert device.route_receipts.pending['job_id'] == 3
    assert device.route_receipts.pending['item'] == fields['interval']['cards'][0]


@pytest.mark.parametrize(('hp', 'points', 'ok'), [(27, 100, True), (23, 80, True), (23, 100, False)])
def test_recovery_requires_charge_or_hp_and_checks_slider(hp, points, ok):
    s = Screen()
    s.images.update(dialog=_frame(dialog=True), plus=_frame(dialog=True), back=_frame(shelf=True))
    s.labels.update(dialog=[('体力回復確認', 300, 480)], plus=[('体力回復確認', 300, 480), ('＋4', 350, 770), ('回復する', 513, 1160)],
                    back=[TITLE, (f'{hp}/43', 390, 60), (str(points), 382, 114)])
    s.next.update({('idle', iv.RECOVER_TAP): 'dialog', ('dialog', iv.RECOVER_PLUS): 'plus', ('plus', (513, 1160)): 'back'})
    result = s.run(Action(BUY, dict(service='recover', target_hp=27)))
    assert result.ok is ok
    assert s.taps == [iv.RECOVER_TAP, iv.RECOVER_PLUS, (513, 1160)]
    assert iv._recover_times((10, 45), 35, 45) == 3
    assert iv._recover_times((0, 55), None, 55) == 20


def test_known_recovery_dialog_falls_back_to_its_button_but_missing_shelf_does_not_tap():
    s = Screen()
    s.labels['idle'] = [('体力回復確認', 360, 480)]
    s.next['idle', (500, 1160)] = 'idle'
    assert not s.run(Action(BUY, dict(service='recover'))).ok
    assert s.taps == [(500, 1160)]
    s.images['idle'] = _frame()
    s.labels['idle'] = [TITLE]
    assert not s.run(Action(END)).ok
    assert s.elapsed >= iv.ENTER_TIMEOUT
    assert s.taps == [(500, 1160)]


@pytest.mark.parametrize('returned', [True, False])
def test_existing_recovery_sheet_closing_hands_off_to_the_next_status_read(returned):
    s = Screen()
    s.frame = 'dialog'
    s.images.update(dialog=_frame(), back=_frame(shelf=returned))
    s.labels.update(dialog=[('体力回復確認', 300, 480), ('回復する', 513, 1160)])
    s.next['dialog', (513, 1160)] = 'back'
    action = Action(BUY, dict(service='recover'))
    result = s.run(action)
    assert result.ok and result.page_after == iv.PAGE
    assert s.elapsed < iv.SETTLE_TIMEOUT
    assert s.taps == [(513, 1160)]


@pytest.mark.parametrize('amounts,buttons', [
    (['+2', '+2', '+2'], [iv.RECOVER_PLUS] * 4),
    (['+2', '+2', '+4'], [iv.RECOVER_PLUS] * 3),
    (['+6', '+4'], [iv.RECOVER_PLUS, iv.RECOVER_MINUS]),
    (['+5', '+4'], [iv.RECOVER_PLUS, iv.RECOVER_MINUS]),
    (['+3'], [iv.RECOVER_PLUS]),
    ([''], [iv.RECOVER_PLUS]),
])
def test_amount_keeps_up_to_three_visible_corrections_after_initial_presses(amounts, buttons):
    s = Screen()
    reads = iter(amounts)
    run = Obj(tap=s.taps.append, sleep=s.sleep, shoot=lambda: _boxes((next(reads), 350, 770)), ocr=lambda frame: frame)
    iv._set_amount(run, 2)
    assert s.taps == buttons
    assert s.elapsed == pytest.approx(len(buttons) * iv.RECOVER_STEP_WAIT)


@pytest.mark.parametrize('case', ['recover', 'stale', 'upgrade', 'selected'])
def test_interval_confirmation_polls_only_the_existing_dialog_without_claiming_spend(case):
    from agent.production.produce.special_guidance import grid_center

    s = Screen()
    s.images['dialog'] = _frame(dialog=True)
    if case in ('recover', 'stale'):
        action = Action(BUY, dict(service='recover'))
        if case == 'stale':
            s.frame = 'dialog'
            s.images['dialog'] = _frame()
        s.labels['dialog'] = [('体力回復確認', 300, 480), ('回復する', 513, 1160)]
        s.next.update({('idle', iv.RECOVER_TAP): 'dialog', ('dialog', (513, 1160)): 'dialog'})
        expected = [(513, 1160)] if case == 'stale' else [iv.RECOVER_TAP] + [(513, 1160)] * 10
    else:
        action = Action(ActionKind.INTERVAL_UPGRADE_CARD, dict(card_index=0))
        pos = grid_center(0)
        s.images.update(deck=_frame(dialog=True), picked=_frame(dialog=True, selected=pos))
        s.labels.update(picked=[('強化', *shop.CONFIRM_TAP)], dialog=[('強化する', 513, 1160)])
        s.next.update({('idle', iv.UPGRADE_TAP): 'deck', ('deck', pos): 'picked',
                       ('picked', shop.CONFIRM_TAP): 'picked' if case == 'selected' else 'dialog', ('dialog', (513, 1160)): 'dialog'})
        expected = [iv.UPGRADE_TAP, pos, shop.CONFIRM_TAP] + [shop.CONFIRM_TAP if case == 'selected' else (513, 1160)] * 9

    assert not s.run(action).ok
    assert s.taps == expected


@pytest.mark.parametrize('word,y,expected', [
    ('仕切り直しを強化しました', 989, True),
    ('仕切り直しを強化しました', 500, False),
    ('強化する', 989, False),
    ('交換しました', 989, False),
])
def test_resume_interval_only_dismisses_the_upgrade_result(monkeypatch, word, y, expected):
    from agent.production.produce import ops

    img, taps = _frame(), []
    monkeypatch.setattr(iv, 'device', Obj(screenshot=lambda: img, click=lambda *point: taps.append(point)))
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: _boxes((word, 280, y)))
    assert not iv.dismiss_upgrade_result(_frame(shelf=True))
    assert iv.dismiss_upgrade_result(img) is expected
    assert taps == ([(280, 989)] if expected else [])


def test_known_interval_upgrade_returns_through_completion_bubble(monkeypatch):
    from agent.production.produce import card_ops

    s = Screen()
    s.images.update(deck=_frame(dialog=True), bubble=_frame())
    s.next.update({('idle', iv.UPGRADE_TAP): 'deck', ('bubble', (280, 989)): 'idle'})
    s.labels['bubble'] = [('仕切り直しを強化しました', 280, 989)]

    def select(kind, card_id, **kwargs):
        assert (kind, card_id, kwargs['expected_size']) == ('enhance', 'p_card-00-men-3_005', 22)
        s.frame = 'bubble'
        return True

    monkeypatch.setattr(card_ops, '_card_op', select)
    result = s.run(Action(ActionKind.INTERVAL_UPGRADE_CARD, dict(card_id='p_card-00-men-3_005')), deck_size=22)
    assert result.ok and result.page_after == iv.PAGE
    assert s.taps == [iv.UPGRADE_TAP, (280, 989)]


def test_index_upgrade_waits_for_selected_and_debit():
    from agent.production.produce.special_guidance import grid_center

    s = Screen()
    pos = grid_center(0)
    s.images.update(deck=_frame(dialog=True), picked=_frame(dialog=True, selected=pos), back=_frame(shelf=True))
    s.labels.update(back=[TITLE, ('0', 382, 114)])
    s.next.update({('idle', iv.UPGRADE_TAP): 'deck', ('deck', pos): 'picked', ('picked', shop.CONFIRM_TAP): 'back'})
    assert not s.run(Action(ActionKind.INTERVAL_UPGRADE_CARD, dict(card_index=12))).ok
    assert s.run(Action(ActionKind.INTERVAL_UPGRADE_CARD, dict(card_index=0))).ok
    assert s.taps == [iv.UPGRADE_TAP, pos, shop.CONFIRM_TAP]


def test_exit_has_no_second_tap_during_fade():
    s = Screen()
    s.images.update(confirm=_frame(dialog=True), fade=_frame(), left=_frame())
    s.labels.update(confirm=[('本戦へ', 510, 1160)], fade=[TITLE])
    s.next.update({('idle', shop.END_TAP): 'confirm', ('confirm', (510, 1160)): 'fade'})
    advance = s.sleep

    def sleep(seconds):
        advance(seconds)
        if s.elapsed > 2:
            s.frame = 'left'

    s.sleep = sleep
    assert s.run(Action(END)).ok and s.elapsed > 2
    assert s.run(Action(END)).ok
    assert s.taps == [shop.END_TAP, (510, 1160)]


def test_shelf_cache_expires_on_successful_reroll_and_repeat_is_not_sent():
    original = dict(interval=dict(changes=[CELL]))
    pages = iter([original, {}, {}, {}, original, original])
    buy = Action(BUY, dict(index=2))
    choices = iter([buy, buy, Action(ActionKind.REROLL), Action(ActionKind.WAIT), buy, Action(END)])
    observed, submitted, records = [], [], []

    def decide(fields):
        observed.append(fields)
        return Decision(next(choices))

    def execute(action, fields):
        submitted.append(action.kind)
        return ExecutionResult(action, True)

    assert iv.interval_loop(lambda: next(pages), decide, lambda d, r: records.append((d, r)),
                            execute=execute, status=lambda: (23, 43, 9))
    assert submitted == [BUY, ActionKind.REROLL, BUY, END]
    assert iv.find_item(observed[1], 2)['purchased']
    assert 'interval' not in observed[3] and not iv.find_item(observed[4], 2).get('purchased')
    assert 'purchased' not in CELL
    assert records[-1][0] is None and len(records) == 4


def test_same_slot_two_failures_then_targeted_cleanup():
    attempts, observed = [], []
    status = iter([(18, 33, 100), (21, 33, 80)])

    def decide(fields):
        observed.append(iv.find_item(fields, 2))
        return Decision(Action(BUY, dict(index=2)))

    def execute(action, _):
        attempts.append(action)
        return ExecutionResult(action, 'index' not in action.args)

    assert iv.interval_loop(lambda: dict(interval=dict(changes=[CELL])), decide, execute=execute,
                            hp_target=lambda _: 21, status=lambda: next(status))
    assert len(observed) == 3 and observed[-1]['purchased']
    assert [a.args for a in attempts] == [dict(index=2), dict(index=2), dict(service='recover', target_hp=21), {}]
    assert attempts[-1].kind is END


def test_chinai_end_target_zero_avoids_additional_spending():
    calls = []

    def execute(action, _):
        calls.append(action.kind)
        return ExecutionResult(action, False)

    assert not iv.finish_interval(execute, lambda: (1, 43, 500), hp_target=lambda _: 0)
    assert calls == [END]


def test_forced_title_handoff_and_failed_job_stop_before_other_input(monkeypatch):
    frame = object()
    monkeypatch.setattr(leave, 'device', Obj(screenshot=lambda: frame, click=pytest.fail))
    monkeypatch.setattr(leave, '_forced_title', lambda image: image is frame)
    with pytest.raises(HandBack) as stopped:
        leave.end_interval()
    assert (stopped.value.kind, stopped.value.category) == ('forced_title', 'date_change')
    monkeypatch.setattr(leave, '_forced_title', lambda _: False)
    monkeypatch.setattr(leave, 'tpl', lambda _: Obj(find=lambda _: Obj(rect=Box(490, 1100, 510, 1140))))
    clicks = []
    monkeypatch.setattr(leave.device, 'click', lambda *coords: clicks.append(coords) or False)
    with pytest.raises(DeviceError):
        leave.end_interval()
    assert clicks == [(500, 1120)]


@pytest.mark.parametrize('frames,expected,ok', [
    (['end', 'end', 'dialog', 'dialog', 'end', 'left'], [(630, 1085)] * 2 + [(512, 1160)] * 2 + [(630, 1085)], True),
    (['dialog'] * 5, [(512, 1160)] * 4, False),
    (['unread'] * 16, [leave.BLANK_TAP] * 14, False),
])
def test_fallback_exit_rechecks_current_interval_control(monkeypatch, frames, expected, ok):
    s = Screen()
    sequence = iter(frames)
    monkeypatch.setattr(leave, 'device', Obj(screenshot=lambda: next(sequence), click=lambda *point: s.taps.append(point)))
    monkeypatch.setattr(leave, 'sleep', s.sleep)

    def template(name):
        def find(frame):
            if name.endswith('Confirm.Title') and frame in ('dialog', 'unread'):
                return object()
            if name.endswith('ButtonConfirm') and frame == 'dialog':
                return Obj(rect=Box(510, 1158, 514, 1162))
            if name.endswith('ButtonEnd') and frame == 'end':
                return Obj(rect=Box(628, 1083, 632, 1087))

        return Obj(find=find, exists=lambda frame: frame == 'end')

    monkeypatch.setattr(leave, 'tpl', template)
    assert leave.end_interval(timeout=6 if ok else 4, clock=lambda: s.elapsed) is ok
    assert s.taps == expected


def test_home_only_resumes_on_ongoing_region_and_text():
    area = handlers.ONGOING_BOX
    assert handlers._in_ongoing_box(Obj(rect=Box(270, 942, 530, 1000)), area)
    assert not handlers._in_ongoing_box(Obj(rect=Box(270, 600, 530, 700)), area)
    assert not handlers._in_ongoing_box(Obj(rect=None), area)
    assert handlers._is_ongoing_text('プロデュース 中 3日目')
    assert not handlers._is_ongoing_text('プロデュース')


@pytest.mark.parametrize('resumed', [True, False])
def test_unknown_exchange_skips_only_that_slot_until_refresh(resumed):
    fields = dict(interval=dict(cards=[CELL, dict(CELL, index=1)]))
    buy = Action(BUY, dict(index=2))
    choices = iter(([buy] if not resumed else []) + [buy, Action(BUY, dict(index=1)), Action(END)])
    seen, sent = [], []

    def decide(current):
        seen.append(bool(current['interval']['cards'][0].get('purchased')))
        return Decision(next(choices))

    def execute(action, fields):
        sent.append(action.args.get('index'))
        return ExecutionResult(action, action != buy, taps=[list(shop.CONFIRM_TAP)] if action == buy else [])

    assert iv.interval_loop(lambda: fields, decide, execute=execute, status=lambda: (30, 30, 0),
                            pending_slot=2 if resumed else None)
    assert seen == ([True, True, True] if resumed else [False, True, True, True])
    assert sent == ([1, None] if resumed else [2, 1, None])
    assert 'purchased' not in CELL
