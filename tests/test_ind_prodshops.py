"""Offline coverage for CONSULT and the common interval purchase runner."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.production.vision import deck
from agent.production.produce import shop, card_ops
from agent.production.contracts import Action, ActionKind
from agent.production.devices.base import DeviceError

POS = (437, 754)
ITEM = dict(index=6, center=list(POS), drink_id='pdrink_01-2-005', price=75)
EXPECTED = dict(kind='exchange', item=ITEM)
OTHER = dict(kind='exchange', item=dict(drink_id='pdrink_00-2-010'))


def _paint(frame, roi, s, v):
    x, y, w, h = roi
    frame[y:y+h, x:x+w] = cv2.cvtColor(np.uint8([[[15, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]


def _box(text, x, y):
    return text, 1., (x - 10, y - 10, x + 10, y + 10)


@pytest.fixture
def frames():
    base = np.zeros((1280, 720, 3), np.uint8)
    _paint(base, shop.EXCHANGE_BTN, 128, 178)
    _paint(base, shop.END_PILL, 10, 225)
    selected = base.copy()
    _paint(selected, shop.EXCHANGE_BTN, 195, 242)
    _paint(selected, (361, 678, 153, 153), 200, 234)
    dialog = np.zeros_like(base)
    _paint(dialog, shop.CANCEL_PILL, 0, 230)
    _paint(dialog, shop.CONFIRM_BTN, 207, 250)
    after = base.copy()
    after[470:870, 30:690] = 56
    return dict(idle=base, selected=selected, dialog=dialog, paid=base, after=after, anim=np.zeros_like(base))


class Store:
    def __init__(self, frames):
        self.frames = frames
        self.now = 0.
        self.state = 'idle'
        self.events = []
        self.labels = {'dialog': [_box('キャンセル', 180, 1160)], 'idle': [_box('交換する', 360, 1085)]}
        self.transitions = {POS: 'selected', shop.EXCHANGE_TAP: 'dialog', shop.CONFIRM_TAP: 'anim',
                            shop.SKIP_TAP: 'paid', shop.CANCEL_TAP: 'idle'}

    @property
    def taps(self):
        return [point for _, point in self.events]

    def tap(self, x, y):
        point = x, y
        self.events.append((self.now, point))
        self.state = self.transitions.get(point, self.state)
        return len(self.events)

    def sleep(self, interval):
        self.now += interval

    def shot(self):
        return self.frames[self.state]

    def read(self, image):
        return self.labels.get(self.state, [])

    def run(self, kind=ActionKind.SHOP_BUY, args=None, fields=None, **options):
        action = Action(kind, args if args is not None else dict(index=6))
        return shop.execute_shop(action, fields if fields is not None else dict(shelf=[ITEM]), shoot=self.shot,
                                 click=self.tap, clock=lambda: self.now, sleep=self.sleep, calib=False, ocr=self.read,
                                 purchased=lambda im, pos: self.state == 'paid' and tuple(pos) == POS, **options)


def test_duplicate_stock_reads_use_the_same_physical_entry(frames):
    store = Store(frames)
    store.transitions[POS] = 'idle'
    result = store.run(fields=dict(shelf=[ITEM, dict(ITEM)]))
    assert not result.ok and store.taps == [POS]
    assert '没有被选中' in result.error


@pytest.mark.parametrize('shelf', [
    [ITEM, dict(ITEM, drink_id='other')], [ITEM, dict(ITEM, price=50)],
    [ITEM, dict(ITEM, drink_id=None, card_id='card')], [dict(ITEM, card_id='card')],
])
def test_conflicting_identity_or_price_never_opens_or_posts_an_exchange(frames, shelf):
    from agent.production.loop.events import events_from_step

    store = Store(frames)
    fields = dict(shelf=shelf)
    assert not store.run(fields=fields).ok and not store.taps
    action = dict(kind='ShopBuy', args=dict(index=6))
    assert not events_from_step('CONSULT', action, True, fields, {}, seq=7)


def test_selection_requires_correct_cell_and_lit_button(frames):
    assert shop.consult_idle(frames['idle'])
    assert shop.selected(frames['selected'], POS)
    assert not shop.selected(frames['selected'], (117, 560))
    assert shop.shelf_shown(frames['selected']) and not shop.consult_idle(frames['selected'])
    assert shop.confirm_shown(frames['dialog']) and not shop.shelf_shown(frames['dialog'])
    store = Store(frames)
    store.transitions[POS] = 'idle'
    result = store.run()
    assert not result.ok and store.taps == [POS] and '没有被选中' in result.error
    assert shop.LIT_TIMEOUT <= store.now < shop.LIT_TIMEOUT + .2


def test_readable_shelf_item_does_not_need_idle_footer_colour_before_selection(monkeypatch, frames):
    store = Store(frames)
    # Footer is slightly dim during entry. The cell, subsequent selection and confirmation are unchanged.
    frames['idle'] = frames['idle'].copy()
    _paint(frames['idle'], shop.END_PILL, 10, 211)
    assert not shop.shelf_shown(frames['idle'])
    monkeypatch.setattr(deck, 'read_confirm_dialog', lambda *_a, **_k: EXPECTED)
    result = store.run()
    assert result.ok
    assert store.taps == [POS, shop.EXCHANGE_TAP, shop.CONFIRM_TAP, shop.SKIP_TAP]


@pytest.mark.parametrize('name', ['delete', 'upgrade'])
def test_service_uses_its_availability_and_used_mark_instead_of_footer_colour(monkeypatch, frames, name):
    store = Store(frames)
    frames['idle'] = frames['idle'].copy()
    _paint(frames['idle'], shop.END_PILL, 10, 211)
    assert not shop.shelf_shown(frames['idle'])
    store.transitions[shop.SERVICE_TAP[name]] = 'dialog'

    def edit(kind, *_args, **kw):
        assert kind == ('enhance' if name == 'upgrade' else 'remove')
        store.state = 'paid'
        return True

    monkeypatch.setattr(card_ops, '_card_op', edit)
    assert store.run(args=dict(service=name), fields=dict(services={name: dict(available=True)})).ok
    assert store.taps == [shop.SERVICE_TAP[name]]


@pytest.mark.parametrize('args', [dict(index=6), dict(service='delete'), dict(service='upgrade')])
def test_unrelated_dialog_still_covers_a_known_shelf(monkeypatch, frames, args):
    store = Store(frames)
    store.state = 'dialog'
    monkeypatch.setattr(deck, 'confirm_kind', lambda *_a, **_k: 'other')
    assert not store.run(args=args).ok
    assert not store.taps


@pytest.mark.parametrize('shelf', [[], [dict(ITEM, center=None)], [dict(ITEM, purchased=True)], [ITEM, dict(ITEM, center=[42, 77])]])
def test_invalid_shelf_never_selects(frames, shelf):
    store = Store(frames)
    assert not store.run(fields=dict(shelf=shelf)).ok
    assert not store.taps


@pytest.mark.parametrize('first', [EXPECTED, None])
def test_first_exchange_uses_observed_selection_and_records_host_taps(monkeypatch, frames, first):
    store = Store(frames)
    submitted = []

    class Receipt(shop.Run):
        def tap(self, point):
            if point == shop.CONFIRM_TAP:
                submitted.append((self.page, self.action.args['index']))
            super().tap(point)

    monkeypatch.setattr(deck, 'read_confirm_dialog', lambda im, *, by_title: first if by_title else OTHER)
    result = store.run(runner=Receipt)
    assert result.ok and submitted == [('CONSULT', 6)]
    assert store.taps == [POS, shop.EXCHANGE_TAP, shop.CONFIRM_TAP, shop.SKIP_TAP]
    assert result.taps == [list(point) for point in store.taps]


@pytest.mark.parametrize('left', ['キャンセル', 'タイトルへ', ''])
def test_first_item_conflict_cannot_commit_or_return_to_title(monkeypatch, frames, left):
    store = Store(frames)
    store.labels['dialog'] = [_box(left, 180, 1160)]
    monkeypatch.setattr(deck, 'read_confirm_dialog', lambda *_a, **_k: OTHER)
    result = store.run()
    assert not result.ok and '确认框里是' in result.error
    assert shop.CONFIRM_TAP not in store.taps
    assert (shop.CANCEL_TAP in store.taps) is (left == 'キャンセル')


def _interval(store, reader):
    run = shop.Run(Action(ActionKind.INTERVAL_BUY, {'index': 6}), 'HIF_ROUND_INTERVAL', store.shot,
                   store.tap, lambda: store.now, store.sleep, ocr=store.read)
    return shop._buy(run, ITEM, lambda im, pos: store.state == 'paid', reader)


@pytest.mark.parametrize('second', [OTHER, None, dict(kind='exchange', item=None)])
def test_no_second_submission_when_identity_is_lost(frames, second):
    store = Store(frames)
    store.transitions[shop.CONFIRM_TAP] = 'dialog'
    result = _interval(store, lambda im: EXPECTED if shop.CONFIRM_TAP not in store.taps else second)
    assert not result.ok and result.page_after is None
    assert store.taps == [POS, shop.EXCHANGE_TAP, shop.CONFIRM_TAP, shop.CANCEL_TAP]
    assert store.now - store.events[-1][0] >= shop.CANCELLED_WATCH


def test_only_reverified_dialog_is_retapped_after_gap(frames):
    store = Store(frames)
    store.transitions[shop.CONFIRM_TAP] = 'dialog'

    def confirm(image):
        if shop.CONFIRM_TAP in store.taps:
            store.transitions[shop.CONFIRM_TAP] = 'anim'
        return EXPECTED

    result = _interval(store, confirm)
    times = [t for t, point in store.events if point == shop.CONFIRM_TAP]
    assert result.ok and result.page_after == 'HIF_ROUND_INTERVAL'
    assert len(times) == 2 and times[1] - times[0] >= shop.CONFIRM_RETAP_EVERY


@pytest.mark.parametrize('after,ok', [(505, False), (50, False), (430, True)])
def test_cancel_observation_requires_mark_or_exact_price(frames, after, ok):
    store = Store(frames)
    store.transitions[shop.CONFIRM_TAP] = 'dialog'
    store.transitions[shop.CANCEL_TAP] = 'after'
    store.labels.update(idle=[_box('5O5', 355, 110)], after=[_box(str(after), 355, 110)])
    result = _interval(store, lambda im: EXPECTED)
    assert store.taps.count(shop.CONFIRM_TAP) == 1 + shop.CONFIRM_RETAPS
    assert store.taps[-1] == shop.CANCEL_TAP and result.ok is ok


def test_failed_dispatch_does_not_retry(frames):
    store = Store(frames)
    original = store.tap

    def fail(x, y):
        return SimpleNamespace(succeeded=False, job_id=original(x, y))

    store.tap = fail
    with pytest.raises(DeviceError):
        store.run()
    assert store.taps == [POS]


@pytest.mark.parametrize('left,shown', [(0, True), (1, False), (None, False)])
def test_unavailable_refresh_cannot_spend(frames, left, shown):
    store = Store(frames)
    if shown:
        store.labels['idle'].append(_box('リフレッシュ', 108, 1085))
    assert not store.run(ActionKind.REROLL, {}, dict(rerolls_left=left)).ok
    assert not store.taps


@pytest.mark.parametrize('jewel,changed', [(True, False), (False, False), (False, True)])
def test_refresh_checks_cost_and_two_observations(frames, jewel, changed):
    store = Store(frames)
    store.labels['idle'].append(_box('リフレッシュ', 108, 1085))
    store.labels['dialog'] = [_box('相談リフレッシュ確認', 180, 600), _box('キャンセル', 220, 1160),
                              _box('更新する', 520, 1160), _box('ジュエル' if jewel else 'Pポイント', 360, 710)]
    store.transitions = {shop.REROLL_TAP['consult']: 'dialog', shop.REROLL_CANCEL_TAP: 'idle',
                         shop.REROLL_OK_TAP: 'after' if changed else 'idle'}
    result = store.run(ActionKind.REROLL, {}, dict(rerolls_left=1))
    assert result.ok is changed
    assert store.taps == [shop.REROLL_TAP['consult'], shop.REROLL_CANCEL_TAP if jewel else shop.REROLL_OK_TAP]
    if jewel:
        assert 'ジュエル' in result.error
    elif changed:
        assert store.now >= .3
    else:
        assert '货架没换' in result.error and store.now >= shop.REROLL_TIMEOUT + shop.REROLL_GRACE


@pytest.mark.parametrize('service,op', [('upgrade', 'enhance'), ('delete', 'remove')])
def test_service_passes_real_deck_choice_and_receipt(monkeypatch, frames, service, op):
    store = Store(frames)
    store.transitions[shop.SERVICE_TAP[service]] = 'dialog'

    def edit(kind, card_id, *, expected_size, choose, click, **kwargs):
        assert kind == op and card_id is None and expected_size == 15
        assert choose(['known']) == 'known'
        click(*shop.CANCEL_TAP)
        return False

    monkeypatch.setattr(card_ops, '_card_op', edit)
    result = store.run(args=dict(service=service), deck_size=15, choose_card=lambda kind, cards: cards[0] if kind == op else None)
    assert not result.ok and result.page_after == shop.PAGE
    assert result.taps == [list(shop.SERVICE_TAP[service]), list(shop.CANCEL_TAP)]


def test_service_unavailable_or_already_consumed(frames):
    store = Store(frames)
    kind = ActionKind.SHOP_UPGRADE_CARD
    assert not store.run(kind, {}, dict(services=dict(upgrade=dict(available=False)))).ok
    store.labels['idle'].append(_box('交換済', 203, 993))
    assert shop.SERVICE_USED in store.run(kind, {}).error and not store.taps


def test_end_waits_for_two_clear_frames_and_uses_confirm(frames):
    store = Store(frames)
    store.transitions[shop.END_TAP] = 'dialog'
    store.labels['dialog'].append(_box('決定', *shop.CONFIRM_TAP))
    result = store.run(ActionKind.SHOP_END, {})
    assert result.ok and result.page_after is None and store.now >= .3
    assert store.taps == [shop.END_TAP, shop.CONFIRM_TAP]


def test_end_ignores_stale_shop_after_scene_change(frames):
    store = Store(frames)
    store.state = 'anim'
    result = store.run(ActionKind.SHOP_END, {})
    assert result.ok and result.page_after is None and not store.taps


def test_end_must_not_confirm_an_identified_stale_purchase(monkeypatch, frames):
    store = Store(frames)
    store.state = 'dialog'
    store.labels['dialog'] = []
    monkeypatch.setattr(deck, 'confirm_kind', lambda im, **kw: 'exchange')
    result = store.run(ActionKind.SHOP_END, {})
    assert not result.ok and not store.taps


def test_a_visible_shelf_cannot_be_reported_as_left_on_text_loss(frames):
    store = Store(frames)
    store.labels['idle'] = []
    store.transitions[shop.END_TAP] = 'anim'
    result = store.run(ActionKind.SHOP_END, {})
    assert result.ok and store.taps == [shop.END_TAP] and store.state == 'anim'


def test_card_confirmation_is_not_the_intended_drink(monkeypatch, frames):
    store = Store(frames)
    seen = dict(kind='exchange', item=dict(card_id='p_card-01-act-3_049'))
    monkeypatch.setattr(deck, 'read_confirm_dialog', lambda *_a, **_k: seen)
    result = store.run()
    assert not result.ok and '确认框里是' in result.error
    assert store.taps == [POS, shop.EXCHANGE_TAP, shop.CANCEL_TAP]


def test_interval_stale_exchange_retains_selection_without_reselect(monkeypatch, frames):
    from agent.production.produce import interval

    store = Store(frames)
    store.state = 'dialog'
    store.transitions[shop.CANCEL_TAP] = 'selected'
    monkeypatch.setattr(deck, 'confirm_kind', lambda im, *, by_title: 'exchange' if by_title else None)
    result = interval.execute_interval(Action(ActionKind.INTERVAL_BUY, dict(index=6)), dict(interval=dict(drinks=[ITEM])),
                                       shoot=store.shot, click=store.tap, clock=lambda: store.now, sleep=store.sleep, ocr=store.read,
                                       confirm_reader=lambda im: EXPECTED, purchased=lambda im, pos: store.state == 'paid', calib=False)
    assert result.ok and result.page_after == interval.PAGE
    assert store.taps == [shop.CANCEL_TAP, shop.EXCHANGE_TAP, shop.CONFIRM_TAP, shop.SKIP_TAP]


def test_no_confirm_when_target_is_still_selected_but_dialog_never_opens(frames):
    store = Store(frames)
    store.state = 'selected'
    store.transitions.clear()
    result = store.run()
    assert not result.ok and '交換確認' in result.error
    assert store.taps == [shop.EXCHANGE_TAP]


def test_late_delivery_after_cancellation_is_seen_without_another_confirm(frames):
    store = Store(frames)
    store.transitions[shop.CONFIRM_TAP] = 'dialog'
    initial = store.shot

    def shot():
        if store.state == 'idle' and store.taps and store.taps[-1] == shop.CANCEL_TAP and store.now - store.events[-1][0] >= 1.5:
            store.state = 'anim'
        return initial()

    store.shot = shot
    result = _interval(store, lambda im: EXPECTED if shop.CONFIRM_TAP not in store.taps else OTHER)
    assert result.ok and store.state == 'paid'
    assert store.taps == [POS, shop.EXCHANGE_TAP, shop.CONFIRM_TAP, shop.CANCEL_TAP, shop.SKIP_TAP]


def test_communication_error_uses_retry_without_exchange_input(monkeypatch, frames):
    from agent.production.vision import pages

    store = Store(frames)
    store.state = 'dialog'
    store.labels['dialog'] = [_box('通信エラー', 280, 600), _box('タイトルへ', 180, 1160), _box('リトライ', 510, 1160)]
    monkeypatch.setattr(pages, 'dialog_header', lambda im: (580, 645))
    result = store.run()
    assert not result.ok and 'リトライ' in result.error and store.taps == [(510, 1160)]


def test_second_cancel_cannot_hit_a_changed_button(monkeypatch, frames):
    store = Store(frames)
    store.transitions[shop.CANCEL_TAP] = 'dialog'
    store.read = lambda im: [_box('タイトルへ' if shop.CANCEL_TAP in store.taps else 'キャンセル', 180, 1160)]
    monkeypatch.setattr(deck, 'read_confirm_dialog', lambda *_a, **_k: OTHER)
    result = store.run()
    assert not result.ok and '没关掉' in result.error and store.taps == [POS, shop.EXCHANGE_TAP, shop.CANCEL_TAP]


def test_refresh_cannot_use_a_single_animation_or_point_drop(frames):
    store = Store(frames)
    store.labels['idle'].extend([_box('リフレッシュ', 108, 1085), _box('300', 372, 110)])
    store.transitions[shop.REROLL_TAP['consult']] = 'after'
    store.labels['after'] = [_box('280', 372, 110)]
    store.shot = lambda: frames['idle'] if store.now else frames[store.state]
    result = store.run(ActionKind.REROLL, {}, dict(rerolls_left=1))
    assert not result.ok and '货架没换' in result.error and store.taps == [shop.REROLL_TAP['consult']]
    assert shop.REROLL_TIMEOUT <= store.now < shop.REROLL_TIMEOUT + .2


@pytest.mark.parametrize('scope', ['interval', 'consult'])
@pytest.mark.parametrize('arrival', [None, 12.])
def test_lingering_refresh_confirmation_is_not_a_new_purchase(frames, scope, arrival):
    store = Store(frames)
    refresh = shop.REROLL_TAP[scope]
    store.labels['idle'].append(_box('リフレッシュ', *refresh))
    store.labels['dialog'] = [_box('リフレッシュ実行確認', 200, 620), _box('Pポイントを使用', 360, 780),
                              _box('キャンセル', 220, 1160), _box('更新する', *shop.REROLL_OK_TAP)]
    store.transitions = {refresh: 'dialog', shop.REROLL_CANCEL_TAP: 'idle'}

    def screen():
        if arrival and store.now >= arrival:
            store.state = 'after'
        return store.shot()

    action = Action(ActionKind.REROLL, dict(scope=scope))
    run = shop.Run(action, 'CONSULT' if scope == 'consult' else 'HIF_ROUND_INTERVAL', screen,
                   store.tap, lambda: store.now, store.sleep, ocr=store.read)
    result = shop._reroll(run, scope, dict(available=True, price=10))
    assert result.ok is bool(arrival)
    # Hiro polls every .15 s, following the original modal at >= 1 s intervals,
    # including the grace period. Never initiate another refresh.
    count = 12 if arrival else 20
    assert store.taps == [refresh] + [shop.REROLL_OK_TAP] * count + ([] if arrival else [shop.REROLL_CANCEL_TAP])
    assert [t for t, p in store.events if p == shop.REROLL_OK_TAP] == pytest.approx([1.05 * i for i in range(count)])
    assert store.now >= (arrival or shop.REROLL_TIMEOUT + shop.REROLL_GRACE)


@pytest.mark.parametrize('scope', ['interval', 'consult'])
@pytest.mark.parametrize('jewel', [False, True])
def test_refresh_rechecks_visible_confirmation_without_reselecting_the_shelf(frames, scope, jewel):
    store = Store(frames)
    refresh = shop.REROLL_TAP[scope]
    store.labels['idle'].append(_box('リフレッシュ', *refresh))
    moved = (193, 1148) if jewel else (509, 1144)
    store.transitions = {refresh: 'dialog', moved: 'idle' if jewel else 'after'}

    def labels(image):
        if store.state != 'dialog':
            return store.read(image)
        rows = [_box('リフレッシュ確認', 200, 620)]
        if jewel:
            rows += [_box('ジュエル', 360, 780), _box('更新する', *shop.REROLL_OK_TAP),
                     _box('キャンセル', *(moved if len(store.events) > 1 else shop.REROLL_CANCEL_TAP))]
        elif len(store.events) > 1:
            # First only the title was visible. The second press tracks the newly readable button.
            rows.append(_box('更新する', *moved))
        return rows

    launch = shop.Run(Action(ActionKind.REROLL, dict(scope=scope)), 'CONSULT' if scope == 'consult' else 'HIF_ROUND_INTERVAL',
                      store.shot, store.tap, lambda: store.now, store.sleep, ocr=labels)
    result = shop._reroll(launch, scope, dict(available=True))
    assert result.ok is not jewel
    assert store.taps == [refresh, shop.REROLL_CANCEL_TAP if jewel else shop.REROLL_OK_TAP, moved]
    assert store.events[-1][0] == pytest.approx(1.05)


def test_refresh_never_confirms_a_later_ok_when_the_shelf_has_changed(frames):
    store = Store(frames)
    refresh = shop.REROLL_TAP['consult']
    store.labels['idle'].append(_box('リフレッシュ', *refresh))
    store.labels['dialog'] = [_box('リフレッシュ確認', 200, 620)]
    store.labels['after'] = [_box('OK', 480, 1150)]
    store.transitions = {refresh: 'dialog'}

    def screen():
        if store.now >= 1.0:
            store.state = 'after'
        return frames[store.state]

    store.shot = screen
    assert store.run(ActionKind.REROLL, {}, dict(rerolls_left=1)).ok
    assert store.taps == [refresh, shop.REROLL_OK_TAP]


@pytest.mark.parametrize('interval', [False, True])
def test_lingering_end_confirmation_is_relocated_on_the_original_dialog(frames, interval):
    store = Store(frames)
    store.labels['dialog'].append(_box('本戦へ' if interval else '決定', *shop.CONFIRM_TAP))
    store.transitions = {shop.END_TAP: 'dialog'}
    if interval:
        run = shop.Run(Action(ActionKind.INTERVAL_END), 'HIF_ROUND_INTERVAL', store.shot, store.tap,
                       lambda: store.now, store.sleep, ocr=store.read)
        result = shop.tap_end(run)
    else:
        result = store.run(ActionKind.SHOP_END, {})
    assert not result.ok and store.taps == [shop.END_TAP] + [shop.CONFIRM_TAP] * 5
    times = [t for t, point in store.events if point == shop.CONFIRM_TAP]
    assert all(b - a >= shop.SKIP_EVERY for a, b in zip(times, times[1:]))


@pytest.mark.parametrize('interval', [False, True])
def test_end_follows_its_own_dialog_when_the_confirm_label_and_colour_fade(frames, interval):
    store = Store(frames)
    _paint(frames['dialog'], shop.CONFIRM_BTN, 10, 140)
    assert shop.cancel_visible(frames['dialog']) and not shop.confirm_shown(frames['dialog'])
    store.transitions[shop.END_TAP] = 'dialog'
    store.labels['dialog'] = []
    if interval:
        run = shop.Run(Action(ActionKind.INTERVAL_END), 'HIF_ROUND_INTERVAL', store.shot, store.tap,
                       lambda: store.now, store.sleep, ocr=store.read)
        result = shop.tap_end(run)
    else:
        result = store.run(ActionKind.SHOP_END, {})
    assert result.ok and store.taps == [shop.END_TAP, shop.CONFIRM_TAP]


def test_end_can_retry_an_ignored_opening_tap_on_the_original_shelf(frames):
    store = Store(frames)
    store.shot = lambda: frames['anim'] if len(store.taps) >= 2 else frames['idle']
    store.read = lambda im: [] if im is frames['anim'] else store.labels['idle']
    result = store.run(ActionKind.SHOP_END, {})
    assert result.ok and store.taps == [shop.END_TAP] * 2 and store.now >= shop.END_TIMEOUT


def test_consult_end_resumes_the_visible_confirm_without_reopening(monkeypatch, frames):
    store = Store(frames)
    store.labels['dialog'].extend([_box('相談終了確認', 200, 560), _box('決定', *shop.CONFIRM_TAP)])
    store.transitions = {shop.END_TAP: 'dialog'}
    monkeypatch.setattr(deck, 'confirm_kind', lambda image, **kw: None)
    assert not store.run(ActionKind.SHOP_END, {}).ok
    store.transitions[shop.CONFIRM_TAP] = 'anim'
    again = store.run(ActionKind.SHOP_END, {})
    assert again.ok and again.taps == [list(shop.CONFIRM_TAP)]
    assert store.taps == [shop.END_TAP] + [shop.CONFIRM_TAP] * 6
