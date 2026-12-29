"""GKH 培育奖励和牌组查看。使用合成帧、受控时钟与记录回调，不绑定设备。"""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.production.vision import deck
from agent.production.devices import active
from agent.production.produce import ops
from agent.production.produce import drink_swap as swap
from agent.production.produce import deck_review as review
from agent.production.contracts import Action, Decision, GameState, PageState, ActionKind
from agent.production.devices.base import DeviceError


class Clock:
    now = 0.

    def __call__(self):
        return self.now

    def sleep(self, interval):
        self.now += interval


def row(text, x, y):
    return text, .99, (x - 30, y - 12, x + 30, y + 12)


def image(fill=248):
    return np.full((1280, 720, 3), fill, dtype=np.uint8)


def mark(frame, y, on, bottom=1100):
    frame[y-13:min(bottom, y+14), 616:643] = (0, 120, 255) if on else (200, 200, 200)


class Overflow:
    offset = 0
    done = False
    skip = False
    missing = False
    frozen = False
    needed = 0

    def __init__(self, header, checks):
        self.header = header
        self.checks = checks
        self.actions = []
        self.clock = Clock()

    def shoot(self):
        frame = image()
        if not self.done:
            for y, selected in self.checks.items():
                mark(frame, y - self.offset, selected, 1066)
        return frame

    def ocr(self, frame):
        if self.done:
            return [row('報酬スキップ', 195, 860), row('キャンセル', 167, 1160)] if self.skip else []
        labels = [row('残す', 360, 1155)]
        if not self.missing:
            labels.append(row('手持ちのドリンク', 187, self.header - self.offset))
        if self.needed:
            labels.append(row(f'あと {self.needed - sum(self.checks.values())}個選択', 251, 1135))
        return labels

    def swipe(self, x, y, xx, yy):
        self.actions.append(('scroll', y-yy))
        self.offset += y-yy

    def click(self, x, y):
        self.actions.append((x, y))
        if not self.frozen:
            if (x, y) == (360, 1155):
                self.done = True
            elif x == 642:
                self.checks[y + self.offset] = not self.checks[y + self.offset]
        return len(self.actions)

    def resolve(self, discard, **kwargs):
        return swap.resolve_overflow(discard, shoot=self.shoot, click=self.click, swipe=self.swipe, ocr=self.ocr,
                                     clock=self.clock, sleep=self.clock.sleep, calib=False, **kwargs)


def test_long_incoming_rows_preserve_first_real_target_and_restore_scroll():
    panel = Overflow(905, {481: False, 733: False, 1069: True})
    action = Action(ActionKind.DISCARD_DRINK, dict(receive=True, discard=[0], receive_indexes=[0]))
    result = panel.resolve([0], action=action, receive_indexes=[0], held=[dict(center=(100, 1006))], incoming=dict(center=(100, 732)))
    assert result.action is action and result.ok and result.page_before == 'PDRINK_MAX' and result.page_after is None
    assert result.taps == [[642, 819], [642, 481], [360, 1155]]
    assert panel.actions == [('scroll', 250), (642, 819), ('scroll', -250), (642, 481), (360, 1155)]
    assert swap.LAST_ROWS == dict(new=2, owned=0)
    assert panel.checks == {481: True, 733: False, 1069: False}


def test_fill_only_until_requested_count_and_keep_selected_held_drinks():
    panel = Overflow(610, {300: False, 430: False, 731: True, 868: True})
    panel.needed = 3
    result = panel.resolve(0)
    assert result.ok
    assert result.taps == [[642, 731], [642, 430], [642, 300], [360, 1155]]
    assert panel.checks == {300: True, 430: True, 731: False, 868: True}


@pytest.mark.parametrize('explicit,expected', [(None, 733), ([0], 481)])
def test_default_incoming_is_bottom_row_after_scrolling_back(explicit, expected):
    class Settling(Overflow):
        def swipe(self, *args):
            super().swipe(*args)
            if not self.offset:
                self.checks[733] = False

    panel = Settling(905, {481: False, 1069: True})
    result = panel.resolve([0], receive_indexes=explicit)
    assert result.ok
    assert panel.actions == [('scroll', 250), (642, 819), ('scroll', -250), (642, expected), (360, 1155)]
    assert panel.checks[expected] and not panel.checks[1069]


def test_replacement_never_confirms_an_accidental_skip():
    panel = Overflow(610, {460: False, 731: True})
    panel.skip = True
    result = panel.resolve([])
    assert not result.ok and '報酬スキップ' in result.error
    assert result.taps == [[642, 460], [360, 1155], [167, 1160]]


def test_unread_or_invalid_targets_do_not_send_any_input():
    panel = Overflow(610, {461: False, 790: True})
    for discard, receive in (([0], [1]), ([-1], [0]), ([4], [0])):
        assert not panel.resolve(discard, receive_indexes=receive).ok
    panel.missing = True
    assert not panel.resolve(0).ok
    assert panel.actions == [] and swap.LAST_ROWS == {}


def test_no_second_toggle_without_feedback():
    panel = Overflow(610, {460: False, 731: True})
    panel.frozen = True
    result = panel.resolve([0])
    assert not result.ok and result.taps == [[642, 731]]
    assert result.waited_s >= swap.TOGGLE_TIMEOUT


def test_skip_above_divider_and_open_confirmation_need_no_click(monkeypatch):
    from agent.production.vision import pages, ui_templates

    panel = Overflow(610, {461: True, 790: False})
    monkeypatch.setattr(swap, 'device', SimpleNamespace(screenshot=panel.shoot, click=panel.click))
    monkeypatch.setattr(ops, 'ocr_boxes', panel.ocr)
    monkeypatch.setattr(pages, 'reward_skip_on_top', lambda _: False)
    monkeypatch.setattr(ui_templates, 'find_enabled', lambda *args: SimpleNamespace(rect=SimpleNamespace(center=(360, 1155))))
    assert not swap.skip_incoming()
    monkeypatch.setattr(pages, 'reward_skip_on_top', lambda _: True)
    assert swap.skip_incoming()
    assert not panel.actions
    monkeypatch.setattr(pages, 'reward_skip_on_top', lambda _: False)
    panel.checks = {461: False, 790: True}
    assert swap.skip_incoming() and panel.actions == [(360, 1155)]


def test_skip_never_checks_an_incoming_bottle_to_enable_leave(monkeypatch):
    from agent.production.vision import pages, ui_templates

    panel = Overflow(610, {461: False, 790: False})
    choices = [SimpleNamespace(rect=SimpleNamespace(center=(642, y))) for y in panel.checks]
    keep = SimpleNamespace(rect=SimpleNamespace(center=(360, 1155)))
    monkeypatch.setattr(swap, 'device', SimpleNamespace(screenshot=panel.shoot, click=panel.click))
    monkeypatch.setattr(ops, 'ocr_boxes', panel.ocr)
    monkeypatch.setattr(pages, 'reward_skip_on_top', lambda _: False)
    monkeypatch.setattr(ui_templates, 'find_enabled', lambda *_: keep if panel.checks[790] else None)
    monkeypatch.setattr(ui_templates, 'tpl', lambda _: SimpleNamespace(find_all=lambda _: choices))
    monkeypatch.setattr(ui_templates, 'checkbox_checked', lambda *_: False)
    assert swap.skip_incoming(sleep_s=panel.clock.sleep)
    assert panel.actions == [(642, 790), (360, 1155)]
    assert panel.checks == {461: False, 790: True}


@pytest.mark.parametrize('held,pick', [
    (None, 0), ([], 1), ([dict(index=1, center=(147, 1213))], 1), ([dict(index=0)], 1),
    ([dict(index=0, center=(77, 1213))], 3), ([dict(index=0, center=(77, 1213))] * 2, 1),
    ([dict(index=0, center=(77, 1213), state='empty')], 1),
])
def test_unknown_slot_never_uses_default_bar_position(held, pick):
    result = swap.discard_then_receive(0, pick, held=held, shoot=lambda: image(), click=lambda *_: pytest.fail('unexpected tap'))
    assert not result.ok and not result.taps


class Drinks:
    phase = 'bar'
    skip = False
    late = False
    fail_receive = False
    no_discard = False
    failed_job = False
    shifted = False
    direct = False
    still_full = False
    checks = 0

    def __init__(self):
        self.clock = Clock()
        self.taps = []
        self.action = Action(ActionKind.DISCARD_DRINK, dict(discard=[0], pick_index=2, receive=True))

    def frame(self):
        self.checks += 1
        frame = image(120)
        filled = 4 if self.phase in ('bar', 'detail', 'moved', 'pending', 'confirm') or self.still_full else 3
        for x in (77, 147, 233, 318)[:filled]:
            frame[1185:1241, x-28:x+28] = (0, 153, 238)
        if self.phase == 'pick':
            frame[1062:1112, 260:460] = (0, 153, 238)
        if self.phase == 'pending' and self.clock.now >= self.deadline:
            self.phase = 'confirm'
        return frame

    def labels(self, frame):
        if frame.shape[:2] != (1280, 720):
            return []
        if self.phase in ('detail', 'moved'):
            y = 894 if self.phase == 'moved' else 979
            rows = [row('Pドリンク詳細', 160, y-75), row('牛乳', 257, y)]
            if not self.no_discard:
                rows.append(row('捨てる', 606, y))
            return rows
        if self.phase == 'confirm':
            return [row('廃棄確認', 183, 793), row('はい', 515, 1160)]
        if self.phase == 'pick':
            return [row('受け取らない' if self.skip else '受け取る', 360, 1092)]
        return []

    def click(self, x, y):
        self.taps.append([x, y])
        if self.failed_job:
            return False
        if (x, y) == (77, 1213):
            self.phase = 'detail'
        elif (x, y) == (606, 979) and self.shifted:
            self.phase = 'moved'
        elif x == 606:
            self.phase = 'pending' if self.late else ('offer' if self.direct else 'confirm')
            self.deadline = self.clock.now + swap.DISCARD_TIMEOUT
        elif (x, y) == (515, 1160):
            self.phase = 'offer'
        elif (x, y) == (498, 880):
            assert self.phase == 'offer'
            self.phase = 'pick'
        elif (x, y) == (253, 1006):
            self.skip = False
        elif (x, y) == (360, 1092):
            assert self.phase == 'pick' and not self.skip
            if not self.fail_receive:
                self.phase = 'left'
        else:
            pytest.fail(f'unexpected tap {x} {y}')
        return len(self.taps)

    def exchange(self):
        return swap.discard_then_receive(0, 2, held=[dict(index=0, center=[77, 1213], drink_id='milk')], action=self.action,
                                         shoot=self.frame, click=self.click, clock=self.clock, sleep=self.clock.sleep, ocr=self.labels, calib=False)


def test_moving_sheet_retargets_same_bottle_and_clears_skip_before_receiving():
    bar = Drinks()
    bar.shifted = bar.skip = bar.still_full = True
    result = bar.exchange()
    assert result.action is bar.action and result.ok and result.page_after is None and bar.phase == 'left'
    assert result.taps == bar.taps == [[77, 1213], [606, 979], [606, 894], [515, 1160], [498, 880], [253, 1006], [360, 1092]]


def test_late_final_poll_confirmation_observed_once():
    bar = Drinks()
    bar.late = True
    result = bar.exchange()
    assert result.ok and bar.taps == [[77, 1213], [606, 979], [515, 1160], [498, 880], [360, 1092]]
    assert result.waited_s >= swap.DISCARD_TIMEOUT


@pytest.mark.parametrize('ignored', [0, 1, 2])
def test_late_discard_follows_visible_yes_during_settlement(ignored):
    class LateSheet(Drinks):
        confirmations = 0

        def labels(self, frame):
            if self.phase == 'confirm':
                return [row('廃棄確認', 183, 793), row('はい', 515, 1160 - 10 * self.confirmations)]
            return super().labels(frame)

        def click(self, x, y):
            if x == 515:
                self.taps.append([x, y])
                self.confirmations += 1
                if self.confirmations > ignored:
                    self.phase = 'offer'
                return len(self.taps)
            job = super().click(x, y)
            if self.phase == 'pending':
                self.deadline = self.clock.now + .45
            return job

    bar = LateSheet()
    bar.late = True
    result = bar.exchange()
    assert result.ok
    assert result.taps == [[77, 1213], [606, 979]] + [
        [515, 1160 - 10 * i] for i in range(ignored + 1)
    ] + [[498, 880], [360, 1092]]


@pytest.mark.parametrize('still_full', [False, True])
def test_direct_discard_must_remove_one_bottle_after_left_compaction(still_full):
    bar = Drinks()
    bar.direct, bar.still_full = True, still_full
    result = bar.exchange()
    assert result.ok is (not still_full)
    assert bar.taps == [[77, 1213], [606, 979]] + ([] if still_full else [[498, 880], [360, 1092]])


def test_no_fallback_to_a_fixed_discard_point():
    bar = Drinks()
    bar.no_discard = True
    result = bar.exchange()
    assert not result.ok and bar.taps == [[77, 1213]]


@pytest.mark.parametrize('restored', [True, False])
def test_effect_description_reopens_only_the_observed_discard_button(restored):
    class Effect(Drinks):
        def labels(self, frame):
            if self.phase == 'effect' and frame.shape[0] == 1280:
                return [row('Pドリンク詳細', 160, 800), row('閉じる', 363, 1162)]
            return super().labels(frame)

        def click(self, x, y):
            if (x, y) == (606, 979):
                self.taps.append([x, y])
                self.phase = 'effect'
            elif (x, y) == (363, 1162):
                self.taps.append([x, y])
                self.phase = 'moved'
                self.no_discard = not restored
            else:
                return super().click(x, y)
            return len(self.taps)

    bar = Effect()
    result = bar.exchange()
    assert result.ok == restored
    assert result.taps == [[77, 1213], [606, 979], [363, 1162]] + (
        [[606, 894], [515, 1160], [498, 880], [360, 1092]] if restored else [])


def test_confirm_retry_is_limited_to_the_same_visible_dialog():
    class Delayed(Drinks):
        def click(self, x, y):
            if (x, y) == (515, 1160) and [515, 1160] not in self.taps:
                self.taps.append([x, y])
                return len(self.taps)
            return super().click(x, y)

    result = Delayed().exchange()
    assert result.ok and result.waited_s >= swap.STEP_TIMEOUT
    assert result.taps == [[77, 1213], [606, 979], [515, 1160], [515, 1160], [498, 880], [360, 1092]]


def test_rejected_dispatch_and_unacknowledged_receive_do_not_retry():
    bar = Drinks()
    bar.failed_job = True
    with pytest.raises(DeviceError):
        bar.exchange()
    assert bar.taps == [[77, 1213]]
    bar = Drinks()
    bar.fail_receive = True
    result = bar.exchange()
    assert not result.ok and result.page_after == 'SELECT_DRINK'
    assert result.taps == [[77, 1213], [606, 979], [515, 1160], [498, 880], [360, 1092]]


def test_still_watches_only_list_pixels_and_follows_rebound():
    clock = Clock()
    first, rebound, resting = image(50), image(64), image(64)
    resting[:395] = 255
    resting[1010:] = 0
    frames = iter((first, rebound, resting))
    assert review._still(lambda: next(frames), clock.sleep, clock) is resting
    assert clock.now == pytest.approx(.8 + .3 * 2)


class Panel:
    opening = .5
    closed = False
    page = 0
    button = (520, 1195)
    conflict = False

    def __init__(self, monkeypatch):
        self.clock = Clock()
        self.actions, self.reads = [], []
        self.pictures = image(30), image(60)
        monkeypatch.setattr(deck, 'is_deck_list', lambda frame: self.clock.now >= self.opening and not self.closed)
        monkeypatch.setattr(deck, 'read_deck_size', lambda frame: 20)

    def click(self, x, y):
        self.actions.append((x, y))
        if (x, y) == (349, 1163):
            self.closed = True
        return len(self.actions)

    def swipe(self, x, y, xx, yy, duration, *, hold=0.):
        assert hold == 0.
        self.actions.append((x, y, xx, yy, duration))
        self.page = int(y > yy)
        return len(self.actions)

    def read(self, frame):
        # 首尾重读会先截好两张图。每次必须按传入帧解析，不能依赖滚动结束时屏幕所在页。
        page = int(frame is self.pictures[1])

        def grid(img, box, kind):
            assert img is frame and box == deck.LIST_VIEW and kind == 'list'
            start = page * 8
            return [dict(row=i // 4, col=i % 4, card_id=f'card-{start + i}', index=i,
                         upgrade=int(self.conflict and page and i == 0), customized=False) for i in range(12)]

        self.reads.append(page)
        return deck.read_deck_list(frame, grid=grid)

    def review(self, **overrides):
        kwargs = dict(shoot=lambda: self.pictures[self.page], click=self.click, swipe=self.swipe, clock=self.clock,
                      sleep=self.clock.sleep, ocr_texts=lambda _: [(' 閉じる ', (349, 1163))],
                      find_button=lambda frame: self.button, read_page=self.read)
        return review.review_deck(**{**kwargs, **overrides})


def test_review_merges_observed_overlapping_rows_and_honours_injected_close(monkeypatch):
    panel = Panel(monkeypatch)
    calls = []

    def close(*args):
        calls.append('close')
        return review._close(*args)

    def merge(pages):
        calls.append(len(pages))
        return review.merge_screens(pages)

    result = panel.review(merge_pages=merge, close=close)
    assert calls == [2, 'close']
    assert result['opened'] and result['closed'] and result['screens'] == 2
    assert panel.actions == [(520, 1195), (*review.LIST_SWIPE, .6), (349, 1163)]
    assert panel.reads == [0, 1]
    assert [card['card_id'] for card in result['deck']] == [f'card-{i}' for i in range(20)]


@pytest.mark.parametrize('conflict', [False, True])
def test_review_rechecks_short_deck_endpoints_without_inventing_unknown_grades(monkeypatch, conflict):
    panel = Panel(monkeypatch)
    panel.conflict = conflict
    result = panel.review(max_screens=1)
    assert result['screens'] == 3 and result['closed'] and panel.reads == [0, 0, 1]
    assert panel.actions[1] == (360, 650, 360, 950, .6)
    if conflict:
        assert result['deck'] is None and '不写牌组' in result['problems'][0]
    else:
        assert len(result['deck']) == result['deck_size'] == 20


def test_above_24_cards_never_fills_a_missing_middle_from_top_and_bottom(monkeypatch):
    panel = Panel(monkeypatch)
    monkeypatch.setattr(deck, 'read_deck_size', lambda frame: 25)
    result = panel.review(max_screens=1)
    assert result['deck'] is None and result['screens'] == 1 and panel.reads == [0]
    assert panel.actions == [panel.button, (349, 1163)]


def test_deck_needs_a_visible_button_and_a_successful_dispatch(monkeypatch):
    panel = Panel(monkeypatch)
    result = panel.review(find_button=lambda frame: None)
    assert not result['opened'] and not panel.actions and not panel.reads
    with pytest.raises(DeviceError):
        panel.review(click=lambda *point: False)
    assert panel.clock.now == 0.


def test_late_panel_closes_without_reading_and_retries_only_identical_original_button(monkeypatch):
    panel = Panel(monkeypatch)
    panel.opening = 12.5
    result = panel.review()
    assert panel.actions == [panel.button, panel.button, (349, 1163)]
    assert result['opened'] and result['closed'] and not panel.reads and result['deck'] is None
    absent = Panel(monkeypatch)
    absent.opening = 17
    result = absent.review(find_button=lambda _: absent.button if not absent.actions else (535, 1200))
    assert not result['opened'] and not result['closed'] and absent.actions == [absent.button]
    assert absent.clock.now == 16


def test_save_dir_is_separate_from_the_active_maa_capture_sink(tmp_path):
    recorded = []
    trace = SimpleNamespace(next_seq=lambda: len(recorded), save_frame=lambda seq, frame: recorded.append((seq, frame)))
    frame = image()
    with ops.capture_scope(trace):
        review._save([frame], None)
        review._save([frame], tmp_path / '牌组')
        with ops.capture_scope(None):
            review._save([frame], None)
    assert len(recorded) == 1 and recorded[0][1] is frame
    saved, = (tmp_path / '牌组').glob('*.jpg')
    assert saved.stat().st_size > 0


def _runtime(clock, shoot, click, swipe):
    return SimpleNamespace(clock=clock, sleep=clock.sleep, checkpoint=lambda: None,
                           screen=SimpleNamespace(shot=lambda: SimpleNamespace(img=shoot())),
                           device=SimpleNamespace(tap=click, swipe=swipe))


def test_host_records_the_single_exchange_from_the_active_session(monkeypatch):
    from agent.production.produce import hif

    panel = Overflow(628, {461: False, 790: True, 931: True})
    monkeypatch.setattr(ops, 'ocr_boxes', panel.ocr)
    monkeypatch.setattr(hif, '_confirm_on_top', lambda _: False)
    held = [dict(index=i, drink_id=f'drink-{i}', center=[100, y]) for i, y in enumerate((790, 931))]
    incoming = dict(index=0, drink_id='new', center=[100, 461])
    decision = Decision(Action(ActionKind.DISCARD_DRINK, dict(discard=[1], receive_indexes=[0], receive=True)))
    records = []
    core = hif.HifCore.__new__(hif.HifCore)
    core.s = SimpleNamespace(state=GameState(page=PageState('PDRINK_MAX'), page_fields=dict(held=held, incoming=incoming)),
                             observe=lambda scene: scene, record=lambda observed, **data: records.append((observed, data)))
    core.deciders = SimpleNamespace(decide=lambda *_: decision)
    with active.bound(_runtime(panel.clock, panel.shoot, panel.click, panel.swipe)):
        core.on_pdrink_max()
    (observed, data), = records
    assert observed == 'PDRINK_MAX' and data['decision'] is decision
    assert data['execution'].action is decision.action and data['execution'].ok
    assert data['execution'].taps == [[642, 931], [642, 461], [360, 1155]]
    assert panel.actions == [(642, 931), (642, 461), (360, 1155)]


def test_host_review_consumes_job_once_and_emits_only_the_merged_deck(monkeypatch):
    from agent.production.produce import hif

    panel = Panel(monkeypatch)
    read = deck.read_deck_list
    monkeypatch.setattr(deck, 'find_deck_button', lambda frame: panel.button)

    def read_screen(frame):
        page = int(frame is panel.pictures[1])
        cells = [dict(row=i // 4, col=i % 4, card_id=f'base-{page * 8 + i}', index=i, upgrade=0, customized=False)
                 for i in range(12)]
        return read(frame, grid=lambda *_: cells)

    monkeypatch.setattr(deck, 'read_deck_list', read_screen)
    monkeypatch.setattr(hif, 'screen_texts', lambda frame: [SimpleNamespace(text='閉じる', rect=SimpleNamespace(center=(349, 1163)))])
    core = hif.HifCore.__new__(hif.HifCore)
    core.exam_count = 0
    events, observed = [], []
    core.s = SimpleNamespace(state=GameState(produce={'deck': []}), trace=SimpleNamespace(next_seq=lambda: 5),
                             emit=events.append, note=lambda _: None, observe=lambda **data: observed.append(data))
    with active.bound(_runtime(panel.clock, lambda: panel.pictures[panel.page], panel.click, panel.swipe)):
        core._maybe_review_deck()
        core._maybe_review_deck()
    event, = events
    assert panel.actions == [panel.button, (*review.LIST_SWIPE, .6), (349, 1163)]
    assert event.confirmed and event.kind == 'DECK_REVIEW' and event.args['deck_size'] == 20
    assert len(observed) == 1 and observed[0]['fields']['deck'] == event.args['deck']
