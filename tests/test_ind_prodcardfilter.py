"""离线画面序列和操作回执，不连设备。"""

from types import SimpleNamespace as Obj
from dataclasses import replace

import numpy as np
import pytest

from agent.production.produce import card_exclude as ex
from agent.production.produce import special_guidance as sg
from agent.production.produce import card_search_filter as filters
from agent.production.contracts import Action, ActionKind
from agent.production.vision.ocr import Box, Text
from agent.production.devices.base import DeviceError


def label(text, x, y):
    return Text(text, Box(x-20, y-8, x+20, y+8))


def row(text, x, y):
    return text, 1., label(text, x, y).rect


def blank():
    return np.zeros((1280, 720, 3), np.uint8)


def paint(image, roi, value=(0, 128, 255)):
    x, y, w, h = roi
    image[y:y+h, x:x+w] = value


class Script:
    """每个输入推进一个阶段，时钟独立控制页面过渡。"""

    def __init__(self):
        self.time = 0.
        self.taps = []
        self.image = blank()

    def wait(self, delay):
        self.time += delay

    def io(self, read, draw=None):
        return dict(shoot=draw or (lambda: self.image), click=lambda *xy: self.taps.append(xy),
                    clock=lambda: self.time, sleep=self.wait, ocr=lambda _: read(len(self.taps)), calib=False)


@pytest.mark.parametrize('value, enabled', [(None, set()), ('off', set()), ('SUPPORT', {'support'}),
                                            ('idol', {'idol'}), ('idol, support', {'idol', 'support'}), ('1', {'idol', 'support'})])
def test_filter_opt_in(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv(filters.ENV, raising=False)
    else:
        monkeypatch.setenv(filters.ENV, value)
    assert {key for key in ('idol', 'support') if filters.enabled(key)} == enabled


@pytest.mark.parametrize('copies, closes', [(0, True), (1, True), (2, True), (2, False)])
def test_avatar_ambiguity_closes_without_picking(monkeypatch, copies, closes):
    face = np.random.default_rng(5).integers(0, 255, (38, 36), np.uint8)
    img = blank()
    for x in (300, 424)[:copies]:
        img[210:248, x:x+36] = face[:, :, None]
    assert filters.avatar_position(blank(), face) is None
    assert filters.character_of('i_card-skin-jsna-3-014') == 'jsna'
    state = Script()
    monkeypatch.setattr(filters, '_step1', lambda frame: True)
    monkeypatch.setattr(filters, 'avatar_template', lambda role: face)

    def capture():
        rows = [label('プラン', 396, 742)]
        if len(state.taps) == 1 or (state.taps and not closes):
            rows.append(label('ALL', 428, 642))
        if len(state.taps) == 2 and copies == 1:
            paint(img, (230, 725, 80, 30))
        return Obj(img=img, texts=rows, has_dialog=False)

    rt = Obj(screen=Obj(shot=capture), sleep=state.wait, device=Obj(tap=lambda *xy: state.taps.append(xy)))
    if closes:
        assert filters.apply_idol(rt, 'i_card-skin-jsna-3-014') is (copies == 1)
    else:
        with pytest.raises(filters.SearchFilterError):
            filters.apply_idol(rt, 'i_card-skin-jsna-3-014')
    assert state.taps == [filters.IDOL_ENTRY, (318, 229) if copies == 1 else filters.IDOL_ENTRY]


def test_support_scheme_needs_consistent_identity(monkeypatch):
    from agent.production.state import context

    cards = {'a': {'type': 'SupportCardType_Assist'}, 'b': {'type': 'SupportCardType_Dance'}}
    monkeypatch.setattr(context, 'catalog', lambda: Obj(one=lambda table, key: cards[key]))
    assert filters.support_type('a') == 'assist'
    assert filters.support_type('b', 'Da') == 'dance'
    assert filters.support_type('unknown', 'Vi') == 'visual'
    assert filters.support_type('unknown', 'Sp') is None
    assert not filters.apply_support(Obj(), {'filter': (515, 1070)}, 'b', 'Vo')
    assert not filters.apply_support(Obj(), {'filter': (640, 1070)}, 'a')


class Support:
    entry, ok, cancel, clear = (519, 1070), (512, 1160), (204, 1160), (460, 626)
    checks = {(82, 704): 'vocal', (398, 704): 'dance', (82, 778): 'visual', (398, 778): 'assist'}

    def __init__(self, fault=None):
        self.taps, self.swipes = [], []
        self.selected = {'dance'}
        self.popup = self.top = False
        self.fault = fault

    def swipe(self, *args):
        self.swipes.append(args)
        self.top = True

    def sleep(self, _):
        pass

    def shoot(self):
        img = blank()
        texts = []
        if self.popup:
            texts.append(label('ソート·フィルタ', 145, 360))
            if self.fault != 'partial':
                texts.extend([label('キャンセル', *self.cancel), label('決定', *self.ok)])
            paint(img, (420, 1062, 180, 4))
            if self.top:
                texts.extend([label('タイプ', 95, 625), label('全解除', *self.clear)])
                for (x, y), kind in self.checks.items():
                    texts.append(label(filters.TYPES[kind][0], x+75, y))
                    if self.fault in ('unread', 'stuck') and kind == 'assist':
                        continue
                    paint(img, (x-9, y-9, 18, 18), (0, 128, 255) if kind in self.selected else 180)
        return Obj(img=img, texts=texts, has_dialog=False)

    def click(self, *xy):
        self.taps.append(xy)
        if xy == self.entry:
            self.popup = True
        elif xy in self.checks:
            if self.fault != 'nochange':
                self.selected.symmetric_difference_update([self.checks[xy]])
        elif xy == self.clear:
            self.selected.clear()
        elif xy in (self.ok, self.cancel):
            self.popup = self.fault == 'stuck'
        else:
            pytest.fail(f'未知点击 {xy}')


@pytest.fixture
def support(monkeypatch):
    monkeypatch.setattr(filters, '_to_frame', lambda frame: frame)
    monkeypatch.setattr(filters, 'support_type', lambda target, attr=None: target)
    return {'filter': Support.entry}


def test_support_restores_only_initial_types(support):
    device, saved = Support(), {}
    for kind in ('vocal', 'assist', 'assist'):
        assert filters.apply_support(device, support, kind, saved=saved)
        assert device.selected == {kind}
    assert saved == dict(vocal=False, dance=True, visual=False, assist=False)
    assert device.taps[:4] == [device.entry, (82, 704), (398, 704), device.ok]
    assert device.swipes == [(*filters.POPUP_SWIPE, .3, .3)]
    assert filters.restore_support(device, support, saved) and device.selected == {'dance'}
    assert filters.restore_support(device, support, dict.fromkeys(saved, False))
    assert device.taps[-2:] == [device.clear, device.ok]
    assert not device.selected and not device.popup


def test_formation_writer_does_not_look_for_card_on_unknown_popup(support, monkeypatch):
    from agent.production.produce import formation_writer

    monkeypatch.setenv(filters.ENV, 'support')
    device = Support('partial')
    with pytest.raises(formation_writer.FormationWriteError, match='筛选'):
        formation_writer.pick_support(device, 'vocal', read_list=lambda _: dict(controls=support))
    assert device.taps == [device.entry]


@pytest.mark.parametrize('fault', ['unread', 'stuck', 'partial', 'nochange'])
def test_support_partial_selection_must_not_commit(fault, support):
    device, saved = Support(fault), {}
    if fault in ('stuck', 'partial'):
        with pytest.raises(filters.SearchFilterError):
            filters.apply_support(device, support, 'vocal', saved=saved)
    else:
        assert not filters.apply_support(device, support, 'vocal', saved=saved)
    assert device.ok not in device.taps and not saved
    if fault != 'nochange':
        assert device.taps == [device.entry] + ([] if fault == 'partial' else [device.cancel])


def test_unread_offer_does_not_click():
    for points in ([], [None]):
        result = ex.exclude_card(0, candidates=points)
        assert not result.ok and not result.taps
    for boxes, cards in (([], None), ([row('カスタマイズ可能スキルカード', 350, 620)], [])):
        result = sg.customize(0, 1, cards=cards, **Script().io(lambda n: boxes))
        assert not result.ok and not result.taps


@pytest.mark.parametrize('outcome', ['disabled', 'unchanged', 'ready', 'delayed', 'toast_only', 'no_receipt'])
def test_exclusion_uses_selected_frame_and_original_page(outcome):
    script = Script()
    action = Action.exclude_card(0)
    action.args['preview'] = True
    prompt = 'チェンジで獲得する'
    page = 'SKILL_CARD_CHANGE_1'
    enabled = blank()
    paint(enabled, ex.MAIN_BTN)
    paint(enabled, ex.CARDS_ROI, 80)
    if outcome != 'disabled':
        paint(enabled, ex.EXCLUDE_PILL, 232)
    replacement = enabled.copy()
    paint(replacement, ex.CARDS_ROI, 185)

    def shoot():
        if not script.taps:
            return script.image
        if len(script.taps) > 2 and outcome == 'ready':
            return replacement
        return enabled

    def read(n):
        if n == 2 or outcome == 'no_receipt':
            return [row('除去する', 505, 1168)]
        if outcome == 'toast_only' or (outcome == 'delayed' and script.time < .5):
            return [row('除去しました', 364, 983)]
        return [row(prompt, 364, 810)]

    result = ex.exclude_card(0, candidates=[(290, 854)], page=page, select_prompt=(prompt,), action=action, **script.io(read, shoot))
    assert result.ok is (outcome in ('ready', 'delayed', 'toast_only'))
    assert result.action is action and result.page_before == page
    assert result.page_after == (page if outcome in ('ready', 'delayed', 'disabled') else None)
    if outcome == 'no_receipt':
        assert script.taps[:2] == [(290, 854), ex.EXCLUDE_TAP]
        assert len(script.taps) > 3 and set(script.taps[2:]) == {(505, 1168)}
        assert script.time >= ex.DONE_TIMEOUT
    else:
        assert script.taps == [(290, 854)] + ([] if outcome == 'disabled' else [ex.EXCLUDE_TAP, (505, 1168)])


@pytest.mark.parametrize('hint, after, expected, success', [(False, .5, 1, True), (False, 6., 2, True),
                                                            (False, 50., 2, False), (True, 50., 3, False)])
def test_guidance_enter_waits_for_transition(hint, after, expected, success):
    state = Script()
    fields = {'options': [{'option': 'special_guidance', 'center': [326, 888]}]}
    labels = [row('特別指導', 323, 947)]
    if hint:
        labels.append(row('カスタマイズできます', 310, 803))
    result = sg.enter(fields, **state.io(lambda n: [] if state.time >= after else labels))
    assert result.ok is success and state.taps == [(326, 888)] * expected
    assert result.page_before == 'ACTION_SELECT' and result.action.kind == ActionKind.PRODUCE_NEXT


def test_only_targeted_information_popup_can_be_dismissed():
    taps = []
    run = Obj(tap=taps.append)
    title = row('サポートイベント効果', 210, 943)
    ok = row('0K', 355, 1160)
    assert not sg.dismiss_info_popup(run, [ok])
    assert not sg.dismiss_info_popup(run, [title, row('OK', 619, 1150)])
    assert not sg.dismiss_info_popup(run, [title, row('OKする', 365, 1160)])
    assert sg.dismiss_info_popup(run, [title, ok]) and taps == [(355, 1160)]


@pytest.mark.parametrize('case', ['normal', 'interval', 'maxed', 'name', 'price', 'missing_confirm'])
def test_customize_by_read_center_levels_layout_and_real_confirmation(case):
    state = Script()
    special = case == 'interval'
    base = sg.SpecialGuidanceLayout()
    layout = replace(base, customize_tap=(465, 1160), customize_btn_roi=(390, 1135, 150, 50),
                     exec_tap=(501, 1160), exec_btn_roi=(416, 1135, 170, 50), toast_tap=(360, 640), back_tap=(230, 1160),
                     on_menu=lambda boxes: bool(sg.find_text(boxes, '一覧にもどる')),
                     name_in=lambda boxes, name, area: sg._name_in(boxes, name, (150, 100, 720, 520)),
                     exec_confirm=lambda runner, level: True) if special else base
    costs = []

    def priced(boxes):
        rows = sg.menu_items(boxes)
        costs.append(rows[2]['price'])
        return rows if rows[2]['price'] == 40 + len(costs) * 10 else []

    layout = replace(layout, menu_items=priced)
    cards = [dict(index=3, center=[172, 820], name='届いて！+')]
    menu = [row('カスタマイズメニュー', 346, 480), row('一覧にもどる' if special else '一覧に戻る', *layout.back_tap),
            row('届いて!+' if case != 'name' else '一番星', 305, 121 if special else 204), row('元気', 575, 840)]
    grid = [row('カスタマイズ可能スキルカード', 328, 580)]
    stages = [((172, 820), grid), (layout.customize_tap, grid)]
    completed = 2 if case in ('normal', 'interval') else 0 if case in ('name', 'missing_confirm') else 1
    for i in range(completed + (case == 'missing_confirm')):
        stages.extend([((578, 845), menu + [row('②', 572, 887), row(str(50+i*10), 565, 884)]),
                       (layout.exec_tap, menu)])
        if not special and case != 'missing_confirm':
            stages.append(((521, 1151), [row('実行確認', 201, 720), row('実行する', 521, 1151)]))
        if case != 'missing_confirm':
            stages.append((layout.toast_tap, [row('カスタマイズしました', 360, 992)]))
    last = [row('カスタマイズ上限', 575, 905), row('60', 575, 885)] if case == 'maxed' else [row('90', 575, 887)]
    stages.append((layout.back_tap, menu + last))
    stages.append((None, grid))

    def draw():
        image = blank()
        next_point = stages[len(state.taps)][0]
        if next_point == layout.customize_tap:
            paint(image, layout.customize_btn_roi)
        elif next_point == layout.exec_tap:
            paint(image, layout.exec_btn_roi)
        return image

    result = sg.customize(3, 2, levels=2, cards=cards, layout=layout, **state.io(lambda n: stages[n][1], draw))
    assert state.taps == [point for point, _ in stages[:-1]]
    assert result.ok is (completed == 2)
    assert result.page_after == sg.PAGE and result.action.args['customize']['levels'] == 2
    if case in ('maxed', 'price'):
        assert '1/2' in result.error and len(costs) == 2
    if case == 'name':
        assert not costs
    assert sg.SpecialGuidanceLayout() == base


@pytest.mark.parametrize('price, success', [(50, True), (60, False), (None, False)])
def test_interval_uses_route_layout_and_quote_without_global_replacement(price, success):
    from agent.route.chinai77_execution import _priced, _interval_layout

    script = Script()
    old = sg.SpecialGuidanceLayout()
    layout = _interval_layout(sg, (515, 1160))
    grid = [row('カスタマイズするスキルカード', 345, 640)]
    menu = [row('カスタマイズメニュー', 340, 772), row('一覧にもどる', 230, 1160),
            row('えいえいお一+', 360, 120), row('元気', 145, 930), row('②', 140, 968)]
    if price:
        menu.append(row(str(price), 145, 966))
    frames = [grid, grid, menu]
    if success:
        frames += [menu, [row('カスタマイズしました', 290, 1000)], menu]
    frames.append(grid)

    def shoot():
        pixels = blank()
        if len(script.taps) == 1:
            paint(pixels, layout.customize_btn_roi)
        if len(script.taps) == 3:
            paint(pixels, layout.exec_btn_roi)
        return pixels

    cards = [dict(index=6, center=[363, 881], name='えいえいおー+')]
    result = _priced(sg, {'prices': [50]}, 6, 0, layout=layout, cards=cards, **script.io(lambda n: frames[n], shoot))
    assert result.ok is success
    purchased = [(143, 929), (501, 1160), (360, 640)] if success else []
    assert script.taps == [(363, 881), (515, 1160), *purchased, (230, 1160)]
    assert sg.SpecialGuidanceLayout() == old and old.exec_tap == (497, 1083)


def test_confirmation_layout_fallback_is_scoped_and_can_be_disabled():
    for fallback in ((494, 1155), None):
        state = Script()
        runner = sg._runner(None, **state.io(lambda n: [row('実行確認', 123, 454)]))
        assert sg._exec_confirm(runner, 1, fallback=fallback) is (fallback is not None)
        assert state.taps == ([fallback] if fallback else [])


@pytest.mark.parametrize('state', ['missing', 'late', 'title_only', 'stale', 'visible'])
def test_confirmation_window(state):
    script = Script()
    title = [row('実行確認', 268, 612)]
    button = [row('実行する', 548, 1157)]

    def read(n):
        if state == 'missing':
            return []
        if state == 'late' and script.time < 4.1:
            return title
        if state == 'title_only' or state == 'stale' and n:
            return title
        return title + button if n < 2 else []

    runner = sg._runner(None, **script.io(read))
    assert sg._exec_confirm(runner, 0) is (state != 'missing')
    if state == 'title_only':
        assert script.taps == [sg.EXEC_CONFIRM_TAP]
    else:
        assert script.taps == [(548, 1157)] * {'missing': 0, 'late': 2, 'stale': 1, 'visible': 2}[state]


def test_leave_finds_new_position_after_return_from_menu():
    script = Script()
    menu = [row('カスタマイズメニュー', 320, 312), row('終了', 651, 980)]
    grid = [row('カスタマイズ可能スキルカード', 320, 545), row('終了', 641, 1090)]
    result = sg.leave(**script.io(lambda n: (menu, grid, [])[n]))
    assert script.taps == [(651, 980), (641, 1090)] and result.ok and result.page_after is None


def test_explicit_failed_dispatch_stops_before_second_action():
    state = Script()
    io = state.io(lambda n: [])
    io['click'] = lambda *xy: state.taps.append(xy) or False
    with pytest.raises(DeviceError):
        ex.exclude_card(1, **io)
    assert state.taps == [ex.CANDIDATES[1]]
