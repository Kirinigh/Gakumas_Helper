"""GKH 编成库存和本战入口。只向内存中的模拟页面派发。"""

from types import SimpleNamespace as Obj

import numpy as np
import pytest

from agent.production import memory_scan, formation_env
from agent.production.vision import ocr
from agent.production.produce import ops, memory_picker
from agent.production.produce import memory_filter as filters
from agent.production.produce import memory_select as selector
from agent.production.runtime import opening
from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.base import DeviceError
from agent.production.state.memory_slices import SLICES


def _boxes(*labels):
    return [(text, 1., (x - 8, y - 6, x + 8, y + 6)) for text, (x, y) in labels]


def _icon(direction):
    frame = np.zeros((1280, 720, 3), np.uint8)
    x, y, _, b = filters.DIR_ICON
    frame[y + 6:y + 26, x + 8:x + 10] = 255
    if direction is not None:
        tip = y + 6 if direction == 'asc' else y + 22
        frame[tip:tip + 4, x + 3:x + 17] = 255
    frame[b - 1, x:x + 22] = 255  # 箭头以外的白底不能投票
    return frame


@pytest.mark.parametrize('key', SLICES)
def test_empty_group_records_zero_and_restores_only_after_reset(tmp_path, key):
    """一片空库存仍停在弹窗中，收尾还原排序、重置筛选、最后离开列表。"""
    plan, mode = key.split(':')
    heading = ('ソート・フィルタ', (240, 115))
    reset, decide, cancel = (427, 942), (477, 1160), (175, 1160)
    label, origin, option, scenario = (151, 280), (366, 360), (245, 433), (436, 627)
    current = Obj(tab='list', sort='タグ', chosen=[], toast=False)
    inputs = []
    image = _icon('asc')

    def read(_):
        if current.tab == 'list':
            return _boxes((current.sort, filters.PILL), ('キャンセル', cancel), ('決定', decide))
        if current.tab == 'closed':
            return []
        rows = [heading, ('決定', decide), *filters.TABS.items()]
        if current.tab == 'ソート':
            rows += [('表示順', (165, 200)), ('•入手', label), ('タグ', origin)]
        else:
            rows += [('リセット', reset), ('プラン', (220, 316)), (filters.PLAN_LABELS[plan], option),
                     ('スキルカードタイプ', (215, 470)), ('プロデュース', (200, 569)),
                     (filters.PRODUCE_LABELS[mode], scenario), ('保護済みメモリー', (213, 733)),
                     (filters.PLAN_LABELS[plan], (111, 804))]
            if current.toast:
                rows.append(('メモリーがありまぜん', (210, 601)))
        return _boxes(*rows)

    def click(*point):
        inputs.append(point)
        if point == filters.PILL:
            current.tab = 'ソート'
        elif point in filters.TABS.values():
            current.tab = next(tab for tab, pos in filters.TABS.items() if pos == point)
        elif point in (label, origin):
            current.sort = '入手' if point == label else 'タグ'
        elif point == reset:
            current.chosen.clear()
            current.toast = False
        elif point in (option, scenario):
            current.chosen.append(point)
        elif point == decide:
            if current.chosen:
                assert current.chosen == [option, scenario] and current.sort == '入手'
                current.toast = True
            else:
                current.tab = 'list'
        elif point == cancel:
            assert current.tab == 'list'
            current.tab = 'closed'
        else:
            pytest.fail(f'不应操作 {point}')
        return len(inputs)

    picker = memory_picker.Picker(lambda: image, click, lambda *_: pytest.fail('已显示整组'), ocr=read, sleep=lambda _: None)
    result = memory_scan.scan_slices(picker, [key], tmp_path, known_for=lambda _: None)
    assert result['complete'] and not result['pending']
    assert result['slices'][0]['empty'] and result['slices'][0]['entries'] == []
    assert result['sort_state'] == {'sort': 'タグ', 'dir': 'asc'} and result['restored'] and result['filter_reset']
    assert current.tab == 'closed' and inputs.count(reset) == 2 and inputs[-1] == cancel


def test_lost_picker_leaves_pending_and_does_not_attempt_cleanup(tmp_path):
    labels = _boxes(('サポート編成', (206, 1077)), ('メモリー編成', (443, 1077)))
    inputs = []
    picker = memory_picker.Picker(lambda: None, lambda *p: inputs.append(p), lambda *p: inputs.append(p),
                                  ocr=lambda _: labels, sleep=lambda _: None)
    pending = ['sense:hif', 'logic:nia']
    state = {'sort': '入手', 'dir': 'desc'}
    result = memory_scan.scan_slices(picker, pending, tmp_path, state=state, known_for=lambda _: None)
    assert result['pending'] == pending and result['formation_may_have_changed'] and not inputs
    assert not (result['complete'] or result['restored'] or result['filter_reset'])


def test_retry_of_decide_reads_the_popup_and_button_together():
    frames = iter([_boxes(('ソート・フィルタ', (143, 106))), _boxes(('決定', (456, 1144)))])
    picker = Obj(shoot=lambda: None, ocr=lambda _: next(frames), click=lambda *_: pytest.fail('点到底层编成按钮'))
    with pytest.raises(filters.MemoryFilterError, match='弹窗已经不在'):
        filters._confirm(picker)


def test_filter_cancel_cannot_cancel_picker_if_popup_disappears():
    cancel = ('キャンセル', (202, 1150))
    frames = iter([_boxes(('ソート・フィルタ', (213, 117)), cancel), _boxes(cancel)])
    picker = Obj(shoot=lambda: None, ocr=lambda _: next(frames), click=lambda *_: pytest.fail('误取消选择页'))
    assert filters.close_popup(picker)


def test_direction_conflict_during_refresh_is_not_a_second_flip():
    frames = iter(_icon(direction) for direction in ['asc', 'asc', 'asc', 'asc', 'desc', 'asc'])
    clicks = []
    picker = Obj(shoot=lambda: next(frames), click=lambda *p: clicks.append(p), sleep=lambda _: None)
    with pytest.raises(filters.MemoryFilterError, match='排序方向'):
        filters.ensure_newest_first(picker)
    assert clicks == [filters.DIR_BTN]


def test_finals_reads_current_selection_again_after_ok(monkeypatch):
    """列表读到正确三项，开始确认页仍不符时，不能仅凭已按 OK 继续。"""
    image = np.zeros((1280, 720, 3), np.uint8)
    inputs, waits = [], []
    rt = Obj(screen=Obj(shot=lambda: Obj(img=image)), sleep=waits.append,
             device=Obj(tap=lambda *p: inputs.append(p), swipe=lambda *_a, **_kw: pytest.fail('不应翻页')))
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: [Obj(text='9876')])

    def read(frame):
        if frame.shape[0] == 120:
            return _boxes(('+1454', (135, 56)), ('2,296', (325, 53)), ('1179', (514, 49)))
        return _boxes(('入手順', (212, 417)), ('入手', (301, 420)), ('決定', (478, 1148)))

    monkeypatch.setattr(ops, 'ocr_boxes', read)
    with pytest.raises(selector.MemoryMismatch) as stopped:
        opening.check_main_memory(rt, ('1434', '2296', '1179'))
    assert isinstance(stopped.value, ResumeBlocked)
    assert inputs == [selector.MEMORY_CHANGE_BTN, selector.MEMORY_SORT_BTN, (301, 420), (478, 1148),
                      selector.MEMORY_CELLS[0], selector.MEMORY_OK_BTN]
    assert waits == [1., 1., 1.5, 1., .5, 1.2, .6, 2., 1., 1.]


def test_finals_host_may_refuse_to_close_or_commit_the_wrong_id(monkeypatch):
    taps = []
    monkeypatch.setattr(selector, 'MEMORY_PAGES', 1)

    def guarded(*point):
        if point == selector.MEMORY_OK_BTN:
            raise ResumeBlocked('选中栏不符')
        taps.append(point)

    with pytest.raises(ResumeBlocked, match='选中栏不符'):
        selector.select_memory(('i_card-amao-1-001',), shoot=lambda: None, click=guarded,
                               swipe=lambda *_: None, sleep=lambda _: None, texts_of=lambda _: ['i_card-amao-1-002'])
    assert taps[-9:] == selector.MEMORY_CELLS


@pytest.mark.parametrize('matches', [True, False])
def test_finals_confirm_uses_one_header_per_frame_and_the_upstream_ok(monkeypatch, matches):
    from agent.route import campaign_entry, cultivation_formation

    target, other = 'i_card-jsna-3-017', 'i_card-amao-1-001'
    taps, headers = [], []
    rt = Obj(screen=Obj(frame=Obj(), shot=lambda: Obj(img='list')),
             device=Obj(tap=lambda *point: taps.append(point), swipe=lambda *args, **kw: None), sleep=lambda _: None)
    cell = {'center': (147, 499)}
    monkeypatch.setattr(selector, 'MEMORY_PAGES', 1)
    monkeypatch.setattr(selector, 'MEMORY_CELLS', selector.MEMORY_CELLS[:1])
    monkeypatch.setattr(campaign_entry, '_finals_idol', lambda *_: other)

    def read(rows, tables):
        headers.append(rows)
        return target if matches else other

    monkeypatch.setattr(campaign_entry, '_idol_from_title_and_name', read)
    monkeypatch.setattr(opening, 'on_start_confirm', lambda _: False)
    monkeypatch.setattr(cultivation_formation, 'finals_memory_cells', lambda *_: {(0, 0): cell})
    monkeypatch.setattr(memory_picker, 'cell_selected', lambda *_: False)
    monkeypatch.setattr(ops, 'ocr_boxes', lambda _: _boxes(('入手', (189, 331)), ('決定', (490, 1138))))
    monkeypatch.setattr(ocr, 'screen_texts', lambda *_: [ocr.Text('OK', ocr.Box(338, 1067, 360, 1087))])
    master = Obj(rows=lambda _: [])
    if matches:
        campaign_entry.select_finals_memory(rt, master, target)
        assert len(headers) == 1
    else:
        with pytest.raises(ResumeBlocked, match='未派发确认'):
            campaign_entry.select_finals_memory(rt, master, target)
    expected = [selector.MEMORY_CHANGE_BTN, selector.MEMORY_SORT_BTN, (189, 331), (490, 1138), cell['center']]
    assert taps == expected + ([selector.MEMORY_OK_BTN] if matches else [])


def test_finals_dispatch_error_propagates_before_the_next_input():
    calls = []

    def fail(*point):
        calls.append(point)
        return Obj(job_id=71, succeeded=False)

    with pytest.raises(DeviceError):
        selector.select_memory(('1234',), shoot=lambda: None, click=fail, swipe=lambda *_: None, sleep=lambda _: None)
    assert calls == [selector.MEMORY_CHANGE_BTN]


def test_numeric_tolerance_is_local_to_a_single_token():
    def missing(values):
        return selector.memory_missing_on_page(('1472', '2236', '1191'), shoot=lambda: None,
                                               texts=lambda _: values, sleep=lambda _: None)

    assert missing(['1472', '2236', '391121']) == []
    assert missing(['1472', '2236', '11', '21']) == ['1191']
    assert missing(['1472', '2006', '391121']) == ['2236', '1191']
    assert not selector.memory_value_seen('1936', '1697|19|36')


@pytest.mark.parametrize('raw, expected', [(' 4 ', 4), (' AuTo ', 'auto'), (' ', None)])
def test_explicit_preset(monkeypatch, raw, expected):
    monkeypatch.setenv('GKH_MEMORY_SET', raw)
    assert formation_env._set_env('GKH_MEMORY_SET') == expected
    monkeypatch.setenv('GKH_MEMORY_SET', '??')
    with pytest.raises(ValueError, match='GKH_MEMORY_SET'):
        formation_env._set_env('GKH_MEMORY_SET')
