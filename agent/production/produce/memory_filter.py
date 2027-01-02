"""回忆库存按流派、获得模式筛选。布局、箭头特征和动作时序对照
matto49/hiro-gakumas-hero df0d2ae9 produce/memory_filter.py (AGPL-3.0-or-later)。

通过调用方提供的 Picker 读写。恢复时筛选只能重置，原排序能否还原另行报告。
"""

import numpy as np

from agent.production.vision.textnorm import fold, contains, distance
from agent.production.state.memory_slices import PLAN_LABELS, PRODUCE_LABELS

PILL, DIR_BTN, DIR_ICON = (485, 1051), (653, 1051), (628, 1030, 680, 1072)
SORTS = ('プロデュースクリアランク', '入手', 'アイドル', 'タグ')
TABS = {'ソート': (205, 1029), 'フィルタ': (514, 1029)}
EMPTY_WORDS = ('条件に当てはまる', 'メモリーがありません')
BLANK_SCREEN = '读不到游戏画面，请检查是否锁屏、遮挡或最小化。'
PICKER_GONE = '回忆选择页已经关了（画面回到了编成页），编成可能被改了；已停下、没再点任何东西，请到游戏里看一下这个编成'
OPEN_TRIES, SCROLL_TRIES, TOP_SWIPES = 3, 10, 12
CONFIRM_LOOKS, CONFIRM_GAP = 3, .6
DIR_LOOKS, DIR_SETTLE_LOOKS, DIR_GAP = 3, 5, .5
_LABEL_FOLD = str.maketrans('口ツ一', 'ロッー')


class MemoryFilterError(RuntimeError):
    """设定或恢复筛选失败。"""


class EmptySlice(MemoryFilterError):
    """游戏提示该组为零份，筛选弹窗仍开着。"""


class PickerGone(MemoryFilterError):
    """选择页意外关闭，不能继续对编成页操作。"""


def _center(box):
    x, y, r, b = box
    return (x + r) // 2, (y + b) // 2


def _read(p):
    image = p.shoot()
    return image, [(fold(text), tuple(map(int, box))) for text, _, box in p.ocr(image)]


def _snap(p, image, tag):
    if image is not None and callable(getattr(p, 'snap', None)):
        p.snap(image, tag)


def _press(p, point, delay=.6):
    from agent.production.produce.ops import dispatch

    dispatch(p.click, point)
    p.sleep(delay)


def _region(boxes, low, high):
    return ((t, b) for t, b in boxes if low <= _center(b)[1] <= high)


def _find(boxes, word, *, exact=False, y_min=0, y_max=1280):
    key = fold(word)
    return next((b for t, b in _region(boxes, y_min, y_max) if (t == key if exact else key in t)), None)


def _sort_of(text):
    # 最长的排序名在胶囊上会被截断。
    value = fold(text)
    return next((name for name in SORTS if fold(name)[:6] in value), None)


def sort_direction(img):
    """用箭头主体的上下亮度分布判方向。粗线条再按最宽的箭尖定位。"""
    if img is None:
        return None
    x, y, _, bottom = DIR_ICON
    widths = np.count_nonzero(np.all(img[y:bottom, x:x + 22] > 200, axis=2), axis=1)
    rows = np.flatnonzero(widths)
    if not rows.size:
        return None
    # 细杆允许中断两行。圆角露出的白底与箭头分段处理。
    arrow = max(np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1), key=len)
    line = widths[arrow[0]:arrow[-1] + 1]
    half = len(line) // 2
    upper, lower = line[:half].sum(), line[half:].sum()
    if max(upper, lower) >= max(10, 2 * min(upper, lower)):
        return 'asc' if upper > lower else 'desc'
    peak = line.max()
    if len(arrow) >= 8 and peak >= max(3, 1.8 * np.median(widths[arrow])):
        tip = np.flatnonzero(line >= peak * .8).mean() / (len(line) - 1)
        if tip < .35 or tip > .65:
            return 'asc' if tip < .35 else 'desc'
    return None


def _direction(p, *, changed=False):
    current = None
    for attempt in range(DIR_SETTLE_LOOKS if changed else DIR_LOOKS):
        if attempt:
            p.sleep(DIR_GAP)
        img = p.shoot()
        previous, current = current, sort_direction(img)
        if not changed and current:
            return current, img
    # 翻转后前几帧可能仍是旧方向，仅取最后两帧的一致读数。
    return (current if current == previous else None), img


def read_state(p):
    direction, img = _direction(p)
    for text, _, box in p.ocr(img):
        x, y = _center(box)
        if 380 <= x <= 620 and 1030 <= y <= 1075 and (name := _sort_of(text)):
            return {'sort': name, 'dir': direction}
    return {'sort': None, 'dir': direction}


def ensure_newest_first(p):
    value, image = _direction(p)
    seen = [value]
    if value is None:
        state = read_state(p)
        value = state['dir']
        if value != 'desc' and not state['sort']:
            _snap(p, image, 'sort-direction-unknown')
            raise MemoryFilterError('认不出 / 改不过来排序方向（读到 None），停下，不扫')
    # 在列表内方向未知可翻转一次探测。稳定读到升序时才允许再翻，最多补一次漏点。
    for _ in range(3 if value is None else 2):
        if value == 'desc':
            return
        _press(p, DIR_BTN, 1.5)
        value, image = _direction(p, changed=True)
        seen.append(value)
        if value is None:
            break
    if value != 'desc':
        _snap(p, image, 'sort-direction-unknown')
        raise MemoryFilterError(f"认不出 / 改不过来排序方向（读到 {' → '.join(map(str, seen))}），停下，不扫")


def _popup(boxes):
    return _find(boxes, 'ソート・フィルタ', y_max=200) is not None


def on_formation_page(boxes):
    labels = {text for text, _ in _region(boxes, 1000, 1160)}
    return {'サポート編成', 'メモリー編成'} <= labels and not _popup(boxes)


def _require_picker(p, boxes):
    if on_formation_page(boxes) and on_formation_page(_read(p)[1]):
        raise PickerGone(PICKER_GONE)


def _open(p):
    """返回是否从空分片继续、当前弹窗文字和打开前的排序。"""
    has_text = False
    for attempt in range(OPEN_TRIES):
        _, boxes = _read(p)
        if _popup(boxes):
            return attempt == 0, boxes, None
        _require_picker(p, boxes)
        point, sort = PILL, None
        for text, rect in _region(boxes, 1030, 1075):
            if sort := _sort_of(text):
                point = _center(rect)
                break
        _press(p, point, 1.5)
        _, opened = _read(p)
        if _popup(opened):
            return False, opened, sort
        has_text |= bool(boxes or opened)
    raise MemoryFilterError('点了排序按钮，「ソート・フィルタ」弹窗没出来' if has_text else BLANK_SCREEN)


def _sorting(boxes):
    return _find(boxes, '表示順', y_max=300) is not None


def _tab(p, name, boxes=None):
    target_sort = name == 'ソート'
    rows = boxes or _read(p)[1]
    if _sorting(rows) == target_sort and (target_sort or _find(rows, 'リセット', y_min=900, y_max=1000)):
        return rows
    for attempt in range(2):
        rect = _find(rows, name, exact=True, y_min=1000)
        _press(p, _center(rect) if rect else TABS[name])
        if not attempt:
            _, rows = _read(p)
            if _sorting(rows) == target_sort:
                return rows
    return None


def _option(p, word, limits, why, boxes=None):
    low, high = limits
    rect = _find(boxes or (), word, y_min=low, y_max=high)
    if rect is None:
        rect = _find(_read(p)[1], word, y_min=low, y_max=high)
    if rect is None:
        raise MemoryFilterError(f'弹窗里找不到「{word}」（{why}）')
    _press(p, _center(rect))


def _header(rows, title, low, high=1280):
    name = fold(title)
    return next((box for text, box in _region(rows, low, high)
                 if len(name) == len(text) and distance(name, text) <= 1), None)


def _find_label(boxes, word, *, y_min=0, y_max=1280):
    target = fold(word).translate(_LABEL_FOLD)
    rows = [(s.translate(_LABEL_FOLD), b) for s, b in _region(boxes, y_min, y_max)]
    exact = _find(boxes, word, y_min=y_min, y_max=y_max) or _find(rows, target)
    if exact or len(target) < 3:
        return exact
    return next((box for text, box in rows if contains(text, target, max_err=1)), None)


def _position(rows):
    return tuple((text, _center(box)[1] // 20) for text, box in _region(rows, 150, 920))


def _scroll_top(p):
    previous = None
    for count in range(1, TOP_SWIPES + 1):
        p.swipe(360, 260, 360, 880)
        if count % 2:
            continue
        _, boxes = _read(p)
        position = _position(boxes)
        if _sorting(boxes) or _header(boxes, 'アイドル', 140, 360) or (position and position == previous):
            break
        previous = position
    p.sleep(.6)


def _section(p, header, labels, stop):
    """先从当前位置找，第二轮回顶。流派也出现在标签组，必须限制在标题范围内。"""
    has_text, missing = False, []
    for rewind in (False, True):
        if rewind:
            _scroll_top(p)
        previous, still, switches = None, 0, 0
        for _ in range(SCROLL_TRIES):
            image, boxes = _read(p)
            has_text |= bool(boxes)
            while _sorting(boxes) and switches < 2:
                switches += 1
                _tab(p, 'フィルタ')
                image, boxes = _read(p)
            if _sorting(boxes):
                continue
            _require_picker(p, boxes)
            title = _header(boxes, header, 140, 930)
            if title:
                end = _header(boxes, stop, title[3]) if stop else None
                matches = {word: _find_label(boxes, word, y_min=title[3], y_max=end[1] if end else 930)
                           for word in labels}
                missing = [name for name, rect in matches.items() if rect is None]
                if not missing:
                    return title, matches
            position = _position(boxes)
            still = still + 1 if position and position == previous else 0
            if still >= 2:
                break
            previous = position
            p.swipe(360, 850, 360, 550)
            p.sleep(.6)
    if not has_text:
        raise MemoryFilterError(BLANK_SCREEN)
    _snap(p, image, f'filter-no-{header}')
    detail = f"（看到了标题但没认出选项：{'、'.join(missing)}）" if missing else ''
    raise MemoryFilterError(f'滑了 {SCROLL_TRIES} 次没找到「{header}」那一组{detail}')


def _confirm(p):
    # 两层都有「決定」。漏读后只能用仍有弹窗标题的同一帧确定按钮。
    for _ in range(2):
        _, boxes = _read(p)
        if not _popup(boxes):
            raise MemoryFilterError('要点「決定」时弹窗已经不在了，没点')
        if rect := _find(boxes, '決定', y_min=1100):
            _press(p, _center(rect))
            break
    else:
        raise MemoryFilterError('弹窗里找不到「決定」（确认）')
    for _ in range(CONFIRM_LOOKS):
        p.sleep(CONFIRM_GAP)
        image, boxes = _read(p)
        if not _popup(boxes):
            return
        if any(contains(text, word) for text, _ in boxes for word in EMPTY_WORDS):
            raise EmptySlice('条件に当てはまるメモリーがありません')
    _snap(p, image, 'filter-confirm-popup-stays')
    raise MemoryFilterError('点了決定，弹窗没关')


def close_popup(p):
    # 弹窗和选择页各有取消。沿用两帧读取，第二帧已关闭就不再点底层。
    for _ in range(2):
        _, boxes = _read(p)
        if not _popup(boxes):
            return True
    if rect := _find(boxes, 'キャンセル', y_min=1100):
        _press(p, _center(rect), 1.)
        return not _popup(_read(p)[1])
    return False


def _reset(p, sort, boxes=None):
    if sort:
        _tab(p, 'ソート', boxes)
        _option(p, sort, (240, 400), '排序')
        boxes = None
    current = _tab(p, 'フィルタ', boxes)
    _option(p, 'リセット', (900, 1000), 'フィルタをリセット', current)


def apply_slice(p, slice_key):
    plan, mode = slice_key.split(':')
    groups = (('プラン', PLAN_LABELS[plan], 'スキルカードタイプ'),
              ('プロデュース', PRODUCE_LABELS[mode], '保護済みメモリー'))
    continued, boxes, order = _open(p)
    _reset(p, None if order == '入手' else '入手', boxes)
    if continued:
        _scroll_top(p)
    for title, label, stop in groups:
        _, choices = _section(p, title, (label,), stop)
        _press(p, _center(choices[label]), .4)
    _confirm(p)
    ensure_newest_first(p)


def prefer_newest(p, group=None):
    """Choose a comparable list for optional positioning, never require a rescan."""
    try:
        if group:
            apply_slice(p, group)
            return True
        _, boxes, order = _open(p)
        _reset(p, None if order == '入手' else '入手', boxes)
        _confirm(p)
        ensure_newest_first(p)
        # A missed sort tap must not give a legacy list a false order tag.
        return read_state(p) == {'sort': '入手', 'dir': 'desc'}
    except PickerGone:
        raise
    except MemoryFilterError:
        # A failed sort must not turn the dialog's 決定 into a picker click.
        if not close_popup(p):
            raise
        return False


def restore(p, state, *, report=None):
    _open(p)
    _reset(p, state.get('sort'))
    _confirm(p)
    if report is not None:
        report['filter_reset'] = True
    wanted = state.get('dir')
    if wanted and _direction(p)[0] not in (None, wanted):
        _press(p, DIR_BTN, 1.5)
    observed = read_state(p)
    return bool(wanted and state.get('sort') and observed['sort'] == state['sort'] and observed['dir'] == wanted)


def try_restore(p, state):
    """Best effort when leaving an optional sorted view, on the open picker only."""
    try:
        return restore(p, state)
    except PickerGone:
        raise
    except MemoryFilterError:
        if not close_popup(p):
            raise
        return False
