"""Exact, bounded scans in the H.I.F. support rental list. No player-name fallback."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

from agent.live_decision.hiro_runtime import hiro_module

from .hif_preselect import _shot, _dispatch_once

_BUTTON_REGION = (373, 1100, 259, 118)
_LOAD_SECONDS = 8.
_TOTAL_SECONDS = 150.
_MAX_SWIPES = 18  # per direction, matching the size of Hiro's rental list
_WAIT = .3
_MANUAL = '可改用「游戏内手选」。'
_SAFE_FIELDS = ('support_card_id', 'level', 'breaks', 'attr', 'attr_icon', 'type', 'rarity', 'score', 'margin')


class _Blocked(Exception):
    """Only fixed messages, never raw OCR or device errors."""


@dataclass(frozen=True)
class _List:
    rows: tuple
    button: tuple
    enabled: bool


def _controls(frame):
    # Unlike read_rental_list's generic 決定 test, require labels in the toolbar.
    # Pass no account labels to the reader. Its anchored tile extraction needs
    # only PLv and the observed confirmation label, not player names/comments.
    boxes = []
    decide = []
    toolbar = False
    for text, confidence, rect in frame.boxes:
        if not .7 <= confidence <= 1.:
            continue
        label = ''.join(unicodedata.normalize('NFKC', text).split())
        left, top, right, bottom = rect
        x, y = (left + right) // 2, (top + bottom) // 2
        if 550 <= y < 990 and re.fullmatch(r'P\.?[LI]V\.?[\dOろ]{1,3}', label, re.I):
            boxes.append((label.replace('.', ''), rect))
        elif 1100 <= y <= 1218:
            if 395 <= x <= 600 and re.fullmatch(r'[→➜]?決定', label):
                boxes.append((label, rect))
                decide.append((x, y))
            elif 70 <= x <= 355 and 'キャンセル' in label:
                toolbar = True
        elif 970 <= y <= 1060 and 470 <= x < 720 and 'プラン適正' in label:
            toolbar = True
    if not toolbar or len(decide) != 1 or len(boxes) < 2:
        return None
    return boxes, decide[0]


def _read(frame):
    """Use only a current, unoccluded list, with independent evidence for the button."""
    if frame.img.shape != (1280, 720, 3) or frame.img.dtype != np.uint8:
        raise _Blocked('借卡窗口尺寸或画面异常，已停止。')
    if frame.has_dialog:
        raise _Blocked('借卡时出现弹窗，未自动确认。')
    controls = _controls(frame)
    if controls is None:
        return None
    boxes, (x, y) = controls
    screens = hiro_module('vision.support_screens')
    view = screens.read_rental_list(frame.img, boxes)
    if not view or not view.get('rows'):
        return None
    ui = hiro_module('vision.ui_templates')
    matches = ui.tpl('Produce.Step2.Rent.ConfirmButton').find_all(frame.img, region=_BUTTON_REGION)
    if len(matches) != 1:
        return None
    match = matches[0]
    if not (match.rect.x1 <= x < match.rect.x2 and match.rect.y1 <= y < match.rect.y2):
        return None
    # Snapshot the evidence for this read, without retaining player or comment fields.
    rows = []
    for entry in view['rows']:
        tile = entry.get('card')
        if tile:
            tile = dict(tile, rect=tuple(tile['rect']))
        rows.append(dict(center=tuple(entry['center']), covered=entry.get('covered'),
                         selected=entry.get('selected'), card=tile))
    return _List(tuple(rows), tuple(match.rect.center), ui.primary_button_enabled(frame.img, match) is True)


def _visible(row):
    card = row.get('card')
    if row.get('covered') is not False or not card or type(row.get('selected')) is not bool:
        return False
    x, y = row['center']
    left, top, w, h = card['rect']
    return (x == 360 and 585 <= y <= 902 and (w, h) == (211, 118)
            and abs(left - 44) <= 8 and abs(top - (y - 30)) <= 8
            and top >= 555 and top + h <= 990)


def _target(view, request):
    eligible = []
    for row in view.rows:
        if not _visible(row):
            continue
        card = row['card']
        if card.get('support_card_id') == request.support_id and request.accepts(card):
            eligible.append(row)
    if not eligible:
        return None
    # A double OCR read at the same point must not become a selectable row.
    def rank(row):
        card = row['card']
        return card['level'], card.get('breaks') if card.get('breaks') is not None else -1, row['selected']

    best = max(eligible, key=rank)
    if any(other is not best and abs(other['center'][1] - best['center'][1]) < 100 for other in view.rows):
        raise _Blocked('候选卡位置重叠，无法确认借卡行。')
    return best


def _art(frame, row):
    left, top, _, _ = row['card']['rect']
    crop = frame.img[top+5:top+54, left+8:left+201]
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 18), interpolation=cv2.INTER_AREA)


def _same(frame, row, prior, art, *, position=True):
    if not row:
        return False
    if position and any(abs(a-b) > 3 for a, b in zip(row['center'], prior['center'], strict=True)):
        return False
    if any(row['card'].get(k) != prior['card'].get(k) for k in ('support_card_id', 'level', 'breaks')):
        return False
    # Check that the illustration and its local geometry still agree. The row's
    # name comes from the same index as its ID, not a second OCR observation.
    crop = _art(frame, row)
    return (crop.std() >= 5 and art.std() >= 5
            and cv2.matchTemplate(crop, art[1:-1, 1:-1], cv2.TM_CCOEFF_NORMED).max() >= .85)


def _selected(frame, view, request):
    marked = [r for r in view.rows if r.get('selected')]
    if len(marked) != 1 or not _visible(marked[0]):
        return None
    row, = marked
    if row['card'].get('support_card_id') != request.support_id or not request.accepts(row['card']):
        return None
    if any(other is not row and abs(other['center'][1] - row['center'][1]) < 100 for other in view.rows):
        return None
    # Hiro sums the two orange corners. One bright piece of artwork can pass
    # that test by itself, so corroborate the highlight on *both* margins.
    y = row['center'][1]
    strip = cv2.cvtColor(frame.img[y-85:y-50], cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(strip, (8, 150, 200), (22, 255, 255))
    sides = [cv2.countNonZero(orange[:, start:start+35]) for start in (15, 670)]
    return row if min(sides) >= 30 and sum(sides) >= 200 else None


def _fresh(rt, frame, deadline):
    if rt.clock() >= deadline:
        raise _Blocked('借卡检查超时，已停止。')
    if rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3:
        raise _Blocked('借卡画面已变化或失效，已停止。')


def _list_frame(rt, deadline):
    end = min(deadline, rt.clock() + _LOAD_SECONDS)
    while rt.clock() < end:
        frame = _shot(rt)
        view = _read(frame)
        if view is not None:
            _fresh(rt, frame, end)
            return frame, view
        rt.sleep(_WAIT)
    raise _Blocked('未能确认租借列表及下方操作栏。' + _MANUAL)


def _tap(rt, frame, view, point, deadline, validate):
    def current(latest):
        actual = view if latest is frame else _read(latest)
        _fresh(rt, latest, deadline)
        return actual is not None and validate(latest, actual)

    _fresh(rt, frame, deadline)
    _dispatch_once(rt, point, current, lambda: rt.device.tap(*point))


def _confirm(rt, request, prior, art, deadline):
    end = min(deadline, rt.clock() + _LOAD_SECONDS)
    previous = None
    while rt.clock() < end:
        rt.sleep(_WAIT)
        frame = _shot(rt)
        view = _read(frame)
        row = _selected(frame, view, request) if view and view.enabled and view.button else None
        if not _same(frame, row, prior, art, position=False):
            previous = None
            continue
        if previous and previous[0] == view.button and _same(frame, row, previous[1], art):
            def check(latest, actual):
                return (actual.enabled and actual.button == view.button
                        and _same(latest, _selected(latest, actual, request), row, art))

            receipt = {k: row['card'][k] for k in _SAFE_FIELDS if k in row['card']}
            receipt['name'] = request.name
            _tap(rt, frame, view, view.button, end, check)
            return receipt
        previous = view.button, row
    raise _Blocked('未确认唯一高亮的指定支援卡和可用的「決定」，未提交。' + _MANUAL)


def _choose(rt, request, frame, first, deadline, log):
    art = _art(frame, first)
    rt.sleep(_WAIT)
    second, view = _list_frame(rt, deadline)
    row = _target(view, request)
    if not _same(second, row, first, art):
        raise _Blocked('指定支援卡已移动或读数不一致，未选卡。' + _MANUAL)
    if log is not None:
        log(dict(event='hif_rental', state='selecting', support_id=request.support_id, level=row['card']['level'],
                 message='找到指定支援卡，正在核对选中状态。'))
    if not row['selected'] and not first['selected']:
        def check(latest, actual):
            target = _target(actual, request)
            return (_same(latest, target, row, art) and not target['selected']
                    and sum(bool(other.get('selected')) for other in actual.rows) <= 1)

        _tap(rt, second, view, tuple(row['center']), deadline, check)
    return _confirm(rt, request, row, art, deadline)


def _scan(rt, request, log):
    deadline = rt.clock() + _TOTAL_SECONDS
    if log is not None:
        log(dict(event='hif_rental', state='searching', support_id=request.support_id,
                 message='正在租借列表查找指定支援卡，不会改借其他卡。'))
    frame, view = _list_frame(rt, deadline)
    # The 1/2 display in this UI can refer to the upper detail pane. Never
    # treat unverified arrows, refresh, filter or cancel as list navigation.
    # Look at the current screen first, then scan towards both ends.
    for start, stop in ((740, 960), (960, 740)):
        still = 0
        for index in range(_MAX_SWIPES + 1):
            row = _target(view, request)
            if row:
                return _choose(rt, request, frame, row, deadline, log)
            if still >= 2 or index == _MAX_SWIPES:
                break
            sequence = rt.raw_device.sequence
            rt.checkpoint()
            if rt.raw_device.sequence != sequence:
                raise _Blocked('滑动前画面已变化，未继续操作。')
            _fresh(rt, frame, deadline)
            rt.device.swipe(360, start, 360, stop, duration=.8)
            rt.sleep(1.2)
            fresh, view = _list_frame(rt, deadline)
            # Only inspect movement in the illustration column. Never log
            # or match against player identifiers or comments.
            delta = cv2.absdiff(frame.img[555:990, 44:255], fresh.img[555:990, 44:255])
            still = still + 1 if delta.mean() < 2 else 0
            frame = fresh
    raise _Blocked('当前可见租借列表中没有符合条件的指定支援卡，未改借其他卡。' + _MANUAL)


def pick_exact(rt, request, *, log=None):
    """Return the verified selected tile after exactly one decision dispatch.

    The caller must separately verify the resulting Step 2 rental slot before
    advancing. A failure never replays the selection or the confirmation.
    """
    blocked = hiro_module('runtime.loop').ResumeBlocked
    try:
        return _scan(rt, request, log)
    except _Blocked as error:
        raise blocked('HIF 借卡：' + str(error)) from None
    except Exception:
        raise blocked('HIF 借卡：画面、输入或识别状态已改变，已停止，不重试。' + _MANUAL) from None
