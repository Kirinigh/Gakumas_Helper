"""Exact, bounded scans in the H.I.F. support rental list. No player-name fallback."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

from .hif_preselect import _shot, _dispatch_once

_BUTTON_REGION = (373, 1100, 259, 118)
_LOAD_SECONDS = 8.
_SETTLE_SECONDS = 14.
_MAX_REALIGN = 3
_TOTAL_SECONDS = 150.
_MAX_SWIPES = 18  # per direction, matching the size of Hiro's rental list
_WAIT = .3
_MANUAL = '可改用「游戏内手选」。'
_SAFE_FIELDS = ('support_card_id', 'level', 'breaks', 'attr', 'attr_icon', 'type', 'rarity', 'score', 'margin')


class _Blocked(Exception):
    """Only fixed messages, never raw OCR or device errors."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class _Realign(Exception):
    """Raised only by the final guard before *any* native dispatch."""


class _Trace:
    """Record changes of evidence without any account, comment, image or OCR content."""

    def __init__(self, rt, log):
        self.rt, self.log = rt, log
        self.last = None
        self.swipes = 0

    def __call__(self, phase, evidence):
        key = phase, evidence
        if self.log is not None and self.last != key:
            self.log(dict(event='hif_rental_view', phase=phase, evidence=evidence,
                          frame=self.rt.raw_device.sequence, swipes=self.swipes))
        self.last = key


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


def _read(frame, request=None):
    """Use only a current, unoccluded list, with independent evidence for the button."""
    from agent.production.vision import ui_templates as ui
    from agent.production.vision import support_screens as screens

    if frame.img.shape != (1280, 720, 3) or frame.img.dtype != np.uint8:
        raise _Blocked('bad_frame', '借卡窗口尺寸或画面异常，已停止。')
    if frame.has_dialog:
        raise _Blocked('dialog', '借卡时出现弹窗，未自动确认。')
    controls = _controls(frame)
    if controls is None:
        return None
    boxes, (x, y) = controls
    view = screens.read_rental_list(frame.img, boxes)
    if not view or not view.get('rows'):
        return None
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
        row = dict(center=tuple(entry['center']), covered=entry.get('covered'),
                   selected=entry.get('selected'), card=tile)
        if getattr(request, 'cards', None) and _visible(row):
            from .hif_rental import _reliable

            # Supplement weak evidence only at the current observed PLv anchor.
            # Never reinterpret another card or raise an explicitly low level.
            if (tile.get('support_card_id') in (None, request.support_id)
                    and (tile.get('level') is None or tile['level'] >= request.min_level)
                    and (not _reliable(tile) or tile.get('level') is None)):
                from .hif_rental import refine_tile

                corrected = refine_tile(frame.img, tile.copy(), 44, row['center'][1] - 30, request.cards)
                if corrected and (tile.get('level') is None or corrected.get('level') == tile['level']):
                    row['card'] = corrected
        rows.append(row)
    return _List(tuple(rows), tuple(match.rect.center), ui.primary_button_enabled(frame.img, match) is True)


def _visible(row):
    card = row.get('card')
    if row.get('covered') is not False or not card or type(row.get('selected')) is not bool:
        return False
    x, y = row['center']
    left, top, w, h = card['rect']
    if not (x == 360 and 585 <= y <= 902 and top >= 555 and top + h <= 990):
        return False
    if card.get('art_recovered') is True:
        return (w in (205, 211, 217) and h == round(w * 118 / 211)
                and abs(left - 44) <= 12 and abs(top - (y - 30)) <= 18)
    return (w, h) == (211, 118) and abs(left - 44) <= 8 and abs(top - (y - 30)) <= 8


def _target(view, request, previous=None):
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
        distance = abs(row['center'][1] - previous['center'][1]) if previous else row['center'][1]
        return (card['level'], card.get('breaks') if card.get('breaks') is not None else -1,
                row['selected'], -distance)

    best = max(eligible, key=rank)
    if any(other is not best and abs(other['center'][1] - best['center'][1]) < 100 for other in view.rows):
        raise _Blocked('overlap', '候选卡位置重叠，无法确认借卡行。')
    return best


def _art(frame, row):
    # The matcher's best fit jumps within +/-8 px even on a stationary card.
    # The actual list, unlike a formation tile, is anchored to the PLv label.
    # Always use the current label, never the old card rectangle or tap point.
    top = row['center'][1] - 30
    crop = frame.img[top+5:top+54, 52:245]
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 18), interpolation=cv2.INTER_AREA)


def _difference(frame, row, prior, art, *, position=True):
    if not row:
        return 'unreadable'
    if row['card']['support_card_id'] != prior['card']['support_card_id']:
        return 'different_card'
    if row['card']['level'] != prior['card']['level']:
        return 'level_changed'
    a, b = row['card'].get('breaks'), prior['card'].get('breaks')
    if a is not None and b is not None and a != b:
        return 'rank_changed'
    if a is None and b is not None:
        return 'rank_unreadable'
    if position and any(abs(a-b) > 3 for a, b in zip(row['center'], prior['center'], strict=True)):
        return 'moving'
    # Check that the illustration and its local geometry still agree. The row's
    # name comes from the same index as its ID, not a second OCR observation.
    crop, reference = _art(frame, row), art[2:-2, 2:-2]
    # Constant templates give CCOEFF_NORMED=1 even for unrelated artwork.
    if (crop.std() < 5 or reference.std() < 5
            or not cv2.matchTemplate(crop, reference, cv2.TM_CCOEFF_NORMED).max() >= .85):
        return 'art_changed'
    return None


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
        raise _Blocked('timeout', '借卡检查超时，已停止。')
    if rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3:
        raise _Blocked('stale', '借卡画面已变化或失效，已停止。')


def _list_frame(rt, request, deadline, trace):
    end = min(deadline, rt.clock() + _LOAD_SECONDS)
    while rt.clock() < end:
        frame = _shot(rt)
        view = _read(frame, request)
        if view is not None:
            _fresh(rt, frame, end)
            return frame, view
        trace('scan', 'waiting_controls')
        rt.sleep(_WAIT)
    raise _Blocked('controls_not_found', '未能确认租借列表及下方操作栏。' + _MANUAL)


def _candidate(view, request, previous=None):
    if view is None:
        return None, 'waiting_controls'
    try:
        row = _target(view, request, previous)
    except _Blocked as error:  # overlapping OCR anchors must settle before any gesture
        if error.code != 'overlap':
            raise
        return None, 'overlap'
    if row is not None:
        return row, None
    for other in view.rows:
        card = other.get('card') or {}
        if card.get('support_card_id') == request.support_id:
            if not _visible(other):
                return None, 'partial'
            if card.get('level') is None:
                return None, 'missing_level'
            return None, 'ineligible'
    return None, 'not_visible'


def _marked(frame, view, request):
    if not view:
        return None, 'waiting_controls'
    if not view.enabled:
        return None, 'button_disabled'
    marked = [r for r in view.rows if r.get('selected')]
    if len(marked) != 1:
        return None, 'multiple_highlights' if marked else 'no_highlight'
    tile = marked[0].get('card') or {}
    if not _visible(marked[0]) or not tile.get('support_card_id'):
        return None, 'partial'
    if tile['support_card_id'] != request.support_id:
        return None, 'different_card'
    if tile.get('level') is None:
        return None, 'missing_level'
    row = _selected(frame, view, request)
    return (row, None) if row else (None, 'unverified_highlight')


def _tap(rt, request, frame, view, point, deadline, phase, trace, validate):
    """Only the pre-dispatch evidence check can request another observation."""
    def current(latest):
        actual = view if latest is frame else _read(latest, request)
        _fresh(rt, latest, deadline)
        reason = validate(latest, actual)
        if reason is None:
            trace(phase, 'authorized')
            return True
        trace(phase, reason)
        if latest is not frame and reason in ('moving', 'missing_level', 'waiting_controls', 'partial', 'rank_unreadable'):
            # _dispatch_once has not called the physical device. No SDK error
            # or ambiguous post-click result can ever reach this retry path.
            raise _Realign
        raise _Blocked('guard_changed', '派发前借卡目标或选中状态发生变化，未继续点击。' + _MANUAL)

    _fresh(rt, frame, deadline)
    _dispatch_once(rt, point, current, lambda: rt.device.tap(*point))


def _confirm(rt, request, prior, art, deadline, trace):
    end = min(deadline, rt.clock() + _LOAD_SECONDS)
    previous = None
    realigns = 0
    while rt.clock() < end:
        rt.sleep(_WAIT)
        frame = _shot(rt)
        view = _read(frame, request)
        row, reason = _marked(frame, view, request)
        reason = reason or _difference(frame, row, prior, art, position=False)
        if reason:
            trace('highlight', reason)
            previous = None
            continue
        if previous and previous[0] == view.button and not _difference(frame, row, previous[1], art):
            def check(latest, actual):
                target, issue = _marked(latest, actual, request)
                if issue:
                    return issue
                if actual.button != view.button:
                    return 'button_changed'
                return (_difference(latest, target, prior, art, position=False)
                        or _difference(latest, target, row, art))

            receipt = {k: row['card'][k] for k in _SAFE_FIELDS if k in row['card']}
            receipt['name'] = request.name
            try:
                _tap(rt, request, frame, view, view.button, end, 'confirm_guard', trace, check)
            except _Realign:
                realigns += 1
                if realigns >= _MAX_REALIGN:
                    break
                previous = None
                continue
            trace('confirm', 'dispatched')
            return receipt
        trace('highlight', 'observed' if previous is None else 'relocating')
        previous = view.button, row
    raise _Blocked('unconfirmed_selection', '未确认唯一高亮的指定支援卡和可用的「決定」，未提交。' + _MANUAL)


def _activate(rt, request, frame, view, row, art, deadline, trace):
    if row['selected']:
        trace('row', 'already_marked')
        return

    def check(latest, actual):
        target, error = _candidate(actual, request, row)
        if error:
            return error
        if target['selected'] or sum(other['selected'] is True for other in actual.rows) > 1:
            return 'highlight_changed'
        return _difference(latest, target, row, art)

    _tap(rt, request, frame, view, tuple(row['center']), deadline, 'row_guard', trace, check)
    trace('row', 'dispatched')


def _choose(rt, request, frame, view, deadline, trace):
    """Wait out inertia and require two new, coherent observations before tapping.

    A disappearing candidate is not a click receipt. With the list still
    positively identified, scanning may resume at its *new* position.
    """
    end = min(deadline, rt.clock() + _SETTLE_SECONDS)
    previous = art = None
    seen = False
    misses = realigns = 0
    while rt.clock() < end:
        row, issue = _candidate(view, request, previous)
        if row is None:
            trace('candidate', issue)
            previous = art = None
            if issue in ('waiting_controls', 'overlap'):
                misses = 0
            else:
                misses += 1
                limit = 5 if seen else (3 if issue == 'missing_level' else 1)
                if misses >= limit:
                    _fresh(rt, frame, end)
                    return frame, view, None
        else:
            seen = True
            misses = 0
            reason = _difference(frame, row, previous, art) if previous else 'observed'
            if not reason and previous['selected'] != row['selected']:
                reason = 'highlight_changed'
            if not reason and sum(r['selected'] is True for r in view.rows) > 1:
                reason = 'multiple_highlights'
            art = _art(frame, row)
            if reason:
                trace('candidate', reason)
                previous = row
            else:
                try:
                    _activate(rt, request, frame, view, row, art, end, trace)
                except _Realign:
                    realigns += 1
                    if realigns >= _MAX_REALIGN:
                        break
                    previous = art = None
                else:
                    if trace.log is not None:
                        trace.log(dict(event='hif_rental', state='selecting', support_id=request.support_id,
                                       level=row['card']['level'], message='找到指定支援卡，正在核对选中状态。'))
                    return frame, view, _confirm(rt, request, row, art, deadline, trace)
        rt.sleep(_WAIT)
        frame = _shot(rt)
        view = _read(frame, request)
        _fresh(rt, frame, end)
    raise _Blocked('unstable_candidate', '指定借卡在等待期间未稳定，未选卡。' + _MANUAL)


def _scan(rt, request, trace):
    deadline = rt.clock() + _TOTAL_SECONDS
    if trace.log is not None:
        trace.log(dict(event='hif_rental', state='searching', support_id=request.support_id,
                       message='正在租借列表查找指定支援卡，不会改借其他卡。'))
    frame, view = _list_frame(rt, request, deadline, trace)
    # 1/2 can refer to the upper detail pane, so never touch those arrows,
    # refresh, filter or cancel. Only search the visible list in both directions.
    for start, stop in ((740, 960), (960, 740)):
        still = 0
        for index in range(_MAX_SWIPES + 1):
            frame, view, receipt = _choose(rt, request, frame, view, deadline, trace)
            if receipt is not None:
                return receipt
            if still >= 2 or index == _MAX_SWIPES:
                break
            sequence = rt.raw_device.sequence
            rt.checkpoint()
            if rt.raw_device.sequence != sequence:
                raise _Blocked('swipe_changed', '滑动前画面已变化，未继续操作。')
            _fresh(rt, frame, deadline)
            rt.device.swipe(360, start, 360, stop, duration=.8)
            trace.swipes += 1
            trace('scan', 'toward_top' if stop > start else 'toward_bottom')
            rt.sleep(1.2)
            fresh, view = _list_frame(rt, request, deadline, trace)
            delta = cv2.absdiff(frame.img[555:990, 44:255], fresh.img[555:990, 44:255])
            still = still + 1 if delta.mean() < 2 else 0
            frame = fresh
    raise _Blocked('not_found', '当前可见租借列表中没有符合条件的指定支援卡，未改借其他卡。' + _MANUAL)


def pick_exact(rt, request, *, log=None):
    """Return a verified tile after one decision. Step 2 still needs an independent receipt."""
    from agent.production.runtime import loop as runtime_loop

    blocked = runtime_loop.ResumeBlocked
    trace = _Trace(rt, log)
    try:
        return _scan(rt, request, trace)
    except _Blocked as error:
        code, message = error.code, str(error)
    except Exception:
        code = 'observation_or_dispatch_failed'
        message = '画面、输入或识别状态已改变，已停止，不重试。' + _MANUAL
    try:
        trace('stopped', code)
    except Exception:
        pass  # A failed diagnostic sink cannot turn a failed command into a retry.
    raise blocked('HIF 借卡：' + message) from None
