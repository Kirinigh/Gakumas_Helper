"""编成回忆选择页的网格、详情读取和可续读扫描。设备操作只走调用方。

位置、时序和库存字段参考 matto49/hiro-gakumas-hero df0d2ae9
produce/memory_picker.py（上游 AGPL-3.0-or-later，此文件含 KAA 派生逻辑，GPL-3.0）。
"""

from __future__ import annotations

import re
import json
import time
import hashlib
import logging
from difflib import SequenceMatcher
from pathlib import Path
from contextlib import suppress

import cv2
import numpy as np

from .ops import dispatch, roi_diff

logger = logging.getLogger(__name__)
COL_X = (140, 360, 580)
GRID_X, GRID_Y = (35, 687), (560, 1040)
CELL_W, CELL_MATCH_MAX = 210, 14
ROW_H, ROW_PITCH, ROW_BOTTOM_MAX = (108, 128), 137.5, 995
SWIPE_FROM, SWIPE_DURATION, SWIPE_HOLD = 1000, 1., .4
SCROLL_STEP_MAX, SCROLL_TOP_TARGET = int(3 * ROW_PITCH), 585
TOP_MAX_SWIPES, SCAN_BACKTRACK = 240, 6
DETAIL_ROI, DETAIL_OCR_BOTTOM = (40, 170, 640, 340), 560
PAGE_PREV, PAGE_NEXT = (230, 530), (485, 530)
DETAIL_BACK, CANCEL_TAP = (85, 1213), (211, 1162)
PICKER_BAR_TOP, CLOSED_CONFIRM, CLOSED_RECHECK_S = 980, 3, .5
OFFER_MAX_AGE, TAP_TIMEOUT = 1.5, 3.
PROGRESS_EVERY, STOP_AFTER_KNOWN = 1, 3
_LABELS = {'開始時': 'start', '中間試験': 'mid', 'オーディション後': 'mid'}
_STATS = {'Vo': 190, 'Da': 326, 'Vi': 468, 'hp': 630}
_DISABLED = re.compile(r'^[発免癸]動不[可回司]')


class LeftPicker(RuntimeError):
    """滑动打开详情，无法回到选择页。调用方不能再按选择页坐标收尾。"""


class PickerClosed(RuntimeError):
    """选中时页面消失，可能已提交编成。"""


def _left_picker(picker, msg):
    picker.left_picker = True
    return LeftPicker(msg)


def picker_open(boxes):
    from .ops import find_text

    return all(find_text(boxes, text) is not None for text in ('キャンセル', '決定', '成詳'))


def detail_open(boxes):
    from .ops import find_text

    return find_text(boxes, ('プロデュース振り返り', 'プロデュース履歴')) is not None and not picker_open(boxes)


def back_to_picker(picker, img):
    if not detail_open(picker.ocr(img)):
        return img
    for _ in range(2):
        dispatch(picker.click, DETAIL_BACK)
        picker.sleep(1.2)
        frame = picker.shoot()
        if picker_open(picker.ocr(frame)):
            return frame
    return None


def _recover(picker, frame):
    recovered = back_to_picker(picker, frame)
    if recovered is None:
        raise _left_picker(picker, '滑动时进入回忆详情页，退不回选择页，停止扫描')
    return recovered


def _foreground(strip):
    """探测每列中间，角标不参与行分割。低饱和度的锁定卡也可能有深色内容。"""
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    ink = (hsv[..., 1] >= 30) | (hsv[..., 2] <= 180)
    return np.any([ink[:, x - 60:x + 60].mean(axis=1) >= .10 for x in COL_X], axis=0)


def grid_rows(img):
    top, bottom = GRID_Y
    ys = np.flatnonzero(_foreground(img[top:bottom])) + top
    if not len(ys):
        return []
    # 卡面内部不足八像素的白线不切行。
    runs = np.split(ys, np.flatnonzero(np.diff(ys) > 8) + 1)
    limits = ((int(run[0]), int(run[-1]) + 1) for run in runs)
    return [(a, b) for a, b in limits if a > top and b <= ROW_BOTTOM_MAX and ROW_H[0] <= b - a <= ROW_H[1]]


def cell_thumb(img, cell):
    x, y, w, h = cell['rect']
    art = img[y + 8:y + h - 8, x + 8:x + w - 8]
    return cv2.resize(cv2.cvtColor(art, cv2.COLOR_BGR2GRAY), (48, 24)).astype(np.float32)


def _tiles(img):
    for row, (top, bottom) in enumerate(grid_rows(img)):
        for col, x in enumerate(COL_X):
            left = x - CELL_W // 2
            tile = img[top:bottom, left:left + CELL_W]
            if cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)[..., 1].mean() < 15:
                continue
            cell = dict(row=row, col=col, rect=[left, top, CELL_W, bottom - top], center=[x, (top + bottom) // 2])
            thumb = cell_thumb(img, cell)
            # 既有库存 thumb 是量化缩略图短标记，仅用于比较相邻读数。
            cell['hash'] = hashlib.md5((thumb.astype(np.uint8) // 16).tobytes(), usedforsecurity=False).hexdigest()[:12]
            yield cell, thumb


def grid_cells(img):
    return [cell for cell, _ in _tiles(img)]


def page_rows(img):
    rows = {}
    for cell, thumb in _tiles(img):
        rows.setdefault(cell['row'], []).append(dict(cell, thumb=thumb))
    return list(rows.values())


def cell_selected(img, cell):
    x, y, w, h = cell['rect']
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (8, 141, 201), (24, 255, 255))
    # 仅累计四个角外侧横臂和竖臂，避免把橙色卡面认成已选中。
    count = 0
    for left, right in ((x, x + 40), (x + w - 40, x + w)):
        for start in (y - 14, y + h + 2):
            count += np.count_nonzero(orange[max(0, start):max(0, start + 12), left:right])
    for top, bottom in ((y, y + 40), (y + h - 40, y + h)):
        for start in (x - 14, x + w + 2):
            count += np.count_nonzero(orange[top:bottom, max(0, start):max(0, start + 12)])
    return bool(count >= 800)


def list_ended(img):
    rows = grid_rows(img)
    if not rows:
        return False
    start = rows[-1][1] + 8
    return start + 60 <= ROW_BOTTOM_MAX and not _foreground(img[start:start + 60]).any()


def _labels(boxes):
    for text, _, (left, top, right, bottom) in boxes:
        yield (top + bottom) // 2, (left + right) // 2, left, top, bottom, text


def detail_page(boxes):
    for y, x, *_, text in _labels(boxes):
        if 480 <= y <= 580 and (hit := re.fullmatch(r'([12])([/1lI|]?)2', text.replace(' ', ''))):
            if hit[2] or 280 <= x <= 440:
                return int(hit[1])
    return None


def read_stats(boxes):
    stats = {}
    for key, center in _STATS.items():
        text = next((t for y, x, *_, t in _labels(boxes) if 55 <= y <= 90 and abs(center - x) <= 45), '')
        hit = re.match(r'\d+', text.replace(' ', ''))
        stats[key] = int(hit[0]) if hit else None
    return stats


def stats_with_fallback(img, boxes, ocr):
    stats = read_stats(boxes)
    if img is not None and None in stats.values():
        stats.update({k: value for k, value in read_stats(ocr(img)).items() if stats[k] is None})
    return stats


def fuzzy_card(text):
    from agent.production.vision.deck import card_from_name, _cards_by_full_name

    name = text.replace('＋', '+').replace(' ', '').strip()
    if len(name.rstrip('+')) < 3:
        return None
    best, second, hit = 0., 0., None
    for candidate in _cards_by_full_name():
        score = SequenceMatcher(None, name, candidate).ratio()
        if score > best:
            best, second, hit = score, best, candidate
        else:
            second = max(second, score)
    return card_from_name(hit) if best >= .80 and best - second >= .05 else None


def _card_names(name):
    yield name
    for old, new in ('ヘへ', '宜宣', 'ー一', '一ー', 'へヘ'):
        if old in name:
            yield name.replace(old, new)


def read_card_page(boxes):
    from agent.production.vision.deck import card_from_name

    lines = sorted(_labels(boxes), key=lambda line: (line[0], line[2]))
    timing_text = next((t for y, *_, t in lines if 180 <= y <= 215 and '獲得' in t and '獲得可能' not in t), None)
    timing = next((v for k, v in _LABELS.items() if k in (timing_text or '')), None)
    names = [t for y, *_, t in lines if 222 <= y <= 260]
    card = next((c for title in names for text in _card_names(title) if (c := card_from_name(text))), None)
    if not card and names:
        card = fuzzy_card(names[0])
    return dict(timing=timing, timing_text=timing_text, card_text=names[0] if names else None, card=card,
                effect=[t for y, *_, t in lines if 270 <= y <= 510])


def read_ability_page(boxes):
    lines = sorted((x // 360, y, top, bottom, t.replace(' ', '')) for y, x, _, top, bottom, t in _labels(boxes)
                   if 0 <= x < 720 and 120 <= y <= 515 and t != '獲得可能スキルカード')
    groups, prev_col, edge = [], None, 0
    for col, _, top, bottom, text in lines:
        if col != prev_col or top - edge > 22:
            groups.append(dict(text='', disabled=False))
        clean, removed = _DISABLED.subn('', text)
        groups[-1]['text'] += clean
        groups[-1]['disabled'] |= bool(removed)
        prev_col, edge = col, bottom
    return [row for row in groups if row['text']]


def _parse_detail(ocr, front, reverse):
    img, labels = front
    return dict(stats=stats_with_fallback(img, labels, ocr), **read_card_page(labels), abilities=read_ability_page(reverse[1]))


def _identity(entry):
    card = entry.get('card') or {}
    return [card.get('card_id') or entry.get('card_text'), card.get('upgrade'), entry.get('timing')]


def entry_key(e):
    stats = e.get('stats') or {}
    return json.dumps([*_identity(e), *(stats.get(s) for s in _STATS), e.get('abilities')], ensure_ascii=False)


def content_key(e):
    return json.dumps([*_identity(e), e.get('abilities')], ensure_ascii=False)


class Picker:
    """同一编成会话。选格只派发一次，之后等详情或选框变化。"""

    def __init__(self, shoot, click, swipe, *, ocr=None, clock=time.monotonic, sleep=None, calib_dir=None, observe_memory=None):
        from agent.production.devices import active

        from .ops import ocr_boxes

        self.shoot, self.click, self.swipe = shoot, click, swipe
        self.ocr, self.clock, self.sleep = ocr or ocr_boxes, clock, sleep or active.sleep
        self.calib_dir, self._n = calib_dir, 0
        self.observe_memory = observe_memory
        self.left_picker = self.formation_may_have_changed = False
        self._page = self._selected_img = self._offered = self._bar = None

    def snap(self, img, tag):
        if self.calib_dir is not None:
            self._n += 1
            self.calib_dir.mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                (self.calib_dir / f'{self._n:04d}-{tag}.jpg').write_bytes(data)

    def ensure_open(self, boxes=None, img=None):
        """同一底栏可复用最近一次文字校验，黑帧不写入缓存。"""
        for attempt in range(CLOSED_CONFIRM + 1):
            if attempt:
                self.sleep(CLOSED_RECHECK_S)
                boxes, img = None, None
            if boxes is None:
                frame = self.shoot() if img is None else img
                cropped = getattr(frame, 'shape', (0,))[0] > PICKER_BAR_TOP
                bar = frame[PICKER_BAR_TOP:] if cropped else frame
                if cropped and self._bar is not None:
                    old, labels = self._bar
                    if old.shape == bar.shape and cv2.absdiff(old, bar).mean() < 2:
                        return labels
                boxes = self.ocr(bar)
                if picker_open(boxes):
                    self._bar = (bar.copy(), boxes) if cropped and bar.std() >= 5 else None
                    return boxes
            elif picker_open(boxes):
                return boxes
            self._bar = None
        raise PickerClosed('回忆选择页不见了，编成可能被改了')

    def _wait_change(self, before, roi, timeout=TAP_TIMEOUT):
        end = self.clock() + timeout
        while True:
            frame = self.shoot()
            if roi_diff(before, frame, roi) > 6:
                self.sleep(.3)
                return True, self.shoot()
            if self.clock() >= end:
                return False, frame
            self.sleep(.15)

    def _wait_select(self, before, cell, timeout=TAP_TIMEOUT):
        if not cell.get('rect'):
            changed, img = self._wait_change(before, DETAIL_ROI, timeout)
            return changed, changed, img
        end = self.clock() + timeout
        while True:
            img = self.shoot()
            if roi_diff(before, img, DETAIL_ROI) > 6:
                self.sleep(.3)
                return True, True, self.shoot()
            if cell_selected(img, cell):
                self.sleep(.35)
                settled = self.shoot()
                if roi_diff(before, settled, DETAIL_ROI) <= 6 and roi_diff(img, settled, DETAIL_ROI) > 1.5:
                    self.sleep(.25)
                    settled = self.shoot()
                return True, roi_diff(before, settled, DETAIL_ROI) > 6, settled
            if self.clock() >= end:
                return False, False, img
            self.sleep(.15)

    def offer_frame(self, img):
        self._offered = (self.clock(), img) if img is not None else None

    def select_checked(self, cell):
        from .scan_pipeline import enabled

        offered, self._offered = self._offered, None
        before = offered[1] if offered and self.clock() - offered[0] <= OFFER_MAX_AGE else self.shoot()
        self.ensure_open(img=before)
        if cell.get('rect') and cell_selected(before, cell):
            self._selected_img = before
            return True, before
        dispatch(self.click, cell['center'])
        # 详情不变时仅延长观察。重按同一格会触发「決定」。
        target = cell if enabled() else {}
        confirmed, changed, img = self._wait_select(before, target)
        if not confirmed:
            self.sleep(.8)
            _, changed, img = self._wait_select(before, target)
        self._selected_img = img
        return changed, img

    def select(self, cell):
        return self.select_checked(cell)[1]

    def _detail_ocr(self, img):
        return self.ocr(img[:DETAIL_OCR_BOTTOM])

    def to_page(self, page, *, img=None, boxes=None):
        if img is None:
            img = self.shoot()
        if boxes is None:
            boxes = self._detail_ocr(img)
        for _ in range(3):
            current = detail_page(boxes)
            if current == page:
                break
            if current is None:
                self.sleep(.4)
                img = self.shoot()
            else:
                self.ensure_open(img=img)
                dispatch(self.click, PAGE_NEXT if page == 2 else PAGE_PREV)
                _, img = self._wait_change(img, DETAIL_ROI)
            boxes = self._detail_ocr(img)
        self._page = detail_page(boxes)
        return img, boxes

    def read_selected(self):
        """按当前停留的详情页先读，复用翻页前的已读帧。额外观察只取这两帧。"""
        start = 2 if self._page == 2 else 1
        img, self._selected_img = self._selected_img, None
        boxes, pages = None, {}
        for number in (start, 3 - start):
            reuse = img is not None and type(self).to_page is Picker.to_page
            img, boxes = self.to_page(number, img=img, boxes=boxes) if reuse else self.to_page(number)
            pages[number] = img, boxes
        self.ensure_open(img=img)
        item = _parse_detail(self.ocr, pages[1], pages[2])
        if self.observe_memory:
            self.observe_memory(item, *pages[1], *pages[2])
        return item

    def scroll(self, rows=2, *, px=None, x=360, y_from=None):
        self._offered = self._selected_img = None
        distance = int(px if px is not None else rows * ROW_PITCH)
        start = y_from if y_from is not None else SWIPE_FROM if distance > 0 else GRID_Y[0] + 40
        while distance:
            step = max(-SCROLL_STEP_MAX, min(distance, SCROLL_STEP_MAX))
            self.swipe(x, start, x, start - step)
            self.sleep(.8)
            distance -= step
        return self.shoot()

    def cancel(self):
        from .ops import find_text

        frame = self.shoot()
        labels = self.ocr(frame)
        if detail_open(labels):
            frame = back_to_picker(self, frame)
            if frame is None:
                return False
            labels = self.ocr(frame)
        pos = find_text(labels, 'キャンセル', region=(0, 1080, 720, 1280))
        dispatch(self.click, pos or CANCEL_TAP)
        self.sleep(1.)
        return not picker_open(self.ocr(self.shoot()))


def same_row(a, b):
    return len(a) == len(b) and all(np.abs(x['thumb'] - y['thumb']).mean() <= CELL_MATCH_MAX for x, y in zip(a, b))


def align(prev, cur):
    """在新页中定位上一页末行，并验证能看到的全部重叠行。"""
    if prev:
        for end in range(len(cur), 0, -1):
            n = min(end, len(prev))
            if all(map(same_row, prev[-n:], cur[end - n:end])):
                return end - 1
    return None


def row_overlap(prev, cur):
    for n in range(min(len(prev), len(cur)), 0, -1):
        if all(map(same_row, prev[-n:], cur[:n])):
            return n
    return 0


def grid_still(a, b):
    from .scan_pipeline import enabled

    if roi_diff(a, b, (GRID_X[0], GRID_Y[0], GRID_X[1] - GRID_X[0], GRID_Y[1] - GRID_Y[0])) < 2:
        return True
    if not enabled():
        return False
    old, new = page_rows(a), page_rows(b)
    return bool(old) and len(old) == len(new) and all(
        abs(x[0]['rect'][1] - y[0]['rect'][1]) <= 2 and same_row(x, y) for x, y in zip(old, new))


def page_scroll_px(rows):
    target = rows[-1][0]['rect'][1] - SCROLL_TOP_TARGET if len(rows) > 1 else 0
    return max(int(ROW_PITCH), target)


def scroll_moved(picker, before, px):
    for origin in (None, (150, 940), (570, 940), (360, 880)):
        img = picker.scroll(px=px, x=origin[0], y_from=origin[1]) if origin else picker.scroll(px=px)
        if not grid_still(before, img):
            return True, img
    return False, img


def ran_out(prev, cur):
    return not cur and bool(prev) and (len(prev) < 3 or len(prev[-1]) < len(COL_X))


def _flag(picker, name, value):
    with suppress(AttributeError):
        setattr(picker, name, value)


def to_top(picker, max_swipes=None):
    _flag(picker, 'top_unsure', False)
    img, stable = picker.shoot(), 0
    limit = TOP_MAX_SWIPES if max_swipes is None else max_swipes
    notice = time.monotonic() + 10
    for n in range(1, limit + 1):
        previous, img = img, picker.scroll(-3)
        stable = stable + 1 if grid_still(previous, img) else 0
        if n % 4 == 0 or stable >= 2:
            recovered = _recover(picker, img)
            if recovered is not img:
                img, stable = recovered, 0
            elif stable >= 2:
                return img
        if time.monotonic() >= notice:
            logger.info('回忆列表正在返回顶部，已滑动 %d 次', n)
            notice = time.monotonic() + 10
    _flag(picker, 'top_unsure', True)
    return img


def _at_end(picker, inv, img, pages):
    picker.snap(img, f'page{pages:03d}-end')
    if picker_open(picker.ocr(img)):
        inv['complete'] = True
    else:
        inv.update(picker_closed=True, aborted=f'第 {pages} 页后列表滑不动，画面已离开回忆选择页')


def _walk(picker, img, limit, inv=None, pipeline=False):
    """写编成和扫库存共用同一行坐标。每次交出本页新增行，调用方读完后再拍照翻页。"""
    base = skip = 0
    scanning = inv is not None
    if not scanning:
        _flag(picker, 'iter_end', None)
    for index in range(limit):
        if scanning:
            picker.snap(img, f'page{index:03d}')
        page = page_rows(img)
        if scanning and not page:
            img = _recover(picker, img)
            page = page_rows(img)
        yield index, base + skip, page[skip:]
        before = picker.shoot()
        if pipeline:
            picker.ensure_open(img=before)
        prev = page_rows(before) or page
        if not scanning and not prev:
            return
        if scanning and prev and list_ended(before):
            _at_end(picker, inv, picker.shoot(), index + 1)
            return
        distance = page_scroll_px(prev) if prev else int(2 * ROW_PITCH)
        moved, img = scroll_moved(picker, before, distance)
        if not moved:
            if scanning:
                _at_end(picker, inv, img, index + 1)
            else:
                _flag(picker, 'iter_end', 'bottom')
            return
        if not prev:
            skip = 0
            continue
        cur = page_rows(img)
        if scanning and not cur:
            img = _recover(picker, img)
            cur = page_rows(img)
            if ran_out(prev, cur):
                moved, img = scroll_moved(picker, img, distance)
                cur = page_rows(img)
                if not moved and not cur:
                    _at_end(picker, inv, img, index + 1)
                    return
        first, overlap = img, align(prev, cur)
        if overlap is None and scanning:
            picker.snap(before, f'page{index:03d}-after-read')
            picker.snap(first, f'page{index + 1:03d}-nomatch')
        for _ in range(SCAN_BACKTRACK):
            if overlap is not None:
                break
            img = picker.scroll(-1)
            overlap = align(prev, page_rows(img))
        last = base + len(prev) - 1
        if overlap is None:
            if scanning:
                inv['gaps'].append(dict(after_row=last, page=index + 1))
                inv['aborted'] = f'第 {index + 1} 页和上一页对不上，停止扫描'
            else:
                _flag(picker, 'iter_end', 'drift')
                if callable(getattr(picker, 'snap', None)):
                    for frame, label in ((before, 'prev'), (first, 'first'), (img, 'after-back')):
                        picker.snap(frame, f'iter-row{last:04d}-{label}')
                if hasattr(picker, 'ocr'):
                    _recover(picker, img)
            return
        base, skip = last - overlap, overlap + 1
    if scanning:
        inv['aborted'] = f'翻了 {limit} 页还没到底，停止扫描'
    else:
        _flag(picker, 'iter_end', 'pages')


def iter_rows(picker, *, max_pages=600):
    for _, first, rows in _walk(picker, to_top(picker), max_pages):
        yield from enumerate(rows, first)


def mark_suspects(entries):
    previous, count = None, 0
    for record in sorted(entries, key=lambda e: e.get('slot', 0)):
        repeated = previous is not None and content_key(previous) == content_key(record)
        if not record.get('suspect'):
            if not (record.get('card') or {}).get('card_id'):
                record['suspect'] = 'card_unread'
            elif repeated and record.get('thumb') != previous.get('thumb'):
                record['suspect'] = 'same_as_prev'
            elif record.get('refreshed') is False and (previous is None or repeated):
                record['suspect'] = 'detail_not_refreshed'
        count += bool(record.get('suspect'))
        previous = record
    return count


def _resume_offset(entries, prior, row):
    """首行与断点行分别核对卡、强化和获取时机。属性缺读不参与求偏移。"""
    pairs = 0
    offset = None
    for entry in entries:
        cell = tuple(entry.get('cell') or ())
        if not cell or cell[0] != row or cell not in prior:
            continue
        old = prior[cell]
        if _identity(old) != _identity(entry):
            return None
        pairs += 1
        a, b = entry.get('stats') or {}, old.get('stats') or {}
        if all(isinstance(s.get(k), (int, float)) for s in (a, b) for k in _STATS):
            delta = {k: a[k] - b[k] for k in _STATS}
            if offset is not None and delta != offset:
                return None
            offset = delta
    return (offset or dict.fromkeys(_STATS, 0)) if pairs else None


def _read_cell(picker, cell, previous):
    changed, _ = picker.select_checked(cell)
    record = picker.read_selected()
    if previous and previous['thumb'] != cell['hash'] and content_key(previous) == content_key(record):
        picker.sleep(1.)
        record = picker.read_selected()
        if content_key(previous) == content_key(record):
            record['suspect'] = 'same_as_prev'
    return dict(record, refreshed=changed)


class _Batch:
    """每片独立保存进度。逐格停止条件、续读核对和整片并行识别互斥。"""

    def __init__(self, picker, known, stop_after_known, deadline, on_entry, resume):
        from .scan_pipeline import enabled

        self.picker, self.known, self.streak_limit = picker, known, stop_after_known
        self.deadline, self.on_entry = deadline, on_entry
        self.inv = dict(entries=[], gaps=[], scanned_at=None, complete=False, new=0)
        self.previous = self.current = self.reader = None
        self.streak = self.count = 0
        self.recalling = self.verified = False
        self.prior = {tuple(e['cell']): e for e in resume.get('entries') or () if e.get('cell')}
        self.resume = max(0, int(resume.get('row') or 0)) if self.prior else 0
        if self.resume:
            self.inv['resumed_from'] = self.resume
        elif enabled() and getattr(picker, 'native_memory', None) is None and known is None and deadline is None and on_entry is None:
            from .memory_scan_pipeline import MemoryReads

            self.reader = MemoryReads(picker)
            self.reader.queue.start()

    def row(self, page, index, cells):
        if 0 < index < self.resume:
            self.previous = None
            return
        for cell in cells:
            self.current = [index, cell['col']]
            meta = dict(page=page, slot=index * len(COL_X) + cell['col'], cell=self.current, thumb=cell['hash'])
            if self.reader:
                self.reader.capture(cell, meta)
                self.count += 1
                self.inv['new'] = self.count
                continue
            item = _read_cell(self.picker, cell, self.previous)
            item.update(meta)
            if self.known is not None:
                item['known'] = self.known.take(item)
                self.streak = self.streak + 1 if item['known'] else 0
            self.inv['new'] += not item.get('known')
            self.inv['entries'].append(item)
            self.previous = item
            self.count += 1
            if self.on_entry:
                self.on_entry(item)
            if self.known is not None and self.streak >= self.streak_limit:
                self.inv.update(complete=True, stopped='known')
                return
            if self.deadline is not None and self.picker.clock() >= self.deadline:
                self.inv['stopped'] = 'budget'
                return
        if self.resume and index in (0, self.resume):
            offset = _resume_offset(self.inv['entries'], self.prior, index)
            if offset is None or self.inv.get('resume_offset', offset) != offset:
                self.inv['stopped'] = 'resume_mismatch'
                return
            self.inv['resume_offset'] = offset
            self.verified = index == self.resume

    def finish(self):
        if self.reader:
            self.inv['entries'] = self.reader.records(drain=True)
            if self.inv['complete'] and mark_suspects(self.inv['entries']):
                self.recalling = True
                self.reader.recall(self.inv['entries'])
        if self.resume and self.inv['complete'] and not self.verified:
            self.inv.update(complete=False, stopped='resume_mismatch')

    def closed(self, error, page):
        # 先标记，再做可能失败的诊断/保存操作，禁止外层盲点取消或恢复筛选。
        self.picker.formation_may_have_changed = True
        self.inv.update(formation_may_have_changed=True, complete=False,
                        aborted=f'读取 {self.current} 时回忆选择页关闭，编成可能被改，请人工核对编成。{error}')
        if self.reader and not self.recalling:
            self.inv['entries'] = self.reader.records()
        self.picker.snap(self.picker.shoot(), f'page{page:03d}-picker-closed')
        logger.error(self.inv['aborted'])


def _save(out, inv):
    inv['scanned_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    out.write_text(json.dumps(inv, ensure_ascii=False, indent=1), encoding='utf-8')


def scan(picker, out: Path, *, max_pages=600, on_entry=None, known=None, stop_after_known=STOP_AFTER_KNOWN,
         deadline=None, close=True, label=None, resume=None, on_page=None):
    """只读当前选择页，逐页交付可恢复进度。分片调用方自行决定是否关闭。"""
    if not picker_open(picker.ocr(picker.shoot())):
        raise RuntimeError('不在回忆选择页，未读到 キャンセル / 決定 / 編成詳細')
    if out.exists():
        out.with_suffix(out.suffix + '.bak').write_bytes(out.read_bytes())
    start = picker.clock()
    first_frame = to_top(picker)
    if getattr(picker, 'top_unsure', False):
        inv = dict(entries=[], gaps=[], complete=False, new=0, aborted='滑动达到上限，没确认回忆列表到顶')
        _save(out, inv)
        return inv
    batch = _Batch(picker, known, stop_after_known, deadline, on_entry, resume or {})
    inv, page = batch.inv, 0
    try:
        for page, first, rows in _walk(picker, first_frame, max_pages, inv, bool(batch.reader)):
            for index, cells in enumerate(rows, first):
                batch.row(page, index, cells)
                if inv.get('stopped'):
                    break
            if batch.reader:
                inv['entries'] = batch.reader.records()
            _save(out, inv)
            if on_page:
                on_page(inv)
            if inv.get('stopped'):
                break
            if (page + 1) % PROGRESS_EVERY == 0:
                minutes = int((picker.clock() - start) // 60)
                if label:
                    logger.info('回忆扫描 %s：第 %d 页，这片已读 %d 张，已用 %d 分钟', label, page + 1, batch.count, minutes)
                else:
                    note = '（首次全读，回忆多的账号要半小时以上，扫完会自己停）' if known is None and minutes >= 3 else ''
                    logger.info('回忆扫描：第 %d 页，已读 %d 格，已用 %d 分钟%s', page + 1, batch.count, minutes, note)
        batch.finish()
    except PickerClosed as ex:
        batch.closed(ex, page)
    finally:
        if batch.reader:
            batch.reader.queue.close(cancel_pending=True)
    inv['suspects'] = mark_suspects(inv['entries'])
    _save(out, inv)
    if close and not inv.get('formation_may_have_changed') and picker_open(picker.ocr(picker.shoot())):
        picker.cancel()
    return inv
