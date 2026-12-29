"""回忆详情的前台采集、后台识别与按原格补读。

对照 matto49/hiro-gakumas-hero df0d2ae9 produce/memory_scan_pipeline.py
（AGPL-3.0-or-later）。只提交已获取的画面，不把选格或翻页交给识别线程。
"""

import logging
from contextlib import suppress

import numpy as np

from . import memory_picker as mp
from .ops import dispatch
from .scan_pipeline import ScanQueue

logger = logging.getLogger(__name__)


def _confirmed(changed, image, cell):
    return changed or (cell.get('rect') and image is not None and mp.cell_selected(image, cell))


class MemoryReads:
    def __init__(self, picker):
        self.picker = picker
        self.queue = ScanQueue()
        self.pending = {}
        self._page = getattr(picker, '_page', None)

    def capture(self, cell, meta):
        p, slot = self.picker, meta['slot']
        self.pending[slot] = (cell, meta, None)
        changed, first = p.select_checked(cell)
        p.ensure_open(img=first)
        if not _confirmed(changed, first, cell):
            return
        labels = None
        if self._page not in (1, 2):
            labels = p._detail_ocr(first)
            self._page = mp.detail_page(labels) or 1
        current = self._page
        for attempt in range(2):
            dispatch(p.click, mp.PAGE_NEXT if current == 1 else mp.PAGE_PREV)
            flipped, second = p._wait_change(first, mp.DETAIL_ROI)
            p.ensure_open(img=second)
            if flipped:
                self._page = 3 - current
                with suppress(AttributeError):
                    p._page = self._page
                if callable(offer := getattr(p, 'offer_frame', None)):
                    offer(second)
                job = self.queue.submit(self._read, first, second, labels)
                self.pending[slot] = cell, dict(meta, refreshed=changed), job
                return
            if attempt == 0:
                current = mp.detail_page(p._detail_ocr(second)) or 3 - current

    def _read(self, first, second, first_boxes=None):
        p = self.picker
        labels = p._detail_ocr(first) if first_boxes is None else first_boxes
        other = p._detail_ocr(second)
        pages = {mp.detail_page(labels): (first, labels), mp.detail_page(other): (second, other)}
        if pages.keys() != {1, 2}:
            return {}
        data = mp._parse_detail(p.ocr, pages[1], pages[2])
        if getattr(p, 'observe_memory', None):
            # 首次取结果时在调用线程处理，随后释放图像，不把整片图像保存在任务列表。
            data['_panes'] = (*pages[1], *pages[2])
        return data

    @staticmethod
    def _problem(item):
        if not item:
            return 'detail_capture_incomplete'
        if not (item.get('card') or {}).get('card_id'):
            return 'card_unread'
        return None

    def records(self, *, drain=False):
        from agent.production.runtime.loop import _pass_through

        if drain:
            self.queue.close()
        records = []
        for slot, (cell, meta, job) in self.pending.items():
            if isinstance(job, dict):
                records.append(job.copy())
                continue
            if (job is None and not drain) or (job is not None and (job.cancelled() or not job.done())):
                continue
            try:
                data = job.result() if job is not None else {}
            except _pass_through():
                raise
            except Exception as exc:
                logger.warning('回忆格 %s 识别失败，留待补读 %s', meta['slot'], exc)
                data = {}
            if panes := data.pop('_panes', None):
                self.picker.observe_memory(data, *panes)
            item = {**data, **meta}
            if error := self._problem(data):
                item['suspect'] = error
            # 按页存进度会反复取结果。只保留解析值，释放含原始帧的作业或异常栈。
            self.pending[slot] = cell, meta, item.copy()
            records.append(item)
        return records

    def recall(self, entries):
        missing = {item['slot']: n for n, item in enumerate(entries) if item.get('suspect')}
        if not missing:
            return
        p = self.picker
        if callable(check := getattr(p, 'ensure_open', None)):
            check()
        for row, cells in mp.iter_rows(p):
            for cell in cells:
                slot = row * len(mp.COL_X) + cell['col']
                if slot not in missing:
                    continue
                old, meta, _ = self.pending[slot]
                if np.abs(old['thumb'] - cell['thumb']).mean() > mp.CELL_MATCH_MAX:
                    continue
                changed, img = p.select_checked(cell)
                if _confirmed(changed, img, cell):
                    read = p.read_selected()
                    if not self._problem(read):
                        entries[missing.pop(slot)] = {**read, **meta, 'refreshed': changed}
            if not missing or row * len(mp.COL_X) > max(missing):
                return
