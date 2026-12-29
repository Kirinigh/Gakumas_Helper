"""在当前培育模式盘点编成位，开局找空位时始终从小号开始。

坐标、空位与补读判据参考 matto49/hiro-gakumas-hero df0d2ae9
produce/formation_survey.py（AGPL-3.0-or-later）。
"""

import time
import logging
from contextlib import nullcontext

import cv2
import numpy as np

from . import scan_pipeline
from . import formation_menu as fm
from . import formation_writer as writer

logger = logging.getLogger(__name__)
SETS = range(1, 21)
EMPTY_CONFIRM_GAP, EMPTY_STABLE_DIFF = .4, 2.


def support_row(page):
    slots = page.get('slots') or []
    # 只读到等级也能证明有卡。保留缺失的身份，不能将等级变成卡号。
    return sum(bool(s.get('support_card_id') or s.get('level')) for s in slots), [s.get('support_card_id') for s in slots]


def memory_row(reads):
    return sum(not r.get('empty') for r in reads), fm._icon_keys(reads)


def _looks_empty(kind, img, read_icons):
    if not isinstance(img, np.ndarray) or img.shape[:2] != (1280, 720):
        return None
    if kind == 'support':
        from agent.production.vision.support_screens import FORMATION_TILES, formation_tiles_empty

        return [None] * len(FORMATION_TILES) if formation_tiles_empty(img) else None
    if read_icons is not None:
        readings = read_icons(img)
        return fm._icon_keys(readings) if readings and all(r.get('empty') for r in readings) else None
    top, size = fm.MEMORY_ICON_Y, fm.MEMORY_ICON_SIZE
    band = cv2.cvtColor(img[top:top + size], cv2.COLOR_BGR2GRAY)
    for x in fm.MEMORY_ICON_X:
        tile = band[:, x:x + size]
        if tile.mean() < 200 or not 5 <= tile.std() < fm.MEMORY_EMPTY_STD:
            return None
    return [None] * len(fm.MEMORY_ICON_X)


def _confirmed_empty(dev, kind, img, read_icons):
    """快速判空只依赖两张静止且均呈空格图案的画面。"""
    if _looks_empty(kind, img, read_icons) is None:
        return None
    dev.sleep(EMPTY_CONFIRM_GAP)
    next_frame = dev.shoot()
    if (cards := _looks_empty(kind, next_frame, read_icons)) is None:
        return None
    region = slice(640, 930) if kind == 'support' else slice(fm.MEMORY_ICON_Y, fm.MEMORY_ICON_Y + fm.MEMORY_ICON_SIZE)
    if cv2.absdiff(img[region], next_frame[region]).mean() <= EMPTY_STABLE_DIFF:
        return 0, cards


def _single(kind, number, img, read_formation, read_icons):
    """后台线程只认当前已有的帧。不确定和首帧全空的组交给原线程补读。"""
    if kind == 'support':
        page = read_formation(img)
        if page and page['view'] == 'formation' and page['number'] == number:
            filled, cards = support_row(page)
            if filled and filled == sum(card is not None for card in cards):
                return filled, cards
    else:
        reads = (read_icons or fm.read_memory_icons)(img)
        if reads and all(r.get('known') or r.get('empty') for r in reads):
            filled, cards = memory_row(reads)
            if filled:
                return filled, cards


def _settled(dev, kind, number, read_formation, read_icons, *, recall=False):
    if kind == 'support':
        page = writer._settled_step2(dev, read_formation, view='formation')
        if page and (not recall or page['number'] == number):
            return support_row(page)
    else:
        icons = read_icons(dev.shoot()) if read_icons and not recall else fm._settle_icons(dev, read_icons=read_icons)
        if icons:
            return memory_row(icons)
    return None, []


def _recover(menu, mode=None, kind=None):
    try:
        menu.open()
        if mode:
            menu.ensure_mode(mode)
            menu.ensure_tab(kind)
        return True
    except writer.FormationWriteError as exc:
        logger.warning('编成盘点中未能回到原页面 %s', exc)
        return False


def _recall(menu, dev, pending, read_formation, read_icons):
    previous_tab = None
    for row, job in pending:
        result = job.result() if job is not None else None
        kind, number = row['kind'], row['set']
        if result is None:
            try:
                if previous_tab != kind:
                    menu.ensure_tab(kind)
                    previous_tab = kind
                menu.ensure_set(number)
                row['name'] = fm.header_name(getattr(menu, 'last_texts', []))
                result = _settled(dev, kind, number, read_formation, read_icons, recall=True)
            except writer.FormationWriteError as exc:
                logger.warning('编成 %s %d 补读失败 %s', kind, number, exc)
                if _recover(menu):
                    previous_tab = None
                continue
        row['filled'], row['cards'] = result


def survey(dev, mode, *, kinds=('support', 'memory'), read_formation=None, read_icons=None, sets=SETS, stop_at_blank=False):
    """每种编成独立提前结束。跳过的组不生成记录，未读成功的组填 None。"""
    menu = fm.Menu(dev)
    menu.fast_steps = True
    menu.open()
    menu.ensure_mode(mode)
    rows, pending = [], []
    stopped = False
    pipeline = not stop_at_blank and scan_pipeline.enabled()
    with (scan_pipeline.ScanQueue() if pipeline else nullcontext()) as queue:
        for kind in kinds:
            menu.ensure_tab(kind)
            numbers = list(sets.get(kind) or []) if isinstance(sets, dict) else list(sets)
            if not stop_at_blank and len(numbers) > 1 and numbers == sorted(numbers):
                current = fm._dot_number(dev.shoot())
                if current and current - numbers[0] > numbers[-1] - current:
                    numbers.reverse()
            for index, number in enumerate(numbers):
                row = dict(kind=kind, set=number, filled=None, name=None, cards=[])
                rows.append(row)
                try:
                    menu.ensure_set(number)
                    row['name'] = fm.header_name(getattr(menu, 'last_texts', []))
                    img = dev.shoot()
                    if empty := _confirmed_empty(dev, kind, img, read_icons):
                        row['filled'], row['cards'] = empty
                    elif pipeline:
                        job = queue.submit(_single, kind, number, img, read_formation, read_icons) if img is not None else None
                        pending.append((row, job))
                    else:
                        row['filled'], row['cards'] = _settled(dev, kind, number, read_formation, read_icons)
                except writer.FormationWriteError as exc:
                    logger.warning('编成 %s %d 未读到 %s', kind, number, exc)
                    if pipeline:
                        pending.append((row, None))
                    else:
                        _recover(menu, mode, kind)
                if stop_at_blank and row['filled'] == 0:
                    stopped |= index + 1 < len(numbers)
                    break
    if pending:
        _recall(menu, dev, pending, read_formation, read_icons)
    if not stop_at_blank:
        order = {kind: i for i, kind in enumerate(kinds)}
        rows.sort(key=lambda row: (order[row['kind']], row['set']))
    result = dict(mode=mode, scanned_at=time.strftime('%Y-%m-%d %H:%M:%S'), sets=rows,
                  complete=not stopped and all(r['filled'] is not None for r in rows))
    if stopped:
        result['stopped_at_blank'] = True
    return result
