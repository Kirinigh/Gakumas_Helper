"""在当前 Maa 会话中读取审查日程。动作与计时通过传入的任务接口完成。

坐标、既有时限、点击顺序和面板字段约定对照 matto49/hiro-gakumas-hero
df0d2ae9 exec/schedule_probe.py (AGPL-3.0-or-later)。
"""

import re
import time
import logging
from copy import deepcopy

import cv2
import numpy as np

from agent.production import preferences
from agent.production.vision import schedule
from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.active import sleep as _sleep

logger = logging.getLogger(__name__)
ENABLED_ENV = 'GKH_EXAM_SCHEDULE_PROBE'
EXAM_LABEL = re.compile(r'(?:qualify-\d|r[12]|hajime-(?:mid1|final)|nia-(?:mid[12]|final))(?:#.*)?')
EXAM_PAGES = ('EXAM', 'HIF_EXAM', 'TOWER_EXAM', 'LESSON')
BONUS_TAP = (115, 95)
CLOSE_X = schedule.CLOSE
CLOSE_TEXTS = ('閉じる', 'とじる', '✕', '×')
OPEN_WAIT, OPEN_RETRIES, CLOSE_WAIT = 5., 2, 3.
CHANGED_MIN = 8.
SETTLE_DIFF, SETTLE_MAX = 1.5, 3.
SCROLLS = 4
TOP_FROM, TOP_TO = (360, 500), (360, 900)
SCROLL_FROM, SCROLL_TO = (360, 950), (360, 450)


def enabled():
    return preferences.get(ENABLED_ENV) == '1'


def should_probe(label):
    return bool(label) and EXAM_LABEL.fullmatch(str(label)) is not None


def exam_from_panel(exam, panel):
    """仅 HIF 选拔可能被开场动画误标为课或另一场选拔。"""
    name = str(exam or '').partition('#')[0]
    if name.startswith(('lesson', 'qualify')):
        match = re.search(r'選[抜拔]試験\s*([1-3１-３])', str((panel or {}).get('pass_text')))
        if match and (corrected := f'qualify-{int(match[1])}') != name:
            return corrected


def apply_panel(panel, session, memory):
    if not panel:
        return
    multipliers = panel.get('permil')
    if memory is not None and multipliers:
        memory.attr_permil.update(multipliers)
    if session is None:
        return
    from agent.production.contracts import Source

    state = session.state
    current = state.exam or {}
    fields = {k: list(panel[k]) for k in ('turn_types', 'turn_effects') if panel.get(k)}
    if multipliers:
        fields['attr_permil'] = {**(current.get('attr_permil') or {}), **multipliers}
    if panel.get('pass_rank') is not None or panel.get('pass_score') is not None or panel.get('pass_text'):
        fields['pass_line'] = dict(rank=panel.get('pass_rank'), score=panel.get('pass_score'), stage=panel.get('pass_text'))
    for field in fields:
        state.sources['exam.' + field] = Source('screen', getattr(state, 'seq', 0))
    # 进入考试页时还会重建 exam，恢复副本不可随本回合的改写一起变化。
    if fields:
        state.exam_session.panel = deepcopy(fields)
    state.exam = current | fields


def forget_panel(session):
    state = getattr(session, 'state', None)
    exam_session = getattr(state, 'exam_session', None)
    saved = getattr(exam_session, 'panel', None)
    if not saved:
        return False
    exam_session.panel = None
    state.exam = {key: value for key, value in (state.exam or {}).items() if key not in saved}
    for field in saved:
        state.sources.pop('exam.' + field, None)
    return True


def back_in_exam(img):
    from agent.production.vision import hif, tower, hajime

    try:
        if hif.is_hif_exam(img) or tower.is_tower_exam(img) or hajime.in_lesson(img):
            return True
        from agent.production.vision.classify import classify

        return getattr(classify(img), 'name', None) in EXAM_PAGES
    except Exception:
        return False


def screen_diff(a, b):
    def thumbnail(frame):
        return cv2.cvtColor(cv2.resize(frame, (180, 320)), cv2.COLOR_BGR2GRAY)

    return float(cv2.absdiff(thumbnail(a), thumbnail(b)).mean(dtype=np.float32))


def _settle(shoot, sleep, clock, timeout=SETTLE_MAX):
    deadline = clock() + timeout
    last = shoot()
    while True:
        sleep(.3)
        frame = shoot()
        if screen_diff(last, frame) < SETTLE_DIFF or clock() >= deadline:
            return frame
        last = frame


def _merge_permil(panels):
    combined = {}
    for page in panels:
        for attr, bonus in (page.get('permil') or {}).items():
            combined.setdefault(attr, bonus)
    return combined or None


def _read_panels(img, read_panel, swipe, total_turns, shoot, sleep, log, exam, clock=time.monotonic):
    first = read_panel(img)
    if first is None:
        return []
    pages = [first]
    if swipe is None:
        return pages

    def move(direction, start, end):
        swipe(*start, *end)
        frame = _settle(shoot, sleep, clock)
        page = read_panel(frame)
        if not page or not page.get('rows'):
            return False
        if log:
            log('exam_schedule_probe_' + direction, image=frame, exam=exam, rows=page['rows'])
        pages.append(page)
        return True

    # 打开时有时已滑到第二行。拖到顶后从新读到的位置向下读。
    if first.get('current_turn') is not None and 0 not in (first.get('rows') or {}):
        move('top', TOP_FROM, TOP_TO)
    for _ in range(SCROLLS):
        current = pages[-1].get('current_turn')
        rows = pages[-1].get('rows')
        if not total_turns or not rows or current is None or current + max(rows) >= total_turns:
            break
        if not move('scroll', SCROLL_FROM, SCROLL_TO):
            break
    return pages


def _combine(pages, total_turns):
    if pages:
        summary = {key: pages[0].get(key) for key in ('current_turn', 'pass_rank', 'pass_score')}
        summary.update(turn_types=schedule.turn_types(pages, total_turns), turn_effects=schedule.turn_effects(pages, total_turns),
                       pass_text=next((p['pass_text'] for p in pages if p.get('pass_text')), None), permil=_merge_permil(pages))
        return summary


def _close(before, frame, boxes, ocr_boxes, is_exam, controls):
    from agent.production.exec import step
    from agent.production.produce.ops import find_text

    def returned(img):
        return not schedule.panel_open(img) and (is_exam(img) or screen_diff(before, img) < CHANGED_MIN)

    attempts = [('close_x', CLOSE_X, 1)]
    if hit := find_text(boxes, CLOSE_TEXTS):
        attempts.append(('close_text', hit, 0))
    attempts.append(('retap', BONUS_TAP, 0))
    # 切换关闭方式前一定先看面板。已消失时不能误点真实牌区或重新打开。
    for index, (method, position, repeats) in enumerate(attempts):
        if index:
            current = controls['shoot']()
            if not schedule.panel_open(current):
                return 'panel_gone', current
        receipt = step.press('schedule_probe_' + method, position, kind='advance', expect=returned, retries=repeats,
                             timeout=CLOSE_WAIT, still_there=schedule.panel_open, **controls)
        if receipt.img is not None:
            frame = receipt.img
        if receipt.ok:
            return method, frame
        if receipt.reason == 'gone':
            return 'panel_gone', frame
        hit = find_text(ocr_boxes(frame), CLOSE_TEXTS)
        if hit and all(hit != xy for _, xy, _ in attempts):
            attempts.append(('close_text', hit, 0))
    return None, frame


def probe(before, *, exam, shoot, click, ocr_boxes, is_exam, log=None, note=None, clock=time.monotonic,
          sleep=_sleep, read_panel=None, swipe=None, total_turns=None):
    from agent.production.exec import step

    controls = dict(shoot=shoot, click=click, log=log, clock=clock, sleep=sleep)
    start = clock()
    opened = step.press('schedule_probe_open', BONUS_TAP, expect=schedule.panel_open, kind='open', retries=OPEN_RETRIES,
                        timeout=OPEN_WAIT, still_there=is_exam, **controls)
    if opened.img is None:
        shoot()
    open_ms = round(1000 * (clock() - start))
    frame = _settle(shoot, sleep, clock)
    boxes = ocr_boxes(frame)
    texts = [box[0] for box in boxes]
    if log:
        log('exam_schedule_probe_open', image=frame, exam=exam, opened=opened.ok, texts=texts)
    result = dict(opened=opened.ok, open_taps=len(opened.taps), open_ms=open_ms, open_reason=opened.reason, texts=texts,
                  closed=True, close_by='not_opened', close_ms=0, panel=None)
    if opened.ok:
        if read_panel is not None:
            pages = _read_panels(frame, read_panel, swipe, total_turns, shoot, sleep, log, exam, clock)
            result['panel'] = _combine(pages, total_turns)
        _settle(shoot, sleep, clock)
        closing = clock()
        method, frame = _close(before, frame, boxes, ocr_boxes, is_exam, controls)
        result.update(close_by=method, closed=method is not None, close_ms=round(1000 * (clock() - closing)))
    result['total_ms'] = round(1000 * (clock() - start))
    if opened.ok and log:
        log('exam_schedule_probe_closed', image=frame, exam=exam, closed=result['closed'], close_by=result['close_by'])
    message = (f"[{exam}] 审查日程打开 {result['opened']}，点击 {result['open_taps']} 次，关闭方式 {result['close_by']}，"
               f"打开 {open_ms}ms，关闭 {result['close_ms']}ms，共 {result['total_ms']}ms，读数 {result['panel']}，文字 {texts[:12]}")
    logger.info(message)
    if note:
        note(message)
    if not result['closed']:
        raise ResumeBlocked(f'[{exam}] 审查日程关闭后未返回考试画面')
    return result
