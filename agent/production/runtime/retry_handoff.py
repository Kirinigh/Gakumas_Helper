"""Observe an opt-in manual retry, without posting any input.

Page semantics follow matto49/hiro-gakumas-hero df0d2ae9, runtime/retry_handoff.py,
produce/hif.py and runtime/nia_sample.py. Only the current Maa task can opt in.
"""

import time
import logging
from dataclasses import dataclass

from agent.production import preferences
from agent.production.devices import active
from agent.production.runtime import unread_story
from agent.production.runtime.loop import _pass_through
from agent.production.loop.pause_flag import hold

POLL_S = 2.
AWAY_S = 15.
AWAY_PLAYED_S = 90.
PASS_POLLS = 2


def enabled(env=None) -> bool:
    # Old launchers and scripts cannot turn on a task's manual controls.
    return preferences.get('GKH_RETRY_HANDOFF', env={}) == '1'


@dataclass
class Page:
    kind: str
    image: object = None
    fields: dict | None = None
    texts: list | None = None
    button: object = None


def failed_header(texts):
    return any('不合格' in ''.join(t.text.split()) and 20 <= t.rect.center.x <= 260
               and 120 <= t.rect.center.y <= 200 for t in texts)


def _read(core, label, details):
    from agent.production.vision import hif as vision
    from agent.production.produce import hif
    from agent.production.produce.hif_retry import _retry_button

    image = hif.device.screenshot()
    nia = label.startswith('nia-')
    if vision.is_hif_exam(image):
        return Page('exam')
    if nia:
        from agent.production.vision.tower import is_nia_strip_exam

        if is_nia_strip_exam(image):
            return Page('exam')
    texts = hif.screen_texts(image)
    if hif._forced_title(texts) or any('通信エラー' in t.text for t in texts):
        return Page('interrupted')
    if hif._dialog_on(image):
        return Page('other')
    button = _retry_button(texts)
    if not details:
        return Page('result' if button is not None else 'other')
    if nia:
        from agent.production.vision.nia import read_exam_result

        fields = read_exam_result(texts, image)
        if fields is not None:
            if fields.get('failed'):
                outcome = 'failed'
            else:
                outcome = 'passed' if fields.get('rank') == 1 else 'result'
            return Page(outcome, image, fields, texts, button)
        if button is not None and failed_header(texts):
            return Page('failed', image, {'failed': True}, texts, button)
    if label in ('r1', 'r2'):
        row = core._ranking(image)
        if row and row.get('kind') == 'final':
            if row.get('rank') == 1 or row.get('passed') is True or row.get('outcome') in ('突破', '優勝', '準優勝'):
                outcome = 'passed'
            elif row.get('passed') is False or row.get('outcome') == '敗退' or (row.get('rank') or 0) > 1:
                outcome = 'failed'
            else:
                outcome = 'result'
            return Page(outcome, image, row, texts, button)
    if label.startswith('qualify-'):
        from agent.route.hif_exam import read_qualifier_result

        row = read_qualifier_result(image)
        if row and f"qualify-{row['exam']}" != label:
            return Page('other')
    else:
        row = vision.read_hif_result(image) if vision.is_hif_result(image) else None
    if row and row.get('passed') is not None:
        return Page('passed' if row['passed'] else 'failed', image, row, texts, button)
    return Page('result' if button is not None else 'other')


def wait(label, *, look, on_start, on_result, clock=time.monotonic, sleep=time.sleep):
    limit = float(preferences.get('GKH_RETRY_HANDOFF_TIMEOUT_S', '60', env={}))
    unread_story.notify('等待手动再挑战', f'{label} 未通过。{limit:.0f} 秒内在游戏中开始再挑战，'
                      '打完后自动接回。无人操作时按原规则决定。')
    # Runtime.clock (and therefore active.sleep) freezes under hold(). Only
    # the user's idle countdown uses wall time. The Maa stop button still works.
    with hold():
        idle, away, unclear = clock(), None, None
        playing, passes = False, 0
        while True:
            if active.active():
                active._current().checkpoint()
            sleep(POLL_S)
            now = clock()
            try:
                page = look(playing or now - idle >= limit)
            except _pass_through():
                raise
            except Exception as error:
                logging.getLogger(__name__).warning('%s 再挑战交回读图失败，%s', label, error)
                page = Page('other')
            if page.kind == 'interrupted':
                return page
            if page.kind == 'exam':
                if not playing:
                    on_start()
                playing, away, unclear, passes = True, None, None, 0
                continue
            passes = passes + 1 if page.kind == 'passed' else 0
            if passes >= PASS_POLLS:
                on_result(page)
                return page
            if page.kind in ('result', 'passed', 'failed'):
                away = None
                if page.kind == 'passed':
                    continue
                if playing:
                    if page.kind == 'result':
                        # A button alone cannot settle the player's attempt.
                        if unclear is None:
                            unclear = now
                        if now - unclear >= limit:
                            return page
                        continue
                    if on_result(page) is False:
                        return page
                    idle, playing = now, False
                    unread_story.notify('手动再挑战未通过', f'{label} 可以再次手动开始，等待 {limit:.0f} 秒。')
                if now - idle >= limit:
                    return page
                continue
            if away is None:
                away = now
            if now - away >= (AWAY_PLAYED_S if playing else AWAY_S):
                return page
