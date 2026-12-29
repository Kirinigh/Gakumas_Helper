"""通信弹窗的目标及交回规则。行为对照 Hiro df0d2ae9 loop/comm_error.py (AGPL-3.0-or-later)。"""

import time
import logging

from .errors import ResumeBlocked
from .date_change import DateChanged, _norm, _center
from ..vision.textnorm import fold, contains

logger = logging.getLogger(__name__)
TITLE_HINTS = ('通信エラー', '通信工ラー')
RETRY, CLOSE, YES, TO_TITLE_BUTTON = 'リトライ', '閉じる', 'はい', 'タイトルへ'
EXPIRED_BODY = '別の端末でログインされたか、アクセストークンの有効期限が切れたため、タイトルへ戻ります。'
EXPIRED_KEYS = ('別の端末でログイン', 'アクセストークン', '有効期限が切れた')
SCREEN_CX, CENTER_TOL, ROW_PX, SAME_BUTTON_PX = 360, 60, 40, 12
RETRY_SETTLE = 3.
EXPIRED_STOP = ('游戏提示登录已失效（别的设备登录了这个账号，或登录过期），已点一次「タイトルへ」回到标题页并停下，没有自动重新登录。'
                '请先确认没有别的设备在用这个账号，再在游戏里重新登录，然后点「重试」接着原来的培育')
MANUAL_TITLE_STOP = ('游戏弹出了通信错误框（通信エラー），只有「タイトルへ」一个按钮，但认不出是哪一种，没有点、已停下。'
                     '请在游戏里自己点「タイトルへ」并重新登录，确认能正常进游戏后点「重试」接着原来的培育')


class CommErrorToTitle(DateChanged):
    """已关闭强制返回提示，交给同一局的日切处理。"""


def _is_header(text):
    return '通信' in text and ('エラー' in text or '工ラー' in text)


def _retry_target(labels):
    # E209 的说明、超时后的问句都含「リトライ」。短按钮优先，问句须另找「はい」。
    fallback, question = None, False
    for text, rect in labels:
        if RETRY not in text:
            continue
        if 'しますか' in text:
            question = True
            continue
        if any(part in text for part in ('ください', '?', '？')) or contains(text, TO_TITLE_BUTTON):
            continue
        if text.endswith(RETRY) and len(text) <= len(RETRY) + 2:
            return _center(rect)
        fallback = fallback or _center(rect)
    if question and fallback is None:
        return next((_center(r) for s, r in labels if s.endswith(YES) and len(s) <= len(YES) + 2), None)
    return fallback


def _return_target(labels, headers):
    candidates = [rect for text, rect in labels if rect[1] > headers[0][1][3]
                  and len(fold(text)) <= len(TO_TITLE_BUTTON) + 2 and contains(text, TO_TITLE_BUTTON)]
    if len(candidates) != 1:
        return 'unknown', None
    button, = candidates
    x, y = _center(button)
    if abs(x - SCREEN_CX) > CENTER_TOL or any(r is not button and abs(_center(r)[1] - y) <= ROW_PX for _, r in labels):
        return 'unknown', None
    # 仅单独一个居中标题按钮、短标题唯一、正文匹配登录失效说明时才有自动回标题的候选。
    short = [rect for text, rect in headers if len(fold(text)) <= len(TITLE_HINTS[0]) + 2]
    if len(short) == 1:
        body = [(s, r) for s, r in labels if short[0][3] <= r[1] and r[3] <= button[1] and not _is_header(s)]
        body.sort(key=lambda row: (row[1][1], row[1][0]))
        message = ''.join(s for s, _ in body)
        if len(fold(message)) <= len(EXPIRED_BODY) + 4 and all(contains(message, key) for key in EXPIRED_KEYS):
            return 'session_expired', (x, y)
    return 'manual_title', None


def comm_error(boxes):
    labels = [(_norm(text), rect) for text, _, rect in boxes]
    headers = [(text, rect) for text, rect in labels if _is_header(text)]
    if not headers:
        return None
    retry = _retry_target(labels)
    close = next((_center(r) for s, r in labels if s.endswith(CLOSE)), None)
    if retry or close:
        kind, title = ('retry' if retry else 'to_title'), None
    else:
        kind, title = _return_target(labels, headers)
    return dict(kind=kind, retry=retry, close=close, title_button=title)


def same_title_button(first, second):
    if not all(e and e.get('kind') == 'session_expired' and e.get('title_button') for e in (first, second)):
        return False
    (x, y), (a, b) = first['title_button'], second['title_button']
    return max(abs(x - a), abs(y - b)) <= SAME_BUTTON_PX


def handle(boxes, click, *, sleep=time.sleep, recheck=None):
    event = comm_error(boxes)
    if event is None:
        return None
    kind = event['kind']
    if kind == 'manual_title':
        raise ResumeBlocked(MANUAL_TITLE_STOP)
    if kind == 'unknown':
        logger.warning('通信エラー，未读到可操作的按钮')
        return kind
    if kind == 'session_expired' and (recheck is None or not same_title_button(event, comm_error(recheck()))):
        return 'session_expired_unverified'
    point = event['retry'] or event['close'] or event['title_button']
    logger.warning('通信エラー %s %s', kind, point)
    click(*point)
    sleep(RETRY_SETTLE)
    if kind == 'to_title':
        raise CommErrorToTitle('通信エラー：タイトルに戻ります')
    if kind == 'session_expired':
        raise ResumeBlocked(EXPIRED_STOP)
    return kind
