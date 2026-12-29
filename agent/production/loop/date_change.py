"""同局回首页。参考 Hiro df0d2ae9 loop/date_change.py、loop/rescue.py (AGPL-3.0-or-later)
及 GKH hiro_cultivation 的标题页加载、下载进度与重试约束。
"""

import time
import logging
from contextlib import contextmanager
from contextvars import ContextVar

from .assist import Assist
from .rescue import CLOSE_TAP, CLOSE_ZONE, TARGET_DANGER, close_face
from .pause_flag import active_clock
from ..vision.textnorm import contains, contains_any

logger = logging.getLogger(__name__)
DATE_TITLES = ('日付変更', '日付が変わりました')
DATA_UPDATE_TITLES = ('データ更新',)
FORCED_TITLES = DATE_TITLES + DATA_UPDATE_TITLES
TO_TITLE = ('タイトルへ',)
DATA_LINK_HINTS = ('機種変更', 'データ連携をして')
DOWNLOAD_HINTS = ('ダウンロード',)
DOWNLOAD_OK = ('ダウンロード', 'OK', 'はい', '同意する', '決定')
TAP_TO_START = ('TAPTOSTART',)
CLOSE = ('閉じる', 'キャンセル')
LOGIN_BONUS = 'ログインボーナス'
PURCHASE_HINTS = ('購入', 'ジュエル', 'パック', 'ショップ', '円')
MAX_RECOVER_S = 900.
BLANK_TAP = (360, 220)
DIALOG_STRIP = (880, 1240)
BANNER_NAV_Y = (1000, 1110)
BANNER_NAV_SKIP = ('次', 'タイトル')
NOT_BANNER_PAGES = ('開始確認',)
_title_scope = ContextVar('gkh_title_loading', default=None)


class DataLinkBlocked(Exception):
    """游戏要求重新绑定账号，由玩家处理。"""


class DateChanged(Exception):
    """交给上层从首页接续原局。"""


def _norm(text):
    return text.replace(' ', '').replace('　', '')


def _center(rect):
    left, top, right, bottom = rect
    return (left + right) // 2, (top + bottom) // 2


def _forced(text):
    return any(word in text for word in FORCED_TITLES)


def is_forced_title(dialog):
    return _forced(_norm((dialog or {}).get('title') or ''))


def forced_title_dialog(texts):
    labels = tuple(map(_norm, texts))
    return any(map(_forced, labels)) and any(contains_any(t, TO_TITLE) for t in labels)


def date_change_button(boxes):
    if any(_forced(_norm(t)) for t, _, _ in boxes):
        return next((_center(r) for t, _, r in boxes if contains_any(_norm(t), TO_TITLE)), None)


def strip_boxes(img, ocr):
    top, bottom = DIALOG_STRIP
    if getattr(img, 'ndim', 0) < 2 or img.shape[0] < max(img.shape[1], bottom):
        return []
    return [(t, conf, (x, y + top, x2, y2 + top)) for t, conf, (x, y, x2, y2) in ocr(img[top:bottom])]


def is_login_bonus(text):
    return contains(text.replace(' ', ''), LOGIN_BONUS)


def _banner_x():
    return CLOSE_TAP


def banner_close_button(img, boxes):
    """只关首页公告的白色圆形按钮，排除开始确认和底部操作区的购买、删除等文字。"""
    if getattr(img, 'ndim', 0) != 3:
        return None
    navigation = False
    left, top, right, bottom = CLOSE_ZONE
    for raw, _, rect in boxes:
        t = _norm(raw)
        x, y = _center(rect)
        if any(k in t for k in NOT_BANNER_PAGES):
            return None
        if left <= x <= right and top <= y <= bottom and any(k in t for k in TARGET_DANGER):
            return None
        if 220 <= x <= 500 and BANNER_NAV_Y[0] <= y <= BANNER_NAV_Y[1]:
            if len(t) >= 3 and t.endswith(('へ', 'ヘ')) and not any(k in t for k in BANNER_NAV_SKIP):
                navigation = True
    if navigation and close_face(img, CLOSE_TAP):
        return CLOSE_TAP


def _event_login_bonus(img):
    if getattr(img, 'ndim', 0) < 2:
        return False
    from ..vision.quick import _white_hit

    try:
        return bool(_white_hit(img, 'quick_event_period'))
    except Exception as exc:
        logger.debug('活动登录奖励模板未命中 %r', exc)
        return False


def _purchase_texts(texts):
    from ..vision.quick import has_purchase_words

    return has_purchase_words(texts)


def _loading_footer(boxes):
    return any(x > 500 and y > 1100 and t.strip().upper() in ('LOADING', 'CONNECTING') for t, _, (x, y, _, _) in boxes)


def pending_title(frame):
    """通信成功后，在判断能否继续原局之前区分标题页、强制下载和普通加载。"""
    boxes = getattr(frame, 'boxes', ())
    if not boxes:
        return False
    words = [_norm(t) for t, _, _ in boxes]
    if any('ゲームデータのダウンロード' in word for word in words) and any(
            t.startswith('Ver') and rect[1] < 150 for t, _, rect in boxes):
        raise DateChanged('标题页游戏数据下载')
    if not _loading_footer(boxes):
        return False
    from ..runtime.finish import at_title

    if at_title(words):
        raise DateChanged('通信重试后回到标题页')
    return True


@contextmanager
def title_loading(rt=None, *, connecting=None):
    """让嵌套的开局、续跑和结算沿用同一任务的通信预算及当前帧。"""
    token = _title_scope.set((rt, connecting))
    try:
        yield
    finally:
        _title_scope.reset(token)


def _safe_step(assist, img, boxes):
    # Assist 已区分判页异常与派发异常，后者必须原样交回，不能补点空白。
    return assist.step(img, boxes)


def _title_step(img, boxes, rt, connecting, home_button, assist):
    """返回本帧唯一动作及是否处于下载。None 表示本帧无需再操作。"""
    from .comm_error import comm_error

    words = [_norm(t) for t, _, _ in boxes]
    communication = rt is not None and comm_error(boxes) is not None
    if rt is not None and not communication:
        from ..runtime.loop import DOWNLOAD_WORDS

        if any(hint in word for word in words for hint in DOWNLOAD_WORDS):
            frame = rt.screen.frame
            if frame.img is img:
                rt._loading_download_moved(frame)
    if any(hint in text for text, _, _ in boxes for hint in DATA_LINK_HINTS):
        raise DataLinkBlocked('游戏要求做「データ連携」（换了设备或登录失效）：这一步要你本人在游戏里处理，处理完再点「接着打」')
    if target := date_change_button(boxes):
        return target, False
    labels = [(word, _center(rect)) for word, (_, _, rect) in zip(words, boxes)]
    if any(hint in word for word in words for hint in DOWNLOAD_HINTS):
        return next((p for t, p in labels if p[1] > 700 and t in DOWNLOAD_OK), None), True
    if target := next((p for t, p in labels if any(k in t.upper() for k in TAP_TO_START)), None):
        return target, False
    if target := next((p for t, p in labels if p[1] > 900 and t.endswith(CLOSE)), None):
        return target, False
    if target := banner_close_button(img, boxes):
        return target, False
    if _event_login_bonus(img):
        from ..vision.quick import LOGIN_BONUS_TAP

        return (None if _purchase_texts(words) else LOGIN_BONUS_TAP), False
    if any(map(is_login_bonus, words)) and not _purchase_texts(words):
        return BLANK_TAP, False
    if any(hint in word for word in words for hint in PURCHASE_HINTS):
        return None, False
    if communication:
        # 「タイトルへ」的叉可能被识别成主页。复核、计数及点击回执由同一中断处理器负责。
        from ..runtime.interrupts import comm

        comm(rt.screen.frame, rt)
        return None, False
    if home_button and (target := home_button(img)) is not None:
        return target, False
    if _loading_footer(boxes) or (connecting and connecting(img)):
        return None, False
    return (None if _safe_step(assist, img, boxes) else BLANK_TAP), False


def recover_to_home(shoot, click, ocr, at_home, *, clock=None, sleep=time.sleep, timeout=240., interval=2.,
                    home_button=None, rt=None, connecting=None):
    local = _title_scope.get()
    if local:
        if rt is None:
            rt = local[0]
        if connecting is None:
            connecting = local[1]
    clock = clock or active_clock
    assist = Assist('日切换恢复', click=click)
    origin = last = clock()
    while clock() - last < timeout and clock() - origin < MAX_RECOVER_S:
        image = shoot()
        if at_home(image):
            return True
        target, downloading = _title_step(image, ocr(image), rt, connecting, home_button, assist)
        if target is not None:
            click(*target)
        if downloading:
            last = max(last, clock() - timeout / 2)
        sleep(interval)
    logger.warning('日期切换后未在 %.0f 秒内回到首页', timeout)
    return False
