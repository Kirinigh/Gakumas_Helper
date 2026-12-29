"""Maa 培育与塔共用的一拍中断处理。处理过的画面必须重读，不能再交给页面动作。

规则、按钮样本位置与时间上限依据 matto49/hiro-gakumas-hero df0d2ae9
runtime/interrupts.py (AGPL-3.0-or-later)。输入只借用当前任务的受控设备。
"""

import re
import logging
from collections.abc import Callable

import cv2
import numpy as np

from agent.production.loop.errors import ResumeBlocked

logger = logging.getLogger(__name__)
Interrupt = Callable[[object, object], str | None]

COMM_RETRY_MAX = 10
COMM_RETRY_MAX_S = 300.
COMM_RESET_S = 60.
COMM_UNKNOWN_MAX_S = 120.
TAP_GAP_S = 1.5
EXCHANGE_GAP_S = 3.
CONFIRM_FADE_S = 8.
TOAST_MAX_S = 20.
STREAK_MAX_S = 90.
STREAK_GAP_S = 10.
STREAK_EXEMPT = frozenset({
    'red_line', 'comm', 'stop_notice', 'date_changed', 'achievement_toast',
    'customize_confirm', 'reroll_confirm', 'decision_confirm',
})

KICK_WORDS = ('他の端末でログイン', '別の端末でログイン', 'アクセストークン')
STOP_WORDS = ('メンテナンス中', 'メンテナンスを実施', *KICK_WORDS[:2])
BLOCK_WORDS = ('購入', 'ジュエル', '破棄', '削除')


def _now(rt):
    clock = getattr(rt, 'clock', None)
    return clock() if callable(clock) else 0.


def _recently(rt, key, gap=TAP_GAP_S):
    last = getattr(rt, '_interrupt_tap', None)
    return bool(last and last[0] == key and _now(rt) - last[1] < gap)


def _send(rt, key, point, message, *, gap=TAP_GAP_S, after=None, cancel_option=None, reselect=()):
    """同一个框淡出期间不连点。记录在派发成功后更新，供轮间等外部回执使用。"""
    if _recently(rt, key, gap):
        return f'{message}，刚点过，等框关'
    if point is None:
        return None
    receipts = getattr(getattr(rt, 'raw_device', None), 'route_receipts', None) if cancel_option or reselect else None
    row = receipts.pending if receipts else None
    if row and row.get('page') == 'ACTION_SELECT' and (cancel_option or row.get('option') in reselect):
        if not receipts.cancel_action(rt, cancel_option or row['option'], point, reselect=bool(reselect)):
            return '等待已提交的行动取消确认关闭'
    else:
        rt.device.tap(*point)
    rt._interrupt_tap = (key, _now(rt))
    return after() if after else message


def _title(frame):
    return str((frame.dialog or {}).get('title') or '') if frame.has_dialog else ''


def _kind(frame):
    return (frame.dialog or {}).get('kind') if frame.has_dialog else None


def _words(frame):
    return [t.text.replace(' ', '') for t in frame.texts]


def _contains(words, *needles):
    return any(part in s for s in words for part in needles)


def _position(frame, matches, fallback=None, *, bottom=True, right=False):
    for t in frame.texts:
        if not matches(t.text):
            continue
        center = t.rect.center
        if (not bottom or center.y > 1000) and (not right or center.x > 360):
            return center
    return fallback


def _cancel(frame, fallback=None, *, left=False, bottom=False):
    p = _position(frame, lambda s: 'キャンセル' in s, bottom=bottom)
    return fallback if p is None or (left and p.x >= 360) else p


def _decide(frame, fallback=None):
    return _position(frame, lambda s: s.strip() == '決定', fallback, right=True)


def red_line(frame, rt):
    dialog = frame.dialog if frame.has_dialog else None
    if not dialog or not dialog.get('danger'):
        return None
    title = dialog['title']
    cancel = _cancel(frame)
    if cancel is None:
        raise ResumeBlocked(f'危险弹窗「{title}」没读到「キャンセル」，不点')
    rt.device.tap(*cancel)
    if dialog['kind'] == 'data_discard':
        raise ResumeBlocked(f'「{title}」已点「キャンセル」，是否破弃由用户决定')
    return f'危险弹窗「{title}」点キャンセル'


def _attachment(rt, frame):
    """只使用当前任务已配置的截图记录，不在任务之外另存画面。"""
    trace = getattr(getattr(rt, 'session', None), 'trace', None)
    if trace is not None:
        try:
            path = trace.save_frame(trace.next_seq(), frame.img)
            if path:
                return f'（截图在 {path}）'
        except Exception as error:
            logger.warning('通信中断记录失败，保留原停止原因。%s', error)
    return ''


def _comm_title_y(frame):
    """下载背景也有橙色区域。通信文字本身需落在标题条上，且下方紧接白色正文。"""
    from agent.production.vision import pages
    from agent.production.loop.comm_error import TITLE_HINTS

    for item in frame.texts:
        if not any(h in item.text.replace(' ', '') for h in TITLE_HINTS):
            continue
        top, end = int(item.rect.y1), int(item.rect.y2)
        band = frame.img[max(top, 0):max(top + 1, end), slice(*pages.HEADER_X)]
        if not band.size:
            continue
        orange = cv2.inRange(cv2.cvtColor(band, cv2.COLOR_BGR2HSV), (8, 110, 190), (30, 255, 255))
        if cv2.countNonZero(orange) / orange.size < pages.HEADER_MIN_FRAC:
            continue
        if any(pages._white_body(frame.img, y) for y in range(end, end + 40, 4)):
            return (top + end) // 2


def _communication(frame):
    if not frame.has_dialog:
        return None
    from agent.production.loop import comm_error

    report = comm_error.comm_error(frame.boxes)
    if not report:
        return None
    d = frame.dialog or {}
    header = d.get('y')
    if d.get('kind') != 'comm_error' and not any(s in (d.get('title') or '') for s in comm_error.TITLE_HINTS):
        header = _comm_title_y(frame)
        if header is None:
            return None
    if report['kind'] == 'retry' and header is not None and report['retry'][1] <= header:
        return None
    return report


def _network_budget(rt, frame, kind):
    if kind == 'unknown':
        kick = next((s for s in _words(frame) if _contains((s,), *KICK_WORDS)), None)
        if kick:
            raise ResumeBlocked(f'别的设备登录或登录过期「{kick}」，没点「タイトルへ」，没有自动重新登录')
    now = _now(rt)
    key = '_comm_retry' if kind == 'retry' else '_comm_unknown'
    run = getattr(rt, key, None)
    if run and now - run[1] > COMM_RESET_S:
        run = None
    start = run[0] if run else now
    elapsed = now - start
    if kind == 'retry':
        count = run[2] if run else 0
        if count >= COMM_RETRY_MAX or elapsed > COMM_RETRY_MAX_S:
            raise ResumeBlocked(
                f'游戏连不上服务器（通信エラー），已点 {count} 次「リトライ」，{elapsed:.0f} 秒仍未连上。'
                f'请检查网络，确认游戏可联网后点「重试」{_attachment(rt, frame)}'
            )
        rt._comm_retry = (start, now, count + 1)
    else:
        if elapsed > COMM_UNKNOWN_MAX_S:
            raise ResumeBlocked(
                f'通信エラー持续 {elapsed:.0f} 秒，没找到「リトライ」或「閉じる」。'
                f'请手动关闭弹窗并检查网络后重试{_attachment(rt, frame)}'
            )
        rt._comm_unknown = (start, now)


def comm(frame, rt, *, confirm=None):
    """仅第二帧可派发。即便弹窗消失也要消费旧帧，避免下游再次使用。"""
    first = _communication(frame)
    if first is None:
        return None
    from agent.production.loop import comm_error

    fresh = (confirm or rt.screen.shot)()
    # 首帧已核对标题位置。复核只消费新帧的弹窗和文字框，不再触发额外的标题及正文识别。
    current = comm_error.comm_error(fresh.boxes) if fresh.has_dialog else None
    kind = first['kind']
    if (not current or kind != current['kind']
            or (kind == 'retry' and abs(current['retry'][1] - first['retry'][1]) > 20)
            or (kind == 'session_expired' and not comm_error.same_title_button(first, current))):
        return '通信エラー：重截时弹窗不在了 / 变了，这一拍不点'
    if kind == 'manual_title':
        raise ResumeBlocked(comm_error.MANUAL_TITLE_STOP + _attachment(rt, fresh))
    if kind in ('retry', 'unknown'):
        _network_budget(rt, fresh, kind)
    if kind == 'session_expired':
        comm_error.handle(fresh.boxes, rt.device.tap, sleep=rt.sleep, recheck=lambda: frame.boxes)
        return '通信エラー：登录失效，两帧没核对上，这一拍不点'
    result = comm_error.handle(fresh.boxes, rt.device.tap, sleep=rt.sleep)
    return f'通信エラー：{result}' if result else None


def stop_notice(frame, rt):
    if not frame.has_dialog:
        return None
    title = _title(frame)
    hit = next((t.text for t in frame.texts if _contains((t.text,), *STOP_WORDS)), None)
    if hit or (title.startswith('メンテナンス') and 'お知らせ' not in title):
        raise ResumeBlocked(f'游戏维护 / 被踢下线「{hit or title}」，停机（不重试）')
    body = ''.join(_words(frame))
    if '機種変更' in body and 'データ連携' in body:
        raise ResumeBlocked('游戏登录已失效，请在游戏标题页手动处理「データ連携」，再从首页开局')


def date_changed(frame, rt):
    if frame.has_dialog:
        from agent.production.loop import date_change

        if date_change.date_change_button(frame.boxes) is not None:
            raise date_change.DateChanged('日付変更')


def settings(frame, rt):
    if not frame.has_dialog:
        return None
    from agent.production.loop import skip_settings
    from agent.production.vision.ocr import screen_texts

    def read(image):
        return [(b.text, b.conf, tuple(b.rect)) for b in screen_texts(image)]

    result = skip_settings.handle(frame.boxes, shoot=lambda: rt.screen.shot().img, ocr=read, click=rt.device.tap, sleep=rt.sleep)
    if result:
        return f"设置框 {result['kind']}"


def customize_confirm(frame, rt):
    key = 'customize_confirm'
    if _kind(frame) != key or not any('pアイテム' in t.text.lower() for t in frame.texts):
        return None
    point = _decide(frame)
    if point is None:
        if _recently(rt, key, CONFIRM_FADE_S):
            return 'P 道具定制刚点过「決定」，等框关'
        raise ResumeBlocked('P 道具定制确认框没读到「決定」，不点')
    return _send(rt, key, point, 'P 道具定制确认，点「決定」')


def reroll_confirm(frame, rt):
    if '再抽選確認' not in _title(frame):
        return None
    from agent.production.produce.ops import reroll_confirm_action

    result = reroll_confirm_action(frame.texts)
    if result is None:
        return None
    kind, button, cost = result
    if _recently(rt, 'reroll_confirm'):
        return '再抽選确认刚点过，等框关'
    if kind == 'cost' and button is None:
        raise ResumeBlocked(f'再抽選有消耗「{cost}」，没读到キャンセル，不点')
    label = 'キャンセル' if kind == 'cost' else button.text
    return _send(rt, 'reroll_confirm', button.rect.center, f'再抽選确认，点「{label}」')


# 不带标题条的提示先看局部图像。普通页面不能因此增加整帧识别。
AFFECTION_CLOSE = (360, 1200)
REWARD_CLOSE = (360, 1186)
TUTORIAL_BUTTONS = ('次へ', '閉じる')
_dy, _dx = np.ogrid[-40:40, -40:40]
_radius2 = _dy ** 2 + _dx ** 2
_RING = (_radius2 > 22 ** 2) & (_radius2 < 34 ** 2)
_CENTER = _radius2 < 16 ** 2


def _white(region):
    mask = cv2.inRange(region, (0, 0, 236), (179, 24, 255))
    return cv2.countNonZero(mask) / mask.size


def _tutorial_card(img):
    if getattr(img, 'shape', ())[:2] != (1280, 720):
        return False
    for strip in (img[160:1100, 32:60], img[160:1100, 662:688]):
        if _white(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)) < .98:
            return False
    dots = cv2.cvtColor(img[1030:1100, 70:650], cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(dots[10:], (5, 121, 201), (22, 255, 255))
    return 30 <= cv2.countNonZero(orange) <= 200 and _white(dots) >= .97


def tutorial(frame, rt):
    if not _tutorial_card(frame.img):
        return None
    labels = []
    for t in frame.texts:
        p = t.rect.center
        if 160 <= p.x <= 560 and 1120 <= p.y <= 1200:
            word = re.sub(r'[^\u3040-\u30ff\u4e00-\u9fff]', '', t.text)
            if word:
                labels.append((word, p))
    if len(labels) == 1 and labels[0][0] in TUTORIAL_BUTTONS:
        word, pos = labels[0]
        return _send(rt, 'tutorial:' + word, pos, f'教程框，点「{word}」')


def _achievement_toast(img):
    if getattr(img, 'shape', ())[:2] != (1280, 720):
        return False
    for strip in (img[40:56, 120:580], img[124:146, 120:580]):
        if _white(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)) < .9:
            return False
    check = cv2.cvtColor(img[60:130, 590:665], cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(cv2.inRange(check, (95, 120, 180), (118, 255, 255))) >= 150


def achievement_toast(frame, rt):
    if not _achievement_toast(frame.img):
        rt._toast_since = None
        return None
    now = _now(rt)
    if getattr(rt, '_toast_since', None) is None:
        rt._toast_since = now
    if now - rt._toast_since < TOAST_MAX_S:
        return '成就提示条盖住页头，等它消失'


def _close_button(img, center=AFFECTION_CLOSE):
    if getattr(img, 'shape', ())[:2] != (1280, 720):
        return False
    x, y = center
    patch = cv2.cvtColor(img[y - 40:y + 40, x - 40:x + 40], cv2.COLOR_BGR2HSV)
    white = cv2.inRange(patch, (0, 0, 231), (179, 29, 255))
    return np.count_nonzero(white[_RING]) >= .8 * _RING.sum() and (patch[..., 2][_CENTER] < 110).mean() >= .1


def affection_unlock(frame, rt):
    if _close_button(frame.img):
        words = _words(frame)
        if _contains(words, '親愛度') and _contains(words, '解放'):
            return _send(rt, 'affection_unlock', AFFECTION_CLOSE, '親愛度解放通知，点 ×')


def feature_notice(frame, rt):
    if not _close_button(frame.img, REWARD_CLOSE):
        return None
    from agent.production.vision.quick import has_purchase_words

    words = _words(frame)
    if not _contains(words, '登場') or has_purchase_words(words):
        return None
    for t in frame.texts:
        p = t.rect.center
        if t.text.strip() in ('×', 'x', 'X', '✕') and p.y > 1120 and 260 < p.x < 460:
            return _send(rt, 'feature_notice', p, '新内容介绍卡，点底部 × 关掉')


def home_banner(frame, rt):
    from agent.production.loop import date_change

    point = date_change._banner_x()
    if _close_button(frame.img, point) and date_change.banner_close_button(frame.img, frame.boxes) is not None:
        return _send(rt, 'home_banner', point, '首页公告横幅，点下方 × 关掉')


def reward_popup(frame, rt):
    if not _close_button(frame.img, REWARD_CLOSE):
        return None
    words = _words(frame)
    if _contains(words, '自動で受け取'):
        return None
    from agent.production.loop import rescue

    for t, text in zip(frame.texts, words):
        p = t.rect.center
        if text.endswith('獲得') and t.rect.w >= 150 and 220 <= p.y <= 420 and abs(p.x - 360) <= 80:
            # 同步排除购买、考试、选择页以及覆盖了关闭位置的其他文字按钮。
            if rescue.check({'action': 'tap_close'}, frame.boxes)[1] is None:
                return _send(rt, 'reward_popup', REWARD_CLOSE, f'活动奖励「{text}」，点 ✕')
            return None


def live_resume(frame, rt):
    img = frame.img
    if img is None or img.shape[0] <= img.shape[1]:
        return None
    h = img.shape[0]
    if img[:h * 3 // 10].mean() > 5 or img[h * 7 // 10:].mean() > 5 or img[h * 4 // 10:h * 6 // 10].mean() < 8:
        return None
    p = _position(frame, lambda s: '画面タップで再開' in s.replace(' ', ''), bottom=False)
    if p is not None:
        return _send(rt, 'live_resume', p, 'LIVE 暂停，点「画面タップで再開」')


# 按钮位置仅用于已认出的特定弹窗，不能作通用确认。
USE_LIMIT_CANCEL = (212, 1161)
LIVE_SETTING_DECIDE = CONSULT_END_DECIDE = INTERVAL_END_GO = (500, 1160)
EXCHANGE_CANCEL = (180, 1160)
DRINK_DETAIL_CANCEL = (237, 1162)
TURN_END_NO = (240, 1160)
REST_CONFIRM_REST = (498, 1159)
LESSON_CONFIRM_START = (515, 1160)
REST_CONFIRM_CANCEL = LESSON_CONFIRM_CANCEL = (236, 1161)
SUPPORT_EVENT_OK = (382, 1160)
LEGEND_CARD_DECIDE = (523, 1160)
PARAM_CAP_TITLE = 'レッスンパラメータ上限'
SUPPORT_EVENT_TITLE = 'サポートイベント効果'
LEGEND_CARD_TITLE = 'レジェンドスキルカード獲得確認'


def use_limit(frame, rt):
    if frame.has_dialog and ('使用期限' in _title(frame) or _contains(_words(frame), '使用期限の近い')):
        return _send(rt, 'use_limit', _cancel(frame, USE_LIMIT_CANCEL), '使用期限確認，点キャンセル')


def live_setting(frame, rt):
    if 'ライブ設定' in _title(frame):
        return _send(rt, 'live_setting', _decide(frame, LIVE_SETTING_DECIDE), 'ライブ設定保留默认选项，点「決定」')


def consult_end_confirm(frame, rt):
    if _kind(frame) == 'consult_end':
        return _send(rt, 'consult_end', _decide(frame, CONSULT_END_DECIDE), '相談終了確認，点「決定」')


def interval_end_confirm(frame, rt):
    if _kind(frame) == 'interval_end':
        departure = getattr(rt, 'interval_exit_wait', None)
        p = _position(frame, lambda s: '本戦へ' in s, INTERVAL_END_GO, right=True)
        msg = 'インターバル終了確認，点「本戦へ」'

        def submitted():
            if departure is not None:
                departure.append(list(p))
            rt.interval_end_count = getattr(rt, 'interval_end_count', 0) + 1
            return msg

        return _send(rt, 'interval_end', p, msg, after=submitted)


def exchange_confirm(frame, rt):
    if _kind(frame) != 'exchange':
        return None
    words = _words(frame)
    if _contains(words, 'ポイントを使用') and not _contains(words, 'マニー', 'ジュエル'):
        p = _cancel(frame, EXCHANGE_CANCEL, left=True)
        return _send(rt, 'exchange_confirm', p, '残留的交換確認，点「キャンセル」回货架重新决策', gap=EXCHANGE_GAP_S)


def drink_detail(frame, rt):
    if frame.has_dialog and ('Pドリンク詳細' in _title(frame).replace(' ', '') or _contains(_words(frame), 'Pドリンク詳細')):
        return _send(rt, 'drink_detail', _cancel(frame, DRINK_DETAIL_CANCEL, left=True), 'Pドリンク詳細，点キャンセル')


def kenshu_guide(frame, rt):
    if frame.has_dialog and ('研修案内' in _title(frame) or any('研修を開始しますか' in t.text for t in frame.texts)):
        return _send(rt, 'kenshu_guide', _cancel(frame), '研修案内，点「キャンセル」继续培育')


def _exact_button(frame, word, fallback):
    return _position(frame, lambda s: s.replace(' ', '').strip() == word, fallback)


def turn_end_confirm(frame, rt):
    # 不在出牌循环内，无法从画面断言刚才是否有意跳过。
    if _kind(frame) == 'turn_end' or 'ーン終了' in _title(frame):
        return _send(rt, 'turn_end_confirm', _exact_button(frame, 'いいえ', TURN_END_NO), 'ターン終了，点「いいえ」回考试画面')


def _choice(rt):
    last = getattr(getattr(rt, 'session', None), 'last_decision', None)
    if last and last[0] == 'ACTION_SELECT':
        return last[1].action.args or {}
    return {}


def _decline(rt, option):
    state = getattr(getattr(rt, 'session', None), 'state', None)
    if state is None:
        return
    current = state.produce or {}
    step = current.get('step')
    old = current.get('declined_options') or {}
    options = set(old.get('options') or ()) if old.get('step') == step else set()
    options.add(option)
    state.produce = {**current, 'declined_options': {'step': step, 'options': sorted(options)}}


def rest_confirm(frame, rt):
    if '休み確認' in _title(frame):
        rest = _choice(rt).get('option') == 'rest'
        word, backup = ('休む', REST_CONFIRM_REST) if rest else ('キャンセル', REST_CONFIRM_CANCEL)
        return _send(rt, 'rest_confirm', _exact_button(frame, word, backup), f'休み確認，点「{word}」',
                     reselect=() if rest else ('rest',))


def decision_confirm(frame, rt):
    title = _title(frame)
    if '相談開始確認' in title:
        msg = '相談開始確認，点「キャンセル」，这一周不再选 shop（declined_options）'

        def declined():
            _decline(rt, 'shop')
            return msg

        return _send(rt, 'decision_confirm', _cancel(frame, LESSON_CONFIRM_CANCEL, bottom=True), msg,
                     after=declined, cancel_option='shop')
    if 'レッスン開始確認' in title:
        go = _choice(rt).get('option') in ('training', 'class')
        pos = _exact_button(frame, '開始する', LESSON_CONFIRM_START) if go else _cancel(frame, LESSON_CONFIRM_CANCEL, bottom=True)
        action = '開始する' if go else 'キャンセル'
        return _send(rt, 'decision_confirm', pos, f'レッスン開始確認，点「{action}」',
                     reselect=() if go else ('training', 'class'))


def _mark_param_capped(rt, attr):
    state = getattr(getattr(rt, 'session', None), 'state', None)
    if not attr or state is None:
        return None
    current = state.produce or {}
    cap = current.get('param_cap')
    if not cap and current.get('mode'):
        from agent.production.brain.hajime_nia import param_cap

        cap = param_cap(current['mode'])
    if cap:
        state.produce = {**current, 'params': {**(current.get('params') or {}), attr: int(cap)}}
        return int(cap)


def apply_action_cancel(rt, option, attr=None):
    """同一行动页重建后，仍按已确认取消的实际按钮排除或更新课程上限。"""
    if option == 'training' and (cap := _mark_param_capped(rt, attr)) is not None:
        return cap
    _decline(rt, option)
    return None


def lesson_param_cap(frame, rt):
    if not frame.has_dialog or (PARAM_CAP_TITLE not in _title(frame) and not _contains(_words(frame), PARAM_CAP_TITLE, '上限に到達')):
        return None
    msg = f'{PARAM_CAP_TITLE}，点「キャンセル」'

    def record_cap():
        receipts = getattr(getattr(rt, 'raw_device', None), 'route_receipts', None)
        args = receipts.pending if receipts and (receipts.pending or {}).get('cancel') else _choice(rt)
        attr = args.get('attr') if args.get('option') == 'training' else None
        cap = apply_action_cancel(rt, 'training', attr)
        if cap is None:
            return f'{msg}，这一周不再选课程（declined_options）'
        return f'{msg}，{attr} 记成上限 {cap}'

    return _send(rt, 'lesson_param_cap', _cancel(frame, LESSON_CONFIRM_CANCEL, bottom=True), msg,
                 after=record_cap, cancel_option='training')


def support_event_effect(frame, rt):
    if not frame.has_dialog:
        return None
    words = _words(frame)
    if _contains(words, SUPPORT_EVENT_TITLE) and not _contains(words, *BLOCK_WORDS):
        fallback = SUPPORT_EVENT_OK if _contains(words, '発揮') else None
        pos = _position(frame, lambda s: s.replace(' ', '').endswith('OK'), fallback)
        return _send(rt, 'support_event', pos, f'{SUPPORT_EVENT_TITLE}，点「OK」')


def legend_card_confirm(frame, rt):
    if not frame.has_dialog:
        return None
    words = _words(frame)
    if not _contains(words, *BLOCK_WORDS) and (LEGEND_CARD_TITLE in _title(frame) or _contains(words, LEGEND_CARD_TITLE)):
        pos = _position(frame, lambda s: s.replace(' ', '').endswith('決定'), LEGEND_CARD_DECIDE)
        return _send(rt, 'legend_card', pos, f'{LEGEND_CARD_TITLE}，点「決定」')


def retry_end_confirm(frame, rt):
    if not frame.has_dialog:
        return None
    words = _words(frame)
    if ('再挑戦確認' in _title(frame) or _contains(words, '再挑戦確認')) and _contains(words, '本当に終了'):
        raise ResumeBlocked('游戏提示「再挑戦確認」，选「プロデュース終了」将按失败结束，需自行决定是否再挑戦')


def tap_next_dialog(frame, rt):
    if frame.has_dialog and not _contains(_words(frame), 'キャンセル', *BLOCK_WORDS):
        p = _position(frame, lambda s: 'TAPで次へ' in s.replace(' ', ''))
        if p is not None:
            return _send(rt, 'tap_next', p, '展示页，点「TAPで次へ」')


DEFAULT: tuple[Interrupt, ...] = (
    red_line, comm, stop_notice, date_changed, settings, customize_confirm, tutorial, reroll_confirm,
    achievement_toast, affection_unlock, feature_notice, home_banner, reward_popup, use_limit,
    live_setting, consult_end_confirm, interval_end_confirm, exchange_confirm, drink_detail,
    rest_confirm, kenshu_guide, turn_end_confirm, lesson_param_cap, decision_confirm,
    support_event_effect, legend_card_confirm, retry_end_confirm, tap_next_dialog, live_resume,
)


def check(frame, rt, interrupts=DEFAULT):
    """只允许一方消费当前观察。超长连击交回页面判断，跳过时连处理器都不调用。"""
    streak = vars(rt).setdefault('_interrupt_streak', {})
    now = rt.clock() if callable(getattr(rt, 'clock', None)) else None
    for handler in interrupts:
        name = getattr(handler, '__name__', repr(handler))
        limited = now is not None and name not in STREAK_EXEMPT and not getattr(handler, 'streak_exempt', False)
        start = now
        if limited:
            pause = name + ':off'
            if pause in streak:
                if now < streak[pause]:
                    continue
                del streak[pause]
            if name in streak and now - streak[name][1] <= STREAK_GAP_S:
                start = streak[name][0]
                if now - start > STREAK_MAX_S:
                    del streak[name]
                    streak[pause] = now + STREAK_MAX_S
                    logger.warning('中断 %s 连续 %.0f 秒未消失，交回页面判断', name, now - start)
                    continue
        action = handler(frame, rt)
        if action is None:
            streak.pop(name, None)
            continue
        if limited:
            streak[name] = (start, now)
        return action
    return None
