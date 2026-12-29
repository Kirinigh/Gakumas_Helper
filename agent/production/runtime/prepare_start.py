"""本次任务的剧本、难度和活动开关。全部动作走当前培育设备。

界面判据与时间窗口对照 matto49/hiro-gakumas-hero df0d2ae9 的
runtime/{opening,nia_sample,hajime}.py（AGPL-3.0-or-later）。
不启动独立命令行、编成任务或设备。
"""

import re
import logging

import cv2

from agent.production.runtime import nav
from agent.production.loop.errors import ResumeBlocked

logger = logging.getLogger(__name__)
MODE_TIMEOUT = 40.
LEGEND_WORDS = ('レジェンド', 'レジエンド', 'LEGEND')
DIFFICULTY_WORDS = {'pro': ('プロ', 'PRO'), 'master': ('マスター', 'MASTER')}
EVENT_LABEL = 'イベントモード'
EVENT_ON_NOTE = 'プロデュースでのみ使用可能'
EVENT_PAGES = {
    'hif': ('Produce.ButtonHifQualify', 'Produce.ButtonHifMain'),
    'hajime': ('Produce.LogoHajime',),
    'nia': ('Produce.LogoNia',),
}
_SWITCH = 415, 748, 520, 780
_SWITCH_CENTER = 468, 764
_ON_OFF = {'ON': True, 'OM': True, 'OFF': False, 'OF': False, 'OFE': False}


def _ocr(img):
    from agent.production.vision.ocr import screen_texts

    return [(row.text, row.conf, tuple(row.rect)) for row in screen_texts(img)]


class OpeningAP:
    """只在 AP 不足的画面补给一次，授权与本段回执由同一条补给路径处理。"""

    def __init__(self, extra_ap):
        self.extra_ap = extra_ap
        self.used = False

    def handle(self, rt, frame):
        if nav.find(frame, 'Produce.TextAPInsufficient') is None:
            return False
        if self.used:
            raise ResumeBlocked('喝过 APドリンク 后仍然 AP 不足，停下')
        from agent.production.loop import ap_refill

        result = ap_refill.refill(lambda: rt.screen.shot().img, rt.device.tap, _ocr,
                                  extra_ap=self.extra_ap, sleep=rt.sleep, clock=rt.clock, log=logger.warning)
        if not result['ok']:
            raise ResumeBlocked(f"AP 不足，APドリンク 没补上：{result['error']}")
        self.used = True
        return True


def _switch_color(img, rect):
    left, top, right, bottom = rect
    chip = img[max(top, 0):bottom, max(left, 0):right]
    if not chip.size:
        return None
    hsv = cv2.cvtColor(chip, cv2.COLOR_BGR2HSV)
    orange = cv2.countNonZero(cv2.inRange(hsv, (5, 120, 150), (25, 255, 255))) / (chip.shape[0] * chip.shape[1])
    if orange <= .05:
        return False
    if orange >= .3:
        return True
    return None


def _event_page(frame, scenario):
    return any(nav.find(frame, key) is not None for key in EVENT_PAGES[scenario])


def read_event_switch(frame, scenario='hif'):
    """返回开关状态和坐标。无开关、状态不明、读到关闭三种情况分别处理。"""
    from agent.production.vision.textnorm import fold, contains

    label = next((r for r in frame.texts if contains(r.text, EVENT_LABEL)), None)
    if label is None:
        if not _event_page(frame, scenario) or _switch_color(frame.img, _SWITCH) is not True:
            return None
        known = scenario == 'hif' or any(contains(row.text, EVENT_ON_NOTE) for row in frame.texts)
        return (True if known else None), _SWITCH_CENTER

    # 标签和 ON/OFF 在同一个 OCR 框内时只可使用固定取样区。
    text = fold(label.text).replace('0', 'O')
    tail = re.search(r'(OFF|OFE|OF|ON|OM)$', text)
    if tail and tail.start() >= len(EVENT_LABEL) - 1:
        state = _ON_OFF[tail[0]]
        return (state if _switch_color(frame.img, _SWITCH) is state else None), _SWITCH_CENTER

    bounds = label.rect
    right, y = bounds.x2, bounds.center.y
    color = _switch_color(frame.img, (right + 5, bounds.y1 - 4, right + 110, bounds.y2 + 4))
    for row in frame.texts:
        pos = row.rect.center
        if abs(pos.y - y) > 20 or not -5 <= pos.x - right <= 160:
            continue
        state = _ON_OFF.get(fold(row.text).replace('0', 'O'))
        if state is not None:
            return (state if state is color else None), tuple(pos)
    return color, (right + 60, y)


def set_event_mode(rt, want, *, scenario='hif', timeout=20.):
    """未指定时只读。切换后在连续两帧确认，不在弹窗上盲点。"""
    if want is None:
        observed = read_event_switch(rt.screen.shot(), scenario)
        return observed[0] if observed else None
    taps = absent = matched = 0
    previous = None

    def change(frame):
        nonlocal taps, previous, absent, matched
        if frame.has_dialog:
            if taps:
                title = (frame.dialog or {}).get('title')
                raise ResumeBlocked(f'点了活动模式开关后出现弹窗（{title}），未开局')
            return None
        observed = read_event_switch(frame, scenario)
        if observed is None:
            matched = 0
            absent = absent + 1 if _event_page(frame, scenario) else 0
            if absent < 3:
                return None
            if taps or want:
                raise ResumeBlocked(f'{scenario} 剧本页未读到活动模式开关，未开局')
            return 'absent'
        absent = 0
        current, target = observed
        matched = matched + 1 if current is want else 0
        if matched:
            return current if not taps or matched == 2 else None
        if current is None or previous is not None and rt.clock() - previous < 3:
            return None
        if taps == 2:
            raise ResumeBlocked('两次切换后活动模式仍与设置不同，未开局')
        rt.device.tap(*target)
        taps += 1
        previous = rt.clock()
        return None

    try:
        result = rt.drive(change, timeout, '切换活动模式')
    except ResumeBlocked as exc:
        if taps and '没完成' in str(exc):
            raise ResumeBlocked(f'{exc}。已点过开关，游戏里可能已经切换，未开局') from exc
        raise
    return None if result == 'absent' else result


def _other_hajime_page(rows, words):
    if not any('初' in row.text for row in rows):
        return False
    labels = [row.text.replace(' ', '') for row in rows if 700 <= row.rect.center.y <= 1000]
    legend = any(word in name for name in labels for word in LEGEND_WORDS)
    regular = any(word in name for name in labels for word in ('ギュラー', 'ギユラー', 'REGULAR'))
    if not set(words).isdisjoint(LEGEND_WORDS):
        return not legend and (regular or any(name in ('プロ', 'PRO') or 'MASTER' in name or 'マスター' in name for name in labels))
    return legend and not regular


def choose_difficulty(rt, difficulty, timeout=MODE_TIMEOUT, *, words=None, mode='nia', event=None, set_event=False):
    """仅在目标难度实际出现后才检查开关，换到 LEGEND 前的开关读数不适用。"""
    from agent.production.state import unlocks
    from agent.production.runtime import opening

    words = words or DIFFICULTY_WORDS[difficulty]
    feature = f'features.difficulty.{mode}.{difficulty}'
    ap = OpeningAP(0)
    attempts = switched = mismatches = 0
    last_switch = hint = None
    check_event = set_event

    def select(frame):
        nonlocal attempts, switched, mismatches, last_switch, hint
        if nav.find(frame, 'Produce.TextStepIndicator1') is not None:
            if attempts:
                unlocks.record(feature, unlocks.OPEN)
            return True
        if ap.handle(rt, frame):
            mismatches = 0
            return None
        if hint is None:
            hint = next((row.text.replace(' ', '') for row in frame.texts if '解放' in row.text), None)
        target = next((row for row in frame.texts if 700 <= row.rect.center.y <= 1000 and row.text.replace(' ', '') in words), None)
        if target is None:
            mismatches = 0
            if mode != 'hajime' or not _other_hajime_page(frame.texts, words):
                return None
            if last_switch is not None and rt.clock() - last_switch < 3:
                return None
            if switched >= 4:
                raise ResumeBlocked(f'初与 LEGEND 已切换 {switched} 次，未看到「{words[0]}」{hint or ""}')
            rt.device.tap(75, 755)
            switched += 1
            last_switch = rt.clock()
        else:
            if check_event:
                return 'event'
            if set_event and event is not None and not attempts and not getattr(frame, 'has_dialog', False):
                switch = opening.read_event_switch(frame, mode)
                if switch and switch[0] is not None and switch[0] is not event:
                    mismatches += 1
                    return 'event' if mismatches >= 2 else None
            mismatches = 0
            if attempts >= 6:
                if hint:
                    unlocks.record(feature, unlocks.LOCKED, hint)
                raise ResumeBlocked(f'难度「{target.text}」点了 {attempts} 次还在剧本页，可能尚未解放。{hint or ""}')
            rt.device.tap(*target.rect.center)
            attempts += 1
        rt.sleep(1.5)
        return None

    event_on = None
    for turn in range(4):
        try:
            result = rt.drive(select, timeout, f'进 {difficulty}', progress_text='选择培育难度')
        except ResumeBlocked as error:
            if event_on and '没完成' in str(error):
                raise ResumeBlocked(f'{error}。活动模式下难度按钮可能换了位置或少了一档') from error
            raise
        if result != 'event':
            return
        if turn == 3:
            raise ResumeBlocked('已重新核对 3 次活动模式，点难度前开关仍与设置不同，未开局')
        check_event = False
        mismatches = 0
        event_on = opening.set_event_mode(rt, event, scenario=mode)
