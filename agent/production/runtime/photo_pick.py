"""从同一帧辨别选照、保存与回忆结果，并在已有手选偏好下等候。

判据和时序对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/photo_pick.py
(AGPL-3.0-or-later)。没有外部等候文件、窗口管理或独立的截图通道。
"""

import os
import time
from dataclasses import dataclass

from agent.production import preferences
from agent.production.runtime import live_mode
from agent.production.vision.textnorm import contains

PAGE_WORD = 'メモリーにするフォト'
CONFIRM_WORDS = ('メモリーとして保存しますか', 'メモリーとして保存', '保存していないフォト')
PAGE_BUTTONS = ('アルバム保存', '端末保存')
RESULT_TABS = ('基本情報', '編成', 'アビリティ', '履歴')
AFTER_WORDS = ('ファン数', '獲得アイテム', 'プロデュース完了', '選抜試験突破者', '開始確認', '本戦へ',
               '完了する', 'LOADING', 'TAPで次へ')
POLL_S = 1.5
GONE_MAX_S = 60.
AUTO_AFTER_S = 300.
HANDS_OFF_S = 60.
REWAIT_MAX = 3


def mode(env=None):
    if (selected := live_mode.photo_override(env)) is not None:
        return selected
    preference = (os.environ if env is None else env).get('GKH_PHOTO_PICK') or ''
    return 'stop' if preference.strip().lower() == 'stop' else 'auto'


def timeout_s(env=None):
    try:
        return max(30., float(preferences.get('GKH_PHOTO_TIMEOUT_S', env=env) or 600))
    except ValueError:
        return 600.


def cap_s(env=None):
    idle = timeout_s(env)
    return max(idle, min(5 * idle, 900.))


def _count(texts, words):
    return sum(any(contains(text, word) for text in texts) for word in words)


def is_photo_page(texts):
    return any(contains(text, PAGE_WORD) for text in texts)


def on_photo_page(texts, least=1):
    return is_photo_page(texts) or _count(texts, PAGE_BUTTONS) >= least


def is_photo_confirm(texts):
    return any(contains(text, word) for text in texts for word in CONFIRM_WORDS)


def is_saving(texts):
    return any(text.replace(' ', '').startswith('保存中') for text in texts)


def is_memory_result(texts):
    from agent.production.brain.farm import DETAIL_WORDS

    rows = [text.replace(' ', '') for text in texts]
    if any(contains(text, 'キャンセル') for text in rows):
        return False
    if '生成' in rows and any('MEMORY' in text.upper() for text in rows):
        return True
    if '次へ' not in rows:
        return False
    # 选拔的回忆没有普通结果页的转换、再生成按钮，但有成组的底部页签。
    return _count(rows, DETAIL_WORDS) + ('再生成' in rows) >= 2 or _count(rows, RESULT_TABS) >= 3


def is_after(texts):
    from agent.production.runtime.unread_story import is_commu

    if on_photo_page(texts) or is_photo_confirm(texts):
        return False
    return (is_commu(texts) or is_memory_result(texts)
            or any(contains(text, word) for text in texts for word in AFTER_WORDS)
            or all(any(word in text for text in texts) for word in ('ホーム', 'ガシャ', 'アイドル')))


def should_wait(texts, env=None):
    return mode(env) == 'stop' and (on_photo_page(texts) or is_photo_confirm(texts))


def _moved(previous, current):
    if previous is None or current is None:
        return False
    if previous.shape != current.shape:
        return True
    import cv2

    def thumbnail(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (45, 80), interpolation=cv2.INTER_AREA)

    return cv2.absdiff(thumbnail(previous), thumbnail(current)).mean() > 3.


def _kind(texts, img):
    if is_photo_confirm(texts):
        return 'confirm'
    if is_saving(texts):
        return 'saving'
    height, width = getattr(img, 'shape', (1, 0))[:2]
    if width > height or on_photo_page(texts):
        return 'photo'
    return 'other'


def wait(*, texts, image=None, snap=None, env=None, cap=None, sleep=time.sleep, clock=time.monotonic):
    """手选期间只看画面。单帧丢标题、单张大图或单独的相册保存不代表已选好。"""
    from agent.production.loop.pause_flag import hold

    budget, idle = cap_s(env), timeout_s(env)
    with hold():
        active = started = clock()
        end = started + (budget if cap is None else cap)
        previous, kind = image() if image else None, 'photo'
        confirmed = saved = False
        departed = None
        after = stayed = left = 0
        while clock() < min(active + idle, end):
            sleep(POLL_S)
            rows = texts()
            current = image() if image else None
            state = _kind(rows, current)
            now = clock()
            if state != kind or _moved(previous, current):
                active, previous, kind = now, current, state
            if state != 'other':
                if state == 'confirm':
                    confirmed = True
                elif state == 'saving' and confirmed:
                    saved, stayed = True, 0
                elif state == 'photo':
                    confirmed = False
                    stayed += 1
                    if stayed >= 6:
                        saved = False
                if cap is not None and cap < budget:
                    end, cap = now + budget, None
                after = left = 0
                departed = None
                continue
            left += 1
            after = after + 1 if is_after(rows) else 0
            if departed is None:
                departed = now
                if snap and not after:
                    snap('gone')
            if after >= 2 or saved and left >= 3:
                return 'user'
            if now - max(active, departed) >= GONE_MAX_S or now >= end - POLL_S:
                if snap:
                    snap('unknown')
                return 'unknown'
    return 'timeout'


@dataclass
class Selection:
    """一次结算内处理手选与暂时看不清的大图，避免偏好泄漏到下一段。"""

    auto_until: float = 0.
    quiet_until: float = 0.
    until: float = 0.
    deadline: float = 0.
    previous: object = None
    rechecks: int = 0

    def requested(self, rows):
        return time.monotonic() >= self.auto_until and should_wait(rows)

    def observe(self, rt, frame, *, again=False):
        from agent.production.runtime import unread_story

        if not again:
            self.deadline, self.rechecks = time.monotonic() + cap_s(), 0
        if time.monotonic() >= self.quiet_until:
            unread_story.notify('等待选择回忆照片', f'请在游戏中选择并保存。{timeout_s():.0f} 秒没有操作将使用默认照片。')

        def read():
            nonlocal frame
            frame = rt.screen.shot()
            rows = [t.text.replace(' ', '') for t in frame.texts]
            if self.rechecks and (on_photo_page(rows) or is_photo_confirm(rows)):
                self.deadline, self.rechecks = time.monotonic() + cap_s(), 0
            return rows

        how = wait(texts=read, image=lambda: frame.img, cap=self.deadline - time.monotonic(),
                   snap=lambda _: unread_story._save_frame(lambda: frame.img, 'photo'), sleep=rt.sleep)
        self.previous = None
        self.until = rt.clock() + HANDS_OFF_S if how == 'unknown' else 0.
        if how == 'timeout':
            self.auto_until = time.monotonic() + AUTO_AFTER_S
        else:
            self.quiet_until = time.monotonic() + AUTO_AFTER_S
        return how

    def enlarged(self, rt, frame, rows, *, blank):
        if rt.clock() >= self.until:
            return False
        if is_after(rows):
            self.until = 0.
            return False
        changed = _moved(self.previous, frame.img)
        self.previous = frame.img
        if changed and self.rechecks < REWAIT_MAX and time.monotonic() < self.deadline:
            self.rechecks += 1
            self.observe(rt, frame, again=True)
        else:
            rt.device.tap(*blank)  # 可能仍在浏览大图，不能按关闭或确认按钮。
            rt.sleep(2.)
        return True
