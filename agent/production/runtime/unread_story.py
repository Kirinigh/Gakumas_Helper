"""未读剧情由当前任务接管，通知和画面均走本地会话。

剧情底栏、选拔过场、授業页签、超时与回交条件对照
matto49/hiro-gakumas-hero df0d2ae9 runtime/unread_story.py (AGPL-3.0-or-later)。
"""

import os
import time
import logging
from difflib import SequenceMatcher
from pathlib import Path
from contextvars import ContextVar
from dataclasses import dataclass

from agent.production import preferences
from agent.production.devices import active
from agent.production.loop.errors import ResumeBlocked
from agent.production.loop.pause_flag import hold

logger = logging.getLogger(__name__)
POLL_S = 3.
LEFT_POLLS = 5
LEFT_POLLS_SURE = 2
PLAYING_MAX_S = 600.
ALLOW_SKIP_S = 120.
INTRO_POLL_S = .5
INTRO_SURE = 2
INTRO_CHECK_S = PASSED_CHECK_S = 5.
INTRO_BAR_WAIT_S = 1.5
NOT_GAME_PAGES = {None, 'unknown', 'commu', 'DIALOG', 'LOADING', 'TRANSITION', 'LIVE'}
GAME_PAGE_WORDS = (
    'レッスン', 'ドリンク', '残りターン', 'スキルカード', '次へ', 'プロデュース', 'アイテム',
    'おでかけ', 'お休み', 'ホーム', 'キャンセル', 'パラメータ', 'スター性', 'ターン',
    'オーディション', 'ステージ', 'LOADING', '削除しました', '獲得しました', '強化しました',
    'チェンジしました', '上昇した',
)
SIMPLIFIED_ONLY = frozenset('的了们这个说吗么没时对还会为过让给现样着里吧呢该点关开发东车门间问')
FF_WORDS = ('早送', '快进', '快進', '快转', '快轉')
BAR_KEYS = ('ログ', 'AUT', 'SKI', 'LOG', '跳过', '跳過', '自动', '自動', '日志', '日誌', '记录', '記録')
_unbound_skip = ContextVar('user_story_skip', default=None)


class UnreadStoryTimeout(ResumeBlocked):
    """本轮未读剧情等待结束，任务交给用户。"""


def mode(env=None):
    value = (preferences.get('GKH_UNREAD_STORY', env=env) or 'skip').strip().lower()
    return 'stop' if value == 'stop' else 'skip'


def stopping(env=None):
    return mode(env) == 'stop'


def timeout_s(env=None):
    try:
        return max(15., float(preferences.get('GKH_UNREAD_TIMEOUT_S', env=env) or 60.))
    except ValueError:
        return 60.


def wait_file(env=None):
    settings = os.environ if env is None else env
    if path := settings.get('GKH_WAIT_FILE'):
        return Path(path)
    base = settings.get('LOCALAPPDATA') or Path.home() / '.cache'
    return Path(base) / 'Gakumas_Helper' / 'waiting-for-user.txt'


def _runtime():
    return active._current() if active.active() else None


def _save_frame(snap, folder='unread'):
    """未开启任务截图时连截图回调也不调，照片和未读使用同一授权。"""
    trace = getattr(getattr(_runtime(), 'session', None), 'trace', None)
    if snap is not None and getattr(trace, 'save', getattr(trace, '_save_frame', None)) is not None:
        trace.save_frame(trace.next_seq(), snap())


def notify(title, body):
    note = getattr(getattr(_runtime(), 'session', None), 'note', None)
    if note is not None:
        note(f'{title}。{body}')
    logger.warning('%s。%s', title, body)


class Screen(list):
    portrait = True
    page = None


def _observe(callback, *args):
    from agent.production.runtime.loop import _pass_through

    try:
        return callback(*args)
    except _pass_through():
        raise
    except Exception as exc:
        logger.info('剧情画面暂未读出。%s', exc)
        return None


def read_screen(img, classify=None):
    from agent.production.vision.ocr import screen_texts

    result = Screen((row.text, row.rect.center.y) for row in screen_texts(img))
    if img is not None:
        result.portrait = img.shape[0] >= img.shape[1]
        if classify is not None:
            result.page = getattr(_observe(classify, img), 'name', None)
    return result


def _norm(text):
    return text.replace(' ', '').replace('　', '')


def _labels(items):
    for item in items:
        yield item if isinstance(item, str) else item[0]


def _any(words, keys):
    return any(part in s for s in words for part in keys)


def is_unread_dialog(texts):
    words = list(map(_norm, _labels(texts)))
    return _any(words, ('未読',)) and _any(words, ('スキップ', '早送り'))


def is_commu(texts):
    words = [s.upper() for s in _labels(texts)]
    return _any(words, FF_WORDS) and _any(words, BAR_KEYS)


def is_lesson_intro(boxes):
    for box in boxes:
        point = box.rect.center
        if point.x < 330 and point.y < 110:
            tab = _norm(box.text)
            if tab.endswith('授業') and len(tab) <= 3:
                return True
    return False


def dialog_text(items):
    lines = []
    for item in items:
        if isinstance(item, str):
            text = item
        elif 760 <= item[1] <= 1240:
            text = item[0]
        else:
            continue
        line = _norm(text)
        if not _any((line.upper(),), ('ログ', 'AUTO', 'AUT0', 'SKI', '早送')):
            lines.append(line)
    return ''.join(lines)


def _changed(a, b):
    return a is None or (a != b and SequenceMatcher(None, a, b).ratio() < .8)


def _page_evidence(items):
    """0 尚在剧情或无法判断，1 假名较多，2 明确认出游戏页面词。"""
    if is_commu(items):
        return 0
    labels = [_norm(s).upper() for s in _labels(items)]
    if _any(labels, GAME_PAGE_WORDS):
        return 2
    text = ''.join(labels)
    kana = sum('ぁ' <= c <= 'ゟ' or 'ァ' <= c <= 'ヺ' for c in text)
    return int(kana >= 8 and SIMPLIFIED_ONLY.isdisjoint(text))


def has_game_word(texts):
    return _page_evidence(texts) == 2


def is_game_page(texts):
    return _page_evidence(texts) > 0


def _back_in_game(items):
    if not getattr(items, 'portrait', True) or is_unread_dialog(items) or is_commu(items):
        return 0
    return 2 if getattr(items, 'page', None) not in NOT_GAME_PAGES else _page_evidence(items)


def has_hud(items):
    from agent.production.vision.textnorm import contains

    top = [row[0] for row in items if not isinstance(row, str) and row[1] < 140]
    return not is_commu(items) and all(any(contains(s, word) for s in top) for word in ('審査基準', '選抜試験'))


def _line_box(items):
    text = ''.join(_norm(row[0]) for row in items if not isinstance(row, str) and 900 <= row[1] <= 1130)
    if any(word.endswith('した') and word in text for word in GAME_PAGE_WORDS):
        return False
    return sum('ぁ' <= ch <= 'ヺ' or '一' <= ch <= '鿿' for ch in text) >= 2


def _intro_ends(advance, texts, sleep, clock):
    """确认授業页签后，仅在取消框已消失并见到底栏时推进一次。"""
    deadline = clock() + INTRO_BAR_WAIT_S
    while True:
        frame = _observe(texts)
        if frame is not None and is_commu(frame) and not is_unread_dialog(frame):
            break
        if clock() >= deadline:
            return False
        sleep(INTRO_POLL_S)
    before = dialog_text(frame)
    advance()
    deadline, count = clock() + INTRO_CHECK_S, 0
    while clock() < deadline:
        sleep(INTRO_POLL_S)
        frame = _observe(texts)
        if frame is None:
            continue
        if is_commu(frame) and _changed(before, dialog_text(frame)):
            return False
        count = count + 1 if _back_in_game(frame) else 0
        if count >= INTRO_SURE:
            return True
    return False


def _scene_passes(texts, sleep, clock):
    """选拔结束时的过场只观察。单帧残影或只有顶栏文字均不能跳剧情。"""
    deadline = clock() + PASSED_CHECK_S
    result = talking = 0
    while True:
        frame = _observe(texts)
        if frame is not None:
            line = _line_box(frame)
            clear = not is_unread_dialog(frame)
            result = result + 1 if clear and not line and has_hud(frame) else 0
            talking = talking + 1 if clear and line and is_commu(frame) else 0
            if result >= INTRO_SURE or talking >= INTRO_SURE:
                return result >= INTRO_SURE
        if clock() >= deadline:
            return False
        sleep(INTRO_POLL_S)


@dataclass
class _Progress:
    changed_at: float
    playing: float | None = None
    previous: str | None = None
    away: int = 0
    sure: int = 0

    def finished(self, items, now):
        evidence = _back_in_game(items)
        self.away = self.away + 1 if evidence else 0
        self.sure = self.sure + 1 if evidence == 2 else 0
        if self.away >= LEFT_POLLS or self.sure >= LEFT_POLLS_SURE:
            return True
        if getattr(items, 'portrait', True) and is_commu(items):
            self.playing = None
            line = dialog_text(items)
            if _changed(self.previous, line):
                self.changed_at, self.previous = now, line
        else:
            # 横屏演出、无底栏过场都有播放上限，不能因字幕而提前回交。
            if self.playing is None:
                self.playing = now
            if now - self.playing < PLAYING_MAX_S:
                self.changed_at, self.previous = now, None
        return False


def allow_skip(now=None, *, path=None):
    rt = _runtime()
    consent = _unbound_skip.get() if rt is None else getattr(rt, '_story_skip', None)
    if not consent or (path is not None and path != consent[0]):
        return False
    return (time.monotonic() if now is None else now) < consent[1]


def _signal(path, limit):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'未读剧情已暂停。看完会自动继续，删除此文件可跳过。剧情 {limit:.0f} 秒无进展会停止任务。\n', encoding='utf-8')
        return True
    except OSError as exc:
        logger.warning('无法写入剧情等待文件。%s', exc)
        return False


def handle(*, cancel, confirm, texts, snap=None, sleep=time.sleep, clock=time.monotonic, close=None,
           notifier=None, env=None, intro=None, advance=None):
    env = os.environ if env is None else env
    if not stopping(env) or allow_skip(clock(), path=wait_file(env)):
        confirm()
        return 'skipped'
    cancel()
    if intro and advance and _observe(intro) and _intro_ends(advance, texts, sleep, clock):
        return 'intro'
    with hold():
        if _scene_passes(texts, sleep, clock):
            return 'passed'
    path, limit = wait_file(env), timeout_s(env)
    marked = _signal(path, limit)
    _save_frame(snap)
    how = f'删除 {path.name} 可跳过。' if marked else ''
    (notifier or notify)('遇到未读剧情，已暂停', f'看完后自动继续。{how}{limit:.0f} 秒无进展会停止任务。')
    with hold():
        progress = _Progress(clock())
        while True:
            sleep(POLL_S)
            if marked and not path.exists():
                consent = path, clock() + ALLOW_SKIP_S
                rt = _runtime()
                if rt is None:
                    _unbound_skip.set(consent)
                else:
                    rt._story_skip = consent
                return 'user'
            current = _observe(texts)
            if current is not None and progress.finished(current, clock()):
                if marked:
                    path.unlink(missing_ok=True)
                return 'left'
            if clock() - progress.changed_at >= limit:
                break
    # Maa 没有授予自行关闭进程的权限。只调用发起方显式提供的回调。
    if close is not None:
        target = 'game' if (env.get('GKH_CLOSE_GAME') or '').strip().lower() == 'game' else 'emulator'
        close(target, why='未读剧情等人超时')
    raise UnreadStoryTimeout(f'未读剧情 {limit:.0f} 秒没有推进，本次任务已停止')
