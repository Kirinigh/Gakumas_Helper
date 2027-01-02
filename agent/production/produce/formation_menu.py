"""Maa 当前培育任务的编成页。只使用任务传入的设备、读图器和选卡器。

页面坐标、判定与重试时序参考 matto49/hiro-gakumas-hero df0d2ae9
produce/formation_menu.py、produce/download_wait.py（AGPL-3.0-or-later）。
"""

import re
import logging
import unicodedata
from functools import partial
from contextlib import suppress

import cv2
import numpy as np

from agent.production.state import unlocks
from agent.production.runtime.loop import _pass_through
from agent.production.vision.textnorm import same, contains

from . import download_wait
from .ops import dispatch
from .formation_writer import FormationWriteError, fix_plan, fix_memory, fix_support

logger = logging.getLogger(__name__)

MODE_NAMES = {'hajime': '初', 'nia': 'N.I.A', 'hif': 'H.I.F'}
MODES = tuple(MODE_NAMES)
MODE_BANNERS = {'hajime': (360, 410), 'nia': (360, 600), 'hif': (360, 796)}
TAB_NAMES = {'support': '支援卡', 'memory': '回忆'}
IDOL_TAB, HOME_ICON = (236, 1130), (85, 1211)
ARROWS = {'prev': (40, 635), 'next': (680, 635)}
MEMORY_TILES = ((197, 730), (522, 730), (197, 861), (522, 861))
MEMORY_ICON_X = (75, 222, 370, 518)
MEMORY_ICON_Y, MEMORY_ICON_SIZE, MEMORY_EMPTY_STD = 345, 130, 20.
WAIT_TRIES, WAIT_GAP, PICKER_TRIES = 12, .5, 4
RETAP_MAX, RETAP_AFTER, ARROW_RETRIES = 3, 3, 2
BACK_TRIES, TOWER_TRIES, START_CONFIRM_TRIES, FORCED_TITLE_MAX = 4, 4, 4, 2
HOME_TRIES, SET_MAX_TAPS, SET_REREADS = 6, 20, 4
DOT_POLLS, DOT_GAP, DOT_HOLD = 16, .1, .5
SET_NUMBER_LEFT = 70
_MENU = 'プロデュース編成'
_STATS = {'Vo': 165, 'Da': 310, 'Vi': 453, 'hp': 595}


class ModeLocked(unlocks.FeatureLocked, FormationWriteError):
    """切替框中目标模式有明确的解锁条件。"""


def _texts(img, ocr):
    return [(label.replace(' ', ''), tuple(box)) for label, _, box in ocr(img)]


def _find(texts, word, *, y_min=0, y_max=1280):
    return next((b for t, b in texts if y_min <= b[1] <= y_max and contains(t, word)), None)


def _center(rect):
    x1, y1, x2, y2 = rect
    return (x1 + x2) // 2, (y1 + y2) // 2


def _is_panel(text):
    return contains(text, 'プロデュース') and contains(text, 'スキルカード')


def _is_submenu_item(text):
    return same(text, _MENU)


def read_mode(texts):
    for label, (left, top, *_) in texts:
        if left <= 320 and top <= 90:
            word = label.upper().replace(' ', '')
            if any(key in word for key in ('HATSUBOSHI', 'FESTIV', 'HIF', 'H.I.F')):
                return 'hif'
            if any(key in word for key in ('AUDITION', 'NIA', 'N.I.A')):
                return 'nia'
            if '初' in word:
                return 'hajime'


def header_name(texts):
    pieces = sorted((b[0], label) for label, b in texts if 120 <= _center(b)[0] <= 560
                    and 95 <= _center(b)[1] <= 160 and not re.fullmatch(r'[+\d.%]+', label))
    return ' '.join(label for _, label in pieces) or None


def _orange(hsv):
    return cv2.inRange(hsv, (5, 120, 180), (25, 255, 255))


def _orange_ratio(img, rect):
    x1, y1, x2, y2 = rect
    area = img[y1:y2, x1:x2]
    if not area.size:
        return 0.
    mask = _orange(cv2.cvtColor(area, cv2.COLOR_BGR2HSV))
    return cv2.countNonZero(mask) / mask.size


def _dot_number(img):
    """只认落在 20 个位置之一的单个橙点，同时要求其余圆点基本可见。"""
    if getattr(img, 'ndim', 0) != 3 or img.shape[0] < 1062 or img.shape[1] <= 60:
        return None
    strip = cv2.cvtColor(img[1035:1062, 60:670], cv2.COLOR_BGR2HSV)
    selected = _orange(strip)
    columns = np.flatnonzero(selected.any(axis=0))
    if not columns.size or columns[-1] - columns[0] > 16:
        return None
    other = cv2.inRange(strip, (0, 20, 120), (180, 255, 255))
    grey = np.flatnonzero((other > selected).any(axis=0))
    if np.count_nonzero(np.diff(grey) > 2) < 16:
        return None
    index = (float(columns.mean()) + 60 - 81) * 19 / (637 - 81)
    nearest = round(index)
    if 0 <= nearest < 20 and abs(index - nearest) < .3:
        return nearest + 1


def _same_menu_page(before, after):
    if (not isinstance(before, np.ndarray) or not isinstance(after, np.ndarray)
            or before.shape != after.shape or before.shape[0] < 1130):
        return True
    return cv2.absdiff(before[1060:1130], after[1060:1130]).mean() <= 8.


def _set_number(img, texts):
    # 字形相近时优先圆点。整屏只读到分母时，带上左边两位数的范围重新读。
    if (dot := _dot_number(img)) is not None:
        return dot
    slash = None
    for text, rect in texts:
        if rect[0] >= 250 or not 900 <= rect[1] <= 1000:
            continue
        if match := re.search(r'(\d+)/20$', text):
            return int(match[1])
        if slash is None and text.strip() == '/20':
            slash = rect
    if slash and img is not None:
        from agent.production.vision.ocr import ocr_boxes

        x, y, right, bottom = slash
        crop = img[max(0, y - 15):bottom + 15, max(0, x - SET_NUMBER_LEFT):right + 10]
        for text, *_ in ocr_boxes(crop, scale=2):
            if match := re.search(r'(\d+)/20$', text.replace(' ', '')):
                return int(match[1]) if 1 <= int(match[1]) <= 20 else None


def read_menu(img, texts):
    if _find(texts, '決定', y_min=1100) or not _find(texts, 'おまかせ', y_min=900, y_max=1000):
        return None
    tabs = {'support': _find(texts, 'サポート編成', y_min=1040), 'memory': _find(texts, 'メモリー編成', y_min=1040)}
    if not all(tabs.values()) or (number := _set_number(img, texts)) is None:
        return None
    scores = {kind: _orange_ratio(img, box) for kind, box in tabs.items()}
    high = max(scores.values())
    tab = max(scores, key=scores.get) if high > max(.05, min(scores.values())) else None
    switch = _find(texts, 'プロデュース切替', y_max=90)
    buttons = {f'{kind}_tab': _center(box) for kind, box in tabs.items()}
    buttons['switch'] = _center(switch) if switch else None
    return dict(mode=read_mode(texts), tab=tab, number=number, buttons=buttons)


def read_switch_dialog(texts):
    if not all(_find(texts, word, y_min=1100) for word in ('キャンセル', '決定')):
        return None
    hints = [(_center(box)[1], text.replace(' ', '')) for text, box in texts if '解放' in text]
    states = {}
    for mode, (_, y) in MODE_BANNERS.items():
        hint = next((line for pos, line in hints if abs(y - pos) <= 85), None)
        states[mode] = dict(state=unlocks.LOCKED if hint else unlocks.OPEN, hint=hint)
    return states


def forced_title_on(texts):
    from agent.production.loop.date_change import forced_title_dialog

    return forced_title_dialog(t for t, _ in texts) and _find(texts, 'タイトルへ', y_min=900, y_max=100000) is not None


def _return_action(texts, *, transit, finals, tower):
    """首页路上的安全返回动作。过场后仅处理已知的回首页确认和塔层列表。"""
    from agent.production.runtime.nav import TOWER_BACK
    from agent.production.loop.resume_rules import HOME_MOVE_OK, is_home_move_confirm

    if finals and is_home_move_confirm(t for t, _ in texts):
        ok = next((_center(b) for t, b in texts if 'OK' in t.upper() and _center(b)[1] > 1000), HOME_MOVE_OK)
        return 'finals', ok, 4
    if not transit:
        for word in ('閉じる', 'キャンセル', '戻る'):
            if box := next((b for t, b in texts if same(t, word)), None):
                return 'back', _center(box), 1
        if box := _find(texts, 'ホーム', y_min=1050):
            return 'back', _center(box), 1
        if finals and _find(texts, '開始確認', y_max=120) and _find(texts, '選抜試験メモリー'):
            return 'finals', HOME_ICON, 2
    if tower:
        if box := _find(texts, TOWER_BACK, y_min=1000):
            return 'tower', _center(box), 2
        if _find(texts, 'ステージ別ランキング', y_min=1000):
            return 'tower', HOME_ICON, 2


class Menu:
    def __init__(self, dev):
        if dev.ocr is None:
            raise ValueError('编成菜单需要文字识别')
        self.dev = dev
        self.last_texts = []
        self._confirmed = self._last_img = None
        self.fast_steps = False
        self._dl_budget = download_wait.Budget()

    def look(self):
        # 加载只观察，所有菜单操作合用等待次数，进度来回抖动不续期。
        def read(img):
            texts = _texts(img, self.dev.ocr)
            self.last_texts = texts
            return [label for label, _ in texts]

        img, _ = download_wait.wait_out(self.dev.shoot, read, self.dev.sleep, budget=self._dl_budget)
        self._last_img = img
        return img, self.last_texts, read_menu(img, self.last_texts)

    def wait_menu(self, ok=bool, why='编成菜单'):
        for _ in range(WAIT_TRIES):
            img, texts, page = self.look()
            if page is not None and ok(page):
                return img, page
            self.dev.sleep(WAIT_GAP)
        self.dev.snap(img, f'menu-wait-fail-{why}')
        logger.info('等不到%s，最后一帧 OCR %d 段：%s', why, len(texts), '、'.join(t for t, _ in texts[:15]))
        raise FormationWriteError(f'等不到{why}')

    def open(self):
        self._confirmed = None
        remaining = dict(back=BACK_TRIES, finals=START_CONFIRM_TRIES, tower=TOWER_TRIES)
        forced, waiting = 0, 0
        while waiting < HOME_TRIES:
            img, texts, page = self.look()
            if forced_title_on(texts):
                from agent.production.runtime.nav import recover_forced_title

                def tap(x, y):
                    dispatch(self.dev.click, (x, y))

                if forced >= FORCED_TITLE_MAX or not recover_forced_title(self.dev.shoot, tap):
                    raise FormationWriteError('日付変更 / データ更新后没能回到首页')
                forced += 1
                continue
            if page is not None:
                return page
            if _find(texts, _MENU) or all(_find(texts, label, y_min=1050) for label in ('ホーム', 'コンテスト')):
                return self._enter(img, texts)
            transit = bool(waiting or not remaining['back'] or not remaining['finals'])
            action = _return_action(texts, transit=transit, finals=remaining['finals'], tower=remaining['tower'])
            if action:
                kind, point, delay = action
                remaining[kind] -= 1
                dispatch(self.dev.click, point)
                if not transit:
                    self.dev.sleep(WAIT_GAP * delay)
                    continue
            waiting += 1
            if waiting < HOME_TRIES:
                self.dev.sleep(WAIT_GAP * 2)
        self.dev.snap(img, 'menu-not-home')
        raise FormationWriteError('游戏不在首页，未能回到编成菜单')

    def _enter(self, img, texts):
        # 面板和子菜单可能同时可见，必须优先完整匹配子菜单。
        counts = {True: 0, False: 0}
        for _ in range(2 * WAIT_TRIES):
            if item := next((b for t, b in texts if _is_submenu_item(t)), None):
                dispatch(self.dev.click, _center(item))
                return self.wait_menu(why=_MENU + '页')[1]
            panel = next((b for t, b in texts if _is_panel(t)), None)
            key = panel is not None
            taps, wait = divmod(counts[key], RETAP_AFTER + 1)
            if not wait and taps < RETAP_MAX:
                target = panel or _find(texts, 'アイドル', y_min=1050)
                dispatch(self.dev.click, _center(target) if target else IDOL_TAB)
            counts[key] += 1
            self.dev.sleep(WAIT_GAP)
            img, texts, page = self.look()
            if page is not None:
                return page
        self.dev.snap(img, 'menu-no-produce-formation')
        raise FormationWriteError(f'从アイドル未能进入「{_MENU}」')

    def _open_switch(self, page):
        dispatch(self.dev.click, page['buttons']['switch'])
        taps, age = 1, 0
        for _ in range(2 * WAIT_TRIES):
            self.dev.sleep(WAIT_GAP)
            img = self.dev.shoot()
            texts = _texts(img, self.dev.ocr)
            if read_switch_dialog(texts):
                return texts
            age += 1
            if age >= RETAP_AFTER and taps < RETAP_MAX and (current := read_menu(img, texts)):
                if point := current['buttons']['switch']:
                    dispatch(self.dev.click, point)
                    taps, age = taps + 1, 0
        self.dev.snap(img, 'switch-dialog-missing')
        raise FormationWriteError(f'点了プロデュース切替 {taps} 次，没看到切替框')

    def _cancel_switch(self, texts):
        cancel = _find(texts, 'キャンセル', y_min=1100)
        dispatch(self.dev.click, _center(cancel) if cancel else (218, 1161))
        self.wait_menu(why='取消切替后返回编成菜单')

    def close_leftover_dialog(self):
        texts = _texts(self.dev.shoot(), self.dev.ocr)
        if _find(texts, '決定', y_min=1100):
            self._cancel_switch(texts)

    def ensure_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f'未知培育模式 {mode}')
        self._confirmed = None
        _, page = self.wait_menu(why=_MENU + '页')
        if page['mode'] == mode:
            return page
        if not page['buttons']['switch']:
            raise FormationWriteError('没找到「プロデュース切替」')
        texts = self._open_switch(page)
        state = read_switch_dialog(texts)[mode]
        if state['state'] == unlocks.LOCKED:
            self._cancel_switch(texts)
            raise ModeLocked(f'modes.{mode}', state['hint'])
        dispatch(self.dev.click, MODE_BANNERS[mode])
        self.dev.sleep(.8)
        dispatch(self.dev.click, _center(_find(texts, '決定', y_min=1100)))
        _, page = self.wait_menu(lambda m: m['mode'] == mode, why=f'模式切到{MODE_NAMES[mode]}')
        unlocks.record(f'modes.{mode}', unlocks.OPEN)
        return page

    def ensure_tab(self, tab):
        self._confirmed = None
        _, page = self.wait_menu(why=_MENU + '页')
        if page['tab'] == tab:
            return page
        name = TAB_NAMES[tab]
        for _ in range(ARROW_RETRIES + 1):
            dispatch(self.dev.click, page['buttons'][f'{tab}_tab'])
            with suppress(FormationWriteError):
                return self.wait_menu(lambda m: m['tab'] == tab, why=f'{name}页签')[1]
        raise FormationWriteError(f'点了 {ARROW_RETRIES + 1} 次{name}页签仍未切换')

    def _stable_number(self):
        _, previous = self.wait_menu(why=_MENU + '页')
        for _ in range(SET_REREADS):
            self.dev.sleep(WAIT_GAP)
            _, page = self.wait_menu(why=_MENU + '页')
            if previous['number'] == page['number']:
                return page, True
            previous = page
        return previous, False

    def _dots_reached(self, want, seen):
        consecutive = 0
        for _ in range(DOT_POLLS):
            self.dev.sleep(DOT_GAP)
            image = self.dev.shoot()
            if _dot_number(image) != want or not _same_menu_page(seen, image):
                consecutive = 0
                continue
            if consecutive * DOT_GAP >= DOT_HOLD:
                _, _, page = self.look()
                if page and page['number'] == want and _dot_number(self.dev.shoot()) == want:
                    return page
                break
            consecutive += 1

    def _current(self):
        cached, self._confirmed = self._confirmed, None
        if cached:
            page, labels, prior = cached
            image = self.dev.shoot()
            if _dot_number(image) == page['number'] and _same_menu_page(prior, image):
                self.last_texts = labels
                return page, True
        return self._stable_number()

    def _turn(self, cur, dest, *, checking=False):
        delta = 1 if dest > cur else -1
        arrow = ARROWS['next' if delta > 0 else 'prev']
        for attempt in range(ARROW_RETRIES + 1):
            seen = self._last_img
            dispatch(self.dev.click, arrow)
            if self.fast_steps and not checking and not attempt:
                if reached := self._dots_reached(cur + delta, seen):
                    return reached, True
            try:
                self.wait_menu(lambda m: m['number'] != cur, why=f'编成号从 {cur} 变')
                break
            except FormationWriteError:
                if checking:
                    break
                if attempt == ARROW_RETRIES:
                    raise
                # 超时后有可能已经换页。只在仍是原编号时才补点。
                if self._stable_number()[0]['number'] != cur:
                    break
        return self._stable_number()

    def ensure_set(self, number):
        if not 1 <= number <= 20:
            raise ValueError('编成号要在 1–20')
        page, stable = self._current()
        verify = not stable
        for _ in range(SET_MAX_TAPS):
            current = page['number']
            if current != number:
                page, stable = self._turn(current, number)
                verify |= not stable or page['number'] != current + (1 if number > current else -1)
                continue
            if verify:
                # 动画跳号、连翻或读数抖动时，邻号和目标号须按顺序重新读稳。
                neighbor = number - 1 if number > 1 else 2
                for src, dst in ((number, neighbor), (neighbor, number)):
                    page, stable = self._turn(src, dst, checking=True)
                    if not stable or page['number'] != dst:
                        raise FormationWriteError(f'编成号读数不可信，往返核对 {number} 号失败')
            self._confirmed = page, self.last_texts, self._last_img
            return page
        raise FormationWriteError(f'点了 {SET_MAX_TAPS} 次箭头还没到编成 {number}')


def _plain(title):
    return re.sub(r'[+\s]', '', unicodedata.normalize('NFKC', title)).rstrip('十')


def slot_title_matches(img, slot, key):
    """只接受本格上方文字和该卡主表名称匹配，强化记号与空白不参与比对。"""
    if getattr(img, 'ndim', 0) < 2 or not 0 <= slot < len(MEMORY_ICON_X):
        return False
    from agent.production.vision.ocr import ocr
    from agent.production.state.catalog import catalog

    x = MEMORY_ICON_X[slot]
    try:
        title = _plain(''.join(t for t, _ in ocr(img[290:345, x - 20:x + 150])))
        return bool(title) and any(str(row.get('id', '')).endswith(key) and _plain(row['name']) == title
                                   for row in catalog().rows('ProduceCard'))
    except _pass_through():
        raise
    except Exception as exc:
        logger.warning('回忆第 %d 格无法按名称确认，%s', slot + 1, exc)
        return False


def read_memory_icons(img):
    from agent.production.vision.memory_icons import read_icon

    result = []
    for slot, x in enumerate(MEMORY_ICON_X):
        icon = img[MEMORY_ICON_Y:MEMORY_ICON_Y + MEMORY_ICON_SIZE, x:x + MEMORY_ICON_SIZE]
        if cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).std() < MEMORY_EMPTY_STD:
            result.append(dict(slot=slot, empty=True, known=False, card=None))
            continue
        info = dict(read_icon(icon), slot=slot)
        if not info['known'] and info.get('card'):
            if info.get('margin') is not None and info['margin'] >= 6 and info['score'] <= 30:
                info['known'] = True
            elif slot_title_matches(img, slot, info['card']):
                info.update(known=True, by_title=True)
        result.append(info)
    return result


def _icon_keys(reads):
    return [r.get('card') if r.get('known') else None for r in reads]


def _settle_icons(dev, tries=12, *, read_icons=None):
    from .formation_writer import settle_reads

    reader = read_icons or read_memory_icons
    return settle_reads(lambda: reader(dev.shoot()), _icon_keys, tries=tries, gap=WAIT_GAP, sleep=dev.sleep) or []


def _wanted(plan):
    from agent.production.vision.memory_icons import card_key

    return [card_key(c['card_id']) for c in (plan.get('memory') or {}).get('chosen') or [] if c.get('card_id')]


def _verified_icons(dev, plan):
    reads = list(_settle_icons(dev))
    unknown = [i for i, r in enumerate(reads) if not r.get('known') and not r.get('empty')]
    if unknown and (keys := sorted({key for key in _wanted(plan) if key})):
        image = dev.shoot()
        for slot in unknown:
            if key := next((k for k in keys if slot_title_matches(image, slot, k)), None):
                reads[slot] = dict(reads[slot], known=True, by_title=True, card=key)
    return reads


def memory_diff(plan, reads):
    return fix_plan(_icon_keys(reads), _wanted(plan))


def support_diff(plan, page):
    own = (plan.get('support') or {}).get('own') or []
    return fix_plan([s.get('support_card_id') for s in page['slots']], [s['support_card_id'] for s in own])


def read_param_totals(img, texts):
    if img is None or not all(_find(texts, t, y_min=165, y_max=210) for t in ('ダンス', '体力')):
        return None
    from agent.production.vision.ocr import ocr_boxes

    values = {}
    for key, x in _STATS.items():
        crop = img[200:246, x - 55:x + 55]
        digits = next((hit[1] for scale in (2, 3) for t, *_ in ocr_boxes(crop, scale=scale)
                       if (hit := re.fullmatch(r'[+＋](\d+)', t.replace(' ', '')))), None)
        if digits is None:
            return None
        values[key] = int(digits)
    return values


def check_memory_totals(dev, plan):
    chosen = (plan.get('memory') or {}).get('chosen') or []
    if len(chosen) != 4 or any(c.get('locate') != 'content' or not isinstance(c.get('stats'), dict) for c in chosen):
        logger.info('没有四份独立参数，只核了卡')
        return None
    want = {key: sum(int(c['stats'].get(key) or 0) for c in chosen) for key in _STATS}
    img = dev.shoot()
    got = read_param_totals(img, _texts(img, dev.ocr)) if dev.ocr else None
    if got is None:
        return None
    if got != want:
        dev.snap(img, 'memory-totals-mismatch')
        logger.warning('回忆参数合计 %s 与方案 %s 对不上，同名卡可能为不同份', got, want)
        return False
    logger.info('回忆参数合计与方案对上 %s', got)
    return True


def _fingerprint(kind, value):
    if kind == 'memory':
        return [r.get('card') if r.get('known') else None if r.get('empty') else '?' for r in value]
    return [slot.get('support_card_id') for slot in value['slots']]


def _apply(kind, read, diff, update, *, blank_only, dry_run, on_write):
    """整页复核后才交回动作。重试时按现有卡逐份扣除。"""
    from .formation_survey import memory_row, support_row

    label = TAB_NAMES[kind]
    row = support_row if kind == 'support' else memory_row
    before = read()
    if before is None:
        raise FormationWriteError(f'不在{label}编成页')
    moves = diff(before)
    if dry_run:
        return [dict(slot=slot, to=key, dry_run=True) for slot, key in moves]
    changes = []
    if moves:
        if blank_only and row(before)[0]:
            raise FormationWriteError(f'{label}编成位已经有卡，未获覆盖许可，请指定允许覆盖的编号或换空位')
        undo = on_write() if on_write else None
        if undo is not None:
            original = _fingerprint(kind, before)
        try:
            changes = update()
        except _pass_through():
            raise
        except Exception:
            # 可选回调只维护调用方的原有记录。未能确认整组未变时，不能撤销部分写入的记录。
            if undo is not None:
                try:
                    after = read()
                except _pass_through():
                    raise
                except Exception as exc:
                    logger.warning('写入中断后未能回读 %s', exc)
                else:
                    if after is not None and _fingerprint(kind, after) == original:
                        undo()
            raise
    current = read()
    left = diff(current) if current is not None else ['读不到']
    if left:
        raise FormationWriteError(f'{label}写完回读还差 {left}')
    return changes


def write_support(dev, plan, *, read_formation, read_list, dry_run=False, blank_only=False, on_write=None):
    from .formation_writer import _settled_step2

    read = partial(_settled_step2, dev, read_formation, view='formation')
    update = partial(fix_support, dev, plan, read_formation=read_formation, read_list=read_list, view='formation')
    return _apply('support', read, partial(support_diff, plan), update, dry_run=dry_run, blank_only=blank_only, on_write=on_write)


def write_memory(dev, plan, make_picker, *, dry_run=False, blank_only=False, on_write=None, positions=None):
    update = partial(fix_memory, dev, plan, read_icons=read_memory_icons, make_picker=make_picker, slots=MEMORY_TILES,
                     positions=positions)
    changes = _apply('memory', partial(_verified_icons, dev, plan), partial(memory_diff, plan), update,
                     dry_run=dry_run, blank_only=blank_only, on_write=on_write)
    if not dry_run:
        try:
            check_memory_totals(dev, plan)
        except _pass_through():
            raise
        except Exception as exc:
            logger.warning('参数合计核对失败，只核了卡 %s', exc)
    return changes


def run(dev, plan, mode, *, what=('support', 'memory'), make_picker=None, read_formation=None, read_list=None,
        blank_only=(), dry_run=False, on_write=None, memory_positions=None):
    menu = Menu(dev)
    menu.open()
    menu.ensure_mode(mode)
    changes = {}
    for kind in what:
        number = (plan.get(kind) or {}).get('set')
        if not number:
            raise FormationWriteError(f'方案里没有 {kind}.set（编成号）')
        menu.ensure_tab(kind)
        menu.ensure_set(int(number))
        options = dict(blank_only=kind in blank_only, dry_run=dry_run, on_write=partial(on_write, kind, int(number)) if on_write else None)
        if kind == 'memory':
            changes[kind] = write_memory(dev, plan, make_picker, positions=memory_positions, **options)
        else:
            changes[kind] = write_support(dev, plan, read_formation=read_formation, read_list=read_list, **options)
    return changes


def back_to(dev, where):
    """回忆扫描关闭选择页后，恢复原来的模式与组号。"""
    menu = Menu(dev)
    if where.get('mode') and where.get('used_mode') and where['mode'] != where['used_mode']:
        menu.ensure_mode(where['mode'])
    menu.ensure_tab('memory')
    menu.ensure_set(where['set'])


def _scan_target(menu, kind, where, target):
    requested_mode, requested_set = target
    origin = where['mode'], where['set']
    if (requested_mode, requested_set) == origin:
        return
    try:
        if requested_mode != where['mode']:
            menu.ensure_mode(requested_mode)
            menu.ensure_tab(kind)
        menu.ensure_set(requested_set)
    except FormationWriteError as exc:
        # 仅库存扫描可以留在当前组。记下实际所在的组，供扫描器判断属性是否受其他格影响。
        if isinstance(exc, ModeLocked):
            unlocks.record(exc.feature, unlocks.LOCKED, exc.hint)
        menu.close_leftover_dialog()
        actual = menu.ensure_tab(kind)
        requested_mode, requested_set = actual.get('mode'), actual.get('number')
    if (requested_mode, requested_set) != origin:
        where.update(used=requested_set, used_mode=requested_mode)


def open_picker(dev, kind, *, ready, read_formation=None, use_set=None):
    """打开第一格供库存读取。列表内部导航、恢复筛选与取消交给原扫描器。"""
    menu = Menu(dev)
    menu.open()
    page = menu.ensure_tab(kind)
    where = dict(mode=page.get('mode'), set=page.get('number'), used=None, used_mode=None)
    if use_set is not None and (target := use_set(where['mode'])) is not None:
        _scan_target(menu, kind, where, target)
    if kind == 'memory':
        reads = _settle_icons(dev) if use_set is not None else []
        where['empty'] = bool(reads) and all(r.get('empty') for r in reads)
        point = MEMORY_TILES[0]
    else:
        from .formation_writer import _settled_step2

        support = _settled_step2(dev, read_formation, view='formation')
        if not support or not support.get('slots'):
            raise FormationWriteError('读不到支援卡编成页的格子')
        point = support['slots'][0]['center']
    for attempt in range(PICKER_TRIES):
        if attempt in (0, PICKER_TRIES // 2):
            dispatch(dev.click, point)
        dev.sleep(1.5)
        if ready(dev.shoot()):
            return where
    if where['used']:
        try:
            back_to(dev, where)
        except _pass_through():
            raise
        except Exception as exc:
            logger.warning('选择页未开启，恢复原编成失败 %s', exc)
    raise FormationWriteError(f'点{TAB_NAMES[kind]}格没打开选择列表')
