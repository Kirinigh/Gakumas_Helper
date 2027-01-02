"""开局头像与自有支援卡的可选预筛。选中后的卡号仍由编成方复核。

布局、识别阈值和动作约定参考 matto49/hiro-gakumas-hero df0d2ae9
produce/card_search_filter.py（AGPL-3.0-or-later，原思路来自侠客的编成时提前筛选）。
"""

import re
import logging
import sqlite3

import cv2
import numpy as np

from agent.production import preferences
from agent.production.vision.textnorm import fold

from .ops import dispatch

log = logging.getLogger(__name__)
ENV = 'GKH_CARD_SEARCH_FILTER'
IDOL_ENTRY = (269, 746)
AVATAR_AREA = (270, 185, 666, 580)
AVATAR_MIN, AVATAR_MARGIN = .74, .055
POLL_GAP, POLL_TRIES = .35, 4
TYPES = dict(vocal=('ボーカル',), dance=('ダンス',), visual=('ビジュアル',), assist=('アシスト',))
TYPE_ALIASES = {'vo': 'vocal', 'da': 'dance', 'vi': 'visual'}
TYPE_COLS, TYPE_ROWS = (82, 398), (704, 778)
ENTRY_BOX = (465, 1048, 585, 1092)
POPUP_TITLE = ('ソート・フィルタ',)
POPUP_TITLE_AREA = (25, 300, 400, 450)
CANCEL_AREA = (145, 1110, 310, 1210)
DECIDE_AREA = (440, 1110, 610, 1210)
TYPE_GROUP_AREA = (37, 600, 220, 657)
TYPE_CLEAR_AREA = (420, 610, 545, 665)
FILTER_TAB_AREA = (430, 996, 618, 1060)
FILTER_TAB = (515, 1028)
POPUP_SWIPE = (350, 495, 350, 900)
SWIPE_DURATION, SWIPE_HOLD = .3, .3
_DOTS = str.maketrans('', '', '・·•･.')


class SearchFilterError(RuntimeError):
    """筛选层仍可能覆盖列表，调用方不可继续按卡格操作。"""


def enabled(kind):
    value = preferences.get(ENV, '').lower().strip()
    return value in {'1', 'on', 'all', 'yes', 'true'} or kind in {s.strip() for s in value.split(',')}


def _fold(text):
    return fold(text).lstrip('✓✔√').translate(_DOTS)


def _inside(point, bounds):
    x, y = point
    return bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]


def _point(frame, names, area):
    words = set(map(_fold, names))
    return next((t.rect.center for t in frame.texts if _inside(t.rect.center, area) and _fold(t.text) in words), None)


def _poll(shoot, sleep, read, tries=POLL_TRIES):
    for _ in range(tries):
        sleep(POLL_GAP)
        frame = shoot()
        if result := read(frame):
            return frame, result
    return frame, None


def avatar_dir():
    from agent.production.paths import resource

    return resource('assets/pack/ui/idol_filter')


def character_of(skin_id):
    from .idol_select import card_key

    code = card_key(skin_id).partition('-')[0]
    return code if re.fullmatch('[a-z0-9]{4}', code) else None


def avatar_template(character):
    file = avatar_dir() / f'{character}.png'
    return cv2.imread(str(file), cv2.IMREAD_GRAYSCALE) if file.is_file() else None


def avatar_position(img, face):
    """峰值附近半个模板的命中属于同一格，其余任一格都要有足够分差。"""
    x0, y0, x1, y1 = AVATAR_AREA
    patch = img[y0:y1, x0:x1]
    height, width = face.shape[:2]
    if height > patch.shape[0] or width > patch.shape[1]:
        return None
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(patch, face, cv2.TM_CCOEFF_NORMED)
    scores[~np.isfinite(scores)] = -1
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < AVATAR_MIN:
        return None
    dx, dy = width // 2, height // 2
    scores[max(y-dy, 0):y+dy+1, max(x-dx, 0):x+dx+1] = -1
    if best - float(scores.max()) >= AVATAR_MARGIN:
        return x0 + x + dx, y0 + y + dy


def _step1(frame):
    from agent.production.runtime import nav

    return all(nav.find(frame, key) is not None for key in ('Produce.TextStepIndicator1', 'Produce.ButtonPIdolOverview'))


def avatar_menu(frame):
    return any(_inside(t.rect.center, (350, 625, 545, 680)) and re.search(r'\bALL$', t.text.strip(), re.I) for t in frame.texts)


def idol_filter_entry(frame):
    for row in frame.texts:
        token = _fold(row.text)
        x, y = row.rect.center
        if 723 <= y <= 773 and (454 <= x <= 612 and token.endswith('特訓段階') or 325 <= x <= 455 and token.startswith('プラン')):
            return IDOL_ENTRY


def _hsv(region):
    return cv2.split(cv2.cvtColor(region, cv2.COLOR_BGR2HSV))


def idol_filter_applied(img):
    h, s, v = _hsv(img[725:755, 230:310])
    lit = (h >= 4) & (h <= 27) & (s >= 150) & (v >= 190)
    return bool(min(lit[:5, 18:58].mean(), lit[13:29, :5].mean()) > .35)


def apply_idol(rt, skin_id):
    def skip(reason):
        log.info('偶像 %s 未预筛，沿用一览查找。%s', skin_id, reason)
        return False

    role = character_of(skin_id)
    face = avatar_template(role) if role else None
    if face is None:
        return skip('缺少头像')
    shot = rt.screen.shot
    frame = shot()
    if not _step1(frame) or frame.has_dialog:
        return skip('未确认开局第 1 步')
    if not avatar_menu(frame):
        entry = idol_filter_entry(frame)
        if entry is None:
            return skip('未定位入口')
        dispatch(rt.device.tap, entry)
        frame, opened = _poll(shot, rt.sleep, avatar_menu)
        if not opened:
            return skip('未见头像列表')
    portrait = avatar_position(frame.img, face)
    dispatch(rt.device.tap, portrait or IDOL_ENTRY)
    if portrait is None:
        _, closed = _poll(shot, rt.sleep, lambda f: not avatar_menu(f))
        if not closed:
            raise SearchFilterError('头像无法唯一定位，筛选下拉也没关上')
        return skip('头像无法唯一定位，已收起下拉')
    frame, applied = _poll(shot, rt.sleep, lambda f: not avatar_menu(f) and _step1(f) and idol_filter_applied(f.img))
    if applied:
        return True
    if avatar_menu(frame) or not _step1(frame):
        raise SearchFilterError('偶像筛选后未回到第 1 步')
    return skip('未显示已筛选标记')


def support_type(target, attr=None):
    from agent.production.state.catalog import CatalogUnavailable
    from agent.production.state.context import catalog

    try:
        value = catalog().one('SupportCard', target).get('type')
    except (CatalogUnavailable, KeyError, sqlite3.Error, OSError, TypeError, ValueError):
        value = None
    master = str(value).rpartition('_')[2].lower()
    plan = str(attr).rpartition('_')[2].lower()
    plan = TYPE_ALIASES.get(plan, plan)
    if master in TYPES:
        return master if plan not in TYPES or plan == master else None
    return plan if plan in TYPES else None


def _title(frame):
    if _point(frame, POPUP_TITLE, POPUP_TITLE_AREA):
        return True
    return frame.has_dialog and _fold((frame.dialog or {}).get('title') or '') == _fold(POPUP_TITLE[0])


def support_popup(frame):
    return _title(frame) and _point(frame, ('キャンセル',), CANCEL_AREA) is not None


def _has_title(frame):
    return _title(frame) or any(_fold(POPUP_TITLE[0]) in _fold(t.text) for t in frame.texts)


def checkbox(img, x, y):
    h, s, v = _hsv(img[y-10:y+10, x-10:x+10])
    if ((h >= 4) & (h <= 30) & (s >= 140) & (v >= 170)).mean() > .42:
        return True
    if ((s < 47) & (v >= 139) & (v < 235)).mean() > .38:
        return False


def support_options(frame):
    if not support_popup(frame) or not _point(frame, ('タイプ',), TYPE_GROUP_AREA):
        return None
    options = {}
    for i, (kind, words) in enumerate(TYPES.items()):
        x, y = TYPE_COLS[i % 2], TYPE_ROWS[i // 2]
        if not _point(frame, words, (x+36, y-27, x+202, y+27)):
            return None
        checked = checkbox(frame.img, x, y)
        if checked is None:
            return None
        options[kind] = checked, (x, y)
    return options


def active_support_tab(img):
    h, s, v = _hsv(img[1062:1066, 110:600])
    underline = (h >= 6) & (h <= 27) & (s >= 130) & (v >= 190)
    left, right = underline[:, :175].mean(), underline[:, 310:].mean()
    if left > .65 and right < .2:
        return 'sort'
    if right > .65 and left < .2:
        return 'filter'


def _to_frame(img):
    from agent.production.runtime.frame import Frame

    if img is None:
        img = np.zeros((1280, 720, 3), np.uint8)
    elif img.shape[:2] != (1280, 720):
        img = cv2.resize(img, (720, 1280), interpolation=cv2.INTER_CUBIC)
    return Frame(img, 0.)


def skip_support(target, why):
    log.info('支援卡 %s 沿用逐屏查找。%s', target, why)
    return False


def skip_restore(why):
    log.warning('支援卡类型未还原，可在「ソート・フィルタ」中改回。%s', why)
    return False


class _SupportFilter:
    """一次打开、核对和关闭。原勾选仅在成功提交第一次更改后交还编成方。"""

    def __init__(self, dev, skip):
        self.dev = dev
        self.skip = skip

    def read(self, check, tries=POLL_TRIES):
        return _poll(lambda: _to_frame(self.dev.shoot()), self.dev.sleep, check, tries)

    def closed(self):
        return self.read(lambda frame: not _has_title(frame))

    def tap(self, point):
        dispatch(self.dev.click, point)

    def cancel(self, frame, why):
        if not support_popup(frame):
            raise SearchFilterError(f'支援卡筛选弹窗认不全，无法取消。{why}')
        self.tap(_point(frame, ('キャンセル',), CANCEL_AREA))
        if not self.closed()[1]:
            raise SearchFilterError(f'支援卡筛选弹窗取消后没关。{why}')
        return self.skip(why)

    def options(self, frame):
        known = support_options(frame)
        if known:
            return frame, known
        active = active_support_tab(frame.img)
        if active != 'filter':
            point = _point(frame, ('フィルタ',), FILTER_TAB_AREA)
            if not point and active != 'sort':
                return frame, None
            self.tap(point or FILTER_TAB)
            frame, known = self.read(support_options)
        if not known and support_popup(frame) and active_support_tab(frame.img) == 'filter':
            # 弹窗保留上次的滚动位置。
            for _ in range(2):
                self.dev.swipe(*POPUP_SWIPE, SWIPE_DURATION, SWIPE_HOLD)
                frame, known = self.read(support_options, 2)
                if known or not support_popup(frame):
                    break
        return frame, known

    def apply(self, controls, desired, saved=None):
        entry = controls.get('filter')
        if not entry or not _inside(entry, ENTRY_BOX):
            return self.skip('无法确认列表排序入口')
        self.tap(entry)
        frame, opened = self.read(support_popup)
        if not opened:
            if _has_title(frame):
                raise SearchFilterError('支援卡筛选弹窗认不全')
            return self.skip('没看到筛选弹窗')
        frame, options = self.options(frame)
        if not options:
            return self.cancel(frame, '无法核实全部四项')
        original = {key: value[0] for key, value in options.items()}
        if original != desired:
            clear = _point(frame, ('全解除',), TYPE_CLEAR_AREA) if not any(desired.values()) else None
            if clear:
                self.tap(clear)
            else:
                # 先加再减，避免中途清空。
                for key in sorted(desired, key=desired.get, reverse=True):
                    if original[key] != desired[key]:
                        self.tap(options[key][1])
                        self.dev.sleep(.22)

            def matches(current):
                observed = support_options(current)
                return observed and all(observed[k][0] == desired[k] for k in TYPES)

            frame, verified = self.read(matches)
            if not verified:
                return self.cancel(frame, '勾选结果不符')
        confirm = _point(frame, ('決定',), DECIDE_AREA)
        if not confirm:
            return self.cancel(frame, '缺少決定按钮')
        self.tap(confirm)
        frame, done = self.closed()
        if not done:
            return self.cancel(frame, '決定后弹窗没关')
        if saved is not None and not saved and original != desired:
            saved.update(original)
        return True


def apply_support(dev, controls, target, attr=None, saved=None):
    kind = support_type(target, attr)
    if not kind:
        return skip_support(target, '主数据或方案不能确定类型')
    popup = _SupportFilter(dev, lambda why: skip_support(target, why))
    return popup.apply(controls, {k: k == kind for k in TYPES}, saved)


def restore_support(dev, controls, before):
    return _SupportFilter(dev, skip_restore).apply(controls, {k: bool(before.get(k)) for k in TYPES})
