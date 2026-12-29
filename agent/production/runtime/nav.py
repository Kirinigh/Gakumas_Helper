"""当前 Maa 任务内的回首页导航，每次观察至多交出一个动作。

页面依据、位置与时间窗口对照 matto49/hiro-gakumas-hero df0d2ae9
runtime/nav.py (AGPL-3.0-or-later)。不另开设备或重启任务。
"""

import time
import logging

import cv2
import numpy as np

from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.base import DeviceError

logger = logging.getLogger(__name__)
HOME_TIMEOUT = 60.0
SKIP_SETTLE_S = 8.0
HOME_BUTTONS = ('Common.ButtonHome', 'Common.ButtonToolbarHome', 'Common.ButtonIconClose')
DARK_TOOLBAR_HOME = ('Common.ButtonToolbarHome', .75, (0, 1140, 200, 140))
IDOL_LIST_BACK = (85, 1210)
TOWER_BACK = '一覧に戻る'
_PHOTO_SAVING = object()
_TITLE = object()


def find(f, name, **kw):
    from agent.production.vision.ui_templates import tpl

    return tpl(name).find(f.img, **kw)


def tap_match(rt, m):
    rt.device.tap(*m.rect.center)


def at_home(f):
    return find(f, 'Daily.ButtonHomeCurrent') is not None


def home_button(f):
    for name in HOME_BUTTONS:
        if (hit := find(f, name)) is not None:
            return hit
    # 深底工具栏只在左下角用原来的低阈值。
    name, threshold, region = DARK_TOOLBAR_HOME
    return find(f, name, threshold=threshold, region=region)


def at_title_screen(f):
    from agent.production.runtime.finish import at_title

    words = [t.text for t in f.texts]
    return at_title(words) and any('タップで表示' in s or 'TAPTOSTART' in s.upper().replace(' ', '') for s in words)


def _tower_result(f):
    from agent.production.runtime.tower import is_result_overlay

    back = next((t for t in f.texts if TOWER_BACK in t.text.replace(' ', '') and t.rect.center.y > 1000), None)
    hidden = back is not None and is_result_overlay(''.join(t.text for t in f.texts))
    return (None if hidden else back), hidden


def tower_back(f):
    return _tower_result(f)[0]


def _produce_menu_key(img):
    """右下深底的三条亮线是培育菜单。避免把初、NIA 排名当作塔结算。"""
    if getattr(img, 'ndim', None) != 3:
        return False
    h, w = img.shape[:2]
    key = img[h * 1160 // 1280:h * 1250 // 1280, w * 640 // 720:w * 670 // 720]
    if not key.size:
        return False
    rows = cv2.cvtColor(key, cv2.COLOR_BGR2GRAY).mean(axis=1)
    edges = np.diff((rows > 200).astype(np.int8), prepend=0)
    return np.count_nonzero(edges == 1) >= 3 and np.median(rows) < 100


def _tower_ranking_next(f):
    if not any('次へ' in t.text for t in f.texts):
        return None
    boxes = [(t.text, tuple(t.rect)) for t in f.texts]
    if any('合格' in s or '再挑戦' in s or (x > 250 and bottom < 230) for s, (x, _, _, bottom) in boxes):
        return None
    if _produce_menu_key(f.img):
        return None
    from agent.production.vision.tower import tower_page

    hit = tower_page(f.img, boxes) or tower_page(f.img, boxes, in_tower=True)
    if hit and hit[0] == 'TOWER_RANKING' and not hit[1].get('failed') and hit[1].get('next'):
        return tuple(hit[1]['next'])


def _home_move_ok(f):
    from agent.production.loop.resume_rules import HOME_MOVE_OK, is_home_move_confirm

    if is_home_move_confirm([t.text for t in f.texts]):
        return next((tuple(t.rect.center) for t in f.texts if t.rect.center.y > 1000 and 'OK' in t.text.upper()), HOME_MOVE_OK)


def _idol_list_back(f):
    if all(any(word in t.text for t in f.texts) for word in ('現在状態', 'おすすめ効果')):
        return IDOL_LIST_BACK


def _photo_step(f):
    from agent.production.runtime import photo_pick

    if photo_pick.mode() == 'stop':
        return None
    words = [t.text.replace(' ', '') for t in f.texts]
    if photo_pick.is_saving(words):
        return _PHOTO_SAVING
    if photo_pick.is_photo_confirm(words):
        return next((t.rect.center for t in f.texts if t.rect.center.y > 1000 and '決定' in t.text), (500, 1157))
    if photo_pick.is_photo_page(words):
        return next((t.rect.center for t in f.texts if t.text.replace(' ', '') == '次へ'), (360, 1157))


def _login_bonus_step(f):
    from agent.production.vision.quick import has_purchase_words
    from agent.production.loop.date_change import BLANK_TAP, is_login_bonus

    words = [t.text.replace(' ', '') for t in f.texts]
    if any(map(is_login_bonus, words)) and not has_purchase_words(words):
        return BLANK_TAP


def goto_home(rt, timeout=HOME_TIMEOUT):
    """由 drive 保留中断、演出及停止权。标题下载另计，不能将标题帧交给开局。"""
    from agent.production.runtime import finish, scenes

    clock = getattr(rt, 'clock', None) or time.monotonic
    settled_at = float('-inf')

    def step(frame):
        nonlocal settled_at
        if at_home(frame):
            return frame if clock() >= settled_at else None
        if at_title_screen(frame):
            return _TITLE
        # 复用塔已有的重试、排名更新遮罩识别，不能点其后的返回或首页。
        back, covered = _tower_result(frame)
        if covered:
            return None
        if (move := _home_move_ok(frame)) is not None:
            rt.device.tap(*move)
        elif (button := home_button(frame)) is not None:
            tap_match(rt, button)
        elif back is not None:
            rt.device.tap(*back.rect.center)
        else:
            for resolve in (_tower_ranking_next, _idol_list_back, _photo_step, _login_bonus_step):
                point = resolve(frame)
                if point is not None:
                    if point is not _PHOTO_SAVING:
                        rt.device.tap(*point)
                    return None
            if scenes.commu_skip(rt, frame):
                # 生日剧情跳过后首页会先露出，随后才有活动遮罩。
                settled_at = clock() + SKIP_SETTLE_S
            else:
                scenes.first_run_settings(rt, frame)
        return None

    for attempt in range(3):
        result = rt.drive(step, timeout, '回首页')
        if result is not _TITLE:
            return result
        if attempt == 2:
            raise ResumeBlocked('回不到首页：点了两次还停在游戏标题页')
        finish.leave_title(rt)


def recover_forced_title(shoot, tap, *, rt=None):
    from agent.production.produce.ops import ocr_boxes
    from agent.production.runtime.frame import Frame
    from agent.production.vision.classify import classify
    from agent.production.loop.date_change import DataLinkBlocked, recover_to_home

    def locate(img):
        button = home_button(Frame(img, 0.))
        return None if button is None else tuple(map(int, button.center))

    try:
        return recover_to_home(shoot, tap, ocr_boxes, lambda img: classify(img).name == 'home', home_button=locate, rt=rt)
    except (DataLinkBlocked, DeviceError) as exc:
        logger.warning('日切后无法返回首页，未恢复原任务。%s', exc)
        return False


def recover_date_change_home(rt):
    return recover_forced_title(lambda: rt.screen.shot().img, rt.device.tap, rt=rt)
