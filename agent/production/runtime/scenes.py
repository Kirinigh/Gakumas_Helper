"""培育非弹窗场景。行为与定位参考 Hiro df0d2ae9 runtime/scenes.py (AGPL-3.0-or-later，KAA 派生部分 GPL-3.0)。"""

import re
import logging

from agent.production.loop.advance import BLOCK_WORDS
from agent.production.loop.game_app import is_landscape
from agent.production.runtime.frame import screen_texts
from agent.production.loop.skip_settings import is_ok_text

logger = logging.getLogger(__name__)
TAP_NEXT = "TAPで次へ"
TAP_NEXT_MIN_Y = 1000
TAP_NEXT_GAP_S = 1.5
NEXT_GOAL = re.compile(r"(ボーカル|ダンス|ビジュアル|Vo|Da|Vi)\D{0,2}\d{2,4}以上")
NEXT_GOAL_TALK_TAP = (360, 1030)
NEXT_GOAL_BLOCK = ("キャンセル", "購入", "ジュエル", "破棄", "決定")
NEXT_GOAL_BUTTONS = ("はい", "いいえ")
FIRST_RUN_SETTINGS = (("サポートイベント設定", "強化済みで獲得する"), ("スキップ確認", None))
SCREEN_W = 720
OK_MIN_X = 450


def _track(frame):
    height, width = frame.img.shape[:2]
    return width, height, [(word.text, tuple(word.rect.center)) for word in frame.texts]


def live_start(rt, frame) -> bool:
    if not is_landscape(frame.img):
        return False
    from agent.production.runtime import live_mode

    # 驱动保留本局选择的演出模式，所有输入仍经过运行时的点击检查。
    action = live_mode.driver().step(*_track(frame), rt.device.tap, lambda: _track(rt.screen.shot()), img=frame.img)
    return action not in (None, "watched", "noted")


def _labels(frame):
    return [row.text.replace(" ", "") for row in frame.texts]


def _advance_line(rt, marker, point, verify=None) -> bool:
    now = rt.clock() if callable(getattr(rt, "clock", None)) else None
    last = getattr(rt, marker, None)
    if last is not None and now is not None and now - last < TAP_NEXT_GAP_S:
        return True
    if verify is not None and not verify(screen_texts(rt.screen.shot().img)):
        return False
    rt.device.tap(*point)
    setattr(rt, marker, now)
    return True


def _next_button(rows):
    return next((row for row in rows if TAP_NEXT in row.text.replace(" ", "") and row.rect.center.y > TAP_NEXT_MIN_Y), None)


def tap_next(rt, frame) -> bool:
    button = _next_button(frame.texts)
    if button is None:
        return False
    others = [row.text.replace(" ", "") for row in frame.texts if row is not button]
    if any(word in label for word in BLOCK_WORDS if word != "次へ" for label in others):
        return False
    return _advance_line(rt, "_tap_next_at", button.rect.center, _next_button)


def next_goal_talk(rt, frame) -> bool:
    labels = _labels(frame)
    if "NEXT" not in labels or not any(map(NEXT_GOAL.search, labels)):
        return False
    # 台词里的「はい」不是按钮，必须独立成框才阻止翻页。
    if any(label in NEXT_GOAL_BUTTONS or any(word in label for word in NEXT_GOAL_BLOCK) for label in labels):
        return False
    return _advance_line(rt, "_next_goal_at", NEXT_GOAL_TALK_TAP)


def commu_skip(rt, frame) -> bool:
    labels = [row.text.upper() for row in frame.texts]
    if not any("早送" in label for label in labels) or not any(mark in label for label in labels for mark in ("ログ", "AUT", "SKI")):
        return False
    fresh = screen_texts(rt.screen.shot().img)
    if not any("早送" in row.text for row in fresh):
        return False
    for row in fresh:
        point = row.rect.center
        if "SKI" in row.text.upper() and point.x < 360 and point.y > 1120:
            rt.device.tap(*point)
            return True
    return False


def _reported(rt, detail):
    if getattr(rt, "session", None) is not None:
        rt.session.recover("dialog", detail)
    return True


def first_run_settings(rt, frame) -> bool:
    for title, preferred in FIRST_RUN_SETTINGS:
        if any(title in row.text for row in frame.texts):
            break
    else:
        return False
    if preferred is None:
        from agent.production.runtime import unread_story

        if unread_story.stopping():
            return unread_confirm(rt)
    rows = screen_texts(rt.screen.shot().img)
    if preferred:
        option = next((row for row in rows if preferred in row.text), None)
        if option is not None:
            rt.device.tap(*option.rect.center)
            rt.sleep(0.5)
    ok = next((row for row in rows if row.text.strip() == "決定" or is_ok_text(row.text)), None)
    if ok is None:
        return False
    rt.device.tap(*ok.rect.center)
    return _reported(rt, f"一次性设置「{title}」选「{preferred}」")


def unread_confirm(rt) -> bool:
    """未读确认遵循当前剧情选项，取消按钮缺字时仅在仍能确认同一弹窗时使用对称位置。"""
    from agent.production.runtime import unread_story
    from agent.production.vision.pages import EVENT_TAP
    from agent.production.vision.textnorm import same

    def snapshot():
        return rt.screen.shot().img

    def respond(cancel):
        label = "キャンセル" if cancel else "決定"
        for attempt in range(2 if cancel else 1):
            if attempt:
                rt.sleep(0.5)
            image = snapshot()
            rows = screen_texts(image)
            button = next((row for row in rows if (same(row.text, label) if cancel else is_ok_text(row.text))), None)
            if button:
                target = button.rect.center
                break
        else:
            logger.warning("未读剧情未定位到「%s」", label)
            unread_story._save_frame(lambda: image)
            right = next((row.rect.center for row in rows if is_ok_text(row.text) and row.rect.center.x >= OK_MIN_X), None)
            if not cancel or right is None or not unread_story.is_unread_dialog(rows):
                raise RuntimeError(f"未读剧情确认框上没找到「{label}」")
            target = (SCREEN_W - right.x, right.y)
        rt.device.tap(*target)
        rt.sleep(0.8)

    result = unread_story.handle(
        cancel=lambda: respond(True),
        confirm=lambda: respond(False),
        texts=lambda: unread_story.read_screen(snapshot(), getattr(rt, "classify", None)),
        snap=snapshot,
        sleep=rt.sleep,
        intro=lambda: unread_story.is_lesson_intro(screen_texts(snapshot())),
        advance=lambda: rt.device.tap(*EVENT_TAP),
    )
    return _reported(rt, f"未读剧情：{result}")
