"""普通培育的过场与日切换。只在原 Maa 会话内工作。

节拍、页面及判据对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/play.py
(AGPL-3.0-or-later，KAA 派生部分 GPL-3.0)，结算交回遵循 GKH cultivation_dispatch。
"""

import time
import logging

from agent.production.loop import advance as blank
from agent.production.runtime import scenes
from agent.production.loop.errors import ResumeBlocked
from agent.production.loop.game_app import is_landscape

logger = logging.getLogger(__name__)
IDLE_STOP_S = 180.0
MAX_DATE_CHANGES = 2
QUICK_WAIT_TAP_S = 15.0
QUICK_WAIT_TAP_BY_KIND = {"gift_effect": 1.0, "day_countdown": 4.0}
QUICK_RETAP_FROZEN_S = 2.0
COMMU_RETAP_S = 2.0
COUNTDOWN_QUIET_S = 10.0
SHOW_PAGES = ("PITEM_CUSTOMIZE_DONE", "UPGRADE_RESULT", "CUSTOMIZE_RESULT", "DELETE_RESULT")
ADVANCE_PAGES = (
    "unknown", "IDLE", "TRANSITION", "LOADING", "commu", "LIVE", "ACQUIRE", "STAR_GAIN",
    "UPGRADE_RESULT", "DELETE_RESULT", "CUSTOMIZE_RESULT",
)
RESULT_BUBBLE_WORDS = ("上昇した", "を強化しました", "をカスタマイズしまし", "を削除しまし", "を除去しまし", "獲得しました")


def _produce_finished(frame) -> bool:
    from agent.production.runtime import photo_pick

    words = [row.text.strip() for row in frame.texts]
    if "完了する" in words or any("選抜試験突破者" in word for word in words):
        return True
    return photo_pick.on_photo_page(words, least=2)


def _result_bubble(rt, frame) -> bool:
    if frame.img is None or frame.img.shape[:2] != (1280, 720):
        return False
    from agent.production.vision.quick import bottom_bubble

    result = bottom_bubble(frame.img)
    if result is None or result[0] != "TRANSITION":
        return False
    label = (result[1] or {}).get("text") or ""
    if not any(word in label for word in RESULT_BUBBLE_WORDS):
        return False
    rt.device.tap(*blank.ADVANCE_TAP)
    return True


def _flag_deck_after_commu(rt) -> None:
    """支援事件可能直接发牌。只有已建立牌组的会话需要在下次行动页核对。"""
    session = getattr(rt, "session", None)
    state = getattr(session, "state", None)
    if not (getattr(state, "produce", None) or {}).get("deck"):
        return
    field = "produce.deck"
    if field in (getattr(state, "pending_review", None) or ()):
        return
    from agent.production.contracts import Event

    session.emit(Event(
        seq=session.trace.next_seq(), kind="UNMODELED_CHANGE", origin="inferred", basis="observe_only",
        args={"field": field, "why": "跳过了培育剧情（支援事件可能给卡，不弹获得页）"},
    ))


def _clock(rt):
    clock = getattr(rt, "clock", None)
    return clock() if callable(clock) else time.monotonic()


def _commu_tap_ok(rt):
    last = getattr(rt, "_commu_tap_at", None)
    if last is not None and _clock(rt) - last < COMMU_RETAP_S:
        return False
    if getattr(rt, "screen", None) is None:
        return True
    from agent.production.runtime.loop import _pass_through
    from agent.production.vision.quick import commu_bar

    # 底栏 SKIP 和行动页第三个饮料槽重叠，不能按旧底栏发第二次。
    try:
        image = rt.screen.shot().img
    except _pass_through():
        raise
    except Exception:
        return False
    return commu_bar(image)


def _frozen_retap(rt, q, now, img):
    if img is None:
        return False
    import numpy as np

    previous = getattr(rt, "_quick_tap_last", None)
    key = (q["page"], (q.get("fields") or {}).get("kind"), tuple(q["tap"]))
    sample = img[::8, ::8]
    if previous and previous[0] == key and now - previous[1] < QUICK_RETAP_FROZEN_S:
        if np.array_equal(previous[2], sample):
            return True
    # Maa 可复用帧缓冲，不保留其视图。
    rt._quick_tap_last = (key, now, sample.copy())
    return False


def _quick_tap(rt, q, now, img=None) -> bool:
    page = q["page"]
    kind = (q.get("fields") or {}).get("kind")
    point = q.get("tap")
    if kind == "day_countdown":
        rt._countdown_at = now
    if point is None:
        previous = getattr(rt, "_quick_wait", None)
        key = (page, kind)
        if not previous or previous[0] != key:
            rt._quick_wait = (key, now)
            return False
        if now - previous[1] < QUICK_WAIT_TAP_BY_KIND.get(kind, QUICK_WAIT_TAP_S):
            return False
        from agent.production.vision.quick import SAFE_BLANK_TAP

        rt._quick_wait = (key, now)
        rt.device.tap(*(SAFE_BLANK_TAP if kind == "day_countdown" else blank.ADVANCE_TAP))
        return True

    rt._quick_wait = None
    skip = page == "commu" and not kind
    if skip:
        if not _commu_tap_ok(rt):
            return False
    elif _frozen_retap(rt, q, now, img):
        return False
    rt.device.tap(*point)
    if skip:
        rt._commu_tap_at = _clock(rt)
    if page == "commu":
        _flag_deck_after_commu(rt)
    return True


def _after_countdown(rt, frame):
    start = getattr(rt, "_countdown_at", None)
    stamp = getattr(frame, "t", None)
    return start is not None and stamp is not None and 0 <= stamp - start < COUNTDOWN_QUIET_S


def _advance_blank(rt, frame, page, fields, *, allow_blank):
    from agent.production.vision import pages

    if page in SHOW_PAGES:
        if pages.dialog_header(frame.img) is not None:
            return False
    elif page == "TRANSITION" and fields.get("kind") == "dialog_lookalike":
        labels = [row.text for row in frame.texts]
        if blank.blocked(labels) or pages.lookalike_blocked(labels):
            return False
    else:
        if page not in ADVANCE_PAGES:
            return False
        if _after_countdown(rt, frame):
            # 日程框正在淡入。等待也是一次处理，不再点左上角。
            return True
        if not allow_blank:
            # 初 Legend 认不出的页面交给主循环继续观察，保留前面的明确场景和转场等待。
            return False
        return blank.burst(
            [row.text for row in frame.texts],
            shoot=lambda: rt.screen.shot().img,
            click=rt.device.tap,
            sleep=rt.sleep,
            in_live=is_landscape,
            header=pages.dialog_header,
        ) > 0
    rt.device.tap(*blank.ADVANCE_TAP)
    return True


def advance(rt, frame, hit, *, allow_blank=True) -> bool:
    """主处理器没有接管时，判定本拍应交回、推进或等待。"""
    page = hit.name
    fields = getattr(hit, "fields", None) or {}
    if page == "unknown" and _produce_finished(frame):
        from agent.route.cultivation_dispatch import finish_segment

        return finish_segment(rt)
    quick = fields.get("_quick")
    if quick is not None and quick.get("dispatch") is None:
        return _quick_tap(rt, quick, frame.t, frame.img)
    if is_landscape(frame.img):
        return scenes.live_start(rt, frame)
    if page in ADVANCE_PAGES and scenes.tap_next(rt, frame):
        return True
    if page in ("unknown", "commu") and scenes.next_goal_talk(rt, frame):
        return True
    if page == "unknown" and _result_bubble(rt, frame):
        return True
    if scenes.commu_skip(rt, frame):
        _flag_deck_after_commu(rt)
        return True
    if scenes.first_run_settings(rt, frame):
        return True
    return _advance_blank(rt, frame, page, fields, allow_blank=allow_blank)


def recover_date_change(rt, session) -> None:
    from agent.production.runtime import nav
    from agent.production.produce.ops import ocr_boxes
    from agent.production.runtime.frame import Frame
    from agent.production.vision.classify import classify
    from agent.production.loop.date_change import recover_to_home

    def home(image):
        match = nav.home_button(Frame(image, 0.0))
        return tuple(map(int, match.center)) if match is not None else None

    session.recover("date_change", "游戏日切换「日付変更」：回标题再进首页")
    reached = recover_to_home(
        lambda: rt.screen.shot().img,
        rt.device.tap,
        ocr_boxes,
        lambda image: classify(image).name == "home",
        home_button=home,
    )
    if not reached:
        raise ResumeBlocked("日切换后没回到首页，停机")


def segment_with_date_changes(rt, session, *, new, resume, play_until) -> None:
    from agent.production.loop.date_change import DateChanged

    # 新局开成以前仍用 new。开始动作已完成后，日切换只可从续跑进入。
    enter = resume if new is None else new
    try:
        for attempt in range(MAX_DATE_CHANGES + 1):
            try:
                enter()
                enter = resume
                play_until()
                return
            except DateChanged:
                if attempt == MAX_DATE_CHANGES:
                    raise ResumeBlocked(f"一段里日切换超过 {MAX_DATE_CHANGES} 次，停机") from None
                recover_date_change(rt, session)
    finally:
        try:
            session.flush()
        except Exception:
            logger.warning("结束前补写观察失败", exc_info=True)
