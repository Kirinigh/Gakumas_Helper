# Calibrations and page semantics from matto49/hiro-gakumas-hero df0d2ae9,
# src/hiro/vision/quick.py (AGPL-3.0-or-later).
"""对当前帧判页。tap 和 dispatch 只是交给主循环的意图，不在读图时执行。"""

import re
import time
from functools import cache

import cv2
import numpy as np

SKIP_TAP = (12, 12)
LOGIN_BONUS_TAP = (360, 1180)
SAFE_BLANK_TAP = (40, 380)
DECK_LIST_CLOSE = (360, 1157)
PITEM_NOTE_TAP = (360, 250)
SCHEDULE_CLOSE = (360, 1200)

# 框用 720 × 1280 原点坐标。灰度图适用于固定背景，白色字形用于动态背景。
GRAY_TPL = {
    "quick_hud_label": ((500, 10, 690, 80), .8),
    "quick_gift_label": ((40, 20, 200, 90), .8),
    "quick_ptecho_label": ((560, 660, 720, 760), .8),
    "quick_pitem_custom_title": ((100, 640, 620, 760), .85),
    "quick_drink_gain": ((150, 660, 560, 800), .65),
    "quick_pass_label": ((20, 580, 220, 680), .9),
    "quick_finals_label": ((20, 580, 220, 680), .8),
    "quick_tap_ja": ((240, 1160, 490, 1240), .85),
    "quick_tap_en": ((300, 1180, 420, 1260), .85),
}
WHITE_TPL = {
    "quick_now_loading": ((400, 1150, 720, 1280), .75),
    "quick_now_loading2": ((400, 1150, 720, 1280), .5),
    "quick_event_period": ((40, 180, 500, 290), .85),
    "quick_commu_skip": ((150, 1160, 300, 1240), .6),
    "quick_commu_auto": ((410, 1160, 570, 1240), .6),
    "quick_custom_cutin": ((150, 740, 570, 870), .8),
    "quick_select_eval_title": ((60, 100, 660, 280), .8),
    "quick_tap_de_next": ((200, 1100, 520, 1200), .8),
    "quick_star_gain": ((100, 340, 620, 470), .7),
    "quick_select_bonus": ((100, 100, 620, 240), .8),
    "quick_toppa": ((200, 760, 520, 960), .85),
    "quick_custom_pitem_get": ((10, 190, 710, 330), .8),
    "quick_custom_pitem": ((60, 370, 660, 500), .8),
    "quick_pdrink_max_title": ((40, 60, 560, 170), .8),
}
EVENT_PURCHASE_WORDS = ("引く", "購入", "ガシャ", "パック", "円")
EVENT_PURCHASE_STRIP = (900, 1280)
COUNTDOWN_BAND = (60, 180, 120, 620)
SCHEDULE_BAR_Y = (1078, 1168)
SCHEDULE_CLOSE_BOX = (335, 1180, 385, 1230)
SCHEDULE_TAB_WORDS = ("スケジュール", "育成目標")
BRIEF_HINT_BAND = (220, 1150, 500, 1250)
DIALOG_HEADER_MAX_Y = 1100
PANEL_Y = (650, 940)
BUBBLE_Y = (940, 1135)
BADGE_ONLY = re.compile(r"(?:おすすめ|NEW|ＮＥＷ)*")
GACHA_TICKET_RE = re.compile(r"ガシャチケ[ット]*")
YEN_PRICE_RE = re.compile(r"(?:^|[\d,，¥￥])円")


def _purchase_word_in(t):
    # 赠送的券本身不算购买。保留同框的「引く」和价格，忽略活动标志误读的「曜日円」。
    label = GACHA_TICKET_RE.sub("", t.replace(" ", ""))
    return bool(YEN_PRICE_RE.search(label)) or any(w in label for w in EVENT_PURCHASE_WORDS[:-1])


def has_purchase_words(texts) -> bool:
    return any(map(_purchase_word_in, texts))


def _read(crop, **options):
    from agent.production.vision.ocr import ocr

    return "".join(part for part, _ in ocr(crop, **options)).replace(" ", "")


def event_purchase_page(img) -> bool:
    from agent.production.vision.ocr import ocr

    # 单独成框的円也要检查，不能先拼接。
    return has_purchase_words(text for text, _ in ocr(img[slice(*EVENT_PURCHASE_STRIP)]))


def day_countdown(img) -> str | None:
    y1, y2, x1, x2 = COUNTDOWN_BAND
    text = _read(img[y1:y2, x1:x2])
    return text if "日" in text and "まで" in text else None


def _crop(img, box):
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2]


def _center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2


def _white(img):
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 0, 200), (180, 50, 255))


@cache
def _template(name):
    from agent.production.paths import resource

    path = resource("vision/templates") / f"{name}.png"
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"无法读取判页模板 {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if name in GRAY_TPL else _white(image)


def _similarity(region, template):
    if any(a < b for a, b in zip(region.shape, template.shape)):
        return 0.0
    return float(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED).max())


def _score(gray, name: str) -> float:
    return _similarity(_crop(gray, GRAY_TPL[name][0]), _template(name))


def _hit(gray, name: str) -> bool:
    return _score(gray, name) >= GRAY_TPL[name][1]


def _white_hit(img, name: str) -> bool:
    box, threshold = WHITE_TPL[name]
    region = _crop(img, box)
    return bool(region.size) and _similarity(_white(region), _template(name)) >= threshold


def commu_bar(img) -> bool:
    """重新读当前帧的两个剧情按钮，不跨帧复用掩码。"""
    return img is not None and _white_hit(img, "quick_commu_skip") and _white_hit(img, "quick_commu_auto")


def _brief_hint_by_ocr(img):
    try:
        hint = _read(_crop(img, BRIEF_HINT_BAND))
    except Exception:
        # 提示覆盖在人物上时才补读。失败时仍保持未定格。
        return None
    if "して次" in hint or ("タップ" in hint and "次" in hint):
        return _center(BRIEF_HINT_BAND)
    return None


def _runs(flags, y1, y2, min_len):
    """满足最小高度的连续区间，右侧开区间。"""
    region = np.asarray(flags[y1:y2], dtype=bool)
    edges = np.flatnonzero(np.diff(region, prepend=False, append=False)) + y1
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= min_len]


def _white_fraction(hsv):
    return (cv2.inRange(hsv[:, 60:660], (0, 0, 235), (180, 25, 255)) > 0).mean(axis=1)


def _white_rows(hsv):
    return _white_fraction(hsv) >= .85


def _pitem_note(hsv):
    """孤立的效果说明条需左右边框同时成立，排除卡片格和相连的面板。"""
    bright = (hsv[:, 60:660, 2] >= 215).mean(axis=1)
    for top, end in _runs(bright >= .6, 380, 720, 80):
        if end - top > 200 or bright[top - 35:top - 5].max() >= .3 or bright[end + 5:end + 35].max() >= .3:
            continue
        sides = (hsv[top + 5:end - 5, left:left + 10] for left in (20, 690))
        if all(((s[..., 1] < 35) & (s[..., 2] >= 235)).mean(axis=0).max() >= .9 for s in sides):
            return top, end
    return None


def _acquire_bar(hsv):
    stripe = cv2.inRange(hsv[840:920, 160:560], (0, 0, 230), (180, 30, 255))
    return 16 <= np.count_nonzero((stripe > 0).mean(axis=1) >= .6) <= 26


def _receive_button(hsv):
    orange = cv2.inRange(hsv[1050:1130, 250:470], (3, 100, 150), (20, 255, 255))
    return (orange > 0).mean() >= .4


def _schedule_overlay(hsv):
    bar = hsv[slice(*SCHEDULE_BAR_Y, 6), 20:700]
    colored = (bar[..., 1] >= 120) & (bar[..., 2] >= 150)
    if (colored.mean(axis=1) >= .6).mean() < .8:
        return False
    close = _crop(hsv, SCHEDULE_CLOSE_BOX)
    return bool(((close[..., 2] >= 235) & (close[..., 1] <= 25)).mean() >= .5)


def _bar_texts(img):
    return _read(img[slice(*SCHEDULE_BAR_Y), 20:700])


def _schedule_tabs(img):
    from agent.production.vision.textnorm import contains_any

    return contains_any(_bar_texts(img), SCHEDULE_TAB_WORDS)


def split_card_names(text: str) -> list[dict] | None:
    """卡名本身可能含「と」。完整命中优先，各段都能匹配才返回拆分结果。"""
    from agent.production.vision.deck import card_from_name

    names = text.replace(" ", "").replace("＋", "+")

    @cache
    def parse(start):
        if (card := card_from_name(names[start:])) is not None:
            return [card]
        for i in range(start + 1, len(names) - 1):
            if names[i] == "と" and (head := card_from_name(names[start:i])) is not None:
                if rest := parse(i + 1):
                    return [head, *rest]
        return None

    return parse(0)


def read_bubble(img, y1: int, y2: int) -> tuple[str, dict] | None:
    from agent.production.vision.ocr import engine

    strip = img[max(0, y1 - 10):y2 + 10, 30:690]
    text = _read(strip, scale=2)
    if BADGE_ONLY.fullmatch(text):
        return None
    if engine() != "vision" and re.search(r"を(?:強化|削.|カスタマイズ)しまし", text):
        large = _read(strip, scale=3)
        if len(large) > len(text) and large.replace("+", "") == text.replace("+", ""):
            text = large
    name, upgraded, _ = text.partition("を強化しました")
    if upgraded:
        from agent.production.vision.pages import read_upgrade_result

        return "UPGRADE_RESULT", read_upgrade_result(name + upgraded)
    if "をカスタマイズしまし" in text:
        from agent.production.vision.customize import read_customize_result

        return "CUSTOMIZE_RESULT", read_customize_result(text)
    if deletion := re.search(r"を(?:削.|除去)しまし", text):
        return "DELETE_RESULT", {"text": text, "cards": split_card_names(text[:deletion.start()])}
    return "TRANSITION", {"kind": "message", "text": text}


def bottom_bubble(img, hsv=None, white=None) -> tuple[str, dict] | None:
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    fractions = _white_fraction(hsv)
    if white is None:
        white = fractions >= .85
    runs = _runs(white, *BUBBLE_Y, 40)
    if not runs or _runs(white, *PANEL_Y, 40):
        return None
    # 白底上第一行文字会使白色占比降低，把首行包含在内。
    top = runs[0][0]
    while top > PANEL_Y[0] and fractions[top - 1] >= .5:
        top -= 1
    return read_bubble(img, top, runs[-1][1])


def _refresh_dialog(img, headers):
    for top, end in headers:
        region = _white(img[max(0, top - 6):end + 6, 40:420])
        if _similarity(region, _template("quick_refresh_title")) >= .8:
            return (top + end) // 2
    return None


def _page(page, tap=None, fields=None, *, dispatch=None):
    return {"page": page, "tap": tap, "fields": fields or {}, "dispatch": dispatch}


def _transition(kind, tap=None, **fields):
    return _page("TRANSITION", tap, {"kind": kind, **fields})


def _before_dialog(img, hsv):
    """过场、剧情和获得框。获得框名称栏的边缘可能也会命中弹窗标题。"""
    sample = hsv[::4, ::4]
    if (cv2.inRange(sample, (88, 15, 200), (108, 90, 255)) > 0).mean() >= .5:
        return _page("LOADING")
    if _white_hit(img, "quick_event_period"):
        if event_purchase_page(img):
            return _transition("event_purchase")
        return _transition("login_bonus", LOGIN_BONUS_TAP)
    if _white_hit(img, "quick_now_loading") or _white_hit(img, "quick_now_loading2"):
        return _page("LOADING")
    if (cv2.inRange(sample, (88, 200, 180), (100, 255, 255)) > 0).mean() >= .6:
        return _transition("flash")
    if _white_hit(img, "quick_custom_cutin"):
        return _transition("custom_cutin", SKIP_TAP)
    if commu_bar(img):
        return _page("commu", _center(WHITE_TPL["quick_commu_skip"][0]))
    if _acquire_bar(hsv):
        from agent.production.vision.deck import read_acquire_popup

        if (popup := read_acquire_popup(img, art=False)) is not None:
            return _page("ACQUIRE", SKIP_TAP, popup)
    return None


def qualifier_evaluation(img):
    """The HIF result title and the bottom advance hint occur together."""
    return _white_hit(img, "quick_tap_de_next") and _white_hit(img, "quick_select_eval_title")


def _exam_or_reward(img, gray):
    hint = next((_center(GRAY_TPL[k][0]) for k in ("quick_tap_en", "quick_tap_ja") if _hit(gray, k)), None)
    if _hit(gray, "quick_pass_label") or _hit(gray, "quick_finals_label"):
        hint = hint or _brief_hint_by_ocr(img)
        if hint is not None:
            from agent.production.vision.pages import _texts, read_exam_briefing

            fields = read_exam_briefing(img, _texts(img))
            if fields["complete"]:
                return _page("HIF_EXAM_BRIEFING", hint, fields)
        return _transition("exam_bonus")
    if hint:
        return _transition("tap_hint", hint)
    if qualifier_evaluation(img):
        return _transition("tap_hint", _center(WHITE_TPL["quick_tap_de_next"][0]))
    if _white_hit(img, "quick_star_gain"):
        from agent.production.vision.pages import read_star_gain

        return _page("STAR_GAIN", SKIP_TAP, read_star_gain(img))
    for kind in ("select_bonus", "toppa", "custom_pitem_get", "custom_pitem"):
        if _white_hit(img, "quick_" + kind):
            return _transition(kind, SKIP_TAP)
    return None


def _cultivation(img, gray, hsv):
    hud = _hit(gray, "quick_hud_label")
    gift = _hit(gray, "quick_gift_label")
    if hud and not gift and _pitem_note(hsv) is not None:
        return _transition("pitem_note", PITEM_NOTE_TAP)
    if gift:
        if _hit(gray, "quick_drink_gain"):
            return _transition("gift_effect")
        white = _white_rows(hsv)
        # 亮色块既可能是礼物袋，也可能是弹窗中的「受け取る」按钮。
        if not (_runs(white, *PANEL_Y, 40) or _runs(white, *BUBBLE_Y, 40) or _receive_button(hsv)):
            from agent.production.vision.pages import read_gift

            bag = read_gift(img)["bag"]
            if bag is not None:
                return _page("GIFT", tuple(bag), {"bag": bag})
    if not hud and (label := day_countdown(img)) is not None:
        return _transition("day_countdown", text=label)
    if _schedule_overlay(hsv) and _schedule_tabs(img):
        return _transition("schedule", SCHEDULE_CLOSE)
    if hud and (bubble := bottom_bubble(img, hsv)) is not None:
        return _page(bubble[0], SKIP_TAP, bubble[1])
    return None


def _recognize(img):
    from agent.production.vision.deck import is_deck_list
    from agent.production.vision.pages import _headers
    from agent.production.vision.pitem_select import is_select_pitem

    # 牌组一览底部含有 P 道具标签，一览需要先判。
    if is_deck_list(img):
        return _page("DECK_LIST", DECK_LIST_CLOSE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if is_select_pitem(img) or _hit(gray, "quick_pitem_custom_title"):
        return _page("SELECT_PITEM", dispatch="SELECT_PITEM")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if early := _before_dialog(img, hsv):
        return early
    headers = list(_headers(img))
    if (refresh := _refresh_dialog(img, headers)) is not None:
        from agent.production.vision.pages import read_refresh_confirm

        confirm = read_refresh_confirm(img, refresh)
        fields = dict(kind="refresh_confirm", title="リフレッシュ確認", danger=False, confirm=confirm)
        return _page("DIALOG", tuple(confirm["cancel"]), fields)
    if any(top < DIALOG_HEADER_MAX_Y for top, _ in headers):
        return None
    return _exam_or_reward(img, gray) or _cultivation(img, gray, hsv)


def quick_page(img) -> dict | None:
    if img is None or img.shape[0] < img.shape[1]:
        return None
    start = time.perf_counter()
    result = _recognize(img)
    if result is not None:
        result["ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


def fallback_page(img) -> str | None:
    """常规判页未命中时补查。这两项不应抢占正常识别结果。"""
    from agent.production.vision.pages import _headers

    if img is None or img.shape[0] < img.shape[1]:
        return None
    drink = _white_hit(img, "quick_pdrink_max_title")
    action = _hit(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), "quick_ptecho_label")
    if drink or action:
        if any(top < DIALOG_HEADER_MAX_Y for top, _ in _headers(img)):
            return "PDRINK_MAX" if drink else None
        if action:
            return "ACTION_SELECT"
    return None
