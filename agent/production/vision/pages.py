# 页面定位、日文锚点、数值复核和字段约定参考
# matto49/hiro-gakumas-hero df0d2ae9 vision/pages.py (AGPL-3.0-or-later)。
# 其中 KAA 界面模板及识别接口源自 kotones-auto-assistant (GPL-3.0)。
"""培育共享画面读数。只处理已给出的 720×1280 帧，坐标均返回到原帧。"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from functools import cache
from collections import Counter

import cv2
import numpy as np

from . import ocr
from .textnorm import contains

HEADER_X = (30, 690)
HEADER_MIN_FRAC = .55
HEADER_H = (25, 70)
TITLE_WHITE_MIN = .03
HEADER_KEEP_FRAC = .45
HEADER_LONG_TITLE_FRAC = .30
HEADER_ON_ORANGE_H = 65
ORANGE_BG_MIN = .80
TITLE_RETRY_H = TITLE_RETRY_UP = 40

DIALOG_KINDS = (
    ("ターン終了", "turn_end"), ("使用確認", "drink_use_confirm"), ("ドリンク詳細", "drink_detail"),
    ("相談終了", "consult_end"), ("インターバル終了", "interval_end"), ("カスタマイズ確認", "customize_confirm"),
    ("カスタマイズを実行", "customize_confirm"), ("特別指導終了", "guidance_end"), ("カスタマイズ", "customize_confirm"),
    ("交換確認", "exchange"), ("削除", "delete"), ("リタイア", "retire"), ("破棄", "data_discard"),
    ("所持上限", "pdrink_max"), ("報酬スキップ", "reward_skip"), ("リフレッシュ", "refresh_confirm"),
    ("通信エラー", "comm_error"), ("通信工ラー", "comm_error"), ("再抽選確認", "reroll_confirm"),
    ("再挑戦", "retry_confirm"), ("再開", "produce_resume"),
)
DIALOG_BODY_KINDS = (("リタイア", "retire"), ("破棄", "data_discard"), ("削除しますか", "delete"), ("交換しますか", "exchange"))
DANGER_KINDS = {"retire", "data_discard"}
DANGER_WORDS = ("リタイア", "破棄")
CONFIRM_DIALOG_KINDS = {"exchange", "delete"}
RETRY_CANCEL = REFRESH_CANCEL = (215, 1160)
RETRY_OK = REFRESH_OK = (505, 1160)


def _cx(b):
    return (b[0] + b[2]) // 2


def _cy(b):
    return (b[1] + b[3]) // 2


def _in_row(b, limits):
    return limits[0] <= _cy(b) <= limits[1]


def _read(crop, **kwargs):
    if not crop.size:
        return ""
    return "".join(text for text, _ in ocr.ocr(crop, **kwargs)).replace(" ", "")


def _texts(img):
    return [(word.replace(" ", ""), rect) for word, _, rect in ocr.ocr_boxes(img)]


def _region_texts(img, x, y, right, bottom):
    return [(text, (x + a, y + b, x + c, y + d)) for text, (a, b, c, d) in _texts(img[y:bottom, x:right])]


def _runs(flags):
    """布尔投影中的连续段，右端不含。"""
    boundaries = np.flatnonzero(np.diff(flags, prepend=False, append=False))
    return zip(boundaries[::2].tolist(), boundaries[1::2].tolist(), strict=True)


def _white_fraction(pixels, value):
    if not pixels.size:
        return 0.
    mask = cv2.inRange(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV), (0, 0, value + 1), (179, 39, 255))
    return cv2.countNonZero(mask) / mask.size


def _white_body(img, y2):
    body = img[y2 + 10:y2 + 60, 60:660]
    return body.shape[0] >= 10 and _white_fraction(body, 225) >= .6


def _title_white(img, y1, y2):
    return _white_fraction(img[y1:y2, 40:320], 235) >= TITLE_WHITE_MIN


def _bands(frac, keep):
    """先投影连续带，再跳过首行达不到标题阈值的前缀。"""
    candidates = []
    for start, end in _runs(frac >= keep):
        first = np.flatnonzero(frac[start:end] >= HEADER_MIN_FRAC)
        if first.size:
            top = start + int(first[0])
            if HEADER_H[0] <= end - top <= HEADER_H[1]:
                candidates.append((top, end))
    return candidates


def _orange_background(img, hsv, orange):
    # 加载底色与标题连成一片。此时从白框上沿反查标题，避免拿到获得演出的金色名称栏。
    white = (cv2.inRange(hsv, (0, 0, 226), (179, 39, 255)) != 0).mean(axis=1)
    for y, end in _runs(white >= .60):
        top = y - HEADER_ON_ORANGE_H
        if top <= 0 or y >= len(white) - 40 or end - y < 40 or white[y-1] >= .30:
            continue
        if max(orange[y-4:y]) < HEADER_MIN_FRAC or orange[max(top-60, 0):top].mean() < ORANGE_BG_MIN:
            continue
        if _title_white(img, top, y):
            yield top, y


def _header_bands(img):
    if not isinstance(img, np.ndarray) or img.ndim != 3 or not img[:, HEADER_X[0]:HEADER_X[1]].size:
        return []
    hsv = cv2.cvtColor(img[:, HEADER_X[0]:HEADER_X[1]], cv2.COLOR_BGR2HSV)
    frac = (cv2.inRange(hsv, (8, 110, 190), (30, 255, 255)) != 0).mean(axis=1)
    # 先按正常标题找。带有额外按钮或较长白字的标题允许中段变窄，同时要求下方有正文面板。
    for keep in (HEADER_MIN_FRAC, HEADER_KEEP_FRAC, HEADER_LONG_TITLE_FRAC):
        bands = [(a, b) for a, b in _bands(frac, keep) if keep == HEADER_MIN_FRAC or _white_body(img, b)]
        if any(_title_white(img, *band) for band in bands):
            return bands
    return list(_orange_background(img, hsv, frac))


def _headers(img):
    return (band for band in reversed(_header_bands(img)) if _title_white(img, *band))


def dialog_header(img) -> tuple[int, int] | None:
    return next(_headers(img), None)


def reward_skip_on_top(img) -> bool:
    if img is None:
        return False
    from .ui_templates import tpl

    if tpl("InProduce.TextPDrinkMaxConfirmTitle").exists(img):
        return True
    dialog = read_dialog(img) if isinstance(img, np.ndarray) else None
    return bool(dialog and dialog.get("kind") == "reward_skip" and not dialog.get("danger"))


_PROMO_EXCLUSIONS = (
    "消費", "有償", "課金", "交換", "確認", "決定", "キャンセル", "破棄", "リタイア", "別の端末", "他の端末", "通信エラー", "データ連携",
)


def _is_promo(lines, text):
    from .quick import has_purchase_words

    return not has_purchase_words(lines) and not any(w in text for w in _PROMO_EXCLUSIONS)


def daily_login_calendar(img) -> bool:
    from ..loop.date_change import is_login_bonus

    labels = ocr.screen_texts(img)
    lines = [t.text.replace(" ", "") for t in labels]
    header = [line for line, t in zip(lines, labels) if t.rect.center.y < 210]
    text = "".join(lines)
    return bool("LOGINBONUS" in header and any(map(is_login_bonus, header))
                and re.search("[0-9]+日ログインまで", text) and re.search("あと[0-9]+日", text)
                and "ショップ" not in text and _is_promo(lines, text))


def panel_mission_banner(img) -> bool:
    from ..loop.date_change import banner_close_button

    boxes = ocr.ocr_boxes(img)
    lines = [t.replace(" ", "") for t, _, _ in boxes]
    text = "".join(lines)
    return ("パネルミッション" in lines and "イベントへ" in lines and "パネル全クリアで" in text
            and "もらえる" in text and _is_promo(lines, text) and banner_close_button(img, boxes) is not None)


def _kind(text, vocabulary):
    return next((label for token, label in vocabulary if token in text), "other")


def _dialog_title(img, top, bottom):
    first = _read(img[max(0, top-4):bottom+4, 20:560])
    kind = _kind(first, DIALOG_KINDS)
    if bottom - top < TITLE_RETRY_H and kind == "other":
        extended = _read(img[max(0, top-TITLE_RETRY_UP):bottom+4, 20:560])
        found = _kind(extended, DIALOG_KINDS)
        if found != "other" or not first:
            return extended, found
    return first, kind


def read_dialog(img) -> dict | None:
    """最下方标题对应最上层窗口，先读标题再利用正文消歧。"""
    for top, bottom in _headers(img):
        title, kind = _dialog_title(img, top, bottom)
        if not title:
            continue
        body = _read(img[bottom:bottom+450, 20:700])
        if kind == "other":
            kind = _kind(body, DIALOG_BODY_KINDS)
        # 再开页右上有独立的退役按钮，不能把该页本身判成退役确认。
        danger = kind in DANGER_KINDS or (kind != "produce_resume" and any(
            contains(part, word) for word in DANGER_WORDS for part in (title, body)))
        if kind == "other" and not danger:
            if bottom < 220 and ("インボーナ" in title or "LOGINBONUS" in title) and daily_login_calendar(img):
                continue
            if 800 < top < 940 and title.startswith("パネル全クリアで") and panel_mission_banner(img):
                continue
        return dict(kind=kind, title=title, body=body, danger=danger, y=(top+bottom)//2)
    return None


def _panel(img, header_y, default, height):
    y = max(0, (default if header_y is None else header_y) + 30)
    return _region_texts(img, 0, y, img.shape[1], y+height)


def _button(boxes, *captions, suffix=False, default=None):
    # 说明文中可能重复按钮文字，优先下方的控件。
    def matches(t):
        return t.endswith(captions) if suffix else any(w in t for w in captions)

    hit = max((b for t, b in boxes if matches(t)), key=lambda b: b[1], default=None)
    if hit is not None:
        return [int(_cx(hit)), int(_cy(hit))]
    return list(default) if default else None


def _amounts(boxes, anchor=None):
    values = [(b[0], int(t)) for t, b in boxes if re.fullmatch(r"\d{1,5}", t)
              and (anchor is None or abs(_cy(b) - _cy(anchor)) <= 25)]
    if len(values) < 2:
        return None, None
    values.sort(key=(None if anchor is not None else lambda item: item[0]))
    return values[0][1], values[-1][1]


def read_comm_error(img, header_y=None):
    boxes = _panel(img, header_y, 970, 330)
    retry, close = _button(boxes, "リトライ"), _button(boxes, "閉じる")
    text = "".join(t for t, _ in boxes)
    forced = retry is None and (close is not None or "タイトルに戻" in text)
    return dict(retry=retry, title=_button(boxes, "タイトルへ", "タイトルヘ"), close=close, text=text, forced_title=forced)


def read_retry_confirm(img, header_y=None):
    boxes = _panel(img, header_y, 570, 650)
    stock = next((b for t, b in boxes if "所持" in t), None)
    before, after = _amounts(boxes, stock) if stock else (None, None)
    counts = next((t for t, _ in boxes if re.fullmatch(r"\d+/\d+", t)), None)
    left, total = map(int, counts.split("/")) if counts else (None, None)
    return dict(free=any("無料" in t for t, _ in boxes), jewel=any(contains(t, "ジュエル") for t, _ in boxes),
                tickets_before=before, tickets_after=after, left=left, total=total,
                cancel=_button(boxes, "キャンセル", suffix=True, default=RETRY_CANCEL),
                ok=_button(boxes, "決定", suffix=True, default=RETRY_OK))


def read_refresh_confirm(img, header_y=None):
    boxes = _panel(img, header_y, 658, 600)
    before, after = _amounts(boxes)
    return dict(p_before=before, p_after=after, cost=before-after if before is not None else None,
                jewel=any(contains(t, "ジュエル") for t, _ in boxes),
                cancel=_button(boxes, "キャンセル", default=REFRESH_CANCEL), ok=_button(boxes, "更新する", default=REFRESH_OK))


def overlay_dialog(img):
    if dialog_header(img) is None:
        return None
    dialog = read_dialog(img)
    if dialog and dialog["kind"] == "refresh_confirm":
        return dict(dialog, confirm=read_refresh_confirm(img, dialog["y"]))
    return dialog


_DASHES = str.maketrans("一－-―ｰ", "ーーーーー")
LOOKALIKE_STOP = (
    "購入", "ジュエル", "破棄", "リタイア", "キャンセル", "決定", "使う", "受け取る", "はい", "いいえ",
    "閉じる", "次へ", "終了", "交換", "強化", "削除", "チェンジ", "実行", "リトライ", "タイトルへ",
    "選択してください", "開始確認", "開始する", "OK", "スキップ", "使用",
)
LOOKALIKE_CLEAR = re.compile(r"(オーディショ|[試式]験).{0,2}リア")
EVENT_TAP = (360, 1030)
EVENT_SPEAKER_Y = (880, 980)
EVENT_LINE_Y = (960, 1130)
EVENT_BUTTON_Y = (1070, 1170)
EVENT_BLOCK = ("SKIP", "早送", "AUTO", "ログ", "キャンセル", "決定", "次へ", "閉じる", "OK", "選択", "受け取")
CLOSE_GLYPHS = frozenset("×XxＸ✕✖✗")
CLOSE_GLYPH_XY = (360, 1190)
CLOSE_GLYPH_TOL = 35
LOG_HEADER_MAX_Y = 220
LOG_CLOSE = (360, 1160)
LOG_CLOSE_PROBE = (335, 1178, 385, 1196)


def _contains_near(text, word):
    """等长锚点容许一处替换，六字以上还可少一个字。"""
    if word in text:
        return True
    for i in range(len(word)):
        left, right = word[:i], word[i+1:]
        if len(word) >= 6 and left + right in text:
            return True
        start = text.find(left)
        while start != -1 and start + len(word) <= len(text):
            if text.startswith(right, start + i + 1):
                return True
            start = text.find(left, start + 1)
    return False


def _has(boxes, word: str, y_range=(0, 1280)):
    loose = len(word) >= 4 and ocr.engine() != "vision"
    needle = word.translate(_DASHES) if loose else word
    for text, b in boxes:
        if not _in_row(b, y_range):
            continue
        matched = _contains_near(text.translate(_DASHES), needle) if loose else needle in text
        if matched:
            return b
    return None


def _stop_norm(text):
    return unicodedata.normalize("NFKC", text).upper().replace(" ", "")


def lookalike_blocked(texts):
    lines = tuple(map(_stop_norm, texts))
    for word in LOOKALIKE_STOP:
        key = _stop_norm(word)
        if any(key in line for line in lines):
            return word
    return None


def dialog_lookalike(dialog, boxes):
    if dialog.get("kind") != "other" or dialog.get("danger") or lookalike_blocked(t for t, _ in boxes):
        return None
    y = int(dialog.get("y") or 0)
    if any(abs(_cy(b) - y) <= 45 and t.replace(" ", "").startswith("パラメータボーナス") for t, b in boxes):
        return "param_bonus"
    if y >= 700 and any(_cy(b) <= 320 and LOOKALIKE_CLEAR.search(t.replace(" ", "")) for t, b in boxes):
        return "exam_clear"
    return None


def close_glyph_box(boxes):
    # 支持整帧文字和带置信度的 OCR 三元组。
    x, y = CLOSE_GLYPH_XY
    for text, *_, b in boxes:
        if (str(text).replace(" ", "").replace("　", "") in CLOSE_GLYPHS
                and max(abs(_cx(b) - x), abs(_cy(b) - y)) <= CLOSE_GLYPH_TOL
                and max(b[2] - b[0], b[3] - b[1]) <= 70):
            return True
    return False


def event_dialogue(boxes):
    if close_glyph_box(boxes):
        return None
    speaker, lines = None, []
    for text, b in boxes:
        if _in_row(b, EVENT_BUTTON_Y) or any(word in text.upper() for word in EVENT_BLOCK):
            return None
        if speaker is None and b[2] < 300 and 1 <= len(text.strip()) <= 8 and _in_row(b, EVENT_SPEAKER_Y):
            speaker = text.strip()
        if b[0] < 200 and len(text.strip()) >= 6 and _in_row(b, EVENT_LINE_Y):
            lines.append(text)
    if not speaker or not lines:
        return None
    fields = dict(kind="event_dialogue", speaker=speaker, text="".join(lines))
    return dict(fields, _quick=dict(page="commu", tap=list(EVENT_TAP), dispatch=None, fields=fields))


def _transition_kind(boxes):
    if any("NOWLOADING" in t.upper().replace(".", "") for t, _ in boxes):
        return "loading"
    if _has(boxes, "パラメータボーナス") or _has(boxes, "親愛度ボーナス"):
        return "bonus_animation"
    if any(_in_row(b, (90, 200)) and "試験" in t and "まで" in t for t, b in boxes) and not _has(boxes, "審査基準"):
        return "day_countdown"
    if _has(boxes, "選抜試験", (650, 820)) and any(re.fullmatch(r"第\d回", t) for t, _ in boxes):
        return "exam_title"
    if any(_in_row(b, (560, 720)) and b[3]-b[1] >= 40 and re.fullmatch(r"選抜試験\d?[/／|｜]?", t) for t, b in boxes):
        return "exam_title"
    if any(_in_row(b, (820, 1000)) and b[3]-b[1] >= 60 and t in ("突破", "敗退") for t, b in boxes):
        return "exam_result_anim"
    return None


def _log_close(img):
    left, top, right, bottom = LOG_CLOSE_PROBE
    return _white_fraction(img[top:bottom, left:right], 220) >= .6


def acquire_over(img):
    from .deck import read_acquire_popup

    return read_acquire_popup(img)


def _dialog_page(img, dialog, boxes):
    from .tower import tower_page, tower_dialog

    if what := dialog_lookalike(dialog, boxes):
        return "TRANSITION", dict(kind="dialog_lookalike", what=what, title=dialog.get("title"))
    if tower := tower_dialog(dialog, boxes):
        return tower
    if "審査基準" in (dialog.get("title") or ""):
        tower = tower_page(img, boxes)
        if tower and tower[0] == "TOWER_FORMATION":
            return tower
    return "DIALOG", dialog


def _exam_page(img, boxes):
    if _has(boxes, "開始確認", (0, 90)) and _has(boxes, "選抜試験メモリー") and _has(boxes, "本戦へ"):
        return "HIF_FINALS_START", read_finals_start(boxes, img)
    if _has(boxes, "現在順位", (100, 300)):
        return "HIF_FINALS_RANKING", read_finals_ranking_page(img, boxes)
    if _has(boxes, "スター性獲得", (280, 520)) or _has(boxes, "性獲得", (280, 520)):
        return "STAR_GAIN", read_star_gain(img)
    headings = [t for t, b in boxes if b[3] <= 90 and b[0] < 200]
    if any("獲得" in t and "SELECT" in t.upper() for t in headings) and _has(boxes, "獲得", (1100, 1220)):
        return "LEGEND_CARD_PICK", {}
    if any(t.strip() == "コピー" for t in headings) and any(
            t.strip().endswith("コピー") and _in_row(b, (1100, 1220)) for t, b in boxes):
        return "SKILL_CARD_COPY", {}
    if (_has(boxes, "突破ライン") and _has(boxes, "合格条件")) or _has(boxes, "優勝条件"):
        return "HIF_EXAM_BRIEFING", read_exam_briefing(img, boxes)
    return None


def _daily_page(img, boxes):
    texts = [t for t, _ in boxes]
    if _has(boxes, "カスタマイズ完了"):
        return "PITEM_CUSTOMIZE_DONE", {}
    if any("カスタム" in t and "選択して" in t for t in texts):
        return "PITEM_CUSTOMIZE", {}
    if _has(boxes, "完了", (40, 140)) and _has(boxes, "プロデュース", (0, 120)) and _has(boxes, "ファン数"):
        return "PRODUCE_END", {}
    menu = (900, 1200)
    if _has(boxes, "リタイア", menu) and (_has(boxes, "P手帳", menu) or _has(boxes, "中断", menu)):
        return "MENU", {"kind": "produce"}
    if any(b[3] <= LOG_HEADER_MAX_Y and re.search(r"\d+日目$", t) for t, b in boxes) and _log_close(img):
        return "PRODUCE_LOG", {"close": list(LOG_CLOSE)}
    from .customize import is_special_guidance, read_customize_result, read_special_guidance

    combined = "".join(texts)
    if "カスタマイズしまし" in combined:
        return "CUSTOMIZE_RESULT", read_customize_result(next((t for t in texts if "をカスタマイズ" in t), combined))
    if is_special_guidance(boxes):
        return "SPECIAL_GUIDANCE", read_special_guidance(img, boxes)
    if _has(boxes, "プロフィール") and _has(boxes, "名刺"):
        return "MENU", {"kind": "home"}
    if _has(boxes, "差し入れ", (0, 100)) and any(b[3]-b[1] >= 50 and _in_row(b, (800, 1000)) for _, b in boxes):
        return "GIFT", read_gift(img)
    for text in texts:
        if text.endswith("を強化しました"):
            return "UPGRADE_RESULT", read_upgrade_result(text)
    if kind := _transition_kind(boxes):
        return "TRANSITION", {"kind": kind}
    if event := event_dialogue(boxes):
        return "commu", event
    return None


def _classify_page(img):
    from .tower import tower_page

    dialog = read_dialog(img)
    boxes = _texts(img)
    if dialog is not None:
        return _dialog_page(img, dialog, boxes)
    if tower := tower_page(img, boxes):
        return tower
    from .deck import ACQUIRE_BAR

    if any(_in_row(b, ACQUIRE_BAR[1::2]) for _, b in boxes):
        if (acquired := acquire_over(img)) is not None:
            return "ACQUIRE", acquired
    return _exam_page(img, boxes) or _daily_page(img, boxes)


_last = None


def classify_page(img):
    """同一帧的分类和字段提取共用一次读图。保留一帧，细字变化也重新读取。"""
    global _last
    key = (img.shape, img.tobytes())
    snapshot = _last
    if snapshot is not None and snapshot[0] == key:
        return snapshot[1]
    hit = _classify_page(img)
    _last = key, hit
    return hit


def page_fields(page, img):
    if page == "ACQUIRE" and (acquired := acquire_over(img)) is not None:
        return acquired
    hit = classify_page(img)
    if hit is None or hit[0] != page:
        return {"error": f"画面不再是 {page}"}
    fields = hit[1]
    if page == "DIALOG":
        kind = fields.get("kind")
        if kind in CONFIRM_DIALOG_KINDS:
            from .deck import read_confirm_dialog

            return dict(fields, confirm=read_confirm_dialog(img))
        reader = {"comm_error": read_comm_error, "retry_confirm": read_retry_confirm, "refresh_confirm": read_refresh_confirm}.get(kind)
        if reader:
            return dict(fields, confirm=reader(img, fields.get("y")))
    return fields


GIFT_REGION = (40, 520, 680, 1100)
GIFT_MIN_AREA = 1500
STAR_GAIN_BOX = (160, 560, 520, 880)
BRIEF_ROWS = {"Vo": 930, "Da": 1010, "Vi": 1090}
BRIEF_EXAM_BY_PARTICIPANTS = {128: 1, 64: 2, 32: 3}
BRIEF_ICON_X2 = 130
BRIEF_PCT_COL = (296, 466)
BRIEF_PCT_RE = r'(\d{2,6})(?:[%“”"]|$)'
START_STAR_X0 = 484


def read_gift(img):
    left, top, right, bottom = GIFT_REGION
    hsv = cv2.cvtColor(img[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    bag = cv2.inRange(hsv, (0, 120, 200), (179, 255, 255))
    joined = cv2.morphologyEx(bag, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, centers = cv2.connectedComponentsWithStats(joined)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] >= GIFT_MIN_AREA:
            return {"bag": [left + int(centers[i, 0]), top + int(centers[i, 1])]}
    return {"bag": None}


def read_upgrade_result(text):
    from .deck import card_from_name

    label = text.removesuffix("を強化しました")
    card = card_from_name(label)
    if not card:
        return dict(name=label, card_id=None, upgrade=None, text=text)
    level = card["upgrade"]
    return dict(name=card["name"] + "+" * level, card_id=card["card_id"], upgrade=level+1, text=text)


def read_star_gain(img):
    # 动画中下方数字还在滚动，星数的有效值要等行动页。
    options = []
    for label, b in _region_texts(img, *STAR_GAIN_BOX):
        if 180 <= _cx(b) <= 330 and 590 <= _cy(b) <= 740 and re.fullmatch(r"[+＋]\d+", label):
            options.append((b[3] - b[1], int(label[1:])))
    shown = None
    for options_ocr in ({}, {"scale": 2}):
        if match := re.fullmatch(r"(\d{1,4})[)）]?", _read(img[775:840, 352:520], **options_ocr)):
            shown = int(match[1])
            break
    return dict(gain=max(options, default=(0, None))[1], star=None, star_shown=shown)


def _agree(*values):
    votes = Counter(v for v in values if v is not None and v != "")
    return next((value for value, n in votes.items() if n >= 2), None)


def read_hud_resources(img):
    from .action import POINTS_BOX, STAMINA_BOX, read_stamina
    from .digits import read_dddd, read_text

    def font(b):
        value, _ = read_text(img, b)
        return int(value) if value.isdigit() else None

    left, top, right, bottom = POINTS_BOX
    pts = re.search(r"\d+", ocr.ocr_line(img[top:bottom, left:right], scale=4, languages=("en-US",)))
    current, maximum = read_stamina(img) or (None, None)
    x, y, end, base = STAMINA_BOX
    hp, capacity = (x, y, 380, base), (382, y, end, base)
    return dict(stamina=_agree(current, font(hp), read_dddd(img, hp)),
                max_stamina=_agree(maximum, read_dddd(img, capacity)),
                produce_point=_agree(int(pts[0]) if pts else None, font(POINTS_BOX), read_dddd(img, POINTS_BOX)))


def read_interval(img):
    from .shop import read_interval_shelf

    shelf = read_interval_shelf(img)
    return dict(read_hud_resources(img), complete=shelf["complete"],
                interval=shelf["interval"] if shelf["complete"] else None, dialog=overlay_dialog(img))


def _pct_agreement(img, b, candidates):
    """倍率的两个来源要能对齐。数字模型有时把左侧箭头也读成了一位。"""
    from .digits import read_percent_digits

    read = read_percent_digits(img, b)
    if read is not None:
        text = str(read)
        for digits in candidates:
            if len(digits) >= 2 and (text.startswith(digits) or text.startswith(digits, 1)):
                return int(digits)
    return None


def _brief_pct(img, digits, b):
    x, y, right, bottom = b
    area = (max(0, x-4), max(0, y-4), right+4, bottom+4)
    return _pct_agreement(img, area, (digits, digits[1:]))


def _brief_pct_merged(img, row, cy):
    start, end = BRIEF_PCT_COL
    for line, b in row:
        hit = re.search(r"(\d{2,})%", line)
        if not hit or b[0] >= end or b[2] <= start:
            continue
        y = _cy(b) if b[3] > b[1] else cy
        area = (start, max(0, y-30), end, y+30)
        candidates = (hit[1][-size:] for size in range(min(len(hit[1]), 6), 1, -1) if hit[1][-size] != "0")
        if (pct := _pct_agreement(img, area, candidates)) is not None:
            return pct
    return None


def _cut_box(text, end, b):
    if end >= len(text) or not text:
        return tuple(b)
    x, y, right, bottom = b
    return x, y, x + round((right-x) * end / len(text)), bottom


def _brief_row(img, boxes, y):
    row = [(text, b) for text, b in boxes if abs(_cy(b) - y) <= 30]
    value = pct = None
    # 优先分框属性，再从整行「属性值＞倍率%」的左侧读取。
    for text, b in row:
        if b[0] < 230 and b[2] > BRIEF_ICON_X2 and (match := re.fullmatch(r"\D?(\d{2,4})", text)):
            value = int(match[1])
            break
    if value is None:
        for text, b in row:
            if b[0] < 230 and (match := re.match(r"\D?(\d{2,4})\s*[>＞]", text.strip())):
                value = int(match[1])
                break
    for text, b in row:
        if 230 <= b[0] <= 340 and (match := re.match(BRIEF_PCT_RE, text.strip())):
            pct = _brief_pct(img, match[1], _cut_box(text.strip(), match.end(), b))
            break
    return value, pct if pct is not None else _brief_pct_merged(img, row, y)


def read_exam_briefing(img, boxes):
    line = next((t for t, _ in boxes if "突破ライン" in t), "")
    exam = re.search(r"試験(\d)", line)
    exam_no = int(exam[1]) if exam else None
    rank_line = participants = None
    rank_text = " ".join(t for t, b in boxes if abs(_cy(b) - 635) <= 25)
    if counts := re.search(r"(\d+)\s*/\s*(\d+)\s*人", rank_text):
        first, participants = map(int, counts.groups())
        if participants == 2 * first:
            rank_line = first
            if exam_no is None:
                exam_no = BRIEF_EXAM_BY_PARTICIPANTS.get(participants)
    params, multiplier = {}, {}
    for key, y in BRIEF_ROWS.items():
        params[key], multiplier[key] = _brief_row(img, boxes, y)
    star = next((int(t) for t, b in boxes if b[0] < 230 and abs(_cy(b) - 852) <= 25 and re.fullmatch(r"\d{1,4}", t)), None)
    complete = _has(boxes, "ボーナス") is None
    return dict(exam_no=exam_no, rank_line=rank_line, participants=participants, star=star,
                star_ok=True if _has(boxes, "達成", (820, 880)) else None, params=params,
                multiplier_pct=multiplier if complete else dict.fromkeys(params), complete=complete,
                finals=_has(boxes, "優勝条件") is not None)


def icon_runs(img, box):
    """返回属性值之间的圆形分隔图标。两端均含。"""
    x, y, end, bottom = map(int, box)
    crop = img[max(y, 0):bottom, max(x, 0):end]
    if not crop.size:
        return []
    mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 120, 150), (179, 255, 255))
    columns = np.count_nonzero(mask, axis=0) >= max(4, len(crop)//4)
    return [(a+x, b+x-1) for a, b in _runs(columns) if b-a >= 8]


def _digits(text):
    return re.sub(r"\D", "", text)


def _split_param_row(img, box):
    icons = icon_runs(img, box)
    cells = []
    for i, (_, edge) in enumerate(icons):
        left = edge + 1
        right = icons[i+1][0] if i + 1 < len(icons) else int(box[2])
        value = _digits(_read(img[int(box[1]):int(box[3]), left:right], scale=2))
        if 2 <= len(value) <= 4:
            cells.append(((left + right)//2, int(value)))
    return cells


def _growth_pct(text):
    number = re.search(r"(\d{1,2})\s*[.:,，．]\s*(\d)(?!\d)", text) or re.search(r"(?<!\d)(\d{2})(\d)\s*%", text)
    return float(".".join(number.groups())) if number else None


def _star_cut_badge(img, box):
    x, y, right, bottom = box
    mid = _cx(box)
    region = img[y:bottom, mid:right]
    if not region.size:
        return box
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 140, 140), (8, 255, 255)) | cv2.inRange(hsv, (170, 140, 140), (179, 255, 255))
    edges = np.flatnonzero((red != 0).mean(axis=0) >= .25)
    return (max(x, START_STAR_X0), y, mid + int(edges[0])-2, bottom) if edges.size else box


def _memory_star(img, boxes):
    cells = [(t, b) for t, b in boxes if _in_row(b, (430, 465)) and 440 <= _cx(b) <= 600 and re.fullmatch(r"\d{2,5}", t)]
    if not cells:
        return None
    if img is not None and ocr.engine() != "vision":
        from .digits import read_dddd

        original = tuple(cells[0][1])
        cropped = _star_cut_badge(img, original)
        value = read_dddd(img, cropped)
        if value is not None and 10 <= value <= 9999:
            return value
        if original != cropped:
            return None
    candidates = [(_cx(b), t) for t, b in cells if len(t) <= 4]
    return int(min(candidates)[1]) if candidates else None


def read_finals_start(boxes, img=None):
    def triple(values):
        return dict(zip(BRIEF_ROWS, values, strict=True)) if len(values) == 3 else None

    idol = next((t for t, b in boxes if b[0] >= 480 and _in_row(b, (150, 230)) and not re.search(r"\d", t)), None)
    row = [(t, b) for t, b in boxes if _in_row(b, (482, 512))]
    values = sorted((_cx(b), t) for t, b in row if re.fullmatch(r"\D?\d{2,4}", t))
    params = [(x, int(_digits(t))) for x, t in values]
    if len(params) != 3 and img is not None:
        for text, b in row:
            if len(_digits(text)) > 4:
                params.extend(_split_param_row(img, b))
        params.sort()
    growth = sorted((_cx(b), t) for t, b in boxes if _in_row(b, (514, 540)))
    rates = [rate for _, t in growth if (rate := _growth_pct(t)) is not None]
    selected = dict(idol=idol, star=_memory_star(img, boxes), params=triple([v for _, v in params]),
                    growth_pct=triple(rates), deck=None, pitems=None)
    return dict(selected_memory=selected, qualify_memories=None)


# A finals cut line adds a fourth participant. The result rows keep the
# same vertical pitch, including the Log button used to locate the player.
RESULT_ROW_Y = (324, 503, 682, 861)
RESULT_SCORE_MAX = 2_999_999
GAIN_PLUS_W = 14
_THOUSANDS = r"\d{1,3}(?:,\d{3})+"
_RESULT_LINE = re.compile(rf"({_THOUSANDS})(?:\s*[^\d,\s]{{1,2}}\s*({_THOUSANDS}|\d{{1,7}}))?")
_OUTCOMES = {"敗退": False, "突破": True, "優勝": True, "準優勝": True}


def _gain_columns(img, start, y, right, bottom):
    crop = img[y+8:bottom-8, start:right]
    if crop.size:
        mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (90, 120, 150), (115, 255, 255))
        return start + np.flatnonzero(np.count_nonzero(mask, axis=0) >= 3)
    return ()


def gain_right(img, box):
    """Follow the same blue digits past a clipped OCR box, stopping before ログ."""
    _, y, right, bottom = box
    if not isinstance(img, np.ndarray) or right >= 570:
        return right
    cols = _gain_columns(img, right - GAIN_PLUS_W, y, 570, bottom)
    if not len(cols) or cols[0] >= right:
        return right
    edge = int(cols[0])
    for column in cols[1:]:
        if column - edge > GAIN_PLUS_W:
            break
        edge = int(column)
    return max(right, edge + 1)


def _gain_cut(img, box, n_total, n_gain):
    """白色总分与蓝色本轮加分的分界，无法取色时按字数估计。"""
    x, y, right, bottom = box
    start = x + (right-x) * 35 // 100
    cols = _gain_columns(img, start, y, right, bottom)
    if len(cols):
        return int(cols[0]) - 2
    return x + round((right-x) * n_total / (n_total + n_gain)) + 4


def _merged_score(img, listed, box, n_total, n_gain, *, gain):
    from .digits import read_dddd

    left, top, right, bottom = box
    cut = _gain_cut(img, box, n_total, n_gain)
    if gain:
        x1, x2 = cut, min(img.shape[1], right+6)
        begin, end = cut + GAIN_PLUS_W, min(img.shape[1], right+4)
    else:
        x1, x2 = max(0, left-6), cut
        begin, end = max(0, left-4), cut
    crop = img[max(0, top-6):bottom+6, x1:x2]
    enlarged = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) if crop.size else crop
    reread = _read(enlarged, scale=1)
    digits = _digits(reread if gain else re.split("[+＋]", reread)[0])
    number = read_dddd(img, (begin, max(0, top-4), end, bottom+4))
    independent = str(number) if number is not None else ""
    # 蓝字 OCR 的两次观察易同时读错 6/0。数字模型有时把加号读成首位 4。
    if gain and listed:
        if len(independent) == len(listed)+1:
            independent = independent.removeprefix("4")
        if len(independent) == len(listed):
            return int(independent)
    agreed = _agree(listed, digits, independent)
    return int(agreed) if agreed else None


def _merged_total(img, listed, box, n_total, n_gain):
    return _merged_score(img, listed, box, n_total, n_gain, gain=False)


def _merged_gain(img, listed, box, n_total, n_gain):
    return _merged_score(img, listed, box, n_total, n_gain, gain=True)


@cache
def _idol_names():
    from .. import master

    return tuple(row["lastName"] + row["firstName"] for row in master.rows("SELECT lastName, firstName FROM Character"))


def _idol_name(text):
    cleaned = text.replace(" ", "")
    candidates = ((SequenceMatcher(None, cleaned, key).ratio(), key) for key in _idol_names())
    score, best = max(candidates, key=lambda item: item[0], default=(0, None))
    return best if score >= .60 else None


def _row_name(boxes, score_box):
    cy = _cy(score_box)
    names = [(abs(cy-_cy(b)-55), t) for t, b in boxes if 200 <= b[0] <= 420 and 25 <= cy-_cy(b) <= 90
             and len(t) >= 2 and not re.search(r"\d{2}", t)]
    return _idol_name(min(names, key=lambda item: item[0])[1]) if names else None


def _rank_by_row_y(cy):
    return next((rank for rank, y in enumerate(RESULT_ROW_Y, 1) if abs(cy-y) <= 40), None)


def _split_gain_box(boxes, b):
    for label, other in boxes:
        if not (-25 <= other[0]-b[2] <= 30 and other[2] > b[2] and abs(sum(other[1::2]) - sum(b[1::2])) <= 30):
            continue
        match = re.fullmatch(r"[+＋十1]?\s*(\d{1,3}(?:[,、]\d{3})+)", label.replace(" ", ""))
        if match:
            bounds = b[0], min(b[1], other[1]), other[2], max(b[3], other[3])
            return match[1].replace("、", ","), bounds
    return None, b


def _result_rows(boxes, final):
    for line, b in boxes:
        if not 200 <= b[0] <= 420:
            continue
        match = _RESULT_LINE.fullmatch(re.sub(r"[、，.]", ",", line))
        if match:
            total, gain = match.groups()
            if final and not gain:
                gain, b = _split_gain_box(boxes, b)
            yield b, total, gain


def _result_entry(img, boxes, row, rank, player_y, number):
    from .hif import _result_score

    b, total, gain = row
    if gain:
        widths = len(total), len(gain)+1
        score = _merged_total(img, _digits(total), b, *widths)
        delta = _merged_gain(img, _digits(gain), b, *widths)
    else:
        score, _ = _result_score(img, _digits(total), b)
        delta = None
    if score is not None and score > RESULT_SCORE_MAX:
        score = None
    current = delta if delta is not None or number != 1 else score
    return dict(rank=rank, name=_row_name(boxes, b), score=score, gain=delta,
                me=player_y is not None and abs(player_y - _cy(b)) <= 50, round_score=current)


def _ranking(entries, *, kind, number=None, outcome=None, retry=None, upcoming=False):
    """排名页、轮次结算和最终结算有相同外层字段，分数的语义按页面区分。"""
    me = next((entry for entry in entries if entry["me"]), {})
    if kind == "final" and number is None:
        finals_round = 2
    elif not number:
        from .hif import finals_round_from_npc

        finals_round = finals_round_from_npc([entry["score"] for entry in entries if not entry["me"]])
    else:
        finals_round = number
    return dict(kind=kind, score=me.get("score"), round_score=me.get("round_score"), entries=entries,
                next=upcoming, my_score=me.get("score"), rank=me.get("rank"), finals_round=finals_round,
                round_result=number, retry=retry, my_gain=me.get("gain"), final=kind == "final" and number is None,
                outcome=outcome, passed=_OUTCOMES.get(outcome))


def _read_round_result(img, boxes, title):
    from .hif import read_retry

    match = re.search(r"ラウンド\s*(\d)", title or "")
    number = int(match[1]) if match else None
    log_y = next((_cy(b) for text, b in boxes if text.startswith("ログ")), None)
    badges = [(int(t), _cy(b)) for t, b in boxes if b[2] <= 140 and re.fullmatch("[1-9]", t)]
    entries = []
    rows = sorted(_result_rows(boxes, number is None), key=lambda row: row[0][1])
    for position, row in enumerate(rows, 1):
        cy = _cy(row[0])
        # 缺行时仍按原位置归属名次。
        digit = next((rank for rank, y in badges if abs(y-cy) <= 60), None)
        rank = digit or _rank_by_row_y(cy) or position
        entries.append(_result_entry(img, boxes, row, rank, log_y, number))
    outcome = next((t for t, b in boxes if t in _OUTCOMES and b[1] < 160), None)
    return _ranking(entries, kind="round_result" if number else "final", number=number, outcome=outcome, retry=read_retry(img))


def read_finals_ranking_page(img, boxes):
    title = next((t for t, _ in boxes if "ラウンド" in t and "結果" in t), None)
    if title or _has(boxes, "ログ") is not None:
        return _read_round_result(img, boxes, title)
    points = []
    for text, b in boxes:
        hit = re.search(r"([\d,]{3,})\s*pt", text, re.IGNORECASE)
        if hit and (value := _digits(hit[1])):
            points.append((_cy(b), int(value)))
    # 演出尚未结束时用左侧青色卡底确定已得分的本人行。
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    entries = []
    for rank, (y, value) in enumerate(sorted(points), 1):
        strip = hsv[max(0, y-150):max(1, y-20), 40:200]
        mask = cv2.inRange(strip, (85, 120, 150), (105, 255, 255))
        entries.append(dict(rank=rank, name=None, score=value, me=cv2.countNonZero(mask) / mask.size >= .30))
    return _ranking(entries, kind="standings", upcoming=_has(boxes, "NEXT") is not None)
