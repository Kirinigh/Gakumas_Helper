# 页面顺序、图像阈值和字段参考 matto49/hiro-gakumas-hero df0d2ae9
# vision/classify.py (AGPL-3.0-or-later)，其中 KAA 模板及识别规则源自
# kotones-auto-assistant (GPL-3.0)。选项定位复用本项目 route/daily.py 的轮廓判据。
"""将单帧映射为培育、考试或场外页面。此层只读图，不触发动作。"""
from __future__ import annotations

from functools import cache
from dataclasses import dataclass

import cv2
import numpy as np

from .ui_templates import PACK, box, tpl


@dataclass(frozen=True)
class PageHit:
    name: str
    source: str | None = None
    area: str = "produce"
    fields: dict | None = None


UNKNOWN = PageHit("unknown", "none", "unknown")
INTERVAL_TITLE_BAND = (0, 0, 260, 220)
INTERVAL_TITLE_MIN = 0.88
SELECT_TITLE_BOX = (230, 590, 370, 670)
CHANGE1_RELAXED = (0.55, 0.90)
DRINK_DIALOG_MIN_SCORE = 0.60
DIALOG_SCENE = {"pdrink_max": "PDRINK_MAX", "reward_skip": "PDRINK_MAX_CONFIRM"}
CARD_OR_DRINK = {"SELECT_CARD", "SELECT_DRINK"}
SIGNATURE_DEFER = {"OUTING", "STUDY"}
ACQUIRE_OVER = {"CONSULT"}

# 先排除能覆盖后方标题的对话框。内部列表的顺序也是冲突时的优先级。
_OVERLAYS = (
    ("OUTING_STAMINA_MAX", "TextOutingStaminaMax"),
    ("PDRINK_MAX", "TextPDrinkMax"),
    ("PDRINK_MAX_CONFIRM", "TextPDrinkMaxConfirmTitle"),
    ("IDLE", "TextSkillCardSelectGuideDialogTitle"),
    ("PRODUCE_END", "ProduceScore.TitleText", "End.ButtonGenerate"),
)
_SELECTIONS = (("SELECT_CARD", "TextSkillCard"), ("SELECT_PITEM", "TextPItem"), ("SELECT_DRINK", "TextPDrink"))
_OPERATIONS = (("SKILL_CARD_ENHANCE", "IconTitleSkillCardEnhance"), ("SKILL_CARD_REMOVAL", "IconTitleSkillCardRemoval"))
_LESSON_OR_EXAM = (
    ("PRACTICE", "TextClearUntil", "TextPerfectUntil"),
    ("EXAM", "TextExamRankSmallFirst", "TextExamRankLargeFirst"),
)


def loading(img) -> bool:
    # BGR 各取最高位，统计上方 35% 出现了几种二值色。
    b, g, r = cv2.split(img[:int(img.shape[0] * .35)])
    codes = (b >> 7) | ((g >> 7) << 1) | ((r >> 7) << 2)
    return np.count_nonzero(np.bincount(codes.ravel())) <= 2


def at_home(img) -> bool:
    return tpl("Daily.ButtonHomeCurrent").exists(img)


def _white(img):
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 0, 200), (180, 30, 255))


@cache
def _colour_template(path):
    # 与 ui_templates 的路径读取方式一致，支持中文安装目录。
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def at_commu(img) -> bool:
    skip = tpl("Common.ButtonCommuSkip")
    if skip.exists(img, threshold=.6):
        return True
    letters = _white(_colour_template(PACK / skip.file))
    return float(cv2.matchTemplate(_white(img), letters, cv2.TM_CCOEFF_NORMED).max()) >= .6


def has_card_letters(img) -> bool:
    area = box("InProduce.SkillCardSelect.CardsBox").xywh
    return any(tpl("InProduce." + mark).exists(img, threshold=.65, region=area) for mark in "AM")


def option_regions(img) -> list:
    """按屏幕纵坐标列出选项。有选中项时顶行是说明。"""
    from .ocr import Box

    left, top, right, bottom = box("InProduce.BoxCommuEventButtonsArea")
    panel = img[top:bottom, left:right]
    border = cv2.Canny(cv2.threshold(panel, 190, 255, cv2.THRESH_BINARY)[1], 200, 250)
    kernel = np.ones((7, 7), np.uint8)
    outline = cv2.dilate(cv2.morphologyEx(border, cv2.MORPH_CLOSE, kernel), kernel)
    contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = sorted((cv2.boundingRect(c) for c in contours), key=lambda rect: rect[1])
    rows = [(x, y, w, h) for x, y, w, h in rows if 350 < w < 660 and h > 60]
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    if any(h < 100 and (gray[y:y+h, x:x+w] > 190).mean() < .5 for x, y, w, h in rows):
        rows = rows[1:]
    return [Box(left+x, top+y, left+x+w, top+y+h) for x, y, w, h in rows if h < 100]


def option_buttons(img) -> int:
    return len(option_regions(img))


def _event_options(img) -> int:
    from .event import grey_rows

    return option_buttons(img) + len(grey_rows(img))


def interval_title_visible(img) -> bool:
    """恢复到轮间时左上标题会发生纵向位移。"""
    if img is None:
        return False
    start, top, stop, bottom = INTERVAL_TITLE_BAND
    region = img[top:bottom, start:stop]
    path = PACK / tpl("InProduce.HifInterval.Title").file
    if not path.is_file():
        return False
    badge = _colour_template(path)
    if badge is None or any(a < b for a, b in zip(region.shape[:2], badge.shape[:2])):
        return False
    return float(cv2.matchTemplate(region, badge, cv2.TM_CCOEFF_NORMED).max()) >= INTERVAL_TITLE_MIN


def _any(img, *names) -> bool:
    return any(tpl(name).exists(img) for name in names)


def change1(img) -> bool:
    tip = tpl("InProduce.DialogCardChange1.TipText")
    low, high = CHANGE1_RELAXED
    return tip.exists(img) or (tip.exists(img, threshold=low)
                               and tpl("InProduce.DialogCardChange1.ButtonNext").exists(img, threshold=high))


def _title(img, name) -> bool:
    hit = tpl(name).find(img)
    if hit is None:
        return False
    left, top, right, bottom = SELECT_TITLE_BOX
    p = hit.rect.center
    return left <= p.x <= right and top <= p.y <= bottom


def _first(img, rules, recognize=_any) -> str | None:
    for page, *anchors in rules:
        if recognize(img, *("InProduce." + key for key in anchors)):
            return page
    return None


def _daily(img) -> str | None:
    criteria = _any(img, "InProduce.TextReviewCriteria")
    if criteria:
        if _any(img, "InProduce.TextPDiary", "InProduce.ButtonFinalPracticeVisual"):
            return "ACTION_SELECT"
        if _any(img, "InProduce.IconTitleStudy"):
            return "STUDY" if _event_options(img) > 1 else "IDLE"
    # NIA 的票数面板会替代審査基準，仍然有独立的相談、外出标题。
    elif _any(img, "InProduce.IconTitleConsult"):
        return "CONSULT"
    if _any(img, "InProduce.TitleIconOuting"):
        return "OUTING" if _event_options(img) > 1 else "IDLE"
    if criteria:
        if _any(img, "InProduce.IconTitleConsult"):
            return "CONSULT"
        if _any(img, "InProduce.IconTitleAllowance"):
            return "ALLOWANCE"
        if _any(img, "InProduce.HifInterval.Title") or interval_title_visible(img):
            return "HIF_ROUND_INTERVAL"
        if option_buttons(img) > 1:
            return "INITIAL_CHOICE"
    return None


def template_scene(img) -> str | None:
    if loading(img):
        return "LOADING"
    primary = _first(img, _OVERLAYS) or _first(img, _SELECTIONS, _title) or _first(img, _OPERATIONS)
    if primary:
        return primary
    if change1(img):
        return "SKILL_CARD_CHANGE_1"
    if _any(img, "InProduce.DialogCardChange2.Title"):
        return "SKILL_CARD_CHANGE_2"
    return _daily(img) or _first(img, _LESSON_OR_EXAM)


def card_or_drink(img) -> str:
    if change1(img):
        return "SKILL_CARD_CHANGE_1"
    for name, label in _SELECTIONS:
        if name in CARD_OR_DRINK and _any(img, "InProduce." + label):
            return name
    return "SELECT_CARD" if has_card_letters(img) else "SELECT_DRINK"


def selecting_dialog(img) -> str | None:
    if not _any(img, "InProduce.AcquireBtnDisabled"):
        return None
    if has_card_letters(img):
        return "SELECT_CARD"
    from .drinks import read_drink_dialog

    if any(slot["score"] >= DRINK_DIALOG_MIN_SCORE for slot in read_drink_dialog(img)):
        return "SELECT_DRINK"
    return None


def pixel_fallback(img) -> str | None:
    if img is None or img.shape[0] < img.shape[1]:
        return None
    from .items import drink_full_badge
    from .quick import fallback_page

    return fallback_page(img) or ("SELECT_DRINK" if drink_full_badge(img) else None)


def _specialized(img) -> PageHit | None:
    """考试宿主及首次进入培育有比通用模板更精确的识别器。"""
    from .hif import is_hif_exam, is_hif_result
    from .deck import is_deck_list
    from .tower import is_tower_exam
    from .support import is_start_confirm
    from .pitem_select import is_select_pitem

    for probe, name, source in (
        (is_hif_exam, "HIF_EXAM", "exam_ocr"),
        (is_tower_exam, "TOWER_EXAM", "tower_ocr"),
        (is_hif_result, "HIF_EXAM_RESULT", "exam_ocr"),
        (is_select_pitem, "SELECT_PITEM", "pitem_ocr"),
        (is_start_confirm, "PRODUCE_START_CONFIRM", "start_ocr"),
        (is_deck_list, "DECK_LIST", "deck_ocr"),
    ):
        if probe(img):
            return PageHit(name, source, "outside" if name == "PRODUCE_START_CONFIRM" else "produce")
    return None


def _template_or_page(img) -> PageHit | None:
    from .pages import acquire_over, classify_page

    page = template_scene(img)
    if page == "SELECT_PITEM":
        full = classify_page(img)
        if full and full[0] == "PRODUCE_LOG":
            return PageHit("PRODUCE_LOG", "page_ocr")
    if page in (None, "IDLE"):
        if selected := selecting_dialog(img):
            return PageHit(selected, "pixel")
        if full := classify_page(img):
            name, fields = full
            if name == "DIALOG" and not fields.get("danger"):
                name = DIALOG_SCENE.get(fields.get("kind"), name)
            home = name == "MENU" and fields.get("kind") == "home"
            return PageHit(name, "page_ocr", "outside" if home else "produce", fields)
    if page in ACQUIRE_OVER and acquire_over(img) is not None:
        return PageHit("ACQUIRE", "page_ocr")
    return PageHit(page, "template") if page else None


def classify_scene(img) -> PageHit:
    if img is None:
        return UNKNOWN
    if img.shape[0] < img.shape[1]:
        return PageHit("LIVE", "landscape")
    if specific := _specialized(img):
        return specific
    from .signature import match

    name, _ = match(img)
    if name and name not in SIGNATURE_DEFER:
        return PageHit(card_or_drink(img) if name in CARD_OR_DRINK else name, "signature")
    if at_home(img):
        return PageHit("home", "template", "outside")
    if recognized := _template_or_page(img):
        return recognized
    if fallback := pixel_fallback(img):
        return PageHit(fallback, "pixel")
    return PageHit("commu", "template", "outside") if at_commu(img) else UNKNOWN


def _not_card_move(hit: PageHit, img) -> PageHit:
    if hit.name == "SKILL_CARD_REMOVAL":
        if _any(img, "InProduce.DialogCardChange2.Title"):
            return PageHit("SKILL_CARD_CHANGE_2", "template")
    elif hit.name != UNKNOWN.name:
        return hit
    from .card_move import is_card_move

    return PageHit("EXAM_CARD_MOVE", "page_ocr") if is_card_move(img) else hit


def classify(img) -> PageHit:
    """保留快速识别的目标位置和字段，供同一帧的执行层使用。"""
    if img is None:
        return UNKNOWN
    if img.shape[0] > img.shape[1]:
        from .quick import quick_page

        if info := quick_page(img):
            fields = dict(info.get("fields", {}), _quick=info)
            return _not_card_move(PageHit(info["page"], "quick", fields=fields), img)
    return _not_card_move(classify_scene(img), img)
