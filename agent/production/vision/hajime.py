"""初课程和考试。读数框取自 matto49/hiro-gakumas-hero df0d2ae9
vision/hajime.py (AGPL-3.0-or-later)，回合与剩余值复用 GKH 课程读数。
"""

import re

import cv2

from .schedule import visible_attribute

LESSON_ICON = (503, 40, 545, 90)
LESSON_ICON_MIN = 400
LESSON_TURNS_BOX = (60, 62, 150, 118)
LESSON_LEFT_BOX = (300, 125, 420, 172)
LESSON_PARAM_BOX = (560, 45, 700, 82)
FAILED_HEADER = (20, 120, 260, 200)


def _crop(img, region):
    left, top, right, bottom = region
    return img[top:bottom, left:right]


def lesson_attr(img):
    if getattr(img, 'shape', ())[:2] == (1280, 720):
        return visible_attribute(cv2.cvtColor(_crop(img, LESSON_ICON), cv2.COLOR_BGR2HSV), LESSON_ICON_MIN)


def lesson_goal(img):
    if img is None:
        return None
    from agent.production.vision.ui_templates import tpl, normalize

    frame = normalize(img)
    for name in ('Perfect', 'Clear'):
        if tpl(f'InProduce.Text{name}Until').find(frame) is not None:
            return name.lower()


def in_lesson(img):
    return lesson_goal(img) is not None


def lesson_turns(img):
    from agent.live_decision.live_core.cultivation import lesson_turns as countdown

    return countdown(img)


def lesson_turns_shown(img):
    # 选中牌时中央目标会消失。沿用同帧深色回合框及双数字框校验。
    from agent.live_decision.live_core.cultivation import lesson_hud_visible

    return lesson_hud_visible(img)


def _texts(img, region):
    from agent.production.vision.ocr import ocr

    return [text for text, _ in ocr(_crop(img, region), scale=2)]


def _amount(img, region):
    text = ''.join(_texts(img, region))
    if '込み' in text or 'ナス' in text:
        return None
    found = re.search(r'(\d{1,4})\s*$', text)
    return int(found[1]) if found else None


def read_lesson_hud(img):
    if target := lesson_goal(img):
        return dict(goal=target, left=_amount(img, LESSON_LEFT_BOX), param=_amount(img, LESSON_PARAM_BOX))


def exam_rank(img):
    from agent.production.vision.hif import read_hif_result

    try:
        observed = read_hif_result(img) or {}
    except Exception:
        return None
    failed = any('不合格' in line for line in _texts(img, FAILED_HEADER))
    rank = observed.get('rank')
    if rank is None and not failed:
        return None
    result = dict(rank=rank, score=observed.get('score') if rank is not None else None, retry=observed.get('retry'))
    if failed:
        result['failed'] = True
    return result


def result_passed(res, need):
    return not res.get('failed') and res.get('rank') is not None and res['rank'] <= need
