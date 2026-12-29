"""GKH 培育帧的只读分派。场景与取样框对照 matto49/hiro-gakumas-hero
df0d2ae9 vision/extract.py (AGPL-3.0-or-later)，KAA 识别接口和模板源于
kotones-auto-assistant (GPL-3.0)。
"""

import re
import time
from contextlib import contextmanager
from contextvars import ContextVar

from .ocr import ocr

_overrides = ContextVar('gkh_offer_readers', default=(None, None))


@contextmanager
def readers(*, read_action_select=None, dialog_card_upgraded=None, select_card_options=None):
    """仅在当前培育任务启用现有补读。ChinAI 和 HIF 奖励识别可独立嵌套。"""
    from . import card_select

    action, upgraded = _overrides.get()
    token = _overrides.set((read_action_select or action, dialog_card_upgraded or upgraded))
    try:
        with card_select.readers(options=select_card_options):
            yield
    finally:
        _overrides.reset(token)


def read_action_select(img):
    from .action import read_action_select as read

    return read(img)


def dialog_card_upgraded(img, letter):
    from .cards import dialog_card_upgraded as read

    return read(img, letter)


def select_card_options(image):
    """派发前复核与页面首读必须使用同一套三选一识别。"""
    from .card_select import select_card_options as read

    return read(image)


def _action_select(img):
    from .items import read_bar_drinks

    read = _overrides.get()[0] or read_action_select
    return read(img).to_dict() | read_bar_drinks(img)


def _consult(img):
    from .shop import read_consult
    from .items import read_bar_drinks
    from .pages import read_hud_resources

    return read_consult(img) | read_bar_drinks(img) | read_hud_resources(img)


def _words(crop, **options):
    return ''.join(text for text, _ in ocr(crop, **options))


def _dialog_counter(img, box, button=None):
    x, y, right, bottom = box
    crop = img[y:bottom, x:right]
    for kwargs in ({}, {'scale': 1}, {'scale': 2}):
        if hit := re.search(r'あと\s*(\d+)\s*回', _words(crop, **kwargs)):
            return int(hit[1])
    # 按钮与角标一起消失才可记作已耗尽。仅角标读空时不能承诺尚有次数。
    if button:
        (x, y, right, bottom), label = button
        if label not in _words(img[y:bottom, x:right]):
            return 0
    return None


def _select_card(img):
    from .cards import card_summary
    from .card_select import recommended_flags

    cards = select_card_options(img)
    flags = recommended_flags(img, cards)
    check = _overrides.get()[1] or dialog_card_upgraded
    options = []
    for slot, card in enumerate(cards):
        plus, pixels = check(img, card.rect)
        option = dict(slot=slot, recommended=flags[slot], box=list(card.rect.xywh), upgrade_red_px=pixels)
        options.append(option | (card_summary(card.card, upgraded=plus) or {}))
    data = dict(options=options, recommended=next((i for i, flag in enumerate(flags) if flag), None))
    if options:
        data['excludes_left'] = _dialog_counter(img, (40, 1038, 230, 1078), ((40, 1070, 240, 1120), '除去'))
        data['rerolls_left'] = _dialog_counter(img, (500, 1038, 700, 1078), ((490, 1070, 700, 1120), '抽選'))
    return data


def dialog_cancelable(img):
    for scale in (2, 1):
        labels = [s.replace(' ', '') for s, _ in ocr(img[1100:1200], scale=scale)]
        if any('キャンセル' in s for s in labels):
            return True
        if any('強化' in s or '削除' in s for s in labels):
            return False
    return None


def _grid(scene, img):
    from . import deck

    enhance = scene == 'SKILL_CARD_ENHANCE'
    data = deck.read_card_dialog(img, deck.ENHANCE_GRID) if enhance else deck.read_card_dialog(img)
    fields = dict(data, confirm=deck.read_confirm_dialog(img))
    if scene != 'SKILL_CARD_CHANGE_2':
        fields['cancelable'] = dialog_cancelable(img)
    if enhance:
        text = _words(img[470:680, 40:700], scale=2).replace(' ', '')
        focused = fields.get('selected') is not None or bool(fields.get('selected_card'))
        blocked = '強化できません' in text or '強化不可能' in text
        fields['upgradable'] = False if blocked else True if focused else None
    return fields


def _read(scene, img):
    match scene:
        case 'PRACTICE' | 'EXAM':
            from agent.production.perception.lesson import read_lesson

            return read_lesson(img).to_dict()
        case 'ACTION_SELECT':
            return _action_select(img)
        case 'SELECT_CARD':
            return _select_card(img)
        case 'SELECT_DRINK':
            from .items import read_held_drinks
            from .drinks import read_drink_dialog

            return dict(options=read_drink_dialog(img)) | read_held_drinks(img)
        case 'CONSULT':
            return _consult(img)
        case 'HIF_EXAM':
            from .hif import read_hif_exam

            return read_hif_exam(img)
        case 'HIF_EXAM_RESULT':
            from .hif import read_hif_result

            return read_hif_result(img)
        case 'SELECT_PITEM':
            from .pitem_select import read_pitem_select

            return read_pitem_select(img)
        case 'PRODUCE_START_CONFIRM':
            from .support import read_supports

            return read_supports(img)
        case 'STUDY' | 'OUTING' | 'EVENT_CHOICE':
            from .event import read_event_choices, read_event_choice_page

            return read_event_choice_page(img) if scene == 'EVENT_CHOICE' else read_event_choices(img)
        case 'DECK_LIST':
            from .deck import read_deck_list

            return read_deck_list(img)
        case 'SKILL_CARD_CHANGE_1':
            from .deck import read_change_candidates

            return read_change_candidates(img)
        case 'SKILL_CARD_REMOVAL' | 'SKILL_CARD_ENHANCE' | 'SKILL_CARD_CHANGE_2':
            return _grid(scene, img)
        case 'HIF_ROUND_INTERVAL':
            from .pages import read_interval

            return read_interval(img)
        case 'PDRINK_MAX':
            from .items import read_pdrink_max

            return read_pdrink_max(img) or {'error': '没有读到「手持ちのドリンク」'}
        case ('SPECIAL_GUIDANCE' | 'DIALOG' | 'ACQUIRE' | 'STAR_GAIN' | 'HIF_EXAM_BRIEFING' | 'PITEM_CUSTOMIZE'
              | 'PITEM_CUSTOMIZE_DONE' | 'MENU' | 'UPGRADE_RESULT' | 'TRANSITION' | 'GIFT' | 'PRODUCE_LOG'
              | 'CUSTOMIZE_RESULT' | 'HIF_FINALS_RANKING' | 'HIF_FINALS_START'):
            from .pages import page_fields

            return page_fields(scene, img)
    return NotImplemented


def extract(scene: str, img) -> tuple[dict | None, float]:
    """无读取器、读取失败、正常字段三种结果供会话层分别记录。"""
    started = time.perf_counter()
    try:
        result = _read(scene, img)
    except Exception as exc:
        result = {'error': repr(exc)}
    if result is NotImplemented:
        return None, 0.
    return result, 1000 * (time.perf_counter() - started)
