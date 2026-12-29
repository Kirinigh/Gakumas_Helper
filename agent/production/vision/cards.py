"""Resolve visible strength separately from the artwork shared by all card levels.

Reference: matto49/hiro-gakumas-hero df0d2ae9, vision/cards.py
(AGPL-3.0-or-later). KAA recognition, master and template conventions
originate from kotones-auto-assistant (GPL-3.0).
"""

import json

import cv2
import numpy as np

UPGRADE_RED_MIN = 20
UPGRADE_RED_MAX_FRAC = .25
UPGRADE_PLUS_SAT = 150


def _reds(hsv):
    # The same marker is still visible on greyed-out choices.
    hue, saturation, value = cv2.split(hsv)
    return ((hue <= 10) | (hue >= 170)) & (saturation >= 60) & (value >= 90)


def red_mask(img):
    return _reds(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)).astype(np.uint8) * 255


def _marker(img, letter, window):
    left, top, right, bottom = window
    x, y = letter.x1 + letter.w // 2, letter.y1
    hsv = cv2.cvtColor(img[y + top:y + bottom, x + left:x + right], cv2.COLOR_BGR2HSV)
    red = _reds(hsv)
    total = int(red.sum())
    # Reject skin tones in red artwork, but report the original count to diagnostics.
    if total > red.size * UPGRADE_RED_MAX_FRAC:
        red &= hsv[:, :, 1] >= UPGRADE_PLUS_SAT
    return bool(red.sum() >= UPGRADE_RED_MIN), total


def dialog_card_upgraded(img, letter):
    return _marker(img, letter, (2, -110, 57, -50))


def hand_card_upgraded(img, letter):
    return _marker(img, letter, (65, -55, 95, -28))


def card_version(card_id, upgrade_count):
    from agent.production import master

    return master.card(card_id, upgrade_count)


def _description_lines(parts):
    line, effect, prefix = '', None, False
    for part in parts:
        text = (part.get('text') or '').replace('<nobr>', '').replace('</nobr>', '')
        origin = part.get('originProduceExamEffectId')
        condition = part.get('originProduceExamTriggerId')
        label = not (origin or condition) and part.get('produceDescriptionType') == 'ProduceDescriptionType_ProduceDescription'
        # Costs and draw-at-start text precede the effects. Triggers belong
        # with the effect unless they end in a standalone play condition.
        if label or (prefix and (origin or condition)) or (effect and origin and effect != origin):
            yield line.strip()
            line, effect, prefix = '', None, False
        line += text
        effect = origin or effect
        if label or (condition and line.endswith('使用可')):
            yield line.strip()
            line, effect, prefix = '', None, False
        elif not (effect or condition) and text.strip():
            prefix = True
    yield line.strip()


def full_text(card):
    try:
        parts = json.loads(card.produce_descriptions or '[]')
    except json.JSONDecodeError:
        return card.effect_display_text
    return '\n'.join(filter(None, _description_lines(parts))) or card.effect_display_text


def card_summary(card, *, upgraded=None):
    if card is None:
        return None
    if upgraded:
        # A red marker alone only establishes the first upgrade. Callers
        # with an exact level pass the resolved version without this flag.
        card = card_version(card._id, 1) or card
    extra = {'type': card.cost_type, 'value': card.cost_value} if card.cost_value else None
    return dict(
        card_id=card._id, name=card.name, upgrade=card.upgrade_count or 0, plan=card.plan_type,
        category=card.category, rarity=card.rarity, genki_cost=card.stamina or None,
        hp_cost=card.force_stamina or None, extra_cost=extra, effect=full_text(card),
    )
