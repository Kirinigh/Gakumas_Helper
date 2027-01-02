"""Supplement unread HIF reward cards using GKH's existing offer reader."""

import json
from pathlib import Path
from functools import cache

from agent.utils.runtime_paths import resolve_packaged_runtime_path
from agent.card_selection.model import ModelIntegrityError
from agent.live_decision.catalog import SkillCardFeatureCatalog

from .outing import outing_offer_boxes
from .activity_production import read_card_offers
from .nonbattle_inventory import load_flat_inventory_readers

REWARD_PAGES = frozenset({
    'SELECT_CARD', 'SELECT_DRINK', 'SELECT_PITEM', 'PITEM_CUSTOMIZE', 'LEGEND_CARD_PICK',
    'SKILL_CARD_ENHANCE', 'SKILL_CARD_REMOVAL', 'SKILL_CARD_COPY', 'SKILL_CARD_CHANGE_1',
    'SKILL_CARD_CHANGE_2', 'SPECIAL_GUIDANCE', 'PDRINK_MAX', 'PDRINK_MAX_CONFIRM',
})

_PLANS = {
    'ProducePlanType_Plan1': 'sense',
    'ProducePlanType_Plan2': 'logic',
    'ProducePlanType_Plan3': 'anomaly',
}


def _contains_letter(box, letter):
    x, y, width, height = box
    center = letter.center
    return x <= center.x < x + width and y <= center.y < y + height


def hif_reward_options(skin):
    from agent.production import master
    from agent.production.vision import cards
    from agent.production.vision import card_select as select
    native_options = select.base_card_options

    @cache
    def resources():
        rows = master.rows('SELECT card.planType FROM IdolCardSkin AS skin JOIN IdolCard AS card '
                           'ON card.id = skin.idolCardId WHERE skin.id = ?', skin)
        plan = _PLANS.get(rows[0]['planType']) if len(rows) == 1 else None
        if plan is None:
            return None
        data = resolve_packaged_runtime_path(Path('assets/data'), Path('data'))
        classification = json.loads((data / 'skill_card_classification.json').read_bytes())['cards']
        lookup = {str(row['business_id']): row for row in classification}
        if len(lookup) != len(classification):
            return None
        reader, _ = load_flat_inventory_readers()
        return reader, SkillCardFeatureCatalog.load(data / 'skill_cards.csv'), lookup, plan

    def select_card_options(image):
        options = native_options(image)
        if len(options) != 3 or all(option.card is not None for option in options):
            return options

        image = select.normalize(image)
        try:
            boxes = outing_offer_boxes(image)
            if not all(_contains_letter(box, option.rect) for box, option in zip(boxes, options, strict=True)):
                return options
            loaded = resources()
            if loaded is None:
                return options
            reader, catalog, lookup, plan = loaded
            offers = read_card_offers(reader, [image], catalog, plan=plan)
        except (OSError, ValueError, KeyError, ModelIntegrityError):
            return options

        if tuple((row['index'], tuple(row['box'])) for row in offers) != tuple(enumerate(boxes)):
            return options

        merged = options.copy()
        for index, (option, offer) in enumerate(zip(options, offers, strict=True)):
            if option.card is not None:
                continue
            entry = lookup.get(offer.get('card_id'))
            upgraded = offer.get('upgraded')
            if (entry is None or not entry.get('internal_id') or type(upgraded) is not bool
                    or entry.get('upgraded') is not upgraded or entry.get('plan') not in (plan, 'free')):
                continue
            card = master.card(entry['internal_id'], int(upgraded))
            if card is None or (not upgraded and cards.dialog_card_upgraded(image, option.rect)[0]):
                continue
            merged[index] = select.CardOption(option.rect, card)
        return merged

    return select_card_options
