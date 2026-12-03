"""Read the combat deck list in the game's own card zones."""

import re
import unicodedata

from agent.live_decision.hiro_runtime import hiro_module

_ZONE_NAMES = {'手札': 'hand', '山札': 'deck', '捨札': 'grave', '除外': 'lost', '保留': 'hold'}
_ZONE_LABEL = re.compile(r'(手札|山札|捨[札礼]|除外|保留)\s*\(\s*(\d+)\s*\)')
_PRECEDING_ZONE = {'deck': 'hand', 'grave': 'deck', 'lost': 'grave', 'hold': 'lost'}


def exam_deck_card_reader(original, plan_type):
    from agent.card_selection.model import ModelIntegrityError
    from agent.live_decision.idol_road_formation import load_formation_thumbnail_matcher

    def read(cell):
        card = original(cell)
        if card is not None and (plan_type is None or card.plan_type in (plan_type, 'ProducePlanType_Common')):
            return card
        try:
            family = load_formation_thumbnail_matcher().identify_deck_family(cell)
        except (ImportError, OSError, ModelIntegrityError):
            return card
        if family is not None:
            alternative = hiro_module('vision.cards').card_version(family, 0)
            if alternative is not None and (card is None or alternative.plan_type in (plan_type, 'ProducePlanType_Common')):
                return alternative
        return card

    return read


def read_exam_deck_page(image, known_counts=None):
    deck = hiro_module('vision.deck')
    ocr = hiro_module('vision.ocr')
    left, top, right, bottom = deck.LIST_VIEW
    headings = []
    for row in ocr.screen_texts(image, (left + 16, top - 15, 215, bottom - top + 15)):
        if match := _ZONE_LABEL.search(unicodedata.normalize('NFKC', row.text)):
            label = match[1].replace('捨礼', '捨札')
            headings.append((row.rect.y1, row.rect.y2, _ZONE_NAMES[label], int(match[2])))
    headings.sort()
    # After scrolling, the preceding section's heading can be above the
    # viewport. Its cells stop at the next visible section heading.
    if headings and known_counts is not None:
        preceding = _PRECEDING_ZONE.get(headings[0][2])
        if preceding in known_counts:
            headings.insert(0, (top, top, preceding, known_counts[preceding]))
    zones = {}
    for i, (_, start, zone, count) in enumerate(headings):
        end = min(bottom, headings[i + 1][0]) if i + 1 < len(headings) else bottom
        start = max(top, start)
        if count and end - start >= deck.GEOMETRY['list']['cell'] - 8:
            cells = deck.read_card_grid(image, (left, start, right, end), 'list')
        else:
            cells = []
        zones[zone] = {'count': count, 'cards': cells}
        if known_counts is not None:
            known_counts[zone] = count
    page = finish_exam_deck([{'total_cards': deck.read_deck_size(image), 'zones': zones}])
    if not headings and known_counts:
        # A long zone can fill the whole viewport after its heading scrolls away.
        page['unlabelled_cards'] = deck.read_card_grid(image, deck.LIST_VIEW, 'list')
    return page


def finish_exam_deck(pages):
    """A complete zone has the on-screen count and no unresolved cell."""
    deck = hiro_module('vision.deck')
    total = next((page['total_cards'] for page in pages if page['total_cards'] is not None), None)
    zones = {}
    last_zone = None
    for page in pages:
        for name, part in page['zones'].items():
            group = zones.setdefault(name, {'count': part['count'], 'cards': []})
            if group['count'] == part['count'] and part['cards']:
                group['cards'].append(part['cards'])
            last_zone = name
        cells = page.get('unlabelled_cards')
        if cells and last_zone is not None:
            group = zones[last_zone]
            screens = group['cards']
            # Attribute only rows that overlap the previous zone in Hiro's
            # grid matcher and fit the count printed on that zone's heading.
            joined = deck.merge_dialog_screens([*screens, cells])
            if screens and joined['complete'] and len(joined['cards']) <= group['count']:
                screens.append(cells)
            else:
                last_zone = None
    for group in zones.values():
        count = group['count']
        screens = group['cards']
        full = [cards for cards in screens if len(cards) == count]
        if full:
            screens = full
        merged = deck.merge_dialog_screens(screens, expected=count)
        cards = merged['cards']
        group['cards'] = cards
        group['complete'] = merged['complete'] and len(cards) == count and not merged['unknown']
    complete = (total is not None and {'hand', 'deck', 'grave'} <= zones.keys()
                and sum(zone['count'] for zone in zones.values()) == total
                and all(zone['complete'] for zone in zones.values()))
    return {'total_cards': total, 'zones': zones, 'deck_size': total if complete else None,
            'deck': [card for zone in zones.values() for card in zone['cards']] if complete else None,
            'problems': [f'{name}: {len(zone["cards"])}/{zone["count"]}'
                         for name, zone in zones.items() if not zone['complete']]}
