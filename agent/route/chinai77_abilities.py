"""Recover HIF memory abilities from the active run's アビリティ list."""
from __future__ import annotations

from collections import defaultdict

import cv2

from agent.production.vision import ocr
from agent.route.chinai77_formation import MemoryBranches
from agent.route.chinai77_state_master import text_key


def _stat(parse, text):
    row = parse(text)
    if row['type'] in ('initial_param', 'param_bonus_pct', 'initial_stamina', 'produce_point'):
        return row['type'], row['attr'], row['value']


def _read_page(tracker, image, parse, banners, stats):
    # Hiro supplies 720x1280 frames and sorts boxes in display order. Never join
    # a clipped banner to text from another scroll position or to the bottom tabs.
    body = ''
    for box in ocr.screen_texts(image):
        x, y = box.rect.center
        if not (85 < x < 555 and y < 1040):
            continue
        text = text_key(box.text)
        if text.startswith(('試験ごと', '試験こと')):
            top, body = y, text
        elif body:
            body += text
        elif (stat := _stat(parse, text)) and y < 1010:
            stats.append((stat, image[max(0, y - 39):y + 39, 557:690]))
        if 'H.I.F専用' in body:
            key = tracker.displayed_memory_ability(body.partition('H.I.F専用')[0])
            if key:
                # The same thumbnail follows each stat and its HIF effect.
                # The center strip excludes the floating sort control.
                mid = (top + y) // 2
                banners.setdefault(key, image[mid - 14:mid + 14, 568:665])
            body = ''


def _visible_stats(banners, stats):
    by_body = {body: set() for body in banners}
    art_rows = [(key, art) for key, art in banners.items()
                if art.size and cv2.meanStdDev(art)[1].any()]
    for stat, region in stats:
        # Same-screen artwork, not a cross-resolution gallery comparison.
        # Archived matching strips scored >= .984, other strips <= .603.
        matches = [body for body, art in art_rows
                   if cv2.matchTemplate(region, art, cv2.TM_CCOEFF_NORMED).max() >= .80]
        if len(matches) == 1:
            by_body[matches[0]].add(stat)
    return {key: rows for key, rows in by_body.items() if rows}


def _inventory_cards(tracker, entries, visible, parse):
    candidates = defaultdict(list)
    for item in entries:
        rows = [a['text'] for a in item.get('abilities') or ()
                if a.get('text') and not a.get('disabled') and a.get('active', True)]
        bodies = [item['ability']] if item.get('ability') else rows
        keys = {key for text in bodies if (key := tracker.displayed_memory_ability(text))}
        if len(keys) != 1:
            continue
        body, = keys
        if body not in visible:
            continue
        # item.stats contains totals for the whole team in the picker.
        own = {_stat(parse, text) for text in rows}
        if own - {None} == visible[body]:
            candidates[body].append(item)

    cards = {}
    resolver = None
    for body in visible:
        choices = candidates.get(body, ())
        proven = []
        for item in choices:
            try:
                phase = {'start': '1', 'mid': '2'}[item['timing']]
                card = dict(item['card'])
                for key in ('customize', 'cz', 'customizes'):
                    if item.get(key):
                        card[key] = item[key]
                if not any(card.get(k) for k in ('customize', 'cz', 'customizes')):
                    if resolver is None:
                        resolver = MemoryBranches(tracker)
                    levels = resolver.resolve(card, item.get('customized'), item.get('effect'))
                    if levels is None:
                        break
                    card['customize'] = levels
                proven.append((phase, tracker.card(card)))
            except (KeyError, TypeError, ValueError, OSError):
                break
        # Overlapping inventory scans may repeat an identical record. One
        # unresolved or conflicting candidate disqualifies only this reward.
        if proven and len(proven) == len(choices) and all(row == proven[0] for row in proven):
            phase, card = proven[0]
            cards.setdefault(phase, []).append(card)
    return cards


def read_abilities(tracker, images, inventory):
    """Return observed update kwargs only. Never infer an empty loadout from missing reads."""
    from agent.production.vision.memory import parse_stat as parse
    from agent.production.vision.memory_icons import STEP3_ICONS

    banners, stats = {}, []
    for image in images:
        if image is not None:
            _read_page(tracker, image, parse, banners, stats)
    # Overlapping pages repeat complete rows. With no picker selection on
    # direct entry, a partial list cannot establish the remaining slots.
    if len(banners) != len(STEP3_ICONS):
        return {}
    facts = dict(memory_enchants=tracker.memory_enchants(banners))
    if entries := (inventory or {}).get('entries'):
        visible = _visible_stats(banners, stats)
        if cards := _inventory_cards(tracker, entries, visible, parse):
            facts['memory_cards'] = cards
    return facts
