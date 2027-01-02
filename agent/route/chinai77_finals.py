"""Read the selected HIF memory before a new, standalone ChinAI final."""

from __future__ import annotations

import re
from decimal import Decimal

import cv2
import numpy as np

from agent.production.vision import ocr

from .chinai77_state import _BADGE
from .chinai77_state_master import MAIN, text_key

_READ_ERRORS = (ValueError, KeyError, IndexError, StopIteration, TypeError, ImportError, OSError, cv2.error)


def _texts(image):
    return [(text_key(row.text), *row.rect.center) for row in ocr.screen_texts(image)]


def _excluded(image, top, plan):
    from agent.production.vision.deck import match_grid_card

    from .exam_deck import exam_deck_card_reader

    reader = exam_deck_card_reader(match_grid_card, plan)
    if top < 0 or top + 85 > 1045:
        raise ValueError('missing excluded-card row')
    ids = []
    for left in range(40, 650, 103):
        crop = image[top:top + 85, left:left + 85]
        if crop.std() < 12:  # the empty tail of the left-filled row
            break
        card = reader(crop)
        if not card:
            raise ValueError('unidentified excluded card')
        ids.append(card._id)
    return ids


def read_team(image, plan):
    """Hiro's deck/support templates on the smaller tiles of 編成."""
    from agent.production.vision import support_screens as team

    rows = _texts(image)
    anchor, = [y for label, _, y in rows if '発動中効果' in label]
    top = anchor - 409
    if top < 10:
        raise ValueError('support cards scrolled out of view')
    cards = []
    for y in range(top, top + 3 * 121, 121):
        for x in (59, 262):
            tile = cv2.resize(image[y-10:y+118, x-10:x+201], None, fx=team.TILE_W/191, fy=118/107)
            slot = team.read_tile(tile, 11, 11, anchored=True)
            if not slot['support_card_id'] or not slot['level']:
                raise ValueError('unidentified support card or level')
            cards.append(dict(id=slot['support_card_id'], level=slot['level']))
    if len({row['id'] for row in cards}) != 6:
        raise ValueError('ambiguous support team')
    facts = dict(supports=cards)
    rates = {}
    for label, key in (('ボーカル', 'Vo'), ('ダンス', 'Da'), ('ビジュアル', 'Vi')):
        for text, _, y in rows:
            if label + 'SPレッスン' in text:
                values = [s for s, x, cy in rows if abs(cy-y) < 22 and x > 520 and re.fullmatch(r'\d+(\.\d)?%', s)]
                if len(values) == 1:
                    rates[key] = int(Decimal(values[0][:-1]) * 10)
    if len(rates) == 3:
        facts['sp_rate'] = rates
    for key, name in (('reroll', '再抽選可能回数'), ('exclude', '除去可能回数'), ('shop_refresh', '相談リフレッシュ回数')):
        numbers = [int(m[1]) for text, _, _ in rows if (m := re.search(name + r'残り(\d+)$', text))]
        if len(numbers) == 1:
            facts[key] = numbers[0]
    excluded = [y for label, _, y in rows if '除去済みスキルカード' in label]
    if len(excluded) == 1:
        facts['excluded'] = _excluded(image, excluded[0] + 40, plan)
    return facts


def read_events(image):
    """Each complete orange row identifies its own card; the pages can overlap."""
    from agent.production.vision import support
    from agent.production.vision import support_screens as screens

    _, _, index = support._library()
    strip = cv2.inRange(image[:1040, 205:295], (15, 112, 233), (133, 217, 255))
    result = {}
    for _, y, width, height, _ in cv2.connectedComponentsWithStats(strip)[2][1:]:
        if height < 28 or width < 60 or y < 12 or y + 265 > 1045:
            continue
        score, _, key, _ = screens._match(image, 27, int(y)-12, 106)
        if score < support.MIN_SCORE or key not in index:
            continue
        sid = index[key]['id']
        done = []
        for n, (left, top) in enumerate(((205, y+59), (592, y+59), (592, y+166)), 1):
            # The gray 発動済み overlay is dark even over coloured artwork.
            badge = image[top:top+35, left:left+101]
            if (badge.max(axis=2) < 165).mean() > .5:
                done.append(n)
        if result.setdefault(sid, done) != done:
            raise ValueError('conflicting support events')
    return result


def _support_items(tracker, team, fired):
    levels = {row['id']: row['level'] for row in team}
    if set(fired) != set(levels):
        raise ValueError('support event page incomplete')
    rewards = {}
    for detail, (sid, number, unlock) in tracker.support_events.items():
        if sid not in levels or number not in fired[sid] or unlock > levels[sid]:
            continue
        items = []
        for effect in tracker._by_id('ProduceStepEventDetail', detail)['produceEffectIds']:
            for reward in tracker._by_id('ProduceEffect', effect).get('produceRewards', ()):
                if reward['resourceType'] == 'ProduceResourceType_ProduceItem':
                    items.append(reward['resourceId'])
        if rewards.setdefault((sid, number), items) != items:
            raise ValueError('ambiguous support reward')
    return [key for sid in levels for n in fired[sid] for key in rewards[sid, n]]


def _counter(image, x, y):
    labels = ocr.ocr(image[y+10:y+44, x+12:x+44], scale=4)
    value, = (int(text_key(s)) for s, _ in labels if text_key(s).isdecimal())
    return value


def _custom_item(tracker, image, x, y):
    """Use Hiro for the plush, decoration and bag, then the idol's own plan."""
    from agent.production.vision import pitem_custom as custom
    from agent.production.vision import pitem_select as picker

    roi = image[y-34:y+34, x-34:x+34].copy()
    tiles = np.zeros_like(image)
    tiles[770:980, 42:252] = cv2.resize(roi, (210, 210))
    plush, decoration = custom.plush_kinds(tiles)[0], custom.decoration_kinds(tiles)[0]
    # The green stack number belongs to the doll, not the bag colour.
    roi[-20:] = 0
    tiles[770:980, 42:252] = cv2.resize(roi, (210, 210))
    color = picker.read_pitem_select(tiles, button_disabled=True)['options'][0]['color']
    bag = {'green': '緑', 'yellow': '黄', 'red': '赤'}[color]
    count = _counter(image, x, y)
    name = f'{decoration}{plush}（{bag}）'
    row, = [r for r in tracker.db.rows('ProduceCustomizeItem')
            if r['planType'] == tracker.idol['planType'] and r['name'] == name and r['isTerminal']
            and count in (r['produceEffectTriggerCount'], r['examEffectCount'])]
    return row['id']


def read_items(tracker, image, team, fired):
    rows = _texts(image)
    x, label_y = next((x, y) for s, x, y in rows if 'カスタム' in s and x < 110)
    y = label_y + 55
    custom = _custom_item(tracker, image, x, y)
    support = _support_items(tracker, team, fired)
    labels = sum('サポー' in s and abs(cy-label_y) < 15 for s, _, cy in rows)
    if labels != len(support) or not any('Pアイドル' in s and abs(cy-label_y) < 15 for s, _, cy in rows):
        raise ValueError('support inventory differs from fired events')
    # The actual P-idol item (base or upgraded) is supplied by Hiro on day one.
    left = _counter(image, 251, y)
    if not 0 <= left <= 20:
        raise ValueError('unknown wappen count')
    return dict(citems=[custom], items=[_BADGE, *support], wappen=20 - left)


def selected_facts(tracker, *, basic, formation, events, abilities, inventory, on_missing=None):
    """An incomplete group cannot erase independent evidence from another tab."""
    from .chinai77_abilities import read_abilities

    facts = {}
    if abilities:
        try:
            facts.update(read_abilities(tracker, abilities, inventory))
        except _READ_ERRORS as error:
            if not on_missing:
                raise
            on_missing('memory abilities', error)
    if formation is not None:
        try:
            team = read_team(formation, tracker.idol['planType'])
            fired = {}
            for page in events:
                for sid, done in read_events(page).items():
                    if fired.setdefault(sid, done) != done:
                        raise ValueError('support events differ across pages')
            items = read_items(tracker, basic, team['supports'], fired)
            settings = tracker._by_id('Produce', MAIN)['produceSettingId']
            facts.update(team, **items, support_fired=fired, continues=tracker._by_id('ProduceSetting', settings)['continueCount'])
        except _READ_ERRORS as error:
            if not on_missing:
                raise
            on_missing('memory support team', error)
    return facts


def account_memories(rt, skin):
    """Use only the active account's existing inventory, without a new scan."""
    from agent.production.paths import inventory_database
    from agent.production.runtime import nav

    from .cultivation_formation import _memory_style, _inventory_root, _inventory_store, formation_account

    if not inventory_database(_inventory_root()).is_file() or not nav.at_home(rt.screen.shot()):
        return None
    with _inventory_store(formation_account(rt)) as store:
        return store.memories_for_plan(_memory_style(skin)) if store is not None else None


def _tab(frame):
    # The selected tab is underlined, including after a manual scroll.
    image = frame.img
    strip = cv2.inRange(image[1110:1127], (0, 60, 230), (88, 190, 255))
    # The confirmation screen has large orange buttons through this strip.
    # Only a thin, horizontal underline belongs to a tab.
    for left, top, width, height, area in cv2.connectedComponentsWithStats(strip)[2][1:]:
        if area > 50 and width > height * 3:
            for x in (93, 226, 360, 493, 627):
                if left <= x < left + width:
                    return x
    return None


def _scroll_pages(rt, frame, tab):
    from agent.production.produce.formation_menu import WAIT_GAP

    frames = [frame.img]
    # Stop when the thumb reaches the bottom or there is no progress. Keep
    # the last overlapping page for matching the ability rows to their art.
    while True:
        before = np.flatnonzero(frames[-1][35:1015, 706].max(axis=1) < 180)
        if not len(before) or before[-1] >= 960:
            break
        rt.device.swipe(355, 904, 355, 95, duration=1.1)
        rt.sleep(WAIT_GAP)
        frame = rt.screen.shot()
        if _tab(frame) != tab:
            break
        frames.append(frame.img)
        after = np.flatnonzero(frame.img[35:1015, 706].max(axis=1) < 180)
        if not len(after) or after[-1] <= before[-1]:
            break
    return frames


def selected_pages(rt, issue, *, abilities=True, cards=False, support=True):
    """Inspect the current selection only. Do not choose a save or start a run."""
    from agent.production.produce import formation_menu as menu
    from agent.production.runtime import opening

    frame = rt.screen.shot()
    target = [row.rect.center for row in frame.texts if '詳細' in row.text
              and 450 <= row.rect.center.x < 570 and 540 <= row.rect.center.y <= 610]
    if not opening.on_start_confirm(frame) or len(target) != 1:
        issue('selected memory', 'detail button unavailable')
        return
    rt.device.tap(*target[0])
    opened, frame = rt.wait_until(lambda f: _tab(f) == 93, menu.WAIT_TRIES * menu.WAIT_GAP, every=menu.WAIT_GAP)
    if not opened:
        issue('selected memory', 'detail not observed')
        return
    pages = dict(basic=frame.img, formation=None, events=[], abilities=[])
    if cards:
        pages['cards'] = _scroll_pages(rt, frame, 93)
        last = rt.screen.shot()
        thumb = np.flatnonzero(last.img[35:1015, 706].max(axis=1) < 180)
        if _tab(last) != 93 or (len(thumb) and thumb[-1] < 960):
            issue('selected memory', '未确认基本情报已滚动到牌组末尾')
            return
        pages['cards'][-1] = last.img
    tabs = (('formation', 226), ('events', 493), ('abilities', 360))
    for key, tab in tabs if support else ():
        if key == 'abilities' and not abilities:
            break
        rt.device.tap(tab, 1081)
        ok, frame = rt.wait_until(lambda f: _tab(f) == tab, menu.WAIT_TRIES * menu.WAIT_GAP, every=menu.WAIT_GAP)
        if not ok:
            break
        pages[key] = frame.img if key == 'formation' else _scroll_pages(rt, frame, tab)
    frame = rt.screen.shot()
    if _tab(frame) is not None:
        rt.device.tap(82, 1213)
    back, _ = rt.wait_until(opening.on_start_confirm, menu.WAIT_TRIES * menu.WAIT_GAP, every=menu.WAIT_GAP)
    if not back:
        issue('selected memory', 'confirmation not observed')
        return
    return pages


def collect_selected(rt, advisor, inventory):
    """Use only the already-selected memory; Hiro owns selection, AP and start."""
    pages = selected_pages(rt, advisor.issue)
    if pages is None:
        return
    try:
        facts = selected_facts(advisor.tracker, **pages, inventory=inventory, on_missing=advisor.issue)
        if 'supports' not in facts or 'memory_enchants' not in facts:
            advisor.issue('selected memory', 'incomplete memory details')
        if not facts:
            return
        advisor.tracker.bind_finals(facts)
    except _READ_ERRORS as error:
        advisor.issue('selected memory', f'{type(error).__name__} {error}')
        return
    advisor.save(flush=True)
