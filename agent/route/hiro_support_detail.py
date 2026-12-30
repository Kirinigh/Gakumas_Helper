"""Read-only fields from Hiro df0d2ae9 support_upgrade and support_upgrade_screens.

Only long-press and return to the inventory. Never enter the upgrade panel.
Reference: matto49/hiro-gakumas-hero (AGPL-3.0-or-later).
"""

import re
import sqlite3
import unicodedata
from difflib import SequenceMatcher
from collections import Counter

import cv2

from agent.production import master
from agent.production.vision import ocr
from agent.production.produce.ops import dispatch
from agent.production.devices.base import DeviceError
from agent.production.vision.support_screens import TYPE_ATTR
from agent.production.produce.formation_writer import SUPPORT_DETAIL_BACK

TITLE = (380, 5, 715, 50)
LEVEL = (105, 330, 320, 405)


def _key(name):
    return ''.join(ch for ch in unicodedata.normalize('NFKC', name) if ch.isalnum())


def _match_title(read, catalog):
    key = _key(read)
    if not key:
        return None
    exact = [row for title, row in catalog if title == key]
    hits = exact or [row for title, row in catalog if SequenceMatcher(None, title, key).ratio() >= .75]
    return hits[0] if len(hits) == 1 else None


def _crop(image, box, scale):
    x1, y1, x2, y2 = box
    return ''.join(text for text, _, _ in ocr.ocr_boxes(image[y1:y2, x1:x2], scale=scale)).replace(' ', '')


def _level_vote(reads):
    counts = Counter()
    for text in reads:
        match = re.search(r'(\d{1,2})\s*[/／]\s*(\d{2})(?!\d)', text)
        if match:
            pair = tuple(map(int, match.groups()))
            if 1 <= pair[0] <= pair[1] <= 60:
                counts[pair] += 1
                if counts[pair] == 2:
                    return pair[0]
    return None


def _recover(image, boxes, card, catalog):
    width = image.shape[1]
    frame = image if width == 720 else cv2.resize(image, (720, round(720 * len(image) / width)), interpolation=cv2.INTER_CUBIC)

    def text_in(box):
        x1, y1, x2, y2 = box
        parts = [(l, text) for text, _, (l, t, r, b) in boxes
                 if x1 <= (l + r) * 360 / width <= x2 and y1 <= (t + b) * 360 / width <= y2]
        return ''.join(text for _, text in sorted(parts))

    def titles():
        yield text_in(TITLE)
        for scale in (1, 2, 3):
            yield _crop(frame, TITLE, scale)

    def levels():
        yield text_in(LEVEL)
        for scale in (3, 2, 1):
            yield _crop(frame, LEVEL, scale)
        if width > 720:
            native = tuple(int(v * width / 720) for v in LEVEL)
            for scale in (1, 1.5, 3):
                yield _crop(image, native, scale)

    found = next((row for title in titles() if (row := _match_title(title, catalog))), None)
    if not found or (card.get('support_card_id') and card['support_card_id'] != found['id']):
        return card
    attr = TYPE_ATTR.get(found['type'])
    if attr and card.get('attr') not in (None, attr):
        return card
    level = card.get('level') or _level_vote(levels())
    if not level:
        return card
    # A missing level makes the one/two-digit layout of the breakthrough marks uncertain.
    return dict(card, support_card_id=found['id'], name=found['name'], type=found['type'],
                rarity=found['rarity'], level=level, breaks=card.get('breaks') if card.get('level') else None,
                attr=attr or card.get('attr'), detail=True)


def _detail_text(dev, image):
    boxes = dev.ocr(image) or ()
    words = ''.join(text for text, _, _ in boxes)
    if '上限解放' in words and any(label in words for label in ('強化', 'サポートアビリティ', 'サポートイベント')):
        return boxes
    return None


def _try_read(fn, *args):
    try:
        return fn(*args)
    except DeviceError:
        raise
    except (cv2.error, sqlite3.Error, RuntimeError, ValueError, OSError, LookupError):
        return None


def supplement(dev, page, observe, previous):
    """Try unread visible cells once. After a return only use fresh list coordinates."""
    if not getattr(dev, 'ocr', None):
        return page
    pending = [card for card in page['cards'] if not card.get('partial') and card.get('center')
               and (not card.get('support_card_id') or (not card.get('level') and card['support_card_id'] not in previous))]
    if not pending:
        return page
    catalog = _try_read(master.rows, 'SELECT id,name,type,rarity FROM SupportCard')
    if not catalog:
        return page
    catalog = [(_key(row['name']), row) for row in catalog]
    current = page
    cards = list(page['cards'])
    for card in pending:
        matches = [v for v in current['cards'] if not v.get('partial') and v.get('center')
                   and v.get('col') == card.get('col') and abs(v['row_y'] - card['row_y']) <= 4
                   and (not v.get('support_card_id') or not card.get('support_card_id')
                        or v['support_card_id'] == card['support_card_id'])]
        if len(matches) != 1:
            continue
        x, y = matches[0]['center']
        dev.swipe(x, y, x, y, duration=.2, hold=1.3)
        for _ in range(3):
            dev.sleep(.25)
            image = dev.shoot()
            boxes = _try_read(_detail_text, dev, image) if image is not None else None
            if boxes:
                fixed = _try_read(_recover, image, boxes, card, catalog)
                if fixed and fixed is not card:
                    cards[cards.index(card)] = fixed
                dispatch(dev.click, SUPPORT_DETAIL_BACK)
                dev.sleep(.35)
                break
        current = observe()
        if current is None:
            return None
        if current.get('page') != page.get('page') or current.get('pages') != page.get('pages'):
            return current
    return dict(page, cards=cards, controls=current['controls'])
