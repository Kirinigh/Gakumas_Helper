"""Read CONSULT and HIF round-interval shelves from one normalized Maa frame.

Geometry, price calibration and recognition contracts adapted from
matto49/hiro-gakumas-hero df0d2ae9, vision/shop.py (AGPL-3.0-or-later).
Recognition interfaces, master data and UI templates are based in part on
kotones-auto-assistant (GPL-3.0). Artwork belongs to its respective owners.
"""

import re
from functools import cache
from itertools import product
from contextlib import contextmanager
from collections import Counter
from contextvars import ContextVar

import cv2
import numpy as np

from agent.production.paths import resource
from agent.production.brain.hif_rules import interval_recover_price

from .ocr import ocr_boxes

# CONSULT coordinates also define the price crop used by the discard advisor.
CELL = 125
REGION = (40, 470, 700, 1070)
COLS = (65, 220, 375, 530)
CARD_Y, DRINK_Y = 482, 668
PRICE_BAND = {CARD_Y: (612, 652), DRINK_Y: (798, 838)}
SALE_BAND = {CARD_Y: (598, 624), DRINK_Y: (784, 810)}
SERVICE_X = {'upgrade': (110, 330), 'delete': (425, 645)}
SERVICE_BAND = (948, 992)

INTERVAL_REGION = (0, 300, 720, 1140)
INTERVAL_COLS = (55, 215, 375, 535)
INTERVAL_ROWS = (498, 692)
INTERVAL_PRICE = {498: (630, 670), 692: (824, 864)}
INTERVAL_UPGRADE_BAND = (895, 960)
INTERVAL_COUNT_BAND = (965, 1000)
_GROUPS = ('cards', 'cards', 'changes', 'changes', 'cards', 'cards', 'drinks', 'drinks')

_card_reader = ContextVar('gkh_shop_card_reader', default=None)


@contextmanager
def readers(*, card_reader):
    """Scope a plan-aware card reader to the active decision, including nested page reads."""
    token = _card_reader.set(card_reader)
    try:
        yield
    finally:
        _card_reader.reset(token)


def _upgrade(crop):
    from .deck import plus_shape_ok

    h, s, v = cv2.split(cv2.cvtColor(crop[30:75, 88:125], cv2.COLOR_BGR2HSV))
    red = (s >= 140) & (v >= 150) & ((h <= 12) | (h >= 170))
    if np.count_nonzero(red) >= 40:
        return 1 if plus_shape_ok(red, CELL) else None
    # A dim plus is inconclusive. Orange illustration strokes are not a plus.
    dim = (s >= 90) & (v >= 90) & ((h <= 9) | (h >= 168))
    return None if np.count_nonzero(dim) >= 40 and plus_shape_ok(dim, CELL) else 0


def _card(img, x, y=CARD_Y, *, match=None):
    if match is None:
        from .deck import match_grid_card as match

    crop = img[y:y + CELL, x:x + CELL]
    card = match(crop)
    if card is None:
        return dict(kind='card', card_id=None, name=None, upgrade=None)
    level = _upgrade(crop)
    if level == 1:
        from .cards import card_version

        card = card_version(card._id, level) or card
    return dict(kind='card', card_id=card._id, name=card.name, upgrade=level)


def _drink(img, x, y=DRINK_Y):
    from .items import _library

    # Reuse the 56px drink-bar bank. The margin belongs to the winning crop.
    library = _library('pdrink', 56)
    crops = []
    inset = CELL // 2 - 51
    for dx, dy in product((-6, 0, 6), repeat=2):
        left, top = x + inset + dx, y + inset + dy
        crops.append(cv2.resize(img[top:top + 102, left:left + 102], (56, 56), interpolation=cv2.INTER_AREA))
    winner, other = max(library.match_many(crops), key=lambda pair: pair[0][0])
    score, key = winner
    margin = score - other[0]
    identity = name = None
    if score >= .45 and margin >= .15:
        from agent.production.master import drink_by_asset

        drink = drink_by_asset(key)
        identity = drink.id if drink else None
        name = library.names.get(key) or (drink.name if drink else None)
    return dict(kind='drink', drink_id=identity, name=name, confidence=round(score, 3), margin=round(margin, 3))


def _white(img):
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 0, 215), (180, 50, 255))


@cache
def _stamp():
    path = resource('vision/templates') / 'interval_purchased.png'
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return _white(image)


def _purchased_mark(img, x, top):
    """Also used by the executor when rechecking a single purchase."""
    strip = img[top + 50:top + 115, max(0, x - 5):x + CELL + 5]
    similarity = cv2.matchTemplate(_white(strip), _stamp(), cv2.TM_CCOEFF_NORMED)
    return float(similarity.max()) >= .5


def _numbers(texts):
    return [int(n) for text in texts for n in re.findall(r'\d+', text.replace(',', ''))]


class _Labels:
    """Keep original labels for prompts and a separate projection for merged price boxes."""

    def __init__(self, img, region):
        left, top, right, bottom = region
        self.labels, self.prices = [], []
        for text, _, (a, b, c, d) in ocr_boxes(img[top:bottom, left:right], scale=2):
            y = top + (b + d) / 2
            entry = (left + (a + c) / 2, y, text)
            self.labels.append(entry)
            if c - a <= CELL or ' ' not in text.strip():
                self.prices.append(entry)
                continue
            # A wide box like "®77 53p 70" can straddle two shelf cells.
            for part in re.finditer(r'\S+', text):
                start, end = (left + a + (c - a) * i // len(text) for i in part.span())
                self.prices.append(((start + end) / 2, y, part[0]))

    def read(self, xr, yr, *, prices=False):
        rows = self.prices if prices else self.labels
        return [text for x, y, text in rows if xr[0] <= x <= xr[1] and yr[0] <= y <= yr[1]]

    def has(self, word, xr, yr):
        return any(word in text.replace(' ', '') for text in self.read(xr, yr))

    def count(self, xr, yr, unit):
        hit = re.search(r'あと\s*(\d+)\s*' + unit, ''.join(self.read(xr, yr)))
        return int(hit[1]) if hit else None


_BASE = {1: 50, 2: 75, 3: 100}
_FLOORS = {'drink': (50, 35), 'card': (35, 20)}
_SALE_PRICES = (35, 49, 52, 53, 70, 73)


def expected_price(item, sale):
    """Only identified drinks have fixed rarity prices. Cards have no such guarantee."""
    return _drink_price(item.get('drink_id'), sale) if item.get('kind') == 'drink' else None


def _drink_price(drink_id, sale):
    match = re.match(r'pdrink_\d+-(\d)-', drink_id or '')
    price = _BASE.get(int(match[1])) if match else None
    return int(price * .7) if price and sale else price


def price_floor(kind, sale):
    return _FLOORS.get(kind, (None, None))[bool(sale)]


def _sale_split(nums):
    """Recover the paid amount from fused price tags, tolerating either rounding."""
    prices = []
    for number in nums:
        digits = str(number)
        for cut in range(2, len(digits) - 1):
            marked, paid = int(digits[:cut]), int(digits[cut:])
            if abs(marked * .7 - paid) <= 1:
                number = paid
                break
        if number >= 5:
            prices.append(number)
    return prices


def _one_digit(a, b):
    left, right = str(a), str(b)
    return len(left) == len(right) and sum(x != y for x, y in zip(left, right)) == 1


def _discount(vote, seen):
    # A valid pair is stronger than an isolated OCR result. Never use "7 5" as a pair.
    plausible = sorted(n for n in seen if n >= 20)
    for paid in plausible:
        if any(abs(marked * .7 - paid) <= 1 for marked in plausible if marked > paid):
            return paid
    if vote < 20 and plausible:
        return int(plausible[-1] * .7)
    if vote not in _SALE_PRICES:
        choices = [n for n in _SALE_PRICES if _one_digit(n, vote)]
        if len(choices) > 1:
            choices = [n for n in choices if str(n)[0] == str(vote)[0]]
        if len(choices) == 1:
            return choices[0]
    for marked in sorted(seen, reverse=True):
        paid = int(marked * .7)
        if marked > vote and _one_digit(vote, paid):
            return paid
    return None


def _resolve_price(readings, sale, expect, floor):
    """One vote per reader, keeping all digits for discount pairs and clipped prefixes."""
    rows = [_sale_split(row) for row in readings]
    votes = [row[-1] for row in rows if row]
    if not votes:
        return None
    seen = set().union(*rows)
    if expect is not None and any(abs(n - expect) <= int(sale) for n in seen):
        return expect
    price = _discount(Counter(votes).most_common(1)[0][0], seen) if sale else None
    if price is None:
        clipped = {n for n in votes for full in votes if n < full <= 300 and str(full).endswith(str(n))}
        price = Counter(n for n in votes if n not in clipped).most_common(1)[0][0]
    if floor is None or price >= floor:
        return price
    if expect is not None:
        return expect
    options = [n for n in seen if floor <= n <= 300]
    return options[0] if len(options) == 1 else None


def _cell_price(img, x, band, scale=3):
    crop = img[band[0]:band[1], x + 30:x + CELL + 5]
    return _numbers(text for text, _, _ in ocr_boxes(crop, scale=scale))


def _vote_price(img, x, band, region_nums, *, sale=False, expect=None, floor=None):
    from .digits import read_dddd

    digits = read_dddd(img, (x + 30, band[0], x + CELL + 5, band[1]))
    readings = (_cell_price(img, x, band, 4), region_nums, _cell_price(img, x, band, 3), [] if digits is None else [digits])
    return _resolve_price(readings, sale, expect, floor)


def _offer(img, words, index, card_reader, *, interval):
    row, col = divmod(index, 4)
    if interval:
        x, top = INTERVAL_COLS[col], INTERVAL_ROWS[row]
        band = INTERVAL_PRICE[top]
        drink = _GROUPS[index] == 'drinks'
    else:
        x, top = COLS[col], (CARD_Y, DRINK_Y)[row]
        band = PRICE_BAND[top]
        drink = row == 1
    span = (x - 10, x + CELL + 10)
    nums = _numbers(words.read(span, band, prices=True))
    if interval:
        nums = [n for n in nums if n >= 5] or [n for n in _cell_price(img, x, band) if n >= 5]
    purchased = words.has('交換済', span, (top, top + CELL)) or _purchased_mark(img, x, top)
    sale = not interval and (len(nums) > 1 or any('SALE' in s.upper().replace(' ', '') for s in words.read(span, SALE_BAND[top])))
    item = (_drink if drink else card_reader)(img, x, top)
    if purchased:
        price = nums[-1] if nums else None
    else:
        # HIF cards include 30P offers. Only its drinks have a calibrated floor.
        if interval:
            floor = price_floor('drink', True) if drink else None
        else:
            floor = price_floor(item['kind'], sale)
        expect = _drink_price(item['drink_id'], sale) if drink else None
        price = _vote_price(img, x, band, nums, sale=sale, expect=expect, floor=floor)
    entry = dict(index=index, price=price, purchased=purchased, center=[x + CELL // 2, top + CELL // 2])
    if interval:
        fields = ('drink_id', 'name', 'confidence') if drink else ('card_id', 'name', 'upgrade')
        return entry | {key: item[key] for key in fields}
    return entry | item | {'sale': sale}


def _refresh_button(img):
    return any('あと' in text or 'リフレッ' in text.replace(' ', '') for text, _, _ in ocr_boxes(img[1020:1110, :260], scale=2))


def read_consult(img, *, card_reader=None):
    labels = _Labels(img, REGION)
    reader = card_reader or _card_reader.get() or _card
    shelf = [_offer(img, labels, i, reader, interval=False) for i in range(8)]
    services = {}
    for service, span in SERVICE_X.items():
        cost = _numbers(labels.read(span, SERVICE_BAND))
        button = img[SERVICE_BAND[0]:SERVICE_BAND[1], span[0]:span[1]]
        saturation = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)[..., 1].mean()
        services[service] = dict(price=cost[-1] if cost else None, available=bool(saturation >= 50),
                                 used=labels.has('交換済', span, (940, 1010)))
    missing = sum(item['price'] is None or not (item.get('card_id') or item.get('drink_id'))
                  for item in shelf if not item['purchased'])
    complete = missing < 2 and labels.has('強化や削除', (40, 700), (872, 926))
    rerolls = labels.count((40, 260), (1028, 1068), '回')
    if rerolls is None and complete and not _refresh_button(img):
        rerolls = 0
    full = any('所持上限' in s for s in labels.read((200, 520), (1020, 1066)))
    return dict(shelf=shelf, services=services, complete=complete, rerolls_left=rerolls, drinks_full=full)


def _interval_ready(labels, hsv, shelf):
    if not any('終了' in text for text in labels.read((500, 720), (1080, 1180))):
        return False
    # Selecting an offer covers the instructions, but lights the exchange button.
    if not labels.has('Pポイントで利用する', (40, 700), (250, 330)):
        saturation, value = hsv[1050:1120, 250:470, 1:].mean(axis=(0, 1))
        if saturation < 145 or value < 215:
            return False
    # Purchased squares dim even after the shelf has fully appeared.
    remaining = [row for row in shelf if not row['purchased']]
    for item in remaining or shelf:
        x, y = (axis - CELL // 2 for axis in item['center'])
        if hsv[y:y + CELL, x:x + CELL, 1].mean() >= 70:
            return True
    return False


def read_interval_shelf(img, *, card_reader=None):
    labels = _Labels(img, INTERVAL_REGION)
    reader = card_reader or _card_reader.get() or _card
    shelf = [_offer(img, labels, i, reader, interval=True) for i in range(8)]
    result = {'cards': [], 'changes': [], 'drinks': []}
    for group, item in zip(_GROUPS, shelf, strict=True):
        result[group].append(item)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Recovery has a green background in both states. Count white foreground only.
    white = cv2.inRange(hsv[900:975, 595:665], (0, 0, 236), (180, 29, 255))
    result['recover'] = dict(available=cv2.countNonZero(white) >= 200, price_per_2hp=interval_recover_price(2))
    up = _numbers(labels.read((40, 300), INTERVAL_UPGRADE_BAND))
    left = labels.count((40, 300), INTERVAL_COUNT_BAND, '枚')
    result['upgrade'] = dict(price=up[-1] if up else None, left=left, available=None if left is None else left > 0)
    result['customize'] = dict(left=labels.count((300, 580), INTERVAL_COUNT_BAND, '枚'))
    cost = _numbers(labels.read((20, 200), (1080, 1130)))
    refresh = any('リフレッシュ' in text for text in labels.read((0, 260), (1040, 1095)))
    result['refresh'] = dict(price=cost[-1] if cost else None, available=True if refresh and cost else None)
    return dict(interval=result, complete=_interval_ready(labels, hsv, shelf))
