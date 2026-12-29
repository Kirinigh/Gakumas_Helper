"""特別指導。用详情、格子角框和菜单位置关联本屏可见的定制项。

识别约定及 q10、q11、dmm2 标定据 matto49/hiro-gakumas-hero df0d2ae9
vision/customize.py，含 kotones-auto-assistant (GPL-3.0) 的接口、主表及界面模板。
"""

import re
import json
from functools import cache
from contextlib import contextmanager
from contextvars import ContextVar

import cv2
import numpy as np

from . import ocr

GRID_REGION = (0, 600, 720, 1000)
SCROLL_REGION = (0, 625, 720, 1000)
SCROLL_X = 702
CURSOR_MIN_PX = 500
MENU_MIN_PX = 400
MENU_COLS = ((30, 250), (250, 470), (470, 690))
_TITLE = 'カスタマイズメニュー'
_KANA = str.maketrans('ァィゥェォャュョッヮ', 'アイウエオヤユヨツワ', 'ー一－-')
_CARD_FIELDS = ('index', 'row', 'col', 'card_id', 'name', 'upgrade', 'customized')
_adjust = ContextVar('guidance_adjustment', default=None)


@contextmanager
def readers(*, adjust):
    """仅在本任务内叠加选拔页点数补读。"""
    token = _adjust.set(adjust)
    try:
        yield
    finally:
        _adjust.reset(token)


@cache
def _prices():
    from agent.production.master import rows

    prices = {}
    for row in rows('SELECT id, producePoint FROM ProduceCardCustomize ORDER BY customizeCount'):
        prices.setdefault(row['id'], []).append(row['producePoint'])
    return prices


@cache
def _offer_ids(card_id, upgrade):
    from agent.production.master import rows

    found = rows('SELECT produceCardCustomizeIds FROM ProduceCard WHERE id = ? AND upgradeCount = ?', card_id, upgrade)
    if not found:
        return ()
    return tuple(json.loads(found[0]['produceCardCustomizeIds'] or '[]'))


def master_offers(card_id: str | None, upgrade: int | None) -> list[dict]:
    """主表提供顺序和逐级价格。能否购买仍由当次画面决定。"""
    if not card_id or upgrade is None:
        return []
    result = []
    for index, key in enumerate(_offer_ids(card_id, upgrade)):
        prices = list(_prices().get(key, ()))
        result.append(dict(id=key, item_index=index, price=prices[0] if prices else None,
                           levels=prices, available=None, source='master'))
    return result


def _middle(box):
    left, top, right, bottom = box
    return (left + right) // 2, (top + bottom) // 2


def is_special_guidance(boxes) -> bool:
    label = prompt = False
    for word, rect in boxes:
        x, y = _middle(rect)
        label |= '特別指導' in word and 20 <= x <= 210 and 20 <= y <= 80
        prompt |= 'カスタマイズ' in word
    return bool(label and prompt)


def _highlight(img):
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (8, 150, 200), (22, 255, 255))


def _corner_px(orange, x1, y1, x2, y2):
    # 角框臂长 30、内缩 14，角点两侧各取 16。
    return sum(np.count_nonzero(orange[max(y - 16, 0):y + 16, max(x - 16, 0):x + 16])
               for x in (x1, x2) for y in (y1, y2))


def _cursor(grid, orange, selected_card):
    """邻格角框也可能达标。先限制为详情所指的卡，再以角框强度定格。"""
    identity = selected_card or {}
    index, strongest = None, CURSOR_MIN_PX - 1
    for cell in grid:
        if identity.get('card_id'):
            if identity['card_id'] != cell['card_id']:
                continue
            if identity.get('upgrade') is not None and cell['upgrade'] not in (None, identity['upgrade']):
                continue
        x, y, w, h = cell['rect']
        count = _corner_px(orange, x, y, x + w, y + h)
        if count > strongest:
            index, strongest = cell['index'], count
    return index


def _number(words, pattern):
    for text in words:
        if match := re.search(pattern, text.replace(' ', '')):
            return int(match[1])
    return None


def _menu_y(boxes):
    for word, rect in boxes:
        if _TITLE in word:
            return _middle(rect)[1]
    if ocr.engine() != 'vision':
        from .pages import _contains_near

        for word, rect in boxes:
            folded = ''.join(word.translate(_KANA).split())
            if _TITLE.translate(_KANA) in folded or _contains_near(word.replace(' ', ''), _TITLE):
                return _middle(rect)[1]
    return None


def _read_column(column):
    name = []
    price = None
    maxed = False
    words = []
    for dy, _, text in sorted(column, key=lambda part: part[:2]):
        words.append(text)
        if '上限' in text:
            maxed = True
        if dy >= 85 and price is None:
            if match := re.fullmatch(r'P?(\d{2,3})', text):
                price = int(match[1])
        if dy < 100 and not re.search(r'あと\d+回|上限|^P?\d+$|^P$', text):
            name.append('+' if text in ('十', 'x', '×', '＋') else text)
    if not name and price is None:
        return None
    left = _number(words, r'あと(\d+)回')
    available = False if maxed else (True if left is not None or price is not None else None)
    return dict(name=''.join(name) or None, price=price, left=left, maxed=maxed, available=available)


def _menu(boxes, orange):
    y = _menu_y(boxes)
    if y is None:
        return None
    columns = [[] for _ in MENU_COLS]
    for text, rect in boxes:
        x, cy = _middle(rect)
        if 10 <= cy - y <= 165 and 30 <= x < 690:
            columns[(x - 30) // 220].append((cy - y, rect[0], text.replace(' ', '')))
    items = []
    winner, strength = None, MENU_MIN_PX - 1
    for (left, right), column in zip(MENU_COLS, columns, strict=True):
        item = _read_column(column)
        if item is None:
            continue
        item.update(item_index=len(items), center=[(left + right) // 2, y + 75], selected=False)
        items.append(item)
        score = _corner_px(orange, left + 8, y + 22, right - 8, y + 140)
        if score > strength:
            winner, strength = item, score
    if winner:
        winner['selected'] = True
    total = _number((word for word, _ in boxes), r'合計あと(\d+)回')
    return dict(y=y, total_left=total, items=items)


def read_menu(img, boxes) -> dict | None:
    return _menu(boxes, _highlight(img))


def _detail(boxes, menu):
    from .deck import card_from_name

    # SIMD 可能把详情右侧的小图标识别成「金」或「4」。
    title = ''.join(word for word, rect in boxes
                    if rect[0] >= 180 and rect[3] - rect[1] >= 18 and 165 <= _middle(rect)[1] <= 220)
    card = card_from_name(title.replace('＋', '+').replace(' ', '')) if title else None
    if not card or not menu or not menu['items']:
        return card
    items = menu['items']
    upgrade = card['upgrade']
    # OCR 可能漏读末尾的强化符号。只有菜单数量吻合才按顺序绑定主表。
    offers = master_offers(card['card_id'], upgrade)
    if len(offers) != len(items) and ocr.engine() != 'vision' and upgrade is not None:
        for level in (upgrade + 1, upgrade + 2):
            trial = master_offers(card['card_id'], level)
            if len(trial) == len(items):
                card = dict(card, upgrade=level)
                offers = trial
                break
    for index, item in enumerate(items):
        item['id'] = offers[index]['id'] if len(offers) == len(items) else None
    return card


def _card_row(cell, selected, card, menu):
    row = {key: cell[key] for key in _CARD_FIELDS}
    row.update(available=not cell['dimmed'], center=list(cell['center']))
    if menu and card and cell['index'] == selected and card['card_id'] == cell['card_id']:
        row['customizations'] = [
            dict(id=offer.get('id'), item_index=offer['item_index'], price=offer['price'],
                 available=offer['available'], source='screen') for offer in menu['items']
        ]
    else:
        row['customizations'] = master_offers(cell['card_id'], cell['upgrade']) if row['available'] else []
    return row


def read_special_guidance(img, boxes=None) -> dict:
    from . import deck, pages

    words = pages._texts(img) if boxes is None else boxes
    texts = [word.replace(' ', '') for word, _ in words]
    orange = _highlight(img)
    menu = _menu(words, orange)
    card = _detail(words, menu)
    editing = any('一覧に戻る' in text for text in texts)
    cards = selected = scrollable = at_top = None
    if not editing:
        grid = deck.read_card_grid(img, GRID_REGION, 'guidance')
        selected = _cursor(grid, orange, card)
        if selected is None and card and ocr.engine() != 'vision':
            selected = _cursor(grid, orange, dict(card, upgrade=None))
            for cell in grid:
                if selected == cell['index'] and cell['upgrade'] is not None:
                    card = dict(card, upgrade=cell['upgrade'])
                    break
        cards = [_card_row(cell, selected, card, menu) for cell in grid]
        scroll = deck.dialog_scroll(img, SCROLL_REGION, SCROLL_X)
        scrollable, at_top = scroll['scrollable'], scroll['at_top']
    fields = dict(pages.read_hud_resources(img), view='menu' if editing else 'select', cards=cards,
                  selected=selected, selected_card=card, menu=menu, cards_left=_number(texts, r'あと(\d+)枚'),
                  scrollable=scrollable, at_top=at_top, complete=None if editing else not scrollable)
    adjust = _adjust.get()
    return fields if adjust is None else adjust(img, fields)


def read_customize_result(text: str) -> dict:
    from .deck import card_from_name

    name = text.replace(' ', '').replace('＋', '+').partition('をカスタマイズ')[0]
    card = card_from_name(name) or {}
    return dict(name=name, card_id=card.get('card_id'), upgrade=card.get('upgrade'))
