"""开局、库存和租借的支援卡画面。所有位置都在 720×1280 坐标系内。

区域、文字容错与阈值依据 matto49/hiro-gakumas-hero df0d2ae9
vision/support_screens.py (AGPL-3.0-or-later)。库存补读与编成观察沿用
GKH route/{cultivation_formation,chinai77_formation}.py 的范围。
"""

import re
from contextlib import contextmanager
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.util import find_spec

import cv2
import numpy as np

from . import ocr, digits, support

TILE_W, TILE_H = 211, 118
LEVEL_BOX = (3, 76, 46, 103)
LEVEL_X2_ONE_DIGIT = 30
BREAK_X0, BREAK_X0_ONE_DIGIT, BREAK_DX = 61, 42, 25
BREAK_Y, BREAK_R = 95, 9
BREAK_DARK_MAX, BREAK_BRIGHT_MIN = .2, .4
BREAK_LIT_STRONG, BREAK_LIT_IDEAL = .75, .85
BADGE_BLANK, BADGE_FALLBACK_MARGIN = (.55, .4), .08
TYPE_ATTR = {**support.ATTR, 'SupportCardType_Assist': 'HP'}
ATTR_HUE = {'Vi': (5, 35), 'HP': (40, 85), 'Da': (90, 120), 'Vo': (150, 180)}
_inventory = ContextVar('support_inventory_font', default=False)
_observe = ContextVar('support_step2_observer', default=None)


@contextmanager
def inventory_levels():
    """缺 ddddocr 时，库存完整卡格可用游戏字形给出独立的一票。"""
    token = _inventory.set(find_spec('ddddocr') is None)
    try:
        yield
    finally:
        _inventory.reset(token)


@contextmanager
def observe_formation(callback):
    token = _observe.set(callback)
    try:
        yield
    finally:
        _observe.reset(token)


def _level_box(x, y, narrow=False):
    l, t, r, b = LEVEL_BOX
    return x + l, y + t, x + (LEVEL_X2_ONE_DIGIT if narrow else r), y + b


def _one_digit(img, x, y):
    number = digits.read_dddd(img, _level_box(x, y))
    return number is not None and number < 10


def _level(img, x, y, one_digit=False, *, font=False):
    box = _level_box(x, y, one_digit)
    left, top, right, bottom = box
    crop = img[top:bottom, left:right]
    if not crop.size:
        return None
    read = digits.read_int if font else digits.read_dddd
    if one_digit:
        # 字形读宽框只用于选位，不能与同一识别器读窄框凑出两票。
        wide = None if font else read(img, _level_box(x, y))
        votes = [wide if wide is not None and wide < 10 else None, read(img, box), ocr.ocr_digits(crop, white_min=220)]
    else:
        texts = ocr.ocr(crop, scale=4, languages=('en-US',))
        printed = ''.join(c for label, _ in texts for c in label if c.isdecimal())
        votes = [ocr.ocr_digits(crop, white_min=235), read(img, box), int(printed) if printed else None]
    return next((v for v, n in Counter(votes).items() if n >= 2 and v is not None and 1 <= v <= 70), None)


def _mark_fractions(img, x, y, one_digit):
    start = x + (BREAK_X0_ONE_DIGIT if one_digit else BREAK_X0)
    mid = y + BREAK_Y
    band = img[mid - BREAK_R:mid + BREAK_R, start - BREAK_R:start + 3 * BREAK_DX + BREAK_R]
    if band.shape[:2] != (2 * BREAK_R, 3 * BREAK_DX + 2 * BREAK_R):
        return []
    bright = cv2.inRange(cv2.cvtColor(band, cv2.COLOR_BGR2HSV), (0, 0, 215), (180, 70, 255))
    return [cv2.countNonZero(bright[:, k:k + 2 * BREAK_R]) / (2 * BREAK_R) ** 2 for k in range(0, 4 * BREAK_DX, BREAK_DX)]


def _clean_count(fracs):
    if len(fracs) != 4:
        return None
    count = 0
    for i, fraction in enumerate(fracs):
        if fraction <= BREAK_DARK_MAX:
            continue
        if fraction < BREAK_BRIGHT_MIN or i != count:
            return None
        count += 1
    return count


def _mark_error(fracs):
    return sum(abs(v - (BREAK_LIT_IDEAL if v >= BREAK_BRIGHT_MIN else 0)) for v in fracs) / len(fracs)


def _breaks(img, x, y, one_digit=False):
    # 等级位数改变时，整排突破图标会平移 19 像素。允许清晰的单个亮标记胜过全暗。
    candidates = []
    for narrow in (one_digit, not one_digit):
        fractions = _mark_fractions(img, x, y, narrow)
        count = _clean_count(fractions)
        if count is not None:
            strong = count if count and min(fractions[:count]) >= BREAK_LIT_STRONG else 0
            candidates.append((strong, -_mark_error(fractions), count))
    return max(candidates, key=lambda entry: entry[:2])[2] if candidates else None


def _attr_icon(img, x, y):
    area = img[y+80:y+98, x+183:x+201]
    if not area.size:
        return None
    hue, sat, value = cv2.split(cv2.cvtColor(area, cv2.COLOR_BGR2HSV))
    colored = hue[(sat >= 120) & (value >= 150)]
    if colored.size >= 30:
        midpoint = int(np.median(colored))
        return next((k for k, (lo, hi) in ATTR_HUE.items() if lo <= midpoint <= hi), None)
    return None


def _tile(img, x, y, width, info, *, partial=False):
    icon = _attr_icon(img, x, y)
    narrow = _one_digit(img, x, y)
    value = _level(img, x, y, narrow)
    if _inventory.get() and not partial:
        if value is None:
            wide = digits.read_int(img, _level_box(x, y))
            use_narrow = wide is not None and wide < 10
            retry = _level(img, x, y, use_narrow, font=True)
            if retry is not None and (retry < 10) == use_narrow:
                value, narrow = retry, use_narrow
        elif value < 10:
            narrow = True
    attr = TYPE_ATTR.get(info['type']) if info['support_card_id'] else icon
    return dict(info, attr=attr, attr_icon=icon, level=value, breaks=_breaks(img, x, y, narrow),
                rect=[x, y, width, TILE_H], center=[x + width // 2, y + TILE_H // 2])


def _match(img, x, y, w=TILE_W, blank=None):
    return support._search(img, x, y, w, blank=blank)


def read_tile(img, x, y, w=TILE_W, anchored=False, badge=False, badge_fallback=False):
    match = _match(img, x, y, w, BADGE_BLANK if badge else None)
    if badge_fallback and not badge and match[0] < support.MIN_SCORE:
        masked = _match(img, x, y, w, BADGE_BLANK)
        if masked[0] >= support.MIN_SCORE and masked[1] >= BADGE_FALLBACK_MARGIN:
            match = masked
    score, gap, key, origin = match
    left, top = (x, y) if anchored else origin
    return _tile(img, left, top, w, support._identity(key, score, gap))


FORMATION_TILES = ((31, 675), (255, 675), (478, 677), (143, 806), (367, 806))
STEP2_TILES = ((29, 715), (254, 713), (481, 715), (29, 847), (256, 847))
STEP2_RENTAL = (483, 847)
ARROWS = {'formation': {'prev': [40, 635], 'next': [680, 635]}, 'step2': {'prev': [20, 833], 'next': [700, 833]}}


def _tile_empty(img, x, y):
    value = img[y:y+TILE_H, x:x+TILE_W, :3].max(axis=2)
    if np.median(value) >= 100 or np.percentile(value, 90) >= 110:
        return False
    white = value > 200
    plus = white[39:79, 85:126]
    return .1 <= plus.mean() <= .5 and white.sum() - plus.sum() <= .02 * (white.size - plus.size)


def formation_tiles_empty(img):
    return getattr(img, 'shape', ())[:2] == (1280, 720) and all(_tile_empty(img, *point) for point in FORMATION_TILES)


def _texts(img, boxes):
    if boxes is None:
        from .pages import _texts as page_texts

        boxes = page_texts(img)
    return [(s.replace(' ', '').replace('サボート', 'サポート'), box) for s, box in boxes]


def _center(box):
    return [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]


def _formation_view(labels):
    if any(box[1] < 90 and 'サポート選択' in s for s, box in labels):
        return 'step2'
    if any(box[1] < 160 and s.startswith('サポートカード編成') for s, box in labels):
        return 'formation'
    if (any('サポート編成' in s and box[1] > 1040 for s, box in labels)
            and any(re.fullmatch(r'\d+/20', s) for s, _ in labels)
            and any('おまかせ' in s for s, _ in labels)):
        return 'formation'
    return None


def read_support_formation(img, boxes=None, *, notify=True):
    labels = _texts(img, boxes)
    view = _formation_view(labels)
    if not view:
        return None
    name = next((s for s, _ in labels if s.startswith('サポートカード編成')), None)
    if not name:
        name = next((s for s, box in labels if 60 <= box[1] <= 160 and 150 <= _center(box)[0] <= 570
                     and not re.fullmatch(r'[+\d.%]+', s)), None)
    number = total = None
    for label, box in labels:
        if box[0] < 250 and (page := re.fullmatch(r'\D{0,3}?(\d+)\s*/\s*(\d+)', label.strip())):
            number, total = map(int, page.groups())
            break
    controls = {'リセット': 'reset', 'おまかせ': 'auto', '編成詳細': 'detail'}
    points = STEP2_TILES if view == 'step2' else FORMATION_TILES
    result = dict(view=view, name=name, number=number, total=total, arrows=ARROWS[view],
                  slots=[dict(slot=i, **read_tile(img, *point)) for i, point in enumerate(points)],
                  buttons={key: _center(box) for s, box in labels for word, key in controls.items() if word in s})
    if view == 'step2':
        empty = any('レンタルのみ' in label for label, _ in labels)
        x, y = STEP2_RENTAL
        result['rental'] = dict(empty=empty, center=[x + TILE_W // 2, y + TILE_H // 2], tile=None if empty else read_tile(img, x, y))
        if notify and (observer := _observe.get()) is not None:
            observer(result)
    return result


_COMMON = {'cancel': [220, 1157], 'decide': [497, 1157], 'filter': [524, 1071], 'sort': [653, 1071], 'detail': [130, 1064]}
_DETAIL_PAGER = {'prev': [233, 533], 'next': [485, 533]}
CONTROLS = dict(_COMMON, plan_fit=[551, 1016], refresh=[400, 1071])
LIST_CONTROLS = {**_COMMON, **_DETAIL_PAGER}
ROW_TILE_DX, ROW_TILE_DY, ROW_COVERED_Y = 44, -13, 990
PLAN_FIT_BOX = (545, 1006, 566, 1027)
PLAN_FIT_GREY_MIN = .4
_PLV = re.compile(r'P[LI]V', re.IGNORECASE)


def _pager(texts):
    for value, rect in texts:
        if 500 <= rect[1] <= 560:
            if exact := re.fullmatch(r'(\d)/(\d)', value):
                return exact
            if 300 <= _center(rect)[0] <= 420:
                pair = re.fullmatch(r'(\d)[1lI|｜／!]?(\d)', value)
                if pair and 1 <= int(pair[1]) <= int(pair[2]):
                    return re.fullmatch(r'(\d)/(\d)', '/'.join(pair.groups()))
    return None


def _selected_mask(hsv):
    return cv2.inRange(hsv, (8, 150, 200), (22, 255, 255))


def _rental_row(img, labels, selection, center_y, suffix):
    def nearby(x_min, x_max, dy_min, dy_max):
        return next((s for s, b in labels if x_min <= b[0] < x_max and dy_min <= _center(b)[1] - center_y <= dy_max), None)

    player = nearby(0, 300, -50, -25)
    comment = nearby(360, 401, 15, 40)
    tag = nearby(560, 721, -65, -35) or ''
    group = 'follow' if 'フォロー' in tag else 'circle' if 'サークル' in tag else None
    level = re.sub(r'\D', '', suffix.replace('ろ', '3').replace('O', '0'))
    top = center_y + ROW_TILE_DY
    corners = selection[max(0, top - 55):top - 20]
    selected = cv2.countNonZero(corners[:, 15:50]) + cv2.countNonZero(corners[:, 670:705]) >= 200
    covered = top + TILE_H > ROW_COVERED_Y
    # 保留身份未知的行供滚动及翻页判断。卡名和编号只来自命中的卡面。
    card = None if covered else read_tile(img, ROW_TILE_DX, top)
    return dict(player=player, plv=int(level) if level else None, comment=comment, tag=group,
                card=card, center=[360, top + 30], covered=covered, selected=selected)


def read_rental_list(img, boxes=None):
    labels = _texts(img, boxes)
    anchors = [(b, s[3:]) for s, b in labels if _PLV.match(s) and len(s) > 3 and not s[3].isspace()]
    if not anchors or not any('決定' in s for s, _ in labels):
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    selection = _selected_mask(hsv)
    anchors.sort(key=lambda row: row[0][1])
    rows = [_rental_row(img, labels, selection, _center(b)[1], level) for b, level in anchors]
    l, t, r, b = PLAN_FIT_BOX
    mark = cv2.inRange(hsv[t:b, l:r], (0, 0, 150), (180, 39, 215))
    plan_fit = dict(checked=cv2.countNonZero(mark) / mark.size >= PLAN_FIT_GREY_MIN, center=CONTROLS['plan_fit'])
    pair = _pager(labels)
    pager = dict(_DETAIL_PAGER, page=int(pair[1]) if pair else None, pages=int(pair[2]) if pair else None)
    return dict(rows=rows, plan_fit=plan_fit, controls=dict(CONTROLS), pager=pager)


LIST_COLS = (33, 255, 476)
LIST_TOP, LIST_TOP_COVER, LIST_BOTTOM = 555, 10, 1060
LIST_COVER_TOP = {0: 1036, 2: 1046}
ICON_DX, ICON_DY, COVER_DY = 192, 89, 104
NEW_PINK_MIN = 40


def _norm_list_img(img):
    return img if img.shape[1] == 720 else cv2.resize(img, (720, 1280), interpolation=cv2.INTER_CUBIC)


def support_list_texts(img):
    return _texts(_norm_list_img(img), None)


def support_list_meta(img, boxes=None):
    """分页数字属于上半屏的卡牌详情，不能用它代替库存滚动进度。"""
    labels = _texts(_norm_list_img(img), boxes)
    if not any('決定' in s for s, _ in labels) or any(_PLV.match(s) for s, _ in labels):
        return None
    pair = _pager(labels)
    if pair:
        return dict(page=int(pair[1]), pages=int(pair[2]), controls=dict(LIST_CONTROLS))
    return None


def _icon_rows(hsv, col_x):
    """从属性标记的纵向亮色投影取闭合段，紧贴底边的半个标记不参与定位。"""
    x, start = col_x + ICON_DX, LIST_TOP - ICON_DY + 40
    stripe = hsv[start:LIST_BOTTOM, x-10:x+10]
    mask = cv2.inRange(stripe, (0, 120, 150), (180, 255, 255))
    rows = np.count_nonzero(mask, axis=1) >= 8
    edges = np.flatnonzero(np.diff(rows, prepend=False)) + start
    return [int((a + b) // 2) for a, b in zip(edges[::2], edges[1::2]) if 12 <= b - a <= 30]


@dataclass
class _Grid:
    frame: np.ndarray
    selected: np.ndarray
    new_mark: np.ndarray
    badges: list

    def cell(self, col, y, *, filled=False):
        x = LIST_COLS[col]
        badge = any(x + TILE_W // 2 <= u <= x + TILE_W + 8 and y - 12 <= v <= y + 36 for u, v in self.badges)
        partial = y < LIST_TOP + LIST_TOP_COVER
        if partial:
            tile = _tile(self.frame, x, y, TILE_W, support._identity('', None, None), partial=True)
        else:
            # 无属性圆标的补格也可能是末尾空位，不能抹掉右上角再试。
            tile = read_tile(self.frame, x, y, anchored=True, badge=badge, badge_fallback=not filled)
        top = tile['rect'][1]
        covered = col in LIST_COVER_TOP and top + COVER_DY > LIST_COVER_TOP[col]
        if covered:
            tile.update(level=None, breaks=None)
        new = int(np.count_nonzero(self.new_mark[top-16:top+4, x:x+55])) >= NEW_PINK_MIN
        return dict(tile, col=col, row_y=top, partial=partial, covered=covered, new=new, filled=filled, badge=badge)

    def corners(self, card):
        x, y = LIST_COLS[card['col']], card['row_y']
        edge = self.selected[:, x-12:x+20]
        return cv2.countNonZero(edge[y-12:y+20]) + cv2.countNonZero(edge[y+95:y+130])

    def scan(self, hsv):
        found = [self.cell(col, cy - ICON_DY) for col, x in enumerate(LIST_COLS) for cy in _icon_rows(hsv, x)]
        cards = [cell for cell in found if (cell['score'] or 0) >= support.MIN_SCORE
                 or any(item is not cell and abs(item['row_y'] - cell['row_y']) <= 6 for item in found)]
        # 与插画连成一片的属性标记可能漏检。逐行补回已确认身份的卡，绝不依据四舍五入后的分数补位。
        for top in sorted({cell['row_y'] for cell in cards if not cell['partial']}):
            present = {cell['col'] for cell in cards if abs(cell['row_y'] - top) <= 6}
            for col in range(len(LIST_COLS)):
                if col not in present:
                    candidate = self.cell(col, top, filled=True)
                    if candidate['support_card_id']:
                        cards.append(candidate)
        strongest = max(cards, key=self.corners, default=None)
        for cell in cards:
            cell['selected'] = cell is strongest and self.corners(cell) >= 150
        return sorted(cards, key=lambda cell: (cell['row_y'] // 40, cell['col']))


def support_list_cards(img, texts=None):
    frame = _norm_list_img(img)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv)
    pink = ((hue >= 165) | (hue <= 5)) & (sat >= 120) & (value >= 180)
    badges = [_center(b) for s, b in texts or () if '編成中' in s]
    return _Grid(frame, _selected_mask(hsv), pink, badges).scan(hsv)


def read_support_list(img, boxes=None):
    frame = _norm_list_img(img)
    labels = _texts(frame, boxes)
    meta = support_list_meta(frame, labels)
    if meta is None:
        return None
    return dict(meta, cards=support_list_cards(frame, labels))
