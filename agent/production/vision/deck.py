"""GKH 的四列牌区、换卡和物品弹窗读数。只接受调用方给出的 720×1280 帧。

坐标、分数、主表消歧和读数契约对照 matto49/hiro-gakumas-hero df0d2ae9
vision/deck.py (AGPL-3.0-or-later)，其中定位及卡面特征投票源自
kotones-auto-assistant (GPL-3.0)。预计算图库沿用 GKH 的本地索引。
"""

import re
import unicodedata
from difflib import SequenceMatcher
from functools import cache
from itertools import product, pairwise
from contextlib import contextmanager
from collections import Counter, defaultdict
from contextvars import ContextVar
from dataclasses import replace, dataclass
from collections.abc import Callable

import cv2
import numpy as np

from . import ocr
from .textnorm import CHAR_VARIANTS

BUTTON_STRIP, BUTTON_MIN = (380, 1130, 720, 1270), .65
TITLE_BOX, TITLE_MIN = (40, 25, 300, 90), .75
TAB_BOX = (60, 1015, 340, 1075)
LIST_VIEW = (0, 395, 720, 1010)
REMOVAL_GRID = (0, 380, 720, 1110)
ENHANCE_GRID = (0, 690, 720, 1115)
DETAIL_BOX = (170, 95, 720, 160)
CHANGE2_DETAIL_BOX = (190, 262, 690, 310)
GEOMETRY = {
    'list': dict(cell=141, x0=48, pitch=161, row_pitch=153.3, dx=-62, dy=-124),
    'dialog': dict(cell=118, x0=81, pitch=147, row_pitch=147.5, dx=-51, dy=-100),
    'guidance': dict(cell=141, x0=49, pitch=160, row_pitch=160, dx=-64, dy=-124),
}
ROW_TOL, COL_TOL = 20, 8
DIM_V_MAX, DIM_TARGET_V, DIM_GAIN_MAX = 160, 225, 2.5
PLUS_BOX, CUSTOM_BOX = (.33, .66, .74, 1.), (.62, .86, .36, .64)
CURSOR_EXPAND, CURSOR_CORNER, CURSOR_MIN_PX_118 = 16, 30, 600
GRID_ART_SIZE, GRID_ART_INSET = 36, .2
GRID_SURE_VOTES, GRID_ART_MIN, GRID_ART_MARGIN = 4, .55, .13
GRID_AGREE_MIN, GRID_UNIQUE_MARGIN, GRID_KAA_ART_MIN = .4, .02, .15


@dataclass(frozen=True)
class _Readers:
    match: Callable | None = None
    plus: Callable | None = None
    change_match: Callable | None = None
    grid: Callable | None = None
    change_marks: Callable | None = None


_readers = ContextVar('gkh_deck_readers', default=_Readers())


@contextmanager
def readers(*, match=None, plus=None, change_match=None, grid=None, change_marks=None):
    """将考试流派复核、强化取样及换卡识别限制在本次调用，允许嵌套。"""
    base = _readers.get()
    token = _readers.set(_Readers(match or base.match, plus or base.plus, change_match or base.change_match,
                                  grid or base.grid, change_marks or base.change_marks))
    try:
        yield
    finally:
        _readers.reset(token)


def _crop(img, box):
    x, y, right, bottom = box
    return img[y:bottom, x:right]


@cache
def _tpl(name):
    from agent.production.paths import resource

    path = resource('vision/templates') / f'{name}.png'
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _white(img):
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 0, 200), (180, 60, 255))


def _location(img, box, name, *, white=False):
    area, pattern = _crop(img, box), _tpl(name)
    if white:
        area, pattern = _white(area), _white(pattern)
    scores = cv2.matchTemplate(area, pattern, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(np.nan_to_num(scores))
    height, width = pattern.shape[:2]
    return score, (box[0] + x + width // 2, box[1] + y + height // 2)


def find_deck_button(img):
    score, center = _location(img, BUTTON_STRIP, 'owned_cards_button', white=True)
    return center if score >= BUTTON_MIN else None


def is_deck_list(img, *, any_tab=False):
    if _location(img, TITLE_BOX, 'deck_list_title')[0] < TITLE_MIN:
        return False
    if any_tab:
        return True
    hsv = cv2.cvtColor(_crop(img, TAB_BOX), cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(cv2.inRange(hsv, (5, 120, 180), (22, 255, 255))) >= 200


def read_deck_size(img):
    label = ''.join(word for word, _ in ocr.ocr(_crop(img, TAB_BOX)))
    count = re.search(r'[(（](\d+)[)）]', label) or re.search(r'カード\D*(\d+)', label)
    return int(count[1]) if count else None


def base_asset(asset_id):
    return re.sub(r'-[a-z]{4}$', '', asset_id)


def ranked_assets(hits):
    """同图角色变体共享票数，平票保留最近特征距离及首次出现顺序。"""
    votes, distance = Counter(), {}
    for hit in hits:
        key = base_asset(hit.key)
        votes[key] += hit.votes
        distance[key] = min(hit.distance, distance.get(key, hit.distance))
    return sorted(votes.items(), key=lambda pair: (-pair[1], distance[pair[0]]))


def _grid_norm(img):
    from .prebuilt_card_art import gray_feature

    h, w = img.shape[:2]
    dy, dx = int(h * GRID_ART_INSET), int(w * GRID_ART_INSET)
    return gray_feature(img[dy:h-dy, dx:w-dx], (GRID_ART_SIZE,) * 2)


@cache
def _grid_art_index():
    """打包索引优先，按原素材名叠加缺失的本地补图，变体在评分后合并。"""
    from .assets import source
    from .prebuilt_card_art import merge
    from .prebuilt_raw_cards import load_grid, raw_images

    folder = source().game_data('skill_cards')
    archive = load_grid(GRID_ART_SIZE, folder)
    names, matrix = archive if archive is not None else ([], np.empty((0, GRID_ART_SIZE ** 2), np.float32))
    extra = {key: _grid_norm(image) for key, image in raw_images(folder, names)}
    names, matrix = merge(names, matrix, list(extra), list(extra.values()))
    return list(map(base_asset, names)), matrix


def grid_art_scores(crop):
    names, features = _grid_art_index()
    if not names:
        return []
    scores = {}
    for name, score in zip(names, (features @ _grid_norm(crop)).tolist(), strict=True):
        scores[name] = max(scores.get(name, -2.), score)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def _resolve_art(ranked, art, minimum):
    """低票时分开处理独立强图证据、双路一致和只有票数的情况。"""
    top = ranked[0][1]
    leaders = [name for name, count in ranked if count == top]
    if len(art) >= 2:
        key, score = art[0]
        gap = score - art[1][1]
        if score >= GRID_ART_MIN and gap >= GRID_ART_MARGIN:
            return key
        if top >= 2 and key in leaders and score >= GRID_AGREE_MIN:
            if gap >= (GRID_UNIQUE_MARGIN if len(leaders) == 1 else GRID_ART_MARGIN):
                return key
    if top < minimum:
        return None
    if not art:
        return leaders[0]
    scores = dict(art)
    best = max(leaders, key=lambda asset: scores.get(asset, -1.))
    return best if scores.get(best, -1.) >= GRID_KAA_ART_MIN else None


def match_grid_card(crop):
    from agent.production import master

    from . import card_db

    ranked = ranked_assets(card_db.query(crop))
    if not ranked:
        return None
    asset, count = ranked[0]
    if count < GRID_SURE_VOTES or (len(ranked) > 1 and count == ranked[1][1]):
        asset = _resolve_art(ranked, grid_art_scores(crop), card_db.MIN_VOTES)
    return master.card_by_asset(asset) if asset is not None else None


@cache
def _exam_cell_index():
    """Secondary exam evidence, kept out of the shared grid and SIFT vote."""
    from .enchant_art import CELL_MASK, Sides
    from .prebuilt_card_art import cell_labels, colour_views

    gallery = colour_views()
    if not gallery:
        return None
    sides = Sides.build(cell_labels(gallery[0]), gallery, mask=CELL_MASK)
    return (sides, CELL_MASK) if sides is not None else None


def match_exam_cell(cell):
    """Read the base illustration only. Grade and customization stay on the observed cell."""
    from agent.production import master

    from .memory_icons import _art_feat

    if not isinstance(cell, np.ndarray) or cell.ndim != 3 or cell.dtype != np.uint8:
        return None
    # card_select crops to the bottom of the category letter. Its M
    # template is 14px high, one row shorter than A on a 120px card.
    if cell.shape == (119, 120, 3):
        cell = cv2.copyMakeBorder(cell, 0, 1, 0, 0, cv2.BORDER_REPLICATE)
    size = len(cell)
    if cell.shape != (size, size, 3) or not GEOMETRY['dialog']['cell'] <= size <= GEOMETRY['list']['cell']:
        return None
    index = _exam_cell_index()
    if index is None:
        return None
    sides, keep = index
    # The framed icon has 87px of illustration per 96px cell. Letter
    # anchors can also crop a small part of the edge, or move by one pixel.
    border = round(size * .03) + 1
    padded = cv2.copyMakeBorder(cell, border, border, border, border, cv2.BORDER_REPLICATE)
    crops = []
    for inset in (0, round(size * 4.5 / 96), 1 - border):
        side = size - 2 * inset
        for dy, dx in product((0, -1, 1), repeat=2):
            top, left = border + inset + dy, border + inset + dx
            crops.append(padded[top:top + side, left:left + side])
    views = np.stack([_art_feat(crop, 0)[keep] for crop in crops])
    key = sides.match_cell(views, crops)
    return master.card_by_asset(base_asset(key)) if key else None


def _badge(cell, box):
    top, bottom, left, right = (round(v * cell.shape[0]) for v in box)
    return cv2.cvtColor(cell[top:bottom, left:right], cv2.COLOR_BGR2HSV)


def _component(red):
    _, _, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
    return max(stats[1:], key=lambda row: row[cv2.CC_STAT_AREA], default=None)


def plus_shape_ok(red, cell_size):
    blob = _component(red)
    return bool(blob is not None and blob[cv2.CC_STAT_HEIGHT] <= .17 * cell_size and blob[cv2.CC_STAT_WIDTH] <= .19 * cell_size)


def _plus(cell, *, box=None):
    hue, sat, value = cv2.split(_badge(cell, box or PLUS_BOX))
    red = ((hue <= 12) | (hue >= 170)) & (sat >= 140) & (value >= 150)
    pixels, threshold = np.count_nonzero(red), 40 * (cell.shape[0] / 125) ** 2
    if pixels >= threshold:
        return 1 if plus_shape_ok(red, cell.shape[0]) else None
    if pixels < threshold / 4 or _component(red)[cv2.CC_STAT_AREA] < threshold / 2:
        return 0
    return None


def read_upgrade(cell):
    """已指定目标的补读也须使用本局强化标记的取样范围。"""
    return (_readers.get().plus or _plus)(cell)


def _customized(cell):
    green = cv2.inRange(_badge(cell, CUSTOM_BOX), (45, 120, 100), (85, 255, 255))
    return cv2.countNonZero(green) >= 120 * (cell.shape[0] / 125) ** 2


def _has_version(card_id, upgrade):
    from .cards import card_version

    return card_version(card_id, upgrade) is not None


def _clamp_upgrade(card_id, upgrade):
    return 0 if upgrade and not _has_version(card_id, upgrade) else upgrade


def _dimmed_card(crop, gain, match):
    seen = defaultdict(list)
    for scale in (.8, .9, 1.):
        card = match(cv2.convertScaleAbs(crop, alpha=scale * gain))
        if card is not None:
            seen[card._id].append(card)
    return next((hits[0] for hits in seen.values() if len(hits) >= 2), None)


def _marks(img, region):
    from .hand_slots import letter_hits

    x, y, right, bottom = region
    labels = letter_hits(img, (x, y, right - x, bottom - y), kinds='AMT')
    rows = []
    for point in sorted((m.rect.top_left for m in labels), key=lambda p: (p.y, p.x)):
        if not rows or point.y > rows[-1][0][1] + ROW_TOL:
            rows.append([])
        rows[-1].append(tuple(point))
    return [mark for row in rows for mark in sorted(row)]


def _geometry(marks):
    gaps = (right - left for left, right in pairwise(sorted({x for x, _ in marks})))
    return GEOMETRY['dialog' if any(60 < gap < 154 for gap in gaps) else 'list']


def _tiles(marks, region, spec):
    """同列的插画误检也可能在第一行。用最多格子认可的纵向间距确定行。"""
    side, pitch = spec['cell'], spec['row_pitch']
    candidates = []
    for left, top in marks:
        x, y = left + spec['dx'], top + spec['dy']
        if region[1] - 4 <= y <= region[3] + 8 - side:
            col, error = divmod(x - spec['x0'] + COL_TOL, spec['pitch'])
            if 0 <= col < 4 and error <= 2 * COL_TOL:
                candidates.append((x, y, col))
    if not candidates:
        return

    def aligned(y, start):
        delta = y - start
        return abs(delta - pitch * round(delta / pitch)) <= COL_TOL

    ys = [y for _, y, _ in candidates]
    offset = max(set(ys), key=lambda start: (sum(aligned(y, start) for y in ys), -start))
    row, anchor = -1, None
    for x, y, col in candidates:
        if aligned(y, offset):
            if anchor is None or abs(y - anchor) > ROW_TOL:
                row, anchor = row + 1, y
            yield row, col, x, y


def _identify(cell, match, plus):
    brightness = float(cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    dark = brightness < DIM_V_MAX
    if dark:
        gain = min(DIM_GAIN_MAX, DIM_TARGET_V / max(1., brightness))
        card = _dimmed_card(cell, gain, match)
        cell = cv2.convertScaleAbs(cell, alpha=gain)
    else:
        card = match(cell)
    if card is None:
        return dict(card_id=None, name=None, upgrade=None, customized=None, dimmed=dark)
    return dict(card_id=card._id, name=card.name, upgrade=_clamp_upgrade(card._id, plus(cell)),
                customized=_customized(cell), dimmed=dark)


def read_card_grid(img, region, geometry=None, *, match=None, plus=None):
    active = _readers.get()
    identify, grade = match or active.match or match_grid_card, plus or active.plus or _plus
    if active.grid is not None:
        # 复核同帧徽记时回调仍可取标准网格，不会再调用自身。
        token = _readers.set(replace(active, match=identify, plus=grade, grid=None))
        try:
            return active.grid(img, region, geometry)
        finally:
            _readers.reset(token)
    marks = _marks(img, region)
    spec = GEOMETRY[geometry] if geometry else _geometry(marks)
    side = spec['cell']
    result = []
    for row, col, x, y in _tiles(marks, region, spec):
        info = _identify(img[y:y + side, x:x + side], identify, grade)
        result.append(dict(index=len(result), row=row, col=col, rect=(x, y, side, side),
                           center=(x + side // 2, y + side // 2), **info))
    return result


def _left_filled_rows(cards):
    columns = defaultdict(list)
    for card in cards:
        columns[card['row']].append(card['col'])
    incomplete = {r for r, cols in columns.items() if sorted(cols) != list(range(len(cols)))}
    if not incomplete:
        return cards
    remaining = (c for c in cards if c['row'] not in incomplete)
    return [dict(c, index=i) for i, c in enumerate(remaining)]


def _deck_card(cell):
    return dict(card_id=cell['card_id'], upgrade=cell['upgrade'], customized=cell.get('customized'))


def _finish(cards, size, problems):
    errors = list(problems)
    if size is None:
        errors.append('没有读到总张数')
    elif size > len(cards):
        errors.append(f'只看到 {len(cards)} / {size} 张（要滑动再读）')
    elif size < len(cards):
        errors.append(f'看到 {len(cards)} 张，多于标签的 {size} 张')
    missing, grades = [], []
    for n, cell in enumerate(cards, 1):
        if cell['card_id'] is None:
            missing.append(n)
        elif cell['upgrade'] is None:
            grades.append(n)
    if missing:
        errors.append(f'第 {missing} 张认不出')
    if grades:
        errors.append(f'第 {grades} 张强化标记看不清')
    return dict(complete=not errors, problems=errors, deck=None if errors else list(map(_deck_card, cards)))


def _page(cards, size, problems, rows=None):
    if rows is None:
        rows = cards[-1]['row'] + 1 if cards else 0
    return dict(cards=cards, deck_size=size, rows_visible=rows, **_finish(cards, size, problems))


def read_deck_list(img, *, grid=None):
    total = read_deck_size(img)
    visible = (grid or read_card_grid)(img, LIST_VIEW, 'list')
    return _page(_left_filled_rows(visible), total, [])


def fill_vague_upgrades(page, prev_deck=None):
    """只补看不清的强化。先消去已看清的同面实例，并将推测位置单列给调用方。"""
    cards = page.get('cards') or []
    if not cards or page.get('deck') is not None or len(cards) != page.get('deck_size'):
        return None
    if any('强化标记看不清' not in message for message in page.get('problems') or ()):
        return None
    if any(card.get('card_id') is None for card in cards):
        return None
    prior = defaultdict(list)
    for old in prev_deck or ():
        if isinstance(old, dict) and old.get('card_id') and isinstance(old.get('upgrade'), int):
            prior[old['card_id']].append(old['upgrade'])
    result, guessed = list(map(_deck_card, cards)), []
    for i, card in enumerate(result):
        options = prior[card['card_id']]
        if card['upgrade'] is None:
            guessed.append(i)
        elif card['upgrade'] in options:
            options.remove(card['upgrade'])
    if not guessed:
        return None
    for i in guessed:
        options = prior[result[i]['card_id']]
        result[i]['upgrade'] = options.pop(0) if options else 0
    return dict(deck=result, deck_size=len(result), guessed=guessed)


def _key(card):
    return card['card_id'], card['upgrade']


def deck_diff(expected, observed):
    """牌组核对不依赖排列，同面副本逐个计数。无法区分漏读时 same 保留 None。"""
    wanted = Counter(map(_key, expected))
    seen = Counter(_key(c) for c in observed if c.get('card_id') is not None and c.get('upgrade') is not None)
    unknown = len(observed) - seen.total()
    missing, extra, upgraded = list((wanted - seen).elements()), [], []
    for cid, up in (seen - wanted).elements():
        previous = next((item for item in missing if item[0] == cid), None)
        if previous is None:
            extra.append(dict(card_id=cid, upgrade=up))
        else:
            missing.remove(previous)
            upgraded.append(dict(card_id=cid, expected=previous[1], observed=up))
    same = None if unknown else True
    if extra or upgraded or len(expected) != len(observed) or len(missing) > unknown:
        same = False
    return dict(same=same, unknown=unknown, upgraded=upgraded, extra=extra,
                missing=[dict(card_id=cid, upgrade=up) for cid, up in missing])


def _rows(cards):
    rows = defaultdict(list)
    for card in cards:
        rows[card['row']].append(card)
    return rows


def merge_deck_pages(top, bottom):
    """首尾屏按标签计算绝对行。只在两页均覆盖且重叠行一致时交回确定牌组。"""
    size = top.get('deck_size') or bottom.get('deck_size')
    if not size:
        return _page([], None, [])
    n, problems = (size + 3) // 4, []
    start, end = (_rows(page.get('cards') or []) for page in (top, bottom))
    head, tail = max(start, default=-1) + 1, max(end, default=-1) + 1
    last = (size - 1) % 4 + 1
    if tail and len(end[tail-1]) != last:
        problems.append(f'底屏最后一行 {len(end[tail-1])} 张，按总张数应为 {last} 张（可能没滑到底）')
    cards, absent = [], []
    for i in range(n):
        j = i + tail - n
        if i >= head and j < 0:
            absent.append(i + 1)
            continue
        if i < head and j >= 0 and list(map(_key, start[i])) != list(map(_key, end[j])):
            problems.append(f'第 {i + 1} 行两屏读得不一样')
        for cell in (start[i] if i < head else end[j]):
            cards.append(dict(cell, row=i, index=len(cards)))
    if absent:
        problems.append(f'第 {absent} 行两屏都没看到')
    return _page(cards, size, problems, n - len(absent))


def _cell_match(left, right):
    if left.get('card_id') is None or right.get('card_id') is None:
        return None
    a, b = left.get('upgrade'), right.get('upgrade')
    return left['card_id'] == right['card_id'] and (a is None or b is None or a == b)


def _block_match(first, second):
    rows = len(first)
    tally = Counter()
    for left, right in zip(first, second, strict=True):
        if len(left) != len(right):
            return False
        tally.update(map(_cell_match, left, right))
    if not tally[False]:
        return tally[True] >= rows
    # 跨两行以上的块允许一次矛盾，冲突格在合并时单独置未知。
    return rows >= 2 and tally[False] == 1 and tally[True] >= rows * 3 - 1


def _reconcile(row, incoming, prefix, notes):
    for i, other in enumerate(incoming):
        cell = row[i]
        if _cell_match(cell, other) is False:
            row[i] = dict(cell, card_id=None, name=None, upgrade=None)
            notes.append(f"{prefix}第 {i + 1} 格和上一屏认得不一样（{cell.get('name')} / {other.get('name')}），记成没认全")
        elif None in _key(cell) and None not in _key(other):
            row[i] = other


def merge_dialog_screens(screens, expected=None):
    """合并按滚动顺序取得的裁片。结构是否完整、具体格子是否认全分别返回。"""
    rows, added, errors, notes = [], [], [], []
    for screen, cards in enumerate(screens):
        grouped = _rows(dict(cell, screen=screen) for cell in cards)
        incoming = [sorted(grouped[r], key=lambda c: c['col']) for r in sorted(grouped)]
        sizes = range(min(len(rows), len(incoming)), 0, -1)
        overlap = next((k for k in sizes if _block_match(rows[-k:], incoming[:k])), 0)
        for i in range(overlap):
            _reconcile(rows[i-overlap], incoming[i], f'第 {screen+1} 屏第 {i+1} 行', notes)
        if rows and incoming and not overlap:
            errors.append(f'第 {screen+1} 屏和上一屏没有重叠的行（滑过了头？），按接在后面处理')
        if len(incoming) > overlap and any(len(row) < 4 for row in rows):
            errors.append(f'第 {screen+1} 屏：前面已出现不满 4 张的末行，后面却还有新行')
        rows.extend(incoming[overlap:])
        added.append(len(incoming) - overlap)
    cards = []
    for number, row in enumerate(rows):
        for cell in row:
            cards.append(dict(deck_index=len(cards), row=number, col=cell['col'], name=cell.get('name'),
                              dimmed=cell.get('dimmed'), screen=cell['screen'], **_deck_card(cell)))
    if expected is not None and abs(len(cards) - expected) > 2:
        errors.append(f'拼出 {len(cards)} 张，记账 {expected} 张，差太多')
    unknown = [i for i, cell in enumerate(cards) if None in _key(cell)]
    if unknown:
        notes.append(f'第 {unknown} 张没认全')
    return dict(cards=cards, new_rows=added, complete=not errors, unknown=unknown, problems=errors + notes)


def merge_deck_list(screens):
    pages = [item if isinstance(item, dict) else read_deck_list(item) for item in screens]
    size = next((p['deck_size'] for p in pages if p.get('deck_size')), None)
    joined = merge_dialog_screens([p.get('cards') or [] for p in pages], size)
    errors = [s for s in joined['problems'] if '没认全' not in s]
    cards = [dict(cell, index=cell['deck_index']) for cell in joined['cards']]
    if size is not None and size != len(cards):
        errors.append(f'拼出 {len(cards)} 张，标签 {size} 张')
    result = _page(cards, size, errors)
    if not result['complete'] and len(pages) >= 2:
        absolute = merge_deck_pages(pages[0], pages[-1])
        if absolute['complete']:
            note = f"重叠拼接不成立（{'；'.join(result['problems'])}），按首屏 + 末屏行号拼"
            result = dict(absolute, problems=[note])
    return dict(result, screens=len(pages))


@cache
def _cards_by_full_name():
    from agent.production import master

    names = defaultdict(list)
    for card in master.cards():
        names[card.name].append((card._id, int(card.upgrade_count)))
    return dict(names)


_DASHES = str.maketrans('一－-―ｰ!?', 'ーーーーー！？')


def _dash_key(name):
    # 主表的 Colorful Cute! 含空格。文字框拼接会丢失它，索引两端使用同一规则。
    return unicodedata.normalize('NFKC', name).replace(' ', '').translate(_DASHES).translate(CHAR_VARIANTS)


@cache
def _cards_by_dash_name():
    grouped = defaultdict(list)
    for name, forms in _cards_by_full_name().items():
        grouped[_dash_key(name)].append((name, forms))
    return {k: values[0] for k, values in grouped.items() if len(values) == 1}


def _unique_prefix(name):
    root = name.rstrip('+')
    if len(root) < 2:
        return None
    count = len(name) - len(root)
    matches = [(text, versions) for text, versions in _cards_by_full_name().items()
               if text.rstrip('+').startswith(root) and len(text) - len(text.rstrip('+')) == count]
    families = {cid for _, forms in matches for cid, _ in forms}
    return matches[0] if len(families) == 1 else None


def card_from_name(text, candidates=None, *, allow_prefix=False):
    """先保留完整主表名，只有回忆详情可由唯一前缀补尾字。"""
    name = text.replace('＋', '+').replace(' ', '').strip()
    forms = _cards_by_full_name().get(name)
    if not forms:
        entry = _cards_by_dash_name().get(_dash_key(name))
        if entry is None and allow_prefix:
            entry = _unique_prefix(name)
        if entry is None:
            return None
        name, forms = entry
    if candidates:
        forms = [form for form in forms if form[0] in candidates] or forms
    if len({cid for cid, _ in forms}) != 1:
        return None
    return dict(card_id=forms[0][0], name=name.rstrip('+'), upgrade=forms[0][1])


def _cursor_px(hsv, rect):
    x, y, side, _ = rect
    a, b = CURSOR_EXPAND, CURSOR_CORNER
    count = 0
    for left in (x - a, x + side + a - b):
        for top in (y - a, y + side + a - b):
            area = hsv[max(0, top):top+b, max(0, left):left+b]
            if area.size:
                count += cv2.countNonZero(cv2.inRange(area, (8, 150, 180), (22, 255, 255)))
    return count


def dialog_scroll(img, region, x=683):
    strip = img[region[1]:region[3], x-4:x+5]
    spans = []
    if strip.shape[1] == 9:
        left, middle, right = strip[:, ::4].max(axis=2).astype(np.int16).T
        on = (middle >= 120) & (2 * middle - left - right >= 50)
        edges = np.flatnonzero(np.diff(on, prepend=False, append=False))
        spans = [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= 40]
    if not spans:
        return dict(scrollable=False, thumb=None, at_top=True)
    start, end = max(spans, key=lambda pair: pair[1] - pair[0])
    return dict(scrollable=True, thumb=[start + region[1], end + region[1]], at_top=start <= 15)


def read_card_dialog(img, region=REMOVAL_GRID, expect=None, detail_box=DETAIL_BOX, geometry=None, *, grid=None):
    cards = (grid or read_card_grid)(img, region, geometry)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    threshold = CURSOR_MIN_PX_118 * (cards[0]['rect'][2] / 118) ** 2 if cards else 0
    marked = [i for i, cell in enumerate(cards) if _cursor_px(hsv, cell['rect']) >= threshold]
    selected = marked[0] if len(marked) == 1 else None
    candidates = {c['card_id'] for c in cards if c['card_id']}
    if expect:
        candidates.add(expect)
    lines = ocr.ocr_boxes(_crop(img, detail_box))
    detail = next((hit for text, _, _ in lines if (hit := card_from_name(text, candidates))), None)
    chosen, agree = detail, None
    if selected is not None and (cell := cards[selected])['card_id']:
        if detail is not None:
            agree = _cell_match(cell, detail)
            if not agree:
                chosen = None
        elif cell['upgrade'] is not None:
            chosen = {key: cell[key] for key in ('card_id', 'name', 'upgrade')}
    return dict(cards=cards, selected=selected, selected_card=chosen, detail=detail, agree=agree)


CONFIRM_STRIP = (30, 440, 380, 760)
CONFIRM_BODY = (0, 560, 720, 1200)
ACQUIRE_BAR = (40, 840, 680, 910)
ACQUIRE_ART = (262, 556, 455, 750)
MEMORY_LABEL = (120, 400, 620, 500)
HUD_PANEL = (520, 25, 705, 160)


def _match_white_tpl(img, name, box):
    return _location(img, box, name, white=True)[0]


def confirm_kind(img, *, by_title=False):
    kinds = ('exchange', 'delete')
    scores = {key: _match_white_tpl(img, 'confirm_' + key, CONFIRM_STRIP) for key in kinds}
    result = max(kinds, key=scores.get)
    if scores[result] >= .75:
        return result
    if by_title:
        from .pages import read_dialog

        if (read_dialog(img) or {}).get('kind') == 'exchange':
            return 'exchange'
    return None


@cache
def _drinks_by_name():
    from agent.production import master

    return {d.name: d.id for d in master.drinks()}


@cache
def _pitems_by_name():
    from agent.production import master

    items = defaultdict(list)
    for row in master.rows('SELECT id, name FROM ProduceItem'):
        items[row['name']].append(row['id'])
    return dict(items)


def _exact_item(text, *, pitems):
    if card := card_from_name(text):
        return dict(kind='card', **card)
    if drink := _drinks_by_name().get(text):
        return dict(kind='drink', name=text, drink_id=drink)
    if pitems and (ids := _pitems_by_name().get(text)):
        return dict(kind='pitem', name=text, pitem_ids=ids, pitem_id=ids[0] if len(ids) == 1 else None)
    return None


def _boxes(img, box):
    x, y = box[:2]
    return [(t.replace(' ', ''), (a+x, b+y, c+x, d+y))
            for t, _, (a, b, c, d) in ocr.ocr_boxes(_crop(img, box))]


def _cost_line(boxes):
    """先定位大号 P 硬币，缺失时只取最下方的箭头或成对数字。"""
    centers = [(text, b[0], (b[1] + b[3]) // 2, b[3] - b[1]) for text, b in boxes]
    target = next((y for text, _, y, h in centers if text == 'P' and h >= 30), None)
    if target is None:
        target = next((y for text, _, y, _ in reversed(centers) if '→' in text), None)
    if target is None:
        numbers = sorted(y for text, x, y, _ in centers if x >= 250 and text.isdigit())
        target = next((y for prev, y in reversed(list(pairwise(numbers))) if y - prev <= 12), None)
    if target is not None:
        line = sorted((x, text) for text, x, y, _ in centers if x >= 250 and abs(y - target) <= 12)
        found = [int(n) for _, text in line for n in re.findall(r'\d+', text)]
        if len(found) >= 2:
            return found[0], found[1]
    return None, None


def read_confirm_dialog(img, *, by_title=False):
    kind = confirm_kind(img, by_title=by_title)
    if kind is None:
        return None
    boxes = _boxes(img, CONFIRM_BODY)
    item = next((hit for text, _ in boxes if (hit := _exact_item(text, pitems=False))), None)
    before, after = _cost_line(boxes)
    price = before - after if before is not None and before >= after else None
    return dict(kind=kind, item=item, p_before=before, p_after=after, price=price,
                sale=any(text == 'SALE' for text, _ in boxes))


def _spelling(text, *, insert=False):
    if len(text) < (2 if insert else 3):
        return None
    words = _cards_by_full_name().keys() | _drinks_by_name().keys() | _pitems_by_name().keys()
    matches = []
    for name in words:
        if len(name) != len(text) + int(insert):
            continue
        if insert:
            ok = any(name[:i] + name[i + 1:] == text for i in range(len(name)))
        else:
            ok = sum(a != b for a, b in zip(name, text, strict=True)) == 1
        if ok:
            if matches:
                return None
            matches.append(name)
    return matches[0] if matches else None


def _item_from_name(text):
    word = text.replace(' ', '').replace('＋', '+')
    # OCR 有时把名称左侧的小图标当成第一个字。完整标题优先于删首字。
    variants = (word, word[1:])
    for value in variants:
        if value and (item := _exact_item(value, pitems=True)):
            return item
    for insert in ((True,) if ocr.engine() == 'vision' else (False, True)):
        for value in variants:
            if nearest := _spelling(value, insert=insert):
                return _exact_item(nearest, pitems=True)
    return None


def memory_label(img, ocr_boxes=None):
    lines = (ocr_boxes or ocr.ocr_boxes)(_crop(img, MEMORY_LABEL))
    return any('メモリー' in word and '効果' in word for word, _, _ in lines)


def memory_effect_popup(img):
    panel = cv2.cvtColor(_crop(img, HUD_PANEL), cv2.COLOR_BGR2HSV)
    white = cv2.inRange(panel, (0, 0, 236), (180, 24, 255))
    return cv2.countNonZero(white) < .2 * white.size or memory_label(img)


def _acquire_bar_boxes(ocr_boxes, crop, x1, **options):
    entries = []
    for text, _, (left, _, right, _) in ocr_boxes(crop, **options):
        value = text.strip()
        if len(value) < 2 or left + x1 >= 640:
            continue
        if len(value) <= 3 and not re.search(r'[\u3040-\u30ff\u3400-\u9fff]', value):
            continue
        entries.append((text, x1 + (left + right) / 2))
    return entries


def _acquire_art(img):
    from agent.production import master

    from . import card_db

    asset = card_db.match(_crop(img, ACQUIRE_ART))
    return master.card_by_asset(asset) if asset else None


def _item_from_art(img, text):
    try:
        card = _acquire_art(img)
    except (ImportError, OSError, cv2.error):
        return None
    if card is None:
        return None
    name = text.replace(' ', '').replace('＋', '+')
    if SequenceMatcher(None, name.rstrip('+'), card.name).ratio() < .5 and not memory_label(img):
        return None
    return dict(kind='card', card_id=card._id, name=card.name, upgrade=name.count('+'),
                art_card_id=card._id, agree=True, by_art=True)


def read_acquire_popup(img, art=True):
    bar = _crop(img, ACQUIRE_BAR)
    boxes = _acquire_bar_boxes(ocr.ocr_boxes, bar, ACQUIRE_BAR[0])
    if not boxes:
        boxes = _acquire_bar_boxes(ocr.ocr_boxes, bar, ACQUIRE_BAR[0], scale=1.5)
    if not boxes or any(abs(center - 370) > 25 for _, center in boxes):
        return None
    text = ''.join(label for label, _ in boxes)
    item = _item_from_name(text) or _item_from_art(img, text)
    if item is None:
        return None
    item['text'] = text
    if item['kind'] == 'card':
        item['memory_effect'] = memory_effect_popup(img)
        if art and not item.get('by_art'):
            found = _acquire_art(img)
            item['art_card_id'] = found._id if found else None
            item['agree'] = found._id == item['card_id'] if found else None
    return item


CHANGE1_MARKS = (40, 820, 680, 1020)
CHANGE1_TEXT = (0, 940, 720, 1130)
CHANGE1_DX, CHANGE1_DY, CHANGE1_CELL = -53, -110, 124
CHANGE1_MIN_GAP = 100


def _change1_row(marks):
    if not marks:
        return []
    middle = sorted(y for _, y in marks)[len(marks) // 2]
    row = []
    for x, y in sorted(marks):
        if abs(y - middle) <= ROW_TOL and (not row or x - row[-1][0] >= CHANGE1_MIN_GAP):
            row.append((x, y))
    if _readers.get().change_marks is not None and 1 < len(row) < len(marks):
        # GKH 换卡首列的状态图标也会命中字母。以同行位置为准，不能挤掉相邻的格子。
        center = sorted(y for _, y in row)[len(row) // 2]
        for i, (x, _) in enumerate(row):
            left = row[i - 1][0] + CHANGE1_MIN_GAP if i else -np.inf
            right = row[i + 1][0] - CHANGE1_MIN_GAP if i + 1 < len(row) else np.inf
            options = (p for p in marks if left <= p[0] <= right and abs(p[0] - x) < CHANGE1_MIN_GAP)
            row[i] = min(options, key=lambda p: (abs(p[1] - center), abs(p[0] - x)))
    return row


def _remaining(img, boxes, left, right):
    fields = [(t, b) for t, b in boxes if left <= (b[0] + b[2]) // 2 <= right]
    if count := re.search(r'あと(\d+)回', ''.join(t for t, _ in fields)):
        return int(count[1])
    for text, (x, y, x2, y2) in fields:
        if 'あと' in text and '回' in text:
            line = img[max(y - 10, 0):y2+10, max(x - 10, 0):x2+10]
            words = ''.join(t for t, _ in ocr.ocr(line, scale=2))
            if count := re.search(r'あと(\d+)回', words.replace(' ', '')):
                return int(count[1])
    return None


def read_change_candidates(img, *, match=None, plus=None):
    active = _readers.get()
    identify = match or active.change_match or active.match or match_grid_card
    grade = plus or active.plus or _plus
    if active.change_marks is None:
        marks = _marks(img, CHANGE1_MARKS)
    else:
        from agent.production.produce.card_ops import CHANGE_LETTERS_BOX, CHANGE_LETTER_THRESHOLD

        labels = active.change_marks(img, CHANGE_LETTERS_BOX, CHANGE_LETTER_THRESHOLD)
        marks = [(label.rect.x1, label.rect.y1) for label in labels]
    marks = _change1_row(marks)
    labels = _boxes(img, CHANGE1_TEXT)
    badges = [(b[0] + b[2]) // 2 for t, b in labels if 'おすすめ' in t]
    cards = []
    for i, (left, top) in enumerate(marks):
        x, y = left + CHANGE1_DX, top + CHANGE1_DY
        cell = img[max(y, 0):y+CHANGE1_CELL, max(x, 0):x+CHANGE1_CELL]
        center = [x + CHANGE1_CELL // 2, y + CHANGE1_CELL // 2]
        card = identify(cell)
        cards.append(dict(index=i, slot=i, center=center, recommended=any(abs(center[0] - cx) <= 60 for cx in badges),
                          card_id=card._id if card else None, name=card.name if card else None,
                          upgrade=grade(cell) if card else None))
    complete = len(cards) >= 3 and all(c['card_id'] and c['upgrade'] is not None for c in cards)
    return dict(candidates=cards, recommended=next((c['index'] for c in cards if c['recommended']), None),
                excludes_left=_remaining(img, labels, 0, 260), rerolls_left=_remaining(img, labels, 460, 720),
                complete=complete)
