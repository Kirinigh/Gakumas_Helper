"""从本次开局可见的一览中定位偶像卡，分离找图、读标题和翻页。

图像阈值、布局和标题判据参考 matto49/hiro-gakumas-hero df0d2ae9
produce/{idol_select,idol_scan}.py（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

import re
import logging
from difflib import SequenceMatcher
from itertools import pairwise

import numpy as np

from agent.production.vision.ocr import Box
from agent.production.devices.active import sleep as _sleep

logger = logging.getLogger(__name__)
MAX_PAGES = 40
COLS = (30, 200, 371, 541)
CARD_W, CARD_H = 149, 197
MIN_H, ROW_STEP = 120, 16
MATCH_THRESHOLD, SURE_HIT, MIN_MARGIN = 12., 8., 1.5
_TITLE = re.compile(r'^\s*[\[【［「](.+?)[\]】］」]')


def card_key(name: str) -> str:
    key = name.rsplit('/', 1)[-1]
    if key.endswith('.png'):
        key = key[:-4].rsplit('_', 1)[0]
    return key.removeprefix('i_card-').removeprefix('skin-')


def has_image(skin_id):
    from agent.production.vision import idols

    target = card_key(skin_id)
    return any(card_key(key) == target for key in idols._db()[0])


def load_learned():
    from agent.production.state import idol_thumbs
    from agent.production.vision import idols

    return idol_thumbs.load(dim=idols.DIM)


def _title(text):
    from agent.production.produce.idol_scan import _title_key

    match = _TITLE.match(text)
    return _title_key(match[1].strip() if match else text.strip().strip('[]【】［］「」 '))


def _identity(skin_id):
    """同一个主表快照内提取卡名、角色、该角色其他版本与全部已知角色。"""
    from agent.production.state.catalog import catalog
    from agent.production.vision.textnorm import fold

    try:
        db = catalog()
        want = card_key(skin_id)
        cards = tuple(db.rows_merged('IdolCard'))
        selected = next((row for row in cards if card_key(row['id']) == want), None)
        if not selected:
            return None
        roles = {row['id']: fold(row['lastName'] + row['firstName']) for row in db.rows_merged('Character')}
        character = selected['characterId']
        siblings = {_title(card['name']) for card in cards if card['characterId'] == character and card['id'] != selected['id']}
        return (_title(selected['name']), roles[character]), siblings, set(roles.values())
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        logger.info('偶像卡主表未能提供 %s 的身份信息，无法按名字确认。%s', skin_id, error)
        return None


def card_names(skin_id):
    info = _identity(skin_id)
    return info[0] if info else None


def names_match(texts, names):
    from agent.production.vision.textnorm import fold

    title, person = names
    return any(_title(text) == title for text in texts) and any(fold(text) == person for text in texts)


def _selected_rows(texts):
    return [text for text, (x1, y1, x2, y2) in texts if (x1 + x2) // 2 > 300 and (y1 + y2) // 2 < 200]


def selected_by_name(texts, skin_id):
    expected = card_names(skin_id)
    return expected is not None and names_match(_selected_rows(texts), expected)


def selected_name_contradicts(texts, skin_id):
    """轮播图可能仍在滑动，清晰的异人或同人异卡标题可否决图像命中。"""
    from agent.production.vision.textnorm import fold
    from agent.production.produce.idol_scan import FUZZY_MIN

    info = _identity(skin_id)
    if not info:
        return False
    (title, person), siblings, characters = info
    rows = _selected_rows(texts)
    observed = characters.intersection(map(fold, rows))
    if person not in observed:
        return bool(observed)
    for text in rows:
        if _TITLE.match(text):
            name = _title(text)
            if name in siblings and SequenceMatcher(None, name, title).ratio() < FUZZY_MIN:
                return True
    return False


def _bounds():
    from agent.production.vision.ui_templates import box

    return box('Produce.BoxIdolOverviewIdols')


def find_on_page(img, skin_id, *, sure=False, learned=None):
    """同一卡跨行命中时以卡面距离最小的格定位，先排除近似并列的弱命中。"""
    from agent.production.vision import idols

    target = card_key(skin_id)
    bank = learned.table() if learned is not None else None
    area = _bounds()
    best, position = MATCH_THRESHOLD, None
    for x in COLS:
        for y in range(area.y1 - 8, area.y2 - MIN_H, ROW_STEP):
            tile = Box(x, y, x + CARD_W, min(y + CARD_H, area.y2))
            crop = img[y:tile.y2, x:tile.x2]
            if crop.shape[0] < MIN_H:
                continue
            hit = idols.query_margin(crop, bank) if bank is not None else idols.query_margin(crop)
            if not hit or card_key(hit[0]) != target or hit[1] >= best:
                continue
            if sure and hit[1] >= SURE_HIT and hit[2] - hit[1] < MIN_MARGIN:
                continue
            best, position = hit[1], tile
    return position


def _gaps(img, x):
    """从列中央的窄条量出相邻卡面之间的白边，含首尾两行。"""
    area = _bounds()
    start = max(0, area.y1 - ROW_STEP)
    center = img[start:area.y2, x + 40:x + CARD_W - 40].astype(np.float32)
    if not center.size:
        return []
    lines = center.mean(axis=2) if center.ndim == 3 else center
    white = (lines.mean(axis=1) > 225) & (lines.std(axis=1) < 4)
    changes = np.flatnonzero(np.diff(white, prepend=False, append=False))
    return [(start + int(a), start + int(b) - 1) for a, b in changes.reshape(-1, 2) if b - a >= 4]


def cell_at(img, x, y):
    left = x - CARD_W // 2
    if left in COLS:
        for column in sorted(COLS, key=lambda value: value != left):
            for (_, bottom), (top, _) in pairwise(_gaps(img, column)):
                if bottom < y < top and abs(top - bottom - 1 - CARD_H) <= 8:
                    return left, bottom + 1
    return None


def tap_and_read(img, names, *, tap, ocr, sleep, tried, want=None, learned=None):
    """只点尚未核对的格，姓名和标题都吻合时才记入当前账号的缩略图。"""
    from agent.production.vision import idols
    from agent.production.produce.idol_scan import read_header

    area = _bounds()
    bank = learned.table() if learned is not None else None
    for y in range(area.y1 + 60, area.y2 - 60, 100):
        for left in COLS:
            x = left + CARD_W // 2
            position = Box(left, y - CARD_H // 2, x + CARD_W // 2, y + CARD_H // 2)
            crop = img[max(0, position.y1):position.y2, left:position.x2]
            if crop.shape[0] < MIN_H:
                continue
            hit = idols.query(crop, 6., bank) if bank is not None else idols.query(crop, threshold=6.)
            if hit and card_key(hit[0]) != want:
                continue
            feature = idols.descriptor(crop)
            if any(.5 * np.sum((feature - old) ** 2 / (feature + old + 1e-10)) < 3 for old in tried):
                continue
            tried.append(feature)
            tap(x, y)
            sleep(.8)
            header = read_header(ocr())
            if not header or not names_match((header['title'], header['character']), names):
                continue
            if learned is not None and want is not None and (cell := cell_at(img, x, y)):
                col, row = cell
                learned.learn(want, idols.descriptor(img[row:row + CARD_H, col:col + CARD_W]))
            return position
    return None


def locate(skin_id, *, shoot, swipe, sleep=_sleep, progress=None, tap=None, ocr=None, by_name=False, learned=None):
    """从当前页开始，滑到底后回顶重查弱命中。换装导致无图命中时改读卡名。"""
    area = _bounds()
    cx, end = area.center.x, area.y2 - 40
    want = card_key(skin_id)
    can_read = tap is not None and ocr is not None
    names = card_names(skin_id) if can_read and by_name else None
    if not names and not has_image(skin_id) and not (learned and learned.has(want)):
        names = card_names(skin_id) if can_read else None
        if not names:
            return None
    tried = []

    def visible(img):
        return img[area.y1:area.y2:8, area.x1:area.x2:8].tobytes()

    def rewind():
        old = visible(shoot())
        for _ in range(MAX_PAGES):
            swipe(cx, area.y1 + 60, cx, end, .4)
            sleep(.5)
            current = visible(shoot())
            if current == old:
                break
            old = current
        sleep(.8)

    total = 0

    def scan(sure=False):
        nonlocal total
        last = None
        for _ in range(MAX_PAGES):
            img = shoot()
            before = len(tried)
            if names:
                hit = tap_and_read(img, names, tap=tap, ocr=ocr, sleep=sleep, tried=tried, want=want, learned=learned)
            else:
                hit = find_on_page(img, skin_id, sure=sure, learned=learned)
            if hit is not None:
                return hit, False
            current = visible(shoot() if len(tried) != before else img)
            if current == last:
                return None, True
            last = current
            total += 1
            if progress:
                progress(f'找偶像：第 {total} 页没有')
            swipe(cx, end, cx, end - 220, .6)
            sleep(1.2)
        return None, False

    found, bottom = scan(sure=True)
    if found is None and bottom:
        rewind()
        found, _ = scan()
    if found is None and not names and can_read and (names := card_names(skin_id)):
        rewind()
        found, _ = scan()
    return found
