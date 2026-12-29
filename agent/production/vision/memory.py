# 回忆页坐标、日文识别校正与词条语义参考 matto49/hiro-gakumas-hero
# df0d2ae9 vision/memory.py (AGPL-3.0-or-later)。
"""从编成页已有的文字框与 BGR 图像提取回忆事实，不负责切页或选择。"""

import re
from typing import NamedTuple

import cv2
import numpy as np

ATTR = {'ボーカル': 'Vo', 'ダンス': 'Da', 'ビジュアル': 'Vi'}
PANEL_Y = (165, 515)
ABILITY_Y = (170, 275)
LINE_PITCH_MAX = 38
CARD_ICON = (44, 224, 190, 366)
CUSTOM_BOX = (.62, .90, .33, .67)
PLAN = {'センス': 'sense', 'ロジック': 'logic', 'アノマリー': 'anomaly'}
_HIF = ('試験ごとに', '試験ことに', 'H.I.F専用', '以降1回まで', '以降2回まで')
_PUNCT = str.maketrans({'％': '%', '＋': '+', ' ': None})
_SUBS = {'ポーカル': 'ボーカル', 'ポーナス': 'ボーナス', 'バラメータ': 'パラメータ', 'ボーナXス': 'ボーナス'}


def _norm(text):
    for misread, word in _SUBS.items():
        text = text.replace(misread, word)
    return text.translate(_PUNCT)


class _Word(NamedTuple):
    text: str
    y: int
    left: int
    right: int


def _words(boxes):
    for label, (x, top, right, bottom) in boxes:
        yield _Word(_norm(label), (top + bottom) // 2, x, right)


def detail_page(boxes):
    heading = False
    for label, box in boxes:
        if 505 <= (box[1] + box[3]) // 2 <= 560:
            if page := re.fullmatch(r'([12])[/1Il|]2', _norm(label)):
                return int(page[1])
        heading |= '獲得可能スキルカード' in label
    return 1 if heading else None


def _customized(img):
    """只看图标内下半部的绿色定制章，留出四边的卡框。"""
    x1, y1, x2, y2 = CARD_ICON
    icon = img[y1:y2, x1:x2]
    h, w = icon.shape[:2]
    top, bottom, left, right = CUSTOM_BOX
    badge = icon[int(top * h):int(bottom * h), int(left * w):int(right * w)]
    if not badge.size:
        return None
    green = cv2.inRange(cv2.cvtColor(badge, cv2.COLOR_BGR2HSV), (45, 120, 120), (85, 255, 255))
    return cv2.countNonZero(green) / green.size >= .06


def read_card_page(img, boxes):
    title, effects = [], []
    plan = timing = card = None
    for text, y, x, _ in _words(boxes):
        if not PANEL_Y[0] <= y <= PANEL_Y[1]:
            continue
        if timing is None and '獲得' in text:
            if '開始時' in text:
                timing = 'start'
            elif '後に' in text:
                timing = 'mid'
        if 210 <= y <= 270 and x >= 180:
            title.append(text)
        if 'のみ' in text:
            if plan is None:
                plan = next((PLAN[key] for key in PLAN if key in text), None)
        elif y > 300:
            effects.append(text)
    name = ''.join(title)
    if name:
        from .deck import card_from_name

        card = card_from_name(name, allow_prefix=True)
    return dict(timing=timing, card=card, card_name_text=name or None, plan=plan,
                customized=_customized(img) if card else None, card_text=''.join(effects) or None)


_ATTRIBUTE = f"(?P<attr>{'|'.join(ATTR)})"
_STATS = (
    ('initial_param', re.compile(rf'初期{_ATTRIBUTE}上昇\+(\d+)'), int),
    ('param_bonus_pct', re.compile(rf'{_ATTRIBUTE}[パバ]ラメータ[ボポ]ー?ナ.?ス\+(\d+(?:\.\d+)?)%'), float),
    ('initial_stamina', re.compile(r'初期体力上昇\+(\d+)'), int),
    ('produce_point', re.compile(r'(?:初期Pポイント\+?|Pポイント\+)(\d+)'), int),
)


def parse_stat(text):
    """区分编成的直接加成和条件被动。未知被动保留印刷文字。"""
    label = _norm(text)
    for kind, pattern, convert in _STATS:
        if match := pattern.search(label):
            attribute = ATTR.get(match.groupdict().get('attr'))
            return dict(type=kind, attr=attribute, value=convert(match.groups()[-1]), text=label)

    body, plan = label, None
    for name, key in PLAN.items():
        prefix = f'【{name}専用】'
        if label.startswith(prefix):
            plan, body = key, label[len(prefix):]
            break
    attr = next((key for name, key in ATTR.items() if body.startswith(name)), None)
    stat = dict(type='passive', attr=attr, text=label, plan=plan, value=None)
    if chance := re.search(r'(\d+)%の確率で(.+?)(\d+)(ターン)?$', body):
        pct, effect, value, duration = chance.groups()
        stat.update(chance_pct=int(pct), effect=effect, value=int(value), turns=bool(duration))
    if event := re.match(r'(.+?時)、', body):
        stat['trigger'] = event[1]
    return stat


def _tiles(words, top):
    # 两栏分别按行距分块。跨栏按首行所在的 60px 高度带读，容纳左右框轻微错位。
    columns = ([], [])
    for word in sorted(words, key=lambda w: w.y):
        if word.y < top or re.fullmatch(r'H\.?[IL1]\.?F', word.text):
            continue
        column = columns[0] if word.left + word.right < 720 else columns[1]
        if not column or word.y - column[-1][-1].y > LINE_PITCH_MAX:
            column.append([])
        column[-1].append(word)
    return sorted(columns[0] + columns[1], key=lambda block: (block[0].y // 60, block[0].left))


def _tile_stat(block):
    # 红字数值可单独成框。以本行首框为基准，避免相差 1px 的数字和正文跨过固定分界。
    lines = []
    for word in block:
        if not lines or word.y - lines[-1][0].y >= 14:
            lines.append([])
        lines[-1].append(word)
    label = ''.join(w.text for line in lines for w in sorted(line, key=lambda w: w.left))
    text = re.sub(r'発動不可|もっとみる|\.{3}|…', '', label)
    return dict(parse_stat(text), active='発動不可' not in label, truncated='もっとみる' in label)


def read_ability_page(img, boxes):
    panel = [w for w in _words(boxes) if PANEL_Y[0] <= w.y <= PANEL_Y[1] - 5 and w.text not in ('1/2', '2/2')]
    header = [w for w in panel if w.y <= ABILITY_Y[1]]
    ability = truncated = None
    top = PANEL_Y[0]
    if any(hint in w.text for w in header for hint in _HIF):
        banner = ''.join(w.text for w in sorted(header, key=lambda w: (w.y, w.left)) if w.left >= 140)
        ability = banner.replace('もっとみる', '') or None
        truncated = 'もっとみる' in banner
        top = ABILITY_Y[1] + 5
    return dict(ability=ability, ability_truncated=truncated, stats=[_tile_stat(block) for block in _tiles(panel, top)])


def read_memory_detail(img, boxes=None):
    if boxes is None:
        from .pages import _texts

        boxes = _texts(img)
    lines = list(boxes)
    page = detail_page(lines)
    if page is None:
        return None
    reader = read_card_page if page == 1 else read_ability_page
    return dict(page=page, **reader(img, lines))


def merge_detail(card_page, ability_page):
    details = {**(card_page or {}), **(ability_page or {})}
    fields = ('timing', 'card', 'plan', 'customized', 'ability', 'ability_truncated', 'stats')
    return {key: details.get(key) for key in fields}


def selected_cell(img, rows_y=(647, 787, 920)):
    """按三列橙框覆盖率定位，行坐标可由滚动后的网格检测提供。"""
    mask = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (8, 150, 200), (22, 255, 255))
    best, cell = 0, None
    for row, y in enumerate(rows_y):
        for col, x in enumerate((140, 360, 580)):
            crop = mask[max(0, y - 75):y + 75, x - 115:x + 115]
            if crop.size and (share := np.float32(cv2.countNonZero(crop) / crop.size)) > best:
                best, cell = float(share), (row, col)
    return cell if best >= .03 else None
