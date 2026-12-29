"""从开局选卡已有读数提取卡名与偶像身份。

标题规范、坐标、阈值对照 matto49/hiro-gakumas-hero df0d2ae9
produce/idol_scan.py（AGPL-3.0-or-later）。只读取当前页，不导航或切换偶像。
"""

from unicodedata import category

from agent.production.vision.textnorm import CHAR_VARIANTS, fold

FUZZY_MIN = .75
PLANS = {'センス': 'sense', 'ロジック': 'logic', 'アノマリー': 'anomaly'}
RARITIES = ('SSR', 'SR', 'R')
_MARKS = str.maketrans('一－-―ｰ', 'ーーーーー', '\u3099\u309a')


def _title_key(title: str) -> str:
    normalized = fold(title).translate(_MARKS).translate(CHAR_VARIANTS)
    return ''.join(c for c in normalized if c == 'ー' or category(c)[0] not in 'PSZ')


def read_header(boxes) -> dict | None:
    """识别 720×1280 坐标中的标题、姓名和角标。单个日文字也可能是卡名。"""
    labels = []
    plan = rarity = effect = None
    for raw, (left, top, right, bottom) in boxes:
        x, y = (left + right) // 2, (top + bottom) // 2
        value = raw.strip()
        kind = next((tag for jp, tag in PLANS.items() if jp in value), None)
        if x > 560 and y < 110 and plan is None:
            plan = kind
        if x < 130 and y < 90 and rarity is None:
            candidate = raw.replace(' ', '')
            if candidate in RARITIES:
                rarity = candidate
        if x > 480 and 145 < y < 185 and not effect and value:
            effect = value
        if y < 90 and x > 120 and value and not kind and value not in RARITIES:
            if not value.isascii() or len(value.replace(' ', '')) >= 2:
                labels.append((top, value))

    if len(labels) < 2 or not (plan or rarity):
        return None
    labels.sort(key=lambda pair: pair[0])
    person = labels[1][1].replace(' ', '').replace('　', '')
    return dict(title=labels[0][1], character=person, rarity=rarity, plan=plan, effect=effect)
