"""行动菜单图像读数。取样框、色相和 OCR 纠错规则对照
matto49/hiro-gakumas-hero df0d2ae9 vision/action.py (AGPL-3.0-or-later)。
SP 角标模板源自 kotones-auto-assistant (GPL-3.0)。
"""

import re
from dataclasses import field, asdict, dataclass

import cv2
import numpy as np

from . import parse
from .ocr import ocr, ocr_line, ocr_boxes
from .digits import read_dddd, read_number, read_pill_pct

STAMINA_BOX = (322, 50, 436, 94)
POINTS_BOX = (345, 94, 440, 136)
ATTR_HUE = {'vo': (160, 180), 'da': (95, 115), 'vi': (15, 35)}
_NEXT = {'中間': 'mid1', '1次': 'mid1', '2次': 'mid2', '最終': 'final'}
_FOCUS = {'ボーカル': 'vo', 'ダンス': 'da', 'ビジュアル': 'vi'}
_EN = ('en-US',)


@dataclass
class ActionOption:
    kind: str
    label: str
    attr: str | None
    center: tuple[int, int]
    hp_cost: int | None = None
    hp_gain: int | None = None
    sp: bool | None = None


@dataclass
class ActionSelectState:
    exam: str | None
    days_left: int | None
    stamina: int | None
    max_stamina: int | None
    p_points: int | None
    params: dict
    param_caps: dict
    growth_pct: dict
    star: int | None
    advice: str | None
    options: list[ActionOption] = field(default_factory=list)
    exam_next: str | None = None
    weeks_left: int | None = None

    @property
    def complete(self):
        required = (self.days_left, self.stamina, self.p_points, *self.params.values())
        subjects = {'open_lesson'} if self.exam_next else {'open_lesson', 'class'}
        return bool(self.options) and None not in required and all(row.attr for row in self.options if row.kind in subjects)

    def to_dict(self):
        return dict(asdict(self), complete=self.complete)


def _crop(img, box):
    x, y, right, bottom = box
    return img[y:bottom, x:right]


def parse_stamina(text):
    normalized = re.sub(r'[lI|／\\]', '/', text.replace(' ', ''))
    if '/' in normalized:
        if match := re.fullmatch(r'\D*(\d{1,3})/(\d{2,3})\D*', normalized):
            now, limit = map(int, match.groups())
            if limit and now <= limit:
                return now, limit
        return None
    # 斜线在淡入时常变成 1、0 或丢失。可见斜线但格式不对时不走此路径。
    digits = re.sub(r'\D', '', normalized)
    if len(digits) in (4, 5):
        limit = int(digits[-2:])
        heads = [digits[:-2]]
        if digits[-3] in '10':
            heads.insert(0, digits[:-3])
        for head in heads:
            if len(head) <= 2 and int(head) <= limit:
                return int(head), limit
    return None


def read_stamina(img):
    attempts = []
    for scale in (4, 2):
        line = ocr_line(_crop(img, STAMINA_BOX), languages=_EN, scale=scale)
        attempts.append(line)
        if match := re.search(r'(\d+)\s*/\s*(\d+)', line):
            now, limit = map(int, match.groups())
            if now <= limit:
                return now, limit
    return next((value for line in attempts if (value := parse_stamina(line))), None)


def normalize_hif(text):
    return re.sub(r'H[\s.．。、,，「」|｜lI1Ｉ]{0,4}F', 'H.I.F', text)


def _calendar(img):
    header = ' '.join(text for text, _ in ocr(img[:140, :280], scale=2))
    title = re.search(r'(\S+?)まで', header)
    exam = normalize_hif(title[1]) if title else None
    next_exam = next((key for word, key in _NEXT.items() if word in (exam or '')), None)
    days = next((n for n in map(int, re.findall(r'(\d+)\s*日', header)) if 1 <= n <= 30), None)
    weeks = None
    if next_exam and (hit := re.search(r'([\dろ]{1,2})\s*週', header)):
        count = int(hit[1].replace('ろ', '3'))
        weeks = count if 1 <= count <= 12 else None
    if days is None or (next_exam and weeks is None):
        number = read_dddd(img, (78, 82, 118, 132))
        if number is not None and 1 <= number <= 30:
            days = days or number
            if next_exam and number <= 12:
                weeks = weeks or number
    return exam, days, next_exam, weeks


@dataclass(frozen=True)
class _Column:
    icon_range: tuple
    hue: tuple
    default: tuple
    cap: tuple
    growth: tuple

    def icon(self, hsv):
        left, right = self.icon_range
        mask = cv2.inRange(hsv[:, left:right], (self.hue[0], 120, 150), (self.hue[1], 255, 255))
        # 话筒中间的白色缺口不截断同一个粉色图标。
        columns = np.flatnonzero((mask > 0).mean(axis=0) >= .30)
        if columns.size:
            gaps = np.flatnonzero(np.diff(columns) >= 12)
            start, end = int(columns[0]), int(columns[gaps[0] if gaps.size else -1])
            if end - start >= 20:
                return left + start, left + end + 1
        return None


_COLUMNS = {
    'vo': _Column((120, 300), (155, 178), (200, 684, 275, 719), (178, 718, 265, 748), (176, 750, 262, 780)),
    'da': _Column((260, 440), (98, 112), (345, 682, 420, 720), (320, 718, 406, 748), (312, 750, 404, 780)),
    'vi': _Column((400, 590), (10, 28), (478, 684, 558, 718), (462, 718, 548, 748), (456, 750, 548, 780)),
}


def stat_boxes(img):
    """按同一行相邻图标限定三维数字范围，避免四位数的第一位被固定框切掉。"""
    hsv = cv2.cvtColor(img[686:718], cv2.COLOR_BGR2HSV)
    spans = [col.icon(hsv) for col in _COLUMNS.values()] + [None]
    result = {}
    for index, (key, column) in enumerate(_COLUMNS.items()):
        current, following = spans[index:index + 2]
        if current is None:
            result[key] = column.default
            continue
        left = current[1] + 2
        right = min(left + 112, following[0] - 2 if following else 590)
        result[key] = (left, 684, right, 719)
    return result


def _small(img, box):
    return ''.join(t for t, _ in ocr(_crop(img, box), scale=4, languages=_EN))


def read_growth(img):
    values = {}
    for key, column in _COLUMNS.items():
        value = read_pill_pct(img, column.growth)
        values[key] = parse.pct(_small(img, column.growth)) if value is None else value
    return values


def _subject(crop, *, minimum=0, hits=0, sat=120, majority=False):
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hues = hsv[..., 0][(hsv[..., 1] > sat) & (hsv[..., 2] > 120)]
    if hues.size < minimum:
        return None
    hist = np.bincount(hues, minlength=180)
    votes = {key: hist[lo:hi + 1].sum() for key, (lo, hi) in ATTR_HUE.items()}
    key = max(votes, key=votes.get)
    needed = .5 * hues.size if majority else hits
    return key if votes[key] >= needed else None


def _attr_by_badge(img, cx, cy):
    return _subject(img[cy - 50:cy + 10, cx + 10:cx + 60], minimum=40, hits=30)


def _attr_by_band(img, cx, ty):
    return _subject(img[max(0, ty - 14):ty + 14, max(0, cx - 75):cx + 75], minimum=200, majority=True)


def _cost_by_heart(img, cx, ty, read):
    """只认卡片右上带绿色体力标记的数字。无明确数字时在标记右侧单独读。"""
    x0, y0 = max(0, cx - 90), max(0, ty - 210)
    crop = img[y0:ty - 30, x0:cx + 90]
    if not crop.size:
        return read
    hearts = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (35, 120, 120), (85, 255, 255))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(hearts, connectivity=8)[2][1:]:
        if not (150 <= area <= 1200 and 12 <= w <= 45 and 15 <= h <= 45):
            continue
        if read is not None:
            return read
        left, top = x0 + x + w, y0 + y
        lines = ocr_boxes(img[top - 4:top + h + 4, left:left + 60], scale=3)
        number = re.search(r'\d{1,2}', ''.join(row[0] for row in lines))
        return int(number[0]) if number else None
    return None


def _focus(img):
    """初追赶课程三选一。三条文字都在才切换到大号属性布局。"""
    rows = []
    for text, _, (x, y, right, bottom) in ocr_boxes(img[600:1000], scale=2):
        label = text.replace(' ', '')
        word = next((name for name in _FOCUS if name + 'を重点' in label), None)
        if word is not None:
            cy = (y + bottom) // 2 + 600
            attr = _subject(img[cy - 22:cy + 22, 55:115], hits=40, sat=100) or _FOCUS[word]
            rows.append(ActionOption('oikomi', label, attr, ((x + right) // 2, cy)))
    if len(rows) != 3:
        return [], None
    numbers = sorted((box[0] + box[2], int(hit[0])) for text, _, box in ocr_boxes(img[425:485], scale=2)
                     if (hit := re.search(r'\d{2,4}$', text.strip())))
    params = dict(zip(_COLUMNS, (n for _, n in numbers), strict=True)) if len(numbers) == 3 else dict.fromkeys(_COLUMNS)
    return sorted(rows, key=lambda row: row.center[1]), params


_LABELS = (('授業', 'class'), ('休む', 'rest'), ('相談', 'consult'), ('差し入れ', 'present'),
           ('特別指導', 'special_training'), ('おでかけ', 'outing'), ('活動支給', 'allowance'))
_COURSE = re.compile(r'(Vo|Da|Vi)?\.?(自主)?レ[ッツ][スズ]ン')
_OPEN = re.compile(r'(Vo|Da|Vi)?\.?公開レ')


def _identify(label, img, x, y, hajime):
    if hit := _OPEN.search(label):
        return 'open_lesson', hit[1].lower() if hit[1] else _attr_by_band(img, x, y)
    if label == '営業':
        return 'sales', None
    for title, kind in _LABELS:
        if title in label:
            return kind, _attr_by_badge(img, x, y - 20) if kind == 'class' and not hajime else None
    if hit := _COURSE.search(label):
        prefix = hit[1].lower() if hit[1] else None
        if hit[2]:
            return 'self_lesson', _attr_by_badge(img, x, y - 20) or prefix
        return 'lesson', prefix or _attr_by_band(img, x, y)
    return None, None


def _complete_lessons(img, rows):
    lessons = [row for row in rows if row.kind == 'open_lesson']
    if not 0 < len(lessons) < 3:
        return
    _, y = lessons[0].center
    existing = {row.attr for row in lessons}
    for x in (172, 359, 544):
        if any(abs(row.center[0] - x) < 60 and abs(row.center[1] - y) < 60 for row in rows):
            continue
        attr = _attr_by_band(img, x, y + 70)
        if attr and attr not in existing:
            cost = _cost_by_heart(img, x, y + 70, None)
            rows.append(ActionOption('open_lesson', '（文字没认出，按色条补）', attr, (x, y), hp_cost=cost))
            existing.add(attr)


def _options(img, *, hajime=False):
    tokens = [(t, (box[0] + box[2]) / 2, 840 + (box[1] + box[3]) / 2) for t, _, box in ocr_boxes(img[840:1120], scale=2)]
    costs = [(x, y, int(hit[1])) for t, x, y in tokens if (hit := re.fullmatch(r'\s*-?\s*(\d{1,2})\s*', t))]
    rows, badges = [], None
    for text, cx, cy in tokens:
        label, x, y = text.replace(' ', ''), int(cx), int(cy)
        kind, attr = _identify(label, img, x, y, hajime)
        if not kind:
            continue
        choice = ActionOption(kind, label, attr, (x, y - 22 if kind == 'rest' else y - 70))
        if kind == 'rest':
            choice.hp_gain = read_number(img, (x - 58, y - 96, x - 14, y - 54))
        else:
            number = next((n for u, v, n in costs if 0 < u - x < 80 and 40 < y - v < 200), None)
            choice.hp_cost = _cost_by_heart(img, x, y, number)
        if kind in ('lesson', 'self_lesson'):
            if badges is None:
                from .ui_templates import tpl

                badges = [hit.rect.center for hit in tpl('InProduce.IconSp').find_all(img)]
            choice.sp = any(20 < x - p.x < 110 and 100 < y - p.y < 190 for p in badges)
        rows.append(choice)
    _complete_lessons(img, rows)
    return sorted(rows, key=lambda row: (row.center[1] > 950, row.center[0]))


def read_action_select(img):
    exam, days, next_exam, weeks = _calendar(img)
    stamina, maximum = read_stamina(img) or (None, None)
    points = parse.integer(ocr_line(_crop(img, POINTS_BOX), scale=4, languages=_EN), digits=(1, 5))
    caps = {k: parse.cap(_small(img, col.cap)) for k, col in _COLUMNS.items()}
    growth = read_growth(img)
    advice = ''.join(t for t, _ in ocr(img[160:240], scale=2)) or None
    choices, params = _focus(img) if next_exam else ([], None)
    if params is None:
        params = {key: read_number(img, rect) for key, rect in stat_boxes(img).items()}
    star = read_number(img, (64, 686, 122, 718))
    return ActionSelectState(exam=exam, days_left=days, stamina=stamina, max_stamina=maximum, p_points=points, params=params,
                             param_caps=caps, growth_pct=growth, star=star, advice=advice, options=choices or _options(img, hajime=bool(next_exam)),
                             exam_next=next_exam, weeks_left=weeks)
