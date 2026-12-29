"""NIA 场次、试镜和营业读屏。页面动作与连续帧的确认由培育流程负责。

图标、几何与识别条件参考 matto49/hiro-gakumas-hero df0d2ae9
vision/nia.py (AGPL-3.0-or-later)。模板由本地配套提供。
"""

import re
from functools import cache

import cv2
import numpy as np

from agent.production.paths import resource

from .schedule import ATTR_WORDS, text_centers

BRIEFING_TAP = (360, 1200)
BONUS_TAP = (360, 1222)
VOTES_BOX = (540, 120, 700, 170)
HEART_X = (425, 465)
REWARD_X0, REWARD_DX, REWARD_DY = 112, 96, -28
STAGE_WORDS = (('最終', 'final'), ('2次', 'mid2'), ('1次', 'mid1'))
_CARDS = (('local', '自治体', 18, 32), ('corporate', '企業', 78, 96),
          ('commercial', '商業', 120, 150), ('resort', 'ゾート', 45, 75))


def _num(text):
    match = re.search(r'\d[\d,]*', text)
    return int(match[0].replace(',', '')) if match else None


def read_votes(img):
    if img is not None:
        from agent.production.vision.ocr import screen_texts

        x, y, right, bottom = VOTES_BOX
        for row in screen_texts(img, (x, y, right - x, bottom - y)):
            if re.fullmatch(r'[\d,]+', row.text.replace(' ', '')) and (count := _num(row.text)) is not None:
                return count


def _stage(title):
    return next((stage for word, stage in STAGE_WORDS if word in title), None)


def read_audition_select(texts, img=None):
    rows = list(text_centers(texts))
    thresholds = []
    for text, x, y in rows:
        if 250 <= x <= 470 and y >= 700:
            if '条件なし' in text:
                thresholds.append((y, 0))
            elif '以上' in text and (need := _num(text)) is not None:
                thresholds.append((y, need))
    if not thresholds:
        return None
    thresholds.sort()
    prompt = any('オーディションを選択' in s for s, _, _ in rows)
    button = next(([x, y] for s, x, y in rows if re.search('シ[ョヨ]ン開始', s)), None)
    if button is None:
        # FINALE 与按钮文字会重叠。只接受紧贴档位上方的「開始」。
        button = next(([x, y] for s, x, y in rows if s.endswith('開始') and '営業' not in s
                       and any(0 < level_y - y < 120 for level_y, _ in thresholds)), None)
    settling = not (prompt or button)
    if settling and (len(thresholds) < 2 or not any('推奨投票数ランク' in s for s, _, _ in rows)):
        return None
    stages = (_stage(s) for s, x, y in rows if y < 260 and (x < 200 or 'オーディ' in s or 'ション' in s or y > 180))
    number = {amount: i for i, amount in enumerate(sorted({n for _, n in thresholds}), start=1)}
    tiers = [dict(index=i, number=number[n], vote_need=n, locked=False, center=[360, y - 50])
             for i, (y, n) in enumerate(thresholds)]
    info = dict(tiers=tiers, votes=read_votes(img), stage=next(filter(None, stages), None), expanded=bool(button))
    if settling:
        info['settling'] = True
    if button:
        info.update(start=button, chosen_need=next((n for y, n in thresholds if 0 < y - button[1] < 120), None))
    return info


def read_audition_bonus(texts):
    rows = list(text_centers(texts))
    if any('オーディションボーナス' in s and y < 320 for s, _, y in rows):
        tap = next(([x, y] for s, x, y in rows if s == 'TAP' and y > 1150), list(BONUS_TAP))
        return dict(tap=tap, param=any('パラメータボーナス' in s for s, _, _ in rows))


def read_audition_result(texts):
    rows = list(text_centers(texts))
    title = next((s for s, _, y in rows if 'オーディション' in s and 'ボーナス' not in s and y < 420), None)
    tap = next(([x, y] for s, x, y in rows if s.startswith('TAP') and y > 1050), None)
    if title and tap:
        return dict(tap=tap, stage=_stage(title))


def read_exam_result(texts, img=None):
    if img is None:
        return None
    rows = list(text_centers(texts))
    buttons = {}
    for text, x, y in rows:
        if y > 1050 and text in ('次へ', '再挑戦'):
            buttons.setdefault(text, [x, y])
    if '次へ' not in buttons:
        return None
    header = any('合格' in s and 0 <= x <= 320 and 90 <= y <= 230 for s, x, y in rows)
    if not header and sum(s.lower() in ('1st', '2nd', '3rd', '4th', '5th', '6th') for s, _, _ in rows) < 2:
        return None
    from agent.production.vision.hajime import exam_rank

    if result := exam_rank(img):
        return dict(result, next=buttons['次へ'], retry_btn=buttons.get('再挑戦'))


def _briefing(texts, img, default):
    if img is None:
        return None
    boxes = [(t.text, tuple(map(int, t.rect))) if hasattr(t, 'rect') else (t[0], tuple(t[-1])) for t in texts]
    rows = list(text_centers(boxes))
    if not all(any(key in s for s, _, _ in rows) for key in ('審査基準', '合格条件')):
        return None
    tap = default or next(((x, y) for s, x, y in rows if y > 1100 and ('して次' in s or s.endswith('次へ'))), None)
    if not tap:
        return None
    from agent.production.vision.pages import read_exam_briefing

    fields = read_exam_briefing(img, boxes)
    values = fields.get('multiplier_pct') or {}
    if fields.get('complete') and all(values.get(attr) is not None for _, attr in ATTR_WORDS):
        return dict(fields, _quick=dict(page='HIF_EXAM_BRIEFING', tap=tap, dispatch=None, fields=fields))


def read_briefing(texts, img=None):
    return _briefing(texts, img, None)


def read_briefing_loose(texts, img=None):
    """页脚被衣装遮挡的候选，调用方仍须连续两帧读到一致倍率。"""
    return _briefing(texts, img, BRIEFING_TAP)


@cache
def _masks(group, names):
    directory = resource('vision/templates')
    shapes = {}
    for name in names:
        path = directory / f'nia_{group}_{name}.png'
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'NIA 图标无法读取 {path.name}')
        shapes[name] = image > 127
    return shapes


def _reward_templates():
    return _masks('reward', ('card', 'card_plus', 'stamina'))


def _topic_templates():
    return _masks('topic', ('Vo', 'Da', 'Vi'))


def _icon_match(mask, templates, offset, threshold):
    """在已校准的邻域比对轮廓。零交集不关联任何类别。"""
    best, label = 0., None
    shifts = range(-offset, offset + 1, 2)
    for dy in shifts:
        for dx in shifts:
            crop = mask(dx, dy)
            for name, ref in templates.items():
                if crop.shape != ref.shape:
                    continue
                overlap = np.count_nonzero(crop & ref)
                if overlap and (score := overlap / np.count_nonzero(crop | ref)) > best:
                    best, label = score, name
    return label if best >= threshold else None


def read_rewards(img, start):
    y = start[1] + REWARD_DY
    band = cv2.cvtColor(img[y-30:y+30], cv2.COLOR_BGR2HSV)
    white = (band[..., 1] < 60) & (band[..., 2] > 220)
    rewards = []
    for x in range(REWARD_X0, REWARD_X0 + 4 * REWARD_DX, REWARD_DX):
        def glyph(dx=0, dy=0, cx=x):
            return white[8+dy:52+dy, cx-22+dx:cx+22+dx]

        if np.count_nonzero(glyph()) < 150:
            break
        rewards.append(_icon_match(glyph, _reward_templates(), 8, .5) or 'unknown')
    return rewards


def _icon_attr(img, y):
    band = cv2.cvtColor(img[y-30:y+30, 34:102], cv2.COLOR_BGR2HSV)
    colorful = (band[..., 1] >= 110) & (band[..., 2] >= 150)
    match = _icon_match(lambda dx, dy: colorful[6+dy:54+dy, 6+dx:62+dx], _topic_templates(), 6, .45)
    if match:
        return match
    center = band[6:54, 6:62]
    hues = center[..., 0][(center[..., 1] >= 120) & (center[..., 2] >= 150)]
    if hues.size < 60:
        return None
    histogram = np.bincount(hues, minlength=180)
    scores = dict(Vo=histogram[155:].sum(), Da=histogram[95:121].sum(), Vi=histogram[12:36].sum())
    attr = max(scores, key=scores.get)
    return attr if scores[attr] >= 40 else None


def read_sales_event(texts, img=None):
    rows = list(text_centers(texts))
    if not any(s == '営業' and x < 180 and y < 140 for s, x, y in rows):
        return None
    topics = sorted((y, text, x) for text, x, y in rows if 600 <= y <= 960 and 90 <= x <= 470 and len(text) >= 3
                    and not re.fullmatch(r'[\d/,.%+-]+', text))
    if len(topics) < 2:
        return None
    choices = []
    for i, (y, text, _) in enumerate(topics):
        attr = None
        if img is not None:
            from agent.production.vision.ocr import ocr

            label = ''.join(s for s, _ in ocr(img[y-24:y+24, 112:660], scale=2)).replace(' ', '')
            if len(label) >= 3:
                text = label
            attr = _icon_attr(img, y)
        if attr is None:
            attr = next((key for word, key in ATTR_WORDS if word in text), None)
        choices.append(dict(index=i, center=[360, y], text=text, attr=attr))
    return dict(choices=choices)


def _is_gain(text):
    return bool(re.match(r'[^\w\s+]?\s*\+\s*\d', text))


def _sales_from_text(rows):
    titles = sorted((y, kind, s) for s, x, y in rows if x < 360 and any(w in s for w in ('会場', '施設', '施談', 'ゾート'))
                    and (kind := next((k for k, word, _, _ in _CARDS if word in s), None)))
    start = next(([x, y] for s, x, y in rows if '営業開始' in s), None)
    if len(titles) < 2 or not (start or any('営業先を選択' in s for s, _, _ in rows)):
        return None
    places = []
    for i, (top, kind, name) in enumerate(titles):
        gain = next((_num(s) for s, x, y in rows if x < 360 and 20 <= y - top <= 80 and _is_gain(s)), None)
        hp = next((0 if 'なし' in s else _num(s) for s, x, y in rows if x > 420 and 20 <= y - top <= 90
                   and ('消費なし' in s or re.fullmatch(r'-?\d{1,2}', s))), None)
        places.append(dict(index=i, name=name, kind=kind, center=[360, top + 40], gain=gain, hp_cost=hp))
    result = dict(places=places, expanded=bool(start))
    if start:
        marker = next((y for s, _, y in rows if '大成功' in s), start[1])
        result.update(start=start, selected=max((i for i, (y, _, _) in enumerate(titles) if y < marker), default=None))
    return result


def _segments(hsv):
    """沿卡片左边缘按色相分段，避免把展开的奖励区域当成另一张卡。"""
    stripe = hsv[380:1180, 60]
    hue = stripe[:, 0]
    vivid = (stripe[:, 1] >= 90) & (stripe[:, 2] >= 150)
    segments = []
    for kind, _, low, high in _CARDS:
        active = vivid & (hue >= low) & (hue <= high)
        edges = np.flatnonzero(np.diff(np.r_[False, active, False])) + 380
        segments.extend((int(a), int(b), kind) for a, b in edges.reshape(-1, 2) if b - a >= 25)
    return sorted(segments)


def _pill(hsv, top, end):
    strip = hsv[top:min(top + 160, end), 480:640]
    ink = (strip[..., 1] >= 100) & (strip[..., 2] >= 95) & (strip[..., 2] <= 175)
    rows = np.flatnonzero(ink.mean(axis=1) > .7)
    if rows.size:
        for block in np.split(rows, np.flatnonzero(np.diff(rows) > 8) + 1):
            if 25 <= block[-1] - block[0] <= 60:
                return top + int(block[0]), top + int(block[-1])


def _cost_pixels(hsv, y1, y2):
    area = hsv[y1+4:y2-3, HEART_X[0]:HEART_X[1]]
    return area[..., 0][(area[..., 1] >= 150) & (area[..., 2] >= 200)]


def _cost_icon(hsv, y1, y2):
    hue = _cost_pixels(hsv, y1, y2)
    if hue.size < 200:
        return None
    green = ((40 <= hue) & (hue <= 90)).mean()
    if green >= .4:
        return 'stamina'
    if green < .2 and ((15 <= hue) & (hue < 40)).mean() >= .6:
        return 'produce_point'


def _price(hsv, top, end, rows):
    fields = dict(hp_cost=None, p_cost=None, cost_type=None, cost=None)
    if bounds := _pill(hsv, top, end):
        y1, y2 = bounds
        value = next((_num(s) for s, x, y in rows if x > 480 and y1 - 10 <= y <= y2 + 10 and re.fullmatch(r'-?\d{1,3}', s)), None)
        icon = _cost_icon(hsv, y1, y2)
        fields.update(cost_type=icon, cost=value)
        if icon == 'stamina':
            fields.update(hp_cost=value or 5, cost=value or 5, p_cost=0)
        elif icon == 'produce_point':
            fields.update(hp_cost=0, p_cost=value)
        elif _cost_pixels(hsv, y1, y2).size < 200:
            fields.update(hp_cost=0, p_cost=0, cost=0)
    return fields


def _great_success(rows, top, end):
    heading = next((y for s, _, y in rows if top <= y <= end and '大成功' in s), None)
    if heading is None:
        return {}
    percentage = next((int(m[1]) for s, x, y in rows if 200 <= x <= 380 and -10 <= y - heading <= 80
                       and (m := re.search(r'(\d{1,3})\s*[%％]', s))), None)
    votes = next((_num(s) for s, x, y in rows if x < 250 and 20 <= y - heading <= 80 and re.fullmatch(r'\+[\d,]+', s)), None)
    result = {}
    if percentage is not None and percentage <= 100:
        result['great_success_pct'] = percentage
    if votes is not None:
        result['great_success_votes'] = votes
    return result


def read_sales_place(texts, img=None):
    rows = list(text_centers(texts))
    if img is None:
        return _sales_from_text(rows)
    prompt = any('営業先' in s or (s == '営業' and x < 180 and y < 140) for s, x, y in rows)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bands = _segments(hsv)
    if len(bands) < 2:
        return _sales_from_text(rows) if prompt else None
    places = []
    expanded = {}
    for i, (top, end, kind) in enumerate(bands):
        name = next((s for s, x, y in rows if x < 360 and 0 <= y - top <= 60 and any(w in s for w in ('会場', '施', 'ゾート'))), None)
        gain = next((_num(s) for s, x, y in rows if x < 360 and 30 <= y - top <= 110 and _is_gain(s)), None)
        place = dict(index=i, kind=kind, center=[360, top + 70], name=name, gain=gain, **_price(hsv, top, end, rows))
        places.append(place)
        if not expanded:
            orange = cv2.inRange(hsv[top:end, 380:660], (5, 180, 200), (18, 255, 255))
            if cv2.countNonZero(orange) >= 1500:
                y, x = np.nonzero(orange)
                start = [int(x.mean()) + 380, int(y.mean()) + top]
                rewards = read_rewards(img, start)
                expanded.update(selected=i, start=start, rewards=rewards)
                place.update(rewards=rewards, **_great_success(rows, top, end))
    if prompt or expanded:
        return dict(places=places, expanded=bool(expanded), **expanded)


def read_nia_page(texts, img=None):
    """先认展示页与结算页，避免底部文字误当话题。"""
    texts = tuple(texts)
    for page, reader, args in (
        ('NIA_AUDITION_BONUS', read_audition_bonus, ()),
        ('HIF_EXAM_BRIEFING', read_briefing, (img,)),
        ('NIA_AUDITION_RESULT', read_audition_result, ()),
        ('NIA_EXAM_RESULT', read_exam_result, (img,)),
        ('NIA_AUDITION_SELECT', read_audition_select, (img,)),
        ('NIA_SALES_PLACE', read_sales_place, (img,)),
        ('NIA_SALES_EVENT', read_sales_event, (img,)),
    ):
        fields = reader(texts, *args)
        if fields is not None:
            return page, fields
