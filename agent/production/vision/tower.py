"""普通塔单帧观察。列选取、分数单调性和弹窗排除复用 GKH 判据。

像素校准、页面特征及字段参考 matto49/hiro-gakumas-hero df0d2ae9
vision/tower.py (AGPL-3.0-or-later)。此处不作楼层选择或场地推断。
"""

import re
from dataclasses import dataclass

import cv2
import numpy as np

from . import ocr, digits

ROWS, RIGHT = 6, 710
NPC_W, ME_W, GAP, DIVIDER = 69, 127, 2, 13
CUTS = (3, 1, 2, 4, 5)
SCORE_Y = (126, 168)
ME_CYAN_MIN, ME_FRAME_MIN, ME_FRAME_INSET = .15, .80, 7
TURNS_MIN, NIA_TURNS_MIN = .45, .30
LAYER_BOX = (280, 385, 440, 470)
PT_RE = r'(\d{1,3}(?:,\d{3})+|\d+)[Pp][tTlI1|]{0,2}'
RANK_LABELS_MIN = 3


def layout(me, cut=3):
    """以右缘定位。所有名次只有玩家一列较宽，分界线按当场合格人数移动。"""
    def right(rank):
        return RIGHT - (ROWS - rank) * (NPC_W + GAP) - (ME_W - NPC_W if rank < me else 0) - (DIVIDER if rank <= cut else 0)

    return [(i, right(i) - (ME_W if i == me else NPC_W), right(i)) for i in range(1, ROWS + 1)]


def _cyan(hsv, left, right):
    fill = cv2.inRange(hsv[50:120, left + 4:right - 40], (85, 120, 150), (105, 255, 255))
    return cv2.countNonZero(fill) / fill.size


def _frame_rank(hsv, cut):
    band = hsv[30:150]
    white = ((band[..., 1] < 50) & (band[..., 2] > 215)).mean(axis=0)
    evidence = []
    for rank in range(1, ROWS + 1):
        _, start, right = layout(rank, cut)[rank - 1]
        left = start + ME_FRAME_INSET
        strength = min(white[left-3:left+4].max(initial=0), white[right-3:right+3].max(initial=0))
        evidence.append((float(strength), rank))
    evidence.sort(reverse=True)
    best, player = evidence[0]
    return (player if best >= ME_FRAME_MIN and best - evidence[1][0] >= .2 else None), best


def _divider_line(hsv, left, right):
    gap = hsv[15:160, left + 2:right - 2]
    if not gap.size:
        return False
    white = (gap[..., 1] < 60) & (gap[..., 2] > 200)
    return bool((white.mean(axis=0) >= .9).any())


def my_rank(img, white_frame=False):
    strip = cv2.cvtColor(img[:170], cv2.COLOR_BGR2HSV)
    if white_frame:
        for cut in CUTS:
            rank, strength = _frame_rank(strip, cut)
            if rank is not None:
                return rank, strength
    # 全局判页不使用白框，避免把初 LEGEND 的同版式名次条当作塔。
    best, player = max((_cyan(strip, *layout(i)[i-1][1:]), i) for i in range(1, ROWS + 1))
    return (player if best >= ME_CYAN_MIN else None), best


def _number_rows(image, *, roi, only_rec=False, expected=None):
    """与 Maa 局部框相同的两倍缩放。保留每个候选，不拼接分开的数字。"""
    x, y, w, h = roi
    raw = ocr._read(image[y:y+h, x:x+w], 2., single=only_rec)
    return [ocr.Text(text, ocr.Box(*box), confidence) for text, confidence, box in raw
            if expected is None or re.fullmatch(expected, text)]


def read_tower_ranking(img):
    from agent.live_decision.idol_road_digits import read_ranking_digits
    from agent.live_decision.live_core.numbers import parse_integer, unique_number
    from agent.live_decision.live_core.tower_vision import ranking_number, read_ranked_columns

    def numbers(image, roi, *, only_rec=False):
        return unique_number(_number_rows(image, roi=roi, only_rec=only_rec), parse_integer)

    def digit(image, roi):
        return ranking_number(image, roi, numbers=numbers, outlined=read_ranking_digits, player_score=digits.read_score)

    columns = read_ranked_columns(img, digit)
    if columns:
        return dict(my_rank=columns['rank'], my_score=columns['score'], scores=columns['scores'], top_score=columns['scores'][0])


def _exam_strip(img, white_frame, nia):
    from agent.production.vision import hif

    title = hif._match(img, 'hif_exam_remaining_turns', (0, 0, 160, 45))[0]
    if title < (NIA_TURNS_MIN if nia else TURNS_MIN) or hif.is_finals_strip(img):
        return False
    if hif._match_white(img, 'hif_exam_breakthrough', hif.TOP_STRIP)[0] >= hif.BREAKTHROUGH_MIN:
        return False
    if title >= TURNS_MIN:
        return my_rank(img, white_frame=white_frame)[0] is not None
    # NIA 缩小窗口的标题可能很淡，此时必须有唯一白框。
    strip = cv2.cvtColor(img[:170], cv2.COLOR_BGR2HSV)
    return any(_frame_rank(strip, cut)[0] is not None for cut in CUTS)


def is_tower_exam(img, white_frame=False):
    return _exam_strip(img, white_frame, False)


def is_tower_exam_in_run(img):
    return is_tower_exam(img, white_frame=True)


def is_nia_strip_exam(img):
    return _exam_strip(img, True, True)


@dataclass(frozen=True, slots=True)
class _Line:
    text: str
    x: int
    y: int
    box: tuple

    @property
    def point(self):
        return [self.x, self.y]

    def maa_row(self):
        from types import SimpleNamespace

        left, top, right, bottom = self.box
        return SimpleNamespace(text=self.text, box=(left, top, right - left, bottom - top))

    @property
    def number(self):
        found = re.search(r'\d[\d,]*', self.text)
        return int(found[0].replace(',', '')) if found else None


class _Page:
    def __init__(self, boxes):
        self.lines = [_Line(text, int((box[0] + box[2]) // 2), int((box[1] + box[3]) // 2), box) for text, box in boxes]

    def find(self, word, top=0, bottom=1280):
        return next((row for row in self.lines if top <= row.y <= bottom and word in row.text), None)

    def buttons(self, top, bottom, **names):
        return {key: row.point for key, word in names.items() if (row := self.find(word, top, bottom))}

    def routes(self):
        stages = [r for r in self.lines if re.fullmatch(r'STAGE\d+', r.text)]
        progress = [r for r in self.lines if r.y > 600 and re.fullmatch(r'\d+/\d+', r.text)]
        idols, used = [], set()
        for meter in sorted(progress, key=lambda r: (r.y // 40, r.x)):
            name = next((r for r in self.lines if abs(r.x - meter.x) < 90 and 30 <= meter.y - r.y <= 100
                         and len(r.text) >= 2 and not re.search(r'\d', r.text)), None)
            stage = next((s for s in stages if abs(s.x - meter.x) < 110 and 230 <= meter.y - s.y <= 320), None)
            if stage:
                used.add(id(stage))
            anchor = name or stage
            idols.append(dict(name=name.text if name else None, stage=stage.number if stage else None, progress=meter.text,
                              center=anchor.point if anchor else [meter.x, meter.y - 60]))
        idols.extend(dict(name=None, stage=row.number, progress=None, center=row.point) for row in stages if id(row) not in used)
        return dict(idols=idols)

    def formation(self):
        rows = self.lines
        data = self.buttons(1000, 1280, challenge='挑戦する', omakase='おまかせ', reset='リセット')
        if label := next((r for r in rows if re.fullmatch(r'STAGE ?\d+', r.text)), None):
            data['layer'] = label.number
        if label := self.find('ターン', 60, 130):
            data['turns'] = next((int(r.text) for r in rows if r.text.isdigit() and abs(r.x - label.x) < 30 and 30 <= r.y <= 80), None)
        if label := self.find('体力', 500, 600):
            data['max_stamina'] = next((int(r.text) for r in rows if r.text.isdigit() and abs(r.x - label.x) < 30
                                        and 15 <= r.y - label.y <= 50), None)
        boosts = [(r.y, int(m[1])) for r in rows if r.x > 560 and (m := re.fullmatch(r'\D?(\d{2,5})%', r.text))]
        if len(boosts) == 3:
            boosts.sort(key=lambda pair: pair[0])
            data['score_bonus_permils'] = [v * 10 for _, v in boosts]
            params = [next((r.number for r in rows if 480 <= r.x <= 600 and abs(r.y - y) <= 20 and (r.number or 0) >= 10), None)
                      for y, _ in boosts]
            if None not in params:
                data['params'] = params
        name = next((r.text for r in rows if 390 <= r.y <= 425 and 180 <= r.x <= 400), None)
        title = next((r.text for r in rows if 360 <= r.y <= 390 and 180 <= r.x <= 330), None)
        if name and title:
            data.update(idol_name=name, idol_card_title=title)
        ratings = [next((r.number for r in rows if 880 <= r.y <= 925 and start <= r.x < end
                         and re.fullmatch(r'\d{3,6}', r.text) and r.number), None) for start, end in ((60, 300), (300, 530), (530, 720))]
        if all(ratings):
            data['memory_ratings'] = ratings
        if tab := next((r for r in rows if 600 <= r.y <= 720 and re.fullmatch(r'[12]/2', r.text)), None):
            data.update(page=int(tab.text[0]), prev_page=[tab.x - 97, tab.y], next_page=[tab.x + 97, tab.y])
        return data

    def ranking(self, img, in_tower):
        from agent.live_decision.exam_hud import read_exam_rank_label

        points = [r for r in self.lines if re.fullmatch(PT_RE, r.text)]
        if len(points) < 3:
            return None
        labels = [(r.y, rank) for r in self.lines if r.x < 150 and (rank := read_exam_rank_label(r.text))]
        controls = self.buttons(1080, 1260, next='次へ', retry='再挑戦', back='一覧に戻る')
        badge = self.find('位', 130, 260)
        ok = 'next' in controls and (badge or (in_tower and len(labels) >= RANK_LABELS_MIN))
        if not ok and not (self.find('不合格', 100, 260) and ('retry' in controls or 'back' in controls)):
            return None
        # 彩条贴在分数后可能被认成 PtII。只从本页窄列取回同一位置的完整 Pt。
        noisy = [r for r in self.lines if re.fullmatch(r'[\d,]+[Pp][tT][Il1|]{2}', r.text)]
        if noisy and img is not None:
            narrow = ocr.screen_texts(img, (206, 304, 153, 781), scale=2)
            candidates = _Page([(row.text, row.rect) for row in narrow]).lines
            for row in noisy:
                found = [r for r in candidates if abs(r.y - row.y) <= 12 and re.fullmatch(PT_RE, r.text) and r.number == row.number]
                if len(found) == 1 and all(abs(r.y - row.y) > 12 for r in points):
                    points.extend(found)
        names = sorted((r.box[1], r.text) for r in self.lines if 200 <= r.x <= 400 and r.y > 300 and not re.search(r'\d', r.text))
        rows = []
        for order, score in enumerate(sorted(points, key=lambda r: r.box[1]), 1):
            top = score.box[1]
            name = next((name for y, name in names if 0 < top - y < 70), None)
            rank = next((rank for y, rank in labels if -60 < y - top < 30), order)
            rows.append(dict(rank=rank, name=name, score=score.number))
        from agent.live_decision.idol_road_battle import read_idol_road_result

        player = read_idol_road_result([row.maa_row() for row in self.lines], allow_unscored=True) if badge else None
        result = dict(rows=rows, my_rank=player.get('rank') if player else None, next=controls.pop('next', None))
        if not ok:
            result.update(failed=True, **controls)
        return result


DECK_ROWS = ((415, range(70, 521, 90)), (515, range(195, 646, 90)), (607, range(195, 646, 90)))


def _deck_card(crop):
    from agent.production.vision.deck import ranked_assets, match_grid_card

    if (card := match_grid_card(crop)) is not None:
        return card
    from agent.production import master
    from agent.production.vision import card_db

    leaders = ranked_assets(card_db.query(crop))
    if not leaders or leaders[0][1] < 2 or (len(leaders) > 1 and leaders[0][1] == leaders[1][1]):
        return None
    return master.card_by_asset(leaders[0][0])


def _deck_slot(img, hsv, x, y):
    area = np.s_[y-42:y+42, x-42:x+42]
    dim = bool(hsv[area][..., 2].mean() < 160)
    card = None if dim else _deck_card(img[area])
    h, s, v = cv2.split(hsv[y-22:y+2, x+15:x+45])
    plus = np.count_nonzero(((h <= 8) | (h >= 172)) & (s >= 150) & (v >= 170)) >= 15
    return dict(card_id=card._id if card else None, name=card.name if card else None, dim=dim, upgrade=int(plus))


def read_formation_deck(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    rows = [[_deck_slot(img, hsv, x, y) for x in centers] for y, centers in DECK_ROWS]
    active = [slot for row in rows for slot in row if not slot['dim']]
    cards = [slot['card_id'] + ('+1' if slot['upgrade'] else '') for slot in active if slot['card_id']]
    return dict(rows=rows, cards=cards, unread=len(active) - len(cards))


def _layers(img, page):
    from agent.live_decision.live_core.tower_vision import overview_stars

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    data = dict(idol=next((r.text for r in page.lines if r.y < 200 and r.x < 220 and len(r.text) >= 3), None),
                stage=next((int(r.text) for r in page.lines if 690 <= r.y <= 745 and 380 <= r.x <= 560 and r.text.isdigit()), None),
                stars=overview_stars(hsv), locked=True, challenge=None)
    if button := page.find('挑戦する', 900, 1100):
        x, y = button.point
        h, s, _ = cv2.split(hsv[y-20:y+20, max(0, x-120):x+80])
        enabled = ((h >= 5) & (h <= 22) & (s >= 150)).mean() >= .55
        data.update(challenge=button.point, locked=not enabled)
    return data


def tower_dialog(dialog, boxes):
    from agent.production.runtime.tower import retry_cost

    page = _Page(boxes)
    title = dialog.get('title') or ''
    content = (dialog.get('body') or '') + ''.join(r.text for r in page.lines)
    if '条件' in title and '位' in content:
        conditions = []
        for row in sorted(page.lines, key=lambda r: r.box[1]):
            if 'クリア' in row.text:
                text = row.text.lstrip('・•★☆（( \t').strip()
                match = re.search(r'(\d)位', text)
                conditions.append(dict(star=4 - int(match[1]) if match else None, text=text))
        close = page.find('閉じる', 1080, 1260)
        return 'TOWER_LAYER_INFO', dict(conditions=conditions, close=close.point if close else None)
    if '再挑戦' in title and 'ステージを再挑戦' in content:
        targets = page.buttons(900, 1260, rebuild='編成して再挑戦', same='同じ編成で再挑戦', cancel='キャンセル', ok='OK')
        return 'TOWER_RETRY_CONFIRM', dict(cost=retry_cost(dialog), **targets)


def tower_page(img, boxes, *, in_tower=False):
    from agent.production.runtime.tower import is_result_overlay

    page = _Page(boxes)
    find = page.find
    if (find('アイドルへの道', 0, 120) or find('アイドルヘの道', 0, 120)) and find('STAGE', 600, 1100):
        return 'TOWER_LIST', page.routes()
    if find('ステージ別ランキング') and (find('挑戦する', 900, 1100) or find('STAGE', 660, 720)):
        return 'TOWER_LAYERS', _layers(img, page)
    if find('審査基準'):
        empty = (find('おすすめ効果に応じて') or find('メインメモリーのおすすめ')) and find('挑戦する', 1000, 1150)
        support = any(r.y <= 60 and re.search('応援.?ト', r.text) for r in page.lines)
        if empty or (support and find('ターン', 60, 130)):
            data = page.formation()
            if empty:
                data['empty'] = True
                if 'layer' not in data and (stage := find('STAGE', 30, 90)):
                    data['layer'] = next((int(r.text) for r in page.lines if r.text.isdigit() and abs(r.y - stage.y) <= 15
                                          and 0 <= r.box[0] - stage.box[2] <= 40), None)
            elif data.get('page') == 2:
                data['deck'] = read_formation_deck(img)
            return 'TOWER_FORMATION', data
        if find('編成中'):
            decide = next((r.point for r in page.lines if '決定' in r.text and r.y > 1050), None)
            return 'TOWER_MEMORY_SELECT', dict(decide=decide)
    # 重试确认、排名积分更新弹窗后的底图仍然能读到名次和结算按钮。
    if is_result_overlay(''.join(r.text for r in page.lines)):
        return None
    if ranking := page.ranking(img, in_tower):
        return 'TOWER_RANKING', ranking
    buttons = page.buttons(1080, 1260, retry='再挑戦', back='一覧に戻る', next='次へ')
    if ('back' in buttons or 'retry' in buttons) and (find('CLEAR', 150, 320) or find('PERFECT', 150, 320)):
        from agent.live_decision.idol_road_navigation import read_tower_clear_result

        settlement = read_tower_clear_result(img, [r.maa_row() for r in page.lines], ocr=_number_rows)
        layer, stars = settlement or (None, None)
        return 'TOWER_RESULT', dict(cleared=True, layer=layer, stars=stars, **buttons)
