"""Frame-only exam observations for Live Core.

Uses calibrated regions, thresholds, glyph tests and NPC bands from
matto49/hiro-gakumas-hero df0d2ae9 vision/hif.py (AGPL-3.0-or-later).
Letter geometry, exam type and UI references derive from
kotones-auto-assistant (GPL-3.0). GKH handles selection and dispatch.
"""

import re
import unicodedata
from difflib import SequenceMatcher
from functools import cache
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from . import digits, layout, stance
from .ocr import ocr, ocr_line, ocr_batch, ocr_boxes
from .cards import card_summary, card_version
from .digits import read_score
from .hand_slots import CARD_OFFSET as CARD_OFFSET
from .hand_slots import HandSlot, art_box, hand_slots, card_letters
from .region_cache import RegionCache, cached
from .ui_templates import normalize

EXAM_CACHE = RegionCache()


def _crop(image, rect):
    x, y, right, bottom = rect
    return image[y:bottom, x:right]


def _hsv(image, rect):
    return cv2.cvtColor(_crop(image, rect), cv2.COLOR_BGR2HSV)


def _enlarge(crop):
    return cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)


def _words(crop):
    return ''.join(word for word, _ in ocr(crop))


def _center(letter):
    return letter.x1 + letter.w // 2


# A letter pins the visible half of the art, the printed title and the position
# of a possible score badge. Each needs a different occlusion boundary.
CARD_HALF_W = 90
ART_SHIFTS = tuple((x, y) for y in (-12, -8, -4, 0) for x in (-6, -3, 0))
ART_SURE = .70
HAND_LAYOUT = {1: (361,), 2: (252, 469), 3: (144, 361, 577),
               4: (114, 278, 443, 607), 5: (114, 237, 361, 484, 608)}


def hand_layout(xs):
    if not xs:
        return 'empty'
    if len(xs) in HAND_LAYOUT and all(abs(x - ref) <= 4 for x, ref in zip(xs, HAND_LAYOUT[len(xs)], strict=True)):
        return 'ok'
    for n, row in HAND_LAYOUT.items():
        if n > len(xs) and all(min(abs(x - ref) for ref in row) <= 4 for x in xs):
            return 'partial'
    return 'shifted'


def _name_crop(img, letter, next_cx=None):
    x, y = _center(letter), letter.y1
    right = x + 95 if next_cx is None else min(x + 95, next_cx - CARD_HALF_W)
    return img[y + 14:y + 44, max(0, x - 95):right]


def _cross(binary):
    height, width = binary.shape
    if height < 12 or not .7 <= width / height <= 1.4:
        return False
    x, y, radius, corner = width // 2, height // 2, height // 6, height // 3
    horizontal = binary[y - radius:y + radius + 1].mean(axis=1).max()
    vertical = binary[:, x - radius:x + radius + 1].mean(axis=0).max()
    if min(horizontal, vertical) <= .75:
        return False
    edges = np.r_[binary[:corner], binary[-corner:]]
    return bool((edges[:, :corner].mean() + edges[:, -corner:].mean()) / 2 < .20)


@dataclass(frozen=True)
class _Title:
    """Measure the printed caption once for both layout and visible suffix."""

    labels: np.ndarray
    spans: list

    @classmethod
    def measure(cls, crop):
        pixels = _enlarge(crop)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
        ink = cv2.bitwise_not(bright) if cv2.countNonZero(bright) * 2 >= bright.size else bright
        # The second '+' can be light blue even when the main text is dark.
        blue = cv2.inRange(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV), (90, 70, 120), (130, 255, 255))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink | blue)
        regions = [(x, i, y, w, h) for i, (x, y, w, h, size) in enumerate(stats.tolist())
                   if i and size >= 20 and x > 0 and y > 0 and y + h < labels.shape[0]]
        return cls(labels, sorted(regions))

    def layout(self, name, center):
        name = (name or '').rstrip('+')
        if not self.spans or not name or len(name) > 8 or name.startswith('ト'):
            return None
        if any(unicodedata.east_asian_width(c) not in 'WF' for c in name):
            return None
        distance = center - self.spans[0][0] / 3
        if distance > 85.5:
            return None
        grade = (distance - len(name) * 19.45 / 2 + .6) / 6.3
        estimate = round(grade)
        return estimate if estimate in range(4) and abs(estimate - grade) <= .4 else None

    def suffix(self, center):
        if self.spans and center is not None:
            expected = 6 * center - self.spans[0][0]
            right = max(x + w for x, _, _, w, _ in self.spans)
            if expected > self.labels.shape[1] - 6 and abs(expected - right) > 15:
                return None
        count = 0
        for x, index, y, w, h in reversed(self.spans):
            if not _cross(self.labels[y:y + h, x:x + w] == index):
                break
            count += 1
        return count


def plus_count(crop, *, center_x=None):
    return _Title.measure(crop).suffix(center_x)


def plus_by_layout(crop, name, *, center_x):
    return _Title.measure(crop).layout(name, center_x)


def hand_plus(crop, name, *, center_x, covered):
    title = _Title.measure(crop)
    layout_grade = title.layout(name, center_x)
    return layout_grade if layout_grade is not None else title.suffix(center_x if covered else None)


_KANA = str.maketrans('ァィゥェォャュョッヮぁぃぅぇぉゃゅょっゎへべぺ一-−ｰ!?',
                     'アイウエオヤユヨツワあいうえおやゆよつわヘベペーーーー！？')


def _family(key):
    # Character-specific art adds a third segment after the two-part asset name.
    return '-'.join(key.removeprefix('img_general_skillcard_').split('-', 2)[:2])


def _asset_to_card(key):
    from agent.production.master import card_by_asset

    return card_by_asset('img_general_skillcard_' + _family(key)) or card_by_asset(key)


@cache
def _base_names():
    from agent.production.master import cards

    mapping = {}
    for card in cards():
        if not card.upgrade_count:
            mapping.setdefault(card.name.rstrip('+').translate(_KANA), []).append(card)
    return mapping


def _card_from_name(text, art_top):
    base = text.rstrip('+').translate(_KANA)
    names = _base_names()
    options = names.get(base)
    exact = bool(options)
    if not exact:
        for trim in range(3):
            prefix = base[:len(base) - trim]
            if len(prefix) < 3:
                break
            groups = [cards for name, cards in names.items() if name.startswith(prefix)]
            if groups:
                if len(groups) == 1:
                    options = groups[0]
                break
    if not options:
        return None, False
    if len(options) > 1:
        candidates = {_card._id for key, _ in art_top if (_card := _asset_to_card(key))}
        options = [card for card in options if card._id in candidates] or options
    return options[0], exact


def _match_shifted(img, x1, y1, x2, y2):
    from .card_art import supported, match_card_art

    def read(offset):
        dx, dy = offset
        return match_card_art(img[y1 + dy:y2 + dy, x1 + dx:x2 + dx], k=5)

    # Keep the measured offset on ties and avoid computing it twice.
    anchor = (-3, -8)
    best_offset = anchor
    best = read(anchor)
    # A moderately strong neighbour can win at the nominal offset. Only a
    # near-exact displaced crop may override an already accepted reading.
    floor = best[0][1]
    if floor < .85:
        for offset in ART_SHIFTS:
            if offset == anchor:
                continue
            ranking = read(offset)
            if ranking[0][1] > best[0][1] and (floor < ART_SURE or ranking[0][1] >= .95):
                best = ranking
                best_offset = offset
    # Verify the winning crop itself, without advancing to a weaker name.
    if best[0][1] >= ART_SURE:
        dx, dy = best_offset
        if not supported(best[0][0], img[y1 + dy:y2 + dy, x1 + dx:x2 + dx]):
            return [('', 0.)]
    return best


@dataclass(frozen=True)
class _Art:
    matches: list
    card: object | None
    confidence: float
    votes: int
    uncertain: bool

    @classmethod
    def measure(cls, image, rect):
        matches = _match_shifted(image, *rect)
        key, score = matches[0]
        family = _family(key)
        rivals = [value for asset, value in matches if _family(asset) != family]
        votes = len(matches) - len(rivals)
        card = _asset_to_card(key) if score >= .55 or votes >= 3 else None
        close = bool(rivals) and score - rivals[0] < .03
        return cls(matches, card, round(score, 3), votes, card is None or score < ART_SURE or close)


@dataclass(frozen=True)
class HandCard(HandSlot):
    card: object | None


def hand_cards(img, *, cache=None):
    """The stability probe only needs the art. Avoid title and badge work here."""
    image = normalize(img)
    cards = []
    for slot in hand_slots(image):
        rect = slot.rect
        area = image[max(0, rect.y1 - 12):rect.y2 + 12, max(0, rect.x1 - 8):rect.x2 + 8]
        card = cached(cache, f'hand-art@{rect.x1}', area, lambda r=rect: _Art.measure(image, r).card)
        cards.append(HandCard(rect, slot.letter, slot.available, card))
    return cards


def _name_fits(text, name):
    seen = text.rstrip('+')
    candidate = name.rstrip('+')[:len(seen)]
    return bool(seen) and SequenceMatcher(None, seen, candidate, autojunk=False).ratio() >= .6


def _read_card(img, slot, letter, next_cx=None):
    rect = art_box(letter)
    art = _Art.measure(img, rect)
    title = _name_crop(img, letter, next_cx)
    row = dict(slot=slot, name_text=None, art_score=art.confidence, confidence=art.confidence, source='art')
    card = art.card
    known_width = True
    if art.uncertain:
        text = row['name_text'] = _words(title).replace('＋', '+').replace(' ', '')
        named, exact = _card_from_name(text, art.matches)
        if named is None:
            if card is None:
                return dict(slot=slot, name=None, name_text=text, art_key=art.matches[0][0],
                            art_score=art.confidence, confidence=0.)
            known_width = _name_fits(text, card.name)
        elif card is not None and card._id == named._id:
            row.update(source='art+name', confidence=1.)
        else:
            if card is not None:
                row['art_name'] = card.name
            card = named
            row.update(source='name', confidence=.9 if exact else .7)
    x = _center(letter)
    covered = next_cx is not None and next_cx - CARD_HALF_W < x + 95
    grade = hand_plus(title, card.name if known_width else None, center_x=min(95, x), covered=covered)
    form = card_version(card._id, grade or 0) or card
    playable = form.category == 'ProduceCardCategory_Trouble' or float(_crop(img, letter).mean()) > 170
    row.update(card_summary(form), available=playable, box=list(rect.xywh), art_consensus=art.votes, plus=grade)
    if grade is None:
        row['upgrade'] = None
    return row


@dataclass(frozen=True)
class _Glyph:
    left: float
    width: float
    hue: int
    outlined: bool
    digit: str | None

    def same_colour(self, other):
        diff = abs(self.hue - other.hue)
        return min(diff, 180 - diff) <= 8


def _badge_parts(crop, font):
    """Colour isolates the fill, the white edge separates it from the art."""
    hue, sat, value = cv2.split(cv2.cvtColor(_enlarge(crop), cv2.COLOR_BGR2HSV))
    white = (sat < 50) & (value > 215)
    ink = ((sat > 110) & (value > 120)).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    kernel = np.ones((7, 7), np.uint8)
    for i, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if not (72 <= h <= 114 and w <= min(h, 90) and size >= 120):
            continue
        region = np.s_[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3]
        mask = np.uint8(labels[region] == i)
        ring = cv2.dilate(mask, kernel) > mask
        outlined = bool(ring.any() and white[region][ring].mean() >= .2)
        tone = int(np.median(hue[region][mask != 0]))
        digit = None
        if outlined and font:
            shape = digits._scale(labels[y:y + h, x:x + w] == i)
            score, char = max((digits._iou(shape, ref), key) for key, ref in font.items())
            if score >= .7 and char.isdigit():
                digit = char
        yield _Glyph(x / 3, w / 3, tone, outlined, digit)


def _badge_bounds(cx, next_cx):
    right = cx + 92
    return max(0, cx - 92), min(right, next_cx - 95) if next_cx is not None else right


def read_badge(img, cx, next_cx=None):
    """Keep the visible string for clipped or uncertain badge numbers."""
    result = dict(badge_score=None, badge_text=None)
    left, right = _badge_bounds(cx, next_cx)
    covered = right < cx + 92
    right = min(right, img.shape[1])
    if right - left < 28:
        return result
    font = digits._templates()
    parts = sorted(_badge_parts(img[884:934, left:right], font), key=lambda g: (g.left, g.width))
    candidates = [g for g in parts if g.digit] if font else [g for g in parts if g.outlined]
    if not candidates:
        return result
    first = candidates[0] if font else max(candidates, key=lambda g: sum(map(g.same_colour, candidates)))
    group = [first]
    start = parts.index(first)
    complete = not any(first.same_colour(g) and first.left - g.left <= 42 for g in parts[:start])
    for part in parts[start + 1:]:
        if not first.same_colour(part):
            continue
        gap = part.left - group[-1].left
        if gap > (2.6 * 28 if part.outlined else 42):
            break
        complete &= gap <= 42
        group.append(part)
    last = group[-1]
    end = last.left + last.width
    if font:
        text = ''.join(g.digit or '' for g in group)
    else:
        bounds = max(0, left + int(first.left) - 4), 884, min(img.shape[1], left + int(end) + 5), 934
        number = digits.read_dddd(img, bounds)
        if number is None or len(str(number)) != len(group):
            return result
        text = str(number)
    result['badge_text'] = text or None
    visible = right - left - 3
    if complete and len(text) == len(group) and end < visible and (not covered or last.left + 28 < visible):
        result['badge_score'] = int(text)
    return result


def _letters(img):
    return sorted(card_letters(img), key=lambda mark: mark.x1)


def _positions(letters):
    xs = [_center(mark) for mark in letters]
    return zip(xs, [*xs[1:], None])


def read_hand(img, *, letters=None, cache=None):
    marks = _letters(img) if letters is None else letters
    cards = []
    for i, (cx, nx) in enumerate(_positions(marks)):
        mark = marks[i]
        rect = art_box(mark)
        face = img[max(0, rect.y1 - 12):mark.y1 + 46, max(0, rect.x1 - 8):cx + 96]
        card = cached(cache, f'card@{cx}', face, lambda k=i, m=mark, n=nx: _read_card(img, k, m, n))
        left, end = _badge_bounds(cx, nx)
        strip = img[884:934, left:max(left + 1, end)]
        badge = cached(cache, f'badge@{cx}:{end - left}', strip, lambda x=cx, n=nx: read_badge(img, x, n))
        cards.append(dict(card, slot=i, **badge))
    return cards, sum(card.get('name') is None for card in cards)


def read_hand_badges(img):
    letters = _letters(img)
    if hand_layout([_center(mark) for mark in letters]) != 'ok':
        return None
    return [read_badge(img, x, nx)['badge_score'] for x, nx in _positions(letters)]


# Field identification. Finals and the NIA last match both have a gold medal.
# The wider six-person strip also carries it, so use the right-hand dividers.
TOP_STRIP = (0, 0, 720, 175)
BREAKTHROUGH_MIN = .60
RANK_STRIP = (110, 5, 720, 170)
RANK_WHITE = tuple(((0, 0, value), (180, sat, 255)) for value, sat in ((235, 25), (215, 45), (200, 60)))
RANK_CYAN_MIN_W, RANK_CYAN_TOL = 50, 8
FINALS_SCORE_Y = (128, 168)
FINALS_SCORE_OVERHANG = 6
FINALS_ME_W = 122
FINALS_NPC_W = 69
# The 16/32 cut line can occupy a third rival column. The player's
# white frame still moves by the same NPC pitch as the three-place strip.
FINALS_ME_LEFTS = tuple(223 + rank * FINALS_NPC_W for rank in range(4))
FINALS_ME_RIGHTS = tuple(x + FINALS_ME_W for x in FINALS_ME_LEFTS)
FINALS_NPC_BANDS = {1: ((397457, 409161), (293847, 322182)), 2: ((590229, 618779), (417672, 507672))}


@cache
def _tpl(name):
    from agent.production.paths import resource

    path = resource('vision/templates') / f'{name}.png'
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _white(image):
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), *RANK_WHITE[-1])


def _match(img, name, box, *, white=False):
    crop, patch = _crop(img, box), _tpl(name)
    if white:
        crop, patch = _white(crop), _white(patch)
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED))
    return score, (box[0] + x, box[1] + y)


def _match_white(img, name, box):
    return _match(img, name, box, white=True)


def _runs(mask):
    """Horizontal runs in scan order, expressed as (row, left, width)."""
    edges = np.diff(np.pad(np.atleast_2d(mask).astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edges == 1)
    widths = np.nonzero(edges == -1)[1] - starts
    return zip(rows.tolist(), starts.tolist(), widths.tolist(), strict=True)


def six_strip_right(img):
    # max(B,G,R) is HSV value.
    columns = (img[20:130, 495:712].max(axis=2) < 70).mean(axis=0)
    return sum(4 <= w <= 40 for _, _, w in _runs(columns >= .85)) >= 2


def qualifier_marker(img):
    return _match_white(img, 'hif_exam_breakthrough', TOP_STRIP)[0] >= BREAKTHROUGH_MIN


def is_finals_strip(img):
    gold = cv2.inRange(_hsv(img, (220, 2, 480, 45)), (5, 150, 200), (25, 255, 255))
    if cv2.countNonZero(gold) < 400 or six_strip_right(img):
        return False
    # On a bright stage the last rivals' dark edges can disappear and a
    # blonde portrait can look like a gold badge. The qualifier's own
    # breakthrough marker still identifies the strip on that same frame.
    return not qualifier_marker(img)


def is_hif_exam(img, threshold=.6):
    turns, _ = _match(img, 'hif_exam_remaining_turns', (0, 0, 160, 45))
    if turns >= threshold:
        return qualifier_marker(img) or is_finals_strip(img)
    if turns >= .38 and is_finals_strip(img) and card_letters(img):
        return True
    return turns >= .45 and _match_white(img, 'hif_exam_breakthrough', TOP_STRIP)[0] >= .75


def is_final_exam(img):
    lab = cv2.cvtColor(normalize(img)[4:50, 123:214], cv2.COLOR_BGR2Lab)
    _, a, b = cv2.mean(lab)[:3]
    return b > 145 or (b > 138 and a > 135)


def is_hif_result(img, threshold=.6):
    return (_match_white(img, 'hif_result_title', (0, 90, 360, 230))[0] >= threshold
            and _match_white(img, 'hif_result_kekka', (0, 130, 360, 230))[0] >= threshold)


def _edges(img, left):
    def strength(x):
        return float((_white(img[10:160, x - 4:x + 7]) != 0).mean(axis=0).max())

    return strength(left), strength(left + FINALS_ME_W)


def _finals_me_left(img):
    pairs = [(_edges(img, x), x) for x in FINALS_ME_LEFTS]
    valid = [(sum(scores), x) for scores, x in pairs if min(scores) >= .85]
    return max(valid, key=lambda pair: pair[0])[1] if valid else None


def _finals_me_right(img):
    strip = _hsv(img, (200, 3, 720, 14))
    for limits in (((0, 0, 225), (180, 40, 255)), RANK_WHITE[-1]):
        for _, start, width in _runs(cv2.inRange(strip, *limits) != 0):
            if 40 <= width <= 140:
                right = 200 + start + width
                for end in FINALS_ME_RIGHTS:
                    if abs(right - end) <= 10:
                        return end
    return None


def _finals_player(img):
    """Recover (player x, rank, NIA). Exclude the NIA line from the score box."""
    _, sat, value = cv2.split(cv2.cvtColor(img[15:160], cv2.COLOR_BGR2HSV))
    columns = ((sat < 60) & (value > 200)).mean(axis=0)
    for rank, left, divider in ((2, 307, columns[293:302]), (1, 223, columns[349:360])):
        if divider.max() >= .9 and min(_edges(img, left)) >= .85 and columns[left + 20:left + 100].mean() < .4:
            return left, rank, True
    player = _finals_me_left(img)
    if player is None:
        right = _finals_me_right(img)
        if right is None:
            return None
        player = right - FINALS_ME_W
    if player + 5 <= 298 < player + FINALS_ME_W and columns[293:302].max() >= .9 and max(_edges(img, 307)) >= .85:
        return None
    return player, FINALS_ME_LEFTS.index(player) + 1, False


def _ocr_int(img, box):
    digits_only = _words(_enlarge(_crop(img, box))).replace(',', '').replace(' ', '')
    return int(digits_only) if digits_only.isdecimal() else None


def vote_truncated(votes):
    """A short suffix or a single missing last digit can corroborate a full read."""
    values = [value for value in votes if value is not None]
    texts = [str(v) for v in values]
    results = [(v, sum(str(v).endswith(t) or str(v)[:-1] == t for t in texts)) for v in set(values)]
    return max(results, key=lambda pair: (pair[1], len(str(pair[0]))), default=(None, 0))


def npc_round(pos, v):
    for stage, bands in FINALS_NPC_BANDS.items():
        if 0 <= pos < len(bands) and bands[pos][0] <= v <= bands[pos][1]:
            return stage
    return None


def _rounds(npc):
    return {npc_round(i, score) for i, score in enumerate(npc[:2]) if score is not None} - {None}


def finals_round_from_npc(npc):
    stages = _rounds(npc)
    return stages.pop() if len(stages) == 1 else None


def _simd_npc(img, x, dl=0, dr=5):
    text = ocr_line(img[128:168, max(0, x + dl):x + FINALS_NPC_W + dr]).replace(',', '').replace(' ', '')
    return int(text) if re.fullmatch(r'[0-9]{6}', text) and int(text) >= 250000 else None


def _simd_npc_revote(img, xs, npc):
    """Resolve 3 versus 5 in the first digit only if both visible rivals agree."""
    crops = ((0, 5), (3, 0), (6, 0), (-4, 10))
    samples = [[_simd_npc(img, x, *delta) for delta in crops] if x + FINALS_NPC_W <= img.shape[1] else []
               for x in xs[:2]]
    stages = Counter(npc_round(i, v) for i, row in enumerate(samples) for v in row if v is not None)
    if stages[1] == stages[2]:
        return npc
    stage = 1 if stages[1] > stages[2] else 2
    revised = []
    for i, row in enumerate(samples):
        accepted = Counter(v for v in row if v is not None and npc_round(i, v) == stage)
        if row and not accepted:
            return npc
        revised.append(accepted.most_common(1)[0][0] if accepted else None)
    return revised + npc[2:]


def read_finals_ranking(img):
    result = dict(my_rank_index=None, my_score=None, my_score_read=None, npc_scores=[], finals_round=None)
    player = _finals_player(img)
    if player is None:
        return result
    x, rank, nia = player
    right = x + FINALS_ME_W
    box = (x + 5, 128, right + FINALS_SCORE_OVERHANG, 168)
    font, _ = read_score(img, (x + 6, 128, box[2] - 1, 166))
    votes = [_ocr_int(img, box), font, digits.read_dddd(img, box)]
    value, support = vote_truncated(votes)
    note = None if support == 3 else f'三次读数 {votes}（放大 OCR / 字体 / ddddocr）'
    result.update(my_rank_index=rank, my_score=value if support >= 2 else None,
                  my_score_read=dict(method='vote', confidence=round(support / 3, 2), note=note))
    if nia:
        return dict(result, nia_final=True, npc_scores=[None])
    xs = [*FINALS_ME_LEFTS[:rank - 1], *(right + 2 + i * FINALS_NPC_W for i in range(3 - rank))]
    npc = [_simd_npc(img, start) if start + FINALS_NPC_W <= img.shape[1] else None for start in xs]
    if len(_rounds(npc)) == 2:
        npc = _simd_npc_revote(img, xs, npc)
    stage = finals_round_from_npc(npc)
    rivals = [v if v is not None and stage and npc_round(i, v) == stage else None for i, v in enumerate(npc)]
    return dict(result, finals_round=stage, npc_scores=rivals)


def _qualifier_player(strip):
    """One shared border estimate for score reading and the host's recovery crop."""
    x, y = RANK_STRIP[:2]
    border = None
    for limits in RANK_WHITE:
        white = cv2.inRange(strip[:14], *limits) != 0
        border = next(((x + start, y + row, w) for row, start, w in _runs(white) if 110 <= w <= 145), None)
        if border:
            break
    cyan = cv2.inRange(strip[15:45], (85, 150, 170), (105, 255, 255)) != 0
    _, left, length = max(_runs(cyan.mean(axis=0) >= .8), key=lambda run: run[2], default=(0, 0, 0))
    edge = x + left - 3
    if length >= RANK_CYAN_MIN_W and (border is None or abs(edge - border[0]) > RANK_CYAN_TOL):
        border = edge, y + 7, 123
    return border


def _score_rect(border):
    x, y, width = border
    return x + 4, y + 118, x + width - 4, y + 156


def qualifier_score_box(image):
    border = _qualifier_player(_hsv(image, RANK_STRIP))
    return _score_rect(border) if border else None


def _digits(img, box):
    return digits.read_number(img, box)


def read_ranking(img):
    if is_finals_strip(img):
        return read_finals_ranking(img)
    if not qualifier_marker(img):
        from .tower import read_tower_ranking

        tower = read_tower_ranking(img)
        if tower is not None:
            rank = tower['my_rank']
            rivals = [score for i, score in enumerate(tower['scores'], 1) if i != rank]
            return dict(my_rank_index=rank, my_score=tower['my_score'], my_score_read=None, npc_scores=rivals, tower=tower)
    strip = _hsv(img, RANK_STRIP)
    player = _qualifier_player(strip)
    green = cv2.inRange(strip[:40], (30, 80, 150), (45, 255, 255))
    rivals = []
    rank = 1 if player else None
    for _, start, width in _runs(green.any(axis=0)):
        x = RANK_STRIP[0] + start
        if width < 25 or player and player[0] <= x <= player[0] + player[2]:
            continue
        if player and x < player[0]:
            rank += 1
        rivals.append(_digits(img, (x - 2, 128, min(720, x + width + 34), 162)))
    score, detail = read_score(img, _score_rect(player)) if player else (None, None)
    return dict(my_rank_index=rank, my_score=score, my_score_read=detail, npc_scores=rivals)


def _result_score(img, listed, box):
    """Corroborate a listed total independently of its row's name and outcome."""
    left, top, right, bottom = box
    row = img[max(0, top - 6):bottom + 6, max(0, left - 6):right + 30]
    reread = re.sub(r'\D', '', _words(_enlarge(row)).partition('P')[0])
    number = digits.read_dddd(img, (max(0, left - 4), max(0, top - 4), right + 4, bottom + 4))
    sources = [listed or None, reread or None, str(number) if number is not None else None]
    score, count = vote_truncated([int(t) if t else None for t in sources])
    return (score if count >= 2 else None), sources


def read_retry(img):
    lines = [word.replace(' ', '') for word, _ in ocr(img[1050:1180, 10:250])]
    if not any('再挑戦' in word for word in lines):
        return None
    badge = ''.join(line for line in lines if '回' in line)
    quota = re.search(r'あと(\d+)回', badge)
    return dict(left=int(quota[1]) if quota else None, free='無料' in badge if badge else None)


@dataclass(frozen=True)
class _ResultWord:
    text: str
    box: tuple

    @property
    def y(self):
        return (self.box[1] + self.box[3]) // 2


def _result_lines(img):
    labels, names, scores, other = [], [], [], []
    for word, _, (x, y, end, bottom) in ocr_boxes(img[250:1080], scale=2):
        text = word.replace(' ', '')
        item = _ResultWord(text, (x, y + 250, end, bottom + 250))
        if x < 160:
            if text in ('突破', '敗退'):
                labels.append(item)
            else:
                other.append(item)
        if x >= 200:
            if re.fullmatch(r'\d[\d,.]*\s*(?:pt)?', text.strip(), re.I) and re.search(r'\d{2}', text):
                scores.append(item)
            elif not re.search(r'\d', text):
                names.append(item)
    cut, players, line = None, None, None
    for item in other:
        if '人' in item.text:
            count = re.search(r'\d+', item.text)
            players = int(count[0]) if count else None
            top, line = item.box[1], item.y
            cut = next((int(t.text) for t in reversed(other)
                        if t.text.isdecimal() and t.box[1] > top - 60 and t.box[3] <= top + 4), cut)
    return labels, names, scores, cut, players, line


def read_hif_result(img):
    title = re.search(r'第\s*(\d+)\s*回', _words(img[150:200, 40:240]))
    labels, names, scores, cut, players, line = _result_lines(img)
    edge = cv2.inRange(_hsv(img, (20, 0, 32, img.shape[0])), (0, 0, 225), (180, 40, 255))
    entries = []

    def add(y, verdict, value=None, votes=None):
        name = next((t.text for t in names if y - 50 <= t.y < y - 5), None)
        me = bool((edge[max(0, y - 50):y + 50] > 0).mean() >= .08)
        row = dict(name=name, me=me, score=value, passed=verdict.text == '突破' if verdict else None)
        entries.append((y, row, votes))

    for score in scores:
        center = score.y - 22
        verdict = next((t for t in labels if abs(t.y - center) <= 30), None)
        add(center, verdict, *_result_score(img, re.sub(r'\D', '', score.text), score.box))
    for label in labels:
        if all(abs(y - label.y) > 30 for y, _, _ in entries):
            add(label.y, label)
    entries.sort(key=lambda e: e[0])
    stage = int(title[1]) if title else {128: 1, 64: 2, 32: 3}.get(players)
    result = dict(exam_no=stage, rank=None, my_score=None, score=None, my_score_votes=None, passed=None,
                  passed_derived=False, rank_line=cut, participants=players, retry=read_retry(img),
                  entries=[row for _, row, _ in entries])
    for rank, (y, row, votes) in enumerate(entries, 1):
        if row['me']:
            result.update(score=row['score'], my_score=row['score'], my_score_votes=votes, passed=row['passed'])
            if abs(entries[0][0] - 332) <= 20:
                result['rank'] = rank
            if row['passed'] is None and line is not None:
                result.update(passed=y < line, passed_derived=True)
            break
    return result


# Calibrated heads-up display. The extra-turn pill augments the disk only
# while visible. Inventory and projected card points are separate readings.
BOX_TURNS = layout.box(layout.EXAM, 'ExamAuditionTurnView/txt/TurnValue')
BOX_HP = layout.box(layout.EXAM, 'GaugeRoot/Text/StaminaValue')
_ENERGY = layout.box(layout.EXAM, 'GaugeRoot/GenkiGauge/IconRoot/Icon/GenkiValue')
BOX_GENKI = (_ENERGY[0] - 20, _ENERGY[1], min(720, _ENERGY[2] + 10), _ENERGY[3])
BOX_PITEM_CHARGES = (683, 228, 715, 256)
BOX_ATTR = (105, 55, 230, 120)
BOX_MULT = (105, 82, 205, 120)
EXTRA_TEXT = (88, 112, 165, 162)
ATTRS = {'ボーカル': 'vocal', 'ダンス': 'dance', 'ビジュアル': 'visual'}
ATTR_TAILS = {'カル': 'vocal', 'ンス': 'dance', 'ュアル': 'visual'}


def _parse_attr(joined):
    attr = next((kind for table in (ATTRS, ATTR_TAILS) for word, kind in table.items() if word in joined), None)
    pct = re.search(r'(\d+)\s*%', joined) or re.search(r'(\d{3,5})\D{0,2}$', joined)
    return dict(attr=attr, multiplier_pct=int(pct[1]) if pct else None)


def _vote_multiplier(img, ocr_pct, cache, attr=None):
    number = cached(cache, 'num:mult', _crop(img, BOX_MULT), lambda: digits.read_percent_digits(img, BOX_MULT))
    votes = [ocr_pct, number]
    # A previously verified rate belongs to this exam's memory, not this
    # process. A conflicting crop must not seed a different exam or attribute.
    return (number if number and number == ocr_pct else None), votes


def _parse_breakthrough(texts):
    """Recover the missing slash only for an unambiguous 1:2 threshold."""
    match = re.search(r'(\d+)\s*/\s*(\d+)', texts)
    if match:
        return dict(rank_line=int(match[1]), participants=int(match[2]))
    candidates = set()
    if match := re.search(r'(\d{3,})\s*人', texts):
        value = match[1]
        for split in range(1, len(value)):
            line = int(value[:split])
            if value[split:] in (str(2 * line), '1' + str(2 * line)) and line:
                candidates.add(line)
    line = candidates.pop() if len(candidates) == 1 else None
    return dict(rank_line=line, participants=2 * line if line else None)


def _fields(img, finals, cache):
    regions = {'attr': _crop(img, BOX_ATTR)}
    if not finals:
        _, (x, y) = _match_white(img, 'hif_exam_breakthrough', TOP_STRIP)
        regions['break'] = img[max(0, y - 58):y + 2, max(0, x - 6):x + 80]
    fields = {}
    missing = []
    for field, region in regions.items():
        hit, value = cache.get(f'text:{field}', region) if cache is not None else (False, None)
        if hit:
            fields[field] = value
        else:
            missing.append((field, region, value))
    if missing:
        words = ocr_batch([crop for _, crop, _ in missing])
        for (key, _, thumb), text in zip(missing, words, strict=True):
            fields[key] = text
            if cache is not None:
                cache.put(f'text:{key}', thumb, text)
    return _parse_attr(fields['attr']) | _parse_breakthrough(fields.get('break', ''))


def read_extra_turns(img, cache=None):
    pill = _hsv(img, (100, 120, 146, 152))
    white = cv2.inRange(pill, (0, 0, 221), (180, 39, 255))
    blue = cv2.inRange(pill, (85, 120, 150), (125, 255, 255))
    if cv2.countNonZero(white) < .68 * white.size or cv2.countNonZero(blue) < .05 * blue.size:
        return 0
    crop = _crop(img, EXTRA_TEXT)

    def value():
        line = ''.join(t for t, _, _ in ocr_boxes(crop, scale=3))
        if extra := re.search(r'\+\s*([1-9])', line):
            return int(extra[1])
        count = digits.read_dddd(img, EXTRA_TEXT)
        return count if count in range(1, 10) else None

    return cached(cache, 'extra_turns_value', crop, value)


def _with_extra(base, extra):
    return None if base is None or extra is None else base + extra


def read_genki(img):
    """A left-side health-bar cap can add a spurious leading digit."""
    sure = digits.read_int(img, BOX_GENKI, align=True)
    if sure is not None:
        return sure
    wide = digits.read_number(img, BOX_GENKI, align=True)
    white = digits.read_white_digits(img, BOX_GENKI)
    if white is None or wide is not None and str(white).endswith(str(wide)):
        return wide
    return white


def read_hif_hud(img, *, fallback=False):
    read = digits.read_number if fallback else digits.read_int
    dial = read(img, BOX_TURNS, align=True)
    remaining = _with_extra(dial, read_extra_turns(img, EXAM_CACHE))
    return dict(remaining_turns=remaining, turn_dial=dial, hp=read(img, BOX_HP, align=True),
                genki=read_genki(img) if fallback else read(img, BOX_GENKI, align=True))


def _read_hif_exam(img, cache):
    from . import items, status

    def observe(key, box, reader):
        return cached(cache, key, _crop(img, box), lambda: reader(img))

    def number(key, box, align=True):
        return observe('num:' + key, box, lambda frame: digits.read_number(frame, box, align=align))

    finals = is_finals_strip(img)
    fields = _fields(img, finals, cache)
    marks = _letters(img)
    hand, unknown = read_hand(img, letters=marks, cache=cache)
    shifted = any(140 <= _crop(img, mark).mean() <= 210 for mark in marks)
    posture = observe('stance', stance.REGION, stance.read_stance)
    statuses = stance.merge_slot(status.read_status_column(img, cache=cache), posture)
    slots = items.read_drink_slots(img, cache=cache)
    visible = ('slot', 'asset', 'name', 'center', 'score', 'margin')
    drinks = [{k: row[k] for k in visible} if row['state'] == 'drink' else None for row in slots]
    remaining = _with_extra(number('turns', BOX_TURNS), read_extra_turns(img, cache))
    scores = observe('ranking', RANK_STRIP, read_ranking)
    result = dict(fields, remaining_turns=remaining, finals=finals, finals_round=None,
                  genki=observe('num:genki', BOX_GENKI, read_genki), hp=number('hp', BOX_HP),
                  deck_count=None, pitem_charges=number('pitem_charges', BOX_PITEM_CHARGES, False),
                  drinks=drinks, drink_slots=slots, pitems=items.read_pitems(img, cache=cache),
                  stance=posture, statuses=statuses, status=status.status_summary(statuses),
                  hand=hand, hand_layout='overlay' if shifted else hand_layout([_center(t) for t in marks]),
                  unrecognized_cards=unknown)
    result.update(scores)
    result['multiplier_pct'], result['multiplier_votes'] = _vote_multiplier(img, fields['multiplier_pct'], cache, fields['attr'])
    if finals and not result.get('nia_final') and result['finals_round'] is None and (remaining or 0) > 9:
        result['finals_round'] = 2
    return result


def read_hif_exam(img, *, cache=EXAM_CACHE):
    if cache is None:
        return _read_hif_exam(img, None)
    thumbnail = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return cached(cache, 'frame', thumbnail, lambda: _read_hif_exam(img, cache))
