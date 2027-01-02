"""HIF ranking evidence for one exam session.

The row, total and gain refer to the same frame. A cached scene can supply
a hint but cannot transfer another attempt's score or retry permission.
"""

import re
from itertools import pairwise

from agent.production.vision import ocr, pages

from . import finals
from ..hif_result import HIF_FINAL_OUTCOMES

_RANKING_TOTAL = re.compile(r'\d{1,3}(?:[,、，.]\d{3})+')
_RANKING_SCORE_PAIR = re.compile(rf'{_RANKING_TOTAL.pattern}[+＋](?:{_RANKING_TOTAL.pattern}|\d{{1,7}})')


def _merge_split_result_gains(boxes):
    # Two bare numbers in the score column can be sorted in the wrong order
    # or counted as two entries. Pair only immediate neighbors on the same row.
    scores = [(index, text, box) for index, (text, box) in enumerate(boxes)
              if 200 <= box[0] <= 420 and _RANKING_TOTAL.fullmatch(text)]
    merged, consumed = {}, set()
    for index, text, left in sorted(scores, key=lambda row: row[2][0]):
        neighbors = [(other, gain, right) for other, gain, right in scores
                     if right[2] > left[2] and -25 <= right[0] - left[2] <= 30
                     and abs(right[1] + right[3] - left[1] - left[3]) <= 30]
        if index in consumed or len(neighbors) != 1:
            continue
        other, gain, right = neighbors[0]
        if other not in consumed:
            bounds = left[0], min(left[1], right[1]), right[2], max(left[3], right[3])
            merged[index] = (f'{text}+{gain}', bounds)
            consumed.add(other)
    return [merged.get(index, row) for index, row in enumerate(boxes) if index not in consumed]


def _player_row(bounds, centers):
    if bounds[0] > 420:
        return next((y for y in centers if abs((bounds[1] + bounds[3]) // 2 - y) <= 40), None)


def _player_rows(boxes, centers):
    return {y for text, bounds in boxes if text.startswith('ログ')
            and (y := _player_row(bounds, centers)) is not None}


def _player_fragments(boxes, player_rows):
    if len(player_rows) != 1:
        return []
    y, = player_rows
    return [row for row in boxes if 200 <= row[1][0] <= 570
            and abs((row[1][1] + row[1][3]) // 2 - y) <= 36 and re.match(r'^[+＋]?\d', row[0])]


def _truncated_player_gain(image, boxes, player_rows, gain):
    # Two agreeing reads of the *same clipped rectangle* are not independent.
    # A separate digit beyond a total+gain pair warrants a wider read of this
    # row. A short gain alone does not, even when an opponent's row is split.
    if gain is None:
        return False
    fragments = _player_fragments(boxes, player_rows)
    for text, box in fragments:
        if _RANKING_SCORE_PAIR.fullmatch(text):
            digits = re.sub(r'\D', '', re.split('[+＋]', text)[1])
            if int(digits) == gain and (pages.gain_right(image, box) > box[2] + 6 or
                                        any(right[0] >= box[2] and tail.isdecimal() for tail, right in fragments)):
                return True
    return False


def _read_missing_final_row(image, boxes, player_rows):
    fragments = _player_fragments(boxes, player_rows)
    if not fragments:
        return None
    left = min(box[0] for _, box in fragments)
    top = min(box[1] for _, box in fragments)
    right = max(box[2] for _, box in fragments)
    bottom = max(box[3] for _, box in fragments)
    right = pages.gain_right(image, (left, top, right, bottom))
    # Keep Hiro's own rank-row and score vote. Only reread the row whose
    # total and gain were fragmented in the original whole-frame OCR.
    candidates = {text.replace(' ', '') for text, _ in
                  ocr.ocr(image[top - 4:bottom + 4, left - 4:right + 4], scale=3)}
    scores = [text for text in candidates if _RANKING_SCORE_PAIR.fullmatch(text)]
    if len(scores) != 1:
        return None
    return [row for row in boxes if row not in fragments] + [(scores[0], (left, top, right, bottom))]


def _reread_split_gain(image, boxes, players, total):
    # A blurred confirmation overlay can hide the plus from the color-based
    # cut. Only use an explicit +gain next to the same verified total.
    fragments = _player_fragments(boxes, players)
    if len(fragments) != 2:
        return None
    (score, _), (gain, bounds) = sorted(fragments, key=lambda row: row[1][0])
    if (not _RANKING_TOTAL.fullmatch(score) or int(re.sub(r'\D', '', score)) != total
            or not gain.startswith(('+', '＋')) or not _RANKING_TOTAL.fullmatch(gain[1:])):
        return None
    left, top, right, bottom = bounds
    crop = image[top - 4:bottom + 4, left - 4:right + 4]
    values = [int(re.sub(r'\D', '', text)) for raw, _ in ocr.ocr(crop, scale=3)
              if _RANKING_TOTAL.fullmatch(text := raw.replace(' ', '').lstrip('+＋'))]
    expected = int(re.sub(r'\D', '', gain))
    return expected if values == [expected] else None


def read_ranking_page(image, boxes):
    """Resolve the player and score fragments only for this observation."""
    players = _player_rows(boxes, pages.RESULT_ROW_Y)
    # The base reader assigns the first ログ to the player. Let it see only
    # a uniquely located right-hand control, even if OCR repeated that box.
    boxes = [(text, bounds) for text, bounds in boxes if not text.startswith('ログ')
             or (len(players) == 1 and _player_row(bounds, players) is not None)]
    if len(players) == 1 and not any('ラウンド' in text and '結果' in text for text, _ in boxes):
        boxes = _merge_split_result_gains(boxes)
    result = pages.read_finals_ranking_page(image, boxes)
    if result.get('kind') != 'final':
        return result
    gain = result.get('round_score')
    clipped = _truncated_player_gain(image, boxes, players, gain)
    if result.get('score') is None or clipped:
        if reread := _read_missing_final_row(image, boxes, players):
            restored = pages.read_finals_ranking_page(image, reread)
            expanded = restored.get('round_score')
            if (restored.get('score') is not None and expanded is not None
                    and (not clipped or (restored.get('rank') == result.get('rank')
                         and result.get('score') in (None, restored['score'])
                         and expanded != gain and str(expanded).startswith(str(gain))))):
                return restored
    if clipped:
        # The total may still be readable, but a prefix cannot close a
        # round or be used as the gain in a retry decision.
        return finals.with_player_gain(result, None)
    if gain is None and result.get('score') is not None:
        reread = _reread_split_gain(image, boxes, players, result['score'])
        if reread is not None:
            return finals.with_player_gain(result, reread)
    return result


def ranking_heading(boxes):
    word, y_range = '現在順位', (100, 300)
    hit = pages._has(boxes, word, y_range)
    if hit is not None:
        return hit
    # Pre-exam standings place the heading, NEXT row and tap prompt in that order.
    # All three can be read even when the whole heading falls outside the default title band.
    tip = next((b for t, b in boxes if 'タップして' in t and (b[1] + b[3]) // 2 > 900), None)
    if tip:
        for text, bounds in boxes:
            if text == word and pages._has(boxes, 'NEXT', (bounds[3], tip[1])) is not None:
                return bounds
    # Only a result heading and the player's log in a result row identify this layout.
    if not any(b[1] < 160 and (t in HIF_FINAL_OUTCOMES or ('ラウンド' in t and '結果' in t)) for t, b in boxes):
        return None
    if len(_player_rows(boxes, pages.RESULT_ROW_Y)) != 1:
        return None
    labels = sorted(((t, b) for t, b in boxes if t in word and b[2] <= 200
                     and y_range[0] <= (b[1] + b[3]) // 2 <= y_range[1]), key=lambda part: part[1][0])
    for (prefix, left), (suffix, right) in pairwise(labels):
        # As in split score boxes, neighboring OCR rectangles may overlap.
        if (prefix + suffix == word and right[1] <= (left[1] + left[3]) // 2 <= right[3]
                and left[0] < right[0] and left[2] < right[2] and right[0] - left[2] <= left[3] - left[1]):
            return left[0], min(left[1], right[1]), right[2], max(left[3], right[3])
    return None


class HifRanking:
    """Decorate only the classifier owned by this HIF run.

    A previous task can have cached either a hit or a miss on an unchanged
    frame. Recheck the heading without modifying the shared page cache.
    """

    def __init__(self, classify):
        self.classify = classify if classify is not None else self._page_only
        self._frame = self._fields = None

    @staticmethod
    def _page_only(image):
        from agent.production.vision.classify import UNKNOWN, PageHit

        result = pages.classify_page(image)
        if result is None:
            return UNKNOWN
        name, fields = result
        return PageHit(name, 'page_ocr', fields=fields)

    def __call__(self, image):
        from agent.production.vision.classify import UNKNOWN, PageHit

        hit = self.classify(image)
        # Only the page OCR pass and its fallbacks can lose a heading here.
        # Explicit scenes, including confirmation overlays, keep precedence.
        source = getattr(hit, 'source', None)
        if image is not None and (
                (hit.name == 'HIF_FINALS_RANKING' and source == 'page_ocr')
                or (hit.name in ('unknown', 'commu', 'IDLE') and source in ('none', 'template'))):
            boxes = pages._texts(image)
            if ranking_heading(boxes) is not None:
                hit = PageHit('HIF_FINALS_RANKING', 'page_ocr', fields=read_ranking_page(image, boxes))
            elif hit.name == 'HIF_FINALS_RANKING':
                # Do not hand a previous task's score or retry target to this run.
                hit = UNKNOWN
        self._frame = image
        self._fields = hit.fields if hit.name == 'HIF_FINALS_RANKING' else None
        return hit

    def page(self, image):
        # The finish loop records and considers retry on the very same image.
        if image is not self._frame:
            self(image)
        return self._fields
