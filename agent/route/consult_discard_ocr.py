"""Read a single 720x1280 Hiro OCR frame. No fixed tap fallback."""

import unicodedata
from typing import NamedTuple
from itertools import pairwise

# Same confidence floor as the drink detail reader. Coordinates constrain the
# interpretation of a label, never supply a missing button.
_MIN_SCORE = .95
_DETAIL = 'Pドリンク詳細'
_CONFIRM = '廃棄確認'


class _Row(NamedTuple):
    text: str
    score: float
    left: int
    top: int
    right: int
    bottom: int

    @property
    def center(self):
        return (self.left + self.right) // 2, (self.top + self.bottom) // 2


def _text(value):
    return ''.join(unicodedata.normalize('NFKC', value).split()) if isinstance(value, str) else ''


def _read(rows):
    if not isinstance(rows, (list, tuple)):
        return []
    result = []
    for entry in rows:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            return []
        raw, score, box = entry
        text = _text(raw)
        if (not text or type(score) not in (int, float) or not 0 <= score <= 1
                or not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(v) is not int for v in box)):
            return []
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 720 and 0 <= y1 < y2 <= 1280):
            return []
        result.append(_Row(text, score, *box))
    return result


def _unique(rows, label):
    hits = [r for r in rows if r.text == label]
    if len(hits) != 1:
        return None
    row = hits[0]
    if row.score < _MIN_SCORE or row.bottom - row.top < 8 or row.bottom - row.top > 80 or row.right - row.left < 16:
        return None
    return row


def _heading(rows, label, band):
    heading = _unique(rows, label)
    if not heading or not 300 <= heading.center[1] <= 1040:
        return None
    if band is not None and not band[0] <= heading.center[1] <= band[1]:
        return None
    # Do not use a dimmed sheet under a reward, selection or confirmation modal.
    for row in rows:
        if row is heading:
            continue
        if any(s in row.text for s in ('ドリンク詳細', '確認', '報酬スキップ', '手持ちのドリンク', '受け取ったドリンク',
                                       '通信エラー', 'リタイア', '再挑戦')):
            return None
    return heading


def _join(rows, *, wrap):
    """OCR may split a coloured bottle name from its sentence. Overlap is ambiguous."""
    lines = []
    for r in sorted(rows, key=lambda item: item.center[1]):
        if r.score < _MIN_SCORE:
            return ''
        if not lines or r.center[1] - lines[-1][0].center[1] > 12:
            if lines and (not wrap or r.top < max(t.bottom for t in lines[-1]) - 3):
                return ''
            lines.append([])
        lines[-1].append(r)
    words = []
    for line in lines:
        line.sort(key=lambda item: item.left)
        if any(not -3 <= b.left - a.right <= 48 for a, b in pairwise(line)):
            return ''
        words.extend(r.text for r in line)
    return ''.join(words)


def detail_button(rows, name, *, band=None) -> tuple[int, int] | None:
    """The only allowed action on the detail sheet is beside the owned bottle."""
    name = _text(name)
    rows = _read(rows)
    title = _heading(rows, _DETAIL, band)
    button = _unique(rows, '捨てる')
    if not name or not title or not button:
        return None
    x, y = button.center
    if not (520 <= button.left < x < button.right <= 700 and button.bottom < 1080
            and 40 <= y - title.center[1] <= 165 and title.bottom < button.top):
        return None
    label = []
    for r in rows:
        if r is title or r is button:
            continue
        if r.text in ('はい', 'いいえ', '閉じる', '決定', 'OK', '残す') or '捨て' in r.text:
            return None
        if r.text in ('使う', 'キャンセル') and r.center[1] <= 1080:
            return None
        if abs(r.center[1] - y) <= 20 or r.top <= y <= r.bottom:
            if r.center[0] < 145 or r.right >= button.left or r.top <= title.bottom:
                return None
            label.append(r)
    if _join(label, wrap=False) != name:
        return None
    return button.center


def confirm_button(rows, name, *, band=None) -> tuple[int, int] | None:
    """Bind both answers and the entire discard question to the same bottle."""
    name = _text(name)
    rows = _read(rows)
    title = _heading(rows, _CONFIRM, band)
    yes, no = _unique(rows, 'はい'), _unique(rows, 'いいえ')
    if not name or not title or not yes or not no:
        return None
    if not (40 <= no.left < no.right < 360 < yes.left < yes.right <= 680
            and all(1080 <= r.center[1] <= 1240 and r.right - r.left <= 180 for r in (yes, no))
            and abs(yes.center[1] - no.center[1]) <= 16 and title.bottom < min(yes.top, no.top)):
        return None
    question = []
    for r in rows:
        if r is title or r is yes or r is no:
            continue
        # The detail sheet's 使う and this modal's はい may share a location.
        if r.text in ('使う', '捨てる', 'キャンセル', '閉じる', '決定', 'OK', '残す'):
            return None
        if r.bottom >= title.top:
            if r.top <= title.bottom or r.bottom >= min(yes.top, no.top):
                return None
            question.append(r)
    body = _join(question, wrap=True)
    if body not in {f'本当に{target}を捨てますか?' for target in (name, f'「{name}」', f'『{name}』')}:
        return None
    return yes.center
