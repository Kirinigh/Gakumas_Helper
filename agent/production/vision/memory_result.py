"""Read the generated-memory footer, its candidate selector and ticket quote.

Only an explicit ticket price and inventory on the same dialog are actionable.
The red あと…回可能 badge is neither a cost nor a ticket balance.
"""

import re
from dataclasses import dataclass

import cv2
import numpy as np

from agent.production.brain import farm
from agent.production.vision.textnorm import contains
from agent.production.brain.memory_targets import compact

_REMAINING = re.compile(r'あと(\d{1,2})回(?:再生成)?可能')
_CANDIDATE = re.compile(r'再生成(前|[1-9]\d?回目)')
_DANGER = re.compile(r'[ジシ][ュユ][エェ]ル|有償|無償|有料|課金|購入|ショップ|不足|足りません|販売|交換|無料|コイン|ダイヤ|'
                     r'補充|チャージ|ジェム|クレジット|ポイント|支払|または|もしくは|[¥￥]')
_PRICE = re.compile(r'(?:メモリー)?再生成チケット(?:を|×|:)?([1-9][0-9]?)枚(?:を)?(?:使用|消費)'
                    r'(?:しますか|します|して(?:メモリーを)?再生成しますか)?[?。]?')
_STOCK = re.compile(r'(?:所持(?:数|枚数)?|保有数):?([0-9]{1,6})枚?(?:[→⇒]([0-9]{1,6})枚?)?')
_STOCK_LABEL = re.compile(r'^(?:メモリー)?再生成チケット:?')
_BUTTON_PREFIX = '→>›»➡︎'


def busy(frame):
    return any(compact(row.text).upper().startswith(('CONNECTING', 'LOADING', 'NOWLOADING')) for row in frame.texts)


def label(row):
    return compact(row.text).lstrip(_BUTTON_PREFIX)


def _one(rows):
    found = list(rows)
    return found[0] if len(found) == 1 else None


def _button(rows, names, *, top=0):
    boxes = [row for row in rows if label(row) in names and row.rect.center.y > top]
    if len(boxes) == 1 and boxes[0].conf >= .85:
        return tuple(boxes[0].rect.center)


def _number(rows, pattern):
    hits = [(row, m) for row in rows if (m := pattern.fullmatch(label(row)))]
    if len(hits) == 1 and hits[0][0].conf >= .9:
        return int(hits[0][1][1])


def _lines(rows):
    groups = []
    for row in sorted(rows, key=lambda r: r.rect.center.y):
        if not groups or row.rect.center.y - groups[-1][0].rect.center.y > 13:
            groups.append([])
        groups[-1].append(row)
    for group in groups:
        yield sorted(group, key=lambda r: r.rect.x1)


def lines(rows):
    return [''.join(compact(r.text) for r in line) for line in _lines(rows)]


def ticket_stock(rows):
    candidates = [line for line in _lines(rows) if '再生成チケット' in ''.join(compact(r.text) for r in line)]
    if len(candidates) == 1 and all(r.conf >= .9 for r in candidates[0]):
        stock = _STOCK_LABEL.sub('', ''.join(compact(r.text) for r in candidates[0]))
        if (match := _STOCK.fullmatch(stock)) and match[2] is None:
            return int(match[1])


def cancel_point(frame):
    cancel = _button(frame.texts, ('キャンセル',), top=520)
    if (cancel and not busy(frame) and cancel[0] < 340
            and any('再生成' in label(r) and r.conf >= .85 and cancel[1] - 680 < r.rect.center.y < cancel[1] - 30
                    for r in frame.texts)):
        return cancel


def completion_point(frame, *, initial=False):
    """A reroll animation can pause on its own explicitly labelled TAP screen."""
    titles = ('メモリー生成完了',) if initial else ('メモリー再生成完了', 'メモリー生成完了')
    if (not frame.has_dialog and not busy(frame)
            and _one(r for r in frame.texts if label(r) in titles and r.conf >= .9 and 120 < r.rect.center.y < 480)
            and not any(_DANGER.search(label(r)) or label(r) == 'キャンセル' for r in frame.texts)):
        return _button(frame.texts, ('TAPで次へ', 'TAP'), top=820)


@dataclass(frozen=True)
class Quote:
    cost: int
    owned: int
    confirm: tuple[int, int]
    cancel: tuple[int, int]


def ticket_quote(frame):
    """Never use a generic OK, a jewel alternative, or a price inferred from history."""
    rows = frame.texts
    confirm = _button(rows, farm.CONFIRM_BUTTONS, top=520)
    cancel = _button(rows, ('キャンセル',), top=520)
    if (not confirm or not cancel or abs(confirm[1] - cancel[1]) > 35
            or not (cancel[0] < 340 and confirm[0] > 380)):
        return None
    buttons = [r for r in rows if abs(r.rect.center.y - cancel[1]) <= 35]
    if len(buttons) != 2 or min(r.conf for r in buttons) < .9:
        return None
    dialog_info = frame.dialog if frame.has_dialog else None
    if (busy(frame) or not dialog_info or dialog_info.get('danger') is not False
            or '再生成' not in compact(dialog_info.get('title', ''))):
        return None
    body = compact(dialog_info.get('body', ''))
    if _DANGER.search(''.join(lines(rows))) or _DANGER.search(body):
        return None
    dialog = [row for row in rows if cancel[1] - 680 <= row.rect.center.y < cancel[1] - 32]
    if any(row.conf < .90 for row in dialog):
        return None
    texts = lines(dialog)
    if not any('メモリー再生成' in s or 'メモリーを再生成' in s for s in texts):
        return None
    prices = [m for text in texts if (m := _PRICE.fullmatch(text))]
    stocks = [m for text in texts if (m := _STOCK.fullmatch(_STOCK_LABEL.sub('', text)))]
    if (len(prices) != 1 or len(stocks) != 1
            or sum(bool(re.search(r'[0-9]|使用|消費|所持|保有|チケット', s)) for s in texts) != 2):
        return None
    cost, owned = int(prices[0][1]), int(stocks[0][1])
    if owned < cost or stocks[0][2] is not None and int(stocks[0][2]) != owned - cost:
        return None
    # The local dialog reader and the full-frame OCR use different crops.
    # Either may miss a line. They may not disagree on a visible amount.
    if (any(int(m[1]) != cost for m in _PRICE.finditer(body))
            or any(int(m[1]) != owned or m[2] and int(m[2]) != owned - cost for m in _STOCK.finditer(body))):
        return None
    return Quote(cost, owned, confirm, cancel)


@dataclass(frozen=True)
class Page:
    identity: str
    produce: tuple[int, int]
    stage: tuple[int, int]
    forward: tuple[int, int]
    reroll: tuple[int, int] | None
    remaining: int | None
    index: int | None
    selector: tuple[int, int] | None
    top: int
    bottom: int


def resembles_result(rows):
    names = [label(r) for r in rows]
    return (('ステージ' in names and 'プロデュース' in names)
            or any(_CANDIDATE.fullmatch(s) or _REMAINING.fullmatch(s) for s in names)
            or '再生成' in names or 'メモリー生成完了' in names or 'メモリー再生成完了' in names
            or farm.is_detail_page(names))


def read_page(frame):
    """Require both tabs and a distinct Next, not a formation/qualifier detail."""
    rows = frame.texts
    words = [label(r) for r in rows]
    if (frame.has_dialog or busy(frame) or farm.has_confirm_button(words)
            or any(_DANGER.search(s) for s in words if '再生成' in s)
            or any(_DANGER.search(s) for s, r in zip(words, rows) if r.rect.center.y > 1080 and r.rect.center.x < 230)
            or any(contains(s, 'キャンセル') for s in words) or '本戦へ' in words):
        return None
    produce, stage = (_button(rows, (name,)) for name in ('プロデュース', 'ステージ'))
    forward = _button(rows, ('次へ',), top=930)
    if (not produce or not stage or not forward or abs(produce[1] - stage[1]) > 22
            or not 100 < produce[0] < 340 < stage[0] < 625 or not 200 < forward[0] < 530):
        return None
    reroll = _button(rows, ('再生成',), top=920)
    if ('再生成' in words and not reroll) or reroll and (reroll[0] >= 250 or abs(reroll[1] - forward[1]) > 50):
        return None
    selectors = [r for r in rows if _CANDIDATE.fullmatch(label(r))]
    if not (reroll or selectors or farm.is_detail_page(words)):
        return None
    index = selector = None
    if selectors:
        row = _one(selectors)
        if (row is None or row.conf < .9 or not 250 <= row.rect.center.x <= 470
                or not produce[1] + 100 < row.rect.center.y < forward[1] - 32):
            return None
        number = _CANDIDATE.fullmatch(label(row))[1]
        index = 0 if number == '前' else int(number[:-2])
        selector = tuple(row.rect.center)
    elif any(re.search(r'再生成(?:前|\d)', s) for s in words):
        return None  # A partial selector cannot represent the original.
    heading = [r for r in rows if 100 <= r.rect.x1 < 400 and produce[1] - 150 <= r.rect.center.y <= produce[1] - 42]
    identity = ''.join(lines(heading))
    if not identity or any(r.conf < .85 for r in heading):
        return None
    top = max(produce[1], stage[1]) + 34
    bottom = min(forward[1] - 56, selector[1] - 48 if selector else 1280)
    if bottom - top < 180:
        return None
    return Page(identity, produce, stage, forward, reroll, _number(rows, _REMAINING), index, selector, top, bottom)


def arrow_point(frame, page, direction):
    """Locate a visible chevron beside the index, not a fixed inferred button."""
    if page.selector is None or direction not in (-1, 1):
        return None
    x, y = page.selector
    left, right = sorted((x + direction * 72, x + direction * 205))
    crop = frame.img[y-31:y+42, left:right]
    if crop.size == 0:
        return None
    dark = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 145
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype('uint8'))
    targets = []
    for i in range(1, count):
        a, b, w, h, area = map(int, stats[i])
        if not (10 <= w <= 31 and 16 <= h <= 40 and .14 <= area / (w * h) <= .65):
            continue
        mask = labels[b:b+h, a:a+w] == i
        xs = [np.nonzero(band)[1] for band in np.array_split(mask, 3)]
        if all(len(band) for band in xs) and all(direction * (xs[1].mean() - band.mean()) > .21 * w for band in (xs[0], xs[2])):
            targets.append((left + a + w // 2, y - 31 + b + h // 2))
    return _one(targets)
