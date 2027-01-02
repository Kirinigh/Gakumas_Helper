"""Inspect one shown Stage tile at a time. Never treat a green seal as a branch."""

from types import SimpleNamespace
from functools import lru_cache

import cv2

from .memory_scan import _unchanged, same_candidate
from ..loop.errors import ResumeBlocked
from ..vision.memory_panel import active_tab
from ..brain.memory_targets import compact, temporary_title
from ..vision.memory_result import busy, label, lines, read_page


@lru_cache(maxsize=1)
def _resolver():
    from agent.production.state.catalog import catalog
    from agent.route.chinai77_formation import MemoryBranches

    # Reuse the mapping whose left-to-right price levels agree in both catalogs.
    return MemoryBranches(SimpleNamespace(db=catalog()))


def resolve_levels(key, title, body):
    from agent.arena_winrate.catalog import ArenaCatalogError

    title = compact(title)
    if not title.endswith('+') or temporary_title(title):
        return None
    reader = _resolver()
    if key not in reader.mapping:
        return None
    number, branches = reader.mapping[key]
    data = reader.catalog
    try:
        if data.resolve_skill_card(title, upgraded=True) != number:
            return None
        printed = '\n'.join([title, *body])
        if not data.has_complete_skill_card_effect_view(number, printed):
            return None
        counts = data.resolve_effective_customizations_unconstrained(number, printed)
    except (ArenaCatalogError, ValueError, KeyError):
        return None
    if counts.keys() & reader.ambiguous or counts.keys() - branches.keys() or len(branches) > 3:
        return None
    return tuple(counts.get(k, 0) for k in branches) + (0,) * (3 - len(branches))


def _detail(frame, title):
    """An explicit close control and exact card name must belong to the same safe detail."""
    if busy(frame) or any(any(k in label(t) for k in ('購入', 'ジュエル', '有償', '消費します', '再生成', '次へ', '決定'))
                          for t in frame.texts):
        return None
    titles = [t for t in frame.texts if label(t) == title and t.conf >= .93]
    closes = [t for t in frame.texts if label(t) == '閉じる' and t.conf >= .93]
    if len(titles) != 1 or len(closes) != 1:
        return None
    x, y = closes[0].rect.center
    top = titles[0].rect.y2
    if not (180 <= x <= 540 and 530 < y < 1260 and y > top + 110):
        return None
    rows = [t for t in frame.texts if top < t.rect.center.y < closes[0].rect.y1]
    if not rows or any(t.conf < .90 for t in rows):
        return None
    return (x, y), tuple(lines(rows))


def _locate(panel, frame, page, rect):
    x, y, w, h = rect
    view = frame.img[page.top:page.bottom, 32:684]
    if len(view) > len(panel.image) or view.std() < 5:
        return None
    scores = cv2.matchTemplate(panel.image[:, 32:684], view, cv2.TM_CCOEFF_NORMED)[:, 0]
    offset = int(scores.argmax())
    if scores[offset] < .96 or any(s >= scores[offset] - .04 and abs(i-offset) > 6 for i, s in enumerate(scores)):
        return None
    if y < offset or y+h > offset + len(view):
        return None
    return x+w//2, page.top+y-offset+h//2


def _inspect(reader, panel, rect, name, key):
    rt = reader.rt
    for _ in range(8):
        reader._fresh('stage')
        point = _locate(panel, reader.frame, reader.page, rect)
        if point is not None:
            break
        if not reader._scroll('stage', False):
            return None
    else:
        return None

    def check_tile(x, y):
        frame = rt.screen.frame
        page = read_page(frame)
        if (not same_candidate(page, reader.page) or active_tab(frame, page) != 'stage'
                or (x, y) != _locate(panel, frame, page, rect)):
            raise ResumeBlocked('回忆定制：卡片或候选已经变化。')

    before = reader.frame
    with rt.device.check_plain_taps(check_tile):
        rt.device.tap(*point)
    previous = None
    for _ in range(9):
        rt.sleep(.18)
        frame = rt.screen.shot()
        detail = _detail(frame, name)
        if detail and detail == previous:
            break
        previous = detail
    else:
        raise ResumeBlocked(f'回忆定制：未核实「{name}」的独立详情，不重复点击。')

    def close(x, y):
        if (x, y) != detail[0] or _detail(rt.screen.frame, name) != detail:
            raise ResumeBlocked('回忆定制：详情已改变，未关闭。')

    with rt.device.check_plain_taps(close):
        rt.device.tap(*detail[0])
    reader._fresh('stage')
    if not _unchanged(before, reader.frame, reader.page):
        raise ResumeBlocked('回忆定制：关闭详情后未回到原候选。')
    return resolve_levels(key, name, detail[1])


def read_customizations(reader, panel, stage, locations, plan, book):
    wanted = set().union(*(s.matches for s in plan.slots if s.custom and (not s.side or s.side == plan.side)
                          and (not s.owner or s.owner == plan.config['idols'].get(plan.side))))
    ids = {name: key for (key, grade), name in book.cards.items() if grade == 1}
    # Work backwards from the bottom, so every subsequent card is above
    # the previous one. The original stitched grid remains the identity check.
    values = [None] * len(stage)
    for i in reversed(range(len(stage))):
        name = stage[i]
        if name in wanted and name in ids:
            values[i] = _inspect(reader, panel, locations[i], name, ids[name])
    return tuple(values)
