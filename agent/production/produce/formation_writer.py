"""Write only missing preset slots, using the caller's Maa session and current screen reads.

Behavior, coordinates, timing and numeric OCR corrections adapted from
matto49/hiro-gakumas-hero df0d2ae9 produce/formation_writer.py
(AGPL-3.0-or-later, including kotones-auto-assistant portions under GPL-3.0).
"""

import re
import json
import logging
from time import monotonic
from difflib import SequenceMatcher
from contextlib import contextmanager
from collections import Counter, deque, defaultdict
from contextvars import ContextVar
from dataclasses import dataclass
from collections.abc import Callable

from agent.production.runtime.loop import _pass_through
from agent.production.devices.active import sleep as _sleep

logger = logging.getLogger(__name__)
SEARCH_PROGRESS_S = 10.
LIST_SWIPE = (360, 960, 360, 685)
LIST_SWIPE_DURATION, LIST_SWIPE_HOLD, LIST_SETTLE = .3, .3, 1.2
LIST_TOP_SWIPES = LIST_MAX_SCREENS = 20
LIST_DETAIL_RECOVER_MAX = 2
SUPPORT_DETAIL_BACK = (300, 1212)
SETTLE_READS, SETTLE_GAP_S = 12, .5
BLANK_SAME_READS = 3
VERIFY_REREADS = 6
SLOT_OPEN_TRIES = SLOT_OPEN_TRANSIT_WAITS = 3
STEP3_SLOTS = ((152, 770), (478, 770), (152, 901), (478, 901))
PICKER_OPEN_TRIES, CANCEL_TRIES = 8, 3
PICKER_DECIDE = (497, 1157)
SHIFT_FWD, SHIFT_BACK, SEARCH_ROWS = 30, 6, 8
CORE_EXTRA_READS, NEAR_MAX_DIFF, ABILITY_SIMILAR = 8, 2, .85


class FormationWriteError(RuntimeError):
    """A menu action or its readback failed. The opening cannot continue."""


@dataclass
class Device:
    shoot: Callable
    click: Callable
    swipe: Callable
    ocr: Callable | None = None
    sleep: Callable = _sleep
    calib: Callable | None = None
    type_text: Callable | None = None
    backspace: Callable | None = None

    def snap(self, img, tag):
        if self.calib and img is not None:
            try:
                self.calib(img, tag)
            except Exception:
                logger.debug('编成诊断帧未保存', exc_info=True)


def _card_label(card, fallback):
    name = card.get('name')
    if not isinstance(name, str) or not name or name in (card.get('card_id'), card.get('support_card_id')):
        return fallback
    return fallback if re.fullmatch(r'[ps]_card-[\w-]+|(?:act|men|acc)-\d+_\d+', name) else f'「{name}」'


def fix_plan(current, want):
    """Keep each requested copy once. Prefer replacing a known surplus over an unread slot."""
    missing, surplus, blank = list(want), [], []
    for index, key in enumerate(current):
        if key is None:
            blank.append(index)
        elif key in missing:
            missing.remove(key)
        else:
            surplus.append(index)
    replace = surplus + blank
    if len(missing) > len(replace):
        raise FormationWriteError(f'编成格子不够放方案的卡：缺 {missing}，可换的格子 {replace}')
    return list(zip(replace, missing))


def settle_reads(read, cards, *, tries, gap, sleep, blank_same=BLANK_SAME_READS):
    """Require a longer stable run for empty presets, which also appear mid-animation."""
    last, previous, count = None, None, 0
    for i in range(tries):
        if i:
            sleep(gap)
        last = read()
        keys = cards(last) if last is not None else None
        count = count + 1 if keys == previous else 0
        if keys is not None and count >= (1 if any(keys) else blank_same):
            break
        previous = keys
    return last


def _support_ids(cards):
    return [c.get('support_card_id') for c in cards]


def _settled_step2(dev, read_formation, view='step2'):
    def page():
        result = read_formation(dev.shoot())
        return result if result and result.get('view') == view else None

    return settle_reads(page, lambda p: _support_ids(p['slots']), tries=SETTLE_READS, gap=SETTLE_GAP_S, sleep=dev.sleep)


def _tap(dev, point):
    from agent.production.produce.ops import dispatch

    dispatch(dev.click, point)


def _wait(dev, reader, accept=lambda _: True, *, tries=6, gap=.5):
    for _ in range(tries):
        image = dev.shoot()
        result = reader(image)
        if result is not None and accept(result):
            return image, result
        dev.sleep(gap)
    return image, None


def _wait_for_preset(dev, read_formation, view):
    return _wait(dev, read_formation, lambda page: page.get('view') == view, tries=12, gap=.4)


def _open_support_list(dev, center, read_formation, read_list, view):
    # A delayed transition cannot justify a second tap into the list.
    for _ in range(SLOT_OPEN_TRIES):
        _tap(dev, center)
        for _ in range(SLOT_OPEN_TRANSIT_WAITS + 1):
            image, listed = _wait(dev, read_list)
            if listed is not None:
                return
            page = read_formation(image)
            if page is not None:
                if page.get('view') != view:
                    return
                break
        else:
            return


def _list_to_top(dev, read_list):
    image, page = _wait(dev, read_list)
    if page is None:
        dev.snap(image, 'support-list-not-open')
        raise FormationWriteError('没打开支援卡选择列表')
    for _ in range(3):
        if (page.get('page') or 1) <= 1:
            break
        _tap(dev, page['controls']['prev'])
        dev.sleep(1.5)
        page = read_list(dev.shoot()) or page
    x1, y1, x2, y2 = LIST_SWIPE
    for _ in range(LIST_TOP_SWIPES):
        previous = _support_ids(page.get('cards') or ())
        dev.swipe(x2, y2, x1, y1, LIST_SWIPE_DURATION, LIST_SWIPE_HOLD)
        dev.sleep(.8)
        page = read_list(dev.shoot()) or page
        if previous == _support_ids(page.get('cards') or ()):
            break
    return read_list(dev.shoot()) or page


def support_detail_open(dev, img):
    if dev.ocr is None or img is None:
        return False
    text = '\n'.join(row[0] for row in dev.ocr(img))
    return '上限解放' in text and any(s in text for s in ('強化', 'サポートアビリティ', 'サポートイベント'))


def find_support_tile(cards, target):
    for tile in cards:
        if not tile.get('partial') and tile.get('center') and tile.get('support_card_id') == target:
            return tile
    return None


def locate_support(dev, target, *, read_list, label='目标支援卡'):
    start = _list_to_top(dev, read_list)
    controls, pages = start['controls'], start.get('pages') or 1
    recoveries = 0
    for number in range(1, pages + 1):
        if number > 1:
            _tap(dev, controls['next'])
            dev.sleep(1.8)
        previous, progress = None, monotonic()
        for screen in range(1, LIST_MAX_SCREENS + 1):
            if (now := monotonic()) >= progress:
                logger.info('支援卡选择：在第 %d/%d 页第 %d 屏寻找%s', number, pages, screen, label)
                progress = now + SEARCH_PROGRESS_S
            image = dev.shoot()
            page = read_list(image)
            if page is None and recoveries < LIST_DETAIL_RECOVER_MAX and support_detail_open(dev, image):
                recoveries += 1
                dev.snap(image, f'support-detail-longpress-{recoveries}')
                _tap(dev, SUPPORT_DETAIL_BACK)
                image, page = _wait(dev, read_list)
                previous = None
            if page is None:
                dev.snap(image, 'support-list-gone')
                raise FormationWriteError('支援卡选择列表中途消失')
            cards = page['cards']
            if match := find_support_tile(cards, target):
                return match, controls
            visible = _support_ids(cards)
            if previous == visible:
                break
            previous = visible
            dev.swipe(*LIST_SWIPE, LIST_SWIPE_DURATION, LIST_SWIPE_HOLD)
            dev.sleep(LIST_SETTLE)
    _tap(dev, controls['cancel'])
    dev.sleep(1.)
    raise FormationWriteError(f'支援卡选择列表里没找到 {target}（库存里没有，或认不出）')


def pick_support(dev, target, *, read_list, label='目标支援卡', attr=None, filter_saved=None):
    from agent.production.produce import card_search_filter as filters

    if filters.enabled('support'):
        _, page = _wait(dev, read_list, lambda p: p.get('controls'))
        if page is None:
            filters.skip_support(target, '没确认支援卡选择列表')
        else:
            try:
                filters.apply_support(dev, page['controls'], target, attr, saved=filter_saved)
            except filters.SearchFilterError as exc:
                raise FormationWriteError(f'支援卡筛选时停下：{exc}') from exc

    tile, buttons = locate_support(dev, target, read_list=read_list, label=label)
    _tap(dev, tile['center'])
    dev.sleep(.8)
    image = dev.shoot()
    after = read_list(image)
    if after is None:
        # Some presets close immediately. Only a successful slot readback counts as a write.
        dev.snap(image, f'support-picked-closed-{target}')
        return
    selected = find_support_tile(after.get('cards') or (), target)
    if not selected or not selected.get('selected'):
        dev.snap(image, f'support-pick-unconfirmed-{target}')
        _tap(dev, buttons['cancel'])
        raise FormationWriteError(f'点了 {target} 但列表里没显示为选中')
    dev.snap(image, f'support-picked-{target}')
    _tap(dev, buttons['decide'])
    dev.sleep(1.5)


def _restore_search_filter(dev, center, before, *, read_formation, read_list, view):
    from agent.production.produce import card_search_filter as filters

    _open_support_list(dev, center, read_formation, read_list, view)
    image, page = _wait(dev, read_list, lambda p: p.get('controls'))
    if page is None:
        if (read_formation(image) or {}).get('view') == view:
            filters.skip_restore('点开支援卡格没打开选择列表')
            return
        dev.snap(image, 'support-filter-restore-lost')
        raise FormationWriteError('改回支援卡筛选时既不在选择列表也不在编成页')
    try:
        filters.restore_support(dev, page['controls'], before)
    except filters.SearchFilterError as exc:
        raise FormationWriteError(f'改回支援卡筛选时停下：{exc}') from exc
    image, page = _wait(dev, read_list, lambda p: (p.get('controls') or {}).get('cancel'))
    if page is None:
        dev.snap(image, 'support-filter-restore-no-list')
        raise FormationWriteError('改回支援卡筛选后没回到选择列表')
    _tap(dev, page['controls']['cancel'])
    image, page = _wait_for_preset(dev, read_formation, view)
    if page is None:
        dev.snap(image, 'support-filter-restore-no-page')
        raise FormationWriteError('改回支援卡筛选后按キャンセル没回到编成页')


def _support_receipt(dev, read_formation, view, slot, target):
    image, page = _wait_for_preset(dev, read_formation, view)
    if page is None:
        raise FormationWriteError('決定后没回到第 2 步' if view == 'step2' else '決定后没回到支援卡编成页')
    for attempt in range(VERIFY_REREADS + 1):
        if attempt:
            dev.sleep(SETTLE_GAP_S)
            image = dev.shoot()
            fresh = read_formation(image)
            if (fresh or {}).get('view') != view:
                continue
            page = fresh
        got = page['slots'][slot].get('support_card_id')
        if got == target:
            return page
    dev.snap(image, f'support-verify-fail-{slot}')
    raise FormationWriteError(f'支援卡第 {slot + 1} 格改完是 {got}，不是 {target}')


def fix_support(dev, plan, *, read_formation, read_list, view='step2'):
    own = (plan.get('support') or {}).get('own') or []
    if not own:
        return []
    page = _settled_step2(dev, read_formation, view)
    if page is None:
        raise FormationWriteError('不在第 2 步支援卡页面' if view == 'step2' else '不在支援卡编成页')
    current = _support_ids(page['slots'])
    cards = {item['support_card_id']: item for item in own}
    saved, changes = {}, []
    try:
        for slot, target in fix_plan(current, _support_ids(own)):
            label = _card_label(cards[target], '目标支援卡')
            _open_support_list(dev, page['slots'][slot]['center'], read_formation, read_list, view)
            pick_support(dev, target, read_list=read_list, label=label, attr=cards[target].get('attr'), filter_saved=saved)
            page = _support_receipt(dev, read_formation, view, slot, target)
            changes.append({'slot': slot, 'from': current[slot], 'to': target})
            logger.info('支援卡第 %d 格：已写入%s，回读核对通过', slot + 1, label)
    except FormationWriteError:
        if saved:
            from agent.production.produce import card_search_filter

            card_search_filter.skip_restore('写编成中途停下')
        raise
    if saved:
        center = page['slots'][changes[-1]['slot']]['center']
        _restore_search_filter(dev, center, saved, read_formation=read_formation, read_list=read_list, view=view)
    return changes


_banner = ContextVar('formation_memory_banner', default=False)
_BADGE = re.compile(r'H\s*[.．・]\s*[I1l|ｌＩ１]\s*[.．・]\s*F')
_NUMBER_NOISE = re.compile(r'(?:(?<=[\d+])|(?<=\d\.))[OoI〇l|]|[OoI〇l|](?=\d|%|\.\d)')
_FIX = str.maketrans('OoI〇l|', '001011')


@contextmanager
def match_memory_banners():
    """The HIF advisor sees the badge twice across two OCR columns. Keep the persisted key intact."""
    token = _banner.set(True)
    try:
        yield
    finally:
        _banner.reset(token)


def memory_key(e):
    from agent.production.produce.memory_picker import entry_key

    return entry_key(e)


def _parts(key):
    try:
        parts = json.loads(key)
    except (TypeError, ValueError):
        return []
    return parts if isinstance(parts, list) else []


def _core(key):
    parts = _parts(key)
    return parts[:3] if len(parts) >= 3 else None


def _core_match(got, want):
    if not got or not want or got[0] is None or got[0] != want[0] or got[1] != want[1]:
        return False
    return got[2] == want[2] or None in (got[2], want[2])


def _core_exact(got, want):
    return bool(got and want and None not in got[:3] and tuple(got[:3]) == tuple(want[:3]))


def _abilities_text(key):
    parts = _parts(key)
    values = (parts[7] or ()) if len(parts) > 7 else ()
    text = ''.join((a.get('text') or '') if isinstance(a, dict) else str(a) for a in values)
    if _banner.get():
        return re.sub(r'H\.I\.F[A-Za-z0-9]*(?=H\.I\.F専用重複発動不可)', '', text)
    return text


def _numbers(text):
    fixed = _NUMBER_NOISE.sub(lambda m: m[0].translate(_FIX), _BADGE.sub('HIF', text))
    return re.findall(r'\d+(?:\.\d+)?', fixed)


def _same_numbers(a, b):
    return Counter(_numbers(a)) == Counter(_numbers(b))


def rival_gap(got_key, want_key, rivals):
    from agent.production.produce.memory_sig import _diff, ability_numbers

    got, expected = _parts(got_key), _parts(want_key)
    if rivals is None or min(len(got), len(expected)) < 8:
        return None
    observed = Counter(ability_numbers(got[7]))
    distance = _diff(observed, Counter(ability_numbers(expected[7])))
    return distance, min((_diff(observed, Counter(nums)) for nums in rivals), default=None)


def closer_than_rivals(got_key, want_key, rivals):
    gap = rival_gap(got_key, want_key, rivals)
    return gap is not None and (gap[1] is None or (gap[0] <= NEAR_MAX_DIFF and gap[0] < gap[1]))


def rival_at_least_as_close(got_key, want_key, rivals):
    gap = rival_gap(got_key, want_key, rivals)
    return gap is not None and gap[1] is not None and gap[1] <= gap[0]


def _select(picker, cell, i):
    from agent.production.produce.memory_picker import cell_selected

    for attempt in range(2):
        if attempt:
            picker.sleep(.5)
        changed, image = picker.select_checked(cell)
        if changed or not cell.get('rect') or cell_selected(image, cell):
            return True
    logger.info('回忆位置 %d 未能确认选框，跳过该格', i)
    return False


class _Grid:
    """Open only requested cells in the picker's absolute row order. Never infer a row from swipe distance."""

    def __init__(self, picker):
        from agent.production.produce.memory_picker import COL_X

        self.picker = picker
        self.cols = len(COL_X)
        self.seen = set()
        self.last_row = -1
        self.reads = 0
        self.remaining = None
        self._rows = self._current = None
        self._notice = 0.

    @property
    def exhausted(self):
        return self._rows is not None and self._current is None

    def _through(self, start, stop):
        """Keep the live row iterator on the same screen between search phases."""
        from agent.production.produce.memory_picker import iter_rows

        if self._current is None or start < self._current[0]:
            self._rows = iter(iter_rows(self.picker))
            self._current = next(self._rows, None)
        while self._current is not None:
            row, cells = self._current
            self.last_row = max(self.last_row, row)
            if row >= start:
                yield row, cells
            # Advancing past the last requested row could scroll away from
            # another cell on this very row, forcing a needless trip to the top.
            if stop is not None and row >= stop:
                return
            self._current = next(self._rows, None)

    def scan(self, indices=None):
        if indices is not None:
            indices = {index for index in indices if index >= 0} - self.seen
            if not indices:
                return
        start = min(indices) // self.cols if indices else 0
        stop = max(indices) // self.cols if indices else None
        if self.exhausted and start > self.last_row and getattr(self.picker, 'iter_end', None) == 'bottom':
            return
        for row, cells in self._through(start, stop):
            for cell in sorted(cells, key=lambda c: c['col']):
                pos = row * self.cols + cell['col']
                if pos in self.seen or (indices is not None and pos not in indices):
                    continue
                if self.remaining is not None:
                    if not self.remaining:
                        return
                    self.remaining -= 1
                if monotonic() >= self._notice:
                    logger.info('回忆选择：正在核对第 %d 行第 %d 列，已读 %d 份候选', row + 1, cell['col'] + 1, self.reads)
                    self._notice = monotonic() + SEARCH_PROGRESS_S
                if _select(self.picker, cell, pos):
                    self.seen.add(pos)
                    self.reads += 1
                    yield pos, self.picker.read_selected()
            if monotonic() >= self._notice:
                logger.info('回忆选择：已翻到第 %d 行，已读 %d 份候选', row + 1, self.reads)
                self._notice = monotonic() + SEARCH_PROGRESS_S

    def revisit(self, position):
        self.seen.discard(position)
        return next(self.scan([position]), None)

    def confirm(self, decide):
        _tap(self.picker, decide)
        self.picker.sleep(1.5)


def _similar(a, b):
    return 1. if a == b else SequenceMatcher(None, a, b).ratio()


def _snap_near(picker, pos, i):
    if callable(getattr(picker, 'snap', None)):
        try:
            picker.snap(picker.shoot(), f'near-pos{pos:03d}-at{i:03d}')
        except _pass_through():
            raise
        except Exception:
            logger.debug('近似回忆诊断帧未保存', exc_info=True)


def _same_copy_hint(key, other):
    """Allow minor OCR noise to suggest a location, not to approve the selection."""
    from .memory_sig import ability_numbers, screen_distance

    if key == other:
        return True
    old, new = _parts(key), _parts(other)
    if min(len(old), len(new)) < 8 or not old[7] or not new[7]:
        return False
    return (_similar(_abilities_text(key), _abilities_text(other)) >= ABILITY_SIMILAR
            and screen_distance(new[7], ability_numbers(old[7])) is not None)


def _find_memory(grid, target, pos, group, offsets, anchors, decide):
    from .memory_positions import Displacement

    key = target['key']
    core, abilities = _core(key), _abilities_text(key)
    locations = offsets.get('positions')
    # Old whole-list captures have no known ordering. Never lend their
    # offsets to a filtered view or another ordering of the same collection.
    if group:
        shift = (offsets.get('slice') or {}).get(group)
    else:
        shift = offsets.get('d') if anchors is not None or locations is None else None
    alignment = Displacement(anchors)
    siblings = str(target.get('vs_same_card') or '').startswith('同卡另一份')
    rivals = target.get('rivals')
    exact, near = [], []

    def accept(index, *, strong=True):
        grid.confirm(decide)
        if locations is None or (not group and anchors is not None and strong):
            offsets['d'] = index - pos
        if strong and group:
            offsets.setdefault('slice', {})[group] = index - pos
        return True

    def scan(indices, *, projected=False):
        for index, item in grid.scan(indices):
            observed = memory_key(item)
            candidate = _core(observed)
            if observed == key or (target.get('core_unique') and _core_exact(candidate, core)):
                return index
            # A different copy of the same card can also be a landmark.
            # Its presence must not crowd the actual target out of the
            # existing short same-card fallback search.
            alignment.observe(index, item)
            if not _core_match(candidate, core):
                continue
            text = _abilities_text(observed)
            similarity = _similar(text, abilities)
            # An extra probe cannot nominate a fallback by card identity alone.
            outside = projected and not pos - SHIFT_BACK <= index <= pos + SHIFT_FWD
            if not outside and _core_exact(candidate, core):
                exact.append((index, similarity))
                if grid.remaining is None:
                    grid.remaining = CORE_EXTRA_READS
            if similarity < ABILITY_SIMILAR:
                continue
            if not siblings or _same_numbers(text, abilities) or closer_than_rivals(observed, key, rivals):
                return index
            if (target.get('slice') and shift is not None and index == pos + shift
                    and not rival_at_least_as_close(observed, key, rivals)):
                return index
            if not outside or (_core_exact(candidate, core) and _same_copy_hint(key, observed)):
                _snap_near(grid.picker, pos, index)
                near.append((index, similarity))
        return None

    repeated = bool(anchors and locations is not None and pos in locations.repeated.get(group, ()))

    def nearby(guess):
        # Before opening indistinguishable copies, prefer the closest unique
        # neighbours of this instance. A deletion can split the list into
        # regions with different displacements.
        preceding = set(range(max(0, guess - grid.cols), guess)) - grid.seen
        local = Displacement(anchors)
        for index, item in grid.scan(preceding):
            local.observe(index, item)
        grid.seen.difference_update(preceding)
        return local.nearest(pos)

    def projected(guess):
        if guess < 0 or guess in grid.seen:
            return None
        if repeated and (delta := nearby(guess)) is not None:
            guess = pos + delta
        hit = scan([guess], projected=True)
        if hit is not None or not anchors or (near and near[-1][0] == guess):
            return hit
        # The projected cell may be just across a deletion. Use that
        # landmark, or one row on either side, before returning to the
        # original window. A probe cannot spend the fallback's read budget.
        delta = alignment.offsets.get(guess)
        if delta is not None and 0 < abs(pos + delta - guess) <= SHIFT_BACK:
            neighbours = [pos + delta]
        else:
            neighbours = range(guess - grid.cols, guess + grid.cols + 1)
        remaining, grid.remaining = grid.remaining, None
        try:
            return scan(neighbours, projected=True)
        finally:
            grid.remaining = remaining

    first = nearby(pos) if repeated and shift is None else shift
    if (group or anchors) and first and (index := projected(pos + first)) is not None:
        return accept(index)
    if (index := scan([pos])) is not None:
        return accept(index)
    if not group and not anchors and shift and (index := scan([pos + shift])) is not None:
        return accept(index)

    # Learn from misses, without asking for any extra inventory scans. Only a
    # real target confirmation above can transfer an offset to the next slot.
    for offset in alignment.probes(SHIFT_FWD, SEARCH_ROWS):
        if grid.remaining == 0 or grid.exhausted:
            break
        if (index := scan([pos + offset], projected=True)) is not None:
            return accept(index)
        delta = alignment.estimate()
        if delta is None:
            delta = alignment.nearest(pos, count=2)
        if delta is not None and (len(alignment.offsets) > 1 or offset >= grid.cols):
            guess = pos + delta
            if guess >= 0 and guess not in grid.seen:
                logger.info('回忆定位：%s，%d 个基准，预计偏移 %+d 格', group or '整表', len(alignment.offsets), delta)
                if (index := projected(guess)) is not None:
                    return accept(index)
            break
    if grid.remaining != 0 and (index := scan(range(pos + 1, pos + SHIFT_FWD + 1))) is not None:
        return accept(index)

    grid.remaining = None
    back = set(range(pos - SHIFT_BACK, pos))
    column = {pos + d * grid.cols for d in range(-SEARCH_ROWS, SEARCH_ROWS + 1)}
    # The unique copy has no sibling preference. Visit earlier rows in a
    # single pass, preserving the old priority for multiple copies.
    if target.get('core_unique') and not exact:
        back.update(column)
        column.clear()
    if (index := scan(back)) is not None:
        return accept(index)
    if not exact:
        if (index := scan(column)) is not None:
            return accept(index)

    for candidates in (near, exact):
        if not candidates:
            continue
        best = max(candidates, key=lambda c: c[1])[0]
        repeat = grid.revisit(best)
        if repeat is None:
            continue
        observed = memory_key(repeat[1])
        if candidates is near:
            valid = _core_match(_core(observed), core) and _similar(_abilities_text(observed), abilities) >= ABILITY_SIMILAR
        else:
            valid = _core_exact(_core(observed), core)
        if valid:
            logger.warning('按原有候选复读规则选择位置 %d，未把偏移记入该分组', best)
            return accept(best, strong=False)
    return False


def pick_memory(picker, target, *, decide=PICKER_DECIDE, hint=None):
    """Keep the chosen copy intact. An alternative address is only a search hint."""
    from . import memory_filter

    if not target.get('cell') and target.get('locate') == 'content':
        return pick_memory_by_content(picker, target, decide=decide)
    offsets = hint if hint is not None else {}
    positions = offsets.get('positions')
    row, col = target['cell']
    group = target.get('slice')
    anchors = None
    prior = offsets.get('original_order')
    retry_original = False
    if group:
        memory_filter.apply_slice(picker, group)
        if positions is not None:
            anchors = positions.anchors.get(group)
    elif positions is not None:
        key = target['key']
        alias = positions.equivalent(_core(key), key, lambda other: _same_copy_hint(key, other))
        if alias:
            view, slot = alias
            if memory_filter.prefer_newest(picker, view):
                logger.info('回忆定位：沿用原方案，先查 %s 第 %d 格', view, slot + 1)
                if _find_memory(_Grid(picker), target, slot, view, offsets, positions.anchors.get(view), decide):
                    return
        # A legacy address has no sort metadata. If its slice did not work,
        # retry the original list directly rather than searching three views.
        if alias and prior and prior.get('sort'):
            memory_filter.try_restore(picker, prior)
        elif memory_filter.prefer_newest(picker):
            if positions.ordered:
                anchors = positions.anchors.get(None)
            elif prior and prior.get('sort') and prior != {'sort': '入手', 'dir': 'desc'}:
                retry_original = True

    grid = _Grid(picker)
    pos = row * grid.cols + col
    if _find_memory(grid, target, pos, group, offsets, anchors, decide):
        return
    if retry_original and memory_filter.try_restore(picker, prior):
        grid = _Grid(picker)
        if _find_memory(grid, target, pos, None, {}, None, decide):
            return

    _cancel(picker)
    rows = grid.last_row + 1
    if rows * grid.cols <= pos - SHIFT_BACK:
        if getattr(picker, 'iter_end', None) == 'bottom':
            raise FormationWriteError(f'回忆选择列表只有 {rows} 行，比库存记的第 {row} 行短，请重扫回忆')
        raise FormationWriteError(f'回忆选择列表翻到第 {rows} 行时行号对不上，未到第 {row} 行')
    raise FormationWriteError(f'回忆选择页第 {row} 行第 {col + 1} 列附近没找到方案里的回忆（试了 {grid.reads} 格），库存可能过期，请重扫')


def content_verdict(got, target):
    from agent.production.produce.memory_sig import screen_distance

    card = got.get('card') or {}
    observed = card.get('card_id'), card.get('upgrade'), got.get('timing')
    if not _core_match(observed, _core(target['key'])):
        return 'no'
    rivals, abilities = target.get('rivals') or (), got.get('abilities')
    mine = screen_distance(abilities, target.get('numbers'), slack=1 if rivals else 2)
    if mine is None:
        return 'no'
    others = (screen_distance(abilities, r.get('numbers')) for r in rivals)
    nearest = min((d for d in others if d is not None), default=None)
    if nearest is None or mine < nearest:
        return 'yes'
    return 'tie' if mine == nearest else 'rival'


def resolve_tie(ties, target):
    """The current team's contribution is a constant shift on all four stats within one picker."""
    def stats(record):
        fields = ('Vo', 'Da', 'Vi', 'hp')
        if isinstance(record, dict) and all(record.get(k) is not None for k in fields):
            return tuple(record[k] for k in fields)
        return None

    wanted = stats(target.get('stats'))
    visible = {index: stats(record) for index, record in ties}
    if not wanted or len(visible) < 2 or None in visible.values():
        return None
    rivals = {stats(r.get('stats')) for r in target.get('rivals') or ()}
    matches = []
    for index, numbers in visible.items():
        shift = tuple(x - y for x, y in zip(numbers, wanted))
        others = {tuple(x - y for x, y in zip(values, shift)) for i, values in visible.items() if i != index}
        if others <= rivals:
            matches.append(index)
    return matches[0] if len(matches) == 1 else None


def pick_memory_by_content(picker, target, *, decide=PICKER_DECIDE):
    from agent.production.produce import memory_filter

    group = target.get('slice')
    if not group:
        _cancel(picker)
        raise FormationWriteError('缺少回忆的库存位置和获得模式，请重新扫描库存')
    memory_filter.apply_slice(picker, group)
    grid, ties = _Grid(picker), []
    name, start = _card_label(target, '目标回忆'), target.get('est')
    if isinstance(start, int) and start >= 0:
        logger.info('回忆选择页：按内容找%s：推算起点第 %d 格', name, start + 1)
        passes = [[start], range(start + 1, start + SHIFT_FWD + 1), range(start - SHIFT_BACK, start), None]
    else:
        logger.info('回忆选择页：按内容找%s：没有入手时间、从头读', name)
        start, passes = None, [None]

    def accept(index):
        grid.confirm(decide)
        reason = '没有推算起点' if start is None else '就是推算起点'
        if start is not None and index != start:
            direction = '后' if index > start else '前'
            reason = f'比推算起点往{direction} {abs(index - start)} 格'
        logger.info('回忆选择页：%s在第 %d 格读中（读了 %d 格，%s）', name, index + 1, grid.reads, reason)

    for positions in passes:
        for pos, entry in grid.scan(positions):
            result = content_verdict(entry, target)
            if result == 'yes':
                return accept(pos)
            if result == 'tie':
                ties.append((pos, entry.get('stats')))
        hit = resolve_tie(ties, target)
        if hit is not None:
            repeat = grid.revisit(hit)
            if repeat is not None and content_verdict(repeat[1], target) in ('yes', 'tie'):
                return accept(hit)
            break
    logger.info('回忆选择页：按内容找%s没读中（读了 %d 格）', name, grid.reads)
    _cancel(picker)
    if ties:
        raise FormationWriteError(f'回忆选择页里有 {len(ties)} 格和{name}的同卡另一份分不清，没写成')
    if getattr(picker, 'iter_end', None) == 'drift':
        raise FormationWriteError(f'回忆选择页行号对不上，按内容找{name}没找完')
    raise FormationWriteError(f'按内容核对了 {grid.reads} 格，没找到{name}，请重新扫描回忆库存')


def _cancel(picker):
    from agent.production.produce.memory_picker import detail_open, picker_open

    for attempt in range(CANCEL_TRIES):
        if attempt:
            if not hasattr(picker, 'ocr'):
                return False
            picker.sleep(1.)
            boxes = picker.ocr(picker.shoot())
            if not (picker_open(boxes) or detail_open(boxes)):
                return True
        if picker.cancel():
            return True
    logger.warning('未确认关闭回忆选择页')
    return False


def _on_menu(dev, img):
    if getattr(dev, 'ocr', None) is None:
        return False
    from agent.production.produce.formation_menu import _texts, read_menu

    try:
        return read_menu(img, _texts(img, dev.ocr)) is not None
    except _pass_through():
        raise
    except Exception:
        return False


def _open_slot(dev, make_picker, xy):
    from agent.production.produce.memory_picker import picker_open

    picker = make_picker()
    _tap(dev, xy)
    for i in range(PICKER_OPEN_TRIES):
        dev.sleep(1.5)
        image = picker.shoot()
        if picker_open(picker.ocr(image)):
            return picker
        if i == PICKER_OPEN_TRIES // 2 and _on_menu(dev, image):
            _tap(dev, xy)
    raise FormationWriteError('点回忆格没打开回忆选择页')


def _restore_filter(dev, make_picker, xy, state, *, read_icons=None):
    from agent.production.produce import memory_filter
    from agent.production.produce.memory_picker import LeftPicker, PickerClosed, picker_open

    try:
        picker = make_picker()
        if memory_filter.close_popup(picker) is False:
            logger.warning('回忆筛选弹窗仍在，未恢复排序')
            return
        if not picker_open(picker.ocr(picker.shoot())):
            image = dev.shoot()
            known_slot = read_icons and any(r.get('known') for r in read_icons(image))
            if not known_slot and not _on_menu(dev, image):
                logger.warning('未识别到编成页，未恢复回忆筛选与排序')
                return
            picker = _open_slot(dev, make_picker, xy)
        report = {}
        restored = memory_filter.restore(picker, state, report=report)
        if report.get('filter_reset'):
            logger.info('回忆筛选已重置为默认')
        if not restored:
            logger.warning('未确认恢复原回忆排序')
        _cancel(picker)
    except (memory_filter.PickerGone, PickerClosed, LeftPicker) as exc:
        raise FormationWriteError(f'恢复筛选时已离开回忆选择页：{exc}') from exc
    except _pass_through():
        raise
    except Exception as exc:
        logger.warning('恢复回忆筛选与排序失败：%s', exc)


def verify_slot(img, reads, slot, key):
    result = reads[slot] if slot < len(reads) else {}
    card = result.get('card')
    if result.get('known'):
        return None if card == key else f'回忆第 {slot + 1} 格改完认成 {card}，不是 {key}'
    if not result.get('empty'):
        from agent.production.produce.formation_menu import slot_title_matches

        if slot_title_matches(img, slot, key):
            return None
    return f'回忆第 {slot + 1} 格改完认不准（最像 {card}），不能确认是 {key}'


def _memory_receipt(dev, read_icons, slot, key):
    for _ in range(10):
        image = dev.shoot()
        reads = read_icons(image)
        if slot < len(reads) and reads[slot].get('known'):
            break
        dev.sleep(.5)
    failure = verify_slot(image, reads, slot, key)
    if failure is not None:
        dev.snap(image, f'memory-verify-fail-{slot}')
        raise FormationWriteError(failure)


def fix_memory(dev, plan, *, read_icons, make_picker, slots=STEP3_SLOTS, positions=None):
    from agent.production.produce import memory_filter, memory_picker
    from agent.production.vision.memory_icons import card_key

    copies, keys = defaultdict(deque), []
    for target in (plan.get('memory') or {}).get('chosen') or ():
        if key := card_key(target.get('card_id') or ''):
            keys.append(key)
            copies[key].append(target)
    if not keys:
        return []
    current = [r['card'] if r.get('known') else None for r in read_icons(dev.shoot())]
    moves = [(i, key, copies[key].popleft()) for i, key in fix_plan(current, keys)]
    if any(not row.get('key') or not (row.get('cell') or row.get('locate') == 'content') for _, _, row in moves):
        raise FormationWriteError('方案里的回忆没有库存位置，请重扫回忆库存后重新生成方案')

    changes, offsets, restore = [], {}, None
    if positions is not None:
        offsets['positions'] = positions
    try:
        for slot, key, target in moves:
            label = _card_label(target, '目标回忆')
            logger.info('编成修正：回忆第 %d 格正在换成%s', slot + 1, label)
            picker = _open_slot(dev, make_picker, slots[slot])
            if (target.get('slice') or positions is not None) and restore is None:
                restore = memory_filter.read_state(picker)
                if positions is not None:
                    offsets['original_order'] = restore
            pick_memory(picker, target, hint=offsets)
            logger.info('回忆第 %d 格：已确认选择，正在回读编成', slot + 1)
            _memory_receipt(dev, read_icons, slot, key)
            changes.append({'slot': slot, 'from': current[slot], 'to': key})
            logger.info('回忆第 %d 格：已写入%s，回读核对通过', slot + 1, label)
    except (memory_picker.PickerClosed, memory_filter.PickerGone) as exc:
        restore = None
        raise FormationWriteError(f'回忆第 {slot + 1} 格：选择页关了，这一格可能被换成了别的回忆：{exc}') from exc
    except memory_picker.LeftPicker as exc:
        restore = None
        raise FormationWriteError(f'回忆第 {slot + 1} 格：进了回忆详情页、退不回选择页，没点过格子、这一格没被改') from exc
    except _pass_through():
        restore = None
        raise
    finally:
        if restore is not None:
            _restore_filter(dev, make_picker, slots[0], restore, read_icons=read_icons)
    return changes
