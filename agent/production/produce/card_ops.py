"""GKH 培育选卡、换卡及三选一操作。策略只决定目标，动作经当前 Maa 会话交回。

版式、阈值和操作次序对照 matto49/hiro-gakumas-hero df0d2ae9
src/hiro/produce/card_ops.py（AGPL-3.0-or-later，kotones-auto-assistant
派生部分 GPL-3.0）。授业选中冲突和换出等级沿用 GKH 的实际回执约定。
"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Callable

from agent.production.produce import ops
from agent.production.loop.errors import DriveTimeoutError
from agent.production.devices.active import clock as _clock
from agent.production.devices.active import sleep as _sleep
from agent.production.devices.active import device

log = logging.getLogger(__name__)
CARD_OP_REGION = {'remove': (0, 380, 720, 1110), 'enhance': (0, 690, 720, 1115)}
CARD_OP_SCROLL_PX, CARD_OP_MAX_SCREENS = 160, 10
CARD_OP_SWIPE_DURATION, CARD_OP_SCROLL_SETTLE = 1., .8
CARD_ART_WAIT_S, CARD_ART_POLL, CARD_ART_STALL = 4., .4, 3
CARD_OP_TIMEOUT, CARD_OP_DONE_TIMEOUT = 5., 10.
CARD_OP_PICK_SETTLE, CARD_OP_PICK_CHECKS = .6, 3
CHANGE_LETTERS_BOX, CHANGE_LETTER_THRESHOLD = (40, 860, 640, 160), .65
CHANGE_STAGE_TIMEOUT, CHANGE_POLL = 15., .5
CHANGE1_PITCH, CHANGE1_MID_X, CHANGE1_MAX_CARDS = 139, 352, 4
CHANGE1_COL_TOL, CHANGE1_ROW_TOL, CHANGE1_MARK_TO_CENTER = 40, 20, 9
CHANGE2_CARD_AREA = (66, 623, 641, 1106)
CHANGE2_EVENT_CARD_AREA = (66, 380, 641, 1106)
CHANGE2_MARK_XS, CHANGE2_MARK_X_TOL, CHANGE2_EVENT_ROW_Y = (132, 279, 425, 572), 8, 600
CHANGE2_BUTTON_ROW = (0, 1100, 720, 150)
CHANGE_CANCEL_TAP, CHANGE_CONFIRM_TAP = (211, 1160), (520, 1160)
CHANGE_GUESS_ART_MIN = .40
STAGE2_MAX_CANCELS, ART_RETRY_MAX, UNREAD_PROBE_MAX = 2, 2, 3
SETTLE_TRIES, SETTLE_STILL_PX = 3, 12
_STAGE2_TITLE = 'InProduce.DialogCardChange2.Title'
_STAGE2_BUTTON = 'InProduce.DialogCardChange2.ButtonConfirm'
_STAGE2_CANCELS = {}
LAST_CHANGED = LAST_MISSING = None
PROTECTED_PROVIDER = None


def _tap(x, y):
    ops.dispatch(device.click, (x, y))


def _change_run():
    from agent.production.contracts import Action, ActionKind
    from agent.production.produce.ops import Run

    now = _clock()
    if _change_run.run is None or now - _change_run.t > 60:
        action = Action(ActionKind.CONTINUE, {'skill_card_change': True})
        _change_run.run = Run(action, 'SKILL_CARD_CHANGE', device.screenshot, device.click, _clock, _sleep, label='换卡', calib=True)
    _change_run.t = now
    return _change_run.run


_change_run.run, _change_run.t = None, 0.


@contextmanager
def segment_scope():
    """同进程下一段培育不能沿用上一段的换卡结果、取消次数或存帧对象。"""
    global _STAGE2_CANCELS, LAST_CHANGED, LAST_MISSING
    previous = _change_run.run, _change_run.t, _STAGE2_CANCELS, LAST_CHANGED, LAST_MISSING
    _change_run.run, _change_run.t, _STAGE2_CANCELS, LAST_CHANGED, LAST_MISSING = None, 0., {}, None, None
    try:
        yield
    finally:
        _change_run.run, _change_run.t, _STAGE2_CANCELS, LAST_CHANGED, LAST_MISSING = previous


def read_loaded(shoot, region, sleep=_sleep, img=None, *, clock=_clock, timeout=CARD_ART_WAIT_S, geometry=None):
    """卡图异步出现时，仅用识别改善或多出卡格的整帧替换上一版。"""
    from agent.production.vision.deck import read_card_dialog

    options = {'geometry': geometry} if geometry else {}
    frame = img if img is not None else shoot()
    best = read_card_dialog(frame, region, **options)
    missing = sum(cell.get('card_id') is None for cell in best['cards'])
    deadline, stale = clock() + timeout, 0
    while missing and stale < CARD_ART_STALL and clock() < deadline:
        sleep(CARD_ART_POLL)
        candidate = shoot()
        dialog = read_card_dialog(candidate, region, **options)
        count = sum(cell.get('card_id') is None for cell in dialog['cards'])
        if count < missing or len(dialog['cards']) > len(best['cards']):
            frame, best, missing, stale = candidate, dialog, count, 0
        else:
            stale += 1
    return frame, best


@dataclass
class _Grid:
    """整副决策需要拼接，已知目标则仅在可见格中按实际位置执行。"""

    area: tuple
    shoot: Callable
    sleep: Callable
    swipe: Callable | None = None
    clock: Callable = _clock

    def move(self, down):
        start = self.area[3] - 60 if down else self.area[1] + 60
        end = start - CARD_OP_SCROLL_PX if down else start + CARD_OP_SCROLL_PX
        if self.swipe is None:
            device.swipe(360, start, 360, end, duration=CARD_OP_SWIPE_DURATION)
        else:
            self.swipe(360, start, 360, end)
        self.sleep(CARD_OP_SCROLL_SETTLE)

    def read(self, img=None):
        image, result = read_loaded(self.shoot, self.area, self.sleep, img, clock=self.clock)
        return image, result['cards']

    def scan(self, image, cards, expected, limit, *, restore):
        from agent.production.vision.deck import dialog_scroll, merge_dialog_screens

        frames, pages = [image], [cards]
        for _ in range(limit):
            self.move(True)
            frame, cells = self.read()
            pages.append(cells)
            frames.append(frame)
            merged = merge_dialog_screens(pages, expected=expected)
            if not merged['new_rows'][-1]:
                break
        if not merged['complete']:
            log.warning('牌组拼接未通过，%s', merged['problems'])
            if restore:
                for frame in frames:
                    ops.save_frame(frame)
        if restore:
            for _ in pages:
                if dialog_scroll(self.shoot(), self.area).get('at_top'):
                    break
                self.move(False)
        return frames[-1], merged, len(pages)

    def locate(self, image, cells, find, *, from_bottom):
        from agent.production.vision.deck import dialog_scroll, merge_dialog_screens

        if hit := find(cells):
            return hit
        if not from_bottom:
            if not dialog_scroll(image, self.area).get('at_top', True):
                for _ in range(CARD_OP_MAX_SCREENS):
                    self.move(False)
                    image, cells = self.read()
                    if hit := find(cells):
                        return hit
                    if dialog_scroll(image, self.area).get('at_top', True):
                        break
            seen = [cells]
            for _ in range(CARD_OP_MAX_SCREENS):
                self.move(True)
                _, cells = self.read()
                if hit := find(cells):
                    return hit
                seen.append(cells)
                if not merge_dialog_screens(seen)['new_rows'][-1]:
                    break
        for _ in range(CARD_OP_MAX_SCREENS):
            self.move(False)
            _, cells = self.read()
            if hit := find(cells):
                return hit
        return None


def scan_dialog_deck(region, *, expected=None, shoot=None, swipe=None, sleep=_sleep, max_screens=None):
    from agent.production.vision.deck import dialog_scroll

    grid = _Grid(region, shoot or device.screenshot, sleep, swipe)
    image, cards = grid.read()
    if not cards or not dialog_scroll(image, region)['scrollable']:
        return dict(cards=cards, complete=bool(cards), screens=1, problems=[] if cards else ['卡格没读到'])
    _, merged, count = grid.scan(image, cards, expected, max_screens or CARD_OP_MAX_SCREENS, restore=True)
    # 牌组序号只供上层决策。再次翻页后，必须从当前屏取实际点位。
    return dict(cards=[dict(cell, index=cell['deck_index']) for cell in merged['cards']],
                complete=merged['complete'], problems=merged['problems'], screens=count)


def find_card_marks(img, region, threshold=None):
    from agent.production.vision.ui_templates import tpl

    hits = (m for tag in ('InProduce.A', 'InProduce.M') for m in tpl(tag).find_all(img, region=region, threshold=threshold))
    return sorted(hits, key=lambda m: (m.rect.y1 // 40, m.rect.x1))


def change1_mark_x(n):
    left = CHANGE1_MID_X - CHANGE1_PITCH * (n - 1) / 2
    return [left + col * CHANGE1_PITCH for col in range(n)]


def _stage1_mark(marks, index, x=None):
    if not marks:
        return None
    y = sorted(m.rect.y1 for m in marks)[len(marks) // 2]
    row = sorted((m for m in marks if abs(m.rect.y1 - y) <= CHANGE1_ROW_TOL), key=lambda m: m.rect.x1)
    if x is None:
        # 三列和四列居中后相差半个卡位。漏检时仍保留缺口，不左移后面的卡。
        def support(columns):
            return sum(any(abs(m.rect.x1 - p) <= CHANGE1_COL_TOL for p in columns) for m in row)

        columns = max(map(change1_mark_x, range(3, CHANGE1_MAX_CARDS + 1)), key=support)
        if not 0 <= index < len(columns):
            return None
        anchor, radius = columns[index], CHANGE1_COL_TOL
    else:
        anchor, radius = x - CHANGE1_MARK_TO_CENTER, CHANGE1_PITCH / 2
    match = min(row, key=lambda m: abs(m.rect.x1 - anchor))
    return match if abs(match.rect.x1 - anchor) <= radius else None


def change_stage1(self, index=0, cancel=False, x=None):
    """授业第一步没有取消按钮。即使决策取消也要进入第二步。"""
    from agent.production.vision.ui_templates import tpl, find_enabled

    deadline = _clock() + CHANGE_STAGE_TIMEOUT
    while _clock() < deadline:
        frame = device.screenshot()
        if tpl(_STAGE2_TITLE).exists(frame):
            return True
        button = find_enabled('InProduce.DialogCardChange1.ButtonNext', frame)
        if button is not None:
            _tap(*button.center)
        else:
            marks = find_card_marks(frame, CHANGE_LETTERS_BOX, CHANGE_LETTER_THRESHOLD)
            if (target := _stage1_mark(marks, index, x)) is not None:
                _change_run().snap(frame, 'stage1')
                _tap(*target.center)
        _sleep(CHANGE_POLL)
    return False


def set_protected_provider(fn):
    global PROTECTED_PROVIDER
    PROTECTED_PROVIDER = fn


def protected_card_ids():
    if PROTECTED_PROVIDER is not None:
        return set(PROTECTED_PROVIDER())
    from agent.production.state import knowledge

    return knowledge.protected_card_ids()


def _level_matches(cell, level):
    return level is None or cell.get('upgrade') in (level, None)


def pick_change_target(cards, index=0, card_id=None, protected=None, remove_index=None, remove_upgrade=None):
    """显式目标按物理格、强化、未读强化的次序定位。无目标时才轮查非保护卡。"""
    if not card_id:
        protected = protected if protected is not None else protected_card_ids()
        start = max(0, min(index, len(cards) - 1))
        for cell in cards[start:] + cards[:start]:
            if cell.get('card_id') and cell['card_id'] not in protected:
                return cell, '非保护卡'
        return None, '没有可确认的非保护卡'
    copies = [cell for cell in cards if cell.get('card_id') == card_id]
    if not copies:
        return None, f'卡格内未见 {card_id}'
    if remove_index is not None:
        for cell in copies:
            if cell.get('index') == remove_index and _level_matches(cell, remove_upgrade):
                return cell, f'匹配格号 {remove_index}'
    if remove_upgrade is not None:
        for level in (remove_upgrade, None):
            for cell in copies:
                if cell.get('upgrade') == level:
                    return cell, '强化认不准' if level is None else f'匹配强化 {level}'
        if len(copies) > 1:
            return None, f'{card_id} 有 {len(copies)} 张，未见指定强化 {remove_upgrade}'
    return copies[0], '匹配卡牌 ID'


def change2_layout(img):
    from agent.production.vision import deck

    # 授业上方有一张带字母的详情缩略图，不能把它当成外出事件的首行。
    marks = deck._marks(img, CHANGE2_EVENT_CARD_AREA)
    count = sum(y < CHANGE2_EVENT_ROW_Y and any(abs(x - col) <= CHANGE2_MARK_X_TOL for col in CHANGE2_MARK_XS)
                for x, y in marks)
    if count >= 2:
        return dict(event=True, area=CHANGE2_EVENT_CARD_AREA, detail_box=deck.DETAIL_BOX)
    return dict(event=False, area=CHANGE2_CARD_AREA, detail_box=deck.CHANGE2_DETAIL_BOX)


def _distance(cell, point):
    x, y = cell['center']
    return abs(x - point[0]) + abs(y - point[1])


def _settle_target(area, target, read_card_dialog):
    """列表可能回弹。以最近一次看见的位置跟踪同一张卡，选中后仍核对详情。"""
    last, visible = target, True
    for _ in range(SETTLE_TRIES):
        _sleep(CARD_OP_SCROLL_SETTLE)
        cells = read_card_dialog(device.screenshot(), area)['cards']
        matches = (c for c in cells if c.get('center') and c.get('card_id') == target['card_id']
                   and _level_matches(c, target.get('upgrade')))
        match = min(matches, key=lambda c: _distance(c, last['center']), default=None)
        if match is None:
            visible = False
            continue
        if visible and _distance(match, last['center']) <= SETTLE_STILL_PX:
            return target | match
        last, visible = target | match, True
    return last


def twin_of(cards, chosen, selected, tapped):
    return next((c for c in cards if chosen and c.get('card_id') == chosen and c.get('center')
                 and c.get('index') not in (selected, tapped)), None)


def unread_cells(cards, exclude, near=None):
    cells = [c for c in cards if c.get('card_id') is None and c.get('center') and c.get('index') not in exclude]
    if near is not None:
        cells.sort(key=lambda c: _distance(c, near))
    return cells


def _art_hits(img, cells, card_id, *, first_only):
    from agent.production import master
    from agent.production.vision import deck

    for cell in cells:
        if not cell.get('rect'):
            continue
        x, y, w, h = cell['rect']
        crop = img[y:y+h, x:x+w]
        scores = deck.grid_art_scores(crop) or []
        for asset, score in (scores[:1] if first_only else scores):
            card = master.card_by_asset(asset)
            if card is not None and card._id == card_id:
                if score >= CHANGE_GUESS_ART_MIN:
                    yield dict(cell, art=round(score, 3)), card, crop
                break


def guess_unread_target(img, cards, card_id, remove_upgrade=None):
    from agent.production.vision.deck import read_upgrade

    cells = (c for c in cards if c.get('card_id') is None)
    candidate = None
    for cell, card, crop in _art_hits(img, cells, card_id, first_only=True):
        level = read_upgrade(crop)
        if remove_upgrade is not None and level not in (None, remove_upgrade):
            continue
        if candidate is not None:
            return None
        candidate = dict(cell, card_id=card_id, name=card.name, upgrade=level, guessed=True)
    return candidate


def rank_by_target_art(img, cards, card_id, exclude):
    cells = (c for c in cards if c.get('center') and c.get('index') not in exclude)
    ranked = [cell for cell, _, _ in _art_hits(img, cells, card_id, first_only=False)]
    return sorted(ranked, key=lambda c: -c['art'])


def _change_button(img, event):
    from agent.production.vision.ui_templates import tpl

    template = tpl(_STAGE2_BUTTON)
    if event:
        return max(template.find_all(img, region=CHANGE2_BUTTON_ROW), key=lambda m: m.score, default=None)
    return template.find(img)


def _tap_change2_confirm(img, event):
    hit = _change_button(img, event)
    if hit is None:
        return False
    _tap(*hit.center)
    return True


def _change_confirmation(img, run=None):
    from agent.production.vision.pages import dialog_header
    from agent.production.vision.ui_templates import tpl

    frame = device.screenshot() if img is None else img
    if tpl('InProduce.DialogCardChangeConfirm.TItle').exists(frame):
        if run is not None:
            run.snap(frame, 'stage2-confirm')
        button = tpl('InProduce.DialogCardChangeConfirm.ButtonConfirm').find(frame)
        if button is not None:
            return button.center
    if img is None:
        return None
    try:
        band = dialog_header(frame)
        if band is None:
            return None
        top = max(0, band[0] - 10)
        rows = [(s, conf, (x, y + top, x2, y2 + top)) for s, conf, (x, y, x2, y2) in ops.ocr_boxes(frame[top:1240])]
        if ops.find_text(rows, ('チェンジ確認',)) is None:
            return None
        button = ops.find_text(rows, ('決定', 'はい', 'OK'), region=(300, 1080, 720, 1240))
    except (ValueError, IndexError, TypeError):
        log.debug('换卡弹窗文字无法定位', exc_info=True)
        return None
    if run is not None:
        run.snap(frame, 'stage2-confirm-ocr')
    return button or CHANGE_CONFIRM_TAP


def confirm_change_dialog(img, run=None):
    """匹配换卡确认框后才能确认。识别异常与输入异常分别处理。"""
    point = _change_confirmation(img, run)
    if point is None:
        return False
    _tap(*point)
    return True


class _SelectionConflict(Exception):
    """授业的详情与卡格不能同时成立。"""


@dataclass
class _Exchange:
    run: ops.Run
    frame: object
    layout: dict
    cards: list
    card_id: str | None
    level: int | None

    @property
    def key(self):
        return self.card_id, self.level

    def cancel(self, *, missing=False, count=False, snap=False):
        global LAST_MISSING
        if self.card_id:
            if count:
                _STAGE2_CANCELS[self.key] = _STAGE2_CANCELS.get(self.key, 0) + 1
            if missing:
                LAST_MISSING = self.card_id
        if self.layout['event']:
            if snap:
                self.run.snap(device.screenshot(), 'stage2-event-unresolved')
        else:
            _tap(*CHANGE_CANCEL_TAP)
            if snap:
                _sleep(CHANGE_POLL)
                self.run.snap(device.screenshot(), 'stage2-cancel')
        return False

    def scroll_to_copy(self):
        from agent.production.vision import deck

        area = self.layout['area']
        if not deck.dialog_scroll(self.frame, area)['scrollable']:
            return None
        grid = _Grid(area, device.screenshot, _sleep)
        for down in (True, False):
            last = None
            for _ in range(CARD_OP_MAX_SCREENS):
                grid.move(down)
                self.frame = device.screenshot()
                self.cards = deck.read_card_dialog(self.frame, area)['cards']
                hit, _ = pick_change_target(self.cards, card_id=self.card_id, remove_upgrade=self.level)
                if hit is not None:
                    self.run.snap(self.frame, 'stage2-scrolled')
                    return _settle_target(area, hit, deck.read_card_dialog)
                keys = [(c.get('card_id'), c.get('upgrade')) for c in self.cards]
                if keys == last or any(cid == self.card_id for cid, _ in keys):
                    break
                if not down and deck.dialog_scroll(self.frame, area).get('at_top'):
                    break
                last = keys
        self.run.snap(self.frame, 'stage2-scrolled')
        return None

    def inspect(self, cell, *, initial=False):
        from agent.production.vision import deck

        _tap(*cell['center'])
        _sleep(CHANGE_POLL)
        options = dict(detail_box=self.layout.get('detail_box', deck.CHANGE2_DETAIL_BOX))
        if initial:
            options['expect'] = cell['card_id'] if cell.get('guessed') else None
        read = deck.read_card_dialog(device.screenshot(), self.layout['area'], **options)
        if read.get('agree') is False:
            if not self.layout['event']:
                raise _SelectionConflict
            selected = read.get('detail') or {'card_id': '?'}
        else:
            selected = read.get('selected_card') or {}
        if initial:
            self.run.snap(device.screenshot(), 'stage2-picked')
        return selected, read

    def locate(self, index, remove_index):
        hit, reason = pick_change_target(self.cards, index, self.card_id, remove_index=remove_index, remove_upgrade=self.level)
        if hit is not None or not self.card_id:
            return hit
        log.info('换出目标需要复核，%s', reason)
        copies = [c for c in self.cards if c.get('card_id') == self.card_id]
        if copies and _STAGE2_CANCELS.get(self.key, 0) >= STAGE2_MAX_CANCELS:
            return min(copies, key=lambda c: .5 if c.get('upgrade') is None else c['upgrade'])
        if not copies and (hit := self.scroll_to_copy()) is not None:
            return hit
        if hit := guess_unread_target(self.frame, self.cards, self.card_id, self.level):
            return hit
        # 卡格只能打开预览。未识别的格子必须由详情读出目标才可继续。
        for cell in unread_cells(self.cards, set())[:UNREAD_PROBE_MAX]:
            selected, _ = self.inspect(cell)
            if selected.get('card_id') == self.card_id and _level_matches(selected, self.level):
                return dict(cell, card_id=self.card_id, upgrade=selected.get('upgrade'), name=selected.get('name') or cell.get('name'))
        return None

    def alternatives(self, cell, read, selected):
        cards = read.get('cards') or self.cards
        tapped, chosen = cell.get('index'), read.get('selected')
        twin = twin_of(cards, selected.get('card_id'), chosen, tapped)
        blocked = {tapped, chosen}
        retry = []
        if twin is not None:
            retry.append(twin)
            blocked.add(twin.get('index'))
        ranked = rank_by_target_art(device.screenshot(), cards, cell['card_id'], blocked)
        retry.extend(ranked[:ART_RETRY_MAX - len(retry)])
        blocked.update(c.get('index') for c in retry)
        return retry + unread_cells(cards, blocked, cell['center'])[:UNREAD_PROBE_MAX]

    def commit(self):
        from agent.production.vision.ui_templates import tpl

        deadline, absent = _clock() + CHANGE_STAGE_TIMEOUT, 0
        submitted = confirmed = False
        while _clock() < deadline:
            _sleep(CHANGE_POLL)
            frame = device.screenshot()
            if confirmed and _change_confirmation(frame) is not None:
                absent = 0
            elif not confirmed and confirm_change_dialog(frame, self.run):
                submitted = confirmed = True
                absent = 0
            elif not submitted and _tap_change2_confirm(frame, self.layout['event']):
                submitted, absent = True, 0
            elif tpl(_STAGE2_TITLE).exists(frame) or (submitted and _change_button(frame, self.layout['event']) is not None):
                # 标题可能暂时被遮住。按钮仍在只说明页面未关，不能再提交一次。
                absent = 0
            else:
                absent += 1
                if absent == 2:
                    self.run.snap(frame, 'stage2-done')
                    return True
        if submitted:
            raise DriveTimeoutError('换卡已提交，未观察到确认框关闭')
        return False

    def execute(self, index, remove_index):
        global LAST_CHANGED
        cell = self.locate(index, remove_index)
        if cell is None:
            missing = not any(c.get('card_id') == self.card_id for c in self.cards)
            return self.cancel(missing=missing, count=True, snap=True)
        selected, read = self.inspect(cell, initial=True)
        cid, level = cell['card_id'], cell.get('upgrade')
        if cell.get('guessed') and selected.get('card_id') != cid:
            return self.cancel(missing=True)

        def matches(observed):
            return observed.get('card_id') == cid and _level_matches(observed, level)

        if selected.get('card_id') and not matches(selected):
            if not cell.get('guessed'):
                for alternative in self.alternatives(cell, read, selected):
                    observed, _ = self.inspect(alternative)
                    if matches(observed):
                        selected = observed
                        break
            if not matches(selected):
                return self.cancel(missing=selected.get('card_id') != cid, count=True)
        if not self.commit():
            return False
        # 只有授业的选中详情可补强卡格等级。外出共用删除页的详情栏，
        # 格子等级未定时沿用未读值，让牌组复核接手。
        if not self.layout['event'] and selected.get('card_id') == cid and type(selected.get('upgrade')) is int:
            level = selected['upgrade']
        LAST_CHANGED = dict(card_id=cid, upgrade=level)
        return True


def change_stage2(self, index=0, card_id=None, cancel=False, remove_index=None, remove_upgrade=None):
    from agent.production.vision.deck import read_card_dialog
    from agent.production.vision.ui_templates import tpl

    global LAST_CHANGED, LAST_MISSING
    LAST_CHANGED = LAST_MISSING = None
    deadline = _clock() + CHANGE_STAGE_TIMEOUT
    while not tpl(_STAGE2_TITLE).exists(device.screenshot()):
        if _clock() >= deadline:
            return False
        _sleep(CHANGE_POLL)
    run = _change_run()
    deadline = _clock() + CHANGE_STAGE_TIMEOUT
    while True:
        frame = device.screenshot()
        layout = change2_layout(frame)
        cards = read_card_dialog(frame, layout['area'])['cards']
        if cards or _clock() >= deadline:
            break
        _sleep(CHANGE_POLL)
    run.snap(frame, 'stage2-deck')
    exchange = _Exchange(run, frame, layout, cards, card_id, remove_upgrade)
    if cancel:
        return exchange.cancel(snap=True)
    try:
        return exchange.execute(index, remove_index)
    except _SelectionConflict:
        log.warning('授业换卡详情与卡格冲突，取消本次选择')
        return exchange.cancel()


SKIP_CONFIRM_WAIT = 3.
RETAP_HINT = ('再タップで選択', '再タップ')
CARD_OP_BUTTON_TAP = {'remove': (360, 1158), 'enhance': (364, 1160)}
CARD_OP_BUTTON_TAP_WITH_CANCEL = (520, 1161)
_EDIT = {'remove': ('削除', 'SKILL_CARD_REMOVAL', '删除'), 'enhance': ('強化', 'SKILL_CARD_ENHANCE', '强化')}


def confirm_skip_after_cancel(*, shoot=None, click=None, sleep=_sleep, clock=_clock, ocr=None):
    """只有取消后的跳过确认才点「選択せず次へ」。相談直接返回时没有此框。"""
    from agent.production.vision.ocr import screen_texts

    def skip(image):
        rows = ocr(image) if ocr else [(t.text, 1., tuple(t.rect)) for t in screen_texts(image)]
        return ops.find_text(rows, ('選択せず次へ',))

    seen = ops.observe(skip, SKIP_CONFIRM_WAIT, shoot=shoot or device.screenshot, clock=clock, sleep=sleep,
                       interval=.5, delay_first=True)
    if seen.changed:
        ops.dispatch(click or device.click, seen.reason)
    return seen.changed


def _selected(dialog):
    if dialog.get('agree') is False:
        return None
    selected = dialog.get('selected_card') or {}
    if selected.get('card_id'):
        return selected
    index = dialog.get('selected')
    if index is not None and 0 <= index < len(dialog['cards']):
        return dialog['cards'][index]
    return None


def _edit_pick(run, grid, target, find):
    from agent.production.vision.deck import read_card_dialog

    def picked(image):
        selected = _selected(read_card_dialog(image, grid.area))
        return (selected is not None and selected.get('card_id') == target['card_id']
                and _level_matches(selected, target.get('upgrade')))

    run.tap(target['center'])
    run.sleep(CARD_OP_PICK_SETTLE)
    if ops.find_text(run.ocr(run.shoot()), RETAP_HINT) is not None:
        run.tap(target['center'])
    run.sleep(CARD_OP_PICK_SETTLE)
    ok, img = run.until(picked, CARD_OP_TIMEOUT, min_checks=CARD_OP_PICK_CHECKS)
    if not ok:
        # 再次选择仅作用于预览。按钮派发后绝不在此处重选。
        next_cell = find(read_card_dialog(img, grid.area)['cards'])
        if next_cell:
            run.tap(next_cell['center'])
            run.sleep(CARD_OP_PICK_SETTLE)
            ok, img = run.until(picked, CARD_OP_TIMEOUT, min_checks=CARD_OP_PICK_CHECKS)
    run.snap(img, 'picked')
    return ok, img


def _edit_commit(run, kind, area, image, cancelable):
    from agent.production.produce import shop
    from agent.production.vision.deck import read_card_dialog

    label = _EDIT[kind][0]
    button = ops.find_text(run.ocr(image), (label,), region=(240 if cancelable else 0, 1100, 720, 1220), exact=True)
    run.tap(button or (CARD_OP_BUTTON_TAP_WITH_CANCEL if cancelable else CARD_OP_BUTTON_TAP[kind]))
    confirmed = False

    def done(frame):
        nonlocal confirmed
        rows = run.ocr(frame)
        if ops.find_text(rows, (label + 'しました',)):
            return True
        right = (360, 1080, 720, 1240)
        point = ops.find_text(rows, (label + 'する', '決定', 'はい', 'OK'), region=right)
        if not point and (same_label := ops.find_text(rows, (label,), region=right)):
            # 相談删卡前后两个「削除」位置相同。原卡格仍在时只认确认标题。
            if read_card_dialog(frame, area)['cards']:
                from agent.production.vision.deck import confirm_kind

                if kind != 'remove' or confirm_kind(frame) != 'delete':
                    return False
            point = same_label
        if point:
            if not confirmed:
                run.snap(frame, 'confirm')
                run.tap(point)
                confirmed = True
            return False
        return not read_card_dialog(frame, area)['cards'] and not shop.cancel_visible(frame)

    success, last = run.until(done, CARD_OP_DONE_TIMEOUT)
    run.snap(last, 'done' if success else 'not-done')
    if not success:
        raise DriveTimeoutError(f'已提交{label}，未观察到完成或关闭')
    return True


def _card_op(kind, card_id, *, shoot=None, click=None, clock=_clock, sleep=_sleep, ocr=None, calib=True,
             choose=None, swipe=None, expected_size=None):
    """强化、删除共用选中和确认步骤。预约的 card_id 优先，不重复做整副策略决策。"""
    from agent.production.vision import deck
    from agent.production.produce import shop
    from agent.production.contracts import Action, ActionKind

    _, page, label = _EDIT[kind]
    action = Action(ActionKind.CONTINUE, {f'card_{kind}': card_id})
    run = ops.Run(action, page, shoot or device.screenshot, click or device.click, clock, sleep, label=label, ocr=ocr, calib=calib)
    grid = _Grid(CARD_OP_REGION[kind], run.shoot, sleep, swipe, clock)

    def ready(image):
        hints = sum('選択されていません' in text and (rect[1] + rect[3]) // 2 < 690 for text, _, rect in run.ocr(image))
        if hints:
            grid.area = CARD_OP_REGION['enhance' if hints >= 2 else 'remove']
        return bool(deck.read_card_dialog(image, grid.area)['cards'])

    ok, image = run.until(ready, CARD_OP_TIMEOUT)
    if ok:
        image, cells = grid.read(image)
    run.snap(image, 'deck')
    cancelable = shop.cancel_visible(image)

    def abort(reason):
        log.warning('%s未执行，%s', label, reason)
        if cancelable:
            cancel = ops.find_text(run.ocr(image), ('キャンセル',), region=(0, 1100, 360, 1220))
            run.tap(cancel or shop.CANCEL_TAP)
            run.snap(run.shoot(), 'cancel')
            confirm_skip_after_cancel(shoot=run.shoot, click=lambda x, y: run.tap((x, y)), sleep=sleep, clock=clock, ocr=run.ocr)
        return False

    if not ok:
        return abort('卡格未出现')
    scrollable = deck.dialog_scroll(image, grid.area)['scrollable']
    whole = scrollable and not card_id and choose is not None
    candidates = cells
    if whole:
        bottom, merged, _ = grid.scan(image, cells, expected_size, CARD_OP_MAX_SCREENS, restore=False)
        run.snap(bottom, 'deck-bottom')
        if not merged['complete']:
            return abort('牌组拼接不完整')
        candidates = merged['cards']
    if not card_id and choose is not None:
        card_id = choose(candidates)
        action.args[f'card_{kind}'] = card_id
    if not card_id:
        return abort('策略未给出目标')
    level = next((c.get('upgrade') for c in candidates if c.get('card_id') == card_id), None)

    def find(current):
        return next((c for c in current if c.get('card_id') == card_id and _level_matches(c, level)), None)

    if whole:
        cells = deck.read_card_dialog(run.shoot(), grid.area)['cards']
    target = grid.locate(image, cells, find, from_bottom=whole) if scrollable else find(cells)
    if target is None:
        return abort(f'未找到 {card_id}')
    matched, image = _edit_pick(run, grid, target, find)
    if not matched:
        return abort(f'未选中 {card_id}')
    return _edit_commit(run, kind, grid.area, image, cancelable)


def remove_card(ctx, card_id, **kw):
    return _card_op('remove', card_id, **kw)


def enhance_card(ctx, card_id, **kw):
    return _card_op('enhance', card_id, **kw)


PITEM_CENTERS = ((125, 870), (341, 870), (557, 870))
PITEM_ACQUIRE_BTN = (240, 1045, 240, 70)
PITEM_LIT_TIMEOUT, PITEM_ACQUIRE_TIMEOUT, PITEM_TRIES = 4., 5., 2
DRINK_SELECT_BOXES = ((157, 820, 285, 948), (296, 820, 424, 948), (435, 820, 563, 948))
DRINK_SELECT_MAX_TRIES = CARD_SELECT_MAX_TRIES = 8


def _button_sv(img):
    return ops.button_sv(img, PITEM_ACQUIRE_BTN)


def acquire_lit(img, base_val=None):
    return ops.orange_lit(img, PITEM_ACQUIRE_BTN, base_val)


def pitem_commit(self, index, *, shoot=None, click=None, clock=_clock, sleep=_sleep):
    if not 0 <= index < len(PITEM_CENTERS):
        raise ValueError(f'无效的 P 道具序号 {index}')
    take, send = shoot or device.screenshot, click or device.click
    image = take()
    baseline = _button_sv(image)[1]
    options = dict(shoot=take, sleep=sleep, clock=clock, use_signature=False)

    def ready(frame):
        return acquire_lit(frame, baseline)

    for _ in range(PITEM_TRIES):
        if not ready(image):
            ops.dispatch(send, PITEM_CENTERS[index])
            seen = ops.wait_change(image, done=ready, timeout=PITEM_LIT_TIMEOUT, **options)
            image = seen.img
            if not seen.changed:
                continue
        ops.dispatch(send, ops.center(PITEM_ACQUIRE_BTN))
        seen = ops.wait_change(image, roi=PITEM_ACQUIRE_BTN, timeout=PITEM_ACQUIRE_TIMEOUT, **options)
        if seen.changed:
            return True
        raise DriveTimeoutError('P 道具已提交领取，未观察到按钮变化')
    return False


def _select_reward(center, attempts, sleep):
    """未派发领取返回 False。已派发后只观察，不再选卡或点下一组奖励。"""
    from agent.production.vision.ui_templates import tpl

    def lit(image):
        return ops.orange_lit(image, ops.RECEIVE_ROI)

    disabled = tpl('InProduce.AcquireBtnDisabled')
    for _ in range(attempts):
        _tap(*center)
        frame = device.screenshot()
        if disabled.find(frame) is not None:
            sleep(.5)
            frame = device.screenshot()
        if lit(frame) and (point := ops.find_receive(frame)) is not None:
            ops._receive_once(point, lit, 3., device.screenshot, device.click, _clock, sleep)
            return True
        if disabled.find(frame) is None:
            return False
        sleep(2)
    return False


def card_select_commit(rect, *, sleep=None):
    return _select_reward(rect.center, CARD_SELECT_MAX_TRIES, sleep or _sleep)


def drink_select_can_skip(img):
    from agent.production.vision.ui_templates import tpl

    return tpl('InProduce.TextDontClaim').exists(img)


def drink_select_commit(index, *, sleep=None):
    from agent.production.vision.ocr import Box
    from agent.production.vision.ui_templates import tpl

    sleep = sleep or _sleep
    if index is not None:
        if not 0 <= index < len(DRINK_SELECT_BOXES):
            raise ValueError(f'无效的饮料序号 {index}')
        return _select_reward(Box(*DRINK_SELECT_BOXES[index]).center, DRINK_SELECT_MAX_TRIES, sleep)
    skip = tpl('InProduce.TextDontClaim').find(device.screenshot())
    if skip is None:
        return False
    _tap(*skip.center)
    sleep(.5)
    frame = device.screenshot()
    button = tpl('InProduce.ButtonDontClaim').find(frame) or tpl('InProduce.AcquireBtnDisabled').find(frame)
    if button is not None:
        _tap(*button.center)
    return True
