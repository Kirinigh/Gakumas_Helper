"""Explicit support-card rental for an ordinary H.I.F. qualifier.

A list row is never sufficient evidence of what the game actually equipped.
All decisions remain scoped to this opening, until the existing AP preflight.
"""

from __future__ import annotations

import re
import math
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass

from agent.production.paths import require_resource
from agent.production.vision import support_bank

_NODE = 'ProduceHifRentalSettings'
_PREFIX = 'HIF 借卡：'
_MANUAL_SECONDS = 180
_SETTLE_SECONDS = 15
_PAIR_SECONDS = 4
_RECHECK_SECONDS = 8
_ID = re.compile(r's_card-[123]-[0-9]{4}')
_ATTRS = {'SupportCardType_Vocal': 'Vo', 'SupportCardType_Dance': 'Da',
          'SupportCardType_Visual': 'Vi', 'SupportCardType_Assist': 'HP'}


def _require(ok, message):
    if not ok:
        raise ValueError(_PREFIX + message)


def _stop(message):
    from agent.production.runtime import loop as runtime_loop

    raise runtime_loop.ResumeBlocked(_PREFIX + message)


def _artwork():
    from agent.production.vision import support as vision_support

    folder = require_resource(Path('assets/pack/support/index.json')).parent
    keys, _, index = vision_support._read_library(folder, None)
    return {index[k]['id']: index[k] for k in keys if k in index}


@dataclass(frozen=True)
class Card:
    name: str
    attr: str
    limits: tuple[int, ...]


def _catalog(master, idol):
    rows = [row for row in master.rows('IdolCard') if row['id'] == idol]
    _require(len(rows) == 1 and rows[0].get('planType'), '无法核实偶像方针。')
    plan = rows[0]['planType']
    artwork = _artwork()
    limits = {}
    for entry in master.rows('SupportCardLevelLimit'):
        key = entry['rank']
        rank = 0 if key == 'SupportCardLevelLimitRank_Unknown' else int(key.split('__')[-1])
        if 0 <= rank <= 4:
            limits.setdefault(entry['id'], {})[rank] = entry['levelLimit']
    result = {}
    for row in master.rows('SupportCard'):
        sid = row['id']
        if row.get('planType') not in (plan, 'ProducePlanType_Common') or sid not in artwork:
            continue
        caps = limits.get(row.get('supportCardLevelLimitId'), {})
        if (row.get('type') not in _ATTRS or any(artwork[sid].get(k) != row.get(k) for k in ('name', 'type', 'rarity'))
                or len(caps) != 5 or sid in result):
            continue
        result[sid] = Card(row['name'], _ATTRS[row['type']], tuple(caps[n] for n in range(5)))
    _require(result, '缺少可核对的支援卡主表或图鉴。')
    return result


def _identity(tile):
    return (tile.get('support_card_id'), tile.get('level'), tile.get('breaks'))


def _reliable(tile):
    if (not isinstance(tile, dict) or not isinstance(tile.get('support_card_id'), str)
            or not _ID.fullmatch(tile['support_card_id'])):
        return False
    # A near tie in the illustration bank must not become an exact card match.
    for key, threshold in (('score', .75), ('margin', support_bank.TILE_GAP)):
        v = tile.get(key)
        if type(v) not in (float, int) or not math.isfinite(v) or v < threshold:
            return False
    return True


@dataclass(frozen=True)
class RentalRequest:
    mode: str
    support_id: str
    min_level: int
    cards: dict[str, Card]

    @property
    def name(self):
        return self.cards[self.support_id].name if self.support_id else ''

    def accepts(self, tile):
        if not _reliable(tile):
            return False
        sid, level, rank = _identity(tile)
        if self.support_id and sid != self.support_id:
            return False
        card = self.cards.get(sid)
        if (card is None or type(level) is not int or tile.get('attr') != card.attr
                or tile.get('attr_icon') not in (None, card.attr) or tile.get('name') not in (None, card.name)):
            return False
        if rank is not None and (type(rank) is not int or not 0 <= rank <= 4):
            return False
        return self.min_level <= level <= card.limits[rank if rank is not None else 4]


def rental_request(context, master, idol):
    """Parse only the active mode. No paths, external lookups or fuzzy name matching."""
    node = context.get_node_data(_NODE) or {}
    values = node.get('attach', {})
    _require(isinstance(values, dict), '借卡设置格式无效。')
    mode = values.get('mode', 'auto')
    if mode == 'auto':
        return None
    _require(mode in ('manual', 'fixed'), '未知借卡方式，请重新选择。')
    sid, raw = '', ''
    if mode == 'fixed':
        sid, raw = values.get('support_id', ''), values.get('min_level', '')
        _require(isinstance(sid, str) and _ID.fullmatch(sid), '请从「指定支援卡」中选择要借的支援卡。')
        _require(isinstance(raw, str) and re.fullmatch(r'(?:[1-9]|[1-5][0-9]|60)?', raw),
                 '最低等级必须是 1 至 60 的整数，留空表示不限。')
    cards = _catalog(master, idol)
    level = int(raw or '1')
    if sid:
        _require(sid in cards, '指定卡与当前偶像方针不符，或本机图鉴无法识别。')
        _require(level <= cards[sid].limits[4], f'指定卡的最高等级为 {cards[sid].limits[4]}，请降低最低等级。')
    return RentalRequest(mode, sid, level, cards)


def announce(request, log, *, preview=False):
    if preview:
        choice = f'指定【{request.name}】' if request.mode == 'fixed' else '游戏内手选'
        if request.mode == 'fixed' and request.min_level > 1:
            choice += f'，最低 Lv{request.min_level}'
        message = f'借卡设置为{choice}。本次只读预览，不会选卡或开始培育。'
    elif request.mode == 'fixed':
        level = f'，最低 Lv{request.min_level}' if request.min_level > 1 else ''
        message = f'已指定借卡【{request.name}】{level}。找不到时停止，不替换为其他卡。'
    else:
        message = '已选游戏内手选。等支援页出现借卡提示后，请自行选择第六格。'
    log(dict(event='hif_rental', state='configured', mode=request.mode, support_id=request.support_id,
             min_level=request.min_level, message=message))


def _slot(tile):
    return _identity(tile) if tile else None


def _same_card(first, second):
    if not first or not second:
        return False
    a, b = _identity(first), _identity(second)
    return a[:2] == b[:2] and (a[2] is None or b[2] is None or a[2] == b[2])


def _contradicts(tile, expected):
    """An unreadable field is not proof that the player equipped a different card."""
    return any(a is not None and b is not None and (type(a) is not type(b) or a != b)
               for a, b in zip(_identity(tile), _identity(expected), strict=True))


def _matches_support_page(frame):
    from agent.production.runtime import nav as runtime_nav

    if frame.img.shape != (1280, 720, 3) or frame.has_dialog:
        return False
    find = runtime_nav.find
    if any(find(frame, name) is not None for name in ('Produce.TextAPInsufficient', 'Produce.ButtonHifFinalsStart')):
        return False
    headers = [k for k in ('1', '2', '3', '4Or2')
               if find(frame, 'Produce.TextStepIndicator' + k, region=(0, 0, 340, 100)) is not None]
    return headers == ['2']


def refine_tile(image, tile, x, y, cards=None, *, own=False):
    """Re-read this image only. The desired card/level cannot vote for an identification."""
    if not isinstance(tile, dict):
        return tile
    original_level, original_rank = tile.get('level'), tile.get('breaks')
    if not _reliable(tile):
        from .hif_rental_art import recover_tile

        candidate = recover_tile(image, tile, x, y)
        if not _reliable(candidate):
            return tile
        if tile.get('support_card_id') not in (None, candidate['support_card_id']):
            return tile
        tile = candidate
    sid = tile['support_card_id']
    level = tile.get('level')
    card = (cards or {}).get(sid)
    if cards is not None and card is None:
        return tile
    if level is None:
        from .hif_rental_level import recover_level

        # The artwork can be rescaled or displaced relative to the fixed UI
        # labels. Check the printed digits in this frame, never copy a value
        # from a dropped rectangle. A scrolling offer has no fixed grid.
        checks = {}
        can_check_own = (own and card is not None
                         and (original_rank is None or type(original_rank) is int and original_rank == 0))

        def read(candidate):
            if x != 44:
                candidate = dict(candidate, label_rect=[x, y, 211, 118])
            if can_check_own:
                return recover_level(image, candidate, diagnostics=checks, allow_unread_breaks=True)
            return recover_level(image, candidate, diagnostics=checks)

        improved = read(tile)
        if improved is None and not checks.get('conflict') and not tile.get('art_recovered'):
            # A strong match in the old ±8 window can still clip the level.
            # Re-anchor the same ID only, once, without using a preset level.
            from .hif_rental_art import recover_tile

            corrected = recover_tile(image, tile, x, y)
            if (_reliable(corrected) and corrected['support_card_id'] == sid
                    and corrected.get('rect') != tile.get('rect')):
                improved = read(corrected)
                if improved is not None:
                    tile = corrected
        if checks.get('level_check'):
            tile = dict(tile, level_check=checks['level_check'])
        if checks.get('conflict'):
            return dict(tile, level_conflict=True)
        if (isinstance(improved, dict) and improved.get('support_card_id') == sid
                and type(improved.get('level')) is int and improved['level'] > 0):
            if improved.get('breaks') is None:
                # A verified printed level that is legal at *every* rank
                # is usable on an owned card. Never invent a rank or level.
                if (not can_check_own
                        or checks.get('level_check') != 'own_outline_ocr' or improved['level'] > min(card.limits)):
                    return dict(tile, level_check='breaks_uncertain')
                tile = dict(tile, breaks=None)
            if ((original_level is not None and (type(original_level) is not int or original_level != improved['level']))
                    or (original_rank is not None and improved.get('breaks') is not None
                        and (type(original_rank) is not int or original_rank != improved.get('breaks')))):
                return dict(tile, level_conflict=True)
            tile = dict(tile, level=improved['level'], level_recovered=True)
            if tile.get('breaks') is None and improved.get('breaks') is not None:
                tile['breaks'] = improved['breaks']
    return tile


def _read_board(frame, reader):
    if not _matches_support_page(frame):
        return None
    boxes = [(text, rect) for text, _, rect in frame.boxes]
    board = reader(frame.img, boxes=boxes)
    if not board or board.get('view') != 'step2':
        return None
    return board


def _refine_board(frame, board, cards):
    """Use the physical support grid, never a list row or a prior frame as proof."""
    from agent.production.vision import support_screens as screens
    from agent.production.runtime import opening as runtime_opening

    slots = board.get('slots') or ()
    if len(slots) != 5:
        return board
    current = [refine_tile(frame.img, row, x, y, cards, own=True)
               for row, (x, y) in zip(slots, screens.STEP2_TILES, strict=True)]
    slot = dict(board.get('rental') or {})
    x, y = screens.STEP2_RENTAL
    tile = slot.get('tile')
    if slot.get('empty') is True and runtime_opening._next_enabled(frame, 'Produce.Step2.ButtonNext'):
        # Hiro searches the entire OCR result for an empty-slot label. An unrelated
        # label cannot invalidate a strongly identified occupied sixth position.
        tile = screens.read_tile(frame.img, x, y)
    if tile:
        tile = refine_tile(frame.img, tile, x, y, cards)
        if slot.get('empty') is False or _reliable(tile):
            slot.update(tile=tile, empty=False)
    return dict(board, slots=current, rental=slot)


def _reading_issue(tile, cards):
    if not isinstance(tile, dict):
        return 'missing'
    if not _reliable(tile):
        return 'art'
    sid, level, rank = _identity(tile)
    card = cards.get(sid)
    if card is None:
        return 'unsupported'
    if (tile.get('attr') != card.attr or tile.get('attr_icon') not in (None, card.attr)
            or tile.get('name') not in (None, card.name)):
        return 'conflict'
    if tile.get('level_conflict'):
        return 'level_conflict'
    if type(level) is not int or not 1 <= level <= card.limits[4]:
        return 'level'
    if rank is not None and (type(rank) is not int or not 0 <= rank <= 4 or level > card.limits[rank]):
        return 'rank'
    return None


_REASONS = {
    'page': '未确认支援卡第 2 步',
    'own': '自有支援图案不清或重复',
    'missing': '第六格未识别到支援卡',
    'art': '第六格卡面识别不稳定',
    'level': '第六格等级未读清',
    'level_conflict': '第六格等级或突破读数有冲突',
    'own_level': '自有支援卡的等级未读清',
    'own_conflict': '自有支援卡的属性、等级或突破读数有冲突',
    'rank': '第六格等级与突破数不符',
    'unsupported': '第六格支援卡不适用于当前流派',
    'conflict': '卡面与属性读数不一致',
    'duplicate': '借卡与自有五张重复',
    'original': '借位仍与开始手选前相同',
    'disabled': '支援卡已识别，但「次へ」仍未启用',
    'unstable': '尚未得到连续一致的卡号和等级',
    'mismatch': '实际借卡与申请条件不一致',
}


def _own_ids(board):
    slots = board.get('slots') or []
    if len(slots) == 5 and all(_reliable(s) for s in slots):
        keys = tuple(row['support_card_id'] for row in slots)
        if len(set(keys)) == 5:
            return keys
    return None


def _rental(board):
    slot = board.get('rental') or {}
    return slot.get('tile') if slot.get('empty') is False else None


def _reading_facts(raw, tile):
    """Only the fixed, bounded fields needed to diagnose re-alignment."""
    from .hif_rental_level import LEVEL_CHECKS

    facts = {}
    for prefix, row in (('raw_', raw or {}), ('', tile)):
        for field, cap in (('level', 70), ('breaks', 4)):
            value = row.get(field)
            if type(value) is int and 0 <= value <= cap:
                facts[prefix + field] = value
        rect = row.get('rect')
        if (isinstance(rect, (list, tuple)) and len(rect) == 4
                and all(type(v) is int for v in rect)
                and 0 <= rect[0] <= 720 and 0 <= rect[1] <= 1280
                and rect[2] in (205, 211, 217) and rect[3] == round(118*rect[2]/211)):
            facts[prefix + 'rect'] = list(rect)
    for field in ('score', 'margin'):
        value = tile.get(field)
        if type(value) in (int, float) and -2 <= value <= 2:
            facts[field] = value
    check = tile.get('level_check')
    if isinstance(check, str) and check in LEVEL_CHECKS:
        facts['level_check'] = check
    if tile.get('level_conflict') is True:
        facts['level_conflict'] = True
    return facts


_LEVEL_DETAIL = {
    'outline_uncertain': '数字轮廓不完整',
    'breaks_uncertain': '突破标记不清',
    'attribute_missing': '属性图标不清',
    'ocr_uncertain': '文字识别置信度不足',
    'shape_conflict': '两个位置的数字不符',
    'ocr_conflict': '字形与文字识别结果不符',
    'breaks_conflict': '突破标记不一致',
    'attribute_conflict': '属性图标不一致',
    'reader_error': '本机读数模块异常',
}


def _explain(reason, board):
    message = _REASONS.get(reason, '卡片读数未稳定')
    if reason in ('level', 'level_conflict'):
        tile = _rental(board or {}) or {}
        check = tile.get('level_check')
        detail = _LEVEL_DETAIL.get(check) if isinstance(check, str) else None
        if detail:
            message += f'（{detail}）'
    return message


def preview_support(frame, request=None):
    """Single-frame diagnostics only. No device, waits, sessions or opening credentials."""
    from agent.production.vision import support_screens as screens
    from agent.production.runtime import opening as runtime_opening

    board = _read_board(frame, screens.read_support_formation)
    if board is None or len(board.get('slots') or ()) != 5:
        return dict(message='只读预览。支援页标题或卡格未读清。', evidence='page')
    raw = _rental(board)
    cards = request.cards if request is not None else None
    board = _refine_board(frame, board, cards)
    tile = _rental(board) or {}

    def number(row):
        level = row.get('level') if _reliable(row) and not row.get('level_conflict') else None
        return level if type(level) is int and 1 <= level <= 60 else None

    levels = [number(row) for row in board['slots']]
    sid, level = tile.get('support_card_id') if _reliable(tile) else None, number(tile)
    reason = None
    if not tile:
        reason = 'missing'
    elif not sid:
        reason = 'art'
    elif cards is not None:
        reason = _reading_issue(tile, cards)
        if not reason and not request.accepts(tile):
            reason = 'mismatch'
    elif level is None:
        reason = 'level_conflict' if tile.get('level_conflict') else 'level'
    elif tile.get('attr_icon') not in (None, tile.get('attr')):
        reason = 'conflict'
    own = _own_ids(board)
    if not reason and own is not None and sid in own:
        reason = 'duplicate'
    enabled = runtime_opening._next_enabled(frame, 'Produce.Step2.ButtonNext') is not None
    labels = ' / '.join(str(v) if v is not None else '?' for v in levels)
    facts = _reading_facts(raw, tile)
    message = f'只读预览。自有支援等级 {labels}。'
    if sid:
        message += f'第六格 {sid}'
        if level is not None:
            message += f' Lv{level}'
        if 'breaks' in facts:
            message += f'，{facts["breaks"]} 突'
        message += '。'
    if reason:
        message += _explain(reason, board) + '。'
    message += '「次へ」已亮。' if enabled else '未确认「次へ」可用。'
    message += '此页只供检查，正式培育可从首页开始。'
    return dict(message=message, evidence=reason or 'observed', support_id=sid, own_levels=levels,
                next_enabled=enabled, reading=facts)


def refine_automatic_support(image, board, master, idol, *, kept):
    """Only complete missing own levels and a retained, occupied sixth slot."""
    from agent.production.vision import support_screens as screens

    slots = list(board.get('slots') or ())
    if len(slots) != 5:
        return board
    pending = [i for i, row in enumerate(slots) if row.get('support_card_id')
               and row.get('level') is None and not row.get('level_conflict')]
    tile = _rental(board) if kept else None
    repair = (tile and not tile.get('level_conflict')
              and (tile.get('support_card_id') is None or tile.get('level') is None))
    if not pending and not repair:
        return board
    cards = _catalog(master, idol)

    def checked(row, point, *, own):
        result = refine_tile(image, row, *point, cards, own=own)
        if result.get('level_conflict') or _contradicts(row, result):
            # A saved own-card level cannot resolve a contradiction on the board.
            return dict(row, level_conflict=True)
        return row if _reading_issue(result, cards) else result

    for i in pending:
        slots[i] = checked(slots[i], screens.STEP2_TILES[i], own=True)
    result = dict(board, slots=slots)
    if repair:
        result['rental'] = dict(board['rental'], tile=checked(tile, screens.STEP2_RENTAL, own=False))
    return result


def note_automatic(board, log):
    """Record a final visible rental, never a candidate, player or comment."""
    tile = _rental(board)
    if not _reliable(tile) or type(tile.get('level')) is not int:
        return
    sid, level, rank = _identity(tile)
    if not 1 <= level <= 60 or (rank is not None and (type(rank) is not int or not 0 <= rank <= 4)):
        return
    label = _artwork().get(sid, {}).get('name')
    if label:
        log(dict(event='hif_rental', mode='auto', state='observed', support_id=sid, level=level, breaks=rank,
                 message=f'自动借卡，第六格识别为【{label}】Lv{level}。'))


class _MissingLabel(Exception):
    """Raised only before an input has been dispatched to the device."""


class RentalSession:
    """One Step 2, one requested rental, at most one Next. Never falls back to Hiro."""
    def __init__(self, request, rt, set_no, reader, log):
        self.request, self.rt, self.set_no = request, rt, set_no
        self.reader, self.log = reader, log
        self.own = self.accepted = self.final = None
        self.started = self.sent = self.dispatching = False
        self.recheck_until = None
        self.rechecks = 0
        self.last_view = None
        self.last_read = self.last_notice = -1000.
        self.last_issue = 'page'
        self.observation = self.raw_slot = None
        self.last_own_levels = None

    def _emit(self, state, message, **fields):
        if self.log is not None:
            self.log(dict(event='hif_rental', mode=self.request.mode, state=state, message=message, **fields))

    def _view(self, phase, evidence):
        # Log fixed categories, bounded counts and recognised support IDs. Never
        # include an image, arbitrary OCR text, a player name, or a comment.
        self.last_issue = evidence
        if self.log is None:
            return
        board = self.observation or {}
        tile = _rental(board) or {}
        weak = [i for i, row in enumerate((board.get('slots') or [])[:5], 1) if not _reliable(row)]
        sid = tile.get('support_card_id')
        if not isinstance(sid, str) or not _ID.fullmatch(sid):
            sid = None
        facts = _reading_facts(self.raw_slot, tile)
        unread = [i for i, row in enumerate((board.get('slots') or [])[:5], 1)
                  if _reliable(row) and type(row.get('level')) is not int]
        key = (phase, evidence, sid, tuple(weak), tuple(unread), facts.get('level'), facts.get('breaks'),
               facts.get('level_check'))
        now = self.rt.clock()
        if key == self.last_view and now - self.last_read < 12:
            return
        self.last_read, self.last_view = now, key
        self.log(dict(event='hif_rental_view', mode=self.request.mode, frame=self.rt.raw_device.sequence,
                      phase=phase, evidence=evidence, support_id=sid, weak_slots=weak, unread_levels=unread,
                      art_recovered=tile.get('art_recovered') is True, level_recovered=tile.get('level_recovered') is True,
                      **facts))

    def _read(self, frame):
        board = _read_board(frame, self.reader)
        self.observation = board
        self.raw_slot = _rental(board) if board else None
        if board is None:
            return None
        if board.get('number') not in (None, self.set_no) or board.get('total') not in (None, 20):
            _stop('支援套组编号变更，未继续操作。')
        if getattr(frame, 'img', None) is not None:
            self.observation = board = _refine_board(frame, board, self.request.cards)
        own = _own_ids(board)
        if own is None:
            return None
        if self.own is not None and own != self.own:
            _stop('五张自有支援卡发生变化，已停止。')
        return board

    def _own_issue(self, board):
        for row in board['slots']:
            reason = _reading_issue(row, self.request.cards)
            if reason:
                return 'own_level' if reason == 'level' and row.get('level') is None else 'own_conflict'
        return None

    def _initial(self):
        from .hif_preselect import _shot

        rt, previous = self.rt, None
        previous_seq = previous_time = None
        end = rt.clock() + _SETTLE_SECONDS
        while rt.clock() < end:
            frame = _shot(rt)
            sequence = rt.raw_device.sequence
            board = self._read(frame)
            if board is None:
                self._view('initial', 'own' if self.observation else 'page')
            if board:
                slot = board.get('rental') or {}
                tile = _rental(board)
                own = _own_ids(board)
                self._view('initial', 'empty' if slot.get('empty') is True else 'occupied' if _reliable(tile) else 'art')
                if ((slot.get('empty') is True or _reliable(tile))
                        and sequence == rt.raw_device.sequence and rt.screen.frame is frame
                        and 0 <= rt.clock() - frame.t <= 3):
                    key = (own, _slot(tile), tuple(slot.get('center') or ()))
                    if (previous == key and previous_seq + 1 == sequence
                            and 0 < frame.t - previous_time <= _PAIR_SECONDS):
                        self.own = own
                        if self.request.support_id in own:
                            _stop('指定借卡已在自有五张支援中。请换一张借卡或调整保存的支援套组。')
                        for pos, sid in enumerate(own, start=1):
                            if sid not in self.request.cards:
                                _stop(f'第 {pos} 格自有支援未能匹配当前偶像的方针或支援图鉴，请核对套组。')
                        return frame, board
                    previous, previous_seq, previous_time = key, sequence, frame.t
                else:
                    previous = None
            else:
                previous = None
            rt.sleep(.4)
        reason = _REASONS.get(self.last_issue, '第六格读数不稳定')
        _stop(f'支援编成未核实，{reason}。')

    def _open(self, frame, board):
        from .hif_preselect import _dispatch_once

        slot = board['rental']
        point = tuple(slot.get('center') or ())
        if point != (588, 906):
            _stop('未能确认第六格位置，未打开租借页。')

        def unchanged(current):
            fresh = board if current is frame else self._read(current)
            if fresh is None:
                return False
            check = fresh.get('rental') or {}
            return (tuple(check.get('center') or ()) == point and check.get('empty') is slot.get('empty')
                    and _slot(_rental(fresh)) == _slot(_rental(board)))

        _dispatch_once(self.rt, point, unchanged, lambda: self.rt.device.tap(*point))

    def _wait_for_equipped(self, expected, original):
        from agent.production.runtime import opening as runtime_opening

        from .hif_preselect import _shot

        rt, request = self.rt, self.request
        manual = request.mode == 'manual'
        started = rt.clock()
        deadline = started + (_MANUAL_SECONDS if manual else _SETTLE_SECONDS)
        previous = unexpected = None
        previous_seq = previous_time = None
        # While the player is still browsing, wait without calling a handler
        # that might try to dismiss a dialog or change the current selection.
        occupied_since = None
        warning = None
        # A complete first observation made just before the deadline still
        # deserves one fresh check. No new pair may start during this grace.
        while rt.clock() < deadline or (previous is not None and rt.clock() - previous_time < _PAIR_SECONDS):
            frame = _shot(rt)
            sequence = rt.raw_device.sequence
            board = self._read(frame)
            tile = _rental(board) if board else None
            if board is None:
                reason = 'own' if self.observation else 'page'
            else:
                reason = _reading_issue(tile, request.cards)
            if tile and _reliable(tile) and not manual and _contradicts(tile, expected):
                if unexpected == _identity(tile):
                    self._view('readback', 'mismatch')
                    _stop('实际借卡与刚才确认的卡号、等级或突破不一致，未点「次へ」。')
                unexpected = _identity(tile)
                reason = 'mismatch'
            else:
                unexpected = None
            if reason is None:
                if tile['support_card_id'] in self.own:
                    reason = 'duplicate'
                elif not request.accepts(tile):
                    reason = 'mismatch'
                elif manual and original and not _contradicts(tile, original):
                    reason = 'original'
                elif runtime_opening._next_enabled(frame, 'Produce.Step2.ButtonNext') is None:
                    reason = 'disabled'
                else:
                    reason = self._own_issue(board)

            now = rt.clock()
            if reason is None and (rt.screen.frame is not frame or sequence != rt.raw_device.sequence
                                   or not 0 <= now - frame.t <= 3):
                reason = 'unstable'

            if reason is None:
                # Missing breakthrough evidence must not look like a change
                # of card. Conflicting known ranks never form a stable pair.
                if (_same_card(previous, tile) and previous_seq + 1 == sequence
                        and 0 < frame.t - previous_time <= _PAIR_SECONDS
                        and now <= deadline + _PAIR_SECONDS
                        and self._same_five_levels(board)):
                    if tile.get('breaks') is None and previous.get('breaks') is not None:
                        tile = dict(tile, breaks=previous['breaks'])
                    self._view('readback', 'confirmed')
                    return tile
                previous = dict(tile) if now < deadline else None
                previous_seq, previous_time = sequence, frame.t
                self.last_own_levels = self._levels(board) if previous else None
                reason = 'unstable'
            else:
                previous = self.last_own_levels = None
            self._view('readback', reason)

            if manual:
                if not self.observation or (self.observation.get('rental') or {}).get('empty') is True:
                    occupied_since = None
                    if rt.clock() - started >= 15 and rt.clock() - self.last_notice >= 30:
                        self.last_notice = rt.clock()
                        self._emit('waiting_for_return', _REASONS[reason] +
                                   '。请在租借列表点「決定」后停在第 2 步，不要点「次へ」。', evidence=reason)
                elif occupied_since is None:
                    occupied_since = rt.clock()
                elif rt.clock() - occupied_since >= 3 and rt.clock() - self.last_notice >= 12:
                    # Distinguish an unreadable occupied slot from a player who has not chosen yet.
                    if reason != warning or rt.clock() - self.last_notice >= 30:
                        warning = reason
                        self.last_notice = rt.clock()
                        self._emit('unverified', _explain(reason, self.observation) + '。仍在核对，请停在第 2 步，不要点「次へ」。',
                                   evidence=reason)
            if rt.clock() >= deadline and previous is None:
                break
            rt.sleep(.25 if previous else .5)
        detail = _explain(self.last_issue, self.observation)
        if manual:
            _stop('手选等待结束，' + detail + '，未提交「次へ」。')
        _stop('未在支援编成第六格连续核实指定借卡，' + detail + '。')

    @staticmethod
    def _levels(board):
        return tuple(s.get('level') for s in board['slots'])

    def _same_five_levels(self, board):
        return all(a is None or b is None or a == b
                   for a, b in zip(self.last_own_levels, self._levels(board), strict=True))

    def choose(self):
        from agent.production.runtime import opening as runtime_opening

        if self.started:
            _stop('重复的支援借卡请求，未再次操作。')
        self.started = True
        frame, board = self._initial()
        original = _rental(board)
        if self.request.mode == 'manual':
            self._emit('waiting', '请手动打开第六格并选好借卡，点「決定」后停在支援页。'
                       '不要点「次へ」。手选限时 180 秒，临近超时只再复核一次。已有借卡时请选择另一张。')
            self.accepted = self._wait_for_equipped(None, original)
        elif self.request.accepts(original):
            # The initial read already required two identical, reliable observations.
            if (self._own_issue(board) is None
                    and runtime_opening._next_enabled(frame, 'Produce.Step2.ButtonNext') is not None):
                self.accepted = original
                self.last_own_levels = self._levels(board)
            else:
                self.accepted = self._wait_for_equipped(original, original)
        else:
            from .hif_rental_scan import pick_exact

            self._open(frame, board)
            expected = pick_exact(self.rt, self.request, log=self.log)
            if not self.request.accepts(expected):
                _stop('列表返回的卡号或等级不符合指定条件。')
            self.accepted = self._wait_for_equipped(expected, original)
        sid, level, rank = _identity(self.accepted)
        card = self.request.cards[sid]
        self._emit('verified', f'已核实第六格【{card.name}】Lv{level}。', support_id=sid, level=level, breaks=rank)
        return self.accepted

    def forbid_fallback(self, *args, **kwargs):
        _stop('核对借卡后「次へ」仍不可用，不自动改借其他卡。')

    def verify(self, board):
        tile = _rental(board) if board else None
        if (not self.request.accepts(tile) or not _same_card(self.accepted, tile)
                or _own_ids(board) != self.own or tile['support_card_id'] in self.own
                or _reading_issue(tile, self.request.cards) or self._own_issue(board)
                or self._levels(board) != self.last_own_levels):
            _stop('当前借位或五张自有支援与核验记录不符，已停止。')
        return board

    def _before_next(self, frame, phase):
        board = self._read(frame)
        if board is not None:
            tile = _rental(board)
            reason = _reading_issue(tile, self.request.cards)
            own_issue = self._own_issue(board)
            # Only an absent level on the same board permits another read.
            # A conflict, changed ID, or different page must stop immediately.
            if (reason in (None, 'level') and own_issue in (None, 'own_level')
                    and (reason is None or tile.get('level') is None)
                    and not _contradicts(tile, self.accepted)
                    and not _contradicts(self.raw_slot or {}, self.accepted) and self._same_five_levels(board)
                    and (reason or own_issue)):
                self._view(phase, reason or own_issue)
                raise _MissingLabel
        verified = self.verify(board)
        self._view(phase, 'verified')
        return verified

    def advance(self, rt, frame, match, send):
        from .hif_preselect import _dispatch_once

        if self.sent or self.dispatching:
            return False
        if rt is not self.rt or rt.screen.frame is not frame or self.accepted is None:
            _stop('支援核验记录与当前页面不一致。')
        if self.recheck_until is not None and rt.clock() >= self.recheck_until:
            _stop('提交前仍未读清支援等级，未点「次へ」。')
        point = tuple(match.rect.center)
        if not (240 <= point[0] <= 480 and 1040 <= point[1] <= 1150):
            _stop('支援页「次へ」位置不符。')

        def unchanged(current):
            from agent.production.runtime import opening as runtime_opening

            fresh = verified if current is frame else self._before_next(current, 'dispatch')
            button = runtime_opening._next_enabled(current, 'Produce.Step2.ButtonNext')
            if button is None or tuple(button.rect.center) != point:
                return False
            if self.recheck_until is not None and rt.clock() >= self.recheck_until:
                return False
            self.final = fresh
            self.dispatching = True
            return True

        # This wraps the last edge, after Hiro's own stale-frame refresh.
        try:
            verified = self._before_next(frame, 'next')
            _dispatch_once(rt, point, unchanged, send)
        except _MissingLabel:
            if self.dispatching:
                raise
            self.rechecks += 1
            if self.recheck_until is None:
                self.recheck_until = rt.clock() + _RECHECK_SECONDS
                self._emit('rechecking', '提交前支援等级暂时未读清，正在原页重新核对。请不要点「次へ」。')
            if self.rechecks > 3 or rt.clock() >= self.recheck_until:
                _stop('提交前仍未读清支援等级，未点「次へ」。')
            return False  # Hiro's next_step loop will supply a new frame.
        self.sent = True
        return True

    def advance_next(self, runtime, frame, indicator, match, step):
        from agent.production.runtime import opening

        def send():
            return opening._tap_next_once(runtime, frame, indicator, match, step)

        return self.advance(runtime, frame, match, send) if step == 2 else send()


@contextmanager
def bind_rental(rt, request, set_no, log, *, check=None):
    """Run the selected rental between the normal support check and Step 2 Next."""
    from agent.production.vision import support_screens
    from agent.production.produce import formation_steps
    from agent.production.runtime import opening

    def read_support(image, *, boxes):
        return support_screens.read_support_formation(image, boxes=boxes, notify=False)

    session = RentalSession(request, rt, set_no, read_support, log)

    def checked(image, plan, number, **kw):
        result = (check or formation_steps.check_support)(image, plan, number, **kw)
        # A previous occupant can already have enabled Next. Resolve the user's
        # explicit choice even when the ordinary automatic picker would skip it.
        session.choose()
        return result

    with formation_steps.bind(check_support=checked), opening.bind(
        next_once=session.advance_next, rental_pick=session.forbid_fallback,
    ):
        yield session
