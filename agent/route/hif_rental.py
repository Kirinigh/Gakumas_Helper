"""Explicit support-card rental for a registered H.I.F. campaign.

A list row is never sufficient evidence of what the game actually equipped.
All decisions remain scoped to this opening, until the existing AP preflight.
"""

from __future__ import annotations

import re
import json
import math
from pathlib import Path
from dataclasses import dataclass

import numpy as np

from agent.live_decision.hiro_runtime import hiro_module, hiro_route_file

from .hif_preselect import _shot, _dispatch_once

_NODE = 'ProduceHifRentalSettings'
_PREFIX = 'HIF 借卡：'
_MANUAL_SECONDS = 180
_SETTLE_SECONDS = 15
_ID = re.compile(r's_card-[123]-[0-9]{4}')
_ATTRS = {'SupportCardType_Vocal': 'Vo', 'SupportCardType_Dance': 'Da',
          'SupportCardType_Visual': 'Vi', 'SupportCardType_Assist': 'HP'}
# This model's opening estimator explicitly rejects any team outside its audited pool.
# Do not impose this release-specific contract on unrelated idols or other packages.
_HIF11 = 'sora.hif11.91.v1'
_HIF11_CARDS = frozenset(f's_card-3-{n:04}' for n in (30, 44, 46, 55, 64, 69, 70, 75, 85, 93, 97, 98, 99, 100, 111)) | {
    's_card-2-0007', 's_card-2-0062', 's_card-2-0081',
}


def _require(ok, message):
    if not ok:
        raise ValueError(_PREFIX + message)


def _stop(message):
    raise hiro_module('runtime.loop').ResumeBlocked(_PREFIX + message)


def _artwork():
    folder = hiro_route_file(Path('assets/pack/support/index.json')).parent
    index = json.loads((folder / 'index.json').read_bytes())
    with np.load(folder / 'support_features.npz', allow_pickle=False) as bank:
        return {index[k]['id']: index[k] for k in bank['keys'].tolist() if k in index}


@dataclass(frozen=True)
class Card:
    name: str
    attr: str
    limits: tuple[int, ...]


def _catalog(master, idol, model):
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
        if model == _HIF11 and sid not in _HIF11_CARDS:
            continue
        if row.get('planType') not in (plan, 'ProducePlanType_Common') or sid not in artwork:
            continue
        caps = limits.get(row.get('supportCardLevelLimitId'), {})
        if (row.get('type') not in _ATTRS or any(artwork[sid].get(k) != row.get(k) for k in ('name', 'type'))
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
    for key, threshold in (('score', .75), ('margin', .06)):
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


def rental_request(context, master, idol, package):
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
        _require(isinstance(sid, str) and _ID.fullmatch(sid), '请在「指定支援卡」中选一张卡，或填写完整卡号。')
        _require(isinstance(raw, str) and re.fullmatch(r'(?:[1-9]|[1-5][0-9]|60)?', raw),
                 '最低等级必须是 1 至 60 的整数，留空表示不限。')
    model = package.menu_model
    if model == _HIF11 and sid:
        _require(sid in _HIF11_CARDS, '当前 HIF11 仅支持下拉列表中的 18 张支援卡，请重新选择。')
    cards = _catalog(master, idol, model)
    level = int(raw or '1')
    if sid:
        _require(sid in cards, '指定卡与当前偶像方针不符，或本机图鉴无法识别。')
        _require(level <= cards[sid].limits[4], f'指定卡的最高等级为 {cards[sid].limits[4]}，请降低最低等级。')
    return RentalRequest(mode, sid, level, cards)


def announce(request, log):
    if request.mode == 'fixed':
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


def _matches_support_page(frame):
    if frame.img.shape != (1280, 720, 3) or frame.has_dialog:
        return False
    find = hiro_module('runtime.nav').find
    if any(find(frame, name) is not None for name in ('Produce.TextAPInsufficient', 'Produce.ButtonHifFinalsStart')):
        return False
    headers = [k for k in ('1', '2', '3', '4Or2')
               if find(frame, 'Produce.TextStepIndicator' + k, region=(0, 0, 340, 100)) is not None]
    return headers == ['2']


def refine_tile(image, tile, x, y, cards=None):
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

        improved = recover_level(image, tile)
        if improved is None and not tile.get('art_recovered'):
            # A strong match in the old ±8 window can still clip the level.
            # Re-anchor the same ID only, once, without using a preset level.
            from .hif_rental_art import recover_tile

            corrected = recover_tile(image, tile, x, y)
            if (_reliable(corrected) and corrected['support_card_id'] == sid
                    and corrected.get('rect') != tile.get('rect')):
                improved = recover_level(image, corrected)
                if improved is not None:
                    tile = corrected
        if (isinstance(improved, dict) and improved.get('support_card_id') == sid
                and type(improved.get('level')) is int and improved['level'] > 0
                and original_level in (None, improved['level'])
                and (original_rank is None or improved.get('breaks') in (None, original_rank))):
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
    screens = hiro_module('vision.support_screens')
    slots = board.get('slots') or ()
    if len(slots) != 5:
        return board
    current = [refine_tile(frame.img, row, x, y, cards)
               for row, (x, y) in zip(slots, screens.STEP2_TILES, strict=True)]
    slot = dict(board.get('rental') or {})
    x, y = screens.STEP2_RENTAL
    tile = slot.get('tile')
    if slot.get('empty') is True and hiro_module('runtime.opening')._next_enabled(frame, 'Produce.Step2.ButtonNext'):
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
    'rank': '第六格等级与突破数不符',
    'unsupported': '第六格不在此策略包的支持范围内',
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
                 message=f'Hiro 自动借卡，第六格识别为【{label}】Lv{level}。'))


class RentalSession:
    """One Step 2, one requested rental, at most one Next. Never falls back to Hiro."""
    def __init__(self, request, rt, set_no, reader, log):
        self.request, self.rt, self.set_no = request, rt, set_no
        self.reader, self.log = reader, log
        self.own = self.accepted = self.final = None
        self.started = self.sent = False
        self.last_view = None
        self.last_read = self.last_notice = -1000.
        self.last_issue = 'page'
        self.observation = None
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
        facts = {key: tile[key] for key in ('level', 'breaks', 'score', 'margin')
                 if type(tile.get(key)) in (int, float) and math.isfinite(tile[key])}
        key = (phase, evidence, sid, tuple(weak), facts.get('level'), facts.get('breaks'))
        now = self.rt.clock()
        if key == self.last_view and now - self.last_read < 12:
            return
        self.last_read, self.last_view = now, key
        self.log(dict(event='hif_rental_view', mode=self.request.mode, frame=self.rt.raw_device.sequence,
                      phase=phase, evidence=evidence, support_id=sid, weak_slots=weak,
                      art_recovered=tile.get('art_recovered') is True, level_recovered=tile.get('level_recovered') is True,
                      **facts))

    def _read(self, frame):
        board = _read_board(frame, self.reader)
        self.observation = board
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

    def _initial(self):
        rt, previous = self.rt, None
        end = rt.clock() + _SETTLE_SECONDS
        while rt.clock() < end:
            frame = _shot(rt)
            board = self._read(frame)
            if board is None:
                self._view('initial', 'own' if self.observation else 'page')
            if board:
                slot = board.get('rental') or {}
                tile = _rental(board)
                own = _own_ids(board)
                self._view('initial', 'empty' if slot.get('empty') is True else 'occupied' if _reliable(tile) else 'art')
                if slot.get('empty') is True or _reliable(tile):
                    key = (own, _slot(tile), tuple(slot.get('center') or ()))
                    if previous == key:
                        self.own = own
                        if self.request.support_id in own:
                            _stop('指定借卡已在自有五张支援中。请换一张借卡或调整保存的支援套组。')
                        for pos, sid in enumerate(own, start=1):
                            if sid not in self.request.cards:
                                _stop(f'第 {pos} 格自有支援 {sid} 不在当前策略包可用范围内，请核对套组和支援目录。')
                        return frame, board
                    previous = key
                else:
                    previous = None
            else:
                previous = None
            rt.sleep(.4)
        reason = _REASONS.get(self.last_issue, '第六格读数不稳定')
        _stop(f'支援编成未核实，{reason}。')

    def _open(self, frame, board):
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
        rt, request = self.rt, self.request
        manual = request.mode == 'manual'
        started = rt.clock()
        deadline = started + (_MANUAL_SECONDS if manual else _SETTLE_SECONDS)
        previous = unexpected = None
        # While the player is still browsing, wait without calling a handler
        # that might try to dismiss a dialog or change the current selection.
        occupied_since = None
        warning = None
        while rt.clock() < deadline:
            frame = _shot(rt)
            board = self._read(frame)
            tile = _rental(board) if board else None
            if board is None:
                reason = 'own' if self.observation else 'page'
            else:
                reason = _reading_issue(tile, request.cards)
            if tile and _reliable(tile) and not manual and not _same_card(tile, expected):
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
                elif manual and _same_card(tile, original):
                    reason = 'original'
                elif hiro_module('runtime.opening')._next_enabled(frame, 'Produce.Step2.ButtonNext') is None:
                    reason = 'disabled'

            if reason is None:
                # Missing breakthrough evidence must not look like a change
                # of card. Conflicting known ranks never form a stable pair.
                if (_same_card(previous, tile) and rt.clock() < deadline
                        and self._same_five_levels(board)):
                    if tile.get('breaks') is None and previous.get('breaks') is not None:
                        tile = dict(tile, breaks=previous['breaks'])
                    self._view('readback', 'confirmed')
                    return tile
                previous = dict(tile)
                self.last_own_levels = self._levels(board)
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
                        self._emit('unverified', _REASONS[reason] + '。仍在核对，请停在第 2 步，不要点「次へ」。',
                                   evidence=reason)
            rt.sleep(.5)
        detail = _REASONS.get(self.last_issue, '卡片读数未稳定')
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
        if self.started:
            _stop('重复的支援借卡请求，未再次操作。')
        self.started = True
        frame, board = self._initial()
        original = _rental(board)
        if self.request.mode == 'manual':
            self._emit('waiting', '请手动打开第六格并选好借卡，点「決定」后停在支援页。'
                       '不要点「次へ」，助手最多等 180 秒。已有借卡时请选择另一张。')
            self.accepted = self._wait_for_equipped(None, original)
        elif self.request.accepts(original):
            # The initial read already required two identical, reliable observations.
            if hiro_module('runtime.opening')._next_enabled(frame, 'Produce.Step2.ButtonNext') is not None:
                self.accepted = original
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
                or _own_ids(board) != self.own or tile['support_card_id'] in self.own):
            _stop('当前借位或五张自有支援与核验记录不符，已停止。')
        return board

    def advance(self, rt, frame, match, send):
        if self.sent:
            return False
        if rt is not self.rt or rt.screen.frame is not frame or self.accepted is None:
            _stop('支援核验记录与当前页面不一致。')
        verified = self.verify(self._read(frame))
        self._view('next', 'verified')
        point = tuple(match.rect.center)
        if not (240 <= point[0] <= 480 and 1040 <= point[1] <= 1150):
            _stop('支援页「次へ」位置不符。')

        def unchanged(current):
            self.final = verified if current is frame else self.verify(self._read(current))
            button = hiro_module('runtime.opening')._next_enabled(current, 'Produce.Step2.ButtonNext')
            if button is None or tuple(button.rect.center) != point:
                return False
            self._view('dispatch', 'verified')
            return True

        # This wraps the last edge, after Hiro's own stale-frame refresh.
        _dispatch_once(rt, point, unchanged, send)
        self.sent = True
        return True
