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


def _read_board(frame, reader):
    if not _matches_support_page(frame):
        return None
    boxes = [(text, rect) for text, _, rect in frame.boxes]
    board = reader(frame.img, boxes=boxes)
    if not board or board.get('view') != 'step2':
        return None
    return board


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

    def _emit(self, state, message, **fields):
        if self.log is not None:
            self.log(dict(event='hif_rental', mode=self.request.mode, state=state, message=message, **fields))

    def _read(self, frame):
        board = _read_board(frame, self.reader)
        if board is None:
            return None
        if board.get('number') not in (None, self.set_no) or board.get('total') not in (None, 20):
            _stop('支援套组编号变更，未继续操作。')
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
            if board:
                slot = board.get('rental') or {}
                tile = _rental(board)
                own = _own_ids(board)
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
        _stop('无法连续确认支援套组和第六格，请核对支援页。')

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
        deadline = rt.clock() + (_MANUAL_SECONDS if manual else _SETTLE_SECONDS)
        previous = last_warning = unexpected = None
        while rt.clock() < deadline:
            frame = _shot(rt)
            board = self._read(frame)
            tile = _rental(board) if board else None
            if not manual and _reliable(tile) and not _same_card(tile, expected):
                if unexpected == _identity(tile):
                    _stop('实际借卡与刚才确认的卡号、等级或突破不一致，未点「次へ」。')
                unexpected = _identity(tile)
                previous = None
                rt.sleep(.5)
                continue
            unexpected = None
            if tile and request.accepts(tile) and tile['support_card_id'] not in self.own:
                # A pre-existing rental is not proof that the player finished choosing.
                if manual and _same_card(tile, original):
                    previous = None
                elif _identity(tile) == previous and rt.clock() < deadline:
                    return tile
                else:
                    previous = _identity(tile)
            else:
                previous = None
                if manual and _reliable(tile) and tile['support_card_id'] != last_warning:
                    last_warning = tile['support_card_id']
                    self._emit('unverified', '这张借卡不在可用范围、与自有支援重复或等级未核实，仍在等待选择。')
            rt.sleep(.5)
        if manual:
            _stop('手选等待结束，未确认新的有效借卡。检查卡池和等级，保留已有借卡可用指定模式。')
        _stop('未在支援编成第六格连续核实指定借卡，未点「次へ」。')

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
            self.accepted = original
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
        point = tuple(match.rect.center)
        if not (240 <= point[0] <= 480 and 1040 <= point[1] <= 1150):
            _stop('支援页「次へ」位置不符。')

        def unchanged(current):
            self.final = verified if current is frame else self.verify(self._read(current))
            button = hiro_module('runtime.opening')._next_enabled(current, 'Produce.Step2.ButtonNext')
            return button is not None and tuple(button.rect.center) == point

        # This wraps the last edge, after Hiro's own stale-frame refresh.
        _dispatch_once(rt, point, unchanged, send)
        self.sent = True
        return True
