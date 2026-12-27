"""Bridge a registered local H.I.F. menu policy to verified, visible Hiro actions."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from hashlib import sha256

from .chinai77_hif8 import Hif8Menu
from .chinai77_bundle import public_menu


def _require(test, message):
    if not test:
        raise ValueError(message)


_HIDDEN = frozenset(('seed', 'seeds', 'rng', 'random_state', 'root', 'document', 'selection_memory',
                     'schedule', 'npc_numbers', 'npcs', 'next_task', 'teacher', 'solution', 'expected_slot'))


def _visible_only(item):
    if isinstance(item, dict):
        _require(not _HIDDEN.intersection(item), '菜单请求含未公开的内部状态')
        for value in item.values():
            _visible_only(value)
    elif isinstance(item, (list, tuple)):
        for value in item:
            _visible_only(value)


def check_resume(previous, campaign, idol):
    """Check before the alternate (non-package) resume route can acquire the controller."""
    saved = previous.get('chinai77') or {}
    if 'package' not in saved and 'consult_discard' not in saved:
        return
    current = getattr(campaign, 'package', None)
    _require(current is not None and previous.get('idol') == idol == current.idol
             and (saved.get('package') or {}).get('identity') == current.identity,
             '未结束的本机策略包任务只能由原包和原偶像继续')
    pending = saved.get('consult_discard')
    if pending is not None:
        _require(pending.get('phase') == 'verified', '咨询丢瓶尚无回执，请先核对本局')


def _stamp(data):
    keys = ('identity', 'trace', 'idol', 'model', 'roster', 'start', 'calls', 'stages', 'prior', 'last')
    blob = json.dumps({k: data.get(k) for k in keys}, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return sha256(blob.encode('utf-8')).hexdigest()


class _MenuPreview:
    """Bound local navigation between a parent card grid and its branches. No game inputs."""
    def __init__(self):
        self.parent = None
        self.cancelled = set()
        self.steps = 0

    def allowed(self, game, options, slots):
        self.steps += 1
        _require(self.steps <= 128, '菜单预览没有进展')
        task = game.s['queue'][0]
        if task['t'] == 'customize' or (task['t'] == 'target' and task.get('purpose') == 'change'):
            return [i for i in slots if i not in self.cancelled] or slots, 'parent'
        if self.parent in self.cancelled:
            slots = [i for i in slots if not options[i].get('back')]
            _require(slots, '没有可执行的子选项')
        return slots, 'child'

    def remember(self, mark, slot, op):
        if mark == 'parent':
            self.parent = slot
        elif self.parent is not None and op.get('back'):
            self.cancelled.add(self.parent)
            self.parent = None
        else:
            self.parent = None
            self.cancelled.clear()


class PackageExams:
    """Keep one search worker per exam, without keeping the menu network resident."""
    def __init__(self, menu):
        self.menu = menu
        self.idol = menu.idol
        self._active = None
        # Validate the real exam runtime before the first potentially charged operation.
        self._get()
        self.close()

    def _get(self):
        if self._active is None:
            from agent.live_decision.high_score.chinai91_battle import ExamProvider91

            self.menu.suspend()
            self._active = ExamProvider91(self.menu.package)
        return self._active

    def exam_bonuses(self, brief):
        return self._get().exam_bonuses(brief)

    def search(self, observation):
        return self._get().search(observation)

    def select_cards(self, menu):
        return self._get().select_cards(menu)

    def close(self):
        if self._active is not None:
            self._active.close()
            self._active = None


def _validate_row(row, idol, allow_discard):
    state = row['state']
    slots = row['slots']
    phase = row['stage']
    _require(phase in ('selection', 'main', 'interval') and state['idol'] == idol and
             state['produce_id'] == ('produce-007' if phase == 'selection' else 'produce-008'), '策略包与偶像或阶段不符')
    _require(len(state['queue']) == 1 and not {'rng', 'root', 'seed', 'seeds', 'schedule', 'document', 'selection_memory'}.intersection(state),
             '只允许当前可见菜单')
    _require(isinstance(slots, list) and slots and all(type(i) is int and 0 <= i < len(row['options']) for i in slots)
             and len(set(slots)) == len(slots), '菜单原槽号无效')
    for slot in slots:
        op = row['options'][slot]
        _require(not op.get('disabled') and not op.get('auto'), '不可执行的菜单选项')
        if op.get('drop_drink'):
            _require(allow_discard and state['queue'][0]['t'] == 'shop' and phase != 'interval', '策略包未启用普通咨询丢弃')
            index = op['i']
            _require(type(index) is int and 0 <= index < len(state['drinks']) and op['id'] == state['drinks'][index],
                     '丢弃瓶位与持有饮料不符')


def _checked_choice(reply, slots, model):
    values, blocked = reply.get('logits'), reply.get('blocked_slots')
    _require(reply.get('model') == model and reply.get('slots') == slots and
             all(type(i) is int for i in reply['slots']), '模型或候选原槽号不一致')
    _require(isinstance(values, list) and len(values) == len(slots) and
             all(type(n) in (float, int) and math.isfinite(n) for n in values), '菜单分数不完整')
    _require(isinstance(blocked, list) and all(type(i) is int and i in slots for i in blocked)
             and len(set(blocked)) == len(blocked), '禁用槽号异常')
    allowed = [i for i, slot in enumerate(slots) if slot not in blocked]
    choice = reply.get('slot')
    _require(allowed and type(choice) is int and choice == slots[max(allowed, key=values.__getitem__)],
             '策略包选择与合法最高分不符')
    _require(isinstance(reply.get('prior'), dict) and reply['prior'], '缺少本手历史回执')
    return reply


class PackageMenu:
    backtracks = _MenuPreview
    note_execution = Hif8Menu.note_execution

    def __init__(self, pkg):
        self.package = pkg
        self.idol = pkg.idol
        self.menu_label = pkg.menu_model
        self.allow_consult_discard = pkg.allow_consult_discard
        self.worker = self.campaign = None
        self.item_icons = []
        self.begin_page()

    def begin_page(self):
        self._day_input = None

    def _send(self, payload):
        _visible_only(payload)
        if self.worker is None:
            self.worker = self.package.open_menu()
        return self.worker.send(payload)

    def suspend(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def close(self):
        self.suspend()
        self.campaign = None

    def preflight(self, formation, state):
        _require(formation['idol']['id'] == self.idol, '开局偶像与策略包不匹配')
        reply = self._send(dict(preflight=formation, state=state))
        _require(reply.get('verified') is True, '本机策略包未确认实带编成')
        return reply

    def decide(self, row, *, start=None, prior=None, item_counters=None):
        _validate_row(row, self.idol, self.allow_consult_discard)
        request = dict(row=row, prior=prior, item_counters=item_counters or {})
        if start is not None:
            _require(start['formation']['idol']['id'] == self.idol and start['state']['idol'] == self.idol,
                     '初始记录与策略包偶像不符')
            request['start'] = start
        return _checked_choice(self._send(request), row['slots'], self.menu_label)

    def bind(self, campaign):
        _require(self.worker is None and self.campaign is None, '本机策略进程不可跨局复用')
        identity = dict(identity=self.package.identity, trace=campaign.run_trace, idol=self.idol,
                        model=self.menu_label, package_id=self.package.package_id)
        if 'package' not in campaign.details:
            initial = dict(**identity, calls=0, stages={})
            campaign.details['package'] = dict(initial, checkpoint=_stamp(initial))
        data = campaign.details['package']
        _require(all(data.get(k) == v for k, v in identity.items()) and data.get('checkpoint') == _stamp(data),
                 '策略包身份、同局记录或历史摘要不匹配')
        _require(type(data['calls']) is int and data['calls'] >= 0 and
                 data['stages'].keys() <= {'selection', 'main', 'interval'} and
                 all(type(n) is int and n > 0 for n in data['stages'].values()) and
                 sum(data['stages'].values()) == data['calls'], '本机策略分段回执不完整')
        self.campaign, self.data = campaign, data
        self._resume()

    def _resume(self):
        data = self.data
        _require(data['trace'] == self.campaign.run_trace and data['identity'] == self.package.identity
                 and data['checkpoint'] == _stamp(data), '策略包历史不属于本局或已变化')
        self.worker = self.package.open_menu()
        if data['calls']:
            _require(data['stages'].get('selection') and data.get('start') and data.get('prior')
                     and data['start']['formation'] == data['roster'], '缺少本局开局编成和菜单历史')
            reply = self._send(dict(start=data['start'], prior=data['prior'], restore=True))
            _require(reply.get('ready') is True and reply.get('model') == self.menu_label, '本机策略无法恢复菜单历史')

    def confirm_formation(self, form):
        from .chinai77_roster import preflight_formation

        _require(not self.data['calls'], '培育期间不能重设策略包编成')
        tracker = self.campaign.tracker
        before = tracker.export_state()
        try:
            self.preflight(form, preflight_formation(tracker, form))
        except Exception:
            tracker.restore_state(before)
            raise
        self.data['roster'] = deepcopy(form)
        self.data['checkpoint'] = _stamp(self.data)

    def choose(self, stage, game, slots):
        if self.worker is None:
            self.campaign.exam_provider.close()
            self._resume()
        row = public_menu(stage, game, slots, history=True)
        state = row['state']
        task = state['queue'][0]['t']
        data = self.data
        tracker = self.campaign.tracker
        start = None
        if not data['calls']:
            _require(stage == 'selection' and state['step'] == 1 and task == 'day' and data.get('roster'),
                     '请从已核验编成的选拔第一天使用本机策略包')
            initial = dict(state, memory_cards=tracker.export_state()['facts']['memory_cards'])
            start = dict(formation=data['roster'], state=initial)
        prior = data.get('prior')
        if task == 'day':
            # Unread secondary attributes can cause the same page to be scored several times.
            # All alternatives must share the same history; only a unanimous result can execute.
            if self._day_input is None:
                self._day_input = (stage, state['step'], prior)
            else:
                _require(self._day_input[:2] == (stage, state['step']), '同一页面的日期或阶段变化')
                prior = self._day_input[2]
        counters = tracker.observe_item_icons(state, self.item_icons) if task == 'day' else {}
        result = self.decide(row, start=start, prior=prior, item_counters=counters)
        if start:
            data['start'] = start
        data['calls'] += 1
        data['stages'][stage] = data['stages'].get(stage, 0) + 1
        data['prior'] = result['prior']
        game.ranking = dict(model=self.menu_label, slots=row['slots'], scores=result['logits'],
                            blocked_slots=result['blocked_slots'])
        data['last'] = dict(stage=stage, day=state['step'], menu=task, slot=result['slot'], **game.ranking)
        data['checkpoint'] = _stamp(data)
        return result['slot']
