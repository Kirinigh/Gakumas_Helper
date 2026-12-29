"""Optional page advice, following Hiro df0d2ae9 ProduceProxy (AGPL-3.0-or-later).

The caller selects pages and owns the already opened client. Only the host
resolves a suggestion to this observation, executes it and records the receipt.
"""
from __future__ import annotations

import math
import logging
from enum import Enum
from typing import Any
from dataclasses import field, replace, dataclass

from agent.production.contracts import Action, Decision, ActionKind
from agent.production.contracts.base import _encode

from .plugin_gate import ALLOWED_KINDS

_log = logging.getLogger(__name__)
_EVENTS = {
    'STUDY': 'choices', 'OUTING': 'choices', 'EVENT_CHOICE': 'choices',
    'NIA_SALES_PLACE': 'places', 'NIA_SALES_EVENT': 'choices',
}
_REWARDS = {'SELECT_CARD': ('card_id',), 'SELECT_DRINK': ('drink_id',), 'SELECT_PITEM': ('item_id', 'id', 'name')}
PAGES = frozenset({'ACTION_SELECT', 'CONSULT', 'HIF_ROUND_INTERVAL', *_EVENTS, *_REWARDS})


@dataclass(frozen=True)
class ProducePolicy:
    """Explicit, page-scoped selection. No transport, discovery or device access."""

    client: Any
    pages: frozenset[str]
    modes: frozenset[str] | None = None
    options: dict = field(default_factory=dict)
    timeout_s: float = 60.0

    def __post_init__(self):
        object.__setattr__(self, 'pages', frozenset(self.pages))
        if self.modes is not None:
            object.__setattr__(self, 'modes', frozenset(self.modes))
        if not self.pages <= PAGES:
            raise ValueError('unsupported cultivation advice page')
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError('invalid cultivation advice timeout')


# Keep positions in arrays even when an observation is not representable.
# Only the public contract crosses this boundary, never actor objects or images.
_DROP = object()


def _plain(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    if isinstance(value, dict):
        return {str(k): item for k, v in value.items() if (item := _plain(v)) is not _DROP}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [None if item is _DROP else item for item in map(_plain, value)]
    return _DROP


def _available(row):
    return (isinstance(row, dict) and row.get('available', True) and row.get('enabled', True)
            and not any(row.get(k) for k in ('disabled', 'blocked', 'locked', 'purchased', 'used', 'exchanged')))


def _index(value, count):
    if type(value) is not int or value < 0 or (count is not None and value >= count):
        raise ValueError('invalid position')
    return value


def _one(rows, index):
    # Shop and event indices are identifiers. Gaps are not compacted.
    hits = [row for pos, row in enumerate(rows)
            if isinstance(row, dict) and row.get('index', row.get('slot', pos)) == index]
    return hits[0] if len(hits) == 1 and _available(hits[0]) else None


def _matches(args, row, keys):
    return all(key not in args or (type(args[key]) is type(row.get(key)) and args[key] == row.get(key))
               for key in keys)


def _shop(host, page, state, action):
    from agent.production.state.produce import SELECTION

    from .decision_common import _affordable

    fields, produce = state.page_fields, state.produce or {}
    interval = page == 'HIF_ROUND_INTERVAL'
    ending = action.kind in (ActionKind.INTERVAL_END, ActionKind.SHOP_END) and not action.args
    if not ending and action.kind not in (ActionKind.INTERVAL_BUY, ActionKind.SHOP_BUY):
        return None
    args = action.args
    if set(args) - {'index', 'price', 'card_id', 'drink_id', 'upgrade'}:
        return None  # Services and refreshes stay with the host.
    if interval:
        from agent.production.produce.interval import find_item

        from .interval_choices import _stock, _purchase

        ps, _ = host._interval_state(state)
        shelf = fields.get('interval') or {}
        if ps is None:
            return Action(action.kind) if ending else None
        points = ps.produce_point
        target, reserve = host._interval_recovery(ps, (shelf.get('recover') or {}).get('price_per_2hp'))
        if ending:
            host._interval_ledger_for(ps, points)
            host.interval_target_hp = target
            return Action(action.kind)
        index = _index(args.get('index'), None)
        item = find_item(fields, index)
        # Only the built-in route may address an unlabelled grid slot.
        if _one(_stock(shelf), index) is None:
            return None
    else:
        ps = host.produce_state(state)
        if ps is None:
            return Action(action.kind) if ending else None
        shelf = fields.get('shelf') or ()
        points = fields.get('produce_point')
        source = state.source_of('produce.produce_point')
        if points is None and (source is None or source.seq >= state.seq):
            points = produce.get('produce_point')
        if type(points) is not int:
            return Action(action.kind) if ending else None
        ps = replace(ps, produce_point=points)
        visit = host._consult_visit(state, ps, shelf, fields.get('services') or {})
        if ending:
            return Action(action.kind)
        index = _index(args.get('index'), None)
        item = _one(shelf, index)
        reserve = 0
        if ps.mode == SELECTION:
            known = 'deck' not in host.unknown_fields(state, ps) and bool(ps.deck)
            reserve, _ = host._guidance_reserve(ps, known)
        points = min(points, visit['p'])
    if not _available(item) or item.get('index') != index or not (item.get('card_id') or item.get('drink_id')):
        return None
    if not _matches(args, item, ('price', 'card_id', 'drink_id', 'upgrade')):
        return None
    if (type(points) is not int or type(item.get('price')) is not int or item['price'] < 0
            or not _affordable(item, points - reserve)):
        return None
    if item.get('drink_id') and host._consult_free_slots(state, ps) <= 0:
        return None
    # Only register the proposed expense. The next observation settles it.
    if interval:
        ledger = host._interval_ledger_for(ps, points)
        host.interval_target_hp = target
        return _purchase(None, ledger, index, item, points)
    visit['last'] = dict(label=item.get('name') or item.get('card_id') or item['drink_id'],
                         cost=item['price'], index=index)
    return Action(action.kind, {'index': index})


def _bound_action(host, page, state, action, n_options):
    """Reconstruct one current page intent. No coordinates or follow-up plan."""
    fields, args = state.page_fields, action.args
    if action.kind not in ALLOWED_KINDS[page]:
        return None
    if page in ('CONSULT', 'HIF_ROUND_INTERVAL'):
        return _shop(host, page, state, action)
    if page == 'ACTION_SELECT' and action.kind is ActionKind.PRODUCE_NEXT:
        rows = [row for row in fields.get('options') or ()
                if _available(row) and row.get('option') == args.get('option')
                and _matches(args, row, ('attr', 'sp'))]
        if len(rows) != 1:
            return None
        row = rows[0]
        target = Action.produce_next(row['option'], attr=row.get('attr'), sp=row.get('sp'),
                                     select_number=row.get('select_number'))
        if args.keys() <= target.args.keys() and _matches(args, target.args, args):
            return target
    if page in _EVENTS and action.kind is ActionKind.EVENT_SELECT and set(args) == {'select'}:
        index = _index(args['select'], n_options)
        if _one(fields.get(_EVENTS[page]) or (), index):
            return Action.event_select(index)
    if page == 'SELECT_DRINK':
        if action.kind is ActionKind.EXCLUDE_CARD and set(args) == {'pick_index'} and _index(args['pick_index'], 1) == 0:
            return Action.exclude_card(0)
        if host._drink_holding(state, host.produce_state(state))[2]:
            return None  # A full inventory needs the host's replacement decision.
    if page in _REWARDS and action.kind is ActionKind.ACTIVATE_EFFECT:
        picks = args.get('pick_indexes')
        keys = _REWARDS[page]
        if not isinstance(picks, list) or len(picks) != 1 or set(args) - {'pick_indexes', *keys, 'upgrade'}:
            return None
        index = _index(picks[0], n_options)
        if page == 'SELECT_PITEM':
            row = _one(fields.get('pitems') or (), index)
        else:
            rows = fields.get('candidates') or ()
            row = rows[index] if index < len(rows) else None
        if (_available(row) and any(row.get(key) for key in keys) and row.get('index', index) == index
                and row.get('slot', index) == index and _matches(args, row, (*keys, 'upgrade'))):
            return Action.activate_effect(index)
    return None


class ProduceSession:
    """One begin/end pair per bound cultivation, including in-process recovery."""

    def __init__(self, policy: ProducePolicy):
        self.policy = policy
        self.begun = self.failed = False
        self.last_page = None
        self.results = []
        self.result_open = False

    def observe(self, page, fields):
        # Same two result pages as Hiro plugin_record. Do not replay prior
        # segments or export leaderboard entries or local trace locations.
        if page != self.last_page:
            self.result_open = False
        self.last_page = page
        if page not in ('HIF_EXAM_RESULT', 'HIF_FINALS_RANKING'):
            return
        result = {k: v for k, v in fields.items() if k not in ('entries', 'page') and v is not None}
        if result:
            if self.result_open:
                self.results[-1].update(result)
            else:
                self.results.append({**result, 'page': page})
                self.result_open = True

    def _call(self, method, params):
        return self.policy.client.call('produce.' + method, _plain(params), self.policy.timeout_s)

    def decide(self, page, state, n_options, kw, *, context, invalid, mode, host):
        policy = self.policy
        if self.failed or page not in policy.pages:
            return None, None
        if policy.modes is not None and not {mode, (state.produce or {}).get('mode')} & policy.modes:
            return None, None
        if not self.begun:
            try:
                ctx = {**context(), 'options': policy.options}
                # Hiro ProduceProxy.begin resets only the owned process restart
                # count, once for this segment. Title recovery stays in scope.
                reset = getattr(policy.client, 'reset_budget', None)
                if callable(reset):
                    reset()
                self._call('begin', {'context': _encode(ctx)})
            except Exception:
                self.failed = True
                return None, '外部培育策略初始化失败，本段沿用内置策略'
            self.begun = True
        try:
            result = self._call('decide', {
                'page': page, 'state': replace(state, hidden={}).to_dict(),
                'n_options': n_options, 'kw': _encode(kw),
            })
            if result is None:
                return None, None
            if not isinstance(result, dict):
                raise ValueError('invalid response')
            proposed = Decision.from_dict(result).validate()
            action = _bound_action(host, page, state, proposed.action, n_options)
            if action is None:
                raise ValueError('unavailable choice')
            # The built-in actor interprets some warning text and candidates as
            # fallback actions. Never forward those controls or fabricated receipts.
            decision = Decision(action, '外部培育策略建议', 'plugin', proposed.confidence,
                                plugin='external', decider=page.lower())
            if invalid(page, decision, n_options, kw) is not None:
                raise ValueError('invalid page choice')
            return decision, None
        except TimeoutError:
            return None, '外部培育策略超时，本页沿用内置策略'
        except Exception:
            return None, '外部培育建议不可用，本页沿用内置策略'

    def end(self):
        if self.begun:
            self.begun = False
            try:
                self._call('end', {'result': {
                    'final_page': self.last_page, 'results': self.results,
                    'last_result': self.results[-1] if self.results else None,
                }})
            except Exception:
                _log.warning('外部培育策略结束通知失败，保留宿主结算结果')
