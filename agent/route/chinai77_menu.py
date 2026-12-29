"""Translate a visible H.I.F. choice to a rule77 menu and bind its original slot.

No solver state transitions, screenshots or input here. The tracker owns facts
confirmed by previous steps. A menu, including any uncommitted customization
preview, lives only for this call. Returning None leaves the page to Hiro.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from itertools import product
from collections import Counter
from dataclasses import replace

from agent.production import contracts

_IDOL = 'i_card-kcna-3-014'
_SELECTION = 'produce-007'
_MAIN = 'produce-008'
_INTERVAL = 'HIF_ROUND_INTERVAL'
_TARGETS = {'SKILL_CARD_REMOVAL': 'delete', 'SKILL_CARD_ENHANCE': 'upgrade'}
_CHANGE_1 = 'SKILL_CARD_CHANGE_1'
_CHANGE_2 = 'SKILL_CARD_CHANGE_2'
_AXES = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}
_ROLES = {'training': 'lesson', 'class': 'school', 'gift': 'present', 'outing': 'activity',
          'shop': 'shop', 'special_guidance': 'customize', 'rest': 'refresh'}
PAGES = frozenset({
    'ACTION_SELECT', 'STUDY', 'OUTING', 'EVENT_CHOICE', 'SELECT_PITEM',
    'SELECT_CARD', 'SELECT_DRINK', 'PDRINK_MAX', 'CONSULT', _INTERVAL, 'SPECIAL_GUIDANCE', _CHANGE_1, _CHANGE_2, *_TARGETS,
})


class _MenuReread(ValueError):
    """Incomplete observations on pages with a built-in Hiro reread."""


def _require(condition, reason='菜单字段缺失或冲突'):
    if not condition:
        raise ValueError(reason)


def _number(value):
    _require(type(value) is int and value >= 0)
    return value


def _id(value):
    _require(isinstance(value, str) and value.strip())
    return value


def _unique(rows):
    rows = list(rows)
    _require(len(rows) == 1, '目标须能唯一定位')
    return rows[0]


def _card_key(row):
    return _id(row['card_id']), _number(row['upgrade'])


def _indices(rows, field, n=None):
    # Hiro's ledger looks up the selected row by list offset, even when
    # the actual input driver looks up that same row by its explicit index.
    _require(rows and (n is None or len(rows) == _number(n)))
    _require(all(_number(item[field]) == i for i, item in enumerate(rows)))


def _interval_target(slot, deck, upgradable):
    """Rule 77 numbers deck instances independently of Hiro's visible grid."""
    _require(_number(slot) in (2, 3, 8), '轮间目标槽位错误')
    upgrade = slot == 8
    options = [dict(n=c['n']) for c in sorted(deck, key=lambda c: c['n']) if not upgrade or upgradable(c)]
    options.append(dict(n=None))
    return dict(t='interval_target', purpose='upgrade' if upgrade else 'change', slot=slot), options


class _Menu:
    def __init__(self, s, task, options, quotes):
        self.s = {**s, 'queue': [task]}
        self.d = SimpleNamespace(models={'interval': {'stamina_per_10p': 2}})
        self._options = options
        self._quotes = quotes

    def options(self):
        return self._options

    def _deck(self):
        return self.s['deck']

    def _customize_choices(self, card, raise_up=False):
        return self._quotes(card, raise_up=raise_up)


class _Page:
    def __init__(self, page, state, n_options, kw, tracker, policy):
        self.page, self.state, self.fields = page, state, state.page_fields
        self.n, self.kw, self.tracker, self.policy = n_options, kw, tracker, policy
        self.contracts = contracts
        self.path = []
        self.preview = []
        # The author's back edges are local to an unsubmitted menu preview.
        factory = getattr(policy, 'backtracks', None)
        self.backtracks = factory() if factory else None
        origin = state.page.name
        self.mode = state.produce['mode']
        # Hiro normally keeps idol_card_id in the active formation/profile.
        # The tracker must independently bind this run to the correct idol.
        idol = getattr(tracker, 'idol_id', _IDOL)
        _require(self.mode in (_SELECTION, _MAIN) and state.produce.get('idol_card_id') in (None, idol), '非适用编成')
        _require(origin == page or (page in _TARGETS and origin == 'CONSULT'), f'观测页与决策页不一致（{origin} → {page}）')
        _require(state.pending_page is None, '页面尚未稳定')
        self.guidance_window = (self.mode == _SELECTION and page == 'SPECIAL_GUIDANCE'
                                and self.fields.get('view') == 'select' and self.fields.get('scrollable') is True
                                and self.fields.get('complete') is False and bool(self.fields.get('cards')))
        if page == _CHANGE_1:
            self.check_change_grid()
            if self.fields.get('complete') is not True:
                state = replace(state, page_fields={**self.fields, 'complete': True})
        elif page == 'PDRINK_MAX':
            from agent.route.chinai77_state import overflow_rows

            held = overflow_rows(self.fields, state.produce.get('drinks'), state.produce.get('drink_capacity'))
            _require(held is not None, '满栏持有饮料识别不完整')
            self.fields = {**self.fields, 'held': held, 'complete': True}
            state = replace(state, page_fields=self.fields)
        elif self.guidance_window:
            # Hiro's read_special_guidance sets complete = not scrollable.
            # The cards here are the current viewport, never a deck review.
            # Build from the verified deck and bind only actionable cells below.
            state = replace(state, page_fields={k: v for k, v in self.fields.items() if k != 'complete'})
        else:
            _require(self.fields.get('complete') is not False, '当前菜单识别未完成')
        self.stage = 'selection' if self.mode == _SELECTION else 'main'
        if page == _INTERVAL or (page == 'PDRINK_MAX' and kw.get('chinai_shelf') == _INTERVAL):
            _require(self.mode == _MAIN)
            self.stage = 'interval'
        if page in ('SELECT_DRINK', 'PDRINK_MAX'):
            state = self.drink_observation(state)
        s = tracker.build(state, stage=self.stage, page=page)
        _require(s['idol'] == idol and s.get('produce_id', self.mode) == self.mode, '编成或阶段不匹配')
        self.s = {**s, 'shop': dict(s['shop'])}
        self.step = _number(s['step'])
        _require(1 <= self.step <= (20 if self.mode == _SELECTION else 9))
        _require(page != _INTERVAL or self.step == 8, '轮间缺少已确认的 R1 接续')
        _require(_number(s['stamina']) <= _number(s['max_stamina']) and s['max_stamina'] > 0)
        _number(s['pp'])
        self.cards = {_number(c['n']): c for c in s['deck']}
        _require(len(self.cards) == len(s['deck']))
        self.screen_quotes = {}

    def drink_observation(self, state):
        """The pop-up reads held now. The prior HUD can predate rewards."""
        held = self.fields['held']
        if held:
            _indices(held, 'index')
        _require(isinstance(held, list) and (self.page == 'PDRINK_MAX' or all(not r.get('partial') for r in held)),
                 '持有饮料识别不完整')
        seen = [_id(r['drink_id']) for r in held]
        old = state.produce.get('drinks')
        if old is not None:
            known = [d.get('drink_id') if isinstance(d, dict) else d for d in old]
            if known != seen:
                stamp = state.sources.get('produce.drinks')
                _require(stamp and stamp.seq < state.seq and len(seen) >= len(known), '持有饮料读数冲突或缺格')
        _require(self.fields.get('drinks', seen) == seen, '本页饮料读数冲突')
        return replace(state, page_fields={**self.fields, 'drinks': seen})

    def action(self, kind, **args):
        return self.contracts.Action(getattr(self.contracts.ActionKind, kind), args)

    def choose(self, task, options, *, masked=()):
        original = [i for i, op in enumerate(options) if not op.get('disabled') and not op.get('auto')]
        slots = [i for i in original if i not in masked]
        _require(slots, '没有可执行选项')
        game = _Menu(self.s, task, options, self.quotes)
        if self.backtracks:
            previous = slots
            slots, mark = self.backtracks.allowed(game, options, slots)
            original = [i for i in original if i not in previous or i in slots]
        # The model attends to the other options. Filter the scores, not
        # the original observation (e.g. the third recovery in sample 096).
        game.scoring_slots = original
        slot = self.policy.choose(self.stage, game, list(slots))
        if hasattr(game, 'ranking'):
            candidates = []
            for index in original:
                op = options[index]
                row = dict(op)
                if (card := self.cards.get(op.get('n'))) is not None:
                    row.update(card=card['id'], upgrade=card['up'], customize=card['cz'])
                if 'pick' in op and 'cands' in task:
                    row['candidate'] = task['cands'][op['pick']]
                if index in masked:
                    row['masked'] = masked[index] if isinstance(masked, dict) else 'not_executable'
                candidates.append(row)
            self.preview.append(dict(task=task, options=candidates, selected=slot, **game.ranking))
        if type(slot) is int and isinstance(masked, dict) and slot in masked:
            raise ValueError(masked[slot])
        _require(type(slot) is int and slot in slots, '模型返回了非法槽位')
        if self.backtracks:
            self.backtracks.remember(mark, slot, options[slot])
        self.path.append(f"{task['t']}[{slot}]")
        return options[slot]

    def run(self):
        if self.page == 'ACTION_SELECT':
            return self.day()
        if self.page in ('SELECT_CARD', 'SELECT_DRINK'):
            return self.offer()
        if self.page == 'PDRINK_MAX':
            return self.discard()
        if self.page == 'SELECT_PITEM':
            return self.pitem()
        if self.page in ('STUDY', 'OUTING', 'EVENT_CHOICE'):
            return self.suggest()
        if self.page in _TARGETS:
            return self.target(_TARGETS[self.page])
        if self.page == _CHANGE_1:
            return self.change_start()
        if self.page == _CHANGE_2:
            return self.change_finish()
        if self.page == 'SPECIAL_GUIDANCE':
            return self.customize()
        if self.page == 'CONSULT':
            return self.shop()
        if self.page == _INTERVAL:
            return self.interval()
        return None

    def full(self):
        drinks, capacity = self.s['drinks'], _number(self.s['drink_limit'])
        _require(0 < capacity and len(drinks) <= capacity and all(_id(x) for x in drinks))
        return len(drinks) == capacity

    def check_hud(self):
        _require(self.fields['complete'] is True and not self.fields.get('dialog'), '货架不完整或有弹窗')
        for key, fact in [('produce_point', 'pp'), ('stamina', 'stamina')]:
            _require(_number(self.fields[key]) == self.s[fact], '当前体力或 P 点不一致')
            source = self.state.sources.get('produce.' + key)
            _require(not source or source.seq == self.state.seq, '当前资源读数过期')
        # HUD often shows only current HP. Max HP is a run-level fact.
        maximum = self.fields.get('max_stamina')
        if maximum is None:
            maximum = self.state.produce.get('max_stamina')
        if maximum is not None:
            _require(_number(maximum) == self.s['max_stamina'], '体力上限与已确认记录不一致')

    def stock(self, rows):
        _indices(rows, 'index', 8)
        interval = self.stage == 'interval'
        roles = ('card', 'card', 'change', 'change', 'card', 'card', 'drink', 'drink') if interval else ('card',) * 4 + ('drink',) * 4
        shelf = []
        for row, role in zip(rows, roles, strict=True):
            _require(row['kind'] == role and type(row['purchased']) is bool)
            if row['purchased'] and (row.get('price') is None or not (row.get('card_id') or row.get('drink_id'))
                                     or role != 'drink' and row.get('upgrade') is None):
                # Sold cells can lose their ID or price. They keep occupying a slot.
                shelf.append(dict(what=role, bought=True))
                continue
            key, up = (_id(row['drink_id']), 0) if role == 'drink' else _card_key(row)
            shelf.append(dict(what=role, id=key, up=up, price=_number(row['price']), bought=row['purchased']))
        self.s['shop']['shelf'] = shelf
        return shelf

    def shop(self):
        self.check_hud()
        pf, s = self.fields, self.s
        _require(pf['drinks'] == s['drinks'])
        if pf.get('drink_capacity') is not None:
            _require(_number(pf['drink_capacity']) == s['drink_limit'])
        full = self.full()
        _require(not pf.get('drinks_full') or full)
        shelf = self.stock(pf['shelf'])
        refresh = _number(pf['rerolls_left'])
        _require(refresh == s['shop']['refresh'])
        task = dict(t='shop', rolls=_number(s['visit']['rolls']), used=[])
        opts = [dict(buy=i, disabled=item['bought'] or item['price'] > s['pp']) for i, item in enumerate(shelf)]
        for kind in ('upgrade', 'delete'):
            row = pf['services'][kind]
            _require(type(row['available']) is bool)
            if row.get('used') is True:
                task['used'].append(kind)
            price = _number(row['price'])
            opts.append(dict(service=kind, price=price, disabled=not row['available'] or kind in task['used'] or price > s['pp']))
        opts.extend([dict(refresh=True, disabled=refresh == 0), dict(leave=True)])
        # Hiro _consult_drinks: at capacity 交換する is disabled. The
        # PDRINK_MAX reward dialog cannot make a shelf purchase executable.
        masked = set(range(4, 8)) if full else set()
        if self.kw.get('chinai_strict') is True and getattr(self.policy, 'allow_consult_discard', False) is True:
            from .consult_discard import can_discard, discard_args

            # Append after the twelve original slots. Never repurpose a store
            # purchase or a reward overflow as a voluntary inventory operation.
            if self.kw.get('chinai_discard_pending') or not can_discard(s):
                masked.update(range(len(opts), len(opts) + len(s['drinks'])))
            opts.extend(dict(drop_drink=True, i=i, id=key) for i, key in enumerate(s['drinks']))
        op = self.choose(task, opts, masked=masked)
        if op.get('drop_drink'):
            return self.action('DISCARD_DRINK', **discard_args(s, op['i']))
        if 'buy' in op:
            return self.action('SHOP_BUY', index=op['buy'])
        if op.get('refresh'):
            return self.action('REROLL', scope='consult')
        if op.get('leave'):
            return self.action('SHOP_END')
        # The executor invokes SKILL_CARD_* after scanning the entire dialog.
        if op['service'] == 'delete':
            return self.action('SHOP_BUY', service='delete')
        return self.action('SHOP_UPGRADE_CARD')

    def interval(self):
        self.check_hud()
        iv, s = self.fields['interval'], self.s
        rows = []
        for group, role in [('cards', 'card'), ('changes', 'change'), ('drinks', 'drink')]:
            for item in iv[group]:
                _require(item.get('kind', role) == role)
                rows.append(dict(item, kind=role))
        shelf = self.stock(sorted(rows, key=lambda x: x['index']))
        up, cz, heal, refresh = iv['upgrade'], iv['customize'], iv['recover'], iv['refresh']
        up_left, cz_left = _number(up['left']), _number(cz['left'])
        _require(up_left <= 1 and cz_left <= 2 and up['available'] is (up_left > 0))
        _require(type(heal['available']) is bool and type(refresh['available']) is bool)
        _require(_number(heal['price_per_2hp']) == 10)
        # Entering customization costs nothing. Its selected branch is billed separately.
        shelf.extend([dict(what='upgrade', price=_number(up['price']), bought=False),
                      dict(what='customize', price=0, bought=False), dict(what='stamina', price=10, bought=False)])
        task = dict(t='interval', rolls=_number(s['visit']['rolls']), upgrades=1 - up_left, customized=2 - cz_left)
        cost = _number(refresh['price'])
        _require(cost > 0)
        # Hiro's old default positions reverse cards 4/5 and changes 2/3.
        # Only a physical cell read from this shelf can open the change grid.
        masked = {}
        for item in iv['changes']:
            center = item.get('center')
            if (self.kw.get('chinai_shelf') != _INTERVAL
                    or not (center and len(center) == 2 and all(_number(x) > 0 for x in center))):
                masked[item['index']] = '轮间交换缺少实际位置'
        if self.full():
            # Like Hiro's interval.shelf_value, spend only free drink slots.
            masked.update(dict.fromkeys((6, 7), '饮料持有已达上限'))
        if self.kw.get('chinai_customize') is not True:
            masked[9] = '轮间定制执行未接通'
        # Older DEFAULT_CENTERS put change cells in positions 4/5.
        for item in iv['cards']:
            center = item.get('center')
            if item['index'] in (4, 5) and not (center and len(center) == 2 and all(_number(x) > 0 for x in center)):
                masked[item['index']] = '轮间购卡缺少实际位置'

        def choose_interval():
            pp, hp = self.s['pp'], self.s['stamina']
            budget = pp - (10 if not hp else 0)
            opts = []
            for i, item in enumerate(shelf):
                disabled = item['bought'] or item['price'] > (pp if i == 10 else budget)
                if i == 8:
                    disabled |= not up_left
                elif i == 9:
                    disabled |= not cz_left
                elif i == 10:
                    disabled |= not heal['available'] or hp == s['max_stamina']
                opts.append(dict(slot=i, disabled=disabled))
            opts.extend([dict(refresh=True, cost=cost, disabled=not refresh['available'] or cost > budget),
                         dict(leave=True, disabled=not hp)])
            return self.choose(task, opts, masked=masked)

        op = choose_interval()
        while 'slot' in op and shelf[op['slot']]['what'] in ('change', 'upgrade', 'customize'):
            slot = op['slot']
            role = shelf[slot]['what']
            if role == 'customize':
                custom = self.customize()
                if custom is not None:
                    return custom
                selected = None
            else:
                task_target, options = _interval_target(slot, self.cards.values(), self.tracker.upgradable)
                selected = self.choose(task_target, options)['n']
            if selected is None:
                # Returning from a free preview commits nothing. Preserve
                # the model's complete shelf and exclude only its decline.
                masked[slot] = '轮间服务已返回'
                op = choose_interval()
                continue
            old = self.cards[selected]
            if role == 'upgrade':
                _unique(c for c in self.cards.values() if c['id'] == old['id'])
                return self.action('INTERVAL_UPGRADE_CARD', card_id=old['id'], upgrade=old['up'])
            _unique(c for c in self.cards.values() if (c['id'], c['up']) == (old['id'], old['up']))
            new = shelf[slot]
            inherited = old['up']
            _require((new['id'], inherited) in self.tracker.cards, '换入卡无法核对继承强化')
            return self.action('INTERVAL_BUY', service='change', index=slot, price=new['price'],
                               remove_card_id=old['id'], remove_upgrade=old['up'], instance=old['n'],
                               card_id=new['id'], upgrade=inherited)
        if op.get('leave'):
            return self.action('INTERVAL_END')
        if op.get('refresh'):
            return self.action('REROLL', scope='interval')
        slot = op['slot']
        role = shelf[slot]['what']
        if role in ('card', 'drink'):
            return self.action('INTERVAL_BUY', index=slot)
        if role == 'stamina':
            return self.recover(choose_interval)
        raise ValueError('无法识别的轮间服务')

    def recover(self, choose_interval):
        # Pinned produce.interval._recover_times supports up to 20 increments
        # per dialog, each worth 2 HP for 10 P. No other purchase is pre-issued.
        start = self.s
        limit = min(20, start['pp'] // 10, (start['max_stamina'] - start['stamina'] + 1) // 2)
        _require(limit > 0)
        target = min(start['stamina'] + 2, start['max_stamina'])
        try:
            for bought in range(1, limit):
                self.s = {**start, 'stamina': target, 'pp': start['pp'] - bought * 10}
                try:
                    next_choice = choose_interval()
                except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                    break
                if next_choice.get('slot') != 10:
                    self.path.pop()  # this choice needs a fresh, post-purchase observation
                    break
                target = min(target + 2, start['max_stamina'])
        finally:
            self.s = start
        return self.action('INTERVAL_BUY', service='recover', target_hp=target)

    def target(self, kind):
        pf = self.fields
        upgrade = kind == 'upgrade'
        shop = self.state.page.name == 'CONSULT'
        task = dict(t='target', purpose=kind)
        if shop:
            service = pf['services'][kind]
            price = _number(service['price'])
            _require(price <= self.s['pp'] and service['available'] is True and not service.get('used'))
            task.update(purpose='shop_' + kind, price=price)
        else:
            _require(type(pf['cancelable']) is bool and pf.get('confirm') is None and pf.get('agree') is not False)
        cards = [self.cards[n] for n in sorted(self.cards) if not upgrade or self.tracker.upgradable(self.cards[n])]
        _require(pf.get('deck_complete') is not False and pf['cards'])
        visible = Counter(_card_key(c) for c in pf['cards'])
        _require(visible == Counter((c['id'], c['up']) for c in self.cards.values()))
        enabled = {_card_key(c) for c in pf['cards'] if not c.get('dimmed') and c.get('available') is not False}
        cards = [c for c in cards if (c['id'], c['up']) in enabled]
        options = [dict(n=c['n']) for c in cards]
        if shop or pf['cancelable']:
            options.append(dict(n=None))
        op = self.choose(task, options)
        action = 'ENHANCE_CARD' if upgrade else 'REMOVE_CARD'
        if op['n'] is None:
            return self.action(action, cancel=True)
        card = self.cards[op['n']]
        # Hiro's shop callback accepts only the card ID and records the form
        # actually removed. Identical, immutable trouble cards are fungible.
        copies = [c for c in self.cards.values() if c['id'] == card['id']]
        if shop and not upgrade and self.tracker.identical_trouble(copies):
            rows = [r for r in pf['cards'] if r['card_id'] == card['id']]
            _require(all(not r.get('dimmed') and r.get('available') is not False and not r.get('customized')
                         for r in rows))
            return self.action(action, card_id=card['id'], upgrade=card['up'])
        _unique(copies)
        row = _unique(c for c in pf['cards'] if _card_key(c) == (card['id'], card['up']))
        return self.action(action, card_id=card['id'], upgrade=card['up'], index=_number(row['index']))

    def quotes(self, card, raise_up=False):
        quotes = self.tracker.customize_choices(self.s, card, raise_up=raise_up)
        result = []
        for key, level, price in quotes:
            _require(_number(level) == 1 + dict(card['cz']).get(key, 0))
            observed = self.screen_quotes.get((card['n'], key, level))
            if observed is not None:
                if not observed['available']:
                    continue
                price = observed['price']
            result.append((_id(key), level, _number(price)))
        _require(len({q[0] for q in result}) == len(result))
        return result

    def guidance_rows(self):
        pf = self.fields
        _require((pf['complete'] is True or self.guidance_window) and pf['view'] == 'select'
                 and _number(pf['produce_point']) == self.s['pp'])
        rows = pf['cards']
        _require(len({_number(row['index']) for row in rows}) == len(rows))
        if self.guidance_window:
            _require(Counter(_card_key(row) for row in rows) <= Counter((c['id'], c['up']) for c in self.cards.values()),
                     '定制画面与已核牌组不符')
        visible = {}
        for row in rows:
            key = _card_key(row)
            _require(type(row['available']) is bool)
            if not row['available']:
                continue
            matched = [c for c in self.cards.values() if (c['id'], c['up']) == key]
            if self.guidance_window and len(matched) > 1:
                # A second copy may be in the same row or below the fold.
                # Neither can be assigned an instance by its position alone.
                continue
            card = _unique(matched)
            _require(card['n'] not in visible)
            offers = row['customizations']
            _require(len({_number(o['item_index']) for o in offers}) == len(offers))
            _require(len({_id(o['id']) for o in offers}) == len(offers))
            for offer in offers:
                if offer.get('source') == 'screen':
                    _require(type(offer['available']) is bool)
                    level = 1 + dict(card['cz']).get(offer['id'], 0)
                    self.screen_quotes[card['n'], offer['id'], level] = offer
            visible[card['n']] = row
        _require(visible or not self.guidance_window, '当前定制页没有可绑定的牌')
        return visible

    def customize_target(self, visible, left, used):
        interval = self.stage == 'interval'
        task = dict(t='customize_pick_card') if interval else dict(t='customize', left=left, cards=used)
        options, masked = [], set()
        for n in sorted(self.cards):
            if not interval and n not in visible:
                continue
            if quotes := self.quotes(self.cards[n], raise_up=interval):
                if not interval and all(price > self.s['pp'] for _, _, price in quotes):
                    # The only edge in that child would be Back.
                    masked.add(len(options))
                options.append(dict(n=n, disabled=not interval and not left and n not in used))
        options.append(dict(n=None) if interval else dict(leave=True))
        return self.choose(task, options, masked=masked)

    def customize_branch(self, card, visible):
        interval = self.stage == 'interval'
        task = dict(t='customize_pick', n=card['n'])
        if interval:
            task['interval'] = True
        budget = self.s['pp'] - (10 if interval and not self.s['stamina'] else 0)
        options = []
        for key, level, price in self.quotes(card, raise_up=interval):
            if not interval:
                offer = _unique(o for o in visible[card['n']]['customizations'] if o['id'] == key)
                _require(offer.get('available') is not False)
            options.append(dict(cz=key, lv=level, price=price, disabled=price > budget))
        options.append(dict(back=True))
        return self.choose(task, options)

    def customization_binding(self, card, interval):
        copies = [c for c in self.cards.values() if (c['id'], c['up']) == (card['id'], card['up'])]
        if interval and len(copies) > 1:
            # Hiro sees the customization badge, not the solver handle.
            marked = bool(card['cz'])
            matches = [c for c in copies if bool(c['cz']) == marked]
            if marked:
                _unique(matches)
            return dict(customized=marked, matching_copies=len(matches))
        _unique(copies)
        return {}

    def customize(self):
        interval = self.stage == 'interval'
        if interval:
            _require(self.kw.get('chinai_customize') is True, '轮间定制执行未接通')
        visible = {} if interval else self.guidance_rows()
        used = list(self.s['visit']['cards'])
        _require(len(set(used)) == len(used) and all(_number(n) in self.cards for n in used))
        left = _number(self.fields['interval']['customize']['left'] if interval else self.fields['cards_left'])
        _require(left <= 2)
        while True:
            choice = self.customize_target(visible, left, used)
            if choice.get('leave'):
                return self.action('CUSTOMIZE_END')
            if interval and choice['n'] is None:
                return None
            _require(choice['n'] is not None, '定制选卡返回货架')
            _require(self.kw.get('chinai_customize') is True, '定制执行未接通')
            n = choice['n']
            card = self.cards[n]
            binding = self.customization_binding(card, interval)
            pick = self.customize_branch(card, visible)
            if not pick.get('back'):
                break
            if interval:
                return None
            _require(self.backtracks, '定制分支返回选卡')
        deck_index = self.s['deck'].index(card)
        key = pick['cz']
        prices = [pick['price']]
        args = dict(card_id=card['id'], upgrade=card['up'], deck_index=deck_index, instance=n, customize_id=key)
        if interval:
            # Return to the shelf for fresh counts and applied upgrade after one purchase.
            args.update(service='customize', **binding)
            if used == [n] and card['cz']:
                # The interval marks the current card カスタマイズ中.
                # Its menu can still sell another level of the same effect.
                args['continuing'] = True
        else:
            row = visible[n]
            item = _unique(o for o in row['customizations'] if o['id'] == key)
            args.update(card_index=row['index'], item_index=item['item_index'])
            # Hiro commits the same-card levels in a single menu visit. Project
            # only explicit costs and the pending levels into a private copy.
            # Never commit the preview, or carry another card/branch forward.
            if n not in used:
                _require(left > 0)
                used = [*used, n]
                left -= 1
            while pick['lv'] < 3:
                pending = [[k, v] for k, v in card['cz'] if k != key] + [[key, pick['lv']]]
                card = {**card, 'cz': pending}
                self.cards[n] = card
                self.s = {**self.s, 'pp': self.s['pp'] - pick['price'],
                          'deck': [self.cards[c['n']] for c in self.s['deck']]}
                if not any(k == key and cost <= self.s['pp'] for k, _, cost in self.quotes(card)):
                    break
                if self.customize_target(visible, left, used).get('n') != n:
                    break
                more = self.customize_branch(card, visible)
                if more.get('cz') != key:
                    break
                prices.append(more['price'])
                pick = more
        return self.action('INTERVAL_BUY' if interval else 'CUSTOMIZE_CARD', **args,
                           target_level=pick['lv'], levels=len(prices), prices=prices, price=sum(prices))

    def offer_kind(self):
        option = self.s['visit'].get('option')
        if option == 'class':
            return 'school' if self.mode == _MAIN else ('school1' if self.step < 7 else 'school3')
        if option == 'outing':
            return 'activity' if self.mode == _MAIN else ('activity2' if self.step < 13 else 'activity3')
        if option == 'gift':
            return 'present'
        return self.s['visit'].get('kind')

    def check_change_grid(self):
        _require(self.kw.get('chinai_change') is True, '换牌回执接续未接通')
        rows = self.fields['candidates']
        _indices(rows, 'index', self.n)
        _indices(rows, 'slot')
        _require(len(rows) in (3, 4) and all(_card_key(row)[1] == 0 for row in rows), '换入候选或强化识别不全')
        # Pinned vision/deck.py declares only three-column grids complete.
        # GKH also binds the fourth (event) column by its actual A/M center.
        if len(rows) == 3:
            _require(self.fields['complete'] is True, '换牌三列候选未完整识别')
        xs, ys = zip(*(row['center'] for row in rows), strict=True)
        _require(all(_number(x) < 720 for x in xs) and all(_number(y) < 1280 for y in ys), '换牌候选超出画面')
        _require(max(ys) - min(ys) <= 20 and all(b - a >= 100 for a, b in zip(xs, xs[1:])), '换牌候选未定位到同一行')

    def exchangeable(self, card):
        # Hiro can remove an explicit row. Identical untouched copies leave
        # the same deck, but a custom branch cannot be inferred from position.
        copies = [c for c in self.cards.values() if (c['id'], c['up']) == (card['id'], card['up'])]
        return len(copies) == 1 or all(not c['cz'] for c in copies)

    def change_control(self, option, old=None):
        # The upstream change handler admits only ChangeCard until its final
        # column dispatch. The scoped executor issues and records the actual
        # Reroll or ExcludeCard instead, without entering the second grid.
        op = 'reroll' if option.get('reroll') else 'exclude'
        _require(op in self.kw.get('chinai_change_controls', ()), '本次换牌没有可用的重抽或排除')
        data = dict(stage=1, change_control=op, step=self.step, produce_id=self.mode)
        if old is not None:
            data['preview'] = dict(n=old['n'], id=old['id'], up=old['up'])
        if op == 'exclude':
            index = _number(option['exclude'])
            data.update(pick_index=index, excluded_card=self.fields['candidates'][index]['card_id'])
        return self.action('CHANGE_CARD', **data)

    def change_start(self):
        # Rule77 decides what to remove first. Hiro opens the replacement
        # grid first, so resolve both choices now and retain the target only
        # through a successful stage-1 receipt owned by the route.
        s = self.s
        for key, field in [('reroll', 'rerolls_left'), ('exclude', 'excludes_left')]:
            if self.fields.get(field) is not None:
                s[key] = _number(self.fields[field])
            _number(s[key])
        valid = {'ProduceCardCategory_ActiveSkill', 'ProduceCardCategory_MentalSkill'}
        cats = {(row['id'], row['upgradeCount']): row['category'] for row in self.tracker.master.catalog.rows('ProduceCard')}
        targets = [dict(n=n) for n, c in sorted(self.cards.items()) if cats[c['id'], c['up']] in valid]
        _require(targets, '没有换出目标')
        candidates = [list(_card_key(row)) for row in self.fields['candidates']]
        common = dict(cands=candidates, rolls=_number(s['visit']['rolls']))
        if self.offer_kind() is not None:
            common.update(kind=self.offer_kind())
        rerolls = [dict(reroll=True, disabled=not s['reroll'])]
        rerolls.extend(dict(exclude=i, disabled=not s['exclude']) for i in range(len(candidates)))
        prior = self.kw.get('chinai_change_previous') or {}
        controls = set(self.kw.get('chinai_change_controls', ())).difference(prior.get('unavailable', ()))
        reserved = {i for i in range(len(rerolls)) if ('exclude' if i else 'reroll') not in controls}
        strict = self.kw.get('chinai_strict') or self.backtracks
        choices = targets + [dict(n=None, **r) for r in rerolls]
        masked = set()
        if strict:
            masked.update(len(targets) + i for i in reserved)
            for index, target in enumerate(targets):
                card = self.cards[target['n']]
                if (card['up'] not in (0, 1) or not self.exchangeable(card)
                        or not any((key, card['up']) in cats for key, _ in candidates)):
                    masked.add(index)
        options = [dict(pick=i) for i in range(len(candidates))] + rerolls + [dict(back=True)]
        preview = prior.get('preview')
        resume = None
        if preview and prior.get('step') == self.step and prior.get('produce_id') == self.mode:
            item = self.cards.get(preview['n'])
            if (item and all(item[k] == v for k, v in preview.items()) and self.exchangeable(item)
                    and any((key, item['up']) in cats for key, _ in candidates)):
                resume = dict(n=preview['n'])
        while True:
            op = resume or self.choose(dict(t='target', purpose='change', **common), choices, masked=masked)
            resume = None
            if op['n'] is None:
                return self.change_control(op)
            old = self.cards[op['n']]
            _require(self.exchangeable(old), '换出牌定制分支不唯一')
            unavailable = set()
            if strict:
                unavailable.update(len(candidates) + i for i in reserved)
                if not self.backtracks:
                    unavailable.add(len(options) - 1)
                unavailable.update(i for i, (key, _) in enumerate(candidates) if (key, old['up']) not in cats)
            task = dict(t='offer', what='card', change=old['n'], back=True, **common)
            pick = self.choose(task, options, masked=unavailable)
            if not (pick.get('back') and self.backtracks):
                break
        if 'pick' not in pick:
            return self.change_control(pick, old)
        new = candidates[pick['pick']][0]
        _require((new, old['up']) in cats and old['up'] in (0, 1), '换牌后强化形态不明')
        return self.action('CHANGE_CARD', stage=1, pick_index=pick['pick'], card_id=new, upgrade=old['up'],
                           remove_card_id=old['id'], remove_upgrade=old['up'], instance=old['n'], step=self.step, produce_id=self.mode)

    def change_finish(self):
        args, pf = self.kw.get('chinai_change'), self.fields
        _require(isinstance(args, dict) and args.get('stage') == 1 and not args.get('cancel'), '缺少同次选中换入卡的成功回执')
        _require(args['produce_id'] == self.mode and _number(args['step']) == self.step, '换牌回执阶段不一致')
        _require(pf.get('deck_complete') is True and pf.get('agree') is not False and not pf.get('confirm'), '换出牌组未核实')
        old = self.cards[_number(args['instance'])]
        key = (_id(args['remove_card_id']), _number(args['remove_upgrade']))
        _require((old['id'], old['up']) == key and _number(args['upgrade']) == old['up'], '换出目标或强化形态已变')
        _require(Counter(_card_key(c) for c in pf['cards']) == Counter((c['id'], c['up']) for c in self.cards.values()), '换出页牌组与账本不符')
        _require(self.exchangeable(old), '换出牌定制分支不唯一')
        rows = [c for c in pf['cards'] if _card_key(c) == key]
        if len(rows) > 1:
            _require(not any(c.get('customized') or c.get('customize') or c.get('cz') for c in rows),
                     '换出页同名牌存在定制分支')
        row = next((c for c in rows if not c.get('dimmed') and c.get('available') is not False), None)
        _require(row is not None, '换出卡当前不可选')
        self.path.append('换入回执已核对')
        return self.action('CHANGE_CARD', stage=2, remove_card_id=old['id'], remove_upgrade=old['up'],
                           remove_index=_number(row['index']), card_id=_id(args['card_id']), upgrade=old['up'])

    def offer(self):
        pf, s = self.fields, self.s
        rows = pf['candidates']
        _indices(rows, 'slot', self.n)
        card = self.page == 'SELECT_CARD'
        candidates = [list(_card_key(r)) if card else [_id(r['drink_id']), 0] for r in rows]
        task = dict(t='offer', what='card' if card else 'drink', cands=candidates)
        opts = [dict(pick=i) for i in range(len(rows))]
        if card:
            task['rolls'] = _number(s['visit']['rolls'])
            source = self.offer_kind()
            if source is not None:
                task['kind'] = source
            s['reroll'], s['exclude'] = _number(pf['rerolls_left']), _number(pf['excludes_left'])
            opts.append(dict(reroll=True, disabled=not s['reroll']))
            opts.extend(dict(exclude=i, disabled=not s['exclude']) for i in range(len(rows)))
        else:
            # Only Hiro's full-bar handler owns discard_then_receive. The ordinary
            # SELECT_DRINK handler can execute a pick or a skip, never a swap.
            swapping = self.kw.get('chinai_full_bar') is True
            early_swap = swapping and self.kw.get('chinai_strict') and self.full()
            _require(early_swap or swapping == bool(pf.get('full')), '饮料满栏入口和当前画面不符')
            _require([_id(row['drink_id']) for row in pf['held']] == s['drinks'])
            _require(not swapping or self.full(), '饮料容量和持有数不符')
            if self.full():
                _require(self.kw.get('can_skip') is True, '满栏且没有可见的跳过按钮')
                opts.append(dict(decline=True))
        op = self.choose(task, opts)
        if not card and swapping:
            if op.get('decline'):
                return self.action('DISCARD_DRINK', discard=[], receive=False)
            slot = op['pick']
            return self.discard_choice(rows[slot]['drink_id'], pick_index=slot)
        if 'pick' in op:
            _require(card or not self.full(), '满栏换瓶需要 Hiro 确认换入及换出目标')
            return self.contracts.Action.activate_effect(op['pick'])
        if op.get('decline'):
            return self.contracts.Action.exclude_card(0)
        if 'exclude' in op:
            return self.contracts.Action.exclude_card(op['exclude'])
        return self.action('REROLL')

    def discard(self):
        pf = self.fields
        _require(pf['complete'] is True)
        _require([_id(r['drink_id']) for r in pf['held']] == self.s['drinks'])
        if len(pf.get('incomings') or []) > 1:
            return self.multiple_drinks(pf['incomings'])
        _require(self.full())
        new = _id(pf['incoming']['drink_id'])
        if pf.get('incomings') is not None:
            _require(_unique(pf['incomings'])['drink_id'] == new)
        _require(pf.get('select_left') in (None, 0))
        return self.discard_choice(new)

    def multiple_drinks(self, rows):
        """Collapse the author's take/discard decisions into one Hiro checkbox operation."""
        _indices(rows, 'index')
        offered = [_id(r['drink_id']) for r in rows]
        held = self.fields['held']
        capacity = self.s['drink_limit']
        free = capacity - len(held)
        _require(0 <= free < len(offered) and self.fields.get('select_left') in (None, free))
        if self.fields.get('incoming'):
            _require(self.fields['incoming'].get('drink_id') == offered[-1])
        bag = [('held', r['index'], r['drink_id'], r.get('visible') is not False) for r in held]
        for index, incoming in enumerate(offered):
            self.s['drinks'] = [row[2] for row in bag]
            last = index + 1 == len(offered)
            must_fill = len(bag) + len(offered) - index == capacity
            task = dict(t='drink_choice', id=incoming, of=offered, last=last)
            options = [dict(take=take, id=incoming, last=last) for take in (True, False)]
            if not self.choose(task, options, masked={1: '残す requires a full bar'} if must_fill else ())['take']:
                continue
            if len(bag) == capacity:
                opts = [dict(i=i) for i in range(capacity)] + [dict(i=capacity, decline=True)]
                op = self.choose(dict(t='discard', new=incoming), opts,
                                 masked={i: 'offscreen' for i, row in enumerate(bag) if not row[3]})
                if op.get('decline'):
                    continue
                bag.pop(op['i'])
            bag.append(('new', index, incoming, True))
        _require(len(bag) == capacity)
        kept = {i for side, i, _, _ in bag if side == 'held'}
        take = [i for side, i, _, _ in bag if side == 'new']
        return self.action('DISCARD_DRINK', discard=[r['index'] for r in held if r['index'] not in kept],
                           receive=bool(take), receive_indexes=take)

    def discard_choice(self, new, **context):
        held = self.fields['held']
        opts = [dict(i=i) for i in range(len(held))]
        opts.append(dict(i=len(opts), decline=True))
        hidden = [i for i, row in enumerate(held) if row.get('visible') is False]
        op = self.choose(dict(t='discard', new=new), opts, masked=hidden)
        receive = not op.get('decline')
        return self.action('DISCARD_DRINK', receive=receive, discard=[op['i']] if receive else [], **context)

    def lesson(self, attr, row, calendar):
        days = self.state.produce.get('lessons') or {}
        known = [r for r in days.get(self.step, days.get(str(self.step), ())) if r['main'] == attr]
        if len(known) > 1:
            raise _MenuReread(f'{attr} 公开课日程有 {len(known)} 项')
        lesson = known[0] if known else {}
        sub = lesson.get('sub') or row.get('sub')
        _require(sub is None or sub in _AXES and sub != attr, '公开课副属性矛盾')
        hints = [v for v in (row.get('sp'), lesson.get('sp')) if v is not None]
        _require(all(type(v) is bool for v in hints))
        hp = row.get('hp_cost')
        if hp is not None:
            _number(hp)
        # Use the printed base gains before growth, Wappen and attribute caps.
        candidates = [r for r in self.tracker.master.table('ProduceStepOpenLesson')
                      if r['id'] in calendar['open_lesson_ids'] and (hp is None or r['stamina'] == hp)
                      and all(('-sp-' in r['id']) == flag for flag in hints)]
        labels = []
        for axis in ([sub] if sub else [a for a in _AXES if a != attr]):
            entries = [r for r in candidates if r['id'].endswith('-sub_' + axis.lower())]
            if len(entries) != 1:
                raise _MenuReread(f'{attr} 公开课体力={hp} SP={hints} 副属性={axis} 匹配 {len(entries)} 项')
            entry, = entries
            sp = '-sp-' in entry['id']
            label = (f"{'SP ' if sp else ''}{attr}+{entry['mainParameter']} {axis}+{entry['subParameter']} "
                     f"星+{entry['star']} 体力-{entry['stamina']}")
            labels.append(label)
        return labels, sp, self.s['stamina'] < entry['stamina']

    def day(self):
        from agent.production.state.context import schedule

        calendar = schedule(self.mode).stage(self.step)
        _require(calendar['kind'] == 'choice')
        visible = self.fields['options']
        if self.n is not None:
            _require(len(visible) == _number(self.n))
        rows = {(r['option'], r.get('attr')): r for r in visible}
        _require(len(rows) == len(visible))
        kinds = list(calendar['options'])
        missing = self.s['max_stamina'] - self.s['stamina']
        if missing:
            kinds.append('rest')
        else:
            # The button can still be visible at full stamina. Rule 77 has
            # no recovery option at cap, so it has no solver slot either.
            rows.pop(('rest', None), None)
        options, actions = [], {}
        for kind in kinds:
            for attr in (_AXES if kind in ('class', 'training') else (None,)):
                row = rows.pop((kind, attr))
                labels, sp, disabled = [''], None, False
                if kind == 'training':
                    labels, sp, disabled = self.lesson(attr, row, calendar)
                elif kind == 'gift':
                    labels = ['技能卡 饮料 P点+80']
                elif kind == 'rest':
                    gain = min(missing, self.s['max_stamina'] // 2)
                    if row.get('hp_gain') is not None:
                        _require(_number(row['hp_gain']) == gain)
                    labels = [f'体力+{gain}']
                disabled = disabled or row.get('disabled') or row.get('available') is False or kind in self.fields.get('declined_options', ())
                op = dict(do=_ROLES[kind], disabled=bool(disabled))
                if attr:
                    op['attr'] = _AXES[attr]
                options.append([dict(op, label=label) for label in labels])
                actions[op['do'], op.get('attr')] = self.contracts.Action.produce_next(kind, attr=attr, sp=sp)
        _require(not rows)
        # The visible buttons give HP/SP, but may omit secondary attributes.
        # The schedule has exactly two possible secondaries per axis. Never
        # commit one as an observation, or use a majority vote.
        choices = set()
        for menu in product(*options):
            op = self.choose(dict(t='day'), list(menu))
            choices.add((op['do'], op.get('attr')))
            _require(len(choices) == 1, '公开课副属性未知，不同合法组合的模型决策不一致')
        if len(self.path) > 1:
            self.path = [f'{self.path[0]} 副属性未知，{len(self.path)} 种组合一致']
        return actions[_unique(choices)]

    def effect_labels(self, rows):
        # Only rule77's numeric, card and drink tokens have meaning here.
        values = {'VocalAddition': 'Vo', 'DanceAddition': 'Da', 'VisualAddition': 'Vi',
                  'ProducePointAddition': 'P点', 'StaminaRecoverFix': '体力'}
        rewards = {'ProduceResourceType_ProduceDrink': '饮料', 'ProduceResourceType_ProduceCard': '技能卡'}
        effects = {r['id']: r for r in self.tracker.master.catalog.rows('ProduceEffect')}
        labels = {}
        for row in rows:
            parts = []
            for key in row['produceEffectIds']:
                effect = effects[key]
                kind = effect['produceEffectType'].removeprefix('ProduceEffectType_')
                if kind in values:
                    parts.append(f"{values[kind]}+{_number(effect['effectValueMin'])}")
                elif kind == 'ProduceRewardSet':
                    parts.append(rewards.get(effect['produceResourceType'], ''))
            labels[row['id']] = ' '.join(parts)
        return labels

    def plan_number(self):
        plan = re.fullmatch(r'ProducePlanType_Plan([123])', self.tracker.idol['planType'])
        _require(plan is not None, '未识别当前偶像的方针')
        return plan[1]

    def suggestion_ids(self):
        master = self.tracker.master
        if self.page == 'EVENT_CHOICE':
            # A generic dialog or line of dialogue is not an event ID. The
            # pinned SupportCard table has no multi-suggestion rows today.
            detail = _id(self.fields['detail_id'])
            levels = {r['id']: r['level'] for r in self.s['supports']}
            _unique(r for r in master.table('ProduceEventSupportCard')
                    if r['produceStepEventDetailId'] == detail and r['supportCardId'] in levels
                    and levels[r['supportCardId']] >= r['supportCardLevel'])
            details = [r for r in master.table('ProduceStepEventDetail') if r['id'] == detail]
        else:
            selection = self.mode == _SELECTION
            if self.page == 'STUDY':
                attr = _AXES[self.s['visit']['attr']]
                plan = self.plan_number()
                prefix = f'event-detail-school-{attr}-003-produce_008-plan{plan}-'
                if selection:
                    stage = {3: '1st', 6: '1st', 10: '3rd', 17: '3rd'}[self.step]
                    prefix = f'event-detail-school-{attr}-003-produce_007-plan{plan}-before_{stage}-'
                else:
                    _require(self.step in (1, 4))
            elif selection:
                stage = {5: '2nd', 8: '2nd', 14: '3rd', 16: '3rd'}[self.step]
                prefix = f'event-detail-activity-003-produce_007-before_{stage}-'
            else:
                _require(self.step == 3)
                prefix = 'event-detail-activity-003-produce_008-'
            details = [r for r in master.table('ProduceStepEventDetail') if r['id'].startswith(prefix)]
        # Different stories may lead to one identical ordered set of choices.
        ids = _unique({tuple(r['produceStepEventSuggestionIds']) for r in details})
        _require(len(set(ids)) == len(ids) and len(ids) > 1)
        return ids

    def change_confirm(self):
        """A visible random replacement, independent of the two selection grids."""
        from agent.route.chinai77_state_master import text_key

        choices = self.fields['choices']
        if len(choices) != 2:
            return None
        labels = [text_key(c.get('text', '')) for c in choices]
        yes = [i for i, text in enumerate(labels) if text in ('チェンジする', '交換する', '変更する', '入れ替える')]
        no = [i for i, text in enumerate(labels) if text in ('チェンジしない', '交換しない', '変更しない', '入れ替えない', 'やめる')]
        if not yes or not no:
            return None
        ordered = [choices[_unique(ix)] for ix in (yes, no)]
        effects = [ordered[0].get('effect')]
        if self.fields.get('selected') == yes[0]:
            effects.append(self.fields.get('effect'))
        text = _unique({text_key(e) for e in effects if e})
        match = re.fullmatch(r'「?(.+?)」?(?:→|を)「?(.+?)」?(?:に(?:チェンジ|交換|変更)(?:する)?)?', text)
        _require(match, '随机换牌前后卡名未读全')
        before, after = match.groups()
        names = {(row['id'], row['upgradeCount']): text_key(row['name'])
                 for row in self.tracker.db.rows('ProduceCard')}
        old = [c for c in self.cards.values() if names[c['id'], c['up']] == before]
        _require(old and self.exchangeable(old[0]), '随机换出实例不明')
        new = _unique({key for (key, up), name in names.items() if name == after and up == 0})
        options = [dict(take=i == 0, disabled=c.get('available') is False or bool(c.get('disabled')))
                   for i, c in enumerate(ordered)]
        choice = self.choose(dict(t='change_confirm', n=old[0]['n'], new=new), options)
        action = self.contracts.Action.event_select(yes[0] if choice['take'] else no[0])
        if choice['take']:
            action.args['chinai_change_review'] = True
        return action

    def suggest(self):
        pf = self.fields
        _require(pf['complete'] is True and not pf.get('dialogue_only'))
        _indices(pf['choices'], 'index', self.n)
        if self.page == 'EVENT_CHOICE' and (change := self.change_confirm()):
            return change
        ids = self.suggestion_ids()
        choices = {r['id']: r for r in self.tracker.master.table('ProduceStepEventSuggestion') if r['id'] in ids}
        labels = self.effect_labels(choices.values())
        task = dict(t='suggest')
        if self.page != 'EVENT_CHOICE':
            task['kind'] = 'school' if self.page == 'STUDY' else 'activity'
        opts = []
        for sid, visible in zip(ids, pf['choices'], strict=True):
            g = choices[sid]
            _require(visible.get('sid', sid) == sid)
            _require(visible['trouble'] is (g['produceCardId'] == 'p_card-00-acc-0_002'))
            hp, points = _number(g['stamina']), _number(g['producePoint'])
            label = labels[sid]
            for key, value, name in [('cost_hp', hp, '体力'), ('cost_p', points, 'P点')]:
                seen = visible[key]
                if value:
                    _require(_number(seen) == value)
                    label += f' {name}-{value}'
                else:
                    _require(seen is None or _number(seen) == 0)
            disabled = hp > self.s['stamina'] or points > self.s['pp'] or visible.get('available') is False or bool(visible.get('disabled'))
            opts.append(dict(sid=sid, label=label, disabled=disabled))
        choice = self.choose(task, opts)
        return self.contracts.Action.event_select(ids.index(choice['sid']))

    def pitem(self):
        _require(self.mode == _SELECTION)
        rows = self.fields['pitems']
        _indices(rows, 'slot', self.n)
        _require(len(rows) == 3)
        master = self.tracker.master
        # The same colour pouch has different identifiers for each plan.
        prefix = f'customize_pitem-0{self.plan_number()}-'
        catalog = {r['id']: r for r in master.table('ProduceCustomizeItem') if r['id'].startswith(prefix)}
        held = self.s['citems']
        if held:
            parent = _unique(held)
            candidates = {r['childProduceCustomizeItemId'] for r in master.table('ProduceCustomizeItemRelationship')
                          if r['parentProduceCustomizeItemId'] == parent}
        else:
            candidates = {key for key, item in catalog.items() if item['isBase']}
        ids = []
        colors = {'yellow': '黄', 'red': '赤', 'green': '緑'}
        for row in rows:
            key = row.get('item_id') or row.get('id')
            name = row.get('name')
            if row.get('custom') and not (key or name):
                raise _MenuReread(f"P 道具定制候选第 {row['slot'] + 1} 格未识别")
            if not held and not key and not name:
                _require(not row.get('custom'))
                name = f"ポーチ（{colors[row['color']]}）"
            _require(key or name)
            match = _unique(k for k in candidates if (not name or catalog[k]['name'] == name) and (not key or key == k))
            if not held and row.get('color'):
                _require(catalog[match]['name'] == f"ポーチ（{colors[row['color']]}）")
            ids.append(match)
        _require(len(set(ids)) == len(ids))
        labels = self.effect_labels(catalog[k] for k in ids)
        if held:
            task = dict(t='citem_upgrade', opts=[[parent, k] for k in ids])
            opts = [dict(p=parent, ch=k, label=labels[k]) for k in ids]
        else:
            task = dict(t='citem_pick', cands=sorted(ids))
            opts = [dict(id=k, label=labels[k]) for k in task['cands']]
        op = self.choose(task, opts)
        key = op['ch'] if held else op['id']
        return self.action('ACTIVATE_EFFECT', pick_indexes=[ids.index(key)], custom_item_id=key)


def decide(page, state, *, n_options, kw, tracker, policy, on_decline=None):
    """Choose one executable decision, or decline an unsupported/incomplete page."""
    try:
        _require(page in PAGES, '没有对应的 rule77 菜单')
        if page == _CHANGE_1 and kw.get('chinai_strict'):
            from agent.production.produce.hif import _pending_only

            # on_skill_card_change owns re-observation. Never offer the previous
            # page's candidates to rule77 while Hiro commits the transition.
            if _pending_only(state, page):
                why = '等待换入候选提交到当前页面'
                action = contracts.Action.ui(contracts.ActionKind.WAIT, why=why)
                return contracts.Decision(action, why, 'plugin', decider=page)
        ctx = _Page(page, state, n_options, kw, tracker, policy)
        action = ctx.run()
        if action is not None:
            source = getattr(policy, 'menu_label', 'rule77')
            decision = ctx.contracts.Decision(action, f'{source} ' + ' → '.join(ctx.path), 'plugin', decider=page)
            if ctx.preview:
                decision.candidates = [contracts.Candidate(action, preview={'chinai77': ctx.preview})]
            return decision
        why = '当前选择没有可执行的 Hiro 动作'
    except _MenuReread as exc:
        why = str(exc)
        if kw.get('chinai_strict'):
            # Hiro's page handler owns the re-observation and retry limit.
            # An unavailable read is never a solver choice or a game action.
            wait = ctx.contracts.Action.ui(ctx.contracts.ActionKind.WAIT, why=why)
            return ctx.contracts.Decision(wait, why, 'plugin', decider=page)
    except KeyError as exc:
        why = f'缺少菜单字段或主表键 {str(exc)[:64]}'
    except (TypeError, IndexError, AttributeError) as exc:
        why = f'未识别的菜单格式（{type(exc).__name__}）'
    except ValueError as exc:
        why = str(exc).splitlines()[0][:160] if str(exc) else '菜单校验未通过'
    if on_decline is not None:
        on_decline(why)
    return None
