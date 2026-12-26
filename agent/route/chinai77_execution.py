"""Bind menu proposals to Hiro's existing HIF actuators and actual receipts."""
from __future__ import annotations

import re
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from agent.route.chinai77_policy import PROFILE
from agent.live_decision.hiro_runtime import hiro_module

_INTERVAL_EXEC = (501, 1160)  # miyu HIF customization dialog, not the on-campus page


def _customization_submitted(sg, taps):
    return list(sg.EXEC_TAP) in taps or list(_INTERVAL_EXEC) in taps[2:]


def receipt_events(page, action, produce, observed, *, seq):
    """Only called for successful actions. Preserve all unrelated upstream events."""
    kind, args = action.get('kind'), action.get('args') or {}
    events = list(observed)

    def add(name, **facts):
        events.append(hiro_module('loop.events').Event(
            seq=seq, kind=name, origin='action', basis='observe_only', ref={'decision_seq': seq},
            args={k: v for k, v in facts.items() if v is not None}))

    if page == 'CONSULT' and kind == 'DiscardDrink' and args.get('scope') == 'consult':
        # The executor has observed exactly one removal. There is no incoming
        # item, exchange, debit or other acquisition to attribute to this step.
        index, = args['discard']
        events = [e for e in events if e.kind not in ('DRINK_DISCARD', 'DRINK_ACQUIRE', 'SHOP_BUY')]
        add('DRINK_DISCARD', discard=[index], index=index, drink_id=args['drink_id'])
        return events

    if page == 'SELECT_PITEM' and kind == 'ActivateEffect' and args.get('custom_item_id'):
        # Hiro's shortcut builds the bag for plan 2. The chooser matched the
        # actual bag/effect against the active plan before using its slot.
        old = next((k for k in (produce or {}).get('items') or [] if str(k).startswith('customize_pitem-')), None)
        events = [e for e in events if e.kind not in ('PITEM_CUSTOMIZE', 'PITEM_ACQUIRE')]
        add('PITEM_CUSTOMIZE', item_id=args['custom_item_id'], replaces=old)
        return events

    interval = page == 'HIF_ROUND_INTERVAL'
    if interval and kind == 'IntervalBuy' and args.get('service') == 'change':
        # This cell replaces one card. It must never also add a SHOP_BUY
        # card, even if an upstream reader includes changes in its shelf.
        events = [e for e in events if e.kind not in ('SHOP_BUY', 'CARD_CHANGE', 'ROUND_INTERVAL_BUY')]
        actual = hiro_module('produce.card_ops').LAST_CHANGED or {}
        if actual.get('card_id') != args['remove_card_id'] or type(actual.get('upgrade')) is not int:
            add('UNMODELED_CHANGE', field='produce.deck')
            return events
        add('CARD_CHANGE', source='interval', remove_card_id=actual['card_id'],
            remove_upgrade=actual['upgrade'], card_id=args['card_id'], upgrade=actual['upgrade'])
        add('ROUND_INTERVAL_BUY', service='change', price=args['price'])
        return events
    service = interval and kind == 'IntervalBuy' and args.get('service') == 'customize'
    guidance = page == 'SPECIAL_GUIDANCE' and kind == 'CustomizeCard'
    upgrade = (interval and kind == 'IntervalUpgradeCard') or (page == 'CONSULT' and kind == 'ShopUpgradeCard')
    if not (upgrade or ((guidance or service) and args.get('customize_id') and 'instance' in args)):
        return events
    deck = (produce or {}).get('deck') or []
    card = args.get('card_id')
    level = args.get('upgrade')
    positions = [i for i, c in enumerate(deck) if card and c.get('card_id') == card
                 and (level is None or c.get('upgrade') == level)]
    if not upgrade:
        events = [e for e in events if e.kind != 'CARD_CUSTOMIZE']
    if service and 'matching_copies' in args:
        positions = [i for i in positions if bool(deck[i].get('customize') or deck[i].get('customized'))
                     == args['customized']]
        # Hiro applies CARD_UPGRADE to the first base copy. Keep both
        # effects on that same copy, retaining ChinAI's own handle below.
        if len(positions) != args['matching_copies'] or (args['customized'] and len(positions) != 1):
            positions = []
        else:
            positions = positions[:1]
    if len(positions) != 1:
        add('UNMODELED_CHANGE', field='produce.deck')
        return events
    index, = positions
    before = deck[index].get('upgrade')
    if (upgrade or service) and before == 0 and not any(e.kind == 'CARD_UPGRADE' for e in events):
        source = 'customize' if service else 'interval' if interval else 'consult'
        add('CARD_UPGRADE', card_id=card, upgrade=before, source=source, deck_index=index, instance=args.get('instance'))
    if not upgrade:
        add('CARD_CUSTOMIZE', card_id=card, deck_index=index, instance=args['instance'],
            levels=args['levels'], customize_id=args['customize_id'], price=args['price'], service=args.get('service'))
    return events


def record_actual(session, obs, decision, execution):
    """Account for the real shop exit and confirmed partial guidance without replaying any tap."""
    if not decision or decision.plugin != PROFILE or not execution:
        return decision
    kinds = hiro_module('contracts').ActionKind
    action = decision.action
    if execution.action.kind is kinds.SHOP_END and action.kind is not kinds.SHOP_END:
        # Hiro can force a shop exit on its last iteration.
        return replace(decision, action=execution.action, reason='Hiro 结束本次商店访问')
    if action.kind is kinds.INTERVAL_BUY and action.args.get('service') == 'change' and not execution.ok:
        if (hiro_module('produce.card_ops').LAST_CHANGED
                or list(hiro_module('produce.shop').CONFIRM_TAP) in execution.taps):
            session.emit(hiro_module('loop.events').Event(
                seq=obs.seq, kind='UNMODELED_CHANGE', origin='action', args={'field': 'produce.deck'},
                note='轮间交换确认已派发，等待实际牌组'))
        return decision
    if (action.kind is kinds.INTERVAL_BUY and action.args.get('service') == 'customize'
            and not execution.ok and _customization_submitted(hiro_module('produce.special_guidance'), execution.taps)):
        # Let Hiro record every tap and reread the shelf. The game may have
        # already billed this purchase even when the counter was unreadable.
        session.emit(hiro_module('loop.events').Event(
            seq=obs.seq, kind='UNMODELED_CHANGE', origin='action', args={'field': 'produce.deck'},
            note='轮间定制已派发，剩余次数未核实'))
        return decision
    if action.kind is not kinds.CUSTOMIZE_CARD or execution.ok:
        return decision
    progress = re.search(r'定制只做了 (\d+)/(\d+) 级', execution.error or '')
    if not progress:
        return decision
    done, wanted = map(int, progress.groups())
    args = action.args
    if 0 < done < wanted == args['levels']:
        partial = replace(action, args={**args, 'levels': done, 'price': sum(args['prices'][:done])})
        for event in receipt_events('SPECIAL_GUIDANCE', partial.to_dict(), session.state.produce, [], seq=obs.seq):
            # Do not re-label a partial action as a fully successful one.
            session.emit(replace(event, origin='observed', confirmed=True))
    return decision


@contextmanager
def full_bar_choices(core, advisor):
    """Use the same SELECT_DRINK observation before and after the limit badge appears."""
    from agent.route.hiro_cultivation import _replace

    drinks = hiro_module('brain.drinks')
    choose, decide = drinks.best_incoming, core.deciders.decide
    strict = getattr(advisor, 'strict', False)
    proposal = decline = swap_result = None

    def offer(state, n, can_skip):
        if strict and getattr(core.s, 'img', None) is not None:
            # Both full-rack paths call the policy directly, before the ordinary
            # decider could reconcile the current menu with the previous reward.
            from .chinai77_menu_review import review_menu

            state = review_menu(core, advisor, 'SELECT_DRINK', state)
        return advisor.produce_decide(
            'SELECT_DRINK', state, n, {'chinai_full_bar': True, 'can_skip': can_skip},
            context=None, invalid=hiro_module('brain.deciders')._invalid_decision,
            mode='hif', idol=getattr(core.profile, 'idol_id', None))

    def overflow(state, decision):
        # Keep Hiro's one-use 報酬スキップ confirmation bookkeeping.
        with _replace(core.deciders, '_drink_overflow', lambda _: decision):
            return core.deciders.drink_overflow(state)

    def incoming(candidates, held, stage, capacity, **kw):
        nonlocal proposal, decline
        proposal = decline = None
        state = core.s.state
        fields = state.page_fields
        if (candidates and candidates == fields.get('candidates') and fields.get('full')
                and held and len(held) == capacity and held == fields.get('held')):
            proposal, decline = offer(state, len(candidates), True)
            if proposal is not None:
                index = proposal.action.args.get('pick_index')
                return candidates[index] if index is not None else None
        if strict:
            return advisor.blocked('SELECT_DRINK', decline or '满栏换瓶的候选或持有槽未读全')
        return choose(candidates, held, stage, capacity, **kw)

    def discard(page, state, **kw):
        if strict and page == 'SELECT_DRINK':
            # Before a candidate is selected, a full rack can show the ordinary
            # 受け取る button without the red 所持上限 label. Use the actual
            # capacity and the current slots instead of tapping the grey button.
            held = state.page_fields.get('held')
            if held and len(held) == (state.produce or {}).get('drink_capacity'):
                choice, why = offer(state, kw.get('n_options'), kw.get('can_skip'))
                if choice is None:
                    return advisor.blocked(page, why or '满栏换瓶缺少 ChinAI 决策')
                choice = overflow(state, choice)
                if choice.action.args['receive']:
                    # Dispatch only at Hiro's _act boundary. The ordinary
                    # handler still owns the observation and single receipt.
                    def swap(commit, action, **options):
                        nonlocal swap_result
                        if action != choice.action or swap_result is not None:
                            return advisor.blocked(page, '满栏换瓶动作不符或已经派发')
                        core._skip_incoming_drink = False
                        swap_result = hiro_module('produce.drink_swap').discard_then_receive(
                            action.args['discard'][0], action.args['pick_index'], held=held, action=action)
                        return swap_result

                    scope.enter_context(_replace(core, '_act', swap))
                return choice
        if page == 'PDRINK_MAX' and proposal is not None:
            return overflow(state, proposal)
        if page == 'PDRINK_MAX' and state.page.name == 'SELECT_DRINK':
            if strict:
                return advisor.blocked('SELECT_DRINK', decline or '满栏换瓶缺少同页的 ChinAI 决策')
            # Hiro asks for a synthetic discard decision on the same menu.
            # Keep its validation and the first decline, without treating the
            # synthetic fields as a second observed overflow dialog.
            gate = hiro_module('brain.plugin_gate')
            with _replace(gate, 'produce_decide', lambda *a, **k: (None, decline)):
                return decide(page, state, **kw)
        return decide(page, state, **kw)

    with (ExitStack() as scope, _replace(drinks, 'best_incoming', incoming), _replace(core.deciders, 'decide', discard),
          _replace(core, 'DRINK_FULL_SOURCES', (*core.DRINK_FULL_SOURCES, 'plugin'))):
        yield
    if swap_result is not None and not swap_result.ok:
        advisor.blocked('SELECT_DRINK', swap_result.error or '满栏换瓶未完成')


def _priced(sg, customize, proposal, *args, **kw):
    """Use Hiro's own menu OCR for each level, including multi-level guidance."""
    from agent.route.hiro_cultivation import _replace

    original = sg.menu_items
    quotes = iter(proposal['prices'])
    index = args[1]

    def read(boxes):
        items = original(boxes)
        price = next(quotes, None)
        if index >= len(items) or price is None or items[index].get('price') != price:
            return []
        return items

    with _replace(sg, 'menu_items', read):
        return customize(*args, **kw)


def _white_digits(image, box, background):
    """Suppress the coloured background under the white text before Hiro's glyph reader."""
    import cv2
    import numpy as np

    x1, y1, x2, y2 = box
    gray = image[y1:y2, x1:x2].min(axis=2).astype(np.float32)
    gray = np.clip((gray - background) * (255 / (255 - background)), 0, 255).astype(np.uint8)
    patch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return hiro_module('vision.digits').read_int(patch, (0, 0, x2 - x1, y2 - y1), align=True)


def _wappen_left(image, *, qualifier=False, observed_items=None):
    """The day HUD uses smaller icons than the exam. The badge can move down a slot."""
    import cv2

    items = hiro_module('vision.items')
    size = items.PITEM_SIZE
    library = items._library('pitem', size)
    centers = (283, 345, 406, 467, 528, 590)
    patches = [cv2.resize(image[y-30:y+30, 628:688], (size, size)) for y in centers]
    result = None
    for y, ((score, asset), (second, _)) in zip(centers, library.match_many(patches), strict=True):
        if score < items.MIN_SCORE or score - second < items.MIN_MARGIN:
            continue
        if library.names.get(asset) == 'H.I.Fワッペン':
            left = _white_digits(image, (668, y - 34, 696, y - 14), 40)
            if left is None and qualifier:
                # The white foreground filter can erase the top of a small
                # glyph. Retry the same two-digit area in the original image.
                left = hiro_module('vision.digits').read_int(image, (671, y - 34, 693, y - 14), align=True)
            if left is None:
                # The pale stage wall can join the digits to the outside of
                # the round counter. Stay inside the same badge for this read.
                left = _white_digits(image, (672, y - 32, 693, y - 16), 40)
            result = left if left is not None and 0 <= left <= 20 else None
            if observed_items is None:
                return result
        elif observed_items is not None:
            # The two crops must agree. An absent digit is never a zero.
            left = _white_digits(image, (668, y - 34, 696, y - 14), 40)
            if left is not None and left != hiro_module('vision.digits').read_int(image, (671, y - 34, 693, y - 14), align=True):
                left = None
            observed_items.append((asset, left))
    return result


def _guidance_points(image, fields):
    """Keep Hiro's two-reader vote when only the unaligned font pass failed."""
    if fields.get('produce_point') is not None or fields.get('view') != 'select':
        return fields
    action = hiro_module('vision.action')
    x1, y1, x2, y2 = action.POINTS_BOX
    points = hiro_module('vision.digits').read_int(image, action.POINTS_BOX, align=True)
    if points is not None:
        text = action.ocr_line(image[y1:y2, x1:x2], scale=4, languages=('en-US',)).strip()
        if text == str(points):
            return {**fields, 'produce_point': points}
    return fields


def _action_parameters(image, state):
    """Recover missing fields on the same picture, keeping Hiro's completeness check."""
    if state.exam_next:
        return state
    action = hiro_module('vision.action')
    params = dict(state.params)
    digits = hiro_module('vision.digits')
    if None in params.values():
        for attr, box in action.stat_boxes(image).items():
            if params.get(attr) is None:
                params[attr] = digits.read_int(image, box, align=True)
                if params[attr] is None:
                    x1, y1, x2, y2 = box
                    params[attr] = _white_digits(image, (x1 - 4, y1 - 3, x2 + 4, y2 + 3), 80)
    star = state.star
    if star is None:
        text = action.ocr_line(image[682:719, 55:131], scale=3, languages=('en-US',)).strip()
        if re.fullmatch(r'\d+', text):
            star = int(text)
    options = list(state.options)
    costs = hiro_module('state.context').LESSON_HP
    for i, option in enumerate(options):
        if option.kind == 'open_lesson' and option.hp_cost not in costs:
            # A spurious single digit can fit under max_stamina. Use Hiro's
            # isolated heart crop only when the full band is inconclusive.
            x, y = option.center
            cost = action._cost_by_heart(image, x, y + 70, None)
            if cost not in costs:
                # The wide OCR crop can include the right rim of the cost
                # badge (e.g. -6 read as 61). Match its digit in isolation.
                cost = digits.read_int(image, (x + 45, y - 95, x + 74, y - 71), align=True)
            if cost in costs:
                options[i] = replace(option, hp_cost=cost)
    return replace(state, params=params, star=star, options=options)


_CHANGE_PAGE = 'SKILL_CARD_CHANGE_1'


def _dispatch_change_control(core, decision):
    """Reuse Hiro's two offer actuators and record their real action kinds."""
    import time

    from agent.route.hiro_cultivation import _replace

    hif = hiro_module('produce.hif')
    obs = core.s.last
    args = decision.action.args
    exclusion = args['change_control'] == 'exclude'
    action = (hif.Action.exclude_card(args['pick_index']) if exclusion else hif.Action(hif.ActionKind.REROLL))
    if args.get('preview'):
        action.args.update({k: args[k] for k in ('preview', 'step', 'produce_id')})
    decision = replace(decision, action=action,
                       candidates=[replace(row, action=action) for row in decision.candidates])
    started = time.monotonic()
    if exclusion:
        index = args['pick_index']
        rows = obs.fields.get('candidates') or []
        if (not 0 <= index < len(rows) or rows[index].get('card_id') != args['excluded_card']
                or not rows[index].get('center')):
            return  # Hiro will observe the changed offer on the next iteration.
        exclude = hiro_module('produce.card_exclude')
        centers = [row.get('center') for row in rows]
        with (_replace(exclude, 'PAGE', _CHANGE_PAGE),
              _replace(exclude, 'SELECT_PROMPT', ('チェンジで獲得する', '獲得するスキルカード'))):
            result = exclude.exclude_card(index, candidates=centers, action=action)
        type(core).exclude_failures = 0 if result.ok else type(core).exclude_failures + 1
    else:
        # _reroll includes the cost/cancel check and writes its own receipt.
        # Preserve its input data, but do not label this grid SELECT_CARD.
        record, click = core.s.record, hif.device.click
        taps = []

        def tap(x, y):
            receipt = click(x, y)
            taps.append([int(x), int(y)])
            return receipt

        def save(observation, *, execution, **kw):
            return record(observation, execution=replace(execution, taps=taps, page_before=_CHANGE_PAGE,
                                                        page_after=_CHANGE_PAGE), **kw)

        with _replace(core.s, 'record', save), _replace(hif.device, 'click', tap):
            if core._reroll(obs, decision, started):
                return
        result = hif.ExecutionResult(action=action, ok=False, taps=taps, page_before=_CHANGE_PAGE,
                                     error='换牌候选未刷新或已取消')
    core.s.record(obs, decision=decision, execution=result, timings_ms={'total': (time.monotonic() - started) * 1000})


@contextmanager
def change_controls(advisor):
    """Run the upstream change handler through its normal final column selection.

    Intercept only a requested offer operation. It returns to the main loop
    without picking a replacement, launching stage 2 or forging a change.
    """
    from agent.route.hiro_cultivation import _replace

    class Control(Exception):
        pass

    core_type = hiro_module('produce.hif').HifCore
    original = core_type.on_skill_card_change

    def handle(core, ctx=None, *, stage=None):
        if (stage if stage is not None else ctx.stage) != 1:
            return original(core, ctx, stage=stage)
        column = core._stage1_column
        controls = set()
        if core._rerolls_this_page < core.MAX_REROLLS_PER_PAGE:
            controls.add('reroll')
        if type(core).exclude_failures < 2:
            controls.add('exclude')

        def dispatch(pick, decision):
            if op := decision.action.args.get('change_control'):
                if decision.plugin != PROFILE or op not in controls:
                    advisor.blocked(_CHANGE_PAGE, '本次换牌操作不可用')
                if advisor.strict and advisor.planned.pop(_CHANGE_PAGE, None) != decision.action:
                    advisor.blocked(_CHANGE_PAGE, '当前换牌指令已变化')
                raise Control(decision)
            core._rerolls_this_page = 0
            return column(pick, decision)

        with (_replace(advisor, 'change_controls', controls), _replace(core, '_stage1_column', dispatch)):
            try:
                return original(core, ctx, stage=1)
            except Control as control:
                _dispatch_change_control(core, control.args[0])

    with _replace(core_type, 'on_skill_card_change', handle):
        yield


@contextmanager
def card_dialogs(advisor):
    """Complete Hiro's reward, change and deck recognition for this campaign."""
    from agent.route.hiro_exam_deck import exam_deck_card_reader
    from agent.route.hiro_cultivation import _replace

    custom = hiro_module('vision.pitem_custom')
    present = custom.candidates_present

    def candidates_present(image):
        visible = present(image)
        if all(visible) or not custom.is_decoration_stage(image):
            return visible
        # The doll and decoration can cover the white bag border. The same
        # frame still has Hiro's coloured bag outline and decoration mark.
        picker = hiro_module('vision.pitem_select')
        rows = picker.read_pitem_select(image, button_disabled=True)['options']
        marks = custom.decoration_kinds(image)
        return [seen or bool(row.get('rect') and mark)
                for seen, row, mark in zip(visible, rows, marks, strict=True)]

    deck = hiro_module('vision.deck')
    select = hiro_module('vision.card_select')
    extract = hiro_module('vision.extract')
    shop = hiro_module('vision.shop')
    shop_card = shop._card
    reader = exam_deck_card_reader(deck.match_grid_card, advisor.tracker.idol['planType'])
    original = extract.dialog_card_upgraded
    change = deck.read_change_candidates
    # The red arm sits slightly higher in the full-size grid. The last
    # two rows at mid-height can already belong to the artwork there.
    top, _, left, right = deck.PLUS_BOX
    plus = deck._plus

    def read_plus(cell):
        bottom = .48 if cell.shape[0] == deck.GEOMETRY['list']['cell'] else .5
        with _replace(deck, 'PLUS_BOX', (top, bottom, left, right)):
            return plus(cell)

    def upgraded(image, letter):
        previous, red = original(image, letter)
        side = deck.CHANGE1_CELL
        x, y = letter.center.x - side // 2, letter.y1 - 108
        if x < 0 or y < 0 or y + side > image.shape[0] or x + side > image.shape[1]:
            return previous, red
        mark = deck._plus(image[y:y+side, x:x+side])
        return (previous if mark is None else bool(mark)), red

    def candidates(image):
        with _replace(deck, 'match_grid_card', reader):
            return change(image)

    def shelf_card(image, x, y=shop.CARD_Y):
        # Both shop layouts use the same square cells. A clear A/M marker
        # can contradict a high-vote match on a low-texture illustration.
        from functools import partial

        tpl = hiro_module('vision.ui_templates').tpl
        side = shop.CELL
        region = (x + side // 3, y + side * 3 // 4, side // 3, side // 4 + 1)
        types = [kind for letter, kind in (('A', 'Active'), ('M', 'Mental'))
                 if tpl('InProduce.' + letter).find_all(image, region=region)]
        category = f'ProduceCardCategory_{types[0]}Skill' if len(types) == 1 else None
        with _replace(deck, 'match_grid_card', partial(reader, category=category)):
            return shop_card(image, x, y)

    with (change_controls(advisor), _replace(custom, 'candidates_present', candidates_present),
          _replace(shop, '_card', shelf_card),
          _replace(deck, '_plus', read_plus), _replace(select, '_dialog_card', reader),
          _replace(extract, 'dialog_card_upgraded', upgraded),
          _replace(deck, 'read_change_candidates', candidates)):
        yield


@contextmanager
def guidance(advisor):
    from agent.route.hiro_cultivation import _replace

    sg = hiro_module('produce.special_guidance')
    original = sg.customize
    strict = getattr(advisor, 'strict', False)
    extract = hiro_module('vision.extract')
    action_select = extract.read_action_select
    customize = hiro_module('vision.customize')
    read_grid = customize.read_special_guidance

    def read(image):
        state = _action_parameters(image, action_select(image))
        advisor.wappen_left = None
        counts = [] if getattr(advisor, 'hif8', False) is True or getattr(advisor, 'package_mode', False) is True else None
        if counts is not None:
            advisor.item_icons = counts
        if state.complete and not state.exam_next and getattr(image, 'shape', ())[:2] == (1280, 720):
            advisor.wappen_left = _wappen_left(image, qualifier=getattr(advisor, 'segment', None) == 'qualify',
                                               observed_items=counts)
        return state

    def execute(card_index, item_index, **kwargs):
        proposal, advisor.guidance = advisor.guidance, None
        if strict:
            expected = advisor.planned.pop('SPECIAL_GUIDANCE', None)
            if (not proposal or expected is None or expected.kind is not kinds.CUSTOMIZE_CARD or expected.args != proposal
                    or (proposal['card_index'], proposal['item_index'], proposal['levels'])
                    != (card_index, item_index, kwargs.get('levels', 1))):
                return advisor.blocked('SPECIAL_GUIDANCE', '定制目标或等级与 ChinAI 指令不符')
            rows = [row for row in kwargs.get('cards') or () if row.get('index') == card_index]
            if (len(rows) != 1 or rows[0].get('card_id') != proposal['card_id']
                    or rows[0].get('upgrade') != proposal['upgrade']
                    or [o.get('id') for o in rows[0].get('customizations', ()) if o.get('item_index') == item_index]
                    != [proposal['customize_id']]):
                return advisor.blocked('SPECIAL_GUIDANCE', '定制牌或分支与 ChinAI 指令不符')
        elif not proposal or (proposal['card_index'], proposal['item_index']) != (card_index, item_index):
            return original(card_index, item_index, **kwargs)
        return _priced(sg, original, proposal, card_index, item_index, **kwargs)

    def grid(image, *args, **kwargs):
        fields = read_grid(image, *args, **kwargs)
        return _guidance_points(image, fields) if getattr(advisor, 'segment', None) == 'qualify' else fields

    with (ExitStack() as stack, _replace(extract, 'read_action_select', read),
          _replace(customize, 'read_special_guidance', grid)):
        if strict:
            # Hiro also calls leave() after a partially executed customization
            # or a loop limit. Neither represents the policy choosing to leave.
            kinds = hiro_module('contracts').ActionKind
            core = hiro_module('produce.hif').HifCore
            run, leave = core._special_guidance, sg.leave

            def finish():
                expected = advisor.planned.pop('SPECIAL_GUIDANCE', None)
                if expected is None or expected.kind is not kinds.CUSTOMIZE_END:
                    return advisor.blocked('SPECIAL_GUIDANCE', 'ChinAI 未决定结束特别指导')
                return leave()

            def guarded(self, obs, *, entered=False):
                # Interval purchases reuse sg.customize under their own action.
                advisor.planned.pop('SPECIAL_GUIDANCE', None)
                with _replace(sg, 'customize', execute), _replace(sg, 'leave', finish):
                    return run(self, obs, entered=entered)

            stack.enter_context(_replace(core, '_special_guidance', guarded))
        else:
            stack.enter_context(_replace(sg, 'customize', execute))
        yield


def change_interval(rt, execute, action, fields):
    """Let Hiro open the actual shelf cell, then route its deck dialog to change_stage2."""
    from agent.route.hiro_cultivation import _replace

    interval = hiro_module('produce.interval')
    shop = hiro_module('produce.shop')
    ops = hiro_module('produce.card_ops')
    grid = hiro_module('vision.ui_templates').tpl('InProduce.DialogCardChange2.Title')
    deck = hiro_module('vision.deck')
    args = action.args
    ops.LAST_CHANGED = None

    class ChangeGrid(Exception):
        pass

    class Exchange(interval.Run):
        def until(self, check, timeout, *, tick=None, min_checks=1):
            # The same lower-right button means different things on the
            # exchange confirmation and on the deck. Do not skip a card grid.
            opening = self.taps and self.taps[-1] == list(shop.EXCHANGE_TAP)
            settling = self.taps and self.taps[-1] == list(shop.CONFIRM_TAP)
            if not (opening or settling):
                return super().until(check, timeout, tick=tick, min_checks=min_checks)

            def inspect(img):
                if grid.exists(img):
                    raise ChangeGrid(self)
                return check(img) and (settling or deck.confirm_kind(img) == 'exchange')

            return super().until(inspect, timeout, min_checks=min_checks)

    cell = next((c for c in fields['interval']['changes'] if c['index'] == args['index']), None)
    if not cell or not cell.get('center') or cell.get('card_id') != args['card_id'] or cell.get('price') != args['price']:
        return interval.Run(action, interval.PAGE, None, None, rt.clock, rt.sleep).result(False, '轮间换入格已变化')
    try:
        with _replace(interval, 'Run', Exchange):
            result = execute(action, fields)
    except ChangeGrid as dialog:
        runner, = dialog.args
    else:
        if result.ok or list(shop.CONFIRM_TAP) in result.taps:
            # A confirmed transaction cannot be retried as an ordinary buy.
            return replace(result, ok=False, error='轮间交换已确认，未观察到换出牌')
        return result

    click = ops.device.click

    def tap(x, y):
        click(x, y)
        runner.taps.append([int(x), int(y)])

    with _replace(ops.device, 'click', tap):
        changed = ops.change_stage2(None, card_id=args['remove_card_id'], remove_upgrade=args['remove_upgrade'])
    if not changed:
        return runner.result(False, '轮间换出未确认')

    def back(img):
        hit = rt.classify(img)
        if hit.name == 'ACQUIRE':
            rt.advance(rt, hiro_module('runtime.frame').Frame(img, rt.clock()), hit)
            return False
        return hit.name == interval.PAGE and shop.consult_idle(img)

    ok, _ = interval.Run.until(runner, back, interval.SETTLE_TIMEOUT)
    return runner.result(ok, None if ok else '轮间换出已确认，尚未返回货架', page_after=interval.PAGE if ok else None)


def _interval_grid(img, boxes, sg, vision):
    """The interval uses Hiro's smaller four-column dialog above the footer."""
    enter = sg.find_text(boxes, ('カスタマイズ',), region=sg.BOTTOM_RIGHT)
    if not enter:
        return vision.read_special_guidance(img), None
    deck = hiro_module('vision.deck')
    rows = deck.read_card_grid(img, (0, 540, 720, 1040), 'dialog')
    cards = [dict(row, available=not row['dimmed']) for row in rows]
    for row in cards:
        if row.get('rect') and row['available']:
            x, y, w, h = row['rect']
            if sg.find_text(boxes, ('カスタマイズ中',), region=(x, y, x+w, y+h)):
                row['in_progress'] = True
    left = next((int(m[1]) for t, _, _ in boxes if (m := re.search(r'あと(\d+)枚', t.replace(' ', '')))), None)
    return dict(cards=cards, cards_left=left), enter


def _interval_back(sg, boxes):
    # The transparent overlay also shows the shelf's 終了 button.
    return sg.find_text(boxes, ('もどる', '戻る', 'キャンセル'), region=(0, 950, 360, 1240))


def _interval_target_rows(cards, args):
    visible = [row for row in cards if row.get('card_id') == args['card_id']
               and row.get('upgrade') == args['upgrade'] and row.get('available') is not False]
    if 'matching_copies' in args:
        visible = [row for row in visible if row.get('customized') is args['customized']]
        if not args['customized'] and len(visible) <= args['matching_copies']:
            visible = visible[:1]
    if args.get('continuing') and not visible:
        # The green banner covers both art and '+'. Only the sole card
        # customized in this visit can be the current one. Pass its title
        # to Hiro for the free menu check, retaining the price check.
        active = [row for row in cards if row.get('in_progress')]
        if len(active) == 1 and active[0].get('card_id') in (None, args['card_id']):
            card = hiro_module('vision.cards').card_version(args['card_id'], args['upgrade'])
            if card and card.name:
                active[0]['name'] = card.name
                visible = active
    return visible


@contextmanager
def _interval_layout(sg, enter):
    """Keep Hiro's complete guidance sequence, binding controls to the dialog."""
    if not enter:
        yield
        return
    from agent.route.hiro_cultivation import _replace

    x, y = enter
    original, items, name_in, confirm = sg.on_menu, sg.menu_items, sg._name_in, sg._exec_confirm

    def menu(boxes):
        # The selected grid previews the same heading, prices and branches
        # above the cards. Only the actual menu returns to the list.
        return original(boxes) or (sg.find_text(boxes, ('カスタマイズメニュー',)) is not None
                                   and sg.find_text(boxes, ('一覧にもどる',)) is not None)

    def menu_items(boxes):
        # miyu's interval buttons occupy the same three columns, lower than
        # Hiro's guidance menu. Translate only its OCR band and tap centers.
        dy = 929 - sg.MENU_BLOCK_Y
        # A yellow P icon can be a standalone "②". str.isdigit accepts
        # that glyph, but int does not. Match Hiro vision.customize's
        # two/three decimal digit prices, keeping non-price labels intact.
        shifted = [(t, score, (l, t0-dy, r, b-dy)) for t, score, (l, t0, r, b) in boxes
                   if not t.replace(' ', '').isdigit() or re.fullmatch(r'\d{2,3}', t.replace(' ', ''))]
        rows = items(shifted)
        for row in rows:
            row['center'][1] += dy
            if row['price'] is None:
                cx = row['center'][0]
                prices = {int(t) for t, _, (l, top, r, bot) in boxes
                          if abs((l+r)//2 - cx) <= 95 and 945 <= (top+bot)//2 <= 1015
                          and re.fullmatch(r'\d{2,3}', t)}
                if len(prices) == 1:
                    row['price'] = prices.pop()
        return rows

    def name(boxes, label, region):
        return name_in(boxes, label, (region[0], 100, *region[2:]))

    def accepted(runner, level):
        # Interval may show the paid toast directly. Never send a second
        # execute tap unless Hiro sees an actual confirmation dialog.
        ok, _, boxes = sg._wait(runner, lambda b, _: sg.has_toast(b) or sg.find_text(b, ('実行確認',)))
        return ok and (sg.has_toast(boxes) or confirm(runner, level))

    with (_replace(sg, 'CUSTOMIZE_TAP', enter), _replace(sg, 'CUSTOMIZE_BTN_ROI', (x-85, y-25, 170, 50)),
          _replace(sg, 'on_menu', menu), _replace(sg, '_name_in', name), _replace(sg, 'menu_items', menu_items),
          _replace(sg, 'BACK_TAP', (230, 1160)), _replace(sg, 'TOAST_TAP', (360, 640)),
          _replace(sg, 'EXEC_TAP', _INTERVAL_EXEC), _replace(sg, 'EXEC_BTN_ROI', (416, 1135, 170, 50)),
          _replace(sg, '_exec_confirm', accepted)):
        yield


def _billed_customization(fields, args, after):
    """Check actual P and card allowance. A further level can use the same card."""
    before = fields.get('produce_point')
    price = args.get('price')
    left = fields['interval']['customize']['left']
    remaining = (after.get('interval') or {}).get('customize', {}).get('left')
    return (args.get('levels') == 1 and type(before) is int and type(price) is int and price > 0
            and type(left) is int and left > 0
            and (remaining == left - 1 or (args.get('continuing') is True and remaining == left))
            and after.get('produce_point') == before - price)


def _observe_interval_charge(rt, advisor, step, img):
    """Reconcile a previously submitted purchase without replaying its decision or input."""
    receipt = step.execution
    page = step.observation.page.name
    if receipt.taps.count(list(_INTERVAL_EXEC)) != 1 or not any(
            e.kind == 'UNMODELED_CHANGE' and e.args.get('field') == 'produce.deck' for e in step.events):
        return False
    if not hiro_module('produce.interval').on_interval(img, hiro_module('produce.ops').ocr_boxes):
        return False
    after = hiro_module('vision.pages').read_interval(img)
    args = receipt.action.args
    if not _billed_customization(step.state.page_fields, args, after):
        return False
    session = rt.session
    events = receipt_events(page, receipt.action.to_dict(), session.state.produce, [], seq=step.seq)
    if (not events or events[-1].kind != 'CARD_CUSTOMIZE'
            or not advisor.tracker.resume_customization(step.seq, session.state.produce['deck'], args)):
        return False
    # Apply the price prediction to the original P balance, then let
    # Hiro observe the new balance. Never subtract from the new one.
    seq = advisor.trace.next_seq()
    for event in events:
        session.emit(replace(event, seq=seq, origin='observed', confirmed=True,
                             note='轮间货架已核实原定制扣点及剩余次数'))
    obs = session.observe(scene=page, img=img, fields=after, seq=seq)
    advisor.interval_custom = True
    session.record(obs)
    return True


def resume_interval_customization(rt, advisor):
    """Observe a submitted purchase, or finish a still unbilled opening tap."""
    from collections import deque

    from agent.route.hiro_cultivation import _replace

    if advisor.interval_custom or not advisor.trace or not (advisor.trace.dir / 'steps.jsonl').is_file():
        return False
    tail = deque(hiro_module('contracts.trace').read_steps(advisor.trace.dir), maxlen=1)
    if not tail:
        return False
    step = tail[0]
    decision, receipt = step.decision, step.execution
    page = 'HIF_ROUND_INTERVAL'
    if (step.observation.page.name != page or not decision or decision.plugin != PROFILE
            or decision.action.kind.value != 'IntervalBuy' or decision.action.args.get('service') != 'customize'
            or not receipt or receipt.ok or receipt.action != decision.action):
        return False
    sg = hiro_module('produce.special_guidance')
    if _customization_submitted(sg, receipt.taps):
        return _observe_interval_charge(rt, advisor, step, rt.screen.shot().img)
    img = rt.screen.shot().img
    ocr = hiro_module('produce.ops').ocr_boxes
    if receipt.page_after == page and hiro_module('produce.interval').on_interval(img, ocr):
        # Closed before executing. Let the normal shelf loop read fresh
        # stock, P and remaining services and request a new decision.
        advisor.interval_custom = True
        return False
    boxes = ocr(img)
    if sg.on_menu(boxes) and receipt.page_after == page:
        # A reader may have raised before the open menu got a receipt.
        # Its on-screen preview is not a fresh decision. Close only the
        # two free navigation screens, then let the shelf decide again.
        return _return_from_interval_menu(rt, advisor, boxes)
    if len(receipt.taps) != 1 or not sg.on_grid(boxes) or sg.on_menu(boxes) or not _interval_back(sg, boxes):
        return False
    grid, enter = _interval_grid(img, boxes, sg, hiro_module('vision.customize'))
    fields = step.state.page_fields
    if not enter or grid.get('cards_left') != fields['interval']['customize']['left']:
        return False
    with _replace(advisor, 'shelf', page):
        obs = rt.session.observe(scene=page, img=img, fields=False)
        result = customize_interval(rt, decision.action, fields, opened=(grid, enter))
        advisor.interval_custom = result.ok
        rt.session.record(obs, decision=decision, execution=result)
    if not result.ok and advisor.strict:
        advisor.blocked(page, result.error)
    return True


def _return_from_interval_menu(rt, advisor, boxes):
    sg = hiro_module('produce.special_guidance')
    interval = hiro_module('produce.interval')
    ops = hiro_module('produce.ops')
    back = sg.find_text(boxes, ('一覧に戻る', '一覧にもどる'), region=(0, 1110, 360, 1220))
    if not back or sg.has_toast(boxes) or sg.find_text(boxes, ('実行確認',)):
        return False
    ct = hiro_module('contracts')
    runner = interval.Run(ct.Action(ct.ActionKind.CONTINUE), interval.PAGE, interval.device.screenshot, interval.device.click,
                          rt.clock, rt.sleep, label='轮间定制返回', ocr=ops.ocr_boxes)
    runner.tap(back)
    ready, img = runner.until(lambda im: sg.on_grid(runner.ocr(im)), interval.ENTER_TIMEOUT)
    to_shelf = _interval_back(sg, runner.ocr(img)) if ready else None
    if not to_shelf:
        return False
    runner.tap(to_shelf)
    returned, img = runner.until(lambda im: interval.on_interval(im, runner.ocr), interval.ENTER_TIMEOUT)
    if returned:
        advisor.interval_custom = True
    return returned


def customize_interval(rt, action, fields, *, opened=None):
    """Enter from the shelf, then use the same named card, menu and confirmation as guidance."""
    interval = hiro_module('produce.interval')
    sg = hiro_module('produce.special_guidance')
    vision = hiro_module('vision.customize')
    shop = hiro_module('vision.shop')
    args = action.args
    runner = interval.Run(action, interval.PAGE, interval.device.screenshot, interval.device.click,
                          rt.clock, rt.sleep, label='轮间定制', ocr=None, calib=True)
    left = fields['interval']['customize']['left']
    if opened is None:
        img = runner.shoot()
        if not left or not interval.on_interval(img, runner.ocr):
            return runner.result(False, '未处于可定制的轮间页')
        point = sg.find_text(runner.ocr(img), ('カスタマイズ',), region=(
            300, shop.INTERVAL_UPGRADE_BAND[0], 580, shop.INTERVAL_COUNT_BAND[1]))
        if point is None:
            return runner.result(False, '轮间尚未读到定制入口')
        runner.tap(point)
        ready, img = runner.until(lambda im: sg.on_grid(runner.ocr(im)), interval.ENTER_TIMEOUT)
        if not ready:
            return runner.result(False, '尚未读到定制一览', page_after=None)
        opened = _interval_grid(img, runner.ocr(img), sg, vision)
    grid, enter = opened
    visible = _interval_target_rows(grid.get('cards', ()), args)
    offers = vision.master_offers(args['card_id'], args['upgrade'] or 1)
    branches = [o['item_index'] for o in offers if o['id'] == args['customize_id']]
    result = None
    if len(visible) == len(branches) == 1:
        with _interval_layout(sg, enter):
            result = _priced(sg, sg.customize, args, visible[0]['index'], branches[0],
                             cards=grid['cards'], levels=args['levels'], clock=rt.clock, sleep=rt.sleep)
        runner.taps.extend(result.taps)
        runner.waited += result.waited_s
    # Leave the customization grid, never the shelf's own 「終了」 button.
    boxes = runner.ocr(runner.shoot())
    if sg.on_grid(boxes):
        back = _interval_back(sg, boxes)
        if back is not None:
            runner.tap(back)
    submitted = result is not None and (result.ok or _customization_submitted(sg, result.taps))
    after = {}

    def shelf(im):
        nonlocal after
        if not interval.on_interval(im, runner.ocr):
            return False
        if not submitted:
            return True
        # The title is visible behind the success toast. Reuse the normal
        # shelf poll until the count can actually be read, without tapping.
        after = shop.read_interval_shelf(im)
        return (after.get('interval') or {}).get('customize', {}).get('left') is not None

    returned, img = runner.until(shelf, interval.ENTER_TIMEOUT)
    if submitted:
        if returned:
            spent = after['interval']['customize']['left'] == left - 1
            if result.ok and spent:
                return runner.result(True)
            if (spent or args.get('continuing')) and _billed_customization(
                    fields, args, {**after, **hiro_module('vision.pages').read_hud_resources(img)}):
                return runner.result(True)
        return runner.result(False, '轮间定制已经提交，尚未核实实际次数，交回 Hiro 重新观察',
                             page_after=interval.PAGE if returned or after else None)
    return runner.result(False, result.error if result else '轮间定制未执行，核对牌和分支后交回 Hiro',
                         page_after=interval.PAGE if returned else None)
