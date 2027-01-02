"""Local HIF events and finite-state fake screens. No device is opened."""
from types import SimpleNamespace as NS
from functools import partial

import pytest

from agent.route import chinai77 as campaign
from agent.route import cultivation_run as route
from agent.route import chinai77_execution as execution
from agent.production import contracts
from agent.production.loop import events as ledger
from agent.production.vision import cards as card_vision
from agent.production.vision import digits, ui_templates
from agent.production.devices import active as devices
from agent.production.produce import card_ops as ops
from agent.production.produce import interval as iv
from agent.production.produce import special_guidance as sg
from agent.route.chinai77_policy import PROFILE
from agent.production.produce.hif import HifCore

CARD = 'p_card-01-men-1_025'


class _CampaignCore(execution.ChinaiPages, HifCore):
    """The production route composes these same two page owners."""


@pytest.mark.parametrize('marks,alt_plan,replaced,reads', [
    ('A', 'Plan1', True, 1),
    ('A', 'Plan2', False, 1),
    ('M', 'Plan1', False, 0),
    ('AM', 'Plan1', False, 0),
    ('', 'Plan1', False, 0),
])
def test_chinai_shop_uses_gallery_only_for_conflicting_category(
        monkeypatch, marks, alt_plan, replaced, reads):
    import numpy as np

    from agent.live_decision import idol_road_formation
    from agent.production.vision import deck, shop

    original = NS(_id='mental', name='ment', category='ProduceCardCategory_MentalSkill',
                  plan_type='ProducePlanType_Common')
    other = NS(_id='active', name='act', category='ProduceCardCategory_ActiveSkill',
               plan_type='ProducePlanType_' + alt_plan)
    seen = []
    image = np.zeros((1280, 720, 3), np.uint8)
    monkeypatch.setattr(deck, 'match_grid_card', lambda _: original)
    monkeypatch.setattr(card_vision, 'card_version', lambda key, grade: other)
    monkeypatch.setattr(idol_road_formation, 'load_formation_thumbnail_matcher',
                        lambda: NS(identify_deck_family=lambda crop: seen.append(crop.shape) or 'active'))
    from agent.route import exam_deck  # noqa: F401

    # Load the exam before substituting the mark reader for the two shop layouts.
    monkeypatch.setattr(ui_templates, 'tpl', lambda name: NS(find_all=lambda _, **kw: name[-1] in marks))
    with execution.card_dialogs(NS(tracker=NS(idol=dict(planType='ProducePlanType_Plan1')))):
        reader = shop._card_reader.get()
        for y in (shop.CARD_Y, 715):
            assert reader(image, 220, y)['card_id'] == ('active' if replaced else 'mental')
    assert seen == [(shop.CELL, shop.CELL, 3)] * (2 * reads)
    assert shop._card_reader.get() is None
    assert shop._card(image, 220)['card_id'] == 'mental'


@pytest.fixture
def read_grade(monkeypatch):
    """Pass a known single cell to the actual grid reader, isolating the grade crop."""
    from agent.production.vision import deck

    monkeypatch.setattr(deck, '_marks', lambda *a: [])
    monkeypatch.setattr(deck, '_tiles', lambda *a: [(0, 0, 0, 0)])
    monkeypatch.setattr(deck, '_identify', lambda cell, match, plus: dict(upgrade=plus(cell)))

    def read(cell):
        layout = 'list' if cell.shape[0] == 141 else 'dialog'
        row, = deck.read_card_grid(cell, (0, 0, *cell.shape[:2]), layout)
        return row['upgrade']

    return read


def test_chinai_deck_review_separates_the_red_plus_arm_from_lower_artwork(read_grade):
    import numpy as np

    from agent.production.vision import deck

    original = deck.PLUS_BOX
    cell = np.zeros((141, 141, 3), np.uint8)
    cell[74:84, 110:122, 2] = 255
    assert deck._plus(cell) == 1
    with execution.card_dialogs(NS(tracker=NS(idol=dict(planType='ProducePlanType_Plan1')))):
        assert read_grade(cell) == 0
        assert deck._plus(cell) == 1
        cell[54:63, 110:122, 2] = 255
        assert read_grade(cell) == 1
    assert deck.PLUS_BOX == original
    cell[54:63, 110:122, 2] = 0
    assert read_grade(cell) == 1


def test_full_size_deck_grade_ignores_art_at_midline_but_keeps_dialog_geometry(read_grade):
    import numpy as np

    from agent.production.vision import deck

    grid = np.zeros((141, 141, 3), np.uint8)
    grid[66:72, 116:128, 2] = 255
    dialog = np.zeros((118, 118, 3), np.uint8)
    dialog[55:59, 96:108, 2] = 255
    assert deck._plus(grid) == 1
    with execution.card_dialogs(NS(tracker=NS(idol=dict(planType='ProducePlanType_Plan1')))):
        assert read_grade(grid) == 0
        assert read_grade(dialog) == 1
        grid[57:67, 113:131, 2] = 255
        assert read_grade(grid) == 1


def test_chinai_decoration_reuses_hiro_bag_outline_when_white_border_is_covered(monkeypatch):
    import numpy as np

    from agent.production.vision import pitem_custom as custom
    from agent.production.vision import pitem_select as picker

    # Only the right pouch has a white border. The other two use the
    # same-frame decoration and the visible coloured outline.
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[760:780, 500:650] = 255
    image[340:500, 290:430, 2] = 255
    old = custom.candidates_present
    assert old(image) == [False, False, True]
    monkeypatch.setattr(custom._Pouches, 'plush', lambda self, x: 'ロボ')
    marks = ['花', 'リボン', '羽']
    monkeypatch.setattr(custom._Pouches, 'decoration', lambda self, x: marks[custom.SLOTS_X.index(x)])
    rows = [dict(slot=i, rect=[51+216*i, 789, 186, 191]) for i in range(3)]
    monkeypatch.setattr(picker, 'read_pitem_select', lambda *a, **kw: dict(options=rows))
    with execution.card_dialogs(NS(tracker=NS(idol=dict(planType='ProducePlanType_Plan1')))):
        assert custom.custom_names(image, '黄') == ['花ロボ（黄）', 'リボンロボ（黄）', '羽ロボ（黄）']
        rows[0]['rect'], marks[1] = None, None
        assert custom.custom_names(image, '黄') == [None, None, '羽ロボ（黄）']
        monkeypatch.setattr(custom, 'is_decoration_stage', lambda _: False)
        assert custom.candidates_present(image) == [False, False, True]
    assert custom.candidates_present is old


@pytest.fixture
def active():
    advisor = NS(interval_end=False, interval_custom=True, guidance=None, issues=[], strict=False, shelf=None)
    advisor.issue = lambda *args: advisor.issues.append(args)
    token = campaign._active.set(advisor)
    try:
        yield advisor
    finally:
        campaign._active.reset(token)


def test_action_select_recovers_only_missing_stat_glyphs(active, monkeypatch):
    from agent.production.vision import items
    from agent.production.vision import action as source
    from agent.production.vision import extract as reader

    state = source.ActionSelectState(None, 6, 37, 37, 230, dict(vo=None, da=394, vi=None), {}, {}, 15, None,
                                     [source.ActionOption('gift', '', None, (359, 1009))])
    monkeypatch.setattr(reader, 'read_action_select', lambda _: state)
    monkeypatch.setattr(items, 'read_bar_drinks', lambda _: {})
    monkeypatch.setattr(source, 'stat_boxes', lambda _: dict(vo=1, da=2, vi=3))
    calls = []

    def number(image, box, *, align):
        calls.append((box, align))
        return {1: 302, 3: 324}[box]

    monkeypatch.setattr(digits, 'read_int', number)
    with execution.guidance(active):
        got = reader._action_select(object())
        assert got['params'] == dict(vo=302, da=394, vi=324) and got['complete']
        assert calls == [(1, True), (3, True)]
        state.options.clear()
        assert not reader._action_select(object())['complete']
    assert reader.read_action_select(None) is state and state.params['vo'] is None
    assert reader._action_select(None)['params']['vo'] is None


@pytest.mark.parametrize('unavailable', [61, 1, None])
def test_action_select_rereads_only_unavailable_fields_and_badge_in_current_frame(active, monkeypatch, unavailable):
    import numpy as np

    from agent.production.vision import items
    from agent.production.vision import action as source
    from agent.production.vision import extract as reader

    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    options = [source.ActionOption('open_lesson', '', 'vo', (172, 1023), hp_cost=unavailable),
               source.ActionOption('open_lesson', '', 'vi', (544, 1023), hp_cost=8)]
    state = source.ActionSelectState(None, 4, 15, 37, 480, dict(vo=599, da=992, vi=531), {}, {}, None, None, options)
    monkeypatch.setattr(reader, 'read_action_select', lambda _: state)
    monkeypatch.setattr(source, 'ocr_line', lambda *_args, **_kwargs: '270')
    monkeypatch.setattr(source, '_cost_by_heart', lambda _image, x, y, cost: {(172, 1093, None): 6}[x, y, cost])
    monkeypatch.setattr(items, 'read_bar_drinks', lambda _: {})
    pairs = [[(0.9, 'item'), (0.15, 'other')]] + [[(0.0, ''), (0.0, '')]] * 5
    library = NS(names={'item': 'H.I.Fワッペン'}, match_many=lambda patches: pairs)
    monkeypatch.setattr(items, '_library', lambda *_: library)
    monkeypatch.setattr(execution, '_white_digits', lambda *_: 10)
    with execution.guidance(active):
        got = reader._action_select(frame)
        assert got['star'] == 270 and active.wappen_left == 10
        assert [v['hp_cost'] for v in got['options']] == [6, 8]
        assert state.star is None and state.options[0].hp_cost == unavailable
        pairs[0] = [(0.9, 'item'), (0.89, 'other')]
        reader._action_select(frame)
        assert active.wappen_left is None


@pytest.mark.parametrize('glyph, expected', [(6, 6), (None, 61), (1, 61)])
def test_lesson_wide_crop_repeats_trailing_digit_only_use_valid_isolated_glyph(monkeypatch, glyph, expected):
    from agent.production.vision import action

    options = [action.ActionOption('open_lesson', '', 'vo', (174, 1023), hp_cost=61),
               action.ActionOption('open_lesson', '', 'da', (357, 1023), hp_cost=8)]
    state = action.ActionSelectState(None, 2, 34, 34, 310, dict(vo=240, da=409, vi=326), {}, {}, 30, None, options)
    monkeypatch.setattr(action, '_cost_by_heart', lambda *_: 61)
    monkeypatch.setattr(digits, 'read_int',
                        lambda _, box, align: {(219, 928, 248, 952): glyph}[box] if align else None)
    actual = execution._action_parameters(None, state)
    assert [o.hp_cost for o in actual.options] == [expected, 8]


def _args(*, up=1):
    return dict(card_id=CARD, upgrade=up, deck_index=8, card_index=0, item_index=1,
                instance=9, customize_id='custom-1', levels=3, prices=[40, 40, 70], price=150)


def test_receipt_projection_only_after_delivery_and_uses_actual_instance(active):
    produce = dict(deck=[dict(card_id=CARD, upgrade=0), dict(card_id=CARD, upgrade=1)])
    state = contracts.GameState(mode='produce', produce=produce)
    original = ledger.events_from_step
    with route._record_card_changes():
        def read(page, kind, args, ok=True):
            events = ledger.events_from_step(page, dict(kind=kind, args=args), ok, {}, produce, seq=41)
            assert all(not e.problems() for e in events)
            return events
        assert not read('SPECIAL_GUIDANCE', 'CustomizeCard', _args(), False)
        event, = read('SPECIAL_GUIDANCE', 'CustomizeCard', _args())
        assert event.args['deck_index'] == 1 and event.args['instance'] == 9
        ledger._apply_deck(state, event)
        assert 'customize' not in produce['deck'][0]
        assert produce['deck'][1]['customize'] == {'custom-1': 3}
        args = dict(_args(up=0), service='customize', levels=1, prices=[40], price=40)
        upgrade, customize = read('HIF_ROUND_INTERVAL', 'IntervalBuy', args)
        assert upgrade.kind == 'CARD_UPGRADE' and upgrade.args['source'] == 'customize'
        assert customize.kind == 'CARD_CUSTOMIZE' and customize.args['deck_index'] == 0
        for e in [upgrade, customize]:
            ledger._apply_deck(state, e)
        assert produce['deck'][0]['upgrade'] == 1 and produce['deck'][0]['customize'] == {'custom-1': 1}
        assert read('SPECIAL_GUIDANCE', 'CustomizeCard', _args())[0].kind == 'UNMODELED_CHANGE'
        assert not read('HIF_ROUND_INTERVAL', 'IntervalBuy', dict(service='recover', target_hp=28))
        produce['items'] = ['customize_pitem-01-a']
        item, = read('SELECT_PITEM', 'ActivateEffect', dict(pick_indexes=[0], custom_item_id='customize_pitem-01-b'))
        assert item.args == dict(item_id='customize_pitem-01-b', replaces='customize_pitem-01-a')
        produce['deck'] = [dict(card_id=CARD, upgrade=0)]
        for page, action, source in [('CONSULT', 'ShopUpgradeCard', 'consult'),
                                     ('HIF_ROUND_INTERVAL', 'IntervalUpgradeCard', 'interval')]:
            event, = read(page, action, dict(card_id=CARD, upgrade=0))
            assert event.kind == 'CARD_UPGRADE' and event.args['source'] == source
    assert ledger.events_from_step is original


def test_report_actual_without_promoting_partial_to_success(active):
    c = contracts
    events = []
    s = NS(emit=events.append, state=NS(produce=dict(deck=[dict(card_id=CARD, upgrade=1)])))
    d = c.Decision(c.Action(c.ActionKind.CUSTOMIZE_CARD, _args()), plugin=PROFILE)
    res = NS(action=c.Action(c.ActionKind.CONTINUE), ok=False, error='定制只做了 2/3 级')
    execution.record_actual(s, NS(seq=8), d, res)
    assert not res.ok and d.action.args['levels'] == 3
    e, = events
    assert e.confirmed and e.args['levels'] == 2 and e.args['price'] == 80
    res.error = '定制只做了 0/3 级'
    execution.record_actual(s, NS(seq=8), d, res)
    assert len(events) == 1
    buy = c.Decision(c.Action(c.ActionKind.SHOP_BUY, dict(index=4)), plugin=PROFILE)
    end = NS(action=c.Action(c.ActionKind.SHOP_END), ok=True)
    actual = execution.record_actual(s, NS(seq=8), buy, end)
    assert actual.action == end.action and buy.action.kind is c.ActionKind.SHOP_BUY


def test_live_prices_checked_per_level_and_scope_restored(monkeypatch, active):
    raw = lambda cost: [{}, {'price': cost}]  # noqa: E731
    monkeypatch.setattr(sg, 'menu_items', raw)
    monkeypatch.setattr(sg, 'SpecialGuidanceLayout', partial(sg.SpecialGuidanceLayout, menu_items=raw))
    monkeypatch.setattr(sg, 'customize', lambda *a, layout=None, **kw: [
        bool((layout.menu_items if layout else sg.menu_items)(x)) for x in (40, 40, 90)])
    active.guidance = _args()

    def visit(core, obs, *, entered, customize, leave):
        assert customize(0, 1, levels=3) == [True, True, False]
        assert customize(0, 1, levels=3) == [True, True, True]

    monkeypatch.setattr(HifCore, '_special_guidance', visit)
    with execution.guidance(active):
        object.__new__(_CampaignCore)._special_guidance(None)
    assert sg.menu_items is raw


@pytest.mark.parametrize('case', ['decline', 'done', 'partial', 'limit', 'stale', 'wrong_card', 'wrong_branch', 'wrong_levels'])
def test_strict_guidance_requires_current_target_and_explicit_exit(monkeypatch, active, case):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    cls = _CampaignCore
    core = object.__new__(cls)
    page = 'SPECIAL_GUIDANCE'
    end = contracts.Action(contracts.ActionKind.CUSTOMIZE_END)
    row = dict(index=0, card_id=CARD, upgrade=1, customizations=[dict(item_index=1, id='custom-1')])
    fields = dict(cards=[row])
    sent, records = [], []
    active.strict = True
    active.planned = {page: end}
    core.MAX_CUSTOMIZE_STEPS = 1 if case == 'limit' else 2
    core.s = NS(state=NS(page_fields=fields), observe=lambda **kw: NS(seq=42),
                left_page=lambda *args: None, recover=lambda *args: None,
                record=lambda obs, **kw: records.append(kw))

    def blocked(area, reason):
        assert area == page
        raise ChinaiAcceptanceError(reason)

    def decide(area, state):
        assert area == page
        if case == 'stale':
            return contracts.Decision(end)
        if case == 'decline' or records:
            active.planned[area] = end
        else:
            active.guidance = _args()
            active.planned[area] = contracts.Action(contracts.ActionKind.CUSTOMIZE_CARD, active.guidance)
            if case == 'wrong_card':
                row['upgrade'] = 0
            if case == 'wrong_branch':
                row['customizations'][0]['id'] = 'custom-2'
            if case == 'wrong_levels':
                return contracts.Decision(contracts.Action(contracts.ActionKind.CUSTOMIZE_CARD, dict(_args(), levels=1)))
        return contracts.Decision(active.planned[area])

    def customize(card, item, **kw):
        sent.append((card, item, kw['levels']))
        return NS(ok=case != 'partial', error='定制只做了 2/3 级', page_after=page)

    active.blocked = blocked
    core.deciders = NS(decide=decide)
    monkeypatch.setattr(sg, 'customize', customize)
    monkeypatch.setattr(sg, 'leave', lambda: sent.append('leave') or NS(ok=True))
    original = cls._special_guidance
    with execution.guidance(active):
        if case in ('decline', 'done'):
            core.on_special_guidance()
            assert sent == (['leave'] if case == 'decline' else [(0, 1, 3), 'leave'])
        else:
            with pytest.raises(ChinaiAcceptanceError):
                core.on_special_guidance()
            assert sent == ([(0, 1, 3)] if case in ('partial', 'limit') else [])
        # The interval shelf uses this executor independently of special guidance.
        assert sg.customize is customize and page not in active.planned
        if case == 'partial':
            receipt, = records
            assert not receipt['execution'].ok and receipt['decision'].action.args['levels'] == 3
    assert cls._special_guidance is original


@pytest.mark.parametrize('case', ['direct', 'after_confirm', 'wrong', 'cancel', 'unread', 'stale',
                                  'late_grid', 'confirmed_after_retry'])
def test_change_cells_go_through_hiro_buy_and_actual_change_receipt(monkeypatch, active, case):
    from agent.production.vision import deck
    from agent.production.produce import shop

    old = 'p_card-01-men-2_011'
    slot = 2 if case == 'direct' else 3
    cell = [445 if slot == 2 else 605, 560]
    args = dict(service='change', index=slot, card_id=CARD, price=50, upgrade=1,
                remove_card_id=old, remove_upgrade=1, instance=11)
    action = contracts.Action(contracts.ActionKind.INTERVAL_BUY, args)
    fields = dict(interval=dict(changes=[dict(index=slot, card_id=CARD, center=cell,
                                               price=80 if case == 'stale' else 50)]))
    pages, physical, clock = ['shelf'], [], [0.]
    rt = NS(clock=lambda: clock[0], sleep=lambda delay: clock.__setitem__(0, clock[0] + delay),
            classify=lambda im: NS(name=iv.PAGE if im == 'back' else im))

    def tap(x, y):
        physical.append([x, y])
        if [x, y] == cell:
            pages.append('selected')
        elif (x, y) == shop.EXCHANGE_TAP:
            pages.append('confirm' if case in ('after_confirm', 'wrong', 'unread', 'late_grid',
                                              'confirmed_after_retry') else 'grid')
        elif (x, y) == shop.CONFIRM_TAP:
            if case == 'confirmed_after_retry' and physical.count(list(shop.CONFIRM_TAP)) == 1:
                return
            pages.append('unknown' if case in ('unread', 'late_grid') else 'grid')
        elif (x, y) == shop.CANCEL_TAP:
            pages.append('back')
        else:
            assert pages[-1] == 'grid' and (x, y) == (123, 678)
            pages.append('back')

    def change(_, *, card_id, remove_upgrade):
        assert pages[-1] == 'grid' and (card_id, remove_upgrade) == (old, 1)
        if case == 'cancel':
            ops.device.click(*shop.CANCEL_TAP)
            return False
        ops.device.click(123, 678)
        ops.LAST_CHANGED = dict(card_id=old, upgrade=1)
        return True

    monkeypatch.setattr(ops, 'LAST_CHANGED', None)
    monkeypatch.setattr(ops, 'change_stage2', change)
    def dispatch(x, y):
        tap(x, y)
        return len(physical)

    rt.device = NS(tap=dispatch)
    monkeypatch.setattr(ui_templates, 'tpl', lambda _: NS(exists=lambda im: im == 'grid'))

    def confirm_kind(im, *, by_title=False):
        # This fixture has only the exchange title. The card grid must never
        # be accepted as a confirmation merely because the button is lit.
        return 'exchange' if im == 'confirm' and by_title else None

    monkeypatch.setattr(deck, 'confirm_kind', confirm_kind)
    monkeypatch.setattr(shop, 'cancel_reroll_dialog', lambda r: None)
    monkeypatch.setattr(shop, 'clear_comm_error', lambda r: None)
    monkeypatch.setattr(iv, '_clear_recover_dialog', lambda r, **kw: None)
    monkeypatch.setattr(shop, 'consult_idle', lambda im: im in ('shelf', 'back'))
    monkeypatch.setattr(shop, 'cancel_visible', lambda im: im in ('confirm', 'grid'))
    monkeypatch.setattr(shop, 'button_sv', lambda *args: (0, 0))
    monkeypatch.setattr(shop, 'orange_lit', lambda *args: True)
    monkeypatch.setattr(shop, 'selected', lambda im, pos: im == 'selected')

    def shoot():
        if case == 'late_grid' and pages[-1] == 'unknown' and clock[0] > shop.SKIP_EVERY + 1:
            pages.append('grid')
        return pages[-1]

    def execute(a, pf, *, runner):
        return iv.execute_interval(a, pf, shoot=shoot, click=dispatch, runner=runner,
            clock=rt.clock, sleep=rt.sleep, calib=False, ocr=lambda _: [],
            confirm_reader=lambda im: dict(kind=confirm_kind(im, by_title=True),
                                           item=dict(card_id=old if case == 'wrong' else CARD)))

    with devices.bound(rt):
        result = route._interval_execution(rt, execute)(action, fields)
    assert physical == result.taps
    assert physical.count(cell) == int(case != 'stale')
    assert list(shop.SKIP_TAP) not in physical
    assert physical.count(list(shop.CONFIRM_TAP)) == (2 if case == 'confirmed_after_retry' else
                                                      int(case in ('after_confirm', 'unread', 'late_grid')))
    assert result.ok is (case in ('direct', 'after_confirm', 'late_grid', 'confirmed_after_retry'))
    emitted = []
    execution.record_actual(NS(emit=emitted.append), NS(seq=55),
                            NS(plugin=PROFILE, action=action), result)
    assert [e.kind for e in emitted] == (['UNMODELED_CHANGE'] if case == 'unread' else [])
    state = contracts.GameState(mode='produce', produce=dict(deck=[
        dict(card_id=old, upgrade=0), dict(card_id=old, upgrade=1, customize={'a': 2})]))
    with route._record_card_changes():
        events = ledger.events_from_step(iv.PAGE, action.to_dict(), result.ok, fields, state.produce, seq=55)
        if not result.ok:
            assert not events
            return
        assert [e.kind for e in events] == ['CARD_CHANGE', 'ROUND_INTERVAL_BUY']
        assert not any(e.problems() for e in events)
        assert events[1].args['price'] == 50
        for event in events:
            ledger._apply_deck(state, event)
        assert state.produce['deck'] == [dict(card_id=old, upgrade=0), dict(card_id=CARD, upgrade=1)]


@pytest.mark.parametrize('actual', [None, dict(card_id='other', upgrade=1), dict(card_id=CARD, upgrade=None)])
def test_change_without_matching_receipt_never_credits_the_shelf(monkeypatch, actual):
    monkeypatch.setattr(ops, 'LAST_CHANGED', actual)
    action = dict(kind='IntervalBuy', args=dict(service='change', remove_card_id=CARD, remove_upgrade=0,
                                              card_id='new', upgrade=0, price=50))
    result = execution.receipt_events('HIF_ROUND_INTERVAL', action, {}, [NS(kind='SHOP_BUY')], seq=42)
    assert [e.kind for e in result] == ['UNMODELED_CHANGE']


@pytest.mark.parametrize('level', [0, 1])
def test_interval_receipt_edits_one_equivalent_card_and_preserves_solver_handle(level):
    deck = [dict(card_id=CARD, upgrade=level, customized=False) for _ in range(2)]
    state = contracts.GameState(mode='produce', produce=dict(deck=deck))
    args = dict(_args(up=level), service='customize', prices=[40], price=40, levels=1,
                instance=15, deck_index=1, customized=False, matching_copies=2)
    action = dict(kind='IntervalBuy', args=args)
    events = execution.receipt_events('HIF_ROUND_INTERVAL', action, state.produce, [], seq=241)
    assert [e.kind for e in events] == ([] if level else ['CARD_UPGRADE']) + ['CARD_CUSTOMIZE']
    for event in events:
        assert event.args['instance'] == 15 and event.args['deck_index'] == 0
        ledger._apply_deck(state, event)
    assert deck[0]['upgrade'] == 1 and deck[0]['customize'] == {'custom-1': 1}
    assert deck[1] == dict(card_id=CARD, upgrade=level, customized=False)
    unmatched, = execution.receipt_events('HIF_ROUND_INTERVAL', action, state.produce, [], seq=246)
    assert unmatched.kind == 'UNMODELED_CHANGE'
    args.update(instance=13, matching_copies=1)
    events = execution.receipt_events('HIF_ROUND_INTERVAL', action, state.produce, [], seq=247)
    assert events[-1].args['deck_index'] == 1 and events[-1].args['instance'] == 13


@pytest.mark.parametrize('case', ['ok', 'missing', 'unconfirmed', 'twins', 'marked', 'no_match', 'toast'])
def test_interval_reuses_grid_and_confirmation_without_buying_wrong_slot(monkeypatch, active, case):
    from agent.production.vision import shop
    from agent.production.vision import customize as vision

    c = contracts
    taps = []
    page = ['interval']
    boxes = {'interval': [('カスタマイズ', 1, (310, 905, 540, 940))],
             'grid': [('カスタマイズ可能スキルカード', 1, (50, 90, 120, 150)), ('戻る', 1, (25, 968, 125, 1042))]}
    if case == 'missing':
        boxes['interval'] = []
    class Runner:
        def __init__(self, *a, **kw):
            self.taps, self.waited = taps, 0

        def shoot(self):
            return page[0]

        def ocr(self, im):
            return boxes[im]

        def tap(self, point):
            taps.append(point)
            page[0] = 'grid' if page[0] == 'interval' else 'interval'

        def until(self, predicate, timeout):
            if case == 'toast' and self.shoot() == 'interval':
                assert not predicate('toast')
            return predicate(self.shoot()), self.shoot()

        def result(self, ok, error=None, **kw):
            return NS(ok=ok, taps=taps, error=error)

    def customize(i, index, **kw):
        assert (i, index) == (5, 1) and kw['levels'] == 1
        assert kw['layout'].menu_items(40)
        return NS(ok=True, taps=[list(kw['layout'].exec_tap)], waited_s=1)
    monkeypatch.setattr(iv, 'Run', Runner)
    monkeypatch.setattr(iv, 'on_interval', lambda image, _: image in ('interval', 'toast'))
    cards = [dict(card_id=CARD, index=2, upgrade=1), dict(card_id=CARD, index=5, upgrade=0, customized=False)]
    if case in ('twins', 'marked', 'no_match'):
        cards.insert(1, dict(card_id=CARD, index=4, upgrade=0, customized=True))
    if case == 'twins':
        cards.append(dict(card_id=CARD, index=8, upgrade=0, customized=False))
    if case == 'no_match':
        cards[-1]['customized'] = None
    monkeypatch.setattr(vision, 'read_special_guidance', lambda _: dict(cards=cards))
    monkeypatch.setattr(vision, 'master_offers', lambda key, up: [dict(id='custom-1', item_index=1)] if up else [])
    success = case in ('ok', 'twins', 'marked', 'toast')
    monkeypatch.setattr(shop, 'read_interval_shelf', lambda image: dict(
        interval=dict(customize=dict(left=None if image == 'toast' else (1 if success else 2)))))
    monkeypatch.setattr(sg, 'customize', customize)
    monkeypatch.setattr(sg, 'menu_items', lambda price: [{}, dict(price=price)])
    monkeypatch.setattr(sg, 'SpecialGuidanceLayout', partial(sg.SpecialGuidanceLayout, menu_items=sg.menu_items))
    args = dict(_args(up=0), service='customize', prices=[40], price=40, levels=1)
    if case in ('twins', 'marked', 'no_match'):
        args.update(matching_copies=2 if case == 'twins' else 1, customized=False)
    action = c.Action(c.ActionKind.INTERVAL_BUY, args)
    rt = NS(clock=lambda: 0, sleep=lambda _: None)
    fields = dict(interval=dict(customize=dict(left=2)))
    dispatch = route._interval_execution(rt, lambda *_: pytest.fail('regular buy called'))
    if case == 'unconfirmed':
        result = dispatch(action, fields)
        result.action = action
        assert not result.ok and '已经提交' in result.error and not active.interval_custom
        events = []
        decision = c.Decision(action, 'selection', 'plugin', plugin=PROFILE)
        assert execution.record_actual(NS(emit=events.append), NS(seq=8), decision, result) is decision
        assert [(ev.kind, ev.args) for ev in events] == [('UNMODELED_CHANGE', {'field': 'produce.deck'})]
        assert taps.count(list(sg.EXEC_TAP)) == 1
    elif success:
        assert dispatch(action, fields).ok
        assert taps == [(425, 922), list(sg.EXEC_TAP), (75, 1005)]
    elif case == 'no_match':
        assert not dispatch(action, fields).ok
        assert taps == [(425, 922), (75, 1005)]
    else:
        assert not dispatch(action, fields).ok
        assert not taps and not active.interval_custom


@pytest.mark.parametrize('case', ['billed', 'same_count', 'other_price', 'other_deck', 'not_submitted', 'later'])
def test_interval_paid_recovery_records_only_the_observed_edit(monkeypatch, case):
    from agent.production.vision import pages
    from agent.route.chinai77_state import ChinaiState

    ct = contracts
    page = 'HIF_ROUND_INTERVAL'
    args = dict(_args(), service='customize', prices=[40], price=40, levels=1, instance=13,
                deck_index=0, customized=False, matching_copies=2)
    action = ct.Action(ct.ActionKind.INTERVAL_BUY, args)
    taps = [[287, 626], [521, 1158], [364, 929]]
    if case != 'not_submitted':
        taps.append([501, 1160])
    before = dict(interval=dict(customize=dict(left=2)), produce_point=116)
    after = dict(interval=dict(customize=dict(left=2 if case == 'same_count' else 1)),
                 produce_point=46 if case == 'other_price' else 76)
    monkeypatch.setattr(iv, 'on_interval', lambda *_: True)
    monkeypatch.setattr(pages, 'read_interval', lambda _: after)
    step = NS(seq=252, state=NS(page_fields=before), observation=NS(page=NS(name=page)),
              execution=NS(action=action, taps=taps, ok=False),
              events=[NS(kind='UNMODELED_CHANGE', args=dict(field='produce.deck'))])
    tracker = object.__new__(ChinaiState)
    tracker.cards = {(CARD, 1): (1, {'custom-1'})}
    tracker.prices = {('custom-1', 1): 40}
    tracker._run = dict(deck_known=False, last_action=252, last_event=253 if case == 'later' else 252,
                        last_seen={'action/UNMODELED_CHANGE/': 1}, deltas={}, facts={}, day=None,
                        visit=dict(cards=[], customized=0),
                        deck=[dict(id=CARD, up=1, n=n, cz=[]) for n in (13, 15)])
    advisor = NS(interval_custom=False, tracker=tracker, trace=NS(next_seq=lambda: 260))
    deck = [dict(card_id=CARD, upgrade=1, customized=False) for _ in range(2)]
    if case == 'other_deck':
        deck.pop()
    events, records = [], []
    session = NS(state=ct.GameState(produce=dict(deck=deck)), emit=events.append,
                 observe=lambda **kwargs: NS(seq=260), record=records.append)
    success = execution._observe_interval_charge(NS(session=session), advisor, step, 'shelf')
    assert success == advisor.interval_custom == (case == 'billed')
    assert not step.execution.ok and len(records) == len(events) == int(success)
    if success:
        event, = events
        assert (event.seq, event.ref, event.origin, event.confirmed) == (260, {'decision_seq': 252}, 'observed', True)
        tracker._events(events)
        assert tracker._run['visit'] == dict(cards=[13], customized=1)
        assert [c['cz'] for c in tracker._run['deck']] == [[['custom-1', 1]], []]
        assert not execution._observe_interval_charge(NS(session=session), advisor, step, 'shelf')
        assert len(events) == 1
    else:
        assert not tracker._run['deck_known']


def test_interval_reuses_only_unique_active_card_for_another_paid_level(monkeypatch):
    args = dict(_args(), customized=True, matching_copies=1, continuing=True, price=70, levels=1)
    cards = [dict(card_id=None, in_progress=True), dict(card_id=CARD, upgrade=1, customized=False)]
    monkeypatch.setattr(card_vision, 'card_version', lambda *_: NS(name='テスト+'))
    assert not execution._interval_target_rows(cards, dict(args, continuing=False))
    assert execution._interval_target_rows(cards, args) == [cards[0]]
    assert cards[0]['name'] == 'テスト+' and cards[0]['card_id'] is None
    assert not execution._interval_target_rows([*cards, dict(in_progress=True)], args)
    assert not execution._interval_target_rows([dict(in_progress=True, card_id='other')], args)
    before = dict(interval=dict(customize=dict(left=1)), produce_point=76)
    after = dict(before, produce_point=6)
    assert execution._billed_customization(before, args, after)
    assert not execution._billed_customization(before, args, before)
    assert not execution._billed_customization(before, dict(args, continuing=False), after)


def test_interval_popup_menu_and_direct_receipt_do_not_repeat_confirmation(monkeypatch):
    original = (sg.CUSTOMIZE_TAP, sg.EXEC_TAP, sg.menu_items, sg._exec_confirm)
    boxes = [('スポットライト+', 1, (185, 105, 455, 145)), ('カスタマイズメニュー', 1, (190, 811, 400, 846)),
             ('一覧にもどる', 1, (105, 1145, 260, 1178)), ('あと2回', 1, (305, 875, 430, 901)),
             ('40', 1, (347, 950, 385, 980))]
    toast = [('スポットライト+をカスタマイズしました', 1, (103, 975, 685, 1050))]
    monkeypatch.setattr(sg, '_wait', lambda r, check: (check(toast, None), None, toast))
    layout = execution._interval_layout(sg, (521, 1159))
    assert layout.customize_tap == (521, 1159) and layout.exec_tap == (501, 1160)
    assert layout.on_menu(boxes) and layout.name_in(boxes, 'スポットライト', (150, 150, 720, 520))
    preview = [('カスタマイズメニュー', 1, (261, 388, 455, 410)), ('もどる', 1, (195, 1141, 285, 1177)),
               ('カスタマイズ可能スキルカードあと2枚', 1, (179, 1079, 540, 1101))]
    assert sg.on_grid(preview) and not layout.on_menu(preview)
    row = layout.menu_items(boxes)[1]
    assert row['price'] == 40 and row['left'] == 2 and row['center'][1] == 929
    icons = [('②', 1, (290, 958, 320, 981)), ('2', 1, (290, 958, 320, 981))]
    assert layout.menu_items(icons + boxes)[1]['price'] == 40
    assert layout.menu_items(icons)[1]['price'] is None
    assert layout.menu_items([('40', 1, (347, 981, 385, 1005))])[1]['price'] == 40
    assert layout.exec_confirm(None, 1)
    assert (sg.CUSTOMIZE_TAP, sg.EXEC_TAP, sg.menu_items, sg._exec_confirm) == original
    assert execution._customization_submitted(sg, [[287, 626], [521, 1159], [364, 929], [501, 1160]])
    assert not execution._customization_submitted(sg, [[287, 626], [501, 1160]])


def test_interrupted_interval_menu_returns_to_shelf_without_executing(monkeypatch):
    from agent.production.produce import ops as actions

    taps = []
    menu = [('一覧に戻る', 1, (110, 1140, 310, 1180)), ('実行する', 1, (435, 1143, 600, 1176))]
    grid = [('もどる', 1, (195, 1141, 285, 1177)), ('×終了', 1, (586, 1061, 701, 1105)),
            ('カスタマイズ可能スキルカードあと2枚', 1, (179, 1079, 540, 1101))]
    frames = iter([grid, [('インターバル', 1, (15, 25, 197, 80))]])
    monkeypatch.setattr(iv.device, 'screenshot', lambda: next(frames))
    monkeypatch.setattr(iv.device, 'click', lambda x, y: taps.append((x, y)))
    monkeypatch.setattr(actions, 'ocr_boxes', lambda im: im)
    advisor = NS(interval_custom=False)
    rt = NS(clock=lambda: 0, sleep=lambda t: pytest.fail('unexpected wait'))
    assert not execution._return_from_interval_menu(rt, advisor, menu + [('実行確認', 1, (5, 8, 275, 45))])
    assert not taps and not advisor.interval_custom
    assert execution._return_from_interval_menu(rt, advisor, menu)
    assert taps == [(210, 1160), (240, 1159)] and advisor.interval_custom


@pytest.mark.parametrize('case', ['open', 'submitted', 'settled', 'other', 'spent', 'shelf'])
def test_resume_open_interval_grid_uses_only_unbilled_chinai_proposal(monkeypatch, tmp_path, active, case):
    from agent.production.vision import deck
    from agent.production.produce import ops as actions

    page = 'HIF_ROUND_INTERVAL'
    (tmp_path / 'steps.jsonl').touch()
    active.trace = NS(dir=tmp_path)
    active.interval_custom = False
    active.strict = True
    c = contracts
    action = c.Action(c.ActionKind.INTERVAL_BUY, dict(_args(), service='customize', matching_copies=2, customized=False))
    decision = c.Decision(action, plugin=PROFILE if case != 'other' else 'hiro')
    taps = [[457, 939]]
    if case == 'submitted':
        taps.extend([[287, 626], [521, 1159], [497, 1083]])
    if case == 'shelf':
        taps = [[287, 626], [521, 1158], [230, 1160], [240, 1159]]
    monkeypatch.setattr(iv, 'on_interval', lambda *_: case in ('submitted', 'shelf'))
    step = NS(decision=decision, observation=NS(page=NS(name=page)),
              execution=NS(action=action, ok=case == 'settled', taps=taps,
                           page_after=page if case in ('shelf', 'submitted') else None),
              state=NS(page_fields=dict(interval=dict(customize=dict(left=2)))))
    monkeypatch.setattr(contracts, 'read_steps', lambda root: [step])
    left = 1 if case == 'spent' else 2
    boxes = [('×終了', 1, (586, 1061, 701, 1105)), (f'カスタマイズ可能スキルカードあと{left}枚', 1, (179, 1079, 540, 1101)),
             ('もどる', 1, (195, 1141, 285, 1177)), ('カスタマイズ', 1, (434, 1143, 609, 1176))]
    monkeypatch.setattr(actions, 'ocr_boxes', lambda img: boxes)
    calls = []

    def read(img, region, geometry):
        assert img == 'live' and region[1] < 567 and geometry == 'dialog'
        return [dict(index=i, card_id=CARD, upgrade=1, customized=False, dimmed=False) for i in (1, 3)]

    def finish(rt, proposed, fields, *, opened):
        grid, enter = opened
        assert proposed == action and fields == step.state.page_fields
        assert enter == (521, 1159) and [row['index'] for row in grid['cards']] == [1, 3]
        assert execution._interval_back(sg, boxes) == (240, 1159)
        calls.append('customize')
        return NS(ok=True)

    monkeypatch.setattr(deck, 'read_card_grid', read)
    monkeypatch.setattr(execution, 'customize_interval', finish)
    rt = NS(screen=NS(shot=lambda: NS(img='live')),
            session=NS(observe=lambda **kw: kw['scene'],
                       record=lambda obs, **kw: calls.append((obs, kw['decision'], active.shelf))))
    assert execution.resume_interval_customization(rt, active) == (case == 'open')
    assert calls == (['customize', (page, decision, page)] if case == 'open' else [])
    assert active.interval_custom == (case in ('open', 'shelf'))
    assert not execution.resume_interval_customization(rt, active)


@pytest.mark.parametrize('chosen', [True, False])
def test_only_explicit_chinai_end_suppresses_automatic_heal(active, chosen):
    from agent.production.produce import shop

    c = contracts
    calls = []
    core = object.__new__(route._HifRun)
    core.rt = NS()
    core.deciders, core.profile = NS(interval_target_hp=30), NS()

    def decide(pf):
        active.interval_end = chosen
        return c.Decision(c.Action(c.ActionKind.INTERVAL_END))

    def run(action, fields, *, runner=None):
        if action.kind is c.ActionKind.INTERVAL_BUY:
            assert runner is not None and action.args == {'service': 'recover', 'target_hp': 30}
        calls.append(action.kind.value)
        return NS(ok=True, taps=[list(shop.END_TAP)] if action.kind is c.ActionKind.INTERVAL_END else [])

    result = core._interval_loop(
        lambda: {}, decide, None, execute=run, hp_target=lambda m: m,
        status=lambda: (30 if calls else 28, 30, 40))
    assert result and calls == (['IntervalEnd'] if chosen else ['IntervalBuy', 'IntervalEnd'])


@pytest.mark.parametrize('page, buy, end', [
    ('CONSULT', 'SHOP_BUY', 'SHOP_END'),
    ('HIF_ROUND_INTERVAL', 'INTERVAL_BUY', 'INTERVAL_END'),
])
def test_acceptance_uses_each_shop_decision_once_and_rejects_unplanned_cleanup(active, page, buy, end):
    from agent.route.chinai77_strict import ChinaiAcceptanceError, shop_action

    c = contracts
    sent = []
    action = c.Action(c.ActionKind[buy], {'slot': 2})

    def dispatch(value, fields):
        sent.append((value, fields))
        return NS(ok=True)

    def stop(area, reason):
        assert area == page
        raise ChinaiAcceptanceError(reason)

    assert shop_action(active, page, dispatch) is dispatch
    active.strict = True
    active.planned = {page: action}
    active.blocked = stop
    run = shop_action(active, page, dispatch)
    assert page not in active.planned
    active.planned[page] = action
    assert run(action, {'step': 1}).ok
    with pytest.raises(ChinaiAcceptanceError):
        run(action, {'step': 2})
    active.planned[page] = action
    with pytest.raises(ChinaiAcceptanceError):
        run(c.Action(c.ActionKind[end]), {'step': 3})
    assert sent == [(action, {'step': 1})]


def test_consult_purchase_dispatches_both_dialogs_instead_of_tapping_through(monkeypatch):
    from unittest.mock import Mock

    from agent.production.vision import pages
    from agent.production.produce import shop
    from agent.production.runtime import loop
    from agent.production.vision.classify import PageHit

    now = [0.]
    rt = loop.Runtime(NS(name='offline', tap=Mock(return_value=1)), classify=lambda img: PageHit(img.page, 'offline', fields={}),
                      clock=lambda: now[0], sleep=lambda delay: now.__setitem__(0, now[0] + delay))
    c = contracts
    visited = []
    def handle(runtime, image, hit):
        visited.append(hit.name)
        return loop.DONE
    rt.handlers = dict.fromkeys(('PDRINK_MAX', 'PDRINK_MAX_CONFIRM'), handle)
    monkeypatch.setattr(pages, 'dialog_header', lambda img: (1, 2))
    sequence = iter([NS(page='PDRINK_MAX', idle=False), NS(page='PDRINK_MAX_CONFIRM', idle=False),
                     NS(page='CONSULT', idle=True)])
    action = c.Action(c.ActionKind.SHOP_BUY, {'index': 6})
    runner = route._purchase_runner(rt, shop.Run)
    run = runner(action, 'CONSULT', lambda: next(sequence), rt.raw_device.tap, rt.clock, rt.sleep)
    run.tap(shop.CONFIRM_TAP)
    run.until(lambda img: img.idle, 12, tick=lambda _: pytest.fail('tapped through drink dialog'))
    assert visited == ['PDRINK_MAX', 'PDRINK_MAX_CONFIRM']
    rt.raw_device.tap.assert_called_once_with(*shop.CONFIRM_TAP)
