"""Synthetic ordinary-shop inventory, proposals and controller receipts. No game or model."""
from copy import deepcopy
from enum import Enum
from types import SimpleNamespace as NS

import pytest

from agent.route import chinai77_menu as menus
from agent.route import consult_discard as discard
from agent.route import consult_discard_ui as ui

DRINK = 'テスト茶'
IDOL = 'i_card-test-idol'
KINDS = Enum('Kind', dict(DISCARD_DRINK='DiscardDrink', SHOP_END='ShopEnd', SHOP_BUY='ShopBuy'))


def _action(kind, **args):
    return NS(kind=kind, args=args)


def _fields(stock=('a', 'b', 'a', 'c'), capacity=4, points=120):
    rows = [dict(index=i, kind='card', card_id=f'c{i}', price=60, purchased=False, upgrade=0) for i in range(4)]
    rows += [dict(index=i, kind='drink', drink_id=f'd{i}', price=50, purchased=False) for i in range(4, 8)]
    rows[4] = dict(index=4, kind='drink', purchased=True)
    return dict(drinks=list(stock), drink_capacity=capacity, produce_point=points, stamina=25, complete=True,
                shelf=rows, rerolls_left=1, services={k: dict(price=100, available=True) for k in ('upgrade', 'delete')})


def _snapshot(fields):
    return discard.read_snapshot(fields, 'produce-007', 12, 4)


def _after(fields, index):
    updated = deepcopy(fields)
    updated['drinks'].pop(index)
    return updated


def _shop(fields, choose, *, allow=True, strict=True):
    page = object.__new__(menus._Page)
    page.s = _snapshot(fields)
    page.s['visit'] = dict(rolls=0)
    page.kw = dict(chinai_strict=strict)
    page.policy = NS(allow_consult_discard=allow, choose=choose)
    page.fields = fields
    page.state = NS(sources={}, produce={})
    page.stage, page.backtracks, page.path = 'selection', None, []
    page.action = lambda kind, **kw: _action(KINDS[kind], **kw)
    return page.shop()


def test_consult_appends_physical_indices_and_next_decision_rechecks_the_store():
    fields = _fields()
    calls = []

    def choose(stage, game, slots):
        calls.append(1)
        assert stage == 'selection'
        assert game.s['shop']['shelf'][4] == dict(what='drink', bought=True)
        if len(calls) == 1:
            assert [n for n in slots if n >= 12] == [12, 13, 14, 15]
            assert not set(slots).intersection(range(4, 8))
            assert game.options()[14] == dict(drop_drink=True, id='a', i=2)
            return 14
        assert 5 in slots and all(n < 12 for n in slots)
        return 5

    action = _shop(fields, choose)
    assert action.kind is KINDS.DISCARD_DRINK and action.args['discard'] == [2]
    assert not action.args['receive'] and 'buy' not in action.args
    current = _after(fields, 2)
    discard.validate_discard_receipt(action.args['before'], _snapshot(current), 2)
    order = _shop(current, choose)
    assert order.kind is KINDS.SHOP_BUY and order.args == dict(index=5)


@pytest.mark.parametrize('allow,strict,points', [(False, True, 120), (True, False, 120), (True, True, 10)])
def test_legacy_unverified_or_unaffordable_never_offers_discard(allow, strict, points):
    def leave(stage, game, slots):
        assert all(n < 12 for n in slots)
        assert not set(slots).intersection(range(4, 8))
        if not allow or not strict:
            assert len(game.options()) == 12
        return 11

    assert _shop(_fields(points=points), leave, allow=allow, strict=strict).kind is KINDS.SHOP_END


@pytest.mark.parametrize('cap,index', [(3, 0), (3, 2), (4, 1), (4, 3)])
def test_three_or_four_drink_capacity_does_not_depend_on_full_badge(cap, index):
    fields = _fields(tuple('abcd'[:cap]), cap)
    before = discard.read_snapshot(fields, 'produce-008', 6, cap)
    after = _after(fields, index)
    after['drink_capacity'] = None  # the fourth cup may no longer be visible
    discard.validate_discard_receipt(before, discard.read_snapshot(after, 'produce-008', 6, cap), index)


@pytest.mark.parametrize('edit', [
    lambda s: s.update(produce_id='produce-008'), lambda s: s.update(step=13), lambda s: s.update(pp=119),
    lambda s: s.update(stamina=24), lambda s: s.update(drink_limit=3), lambda s: s.update(drinks=['b', 'a', 'c']),
    lambda s: s.update(drinks=['a', 'b', 'a', 'c']), lambda s: s['shop'].update(refresh=0),
    lambda s: s['shop']['shelf'][5].update(price=19), lambda s: s['shop']['shelf'][1].update(id='different'),
    lambda s: s['shop']['shelf'][2].update(bought=True), lambda s: s['shop']['shelf'].pop(),
])
def test_receipt_is_not_just_an_occupancy_count(edit):
    fields = _fields()
    before, after = _snapshot(fields), _snapshot(_after(fields, 2))
    edit(after)
    with pytest.raises(ValueError):
        discard.validate_discard_receipt(before, after, 2)


def _dialog(what):
    def box(text, x, y, w):
        return (text, .99, (x, y, x+w, y+26))

    if what == 'detail':
        return [box('Pドリンク詳細', 59, 777, 215), box(DRINK, 203, 879, 120), box('捨てる', 560, 878, 84)]
    if what == 'confirm':
        return [box('廃棄確認', 62, 851, 132), box('本当に「' + DRINK + '」を捨てますか？', 94, 954, 499),
                box('いいえ', 151, 1145, 91), box('はい', 470, 1145, 82)]
    return []


class Stopped(Exception):
    pass


def _runtime(monkeypatch):
    fields = _fields()
    state = NS(page=NS(name='CONSULT'), pending_page=None, page_fields=fields, produce=dict(mode='produce-007', step=12))
    action = _shop(fields, lambda *args: 14)
    rt = NS(session=NS(state=state), raw_device=NS(sequence=0), sent=[], screen=NS(), shots=0, elapsed=0.,
            before=fields, after=_after(fields, 2), logs=[], order=['before', 'detail', 'confirm', 'after'])
    rt.clock = lambda: rt.elapsed
    rt.sleep = lambda t: setattr(rt, 'elapsed', rt.elapsed + t)
    rt.checkpoint = lambda: None
    rt.classify = lambda img: NS(name='CONSULT')

    def shot():
        rt.raw_device.sequence += 1
        phase = rt.order[len(rt.sent)]
        img = NS(shape=(1280, 720, 3), phase=phase)
        dialog = dict(title=phase, danger=False) if phase in ('detail', 'confirm') else None
        frame = NS(img=img, t=rt.clock(), has_dialog=bool(dialog), dialog=dialog, boxes=_dialog(phase))
        rt.screen.frame = frame
        return frame
    rt.screen.shot = shot

    def send(x, y):
        rt.sent.append((x, y))
        return len(rt.sent)
    rt.raw_device.tap = send
    rt.device = NS(tap_with_receipt=lambda x, y, submit: submit(x, y, dispatch=rt.raw_device.tap))

    def stop(area, message):
        assert area == 'CONSULT'
        raise Stopped(message)
    advisor = NS(strict=True, package_mode=True, segment='qualify', idol=IDOL, shelf='CONSULT', details={}, run_trace='trial',
                 blocked=stop, persist=lambda: None, policy=NS(allow_consult_discard=True))

    def save(*, flush):
        assert flush
        rt.logs.append(deepcopy(advisor.details))
    advisor.save = save
    centers = [(62, 1200), (147, 1200), (233, 1200), (318, 1200)]

    def slots(img):
        stock = getattr(rt, img.phase)['drinks']
        return [dict(name=DRINK, center=point, slot=i, state='drink' if i < len(stock) else 'empty',
                     drink_id=stock[i] if i < len(stock) else None) for i, point in enumerate(centers)]

    def words(img, roi):
        return [NS(text=t, conf=c, rect=box) for t, c, box in _dialog(img.phase) if box[1] >= roi[1]]

    modules = {'vision.extract': NS(_consult=lambda img: getattr(rt, img.phase)), 'runtime.guard': NS(FRESH_S=.5),
               'vision.pages': NS(dialog_header=lambda img: (760, 810) if img.phase == 'detail' else (843, 897)),
               'vision.shop': NS(expected_price=lambda item, sale: 35 if sale else 50),
               'vision.ocr': NS(screen_texts=words),
               'vision.items': NS(read_drink_slots=slots, DRINK_CENTERS=centers, DRINK_ROWS_DY=(0, 13)),
               'produce.shop': NS(consult_idle=lambda img: True)}
    # Inject observations at the actual local reader, leaving the real guard
    # and receipt types intact for the full consultation test below.
    from importlib import import_module

    rt.modules = {}
    for name, fake in modules.items():
        target = import_module('agent.production.' + name)
        rt.modules[name] = target
        for attr, value in vars(fake).items():
            monkeypatch.setattr(target, attr, value)
    original = lambda *args, **kw: pytest.fail('unexpected shop action')
    return rt, advisor, action, ui.wrap_execute(rt, advisor, original)


@pytest.mark.parametrize('label,score,verified', [
    ('35', .98, True), ('50 35', .97, True), ('35', .4, False), ('50', .99, False), ('', .99, False)])
def test_discard_for_a_discount_needs_readable_sale_digits(monkeypatch, label, score, verified):
    rt, _, _, _ = _runtime(monkeypatch)
    shelf = rt.before['shelf']
    shelf[6].update(sale=True, price=35)
    for name, value in dict(COLS=[65, 220, 375, 530], CELL=125, DRINK_Y=668, PRICE_BAND={668: (798, 838)}).items():
        monkeypatch.setattr(rt.modules['vision.shop'], name, value)
    reads = []
    def read(image, roi, scale):
        reads.append(roi)
        return [NS(text=label, conf=score, rect=roi)]
    rt.modules['vision.ocr'].screen_texts = read
    assert ui._affordable(object(), shelf, 40) is verified
    assert reads == [(375, 798, 125, 40)]


def test_guarded_clicks_no_purchase_and_followup_is_independently_observed(monkeypatch):
    rt, advisor, action, run = _runtime(monkeypatch)
    result = run(action, rt.before)
    assert result.ok and rt.sent == [(233, 1200), (602, 891), (511, 1158)]
    assert result.taps == [list(t) for t in rt.sent]
    assert rt.raw_device.sequence == 4
    assert [entry['consult_discard']['jobs'] for entry in rt.logs] == [[], [1], [1, 2], [1, 2, 3], [1, 2, 3]]
    assert advisor.details['consult_discard']['phase'] == 'verified'
    with pytest.raises(Stopped):
        run(action, rt.before)
    discard.resume_check(advisor, 'CONSULT', rt.session.state)
    assert 'consult_discard' in advisor.details and len(rt.sent) == 3
    rt.session.state.page_fields = rt.after
    discard.resume_check(advisor, 'CONSULT', rt.session.state)
    assert 'consult_discard' not in advisor.details and len(rt.sent) == 3


@pytest.mark.parametrize('update', [
    dict(jobs=[]), dict(jobs=[1, 2, 2]), dict(jobs=[1, 2, None]), dict(jobs=[True, 2, 3]),
    dict(trace='changed'), dict(step=13), dict(segment='main'), dict(idol='wrong'),
    dict(slot=False), dict(slot=4),
])
def test_recovery_needs_same_trace_and_three_distinct_jobs(monkeypatch, update):
    rt, advisor, action, run = _runtime(monkeypatch)
    run(action, rt.before)
    rt.session.state.page_fields = rt.after
    advisor.details['consult_discard'].update(update)
    discard.resume_check(advisor, 'CONSULT', rt.session.state)
    assert 'consult_discard' in advisor.details
    assert len(rt.sent) == 3


@pytest.mark.parametrize('advanced', [True, False])
def test_reconcile_only_an_observed_result_or_leave_the_old_step_unknown(monkeypatch, advanced):
    rt, advisor, action, run = _runtime(monkeypatch)
    run(action, rt.before)
    record = advisor.details['consult_discard']
    record.update(day='old', phase='in_flight')
    state = rt.session.state
    discard.resume_check(advisor, 'CONSULT', state)
    assert advisor.details['consult_discard'] is record and record['phase'] == 'in_flight'
    if advanced:
        state.produce['step'] += 1
    else:
        state.page_fields = rt.after
    discard.resume_check(advisor, 'ACTION_SELECT' if advanced else 'CONSULT', state)
    assert 'consult_discard' not in advisor.details and advisor.details['last_consult_discard'] is record
    assert record['phase'] == ('in_flight' if advanced else 'verified')
    assert advisor.details.get('verified_outcomes') is (False if advanced else None)
    assert len(rt.sent) == 3 and record['jobs'] == [1, 2, 3]


def test_first_guard_rejection_and_unknown_first_receipt_are_different(monkeypatch):
    rt, advisor, action, run = _runtime(monkeypatch)

    def guarded(x, y, submit):
        rt.sleep(.51)
        submit(x, y, dispatch=rt.raw_device.tap)

    rt.device.tap_with_receipt = guarded
    with pytest.raises(Stopped):
        run(action, rt.before)
    assert not rt.sent and 'consult_discard' not in advisor.details and not rt.logs[-1]
    # Once a real call has been attempted, neither an empty receipt nor a
    # hypothetical second attempt inside the guard can authorize a retry.
    def unknown(x, y):
        rt.sent.append((x, y))
        raise OSError('uncertain input')

    def twice(x, y, submit):
        with pytest.raises(OSError):
            submit(x, y, dispatch=rt.raw_device.tap)
        submit(x, y, dispatch=rt.raw_device.tap)

    rt.raw_device.tap, rt.device.tap_with_receipt = unknown, twice
    with pytest.raises(Stopped):
        run(action, rt.before)
    assert len(rt.sent) == 1 and advisor.details['consult_discard']['jobs'] == []


def test_foreground_band_must_contain_the_verified_title(monkeypatch):
    rt, _, action, run = _runtime(monkeypatch)
    rt.modules['vision.pages'].dialog_header = lambda image: (500, 550)
    with pytest.raises(Stopped):
        run(action, rt.before)
    assert len(rt.sent) == 1


def test_unreadable_first_post_frame_is_not_an_execution_or_a_retry(monkeypatch):
    rt, advisor, action, run = _runtime(monkeypatch)
    delayed = deepcopy(rt.after)
    delayed['shelf'][5]['price'] = None
    frames = iter((rt.before, delayed, rt.after))
    rt.modules['vision.extract']._consult = lambda _: next(frames)
    assert run(action, rt.before).ok
    assert rt.raw_device.sequence == 5 and advisor.details['consult_discard']['jobs'] == [1, 2, 3]


@pytest.mark.parametrize('plan', [1, 2, 3])
def test_school_uses_the_bound_idols_plan(plan):
    page = object.__new__(menus._Page)
    page.page, page.mode, page.step = 'STUDY', 'produce-007', 3
    page.s = dict(visit=dict(attr='Da'))
    rows = [dict(id=f'event-detail-school-dance-003-produce_007-plan{i}-before_1st-test',
                 produceStepEventSuggestionIds=[f'first-{i}', f'second-{i}']) for i in (1, 2, 3)]
    page.tracker = NS(idol=dict(planType=f'ProducePlanType_Plan{plan}'), master=NS(table=lambda name: rows))
    assert page.suggestion_ids() == (f'first-{plan}', f'second-{plan}')
    page.tracker.idol['planType'] = 'unknown'
    with pytest.raises(ValueError):
        page.suggestion_ids()


@pytest.mark.parametrize('fault,clicks', [('target', 0), ('wrong-slot', 0), ('purchase', 0), ('unknown', 0),
    ('expired', 0), ('sig', 0), ('day', 1), ('lost', 3), ('duplicate-id', 2), ('wrong-dialog', 2),
    ('stuck', 3), ('paid', 3), ('wrong-drink', 3), ('wrong-page', 0), ('refresh', 2), ('stale', 2)])
def test_lost_evidence_never_retries_or_falls_back(monkeypatch, fault, clicks):
    rt, advisor, action, run = _runtime(monkeypatch)
    if fault == 'target':
        action.args['drink_id'] = 'c'
    elif fault == 'wrong-slot':
        action.args['discard'] = [False]
    elif fault == 'purchase':
        action.args['buy'] = 0
    elif fault == 'unknown':
        rt.modules['vision.items'].read_drink_slots = lambda _: [dict(slot=i, state='unknown') for i in range(4)]
    elif fault == 'expired':
        advisor.policy.allow_consult_discard = False
    elif fault == 'sig':
        rt.before['shelf'][6]['price'] += 1
    elif fault == 'day':
        monkeypatch.setattr(ui, 'game_day', lambda: 'next' if rt.sent else action.args['game_day'])
    elif fault in ('lost', 'duplicate-id'):
        send = rt.raw_device.tap
        fail = 3 if fault == 'lost' else 2
        rt.raw_device.tap = lambda x, y: (None if fault == 'lost' else 1) if send(x, y) == fail else len(rt.sent)
    elif fault == 'wrong-dialog':
        rt.order[2] = 'detail'
    elif fault == 'stuck':
        rt.after = rt.before
    elif fault == 'paid':
        rt.after['produce_point'] -= 50
    elif fault == 'wrong-drink':
        rt.after = _after(rt.before, 0)
    elif fault == 'wrong-page':
        rt.classify = lambda _: NS(name='PDRINK_MAX')
    elif fault in ('refresh', 'stale'):
        def tap(x, y, submit):
            if len(rt.sent) == 2:
                if fault == 'refresh':
                    rt.order[2] = 'detail'
                rt.screen.shot()
                if fault == 'stale':
                    rt.sleep(.6)
            submit(x, y, dispatch=rt.raw_device.tap)
        rt.device.tap_with_receipt = tap
    if fault in ('stuck', 'paid', 'wrong-drink'):
        result = run(action, rt.before)
        assert not result.ok and result.page_after == 'CONSULT' and len(result.taps) == 3
    else:
        with pytest.raises(Stopped):
            run(action, rt.before)
    assert len(rt.sent) == clicks
    if clicks:
        with pytest.raises(Stopped):
            run(action, rt.before)
        assert len(rt.sent) == clicks
        assert advisor.details['consult_discard']['phase'] != 'verified'


@pytest.mark.parametrize('unresolved', [False, True])
def test_pinned_hiro_shop_loop_only_dispatches_one_drop_then_a_separate_order(monkeypatch, tmp_path, unresolved):
    """Real on_consult and plugin boundaries; substitute visible reads and never open a device."""
    from agent.route import chinai77, hiro_cultivation
    from agent.route.chinai77_execution import receipt_events
    from agent.live_decision.hiro_runtime import hiro_module

    rt, _, _, _ = _runtime(monkeypatch)
    ctl = hiro_module('contracts')
    guard = hiro_module('runtime.guard')
    rt.raw_device.name, rt.screen.clock = 'fixture', rt.clock
    rt.device = guard.GuardedDevice(rt.raw_device, rt.screen)
    checks = []

    def word_at(frame, x, y):
        checks.append((x, y))
        return {'before': DRINK, 'detail': '捨てる', 'confirm': 'はい'}[frame.img.phase]

    monkeypatch.setattr(guard, 'word_at', word_at)
    trace = hiro_cultivation._Trace(tmp_path, 'qualify', lambda _: None, None)
    _, core = hiro_cultivation._new_runtime(rt, trace, mode='qualify', difficulty=None, skin='i_card-skin-kcna-3-014',
                                            main_attr=None, play_exam=None, fallback=None, log=lambda _: None, retry=False,
                                            reward_policy='hiro')
    state = rt.session.state
    state.page.name = 'CONSULT'
    state.produce = dict(mode='produce-007', step=12, idol_card_id=chinai77.IDOL, produce_point=120)
    purchased = deepcopy(rt.after)
    purchased['drinks'].append('d5')
    purchased['shelf'][5]['purchased'] = True
    purchased['produce_point'] -= 50
    if unresolved:
        rt.after = rt.before
    seen = iter([rt.before, rt.after, purchased])
    chosen, actions = [], []

    def observe(*args, **kwargs):
        state.seq += 1
        state.page_fields = next(seen)
        state.produce.update(drinks=state.page_fields['drinks'], produce_point=state.page_fields['produce_point'])
        return NS(fields=state.page_fields)

    def choose(stage, game, slots):
        if unresolved and chosen:
            assert not set(range(12, 16)).intersection(slots) and 11 in slots
        choice = ((14, 11) if unresolved else (14, 5, 11))[len(chosen)]
        assert choice in slots
        chosen.append(choice)
        policy.data['calls'] += 1
        return choice

    def build(current, **kwargs):
        return dict(_snapshot(current.page_fields), idol=chinai77.IDOL, visit=dict(rolls=0), deck=[], max_stamina=30)

    policy = NS(begin_page=lambda: None, menu_label='fixture', allow_consult_discard=True, choose=choose, data={'calls': 0})
    tracker = NS(build=build, idol_id=chinai77.IDOL, export_state=lambda: {})
    campaign = chinai77.Campaign(policy, tracker, {}, package=NS(idol=chinai77.IDOL))
    campaign.segment, campaign.persist, campaign.run_trace = 'qualify', lambda: None, 'trial'
    campaign.details = dict(menus={}, issues={})

    def record(obs, *, decision, execution, **kwargs):
        assert execution.action == decision.action
        if unresolved and not actions:
            assert not execution.ok and len(execution.taps) == 3
            actions.append(decision.action.kind)
            return
        assert execution.ok
        assert decision.reason.startswith('fixture ')
        actions.append(decision.action.kind)
        if len(actions) == 1:
            event, = receipt_events('CONSULT', decision.action.to_dict(), state.produce, [], seq=state.seq)
            assert event.kind == 'DRINK_DISCARD' and event.args['discard'] == [2]

    def normal(action, fields, **kwargs):
        assert action.kind in (ctl.ActionKind.SHOP_BUY, ctl.ActionKind.SHOP_END)
        if action.kind == ctl.ActionKind.SHOP_BUY:
            assert action.args == {'index': 5} and fields['drinks'] == ['a', 'b', 'c']
        return ctl.ExecutionResult(action, True)

    monkeypatch.setattr(rt.session, 'observe_complete', observe)
    monkeypatch.setattr(rt.session, 'left_page', lambda *args: None)
    monkeypatch.setattr(rt.session, 'record', record)
    monkeypatch.setattr(hiro_module('produce.shop'), 'execute_shop', normal)
    token = chinai77._active.set(campaign)
    try:
        with hiro_module('brain.plugin_gate').bind(produce_decide=campaign.produce_decide):
            core.on_consult(None)
    finally:
        chinai77._active.reset(token)
    assert checks == rt.sent and len(rt.sent) == 3
    if unresolved:
        assert chosen == [14, 11] and actions == [ctl.ActionKind.DISCARD_DRINK, ctl.ActionKind.SHOP_END]
        assert campaign.details['consult_discard']['phase'] == 'in_flight'
        assert campaign.details['consult_discard']['jobs'] == [1, 2, 3]
        return
    assert chosen == [14, 5, 11]
    assert actions == [ctl.ActionKind.DISCARD_DRINK, ctl.ActionKind.SHOP_BUY, ctl.ActionKind.SHOP_END]
    assert 'consult_discard' not in campaign.details and campaign.shelf is None
