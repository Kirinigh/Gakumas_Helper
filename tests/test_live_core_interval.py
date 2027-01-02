"""Single-session offline HIF interval and R2 admission, with no Maa controller."""

from copy import deepcopy
from types import SimpleNamespace as Obj

import pytest
from test_live_core_routes import _page, _runtime

from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.live_core.finals import note_exam
from agent.live_decision.live_core.memory import ExamJournal

PAGE = 'HIF_ROUND_INTERVAL'
SODA = 'pdrink_00-2-010'
BURST = 'pdrink_01-2-005'
OTHER = 'pdrink_00-2-008'
TWINS = 'pdrink_00-3-001'
ITEM = 'pitem_01-3-174-0'


def _shelf(points, hp, restored=()):
    # The two purchases in each row are the actual slots at step 211.
    cards = [dict(index=0, card_id='p_card-01-act-3_049', upgrade=0, price=50, center=[117, 560]),
             dict(index=1, card_id='p_card-01-act-2_033', upgrade=1, price=50, center=[277, 560])]
    drinks = [dict(index=6, drink_id=BURST, price=75, center=[437, 754]),
              dict(index=7, drink_id=SODA, price=75, center=[597, 754])]
    for item in [*cards, *drinks]:
        item['purchased'] = item['index'] in restored
    return dict(stamina=hp, max_stamina=43, produce_point=points,
                interval=dict(cards=cards, drinks=drinks, changes=[], refresh=dict(available=False),
                              recover=dict(price_per_2hp=10, available=hp < 43)))


def _exam_frame(session, label, turns, bottles, slot=None):
    obs = session.observe(scene='HIF_EXAM', img=object(), save_frame=False, ready=True,
                          fields=dict(remaining_turns=turns, drinks=[
                              dict(slot=i, drink_id=name) for i, name in enumerate(bottles)]))
    if slot is not None:
        journal = ExamJournal(session, label, pytest.fail)
        journal.record(obs, f'drink:{slot}', taps=[], success=True, elapsed=0.)
    else:
        session.record(obs)


def _through_interval(tmp_path, monkeypatch, frames, *, restored=None, no_funds=False, overflow=False, arrived=True):
    """Exercise the actual mode adapters and 7451f1c7 loop with scripted screen effects."""
    from agent.production import contracts
    from agent.production.brain import deciders as service_brain_deciders
    from agent.production.state import finals_context as context
    from agent.production.vision import hif as vision
    from agent.production.vision import pages
    from agent.production.vision import scene as service_vision_scene
    from agent.production.produce import hif, shop, interval, drink_swap
    monkeypatch.setattr(context, 'CONTEXT', {})
    monkeypatch.setattr(context, '_notify_sim', lambda *_: None)
    calls, handoffs = [], []
    held = [SODA, OTHER, TWINS, TWINS]

    def play(rt, label, session, ended):
        handoffs.append(label)
        if label == 'r1':
            # Main trace 2026-12-20, 167–171 and 183–184. Two matching drinks
            # occupy the same logical slot in consecutive reduced inventories.
            if not overflow:
                for remaining, slot in ((9, 0), (9, 1), (9, 1), (4, 0)):
                    _exam_frame(session, label, remaining, held, slot)
                    held.pop(slot)
            _exam_frame(session, label, 1, held)
            result = ExamSettlement(3, 337471, 281226)
            note_exam(Obj(session=session), label, Obj(drinks=[Obj(drink_id=d) for d in held]), Obj(max_hp=43), result)
            return result
        assert label == 'r2'
        assert session.state.produce['items'] == [ITEM]
        _exam_frame(session, label, 12, held)
        assert [d['drink_id'] for d in session.state.exam['drinks']] == held
        if overflow:
            assert held == [SODA, BURST, TWINS, TWINS]
        if not no_funds and not overflow:
            # R2 268–270, one bottle per receipt, compacted to slot zero.
            assert held == [SODA, BURST]
            for remaining in (2, 1):
                _exam_frame(session, label, 5, held, 0)
                assert len(held) == remaining
                held.pop(0)
            _exam_frame(session, label, 5, held)
        return ExamSettlement(3, 0, 0)

    rt, core, trace, events = _runtime(tmp_path, 'main', play, report=restored)
    session = rt.session
    session.state.produce = dict(mode='produce-008', items=[ITEM], drinks=list(held),
                                 drink_capacity=4, deck=[], max_stamina=43)
    frame = rt.screen.frame
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: frame.img))
    monkeypatch.setattr(service_vision_scene, 'classify_current', lambda: Obj(scene='HIF_EXAM'))
    monkeypatch.setattr(vision, 'read_hif_exam', lambda _: dict(remaining_turns=9, finals_round=1))

    def finish(label):
        if label == 'r1':
            session.record(session.observe(scene='HIF_FINALS_RANKING', img=frame.img, save_frame=False,
                fields=dict(kind='round_result', round_result=1, finals_round=1, rank=3, score=337471,
                            round_score=337471)))

    monkeypatch.setattr(core, '_finish_exam', finish)
    if restored is None:
        rt.handlers['HIF_EXAM'](rt, frame, _page('HIF_EXAM'))
        assert trace.r1_recorded and context.CONTEXT['drinks'] == held
        assert session.state.produce['drinks'] == sorted(held)
    else:
        # Re-enter the same segment after a previously submitted purchase.
        trace.r1_recorded = True
        held[:] = [SODA]
        context.load_context(tmp_path)
        assert context.CONTEXT['drinks'] == []
        monkeypatch.setattr(shop, 'consult_idle', lambda _: True)
        monkeypatch.setattr(shop, 'ocr_purchased', lambda img, center: img == 'arrived' and center == [597, 754])
        assert not rt.device.route_receipts.awaiting(session, frame, _page(PAGE))
        assert not rt.device.taps and rt.device.route_receipts.pending is not None
        frame.img = 'arrived' if arrived else 'unchanged'

    index = 0
    core.deciders.interval_target_hp = 43
    observe_page = session.observe

    def page(*, scene, **kwargs):
        # Only supply a shelf for a capture. Cleanup already carries the current status read.
        if scene == PAGE and kwargs.get('fields', True) is True:
            kwargs.update(img=frame.img, ready=True, save_frame=False, fields=deepcopy(frames[index][0]))
        elif scene == 'PDRINK_MAX':
            kwargs.update(img=frame.img, ready=True, save_frame=False, fields=dict(
                held=[dict(index=i, drink_id=drink) for i, drink in enumerate(held)],
                incoming=dict(drink_id=BURST)))
        return observe_page(scene=scene, **kwargs)

    monkeypatch.setattr(session, 'observe', page)
    if overflow:
        rt.clock = iter(i / 10 for i in range(100)).__next__

        def swap(discard, *, action, incoming, **kwargs):
            assert discard == [1] and incoming['drink_id'] == BURST
            assert rt.device.route_receipts.pending['item']['drink_id'] == BURST
            calls.append('swap')
            held[1] = incoming['drink_id']
            return contracts.ExecutionResult(action, ok=True, page_before='PDRINK_MAX')

        rt.classify = lambda _: _page('PDRINK_MAX')
        monkeypatch.setattr(hif, '_confirm_on_top', lambda _: False)
        monkeypatch.setattr(pages, 'dialog_header', lambda _: (100, 130))
        monkeypatch.setattr(drink_swap, 'resolve_overflow', swap)

    def decide(page, state):
        nonlocal index
        if page == 'PDRINK_MAX':
            return contracts.Decision(contracts.Action(contracts.ActionKind.DISCARD_DRINK,
                                                       dict(discard=[1], receive=True)))
        assert page == PAGE
        if no_funds:
            return core.deciders.interval(state)
        if restored and not index:
            item = interval.find_item(state.page_fields, 7)
            assert item.get('purchased')  # Previously submitted slot excluded from the menu.
        kind, args = frames[index][1:]
        index += 1
        return contracts.Decision(contracts.Action(contracts.ActionKind(kind), args))

    def execute(action, fields, **kwargs):
        # The real purchase runner reserves the transaction before the
        # confirmation. Only a positive result can generate a purchase.
        factory = kwargs.get('runner', interval.Run)
        runner = factory(action, PAGE, lambda: frame.img, rt.device.tap, rt.clock, rt.sleep)
        if action.kind is contracts.ActionKind.INTERVAL_BUY:
            assert isinstance(runner.operation, interval.Run) and runner.operation.action is action
            assert runner.receipts is rt.device.route_receipts and runner.taps is runner.operation.taps
        args = action.args
        if action.kind is contracts.ActionKind.INTERVAL_END:
            calls.append('end')
            runner.tap(shop.END_TAP)
            return runner.result(True, page_after='HIF_EXAM_BRIEFING')
        if action.kind is contracts.ActionKind.REROLL:
            calls.append('reroll')
        elif args.get('service') == 'recover':
            calls.append(('recover', args['target_hp']))
        else:
            item = interval.find_item(fields, args['index'])
            assert not item.get('purchased') and fields['produce_point'] >= item['price']
            calls.append(item['index'])
            runner.tap(item['center'])
            runner.tap(shop.EXCHANGE_TAP)
            runner.tap(shop.CONFIRM_TAP)
            assert rt.device.route_receipts.pending['job_id'] == len(rt.device.taps)
            if overflow:
                settled, _ = runner.until(lambda _: held[1] == BURST, 1., tick=pytest.fail)
                assert settled
            elif item.get('drink_id'):
                held.append(item['drink_id'])
        return runner.result(True)

    screen_status = interval.screen_status
    monkeypatch.setattr(core.deciders, 'decide', decide)
    monkeypatch.setattr(core.deciders, 'INTERVAL_SIM', False)
    monkeypatch.setattr(service_brain_deciders, '_sim_ready', lambda: False)
    monkeypatch.setattr(interval, 'execute_interval', execute)
    # In the historical nine observations max_stamina was missing throughout.
    # Exercise the real fallback to the carried max, without inventing a HUD value.
    monkeypatch.setattr(shop, 'read_p', lambda fields, _: fields.get('produce_point'))
    monkeypatch.setattr(interval, 'read_hp', lambda fields, _: (
        (fields['stamina'], fields['max_stamina']) if fields.get('max_stamina') is not None else None))
    monkeypatch.setattr(interval, 'screen_status',
                        lambda **kw: screen_status(shoot=lambda: session.state.page_fields, **kw))
    rt.handlers[PAGE](rt, frame, _page(PAGE))
    assert rt.device.route_receipts.pending is None
    rt.handlers['HIF_EXAM'](rt, frame, _page('HIF_EXAM'))
    assert handoffs == (['r2'] if restored else ['r1', 'r2'])
    purchases = [event['args'] for record in events for event in record.get('events', ())
                 if event['kind'] == 'SHOP_BUY']
    return calls, purchases, session.state.produce, events


def test_interval_from_registered_r1_to_actual_r2_drink_slots(tmp_path, monkeypatch):
    # 199–243. The second reading of slot 7 is deliberately stale. The same
    # original decision must not be submitted or charged a second time.
    frames = [(_shelf(p, 23), 'Reroll', dict(scope='interval')) for p in (405, 395, 385)]
    frames += [(_shelf(p, 23), 'IntervalBuy', dict(index=slot))
               for p, slot in ((365, 7), (290, 7), (290, 6), (215, 0), (165, 1))]
    frames += [(_shelf(115, 23), 'IntervalBuy', dict(service='recover')), (_shelf(15, 43), 'IntervalEnd', {})]
    for fields, _, _ in frames:
        fields['max_stamina'] = None
    calls, buys, produce, events = _through_interval(tmp_path, monkeypatch, frames)
    assert calls == ['reroll'] * 3 + [7, 6, 0, 1, ('recover', 43), 'end']
    assert [row.get('drink_id') for row in buys[:2]] == [SODA, BURST]
    assert [row.get('upgrade') for row in buys[2:]] == [0, 1]
    assert sum(row['price'] for row in buys) == 250
    assert (produce['stamina'], produce['produce_point']) == (43, 15)
    assert len(produce['deck']) == 2
    actions = [(row['decision'] or {}).get('action') or {} for row in events if row.get('page') == 'HIF_EXAM']
    assert [a['args']['slot'] for a in actions if a.get('kind') == 'UseDrink'] == [0, 1, 1, 0, 0, 0]


@pytest.mark.parametrize('points', [0, 9])
def test_insufficient_balance_uses_real_interval_decider_and_returns_to_r2(tmp_path, monkeypatch, points):
    frames = [(_shelf(points, 23), 'IntervalEnd', {})]
    calls, buys, produce, _ = _through_interval(tmp_path, monkeypatch, frames, no_funds=True)
    assert calls == ['end'] and buys == []
    assert (produce['stamina'], produce['produce_point']) == (23, points)


@pytest.mark.parametrize('arrived', [True, False])
def test_resumed_exchange_continues_other_slots_without_a_second_debit(tmp_path, monkeypatch, arrived):
    (tmp_path / 'finals_context.json').write_text('{"drinks":[],"max_hp":43}')
    report = dict(route_pending=dict(page=PAGE, segment='main', item=dict(index=7, drink_id=SODA,
                  price=75, center=[597, 754]), sdk_success=True, job_id=891))
    frames = [(_shelf(290, 43, (7,)), 'IntervalBuy', dict(index=6)), (_shelf(215, 43, (6, 7)), 'IntervalEnd', {})]
    if not arrived:
        frames[0] = (_shelf(290, 43), 'IntervalBuy', dict(index=6))
    calls, buys, produce, _ = _through_interval(tmp_path, monkeypatch, frames, restored=report, arrived=arrived)
    assert calls == [6, 'end'] and len(buys) == 1 and buys[0]['drink_id'] == BURST
    assert produce['produce_point'] == 215


@pytest.mark.parametrize('page', ['CONSULT', PAGE])
def test_repeated_shelf_cells_share_purchase_receipt_live_and_replayed_card(tmp_path, page):
    from agent.production import contracts
    from agent.production.produce import shop
    from agent.route.cultivation_run import _purchase_runner
    from agent.production.loop.ledger import owned_cards

    rt, core, _, _ = _runtime(tmp_path, 'main', pytest.fail)
    session = core.s
    session.state.produce = dict(deck=[], produce_point=200)
    first, actual = _shelf(200, 30)['interval']['cards']
    first['price'] = 80
    rows = [first, dict(first), dict(actual, card_id=None, price=None), actual]
    fields = dict(interval=dict(cards=rows)) if page == PAGE else dict(shelf=rows)
    obs = session.observe(scene=page, img=rt.screen.frame.img, fields=fields, ready=True)
    kind = contracts.ActionKind.INTERVAL_BUY if page == PAGE else contracts.ActionKind.SHOP_BUY
    buy = contracts.Action(kind, dict(index=1))
    runner = _purchase_runner(rt, shop.Run)(buy, page, rt.screen.shot, rt.device.tap, rt.clock, rt.sleep)
    runner.tap(shop.EXCHANGE_TAP)
    runner.tap(shop.CONFIRM_TAP)
    pending = rt.device.route_receipts.pending
    assert pending['job_id'] == 2 and pending['item']['card_id'] == actual['card_id']
    assert pending['item']['price'] == 50
    step = session.record(obs, decision=contracts.Decision(buy), execution=runner.result(True))
    event, = [e for e in session.state.ledger if e.kind == 'SHOP_BUY']
    assert event.args['card_id'] == actual['card_id'] and event.args['upgrade'] == 1 and event.args['price'] == 50
    assert [c['card_id'] for c in session.state.produce['deck']] == [actual['card_id']]
    assert owned_cards([step.to_dict()]) == {actual['card_id']: 1}
    assert rt.device.route_receipts.pending is None


@pytest.mark.parametrize('page', ['CONSULT', PAGE])
@pytest.mark.parametrize('arrived', [False, True])
def test_strict_resumed_card_exchange_leaves_only_this_shop_for_deck_review(tmp_path, monkeypatch, page, arrived):
    from agent.route import chinai77
    from agent.production import contracts
    from agent.production.brain import plugin_gate
    from agent.production.vision import deck
    from agent.production.produce import hif, shop, interval

    fields = _shelf(120, 20)
    if page == 'CONSULT':
        fields['shelf'] = fields.pop('interval')['cards']
    item = dict(index=0, card_id='p_card-01-act-3_049', price=50, center=[117, 560])
    row = dict(page=page, segment='main', item=item, job_id=918, sdk_success=True)
    rt, core, _, _ = _runtime(tmp_path, 'main', pytest.fail, report=dict(route_pending=row))
    session = core.s
    idol = getattr(core.profile, 'idol_id', None) or chinai77.IDOL
    session.state.produce = dict(mode='produce-008', idol_card_id=idol, deck=[], step=8 if page == PAGE else 3,
                                 produce_point=120, stamina=20, max_stamina=43)
    policy = Obj(data={'calls': 0}, begin_page=lambda: None, note_execution=lambda *_: None)
    tracker = Obj(idol_id=idol, build=pytest.fail, observe=lambda *a, **kw: None, export_state=dict)
    advisor = chinai77.Campaign(policy, tracker, {}, strict=True)
    assert advisor.strict and advisor.idol == idol
    advisor.details = dict(menus={}, issues={})
    advisor.segment = 'main'
    actions, review_frames = [], []

    def observe(scene, *args, **kwargs):
        return session.observe(scene=scene, img=rt.screen.frame.img, fields=deepcopy(fields), ready=True)

    def leave(action, fields, **kwargs):
        actions.append(action.kind)
        return contracts.ExecutionResult(action, True, page_before=page, taps=[list(shop.END_TAP)])

    monkeypatch.setattr(session, 'observe_complete', observe)
    # Consultation tries the owned-card list before asking the policy. This
    # frame has no such button. The interval has no list in its menu header.
    monkeypatch.setattr(deck, 'find_deck_button', review_frames.append)
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: rt.screen.frame.img))
    monkeypatch.setattr(shop, 'shelf_shown', lambda _: True)
    monkeypatch.setattr(shop, 'ocr_purchased', lambda *_: arrived)
    monkeypatch.setattr(shop, 'execute_shop', leave)
    monkeypatch.setattr(interval, 'execute_interval', leave)
    monkeypatch.setattr(interval, 'screen_status', lambda **kw: (20, 43, 120))
    token = chinai77._active.set(advisor)
    try:
        with plugin_gate.bind(produce_decide=advisor.produce_decide):
            assert rt.handlers[page](rt, rt.screen.frame, _page(page)).kind == 'done'
    finally:
        chinai77._active.reset(token)
    assert review_frames == ([rt.screen.frame.img] if page == 'CONSULT' else [])
    assert actions == [contracts.ActionKind.INTERVAL_END if page == PAGE else contracts.ActionKind.SHOP_END]
    assert not advisor.planned and advisor.store_review is None and not policy.data['calls']
    assert session.state.field_status['produce.deck'] == 'pending' and 'produce.deck' in session.state.pending_review
    assert session.state.produce['deck'] == [] and session.state.produce['produce_point'] == 120
    assert not any(e.kind == 'SHOP_BUY' for e in session.state.ledger)
    assert not rt.device.taps and not rt.device.route_receipts.pending and row['job_id'] == 918


def test_r2_moved_bottle_is_not_a_second_use_of_the_same_slot():
    """Steps 268 and 269 both use slot zero, but only after separate receipts."""
    from agent.live_decision.live_core.loop import Effect
    from agent.live_decision.live_core.ports import Attempt, ScreenPort, TurnMemory

    def frame(*drinks):
        return Obj(img=object(), remaining=5, signature=(5, 0, 0, (), tuple(enumerate(drinks))))

    commits = []
    reader = Obj(new_memory=TurnMemory, commit=lambda _, token: commits.append(token))
    port = ScreenPort(Obj(log=lambda _: None), 'r2', pytest.fail, None, reader, None, pytest.fail,
                      guard=pytest.fail, communication=pytest.fail, source='recommended', clock=lambda: 0.)
    port.attempt = Attempt('drink:0', 0., frame=frame(SODA, BURST), phases={'drink-open'})
    assert port.reconcile(frame(BURST)) is Effect.WAIT
    port.attempt.phases.add('drink-use')
    for wrong in (frame(SODA, BURST), frame(SODA), frame(None), frame(BURST, OTHER)):
        assert port.reconcile(wrong) is Effect.WAIT
    assert not commits
    assert port.reconcile(frame(BURST)) is Effect.APPLIED and not port.pending
    assert commits == ['drink:0']
    port.attempt = Attempt('drink:0', 0., frame=frame(BURST), phases={'drink-open', 'drink-use'})
    assert port.reconcile(frame(BURST)) is Effect.WAIT
    assert port.reconcile(frame()) is Effect.APPLIED and not port.pending
    assert commits == ['drink:0', 'drink:0']


def test_full_rack_uses_mode_overflow_before_the_shop_can_return(tmp_path, monkeypatch):
    frames = [(_shelf(75, 43), 'IntervalBuy', dict(index=6)), (_shelf(0, 43, (6,)), 'IntervalEnd', {})]
    calls, buys, produce, events = _through_interval(tmp_path, monkeypatch, frames, overflow=True)
    assert calls == [6, 'swap', 'end'] and produce['produce_point'] == 0
    assert len(buys) == 1 and buys[0]['drink_id'] == BURST
    assert [e['args'] for row in events for e in row.get('events', ()) if e['kind'] == 'DRINK_DISCARD'] == [
        dict(index=1)]


@pytest.mark.parametrize('case', ['unsubmitted', 'submitted', 'returned'])
def test_interval_end_reentry_tracks_this_confirmation_across_other_interrupts(tmp_path, monkeypatch, case):
    from agent.route import cultivation_run as route
    from agent.production import contracts
    from agent.production.produce import shop
    from agent.production.runtime import interrupts

    rt, _, _, _ = _runtime(tmp_path, 'main', pytest.fail)
    rt.interval_end_count = 1  # A previous interval must not bar a new action.
    rt.classify = lambda image: _page(image)
    monkeypatch.setattr(shop, 'shelf_shown', lambda image: image == PAGE)
    action = contracts.Action(contracts.ActionKind.INTERVAL_END)
    attempts = []

    def execute(selected, fields):
        attempts.append(selected)
        return contracts.ExecutionResult(selected, ok=len(attempts) == 2, page_before=PAGE, taps=[list(shop.END_TAP)])

    def wait(check, timeout):
        if case != 'unsubmitted':
            prompt = Obj(has_dialog=True, dialog=dict(kind='interval_end'), texts=[])
            assert interrupts.interval_end_confirm(prompt, rt)
            assert rt.interval_end_count == 2
            # Another handled interrupt overwrites _interrupt_tap.
            assert interrupts.consult_end_confirm(Obj(has_dialog=True, dialog=dict(kind='consult_end'), texts=[]), rt)
            assert rt._interrupt_tap[0] == 'consult_end'
        if case == 'returned':
            assert not check(Obj(img='DIALOG'))
            frame = Obj(img='HIF_EXAM_BRIEFING')
        else:
            frame = Obj(img=PAGE)
        return check(frame), frame

    rt.wait_until = wait
    run = route._interval_execution(rt, execute)
    result = run(action, {})
    assert result.ok
    if case == 'returned':
        assert result.page_after == 'HIF_EXAM_BRIEFING'
    assert attempts == [action] * (1 if case == 'returned' else 2)
    assert rt.device.taps == ([] if case == 'unsubmitted' else [interrupts.INTERVAL_END_GO, interrupts.CONSULT_END_DECIDE])


@pytest.mark.parametrize('case', ['success', 'not-confirmed', 'wrong-slot', 'wrong-round', 'new-shelf'])
def test_nested_swap_retains_real_successor_and_never_debits_twice(tmp_path, monkeypatch, case):
    from agent.production import contracts
    from agent.production.produce import shop

    rt, core, _, _ = _runtime(tmp_path, 'main', pytest.fail)
    session = core.s
    fields = _shelf(75, 43)
    session.state.exam_session.label = 'r1'
    session.state.produce = dict(mode='produce-008', items=[ITEM], max_stamina=43, produce_point=75)
    monkeypatch.setattr(session, 'shoot', object)
    origin = session.observe_complete(PAGE, ('interval',), fields=fields)
    item = fields['interval']['drinks'][0]
    location = shop.CONFIRM_TAP
    rt.device.route_receipts.submit(session, PAGE, lambda: rt.device.tap(*location), item=item, point=location)
    assert rt.device.route_receipts.pending['job_id'] == 1
    if case == 'new-shelf':
        session.observe_complete(PAGE, ('interval',), fields=_shelf(75, 43))
    swap = session.observe(scene='PDRINK_MAX', img=object(), save_frame=False, ready=True,
                           fields=dict(incoming=dict(drink_id=BURST), held=[dict(index=0, drink_id=OTHER)]))
    discard = contracts.Action(contracts.ActionKind.DISCARD_DRINK, dict(discard=[0], receive=True))
    session.record(swap, decision=contracts.Decision(discard),
                   execution=contracts.ExecutionResult(discard, ok=True, page_before='PDRINK_MAX'))
    # These later observed values may not be rewound by the outer receipt.
    session.state.produce.update(stamina=40, drinks=[BURST])
    if case == 'wrong-round':
        session.state.exam_session.label = 'r2'
    action = contracts.Action(contracts.ActionKind.INTERVAL_BUY, dict(index=7 if case == 'wrong-slot' else 6))
    outcome = contracts.ExecutionResult(action, ok=case != 'not-confirmed', page_before=PAGE, taps=[list(location)])
    decision = contracts.Decision(action)
    if case == 'not-confirmed':
        step = session.record(origin, decision=decision, execution=outcome)
        assert not step.execution.ok and rt.device.route_receipts.pending is None
    else:
        step = session.record(origin, decision=decision, execution=outcome)
        if case == 'success':
            assert step.state.page.name == PAGE and step.state.page_fields['produce_point'] == 75
            assert step.state_after.page.name == 'PDRINK_MAX'
            assert [p.fields['produce.produce_point'].value for p in step.predictions
                    if 'produce.produce_point' in p.fields] == [0]
            duplicate = session.record(origin, decision=decision, execution=outcome)
            assert not duplicate.events and not duplicate.predictions
    # Pinned vision.events._pdrink_max records the offered bottle separately
    # with confirmed=None. It must never stand in for a purchase receipt.
    offer, *applied = session.state.ledger
    assert offer.kind == 'DRINK_ACQUIRE' and offer.confirmed is None and offer.args['overflow']
    assert [e.kind for e in applied] == (['DRINK_DISCARD', 'SHOP_BUY'] if case == 'success' else ['DRINK_DISCARD'])
    assert session.state.produce['stamina'] == 40 and session.state.produce['drinks'] == [BURST]
    assert session.state.produce['produce_point'] == 75  # Before the next actual P reading, no speculative debit.
    assert rt.device.taps == [location]
