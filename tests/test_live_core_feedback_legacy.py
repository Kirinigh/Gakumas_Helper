"""Traditional HIF transactions, with a simulated Maa controller and physical bottle slots."""

import json
import time
from copy import deepcopy
from types import SimpleNamespace as Obj
from dataclasses import asdict, replace

import pytest
from gkms_release_fixtures import ROOT, CONTEXT, Network, continuous_initial, load_action_module

from agent.live_decision import drink_panel, hif_upstream_ui, hif_live_recovery, hif_choice_execution
from agent.route.ownership import HifInputSession
from agent.route.battle_policy import FAST_PROFILE, STRONG_PROFILE, UINET21_PROFILE
from agent.live_decision.hif_handoff import HifBattleHandoff
from agent.live_decision.hif_live_host import HifLiveHost, _AuditedContext
from agent.live_decision.high_score.hif import HifSenseKernel
from agent.live_decision.high_score.choice import build_hif_choice_request, project_hif_drink_choice
from agent.live_decision.hif_hold_transaction import replay_confirmed_hif_hold, drink_hold_awaits_settlement
from agent.live_decision.high_score.contracts import PlanType, ActionKind, GameAction, DecisionKind, DecisionRequest, CapabilityReport
from agent.live_decision.high_score.catalog_v2 import compile_drink_catalog, compile_skill_card_catalog
from agent.live_decision.high_score.hif_fast_native import HifFastNativePolicy, business_copy
from agent.live_decision.high_score.hif_rule_progress import rule_drink_slots
from agent.live_decision.hif_native.native_choice_resume import (
    _verify_selected_job,
    is_confirmed_retrieval_stop,
    require_current_choice_evidence,
)
from agent.live_decision.hif_native.native_settlement_resume import decoded_dispatched_action

NAME = '初星黒酢'
PROFILES = (FAST_PROFILE, UINET21_PROFILE, STRONG_PROFILE)
WAIT_DRINK_PANEL = drink_panel._wait_drink_panel


@pytest.fixture(scope='module')
def native_kernel():
    data = ROOT / 'assets/data'
    return HifSenseKernel(compile_skill_card_catalog(data / 'skill_cards.csv',
        plan_type=PlanType.SENSE, include_free_card_ids=('23',)).cards,
        compile_drink_catalog(data / 'p_drinks.csv', plan_type=PlanType.SENSE).drinks)


class Controller:
    info = {}

    def __init__(self, endpoints, session):
        self.endpoints, self.session = endpoints, session
        self.clicks, self.fault, self.cached_image = [], None, 0
        self.name = NAME

    def post_screencap(self):
        self.cached_image += 1
        self.at = time.perf_counter() - (60 if self.fault == 'old' else 0)
        return Obj(wait=lambda: Obj(get=lambda: self.cached_image))

    def frame_metadata(self, image):
        return dict(captured_at=self.at)

    def post_click_with_endpoint_guard(self, x, y, *, final_guard):
        endpoints = deepcopy(self.endpoints)
        number = len(self.clicks) + 1
        if number == 2:
            if self.fault == 'revoked':
                self.session._active = False
            if self.fault == 'integrity':
                endpoints['maa']['integrity_rid'] = 8192
        assert final_guard(endpoints)
        self.clicks.append((x, y))

        def wait():
            if self.fault == ('lost', number):
                raise RuntimeError('lost job')
            if self.fault == ('missing', number):
                return Obj(succeeded=True, job_id=None)
            if self.fault == ('invalid', number):
                return Obj(succeeded=1, job_id=number)
            return Obj(succeeded=True, job_id=number if self.fault != 'duplicate' else 1)
        return Obj(wait=wait)


@pytest.fixture
def host(tmp_path, monkeypatch):
    from agent.utils import maa_input

    endpoints = {k: dict(pid=i, integrity_rid=12288) for i, k in enumerate(('game', 'agent', 'maa'), 100)}
    endpoints['game'].update(client_size=[720, 1280], observed_client_size=[720, 1280])
    session = HifInputSession(tmp_path / 'unused', owner='task275', run_id='offline', game_pid=100, handoff_id='demo')
    session._active = True
    session._record = dict(run_id='offline', ownership=dict(owner='task275', phase='battle', game_pid=100, revision=3),
                           handoff=dict(handoff_id='demo', ledger_revision=2, policy_profile=FAST_PROFILE))
    controller = Controller(endpoints, session)
    handoff = HifBattleHandoff('offline', 'demo', 3, 100, 2, FAST_PROFILE, 'idol', 'sense', None, ('entry',), 'r1')
    context = Obj(tasker=Obj(stopping=False, controller=controller), gkh_hif_input_session=session,
                  gkh_hif_battle_handoff=handoff, gkh_hif_client_size=(720, 1280))
    context.run_recognition = lambda *_a, **_kw: Obj(hit=True, filtered_results=[
        Obj(box=(27, 1165, 70, 70)), Obj(box=(197, 1165, 70, 70))])
    h = object.__new__(HifLiveHost)
    h.params = dict(hif_policy_profile=FAST_PROFILE, expected_plan='sense', live_decision_mode='opening_execute',
                    max_snapshot_age_ms=1000)
    h.module = load_action_module()
    h.controller = controller
    h.context = _AuditedContext(context, h)
    h.automatic_control = h._parent_deadline = None
    h._retain_current_frame = lambda *_: None
    control = hif_live_recovery.new_control(session, maximum_actions=8, timeout_seconds=30)
    control.update(sequence=1, windows_used=1)
    h.result = dict(endpoints=endpoints, native_input_dispatches=[], input_count=0, id='101-test', handoff_id='demo',
                    formal_params=h.params, status='STOP', live_return=False, information_boundary_execution=True,
                    automatic_battle=control, observer_returned=dict(record='101-test', sequence=1))
    h._persist = lambda: None
    h._bind_runtime(automatic_recovery=True)
    monkeypatch.setattr(maa_input, 'verify_maa_input_endpoints', lambda *_a, **_kw: endpoints)
    monkeypatch.setattr(drink_panel, 'frame_captured_at', lambda ctl, image: ctl.frame_metadata(image)['captured_at'])
    monkeypatch.setattr(drink_panel, '_wait_drink_panel', lambda *_a, **_kw: True)
    monkeypatch.setattr(hif_upstream_ui, 'upstream_drink_actions', lambda *_: dict(use=(489, 1140, 62, 37)))

    def labels(_, image, *_a, **_kw):
        current = '別の飲料' if controller.fault == 'switched' and image > 2 else controller.name
        return [Obj(text='Pドリンク詳細', box=(30, 630, 140, 45), score=.97),
                Obj(text=current, box=(180, 710, 150, 40), score=.99)]

    monkeypatch.setattr(drink_panel, '_inventory_ocr', labels)
    return h


def use(host, *, checkpoint=None, baseline=None):
    name = host.controller.name
    return drink_panel.observe_drink_detail_transaction(host.context, capture_frames=None, checkpoint=checkpoint,
        frame_identifier=lambda image: f'frame-{image}', names=(name,), slot_index=2,
        _use_name=name, _expected_core=baseline or {}, _planned_upstream_use=True,
        _on_use_progress=lambda stage, step: host.context.gkh_hif_choice_journal('drink_' + stage, dict(use=step)))


@pytest.mark.parametrize('fault, count', [
    ('old', 0), ('switched', 1), ('revoked', 1), ('integrity', 1), ('duplicate', 2),
    *(( (failure, index), index) for failure in ('lost', 'missing', 'invalid') for index in (1, 2)),
])
def test_no_unverified_bottle_job_reaches_the_next_business_step(host, fault, count):
    host.controller.fault = fault
    with pytest.raises(drink_panel.StatusInspectionError) as failure:
        use(host)
    assert len(host.controller.clicks) == count
    assert not failure.value.events[0].get('use_submitted')
    assert (host.result.get('choice_journal') or {}).get('stage') != 'drink_submitted'


@pytest.mark.parametrize('scenario', [
    'use-only', 'loading', 'slot-late', 'wrong', 'closing', 'sticky-cancel', 'lost', 'duplicate',
])
def test_bound_legacy_drink_rechecks_a_missed_open_but_never_reuses_use(host, monkeypatch, scenario):
    from agent.live_decision import exam_loop

    now = [0.]
    clock = Obj(monotonic=lambda: now[0], perf_counter=time.perf_counter,
                sleep=lambda seconds: now.__setitem__(0, now[0]+seconds))
    monkeypatch.setattr(drink_panel, 'time', clock)
    monkeypatch.setattr(exam_loop, 'time', clock)
    monkeypatch.setattr(drink_panel, '_wait_drink_panel', WAIT_DRINK_PANEL)
    slots = [(27, 1165, 70, 70), None, (197, 1165, 70, 70), None]
    monkeypatch.setattr(drink_panel, 'drink_slot_targets',
                        lambda *_: [None]*4 if scenario == 'slot-late' and now[0] < 3. else slots)
    if scenario == 'lost':
        host.controller.fault = ('missing', 2)
    if scenario == 'duplicate':
        host.controller.fault = 'duplicate'

    def buttons(*_):
        if host.controller.clicks[-1][0] == 520:
            return {}
        if scenario == 'use-only':
            return dict(use=(489, 1140, 62, 37))
        if scenario in ('closing', 'sticky-cancel'):
            done = len(host.controller.clicks) >= (2 if scenario == 'closing' else 3)
            return {} if done else dict(cancel=(100, 1140, 62, 37))
        if len(host.controller.clicks) == 2:
            return dict(use=(489, 1140, 62, 37), cancel=(100, 1140, 62, 37))
        return {}

    baseline = dict(families=['a'], fields=[5, 12])

    def checkpoint(*_, **opts):
        assert opts['single_frame']
        if scenario == 'loading' and now[0] < 3.:
            raise ValueError('animation')
        return dict(baseline, fields=[4, 12]) if scenario == 'wrong' else baseline

    monkeypatch.setattr(hif_upstream_ui, 'upstream_drink_actions', buttons)
    if scenario in ('wrong', 'closing', 'sticky-cancel', 'lost', 'duplicate'):
        with pytest.raises(drink_panel.StatusInspectionError) as failure:
            use(host, checkpoint=checkpoint, baseline=baseline)
        assert not failure.value.events[0].get('use_submitted')
        cancels = {'closing': 1, 'sticky-cancel': 2}.get(scenario, 0)
        expected = [(232, 1200)] * (2 if scenario in ('lost', 'duplicate') else 1)
        assert host.controller.clicks == expected + [(131, 1158)] * cancels
        return
    transaction, = use(host, checkpoint=checkpoint, baseline=baseline)
    openings = 1 if scenario == 'use-only' else 2
    assert host.controller.clicks == [(232, 1200)]*openings + [(520, 1158)]
    assert [r['job_id'] for r in transaction['inputs']] == list(range(1, openings+2))
    assert transaction['use_submitted'] and not transaction['drinks_consumed']


def test_same_name_recovery_needs_the_original_bottle_and_use_job(host):
    transaction, = use(host)
    assert host.controller.clicks == [(232, 1200), (520, 1158)]
    assert [step['job_id'] for step in transaction['inputs']] == [1, 2]
    assert transaction['use_submitted'] and not transaction['drinks_consumed']
    action = GameAction(ActionKind.USE_DRINK, source_slot=2, drink_id='22')
    bundle = Obj(drink_slots=((0, '22'), (2, '22')), kernel=Obj(drinks={'22': Obj(name=NAME)}))
    event = dict(event='live_joint_action', execution_submit_count=1, transactions=[transaction],
                 proposal=dict(action=asdict(action)))
    row = json.loads(json.dumps(dict(host.result, live_events=[event])))
    assert decoded_dispatched_action(row, bundle)[0] == action
    wrong = deepcopy(row)
    wrong['live_events'][0]['proposal']['action']['source_slot'] = 0
    wrong['live_events'][0]['transactions'][0]['slot'] = 0
    with pytest.raises(ValueError, match='physical slot'):
        decoded_dispatched_action(wrong, bundle)
    row['native_input_dispatches'][-1]['job_id'] = 1
    with pytest.raises(ValueError):
        decoded_dispatched_action(row, bundle)


@pytest.mark.parametrize('stage', ['choice_select', 'choice_confirm', 'hold_preview', 'hold_select', 'hold_confirm'])
@pytest.mark.parametrize('fault', ['lost', 'missing', 'invalid'])
def test_secondary_job_loss_leaves_only_its_prepared_receipt(host, stage, fault):
    host.controller.fault = (fault, 1)
    host.controller.post_screencap()
    with pytest.raises((ValueError, RuntimeError)):
        hif_choice_execution._dispatch(host.context, (90, 810, 80, 100), host.controller.at, {},
                                       host.context.gkh_hif_choice_journal, stage)
    journal = host.result['choice_journal']
    assert journal['stage'] == stage + '_dispatch_pending' and journal['choice']['job_id'] is None
    assert not is_confirmed_retrieval_stop(host.result)
    assert host.controller.clicks == [(130, 860)]


def test_unacknowledged_detail_or_scroll_does_not_reopen_the_selection(host):
    host.controller.fault = ('lost', 1)
    host.controller.post_screencap()

    def detail(stage, payload):
        host.context.gkh_hif_choice_journal('pending_ui_captured',
            dict(detail_stage=stage, detail_navigation=payload['choice']))

    with pytest.raises(RuntimeError, match='lost job'):
        hif_choice_execution._dispatch(host.context, (90, 810, 80, 100), host.controller.at, {},
                                       detail, 'choice_detail_select')
    journal = host.result['choice_journal']
    assert journal['stage'] == 'pending_ui_captured'
    with pytest.raises(ValueError, match='unconfirmed'):
        require_current_choice_evidence(journal)
    with pytest.raises(ValueError, match='unconfirmed'):
        require_current_choice_evidence(dict(choice_scrolls=[dict(state='dispatch_pending')]))
    # A verified rejection before sending anything can be observed again.
    journal['detail_navigation']['input_may_have_been_dispatched'] = False
    require_current_choice_evidence(journal)
    assert len(host.controller.clicks) == 1


def test_choice_job_matches_the_same_stage_record_and_position(host):
    host.controller.post_screencap()
    record = dict(selection_click_count=1)
    hif_choice_execution._dispatch(host.context, (90, 810, 80, 100), host.controller.at, record,
                                   host.context.gkh_hif_choice_journal, 'choice_select')
    host.context.gkh_hif_choice_journal('choice_selected', dict(choice=record))
    _verify_selected_job(host.result)
    child = dict(host.result, id='102-new', native_input_dispatches=[], choice_journal=deepcopy(host.result['choice_journal']))
    _verify_selected_job(child, host.result)
    child['choice_journal']['choice']['job_id'] = 88
    with pytest.raises(ValueError):
        _verify_selected_job(child, host.result)
    host.result['choice_journal']['choice']['box'][0] += 15
    with pytest.raises(ValueError):
        _verify_selected_job(host.result)


def test_vinegar_selection_and_confirmation_keep_two_distinct_jobs(host, native_kernel, monkeypatch):
    from agent.live_decision.hif_native.native_choice_resume import _confirmed_outcomes

    state = business_copy(continuous_initial(), offline=False)
    bundle = Obj(state=state, kernel=native_kernel, drink_slots=((0, '22'), (2, '22')))
    drink = GameAction(ActionKind.USE_DRINK, source_slot=2, drink_id='22')
    projected = project_hif_drink_choice(bundle, drink)
    use(host)
    journal = host.context.gkh_hif_choice_journal
    journal('drink_submitted', dict(action=asdict(drink)))
    card, = projected.pending_state.deck.draw_pile
    move = GameAction(ActionKind.MOVE_CARD, source_slot=0, card_instance_id=card.instance_id)
    target = dict(slot=0, instance_id=card.instance_id, card_id=card.card_id, source_zone='draw_pile',
                  box=(60, 180, 120, 120))
    panel = dict(accepted=True, title='移動', frame_ids=['candidates'], selection_limit=1,
                 card_slots=[(card.instance_id, 0)], candidates=[target], confirm_enabled=False,
                 selected_count=0, selected_instance_id=None, selected_slot=None)
    selected = dict(panel, frame_ids=['selected'], confirm_enabled=True, selected_count=1,
                    selected_instance_id=card.instance_id, selected_slot=0, confirm_target=[280, 1120, 160, 58])
    selected['pages'] = [dict(selected)]
    monkeypatch.setattr(hif_upstream_ui, 'wait_after_confirmed_move', lambda *_: None)
    selection = hif_choice_execution.select_hif_choice_card(host.context, projected, panel, move,
        observe_panel=lambda *_a, **_kw: panel, capture_frame=host._capture_choice_frame, journal=journal)
    args = dict(observe_panel=lambda *_a, **_kw: selected, capture_frame=host._capture_choice_frame,
                journal=journal, choice_record=selection, observe_settlement=lambda *_: dict(accepted=False), baseline={})
    hif_choice_execution.confirm_hif_choice_card(host.context, projected, selected, move, **args)
    with pytest.raises(ValueError, match='already attempted'):
        hif_choice_execution.confirm_hif_choice_card(host.context, projected, selected, move, **args)
    assert len(host.controller.clicks) == 4
    row = json.loads(json.dumps(host.result))
    choice = row['choice_journal']['choice']
    assert (choice['selection_input']['job_id'], choice['job_id']) == (3, 4)
    _verify_selected_job(row)
    assert _confirmed_outcomes(None, projected, row)
    row['native_input_dispatches'][3]['job_id'] = 77
    with pytest.raises(ValueError, match='Maa job'):
        _confirmed_outcomes(None, projected, row)


def test_green_tea_hold_replay_checks_every_job_without_another_input(host):
    from agent.live_decision.high_score.opening import HifOpeningState
    from agent.live_decision.high_score.contracts import CardRef, DeckBelief, DeckKnowledge, StrategyState
    from agent.live_decision.high_score.live_policy import BoundHifOpeningPolicy

    data = ROOT / 'assets/data'
    plan = PlanType.ANOMALY
    kernel = HifSenseKernel(compile_skill_card_catalog(data / 'skill_cards.csv', plan_type=plan).cards,
                            compile_drink_catalog(data / 'p_drinks.csv', plan_type=plan).drinks, plan_type=plan)
    left, right, survivor = CardRef('left', '374'), CardRef('right', '376'), CardRef('survivor', '370')
    deck = DeckBelief((left, right, survivor), (survivor,), (left,), discard=(right,),
                      knowledge=DeckKnowledge.KNOWN_COMPOSITION)
    state = StrategyState(1, 2, 0, 20, 30, 0, 2, 5, 1, deck, future_score_multipliers=(1,),
                          full_power=2, cumulative_full_power=2, drinks=('17',))
    state = kernel.initialize_stage_entry(state, plan_type=plan)
    bundle = HifOpeningState('round', 1, state, kernel, ('survivor',),
        tuple((ref.instance_id, ref.card_id, ()) for ref in deck.all_cards), ((2, '17'),))
    drink = GameAction(ActionKind.USE_DRINK, drink_id='17', source_slot=2)
    policy = BoundHifOpeningPolicy(bundle, action_order=(), hold_ready=True)
    policy.response = Obj(action=drink, has_action_intent=True)
    host.controller.name = 'ほっと緑茶'
    host.params['expected_plan'] = 'anomaly'
    host.context.gkh_hif_battle_handoff = replace(host.context.gkh_hif_battle_handoff, plan='anomaly')
    transaction, = use(host)
    selection = GameAction(ActionKind.HOLD_CARD, card_instance_id='left')
    hold = dict(stage='hold_settlement_pending', run_id='round', revision=1, origin=asdict(drink),
                actions=[asdict(selection)], targets=[dict(instance='left', card_id='374', slot=0)], inputs=[])
    for phase, box, details in (('hold_select', (50, 220, 120, 120), dict(slot=0, instance='left')),
                                ('hold_confirm', (240, 1120, 190, 60), dict(picked_slots=[0]))):
        record = dict(phase=phase, **details)
        _, at = host._capture_choice_frame()
        hif_choice_execution._dispatch(host.context, box, at, record, lambda *_: None, phase)
        hold['inputs'].append(dict(record, submitted=True))
    row = json.loads(json.dumps(dict(host.result, hold_journal=hold)))
    origin = transaction['inputs'][-1]['dispatch_index']
    assert drink_hold_awaits_settlement(row)
    result = replay_confirmed_hif_hold(policy, row, origin_dispatch_index=origin)
    assert result.deck.held == (left,) and result.drinks == ()
    row['hold_journal']['inputs'][0]['job_id'] = None
    with pytest.raises(ValueError):
        replay_confirmed_hif_hold(policy, row, origin_dispatch_index=origin)
    assert len(host.controller.clicks) == 4


@pytest.mark.parametrize('profile', PROFILES)
def test_only_confirmed_menu_stages_qualify_for_settlement_recovery(host, profile):
    host.params['hif_policy_profile'] = profile
    host.result['choice_journal'] = dict(stage='choice_submitted', action=dict(kind='USE_DRINK', drink_id='22'),
        choice=dict(job_id=7, confirmation_submitted=True, input_may_have_been_dispatched=True, choice_submit_count=1))
    assert is_confirmed_retrieval_stop(host.result)
    host.result['choice_journal']['choice']['job_id'] = None
    assert not is_confirmed_retrieval_stop(host.result)
    host.result['hold_journal'] = dict(stage='hold_settlement_pending', origin=dict(kind='USE_DRINK'),
                                      inputs=[dict(phase='hold_confirm', submitted=True)])
    assert drink_hold_awaits_settlement(host.result) is (profile != STRONG_PROFILE)
    host.result['hold_journal']['stage'] = 'hold_select_dispatch_pending'
    assert not drink_hold_awaits_settlement(host.result)


@pytest.mark.parametrize('occupied, empty, expected', [
    ({0, 1}, {2, 3}, ((0, '14'), (1, '22'))),
    ({0, 3}, {1, 2}, ((0, '14'), (3, '22'))),
    ({0}, {2}, None), ({0}, {1, 2, 3}, None), ({0, 1, 3}, {2}, None),
])
def test_empty_consumed_slot_alone_cannot_decide_gap_closing(host, monkeypatch, occupied, empty, expected):
    action = GameAction(ActionKind.USE_DRINK, drink_id='14', source_slot=2)
    bundle = Obj(drink_slots=((0, '14'), (2, '14'), (3, '22')))
    host.context.gkh_hif_opening_state = bundle
    boxes = [(27 + i * 85, 1165, 68, 68) for i in range(4)]
    monkeypatch.setattr(drink_panel, 'drink_slot_targets',
                        lambda *_: tuple(box if i in occupied else None for i, box in enumerate(boxes)))
    monkeypatch.setattr(drink_panel, 'empty_drink_slot_targets', lambda *_a, **_kw: tuple(
        dict(box=box, confidence=.99, acceptance_threshold=.95) if i in empty else None for i, box in enumerate(boxes)))
    if expected is None:
        with pytest.raises(ValueError, match='consumed_drink_slot_not_observed_empty'):
            host.module._hif_drink_completion(host.context, [object()], dict(frame_ids=['after']), action)
        return
    proof = host.module._hif_drink_completion(host.context, [object()], dict(frame_ids=['after']), action)
    assert rule_drink_slots(bundle, action, proof) == expected


@pytest.mark.parametrize('profile', [FAST_PROFILE, UINET21_PROFILE])
def test_fast_retrieval_reenters_without_redeciding_or_committing_the_drink_twice(host, native_kernel, profile):
    state = business_copy(continuous_initial(), offline=False)
    bundle = Obj(kernel=native_kernel, state=state, run_id='choice', revision=1,
                 hand_instance_ids=tuple(c.instance_id for c in state.deck.hand), drink_slots=((0, '22'), (1, '22')))
    original = HifFastNativePolicy(bundle, exam_context=CONTEXT, source='observed opening',
                                   model=Network(['drink', 1]), profile=profile)
    ready = CapabilityReport(True, True, True, True, True)
    ordinary = DecisionRequest('initial', native_kernel.plan_type, DecisionKind.LIVE, state, ready,
        card_slots=tuple((c.instance_id, i) for i, c in enumerate(state.deck.hand)),
        ruleset_id=native_kernel.ruleset_id, drink_slots=bundle.drink_slots)
    drink = original.decide(ordinary)
    assert drink.has_action_intent and drink.action.source_slot == 1
    projected = project_hif_drink_choice(bundle, drink.action)
    pending = projected.pending_state
    slots = tuple((iid, i) for i, iid in enumerate(pending.pending_choice.candidate_instance_ids))
    request = build_hif_choice_request(projected, card_slots=slots, capabilities=ready, request_id='chosen')
    original.before_secondary = original.after_secondary = lambda *_: None
    original.policy.secondary_factory = lambda *a, **k: Obj(plans=(), choose=lambda _r, legal: legal[0])
    picked = original.bind_retrieval_choice(projected, request, drink_submitted=True)
    assert picked.has_action_intent, picked.reason
    serialized = json.loads(json.dumps(original.export_search_cache()))
    restored = HifFastNativePolicy.from_cache(serialized, Obj(**dict(vars(bundle), state=pending)),
        source_run_id=bundle.run_id, source_revision=bundle.revision, accepted=True, model=Network(), profile=profile)
    restored.policy.secondary_factory = lambda *a, **k: pytest.fail('must not resample confirmed selection')
    after = native_kernel.transition(pending, picked.action, plan_type=request.plan_type)[0].state
    host.params['hif_policy_profile'] = profile
    host.context.gkh_hif_opening_state = bundle
    host.context.gkh_hif_mcts_policy = restored
    emitted = []
    host._cache = emitted.append
    journal = dict(stage='choice_submitted', choice=dict(action=asdict(picked.action), card_slots=slots))
    baseline = dict(core=dict(fields=(9, 36, 0, 0, 38.15, (0, 1, 2))))
    checkpoint = dict(retrieval=projected, policy=restored, expected=after, row=dict(choice_journal=journal), event=baseline)

    def observe(context, _params, **kwargs):
        assert kwargs['confirmed_choice'] == journal['choice']
        context.gkh_hif_committed_state = after
        context.gkh_hif_committed_event = dict(accepted=True)
        return context.gkh_hif_committed_event

    host.module._observe_hif_opening_state = observe
    host._bind_restored_retrieval(checkpoint)
    assert callable(restored.before_secondary) and callable(restored.after_secondary)
    event = host._observe_confirmed_retrieval(checkpoint)
    assert event['accepted'] and event['execution_submit_count'] == event['choice_submit_count'] == 0
    assert not host.controller.clicks
    with pytest.raises(ValueError, match='observed successor'):
        host._commit_restored_retrieval(checkpoint, deepcopy(event))
    host._commit_restored_retrieval(checkpoint, event)
    assert emitted == [restored] and restored._pending is None and restored._phase == 'observed_successor'
    assert restored.policy.history.state.nullify_cost_cards == 2 and restored.policy.history.state.drinks == ('22',)
    assert not restored.policy.model.calls
    with pytest.raises(ValueError, match='pending selection'):
        host._commit_restored_retrieval(checkpoint, event)


def test_strong_recovery_uses_its_original_two_action_commit(host):
    host.params['hif_policy_profile'] = STRONG_PROFILE
    drink = GameAction(ActionKind.USE_DRINK, source_slot=1, drink_id='22')
    action = GameAction(ActionKind.MOVE_CARD, source_slot=8, card_instance_id='physical:8')
    projection = Obj(action=drink, pending_state='retrieval', source_bundle=Obj(run_id='demo', revision=3, state='before'))
    commits, saved = [], []
    policy = Obj(confirm_retrieval_committed=lambda **kw: commits.append(kw))
    checkpoint = dict(retrieval=projection, policy=policy)
    host._cache = saved.append
    host.context.gkh_hif_mcts_policy = policy
    host.context.gkh_hif_committed_event = dict(accepted=True)
    host.context.gkh_hif_committed_state = 'observed'
    event = dict(settlement=host.context.gkh_hif_committed_event)
    host._bind_restored_retrieval(checkpoint)
    host.context.gkh_hif_mcts_retrieval_commit = (projection, action, False)
    with pytest.raises(ValueError):
        host._commit_restored_retrieval(checkpoint, event)
    assert not commits and not saved
    host.context.gkh_hif_mcts_retrieval_commit = (projection, action, True)
    host._commit_restored_retrieval(checkpoint, event)
    assert commits == [dict(run_id='demo', revision=3, before='before', action=drink,
        pending_state='retrieval', choice_action=action, after='observed', drink_submitted=True,
        choice_submitted=True, accepted=True)]
    assert saved == [policy]
