"""Device-free H.I.F. opening to native rule 91 handoff. No game, OCR, network or workers."""
import json
from types import SimpleNamespace as NS
from collections import Counter
from dataclasses import replace

import pytest

from agent.route import hif_hdr, chinai77, bootstrap, hiro_product, hiro_hif_exam, hiro_exam_deck, chinai77_review
from agent.live_decision import hiro_maa_exam, cultivation_maa_exam
from agent.route.chinai77_policy import IDOL, PROFILE
from agent.live_decision.hiro_runtime import hiro_module, hiro_runtime_root
from agent.live_decision.idol_road_native import TowerCardCatalog
from agent.live_decision.idol_road_runtime import TowerFrame
from agent.live_decision.high_score.contracts import PlanType, ActionKind, GameAction
from agent.live_decision.high_score.tower_gnrpa import load_native_tower
from agent.live_decision.high_score.chinai91_battle import ExamProvider91

RATES = (1400, 1800, 1290)
ROSTER = [{'id': f's_card-3-{n:04d}', 'permil': 25} for n in (30, 44, 64, 69, 70, 99)]


def forbidden(*args, **kwargs):
    pytest.fail('no live controller, image recognition, solver worker or hidden input')


def make_host(label, tmp_path, monkeypatch):
    if not (hiro_runtime_root() / 'src/hiro/exec/exam.py').is_file():
        pytest.skip('optional fixed Hiro runtime unavailable')
    _, tables = load_native_tower()
    produce, phase = hiro_hif_exam._HIF_STAGES[label]
    row = hiro_module('search.exam_env').audition_row(IDOL, produce, phase, None)
    turns = tables.master().battle_config(row['produceExamBattleConfigId'])['turn']
    local = cultivation_maa_exam._cultivation_card_catalog(PlanType.SENSE, produce)
    table = TowerCardCatalog(NS(cards=local))
    native_forms = {cid: pair for pair, ids in table.cards.items() for cid in ids if len(ids) == 1}
    hand = ('1', '7', '13')
    all_cards = hand + ('5', '3', '7', '1', '13')
    cards = [dict(card_id=native_forms[cid][0], upgrade=native_forms[cid][1], customized=False) for cid in all_cards]
    state = NS(produce=dict(deck=cards, deck_size=len(cards), max_stamina=50), pending_review=[],
               field_status={'produce.deck': 'verified', 'produce.deck_size': 'verified'}, sources={}, seq=5)
    events = []
    session = NS(state=state, trace=NS(dir=tmp_path, next_seq=lambda: 1), emit=events.append)
    tracker = NS(_run={'deck_known': False}, start_enchants=None, confirmed_deck=lambda rows, **kw: list(rows),
                 _supports=lambda *args: (ROSTER, {}), exam_resources=lambda *args: {},
                 export_state=lambda: {})
    requests = []

    def ask(message):
        requests.append(message)
        assert message['rules'] == 91 and message['op'] == 'search'
        data = message['data']
        assert data['support_cards'] == [dict(support_card_id=r['id'], permil=r['permil']) for r in ROSTER]
        assert not set(data).intersection({'native', 'root', 'seed', 'schedule', 'selection_memory'})
        return dict(message, result=dict(action=data['legal'][0], worlds=1, expansions=4,
                                          evaluation={'objective': 'raw_score'}))

    pkg = NS(idol=IDOL, exam='public91-v1', master='synthetic', open_exam=lambda: NS(send=ask, close=lambda: None))
    advisor = chinai77.Campaign(NS(), tracker, {}, package=pkg)
    advisor.exam_provider = ExamProvider91(pkg)
    advisor.details = dict(battle={}, issues={})
    monkeypatch.setattr(chinai77, 'current_campaign', lambda: advisor)
    context = NS(tasker=NS(stopping=False, controller=NS(post_click=forbidden, post_screencap=forbidden)))
    battle = hiro_hif_exam.HifMaaExam(context, forbidden, log=events.append, label=label, session=session,
                                     entry=cultivation_maa_exam.CultivationEntry(produce, IDOL, 50),
                                     algorithm=PROFILE, client_size=(720, 1280), score_reader=forbidden)
    monkeypatch.setattr(hiro_module('exec.exam'), 'SCHEDULE_PROBED', {label})
    monkeypatch.setattr(cultivation_maa_exam, 'load_default_drink_icons', lambda *args: None)
    battle.opening_panel = dict(current_turn=1, permil=dict(zip(('Vo', 'Da', 'Vi'), RATES)))
    battle.remaining_turns = lambda img: turns
    battle._audition_attribute = lambda img: 'vocal'
    battle._art = lambda: None
    battle._native_item_bindings = lambda *args: {'pitem_01-3-174-1': None}
    battle.opening_item_uses = lambda: {'pitem_01-3-174-1': None}
    battle.observed_item_uses = lambda: {}

    def zone(items):
        return dict(count=len(items), cards=[dict(c, row=n // 4, col=n % 4) for n, c in enumerate(items)])

    zones = {'hand': zone(cards[:3]), 'deck': zone(cards[3:]), 'grave': zone([])}
    page = hiro_exam_deck.finish_exam_deck([dict(zones=zones, total_cards=len(cards))])
    assert page['deck_size'] == len(cards)
    panel = dict(opened=True, closed=True, page=page, deck=page['deck'], problems=[])

    def inspect_panel(capture_dir, plan_type, **callbacks):
        assert capture_dir is None and plan_type == 'ProducePlanType_Plan1'
        return panel

    monkeypatch.setattr(hiro_product, '_review_hif_deck', inspect_panel)
    battle.live_screen = NS(observation=TowerFrame('first', turns, 'vocal', 0, 50, 0, hand, (), (0, 1, 2)))

    def request(host, box, legal, **kwargs):
        assert host is battle and kwargs['label'] == label
        actions = legal(box.request)
        candidates = {hiro_maa_exam._key(a): a for a in actions}
        contracts = [NS(legal_key=lambda key=k: key) for k in candidates]
        source = hiro_maa_exam.MaaExam(hiro_module('exec.exam'), host, box, legal)
        decision = source.decide(NS(candidates=candidates), None, None, contracts)
        assert decision.action.legal_key() == hiro_maa_exam._key(box.pending_action)
        return box

    monkeypatch.setattr(hiro_maa_exam, 'run_maa_exam', request)
    return battle, panel, advisor, requests


@pytest.mark.parametrize('label', ['qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2'])
def test_package_verified_produce_deck_reaches_first_search(label, tmp_path, monkeypatch):
    battle, panel, advisor, requests = make_host(label, tmp_path, monkeypatch)
    exam = battle.bind_opening(None)
    box = battle.run_live_exam(exam=exam, hiro_label=label, hiro_session=battle.session)
    assert len(requests) == 1
    assert box._policy.last_report['source'] == 'gkms91'
    assert battle.native_session.unread_formation_cards == 0
    assert (Counter(r['id'] for r in requests[0]['data']['hand'] + requests[0]['data']['deck']) ==
            Counter(c['card_id'] for c in panel['deck']))
    with pytest.raises(ValueError, match='previous_step_not_confirmed'):
        box.choose(box.request, ())
    assert len(requests) == 1
    advisor.close_battle()
    advisor.exam_provider.close()


@pytest.mark.parametrize('fault', [
    'closed', 'not_opened', 'partial', 'bad_count', 'missing_zone', 'grave', 'unread_badge', 'unbound_form',
    'unstable_alignment', 'changed_hand', 'not_first_turn', 'missing_rates',
])
def test_no_search_or_unknown_to_known_shortcut_on_incomplete_opening(fault, tmp_path, monkeypatch):
    battle, panel, advisor, requests = make_host('qualify-1', tmp_path, monkeypatch)
    zones = panel['page']['zones']
    if fault == 'closed':
        panel['closed'] = False
    elif fault == 'not_opened':
        panel.update(opened=False, closed=False)
    elif fault == 'partial':
        panel['deck'] = None
    elif fault == 'bad_count':
        zones['deck']['count'] += 1
    elif fault == 'missing_zone':
        del zones['grave']
    elif fault == 'grave':
        zones['grave']['count'] = 1
    elif fault == 'unread_badge':
        zones['hand']['cards'][0]['customized'] = None
    elif fault == 'unbound_form':
        zones['deck']['cards'][0]['card_id'] = 'unknown'
    elif fault == 'unstable_alignment':
        zones['hand']['aligned'] = False
    elif fault == 'changed_hand':
        battle.live_screen.observation = replace(battle.live_screen.observation, hand=('5', '7', '13'))
    elif fault == 'not_first_turn':
        battle.opening_panel['current_turn'] = 2
    elif fault == 'missing_rates':
        battle.opening_panel['permil'] = {}
        battle.entry.parameters = (111, 222, 333)
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    expected = {'closed': 'closing the HIF deck panel', 'missing_rates': '画面三色倍率'}.get(fault, 'unknown_deck')
    with pytest.raises((ValueError, ChinaiAcceptanceError), match=expected):
        exam = battle.bind_opening(None)
        battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)
    assert not requests
    advisor.close_battle()
    advisor.exam_provider.close()


@pytest.mark.parametrize(('fault', 'accepted'), [
    ('same', True), ('first_unread', True), ('last_unread', True), ('unread', False),
    ('total', False), ('zone', False), ('badge', False), ('reverse', False),
    ('full_badge', False), ('full_unknown', True), ('missing_total', True),
    ('last_row_grade', False), ('last_row_id', False), ('last_row_unread', True),
])
def test_package_opening_cross_checks_the_same_cells_across_pages(tmp_path, monkeypatch, fault, accepted):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    review = hiro_product._review_hif_deck
    battle, panel, advisor, requests = make_host('qualify-1', tmp_path, monkeypatch)
    hand, pile = panel['deck'][:3], panel['deck'][3:]
    pile = pile * 2 + pile[:2]
    battle.session.state.produce.update(deck=hand + pile, deck_size=15)

    def zone(cards, count):
        return dict(count=count, cards=[dict(c, row=i // 4, col=i % 4) for i, c in enumerate(cards)])

    # The second page repeats the middle row. The first page lacks the grave heading.
    tail = fault.startswith('last_row_')
    first = zone(pile if tail or fault in ('zone', 'full_badge', 'full_unknown') else pile[:8], 12)
    last = zone(pile[8:] if tail else pile[4:], 13 if fault == 'zone' else 12)
    if fault == 'last_row_grade':
        last['cards'][0]['upgrade'] += 1
    if fault == 'last_row_id':
        last['cards'][0]['card_id'] = last['cards'][1]['card_id']
    if fault == 'last_row_unread':
        for card in last['cards']:
            card.update(card_id=None, upgrade=None, customized=None)
    if fault in ('first_unread', 'full_unknown', 'unread'):
        first['cards'][4]['customized'] = None
    if fault in ('last_unread', 'unread'):
        last['cards'][0]['customized'] = None
    if fault in ('badge', 'full_badge'):
        last['cards'][0]['customized'] = True
    if fault == 'reverse':
        first['cards'][4]['customized'] = True
    pages = [dict(total_cards=15, zones=dict(hand=zone(hand, 3), deck=first)),
             dict(total_cards={'total': 16, 'missing_total': None}.get(fault, 15),
                  zones=dict(deck=last, grave=zone([], 0)))]

    def inspect(**kwargs):
        reads = [hiro_exam_deck.finish_exam_deck([page]) for page in pages]
        page = hiro_module('vision.deck').merge_deck_list(reads)
        return dict(opened=True, closed=True, deck=page['deck'], page=page, problems=page['problems'])

    monkeypatch.setattr(hiro_product, '_review_hif_deck', review)
    monkeypatch.setattr(hiro_module('produce.deck_review'), 'review_deck', inspect)

    def start():
        exam = battle.bind_opening(None)
        battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)

    try:
        if accepted:
            start()
            assert len(requests) == 1
        else:
            with pytest.raises((ValueError, ChinaiAcceptanceError), match='unknown_deck'):
                start()
            assert not requests
    finally:
        advisor.close_battle()
        advisor.exam_provider.close()


def test_legacy_verified_deck_and_recovered_checkpoint_do_not_open_panel(tmp_path, monkeypatch):
    battle, _, advisor, _ = make_host('r2', tmp_path, monkeypatch)
    monkeypatch.setattr(hiro_product, '_review_hif_deck', forbidden)
    battle.recovered_position = {'exam': 'r2'}
    assert chinai77_review.opening_review(battle) is None
    battle.recovered_position = None
    advisor.package_mode = False
    assert chinai77_review.opening_review(battle) is None
    advisor.exam_provider.close()


@pytest.mark.parametrize('evidence', ['explicit', 'estimated', 'missing'])
def test_opening_support_upgrade_requires_physical_hand_evidence(evidence, tmp_path, monkeypatch):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    battle, _, advisor, requests = make_host('qualify-1', tmp_path, monkeypatch)
    battle.live_screen.observation = replace(
        battle.live_screen.observation, hand=('2', '7', '13'),
        explicit_upgrade_slots=frozenset() if evidence == 'missing' else frozenset({0}),
        estimated_upgrade_slots=frozenset({0}) if evidence == 'estimated' else frozenset())
    exam = battle.bind_opening(None)
    if evidence == 'explicit':
        box = battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)
        assert len(requests) == 1 and box._policy.last_report['source'] == 'gkms91'
        assert list(battle.native_rules.opening_hand_bases) == [0]
        assert requests[0]['data']['hand'][0]['supports'] == ['']
    else:
        with pytest.raises(ChinaiAcceptanceError, match='unknown_deck'):
            battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)
        assert not requests
    advisor.close_battle()
    advisor.exam_provider.close()


def test_proposal_is_not_progress_until_native_receipt_commits(tmp_path, monkeypatch):
    battle, _, advisor, requests = make_host('qualify-1', tmp_path, monkeypatch)
    exam = battle.bind_opening(None)
    box = battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)
    session, before, action = battle.native_session, box.request, box.pending_action
    assert len(requests) == 1 and 'settled' not in box._policy.progress
    token, = [key for key, value in session.actions.items() if value == action]
    oracle = session.native.clone()
    oracle.step(token)
    oracle.advance()
    assert not oracle.ended
    refs = session._cards(oracle, before.state)
    attr = oracle.turn_types[oracle.current_turn - 1]
    after = replace(battle.live_screen.observation, frame_id='after', turns=oracle.remain_turn, score=oracle.score,
                    stamina=oracle.stamina, genki=oracle.block, attribute=('vocal', 'dance', 'visual')[attr - 1],
                    hand=tuple(refs[guid].card_id for guid in oracle.zone('hand')),
                    playable=tuple(t[1] for t in oracle.legal_actions() if t[0] == 'play'))
    step = session.observe_frame(before, action, after, confirmed_card=True)
    assert step is not None and 'settled' not in box._policy.progress
    box.observe_transition(before.state, action, step)
    assert box._policy.progress['settled']['score'] == after.score
    assert sum(box._policy.progress['parts']) == after.score
    with pytest.raises(ValueError, match='feedback_does_not_match_intent'):
        box.observe_transition(before.state, action, step)
    assert box.pending_action is None and len(requests) == 1
    advisor.close_battle()
    advisor.exam_provider.close()


@pytest.mark.parametrize('fault', [None, 'game_reused', 'maa_reused', 'window', 'stop', 'sdk_failure', 'write_error'])
def test_exam_tap_persists_intent_then_checks_pinned_owner_and_job(tmp_path, monkeypatch, fault):
    if not (hiro_runtime_root() / 'src/hiro/exec/exam.py').is_file():
        pytest.skip('optional fixed Hiro runtime absent')
    import numpy as np

    from agent.route import ownership

    file = tmp_path / 'native-exam.json'
    file.write_text(json.dumps(dict(run='offline', pending=None)))
    points, log = [], []
    info = dict(type='win32', hwnd=7)
    times = {11: 21, 12: 22}

    def process(pid):
        return dict(executable='gakumas.exe' if pid == 11 else 'Maa.exe', created_at_100ns=times[pid])

    monkeypatch.setattr(bootstrap, '_process_instance', process)

    def current():
        instances = bootstrap._instance_endpoint(dict(game=dict(pid=11), maa=dict(pid=12)))
        return hiro_product._endpoint_identity(info['hwnd'], instances, follow_window=True)

    identity = current()

    def authorize():
        if current() != identity:
            raise ValueError('owner changed')

    def send(x, y):
        pending = json.loads(file.read_bytes())['pending']
        assert pending['sending'] == ('card-confirm' if points else 'card-open')
        assert len(pending['taps']) == len(points) and pending['run'] == 'offline'
        points.append((x, y))
        return NS(wait=lambda: NS(job_id=100 + len(points), succeeded=fault != 'sdk_failure'))

    class FakeStream:
        size = (720, 1280)
        closed = failed = False

        def __init__(self, hwnd, size):
            assert hwnd == 7 and size == self.size

        def next_frame(self, check, *, requested):
            check()
            return np.full((1280, 720, 3), 42, np.uint8), 5.25

        def close(self):
            self.closed = True

    monkeypatch.setattr(hif_hdr, 'FloatReader', FakeStream)
    native = NS(info=info, post_click=send, post_swipe=forbidden,
                post_screencap=lambda: NS(wait=lambda: NS(succeeded=True, get=lambda: np.zeros((1280, 720, 3), np.uint8))))
    controller_owner = NS(controller=native, stopping=False)
    ctx = bootstrap._PinnedContext(NS(tasker=controller_owner))
    with hif_hdr.bind_display(ctx, 7, authorize, lambda: (540, 960), log.append):
        host = hiro_hif_exam.HifMaaExam(ctx, lambda controller: controller.info == info, log=log.append,
            label='qualify-1', session=NS(), entry=cultivation_maa_exam.CultivationEntry('produce-007', IDOL, 50),
            algorithm=PROFILE, client_size=(540, 960), score_reader=forbidden)
        assert host._capture_image()[0, 0].tolist() == [42, 42, 42]
        host.position_path, host.position_owner = file, 'offline'
        host._saved_exam_frame = 'fresh'
        action = GameAction(ActionKind.PLAY_CARD, 'formation:1', source_slot=1)
        bridge = hiro_maa_exam.MaaExam(hiro_module('exec.exam'), host, NS(pending_action=action), None)
        bridge.executing = True
        bridge.card_target = (250, 910, 120, 160)
        if fault == 'game_reused':
            times[11] += 1
        elif fault == 'maa_reused':
            times[12] += 1
        elif fault == 'window':
            info['hwnd'] += 1
        elif fault == 'stop':
            controller_owner.stopping = True
        elif fault == 'write_error':
            def refuse(*a, **kw):
                raise OSError('simulated disk failure')

            monkeypatch.setattr(ownership, 'write_hif_record', refuse)
        if fault:
            with pytest.raises((ValueError, RuntimeError)):
                bridge.tap(310, 970)
            assert points == ([(310, 970)] if fault == 'sdk_failure' else [])
            pending = json.loads(file.read_bytes())['pending']
            if fault == 'write_error':
                assert pending is None
            else:
                assert pending['sending'] == 'card-open' and not pending['taps'] and pending['job'] is None
        else:
            bridge.tap(310, 970)
            bridge.select_centers = (310,)
            bridge.tap(310, 880)
            pending = json.loads(file.read_bytes())['pending']
            assert 'sending' not in pending and pending['confirmed'] == 102 and pending['job'] == 101
            assert [(t['phase'], t['job']) for t in pending['taps']] == [('card-open', 101), ('card-confirm', 102)]
            assert pending['action']['source_slot'] == 1 and pending['action']['card_instance_id'] == 'formation:1'
            assert [event['job_id'] for event in log if event['event'] == 'idol_road_maa_input'] == [101, 102]
        assert host.dispatched_exam_action is host.exam_tap_phase is None
    assert ctx.tasker.controller is native
