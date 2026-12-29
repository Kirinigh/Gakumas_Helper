"""Device-free H.I.F. opening to native rule 91 handoff. No game, OCR, network or workers."""
import json
from types import SimpleNamespace as NS
from collections import Counter
from dataclasses import replace

import pytest

from agent.route import hif_hdr, chinai77, bootstrap, hiro_product, hiro_hif_exam, hiro_exam_deck, chinai77_review
from agent.live_decision import hiro_maa_exam, cultivation_maa_exam
from agent.production.contracts import GameState
from agent.route.chinai77_policy import IDOL, PROFILE
from agent.production.search.exam_env import audition_row
from agent.live_decision.live_core.ports import Attempt, NativePort, token_for
from agent.live_decision.idol_road_native import TowerCardCatalog
from agent.live_decision.live_core.finals import HIF_STAGES
from agent.live_decision.live_core.timing import schedule_scope, schedule_probed
from agent.live_decision.idol_road_runtime import TowerFrame
from agent.live_decision.high_score.contracts import PlanType, ActionKind, GameAction
from agent.live_decision.high_score.tower_gnrpa import load_native_tower
from agent.live_decision.high_score.policy_factory import use_exam_advisor
from agent.live_decision.high_score.chinai91_battle import ExamProvider91

RATES = (1400, 1800, 1290)
ROSTER = [{'id': f's_card-3-{n:04d}', 'permil': 25} for n in (30, 44, 64, 69, 70, 99)]


def forbidden(*args, **kwargs):
    pytest.fail('no live controller, image recognition, solver worker or hidden input')


@pytest.fixture(autouse=True)
def fresh_schedule():
    with schedule_scope():
        yield


def make_host(label, tmp_path, monkeypatch):
    _, tables = load_native_tower()
    produce, phase = HIF_STAGES[label]
    row = audition_row(IDOL, produce, phase, None)
    turns = tables.master().battle_config(row['produceExamBattleConfigId'])['turn']
    local = cultivation_maa_exam._cultivation_card_catalog(PlanType.SENSE, produce)
    table = TowerCardCatalog(NS(cards=local))
    native_forms = {cid: pair for pair, ids in table.cards.items() for cid in ids if len(ids) == 1}
    hand = ('1', '7', '13')
    all_cards = hand + ('5', '3', '7', '1', '13')
    cards = [dict(card_id=native_forms[cid][0], upgrade=native_forms[cid][1], customized=False) for cid in all_cards]
    state = GameState(produce=dict(deck=cards, deck_size=len(cards), max_stamina=50),
                      field_status={'produce.deck': 'verified', 'produce.deck_size': 'verified'}, seq=5)
    events = []
    session = NS(state=state, trace=NS(dir=tmp_path, next_seq=lambda: 1), emit=events.append,
                 observe=lambda **kw: events.append(kw))
    tracker = NS(_run={'deck_known': False}, start_enchants=None, confirmed_deck=lambda rows, **kw: list(rows),
                 _supports=lambda *args: (ROSTER, {}), exam_resources=lambda *args: {},
                 export_state=lambda: {})
    requests = []

    def ask(message):
        requests.append(message)
        if battle.position_path is not None:
            prior = json.loads(battle.position_path.read_bytes())
            assert prior['unknown_deck'] == 0 and prior['frame_id'] == battle.live_screen.observation.frame_id
            assert prior['label'] == label and not prior.get('pending')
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
    schedule_probed().add(label)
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
    battle.live_screen = NS(observation=TowerFrame('first', turns, 'vocal', 0, 50, 0, hand, (), (0, 1, 2)),
                            boxes=[(x, 910, 120, 160) for x in (80, 250, 420)])

    def request(port):
        assert isinstance(port, NativePort) and port.host is battle and port.label == label
        # Stop exactly when the real provider has chosen a physical action and
        # Live Core would refresh its target. No Maa request can escape this fixture.
        class VerifyTarget(Exception):
            pass

        def before_tap():
            raise VerifyTarget

        frame = port.bridge.recognized_frame(None, battle.live_screen)
        monkeypatch.setattr(port, 'capture', before_tap)
        with pytest.raises(VerifyTarget):
            port.dispatch(frame, force_skip=False)
        assert port.attempt.token == token_for(port.box.pending_action)
        assert port.last_state.candidates[port.attempt.token] == port.box.pending_action
        return port.box

    monkeypatch.setattr(hiro_maa_exam, '_drive_exam', request)
    return battle, panel, advisor, requests


@pytest.mark.parametrize('label', ['qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2'])
def test_package_verified_produce_deck_reaches_first_search(label, tmp_path, monkeypatch):
    battle, panel, advisor, requests = make_host(label, tmp_path, monkeypatch)
    battle.position_path, battle.position_owner = tmp_path / 'native-exam.json', 'offline'
    exam = battle.bind_opening(None)
    with use_exam_advisor(NS(call=forbidden, notify=forbidden), modes={'hif'}):
        box = battle.run_live_exam(exam=exam, hiro_label=label, hiro_session=battle.session)
    assert box.advisor is None
    assert len(requests) == 1
    assert box._policy.last_report['source'] == 'gkms91'
    assert battle.native_session.unread_formation_cards == 0
    assert (Counter(r['id'] for r in requests[0]['data']['hand'] + requests[0]['data']['deck']) ==
            Counter(c['card_id'] for c in panel['deck']))
    saved = json.loads(battle.position_path.read_bytes())
    assert saved['unknown_deck'] == 0 and saved['label'] == label and saved['frame_id'] == 'first'
    assert saved['card_slots'] == [list(pair) for pair in box.request.card_slots]
    assert len(saved['binding']['deck']) == len(panel['deck'])
    assert not saved.get('pending') and json.loads(saved['native'])['exam_card_play_count'] == 0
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


def replay_panels(monkeypatch, pages):
    """Drive the host page reader and scroll merge with synthetic OCR/grid results."""
    from agent.production.vision import deck
    from agent.production.produce import deck_review as review

    def headings(image, view):
        return [(400 + i * 180, 420 + i * 180, name, group['count'])
                for i, (name, group) in enumerate(image['zones'].items())]

    def grid(image, region, geometry):
        return list(image['zones'].values())[(region[1] - 420) // 180]['cards']

    def inspect(**kwargs):
        assert kwargs['save_dir'] is None
        problems = []
        # Use the real early exit. Returning a complete deck after a first
        # unread badge would skip the second view even if the merge is sound.
        result = review._scan(iter(pages).__next__, lambda *_: None, lambda _: None, lambda: 0., problems,
                              read_page=kwargs['read_page'], merge_pages=kwargs['merge_pages'],
                              max_screens=len(pages), save_dir=None)
        return dict(opened=True, closed=True, problems=problems, **result)

    monkeypatch.setattr(hiro_exam_deck, '_exam_deck_headings', headings)
    monkeypatch.setattr(deck, 'read_card_grid', grid)
    monkeypatch.setattr(deck, 'read_deck_size', lambda image: image['total_cards'])
    monkeypatch.setattr(review, '_still', lambda shoot, *_: shoot())
    monkeypatch.setattr(review, '_view_diff', lambda *_: review.SAME_SCREEN_DIFF + 1)
    monkeypatch.setattr(review, 'review_deck', inspect)


@pytest.mark.parametrize('label', ['qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2'])
@pytest.mark.parametrize(('fault', 'accepted'), [
    ('same', True), ('first_unread', True), ('last_unread', True), ('unread', False),
    ('total', False), ('zone', False), ('badge', False), ('reverse', False),
    ('full_badge', False), ('full_unknown', True), ('missing_total', True),
    ('last_row_grade', False), ('last_row_id', False), ('last_row_unread', True),
    ('all_visible_unknown', True), ('partial_count', False), ('partial_grade', False),
    ('full_id', False), ('full_grade', False), ('last_row_badge', False), ('last_row_equal', True),
    ('first_missing_total', True), ('first_missing_id', True),
])
def test_package_opening_cross_checks_same_cells(tmp_path, monkeypatch, label, fault, accepted):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    review = hiro_product._review_hif_deck
    battle, panel, advisor, requests = make_host(label, tmp_path, monkeypatch)
    monkeypatch.setattr(hiro_product, '_review_hif_deck', review)
    hand, pile = panel['deck'][:3], panel['deck'][3:]
    pile = pile * 2 + pile[:2]
    battle.session.state.produce.update(deck=hand + pile, deck_size=15)

    def zone(cards, count):
        return dict(count=count, cards=[dict(c, row=i // 4, col=i % 4) for i, c in enumerate(cards)])

    tail = fault.startswith('last_row_')
    full = tail or fault.startswith('full_') or fault in ('zone', 'all_visible_unknown')
    first = zone(pile if full else pile[:8], 12)
    last = zone(pile[8:] if tail else pile[4:], 13 if fault in ('zone', 'partial_count') else 12)
    if fault in ('last_row_grade', 'partial_grade', 'full_grade'):
        last['cards'][0]['upgrade'] += 1
    if fault in ('last_row_id', 'full_id'):
        last['cards'][0]['card_id'] = last['cards'][1]['card_id']
    if fault == 'first_missing_id':
        first['cards'][4].update(card_id=None, upgrade=None, customized=None)
    if fault == 'last_row_unread':
        for card in last['cards']:
            card.update(card_id=None, upgrade=None, customized=None)
    if fault in ('first_unread', 'full_unknown', 'unread', 'all_visible_unknown'):
        first['cards'][4]['customized'] = None
    if fault in ('last_unread', 'unread'):
        last['cards'][0]['customized'] = None
    if fault in ('badge', 'full_badge', 'last_row_badge'):
        last['cards'][0]['customized'] = True
    if fault == 'reverse':
        first['cards'][4]['customized'] = True
    first_zones = dict(hand=zone(hand, 3), deck=first)
    if fault == 'all_visible_unknown':
        first_zones['grave'] = zone([], 0)
    pages = [dict(total_cards=None if fault == 'first_missing_total' else 15, zones=first_zones),
             dict(total_cards={'total': 16, 'missing_total': None}.get(fault, 15),
                  zones=dict(deck=last, grave=zone([], 0)))]
    replay_panels(monkeypatch, pages)

    def start():
        exam = battle.bind_opening(None)
        return battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)

    try:
        if accepted:
            box = start()
            assert len(requests) == 1 and box._policy.last_report['source'] == 'gkms91'
            data = requests[0]['data']
            assert len(data['hand']) == 3 and len(data['deck']) == 12
            assert [c['id'] for c in data['hand']] == [c['card_id'] for c in hand]
            assert Counter(c['id'] for c in data['deck']) == Counter(c['card_id'] for c in pile)
        else:
            with pytest.raises(ChinaiAcceptanceError, match='unknown_deck'):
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


def test_legacy_review_uses_its_original_capture_and_merge_contract(tmp_path, monkeypatch):
    from agent.production.produce import deck_review

    review = hiro_product._review_hif_deck
    battle, panel, advisor, requests = make_host('qualify-1', tmp_path, monkeypatch)
    monkeypatch.setattr(hiro_product, '_review_hif_deck', review)
    advisor.package_mode = False
    battle.session.state.pending_review = ['produce.deck']
    pages = [panel['page'], dict(total_cards=9, zones={})]

    def inspect(**kwargs):
        assert kwargs['save_dir'] == tmp_path / 'exam-deck'
        assert kwargs['merge_pages'](pages) == hiro_exam_deck.finish_exam_deck(pages)
        return panel

    monkeypatch.setattr(deck_review, 'review_deck', inspect)
    battle.bind_opening(None)
    assert battle._opening_review is not None and not requests
    advisor.exam_provider.close()


@pytest.mark.parametrize('conflict', [False, True])
def test_cross_page_conflicts_precede_unique_grade_repair(tmp_path, monkeypatch, conflict):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    battle, panel, advisor, requests = make_host('qualify-1', tmp_path, monkeypatch)
    old = battle.session.state.produce['deck']
    advisor.tracker._run.update(deck_known=True, deck=[
        dict(id=card['card_id'], up=card['upgrade'], cz=[]) for card in old])
    page = panel['page']
    panel['deck'] = page['deck'] = None
    page['zones']['deck']['cards'][0]['upgrade'] = None
    if conflict:
        page['merged']['conflicts'] = [dict(zone='deck', row=0, column=1, field='customized')]
        monkeypatch.setattr(chinai77_review, '_resolve_zone_upgrades', forbidden)
    try:
        exam = battle.bind_opening(None)
        if conflict:
            with pytest.raises(ChinaiAcceptanceError, match='unknown_deck'):
                battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)
            assert not requests
        else:
            assert battle._opening_review.resolved[0]['upgrade'] == old[3]['upgrade']
            battle.run_live_exam(exam=exam, hiro_label=battle.label, hiro_session=battle.session)
            assert len(requests) == 1
    finally:
        advisor.close_battle()
        advisor.exam_provider.close()


@pytest.mark.parametrize('owner', ['pending', 'gkms91', 'gkms77', 'host', 'opening_v2', 'opening_v3', 'turn2'])
def test_recovery_does_not_reopen_the_panel_after_a_decision(monkeypatch, owner):
    stats = dict(last=dict(reason='unknown_deck'))
    if owner not in ('pending', 'turn2'):
        stats[owner] = 1
    key = 'produce-007/AUDITION_MID1'
    campaign = NS(strict=True, details={'battle': {key: stats}})
    original = NS(pending_action=object() if owner == 'pending' else None,
                  request=NS(state=NS(turn=2 if owner == 'turn2' else 1)))
    native = NS(exam=dict(produce='produce-007', step='AUDITION_MID1'))
    battle = NS(_restored_exam_box=original, native_session=native)
    monkeypatch.setattr(chinai77, 'current_campaign', lambda: campaign)
    monkeypatch.setattr(chinai77_review, 'opening_review', forbidden)
    chinai77_review.review_unplayed_opening(battle)
    assert battle._restored_exam_box is original and battle.native_session is native


def test_first_unplayed_incomplete_deck_recovers_with_new_zone_evidence(tmp_path, monkeypatch):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    first, panel, actor, initial_requests = make_host('qualify-1', tmp_path, monkeypatch)
    first.position_path, first.position_owner = tmp_path / 'exam.json', 'before'
    panel['deck'] = None
    with pytest.raises(ChinaiAcceptanceError, match='unknown_deck'):
        exam = first.bind_opening(None)
        first.run_live_exam(exam=exam, hiro_label=first.label, hiro_session=first.session)
    before = json.loads(first.position_path.read_bytes())
    assert before['unknown_deck'] is None and not before.get('pending') and not initial_requests
    actor.close_battle()
    actor.exam_provider.close()

    second, _, adviser, requests = make_host('qualify-1', tmp_path, monkeypatch)
    adviser.details = actor.details
    second.position_path, second.position_owner = first.position_path, 'after'
    frames = iter(['restored', 'after-panel'])
    screen = second.live_screen
    second.capture = frames.__next__
    second.observe_live = lambda name: NS(observation=replace(screen.observation, frame_id=name), boxes=screen.boxes)
    monkeypatch.setattr(hiro_maa_exam, 'recover_communication', lambda *_: False)
    assert second.restore_committed_exam(second.label)
    box = second.run_cultivation(hiro_session=second.session)
    saved = json.loads(second.position_path.read_bytes())
    assert box.request.snapshot_id == saved['frame_id'] == 'after-panel'
    assert saved['unknown_deck'] == 0 and saved['run'] == 'after' and not saved.get('pending')
    assert len(requests) == 1 and box._policy.last_report['source'] == 'gkms91'
    adviser.close_battle()
    adviser.exam_provider.close()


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


@pytest.mark.parametrize('fault', [None, 'game_reused', 'maa_reused', 'window', 'stop', 'sdk_failure', 'write_error',
                                   'changed_slot', 'changed_frame'])
def test_exam_tap_persists_intent_then_checks_pinned_owner_and_job(tmp_path, monkeypatch, fault):
    import numpy as np

    from agent.route import ownership

    file = tmp_path / 'native-exam.json'
    file.write_text(json.dumps(dict(run='offline', pending=None, frame_id='fresh',
                                    card_slots=[['formation:0', 0], ['formation:1', 1]])))
    before = file.read_bytes()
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
        host.live_screen = NS(observation=NS())
        bridge = hiro_maa_exam.MaaExam(None, host, NS(pending_action=None, request=NS(drink_slots=())), None)
        bridge.executing = True
        bridge.card_target = (250, 910, 120, 160)
        port = NativePort(bridge, host.label, forbidden, None)
        port.box.pending_action = action
        port.last_image = object()
        port.attempt = Attempt(token_for(action), port.clock(), frame=NS(img=port.last_image))
        if fault == 'game_reused':
            times[11] += 1
        elif fault == 'maa_reused':
            times[12] += 1
        elif fault == 'window':
            info['hwnd'] += 1
        elif fault == 'stop':
            controller_owner.stopping = True
        elif fault == 'changed_frame':
            host._saved_exam_frame = 'stale'
        elif fault == 'changed_slot':
            port.box.pending_action = replace(action, card_instance_id='formation:0')
        elif fault == 'write_error':
            def refuse(*a, **kw):
                raise OSError('simulated disk failure')

            monkeypatch.setattr(ownership, 'write_hif_record', refuse)
        if fault:
            with pytest.raises((ValueError, RuntimeError)):
                port.tap(310, 970, phase='card-open')
            assert points == ([(310, 970)] if fault == 'sdk_failure' else [])
            pending = json.loads(file.read_bytes())['pending']
            if fault in ('write_error', 'stop', 'changed_frame', 'changed_slot'):
                # Live Core checks stop, frame and slot before preparing an input.
                assert pending is None and file.read_bytes() == before
            else:
                assert pending['sending'] == 'card-open' and not pending['taps'] and pending['job'] is None
        else:
            assert port.tap(310, 970, phase='card-open') == 101
            assert port.tap(310, 880, phase='card-confirm') == 102
            assert port.tap(310, 880, phase='card-confirm') is None
            assert points == [(310, 970), (310, 880)]
            pending = json.loads(file.read_bytes())['pending']
            assert 'sending' not in pending and pending['confirmed'] == 102 and pending['job'] == 101
            assert [(t['phase'], t['job']) for t in pending['taps']] == [('card-open', 101), ('card-confirm', 102)]
            assert pending['action']['source_slot'] == 1 and pending['action']['card_instance_id'] == 'formation:1'
            assert [event['job_id'] for event in log if event['event'] == 'idol_road_maa_input'] == [101, 102]
        assert host.dispatched_exam_action is host.exam_tap_phase is None
    assert ctx.tasker.controller is native
