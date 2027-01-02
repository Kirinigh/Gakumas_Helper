"""Verify explicit rental admission and the final slot using static observations only."""
import json
from copy import deepcopy
from types import SimpleNamespace as NS
from pathlib import Path
from collections import deque

import pytest
from produce_action_stub import stub_services

from agent.route import hif_rental as rental
from agent.route import hif_preselect, hif_rental_scan, chinai77_formation
from agent.production.paths import root as rule_root

TARGET = 's_card-3-0085'
OTHER = 's_card-3-0030'
OWN = ('s_card-3-0044', 's_card-3-0046', 's_card-3-0064', 's_card-3-0070', 's_card-3-0099')
IDOL = 'i_card-kcna-3-014'
ATTR = 'SupportCardType_Dance'
SSR = (40, 45, 50, 55, 60)
CARDS = {key: rental.Card('name-' + key, 'Da', SSR) for key in (TARGET, OTHER, *OWN)}
EMPTY = (588, 906)
NEXT = (353, 1093)


class Blocked(RuntimeError):
    pass


def forbid(*args, **kwargs):
    pytest.fail('Unexpected dispatch or automatic replacement')


def config(data, monkeypatch):
    art = {key: {'id': key, 'name': card.name, 'type': ATTR} for key, card in CARDS.items()}
    art['s_card-3-0123'] = dict(id='s_card-3-0123', name='other', type=ATTR)
    monkeypatch.setattr(rental, '_artwork', lambda: art)
    tables = {
        'IdolCard': [dict(id=IDOL, planType='ProducePlanType_Plan1')],
        'SupportCard': [row | dict(planType='ProducePlanType_Common', supportCardLevelLimitId='ssr')
                        for row in art.values()],
        'SupportCardLevelLimit': [dict(id='ssr', rank='SupportCardLevelLimitRank__' + str(i)
                                     if i else 'SupportCardLevelLimitRank_Unknown', levelLimit=n)
                                  for i, n in enumerate(SSR)],
    }
    return rental.rental_request(NS(get_node_data=lambda _: {'attach': data}),
                                 NS(rows=tables.__getitem__), IDOL)


def test_mode_isolation_and_support_without_an_idol_specific_shortlist(monkeypatch):
    assert config({}, monkeypatch) is None
    assert config(dict(mode='auto', support_id=TARGET, min_level='999'), monkeypatch) is None
    request = config(dict(mode='manual', support_id='bad', min_level='-3'), monkeypatch)
    assert request.support_id == '' and request.min_level == 1 and request.accepts(tile(OTHER))
    request = config(dict(mode='fixed', support_id=TARGET, min_level='55'), monkeypatch)
    assert request.support_id == TARGET and request.min_level == 55
    assert not request.accepts(tile(TARGET, level=54)) and request.accepts(tile(TARGET, level=55))
    assert not request.accepts(tile(OTHER))
    assert config(dict(mode='fixed', support_id='s_card-3-0123'), monkeypatch).name == 'other'


@pytest.mark.parametrize('options', [
    {'mode': 'fixed'}, {'mode': False}, {'mode': 'unexpected'}, {'mode': None},
    *[dict(mode='fixed', support_id=bad) for bad in ('', TARGET+' ', '85', '0085', 's_card-3-0999', 1, [], None)],
    *[dict(mode='fixed', support_id=TARGET, min_level=bad) for bad in ('0', '61', '-5', '1\n', '02', '4.5', None, True)],
])
def test_invalid_settings_are_rejected_before_opening(monkeypatch, options):
    with pytest.raises(ValueError, match='^HIF 借卡'):
        config(options, monkeypatch)


def test_dropdown_resolves_against_pinned_master_and_gallery():
    if not (rule_root() / 'assets/pack/support/support_features.npz').is_file():
        pytest.skip('optional local support gallery absent')
    from agent.live_decision.high_score.tower_gnrpa import load_native_tower

    master = load_native_tower()[1].master()
    pool = rental._catalog(master, IDOL)
    options = json.loads((Path('assets/tasks/produce.json')).read_bytes())['option']
    rows = options['HIF 指定支援卡']['cases']
    names = {r['name'] for r in rows if r['name'].startswith('s_card-')}
    cards = {row['id']: row for row in master.rows('SupportCard')}
    own = next(row['planType'] for row in master.rows('IdolCard') if row['id'] == IDOL)
    assert set(pool) == {sid for sid in names & cards.keys() if cards[sid]['planType'] in (own, 'ProducePlanType_Common')}
    assert names - pool.keys() and pool[TARGET].limits == SSR
    other = next(sid for sid in names & cards.keys() if sid not in pool)
    with pytest.raises(ValueError, match='HIF 借卡'):
        rental.rental_request(NS(get_node_data=lambda _: dict(attach=dict(mode='fixed', support_id=other))), master, IDOL)
    assert pool['s_card-2-0062'].limits[-1] == 50 and pool['s_card-3-0100'].attr == 'HP'
    with pytest.raises(ValueError, match='50'):
        rental.rental_request(NS(get_node_data=lambda _: dict(attach=dict(mode='fixed',
                              support_id='s_card-2-0062', min_level='51'))), master, IDOL)


def tile(key=TARGET, **changes):
    return dict(support_card_id=key, level=60, breaks=4, name='name-'+key, attr='Da', attr_icon='Da',
                score=.95, margin=.35) | changes


def board(loan=None, *, own=OWN, number=9):
    return dict(view='step2', number=number, total=20, slots=[tile(k) for k in own],
                rental=dict(center=list(EMPTY), empty=loan is None, tile=loan))


@pytest.mark.parametrize('changes', [
    {'level': 0}, {'level': 61}, {'level': True}, {'level': None}, {'breaks': 3}, {'breaks': 5},
    {'score': float('nan')}, {'score': .72}, {'margin': .01}, {'attr_icon': 'Vo'}, {'attr': 'Vi'},
    {'name': 'different'}, {'support_card_id': None}, {'score': True},
])
def test_strict_candidate_rejects_bad_identity_quality_or_level(changes):
    assert not rental.RentalRequest('fixed', TARGET, 1, CARDS).accepts(tile(**changes))


class Rig:
    def __init__(self, monkeypatch):
        self.now = self.sequence = 0
        self.raw_device = self
        self.device = NS(tap=self.tap_guarded, swipe=forbid)
        self.screen = NS(frame=None, shot=self.shot)
        self.refresh = None
        self.taps, self.events, self.frames = [], [], deque()
        self.last = None
        self.active = True
        self.log = self.events.append
        self.card = tile()
        self.scans = 0
        self.can_advance = True
        modules = {'runtime.loop': NS(ResumeBlocked=Blocked),
                   'runtime.opening': NS(_next_enabled=self.enabled)}
        self.modules = modules
        stub_services(monkeypatch, modules)
        monkeypatch.setattr(rental, '_read_board', lambda frame, reader: deepcopy(frame.board))
        monkeypatch.setattr(hif_rental_scan, 'pick_exact', self.scan)

    def enabled(self, frame, name):
        return NS(rect=NS(center=NEXT)) if self.can_advance else None

    def scan(self, rt, request, *, log):
        assert rt is self and self.taps == [EMPTY]
        self.scans += 1
        if not self.card:
            raise Blocked('no match')
        return self.card

    def checkpoint(self):
        if not self.active:
            raise Blocked('cancelled')

    def shot(self):
        self.sequence += 1
        self.now += .04
        if self.frames:
            self.last = self.frames.popleft()
        self.screen.frame = NS(t=self.now, board=deepcopy(self.last))
        return self.screen.frame

    def clock(self):
        return self.now

    def sleep(self, delay):
        self.now += delay

    def tap_guarded(self, x, y):
        if self.refresh is not None:
            self.frames.appendleft(self.refresh)
            self.shot()
        self.tap(x, y)

    def tap(self, x, y):
        self.taps.append((x, y))

    def prepare(self, *frames, manual=False, minimum=1):
        self.frames.extend(frames)
        self.request = rental.RentalRequest('manual' if manual else 'fixed', '' if manual else TARGET, minimum, CARDS)
        return rental.RentalSession(self.request, self, 9, forbid, self.log)

    def advance(self, gate):
        return gate.advance(self, self.shot(), self.enabled(None, None), lambda: self.device.tap(*NEXT))


@pytest.fixture
def rt(monkeypatch):
    return Rig(monkeypatch)


@pytest.mark.parametrize('initial', [None, tile(OTHER), tile(level=45, breaks=1)])
def test_empty_different_or_too_low_never_borrows_an_alternative(rt, initial):
    gate = rt.prepare(board(initial), board(initial), None, board(tile()), board(tile()), minimum=60)
    assert gate.choose() == tile() and rt.scans == 1
    assert rt.taps == [EMPTY] and rt.events[-1]['support_id'] == TARGET
    assert rt.advance(gate) and not rt.advance(gate) and rt.taps == [EMPTY, NEXT]
    assert gate.final['rental']['tile'] == tile()
    with pytest.raises(Blocked):
        gate.choose()
    with pytest.raises(Blocked):
        gate.forbid_fallback()


def test_existing_exact_card_reused_no_scan(rt):
    gate = rt.prepare(board(tile()))
    assert gate.choose() == tile() and not rt.taps and not rt.scans
    assert rt.advance(gate) and rt.taps == [NEXT]


def test_manual_wait_does_not_open_or_replace_a_card(rt):
    gate = rt.prepare(board(), board(), None, None, board(tile(OTHER)), board(tile(OTHER)), manual=True)
    assert gate.choose() == tile(OTHER) and rt.scans == 0 and not rt.taps
    assert [row['state'] for row in rt.events if row['event'] == 'hif_rental'] == ['waiting', 'verified']
    assert rt.advance(gate) and rt.taps == [NEXT]


def test_manual_cannot_inherit_an_old_card_or_a_single_read(rt):
    gate = rt.prepare(board(tile()), board(tile()), None, board(tile(OTHER)), board(tile()), manual=True)
    with pytest.raises(Blocked, match='手选等待'):
        gate.choose()
    assert 180 <= rt.now < 182 and not rt.taps and not rt.scans


@pytest.mark.parametrize('start', [board(own=OWN[:4]+(TARGET,)), board(number=14),
                                   board(own=OWN[:4]+('s_card-3-0189',)), board(own=OWN[:4]+(OWN[0],))])
def test_owned_or_ambiguous_slots_block_before_the_first_click(rt, start):
    gate = rt.prepare(start)
    with pytest.raises(Blocked):
        gate.choose()
    assert not rt.taps and not rt.scans


@pytest.mark.parametrize('bad', [None, board(), board(tile(OTHER)), board(tile(level=59)),
                                 board(tile(), own=OWN[::-1]), board(tile(margin=.01)), board(tile(level=None))])
def test_after_decision_independent_readback_is_mandatory(rt, bad):
    gate = rt.prepare(board(), board(), bad)
    with pytest.raises(Blocked):
        gate.choose()
    assert rt.taps == [EMPTY] and rt.scans == 1 and not gate.sent


def test_no_match_stops_without_writing_new_rental_or_cancel(rt):
    rt.card = None
    gate = rt.prepare(board())
    with pytest.raises(Blocked, match='no match'):
        gate.choose()
    assert rt.taps == [EMPTY] and not gate.sent


def test_wrong_confirmation_is_not_silent_or_repeated(rt):
    gate = rt.prepare(board(), board(), board(tile(OTHER)), board(tile(OTHER)))
    with pytest.raises(Blocked, match='实际借卡'):
        gate.choose()
    assert rt.taps == [EMPTY] and rt.scans == 1 and rt.now < 5


def test_automatic_receipt_uses_catalogue_name_without_player_data(monkeypatch):
    monkeypatch.setattr(rental, '_artwork', lambda: {TARGET: dict(name='支援名')})
    events = []
    rental.note_automatic(board(tile(player='private', comment='private', name='private')), events.append)
    rental.note_automatic(board(tile(margin=0)), events.append)
    rental.note_automatic(board(), events.append)
    assert len(events) == 1 and events[0]['support_id'] == TARGET
    assert '支援名' in events[0]['message'] and 'private' not in str(events)


@pytest.mark.parametrize('case', ['missing_id', 'missing_level', 'complete', 'selected', 'selected_conflict', 'empty',
                                  'own_level', 'own_selected', 'own_conflict',
                                  'unsupported', 'different', 'conflict', 'unreadable', 'no_receipt'])
def test_automatic_reuse_only_repairs_missing_final_slot_evidence(monkeypatch, case):
    from agent.route import chinai77_roster
    from agent.production.vision import support_screens
    from agent.production.produce import rental as picker
    from agent.production.runtime import opening

    image = object()
    missing = tile(support_card_id=None, score=.691, name=None)
    own = case.startswith('own_')
    loan = {
        'missing_level': tile(level=None), 'empty': None, 'selected_conflict': tile(),
        'complete': tile('s_card-3-0077', score=.706),  # already readable by the automatic path
        'conflict': dict(missing, level=59), 'different': tile(OTHER, level=None),
    }.get(case, tile() if own else missing)
    observed = board(loan)
    if own:
        observed['slots'][2]['level'] = None
    before = deepcopy(observed)
    reads, repairs, sent, confirmed, errors = [], [], [], [], []

    def read(img, *, notify):
        assert img is image and not notify
        reads.append(img)
        return observed

    def refine(img, raw, x, y, cards, *, own=False):
        assert img is image and cards is CARDS
        repairs.append(raw)
        if own:
            assert raw is observed['slots'][2] and (x, y) == support_screens.STEP2_TILES[2]
            return tile(OWN[2], level_conflict=case == 'own_conflict')
        assert raw is loan and (x, y) == support_screens.STEP2_RENTAL
        if case == 'unsupported':
            return tile('s_card-3-0077')
        return tile(level=None, level_conflict=True) if case == 'unreadable' else tile()

    def send(rt, frame, indicator, match, step):
        sent.append(step)
        return case != 'no_receipt'

    monkeypatch.setattr(opening, '_tap_next_once', send)
    monkeypatch.setattr(support_screens, 'read_support_formation', read)
    monkeypatch.setattr(rental, '_catalog', lambda db, idol: CARDS)
    monkeypatch.setattr(rental, 'refine_tile', refine)
    monkeypatch.setattr(chinai77_roster, 'issued', lambda tracker, team, *other: team)
    advisor = NS(idol=IDOL, formation=dict(record_roster=confirmed.append),
                 tracker=NS(db=object(), idol_id=IDOL),
                 save=lambda **kw: None, blocked=lambda area, error: errors.append(str(error)))
    plan = dict(memory=dict(cards=['gift']))
    if case == 'own_conflict':
        plan['support'] = dict(own=[tile(OWN[2])])
    with chinai77_formation.watch_formation(advisor, plan):
        if case in ('selected', 'selected_conflict'):
            picker._observer.get()(dict(card=tile(OTHER)))
        if case == 'own_selected':
            picker._observer.get()(dict(card=tile()))
        opening._advance_formation(None, NS(img=image), object(), 2)
        advisor.formation['verify']()
    assert sent == [2] and reads == ([] if case == 'no_receipt' else [image])
    assert observed == before
    assert len(repairs) <= 1
    if case in ('complete', 'selected', 'selected_conflict', 'empty', 'no_receipt'):
        assert not repairs
    if case in ('missing_id', 'missing_level', 'complete', 'selected', 'own_level', 'own_selected'):
        key = {'complete': 's_card-3-0077', 'selected': OTHER}.get(case, TARGET)
        assert not errors and confirmed[0][-1] == dict(support_card_id=key, level=60, limit_rank=4)
        assert tuple(row['support_card_id'] for row in confirmed[0][:5]) == OWN
        assert all(row['level'] == 60 for row in confirmed[0])
    else:
        assert errors and not confirmed


@pytest.mark.parametrize('refresh', [board(tile(OTHER)), board(tile(level=50)), board(number=14),
                                     board(tile(), own=OWN[::-1])])
def test_guard_refresh_before_open_cannot_send_a_click_to_a_changed_slot(rt, refresh):
    rt.refresh = refresh
    gate = rt.prepare(board())
    with pytest.raises((Blocked, ValueError)):
        gate.choose()
    assert not rt.taps and not rt.scans


@pytest.mark.parametrize('refresh', [board(), board(tile(OTHER)), board(tile(level=59)), board(tile(score=0.)),
                                     board(tile(), own=OWN[::-1]), board(tile(), number=14)])
def test_guard_refresh_before_next_cannot_accept_a_changed_team(rt, refresh):
    gate = rt.prepare(board(tile()))
    gate.choose()
    rt.refresh = refresh
    with pytest.raises((Blocked, ValueError)):
        rt.advance(gate)
    assert not rt.taps and not gate.sent


def test_stop_signal_and_missing_input_proof_end_without_fallback(rt):
    gate = rt.prepare(board())
    rt.active = False
    with pytest.raises(Blocked, match='cancelled'):
        gate.choose()
    rt.active = True
    with pytest.raises(Blocked):
        rt.advance(gate)
    assert not rt.taps and not rt.scans


def test_formation_wrapper_enforces_existing_rental_even_with_next_already_enabled(rt, monkeypatch):
    from importlib import import_module

    from agent.production.vision import ocr, support_screens
    from agent.production.produce import formation_steps as steps

    opening = import_module('agent.production.runtime.opening')
    stub_services(monkeypatch, {'runtime.opening': opening})

    monkeypatch.setattr(ocr, 'screen_texts', lambda _: [])
    monkeypatch.setattr(support_screens, 'read_support_formation', lambda *a, **kw: board(tile(OTHER)))
    monkeypatch.setattr(steps, 'autofix_support', lambda *a: None)
    monkeypatch.setattr(steps, 'rental_pick', forbid)
    monkeypatch.setattr(opening, '_select_set', lambda *_: lambda: 'before')
    monkeypatch.setattr(opening, '_next_enabled', rt.enabled)
    monkeypatch.setattr(opening.nav, 'find', lambda f, key: True if key == 'Produce.TextStepIndicator2' else None)
    original = opening._handlers.get()

    def drive(advance, timeout, label):
        assert rt.scans == 1 and rt.taps == [EMPTY]
        advance(rt.shot())

    rt.drive = drive
    rt.prepare(board(tile(OTHER)), board(tile(OTHER)), board(tile()), board(tile()))
    with rental.bind_rental(rt, rt.request, 9, None):
        opening.step2(rt, set_no=9)
        with pytest.raises(Blocked, match='不自动改借'):
            opening._handlers.get().rental_pick(None, 'Da', 'Da')
        assert rt.taps == [EMPTY, NEXT]
    assert opening._handlers.get() is original and steps.rental_pick is forbid


def test_manual_readback_reports_an_occupied_unreadable_slot_then_recovers(rt):
    unreadable = board(tile(score=.715, name='PRIVATE', comment='private alias'))
    gate = rt.prepare(board(), board(), None, *([unreadable] * 11), board(tile()), board(tile()), manual=True)
    assert gate.choose()['support_card_id'] == TARGET and not rt.taps
    diagnostics = [event for event in rt.events if event['event'] == 'hif_rental_view']
    assert any(row['evidence'] == 'art' and row['score'] == .715 for row in diagnostics)
    assert any(row.get('state') == 'unverified' and '卡面' in row['message'] for row in rt.events)
    assert 'PRIVATE' not in str(rt.events) and 'private alias' not in str(rt.events)
    assert rt.advance(gate) and rt.taps == [NEXT]


@pytest.mark.parametrize('bad,code', [
    (dict(level=None), 'level'), (dict(level=60, breaks=1), 'rank'), (dict(margin=.001), 'art'),
    (dict(attr_icon='Vi'), 'conflict'), (dict(support_card_id='s_card-3-0123'), 'unsupported'),
])
def test_manual_stays_read_only_and_explains_which_condition_failed(rt, monkeypatch, bad, code):
    monkeypatch.setattr(rental, '_MANUAL_SECONDS', 10)
    gate = rt.prepare(board(), board(), board(tile(**bad)), manual=True)
    with pytest.raises(Blocked, match=rental._REASONS[code]):
        gate.choose()
    assert not rt.taps and not rt.scans
    assert any(row.get('state') == 'unverified' and row.get('evidence') == code for row in rt.events)
    assert sum(event['event'] == 'hif_rental_view' for event in rt.events) <= 3


@pytest.mark.parametrize('pending,code', [(None, 'page'), (board(), 'missing')])
def test_long_manual_pick_reports_progress_without_clicking_the_list(rt, pending, code):
    gate = rt.prepare(board(), board(), *([pending] * 60), board(tile()), board(tile()), manual=True)
    assert gate.choose()['support_card_id'] == TARGET
    notices = [e for e in rt.events if e.get('state') == 'waiting_for_return']
    assert len(notices) == 1 and notices[0]['evidence'] == code
    assert not rt.taps and not rt.scans


def test_repeated_observations_never_stitch_conflicting_levels(rt):
    gate = rt.prepare(board(), board(), board(tile(level=55)), board(tile(level=60)),
                      board(tile(level=59)), board(tile(level=60)), board(tile(level=60)), manual=True)
    assert gate.choose()['level'] == 60 and rt.sequence == 7
    assert not rt.taps and not rt.scans


def test_missing_rank_does_not_turn_an_identical_valid_level_into_a_different_card(rt):
    gate = rt.prepare(board(), board(), board(tile()), board(tile(breaks=None)), manual=True)
    assert gate.choose()['breaks'] == 4 and rt.sequence == 4 and not rt.taps


def test_wait_for_next_to_light_never_replaces_or_reconfirms_a_rental(rt, monkeypatch):
    gate = rt.prepare(board(), board(), board(tile()), manual=True)
    check = rt.modules['runtime.opening']._next_enabled
    monkeypatch.setattr(rt.modules['runtime.opening'], '_next_enabled',
                        lambda f, name: check(f, name) if rt.sequence >= 6 else None)
    assert gate.choose() == tile() and rt.sequence == 7
    assert any(row.get('evidence') == 'disabled' for row in rt.events)
    assert not rt.taps and rt.advance(gate) and rt.taps == [NEXT]


def test_manual_can_recover_weak_own_art_before_borrowed_card_is_confirmed(rt):
    weak = board(tile())
    weak['slots'][3]['margin'] = .025
    gate = rt.prepare(board(), board(), weak, weak, board(tile()), board(tile()), manual=True)
    assert gate.choose()['support_card_id'] == TARGET
    assert any(r.get('evidence') == 'own' and r['weak_slots'] == [4] for r in rt.events)
    assert rt.sequence == 6 and not rt.taps


def test_manual_does_not_advance_on_a_single_good_frame_after_a_card_change(rt):
    gate = rt.prepare(board(), board(), board(tile()), board(tile(OTHER)), board(tile(OTHER)), manual=True)
    assert gate.choose()['support_card_id'] == OTHER and rt.sequence == 5
    rt.refresh = board(tile())
    with pytest.raises(Blocked):
        rt.advance(gate)
    assert not rt.taps


def test_only_unambiguous_current_pixels_can_recover_card_art_and_level(monkeypatch):
    from agent.route import hif_rental_art as art
    from agent.route import hif_rental_level as digits

    image = object()
    paths = []

    def see(img, value, x, y):
        assert img is image and (x, y) == (483, 847) and value.get('level') is None
        paths.append('art')
        return tile(art_recovered=True, level=None, breaks=None, rect=[485, 849, 211, 118])

    def read(img, value, *, diagnostics):
        assert img is image and value['rect'] == [485, 849, 211, 118]
        assert value['label_rect'] == [483, 847, 211, 118]
        diagnostics['level_check'] = 'verified'
        paths.append('level')
        return value | {'level': 60, 'breaks': 4}

    monkeypatch.setattr(art, 'recover_tile', see)
    monkeypatch.setattr(digits, 'recover_level', read)
    result = rental.refine_tile(image, {'support_card_id': None}, 483, 847, CARDS)
    assert paths == ['art', 'level'] and result['level'] == 60 and result['breaks'] == 4
    assert result['art_recovered'] and result['level_recovered']
    other = tile(OTHER, score=.705, level=None)
    assert rental.refine_tile(image, other, 483, 847, CARDS) is other
    assert paths == ['art', 'level', 'art']


def test_readthrough_never_replaces_an_existing_level_with_a_requested_one(monkeypatch):
    from agent.route import hif_rental_level as digits

    monkeypatch.setattr(digits, 'recover_level', lambda img, obs, **kw: tile(level=60))
    unreadable = tile(level=57, breaks=2)
    recovered = rental.refine_tile(object(), unreadable, 483, 847, CARDS)
    assert recovered == unreadable
    assert not rental.RentalRequest('fixed', TARGET, 60, CARDS).accepts(recovered)


@pytest.mark.parametrize('same_id,rank,accepted', [(True, 4, True), (False, 4, False), (True, 3, False)])
def test_missing_level_can_reanchor_a_strong_but_offset_id(monkeypatch, same_id, rank, accepted):
    from agent.route import hif_rental_art as art
    from agent.route import hif_rental_level as digits

    old = tile(level=None, rect=[483, 855, 211, 118])
    fresh = tile(TARGET if same_id else OTHER, level=None, breaks=None, rect=[483, 859, 211, 118], art_recovered=True)
    monkeypatch.setattr(art, 'recover_tile', lambda *_: fresh)
    monkeypatch.setattr(digits, 'recover_level',
                        lambda _, t, **kw: dict(t, level=60, breaks=rank) if t['rect'][1] == 859 else None)
    result = rental.refine_tile(object(), old, 483, 847, CARDS)
    assert rental.RentalRequest('fixed', TARGET, 60, CARDS).accepts(result) is accepted
    assert old['level'] is None and old['rect'][1] == 855
    if accepted:
        assert result['rect'] == fresh['rect'] and result['level_recovered']
    else:
        assert result['level'] is None


def test_fixed_readback_missing_label_is_not_a_confirmed_substitution(rt):
    unknown = board(tile(level=None, breaks=None))
    gate = rt.prepare(board(), board(), unknown, unknown, board(tile()), board(tile()), minimum=60)
    assert gate.choose()['level'] == 60 and rt.sequence == 6
    assert rt.taps == [EMPTY] and rt.scans == 1
    assert rt.advance(gate) and rt.taps == [EMPTY, NEXT]


def test_two_strong_observations_fifty_seconds_apart_are_not_a_pair(rt, monkeypatch):
    missing = board(tile(level=None, breaks=None))
    gate = rt.prepare(board(), board(), board(tile()), *([missing] * 91), None,
                      board(tile()), missing, manual=True)
    monkeypatch.setattr(rental, '_MANUAL_SECONDS', 53)
    with pytest.raises(Blocked, match='等级未读清'):
        gate.choose()
    assert sum(e.get('evidence') == 'unstable' for e in rt.events) == 2
    assert rt.now < 55 and not rt.taps


@pytest.mark.parametrize('jump', ['time', 'sequence', 'screen', 'slow_reader'])
def test_confirmation_always_requires_an_adjacent_fresh_pair(rt, monkeypatch, jump):
    gate = rt.prepare(board(), board(), board(tile()), board(tile()), board(tile()), manual=True)
    original = rt.screen.shot

    def shot():
        if rt.sequence == 3:
            if jump == 'time':
                rt.now += 50.
            elif jump == 'sequence':
                rt.sequence += 1
            elif jump == 'screen':
                rt.frames.appendleft(None)
            elif jump == 'slow_reader':
                frame = original()
                rt.now += 3.01
                return frame
        return original()

    monkeypatch.setattr(rt.screen, 'shot', shot)
    assert gate.choose()['level'] == 60
    assert rt.sequence == (5 if jump == 'time' else 6) and not rt.taps


@pytest.mark.parametrize('manual', [True, False])
def test_complete_read_at_deadline_gets_exactly_one_fresh_recheck(rt, monkeypatch, manual):
    monkeypatch.setattr(rental, '_MANUAL_SECONDS' if manual else '_SETTLE_SECONDS', .20 if manual else .46)
    # The first read costs .04, less than the remaining budget. The next
    # observation arrives just after the deadline.
    gate = rt.prepare(board(), board(), board(tile()), board(tile()), manual=manual)
    assert gate.choose()['level'] == 60 and rt.sequence == 4
    assert rt.taps == ([] if manual else [EMPTY])
    assert rt.advance(gate) and rt.taps.count(NEXT) == 1


@pytest.mark.parametrize('second', [None, board(), board(tile(OTHER)), board(tile(level=59)),
                                    board(tile(level=None)), board(tile(score=.70))])
def test_deadline_does_not_let_a_late_pair_start(rt, monkeypatch, second):
    monkeypatch.setattr(rental, '_MANUAL_SECONDS', .20)
    gate = rt.prepare(board(), board(), board(tile()), second, board(tile()), board(tile()), manual=True)
    with pytest.raises(Blocked, match='手选等待'):
        gate.choose()
    assert rt.sequence == 4 and not rt.taps and len(rt.frames) == 2


def test_missing_label_cannot_inherit_an_unreadable_initial_rental(rt, monkeypatch):
    first = board(tile(level=None, breaks=None))
    monkeypatch.setattr(rental, '_MANUAL_SECONDS', 2)
    gate = rt.prepare(first, first, board(tile()), manual=True)
    with pytest.raises(Blocked, match='借位仍与开始手选前相同'):
        gate.choose()
    assert not rt.taps and not rt.scans


@pytest.mark.parametrize('which', ['original', 'dispatch'])
@pytest.mark.parametrize('slot', range(6))
def test_transient_level_dropout_before_dispatch_never_sends_early(rt, which, slot):
    good = board(tile())
    incomplete = board(tile())
    (incomplete['slots'] + [incomplete['rental']['tile']])[slot]['level'] = None
    gate = rt.prepare(good, good, incomplete if which == 'original' else good, good)
    gate.choose()
    if which == 'dispatch':
        rt.refresh = incomplete
    assert rt.advance(gate) is False
    assert not rt.taps and gate.final is None and not gate.sent
    assert any(e.get('state') == 'rechecking' for e in rt.events)
    rt.refresh = good
    assert rt.advance(gate) and not rt.advance(gate)
    assert gate.final == good and rt.taps == [NEXT]


@pytest.mark.parametrize('reason', ['missing', 'slow', 'level', 'id', 'rank', 'attribute', 'conflict', 'own'])
def test_pending_next_is_bounded_and_never_applies_to_a_changed_or_invalid_label(rt, reason):
    incomplete = board(tile(level=None))
    gate = rt.prepare(board(tile()), board(tile()), incomplete)
    gate.choose()
    assert not rt.advance(gate)
    if reason == 'slow':
        rt.now += 9
        rt.frames.append(board(tile()))
    elif reason == 'missing':
        assert not rt.advance(gate) and not rt.advance(gate)
    elif reason == 'own':
        bad = board(tile())
        bad['slots'][2]['level'] = 55
        rt.frames.append(bad)
    else:
        bad = dict(level=tile(level=59), id=tile(OTHER, level=None), rank=tile(level=None, breaks=3),
                   attribute=tile(attr_icon='Vi', level=None), conflict=tile(level=None, level_conflict=True))[reason]
        rt.frames.append(board(bad))
    with pytest.raises(Blocked):
        rt.advance(gate)
    assert not rt.taps and gate.final is None


def test_unknown_dispatch_outcome_is_not_retried(rt):
    gate = rt.prepare(board(tile()))
    gate.choose()

    def missing_receipt():
        rt.device.tap(*NEXT)
        raise RuntimeError('unknown')

    with pytest.raises(RuntimeError, match='unknown'):
        gate.advance(rt, rt.shot(), rt.enabled(None, None), missing_receipt)
    assert not gate.sent and not rt.advance(gate) and rt.taps == [NEXT]


def test_diagnostics_log_only_known_codes_shape_and_bounded_numbers(rt):
    private = 'private player comment'
    bad = tile(level=None, level_check='outline_uncertain', rect=[481, 845, 211, 118], player=private)
    malicious = tile(level=None, level_check=private, rect=[private, 845, 211, 118], breaks=123456)
    gate = rt.prepare(board(), board(), board(bad), board(malicious), board(tile()), board(tile()), manual=True)
    gate.choose()
    entries = [e for e in rt.events if e.get('evidence') == 'level']
    assert entries[0]['level_check'] == 'outline_uncertain' and entries[0]['rect'] == entries[0]['raw_rect']
    assert entries[0]['raw_breaks'] == 4
    assert set(entries[1]).isdisjoint(('level_check', 'rect', 'raw_rect', 'breaks', 'raw_breaks'))
    assert private not in str(rt.events)


def test_visible_contradiction_cannot_be_bypassed_by_moving_the_art_box(monkeypatch):
    from agent.route import hif_rental_art as art
    from agent.route import hif_rental_level as digits

    def disagreement(image, card, *, diagnostics):
        diagnostics.update(conflict=True, level_check='shape_conflict')

    monkeypatch.setattr(art, 'recover_tile', forbid)
    monkeypatch.setattr(digits, 'recover_level', disagreement)
    result = rental.refine_tile(object(), tile(level=None), 483, 847, CARDS)
    assert result['level_conflict'] and result['level'] is None
    assert rental._reading_issue(result, CARDS) == 'level_conflict'


def test_moving_offer_never_receives_grid_coordinates(monkeypatch):
    from agent.route import hif_rental_level as digits

    def read(img, card, *, diagnostics):
        assert 'label_rect' not in card
        return dict(card, level=59)

    monkeypatch.setattr(digits, 'recover_level', read)
    result = rental.refine_tile(object(), tile(level=None), 44, 713, CARDS)
    assert result['level'] == 59 and not rental.RentalRequest('fixed', TARGET, 60, CARDS).accepts(result)


@pytest.mark.parametrize('owned,level,source,ok', [
    (True, 40, 'own_outline_ocr', True), (True, 39, 'own_outline_ocr', True),
    (True, 41, 'own_outline_ocr', False), (True, 40, 'outline_ocr', False),
    (False, 40, 'own_outline_ocr', False), (False, 60, 'own_outline_ocr', False),
])
@pytest.mark.parametrize('prior', [None, 0])
def test_only_a_verified_owned_label_legal_at_every_rank_can_leave_badges_unknown(
        monkeypatch, owned, level, source, ok, prior):
    from agent.route import hif_rental_level as digits

    def read(img, card, *, diagnostics, allow_unread_breaks=False):
        assert allow_unread_breaks is owned and 'level_limit' not in card
        diagnostics['level_check'] = source
        return dict(card, level=level, breaks=None)

    monkeypatch.setattr(digits, 'recover_level', read)
    result = rental.refine_tile(object(), tile(level=None, breaks=prior), 256 if owned else 483, 847,
                                CARDS, own=owned)
    assert result['level'] == (level if ok else None) and result['breaks'] == (None if ok else prior)


@pytest.mark.parametrize('loan,expected', [
    (None, 'missing'), (tile(score=.50), 'art'), (tile(OTHER), 'mismatch'),
    (tile(level=59), 'mismatch'), (tile(level=None, level_check='breaks_uncertain'), 'level'),
    (tile(level=None, level_conflict=True), 'level_conflict'), (tile(attr_icon='Vi'), 'conflict'),
])
def test_preview_describes_missing_or_mismatching_sixth_slot_without_specific_names(rt, monkeypatch, loan, expected):
    rt.modules['vision.support_screens'] = NS(read_support_formation=forbid)
    stub_services(monkeypatch, {'vision.support_screens': rt.modules['vision.support_screens']})
    monkeypatch.setattr(rental, '_refine_board', lambda f, observed, cards: observed)
    current = board(loan)
    current['name'] = 'PRIVATE'
    event = rental.preview_support(NS(board=current), rental.RentalRequest('fixed', TARGET, 60, CARDS))
    assert event['evidence'] == expected and rental._REASONS[expected] in event['message']
    assert 'PRIVATE' not in str(event)
    if expected == 'level':
        assert '突破标记不清' in event['message']
    assert not rt.taps and not rt.scans and not rt.sequence and not rt.events
