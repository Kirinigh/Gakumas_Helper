"""Offline handoff contract. The small trace is synthetic, not live evidence."""
from __future__ import annotations

import sys
import json
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.route.chinai77_policy import resource_root
from agent.live_decision.high_score import chinai77_handoff as handoff

_BOTTLE = 'pdrink_01-3-012'
_EFFECT = 'e_effect-exam_card_move-p_card_search-deck_grave-hand-select-1_1'
_FACES = (
    ('00-men-2_012', 1), ('01-act-1_069', 1), ('01-act-2_001', 0), ('01-act-2_108', 1),
    ('01-act-3_184', 1), ('01-ido-3_150', 1), ('01-men-1_034', 1), ('01-men-2_011', 0),
)
_CUSTOM = 'p_card_custom-wrapper-p_card-01-act-2_108-b-01'
_POOL = dict(order=[2, 3, 1], counts=[5, 2, 2])


def _case():
    # Fixed rule-77 control. The two GE menus are deliberately permuted.
    # Both hits must be resolved by instance, including the customized D.
    deck = [dict(produce_card_id='p_card-' + card, current_upgrade_count=u, customizes=[])
            for card, u in _FACES]
    deck[3]['customizes'] = [dict(id=_CUSTOM, customize_count=2)]
    doc = dict(schema='gkms.hif_loadout.v1', idol_card_id='i_card-kcna-3-014', produce_id='produce-008',
               round='final', parameters={'1': 1000, '2': 1800, '3': 1200}, starting_stamina=46,
               max_stamina=46, deck_cards=deck, include_produce_default=False, drink_ids=[_BOTTLE] * 2,
               produce_item_ids=[], support_cards=[], main_item_enchant_ids=[], memory_ability_ids=[],
               lesson_start_enchant_ids=[], research_card_ids=[])
    ids = list('ABCDEFGH')
    faces = {uid: dict(id='p_card-' + card, u=u) for uid, (card, u) in zip(ids, _FACES, strict=True)}
    faces['D']['c'] = [[_CUSTOM, 2]]
    observations, frames = [], []
    for i, (hand, pile, slots) in enumerate([('GFH', 'DABCE', [0, 2]), ('GFHD', 'ABCE', [0]), ('GFHDB', 'ACE', [])]):
        zones = dict(hand=list(hand), deck=list(pile), grave=[], lost=[], hold=[])
        frames.append(dict(id=f'frame{i}', observed=sorted(handoff._OBSERVED), zones=zones,
                           hand_slots=list(range(len(hand))), drink_slots=slots))
        exam = dict(produce='produce-008', step='AUDITION_FINAL', plan=2, idol=doc['idol_card_id'],
                    types=[2] + [None] * 11, permil=[3240, 5340, 3840], turn=1, limit=12)
        legal = [['play', j] for j in range(len(hand))] + [['drink', j] for j in range(len(slots))] + [['end']]
        observations.append(dict(v='uiobs.v2', exam=exam, legal=legal, drinks=[_BOTTLE] * len(slots),
                                 num=dict(score=0, stamina=46 - i * 2, max_stamina=46, block=0, playable=1, plays=0),
                                 stance=[None, 0], status=[['stamina_consumption_add', 1, i + 1]] if i else [],
                                 costs=[['p_card_search-deck_all', 0, 2]] * i, timers=[], pcount=[], ench=[],
                                 **{k: [deepcopy(faces[uid]) for uid in group] for k, group in zones.items()}))
    proof = dict(rules=77, order_source='test_fixture', order_verified=True, instances=ids,
                 placed=[False] * 8, resources_verified=True, settled=True, frames=frames, actions=[])
    binding = dict(run='local', stage='r2', attempt='one', profile='hif',
                   receipts=[['owner', 1], ['owner', 3]], handoff=proof)
    req = dict(mode='verify', initial=observations[0], loadout=doc, pool=deepcopy(_POOL), events=[], binding=binding)
    selections = {}
    for i, (menu, uid, slot) in enumerate([('ABCED', 'D', 2), ('AEBC', 'B', 0)]):
        job = 2 * i + 1
        proof['actions'].append(dict(owner='owner', job_id=job, kind='drink', drink_id=_BOTTLE,
                                     source_slot=slot, frame_id=f'frame{i}'))
        actions = [['drink', 1 - i], ['select', [menu.index(uid)]]]
        req['events'].append(dict(actions=actions, after=observations[i + 1]))
        receipt = dict(owner='owner', job_id=job + 1, frame_id=f'choice{i}', effect=_EFFECT, slots=[(i, uid)])
        selections[i] = [dict(receipt=receipt, engine_instances=list(menu))]
    # Stand-in for a verified tracker result. These tests do not run a seed scan.
    result = dict(status='verified', scope='wire_replay', public_gauge_repaired=False,
                  binding=deepcopy(binding), candidate=dict(seed=1, burn=33),
                  trace=[dict(turn=1, step=i, verified=i == 2, candidates=1 if i == 2 else None) for i in range(3)])
    return req, result, selections


@pytest.fixture
def native():
    if not (resource_root() / 'solver77' / 'SHA256SUMS').is_file():
        pytest.skip('requires the reviewed local rule-77 resource')


def test_isolated_rule77_reopens_and_translates_both_drinks(native):
    request, result, selections = _case()
    saved = deepcopy((request, result, selections))
    before = set(sys.modules)
    assert handoff.hif_pool(request['loadout']) == _POOL
    answer = handoff.assess_handoff(request, result, selections=selections)
    assert answer == dict(eligible=True, reason='eligible', compared=True, difference=None, steps=2, missing=[])
    assert (request, result, selections) == saved
    assert not any(module.split('.')[0] in ('GakumasCLI', 'uinet') for module in set(sys.modules) - before)


def test_shared_quota_uses_the_declared_idol(native):
    request, _, _ = _case()
    request['loadout']['idol_card_id'] = 'i_card-amao-1-000'
    # The final uses criteria 1960/1089/1307 for this idol.
    assert handoff.hif_pool(request['loadout']) == dict(order=[1, 3, 2], counts=[5, 2, 2])


def test_numeric_controls_do_not_authorize_handoff(native):
    request, result, _ = _case()
    del request['binding']['handoff']
    result['binding'] = deepcopy(request['binding'])
    selections = {'0': [dict(candidate_numbers=[4, 2, 3, 5, 1], picked_numbers=[4])],
                  '1': [dict(candidate_numbers=[2, 3, 5, 1], picked_numbers=[2])]}
    for obs in [request['initial'], *(e['after'] for e in request['events'])]:
        del obs['stance']
    answer = handoff.assess_handoff(request, result, selections=selections)
    assert answer['compared'] and answer['steps'] == 2 and not answer['eligible']
    assert answer['reason'] == 'missing_evidence'
    assert {'instances', 'choice_receipt', 'stance', 'resources_verified', 'order_verified'} <= set(answer['missing'])


def test_rule77_stops_at_first_wrong_status(native):
    request, result, selections = _case()
    request['events'][1]['after']['status'][0][2] -= 1
    answer = handoff.assess_handoff(request, result, selections=selections)
    assert answer == dict(eligible=False, reason='replay_mismatch', compared=True, difference='status',
                          steps=1, missing=[])


@pytest.mark.parametrize(('path', 'value', 'reason'), [
    ('request.mode', 'observe', 'observation_only'),
    ('request.binding.profile', 'tower', 'not_hif'),
    ('request.binding.attempt', '', 'attempt'),
    ('request.pending', True, 'pending'),
    ('request.events.0.after.select', {}, 'pending'),
    ('request.events.1.after', dict(result_score=20), 'already_closed'),
    ('request.events.0.after.exam.types.0', 3, 'schedule'),
    ('request.loadout.idol_card_id', 'i_card-amao-1-000', 'not_chinai'),
    ('request.initial.exam.idol', 'i_card-amao-1-000', 'not_chinai'),
    ('request.loadout.round', 'mid1', 'stage'),
    ('result.binding.attempt', 'two', 'binding'),
    ('result.binding.handoff.placed.0', 0, 'binding'),
    ('result.binding.receipts.0.1', True, 'binding'),
    ('result.status', 'ambiguous', 'not_verified'),
    ('result.status', 'state_only', 'not_verified'),
    ('result.status', 'closed', 'already_closed'),
    ('result.scope', 'public', 'not_verified'),
    ('result.public_gauge_repaired', True, 'public_gauge'),
    ('result.receipt_issue', 'stale', 'tracker_difference'),
    ('result.trace.1.step', 2, 'trace_binding'),
    ('result.trace.1.turn', 2, 'trace_binding'),
    ('result.trace.1.public_state', dict(piles_match=False), 'public_state'),
    ('result.trace.2.candidates', 2, 'not_unique'),
    ('result.trace.2.candidates', True, 'not_unique'),
    ('result.trace.2.verified', False, 'not_unique'),
    ('result.candidate.seed', -1, 'candidate'),
    ('result.candidate.burn', None, 'candidate'),
])
def test_preflight_never_opens_77_on_an_unverified_attempt(monkeypatch, path, value, reason):
    request, result, choices = _case()
    target = dict(request=request, result=result)
    *prefix, field = [int(k) if k.isdigit() else k for k in path.split('.')]
    for key in prefix:
        target = target[key]
    target[field] = value
    monkeypatch.setattr(handoff, '_isolated', lambda _: pytest.fail('must not start 77'))
    response = handoff.assess_handoff(request, result, selections=choices)
    assert response == dict(eligible=False, reason=reason, steps=0, compared=False, difference=None, missing=[])


def test_receipts_and_measured_prefix_must_cover_each_step():
    request, result, choices = _case()
    result['binding'] = request['binding']
    receipts = request['binding']['receipts']
    receipts[1] = receipts[0]
    assert handoff.assess_handoff(request, result)['reason'] == 'duplicate_receipt'
    receipts[1] = ['unrelated', 3]
    assert handoff.assess_handoff(request, result)['reason'] == 'receipt_owner'
    request['binding']['handoff']['settled'] = False
    assert handoff.assess_handoff(request, result)['reason'] == 'pending'
    request['binding']['handoff']['settled'] = True
    receipts.pop()
    assert handoff.assess_handoff(request, result)['reason'] == 'receipt_count'
    receipts.append(['owner', 3])
    choices['0'] = choices[0]
    assert handoff.assess_handoff(request, result, selections=choices)['reason'] == 'selection_step'
    del request['pool']
    assert handoff.assess_handoff(request, result)['reason'] == 'missing_pool'
    request['initial']['exam']['types'][0] = None
    assert handoff.assess_handoff(request, result)['reason'] == 'schedule'


def test_process_is_busy_or_times_out_without_exposing_inputs(monkeypatch, tmp_path):
    req, result, choices = _case()
    with handoff._BUSY:
        assert handoff.assess_handoff(req, result, selections=choices)['reason'] == 'rule77_busy'
    monkeypatch.setattr('agent.route.chinai77_policy.verify_solver', lambda root: root)
    (tmp_path / 'solver77').mkdir()
    monkeypatch.setattr('agent.route.chinai77_policy.resource_root', lambda: tmp_path)
    calls = []

    def timeout(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.TimeoutExpired(command, 30, output=b'private_data')

    monkeypatch.setattr(handoff.subprocess, 'run', timeout)
    answer = handoff.assess_handoff(req, result, selections=choices)
    assert answer == dict(eligible=False, reason='rule77_timeout', steps=0,
                          compared=False, difference=None, missing=[])
    assert len(calls) == 1 and not handoff._BUSY.locked()
    command, options = calls[0]
    assert {'-I', '-B', '-S'} <= set(command) and 'candidate' not in str(command)
    assert json.loads(options['input'])['candidate'] == result['candidate']
    assert set(options['env']) <= {'SystemRoot', 'WINDIR'}
    assert not options['creationflags'] & getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)


def test_absent_resource_remains_distinct_from_a_timeout(monkeypatch, tmp_path):
    request, result, choices = _case()
    monkeypatch.setattr('agent.route.chinai77_policy.resource_root', lambda: tmp_path)
    monkeypatch.setattr(handoff.subprocess, 'run', lambda *a, **k: pytest.fail('requires verified resources'))
    assert handoff.assess_handoff(request, result, selections=choices)['reason'] == 'rule77_unavailable'
    assert not handoff._BUSY.locked()


def _host(request):
    return handoff._Evidence(request, [False] * 8)


def test_order_placement_and_physical_receipts():
    request, _, _ = _case()
    proof = request['binding']['handoff']
    proof['order_verified'] = False
    proof['resources_verified'] = None
    proof['settled'] = False
    proof['order_source'] = 'UNKNOWN'
    del request['loadout']['memory_ability_ids']
    evidence = _host(request)
    assert {'order_verified', 'resources_verified', 'settled', 'order_source', 'memory_ability_ids'} <= evidence.missing
    evidence.action(0, ['drink', 1], request['initial'])
    with pytest.raises(ValueError, match='source_slot'):
        evidence.action(0, ['drink', 0], request['initial'])
    proof['actions'][0].update(kind='play', source_slot=0, instance_id='F')
    with pytest.raises(ValueError, match='played_instance'):
        evidence.action(0, ['play', 0], request['initial'])
    proof['actions'][0].update(kind='end')
    with pytest.raises(ValueError, match='end_target'):
        evidence.action(0, ['end'], request['initial'])
    proof['placed'][0] = True
    with pytest.raises(ValueError, match='fixed_cards'):
        _host(request)


def test_outstanding_proof_is_not_a_physical_contradiction():
    request, _, _ = _case()
    proof = request['binding']['handoff']
    proof['placed'][3] = None
    proof['order_source'] = 'exam_zones'
    request['loadout']['support_cards'] = [dict(support_card_id='unread')]
    del request['loadout']['deck_cards'][0]['customizes']
    assert _host(request).missing == {'placed', 'order_source', 'support_permils', 'customizes'}


def test_observation_requires_actual_coverage_and_limited_trigger_counts(monkeypatch):
    monkeypatch.setitem(sys.modules, 'uinet', SimpleNamespace(uiobs=SimpleNamespace(card_spec=lambda c: c)))
    request, _, _ = _case()
    obs = request['initial']
    proof = request['binding']['handoff']
    frame = proof['frames'][0]
    frame['observed'] = ['turn', 'permil', 'hand', 'drinks']
    deck = {}
    for zone, names in frame['zones'].items():
        deck[zone] = [dict(card, number=proof['instances'].index(uid) + 1, temporary_upgrade_count=0,
                           support_upgrade_ids=[]) for uid, card in zip(names, obs[zone], strict=True)]
    deck['hand'][0]['support_upgrade_ids'] = ['support']
    trigger = dict(enchant_id='once', limit_count=1, spent_total=0, limit_count_in_turn=-1,
                   spent_in_turn=0, phase_count=1)
    session = SimpleNamespace(deck=SimpleNamespace(**deck), state=SimpleNamespace(trigger_effect_states=[trigger]))
    host = _host(request)
    host.frame(0, session, obs)
    assert {'observed.num', 'observed.status', 'observed.deck', 'observed.legal',
            'modifiers', 'triggers'} <= host.missing
    frame.update(observed=sorted(handoff._OBSERVED), triggers=[['once', 1, 0, -1, 0, 1]],
                 modifiers={'G': dict(tmp=0, supports=['support'])})
    host = _host(request)
    host.frame(0, session, obs)
    assert not host.missing
    trigger['spent_total'] += 1
    with pytest.raises(ValueError, match='triggers'):
        host.frame(0, session, obs)
    frame['modifiers']['G']['supports'] = ['other']
    with pytest.raises(ValueError, match='modifiers'):
        host.frame(0, session, obs)


@pytest.mark.parametrize(('key', 'value', 'reason'), [
    ('owner', 'other', 'choice_receipt'), ('job_id', 3, 'duplicate_receipt'),
    ('frame_id', 'frame1', 'choice_receipt'), ('effect', 'other', 'choice_receipt'),
    ('slots', [(0, 'A')], 'choice_binding'), ('slots', [(True, 'D')], 'choice_slots'),
])
def test_selection_requires_the_bound_instance_and_a_fresh_receipt(key, value, reason):
    request, _, choices = _case()
    host = _host(request)
    row = choices[0][0]
    row['receipt'][key] = value
    menu = dict(candidate_numbers=[4, 2, 3, 5, 1], pick_min=1, pick_max=1, effect_id=_EFFECT)
    with pytest.raises(ValueError, match=reason):
        handoff._selection(menu, host, row, ['select', [4]], 'owner')


def test_generated_cards_are_bound_only_if_unique(monkeypatch):
    monkeypatch.setitem(sys.modules, 'uinet', SimpleNamespace(uiobs=SimpleNamespace(card_spec=lambda c: c)))
    request, _, _ = _case()
    one = dict(id='generated', u=0, number='G1', temporary_upgrade_count=0, support_upgrade_ids=[])
    two = dict(one, number='G2')
    host = _host(request)
    host._zone('grave', [one], ['new'], [one], {})
    assert host.names['G1'] == 'new'
    with pytest.raises(ValueError, match='zone_instances'):
        host._zone('hand', [one], ['different'], [one], {})
    host = _host(request)
    host._zone('deck', [one, two], ['a', 'b'], [one, two], {})
    assert 'generated_instances' in host.missing and 'G1' not in host.names and 'G2' not in host.names


def _double_play():
    # A good-condition drink enables the repeat-effect card. The next
    # card presents two separate forced-play menus under the same effect.
    req, result, _ = _case()
    doc = req['loadout']
    drink = 'pdrink_01-1-002'
    doc['drink_ids'] = [drink]
    doc['deck_cards'][6]['produce_card_id'] = 'p_card-01-men-3_006'
    doc['deck_cards'][7].update(produce_card_id='p_card-01-ido-3_191', current_upgrade_count=1)
    faces = {uid: dict(id=c['produce_card_id'], u=c['current_upgrade_count'])
             for uid, c in zip('ABCDEFGH', doc['deck_cards'], strict=True)}
    faces['D']['c'] = [[_CUSTOM, 2]]
    binding = req['binding']
    proof = binding['handoff']
    proof['placed'][7] = True
    proof['frames'] = []
    proof['actions'] = []
    binding['receipts'] = [['owner', 1], ['owner', 2], ['owner', 3]]
    moves = [[['drink', 0]], [['play', 1]], [['play', 0], ['select', [4]], ['select', [2]]]]
    req['events'] = []
    for i, (hand, pile, lost, buff, plays, score, legal) in enumerate([
        ('HGF', 'DABCE', '', 0, 0, 0, [0, 2]), ('HGF', 'DABCE', '', 3, 0, 0, [0, 1, 2]),
        ('HF', 'DABCE', 'G', 2, 1, 0, [0, 1]), ('F', 'ACE', 'DBHG', 22, 4, 260, [0]),
    ]):
        zones = dict(hand=list(hand), deck=list(pile), lost=list(lost), grave=[], hold=[])
        proof['frames'].append(dict(id=f'f{i}', observed=sorted(handoff._OBSERVED), zones=zones,
                                    hand_slots=list(range(len(hand))), drink_slots=[] if i else [0]))
        obs = dict(req['initial'], drinks=[] if i else [drink],
                   num=dict(score=score, stamina=46, max_stamina=46, block=8 if plays else 0,
                            playable=2 if score else 1, plays=plays),
                   legal=[['play', j] for j in legal] + ([] if i else [['drink', 0]]) + [['end']],
                   status=[['parameter_buff', buff, buff]] if buff else [],
                   pcount=[['p_card_search-n-r-sr-ssr-playing', 1, 1, -1]] if i == 2 else [])
        obs.update({k: [faces[x] for x in group] for k, group in zones.items()})
        if i:
            req['events'].append(dict(actions=moves[i - 1], after=obs))
        else:
            req['initial'] = obs
        if i < len(moves):
            kind, slot = moves[i][0]
            target = dict(instance_id=hand[slot]) if i else dict(drink_id=drink)
            proof['actions'].append(dict(owner='owner', job_id=i + 1, frame_id=f'f{i}', kind=kind,
                                         source_slot=slot, **target))
    result['binding'] = deepcopy(binding)
    result['trace'] = [dict(turn=1, step=i, verified=i == 3, candidates=1 if i == 3 else None) for i in range(4)]
    effect = 'e_effect-exam_force_play_card_search-p_card_search-deck_grave-select-1_1'
    rows = [dict(engine_instances=list('ACBED'),
                 receipt=dict(effect=effect, owner='owner', job_id=i + 4, frame_id=f'm{i}', slots=[[i, uid]]))
            for i, uid in enumerate('DB')]
    return req, result, {2: rows}


@pytest.mark.parametrize('complete', [True, False])
def test_rule77_consumes_each_prompt_of_one_move(native, complete):
    request, result, selections = _double_play()
    if not complete:
        # Even if BOTH the wire and evidence omit a menu, the independent
        # replay must detect an implicit pick instead of accepting the default.
        request['events'][2]['actions'].pop()
        selections[2].pop()
    answer = handoff.assess_handoff(request, result, selections=selections)
    assert answer['eligible'] is complete
    assert answer['steps'] == (3 if complete else 2)
    assert answer['difference'] == (None if complete else 'selection_not_replayed')
    assert answer['missing'] == ([] if complete else ['choice_receipt'])
