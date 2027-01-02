"""Ordinary tower policy. These tests never start a UI host or sample a challenge."""

import json
from copy import deepcopy
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import pytest
from native_floor import make_floor, synthetic_receipt

from agent.live_decision.high_score import policy_factory as factory
from agent.live_decision.high_score import tower_gakumas_engine as ge
from agent.live_decision.idol_road_native import native_v2
from agent.live_decision.high_score.contracts import PlanType, ActionKind, DeckKnowledge
from agent.live_decision.high_score.decision_box import open_native_decision_box


@pytest.fixture(scope='module')
def floor():
    session, box, hud = make_floor(1, None, layer=27, drinks=((0, '14'), (2, '14'), (3, '22')))
    from agent.production.bench_bridge.tower import layer_exam

    stage = layer_exam('tower_001-jsna', 27, 'exam_review')
    form = SimpleNamespace(
        idol=SimpleNamespace(plan=PlanType.LOGIC, idol_card_id='i_card-jsna-3-017'),
        overview=SimpleNamespace(layer=27, turns=18, multiplier_permils=session.multipliers))
    return session.rules, box.request, form, stage, replace(hud, available_drinks=(2, 3))


@pytest.fixture
def game(floor, monkeypatch):
    rules, opening, form, stage, hud = floor
    box, session = open_native_decision_box(
        'gakumas-engine', rules, opening, form, [1], item_uses=dict.fromkeys(opening.state.items),
        statuses={}, rust_stage=stage)
    calls = Mock(return_value=[dict(action=0, worlds=8, rollouts=31)])
    monkeypatch.setattr(ge.worker, 'events', calls)
    monkeypatch.setattr(ge.worker, 'request', lambda *_a, **_k: pytest.fail('seeded route'))
    return box, session, hud, calls


def test_public_native_is_tower_only_and_leaves_other_providers_intact():
    new = factory.build_battle_policy('gakumas-engine', backend='native')
    assert new == factory.NativePolicy(None, 2, ge.open_search)
    assert factory.supports_native_policy('gakumas-engine')
    for name in ('gakumas-engine', 'rust-gnrpa'):
        assert not factory.supports_native_policy(name, cultivation=True)
        assert not factory.uses_hif_transaction(name)
        with pytest.raises(ValueError, match='unknown_native_profile'):
            factory.build_battle_policy(name, backend='native', exam={'produce': 'produce-008'})
    for backend in ('python', 'hif', 'screen', 'maa'):
        with pytest.raises(ValueError):
            factory.build_battle_policy('gakumas-engine', backend=backend)
    assert not factory.supports_native_policy('recorded')
    assert factory.build_battle_policy('rust-gnrpa', backend='native').open_search is not ge.open_search
    for name, version in (('uinet-1.1', 1), ('uinet-2.1', 2)):
        model = object()
        assert factory.supports_native_policy(name, cultivation=True)
        assert factory.build_battle_policy(name, backend='native', model=model) == factory.NativePolicy(model, version)
    assert callable(factory.build_battle_policy('recommended', backend='maa', card_info=None))


@pytest.mark.parametrize(('code', 'kind', 'slot'), [
    (0, ActionKind.PLAY_CARD, 0), (1, ActionKind.PLAY_CARD, 1),
    (-3, ActionKind.USE_DRINK, 2), (-4, ActionKind.USE_DRINK, 3), (-1, ActionKind.END_TURN, None),
])
def test_public_choice_binds_original_slot_and_instance_without_advancing(game, code, kind, slot):
    box, session, hud, events = game
    events.return_value = [dict(action=code, worlds=8, rollouts=123)]
    before = session.native.export_json()
    legal = session.legal_actions(box.request, hud)
    picked = box.choose(box.request, legal)
    assert (picked.kind, picked.source_slot) == (kind, slot)
    assert picked in legal and box.pending_action == picked
    assert session.native.export_json() == before
    if kind is ActionKind.PLAY_CARD:
        assert picked.card_instance_id == f'formation:{slot}'
    events.assert_called_once()
    assert events.call_args.kwargs['timeout'] > .8
    payload, = events.call_args.args
    assert set(payload) == {'command', 'snapshot', 'stage', 'legal', 'worlds', 'budget_ms'}
    assert (payload['command'], payload['budget_ms'], payload['worlds']) == ('public', 800, 8)
    assert payload['legal'] == [0, 1, 2, -3, -4, -1]
    stage = payload['stage']
    assert stage['gimmick'] == session.rules.stage.identity
    assert stage['order'] == [3, 1, 2] and stage['counts'] == [7, 4, 4]
    assert stage['objective'] == dict(rivals=[983534, 702810, 422086, 211543, 211543],
                                      lost_ssr_max=5, debuffs_min=None)
    snap = payload['snapshot']
    assert snap['planType'] == 'ProducePlanType_Plan2'
    assert snap['idolCardId'] == 'i_card-jsna-3-017'
    assert snap['turnTargets'] == ['vocal'] and snap['playedGuids'] == []
    assert snap['gimmickIds'] == [stage['gimmick']]
    assert [r['guid'] for r in snap['hand']] == session.native.zone('hand')
    assert snap['hand'][0]['id'] == snap['hand'][1]['id']
    assert [d['id'] for d in snap['drinks']] == session.native.drinks
    assert [d['canUse'] for d in snap['drinks']] == [False, True, True]
    assert [(row['id'], row['fireCount']) for row in snap['items']] == [
        tuple(i) for i in json.loads(before)['items']]
    assert snap['statusEffectsCaptured'] is True
    assert any(effect.get('fromItem') and effect['triggerId'] for effect in snap['statusEffects'])
    assert any(e['type'] == 'PlayCountBuff' and e['uses'] == 1 and e['searchId'] == 'p_card_search-playing'
               for e in snap['statusEffects'])
    with pytest.raises(ValueError, match='previous_step_not_confirmed'):
        box.choose(box.request, legal)
    events.assert_called_once()


def test_only_the_forced_action_needs_no_search(game):
    box, session, hud, events = game
    legal = session.legal_actions(box.request, replace(hud, playable=(), available_drinks=()))
    assert box.choose(box.request, legal).kind is ActionKind.END_TURN
    events.assert_not_called()


def test_next_search_reads_actual_committed_transition_and_result(game):
    box, session, hud, events = game
    events.return_value = [dict(action=-1, worlds=8, rollouts=40)]
    next_hud, _ = synthetic_receipt(session, box, hud)
    assert next_hud and box.pending_action is None
    action = box.choose(box.request, session.legal_actions(box.request, next_hud))
    assert events.call_count == 2
    first, second = [call.args[0]['snapshot'] for call in events.call_args_list]
    assert first['currentTurn'] == 1 and second['currentTurn'] == 2
    assert second['turnTargets'] == ['vocal', next_hud.attribute]
    assert second['score'] == next_hud.score and second['stamina'] == next_hud.stamina
    assert [row['guid'] for row in second['hand']] == session.native.zone('hand')
    box.finish_on_observed_result(box.request.state, action, 93241)
    assert box.final_score == 93241


def test_restored_session_uses_only_observed_same_exam(game, floor):
    box, session, hud, events = game
    rules, _, form, stage, _ = floor
    saved = session.committed_position(box.request)
    resumed, fresh = open_native_decision_box(
        'gakumas-engine', rules, None, form, [], item_uses={}, statuses={}, rust_stage=stage,
        resumed=(saved, replace(hud, frame_id='restore')))
    action = resumed.choose(resumed.request, fresh.legal_actions(resumed.request, hud))
    assert resumed.request.snapshot_id == 'restore' and action.source_slot == 0
    assert events.call_args.args[0]['snapshot']['turnTargets'] == ['vocal']


def _public(game, raw, *, types=None, edit=None):
    box, session, hud, events = game
    session.legal_actions(box.request, hud)
    obs = native_v2(session.rules.uiobs, raw, session.exam, tuple(session.actions),
                    customize_ids=lambda cid, grade: session.rules.master.card(cid, grade)['produceCardCustomizeIds'])
    obs['exam']['types'] = types if types is not None else [1]
    if edit:
        edit(obs)
    source = SimpleNamespace(export_json=lambda: json.dumps(raw), legal_actions=session.native.legal_actions)
    session.search(source, obs)
    return events.call_args.args[0]


def test_data_independent_of_hidden_order_rng_and_future_attributes(game):
    raw = json.loads(game[1].native.export_json())
    first = _public(game, raw)
    raw['zones']['deck'].reverse()
    raw.update(rng=4294967257, npcs=[[[88, 99], 1]], setup='leak', seed='leak')
    raw['turn_types'][1:] = [2, 3] * 8 + [2]
    raw['cards'][0]['fixed_order'] = 31
    raw['cards'][0]['stamina_specify'] = [{'_intValue': 88}]
    second = _public(game, raw, types=raw['turn_types'])
    assert second == first
    deck = second['snapshot']['deck']
    assert [c['guid'] for c in deck] == sorted(c['guid'] for c in deck)
    text = json.dumps(second)
    for field in ('"randomState"', '"rng"', '"seed"', '"setup"', 'leak', '"knownDraws"', '"fixedDeckOrder"'):
        assert field not in text


def test_additional_turn_and_missing_historical_attributes(game):
    raw = json.loads(game[1].native.export_json())
    raw.update(current_turn=19, extra_turn=1, remain_turn=1, turn_types=[3] * 19)
    snapshot = _public(game, raw, types=[0, None, ''] + [2] * 15 + [3])['snapshot']
    assert snapshot['turnTargets'] == [''] * 3 + ['dance'] * 15 + ['visual']
    assert snapshot['currentTurn'] == snapshot['limitTurn'] == 19


def test_distinct_customizations_and_dynamic_growth_survive_per_instance(game):
    raw = json.loads(game[1].native.export_json())
    master = game[1].rules.master
    cid = 'p_card-00-act-2_009'
    branch = master.card(cid, 1)['produceCardCustomizeIds'][0]
    first, second, _ = [raw['cards'][index] for index in raw['zones']['hand']]
    first.update(card_id=cid, base_upgrade=1, custom_override=[[branch, 2]], move_used_in_turn=True,
                 grow_after=[dict(id='g_effect-lesson_add-1', effectType=1, value=6)])
    second.update(card_id=cid, base_upgrade=1, customize_counts=[1, 0, 0])
    third = raw['cards'][raw['zones']['deck'][0]]
    third.update(card_id=cid, base_upgrade=1, tmp_upgrade=1, support_upgrades=['support-a'])
    for zone in ('lost', 'grave', 'hold'):
        raw['zones'][zone].append(raw['zones']['deck'].pop())
    snap = _public(game, raw)['snapshot']
    one, two, _ = snap['hand']
    assert (one['customizeCount'], two['customizeCount']) == (2, 1)
    assert one['customizeGrowEffectIds'] == master.customize(branch, 2)['produceCardGrowEffectIds']
    assert two['customizeGrowEffectIds'] == master.customize(branch, 1)['produceCardGrowEffectIds']
    assert one['dynamicGrowEffects'] == [{'id': 'g_effect-lesson_add-1', 'effectType': 'LessonAdd', 'value': 6}]
    assert one['isMoveEffectUsedInTurn'] and one['guid'] != two['guid']
    upgraded = next(row for row in snap['deck'] if row['guid'] == third['guid'])
    assert (upgraded['baseUpgradeCount'], upgraded['upgradeCount'], upgraded['effectUpgradeLevels']) == (1, 3, 1)
    assert upgraded['supportUpgradeIds'] == ['support-a']
    for name in ('lost', 'grave', 'hold'):
        assert [row['guid'] for row in snap[name]] == [raw['cards'][i]['guid'] for i in raw['zones'][name]]


def test_actual_card_growth_phase_and_spend_counters(game):
    raw = json.loads(game[1].native.export_json())
    master = game[1].rules.master
    row = next(r for r in master.table('ProduceCard') if r.get('produceCardStatusEnchantId'))
    cid = row['produceCardStatusEnchantId']
    enchant = master.one('ProduceCardStatusEnchant', cid)
    phase = master.trigger(enchant['produceExamTriggerId'])['phaseTypes'][0]
    card = raw['cards'][raw['zones']['hand'][0]]
    card.update(card_id=row['id'], base_upgrade=row['upgradeCount'],
                se={'_id': cid, '_spendCount': 2, 'phase_count': [[phase, 3]]})
    assert _public(game, raw)['snapshot']['hand'][0]['growthProgress'] == dict(id=cid, phaseCount=3, spendCount=2)


def _status(cls, value, turn=-1, **extra):
    return dict(cls=cls, turn=turn, value=value, limited=turn >= 0, passing=True, extra=extra, trig=None)


def test_statuses_preserve_duration_cost_filter_extra_plays_and_limited_trigger(game):
    raw = json.loads(game[1].native.export_json())
    target = 'p_card_search-mental_skill-deck_all'
    raw['status'].update(idol_type=2, idol_step=2)
    effects = raw['status']['effects']
    trigger = next(s['trig'] for s in effects if s.get('trig'))
    trigger.update(limit_count=3, limit_in_turn=2, limit_in_turn_remain=1, phase_count=[[25, 1]])
    effects.extend([
        _status('SearchPlayCardStaminaConsumptionChangeStatusEffect', 0, _searchId=target, _count=2),
        _status('SearchPlayCardLimitStatusEffect', 0, 1, _searchId=target),
        _status('AntiDebuffStatusEffect', 3), _status('FullPowerPointStatusEffect', 4),
        _status('ReviewStatusEffect', 0, 12), _status('AggressiveStatusEffect', 11),
        _status('EnthusiasticStatusEffect', 6, 3), _status('LessonBuffStatusEffect', 7),
        _status('PlayableValueAddStatusEffect', 2, 1),
    ])
    raw['supports'] = [['support_001', 1, 750], ['support_002', 0, 600]]
    raw['turn_used_supports'] = ['support_001']
    raw['counters'].update(totalConsumeStamina=13, fullPowerPointGetSumCount=8,
                           stanceChangeCount=3, stancePreservationChangeCount=2)
    snapshot = _public(game, raw)['snapshot']
    rows = {s['type']: s for s in snapshot['statusEffects']}
    cost = rows['SearchPlayCardCostChange']
    assert (cost['searchId'], cost['value'], cost['uses']) == (target, 0, 2)
    assert rows['SearchPlayCardLimitSkill']['searchId'] == target
    assert rows['AntiDebuff']['uses'] == 3
    assert rows['Enthusiastic']['turn'] == 3
    assert snapshot['statusValues'] == dict(lessonBuff=7, review=12, aggressive=11, enthusiastic=6)
    assert snapshot['stanceType'] == 'Preservation' and snapshot['stanceStep'] == 2
    assert snapshot['fullPowerPoint'] == 4 and snapshot['fullPowerPointSum'] == 8
    assert snapshot['totalConsumeStamina'] == 13
    assert snapshot['stanceChangeCount'] == 3 and snapshot['stancePreservationCount'] == 2
    assert snapshot['turnUsedSupportCards'] == ['support_001']
    assert snapshot['supportCards'][0] == dict(supportCardId='support_001', permil=750,
                                              filterParameterType='vocal')
    assert snapshot['supportCards'][1]['filterParameterType'] is None
    assert snapshot['playableValueAddCount'] == 2 and not snapshot['isTurnCardPlayEnd']
    passive = next(e for e in snapshot['statusEffects'] if e.get('initialPhaseCounts'))
    assert passive['initialPhaseCounts'] == {'ProduceExamPhaseType_ExamPlayTurnCountInterval': 1}
    assert passive['isCountLimited'] and passive['uses'] == 3
    assert passive['isCountInTurnLimited'] and passive['limitCountInTurn'] == 2
    assert passive['limitCountInTurnRemain'] == 1


@pytest.mark.parametrize(('phase', 'kind'), [(21, 'ExamEffectTimer'), (42, 'ExamEffectTimerEndTurn')])
def test_timer_bound_to_actual_phase_and_delay_not_earliest_match(game, phase, kind):
    from gakumas_exam.master import E

    raw = json.loads(game[1].native.export_json())
    master = game[1].rules.master
    row = next(r for r in master.table('ProduceExamEffect') if r['effectType'] == E('ProduceExamEffectType')[kind])
    ids = row['chainProduceExamEffectIds'] or [row['chainProduceExamEffectId']]
    effects = raw['status']['effects']
    timer = deepcopy(next(s for s in effects if s.get('trig')))
    timer['trig'].update(trigger=dict(id='', phaseTypes=[phase], phaseValues=[row['effectValue1']]),
                         effects=[{'id': key} for key in ids], from_effect_ids=[row['id']], source={})
    effects.append(timer)
    event = _public(game, raw)['snapshot']['statusEffects'][-1]
    assert event['triggerId'] == '' and event['fromExamEffectIds'] == [row['id']]
    assert event['effects'] == [{'id': key} for key in ids]
    timer['trig']['trigger']['phaseValues'] = [9999]
    with pytest.raises(ValueError, match='定时效果'):
        _public(game, raw)
    game[3].assert_called_once()


@pytest.mark.parametrize('edit', [
    lambda obs: obs['exam'].update(produce='produce-008'),
    lambda obs: obs['exam'].update(idol='i_card-fktn-3-001'),
    lambda obs: obs['exam'].update(types=['']),
    lambda obs: obs['exam'].update(types=[True]),
    lambda obs: obs['exam'].update(types=[2]),
    lambda obs: obs['num'].update(score=999),
    lambda obs: obs['num'].update(playable=9),
    lambda obs: obs['hand'][0].update(u=4),
    lambda obs: obs['hand'].pop(),
    lambda obs: obs['deck'].pop(),
    lambda obs: obs['hold'].append(obs['hand'][0]),
    lambda obs: obs['status'].append(['review', 123, 999]),
    lambda obs: obs.update(v='uiobs.v1'),
    lambda obs: obs['drinks'].reverse(),
    lambda obs: obs.update(legal=[['play', True]]),
    lambda obs: obs.update(legal=[['play', 4]]),
    lambda obs: obs['legal'].append(['end']),
])
def test_mismatched_or_ambiguous_hud_does_not_call_worker(game, edit):
    raw = json.loads(game[1].native.export_json())
    with pytest.raises(ValueError):
        _public(game, raw, edit=edit)
    game[3].assert_not_called()


@pytest.mark.parametrize('edit', [
    lambda s: s['zones']['lost'].append(s['zones']['hand'][0]),
    lambda s: s['cards'][s['zones']['hand'][0]].update(guid=''),
    lambda s: s['cards'][s['zones']['hand'][0]].update(custom_override=[['bogus', 1]]),
    lambda s: s['cards'][s['zones']['hand'][0]].update(grow_after=[dict(id='bogus', effectType=1, value=5)]),
    lambda s: s['status']['effects'].append(_status('GetCardUpgradeStatusEffect', 1)),
    lambda s: s['status']['effects'].append(_status('TriggerEffectStatusEffect', 1)),
    lambda s: s['status']['effects'].append(_status(
        'SearchPlayCardStaminaConsumptionChangeStatusEffect', 0, _searchId='unknown', _count=1)),
    lambda s: s['items'].pop(),
    lambda s: s.update(plan_type=1),
    lambda s: s.update(pending_start=True),
])
def test_invalid_or_unrepresentable_native_state_is_not_approximated(game, edit):
    raw = json.loads(game[1].native.export_json())
    edit(raw)
    with pytest.raises(ValueError):
        _public(game, raw)
    game[3].assert_not_called()


def test_unknown_composition_or_foreign_stage_rejected_at_open(floor):
    rules, opening, form, stage, _ = floor
    unknown = SimpleNamespace(deck=SimpleNamespace(knowledge=DeckKnowledge.UNKNOWN))
    with pytest.raises(ValueError, match='牌组'):
        ge.open_search(rules, form, unknown, stage)
    for other in (None, {**stage, 'layer': 26}, {**stage, 'mechanic': 'exam_lesson_buff'},
                  {**stage, 'tower_id': 'tower_001-ttmr'}, {**stage, 'rivals': []}):
        with pytest.raises(ValueError, match='楼层'):
            ge.open_search(rules, form, opening.state, other)
    wrong = SimpleNamespace(idol=SimpleNamespace(plan=PlanType.SENSE, idol_card_id=form.idol.idol_card_id),
                            overview=form.overview)
    with pytest.raises(ValueError, match='流派'):
        ge.open_search(rules, wrong, opening.state, stage)


_VALID = dict(action=0, worlds=8, rollouts=100)


@pytest.mark.parametrize('events', [
    [], [None], [{}], [_VALID, _VALID], [dict(_VALID, action=-2)], [dict(_VALID, action=3)],
    [dict(_VALID, action=False)], [dict(_VALID, action=0.0)], [dict(_VALID, worlds=7)],
    [dict(_VALID, rollouts=True)], [dict(_VALID, rollouts=0)], [dict(_VALID, error='failed')],
])
def test_no_policy_fallback_or_pending_action_on_bad_response(game, events):
    box, session, hud, worker = game
    worker.return_value = events
    with pytest.raises(ValueError, match='gakumas-engine'):
        box.choose(box.request, session.legal_actions(box.request, hud))
    worker.assert_called_once()
    assert box.pending_action is None


@pytest.mark.parametrize('partial', [False, True])
def test_timeout_and_failed_exit_discard_even_a_valid_first_line(game, partial):
    def interrupted():
        if partial:
            yield _VALID
        raise ValueError('异常退出' if partial else '响应超时')

    box, session, hud, worker = game
    worker.return_value = interrupted()
    with pytest.raises(ValueError, match='异常退出|响应超时'):
        box.choose(box.request, session.legal_actions(box.request, hud))
    worker.assert_called_once()
    assert box.pending_action is None


def test_merged_growth_uses_observed_sign_even_if_master_added_points(game):
    from gakumas_exam.master import E

    raw = json.loads(game[1].native.export_json())
    kind = E('ProduceCardGrowEffectType')['LessonReduce']
    card = raw['cards'][raw['zones']['hand'][0]]
    card['grow_after'] = [dict(id='g_effect-lesson_add-1', effectType=kind, value=3)]
    assert _public(game, raw)['snapshot']['hand'][0]['dynamicGrowEffects'] == [
        dict(id='g_effect-lesson_add-1', effectType='LessonReduce', value=3)]


def test_actual_customization_limits_are_not_per_branch_only(game):
    raw = json.loads(game[1].native.export_json())
    cid = 'p_card-00-act-2_009'
    row = game[1].rules.master.card(cid, 1)
    a, _, b = row['produceCardCustomizeIds']
    assert row['maxCustomizeCount'] == 2
    raw['cards'][raw['zones']['hand'][0]].update(card_id=cid, base_upgrade=1, custom_override=[[a, 2], [b, 1]])
    with pytest.raises(ValueError, match='定制'):
        _public(game, raw)
    game[3].assert_not_called()


@pytest.mark.parametrize('cid', ['p_card-03-act-3_054', 'p_card-03-act-2_067'])
@pytest.mark.parametrize(('counts', 'expected'), [
    ([[35, 2], [36, 1]], 2), ([[36, 1], [35, 2]], 2), ([[36, 1]], None), ([[35, 0], [36, 4]], 0),
])
def test_stance_growth_uses_the_bound_counter_after_play(game, cid, counts, expected):
    # AS-9EBT4Q3D_play0 and AS-5HQGFZTR_play0 both store [(35, 2), (36, 1)].
    raw = json.loads(game[1].native.export_json())
    master = game[1].rules.master
    key = master.card(cid, 1)['produceCardStatusEnchantId']
    trigger = master.one('ProduceCardStatusEnchant', key)['produceExamTriggerId']
    assert master.trigger(trigger)['phaseTypes'] == [35]
    se = {'_id': key, '_produceExamTriggerId': trigger, '_spendCount': 1, 'phase_count': counts}
    card = raw['cards'][raw['zones']['deck'][-1]]
    card.update(card_id=cid, base_upgrade=1, se=se)
    deck = _public(game, raw)['snapshot']['deck']
    restored = next(c for c in deck if c['guid'] == card['guid'])
    assert restored['growthProgress'] == dict(id=key, phaseCount=expected, spendCount=1)


@pytest.mark.parametrize('conflict', [{'phase_count': [[35, 1], [35, 2]]},
                                      {'_produceExamTriggerId': 'e_trigger-exam_start_turn'}])
def test_growth_counter_or_trigger_conflict_stays_unresolved(game, conflict):
    raw = json.loads(game[1].native.export_json())
    cid = 'p_card-03-act-2_067'
    key = game[1].rules.master.card(cid, 1)['produceCardStatusEnchantId']
    se = {'_id': key, '_spendCount': 1, 'phase_count': [[35, 2], [36, 1]], **conflict}
    raw['cards'][raw['zones']['hand'][0]].update(card_id=cid, base_upgrade=1, se=se)
    with pytest.raises(ValueError, match='成长'):
        _public(game, raw)
    game[3].assert_not_called()


def test_real_play_history_survives_commit_and_resume_but_excludes_pending_input(game, floor):
    box, session, hud, events = game
    actual, _ = synthetic_receipt(session, box, hud)
    assert actual and events.call_args.args[0]['snapshot']['playedGuids'] == []
    saved = session.committed_position(box.request)
    assert json.loads(saved['native'])['exam_card_play_count'] == 1
    rules, _, form, stage, _ = floor
    resumed, restored = open_native_decision_box(
        'gakumas-engine', rules, None, form, [], item_uses={}, statuses={}, rust_stage=stage,
        resumed=(saved, replace(actual, frame_id='same-game')))
    events.return_value = [dict(action=-1, worlds=8, rollouts=102)]
    resumed.choose(resumed.request, restored.legal_actions(resumed.request, actual))
    assert events.call_count == 2
    snapshot = events.call_args.args[0]['snapshot']
    assert snapshot['playedGuids'] == ['formation:0']
    assert restored.native.export_json() == session.native.export_json()


def test_repeated_identical_instances_remain_in_chronological_play_log(game):
    raw = json.loads(game[1].native.export_json())
    a, b, _ = raw['zones']['hand']
    raw.update(play_log=[a, b, a], exam_card_play_count=3, turn_card_play_count=1)
    snap = _public(game, raw)['snapshot']
    assert snap['playedGuids'] == ['formation:0', 'formation:1', 'formation:0']
    assert snap['turnCardPlayCount'] == 1


@pytest.mark.parametrize(('indices', 'total', 'turn'), [
    ([-1], 1, 0), ([False], 1, 0), ([999], 1, 0), ([0], 2, 0), ([], 0, 1), ([1], True, 1),
])
def test_invalid_committed_history_never_becomes_a_search(game, indices, total, turn):
    raw = json.loads(game[1].native.export_json())
    raw.update(play_log=indices, exam_card_play_count=total, turn_card_play_count=turn)
    with pytest.raises(ValueError):
        _public(game, raw)
    game[3].assert_not_called()

def _trial_port(floor, monkeypatch, *, enabled=True):
    from agent.live_decision.live_core.ports import NativePort

    if enabled:
        monkeypatch.setenv('GKH_TOWER_PRELOAD', '1')
    else:
        monkeypatch.delenv('GKH_TOWER_PRELOAD', raising=False)
    rules, opening, form, stage, hud = floor
    box, session = open_native_decision_box(
        'gakumas-engine', rules, opening, form, [1], item_uses=dict.fromkeys(opening.state.items),
        statuses={}, rust_stage=stage)
    host = SimpleNamespace(algorithm='gakumas-engine', native_session=session, log=Mock(),
                           context=SimpleNamespace(tasker=SimpleNamespace(stopping=False)))
    bridge = SimpleNamespace(host=host, box=box, settlement=None,
                             recognize=Mock(return_value=SimpleNamespace(screen=hud)))
    return NativePort(bridge, 'tower-27', pytest.fail, None), session, hud


def _fake_child(monkeypatch, *, output=b'{"action":0,"worlds":8,"rollouts":10}\n', status=0):
    from io import BytesIO
    from unittest.mock import MagicMock

    child = MagicMock()
    child.__enter__.return_value = child
    child.stdout = BytesIO(output)
    child.stdin = MagicMock()
    child.poll.return_value = None
    child.wait.return_value = status
    monkeypatch.setattr(ge.worker, 'engine_paths', lambda: ('engine.exe', 'tower.gkmp'))
    spawn = Mock(return_value=child)
    monkeypatch.setattr(ge.worker.subprocess, 'Popen', spawn)
    return spawn, child


@pytest.mark.parametrize('enabled', [False, True])
def test_tower_preload_never_sends_until_current_snapshot(floor, monkeypatch, enabled):
    port, session, hud = _trial_port(floor, monkeypatch, enabled=enabled)
    spawn, child = _fake_child(monkeypatch)
    before = session.native.export_json()

    def recognize(image):
        assert spawn.call_count == int(enabled)
        child.stdin.write.assert_not_called()
        return SimpleNamespace(screen=hud)

    port.bridge.recognize.side_effect = recognize
    port.recognize(object())
    request = port.box.request
    chosen = port.box.choose(request, session.legal_actions(request, hud))
    assert chosen.source_slot == 0 and session.native.export_json() == before
    spawn.assert_called_once()
    child.stdin.write.assert_called_once()
    payload = json.loads(child.stdin.write.call_args.args[0])
    assert payload['command'] == 'public' and payload['worlds'] == 8 and payload['budget_ms'] == 800
    assert payload['legal'] == [0, 1, 2, -3, -4, -1]
    assert not {'seed', 'randomState'} & payload['snapshot'].keys()
    port.bridge.recognize.side_effect = None
    port.recognize(object())  # Pending intent is not a new search.
    spawn.assert_called_once()
    port.finish()


def test_tower_preload_discard_on_observation_failure(floor, monkeypatch):
    from agent.live_decision.live_core.maa_exam import _drive_exam

    port, session, _ = _trial_port(floor, monkeypatch)
    spawn, child = _fake_child(monkeypatch)
    port.capture = Mock(return_value=object())
    port.overlay = port.ended = Mock(return_value=False)
    port.bridge.recognize.side_effect = ValueError('no observation')
    with pytest.raises(ValueError, match='no observation'):
        _drive_exam(port)
    spawn.assert_called_once()
    child.stdin.write.assert_not_called()
    child.kill.assert_called_once()
    child.wait.assert_called_once()
    assert port.box.pending_action is None


@pytest.mark.parametrize('reason', ['early_exit', 'failed_exit', 'invalid', 'timeout', 'cancel'])
def test_preloaded_worker_fails_closed_without_second_launch(monkeypatch, reason):
    output = b'invalid\n' if reason == 'invalid' else b'{"action":0,"worlds":8,"rollouts":10}\n'
    spawn, child = _fake_child(monkeypatch, output=output, status=1 if reason == 'failed_exit' else 0)
    standby = ge.worker.PublicPreload()
    standby.start()
    standby.start()
    if reason == 'early_exit':
        child.poll.return_value = 1
    check = Mock(side_effect=[None, InterruptedError()]) if reason == 'cancel' else None
    errors = {'early_exit': '已退出', 'failed_exit': '异常退出', 'invalid': '运行失败', 'timeout': '响应超时'}
    with pytest.raises(InterruptedError if check else ValueError, match=errors.get(reason)):
        list(ge.worker.events({'command': 'public'}, check=check, timeout=0 if reason == 'timeout' else 12, preload=standby))
    standby.close()
    spawn.assert_called_once()
    if reason == 'early_exit':
        child.stdin.write.assert_not_called()
    else:
        child.stdin.write.assert_called_once()
        child.kill.assert_called_once()
    child.__exit__.assert_called_once()


def test_empty_observation_then_end_reaps_unused_child(floor, monkeypatch):
    port, _, _ = _trial_port(floor, monkeypatch)
    spawn, child = _fake_child(monkeypatch)
    port.bridge.recognize.return_value = SimpleNamespace(screen=None)
    for _ in range(2):
        assert not port.usable(port.recognize(object()))
    spawn.assert_called_once()
    child.stdin.write.assert_not_called()
    port.finish()
    child.kill.assert_called_once()
    child.wait.assert_called_once()


def test_preload_owns_one_request_and_cannot_consume_a_replay(monkeypatch):
    spawn, child = _fake_child(monkeypatch)
    standby = ge.worker.PublicPreload()
    standby.start()
    with pytest.raises(ValueError, match='公开局面'):
        list(ge.worker.events({'command': 'replay'}, preload=standby))
    child.stdin.write.assert_not_called()
    assert list(ge.worker.events({'command': 'public'}, preload=standby))[0]['action'] == 0
    spawn.assert_called_once()
    spawn2, child2 = _fake_child(monkeypatch)
    standby.start()
    standby.close()
    standby.close()
    spawn2.assert_called_once()
    child2.stdin.write.assert_not_called()
    child2.kill.assert_called_once()


@pytest.mark.parametrize('when', ['before_read', 'before_request', 'during_search'])
def test_cancelled_public_preload_never_becomes_an_intent(floor, monkeypatch, when):
    from agent.live_decision.exam_loop import ExamNoProgress

    port, session, hud = _trial_port(floor, monkeypatch)
    spawn, child = _fake_child(monkeypatch)
    tasker = port.host.context.tasker
    tasker.stopping = when == 'before_read'
    child.stdin.write.side_effect = lambda _: setattr(tasker, 'stopping', True)
    try:
        with pytest.raises(ExamNoProgress, match='maa_exam_stopped'):
            port.recognize(object())
            tasker.stopping = when == 'before_request'
            port.box.choose(port.box.request, session.legal_actions(port.box.request, hud))
    finally:
        port.finish()
    assert port.box.pending_action is None
    assert spawn.call_count == child.kill.call_count == child.wait.call_count == int(when != 'before_read')
    assert child.stdin.write.call_count == int(when == 'during_search')


@pytest.mark.parametrize('force_skip', [False, True])
def test_no_search_releases_preload_before_target_recheck(floor, monkeypatch, force_skip):
    from agent.live_decision.live_core.ports import token_for

    port, session, hud = _trial_port(floor, monkeypatch)
    spawn, child = _fake_child(monkeypatch)
    frame = port.recognize(object())
    frame.remaining = hud.turns
    candidates = {token_for(a): a for a in session.legal_actions(port.box.request, hud)}
    if not force_skip:
        candidates = {'skip': candidates['skip']}
    port.bridge.read = lambda *_: (SimpleNamespace(candidates=candidates), 'screen')
    port.bridge.last_observation = None
    port.bridge.not_executed = Mock()

    def recheck():
        child.kill.assert_called_once()
        child.wait.assert_called_once()
        return None

    port.capture = recheck
    assert not port.dispatch(frame, force_skip=force_skip)
    port.bridge.not_executed.assert_called_once()
    port.finish()
    spawn.assert_called_once()
    child.stdin.write.assert_not_called()
    child.kill.assert_called_once()
