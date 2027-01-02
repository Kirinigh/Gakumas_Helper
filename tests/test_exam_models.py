"""Incremental policy, session and experiment boundaries. No installed model required."""

from copy import deepcopy
from types import SimpleNamespace as Obj

import pytest
from test_hif_formation_ui import load, active_settings

from agent.route import battle_policy as names
from agent.live_decision.high_score import exam_models, policy_factory
from agent.live_decision.high_score.decision_box import open_native_decision_box
from agent.live_decision.high_score.shuki_search import _canonical


@pytest.mark.parametrize('key', names.HIF_EXPERIMENTS)
@pytest.mark.parametrize('variant', ['produce', 'produce_cn'])
def test_hif_trial_settings_keep_other_selections_inactive(variant, key):
    config = {'培育难度': 'HIF Hiro 全流程', 'HIF 全程方案': 'custom', 'HIF 本战网络模型': key,
              'HIF 全程选拔出牌策略': 'shuki-v1'}
    active, nodes = active_settings(variant, config)
    assert {'HIF 全程选拔出牌策略', 'HIF 本战网络模型'} <= active
    assert nodes['ProduceHiroHifFinalsSettings']['battle_policy'] == key
    assert nodes['ProduceHifQualifierBattleSettings']['algorithm'] == 'shuki-v1'
    for override, want in [({'HIF Hiro 本战策略': '快速'}, 'fast'), ({'HIF 全程方案': 'chinai-77'}, 'chinai-77')]:
        visible, resulting = active_settings(variant, config | override)
        assert 'HIF 本战网络模型' not in visible
        assert resulting['ProduceHiroHifFinalsSettings']['battle_policy'] == want
    solo = {'培育难度': 'HIF（提前支持）', 'HIF 推进模式': 'HIF UINet 2.1'}
    for update, want in [({}, 'uinet-2.1'), ({'HIF 本战网络模型': key}, key)]:
        active, nodes = active_settings(variant, solo | update)
        assert 'HIF 全程选拔出牌策略' not in active
        assert nodes['ProduceHiroHifFinalsSettings']['battle_policy'] == want
    for locale in ('zh-CN', 'zh-Hant'):
        table = load(f'lang/{locale}.json')
        cases = load('tasks/produce.json')['option']['HIF 本战网络模型']['cases']
        for row in cases:
            assert table[row['label'][1:]]
            if 'description' in row:
                assert table[row['description'][1:]]


@pytest.mark.parametrize('key', names.HIF_EXPERIMENTS)
def test_hif_only_local_explicit_and_no_download(key, tmp_path, monkeypatch):
    from agent.production import paths as rule_paths
    rule_paths.prepare_rules()
    from agent.production.bench_bridge import hif_model

    assert names.selected_profile(key) == key and policy_factory.network_observation_version(key) == 2
    assert policy_factory.supports_native_policy(key, cultivation=True)
    assert not policy_factory.supports_native_policy(key) and not policy_factory.uses_hif_transaction(key)
    assert names.retained_profile({'policy_profile': key}) == key
    with pytest.raises(ValueError, match='differs'):
        names.retained_profile({'policy_profile': names.UINET21_PROFILE}, selection=key)
    with pytest.raises(ValueError, match='unknown'):
        names.cultivation_algorithm(key)
    with pytest.raises(ValueError, match='unknown_profile'):
        policy_factory.build_battle_policy(key)
    for exam in (None, {'produce': 'tower'}, {'produce': 'produce-005'}, {'produce': 'produce-008', 'lesson': True}):
        with pytest.raises(ValueError, match='shuki_requires_hif_audition'):
            policy_factory.build_battle_policy(key, backend='native', exam=exam)
    monkeypatch.setattr(exam_models, '_bundle', lambda rev: tmp_path)
    monkeypatch.setattr(hif_model, 'ensure_model', lambda **kw: pytest.fail('must not fetch'))
    for error in ('missing', 'changed'):
        with pytest.raises(ValueError, match=f'frozen_resource_{error}'):
            policy_factory.build_battle_policy(key, backend='native', exam={'produce': 'produce-007'})
        if error == 'missing':
            assert not list(tmp_path.iterdir())
            (tmp_path / 'model').mkdir()
            (tmp_path / 'model/shuki_uinet.onnx').write_bytes(b'wrong')
    assert names.retained_profile({}) == names.FAST_PROFILE


@pytest.mark.parametrize('seen,expected', [
    ([1], [1, 2, None, 3]), ([2], [2, None, None, None]), ([2, 2], [2, 2, None, 3]), ([2, 3], [2, 3, None, None]),
    ([1, 2, 3, 3, 2], [1, 2, 3, 3]),
])
def test_trial_does_not_learn_forecast_or_extend_extra_turns(seen, expected):
    host = Obj(exam={}, rules=Obj(public_turn_types=('Vo', 'Da', None, 'Vi', 'Vi')), observed_types=seen)
    view = dict(exam=dict(types=[3] * 5, turn=len(seen), limit=5))
    saved = deepcopy(view)
    assert exam_models.model_view(host, view, 4)['exam']['types'] == expected
    assert view == saved
    host.exam['lesson'] = True
    assert exam_models.model_view(host, view, 4)['exam']['types'] == []


def _open(key, model, *, empty=False):
    from agent.live_decision.idol_road_runtime import TowerFrame, tower_opening
    from agent.live_decision.cultivation_maa_exam import CultivationEntry, CultivationMaaExam
    from agent.live_decision.high_score.contracts import PlanType

    host = object.__new__(CultivationMaaExam)
    host.entry = CultivationEntry('produce-008', 'i_card-hski-3-018', 45)
    host.context, host.lesson, host.item_uses, host.timeline = Obj(), None, {}, {}
    host._art = lambda: None
    host.configure_resources(None, PlanType.SENSE, 6, (1640, 1120, 1420), None)
    frame = TowerFrame('test-1', 6, 'vocal', 0, 45, 0, ('1', '3', '5'), (), (0, 2))
    deck = frame.hand if empty else (*frame.hand, '7', '15', '17')
    opening = tower_opening(host.kernel, host.loadout, frame, deck, native=True, partial_deck=empty)
    exam = dict(produce='produce-008', plan=2, idol=host.entry.idol, step='AUDITION_MID1', crit=[1, 1, 1])
    box, session = open_native_decision_box(key, host.native_rules, opening, host.loadout, [1],
        item_uses={}, statuses=(), exam=exam, model=model, unknown_deck=None if empty else 0)
    return box, session, session.legal_actions(opening, frame)


def _first(view):
    assert view['legal'][0] == ['play', 0] and ['play', 1] not in view['legal']
    assert view['exam']['types'] == [1, None, None, None, None, None] and 'seed' not in view
    return dict(action=view['legal'][0], probs=[1.] + [0.] * (len(view['legal']) - 1))


@pytest.mark.parametrize('key', names.HIF_EXPERIMENTS)
def test_trial_uses_same_physical_actions_and_does_not_replay_receipts(key):
    box, host, legal = _open(key, Obj(version=2, decide=_first))
    state = host.native.export_json()
    action = box.choose(box.request, legal)
    assert action.source_slot == 0 and host.native.export_json() == state
    box.mark_dispatched(box.request, action, confirmed=True)
    with pytest.raises(ValueError, match='previous_step_not_confirmed'):
        box.choose(box.request, legal)
    box.finish_on_observed_result(box.request.state, action, 9253)
    assert box.final_score == 9253


def test_shuffled_deck_and_hidden_calendar_are_not_visible_to_the_search():
    _, host, _ = _open(names.DAISHUKI, Obj(version=2, decide=_first))
    view = {'exam': {'types': [1, 3]}}
    rx = host.native
    raw = rx.export_json()
    changed = rx.clone()
    changed.set_zone('deck', list(reversed(rx.zone('deck'))))
    changed.turn_types = list(rx.turn_types[:2]) + list(reversed(rx.turn_types[2:]))
    changed.rng_state = 135
    a, ax = _canonical(host.search.net, rx, view)
    b, bx = _canonical(host.search.net, changed, view)
    assert a.export_json() == b.export_json() and a.turn_types[1] == 3
    assert rx.export_json() == raw and ax == bx == [2, 3, 4, 5]


@pytest.mark.parametrize('partial', [True, False])
def test_no_finished_world_uses_the_same_checked_model(partial):
    def decide(view):
        return dict(action=view['legal'][0], probs=[.6, .4] + [0.] * (len(view['legal']) - 2))

    box, host, legal = _open(names.DAISHUKI, Obj(version=2, decide=decide), empty=partial)
    host.search.seconds = 0.
    assert box.choose(box.request, legal).source_slot == 0
    assert host.search.last['worlds'] == 0
    assert host.search.last['reason'] == ('incomplete_setup' if partial else 'timeout')


def test_invalid_root_cannot_use_the_search_as_a_substitute():
    model = Obj(version=2, decide=lambda view: dict(action=['play', 1], probs=[]))
    box, _, legal = _open(names.DAISHUKI, model)
    with pytest.raises(ValueError, match='network_probabilities_invalid'):
        box.choose(box.request, legal)
    assert box.pending_action is None


def test_same_model_on_different_forecasts_has_no_artificial_extra_turns():
    host = Obj(exam={}, rules=Obj(public_turn_types=()), observed_types=[2])
    for future in ([1] * 5, [3] * 5):
        view = dict(exam=dict(types=[2, *future], turn=1, limit=6))
        visible = exam_models.model_view(host, view, 6)['exam']
        assert visible['types'] == [2, None, None, None, None, None]
        assert visible['limit'] == len(visible['types'])


def test_hif_inventory_uses_real_customization_and_revokes_conflicting_formation():
    from agent.live_decision.idol_road_runtime import TowerFrame, tower_opening
    from agent.live_decision.cultivation_maa_exam import CultivationEntry, CultivationMaaExam
    from agent.live_decision.high_score.contracts import PlanType

    host = object.__new__(CultivationMaaExam)
    host.entry = CultivationEntry('produce-007', 'i_card-kcna-3-014', 46)
    host.lesson, host.item_uses, host.timeline = None, {}, {}
    host._art = lambda: None
    host.configure_resources(None, PlanType.SENSE, 10, (3470, 5920, 4190), None)
    rules = host.native_rules
    form = ('p_card-01-men-3_006', 1)
    cid, = rules.cards[form]
    marks = {'p_card_custom-070-g_effect-block_add-9': 1}
    ids = (cid, '1', '3', '5')
    host.deck_ids = ids
    forms = {local: k for k, choices in rules.cards.items() for local in choices}
    rows = [dict(card_id=forms[v][0], upgrade=forms[v][1], customize=marks if i == 0 else {})
            for i, v in enumerate(ids)]
    host.session = Obj(state=Obj(produce=dict(deck=rows, deck_size=4), pending_review=set()))
    frame = TowerFrame('opening', 10, 'vocal', 0, 46, 0, ids[:3], (), (0, 1, 2))
    host.live_screen = Obj(observation=frame)
    exam_models.bind_hif_inventory(host, rows)
    before = tower_opening(host.kernel, host.loadout, frame, ids, native=True)
    session = rules.open(before, host.loadout, None, [1], item_uses={})
    session.legal_actions(before, frame)
    assert host.unread_formation_cards == 0
    assert session._observation(tuple(session.actions))['hand'][0]['c'] == [list(item) for item in marks.items()]
    host.session.state.pending_review.add('produce.deck_size')
    exam_models.bind_hif_inventory(host, rows)
    assert host.unread_formation_cards is None and not host.loadout.opening_customizations
    host.session.state.pending_review.clear()
    host.session.state.produce['deck_size'] = 5
    exam_models.bind_hif_inventory(host, rows)
    assert host.unread_formation_cards is None
    host.session.state.produce['deck_size'] = 4
    host.deck_ids = (*ids[:3], cid)
    exam_models.bind_hif_inventory(host, [*rows[:3], dict(rows[0], customize={})])
    assert host.unread_formation_cards is None and not host.loadout.opening_customizations
    host.deck_ids = (*ids[1:], '7')
    exam_models.bind_hif_inventory(host, rows)
    assert host.deck_ids == () and host.unread_formation_cards is None


def test_same_world_across_actions_and_incomplete_round_never_contributes(monkeypatch):
    def decide(view):
        return dict(action=view['legal'][0], probs=[.55, .45] + [0.] * (len(view['legal']) - 2))

    box, host, legal = _open(names.DAISHUKI, Obj(version=2, decide=decide))
    search = host.search
    calls = []

    def compare(base, free, job, view, actions, seeds, end):
        calls.append(list(seeds))
        if len(calls) > 1:
            return None
        return [[1., 1.5] for _ in seeds]

    monkeypatch.setattr(search, '_rollouts', compare)
    chosen = box.choose(box.request, legal)
    assert chosen == legal[1] and len(calls) == 2 and not set(calls[0]).intersection(calls[1])
    assert search.last == dict(reason='paired', worlds=8, cut=True, changed=True)


def test_search_error_cannot_replace_the_model_action_with_an_unbound_token(monkeypatch):
    def decide(view):
        return dict(action=view['legal'][0], probs=[.55, .45] + [0.] * (len(view['legal']) - 2))

    box, host, legal = _open(names.DAISHUKI, Obj(version=2, decide=decide))

    def unsupported(*args):
        raise ValueError('unavailable simulation')

    monkeypatch.setattr(host.search, '_rollouts', unsupported)
    assert box.choose(box.request, legal) == legal[0]
    assert host.search.last['reason'] == 'search_error'


def test_batch_failure_keeps_the_valid_root_and_does_not_mutate_the_session(monkeypatch):
    class ProviderFailure(Exception):
        pass

    def decide(view):
        return dict(action=view['legal'][0], probs=[.55, .45] + [0.] * (len(view['legal']) - 2))

    box, host, legal = _open(names.DAISHUKI, Obj(version=2, decide=decide))
    called = []

    def failed(_model, batch):
        called.append(len(batch))
        raise ProviderFailure('offline')

    host.search.rounds = (2,)
    monkeypatch.setattr(host.search.model_api, 'batch_logits', failed)
    before = host.native.export_json()
    assert box.choose(box.request, legal) == legal[0]
    assert len(called) == 1 and host.search.last['reason'] == 'search_error'
    assert host.native.export_json() == before


@pytest.mark.parametrize('key', names.HIF_EXPERIMENTS)
def test_bound_opening_item_only_restores_the_model_feature(key):
    _, host, _ = _open(key, Obj(version=2, decide=_first))
    host.rules.items = [('428', 'pitem_01-3-267-0')]
    provider = policy_factory.build_battle_policy(key, backend='native', model=host.model, exam=host.exam)
    provider.open_session_strategy(host)
    original = host._observation(tuple(host.actions))
    saved = deepcopy(original)
    visible = host.search.view(host.native, original)
    enchant = 'enchant-p_item_effect_01-3-267-0-enc01'
    assert visible['ench'] == [[enchant, -1, -1]]
    assert host.search.view(host.native, visible)['ench'] == visible['ench']
    assert original == saved and original['ench'] == []


def test_search_tracks_knowledge_changes_without_reopening_the_session(monkeypatch):
    def decide(view):
        return dict(action=view['legal'][0], probs=[.55, .45] + [0.] * (len(view['legal']) - 2))

    _, host, _ = _open(names.DAISHUKI, Obj(version=2, decide=decide))
    lookups = []
    monkeypatch.setattr(host.search, '_rollouts', lambda *_: lookups.append(True))
    view = host._observation(tuple(host.actions))
    for count, enabled in ((0, True), (1, False), (None, False), (0, True)):
        host.unread_formation_cards = count
        assert host.search.have_formation == enabled
        lookups.clear()
        assert host.search(host.native, view) == view['legal'][0]
        assert bool(lookups) == enabled


@pytest.mark.parametrize('produce', exam_models.HN_MODES)
def test_hn_is_an_explicit_native_only_alternative(produce):
    key = names.UINET_HN
    assert policy_factory.network_observation_version(key) == 2 and names.cultivation_algorithm(key) == key
    assert not policy_factory.supports_native_policy(key)
    assert names.cultivation_algorithm(None) == 'recommended'
    with pytest.raises(ValueError, match='unknown explicit HIF'):
        names.selected_profile(key)
    policy = policy_factory.build_battle_policy(key, backend='native', model=Obj(version=2), exam={'produce': produce})
    assert policy.observation_version == 2
    for other in ('tower', 'produce-007', 'produce-008'):
        with pytest.raises(ValueError, match='uinet21hn_requires_hajime_or_nia'):
            policy_factory.build_battle_policy(key, backend='native', model=Obj(version=2), exam={'produce': other})


def test_hn_mask_is_private_and_honours_canonical_lesson_fields():
    session = Obj(exam=dict(produce='produce-003', lesson=True), rules=Obj(), observed_types=[1],
                  model=Obj(version=2))
    source = {'exam': {'types': [], 'permil': [0, 0, 0], 'crit': [0, 0, 0], 'limit': 5, 'turn': 1},
              'status': [['full_power_point_add', .5, 3], ['full_power_point', 4., -1]]}
    expected = deepcopy(source)
    projected = exam_models.HajimeNiaModel(session).view(Obj(limit_turn=5), source)
    assert projected['status'] == [['full_power_point_add', 0., -1], ['full_power_point', 4., -1]]
    assert projected['exam'] == source['exam'] and source == expected


def test_archetype_fill_keeps_original_classes_and_rejects_conflicts():
    rows = [dict(id='a', planType=1, examEffectType=3), dict(id='b', planType=1, examEffectType=3),
            dict(id='c', planType=2, examEffectType=3), dict(id='d', planType=2, examEffectType=3),
            dict(id='e', planType=2, examEffectType=3), dict(id='f', planType=None, examEffectType=3),
            dict(id='g', planType=1, examEffectType=4)]
    known = {'a': 'one', 'c': 'two', 'd': 'different'}
    assert exam_models._complete_arch(known, rows) == known | {'b': 'one'}
    assert 'b' not in known


def test_missing_hn_never_selects_hif_or_fetches_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(exam_models, '_bundle', lambda _revision: tmp_path)
    with pytest.raises(ValueError, match='frozen_resource_missing:gkms_uinet_2.1hn.onnx'):
        policy_factory.build_battle_policy(names.UINET_HN, backend='native', exam={'produce': 'produce-004'})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('key,setting,expected', [
    (names.DAISHUKI, None, 4),
    (names.DAISHUKI, '8', 8),
    (names.DAISHUKI, '4', 4),
    (names.DAISHUKI, '0', 4),
    (names.DAISHUKI, '16', 4),
    (names.DAISHUKI, 'invalid', 4),
    (names.SHUKI, '8', 4),
    (names.UINET21_PROFILE, '8', 4),
])
def test_thread_trial_is_limited_to_new_daishuki_sessions(monkeypatch, key, setting, expected):
    import sys
    from unittest.mock import Mock

    if setting is None:
        monkeypatch.delenv('GKH_DAISHUKI_THREADS', raising=False)
    else:
        monkeypatch.setenv('GKH_DAISHUKI_THREADS', setting)
    runtime = exam_models.runtime
    session = Mock()
    session.get_outputs.return_value = [Obj(name=name) for name in ('logit', 'adv', 'value')]
    session.get_providers.return_value = ['CPUExecutionProvider']
    policy = Mock(return_value=Obj(version=2, inputs=['x'], sess=session))
    package = Obj(__name__='test_local_model', Policy=policy)
    monkeypatch.setitem(sys.modules, 'test_local_model.master', Obj(Master=object))
    monkeypatch.setitem(sys.modules, 'test_local_model.encode2', Obj(INPUTS=['x']))
    monkeypatch.setattr(runtime, '_uinet21_package', lambda: package)
    monkeypatch.setattr(runtime, '_with_native_master', lambda cls, path, native: path)
    monkeypatch.setattr(runtime, 'require_uinet21_resources', lambda *a, **kw: ('weights', 'master'))
    monkeypatch.setattr(exam_models, 'require_shuki', lambda: 'weights')
    for produce in ('produce-007', 'produce-008'):
        bound = policy_factory.build_battle_policy(key, backend='native', exam={'produce': produce})
        assert bound.model is policy.return_value
        policy.assert_called_once_with('weights', 'master', threads=expected)
        session.disable_fallback.assert_called_once_with()
        policy.reset_mock()
        session.reset_mock()
        supplied = Obj(version=2)
        assert policy_factory.build_battle_policy(key, backend='native', model=supplied, exam={'produce': produce}).model is supplied
        policy.assert_not_called()
