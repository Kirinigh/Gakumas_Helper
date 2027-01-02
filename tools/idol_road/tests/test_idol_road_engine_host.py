"""Exercise the regular Maa route with pinned Hiro and a local public-worker stub."""

import json
from copy import deepcopy
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import idol_road_maa as tower
from agent.live_decision import idol_road_engine as engine
from agent.idol_road_search import worker, formation
from agent.production.vision import hand_slots
from agent.production.runtime import guard
from tests.produce_action_stub import load_produce_module
from agent.idol_road_search.stage import catalog
from agent.idol_road_search.store import fingerprint
from agent.live_decision.live_core import maa_exam, maa_host
from agent.live_decision.idol_road_battle import IdolRoadLoadout
from agent.live_decision.idol_road_runtime import TowerFrame
from agent.live_decision.idol_road_formation import formation_idol_from_card
from agent.live_decision.high_score.contracts import ActionKind
from agent.live_decision.idol_road_navigation import TowerAttempts, TowerLoadoutCache, tower_game_day

PROFILE = 'gakumas-engine'
CUSTOM = 'p_card_custom-070-g_effect-effect_add-e_effect-exam_parameter_buff-02'


def document(layer=21, key='i_card-amao-1-000'):
    source = catalog()
    family, mechanic, _ = source.idol_key(key)
    info = source.tables.layer_exam(family, layer, mechanic)
    idol = formation_idol_from_card(source.idols[key], source.master.rows('ExamInitialDeck'))
    cards = [dict(id='p_card-01-act-1_019', upgrade_count=1,
                  customizes=[dict(id=CUSTOM, customize_count=1)])]
    cards += [dict(id='p_card-01-act-1_022', upgrade_count=1) for _ in range(3)]
    cards += [dict(id=cid, upgrade_count=u) for cid, u in idol.initial_cards]
    return dict(schema='gkms.exam_loadout.v1', produce_id='tower', round='final', tower_id=family,
                layer=layer, mechanic=mechanic, idol_card_id=key, max_stamina=74, starting_stamina=74,
                score_bonus_permils={'1': 1800, '2': 1600, '3': 2100}, produce_cards=cards,
                produce_item_ids=list(info['exam']['produce_item_ids']), drink_ids=[], exam=deepcopy(info['exam']))


@pytest.fixture
def battle(monkeypatch):
    monkeypatch.setattr(maa_host, 'adapt_hif_context', lambda context, **kwargs: context)
    host = tower.IdolRoadMaaBattle(SimpleNamespace(), lambda _: True, log=Mock())
    host._art = Mock(return_value=None)
    host.click = Mock(side_effect=range(100, 130))
    host.requests = []

    def respond(payload, *, timeout):
        host.requests.append(payload)
        if payload == {'command': 'capabilities'}:
            yield {'public': True}
        else:
            assert payload['command'] == 'public'
            yield dict(action=payload['legal'][0], worlds=payload['worlds'], rollouts=1)

    host.original_events = worker.events
    monkeypatch.setattr(worker, 'events', respond)
    monkeypatch.setattr(tower, 'require_resources', lambda: pytest.fail('unexpected model'))
    monkeypatch.setattr(tower, 'require_uinet21_resources', lambda: pytest.fail('unexpected fallback'))
    host.run_hiro_screen_tower = Mock(side_effect=AssertionError('screen fallback'))
    return host


@pytest.mark.parametrize('missing', ['idol-road-engine.exe', 'tower-master.gkmp'])
def test_missing_component_before_formation_or_challenge(battle, monkeypatch, tmp_path, missing):
    for name in ('idol-road-engine.exe', 'tower-master.gkmp'):
        if name != missing:
            (tmp_path / name).touch()
    monkeypatch.setattr(worker, 'events', battle.original_events)
    monkeypatch.setattr(worker, 'resolve_packaged_runtime_path', lambda source, _: tmp_path / source.name)
    with pytest.raises(ValueError, match='idol_road_engine_unavailable'):
        battle.run(PROFILE, client_size=(720, 1280))
    assert not battle.requests
    battle._art.assert_not_called()
    battle.click.assert_not_called()


@pytest.mark.parametrize('response', [[], [{}], [None], [{'public': 1}], [{'public': True, 'error': 'old'}],
                                      [{'public': True}] * 2, OSError('pack')])
def test_broken_or_old_worker_fails_before_challenge(battle, monkeypatch, response):
    monkeypatch.setattr(worker, 'events', Mock(side_effect=response) if isinstance(response, OSError)
                        else Mock(return_value=response))
    with pytest.raises(ValueError, match='idol_road_engine_unavailable'):
        battle.prepare(PROFILE)
    battle._art.assert_not_called()
    battle.click.assert_not_called()


@pytest.fixture
def ready(battle, monkeypatch):
    battle.doc = document()

    def read(host, *, target, layer, report):
        assert not target or target == '有村麻央'
        return battle.doc

    monkeypatch.setattr(formation, 'read_formation', read)
    return battle


def test_observed_customization_order_matches_tower_setup(ready):
    from agent.idol_road_search.setup import build_setup
    from agent.live_decision.high_score.tower_gakumas_engine import _card

    # The fixture provides the same two branches in reverse master order.
    doc = ready.doc = document(18, 'i_card-fktn-3-002')
    choices = ['p_card_custom-040_070-g_effect-aggressive_add-1-g_effect-aggressive_add-4',
               'p_card_custom-040_070-g_effect-block_add-4-g_effect-block_add-13']
    doc['produce_cards'][:4] = [
        dict(id='p_card-02-men-2_008', upgrade_count=1,
             customizes=[dict(id=key, customize_count=1) for key in choices]),
        dict(id='p_card-02-ido-3_073', upgrade_count=1),
        dict(id='p_card-02-sup-3_094', upgrade_count=1),
        dict(id='p_card-02-men-2_056', upgrade_count=0),
    ]
    recorded = deepcopy(doc)
    ready.prepare(PROFILE)
    _, session = open_exam(ready, frame_for(ready))
    card, = (c for c in json.loads(session.native.export_json())['cards'] if c['guid'] == 'formation:0')
    setup, _ = build_setup(doc)
    expected = setup['opening']['deck'][0]['customizeGrowEffectIds']
    assert _card(session.rules, card)['customizeGrowEffectIds'] == expected
    assert doc == recorded


def test_mixed_copies_keep_each_growth_until_a_visible_slot_is_ambiguous(ready):
    doc = ready.doc
    doc['produce_cards'][1] = dict(id=doc['produce_cards'][0]['id'], upgrade_count=1)
    ready.prepare(PROFILE)
    assert ready.loadout.mixed_instances == {'formation:0', 'formation:1'}
    frame = replace(frame_for(ready), hand=ready.deck_ids[2:4], playable=(0, 1))
    box, ready.native_session = open_exam(ready, frame)
    cards = {row['guid']: row for row in json.loads(ready.native_session.native.export_json())['cards']}
    assert cards['formation:0']['custom_override'] == [[CUSTOM, 1]]
    assert not cards['formation:1']['custom_override']
    ready.live_screen = SimpleNamespace(observation=frame)
    ready.observed_item_uses = Mock(return_value={})
    assert ready.native_legal_reader()(box.request)
    visible = frame_for(ready)
    box, ready.native_session = open_exam(ready, visible)
    ready.live_screen = SimpleNamespace(observation=visible)
    with pytest.raises(ValueError, match='customization_ambiguous'):
        ready.native_legal_reader()(box.request)
    ready.click.assert_not_called()


def test_invalid_customization_never_spends(ready):
    ready.doc['produce_cards'][0]['customizes'][0]['customize_count'] = 999
    with pytest.raises(ValueError, match='定制'):
        ready.prepare(PROFILE)
    ready.click.assert_not_called()


@pytest.mark.parametrize('key', ['produce_exam_battle_config_id', 'produce_exam_gimmick_effect_group_id',
                                 'produce_exam_battle_npc_group_id', 'produce_item_ids'])
def test_swapped_floor_binding_never_spends(ready, key):
    other = document(22)
    assert ready.doc['exam'][key] != other['exam'][key]
    ready.doc['exam'][key] = other['exam'][key]
    with pytest.raises(ValueError):
        ready.prepare(PROFILE)
    ready.click.assert_not_called()


def test_inferred_config_is_offline_only(ready, monkeypatch):
    source = catalog()
    monkeypatch.setattr(source.tables, 'layer_exam', lambda *args: None)
    assert source.validate(ready.doc).config_bound is False
    with pytest.raises(ValueError, match='stage_unbound'):
        ready.run(PROFILE, client_size=(720, 1280))
    ready.click.assert_not_called()


def test_incomplete_binding_does_not_use_other_strategy(ready, monkeypatch):
    from agent.live_decision.high_score import tower_gnrpa

    monkeypatch.setattr(tower_gnrpa, 'resolve_rust_tower_stage',
                        Mock(side_effect=tower_gnrpa.RustTowerStageBindingMissing('unbound')))
    with pytest.raises(ValueError, match='stage_unbound'):
        ready.run(PROFILE, client_size=(720, 1280))
    assert ready.algorithm == PROFILE
    ready.click.assert_not_called()


def open_exam(battle, frame):
    opening = maa_host.tower_opening(battle.kernel, battle.loadout, frame, battle.deck_ids,
                                  item_uses=battle.item_uses, native=True)
    return tower.open_native_decision_box(PROFILE, battle.native_rules, opening, battle.loadout, [1],
        item_uses=battle.item_uses, statuses=(), rust_stage=battle.rust_stage)


def frame_for(battle):
    return TowerFrame('opening', battle.loadout.overview.turns, 'vocal', 0, 74, 0,
                      battle.deck_ids[:3], (), (0, 2))


@pytest.mark.parametrize(('layer', 'count'), [(23, 2), (26, 3), (21, 4)])
def test_use_visible_opening_count_without_hardcoded_draw_rule(ready, layer, count):
    # Temari has all three concrete floor bindings in the pinned Hiro data.
    ready.doc = document(layer, 'i_card-ttmr-1-000')
    ready.prepare(PROFILE)
    frame = replace(frame_for(ready), hand=ready.deck_ids[:count], playable=tuple(range(count)))
    box, session = open_exam(ready, frame)
    assert tuple(card.card_id for card in box.request.state.deck.hand) == frame.hand
    assert session.native.zone('hand') == [f'formation:{i}' for i in range(count)]
    assert len(session.native.zone('deck')) == len(ready.deck_ids) - count


@pytest.mark.parametrize('observed_recovery', [0, 2])
def test_floor23_next_search_uses_displayed_stamina_after_skip(ready, observed_recovery):
    from native_floor import synthetic_receipt

    ready.doc = document(23, 'i_card-fktn-3-002')
    ready.doc['produce_cards'][:4] = [dict(id='p_card-00-men-0_003', upgrade_count=0) for _ in range(4)]
    ready.prepare(PROFILE)
    frame = replace(frame_for(ready), hand=ready.deck_ids[:2], playable=(0, 1))
    box, session = open_exam(ready, frame)
    after_play, _ = synthetic_receipt(session, box, frame)
    assert after_play.stamina == frame.stamina - 2
    # Hiro predicts +2 for skipping, while this floor flags recovery as disabled.
    # Only an observed successor can settle the amount for the next search.
    after_skip, _ = synthetic_receipt(session, box, replace(after_play, playable=()),
                                      displayed={'stamina': after_play.stamina + observed_recovery})
    assert box.request.state.stamina == session.native.stamina == after_skip.stamina
    legal = session.legal_actions(box.request, after_skip)
    assert len(legal) > 1
    assert box.choose(box.request, legal) in legal
    assert ready.requests[-1]['snapshot']['stamina'] == after_skip.stamina


def cache_for(battle, tmp_path):
    cache = TowerLoadoutCache(tmp_path / 'idol-road', 101)
    battle.prepare(PROFILE, remember=cache)
    frame = frame_for(battle)
    cache.update_opening(frame)
    return cache, frame


def entry(monkeypatch, tmp_path, host, *, route=None, algorithm=PROFILE):
    import agent.route.bootstrap as bootstrap
    import agent.utils.local_data as local_data

    produce = load_produce_module()
    monkeypatch.setattr(bootstrap, '_process_instance', lambda _: {'created_at_100ns': 101})
    monkeypatch.setattr(local_data, 'DEFAULT_RUNTIME_ROOT', tmp_path)
    endpoint = dict(game=dict(pid=1234, observed_client_size=(720, 1280)))
    monkeypatch.setattr(produce, 'open_exam_host', lambda *_: (host, endpoint))
    monkeypatch.setattr(produce, '_advance_tower_floor', lambda _context, layer, _day: layer == 21)
    host.stops = []
    monkeypatch.setattr(produce, '_report_idol_road_stop', lambda _, phase, error: host.stops.append((phase, error)))
    host.settle_hiro_tower = Mock(return_value='next')
    override = {'IdolRoadRetryConfirm': {'max_hit': 2},
                'IdolRoadNavigate': {'custom_action_param': {'idol': '有村麻央'}}}
    context = SimpleNamespace(get_node_data=override.get)
    if route in ('dialog', 'settlement'):
        override['IdolRoadResumeBattle'] = {'custom_action_param': json.dumps(dict(algorithm=algorithm, resume=True))}
        context.override_pipeline = host.enable_tower = Mock(return_value=True)
        if route == 'settlement':
            return lambda: produce.IdolRoadResultContinue().run(context, SimpleNamespace(node_name='IdolRoadResumeRanking'))
        return lambda: produce.IdolRoadTap().run(context, SimpleNamespace(node_name='IdolRoadResumeSaved'))
    return lambda node, **opts: produce.IdolRoadPolicyBattle.run_challenge(
        context, node, dict(algorithm=algorithm, **opts))


@pytest.mark.parametrize('algorithm', ['rust-gnrpa', None], ids=['native', 'recommended'])
@pytest.mark.parametrize('mode', ['dialog', 'position', 'retry', 'settlement'])
def test_other_strategy_never_discards_an_active_engine_receipt(ready, monkeypatch, tmp_path, mode, algorithm):
    run = entry(monkeypatch, tmp_path, ready, route=mode, algorithm=algorithm)
    cache, frame = cache_for(ready, tmp_path)
    box, ready.native_session = open_exam(ready, frame)
    ready._tower_result_cache = cache
    ready.save_committed_exam(box.request, frame)
    cache.update_opening(None)
    prior = cache.path.read_bytes()
    ready.capture = lambda: None
    ready.observe_live = lambda _: SimpleNamespace(observation=frame)
    ready.poll = lambda read, _: read('dialog')
    ready.recognition = lambda *_: SimpleNamespace(box=(20, 40, 40, 50))
    if mode in ('dialog', 'settlement'):
        assert not run()
    elif mode == 'retry':
        assert not run('IdolRoadRetryConfirm', hiro=True, retry=True)
    else:
        assert not run('IdolRoadResumeBattle', resume=True)
    assert cache.path.read_bytes() == prior
    assert str(ready.stops[-1][-1]) == 'idol_road_engine_active_strategy_mismatch'
    ready.click.assert_not_called()
    ready.run_hiro_screen_tower.assert_not_called()
    ready.settle_hiro_tower.assert_not_called()


def test_finished_engine_attempt_allows_recommended_dialog(ready, monkeypatch, tmp_path):
    resume = entry(monkeypatch, tmp_path, ready, route='dialog', algorithm=None)
    cache, _ = cache_for(ready, tmp_path)
    cache.finish()
    ready.poll = lambda read, _: read('dialog')
    ready.recognition = lambda *_: SimpleNamespace(box=(20, 40, 40, 50))
    assert resume()
    ready.click.assert_called_once()
    ready.enable_tower.assert_called_once()


def retry_sheet(monkeypatch, battle, *, cost=False, selected=True):
    image = np.zeros((1280, 720, 3), np.uint8)
    image[861:924, 27:693] = (0, 165, 255)
    image[873:886, 53:220] = 255
    image[930:1160, 27:693] = 255
    if selected:
        image[1028:1045, 380:399] = (0, 165, 255)
    rows = [('以下のアイテムを獲得しました', (191, 756, 368, 33)), ('再挑戦確認', (53, 873, 167, 38)),
            ('ステージを再挑戦しますか?', (53, 961, 306, 24)), ('同じ編成で再挑戦', (408, 1023, 200, 28))]
    if cost:
        rows.append(('チケットを消費', (80, 1080, 150, 25)))
    battle.ocr = lambda *_, **kw: [SimpleNamespace(text=text, box=box) for text, box in rows]
    battle.capture = lambda: image
    battle.target = lambda *_: (499, 1148, 49, 29)
    monkeypatch.setattr(guard, 'check_tap', lambda *_: None)
    return image


def retry_record(cache, loadout, *, limit=3):
    attempts = TowerAttempts(cache.directory, limit)
    result = SimpleNamespace(rank=5, score=111)
    attempts.hiro_result(loadout, result, stars=0, receipt=cache.active_id(), series=cache.retry_series_id())
    return attempts


@pytest.mark.parametrize('mode', ['start', 'retry', 'opening', 'position'])
def test_registered_entry_uses_native_engine_and_visible_slots(ready, mode, monkeypatch, tmp_path):
    battle = ready
    run = entry(monkeypatch, tmp_path, battle)
    expected_clicks = []
    cache = TowerLoadoutCache(tmp_path / 'idol-road', 101)
    node, params = 'IdolRoadStart', dict(hiro=True)
    image = 'formation'
    if mode == 'start':
        expected_clicks = ['challenge']
        battle.target = lambda *_: (100, 100, 40, 30)
        battle.formation_ocr = lambda _: ()
        monkeypatch.setattr(tower, 'read_formation_overview', lambda _: battle.loadout.overview)
        monkeypatch.setattr(tower, 'tower_entry_header', lambda _: None)
    else:
        cache, frame = cache_for(battle, tmp_path)
        battle.requests.clear()
        if mode == 'retry':
            node, params = 'IdolRoadRetryConfirm', dict(hiro=True, retry=True)
            expected_clicks = ['retry-same-formation', 'retry-confirm']
            retry_record(cache, battle.loadout)
            image = retry_sheet(monkeypatch, battle)
        else:
            node, params = 'IdolRoadResumeBattle', dict(resume=True)
            if mode == 'position':
                box, battle.native_session = open_exam(battle, frame)
                battle._tower_result_cache = cache
                battle.save_committed_exam(box.request, frame)
                assert cache.committed_position()['algorithm'] == PROFILE
                cache.update_opening(None)
            battle.capture = lambda: image
            battle.observe_live = lambda _: SimpleNamespace(observation=replace(frame, frame_id='new'))
            monkeypatch.setattr(hand_slots, 'card_letters', lambda _: (1, 2, 3))

    battle.stable_tower_opening = lambda: lambda _: SimpleNamespace(observation=frame_for(battle))
    battle.poll = lambda read, purpose: read(image)
    results = []

    def drive(host, box, legal, *, label, **kwargs):
        assert label == 'tower-21'
        candidates = legal(box.request)
        assert sorted(a.source_slot for a in candidates if a.kind is ActionKind.PLAY_CARD) == [0, 2]
        results.append(box.choose(box.request, candidates))
        return SimpleNamespace(rank=1, score=20000)

    monkeypatch.setattr(maa_exam, 'run_maa_exam', drive)
    assert run(node, **params), battle.stops
    assert [c.kwargs['purpose'] for c in battle.click.call_args_list] == expected_clicks
    assert results[0].card_instance_id == 'formation:0'
    assert [r['command'] for r in battle.requests] == ['capabilities', 'public']
    request = battle.requests[-1]
    assert 'seed' not in request and request['stage']['gimmick'] == battle.native_rules.stage.identity
    assert request['snapshot']['hand'][0]['customizeGrowEffectIds'] == [
        'g_effect-effect_add-e_effect-exam_parameter_buff-02']
    assert cache.load(require_verified=True)[0].document == battle.doc
    battle.run_hiro_screen_tower.assert_not_called()


@pytest.mark.parametrize('problem', ['none', 'unbound', 'wrong-idol', 'worker', 'no-receipt'])
def test_saved_dialog_checks_active_game_and_engine_before_tap(ready, monkeypatch, tmp_path, problem):
    resume = entry(monkeypatch, tmp_path, ready, route='dialog')
    if problem == 'wrong-idol':
        ready.doc = document(21, 'i_card-ttmr-1-000')
        ready.prepare(PROFILE, cached=engine.engine_formation(ready.doc, tower_game_day()))
        cache = TowerLoadoutCache(tmp_path / 'idol-road', 101)
        cache.save_engine(ready.loadout)
        cache.update_opening(frame_for(ready))
    elif problem != 'unbound':
        cache_for(ready, tmp_path)
    if problem == 'worker':
        monkeypatch.setattr(worker, 'events', Mock(return_value=[]))
    if problem == 'no-receipt':
        ready.click.side_effect = [None]
    ready.poll = lambda read, _: read('dialog')
    ready.recognition = lambda *_: SimpleNamespace(box=(20, 40, 40, 50))
    assert resume() is (problem == 'none')
    assert ready.click.call_count == int(problem in ('none', 'no-receipt'))
    assert ready.enable_tower.call_count == int(problem == 'none')


@pytest.mark.parametrize('problem', ['unbound', 'position', 'actor', 'day', 'old', 'missing-retry',
                                     'unknown-deck', 'replaced-attempt'])
def test_no_screen_fallback_or_replay_of_unverified_cache(ready, monkeypatch, tmp_path, problem):
    run = entry(monkeypatch, tmp_path, ready)
    cache, frame = cache_for(ready, tmp_path)
    if problem in ('position', 'unknown-deck', 'replaced-attempt'):
        box, ready.native_session = open_exam(ready, frame)
        ready._tower_result_cache = cache
        ready.save_committed_exam(box.request, frame)
        raw = json.loads(cache.path.read_bytes())
        if problem == 'unknown-deck':
            raw['committed_position']['unknown_deck'] = 1
        elif problem == 'replaced-attempt':
            raw['active'] = 'different-receipt'
        cache.path.write_text(json.dumps(raw), encoding='utf8')
        ready.capture = lambda: None
        ready.observe_live = lambda _: SimpleNamespace(observation=replace(frame, score=int(problem == 'position')))
    elif problem in ('unbound', 'missing-retry'):
        cache.finish()
    elif problem == 'old':
        loadout = ready.loadout
        cache.save(IdolRoadLoadout(loadout.overview, loadout.idol, loadout.cards), {}, (), None)
        cache.update_opening(frame)
    elif problem == 'actor':
        ready.doc = document(21, 'i_card-ttmr-1-000')
        cache.save_engine(engine.engine_formation(ready.doc, tower_game_day())[0])
        cache.update_opening(frame)
    else:
        monkeypatch.setattr(engine, 'tower_game_day', lambda: '2001-01-01')
    prior = cache.path.read_bytes()
    if problem == 'missing-retry':
        assert not run('IdolRoadRetryConfirm', hiro=True, retry=True)
    else:
        assert not run('IdolRoadResumeBattle', resume=True)
    assert cache.path.read_bytes() == prior
    ready.click.assert_not_called()
    ready.run_hiro_screen_tower.assert_not_called()


@pytest.mark.parametrize('issue', ['fee', 'not-selected', 'limit', 'no-result', 'lost-ok', 'duplicate'])
def test_retry_needs_same_result_selection_and_independent_receipts(ready, tmp_path, monkeypatch, issue):
    cache, _ = cache_for(ready, tmp_path)
    attempts = TowerAttempts(cache.directory, 3)
    if issue != 'no-result':
        attempts = retry_record(cache, ready.loadout, limit=1 if issue == 'limit' else 3)
    image = retry_sheet(monkeypatch, ready, cost=issue == 'fee', selected=issue != 'not-selected')

    def poll(read, purpose):
        found = read(image)
        if found is None:
            raise ValueError('unconfirmed')
        return found

    ready.poll = poll
    ready.click.side_effect = [12, None if issue == 'lost-ok' else 12]
    expected = dict(fee='shows_cost', limit='limit_reached', **{'not-selected': 'unconfirmed',
                    'no-result': 'resume_unverified', 'lost-ok': '缺少点击回执', 'duplicate': 'resume_unverified'})
    with pytest.raises(ValueError, match=expected[issue]):
        ready.run(PROFILE, client_size=(720, 1280), attempts=attempts, saved=(cache, True))
    assert ready.click.call_count == {'not-selected': 1, 'lost-ok': 2, 'duplicate': 2}.get(issue, 0)
    if issue in ('lost-ok', 'duplicate'):
        with pytest.raises(ValueError, match='resume_unverified'):
            ready.run(PROFILE, client_size=(720, 1280), attempts=attempts, saved=(cache, True))
        assert ready.click.call_count == 2


@pytest.mark.parametrize('changed', [False, True])
def test_retry_via_formation_rechecks_customizations_before_challenge(ready, tmp_path, monkeypatch, changed):
    cache, frame = cache_for(ready, tmp_path)
    attempts = retry_record(cache, ready.loadout)
    sheet = retry_sheet(monkeypatch, ready)
    if changed:
        ready.doc = deepcopy(ready.doc)
        ready.doc['produce_cards'][0].pop('customizes')
    ready.poll = lambda read, purpose: read(sheet if purpose.startswith('same-formation-') else purpose)
    ready.stable_tower_opening = lambda: lambda image: (
        SimpleNamespace(observation=frame) if image == 'opening-hud' else None)
    ready.formation_ocr = lambda _: ()
    monkeypatch.setattr(tower, 'read_formation_overview', lambda _: ready.loadout.overview)
    monkeypatch.setattr(tower, 'tower_entry_header', lambda _: None)
    ready.run_live_exam = Mock(return_value='arrived')
    opts = dict(client_size=(720, 1280), attempts=attempts, saved=(cache, True))
    if changed:
        with pytest.raises(ValueError, match='编成已改变'):
            ready.run(PROFILE, **opts)
        ready.run_live_exam.assert_not_called()
    else:
        assert ready.run(PROFILE, **opts) == 'arrived'
        assert cache.opening_matches(frame)
    assert [c.kwargs['purpose'] for c in ready.click.call_args_list] == (
        ['retry-same-formation', 'retry-confirm'] + ([] if changed else ['challenge']))


@pytest.fixture
def creation(ready):
    # A direct creator, same two visible cards, fixed items and
    # memory effects. Include a copy of the first possible result in the deck.
    doc = document(26, 'i_card-hmsz-3-020')
    doc['produce_cards'][:4] = [dict(id=cid, upgrade_count=1) for cid in (
        'p_card-00-sup-3_027', 'p_card-00-sup-3_024', 'p_card-01-act-1_036', 'p_card-01-act-1_022')]
    doc.update(max_stamina=67, starting_stamina=67, score_bonus_permils={'1': 42790, '2': 10310, '3': 23620},
               produce_item_ids=['pitem_01-3-341-0', 'pitem_00-3-010-0', *doc['produce_item_ids']])
    ready.prepare(PROFILE, cached=engine.engine_formation(doc, tower_game_day()))
    frame = TowerFrame('before', 16, 'vocal', 0, 67, 0, ('253', '247'), (), (0, 1))
    box, session = open_exam(ready, frame)
    legal = session.legal_actions(box.request, frame)
    action, = [a for a in legal if a.kind is ActionKind.PLAY_CARD and a.source_slot == 1]
    ready.native_session = session
    ready.live_screen = SimpleNamespace(observation=frame)
    ready.action_feedback = Mock()
    driver = maa_exam.MaaExam(SimpleNamespace(), ready, box, None)
    frame = replace(frame, frame_id='tower-frame-5')
    refreshed = SimpleNamespace(screen=SimpleNamespace(observation=frame))
    assert driver.refresh_live(refreshed, idle=True) is box.request
    assert ready.live_screen.observation.frame_id != box.request.snapshot_id
    box.bind_host_action(box.request, action, legal)
    ready.sequence = 9
    driver.action_taps = 2
    driver.last_job = 112
    return driver, frame, replace(frame, frame_id='fresh', hand=('253', '379'), stamina=64)


def test_creation_rejects_duplicate_maa_job(creation):
    driver, _, _ = creation
    driver.exam = SimpleNamespace(DESELECT_TAP=(1, 1), SKIP_BUTTON=SimpleNamespace(center=(2, 2)))
    driver.host.click.side_effect = [driver.last_job]
    with pytest.raises(ValueError, match='receipt_mismatch'):
        driver.tap(250, 1020)
    assert not driver.pending_tower_creation() and driver.last_job is None
    assert driver.host.click.call_count == 1


def test_creation_does_not_bind_changed_dispatch_reading(creation):
    driver, prior, _ = creation
    for frame in (replace(prior, stamina=66), replace(prior, hand=('253', '379')), replace(prior, playable=(0,))):
        driver.host.live_screen = SimpleNamespace(observation=frame)
        with pytest.raises(ValueError, match='receipt_mismatch'):
            driver.confirm((10, 10, 20, 20))
        assert driver.host.card_confirmation is None and not driver.pending_tower_creation()


def test_creation_waits_for_real_confirmation_and_new_visible_card(creation):
    driver, prior, fresh = creation
    session, box = driver.host.native_session, driver.box
    before, action = box.request, box.pending_action
    original = session.native.export_json()
    expected = session._fork(before, action, None)
    # Hiro samples one card on its private trial. Only the actual receipt binds the visible face.
    survivor, generated = expected.zone('hand')
    assert survivor == 'formation:0' and expected.stamina == 64
    assert generated.startswith('gen-') and generated not in {c.instance_id for c in before.state.deck.all_cards}
    wire, grade = expected.card_info(generated)[:2]
    assert f'{wire}@{grade}' in session._played_creation_pool(action)
    assert expected.zone('deck') == session.native.zone('deck')
    assert session.native.export_json() == original and session.candidate is None
    driver.last_job = None
    with pytest.raises(ValueError, match='缺少点击回执'):
        driver.confirm((10, 10, 20, 20))
    assert driver.host.card_confirmation is None
    assert session.observe_frame(before, action, fresh, confirmed_card=True, previous_frame=prior) is None
    driver.last_job = 112
    driver.confirm((10, 10, 20, 20))
    assert session.observe_frame(before, action, fresh, previous_frame=prior) is None
    assert driver.pending_tower_creation()
    assert session.committed_position(before) is None
    from agent.live_decision.live_core.ports import Attempt, NativePort

    port = object.__new__(NativePort)
    port.bridge = driver
    port.host = driver.host
    # SELECT can linger until the recheck. Only the new card has changed so far.
    port.recognize = lambda frame: SimpleNamespace(screen=SimpleNamespace(observation=frame))
    port.sleep = lambda _: None
    port.capture = Mock(return_value=replace(fresh, stamina=prior.stamina))
    port.dialog_top = lambda _: None
    port.attempt = Attempt('play:0', 0., card_point=(20, 20), phases={'card-confirm'})
    port.clock = lambda: 3.
    port.selects = lambda _: ((20, 130),)
    port.tap = lambda *_args, **_kwargs: pytest.fail('retapped')
    port.animation(prior)
    port.capture.assert_called_once_with()
    assert driver.last_job == 112 and driver.pending_tower_creation()
    for frame in (replace(fresh, frame_id='before'), replace(fresh, frame_id=prior.frame_id),
                  replace(fresh, frame_id=driver.host.frame_id), replace(fresh, hand=('253',)),
                  replace(fresh, hand=('253', '378')),  # unupgraded form
                  replace(fresh, hand=('253', '247')),  # not in the pool
                  replace(fresh, hand=('379', '253')), replace(fresh, hand=('253', '379', '29')),
                  replace(fresh, hand=('29', '379')), replace(fresh, stamina=65), replace(fresh, turns=15),
                  replace(fresh, estimated_upgrade_slots=frozenset({1}))):
        assert session.observe_frame(before, action, frame, confirmed_card=True, previous_frame=prior) is None
    for mismatched in (None, replace(prior, frame_id='other'), replace(prior, stamina=65)):
        assert session.observe_frame(before, action, fresh, confirmed_card=True, previous_frame=mismatched) is None
    assert session.native.export_json() == original
    assert session.candidate is None


@pytest.mark.parametrize('face', ['379', '29'])
def test_creation_uses_actual_pool_member_without_taking_from_deck(creation, face):
    driver, prior, fresh = creation
    box = driver.box
    session = driver.host.native_session
    before, action = box.request, box.pending_action
    driver.confirm((10, 10, 20, 20))
    original = session.native.export_json()
    host = driver.host
    host.sequence = 11
    host.image = np.zeros((8, 8, 3), np.uint8)
    fresh = replace(fresh, frame_id=host.frame_id, hand=('253', face))
    host.read_overlapping_forms = Mock(side_effect=AssertionError('cannot infer a random result from the deck'))
    for image, read in ((host.image.copy(), fresh), (host.image, replace(fresh, frame_id='tower-frame-7'))):
        assert host.observe_native_successor(
            image, before, action, SimpleNamespace(observation=read), prior, confirmed=True) is None
    step = host.observe_native_successor(
        host.image, before, action, SimpleNamespace(observation=fresh), prior, confirmed=True)
    assert step and session.native.export_json() == original
    box.observe_transition(before.state, action, step)
    assert not driver.pending_tower_creation()
    after = box.request.state.deck
    assert after.hand[0] == before.state.deck.hand[0]
    assert after.hand[-1].card_id == face and after.hand[-1].upgraded
    assert after.hand[-1].instance_id not in {card.instance_id for card in before.state.deck.all_cards}
    assert after.draw_pile == before.state.deck.draw_pile
    assert session.native.zone('lost') == [action.card_instance_id]
    assert ('play', 1) in session.native.legal_actions()
    assert session.unread_formation_cards == 0
    choices = session.legal_actions(box.request, fresh)
    box.choose(box.request, choices)
    request = driver.host.requests[-1]
    assert request['command'] == 'public' and request['legal'] == [0, 1, -1]
    assert request['snapshot']['hand'][1]['id'] == {'379': 'p_card-01-act-1_036', '29': 'p_card-01-act-1_022'}[face]
