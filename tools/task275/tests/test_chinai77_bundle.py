"""Rule 77 bundle boundaries, independent screen evidence and confirmed vinegar."""
import json
from types import SimpleNamespace

import pytest
from chinai77_native_fixture import runtime, _opening, campaign  # noqa: F401

from agent.route.chinai77_bundle import Bundle, public_menu, final_scores
from agent.route.chinai77_policy import resource_root
from agent.route.chinai77_briefing import observed_percent


def test_screen_rates_require_a_complete_independent_read():
    inputs = dict(calculated=(1400, 1800, 1290), panel=dict(Vo=1400), briefing=dict(settled=dict(Da=1800, Vi=1290)))
    assert observed_percent(inputs) is None
    inputs['panel'].update(Da=1800, Vi=1290)
    assert observed_percent(inputs) == [140, 180, 129]
    inputs['briefing']['settled']['Da'] = 1900
    with pytest.raises(ValueError, match='倍率'):
        observed_percent(inputs)


@pytest.mark.parametrize('task', [
    dict(t='offer', cands=[['pdrink_01', 0], ['p_card-new', 1]]),
    dict(t='target', cands=[['p_card-new', 1]]),
    dict(t='change_confirm', new='p_card-new'),
    dict(t='shop'), dict(t='interval'), dict(t='interval_target'),
])
def test_hif8_does_not_encode_an_unknown_card_as_an_empty_offer(task):
    from agent.route.chinai77_hif8_worker import _check_cards

    game = SimpleNamespace(_deck=lambda: [], s=dict(queue=[task], memory_cards={},
                           shop=dict(shelf=[None, dict(what='card', id='p_card-new', up=1)])))
    with pytest.raises(ValueError, match='unknown card'):
        _check_cards(game, {('p_card-other', 0)})
    _check_cards(game, {('p_card-new', 0), ('p_card-new', 1)})


def test_hif8_resume_rejects_missing_or_different_event_history():
    from agent.route.chinai77_hif8 import Hif8Menu
    from agent.route.chinai77_bundle import MODEL

    actor = object.__new__(Hif8Menu)
    actor.data = dict(model=MODEL, calls=1, stages=dict(selection=1), roster=dict(idol='a'),
                      start=dict(formation=dict(idol='a')), last=dict(model=MODEL, day=1, stage='selection'))
    with pytest.raises(ValueError, match='回执'):
        actor._check_saved()
    actor.data['prior'] = dict(progress=dict(day=1, stage='selection', carried={}, evidence={}),
                               ev=dict(stage='selection', day=1, events=[]))
    actor._check_saved()
    actor.data['prior']['ev']['day'] = 2
    with pytest.raises(ValueError, match='回执'):
        actor._check_saved()
    actor.data['prior']['ev']['day'] = 1
    actor.data['roster']['idol'] = 'other'
    with pytest.raises(ValueError, match='回执'):
        actor._check_saved()


def test_hif8_checks_the_required_selection_panel_before_start():
    from agent.route.chinai77_hif8 import Hif8Menu

    actor = object.__new__(Hif8Menu)
    actor.campaign = SimpleNamespace(tracker=object())
    actor.data = dict(calls=0)
    actor.started = False
    with pytest.raises(ValueError, match='面板 04'):
        actor.confirm_formation(dict(account={}))


def test_hif8_receipt_counts_do_not_promote_previews_or_double_count_a_resume():
    from agent.route.chinai77_hif8 import PROFILE, Hif8Menu

    ns = SimpleNamespace
    actor = object.__new__(Hif8Menu)
    actor.data = {}
    step = ns(seq=17, decision=ns(plugin=PROFILE, action=ns(kind=ns(value='ProduceNext'))),
              observation=ns(page=ns(name='ACTION_SELECT')), execution=ns(ok=True, taps=[(3, 1)]),
              observations_after=[ns(page=ns(name='TRANSITION')), ns(page=ns(name='CONSULT'))])
    actor.note_execution(step, 'qualify')
    actor.note_execution(step, 'qualify')
    step.seq = 22
    step.execution = ns(ok=False, taps=[])
    actor.note_execution(step, 'qualify')
    step.decision.action.kind.value = 'Wait'
    step.seq = 23
    actor.note_execution(step, 'qualify')
    assert actor.data['executions']['qualify'] == dict(last_seq=22, receipts=2, with_taps=1, succeeded=1,
                                                       page_changes=1, failed=1)


@pytest.mark.parametrize('stage,n,capacity,expected', [
    ('selection', 3, 3, [1]), ('selection', 4, 4, [1]), ('selection', 3, 4, [0, 1]),
    ('interval', 4, 4, [0, 1]),
])
def test_public_menu_keeps_original_slots_and_no_future_tasks(stage, n, capacity, expected):
    task = 'interval' if stage == 'interval' else 'shop'
    state = dict(produce_id='produce-008' if stage == 'interval' else 'produce-007',
                 queue=[dict(t=task, after=['later']), dict(t='later')], rng=123,
                 drinks=['a'] * n, drink_limit=capacity, shop=dict(shelf=[dict(what='drink')]),
                 auditions=dict(mid1=dict(score=77, seed=123, after_base=dict(star=5))))
    game = SimpleNamespace(s=state, options=lambda: [dict(buy=0), dict(leave=True), dict(disabled=True)],
                           _deck=lambda: [])
    row = public_menu(stage, game, [0, 1, 2])
    assert row['slots'] == expected
    assert row['state']['queue'] == [dict(t=task)] and 'rng' not in row['state']
    assert row['state']['auditions'] == dict(mid1=dict(score=77))
    if expected == [1]:
        with pytest.raises(ValueError, match='no executable'):
            public_menu(stage, game, [0])


@pytest.fixture
def bundle():
    folder = resource_root().parent / 'chinai-hif8/Chinai-GKH'
    if not folder.is_dir():
        pytest.skip('requires the optional local HIF8/V3 pack')
    return Bundle(folder)


def test_bundle_rates_and_strict_menu_identity(bundle, monkeypatch):
    frame = json.loads((bundle.root / 'exam/example.json').read_bytes())
    assert bundle.exam(frame)['rates']['status'] == 'unchecked'
    with pytest.raises(ValueError, match='hold'):
        bundle.exam(frame, [1, 2, 3])
    req = json.loads((bundle.root / 'policy/hif8_example.json').read_bytes())
    monkeypatch.setattr(bundle, '_call', lambda *args: dict(model='resource06-deal', slot=0))
    with pytest.raises(ValueError, match='invalid HIF8'):
        bundle.menu(bundle.root, **req)
    del req['observation']['hunt']
    with pytest.raises(ValueError, match='hunt'):
        bundle.menu(bundle.root, **req)


@pytest.mark.parametrize('panel', [{}, dict(Vo=1400, Da=1800, Vi=1300)])
def test_v3_never_searches_on_unverified_rates(runtime, campaign, bundle, monkeypatch, panel):
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    monkeypatch.setattr(campaign, 'strict', True)
    monkeypatch.setattr(campaign, 'opening', bundle)
    campaign.details['exam_inputs'] = dict(r1=dict(panel=panel))
    box, session, frame, stats = _opening(runtime, 'produce-008', 'mid1', campaign)
    with pytest.raises(ChinaiAcceptanceError):
        box.choose(box.request, session.legal_actions(box.request, frame))
    assert stats['last']['rates'] == ('hold' if panel else 'unchecked')
    assert stats['opening_v3'] == stats['host'] == stats['gkms77'] == 0
    assert box._policy._worker is None


def test_ranking_is_weighted_once_and_estimate_is_optional():
    assert final_scores('r1', 275955) == dict(raw_score=229963, raw_source='inverted_exact',
        ranking_points=275955, model_estimate=None, raw_minus_estimate=None)
    assert final_scores('r2', 324316, 324310)['raw_minus_estimate'] == 6
    assert final_scores('r1', 5)['raw_score'] is None
    for raw in range(500):
        assert final_scores('r1', raw * 6 // 5)['raw_score'] == raw
    for invalid in (None, False, -1):
        with pytest.raises(ValueError):
            final_scores('r2', invalid)


def test_full_hand_prompt_keeps_both_zones_and_copy_counts(bundle, monkeypatch):
    frame = json.loads((bundle.root / 'exam/example.json').read_bytes())
    for i in (3, 4):
        frame['hand'].append(dict(frame['deck'].pop(), p=int(i == 4)))
    frame['legal'].append(['play', 4])
    a, b = frame['deck'][:2]
    frame['deck'], frame['grave'] = [a, b, a], [a]
    prompt = dict(action=['drink', 1], deck=frame['deck'], grave=frame['grave'])
    rates = [x // 10 for x in frame['exam']['permil']]
    original = json.dumps(frame)
    reply = bundle.exam(frame, rates, prompt)
    assert 'action' not in reply and json.dumps(frame) == original
    assert sorted(t['copies'] for t in reply['targets']) == [1, 1, 2]
    assert all(t['estimate'] == 'full_hand_leave_one_out' for t in reply['targets'])
    monkeypatch.setattr(bundle, '_call', lambda *args: reply)
    reply['targets'][-1]['copies'] += 1
    with pytest.raises(ValueError, match='identity'):
        bundle.exam(frame, rates, prompt)


def test_v3_rechecks_prompt_against_original_snapshot(runtime, campaign, monkeypatch):
    calls = []

    def exam(frame, percent, prompt=None):
        calls.append((frame, percent, prompt))
        if prompt is None:
            return dict(action=['drink', 0], rates=dict(status='matched'))
        assert prompt['action'] == ['drink', 0] and len(prompt['deck']) == 2
        return dict(targets=[dict(zone='deck', card=prompt['deck'][1])], rates=dict(status='matched'))

    monkeypatch.setattr(campaign, 'strict', True)
    monkeypatch.setattr(campaign, 'opening', SimpleNamespace(version='v3', exam=exam))
    campaign.details['exam_inputs'] = dict(r1=dict(panel=dict(Vo=1400, Da=1800, Vi=1290)))
    box, session, frame, stats = _opening(runtime, 'produce-008', 'mid1', campaign, drinks=((3, '22'),), draw=('25', '27'))
    request = box.request
    drink = box.choose(request, session.legal_actions(request, frame))
    assert drink.source_slot == 3
    session.confirmed_drink = request.snapshot_id, drink
    menu = session.pending_choice(request, drink)
    session.confirmed_drink = 'stale', drink
    with pytest.raises(ValueError, match='unconfirmed'):
        box._policy.select_cards(menu)
    session.confirmed_drink = request.snapshot_id, drink
    assert box._policy.select_cards(menu)[0] in {c.instance_id for c in menu.cards}
    assert len(calls) == 2 and calls[0][:2] == calls[1][:2]
    assert box._policy.choice_source == 'opening_v3_retrieval'
    assert box._policy._worker is None


def test_restored_v3_drink_requires_a_complete_panel_before_selecting(runtime, campaign, monkeypatch):
    from dataclasses import asdict, replace
    from unittest.mock import Mock

    from agent.live_decision import idol_road_choice as panel
    from agent.route.hiro_hif_exam import HifMaaExam
    from agent.route.chinai77_policy import IDOL, PROFILE
    from agent.route.chinai77_strict import ChinaiAcceptanceError
    from agent.live_decision.high_score.contracts import ActionKind
    from agent.live_decision.high_score.decision_box import open_native_decision_box

    calls = []

    def exam(frame, percent, prompt=None):
        calls.append(prompt)
        if prompt is None:
            return dict(action=['drink', 0], rates=dict(status='matched'))
        assert prompt['action'] == ['drink', 0] and len(prompt['deck']) == 2
        return dict(targets=[dict(zone='deck', card=prompt['deck'][0])], rates=dict(status='matched'))

    monkeypatch.setattr(campaign, 'strict', True)
    monkeypatch.setattr(campaign, 'opening', SimpleNamespace(version='v3', exam=exam))
    campaign.details['exam_inputs'] = dict(r1=dict(panel=dict(Vo=1400, Da=1800, Vi=1290)))
    box, original, frame, stats = _opening(runtime, 'produce-008', 'mid1', campaign,
                                          drinks=((3, '22'),), draw=('27', '25'))
    saved = original.committed_position(box.request)
    drink = box.choose(box.request, original.legal_actions(box.request, frame))
    assert drink.source_slot == 3
    pending = dict(action=dict(asdict(drink), kind=drink.kind.value), run='old',
                   taps=[dict(phase='drink-open', job=11, run='old')], job=11, confirmed=False)
    saved.update(run='old', frame_id=frame.frame_id, pending=pending, boxes=[])
    campaign.battle.dispatched(saved)
    assert not stats['progress'].get('dispatched')
    pending['taps'].append(dict(phase='drink-use', job=12, run='old'))
    campaign.battle.dispatched(saved)
    prior = replace(frame, frame_id='old:' + frame.frame_id)
    loadout = SimpleNamespace(idol=SimpleNamespace(idol_card_id=IDOL),
                              overview=SimpleNamespace(multiplier_permils=original.multipliers))
    box, session = open_native_decision_box(PROFILE, original.rules, None, loadout, [], item_uses={},
                                           statuses={}, exam=original.exam, resumed=(saved, prior))
    host = HifMaaExam.__new__(HifMaaExam)
    host.native_session, host._restored_exam_box = session, box
    host.bind_dispatched_exam_action(prior, saved)
    assert session.confirmed_drink == (box.request.snapshot_id, drink)
    assert stats['progress']['dispatched'] == 1 and stats['opening_v3'] == 1
    menu = session.pending_choice(box.request, drink)
    visible, image = ['25', None], object()
    boxes = panel.CHOICE_BOXES[:2]
    button = (310, 1130, 100, 44)
    # This image carries no pixels. Exercise the separate panel reader as
    # well as the button locator, including a lost panel after the first tap.
    controls = None
    monkeypatch.setattr(panel, 'battle_choice_buttons', lambda frame: controls if frame is image else None)
    monkeypatch.setattr(panel, 'low_move_layout', lambda _: False)
    monkeypatch.setattr(panel, 'hif_choice_grid', lambda *args, **kw: boxes)
    monkeypatch.setattr(panel, '_choice_selected_slot', lambda *_: 0)
    view = SimpleNamespace(algorithm=PROFILE, native_session=session, context=None, client_size=(480, 854),
                           frame_id='choice', log=Mock(), pending_record=saved, write_pending_record=Mock(),
                           capture=lambda: image, choice_card_id=lambda _, b, i, gallery: visible[i],
                           click=Mock(side_effect=[41, 42]), poll=lambda read, _: read(image))

    def execute():
        return panel.execute_native_choice(view, image, menu, ActionKind.MOVE_CARD,
                                           confirm=lambda _: button)

    with pytest.raises(ChinaiAcceptanceError, match='incomplete'):
        execute()
    view.click.assert_not_called()
    assert calls == [None]
    visible[1] = '27'
    with pytest.raises(ValueError, match='idol_road_native_choice_slot_changed'):
        execute()
    assert view.click.call_count == 1 and view.click.call_args.args == (panel._center(boxes[0]),)
    assert pending['choice_progress']['steps']['preview-0']['job'] == 41
    controls = None, button
    receipt = execute()
    assert receipt.job_id == 42 and execute() == receipt
    assert view.click.call_args.args == (panel._center(button),)
    assert len(calls) == 2 and view.click.call_count == 2
    pending['choices'] = [asdict(receipt)]
    campaign.battle.dispatched(saved)
    campaign.battle.dispatched(saved)
    assert stats['progress']['choice_proposals'] == dict(opening_v3_retrieval=1)
    assert stats['progress']['choice_receipts'] == stats['progress']['dispatched'] == 1
    assert not stats['progress'].get('observed_transitions')


def test_hif8_uses_the_selected_model_interpreter_for_a_site_free_encoder(tmp_path, monkeypatch):
    from agent.route import chinai77_hif8 as host
    from agent.route.chinai77_bundle import replay_menu

    # The embedded runtime's _pth can force site loading even with -S.
    # The selected HIF8 virtual environment must serve both encoder entry points.
    python = tmp_path / 'model interpreter' / 'python.exe'
    calls = []

    def stream(argv, cwd):
        assert cwd == tmp_path
        calls.append(argv)
        return SimpleNamespace(send=None, receive=lambda: dict(ready=True), close=lambda: None)

    def encode(argv, request):
        calls.append(argv)
        return dict(slots=request[0]['slots'])

    monkeypatch.setattr(host, '_Stream', stream)
    (tmp_path / 'policy').mkdir()
    example = (tmp_path / 'policy' / 'hif8_example.json')
    example.write_text('{}', encoding='utf-8')
    result = dict(slot=2, logits=[1.0])
    example.with_name('hif8_example_expected.json').write_text(json.dumps(result), encoding='utf-8')
    bundle = SimpleNamespace(root=tmp_path, menu=lambda *a, **kw: result, _call=encode)
    actor = object.__new__(host.Hif8Menu)
    actor.actor = actor.encoder = None
    actor.python, actor.bundle = python, bundle
    actor.bind(SimpleNamespace(details={}))
    actor.close()
    assert len(calls) == 2
    assert all(argv[0] == str(python) for argv in calls)
    assert calls[1][1:4] == ['-I', '-B', '-S']
    state = dict(step=1, formation={}, at_start={}, rest_up=0, lesson_pp_up=0, log=[], event_up={})
    history = [dict(stage='selection', state=state, slots=[2])]
    assert replay_menu(bundle, python, history) == result
    assert calls[2][:4] == [str(python), '-I', '-B', '-S']
    with pytest.raises(ValueError, match='local Python interpreter'):
        replay_menu(bundle, 'python.exe', history)
    assert len(calls) == 3
