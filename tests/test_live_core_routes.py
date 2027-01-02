"""Offline handoff tests on the local page handlers, with no Maa endpoint."""

import json
from copy import deepcopy
from types import SimpleNamespace as Obj

import pytest

from agent.route import cultivation_run as route
from agent.route.campaign_entry import _trace_run, presentation_mode, selected_presentation_mode
from agent.route.cultivation_dispatch import RouteReceipts
from agent.live_decision.live_core.device import DispatchReceipt


def _page(name, **fields):
    return Obj(name=name, fields=fields)


class Device:
    name = 'offline'

    def __init__(self):
        self.report = dict(starts={})
        self.context = object()
        self.last_dispatch = None
        self.taps, self.writes = [], []
        self.route_receipts = RouteReceipts(self, self.report, lambda: self.writes.append(deepcopy(self.report)))

    def tap(self, x, y):
        self.taps.append((x, y))
        self.last_dispatch = DispatchReceipt('succeeded', 1, 'post_click', (x, y), len(self.taps))

    @staticmethod
    def authorise():
        return True


def _runtime(tmp_path, mode, play, *, explicit=None, reward='hiro', difficulty=None, retry=False,
             nia_auditions=None, report=None, review_hajime_deck=False):
    events = []
    frame = Obj(img=object(), boxes=[], texts=[])
    device = Device()
    if report:
        device.report.update(report)
    rt = Obj(device=device, raw_device=device, clock=lambda: 0., sleep=lambda _: None,
             screen=Obj(frame=frame, shot=lambda: frame), classify=lambda _: _page('unknown'), interrupts=())
    trace = route._Trace(tmp_path, mode, events.append, None)
    trace.native_position = tmp_path / 'native-exam.json'
    trace.produce_run_id = 'test'
    _, core = route._new_runtime(rt, trace, mode=mode, difficulty=difficulty or (
        'master' if mode == 'hajime' else 'pro' if mode == 'nia' else None),
        skin='i_card-skin-hski-3-018', main_attr='Da', play_exam=play, fallback=None,
        log=events.append, retry=retry, reward_policy=reward, resume_exam_label=explicit, nia_auditions=nia_auditions,
        review_hajime_deck=review_hajime_deck)
    return rt, core, trace, events


def _outcome(score=15200, rank=1):
    return Obj(score=score, rank=rank, failed=False)


@pytest.mark.parametrize('difficulty', ['regular', 'pro', 'master', 'legend'])
def test_hajime_unknown_transition_keeps_shared_hiro_advance(tmp_path, difficulty):
    import numpy as np

    from agent.production.vision import ocr

    rt, _, _, _ = _runtime(tmp_path, 'hajime', pytest.fail, difficulty=difficulty)
    frame = rt.screen.frame
    frame.img = np.zeros((128, 72, 3), dtype=np.uint8)
    frame.t = 0.
    frame.texts = [Obj(text='購入', rect=ocr.Box(420, 1060, 475, 1090))]
    assert not rt.advance(rt, frame, _page('unknown'))
    assert not rt.device.taps
    frame.texts = []
    assert rt.advance(rt, frame, _page('unknown'))
    assert rt.device.taps == [(12, 12)] * 3


@pytest.mark.parametrize('mode,label', [('hajime', 'hajime-final'), ('nia', 'nia-mid2#audition-2'),
                                         ('main', 'r2'), ('qualify', 'qualify-2')])
def test_route_calls_only_selected_battle_and_ignores_residual_exam_frame(tmp_path, monkeypatch, mode, label):
    from agent.route import cultivation_dispatch
    from agent.production.produce import hif as native

    calls = []
    # The local host owns no global exam function. Neither creating a route
    # nor invoking its callback may install one or replace the dispatcher.
    original = cultivation_dispatch.play_audition
    assert not hasattr(native, 'run_exam')

    def play(rt, observed, session, ended):
        assert original is cultivation_dispatch.play_audition and not hasattr(native, 'run_exam')
        assert session.state.exam_session.label == observed == label
        calls.append(('play', observed))
        return _outcome()

    rt, core, _, _ = _runtime(tmp_path, mode, play)
    monkeypatch.setattr(core, '_battle_label', lambda _: label)
    monkeypatch.setattr(core, '_finish_exam', lambda key: calls.append(('return', key)))
    page = _page('HIF_EXAM')
    run = rt.handlers[page.name]
    assert run(rt, rt.screen.frame, page).kind == 'done'
    assert run(rt, rt.screen.frame, page).kind == 'stay'
    assert calls == [('play', label), ('return', label)]
    assert cultivation_dispatch.play_audition is original and not hasattr(native, 'run_exam')


def test_no_advance_on_missing_settlement(tmp_path, monkeypatch):
    from agent.production.runtime import loop

    rt, core, _, _ = _runtime(tmp_path, 'hajime', lambda *_: None)
    monkeypatch.setattr(core, '_battle_label', lambda _: 'hajime-mid1')
    monkeypatch.setattr(core, '_finish_exam', lambda _: pytest.fail('result not yet returned'))
    with pytest.raises(loop.ResumeBlocked, match='without a settlement'):
        rt.handlers['EXAM'](rt, rt.screen.frame, _page('EXAM'))
    assert not rt.device.taps


def test_native_label_precedes_explicit_resume_and_preserves_handback(tmp_path, monkeypatch):
    from agent.production.runtime import loop

    calls = []

    def play(_rt, label, *_):
        calls.append(label)
        if len(calls) == 1:
            raise loop.HandBack('resume the same exam')
        return _outcome()

    rt, core, trace, _ = _runtime(tmp_path, 'main', play, explicit='r2')
    rt.gkh_resume_exam = True
    trace.native_position.write_text('{"label":"r1"}', encoding='utf-8')
    monkeypatch.setattr(core, '_finish_exam', lambda _: None)
    handler = rt.handlers['EXAM']
    with pytest.raises(loop.HandBack):
        handler(rt, rt.screen.frame, _page('EXAM'))
    assert core.exam_resume_label == 'r1'
    assert handler(rt, rt.screen.frame, _page('EXAM')).kind == 'done'
    assert calls == ['r1', 'r1'] and core.exam_count == 1
    trace.native_position.unlink()
    assert core._battle_label(None) == 'r2'


def test_lesson_preserves_sp_and_reentry_without_global_exam_override(tmp_path, monkeypatch):
    from agent.route import cultivation_dispatch
    from agent.production.vision import hajime as vision
    from agent.production.runtime import loop
    from agent.live_decision.live_core import cultivation

    monkeypatch.setattr(vision, 'lesson_attr', lambda _: 'Da')
    monkeypatch.setattr(vision, 'lesson_goal', lambda _: None)
    monkeypatch.setattr(cultivation, 'lesson_hud_visible', lambda _: False)
    calls = []
    now = [0.]

    def play(_rt, label, session, ended):
        from agent.production.runtime import hajime

        assert cultivation_dispatch.play_lesson is original
        calls.append((label, session.state.exam_session.lesson['kind']))
        if len(calls) == 1:
            raise loop.HandBack('panel')
        assert not ended('transition')
        now[0] += hajime.LESSON_END_S
        assert ended('finished')
        return _outcome(rank=None)

    original = cultivation_dispatch.play_lesson
    rt, core, trace, _ = _runtime(tmp_path, 'hajime', play)
    rt.clock = lambda: now[0]
    rt.gkh_resume_exam = True
    trace.native_position.write_text('{"label":"hajime-lesson-da-sp"}', encoding='utf-8')
    handler = rt.handlers['PRACTICE']
    with pytest.raises(loop.HandBack):
        handler(rt, rt.screen.frame, _page('PRACTICE'))
    assert handler(rt, rt.screen.frame, _page('PRACTICE')).kind == 'done'
    assert handler(rt, rt.screen.frame, _page('PRACTICE')).kind == 'stay'
    assert core.lesson_count == 1
    assert calls == [('hajime-lesson-da-sp', 'sp')] * 2
    assert cultivation_dispatch.play_lesson is original


@pytest.mark.parametrize('setting,expected', [('default', None), ('auto', 'auto')])
def test_performance_selection_lifetime_and_logging(setting, expected):
    from agent.production.runtime import live_mode as live

    context = Obj(get_node_data=lambda _: dict(attach=dict(mode=setting)))
    events, taps = [], []
    driver, photo = live.driver, live.photo_override
    assert selected_presentation_mode(context) == expected
    with presentation_mode(expected, log=events.append):
        if expected:
            assert live.photo_override() == 'auto'
            live.driver().step(1280, 720, [('SKIP', (1200, 50))], lambda *p: taps.append(p), lambda: None)
            assert taps == [(1200, 50)]
            assert events == [dict(event='hiro_live_performance_action', action='skip')]
        else:
            assert (driver, photo) == (live.driver, live.photo_override)
    assert (driver, photo) == (live.driver, live.photo_override)


def _row(text, x, y):
    return text, .99, (x-10, y-5, x+10, y+5)


@pytest.mark.parametrize('outcome', ['ok', 'title', 'jewel', 'no_job'])
def test_drink_confirmation_uses_real_maa_job_and_survives_title(outcome):
    from agent.production.loop import date_change
    from agent.production.runtime import loop

    device = Device()
    receipts = device.route_receipts
    refill = receipts.refill('qualify')
    dialog = [_row('APドリンクを消費して', 230, 780), _row('使用数', 130, 955),
              _row('2', 400, 955), _row('回復する', 500, 1155)]
    if outcome == 'jewel':
        dialog.append(_row('ジュエル', 350, 760))
    frames = iter(([_row('APが20不足', 250, 800), _row('回復する', 410, 1140)],
                   [_row('APドリンク', 150, 800), _row('使う', 560, 800)], dialog, dialog, []))
    date = date_change.DateChanged
    blocked = loop.ResumeBlocked

    def tap(x, y):
        if (x, y) == (500, 1155):
            assert device.writes[-1]['ap_refills']['qualify']['sdk_success'] is None
            if outcome == 'title':
                raise date('after submit')
            if outcome == 'no_job':
                return
        device.tap(x, y)

    def run():
        return refill(lambda: next(frames), tap, lambda im: im, extra_ap=20, sleep=lambda _: None, log=lambda _: None)

    if outcome == 'jewel':
        assert not run()['ok'] and not device.report['ap_refills']
        assert (500, 1155) not in device.taps
        return
    if outcome != 'ok':
        with pytest.raises(date if outcome == 'title' else blocked):
            run()
    else:
        assert run()['ok']
        assert device.report['ap_refills']['qualify'] == dict(count=2, sdk_success=True, job_id=4)
    before = list(device.taps)
    with pytest.raises(blocked, match='不重复'):
        run()
    assert device.taps == before


def test_resume_receipts_are_bound_to_this_trace_and_not_a_new_start(tmp_path):
    record = dict(autoplay='legacy', produce='produce-001', idol='idem', exam_policies={'hajime': 'recommended'})
    prior = dict(record, trace_run='one', starts={'hajime': dict(job_id=1)},
                 ap_refills={'hajime': dict(job_id=3)}, route_pending=dict(page='STUDY', segment='hajime'))
    report = dict(record, run_id='two')
    assert _trace_run(tmp_path, {}, report, 'hajime', False, prior=(None, prior)) == 'two'
    assert 'route_pending' not in report and 'ap_refills' not in report
    assert _trace_run(tmp_path, {}, report, 'hajime', True, prior=(None, prior)) == 'one'
    assert report['ap_refills'] == prior['ap_refills'] and report['route_pending'] == prior['route_pending']
    report = dict(record, run_id='three', idol='different')
    assert _trace_run(tmp_path, {}, report, 'hajime', True, prior=(None, prior)) == 'three'
    assert 'route_pending' not in report and 'ap_refills' not in report


@pytest.mark.parametrize('scene', ['INITIAL_CHOICE', 'STUDY', 'OUTING', 'NIA_SALES_EVENT'])
def test_daily_choice_is_not_resent_on_communication_resume(scene):
    device = Device()
    records = device.route_receipts
    options = [dict(text='先に進む'), dict(text='休む')]
    frame = Obj(img='unchanged')
    session = Obj(trace=Obj(mode='nia'), state=Obj(page_fields=dict(choices=options), produce=dict(step=1)))
    records.submit(session, scene, lambda: device.tap(123, 800))
    assert records.pending['job_id'] == 1
    assert not records.awaiting(session, frame, _page('home'))
    records = RouteReceipts(device, device.writes[-1], lambda: None)
    assert records.awaiting(session, frame, _page(scene, choices=options))
    assert not records.awaiting(session, frame, _page(scene, choices=options, step=2))
    assert records.pending is None and len(device.taps) == 1


def test_ambiguous_reward_never_dispatches_while_exam_owns_panel(tmp_path, monkeypatch):
    from agent.live_decision import cultivation_maa_exam
    from agent.production.runtime import loop

    seen = []
    rt, core, trace, _ = _runtime(tmp_path, 'main', lambda rt, label, *_: seen.append(label) or _outcome())
    monkeypatch.setattr(core, '_finish_exam', lambda _: None)
    saved = dict(label='r1', pending=dict(job=2))
    trace.native_position.write_text(json.dumps(saved), encoding='utf-8')
    frame = rt.screen.frame
    handler = rt.handlers['SKILL_CARD_REMOVAL']
    hit = _page('SKILL_CARD_REMOVAL')
    monkeypatch.setattr(cultivation_maa_exam, 'pending_exam_panel', lambda *_: None)
    with pytest.raises(loop.ResumeBlocked, match='pending_receipt'):
        handler(rt, frame, hit)
    assert not seen and not rt.device.taps
    monkeypatch.setattr(cultivation_maa_exam, 'pending_exam_panel',
                        lambda ctx, im, s: 'choice' if im is frame.img and s == saved else None)
    assert handler(rt, frame, hit).kind == 'done'
    assert seen == ['r1'] and not rt.device.taps


@pytest.mark.parametrize('case', ['exact', 'guessed', 'unclosed', 'unread', 'ambiguous'])
def test_nia_review_only_certifies_an_observed_complete_deck(tmp_path, monkeypatch, case):
    from agent.production.vision import deck
    from agent.production.produce import ops
    from agent.production.produce import deck_review as review

    rt, core, _, _ = _runtime(tmp_path, 'nia', lambda *_: _outcome())
    cards = [dict(card_id='p_card-03-act-3_054', upgrade=1)]
    read = []
    active = case in ('exact', 'ambiguous', 'unclosed')

    def inspect(**_):
        read.append('review')
        return dict(opened=True, closed=case != 'unclosed', deck=cards if active else None, deck_size=1,
                    page=dict(cards=cards), problems=[])

    rt.session.gkh_verified_nia_deck = 'stale'
    rt.session.shoot = lambda: None
    monkeypatch.setattr(review, 'review_deck', inspect)
    monkeypatch.setattr(ops, 'CALIB_DIR', None)
    monkeypatch.setattr(route, 'grid_upgrade_is_ambiguous', lambda card: case == 'ambiguous')
    monkeypatch.setattr(deck, 'fill_vague_upgrades', lambda *_: (
        dict(deck=cards, deck_size=1, guessed=[0]) if case == 'guessed' else None))
    if case == 'unclosed':
        monkeypatch.setattr(core, '_stop', lambda *args: None)
    core._maybe_review_deck()
    assert read == ['review']
    cert = rt.session.gkh_verified_nia_deck
    if case == 'exact':
        assert json.loads(cert) == cards
    else:
        assert cert is None
    if case == 'guessed':
        assert rt.session.state.produce['deck'] == cards


def test_nia_review_disabled_preserves_existing_deck_and_makes_no_extra_calls(tmp_path, monkeypatch):
    from agent.production.produce import deck_review

    rt, core, _, _ = _runtime(tmp_path, 'nia', lambda *_: _outcome())
    rt.session.state.produce['deck'] = [dict(card_id='old', upgrade=0)]
    rt.session.state.pending_review = ['produce.deck']
    monkeypatch.setenv('GKH_DECK_REVIEW', '0')
    monkeypatch.setattr(deck_review, 'review_deck',
                        lambda *_: pytest.fail('must not open deck'))
    core._maybe_review_deck()
    assert not rt.device.taps
    assert getattr(rt.session, 'gkh_verified_nia_deck', None) is None


@pytest.mark.parametrize('interrupted', [False, True])
def test_hajime_private_review_keeps_observation_and_restores_capture_policy(tmp_path, monkeypatch, interrupted):
    from agent.production.produce import ops, deck_review
    from agent.production.contracts.game_state import PageState

    rt, core, trace, _ = _runtime(tmp_path, 'hajime', pytest.fail, review_hajime_deck=True)
    image, captured, stored = object(), [], []
    cards = [dict(card_id='p_card-01-act-3_049', upgrade=0)]
    trace.save = lambda kind, seq, img: stored.append((kind, img))
    rt.session.shoot = lambda: captured.append(image) or image
    rt.session.state.page = PageState('ACTION_SELECT', 'produce', 10, True, 3)
    rt.session.state.pending_review = ['produce.deck']
    rt.session.gkh_verified_hajime_deck = 'stale'

    def scan(**kwargs):
        assert kwargs['save_dir'] is None
        ops.save_frame(image)
        if interrupted:
            raise RuntimeError('interrupted')
        return dict(opened=True, closed=True, deck=cards, deck_size=1, page=dict(cards=cards), problems=[])

    monkeypatch.setenv('GKH_DECK_REVIEW', '1')
    monkeypatch.setattr(deck_review, 'review_deck', scan)
    monkeypatch.setattr(route, 'grid_upgrade_is_ambiguous', lambda _: False)
    with route._route_captures(trace):
        if interrupted:
            with pytest.raises(RuntimeError, match='interrupted'):
                core._maybe_review_deck()
            assert rt.session.gkh_verified_hajime_deck is None
        else:
            core._maybe_review_deck()
            assert json.loads(rt.session.gkh_verified_hajime_deck) == cards
            assert captured == [image] and rt.session.last.page.name == 'DECK_LIST'
        assert not stored
        ops.save_frame(image)
        rt.session.observe(scene='DECK_LIST', img=image, fields={})
        assert stored == [('screenshot', image)] * 2


def test_reward_reader_is_scoped_to_the_offer_page_and_change_keeps_own_policy(tmp_path, monkeypatch):
    from agent.route import card_reward_reader
    from agent.production.vision import extract
    from agent.production.vision import card_select as pinned
    from agent.production.produce import hif
    from agent.production.brain.deciders import ProduceDeciders

    reader = pinned.select_card_options
    calls = []
    parent = hif.HifCore
    image = object()
    monkeypatch.setattr(pinned, 'base_card_options', lambda frame, **kw: ('base', frame))
    monkeypatch.setattr(card_reward_reader, 'hif_reward_options', lambda skin: lambda frame: ('reward', frame))

    def read(*_):
        assert pinned.select_card_options is reader
        calls.append((extract.select_card_options(image), reader(image)))

    monkeypatch.setattr(parent, 'on_select_card', read)
    rt, core, _, _ = _runtime(tmp_path, 'main', lambda *_: _outcome(), reward='recommended')
    assert pinned.select_card_options is reader and reader(image) == ('base', image)
    assert rt.handlers['SELECT_CARD'](rt, rt.screen.frame, _page('SELECT_CARD')).kind == 'done'
    assert calls == [(('reward', image), ('reward', image))]
    assert pinned.select_card_options is reader and extract.select_card_options(image) == ('base', image)
    state = Obj(page_fields=dict(recommended=1, candidates=[{}, {}, {}]))
    normal = object()
    monkeypatch.setattr(ProduceDeciders, 'select_card', lambda self, state, *, change: normal if change else None)
    assert core.deciders.select_card(state).action.args['pick_indexes'] == [1]
    assert core.deciders.select_card(state, change=True) is normal


@pytest.mark.parametrize('page', ['HIF_ROUND_INTERVAL', 'CONSULT'])
def test_shop_waits_for_actual_exchange_across_reentry_and_does_not_post_twice(tmp_path, monkeypatch, page):
    from agent.production import contracts
    from agent.production.produce import shop
    from agent.production.runtime import loop

    rt, core, _, _ = _runtime(tmp_path, 'main', lambda *_: _outcome())
    item = dict(index=0, center=[220, 410], price=60, card_id='card', upgrade=0)
    core.s.state.page_fields = dict(shelf=[item], interval=dict(cards=[item]))
    kind = contracts.ActionKind.SHOP_BUY if page == 'CONSULT' else contracts.ActionKind.INTERVAL_BUY
    action = contracts.Action(kind, dict(index=0))
    operation = route._purchase_runner(rt, shop.Run)(
        action, page, rt.screen.shot, rt.device.tap, rt.clock, rt.sleep, calib=False)
    operation.tap(shop.EXCHANGE_TAP)
    operation.tap(shop.CONFIRM_TAP)
    receipts = rt.device.route_receipts
    assert receipts.pending['job_id'] == 2
    assert receipts.pending['item']['price'] == 60
    assert not receipts.awaiting(core.s, rt.screen.frame, _page('PDRINK_MAX'))
    monkeypatch.setattr(shop, 'consult_idle', lambda _: True)
    monkeypatch.setattr(shop, 'ocr_purchased', lambda frame, center: frame == 'delivered' and center == item['center'])
    assert not receipts.awaiting(core.s, rt.screen.frame, _page(page))
    assert receipts.pending['job_id'] == 2
    with pytest.raises(loop.ResumeBlocked):
        operation.tap(shop.CONFIRM_TAP)
    assert not receipts.awaiting(core.s, Obj(img='delivered'), _page(page))
    assert receipts.pending is None and rt.device.taps == [shop.EXCHANGE_TAP, shop.CONFIRM_TAP]
    assert 'produce.deck' in core.s.state.pending_review and not core.s.state.ledger


@pytest.mark.parametrize('matches', [True, False])
def test_interval_late_purchase_requires_matching_item_and_idle_shop(tmp_path, monkeypatch, matches):
    from agent.production import contracts
    from agent.production.produce import shop

    rt, _, _, _ = _runtime(tmp_path, 'main', lambda *_: _outcome())
    item = dict(index=0, center=[200, 330], price=40, drink_id='drink')
    fields = dict(interval=dict(drinks=[item]))
    action = contracts.Action(contracts.ActionKind.INTERVAL_BUY, dict(index=0))
    calls = []
    def execute(action, fields):
        calls.append(action)
        return contracts.ExecutionResult(action=action, ok=False, taps=[list(shop.EXCHANGE_TAP), list(shop.CONFIRM_TAP)],
                                         waited_s=4., page_before='HIF_ROUND_INTERVAL', error='pending')
    def wait(check, _):
        assert not check(Obj(img='acquire'))
        frame = Obj(img='shop')
        return check(frame), frame

    rt.wait_until = wait
    rt.advance = lambda *_: True
    rt.classify = lambda image: (_page('ACQUIRE', drink_id='drink' if matches else 'another')
                                 if image == 'acquire' else _page('HIF_ROUND_INTERVAL'))
    monkeypatch.setattr(shop, 'consult_idle', lambda _: True)
    monkeypatch.setattr(shop, 'ocr_purchased', lambda *_: False)
    run = route._interval_execution(rt, execute)
    if matches:
        result = run(action, fields)
        assert result.ok and result.page_after == 'HIF_ROUND_INTERVAL'
    else:
        assert not run(action, fields).ok
    assert calls == [action]


@pytest.mark.parametrize('status', ['ok', 'day_change', 'unreturned'])
def test_settlement_requires_a_returned_exam_and_an_observed_finish(tmp_path, monkeypatch, status):
    from agent.production.loop import date_change
    from agent.production.runtime import loop as service_runtime_loop
    from agent.production.runtime import finish as service_runtime_finish

    rt, _, trace, events = _runtime(tmp_path, 'main', lambda *_: _outcome())
    finish, loop = service_runtime_finish, service_runtime_loop
    date = date_change.DateChanged
    trace.open_exam = 'r2' if status == 'unreturned' else None
    visited = []

    def complete(runtime):
        visited.append(runtime)
        if status == 'day_change':
            raise date('reload')
        return True

    monkeypatch.setattr(finish, 'finish_produce_end', complete)
    handler = rt.handlers['PRODUCE_END']
    if status == 'ok':
        assert handler(rt, rt.screen.frame, _page('PRODUCE_END')).kind == 'end'
        assert rt.finished and len(visited) == 1
    else:
        with pytest.raises(date if status == 'day_change' else loop.ResumeBlocked):
            handler(rt, rt.screen.frame, _page('PRODUCE_END'))
        assert not getattr(rt, 'finished', False)
        assert len(visited) == int(status == 'day_change')
    assert [row['segment'] for row in events if row['event'] == 'cultivation_segment_returned'] == (
        ['main'] if status == 'ok' else [])


def test_runner_exit_without_settlement_is_not_a_success():
    from agent.production.runtime import loop

    rt = Obj(run=lambda **_: 1)
    with pytest.raises(loop.ResumeBlocked, match='尚未交回结算结果'):
        route._run_cultivation_steps(rt, 'qualify', lambda *_: None)


@pytest.mark.parametrize('when,expected', [('before', 2), ('after', 1), ('resume', 0)])
def test_same_runtime_recovers_date_change_without_a_second_paid_start(tmp_path, monkeypatch, when, expected):
    from contextlib import contextmanager

    import numpy as np

    from agent.production.loop import pause_flag
    from agent.production.loop import date_change as date
    from agent.production.vision import classify
    from agent.production.runtime import loop, finish

    device = Device()
    device.screenshot = lambda: np.full((1280, 720, 3), 164, dtype=np.uint8)
    calls, log = [], []
    runtime = loop.Runtime(device, lambda im: classify.PageHit('PRODUCE_END', 'offline'), interrupts=(),
                           sleep=lambda _: None)

    @contextmanager
    def borrow(dev, ocr, **options):
        assert dev is device
        yield runtime

    def enter(_):
        calls.append('opening')
        if when == 'before' and len(calls) == 1:
            raise date.DateChanged('before')
        calls.append('paid')
        if when == 'after':
            raise date.DateChanged('charged')

    monkeypatch.setattr(route, 'maa_route', borrow)
    monkeypatch.setattr(route, 'recover_cultivation_title', lambda _: calls.append('login'))
    monkeypatch.setattr(route, '_resume_hif_save', lambda _: calls.append('resume') or 'already')
    monkeypatch.setattr(finish, 'finish_produce_end', lambda _: calls.append('settlement') or True)
    monkeypatch.setattr(pause_flag, 'ENABLED', False)
    frame = route.run_cultivation_segment(device, lambda *_: [], mode='main', skin='i_card-skin-hski-3-018',
                                       enter=None if when == 'resume' else enter, play_exam=lambda *_: _outcome(),
                                       log=log.append, trace_root=tmp_path,
                                       opening_submitted=lambda: 'paid' in calls, resume_saved=when == 'resume')
    assert frame is runtime.screen.frame and runtime.finished is True
    assert calls.count('opening') == expected
    assert calls.count('paid') == int(when != 'resume')
    assert calls.count('resume') == int(when != 'before')
    assert calls.count('login') == int(when != 'resume')
    assert calls[-1] == 'settlement'
    assert not device.taps
    assert (tmp_path / 'main' / 'steps.jsonl').is_file()


@pytest.mark.parametrize('receipt,active', [(3, True), (None, True), (True, True), (2, False)])
def test_nia_fallback_requires_active_authorization_and_actual_action_job(receipt, active):
    from agent.production.devices import base

    recognized = Obj(hit=True, best_result=Obj(box=(110, 120, 80, 100)))
    frame = Obj(img='present')
    events, dispatched = [], []
    rt = Obj(raw_device=Obj(log=events.append, sequence=8), screen=Obj(frame=frame))
    def run(action, box):
        dispatched.append((action, box))
        return Obj(success=True, action_id=receipt)
    ctx = Obj(run_recognition=lambda page, image: recognized, run_action=run)
    fallback = route.nia_fallback(ctx, lambda: active)
    if not active or type(receipt) is not int:
        with pytest.raises(base.DeviceError):
            fallback(rt, frame, _page('unknown'))
    else:
        assert fallback(rt, frame, _page('unknown'))
    assert len(dispatched) == int(active)
    if active:
        assert events[0]['sdk_success'] is (True if type(receipt) is int else None)


def test_same_choice_retry_shares_one_reservation_until_transition(tmp_path, monkeypatch):
    from agent.production import contracts
    from agent.production.produce import hif

    rt, core, _, _ = _runtime(tmp_path, 'main', lambda *_: _outcome())
    action = contracts.Action.event_select(1)
    attempts = []
    core.s.state.page_fields = {'choices': [dict(text='A'), dict(text='B')]}
    def observe(act, **kwargs):
        attempts.append(kwargs['retries'])
        return contracts.ExecutionResult(action=act, ok=len(attempts) == 2, taps=[[400, 900]],
                                         waited_s=0., page_before='STUDY', page_after='STUDY')
    monkeypatch.setattr(core.s, 'verify', observe)
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: 'recheck'))
    result = core._act(lambda: rt.device.tap(400, 900), action, page_before='STUDY', taps=[], trust_commit=False)
    assert result.ok and attempts == [0, 1] and rt.device.taps == [(400, 900)] * 2
    assert [w['route_pending']['job_id'] for w in rt.device.writes] == [None, 2]
    assert rt.handlers['STUDY'](rt, rt.screen.frame, _page('STUDY', choices=core.s.state.page_fields['choices'])).kind == 'stay'


def test_active_lesson_panel_and_orphan_move_never_use_reward_policy(tmp_path, monkeypatch):
    from agent.live_decision import cultivation_maa_exam
    from agent.production.vision import hajime as service_vision_hajime
    from agent.production.runtime import loop

    played = []
    rt, core, trace, _ = _runtime(tmp_path, 'hajime', lambda _rt, label, *_: played.append(label) or _outcome())
    hit = _page('EXAM_CARD_MOVE')
    handler = rt.handlers[hit.name]
    with pytest.raises(loop.ResumeBlocked, match='pending_receipt'):
        handler(rt, rt.screen.frame, hit)
    saved = dict(label='hajime-lesson-da-hard', pending=dict(job=10))
    trace.native_position.write_text(json.dumps(saved), encoding='utf-8')
    monkeypatch.setattr(cultivation_maa_exam, 'pending_exam_panel', lambda *_: 'choice')
    monkeypatch.setattr(service_vision_hajime, 'lesson_attr', lambda _: None)
    assert handler(rt, rt.screen.frame, hit).kind == 'done'
    assert played == ['hajime-lesson-da-hard'] and core.lesson_count == 1
    assert not rt.device.taps


@pytest.mark.parametrize('successor', ['same', 'next', 'other-exam', 'other-score', 'stuck'])
def test_qualifier_follows_only_the_same_visible_next_during_settlement(tmp_path, monkeypatch, successor):
    import numpy as np

    from agent.route import hif_exam as hif
    from agent.production.vision import ocr
    from agent.production.produce import hif as service_produce_hif
    from agent.production.runtime import nav

    rt, core, _, events = _runtime(tmp_path, 'qualify', lambda *_: _outcome())
    now = [0.]
    rt.clock = lambda: now[0]
    rt.sleep = lambda dt: now.__setitem__(0, now[0] + dt)
    monkeypatch.setattr(service_produce_hif, 'sleep', rt.sleep)
    rect = ocr.Box
    form = np.zeros((1280, 720, 3), np.uint8)
    frames = [Obj(img=form.copy()) for _ in range(3)]
    for index, frame in enumerate(frames):
        frame.img[0, 0] = index
    rt.screen.shot = lambda: frames[int(bool(rt.device.taps)) if successor == 'stuck' else len(rt.device.taps)]

    def find(frame, key):
        i = int(frame.img[0, 0, 0])
        if key == 'Common.ButtonNext' and (i == 0 or i == 1 and successor != 'next'):
            return Obj(rect=rect(150 + 5*i, 1145, 190 + 5*i, 1165))

    def read(image):
        changed = image[0, 0, 0] != 0
        return dict(exam=2 if changed and successor == 'other-exam' else 1, passed=True,
                    score=99 if changed and successor == 'other-score' else 15200)

    monkeypatch.setattr(hif, 'read_qualifier_result', read)
    monkeypatch.setattr(core, '_battle_label', lambda _: 'qualify-1')
    monkeypatch.setattr(nav, 'find', find)
    assert rt.handlers['EXAM'](rt, frames[0], _page('EXAM')).kind == 'done'
    expected = [(170, 1155), (175, 1155)] if successor == 'same' else [(170, 1155)]
    if successor == 'stuck':
        assert 90 <= rt.clock() < 93
        assert 2 < len(rt.device.taps) <= 45
        expected = [(170, 1155)] + [(175, 1155)] * (len(rt.device.taps) - 1)
    assert rt.device.taps == expected
    assert rt.device.route_receipts.pending['job_id'] == len(expected)
    assert sum(row.get('event') == 'exam_end' for row in events) == 1


def test_qualifier_next_on_same_result_is_observed_not_replayed(tmp_path, monkeypatch):
    import numpy as np

    from agent.route import hif_exam as hif
    from agent.production.vision import ocr
    from agent.production.produce import hif as service_produce_hif
    from agent.production.runtime import nav

    monkeypatch.setattr(hif, 'read_qualifier_result', lambda _: dict(exam=1, passed=True, score=15200))
    rt, core, _, _ = _runtime(tmp_path, 'qualify', lambda *_: _outcome())
    button = Obj(rect=ocr.Box(150, 1145, 190, 1165))
    rt.screen.frame.img = np.zeros((1280, 720, 3), np.uint8)
    now = [0.]
    rt.clock = lambda: now[0]
    rt.sleep = lambda dt: now.__setitem__(0, now[0] + dt)
    monkeypatch.setattr(service_produce_hif, 'sleep', rt.sleep)
    monkeypatch.setattr(core, '_battle_label', lambda _: 'qualify-1')
    def install_result(runtime):
        runtime.clock, runtime.sleep = rt.clock, rt.sleep
        runtime.screen.frame.img = rt.screen.frame.img
        monkeypatch.setattr(nav, 'find', lambda *_: None if runtime.device.taps else button)

    install_result(rt)
    assert rt.handlers['EXAM'](rt, rt.screen.frame, _page('EXAM')).kind == 'done'
    assert rt.device.taps == [(170, 1155)]
    hit = _page('HIF_EXAM_RESULT')
    assert [rt.handlers[hit.name](rt, rt.screen.frame, hit).kind for _ in range(3)] == ['stay'] * 3
    assert rt.device.taps == [(170, 1155)]
    returned, sending, sent = rt.device.writes
    assert returned['route_pending']['phase'] == 'returned'
    assert sending['route_pending']['job_id'] is None
    assert sent['route_pending']['job_id'] == 1
    for report, count in ((returned, 1), (sending, 0), (sent, 0), ({}, 0)):
        resumed, _, _, _ = _runtime(tmp_path, 'qualify', pytest.fail, report=report)
        install_result(resumed)
        resumed.gkh_resume_exam = True
        for _ in range(3):
            resumed.handlers[hit.name](resumed, resumed.screen.frame, hit)
        assert resumed.device.taps == [(170, 1155)] * count


@pytest.mark.parametrize('number,score,passed', [(2, 15200, True), (1, 999, True), (1, 15200, False)])
def test_qualifier_resume_rejects_a_different_visible_result(tmp_path, number, score, passed):
    pending = dict(phase='returned', segment='qualify', page='HIF_EXAM_RESULT',
                   label='qualify-1', score=15200, rank=1, failed=False)
    rt, _, _, _ = _runtime(tmp_path, 'qualify', pytest.fail, report=dict(route_pending=pending))
    page = _page('HIF_EXAM_RESULT', exam_no=number, score=score, passed=passed)
    assert rt.handlers[page.name](rt, rt.screen.frame, page).kind == 'stay'
    assert rt.device.taps == [] and rt.device.route_receipts.pending == pending


@pytest.mark.parametrize('retry', [True, False])
def test_qualifier_exit_keeps_failure_and_confirmed_retry_distinct(tmp_path, monkeypatch, retry):
    from agent.route import hif_exam as hif
    from agent.production.runtime import nav

    result = _outcome(score=9, rank=32)
    result.failed = True
    rt, core, trace, events = _runtime(tmp_path, 'qualify', lambda *_: result, retry=retry)
    monkeypatch.setattr(hif, 'read_qualifier_result', lambda _: dict(exam=2, passed=False, score=9))
    monkeypatch.setattr(core, '_battle_label', lambda _: 'qualify-2')
    monkeypatch.setattr(core, '_retry_if_failed', lambda _: retry)
    monkeypatch.setattr(nav, 'find', lambda _frame, key: (
        Obj(rect=Obj(center=(500, 1155))) if key == 'InProduce.TextRechallengeEndProduce' else None))
    rt.handlers['HIF_EXAM'](rt, rt.screen.frame, _page('HIF_EXAM'))
    assert [e['exam'] for e in events if e['event'] == 'exam_failed'] == ([] if retry else ['qualify-2'])
    assert rt.device.taps == ([] if retry else [(500, 1155)])
    assert (rt.device.route_receipts.pending is None) is retry
    assert trace.open_exam is None


@pytest.mark.parametrize('mode,label', [('qualify', 'r1'), ('main', 'qualify-1'), ('nia', 'r2'),
                                         ('hajime', 'qualify-3'), ('main', 'nia-mid1#audition-2')])
def test_resume_cannot_enter_another_segment_by_native_label(tmp_path, mode, label):
    from agent.production.runtime import loop

    rt, core, trace, _ = _runtime(tmp_path, mode, pytest.fail)
    trace.native_position.write_text(json.dumps(dict(label=label)), encoding='utf-8')
    rt.gkh_resume_exam = True
    with pytest.raises(loop.ResumeBlocked) as exc:
        core._battle_label(None)
    assert not hasattr(exc.value, 'hif_finals_scene')
    assert not rt.device.taps


@pytest.mark.parametrize('page', ['HIF_ROUND_INTERVAL', 'HIF_FINALS_RANKING'])
def test_visible_finals_return_to_campaign_before_qualifier_taps(tmp_path, page):
    from agent.production.runtime import loop

    rt, _, _, _ = _runtime(tmp_path, 'qualify', pytest.fail)
    with pytest.raises(loop.ResumeBlocked) as exc:
        rt.handlers[page](rt, rt.screen.frame, _page(page))
    assert exc.value.hif_finals_scene == page and not rt.device.taps


@pytest.mark.parametrize('source', ['normal', 'override', 'json'])
def test_nias_three_manual_mirrors_and_lowering_settings(source):
    from agent.route.nia_auditions import selected_nia_auditions

    node = dict(attach={'focus_1': True, 'focus_2': False, 'focus_3': True},
                action=dict(param=dict(custom_action_param=dict(level=2))))
    if source != 'normal':
        node['custom_action_param'] = dict(level=2) if source == 'override' else '{"level":2}'
    settings = selected_nia_auditions(Obj(get_node_data=lambda k: node if k == 'ProduceMirrorFlag' else None))
    assert settings.level == 2 and settings.manual == {'mid1', 'final'}
    assert selected_nia_auditions(Obj(get_node_data=lambda _: {})) is None


@pytest.mark.parametrize('level,votes,locked,expected', [
    (1, 4500, None, 3), (1, 4500, 3, 2), (2, 4500, 4, 2), (2, 2400, None, 1),
])
def test_nia_vote_offset_runs_before_lock_filter_and_uses_real_tier(level, votes, locked, expected):
    from agent.route.nia_auditions import NiaAuditions

    tiers = [dict(index=i, number=n, vote_need=n * 1000, locked=n == locked) for i, n in enumerate([4, 3, 2, 1])]
    config = NiaAuditions(level, frozenset(), None)
    assert config.lower(Obj(texts=[]), dict(tiers=tiers), votes)['number'] == expected
    assert config.lower(Obj(texts=[]), dict(tiers=tiers), None) is None


def test_nia_lowering_and_manual_intervention_before_real_exam_dispatch(tmp_path, monkeypatch):
    import sys

    from agent.production.produce import nia as service_produce_nia
    from agent.route.nia_auditions import NiaAuditions

    order = []
    clock = [0.]
    ctx = Obj()
    def focus(context, number):
        assert context is ctx and number == 3
        order.append(('manual', number, tuple(rt.device.taps)))
        return Obj(success=True)

    monkeypatch.setitem(sys.modules, 'custom.action.produce', Obj(ProduceChooseMirrorAuto=Obj(focus=focus)))
    settings = NiaAuditions(2, frozenset(['final']), ctx)
    def play(_rt, label, *_):
        order.append(('exam', label))
        return _outcome()

    rt, core, _, _ = _runtime(tmp_path, 'nia', play, nia_auditions=settings)
    rt.clock = lambda: clock[0]
    monkeypatch.setattr(core, '_finish_exam', lambda _: None)
    tiers = [dict(vote_need=n*1000, number=n, index=i, locked=False, center=(300, 300+i*100))
             for i, n in enumerate([1, 2, 3])]
    name = 'NIA_AUDITION_SELECT'
    fields = dict(stage='final', votes=4000, expanded=True, chosen_need=3000, start=(360, 1100), tiers=tiers)
    rt.session.observe(scene=name, img=rt.screen.frame.img, fields=fields, ready=True)
    handler = rt.handlers[name]
    assert handler(rt, rt.screen.frame, _page(name, **fields)).kind == 'done'
    assert rt.device.taps == [(300, 300)] and order == []
    clock[0] += service_produce_nia.ACT_WAIT_S
    fields['chosen_need'] = 1000
    assert handler(rt, rt.screen.frame, _page(name, **fields)).kind == 'done'
    assert order == [('manual', 3, ((300, 300), (360, 1100)))]
    assert handler(rt, rt.screen.frame, _page(name, **fields)).kind == 'stay'
    rt.handlers['HIF_EXAM'](rt, rt.screen.frame, _page('HIF_EXAM'))
    assert order[-1] == ('exam', 'nia-final#audition-1')
    assert rt.device.taps == [(300, 300), (360, 1100)]


@pytest.mark.parametrize('mode,produce', [('hajime', 'produce-001'), ('nia', 'produce-004'), ('qualify', 'produce-007')])
def test_paid_automatic_attribute_survives_two_restarts_without_reapplying_sets(tmp_path, mode, produce):
    source = dict(run_id='one', trace_run='one', produce=produce, idol='i_card-hski-3-018',
                  exam_policies={mode: 'uinet-2.1'}, starts={mode: dict(sdk_success=True, job_id=51)},
                  formation_plan=dict(main_attr='Vi', mode=produce, idol=dict(idol_card_id='i_card-hski-3-018'),
                                      support=dict(set=16), memory=dict(set=15)),
                  formation_changes=dict(memory=15, support=16))
    for run in ('two', 'three'):
        report = dict(run_id=run, produce=produce, idol=source['idol'], exam_policies=source['exam_policies'])
        report['trace_run'] = _trace_run(tmp_path, dict(pid=31), report, mode, True, prior=(None, source))
        assert report['trace_run'] == 'one'
        assert report['main_attr'] == 'Vi' and report['main_attr_source'] == 'formation_plan'
        assert not {'formation_plan', 'formation_changes'} & report.keys()
        source = report


@pytest.mark.parametrize('bad', ['unpaid', 'job', 'different_idol', 'different_mode', 'invalid', 'not_applied'])
def test_unrelated_or_unpaid_formation_cannot_override_current_attribute(tmp_path, bad):
    start = dict(sdk_success=bad != 'unpaid', job_id=None if bad == 'job' else 21)
    source = dict(run_id='one', trace_run='one', produce='produce-004', idol='i_card-hski-3-018',
                  exam_policies={'nia': 'uinet-2.1'}, starts={'nia': start}, formation_changes={},
                  formation_plan=dict(main_attr='Other' if bad == 'invalid' else 'Vi',
                                      mode='produce-001' if bad == 'different_mode' else 'produce-004',
                                      idol=dict(idol_card_id='other' if bad == 'different_idol' else 'i_card-hski-3-018')))
    if bad == 'not_applied':
        source.pop('formation_changes')
    report = dict(run_id='two', produce='produce-004', idol=source['idol'], exam_policies=source['exam_policies'])
    _trace_run(tmp_path, {}, report, 'nia', True, prior=(None, source))
    assert 'main_attr' not in report and 'formation_plan' not in report


@pytest.mark.parametrize('attribute', ['Vo', 'Da', 'Vi'])
def test_selected_attribute_reaches_policy_and_same_session_state(attribute, tmp_path):
    rt = Obj(clock=lambda: 0., sleep=lambda _: None, classify=lambda _: None, interrupts=())
    trace = route._Trace(tmp_path, 'nia', lambda _: None, None)
    _, core = route._new_runtime(rt, trace, mode='nia', difficulty='pro', skin='i_card-skin-hski-3-018',
                                 main_attr=attribute, play_exam=pytest.fail, fallback=None, log=lambda _: None,
                                 retry=False, reward_policy='hiro')
    assert core.deciders.main_attr == core.s.state.produce['main_attr'] == attribute


def test_prevent_foreign_hif_stage_while_main_owns_exam(tmp_path):
    from agent.production.runtime import loop

    rt, _, _, _ = _runtime(tmp_path, 'main', pytest.fail)
    page = _page('HIF_EXAM_RESULT', exam_no=2)
    with pytest.raises(loop.ResumeBlocked, match='选拔'):
        rt.handlers[page.name](rt, rt.screen.frame, page)
    assert not rt.device.taps


def test_manual_handoff_failure_never_boots_an_automated_exam(tmp_path, monkeypatch):
    import sys

    from agent.production.runtime import loop
    from agent.route.nia_auditions import NiaAuditions

    settings = NiaAuditions(1, frozenset(['mid2']), Obj())
    monkeypatch.setitem(sys.modules, 'custom.action.produce',
                        Obj(ProduceChooseMirrorAuto=Obj(focus=lambda *_: Obj(success=False))))
    rt, _, _, _ = _runtime(tmp_path, 'nia', pytest.fail, nia_auditions=settings)
    fields = dict(stage='mid2', votes=1000, expanded=True, chosen_need=0, start=(360, 1100),
                  tiers=[dict(index=0, number=1, vote_need=0, center=(300, 800), locked=False)])
    hit = _page('NIA_AUDITION_SELECT', **fields)
    rt.session.observe(scene=hit.name, img=rt.screen.frame.img, fields=fields, ready=True)
    with pytest.raises(loop.ResumeBlocked, match='手动接管'):
        rt.handlers[hit.name](rt, rt.screen.frame, hit)
    assert rt.device.taps == [(360, 1100)]
    with pytest.raises(loop.ResumeBlocked, match='手动接管'):
        rt.handlers['HIF_EXAM'](rt, rt.screen.frame, _page('HIF_EXAM'))
    assert rt.device.taps == [(360, 1100)]


@pytest.mark.parametrize('paid', [True, False])
def test_only_effective_shelf_receipt_adds_one_card_and_one_price(tmp_path, paid):
    from agent.production import contracts
    from agent.production.produce import shop

    rt, core, _, _ = _runtime(tmp_path, 'main', pytest.fail)
    page = 'HIF_ROUND_INTERVAL'
    item = dict(index=0, center=[220, 410], price=60, card_id='p_card-03-act-3_054', upgrade=0)
    core.s.state.produce = dict(deck=[], produce_point=100)
    fields = dict(interval=dict(cards=[item], drinks=[]))
    obs = core.s.observe(scene=page, img=rt.screen.frame.img, fields=fields, ready=True)
    action = contracts.Action(contracts.ActionKind.INTERVAL_BUY, dict(index=0))
    decision = contracts.Decision(action, 'shelf', 'rule', 1.)
    operation = route._purchase_runner(rt, shop.Run)(
        action, page, rt.screen.shot, rt.device.tap, rt.clock, rt.sleep, calib=False)
    operation.tap(shop.EXCHANGE_TAP)
    operation.tap(shop.CONFIRM_TAP)
    assert core.s.state.produce['deck'] == []
    result = operation.result(paid)
    if not paid:
        core.s.record(obs, decision=decision, execution=result)
        assert core.s.state.produce['deck'] == [] and not rt.device.route_receipts.pending
        assert 'produce.deck' in core.s.state.pending_review and core.s.state.produce['produce_point'] == 100
        assert not any(e.kind == 'SHOP_BUY' for e in core.s.state.ledger)
        return
    core.s.record(obs, decision=decision, execution=result)
    assert rt.device.route_receipts.pending is None
    assert len(core.s.state.produce['deck']) == 1
    assert [e.args['price'] for e in core.s.state.ledger if e.kind == 'SHOP_BUY'] == [60]


def test_nia_lock_template_uses_same_frame_and_can_skip_lowered_tier(monkeypatch):
    import sys

    from agent.route.nia_auditions import NiaAuditions

    image = object()
    boxes = []
    def locked(context, current, box):
        assert current is image
        boxes.append(box)
        return True

    monkeypatch.setitem(sys.modules, 'custom.action.produce', Obj(ProduceChooseMirrorAuto=Obj(_check_lock=locked)))
    frame = Obj(img=image, texts=[Obj(text='1,000以上', rect=Obj(center=(300, 900), xywh=(250, 880, 80, 45)))])
    tiers = [dict(vote_need=n*1000, number=n+1, index=i, locked=False) for i, n in enumerate([2, 1, 0])]
    selected = NiaAuditions(1, frozenset(), Obj()).lower(frame, dict(tiers=tiers), 2100)
    assert selected == tiers[2] and boxes == [(250, 880, 80, 45)]


@pytest.mark.parametrize('players,expected', [(128, []), (None, []), (64, ['qualify-2'])])
def test_interrupted_qualifier_retry_reclaims_only_the_same_visible_exam(tmp_path, monkeypatch, players, expected):
    from agent.production.vision import hif as vision

    pending = dict(segment='qualify', page='HIF_EXAM_RESULT', phase='retrying', score=10,
                   failed=True, label='qualify-2', sdk_success=True, job_id=11)
    played = []
    def play(_rt, label, *_):
        played.append(label)
        return _outcome()
    rt, core, _, _ = _runtime(tmp_path, 'qualify', play, report=dict(route_pending=pending), retry=True)
    monkeypatch.setattr(vision, 'is_finals_strip', lambda _: False)
    monkeypatch.setattr(vision, 'read_hif_exam', lambda _: dict(participants=players))
    monkeypatch.setattr(core, '_finish_exam', lambda _: None)
    assert rt.handlers['HIF_EXAM_RESULT'](rt, rt.screen.frame, _page('HIF_EXAM_RESULT')).kind == 'stay'
    rt.handlers['HIF_EXAM'](rt, rt.screen.frame, _page('HIF_EXAM'))
    assert played == expected and rt.device.taps == []


def test_qualifier_confirmation_is_reserved_before_dispatch_and_uses_maa_receipt(tmp_path, monkeypatch):
    from agent.production.produce import hif as service_produce_hif
    from agent.production.runtime import loop

    pending = dict(segment='qualify', page='HIF_EXAM_RESULT', phase='returned', score=10,
                   failed=True, label='qualify-2')
    rt, core, _, _ = _runtime(tmp_path, 'qualify', pytest.fail, report=dict(route_pending=pending), retry=True)
    def click(self, *_args, **_kw):
        from agent.production.produce import hif

        assert self.RETRY_CONFIRM_TAPS == hif.HifCore.RETRY_CONFIRM_TAPS == 3
        assert rt.device.writes[-1]['route_pending']['phase'] == 'retrying'
        rt.device.tap(440, 1120)
        return 'ticket'
    monkeypatch.setattr(service_produce_hif.HifCore, '_click_retry', click)
    assert core._click_retry('qualify-2', None, []) == 'ticket'
    assert rt.device.route_receipts.pending['job_id'] == 1
    with pytest.raises(loop.ResumeBlocked, match='尚未核实'):
        core._click_retry('qualify-2', None, [])
    assert rt.device.taps == [(440, 1120)]


@pytest.mark.parametrize('page', ['CONSULT', 'HIF_ROUND_INTERVAL'])
@pytest.mark.parametrize('same_item', [True, False])
def test_shop_retry_requires_the_same_live_exchange_dialog(tmp_path, monkeypatch, page, same_item):
    from agent.production import contracts
    from agent.production.vision import pages
    from agent.production.produce import shop

    rt, core, _, _ = _runtime(tmp_path, 'main', lambda *_: _outcome())
    item = dict(index=0, center=[220, 410], price=60, card_id='intended', upgrade=0)
    core.s.state.page_fields = dict(shelf=[item], interval=dict(cards=[item]))
    kind = contracts.ActionKind.SHOP_BUY if page == 'CONSULT' else contracts.ActionKind.INTERVAL_BUY
    taps = rt.device.taps
    now = [0.]
    checks = []

    def screen():
        if not taps:
            return 'selected'
        if taps[-1] == shop.CANCEL_TAP:
            return 'cancelled'
        return 'paid' if taps.count(shop.CONFIRM_TAP) == 2 else 'dialog'

    def read(_):
        checks.append(now[0])
        return dict(kind='exchange', item=item if len(checks) == 1 or same_item else dict(card_id='different'))

    def sleep(delta):
        now[0] += delta

    operation = route._purchase_runner(rt, shop.Run)(
        contracts.Action(kind, dict(index=0)), page, screen, rt.device.tap, lambda: now[0], sleep,
        ocr=lambda _: (), calib=False)
    monkeypatch.setattr(operation, 'wait', lambda *_a, **_k: Obj(img=screen(), changed=True))
    monkeypatch.setattr(pages, 'dialog_header', lambda _: None)
    monkeypatch.setattr(shop, 'read_p', lambda *_: 120)
    monkeypatch.setattr(shop, 'button_sv', lambda *_: (0, 180))
    monkeypatch.setattr(shop, 'selected', lambda *_: True)
    monkeypatch.setattr(shop, 'orange_lit', lambda *_: True)
    monkeypatch.setattr(shop, 'cancel_visible', lambda im: im == 'dialog')
    monkeypatch.setattr(shop, 'clear_comm_error', lambda _: None)
    monkeypatch.setattr(shop, 'find_text', lambda *_a, **_k: Obj())
    monkeypatch.setattr(shop, 'consult_idle', lambda im: im == 'paid')
    monkeypatch.setattr(shop, 'shelf_shown', lambda im: im in ('paid', 'cancelled'))
    result = shop._buy(operation, item, lambda im, _: im == 'paid', read)
    assert len(checks) == 2 and checks[1] - checks[0] >= shop.CONFIRM_RETAP_EVERY
    assert result.ok is same_item
    assert taps == [shop.EXCHANGE_TAP, shop.CONFIRM_TAP, shop.CONFIRM_TAP if same_item else shop.CANCEL_TAP]
    pending = rt.device.route_receipts.pending
    if same_item:
        assert pending['job_id'] == 3 and pending['item']['card_id'] == 'intended'
    else:
        assert pending is None
        assert now[0] - checks[1] >= shop.CANCELLED_WATCH


@pytest.mark.parametrize('words,protected', [
    (('メモリー再生成', 'キャンセル', '決定'), True),
    (('チケットを1枚使用します', '決定'), True),
    (('ジュエルを消費します', 'キャンセル', '決定'), True),
    (('獲得アイテム', 'メモリー再生成チケット', 'OK'), False),
    (('アルバム保存', '端末保存'), True),
    (('MEMORY', '生成'), True),
    (('通常の確認', 'キャンセル', '決定'), False),
])
def test_finish_dialog_uses_hiro_regen_and_photo_rules(tmp_path, monkeypatch, words, protected):
    from agent.production.runtime import finish

    rt, _, _, _ = _runtime(tmp_path, 'main', lambda *_: _outcome())
    boxes = [Obj(text=word, rect=Obj(center=Obj(x=215, y=800 + i * 50))) for i, word in enumerate(words)]
    frame = Obj(dialog={}, texts=boxes, boxes=[])
    calls = []

    def settle(runtime):
        calls.append('finish')
        if '決定' in words:
            assert finish._regen_dialog(runtime, frame, list(words), {})
        return False

    monkeypatch.setattr(finish, 'finish_produce_end', settle)
    route._advance_cultivation(lambda *_: calls.append('ordinary'), rt, frame, _page('DIALOG'))
    assert calls == ['finish' if protected else 'ordinary']
    assert not rt.device.taps


def test_unread_story_and_photo_obey_maa_capture_configuration(tmp_path):
    from agent.production.runtime import unread_story as story
    from agent.live_decision.live_core.device import maa_route

    previous = story._save_frame
    saved = []
    trace = route._Trace(tmp_path, 'main', lambda _: None, None)
    with maa_route(Device(), lambda _: (), session=Obj(trace=trace)):
        story._save_frame(lambda: pytest.fail('capture disabled'), 'photo')
        trace.save = lambda *args: saved.append(args)
        story._save_frame(lambda: 'one-frame', 'photo')
        story._save_frame(lambda: 'other-frame')
    assert saved == [('screenshot', 1, 'one-frame'), ('screenshot', 2, 'other-frame')]
    assert story._save_frame is previous


@pytest.mark.parametrize('mode,label,source', [
    ('main', 'r1', 'journal'), ('qualify', 'qualify-2', 'journal'), ('main', 'qualify-2', 'journal'),
    ('main', 'r2', 'active'), ('qualify', 'qualify-2', 'finished'),
])
def test_card_move_uses_the_unfinished_exam_of_this_run(tmp_path, monkeypatch, mode, label, source):
    from agent.production.brain import state
    from agent.production.vision import card_move
    from agent.production.produce import hif
    from agent.production.runtime import loop
    from agent.live_decision.live_core.memory import ExamJournal

    played = []
    rt, core, trace, _ = _runtime(tmp_path, mode, lambda _rt, exam, *_: played.append(exam) or _outcome())
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: 'move-panel'))
    monkeypatch.setattr(card_move, 'is_card_move', lambda img: img == 'move-panel')
    if source == 'active':
        trace.open_exam = label
    else:
        journal = ExamJournal(rt.session, label, pytest.fail)
        journal.save(state.ExamMemory(label), finished=source == 'finished')
    monkeypatch.setattr(core, '_finish_exam', lambda key: None)
    monkeypatch.setattr(core, '_battle_label', lambda _: pytest.fail('covered strip cannot classify the exam'))
    hit = _page('EXAM_CARD_MOVE')
    if source == 'finished' or mode == 'main' and label.startswith('qualify-'):
        message = '找不到这一局没打完的考试记录' if source == 'finished' else 'HIF 场次不符'
        with pytest.raises(loop.ResumeBlocked, match=message):
            rt.handlers[hit.name](rt, rt.screen.frame, hit)
        assert not played
    else:
        assert rt.handlers[hit.name](rt, rt.screen.frame, hit).kind == 'done'
        assert played == [label]
    assert not rt.device.taps


@pytest.mark.parametrize('page', ['CONSULT', 'HIF_ROUND_INTERVAL'])
def test_unconfirmed_store_item_does_not_block_a_later_scene_or_mint_a_purchase(tmp_path, page):
    pending = dict(page=page, segment='main', item=dict(index=3, card_id='unknown'), sdk_success=True, job_id=900)
    rt, core, _, _ = _runtime(tmp_path, 'main', pytest.fail, report=dict(route_pending=pending))
    receipt = rt.device.route_receipts
    assert not receipt.awaiting(core.s, rt.screen.frame, _page('PDRINK_MAX'))
    assert receipt.pending is pending
    assert not receipt.awaiting(core.s, rt.screen.frame, _page('HIF_EXAM_BRIEFING'))
    assert receipt.pending is None and 'produce.deck' in core.s.state.pending_review
    assert not core.s.state.ledger and not rt.device.taps
