"""Use the ordinary route and persistent test receipts, with no device or live frames."""

from copy import deepcopy
from types import SimpleNamespace as Obj

import pytest
from test_live_core_routes import _page, _outcome, _runtime

from agent.route import hiro_hif_exam, hiro_card_rewards
from agent.production.vision import hif as results
from agent.production.vision import ocr, deck, extract, card_select
from agent.production.produce import hif
from agent.production.contracts import Action, Decision
from agent.production.loop.errors import ResumeBlocked


@pytest.fixture
def clock(monkeypatch):
    current = 0.

    def sleep(seconds):
        nonlocal current
        current += seconds
        assert current < 120

    timer = Obj(monotonic=lambda: current, sleep=sleep)
    monkeypatch.setattr(hif, 'time', timer)
    monkeypatch.setattr(hif, 'sleep', sleep)
    return timer


def _handle(rt, hit):
    return rt.handlers[hit.name](rt, rt.screen.frame, hit).kind


def _word(text, x=450, y=1130):
    return ocr.Text(text, ocr.Box(x-20, y-10, x+20, y+10))


def _offer(ids):
    return dict(options=[dict(card_id=key, slot=i, upgrade=0) for i, key in enumerate(ids)])


def _reward(tmp_path, monkeypatch, clock, mode, report=None):
    rt, core, _, events = _runtime(tmp_path, mode, pytest.fail, report=report)
    core.s.clock, core.s.sleep = clock.monotonic, clock.sleep
    core.s.shoot = lambda: rt.screen.frame.img
    monkeypatch.setattr(hif, 'device', Obj(screenshot=core.s.shoot, click=rt.device.tap))
    monkeypatch.setattr(core.deciders, 'decide', lambda *_a, **_kw: Decision(Action.activate_effect(1)))
    return rt, core, events


@pytest.mark.parametrize('mode', ['qualify', 'main', 'hajime', 'nia'])
@pytest.mark.parametrize('closed', [True, None])
@pytest.mark.parametrize('after', [('d', 'e', 'f'), ('a', 'b', 'c'), ('a', None, 'c')])
def test_same_day_receipt_distinguishes_a_new_offer_from_partial_or_residual_cards(
        tmp_path, monkeypatch, clock, mode, closed, after):
    before = ('a', 'b', 'c')

    def options(cards):
        return [card_select.CardOption(ocr.Box(x, 520, x+60, 660),
                                       Obj(_id=k, name=k, upgrade_count=0, effect_display_text=''))
                for x, k in zip((80, 270, 460), cards, strict=True)]

    monkeypatch.setattr(hiro_card_rewards, 'hif_reward_options', lambda _: options)
    monkeypatch.setattr(card_select, 'select_card_options', options)
    monkeypatch.setattr(card_select, 'recommended_index', lambda *_: None)
    monkeypatch.setattr(extract, 'extract', lambda _, image: (_offer(image), 0.))
    monkeypatch.setattr(hif, '_acquire_overlay', lambda _: None)
    rt, core, events = _reward(tmp_path, monkeypatch, clock, mode)
    frame = rt.screen.frame
    frame.img = before

    def acquire(point):
        rt.device.tap(*point)
        rt.device.tap(*hif.ops.RECEIVE_TAP)
        frame.img = after if frame.img == before else 'menu'
        return closed  # True 已见领取按钮关闭，None 只收到点击回执。

    monkeypatch.setattr(hif.ops, 'fast_acquire', acquire)
    core.s.classify = lambda: ('SELECT_CARD' if frame.img != 'menu' else 'ACTION_SELECT', 'produce')
    assert _handle(rt, _page('SELECT_CARD', **_offer(before))) == 'done'
    changed = 'd' in after
    receipt = rt.device.route_receipts.pending
    residual = not changed  # One receive dispatch is sufficient for the animation, never for the ledger.
    assert _handle(rt, _page('SELECT_CARD', **_offer(after))) == ('done' if changed or residual else 'stay')
    if not changed:
        assert rt.device.route_receipts.pending is receipt and receipt['job_id'] == 2
    steps = [e for e in events if e.get('execution')]
    assert [e['execution']['ok'] for e in steps] == ([True, True] if changed else [False])
    assert [r['args']['card_id'] for s in steps for r in s['events'] if r['kind'] == 'CARD_ACQUIRE'] == (['b', 'e'] if changed else [])
    assert core.deciders.farm_picked == (dict(b=1, e=1) if changed else {})
    expected = [(300, 590), hif.ops.RECEIVE_TAP] * (2 if changed else 1)
    assert rt.device.taps == expected + ([core.RESIDUAL_TAP] if residual else [])
    if residual:
        resumed, _, _ = _reward(tmp_path, monkeypatch, clock, mode, deepcopy(rt.device.report))
        assert _handle(resumed, _page('SELECT_CARD', **_offer(after))) == 'stay'
        assert not resumed.device.taps


@pytest.mark.parametrize('mode,scene,title', [('hajime', 'LEGEND_CARD_PICK', '獲得'), ('nia', 'SKILL_CARD_COPY', 'コピー')])
@pytest.mark.parametrize('closed', [True, False])
def test_grid_submission_only_rearms_after_leaving_the_dialog(tmp_path, monkeypatch, clock, mode, scene, title, closed):
    rt, core, events = _reward(tmp_path, monkeypatch, clock, mode)
    cells = [dict(card_id=k, name=k, rect=(40 + i*120, 395, 100, 150)) for i, k in enumerate('abc')]
    monkeypatch.setattr(core, '_no_dup', lambda _: False)

    def grid(_image):
        if closed and len(rt.device.taps) >= 2:
            return {}
        return dict(cards=cells, selected_card=cells[1])

    monkeypatch.setattr(deck, 'read_card_dialog', grid)
    monkeypatch.setattr(ocr, 'screen_texts', lambda image: [_word(title)] if grid(image) else [])
    hit = _page(scene)
    assert _handle(rt, hit) == 'done'
    taps = [(210, 470), (450, 1130)]
    assert rt.device.taps == taps
    assert [e['execution']['ok'] for e in events if e.get('execution')] == [closed]
    assert core.deciders.farm_picked == (dict(b=1) if closed and mode == 'hajime' else {})
    assert rt.device.writes[0]['route_pending']['job_id'] is None
    if closed:
        assert not rt.device.route_receipts.pending
        return
    row = rt.device.route_receipts.pending
    assert row['page'] == scene and row['job_id'] == 2 and row['sdk_success']
    assert _handle(rt, hit) == 'stay' and rt.device.taps == taps
    resumed, _, _ = _reward(tmp_path, monkeypatch, clock, mode, deepcopy(rt.device.report))
    assert _handle(resumed, hit) == 'stay' and not resumed.device.taps
    assert not resumed.device.route_receipts.awaiting(resumed.session, resumed.screen.frame, _page('ACTION_SELECT'))
    assert resumed.device.route_receipts.pending is None

def _retry(tmp_path, monkeypatch, mode, screens):
    scene = 'HIF_EXAM_RESULT' if mode == 'qualify' else 'HIF_FINALS_RANKING'
    label = 'qualify-2' if mode == 'qualify' else 'r2'
    pending = dict(page=scene, segment=mode, label=label, phase='returned', score=15000, rank=2, failed=True)
    report = dict(route_pending=pending) if mode == 'qualify' else {}
    rt, core, trace, _ = _runtime(tmp_path, mode, pytest.fail, report=report, retry=True)
    fields = dict(score=15000, rank=2, passed=False)
    if mode == 'qualify':
        fields.update(exam_no=2)
    else:
        fields.update(kind='final', finals_round=2, outcome='敗退', round_score=9000)
    hit = _page(scene, **fields)
    rt.classify = lambda _: hit
    initial = [_word('再挑戦', 120), _word('あと 3 回', 100, 940), _word('次へ', 590)]
    rt.screen.frame.img = initial
    shots = iter(screens)
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: next(shots) if rt.device.taps else initial, click=rt.device.tap))
    monkeypatch.setattr(hif, 'screen_texts', lambda image: image)
    monkeypatch.setattr(hif, 'retry_button_greyed', lambda *_: False)
    monkeypatch.setattr(results, 'is_hif_result', lambda image: image is initial)
    monkeypatch.setattr(results, 'read_hif_result', lambda _: fields)
    monkeypatch.setattr(hiro_hif_exam, 'read_qualifier_result', lambda *_a, **_kw: dict(fields, exam=2))
    return rt, core, trace, hit, label


_CONFIRM = [_word('所持 5→4', 360, 810), _word('決定')]
_NETWORK = [_word('通信エラー', 320, 740), _word('リトライ', 510)]


@pytest.mark.parametrize('mode', ['qualify', 'main'])
@pytest.mark.parametrize('screens,count', [([_CONFIRM, _NETWORK], 1), ([_CONFIRM, [], _NETWORK], 1),
                                            ([_CONFIRM]*4 + [_NETWORK], 2)])
def test_network_after_confirm_requires_the_matching_restart_before_counting(tmp_path, monkeypatch, clock, mode, screens, count):
    rt, core, trace, hit, label = _retry(tmp_path, monkeypatch, mode, screens)
    _handle(rt, hit)
    assert rt.device.taps == [(120, 1130)] + [(450, 1130)] * count
    assert not trace.exam_retries and not core.retries_used and not core.exam_restarted
    row = rt.device.route_receipts.pending
    assert row['phase'] == 'retrying' and row['retry_kind'] == 'ticket' and row['job_id'] == count + 1
    assert _handle(rt, hit) == 'stay' and len(rt.device.taps) == count + 1

    played = []

    def play(_rt, actual, *_args):
        played.append(actual)
        return _outcome()

    resumed, current, saved, _ = _runtime(tmp_path, mode, play, report=deepcopy(rt.device.report), retry=True)
    monkeypatch.setattr(current, '_finish_exam', lambda _: None)
    monkeypatch.setattr(results, 'is_finals_strip', lambda _: mode == 'main')
    reading = dict(participants=128, finals_round=1)
    monkeypatch.setattr(results, 'read_hif_exam', lambda _: reading)
    assert _handle(resumed, hit) == 'stay'
    assert _handle(resumed, _page('HIF_EXAM')) == 'stay'
    assert not resumed.device.taps and not played and not current.retries_used
    reading.update(participants=64, finals_round=2)
    assert _handle(resumed, _page('HIF_EXAM')) == 'done'
    assert _handle(resumed, _page('HIF_EXAM')) == 'stay'
    assert played == [label] and saved.exam_retries == {label: 1} and current.retries_used == {'ticket': 1}
    assert not resumed.device.taps


@pytest.mark.parametrize('mode', ['qualify', 'main'])
@pytest.mark.parametrize('kind,price', [('free', '所持 5→5'), ('ticket', '所持 5→4')])
def test_same_retry_sheet_follows_visible_button_at_hiro_cadence_once_per_charge(tmp_path, monkeypatch, clock, mode, kind, price):
    # Same sheet, moving footer. Eight reads allow a fourth press if the limit is lost.
    screens = [[_word(price, 360, 810), _word('決定', 490, y)] for y in range(1100, 1180, 10)]
    rt, core, trace, hit, label = _retry(tmp_path, monkeypatch, mode, screens + [[], [], []])
    tap = rt.device.tap
    times = []

    def timed(x, y):
        times.append(clock.monotonic())
        tap(x, y)

    monkeypatch.setattr(hif.device, 'click', timed)
    _handle(rt, hit)
    assert rt.device.taps == [(120, 1130), (490, 1100), (490, 1120), (490, 1140)]
    assert times == pytest.approx([0, .8, 2.4, 4.])
    rows = [entry['route_pending'] for entry in rt.device.writes if (entry.get('route_pending') or {}).get('retry_kind')]
    assert [row['job_id'] for row in rows if row['sdk_success']] == [2, 3, 4]
    assert not rt.device.route_receipts.pending
    assert trace.exam_retries == {label: 1} and core.retries_used == {kind: 1}


@pytest.mark.parametrize('mode', ['qualify', 'main'])
@pytest.mark.parametrize('changed', ['所持 4→3', 'ジュエル'])
def test_retry_never_reconfirms_after_debit_or_jewel(tmp_path, monkeypatch, clock, mode, changed):
    other = [_word(changed, 360, 810), _word('決定', 495)]
    rt, core, trace, hit, label = _retry(tmp_path, monkeypatch, mode, [_CONFIRM, other, other, [], [], []])
    _handle(rt, hit)
    assert rt.device.taps == [(120, 1130), (450, 1130)]
    assert trace.exam_retries == {label: 1} and core.retries_used == {'ticket': 1}


@pytest.mark.parametrize('mode', ['qualify', 'main'])
@pytest.mark.parametrize('reading', ['所持 5→5', '所持 15→14', '券'])
def test_retry_continues_at_hiro_cadence_when_ocr_fluctuates(tmp_path, monkeypatch, clock, mode, reading):
    other = [_word(reading, 360, 810), _word('決定', 495)]
    rt, core, trace, hit, label = _retry(tmp_path, monkeypatch, mode, [_CONFIRM, other, other, [], [], []])
    _handle(rt, hit)
    assert rt.device.taps == [(120, 1130), (450, 1130), (495, 1130)]
    assert trace.exam_retries == {label: 1} and core.retries_used == {'ticket': 1}


@pytest.mark.parametrize('mode', ['qualify', 'main'])
def test_unknown_retap_does_not_reopen_the_first_receipt(tmp_path, monkeypatch, clock, mode):
    rt, core, trace, hit, _ = _retry(tmp_path, monkeypatch, mode, [_CONFIRM]*3 + [[], [], []])
    tap = rt.device.tap

    def missing(x, y):
        if len(rt.device.taps) < 2:
            return tap(x, y)
        rt.device.taps.append((x, y))

    monkeypatch.setattr(hif.device, 'click', missing)
    with pytest.raises(ResumeBlocked, match='未收到本次 Maa 点击回执'):
        _handle(rt, hit)
    assert rt.device.route_receipts.pending['job_id'] == 2
    assert _handle(rt, hit) == 'stay' and len(rt.device.taps) == 3
    assert not trace.exam_retries and not core.retries_used


@pytest.mark.parametrize('mode', ['qualify', 'main'])
@pytest.mark.parametrize('kind', ['free', 'ticket'])
def test_network_before_approval_allows_a_fresh_quote_and_one_restart(tmp_path, monkeypatch, clock, mode, kind):
    initial = [_word('再挑戦', 120), _word('あと 3 回', 100, 940)]
    dialog = [_word('所持 5→5', 360, 810), _word('決定')] if kind == 'free' else _CONFIRM
    screens = [_NETWORK, initial, dialog, [], [], []]
    if mode == 'qualify':
        screens.insert(1, initial)
    rt, core, trace, hit, label = _retry(tmp_path, monkeypatch, mode, screens)
    monkeypatch.setattr(results, 'is_hif_result', lambda _: True)
    _handle(rt, hit)
    assert rt.device.taps == [(120, 1130)] and not core.retries_used
    assert (rt.device.route_receipts.pending or {}).get('phase') != 'retrying'
    _handle(rt, hit)
    assert rt.device.taps == [(120, 1130), (120, 1130), (450, 1130)]
    assert not rt.device.route_receipts.pending and core.retries_used == {kind: 1} and trace.exam_retries == {label: 1}


@pytest.mark.parametrize('mode', ['qualify', 'main'])
def test_missing_confirmation_job_is_neither_repeated_nor_counted(tmp_path, monkeypatch, clock, mode):
    rt, core, trace, hit, _ = _retry(tmp_path, monkeypatch, mode, [_CONFIRM])
    original = rt.device.tap

    def no_receipt(x, y):
        if not rt.device.taps:
            return original(x, y)
        rt.device.taps.append((x, y))

    monkeypatch.setattr(hif.device, 'click', no_receipt)
    with pytest.raises(ResumeBlocked, match='未收到本次 Maa 点击回执'):
        _handle(rt, hit)
    pending = rt.device.route_receipts.pending
    assert pending['phase'] == 'retrying' and pending['job_id'] is pending['sdk_success'] is None
    assert _handle(rt, hit) == 'stay'
    assert rt.device.taps == [(120, 1130), (450, 1130)]
    assert not core.retries_used and not trace.exam_retries
    resumed, current, _, _ = _runtime(tmp_path, mode, pytest.fail, report=deepcopy(rt.device.report), retry=True)
    assert _handle(resumed, hit) == 'stay' and not resumed.device.taps and not current.retries_used


def test_finals_title_reset_preserves_the_existing_unspent_recovery(tmp_path, monkeypatch, clock):
    forced = [_word('日付変更'), _word('タイトルへ')]
    rt, core, trace, hit, _ = _retry(tmp_path, monkeypatch, 'main', [_CONFIRM, [], forced])
    _handle(rt, hit)
    assert core._retry_interrupted and not core.retries_used and not trace.exam_retries
    assert not rt.device.route_receipts.pending and rt.device.taps == [(120, 1130), (450, 1130)]


@pytest.mark.parametrize('mode', ['qualify', 'main'])
def test_later_free_hint_cannot_change_the_confirmed_ticket_price(tmp_path, monkeypatch, clock, mode):
    rt, core, trace, hit, label = _retry(tmp_path, monkeypatch, mode, [_CONFIRM, [_word('無料')], [], []])
    _handle(rt, hit)
    assert rt.device.taps == [(120, 1130), (450, 1130)]
    assert not rt.device.route_receipts.pending and core.retries_used == {'ticket': 1} and trace.exam_retries == {label: 1}
