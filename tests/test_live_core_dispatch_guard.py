"""Exercise the exam ports with observed frames and simulated Maa jobs only."""

import json
from types import SimpleNamespace as NS

import pytest

from agent.production.runtime import guard
from agent.live_decision.exam_loop import ExamNoProgress
from agent.live_decision.live_core import ports, timing
from agent.live_decision.live_core import maa_exam as exam
from agent.live_decision.live_core.loop import Effect, ExamLoop
from agent.live_decision.idol_road_runtime import TowerFrame
from agent.live_decision.live_core.dialogs import Overlay
from agent.live_decision.high_score.contracts import ActionKind, GameAction

SKIP = (658, 770)
SKIP_BOX = (618, 730, 80, 80)
CONFIRM = Overlay('dialog-confirm', (485, 1160), 'end-turn')
DETAIL = Overlay('detail-close', (360, 1160), 'skill-detail')
UPDATE = Overlay('date-change', None, 'data-update')


def _frame(turn=3, *, panel=None, skip=True):
    return NS(turn=turn, panel=panel, skip=skip)


@pytest.fixture
def host(monkeypatch):
    # The background SKIP can still be recognized under a new modal dialog.
    def overlay(host, image, **kwargs):
        return image.panel

    def recognition(name, image, **kwargs):
        return NS(hit=name == 'ProduceRecognitionHealthFlag' or image.skip, best_result=NS(box=SKIP_BOX))

    monkeypatch.setattr(ports, 'resolve_overlay', overlay)
    monkeypatch.setattr(exam, 'resolve_overlay', overlay)
    h = NS(image=_frame(), refreshed=None, now=0., taps=[], log=lambda event: None,
           context=NS(tasker=NS(stopping=False), run_recognition=recognition),
           current_skip=lambda image, turn: SKIP_BOX if image.skip and image.turn == turn else None,
           check_tower_date=lambda image: None)
    h.capture = lambda: h.image

    def click(point, *, purpose):
        h.taps.append(point)
        return getattr(h, 'job', len(h.taps))

    h.click = click
    return h


def _screen(host, session=None):
    device = NS(sequence=0, last_dispatch=None)

    def capture():
        device.sequence += 1
        return host.image

    def tap(x, y):
        job = host.click((x, y), purpose='screen')
        device.last_dispatch = NS(status='succeeded', receipt_id=job)

    device.screenshot, device.tap = capture, tap
    reader = NS(new_memory=ports.TurnMemory, usable=lambda frame: True, selects=lambda image: (),
                decide=lambda *_: 'skip', last_state=NS(),
                frame=lambda image: NS(img=image, remaining=image.turn, signature=(image.turn, 8, 1, (), ())))
    return ports.ScreenPort(host, 'r1', pytest.fail, session, reader, device, lambda image: None,
                            guard=lambda image, point: host.refreshed, communication=pytest.fail,
                            source='recommended', clock=lambda: host.now, sleep=pytest.fail)


@pytest.fixture(params=['screen', 'native'])
def guarded(request, host, monkeypatch):
    if request.param == 'screen':
        yield _screen(host)
        return

    # Force the guard to replace its frame, without loading a device or a template pack.
    def check_tap(screen, x, y, words):
        screen.frame = NS(img=host.refreshed)

    monkeypatch.setattr(guard, 'check_tap', check_tap)
    box = NS(request=NS(state=NS(turns_remaining=3)), pending_action=None)
    bridge = exam.MaaExam(None, host, box, None)
    port = ports.NativePort(bridge, 'r1', pytest.fail, None)
    box.pending_action = GameAction(ActionKind.END_TURN)
    with exam._guard_exam_clicks(host, 'r1'):
        yield port


@pytest.mark.parametrize('refreshed, accepted', [
    (_frame(), True), (_frame(2), False), (_frame(skip=False), False), (_frame(panel=UPDATE), False),
])
def test_guard_refresh_rechecks_turn_button_and_foreground(guarded, host, refreshed, accepted):
    guarded.last_image = host.image
    guarded.attempt = ports.Attempt('skip', 0., frame=NS(remaining=3))
    host.refreshed = refreshed
    job = guarded.tap(*SKIP, phase='primary')
    assert host.taps == ([SKIP] if accepted else [])
    assert job == (1 if accepted else None)
    assert guarded.attempt.confirmed is accepted


@pytest.mark.parametrize('offset, expected', [(2, True), (41, False)])
def test_skip_refresh_uses_the_current_button_rectangle(guarded, host, offset, expected):
    region = (SKIP_BOX[0] + offset, *SKIP_BOX[1:])
    host.refreshed = _frame()
    host.context.run_recognition = lambda *_a, **_kw: NS(hit=True, best_result=NS(box=region))
    host.current_skip = lambda img, _: region if img is host.refreshed else SKIP_BOX
    guarded.last_image = host.image
    guarded.attempt = ports.Attempt('skip', 0., frame=NS(remaining=3))
    assert guarded.tap(*SKIP, phase='primary') == (1 if expected else None)
    assert host.taps == ([SKIP] if expected else [])


@pytest.mark.parametrize("visible, clear", [(True, True), (False, True), (True, False)])
def test_fixed_skip_is_available_on_a_known_exam_frame_only(host, visible, clear):
    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle

    port = _screen(host)
    img = _frame(skip=False)
    current = NS(remaining=3, img=img, cards=(object(),) if visible else (), floating=not clear, empty_hand=False)
    point = port._point(current, 'skip', initial=NS(remaining=3))
    assert point == ((663, 781) if clear and visible else None)
    assert port._point(current, 'skip', initial=NS(remaining=2)) is None

    battle = object.__new__(IdolRoadMaaBattle)
    battle.target = lambda *_: None
    battle.live_screen = NS(observation=NS(turns=3))
    battle.remaining_turns = lambda _: 3
    battle.recognition = lambda *_: False
    boxes = ((264, 880 if clear else 720, 192, 248),)
    battle.hand_boxes = lambda _: (boxes if visible else (), (0,))
    assert battle.current_skip(img, 3) == ((621, 739, 85, 85) if visible and clear else None)
    assert battle.current_skip(img, 2) is None


def test_three_stale_refreshes_use_only_the_next_decision_frame(host):
    port = _screen(host)
    port.dialog_top = lambda _: None
    captures = []

    def capture():
        captures.append(True)
        return _frame(2)

    port._capture = capture
    for i in range(5):
        port.last_image = _frame()
        frame = port.recognize(port.last_image)
        assert port.dispatch(frame, force_skip=False) is (i == 3)
        if i == 3:
            assert port.attempt.frame.img is frame.img
            port.attempt = None
    assert host.taps == [SKIP] and len(captures) == 4


@pytest.mark.parametrize('target, expected', [((147, 1213), True), ((233, 1200), False), (None, False)])
def test_drink_refresh_allows_the_same_icon_in_the_other_exam_row(guarded, host, target, expected):
    point = (147, 1200)
    host.refreshed = _frame()
    host.current_drink_target = lambda img, *_: target if img is host.refreshed else point
    guarded.last_image = host.image
    guarded.attempt = ports.Attempt('drink:1', 0., frame=NS(remaining=3))
    if isinstance(guarded, ports.NativePort):
        guarded.box.pending_action = GameAction(ActionKind.USE_DRINK, source_slot=1, drink_id='22')
    else:
        guarded.reader.physical_slot = lambda *_: 1
        guarded.reader.drink_point = lambda frame, slot: host.current_drink_target(frame.img)
    assert guarded.tap(*point, phase='drink-open') == (1 if expected else None)
    assert host.taps == ([point] if expected else [])


@pytest.mark.parametrize('phase, title, label', [
    ('dialog-confirm', 'ターン終了', 'くはい'), ('drink-use', 'Pドリンク詳細', '使う'),
])
@pytest.mark.parametrize('dx, expected', [(2, True), (50, False), (None, False)])
def test_refreshed_text_control_must_still_cover_the_original_tap(
        guarded, host, monkeypatch, phase, title, label, dx, expected):
    import numpy as np

    from agent.live_decision.live_core import dialogs

    monkeypatch.setattr(ports, 'resolve_overlay', dialogs.resolve_overlay)
    monkeypatch.setattr(exam, 'resolve_overlay', dialogs.resolve_overlay)
    image = np.zeros((1280, 720, 3), np.uint8)
    image[900:950, 30:690] = (0, 173, 255)
    image[910:940, 50:170] = 255
    host.refreshed = image
    heading = title if dx is not None else '日付変更'
    host.ocr = lambda *_a, **_kw: [NS(text=heading, box=(70, 908, 160, 28)),
                                   NS(text=label, box=(460 + (dx or 0), 1146, 80, 28))]
    guarded.last_image = host.image
    if phase == 'drink-use':
        guarded.attempt = ports.Attempt('drink:1', 0., phases={'drink-open'})
        if isinstance(guarded, ports.NativePort):
            guarded.box.pending_action = GameAction(ActionKind.USE_DRINK, source_slot=1, drink_id='22')
    else:
        guarded.attempt = ports.Attempt('skip', 0., phases={'primary'})
    point = (500, 1160)
    assert guarded.tap(*point, phase=phase) == (1 if expected else None)
    host.refreshed = image.copy()
    assert guarded.tap(*point, phase=phase) is None
    assert host.taps == ([point] if expected else [])


def test_withdrawn_close_is_not_a_receipt_and_real_close_is_not_repeated(guarded, host):
    panel = _frame(panel=DETAIL)
    guarded.last_image = panel
    host.refreshed = _frame()
    assert guarded.overlay(panel) and not host.taps
    host.refreshed = _frame(panel=DETAIL)
    for _ in range(2):
        guarded.last_image = panel
        assert guarded.overlay(panel)
    assert host.taps == [DETAIL.point]


@pytest.mark.parametrize('reason', ['cancel-danger', 'drink-detail'])
@pytest.mark.parametrize('after', ['same', 'gone', 'replaced', 'withdrawn', 'identical-capture'])
def test_missed_cancel_rechecks_the_original_foreground(guarded, host, reason, after):
    guarded.clock = lambda: host.now
    host.result_page_ready = lambda _: False
    phase = 'drink-cancel' if reason == 'drink-detail' else 'auxiliary'
    if phase == 'drink-cancel':
        guarded.attempt = ports.Attempt('drink:1', 0., phases={'drink-open'}, unavailable=True)
    cancel = Overlay(phase, (210, 1160), reason)
    image = guarded.last_image = host.refreshed = _frame(panel=cancel)
    assert guarded.overlay(image)
    host.now += .2
    guarded.last_image = _frame(panel=cancel)
    assert guarded.overlay(guarded.last_image)
    assert host.taps == [cancel.point]
    host.now += .9
    panel = {'gone': None, 'replaced': Overlay('covered', None, 'dialog')}.get(after, cancel)
    current = guarded.last_image if after == 'identical-capture' else _frame(panel=panel)
    guarded.last_image = current
    host.refreshed = _frame(panel=UPDATE) if after == 'withdrawn' else current
    assert guarded.overlay(current) is (panel is not None)
    assert host.taps == [cancel.point] * (2 if after == 'same' else 1)


def test_refresh_of_same_animation_needs_no_selected_card(host):
    port = _screen(host)
    port.last_image = _frame(skip=False)
    host.refreshed = _frame(skip=False)
    port.animation(port.last_image)
    assert host.taps == [timing.STAGE_POINT]


@pytest.mark.parametrize('reason, shift, expected', [
    ('deck-list', 18, True), ('deck-list', 60, False), ('skill-detail', 18, False), ('effects', 18, False),
])
def test_only_deck_close_with_icon_uses_the_refreshed_label_bounds(guarded, host, reason, shift, expected):
    current = Overlay.control('detail-close', (320, 1146, 80, 28), reason)
    fresh = Overlay.control('detail-close', (320 + shift, 1146, 80, 28), reason)
    image = guarded.last_image = _frame(panel=current)
    host.refreshed = _frame(panel=fresh)
    assert guarded.overlay(image)
    assert host.taps == ([current.point] if expected else [])


@pytest.mark.parametrize('reason', ['skill-detail', 'effects', 'deck-list'])
@pytest.mark.parametrize('after', ['same', 'shifted', 'moved', 'dialog', 'gone'])
def test_persistent_details_recheck_the_same_close_and_never_confirm_other_panels(
        guarded, host, monkeypatch, reason, after):
    from agent.production.produce import ops

    guarded.clock = lambda: host.now
    first = Overlay('detail-close', (360, 1160), reason)
    panel = _frame(panel=first)
    guarded.last_image = host.refreshed = panel
    seen = []

    def difference(previous, current, *, roi):
        seen.append(roi)
        assert previous is panel and current is not previous
        return 0.

    monkeypatch.setattr(ops, 'roi_diff', difference)
    assert guarded.overlay(panel)
    assert guarded.overlay(panel) and host.taps == [first.point] and not seen
    host.now += 2.1
    second = {'same': first, 'shifted': Overlay('detail-close', (362, 1161), reason),
              'moved': Overlay('detail-close', (382, 1161), reason), 'dialog': CONFIRM, 'gone': None}[after]
    guarded.capture = pytest.fail
    host.image = host.refreshed = _frame(panel=second)
    assert guarded.overlay(host.image) is (second is not None)
    assert seen == ([second.point] if after in ('same', 'shifted') else [])
    assert host.taps == [first.point] + ([second.point] if after in ('same', 'shifted') else [])


@pytest.mark.parametrize('token', ['play:0', 'skip'])
def test_repeated_misses_are_per_observed_hand_not_just_an_action_name(guarded, host, token):
    for index, name in enumerate(('A', 'A', 'B', 'B', 'B')):
        image = _selected(f'fresh-{index}', hand=(name, 'C'))
        if isinstance(guarded, ports.NativePort):
            frame = guarded.bridge.recognized_frame(image, NS(observation=image.state))
        else:
            frame = NS(signature=(3, 8, 1, ((name, True), ('C', True)), ()))
        guarded.attempt = ports.Attempt(token, 0., frame)
        if index == 4 and token == 'skip':
            with pytest.raises(ExamNoProgress, match='repeated_skip_no_effect'):
                guarded._complete(Effect.MISSED)
        else:
            assert guarded._complete(Effect.MISSED) is Effect.MISSED
            assert guarded.same_misses == (1, 2, 1, 2, 3)[index]
            assert (token in guarded.memory.blocked) == (index == 4)
    assert not host.taps


def test_missing_primary_job_leaves_the_dispatched_action_unconfirmed(guarded, host):
    guarded.last_image = host.image
    guarded.attempt = ports.Attempt('skip', 0., frame=NS(remaining=3))
    host.refreshed, host.job = _frame(), None
    with pytest.raises(ValueError, match='Maa'):
        guarded.tap(*SKIP, phase='primary')
    assert host.taps == [SKIP] and guarded.pending and not guarded.attempt.confirmed


@pytest.mark.parametrize('phase, remaining', [('card-open', ('A',)), ('card-confirm', ('A', None))])
def test_losing_sight_of_another_card_cannot_commit_the_selected_one(host, phase, remaining):
    def hand(*names):
        cards = tuple((name, True) if name else (None, None) for name in names)
        return NS(img=_frame(), remaining=3, signature=(3, 8, 1, cards, ()))

    port = _screen(host)
    port.attempt = ports.Attempt('play:0', 0., hand('A', 'B'), phases={phase})
    port.reader.commit = pytest.fail
    assert port.reconcile(hand(*remaining)) is Effect.WAIT
    assert port.pending and not host.taps


@pytest.fixture
def session(tmp_path):
    return NS(trace=NS(dir=tmp_path, produce_run_id='task-1'),
              state=NS(produce={}, sources={}, exam=None, exam_session=NS(label=None)))


def _selected(fid, *, markers=((243, 1100),), hand=('A', 'B'), turn=3, hp=8, genki=1, panel=None):
    state = TowerFrame(fid, turn, 'dance', 40, hp, genki, hand, (), (0, 1))
    return NS(turn=turn, skip=True, panel=panel, markers=markers, state=state,
              layout=((turn, hp, genki), ((30, 145), (60, 145))[:len(hand)]))


@pytest.mark.parametrize('previous,first,second,expected', [
    (7, ports.HIRO_SKIP_BOX, SKIP_BOX, 6),  # hand arrived before the item
    (7, None, None, 6),                     # a permanently unreadable SKIP is fine
    (7, SKIP_BOX, None, 5),                 # ordinary fast path
    (6, ports.HIRO_SKIP_BOX, None, 5),      # another move on an established turn
])
def test_native_deal_reads_past_item_animation_without_requiring_skip(host, previous, first, second, expected):
    def deal(name, genki, skip):
        image = _selected(name, turn=6, hp=32, genki=genki, hand=('666', '643', '864'), markers=())
        image.skip = skip
        return image

    frames = iter((deal('arriving', 5, first), deal('settled', 6, second)))
    host.capture = lambda: next(frames)
    host.observe_live = lambda img: NS(observation=img.state, skip=img.skip)
    box = NS(request=NS(state=NS(turns_remaining=previous)), pending_action=None)
    bridge = exam.MaaExam(None, host, box, None)
    port = ports.NativePort(bridge, 'qualify-1', pytest.fail, None)
    port.overlay = lambda *_a, **_k: False
    port.ended = lambda img: False
    port.animation = pytest.fail
    gaps = []

    def dispatch(frame, *, force_skip):
        assert not force_skip
        bridge.settlement = frame.screen.observation.genki
        return True

    port.dispatch = dispatch
    driver = ExamLoop(port, clock=lambda: 0., sleep=gaps.append)
    driver.last_turn = previous
    assert driver.run() == expected
    assert gaps == ([timing.STABLE_GAP] if expected == 6 else [])
    assert not host.taps


@pytest.mark.parametrize('action', ['skip', 'drink:0'])
@pytest.mark.parametrize('hand,changed', [
    (('C', 'D'), True), (('A', 'B', 'C'), True), (('B', 'A'), False),
    (('A', None), False), (('A', 'B'), False),
])
def test_existing_dispatch_image_distinguishes_a_replaced_row(host, action, hand, changed):
    box = NS(request=NS(state=NS(turns_remaining=3)), pending_action=None)
    bridge = exam.MaaExam(None, host, box, None)
    port = ports.NativePort(bridge, 'qualify-1', pytest.fail, None)
    host.observe_live = lambda img: NS(observation=img.state)
    old, fresh = _selected('initial'), _selected('fresh', hand=hand)
    frame = port.recognize(old)
    port.attempt = ports.Attempt(action, 0., frame)
    assert port._turn_changed_before_tap(frame, fresh) is changed
    assert port.recognize(fresh).screen.observation is fresh.state
    assert not host.taps


def test_pending_turn_commit_does_not_lose_the_pre_tap_item_check(host):
    box = NS(request=NS(state=NS(turns_remaining=7)), pending_action=None)
    bridge = exam.MaaExam(None, host, box, None)
    port = ports.NativePort(bridge, 'qualify-1', pytest.fail, None)
    port.signature = lambda img: img.layout
    first = _selected('deal', turn=6, hp=32, genki=5, markers=())
    frame = bridge.recognized_frame(first, NS(observation=first.state, skip=ports.HIRO_SKIP_BOX))
    port.attempt = ports.Attempt('play:0', 0.)
    assert port.settling_turn(frame, None)
    assert not port.settling_turn(frame, 7)
    port.attempt = None
    assert not port.settling_turn(frame, 6)
    assert port._turn_changed_before_tap(frame, _selected('settled', turn=6, hp=32, genki=6))
    assert not port._turn_changed_before_tap(frame, _selected('still', turn=6, hp=32, genki=5))
    assert not port._turn_changed_before_tap(frame, _selected('unreadable', turn=6, hp=None, genki=None))
    assert not port._turn_changed_before_tap(frame, NS(layout=None))
    assert port._turn_changed_before_tap(frame, NS(layout=((6, 32, 5), ((15, 145), (45, 145), (75, 145)))))
    assert not port._turn_changed_before_tap(frame, NS(layout=((6, 32, 5), ((31, 145), (61, 145)))))
    assert not host.taps


@pytest.fixture
def opened(guarded, host):
    port = guarded
    port.clock = lambda: host.now
    port.sleep = lambda seconds: setattr(host, 'now', host.now + seconds)
    port.dialog_top = lambda img: 120 if img.panel else None
    port.selects = lambda img: img.markers
    port.signature = lambda img: img.layout
    before = _selected('initial', markers=())
    host.image = host.refreshed = port.last_image = before
    host.rebound = []
    if isinstance(port, ports.NativePort):
        host.live_screen = NS(observation=before.state)
        host.observe_live = lambda img: NS(observation=img.state)
        host.remaining_turns = lambda img: img.turn
        host.action_feedback = lambda *a, **kw: NS(read=lambda img: None)
        host.card_confirmation = None
        host.same_live = lambda a, b: a.observation.hand == b.observation.hand
        host.reobserve_no_effect = lambda req, action, screen: NS(request=screen.observation)
        port.bridge.selects = port.selects
        port.bridge.card_target = (185, 870, 110, 200)
        host.current_card_target = lambda img, screen, slot: (screen, slot, port.bridge.card_target)
        port.box.request.snapshot_id = 'initial'
        port.box.request.state.actions_remaining = 1
        port.box.pending_action = GameAction(ActionKind.PLAY_CARD, card_instance_id='first', source_slot=0)
        port.box.reobserve_unsubmitted = lambda before, action, req: host.rebound.append(req.frame_id)
    else:
        port.reader.frame = lambda img: NS(img=img, remaining=img.turn, signature=(
            *img.layout[0], tuple((name, True) for name in img.state.hand), ()))
    port.attempt = ports.Attempt('play:0', 0., port.recognize(before), card_point=(240, 970), layout=before.layout)
    assert port.tap(240, 970, phase='card-open') == 1
    host.image = host.refreshed = port.last_image = _selected('marked')
    return port


@pytest.fixture
def selected(opened, host):
    port = opened
    assert port.tap(240, 970, phase='card-confirm') == 2
    host.now = timing.SELECT_GRACE
    return port


def _observe(port, host, current, *, recheck=None, guard_frame=None):
    port.last_image = current
    host.image = current if recheck is None else recheck
    host.refreshed = host.image if guard_frame is None else guard_frame
    return port.reconcile(port.recognize(current))


@pytest.mark.parametrize('turn,markers,accepted', [(3, ((243, 1100),), True), (2, ((243, 1100),), False),
                                                  (3, ((540, 1100),), False)])
def test_fresh_select_guard_rebinds_the_target_without_another_hand_read(opened, host, turn, markers, accepted):
    host.remaining_turns = lambda image: image.turn
    host.refreshed = _selected('refresh', markers=markers, turn=turn)
    opened._selection_has_changed = pytest.fail
    assert bool(opened.tap(240, 970, phase='card-confirm')) == accepted
    assert len(host.taps) == 1 + accepted


@pytest.mark.parametrize('next_scene', ['deal', 'extra', 'direct', 'result'])
def test_confirmed_card_survivors_do_not_commit_during_turn_end(selected, host, next_scene):
    port = selected
    if isinstance(port, ports.NativePort):
        # A confirmation after restoring the SELECT no longer has the original image.
        port.attempt.frame = None
        port.bridge.feedback = NS(read=lambda img: img.state)
        port.box.observe_transition = lambda *args: None
    else:
        port.reader.commit = lambda *args: None
    short = _selected('survivor', hand=('B',), markers=())
    after = _selected('next', hand=('C', 'D', 'E'), turn=2, markers=())
    stable = _selected('extra', hand=('B',), markers=())
    images = {'deal': [short, None, after], 'direct': [after],
              'extra': [short, stable], 'result': [short]}[next_scene] + ['ranking']
    captures, settled, gaps = [], [], []
    read = iter(images)

    def ended(image):
        if image != 'ranking':
            return False
        if isinstance(port, ports.NativePort):
            port.bridge.settlement = 'ranking'
        else:
            port.result = 'ranking'
        return True

    port.capture = lambda: captures.append(next(read)) or captures[-1]
    port.overlay = lambda *_a, **_k: False
    port.ended = ended
    port.dispatch = pytest.fail
    original = port.reconcile
    port.reconcile = lambda frame: settled.append(frame.img) or original(frame)
    driver = ExamLoop(port, clock=port.clock, sleep=gaps.append)
    assert driver.run() == 'ranking'
    assert settled == {'deal': [after], 'extra': [stable], 'direct': [after], 'result': []}[next_scene]
    assert captures == images and len(host.taps) == 2
    assert gaps[0] == (timing.POLL if next_scene == 'direct' else timing.STABLE_GAP)
    assert gaps[1:] == [timing.POLL] * (len(images) - 2)


def test_first_tap_and_known_extra_action_need_no_settle_read(opened, host):
    assert not opened.settling_play(opened.recognize(_selected('first', hand=('B',), markers=())))
    assert len(host.taps) == 1
    if isinstance(opened, ports.NativePort):
        opened.box.request.state.actions_remaining = 2
        assert opened.tap(240, 970, phase='card-confirm') == 2
        assert not opened.settling_play(opened.recognize(_selected('extra', hand=('B',), markers=())))


@pytest.mark.parametrize('other, changed', [('B', False), (None, False), ('C', True)])
def test_select_uses_readable_cards_and_keeps_real_conflicts(selected, other, changed):
    assert selected._selection_has_changed(_selected('again', hand=('A', other))) is changed


@pytest.mark.parametrize('names, expected', [(('A', 'B'), True), ((None, 'B'), True), ((None, None), False),
                                            (('Z', 'B'), False), (('B', 'A'), False)])
def test_screen_target_can_use_unchanged_other_slots_but_not_a_different_card(host, names, expected):
    port = _screen(host)
    port.reader.physical_slot = lambda *_: 0
    cards = [NS(rect=NS(center=(x, 920))) for x in (180, 420)]

    def view(hand):
        return NS(remaining=3, cards=cards, signature=(3, 8, 1, tuple((x, True) for x in hand), ()))

    assert port._point(view(names), 'play:0', initial=view(('A', 'B'))) == ((180, 920) if expected else None)


@pytest.mark.parametrize('marks', [((197, 1100), (243, 1100)), ((243, 1100), (195, 1100), (285, 1100))])
def test_persistent_select_uses_the_bound_card_even_when_the_ocr_word_splits(selected, host, marks):
    assert _observe(selected, host, _selected('split', markers=marks),
                    recheck=_selected('whole')) is Effect.WAIT
    assert host.taps == [(240, 970)] * 2 + [(243, 990)]


def test_held_select_retaps_without_replacing_the_confirmation_or_reopening(selected, host):
    port = selected
    original = getattr(host, 'card_confirmation', None)
    host.now = timing.SELECT_GRACE - .01
    assert _observe(port, host, _selected('early')) is Effect.WAIT
    assert host.taps == [(240, 970)] * 2
    host.now += .02
    assert _observe(port, host, _selected('stuck'), recheck=_selected('still')) is Effect.WAIT
    assert host.taps == [(240, 970)] * 2 + [(243, 990)]
    assert port.attempt.confirmed and port.pending
    assert getattr(host, 'card_confirmation', None) is original
    assert port.tap(240, 970, phase='card-confirm') is None
    assert _observe(port, host, _selected('again')) is Effect.WAIT
    assert _observe(port, host, _selected('unplayable')) is Effect.WAIT
    assert host.taps[2:] == [(243, 990)] * 2 + [timing.STAGE_POINT]
    assert _observe(port, host, _selected('fading')) is Effect.WAIT
    assert _observe(port, host, _selected('cleared', markers=())) is Effect.MISSED
    assert 'play:0' in port.memory.blocked and not port.pending and len(host.taps) == 5
    if isinstance(port, ports.NativePort):
        assert host.rebound == ['cleared']


@pytest.mark.parametrize('changed', [
    dict(markers=()), dict(markers=((280, 1100),)), dict(markers=((243, 1131),)),
    dict(markers=((243, 1100), (400, 1100))), dict(turn=2), dict(hp=7), dict(genki=2),
    dict(hand=('B',)), dict(hand=('A', 'C')), dict(panel=DETAIL),
])
@pytest.mark.parametrize('stage', ['recheck', 'guard_frame'])
def test_held_select_cannot_retap_after_observed_change(selected, host, changed, stage):
    port = selected
    assert _observe(port, host, _selected('held'), **{stage: _selected('new', **changed)}) is Effect.WAIT
    assert len(host.taps) == 2 and port.pending
    assert _observe(port, host, _selected('held-again')) is Effect.WAIT
    assert host.taps[2:] == [(243, 990)]


def test_downstream_confirmation_never_rearms_a_hand_marker(selected, host):
    selected.attempt.phases.add('dialog-confirm')
    assert _observe(selected, host, _selected('stale')) is Effect.WAIT
    assert len(host.taps) == 2 and selected.pending


def test_real_success_after_retap_preempts_another_stale_marker(selected, host):
    port = selected
    assert _observe(port, host, _selected('held')) is Effect.WAIT
    assert host.taps[2:] == [(243, 990)]
    observed = []
    if isinstance(port, ports.NativePort):
        port.bridge.feedback = NS(read=lambda img: img.state)
        port.box.observe_transition = lambda before, action, step: observed.append(step.frame_id)
    else:
        port.reader.commit = lambda memory, key: observed.append(key)
    assert _observe(port, host, _selected('played', hand=('B',))) is Effect.APPLIED
    assert not port.pending and not port.memory.blocked and len(host.taps) == 3
    assert len(observed) == 1


@pytest.mark.parametrize('phase', ['initial', 'recheck', 'guard_frame'])
@pytest.mark.parametrize('floating', [True, False])
def test_select_residue_on_a_departing_card_is_never_another_play(selected, host, monkeypatch, phase, floating):
    import numpy as np

    from agent.production.vision import hand_slots

    class Image(np.ndarray):
        pass

    # Use the real Hiro pink-number distinction. Only the badge centre, HUD
    # and the lagging SELECT are supplied by the offline screen fixture.
    monkeypatch.setattr(hand_slots, 'raised_card', lambda _: (240, 810))
    image = np.zeros((1280, 720, 3), np.uint8).view(Image)
    vars(image).update(vars(_selected('transition')))
    if not floating:
        image[600:610, 225:255] = (64, 32, 242)
    assert hand_slots.played_card_floating(image) == floating
    start = image if phase == 'initial' else _selected('holding')
    options = {} if phase == 'initial' else {phase: image}
    assert _observe(selected, host, start, **options) is Effect.WAIT
    assert host.taps[2:] == ([] if floating else [(243, 990)])


def test_a_started_move_cannot_rearm_the_original_card_even_with_a_held_marker(selected, host):
    if isinstance(selected, ports.NativePort):
        host.pending_record = {'pending': {'choice_progress': {'steps': {'preview-0': {'job': 42}}}}}
    else:
        selected.moves.receipts.append({'job': 42})
    assert _observe(selected, host, _selected('old marker')) is Effect.WAIT
    assert len(host.taps) == 2


@pytest.mark.parametrize('shift, expected', [(1, True), (150, False)])
def test_original_tap_can_still_hit_the_rebound_card_after_a_small_detection_shift(guarded, host, shift, expected):
    before = _selected('begin', markers=())
    host.refreshed = guarded.last_image = _selected('same', markers=())
    target = (240, 970)
    if isinstance(guarded, ports.NativePort):
        host.live_screen = NS(observation=before.state)
        host.retry_selection_target = lambda *_: (190 + shift, 870, 100, 200)
        host.current_card_target = lambda *_: (host.live_screen, 0, host.retry_selection_target())
        guarded.box.pending_action = GameAction(ActionKind.PLAY_CARD, card_instance_id='first', source_slot=0)
        frame = NS(img=before, screen=host.live_screen)
    else:
        def read(img):
            x = 240 + (0 if img is before else shift)
            rect = NS(center=(x, 970), x1=x - 50, x2=x + 50, y1=870, y2=1070)
            return NS(img=img, cards=[NS(rect=rect)], remaining=3, signature=(3, 8, 1, (('A', True),), ()))
        guarded.reader.frame = read
        guarded.reader.physical_slot = lambda *_: 0
        frame = read(before)
    guarded.attempt = ports.Attempt('play:0', 0., frame, phases={'card-open'}, card_point=target)
    job = guarded.tap(*target, phase='card-open')
    assert host.taps == ([target] if expected else [])
    assert job == (1 if expected else None)


def test_screen_restore_consumes_only_remaining_select_attempts(host, session):
    original = _screen(host, session)
    original.reader.frame = lambda img: NS(img=img, remaining=3, signature=(3, 8, 1, (('A', True), ('B', True)), ()))
    host.image = _selected('original')
    original.attempt = ports.Attempt('play:0', 0., original.recognize(original.capture()),
                                     card_point=(240, 970), layout=host.image.layout)
    for phase in ('card-open', 'card-confirm'):
        original.tap(240, 970, phase=phase)
    for phase in ('card-retap-1', 'card-retap-2', 'card-deselect'):
        resumed = _screen(host, session)
        resumed.sleep = lambda seconds: setattr(host, 'now', host.now + seconds)
        resumed.reader.frame = original.reader.frame
        resumed.dialog_top = lambda img: None
        resumed.reader.selects = lambda img: img.markers
        resumed.reader.signature = lambda img: img.layout
        host.now += timing.SELECT_GRACE + .1
        assert resumed.reconcile(resumed.recognize(resumed.capture())) is Effect.WAIT
        saved = json.loads((session.trace.dir / 'exam_memory.json').read_bytes())['screen_pending']
        assert saved['confirmed']['job'] == 2 and saved['receipts'][-1]['phase'] == phase
    assert host.taps == [(240, 970)] * 2 + [(243, 990)] * 2 + [timing.STAGE_POINT]


@pytest.mark.parametrize('case', ['same', 'preflight', 'mismatch', 'legacy', 'choice'])
def test_native_deselect_clears_only_its_own_ineffective_confirmation(host, case):
    box = NS(pending_action=None, request=NS(snapshot_id='initial', state=NS(turns_remaining=3)))
    bridge = exam.MaaExam(None, host, box, None)
    port = ports.NativePort(bridge, 'r1', pytest.fail, None)
    box.pending_action = GameAction(ActionKind.PLAY_CARD, card_instance_id='first', source_slot=0)
    before, latest = _selected('begin', markers=()), _selected('after', markers=())
    receipt = NS(action=box.pending_action, snapshot_id='other' if case == 'mismatch' else 'initial',
                 previous=before.state, confirm_frame_id='confirm')
    host.live_screen = NS(observation=before.state)
    host.native_session = NS(creation_receipt=receipt, creation_preflight={'after'} if case == 'preflight' else set(),
                             choice_receipts=['done'] if case == 'choice' else [])
    host.algorithm = 'gakumas-engine'
    if case == 'legacy':
        host.native_session = None
        host.algorithm = 'legacy'
    host.card_confirmation = NS()
    host.same_live = lambda a, b: a.observation.hand == b.observation.hand
    host.reobserve_no_effect = lambda *_: None
    bridge.action_taps, bridge.last_job = 5, 96
    port.selects = lambda img: img.markers
    port.attempt = ports.Attempt('play:0', port.clock(), phases={
        'card-open', 'card-confirm', 'card-retap-1', 'card-retap-2', 'card-deselect'})
    discarded = []
    box.discard_unsubmitted = lambda *args, **kw: discarded.append(kw['observed_no_effect'])
    host.observe_live = lambda img: NS(observation=img.state)
    result = port.reconcile(port.recognize(latest))
    if case in ('same', 'legacy'):
        assert result is Effect.MISSED and discarded == [True] and not port.pending
        assert not host.native_session or host.native_session.creation_receipt is None
    else:
        assert result is Effect.WAIT and not discarded and port.pending
        assert host.native_session.creation_receipt is receipt
    assert not host.taps


def test_confirmed_skip_waits_through_handback_and_cannot_be_cleared_by_native(host, session):
    first = _screen(host, session)
    loop = ExamLoop(first, clock=lambda: host.now)
    loop.tick()
    host.image = _frame(panel=CONFIRM)
    loop.tick()
    loop.tick()  # The confirmation dialog lingers.
    host.image = _frame()
    host.now += timing.EFFECT_WAIT + 1
    loop.tick()
    loop.tick()
    assert first.pending and host.taps == [SKIP, CONFIRM.point]
    first.finish()

    path = session.trace.dir / 'exam_memory.json'
    saved = path.read_bytes()
    bridge = exam.MaaExam(None, host, NS(pending_action=None), None)
    with pytest.raises(ExamNoProgress, match='screen_exam_resume_pending'):
        ports.NativePort(bridge, 'r1', pytest.fail, session)
    assert path.read_bytes() == saved

    resumed = _screen(host, session)
    loop = ExamLoop(resumed, clock=lambda: host.now)
    loop.tick()
    assert resumed.pending and [r['job'] for r in resumed.attempt.receipts] == [1, 2]
    host.image = _frame(2)
    loop.tick()
    assert not resumed.pending and 'screen_pending' not in json.loads(path.read_bytes())
    assert host.taps == [SKIP, CONFIRM.point]


@pytest.mark.parametrize('job', [None, 0, True])
def test_success_without_positive_job_keeps_original_skip_and_blocks_confirm_replay(host, session, job):
    port = _screen(host, session)
    loop = ExamLoop(port, clock=lambda: host.now)
    loop.tick()

    host.job = job
    host.image = _frame(panel=CONFIRM)
    with pytest.raises(ValueError, match='Maa'):
        loop.tick()
    port.finish()
    pending = json.loads((session.trace.dir / 'exam_memory.json').read_bytes())['screen_pending']
    assert [r['job'] for r in pending['receipts']] == [1]
    assert pending['sending']['phase'] == 'dialog-confirm' and pending['sending']['job'] is None
    with pytest.raises(ExamNoProgress, match='screen_exam_unconfirmed_dispatch'):
        _screen(host, session)
    assert host.taps == [SKIP, CONFIRM.point]
