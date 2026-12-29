"""Reversible Tower navigation only. No real controller, archive or game."""
from types import SimpleNamespace

import numpy as np
import pytest

from agent.live_decision import idol_road_maa as tower
from agent.live_decision import idol_road_navigation as navigation
from agent.idol_road_search import formation


def frame(edge=1, layer=24, x=262):
    image = np.zeros((1280, 720, 3), np.uint8)
    image[0, 0] = edge, layer, x - 100
    return image


@pytest.fixture
def reader(monkeypatch):
    battle = object.__new__(tower.IdolRoadMaaBattle)
    clock = SimpleNamespace(now=0., day='today')
    battle.sequence = 10
    battle.image = frame()
    battle.tower_navigation = True
    battle.algorithm = 'recorded'
    battle.log = lambda _: None
    events = []
    jobs = iter([101, 102])
    tasker = SimpleNamespace(stopping=False)
    battle.context = SimpleNamespace(tasker=tasker)

    def click(point, *, purpose, revalidate=None):
        if revalidate is not None:
            assert revalidate(battle.image)
        events.append((purpose, point))
        return next(jobs)

    def swipe(*args):
        events.append(('swipe', args))
        return SimpleNamespace(wait=lambda: SimpleNamespace(job_id=next(jobs), succeeded=True))

    def overview(image):
        edge, layer, x = map(int, image[0, 0])
        return SimpleNamespace(layer=layer, page=1 if edge == 0 else 2,
                               previous_page=(x + 100, 673), next_page=(x + 294, 673))

    def poll(read, purpose):
        for at, image in battle.frames:
            clock.now = at
            battle.sequence += 1
            battle.image = image
            value = read(image)
            if value is not None:
                return value
        return None

    tasker.controller = SimpleNamespace(post_swipe=swipe)
    battle.click = click
    battle.formation_ocr = lambda image: image
    battle.poll = poll
    monkeypatch.setattr(tower, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(tower, 'STABLE_GAP', .4)
    monkeypatch.setattr(navigation, 'tower_game_day', lambda: clock.day)
    monkeypatch.setattr(tower, 'read_formation_overview', overview)
    monkeypatch.setattr(tower, 'tower_entry_header', lambda im: bool(im[1, 1, 0]) or None)
    monkeypatch.setattr(tower, 'has_fourth_formation_memory', lambda im: True)
    monkeypatch.setattr(tower, 'formation_deck_at_edge', lambda im, bottom: im[0, 0, 0] == 1 + bottom)
    monkeypatch.setattr(tower, 'scrolled_formation_row_top', lambda im, bottom: 460 if bottom else 375)
    return battle, events, clock


def test_page_back_uses_reobserved_arrow_only_once(reader):
    battle, events, _ = reader
    battle.image = frame(2)
    battle.frames = [(0.1, frame(2)), (2.1, frame(2)), (2.6, frame(2, x=264)),
                     (4., frame(2)), (5., frame(2)), (6., frame(0))]
    assert battle.show_page((262, 673), 1) is battle.frames[-1][1]
    assert events == [('formation-page-1', (262, 673)), ('formation-page-1', (264, 673))]


@pytest.mark.parametrize('algorithm', ['recorded', 'gakumas-engine', 'uinet-2.1'])
@pytest.mark.parametrize('page', [1, 2])
def test_page_miss_with_three_memories_on_both_tower_routes(reader, monkeypatch, algorithm, page):
    battle, events, _ = reader
    battle.algorithm = algorithm
    battle.tower_navigation = algorithm == 'recorded'
    battle.hiro_policy_route = algorithm != 'recorded'
    monkeypatch.setattr(tower, 'has_fourth_formation_memory', lambda _: False)
    origin, end, x = (1, 0, 262) if page == 1 else (0, 1, 456)
    battle.image = frame(origin)
    battle.frames = [(.1, frame(origin)), (2.1, frame(origin)), (2.6, frame(origin, x=264)), (3., frame(end))]
    assert battle.show_page((x, 673), page) is battle.frames[-1][1]
    assert events == [(f'formation-page-{page}', (x, 673)), (f'formation-page-{page}', (x + 2, 673))]


def test_ordinary_formation_scroll_rechecks_its_edge(reader):
    battle, events, _ = reader
    battle.tower_navigation = False
    battle.hiro_policy_route = True
    battle.algorithm = 'gakumas-engine'
    battle.frames = [(2.1, frame()), (2.6, frame()), (3., frame(2)), (3.6, frame(2))]
    assert battle.scroll_formation_deck(True) is battle.frames[-1][1]
    assert len(events) == 2 and events[0] == events[1]


def test_guard_refresh_after_missed_detail_does_not_tap_a_late_popup(reader):
    battle, events, clock = reader
    grid, detail = _detail_grid()

    def click(point, *, purpose, revalidate=None):
        if revalidate:
            assert not revalidate(detail)
            raise tower.TargetChanged(purpose)
        events.append(point)
        return 70

    def poll(read, purpose, *, duration):
        for clock.now, image in ((2., grid), (2.6, grid), (3., detail)):
            battle.sequence += 1
            if (seen := read(image)) is not None:
                return seen

    battle.click, battle.poll = click, poll
    assert formation._toggle_detail(battle, grid, grid, (120, 375, 82, 84), opening=True) is detail
    assert events == [(161, 417)]


@pytest.mark.parametrize('change', ['cell', 'tooltip', 'dialog', 'header', 'day', 'lost-job', 'stop', 'timeout'])
def test_detail_retry_needs_the_original_target(reader, change):
    battle, events, clock = reader
    grid, panel = _detail_grid()
    opening = change != 'tooltip'
    original = grid if opening else panel
    changed = original.copy()
    if change == 'cell':
        changed[390:428, 131:192] = 30
    elif change == 'tooltip':
        changed[139:162, 48:260] = 210
    elif change == 'dialog':
        changed[890:940, 30:690] = (10, 160, 255)
        changed[900:920, 68:190] = 255
        assert formation.tower_entry_header(changed) == (890, 940)
    elif change == 'header':
        changed[:110, :200] = 130
    if change == 'lost-job':
        battle.click = lambda point, *, purpose: events.append((purpose, point))

    def poll(read, purpose, *, duration):
        for index, at in enumerate([.2, 2., 5. if change == 'timeout' else 2.5, 3., 3.5]):
            clock.now = at
            if index >= 2:
                if change == 'day':
                    clock.day = 'tomorrow'
                elif change == 'stop':
                    battle.context.tasker.stopping = True
            battle.sequence += 1
            battle.image = changed if index == 2 else original
            assert read(battle.image) is None
        raise tower.ExamNoProgress(purpose)

    battle.poll = poll
    box = (120, 375, 82, 84) if opening else formation.tooltip(panel)
    with pytest.raises(tower.ExamNoProgress):
        formation._toggle_detail(battle, grid, original, box, opening=opening)
    assert len(events) == 1


def _detail_grid():
    grid = frame()
    grid[375:459, 120:202] = (240, 160, 45)
    detail = grid.copy()
    detail[118:310, 20:370] = 255
    detail[139:162, 48:260] = 75
    return grid, detail


@pytest.mark.parametrize('miss', ['open', 'close', 'neither'])
def test_customization_recovers_only_the_missed_half(reader, monkeypatch, miss):
    battle, events, clock = reader
    grid, detail = _detail_grid()
    frames = [(.1, detail)]
    if miss == 'open':
        frames = [(.1, grid), (2., grid), (2.5, grid), (3., grid), (3.5, detail)]
    if miss == 'close':
        frames.extend([(1., detail), (2.2, detail), (2.7, detail), (3., detail)])
    frames.append((4., grid))
    observations = iter(frames)
    battle.image = grid
    battle.capture = lambda: battle.image
    battle.ocr = lambda image: [SimpleNamespace(text='card+', box=(45, 160, 150, 24))]
    monkeypatch.setattr(formation, 'resolve_customizations', lambda *args: ['custom'])

    def click(point, *, purpose, revalidate=None):
        if revalidate is not None:
            assert revalidate(battle.image)
        events.append((purpose, point))
        return len(events)

    def poll(read, purpose, *, duration):
        assert duration == (4 if purpose == 'tower-card-tooltip' else 5)
        for clock.now, battle.image in observations:
            battle.sequence += 1
            value = read(battle.image)
            if value is not None:
                return value
        pytest.fail(purpose)

    battle.click, battle.poll = click, poll
    assert formation.read_detail(battle, grid, (120, 375, 82, 84), 25, {}, 1, None) == ['custom']
    opened = [(161, 417)] * (2 if miss == 'open' else 1)
    closed = [(702, 22)] * (2 if miss == 'close' else 1)
    assert [point for _, point in events] == opened + closed


@pytest.mark.parametrize('down', [False, True])
def test_recovered_swipe_still_needs_stable_destination(reader, down):
    battle, events, _ = reader
    start, end = (1, 2) if down else (2, 1)
    battle.image = frame(start)
    battle.frames = [(2.1, frame(start)), (2.6, frame(start)), (4., frame(start)), (5., frame(start)),
                     (6., frame(end)), (6.2, frame(end)), (6.5, frame(end))]
    assert battle.scroll_formation_deck(down) is battle.frames[-1][1]
    assert len(events) == 2 and events[0] == events[1]


@pytest.mark.parametrize('block', [
    'normal', 'ordinary-engine', 'different-layer', 'wrong-edge', 'changed-grid', 'dialog', 'tooltip',
    'no-row', 'stopping', 'lost-frame', 'late', 'day-change', 'not-stable', 'no-swipe',
])
def test_never_blindly_resend(reader, monkeypatch, block):
    battle, events, clock = reader
    last = frame()
    battle.frames = [(2.1, frame()), (2.6, last)]
    if block == 'normal':
        del battle.algorithm
    elif block == 'ordinary-engine':
        battle.algorithm = 'gakumas-engine'
    elif block == 'different-layer':
        last[0, 0, 1] = 25
    elif block == 'wrong-edge':
        last[0, 0, 0] = 3
    elif block == 'changed-grid':
        last[410:520, 80:190] = 180
    elif block == 'dialog':
        last[1, 1] = 1
    elif block == 'tooltip':
        monkeypatch.setattr(formation, 'tooltip', lambda im: (1, 2, 3, 4) if im is last else None)
    elif block == 'no-row':
        monkeypatch.setattr(tower, 'scrolled_formation_row_top', lambda *args: None)
    elif block == 'stopping':
        battle.context.tasker.stopping = True
    elif block == 'lost-frame':
        def skip_frame():
            battle.sequence += 1
            yield 2.1, frame()
            yield 2.6, last
        battle.frames = skip_frame()
    elif block == 'late':
        battle.frames[-1] = (12.5, last)
    elif block == 'day-change':
        def cross_day():
            yield 2.1, frame()
            clock.day = 'tomorrow'
            yield 2.6, last
        battle.frames = cross_day()
    elif block == 'not-stable':
        battle.frames[-1] = (2.2, last)
    assert battle.scroll_formation_deck(True, swipe=block != 'no-swipe') is None
    assert len(events) == int(block != 'no-swipe')


@pytest.mark.parametrize('receipt', [True, 0, None])
def test_page_change_can_finish_without_optional_retry_id(reader, receipt):
    battle, events, _ = reader
    battle.frames = [(2.1, frame()), (2.6, frame()), (3., frame(0))]
    battle.click = lambda point, *, purpose: events.append(point) or receipt
    assert battle.show_page((262, 673), 1) is battle.frames[-1][1]
    assert events == [(262, 673)]


def test_controller_failure_stops_without_swiping_or_tapping_again(reader):
    battle, events, _ = reader

    def failed(*args):
        events.append(args)
        return SimpleNamespace(wait=lambda: SimpleNamespace(job_id=101, succeeded=False))

    battle.context.tasker.controller.post_swipe = failed
    with pytest.raises(ValueError, match="formation_deck_scroll_failed"):
        battle.scroll_formation_deck(True)
    assert len(events) == 1


@pytest.mark.parametrize('algorithm,stopping,second_ok,attempts', [
    ('recorded', False, True, 2),
    ('recorded', False, False, 2),
    ('recorded', True, True, 1),
    ('gakumas-engine', False, True, 1),
])
def test_discard_only_a_resized_capture(algorithm, stopping, second_ok, attempts):
    from unittest.mock import Mock

    from agent.live_decision.hif_capture_adapter import HifCaptureAdapter, HifCaptureAdapterError

    first, second = frame(), frame(2)
    raw = Mock()
    raw.post_screencap.side_effect = [Mock(succeeded=True, get=Mock(return_value=img)) for img in (first, second)]
    adapter = HifCaptureAdapter(raw)
    size = (720, 1280)
    adapter.bind_window_size(Mock(side_effect=[size, (0, 0), size, size if second_ok else (0, 0)]))
    adapter._hif_screen = SimpleNamespace(frame=lambda image: image)
    host = object.__new__(tower.IdolRoadMaaBattle)
    host.context = SimpleNamespace(tasker=SimpleNamespace(controller=adapter, stopping=stopping))
    host.algorithm, host.sequence, host._live_reads = algorithm, 0, {}
    host.check_tower_date = Mock()
    if attempts == 2 and second_ok:
        assert host.capture() is second
        host.check_tower_date.assert_called_once_with(second)
        assert host.sequence == 1
    else:
        with pytest.raises(HifCaptureAdapterError, match='窗口尺寸'):
            host.capture()
        assert host.sequence == 0
        host.check_tower_date.assert_not_called()
    assert raw.post_screencap.call_count == attempts
    raw.post_click.assert_not_called()
    raw.post_swipe.assert_not_called()


@pytest.mark.parametrize('footer,expected', [
    (['NOW', 'LOADING…'], None),
    (['OK'], ('dialog', None)),
    ([], ('dialog', None)),
])
def test_loading_comic_is_not_a_dialog(monkeypatch, footer, expected):
    from agent.idol_road_search import navigation as pages

    monkeypatch.setattr(pages, 'battle_choice_buttons', lambda _: None)
    monkeypatch.setattr(pages, 'tower_entry_header', lambda _: (738, 778))
    battle = SimpleNamespace(ocr=lambda image, *, roi: [SimpleNamespace(text=s) for s in footer])
    assert pages.visible_page(battle, frame(), '') == expected
