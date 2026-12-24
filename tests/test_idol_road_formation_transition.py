"""Reversible page-two gestures only. No real controller, archive or game."""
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

    def click(point, *, purpose):
        events.append((purpose, point))
        return next(jobs)

    def swipe(*args):
        events.append(('swipe', args))
        return SimpleNamespace(wait=lambda: SimpleNamespace(job_id=next(jobs), succeeded=True))

    def overview(image):
        edge, layer, x = map(int, image[0, 0])
        return SimpleNamespace(layer=layer, page=1 if edge == 0 else 2, previous_page=(x + 100, 673))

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
    monkeypatch.setattr(tower, 'hiro_module', lambda _: SimpleNamespace(STABLE_GAP=.4))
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
