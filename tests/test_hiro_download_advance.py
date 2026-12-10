"""Verify that the pinned runtime waits on a confirmed download before fallback taps."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.live_decision.hiro_runtime import hiro_module
from agent.live_decision.hiro_maa_device import hiro_maa_route


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(time=0., page='unknown', fields=None, words=(), interruption=None)
    image = np.zeros((128, 72, 3), np.uint8)
    clicks = []
    with hiro_maa_route(SimpleNamespace(name='test'), lambda _: (), clock=lambda: state.time,
                        sleep=lambda _: None) as rt:
        def shot():
            return SimpleNamespace(img=image, t=state.time, texts=[SimpleNamespace(text=w) for w in state.words])

        rt.classify = lambda _: SimpleNamespace(name=state.page, fields=state.fields, source='test')
        rt.tick = lambda: (shot(), state.interruption)
        rt.screen.shot = shot
        rt.device.tap = lambda x, y: clicks.append((x, y))
        rt.advance = hiro_module('runtime.play').advance
        for name in ('live_start', 'tap_next', 'next_goal_talk', 'commu_skip', 'first_run_settings'):
            monkeypatch.setattr(hiro_module('runtime.scenes'), name, lambda *_: False)
        monkeypatch.setattr(hiro_module('vision.pages'), 'dialog_header', lambda _: None)
        yield rt, state, clicks


def test_download_does_not_send_unknown_page_bursts(runtime):
    rt, state, clicks = runtime
    state.words = ('データダウンロード中', '39.02%')
    assert rt.step().kind == 'stay'
    assert rt._download_pct == 39.02 and clicks == []

    state.time = 5.
    state.words = ('データダウンロード中', '48.19%')
    assert rt.step().kind == 'stay'
    assert rt._download_pct == 48.19 and rt._acted_at == 5. and clicks == []

    state.time = 6.
    state.words = ('48.19%',)  # A percentage on its own is not download evidence.
    assert rt.step().kind == 'done'
    assert clicks == [(12, 12)] * 3


def test_normal_loading_fallback_still_works_and_download_blocks_its_timed_tap(runtime):
    rt, state, clicks = runtime
    state.page = 'LOADING'
    state.fields = {'_quick': {'page': 'LOADING', 'tap': None}}
    state.words = ('NOW LOADING',)
    assert rt.step().kind == 'stay'
    assert clicks == []

    state.time = 16.
    state.words = ('データダウンロード中', '39.02%')
    assert rt.step().kind == 'stay'
    assert clicks == []

    state.time = 17.
    state.words = ('NOW LOADING',)
    assert rt.step().kind == 'done'
    assert clicks == [(12, 12)]


def test_stuck_download_still_stops_and_communications_take_priority(runtime):
    rt, state, clicks = runtime
    loop = hiro_module('runtime.loop')
    state.words = ('データダウンロード中', '39.02%')
    state.interruption = '通信エラー：retry'
    assert rt.step().kind == 'stay' and rt._download_pct is None

    state.time = 1.
    state.interruption = None
    assert rt.step().kind == 'stay'
    state.time = 101.
    assert rt.step().kind == 'stay'
    state.time = loop.STALL_S + 1.
    with pytest.raises(loop.ResumeBlocked, match='认不出'):
        rt.step()
    assert clicks == []
