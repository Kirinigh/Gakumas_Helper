"""Replay Hiro's watchdog and guarded retry without a real controller."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.live_decision.live_core.device import maa_route


@pytest.fixture
def runtime():
    now = [0.0]
    with maa_route(SimpleNamespace(name='test'), lambda _: (), clock=lambda: now[0], sleep=lambda _: None) as rt:
        yield rt, now


def observe(rt, time, *, page='LOADING', percent=None):
    words = () if percent is None else ('データダウンロード中', f'{percent:.2f}%')
    frame = SimpleNamespace(img=np.zeros((128, 72, 3), np.uint8), t=time,
                            texts=[SimpleNamespace(text=word) for word in words])
    rt._watch_progress(SimpleNamespace(name=page), frame)


def retry(rt, clicks):
    # The archived E209 screen contains a retry label in its body and two
    # buttons. Use Hiro's handler including its second-frame confirmation.
    from agent.production.runtime import interrupts

    frame = SimpleNamespace(img=np.zeros((1280, 720, 3), np.uint8), has_dialog=True, dialog={'kind': 'comm_error', 'y': 180}, boxes=[
        ('通信エラー', 1., (210, 170, 470, 190)),
        ('通信環境の良い場所でリトライしてください', 1., (160, 500, 580, 525)),
        ('(E209)', 1., (300, 550, 410, 575)),
        ('タイトルへ', 1., (125, 1140, 295, 1176)),
        ('リトライ', 1., (440, 1140, 604, 1176)),
    ])
    rt.screen = SimpleNamespace(shot=lambda: frame)
    rt.device = SimpleNamespace(tap=lambda x, y: clicks.append((x, y)))
    return interrupts.comm(frame, rt)


def test_advancing_download_observed_between_short_e209_cycles(runtime):
    rt, now = runtime
    clicks = []
    observe(rt, 0)
    observe(rt, 60)
    observe(rt, 80)
    now[0] = 83
    retry(rt, clicks)
    observe(rt, 84)  # Initial loading frame has no readable progress label.
    observe(rt, 89, percent=39.02)
    assert rt._download_pct == 39.02
    assert rt._comm_retry == (83, 83, 1)

    now[0] = 95
    retry(rt, clicks)
    observe(rt, 96, percent=48.19)
    assert rt._download_pct == 48.19
    assert rt._comm_retry is None
    # A frame that would have hit the old 180-second freeze limit stays live.
    observe(rt, 162)
    observe(rt, 181, percent=54.61)
    assert rt._base[2] == rt._acted_at == 96
    observe(rt, 182, percent=54.61)
    assert rt._base[2] == rt._acted_at == 182
    assert clicks == [(522, 1158)] * 2


def test_repeated_retry_without_progress_hits_hiros_existing_limit(runtime):
    from agent.production.runtime import loop
    from agent.production.runtime import interrupts as limits

    rt, now = runtime
    clicks = []
    for cycle in range(limits.COMM_RETRY_MAX):
        now[0] = cycle * 11.2
        assert retry(rt, clicks) == '通信エラー：retry'
        observe(rt, now[0] + 1, page='unknown', percent=39.02 if cycle % 2 == 0 else 38.02)
    now[0] += 11.2
    with pytest.raises(loop.ResumeBlocked, match='10 次「リトライ」'):
        retry(rt, clicks)
    assert clicks == [(522, 1158)] * limits.COMM_RETRY_MAX


def test_fresh_download_baseline_after_recognized_page(runtime):
    rt, now = runtime
    clicks = []
    observe(rt, 0, page='unknown', percent=59.75)
    observe(rt, 1, page='TRANSITION')
    observe(rt, 2, page='unknown', percent=54.61)
    assert rt._download_pct == 59.75

    observe(rt, 3, page='LIVE')
    now[0] = 4
    retry(rt, clicks)
    observe(rt, 5, percent=10.48)
    assert rt._download_pct == 10.48
    assert rt._comm_retry == (4, 4, 1)
    observe(rt, 10, percent=10.49)
    assert rt._download_pct == 10.49
    assert rt._comm_retry is None


def test_plain_loading_and_stuck_download_keep_the_upstream_deadline(runtime):
    from agent.production.runtime import loop

    rt, _ = runtime
    observe(rt, 0, percent=39.02)
    observe(rt, loop.LOADING_DL_CHECK_S - 1, percent=39.02)
    assert rt._download_pct is None
    observe(rt, loop.LOADING_DL_CHECK_S, percent=39.02)
    assert rt._download_pct == 39.02
    with pytest.raises(loop.ResumeBlocked, match='LOADING'):
        observe(rt, loop.LOADING_DL_CHECK_S + loop.STALL_S, percent=39.02)
