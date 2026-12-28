"""Window capture contracts. Never instantiate an SDK controller or an external process."""
import json
import hashlib
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent.route import hif_hdr as hdr
from agent.route.bootstrap import _PinnedContext

SIZE = (720, 1280)


@pytest.mark.parametrize('level, white', [(.8, 1.), (1., 1.), (1.125, 1.), (2.4, 2.5), (5.285, 5.25), (11., 8.)])
def test_same_linear_rgb_transfer_for_sdr_and_hdr(level, white):
    frame = np.full((80, 80, 4), level, '<f2')
    frame[2, 1, :3] = [-.03, .25 * white, .5 * white]
    frame[:, :, 3] = np.nan  # Ignore alpha, including in the percentile.
    image, value = hdr.tone_map(frame.tobytes(), (80, 80))
    assert value == white
    assert image.shape == (80, 80, 3) and image.dtype == np.uint8 and image.flags.c_contiguous
    assert image[2, 1].tolist() == [188, 137, 0]
    assert image[0, 0, 0] >= 231


def test_bad_frames_cannot_return_an_old_image():
    with pytest.raises(ValueError, match='不完整'):
        hdr.tone_map(b'bad', (1, 1))
    with pytest.raises(ValueError, match='亮度'):
        hdr.tone_map(np.array([np.nan, 0, 0, 1], '<f2').tobytes(), (1, 1))


@pytest.mark.parametrize('hwnd', [0, -1, True, '33', None, '1:window_title=other'])
def test_one_numeric_window_only(hwnd):
    with pytest.raises(ValueError, match='游戏窗口'):
        hdr.arguments('ffmpeg.exe', hwnd, SIZE)


def test_capture_is_window_only_and_never_writes_video():
    args = hdr.arguments('ffmpeg.exe', 9876, SIZE)
    source = args[args.index('-i') + 1]
    assert source.startswith('gfxcapture=hwnd=9876:') and 'capture_cursor=0' in source
    assert 'width=720:height=1280' in source and 'output_fmt=16bit,hwdownload,format=rgbaf16le' in source
    assert args[-1] == 'pipe:1' and args[args.index('-pix_fmt') + 1] == 'rgbaf16le'
    with pytest.raises(ValueError):
        hdr.arguments('ffmpeg.exe', 87, (640, 1280))


def test_only_explicit_local_registration_with_matching_digest(monkeypatch, tmp_path):
    monkeypatch.setattr(hdr, '_ROOT', tmp_path)
    monkeypatch.setattr(hdr.subprocess, 'Popen', forbidden)
    cfg = tmp_path / 'config/hif-display.json'
    cfg.parent.mkdir()
    with pytest.raises(ValueError, match='登记'):
        hdr.configured_tool()
    path = tmp_path / 'ffmpeg-fixture.exe'
    path.write_bytes(b'inert data')
    doc = {'version': 1, 'ffmpeg': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    cfg.write_text(json.dumps(doc))
    assert hdr.configured_tool() == path
    for changes in [dict(args=['-h']), dict(ffmpeg=path.name), dict(version=True), dict(sha256='0'*64),
                    dict(ffmpeg='//server/tool/ffmpeg.exe'), dict(ffmpeg='test\0ffmpeg.exe'), dict(ffmpeg=[])]:
        cfg.write_text(json.dumps(doc | changes))
        with pytest.raises(ValueError):
            hdr.configured_tool()
    cfg.write_text('{"version": 1,' + json.dumps(doc)[1:])
    with pytest.raises(ValueError, match='重复'):
        hdr.configured_tool()
    cfg.write_text(json.dumps(doc))
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='登记不符'):
        hdr.configured_tool()


def forbidden(*args, **kwargs):
    pytest.fail('Unexpected access to native action or process')


class FakeController:
    def __init__(self):
        self.info = dict(type='win32', hwnd=12)
        self.size = SIZE
        self.screen_count = 0
        self.input = []
        self.resets = []
        self.calibrated = False

    def set_screenshot_target_long_side(self, size):
        self.resets.append(size)
        self.calibrated = False
        return True

    def post_screencap(self):
        self.screen_count += 1
        self.calibrated = True
        bad_image = np.full((*self.size[::-1], 3), 255, np.uint8)
        return NS(wait=lambda: NS(succeeded=True, get=lambda: bad_image))

    def post_click(self, x, y):
        assert self.calibrated
        self.input.append(('click', x, y))
        return 'job'

    def post_swipe(self, *args):
        assert self.calibrated
        self.input.append(('swipe', *args))

    post_touch_down = forbidden


class FakeReader:
    def __init__(self, hwnd, size):
        assert hwnd == 12
        self.size = size
        self.failed = self.closed = False
        self.count = 0

    def close(self):
        self.closed = True

    def next_frame(self, check, *, requested):
        assert not self.failed and not self.closed
        check()
        self.count += 1
        return np.full((*self.size[::-1], 3), self.count, np.uint8), 5.25


@pytest.fixture
def session(monkeypatch):
    native = FakeController()
    context = _PinnedContext(NS(tasker=NS(controller=native, stopping=False)))
    state = NS(native=native, size=(540, 960), readers=[], events=[], ctx=context, active=True)

    def stream(hwnd, size):
        obj = FakeReader(hwnd, size)
        state.readers.append(obj)
        return obj

    def authorize():
        if not state.active:
            raise ValueError('stopped')

    monkeypatch.setattr(hdr, 'FloatReader', stream)
    monkeypatch.setattr(hdr, '_SETTLE_SECONDS', 0)
    state.bind = lambda preview=False: hdr.bind_display(
        context, 12, authorize, lambda: state.size, state.events.append, preview=preview)
    return state


def test_preview_is_task_local_inputs_blocked_and_uncorrected_pixels_never_escape(session):
    with session.bind(preview=True) as proxy:
        assert session.ctx.tasker.controller is proxy
        with pytest.raises(ValueError):
            _ = proxy.cached_image
        assert not hasattr(proxy, 'post_touch_down')
        first = proxy.post_screencap().wait()
        assert first.succeeded and np.all(first.get() == 1) and first.get() is proxy.cached_image
        second = proxy.post_screencap()
        assert not first.succeeded and second.succeeded and np.all(second.get(wait=True) == 2)
        with pytest.raises(ValueError):
            first.get()
        for action in [lambda: proxy.post_click(1, 2), lambda: proxy.post_swipe(1, 2, 3, 4, 300),
                       lambda: proxy.post_click_with_guard(1, 2, final_guard=forbidden)]:
            with pytest.raises(ValueError, match='禁止输入'):
                action()
        assert session.events == [dict(event='hif_window_capture', source='gfxcapture', shape=[1280, 720, 3], white=5.25)]
    assert session.native.screen_count == 1 and not session.native.input and proxy.closed
    assert session.ctx.tasker.controller is session.native and session.readers[0].closed
    assert not second.succeeded
    with pytest.raises(ValueError):
        second.get()


def test_diagnostic_white_tracks_each_accepted_frame_and_is_retired_with_it(session, monkeypatch):
    read = FakeReader.next_frame

    def vary(self, *a, **kw):
        pixels, white = read(self, *a, **kw)
        return pixels, white if self.count == 1 else 4.75

    monkeypatch.setattr(FakeReader, 'next_frame', vary)
    with session.bind(preview=True) as proxy:
        first, second = proxy.post_screencap(), proxy.post_screencap()
        assert first.white == session.events[0]['white'] == 5.25
        assert proxy.latest is second and second.white == 4.75
        assert proxy.counter == 2 and len(session.events) == 1
        assert proxy.set_screenshot_target_long_side(1280) and proxy.latest is None
    assert not session.native.input


def test_exam_resets_recalibrate_without_changing_native_input(session):
    with session.bind() as proxy:
        with pytest.raises(ValueError):
            proxy.post_click(4, 5)
        old = proxy.post_screencap()
        assert proxy.post_click(4, 5) == 'job'
        assert proxy.set_screenshot_target_long_side(1280) and not old.succeeded and session.readers[0].closed
        with pytest.raises(ValueError):
            proxy.post_click(6, 7)
        assert session.native.resets == [1280] and not session.native.calibrated
        assert np.all(proxy.post_screencap().get() == 1) and session.native.screen_count == 2
        with pytest.raises(ValueError):
            proxy.post_click_with_guard(2, 9, final_guard=lambda: False)
        assert proxy.post_click_with_guard(6, 7, final_guard=lambda: True) == 'job'
        proxy.post_swipe(1, 2, 3, 4, 500)
        assert session.native.input == [('click', 4, 5), ('click', 6, 7), ('swipe', 1, 2, 3, 4, 500)]
        with pytest.raises(ValueError):
            proxy.set_screenshot_target_long_side(960)
    assert all(r.closed for r in session.readers)


@pytest.mark.parametrize('change', ['task', 'hwnd', 'size', 'eof', 'closed'])
def test_change_before_dispatch_is_never_retried(session, change):
    with session.bind() as proxy:
        job = proxy.post_screencap()
        if change == 'task':
            session.active = False
        elif change == 'hwnd':
            session.native.info['hwnd'] += 1
        elif change == 'size':
            session.size = (720, 1280)
        elif change == 'eof':
            session.readers[0].failed = True
        else:
            session.readers[0].closed = True
        with pytest.raises(ValueError):
            proxy.post_swipe(1, 2, 3, 4, 100)
        assert not job.succeeded
        session.active = True
        session.native.info['hwnd'] = 12
        session.size = (540, 960)
        with pytest.raises(ValueError):
            job.get()
        with pytest.raises(ValueError):
            proxy.post_click(2, 3)
        assert not session.native.input and session.native.screen_count == 1


@pytest.mark.parametrize('dimension', [(0, 1), (550, 572), (960, 540)])
def test_unsettled_or_inconsistent_geometry_cannot_leak_sdk_pixels(session, dimension):
    with session.bind() as proxy:
        session.size = dimension
        with pytest.raises(ValueError):
            proxy.post_screencap()
        assert proxy.closed and not session.readers
        with pytest.raises(ValueError):
            proxy.post_screencap()


def test_live_rotation_may_settle_only_while_obtaining_new_pixels(session, monkeypatch):
    def rotate(delay):
        session.size = (960, 540)
        session.native.size = SIZE[::-1]

    monkeypatch.setattr(hdr, '_SETTLE_SECONDS', 3)
    monkeypatch.setattr(hdr.time, 'sleep', rotate)
    with session.bind() as proxy:
        job = proxy.post_screencap()
        session.size = (540, 572)
        fresh = proxy.post_screencap()
        assert fresh.get().shape == (720, 1280, 3)
        assert not job.succeeded and session.readers[0].closed
        assert not session.native.input and session.native.screen_count == 2


def test_lost_stream_is_terminal_and_never_falls_back(session):
    with session.bind() as proxy:
        old = proxy.post_screencap()
        session.readers[0].failed = True
        for _ in range(2):
            with pytest.raises(ValueError):
                proxy.post_screencap()
        assert not old.succeeded and session.readers[0].closed
        assert len(session.readers) == 1 and session.native.screen_count == 1


def test_single_first_frame_accepted_but_cannot_confirm_a_second_request():
    reader = hdr.FloatReader.__new__(hdr.FloatReader)
    reader.condition = threading.Condition()
    reader.closed = reader.failed = False
    reader.size = (1, 1)
    now = hdr.time.monotonic()
    reader.latest = (now, now, np.asarray([.5, .25, .0, 1.], '<f2').tobytes())
    image, _ = reader.next_frame(lambda: None, requested=now - .1)
    assert image.tolist() == [[[0, 137, 188]]]
    with pytest.raises(ValueError, match='新的游戏帧'):
        reader.next_frame(lambda: None, requested=now + .001, timeout=.003)
    reader.latest = (now - 3, now - 2, reader.latest[2])
    with pytest.raises(ValueError, match='新的游戏帧'):
        reader.next_frame(lambda: None, requested=now - 4, timeout=.003)


def test_reader_drains_one_inert_pipe_and_terminates_its_own_child(monkeypatch, tmp_path):
    release = threading.Event()
    calls = []

    class SyntheticPipe:
        sent = closed = False

        def read(self, n):
            if not self.sent:
                self.sent = True
                return bytes(n)
            release.wait(3)
            return b''

        def close(self):
            self.closed = True

    output = SyntheticPipe()

    def launch(args, **kwargs):
        calls.append(args)
        assert kwargs['stdin'] == hdr.subprocess.DEVNULL and kwargs['stdout'] == hdr.subprocess.PIPE
        assert kwargs['cwd'] == tmp_path and 'shell' not in kwargs
        return NS(stdout=output, poll=lambda: None, terminate=release.set, wait=lambda timeout: 0)

    monkeypatch.setenv('SystemRoot', str(tmp_path))
    monkeypatch.setattr(hdr, 'configured_tool', lambda: tmp_path / 'ffmpeg.exe')
    monkeypatch.setattr(hdr.subprocess, 'Popen', launch)
    requested = hdr.time.monotonic()
    reader = hdr.FloatReader(23, SIZE)
    try:
        image, white = reader.next_frame(lambda: None, requested=requested)
        assert white == 1 and not image.any() and len(calls) == 1
    finally:
        reader.close()
    assert not reader.reader.is_alive() and release.is_set() and output.closed


def test_guarded_exam_adapter_keeps_frame_provenance_and_native_click(session):
    from agent.live_decision.hiro_runtime import hiro_runtime_root
    from agent.live_decision.hif_capture_adapter import adapt_hif_context

    if not (hiro_runtime_root() / 'src/hiro/devices/base.py').is_file():
        pytest.skip('requires optional Hiro screen mapping')
    with session.bind() as proxy:
        exam = adapt_hif_context(session.ctx).tasker.controller
        assert exam.set_screenshot_target_long_side(1280) is True
        raw = exam.post_screencap().wait().get()
        assert np.all(raw == 1) and exam.frame_metadata(raw)
        assert exam.post_click_with_guard(42, 51, final_guard=lambda: True) == 'job'
        assert session.native.input == [('click', 42, 51)] and proxy.counter == 1
