"""Task-local DMM capture. The controller is still responsible for every input."""
from __future__ import annotations

import os
import re
import json
import time
import hashlib
import threading
import subprocess
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager

import numpy as np

from agent.production.devices.base import DeviceError, DeviceUnavailable
from agent.live_decision.hiro_maa_device import HiroMaaDevice
from agent.live_decision.hif_capture_adapter import MAA_CAPTURE_ERROR_PREFIX

_ROOT = Path(__file__).resolve().parents[2]
_SETTLE_SECONDS = 3.


class _ChangingViewport(ValueError):
    """Only the acquisition of a new, unused frame can wait for orientation changes."""


def _require(ok, reason):
    if not ok:
        raise ValueError(MAA_CAPTURE_ERROR_PREFIX + reason)


def registered():
    """Absent registration keeps the Maa path. Never fall back from a broken registration."""
    try:
        (_ROOT / 'config/hif-display.json').lstat()
    except FileNotFoundError:
        return False
    return True


def configured_tool():
    """Only a local registration can name the executable. Do not resolve it through PATH."""
    config = _ROOT / 'config/hif-display.json'
    try:
        _require(config.resolve(strict=True) == config and config.stat().st_size <= 4096,
                 '浮点取图配置无效')

        def unique(fields):
            _require(len(dict(fields)) == len(fields), '浮点取图登记存在重复字段')
            return dict(fields)

        doc = json.loads(config.read_text(encoding='utf-8-sig'), object_pairs_hook=unique)
        _require(isinstance(doc, dict) and doc.keys() == {'version', 'ffmpeg', 'sha256'}
                 and type(doc['version']) is int and doc['version'] == 1 and isinstance(doc['ffmpeg'], str)
                 and isinstance(doc['sha256'], str) and re.fullmatch('[0-9a-f]{64}', doc['sha256']),
                 '浮点取图登记不完整')
        _require('\0' not in doc['ffmpeg'], '浮点取图路径无效')
        path = Path(doc['ffmpeg'])
        _require(path.is_absolute() and not str(path).startswith(('\\\\', '//'))
                 and re.fullmatch(r'ffmpeg(?:-[a-zA-Z0-9._-]+)?\.exe', path.name, re.I)
                 and path.is_file() and path.resolve(strict=True) == path, '请核对本机 FFmpeg 安装')
        with path.open('rb') as stream:
            _require(hashlib.file_digest(stream, 'sha256').hexdigest() == doc['sha256'], 'FFmpeg 与本机登记不符')
        return path
    except (OSError, RuntimeError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(MAA_CAPTURE_ERROR_PREFIX + '请先登记本机 HDR 取图组件') from exc


@lru_cache(maxsize=8)
def _lut(white):
    # scRGB is linear. Preserve highlights before the sRGB transfer function.
    values = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    values = np.maximum(np.nan_to_num(values, nan=0., posinf=100., neginf=0.), 0) / white
    values = np.minimum(values, .82) - .18 * np.expm1(-np.maximum(values - .82, 0.) / .18)
    rgb = np.where(values < .0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - .055)
    return np.rint(rgb * 255).astype(np.uint8)


def tone_map(raw, size):
    """Turn a single RGBA half-float client frame into contiguous Maa BGR."""
    width, height = size
    _require(len(raw) == width * height * 8, '浮点取图帧不完整')
    rgb = np.frombuffer(raw, dtype='<u2').reshape(height, width, 4)[:, :, :3]
    sample = rgb[::8, ::8].view('<f2').astype(np.float32)
    _require(np.isfinite(sample).all(), '浮点取图亮度无效')
    peak = float(np.percentile(sample, 99))
    white = min(8., round(peak * 4) / 4) if peak > 1.1 else 1.
    return np.ascontiguousarray(_lut(white)[rgb[:, :, ::-1]]), white


def arguments(tool, hwnd, size):
    width, height = size
    _require(type(hwnd) is int and hwnd > 0, '未绑定游戏窗口')
    _require(max(width, height) == 1280 and abs(min(width, height) - 720) <= 1, '请使用 9:16 游戏窗口')
    source = (f'gfxcapture=hwnd={hwnd}:max_framerate=8:capture_cursor=0:capture_border=0:display_border=1:'
              f'width={width}:height={height}:resize_mode=scale:scale_mode=bicubic:'
              'output_fmt=16bit,hwdownload,format=rgbaf16le')
    return [str(tool), '-hide_banner', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i', source,
            '-fps_mode', 'passthrough', '-c:v', 'rawvideo', '-pix_fmt', 'rgbaf16le',
            '-threads:v', '1', '-f', 'rawvideo', 'pipe:1']


class FloatReader:
    """Continuously drain one window; no desktop fallback, staging files or saved video."""
    def __init__(self, hwnd, size):
        tool = configured_tool()
        self.size = size
        self.condition = threading.Condition()
        self.latest = None
        self.failed = self.closed = False
        env = {k: os.environ[k] for k in ('SystemRoot', 'WINDIR', 'TEMP', 'TMP') if k in os.environ}
        _require('SystemRoot' in env, '无法确认 Windows 系统目录')
        env['PATH'] = str(Path(env['SystemRoot']) / 'System32')
        try:
            self.process = subprocess.Popen(arguments(tool, hwnd, size), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, cwd=tool.parent, env=env,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except OSError as exc:
            raise ValueError(MAA_CAPTURE_ERROR_PREFIX + '无法启动浮点窗口采集') from exc
        self.reader = threading.Thread(target=self._refresh, daemon=True, name='hif-hdr-read')
        try:
            self.reader.start()
        except RuntimeError:
            self.process.kill()
            self.process.wait(timeout=2.)
            self.process.stdout.close()
            raise

    def _refresh(self):
        n = self.size[0] * self.size[1] * 8
        try:
            while not self.closed:
                began = time.monotonic()
                raw = self.process.stdout.read(n)
                if len(raw) != n:
                    break
                with self.condition:
                    if self.closed:
                        return
                    self.latest = (began, time.monotonic(), raw)
                    self.condition.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self.condition:
                self.failed = True
                self.latest = None
                self.condition.notify_all()

    def next_frame(self, check, *, requested, timeout=4.0):
        deadline = time.monotonic() + timeout
        while True:
            check()
            with self.condition:
                remaining = deadline - time.monotonic()
                _require(not self.closed and not self.failed, '浮点取图已中断，请检查游戏窗口')
                _require(remaining > 0., '未收到新的游戏帧，已停止操作')
                # Frames already buffered or being read before this request are not new confirmations.
                frame = self.latest
                if frame and frame[0] >= requested and time.monotonic() - frame[1] <= .5:
                    break
                self.condition.wait(min(.2, remaining))
        return tone_map(frame[2], self.size)

    def close(self):
        with self.condition:
            self.closed = True
            self.latest = None
            self.condition.notify_all()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2.)
        self.reader.join(timeout=1.)
        if not self.reader.is_alive():
            self.process.stdout.close()


class _FrameJob:
    """The SDK job owns geometry. Callers only see this request's accepted pixels."""
    def __init__(self, owner, image, white):
        self.owner = owner
        self.image = image
        self.white = white

    @property
    def succeeded(self):
        return self.owner.latest is self

    def wait(self):
        return self

    def get(self, wait=False):
        _require(self.succeeded, '本次截图已失效')
        self.owner.verify()
        return self.image


class DisplayController:
    """Borrow a controller for a pinned campaign, never replace the input backend."""
    def __init__(self, controller, hwnd, authorize, measure, log, *, preview=False):
        self.device = controller
        self.hwnd = hwnd
        self.authorize = authorize
        self.measure = measure
        self.log = log
        self.preview = preview
        self.latest = self.viewport = self.stream = None
        self.closed = False
        self.counter = 0

    def __getattr__(self, name):
        if name.startswith('post_') or name.startswith('capture_with_'):
            raise AttributeError(name)
        return getattr(self.device, name)

    def verify(self):
        try:
            self._verify()
        except Exception:
            self.latest = None
            raise

    def _verify(self):
        _require(not self.closed, '已结束本次浮点取图')
        self.authorize()
        info = self.device.info
        _require(isinstance(info, dict) and info.get('hwnd') == self.hwnd and info.get('type') == 'win32',
                 '游戏窗口已变更')
        if self.viewport is None or self.measure() != self.viewport:
            raise _ChangingViewport(MAA_CAPTURE_ERROR_PREFIX + '窗口大小已变化，已撤销旧帧')
        if self.stream is not None:
            _require(not self.stream.failed and not self.stream.closed, '浮点取图已中断，请检查游戏窗口')

    def _reset(self):
        self.latest = self.viewport = None
        if self.stream is not None:
            reader, self.stream = self.stream, None
            reader.close()

    def close(self):
        self.closed = True
        self._reset()

    def set_screenshot_target_long_side(self, value):
        # Maa resets its input calibration even for a repeated 1280 request at exam entry.
        _require(not self.closed and type(value) is int and value == 1280, '不能更换任务取图长边')
        self.authorize()
        self._reset()
        if self.device.set_screenshot_target_long_side(value) is not True:
            self.close()
            return False
        return True

    @property
    def cached_image(self):
        _require(self.latest is not None, '缺少已核验的当前截图')
        return self.latest.get()

    def _calibrate(self):
        # Re-establish the native input geometry on the exact controller when the window resizes.
        self._reset()
        self.viewport = self.measure()
        self.verify()
        w, h = self.viewport
        if min(w, h) <= 0 or abs(min(w, h) / max(w, h) - 9 / 16) > .006:
            raise _ChangingViewport(MAA_CAPTURE_ERROR_PREFIX + '游戏客户区不是 9:16')
        job = self.device.post_screencap().wait()
        self.verify()
        _require(job.succeeded is True, 'Maa 无法校准目标窗口')
        sdk_frame = job.get()
        self.verify()
        _require(isinstance(sdk_frame, np.ndarray) and sdk_frame.ndim == 3 and sdk_frame.shape[2] == 3,
                 'Maa 无法确定输入坐标系')
        size = (sdk_frame.shape[1], sdk_frame.shape[0])
        if max(size) != 1280 or abs(min(size) - 720) > 1 or (w > h) != (size[0] > size[1]):
            raise _ChangingViewport(MAA_CAPTURE_ERROR_PREFIX + 'Maa 取图方向或长边不匹配')
        self.stream = FloatReader(self.hwnd, size)

    def post_screencap(self):
        requested = time.monotonic()
        self.latest = None
        while True:
            try:
                _require(not self.closed, '浮点取图会话已关闭')
                self.authorize()
                if self.stream is None or self.measure() != self.viewport:
                    self._calibrate()
                self.verify()
                image, white = self.stream.next_frame(self.verify, requested=requested)
                self.verify()
                _require(image.dtype == np.uint8 and image.shape == (self.stream.size[1], self.stream.size[0], 3)
                         and image.flags.c_contiguous, '校正画面格式错误')
                self.counter += 1
                if self.counter == 1:
                    self.log(dict(event='hif_window_capture', source='gfxcapture', shape=list(image.shape), white=white))
                self.latest = _FrameJob(self, image, white)
                return self.latest
            except _ChangingViewport:
                self._reset()
                if time.monotonic() - requested >= _SETTLE_SECONDS:
                    self.close()
                    raise
                time.sleep(.2)
            except Exception:
                self.close()
                raise

    def permit_input(self):
        _require(not self.preview and self.latest is not None, '预览或未取得有效画面，禁止输入')
        self.verify()

    def post_click(self, *args, **kwargs):
        self.permit_input()
        return self.device.post_click(*args, **kwargs)

    def post_click_with_guard(self, x, y, *, final_guard):
        self.permit_input()
        _require(callable(final_guard) and final_guard() is True, '点击前核验未通过')
        return self.device.post_click(x, y)

    def post_swipe(self, *args, **kwargs):
        self.permit_input()
        return self.device.post_swipe(*args, **kwargs)


@contextmanager
def bind_display(context, hwnd, authorize, measure, log, *, preview=False):
    tasker = context.tasker
    original = tasker.controller
    _require(getattr(tasker, '_product_controller', None) is original, '未固定本次任务的控制器')
    proxy = DisplayController(original, hwnd, authorize, measure, log, preview=preview)
    tasker._product_controller = proxy
    try:
        yield proxy
    finally:
        tasker._product_controller = original
        proxy.close()


class PackageDevice(HiroMaaDevice):
    """Keep the native Maa dispatch and receipt path for either capture source."""

    def __init__(self, *args, display, preview, **kwargs):
        super().__init__(*args, **kwargs)
        self.display, self.preview = display, preview

    def _dispatch(self, name, point, duration=None, *, end_hold=0):
        if self.preview:
            raise DeviceUnavailable('HIF 选人：只读预览，禁止输入。')
        # A held swipe goes through run_action instead of controller.post_swipe.
        if self.display is not None and end_hold:
            try:
                self.display.permit_input()
            except (ValueError, OSError, RuntimeError) as error:
                raise DeviceUnavailable(str(error).removeprefix(MAA_CAPTURE_ERROR_PREFIX)) from error
        return super()._dispatch(name, point, duration, end_hold=end_hold)

    def _capture(self):
        try:
            return super()._capture()
        except DeviceError:
            raise
        except (ValueError, OSError, RuntimeError) as error:
            raise DeviceUnavailable(str(error).removeprefix(MAA_CAPTURE_ERROR_PREFIX)) from error
