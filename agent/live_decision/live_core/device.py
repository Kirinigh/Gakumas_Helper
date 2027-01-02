"""One borrowed Maa task, its current pixels and the receipt for each SDK request.

The route supplies the existing endpoint/ownership check and screen geometry.
The exam host already uses a conforming capture adapter, so it can share the
dispatch path without rescaling points or posting a second capture.
"""

import time
from copy import copy
from time import perf_counter
from typing import Literal
from contextlib import nullcontext, contextmanager
from dataclasses import dataclass

import numpy as np

from agent.production import paths
from agent.utils.maa_input import MaaInputGeometryUnavailable
from agent.production.paths import require_resource
from agent.production.devices.active import MAA_SESSION_OWNER, bound

from ..hif_capture_adapter import MAA_CAPTURE_ERROR_PREFIX, HifCaptureAdapterError, wait_capture, _existing_adapter


@contextmanager
def bind_inputs(host, capture, click):
    """Bind the two operations on just this caller, including its nested choice readers.

    An outer route may have supplied a capture hook or an existing transaction
    may already own dispatch. Restore those exact bindings, even on hand-back.
    """
    owner = vars(host)
    inherited = object()
    previous = {name: owner.get(name, inherited) for name in ('capture', 'click')}
    context = getattr(host, 'context', None)
    adapter = _existing_adapter(getattr(context, 'gkh_hif_capture_adapter', None))
    # The native host maps its own points. Share the screen port's check at
    # the actual adapter edge, including clicks performed by nested panels.
    scope = (adapter.bind_live_device(MaaDispatch(context, log=getattr(host, 'log', None)))
             if adapter is not None else nullcontext())
    with scope:
        try:
            host.capture, host.click = capture, click
            yield
        finally:
            for name, value in previous.items():
                if value is inherited:
                    owner.pop(name, None)
                else:
                    owner[name] = value


@dataclass(frozen=True, slots=True, eq=False)
class MaaFrame:
    """The controller's image and its logical view, with this capture's mapping.

    The SDK can already have scaled the client or applied the HIF adapter.
    Coordinates sent to it are in its own pixel space, never desktop pixels.
    """

    sequence: int
    raw: np.ndarray
    logical: np.ndarray
    captured_at: float
    window_size: tuple[int, int] | None
    source_size: tuple[int, int]
    _screen: object

    def to_native(self, x, y):
        return self._screen.to_native(x, y)

    def to_logical(self, x, y):
        left, top, width, height = self._screen.crop
        rows, cols = self.logical.shape[:2]
        return (min(cols - 1, max(0, round((x - left) * cols / width))),
                min(rows - 1, max(0, round((y - top) * rows / height))))


@dataclass(frozen=True, slots=True)
class DispatchReceipt:
    """SDK evidence only. The game effect must still be observed separately."""

    status: Literal['not_sent', 'succeeded', 'failed', 'unknown']
    frame: int | None
    operation: str
    point: tuple
    receipt_id: int | None = None


def held_swipe(context, point, duration_ms, hold_ms):
    """Motion and the hold at the endpoint are one sanctioned Maa action."""
    x1, y1, x2, y2 = point
    entry = 'GkhHeldSwipe'
    node = dict(action='Swipe', begin=[x1, y1, 1, 1], end=[x2, y2, 1, 1], duration=duration_ms, end_hold=hold_ms)
    return context.run_action(entry, pipeline_override={entry: node})


def _visible_window(hwnd):
    # A minimized Unity client may still report its previous positive rectangle.
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL('user32', use_last_error=True)
    window = wintypes.HWND(hwnd)
    return bool(user32.IsWindowVisible(window)) and not user32.IsIconic(window)


def _receipt_id(value):
    return value if type(value) is int and value > 0 else None


def _completed_id(posted, result):
    completed = _receipt_id(getattr(result, 'job_id', posted))
    if posted is not None and _receipt_id(posted) != completed:
        raise RuntimeError('Maa input outcome is unknown: job changed while waiting')
    return completed


class _NativeJob:
    """The native host owns wait() and logging. Keep its exact SDK job and result."""

    def __init__(self, job, inputs):
        self._job, self._inputs = job, inputs
        self._posted = getattr(job, 'job_id', None)

    def __getattr__(self, name):
        return getattr(self._job, name)

    def wait(self):
        # Re-reading a previous result must never release another operation.
        inputs, self._inputs = self._inputs, None
        result = self._job.wait()
        receipt = _completed_id(self._posted, result)
        succeeded = getattr(result, 'succeeded', None) is True
        if result is None or (receipt is None and succeeded):
            raise RuntimeError('Maa input outcome is unknown')
        if inputs is not None and succeeded:
            inputs.blocked = False
        return result


class MaaDispatch:
    """Borrow the route's pinned objects. Never open, reconnect or close a driver."""

    def __init__(self, context, *, log):
        self.context = context
        # Classification and settlement replay may have no device at all.
        self.tasker = self.controller = None
        self.log = log
        self.last_dispatch: DispatchReceipt | None = None
        self.last_error = None
        self.blocked = False
        self._task_id = None
        self._window = None

    def check(self):
        tasker = getattr(self.context, 'tasker', None)
        if tasker is None or tasker.stopping:
            raise ValueError('The Maa task has stopped')
        controller = getattr(tasker, 'controller', None)
        task = getattr(self.context, 'get_task_job', None)
        job = task() if task is not None else None
        task_id = _receipt_id(getattr(job, 'job_id', None))
        if task is not None and (task_id is None or getattr(getattr(job, 'status', None), 'running', None) is not True):
            raise ValueError('the active Maa task changed')
        if self.tasker is None:
            self.tasker, self.controller, self._task_id = tasker, controller, task_id
        if tasker is not self.tasker or controller is not self.controller:
            raise ValueError('the active Maa controller changed')
        if task_id != self._task_id:
            raise ValueError('the active Maa task changed')
        # Maa retains the HWND and controller object across a disconnect.
        # Let both existing capture paths discard the now stale mapping.
        if getattr(controller, 'connected', None) is False:
            raise ValueError('the active Maa controller disconnected')
        info = getattr(self.controller, 'info', None)
        win32 = isinstance(info, dict) and info.get('type') == 'win32'
        if self._window is not None and (not win32 or info.get('hwnd') != self._window):
            raise ValueError('the active Maa window changed')
        if win32:
            hwnd = info.get('hwnd')
            if type(hwnd) is not int or hwnd <= 0 or not _visible_window(hwnd):
                raise MaaInputGeometryUnavailable('Maa input target window unavailable')
            self._window = hwnd

    def _prepare(self, operation, point, frame=None):
        if self.blocked:
            raise RuntimeError('Maa input outcome is unknown')
        self.last_error = None
        self.last_dispatch = DispatchReceipt('not_sent', frame, operation, point)

    def track_native_job(self, job):
        """The input was already posted by the authorized adapter."""
        if job is None:
            raise RuntimeError('Maa input outcome is unknown')
        return _NativeJob(job, self)

    def swipe(self, point, duration_ms, hold_ms=0):
        """A host with an already authorized, coordinate-mapping adapter."""
        self._prepare('Swipe' if hold_ms else 'post_swipe', point)
        self.check()
        adapter = _existing_adapter(self.controller)
        if adapter is None or not callable(adapter._hif_input_guard):
            raise ValueError('exam swipe requires the bound input ownership guard')
        return self._submit((*point, duration_ms), hold_ms)

    def _submit(self, args, hold_ms, *, frame=None):
        request = self.last_dispatch
        if self.blocked or request is None or request.status != 'not_sent':
            raise RuntimeError('Maa input outcome is unknown')
        field = 'action_id' if hold_ms else 'job_id'
        receipt, success, failed, job = None, None, False, None
        # A timeout while waiting is already past the point of possible input.
        # Do not allow an upstream fallback, even if the caller catches errors.
        self.blocked = True
        self.last_dispatch = DispatchReceipt('unknown', frame, request.operation, request.point)
        try:
            if hold_ms:
                detail = held_swipe(self.context, args[:4], args[4], hold_ms)
                receipt = _receipt_id(getattr(detail, field, None))
                success = getattr(detail, 'success', None)
                failed = success is False
            else:
                method = self.controller.post_click if request.operation == 'post_click' else self.controller.post_swipe
                job = method(*args)
                posted = getattr(job, field, None)
                receipt = _receipt_id(posted)
                done = job.wait() if job is not None else None
                receipt = _completed_id(posted, done)
                success = getattr(done, 'succeeded', None)
                failed = success is False and getattr(done, 'failed', None) is True
        except (OSError, RuntimeError, ValueError, AttributeError, TypeError) as error:
            if isinstance(error, HifCaptureAdapterError) and job is None:
                # The adapter rejected the mapping/ownership before invoking Maa.
                self.last_dispatch = request
                self.blocked = False
                raise
            self.last_error = error
            success, failed = None, False
        status = 'unknown'
        if receipt is not None:
            if success is True:
                status = 'succeeded'
            elif failed:
                status = 'failed'
        self.last_dispatch = DispatchReceipt(status, frame, request.operation, request.point, receipt)
        event = dict(event='hiro_maa_input', operation=request.operation, point=request.point,
                     **{field: receipt}, sdk_success={'succeeded': True, 'failed': False}.get(status))
        if frame is not None:
            event['frame'] = frame
        self.log(event)
        self.blocked = status != 'succeeded'
        return self.last_dispatch


class MaaDevice:
    """The Live Core device port over a single authorized Maa context."""

    name = 'maa'

    def __init__(self, context, authorise, *, log, geometry=None, read_window_size=None, recover_window_swipes=False,
                 clock=None, sleep=None, capture=None):
        if geometry is None:
            from agent.production.devices import base as geometry

        self.context, self.authorise, self.log = context, authorise, log
        self._inputs = MaaDispatch(context, log=log)
        self._route_capture = capture
        self._geometry = geometry
        self.screen = geometry.LogicalScreen()
        self.sequence = 0
        self.frame: MaaFrame | None = None
        self._invalid_reason = None
        self._read_window_size = read_window_size
        self._frame_window_size = None
        self._recover_window_swipes = recover_window_swipes and read_window_size is not None
        self._last_frame = None
        self._clock = time.monotonic if clock is None else clock
        self._sleep = time.sleep if sleep is None else sleep

    @property
    def last_dispatch(self):
        return self._inputs.last_dispatch

    @property
    def orientation(self):
        return self.screen.orientation

    def alive(self):
        tasker = getattr(self.context, 'tasker', None)
        return tasker is not None and not tasker.stopping

    def connect(self):
        with self._stop_on_geometry_error():
            self._guard()

    def close(self):
        # The same task can own another segment after this one.
        pass

    @contextmanager
    def _stop_on_geometry_error(self):
        try:
            yield
        except MaaInputGeometryUnavailable as error:
            self._invalidate_frame()
            raise self._geometry.DeviceUnavailable(f'{MAA_CAPTURE_ERROR_PREFIX}{error}') from error
        except self._geometry.DeviceUnavailable as error:
            self._invalidate_frame(str(error))
            raise

    def _invalidate_frame(self, reason=None):
        self.frame = self._frame_window_size = self._last_frame = None
        self._invalid_reason = reason

    def _guard(self):
        try:
            if self.context is not self._inputs.context:
                raise ValueError('the active Maa context changed')
            if not self.alive():
                raise ValueError('The Maa task has stopped')
            if self.authorise() is False:
                raise ValueError('Maa input ownership is not active')
            self._inputs.check()
        except MaaInputGeometryUnavailable:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise self._geometry.DeviceUnavailable(str(error)) from error

    def _window_size(self):
        if self._read_window_size is None:
            return None
        size = self._read_window_size()
        if (not isinstance(size, tuple) or len(size) != 2 or
                any(type(side) is not int or side <= 0 for side in size)):
            raise MaaInputGeometryUnavailable('Maa input target size unavailable')
        return size

    def _capture(self):
        if self._route_capture is not None:
            return self._route_capture()
        if self._inputs.controller is None:
            raise self._geometry.DeviceUnavailable('Maa controller unavailable')
        try:
            pending = self._inputs.controller.post_screencap()
            job = wait_capture(pending) if pending is not None else None
            if getattr(job, 'succeeded', None) is True:
                return job.get()
        except OSError as error:
            raise self._geometry.DeviceGone(f'{MAA_CAPTURE_ERROR_PREFIX}{error}') from error
        if self._recover_window_swipes:
            self._window_size()
        raise self._geometry.DeviceUnavailable('控制器未成功截图')

    def _capture_stable_window(self, deadline):
        while True:
            try:
                before = self._window_size()
                self._guard()
                image = self._capture()
                if self._window_size() == before:
                    self._frame_window_size = before
                    return image
            except MaaInputGeometryUnavailable:
                if not self._recover_window_swipes:
                    raise
            if not self.alive():
                raise self._geometry.DeviceUnavailable('The Maa task has stopped')
            if self._clock() >= deadline:
                raise self._geometry.DeviceUnavailable('窗口尺寸尚未稳定')
            self._sleep(self._geometry.RESIZE_RETRY_S)

    def screenshot(self):
        self._invalidate_frame()
        deadline = self._clock() + self._geometry.RESIZE_SETTLE_S
        raw, stamp, source_size = None, None, None

        def grab():
            nonlocal raw, stamp, source_size
            raw = self._capture_stable_window(deadline)
            adapter = _existing_adapter(self._inputs.controller)
            if adapter is None:
                stamp = perf_counter()
            else:
                # HIF may return 720-wide pixels for two different raw widths.
                # Preserve its original observation without a second capture.
                metadata = adapter.frame_metadata(raw)
                stamp = metadata['captured_at']
                source_size = tuple(metadata['raw_shape'][1::-1])
            return raw

        try:
            logical = self._geometry.settled_frame(grab, self.screen)
        except (self._geometry.DeviceUnavailable, MaaInputGeometryUnavailable) as error:
            self._frame_window_size = None
            raise self._geometry.DeviceUnavailable(f'{MAA_CAPTURE_ERROR_PREFIX}{error}') from error
        self.sequence += 1
        self.frame = MaaFrame(self.sequence, raw, logical, stamp, self._frame_window_size,
                              source_size or self.screen.native, copy(self.screen))
        if self._recover_window_swipes:
            self._last_frame = logical.copy()
        return logical

    def _require_window(self, expected):
        if not self._read_window_size:
            return
        current = self._window_size()
        if current == expected:
            return
        error = self._geometry.DeviceUnavailable(f'{MAA_CAPTURE_ERROR_PREFIX}窗口尺寸已变化，请重新读取画面')
        if (expected and not self._inputs.blocked
                and (expected[0] - expected[1]) * (current[0] - current[1]) < 0):
            error.maa_rotation_before_dispatch = (expected, current)
        raise error

    def _require_source(self):
        adapter = _existing_adapter(self._inputs.controller)
        if adapter is None or self.frame is None:
            return
        if (adapter.cached_image is not self.frame.raw
                or adapter.frame_metadata(self.frame.raw)['captured_at'] != self.frame.captured_at):
            raise self._geometry.DeviceUnavailable(f'{MAA_CAPTURE_ERROR_PREFIX}画面已被替换，请重新读取画面')

    def refresh_for_tap(self, take_shot):
        # The guard may read again, but the pending point refers to the first view.
        original, pixels = self._frame_window_size, self.frame.source_size if self.frame else None
        adapter = _existing_adapter(self._inputs.controller)
        if adapter is None:
            adapter = _existing_adapter(getattr(self.context, 'gkh_hif_capture_adapter', None))
        try:
            frame = take_shot() if adapter is None else adapter.refresh_for_tap(take_shot)
        except HifCaptureAdapterError:
            self._invalidate_frame()
            raise
        if original is not None:
            with self._stop_on_geometry_error():
                self._require_window(original)
        if pixels is not None and (self.frame is None or pixels != self.frame.source_size):
            self._invalidate_frame()
            raise self._geometry.DeviceUnavailable(f'{MAA_CAPTURE_ERROR_PREFIX}窗口尺寸已变化，请重新读取画面')
        return frame

    def _recover_swipe(self):
        # Only an undispatched gesture can recover, and only from the identical view.
        size, image, pixels = self._frame_window_size, self._last_frame, self.frame.source_size
        fresh = self.screenshot()
        if self._frame_window_size != size or self.frame.source_size != pixels or not np.array_equal(image, fresh):
            raise self._geometry.DeviceUnavailable('窗口恢复后画面已变化，请重新读取画面')
        self._guard()
        self._require_window(size)

    def _native(self, x, y):
        if self.frame is None and self.sequence:
            raise self._geometry.DeviceUnavailable(self._invalid_reason or f'{MAA_CAPTURE_ERROR_PREFIX}请重新读取画面')
        if self.screen.native is None:
            self.screenshot()
        return (self.frame or self.screen).to_native(x, y)

    def _dispatch(self, name, point, duration=None, *, end_hold=0):
        if self._inputs.blocked:
            raise self._geometry.DeviceError('Maa input outcome is unknown')
        self._inputs._prepare(name, point, self.sequence)
        with self._stop_on_geometry_error():
            args = self._native(*point[:2])
            if duration is not None:
                args = (*args, *self._native(*point[2:]), duration)
            try:
                self._guard()
                self._require_window(self._frame_window_size)
            except MaaInputGeometryUnavailable:
                if name != 'post_swipe' or self._frame_window_size is None or self._last_frame is None:
                    raise
                self._recover_swipe()
            self._require_source()
        try:
            receipt = self._inputs._submit(args, end_hold, frame=self.sequence)
        except HifCaptureAdapterError:
            self._invalidate_frame()
            raise
        if receipt.status != 'succeeded':
            raise self._geometry.DeviceError('Maa input outcome is unknown') from self._inputs.last_error
        return receipt.receipt_id

    def tap(self, x, y):
        return self._dispatch('post_click', (x, y))

    def swipe(self, x1, y1, x2, y2, duration=.3, *, hold=0.):
        hold_ms = max(0, round(hold * 1000))
        return self._dispatch('Swipe' if hold_ms else 'post_swipe', (x1, y1, x2, y2), round(duration * 1000), end_hold=hold_ms)


class _MaaTapScreen:
    def __init__(self, screen, adapter):
        self.screen, self.adapter = screen, adapter
        self.clock = screen.clock

    @property
    def frame(self):
        return self.screen.frame

    def shot(self):
        return self.adapter.refresh_for_tap(self.screen.shot)


def maa_guard_screen(screen, context):
    """Refresh the Maa input target without replacing the window geometry of the pending point."""
    adapter = getattr(context, 'gkh_hif_capture_adapter', None)
    if adapter is None or getattr(adapter, '_gkh_hif_capture_adapter', None) is not adapter:
        return screen
    return _MaaTapScreen(screen, adapter)


@contextmanager
def maa_ocr(read_ocr):
    """Use a context-local reader. Calls from a nested exam restore the caller's reader."""
    from agent.production.vision.ocr import bind_ocr

    from ..simd_ocr import read_optional_simd_ocr

    with bind_ocr(read_ocr, read_line=read_optional_simd_ocr):
        yield


@contextmanager
def _master_source():
    """Make the shared catalog available without replacing a database method."""
    from agent.production.defaults.assets import source

    with MAA_SESSION_OWNER:
        yield source()


@contextmanager
def maa_vision(read_ocr):
    """Reads use the same resource directory as the native rule engine."""
    with _master_source(), maa_ocr(read_ocr):
        yield


@contextmanager
def maa_route(device, read_ocr, *, session=None, clock=time.monotonic, sleep=time.sleep, dialog_words=()):
    """One controller for initial selection, route transitions, nested exams and settlement."""
    from agent.production.runtime.loop import Runtime
    from agent.production.vision.classify import classify

    require_resource('assets/pack/ui/templates.json')

    def tap_screen(screen):
        if isinstance(device, MaaDevice):
            return _MaaTapScreen(screen, device)
        return maa_guard_screen(screen, getattr(device, 'context', None))

    with maa_vision(read_ocr):
        paths.prepare_rules()
        rt = Runtime(raw_device=device, classify=classify, session=session, clock=clock,
                     sleep=sleep, rescue=False, dialog_words=dialog_words, tap_screen=tap_screen)
        with bound(rt):
            yield rt


def open_exam_host(context, log, *, factory=None, require_calibrated_size=False, guard_tower_controls=True):
    """Bind the current task once. Only tower navigation tracks a changing client size."""
    from agent.route.bootstrap import _endpoint, _PinnedContext, _product_paths, _maa_client_size

    maa = _product_paths()[2]
    # Tower navigation can resize between captures. Cultivation holds one
    # endpoint and size while the host maps the actual frame to Maa coordinates.
    track_window_size = factory is None and guard_tower_controls and not require_calibrated_size
    # A raw lookup replaces Maa's borrowed RemoteController. The cultivation
    # factory and the tower share the same handle with the screen loop.
    if not isinstance(context, _PinnedContext):
        context = _PinnedContext(context)
    controller = context.tasker.controller
    controller_info = controller.info
    endpoint = _endpoint(context, expected_maa=maa, controller_info=controller_info,
                         require_calibrated_size=require_calibrated_size)
    if controller.set_screenshot_target_long_side(1280) is not True:
        raise ValueError('idol_road_maa_screenshot_profile_unavailable')

    def identity(verified):
        return {**verified, 'game': {key: value for key, value in verified['game'].items()
                                    if not key.endswith('client_size')}}

    def verify_input(bound_controller):
        current_info = bound_controller.info
        if track_window_size and current_info != controller_info:
            return False
        current = _endpoint(context, expected_maa=maa, controller_info=current_info,
                            require_calibrated_size=require_calibrated_size)
        return identity(current) == identity(endpoint) if track_window_size else current == endpoint

    if factory is not None:
        return factory(context, verify_input, log=log,
                       client_size=tuple(endpoint['game']['observed_client_size'])), endpoint
    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle

    if track_window_size:
        from agent.live_decision.hif_capture_adapter import adapt_hif_context

        context = adapt_hif_context(context)
        context.gkh_hif_capture_adapter.bind_window_size(lambda: _maa_client_size(controller_info['hwnd']))
    battle = IdolRoadMaaBattle(context, verify_input, log=log)
    battle.guard_tower_controls = guard_tower_controls
    return battle, endpoint
