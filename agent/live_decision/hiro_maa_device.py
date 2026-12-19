"""The active Maa task as a Hiro device."""

import time
import sqlite3
from types import SimpleNamespace
from pathlib import Path
from zipfile import is_zipfile
from tempfile import TemporaryDirectory
from functools import lru_cache
from contextlib import contextmanager
from importlib.util import find_spec

import numpy as np
from utils.maa_input import MaaInputGeometryUnavailable

from .simd_ocr import read_optional_simd_ocr
from .hiro_runtime import HIRO_REVISION, _RUNTIME_OWNER, hiro_module, hiro_binding, hiro_route_file
from .hif_capture_adapter import MAA_CAPTURE_ERROR_PREFIX


@lru_cache(maxsize=1)
def _mounted_master(snapshot):
    """Expand the pinned, revision-specific snapshot once per process."""
    directory = TemporaryDirectory(prefix='gkh-hiro-master-')
    try:
        path = hiro_module('state.master_db').build(snapshot, Path(directory.name) / 'game.db')
    except BaseException:
        directory.cleanup()
        raise
    return directory, path


@contextmanager
def _master_source():
    """Keep Hiro's generated master outside the installation when only its source snapshot is bundled."""
    assets = hiro_module('vision.assets').source()
    original = getattr(assets, 'master_db', None)
    builder = hiro_module('state.master_db')
    default_reader = getattr(original, '__func__', None) is hiro_module('defaults.assets').PublicAssetSource.master_db
    # The default reader builds game.db inside the runtime when probed. Query
    # existing installations and custom providers without triggering that write.
    can_probe = not default_reader or assets._db is not None or builder.default_path().is_file()
    if original is None or can_probe and original() is not None:
        yield
        return
    catalog = hiro_module('state.catalog')
    cached = getattr(catalog._LOCAL, 'catalog', None)
    db = None

    def master_db():
        nonlocal db
        if db is None and (snapshot := builder.sim_catalog_path()) is not None:
            _, path = _mounted_master(snapshot)
            db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, check_same_thread=False)
            db.row_factory = sqlite3.Row
        return db

    assets.master_db = master_db
    catalog._LOCAL.catalog = None
    clear = hiro_module('master').clear
    clear()
    try:
        yield
    finally:
        assets.master_db = original
        catalog._LOCAL.catalog = cached
        clear()
        if db is not None:
            db.close()


def held_swipe(context, point, duration_ms, hold_ms):
    """Use Maa's single Swipe action so motion and the hold at the endpoint stay distinct."""
    x1, y1, x2, y2 = point
    entry = 'HiroHeldSwipe'
    node = dict(action='Swipe', begin=[x1, y1, 1, 1], end=[x2, y2, 1, 1], duration=duration_ms, end_hold=hold_ms)
    return context.run_action(entry, pipeline_override={entry: node})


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
    """Let Hiro refresh tap checks without replacing the window geometry of the pending point."""
    adapter = getattr(context, 'gkh_hif_capture_adapter', None)
    if adapter is None or getattr(adapter, '_gkh_hif_capture_adapter', None) is not adapter:
        return screen
    return _MaaTapScreen(screen, adapter)


@contextmanager
def _stop_on_geometry_error():
    try:
        yield
    except MaaInputGeometryUnavailable as error:
        # Hiro retries ordinary runtime errors. A rejected input must stop here.
        unavailable = hiro_module('devices.base').DeviceUnavailable
        raise unavailable(f'{MAA_CAPTURE_ERROR_PREFIX}{error}') from error


class HiroMaaDevice:
    name = 'maa'

    def __init__(self, context, authorise, *, log, read_window_size=None, recover_window_swipes=False):
        self.context = context
        self.authorise = authorise
        self.log = log
        self.screen = hiro_module('devices.base').LogicalScreen()
        self.sequence = 0
        self._uncertain_input = False
        self._read_window_size = read_window_size
        self._frame_window_size = None
        self._recover_window_swipes = recover_window_swipes and read_window_size is not None
        self._last_frame = None

    def connect(self):
        with _stop_on_geometry_error():
            self._guard()

    def close(self):
        # The Maa task owns the controller across both HIF segments.
        pass

    @property
    def orientation(self):
        return self.screen.orientation

    def alive(self):
        return not self.context.tasker.stopping

    def _guard(self):
        unavailable = hiro_module('devices.base').DeviceUnavailable
        if not self.alive():
            raise unavailable('The Maa task has stopped')
        try:
            self.authorise()
        except ValueError as error:
            raise unavailable(str(error)) from error

    def _capture(self):
        self._guard()
        job = self.context.tasker.controller.post_screencap().wait()
        if job.succeeded is not True:
            if self._recover_window_swipes and min(self._read_window_size()) <= 0:
                raise MaaInputGeometryUnavailable('Maa input target size unavailable')
            raise hiro_module('devices.base').DeviceUnavailable('控制器未成功截图')
        return job.get()

    def _capture_stable_window(self, deadline=None):
        geometry = hiro_module('devices.base')
        if deadline is None:
            deadline = time.monotonic() + geometry.RESIZE_SETTLE_S
        while True:
            try:
                before = self._read_window_size()
                if min(before) > 0 or not self._recover_window_swipes:
                    image = self._capture()
                    if min(before) > 0 and self._read_window_size() == before:
                        self._frame_window_size = before
                        return image
            except MaaInputGeometryUnavailable:
                if not self._recover_window_swipes:
                    raise
            if time.monotonic() >= deadline:
                raise geometry.DeviceUnavailable('窗口尺寸尚未稳定')
            time.sleep(geometry.RESIZE_RETRY_S)

    def screenshot(self):
        geometry = hiro_module('devices.base')
        self._frame_window_size = None
        self._last_frame = None
        grab = self._capture_stable_window if self._read_window_size else self._capture
        if self._recover_window_swipes:
            deadline = time.monotonic() + geometry.RESIZE_SETTLE_S

            def grab():
                return self._capture_stable_window(deadline)

        try:
            image = geometry.settled_frame(grab, self.screen)
        except (geometry.DeviceUnavailable, MaaInputGeometryUnavailable) as error:
            self._frame_window_size = None
            raise geometry.DeviceUnavailable(f'{MAA_CAPTURE_ERROR_PREFIX}{error}') from error
        self.sequence += 1
        if self._recover_window_swipes:
            self._last_frame = image.copy()
        return image

    def _require_window(self, expected):
        if not self._read_window_size:
            return
        current = self._read_window_size()
        if current == expected:
            return
        if self._recover_window_swipes and expected is not None and min(current) <= 0:
            raise MaaInputGeometryUnavailable('Maa input target size unavailable')
        self._frame_window_size = None
        error = hiro_module('devices.base').DeviceUnavailable(f'{MAA_CAPTURE_ERROR_PREFIX}窗口尺寸已变化，请重新读取画面')
        if (expected and min(*expected, *current) > 0 and not self._uncertain_input
                and (expected[0] - expected[1]) * (current[0] - current[1]) < 0):
            # This point was rejected before a controller job existed.
            error.maa_rotation_before_dispatch = (expected, current)
        raise error

    def refresh_for_tap(self, take_shot):
        # Hiro's guard can refresh an old frame while holding a point from it.
        original = self._frame_window_size
        frame = take_shot()
        if original is not None:
            with _stop_on_geometry_error():
                self._require_window(original)
        return frame

    def _dispatch(self, name, point, *args, end_hold=0):
        if self._uncertain_input:
            raise hiro_module('devices.base').DeviceError('Maa input outcome is unknown')
        # Only this pending, undispatched swipe can consume a geometry failure.
        with _stop_on_geometry_error():
            try:
                self._guard()
                self._require_window(self._frame_window_size)
            except MaaInputGeometryUnavailable:
                if name != 'post_swipe' or self._frame_window_size is None or self._last_frame is None:
                    raise
                args = self._recover_swipe(point, args[-1])
        field = 'action_id' if end_hold else 'job_id'
        receipt, success = None, False
        try:
            if end_hold:
                detail = held_swipe(self.context, args[:4], args[4], end_hold)
                receipt = getattr(detail, 'action_id', None)
                success = getattr(detail, 'success', None) is True
            else:
                job = getattr(self.context.tasker.controller, name)(*args)
                receipt = getattr(job, 'job_id', None)
                success = getattr(job.wait(), 'succeeded', None) is True
        except (OSError, RuntimeError) as error:
            raise hiro_module('devices.base').DeviceError('Maa input outcome is unknown') from error
        finally:
            # Some upstream helpers catch device errors and try a fallback.
            # Once dispatch is uncertain, this task's read access can remain
            # available without sending a second action through the controller.
            self._uncertain_input = not success
            self.log(dict(event='hiro_maa_input', frame=self.sequence, operation=name, point=point,
                          **{field: receipt}, sdk_success=True if success else None))
        if not success:
            # The action may have reached the client. Exit the upstream
            # runtime rather than let its recognition loop submit it again.
            raise hiro_module('devices.base').DeviceError('Maa input outcome is unknown')
        return receipt

    def _recover_swipe(self, point, duration):
        # This gesture has not reached the SDK. Keep the current Hiro iteration
        # only when a fresh capture proves the view and geometry are identical.
        original_size, original_frame = self._frame_window_size, self._last_frame
        fresh = self.screenshot()
        if self._frame_window_size != original_size or not np.array_equal(original_frame, fresh):
            self._frame_window_size = None
            raise hiro_module('devices.base').DeviceUnavailable('窗口恢复后画面已变化，请重新读取画面')
        self._guard()
        self._require_window(original_size)
        return (*self.screen.to_native(*point[:2]), *self.screen.to_native(*point[2:]), duration)

    def _native(self, x, y):
        # Like Hiro's device, establish geometry if its first operation is an input.
        if self.screen.native is None:
            self.screenshot()
        return self.screen.to_native(x, y)

    def tap(self, x, y):
        return self._dispatch('post_click', (x, y), *self._native(x, y))

    def swipe(self, x1, y1, x2, y2, duration=.3, *, hold=0.):
        start = self._native(x1, y1)
        end = self.screen.to_native(x2, y2)
        hold_ms = max(0, round(hold * 1000))
        return self._dispatch('Swipe' if hold_ms else 'post_swipe', (x1, y1, x2, y2),
                              *start, *end, round(duration * 1000), end_hold=hold_ms)


@contextmanager
def hiro_maa_ocr(read_ocr):
    """Provide Hiro's box and single-line requests through the Maa OCR service."""
    ocr = hiro_module('vision.ocr')
    simd = hiro_module('vision.simd_ocr')
    digits = hiro_module('vision.digits')

    class MaaOcr:
        # Keep Hiro's preprocessing, Japanese character mapping and coordinate conversion.
        read = simd.SimdOcr.read

        @staticmethod
        def _infer(pixels, only_rec):
            rows = read_optional_simd_ocr(pixels, {'only_rec': True}) if only_rec else ()
            lines = []
            for row in rows or read_ocr(pixels):
                x, y, width, height = row.box
                lines.append(dict(Text=row.text, Score=row.score, X1=x, Y1=y, X2=x + width, Y2=y + height))
            return lines

    with _RUNTIME_OWNER:
        old = ocr.engine, simd.simd_engine, digits._dddd
        worker = MaaOcr()
        try:
            ocr.engine = lambda: 'simd'
            simd.simd_engine = lambda: worker
            if find_spec('ddddocr') is None:
                digits._dddd = lambda: SimpleNamespace(classification=lambda _: '')
            yield
        finally:
            ocr.engine, simd.simd_engine, digits._dddd = old


@contextmanager
def _hiro_card_caches():
    """Keep Hiro's generated indexes beside Maa's versioned formation cache."""
    from agent.utils.local_data import DEFAULT_RUNTIME_ROOT

    folder = DEFAULT_RUNTIME_ROOT / 'hiro-formation' / HIRO_REVISION
    paths = (
        (hiro_module('vision.card_db'), 'CACHE', folder / 'card_sift.npz'),
        (hiro_module('vision.deck'), 'GRID_ART_CACHE', str(folder / 'grid_art_index.npz')),
        (hiro_module('vision.card_art'), 'CACHE', str(folder / 'card_art_index.npz')),
    )
    before = [(module, name, getattr(module, name)) for module, name, _ in paths]
    try:
        for module, name, path in paths:
            _discard_truncated_card_cache(Path(path))
            setattr(module, name, path)
        yield
    finally:
        for module, name, path in before:
            setattr(module, name, path)


@lru_cache(maxsize=8)
def _discard_truncated_card_cache(path):
    """Let Hiro regenerate an interrupted cache rather than retrying the same broken archive."""
    if path.is_file() and not is_zipfile(path):
        path.unlink(missing_ok=True)


@contextmanager
def hiro_maa_vision(read_ocr):
    """Bind the same card catalog and OCR in a route, an exam, or a standalone slot read."""
    with _RUNTIME_OWNER, _master_source(), _hiro_card_caches(), hiro_maa_ocr(read_ocr):
        yield


def _bind_download_progress(rt, loop):
    watch = rt._watch_progress

    def watch_progress(hit, frame):
        if hit.name == 'LOADING':
            retry = getattr(rt, '_comm_retry', None)
            checked = rt._loading_dl_checked
            # The observed E209 dialogs returned about every 11 seconds. Check
            # between them without polling ordinary loading pages any faster.
            if (retry is not None and 0 <= frame.t - retry[1] <= loop.LOADING_DL_RECHECK_S
                    and (checked is None or checked < retry[1] or frame.t - checked >= 5.0)):
                rt._loading_dl_checked = None
                if rt._loading_download_moved(frame):
                    rt._base = None
        elif hit.name == 'unknown':
            previous = rt._download_pct
            percent = loop.download_percent(frame)
            if percent is not None and (previous is None or percent > previous):
                rt._base = None
                retry = getattr(rt, '_comm_retry', None)
                watch(hit, frame)
                if previous is None:
                    # A first reading establishes a baseline, even after E209.
                    rt._comm_retry = retry
                return
            # Hiro's unknown-page path accepts decreasing OCR reads. Keep the
            # normal watchdog on this frame without treating that as progress.
            frame = SimpleNamespace(img=frame.img, t=frame.t, texts=())
        elif hit.name not in ('DIALOG', 'TRANSITION', 'IDLE'):
            # A known page ends this download. A short intervening popup or
            # loading transition can belong to the same attempt.
            rt._download_pct = None
            rt._loading_dl_checked = None
        watch(hit, frame)

    rt._watch_progress = watch_progress


def _bind_download_wait(rt, loop):
    step = rt._step

    def step_with_download_wait():
        advance = rt.advance

        def advance_unless_downloading(runtime, frame, hit):
            # Known downloads still run through Hiro's watchdog and interrupts.
            # Only skip the fallback that can tap a loading or unknown screen.
            if hit.name in ('LOADING', 'unknown') and loop.download_percent(frame) is not None:
                return False
            return advance(runtime, frame, hit)

        rt.advance = advance_unless_downloading
        try:
            return step()
        finally:
            rt.advance = advance

    rt._step = step_with_download_wait


@contextmanager
def hiro_maa_route(device, read_ocr, *, session=None, clock=time.monotonic, sleep=time.sleep, dialog_words=()):
    """Run the original page handlers with the current Maa OCR and UI templates."""
    pack = hiro_route_file(Path('assets/pack/ui/templates.json')).parent
    ui = hiro_module('vision.ui_templates')
    pages = hiro_module('vision.classify')
    rescue = hiro_module('loop.rescue')
    loop = hiro_module('runtime.loop')
    rt = loop.Runtime(raw_device=device, classify=pages.classify, session=session, clock=clock,
                      sleep=sleep, rescue=False, dialog_words=dialog_words)
    _bind_download_progress(rt, loop)
    _bind_download_wait(rt, loop)
    # Ordinary observations keep rt.screen and can accept a resized window.
    rt.device._screen = maa_guard_screen(rt.screen, getattr(device, 'context', None))
    if isinstance(device, HiroMaaDevice) and device._read_window_size is not None:
        rt.device._screen = _MaaTapScreen(rt.device._screen, device)

    with hiro_binding(rt), hiro_maa_vision(read_ocr):
        old = ui.PACK, pages.PACK, rescue.LLM_UNKNOWN
        caches = (ui._catalog, ui._pixels, ui.tpl)
        try:
            ui.PACK = pages.PACK = pack
            rescue.LLM_UNKNOWN = False
            for cache in caches:
                cache.cache_clear()
            yield rt
        finally:
            ui.PACK, pages.PACK, rescue.LLM_UNKNOWN = old
            for cache in caches:
                cache.cache_clear()
