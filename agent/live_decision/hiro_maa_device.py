"""Bind the device, OCR and diagnostics of one Maa task to the shared application."""

import time
from contextlib import contextmanager

from agent.production import paths
from agent.production.devices import base

from .simd_ocr import read_optional_simd_ocr
from .hiro_runtime import _RUNTIME_OWNER, hiro_binding, hiro_route_file
from .live_core.device import MaaDevice
from .live_core.device import held_swipe as held_swipe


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


class HiroMaaDevice(MaaDevice):
    """Keep the route interface and the pinned crop, resize and error conventions."""

    def __init__(self, context, authorise, *, log, read_window_size=None, recover_window_swipes=False, capture=None):
        super().__init__(context, authorise, log=log, geometry=base,
                         read_window_size=read_window_size, recover_window_swipes=recover_window_swipes,
                         clock=time.monotonic, sleep=time.sleep, capture=capture)


@contextmanager
def hiro_maa_ocr(read_ocr):
    """Use a context-local reader. Calls from a nested exam restore the caller's reader."""
    from agent.production.vision.ocr import bind_ocr

    with bind_ocr(read_ocr, read_line=read_optional_simd_ocr):
        yield


@contextmanager
def _master_source():
    """Make the shared catalog available without replacing a database method."""
    from agent.production.defaults.assets import source

    with _RUNTIME_OWNER:
        yield source()


@contextmanager
def hiro_maa_vision(read_ocr):
    """Reads use the same resource directory as the native rule engine."""
    with _master_source(), hiro_maa_ocr(read_ocr):
        yield


@contextmanager
def hiro_maa_route(device, read_ocr, *, session=None, clock=time.monotonic, sleep=time.sleep, dialog_words=()):
    """One controller for initial selection, route transitions, nested exams and settlement."""
    from agent.production.runtime.loop import Runtime
    from agent.production.vision.classify import classify

    hiro_route_file('assets/pack/ui/templates.json')

    def tap_screen(screen):
        if isinstance(device, MaaDevice):
            return _MaaTapScreen(screen, device)
        return maa_guard_screen(screen, getattr(device, 'context', None))

    with hiro_maa_vision(read_ocr):
        paths.prepare_rules()
        rt = Runtime(raw_device=device, classify=classify, session=session, clock=clock,
                     sleep=sleep, rescue=False, dialog_words=dialog_words, tap_screen=tap_screen)
        with hiro_binding(rt):
            yield rt
