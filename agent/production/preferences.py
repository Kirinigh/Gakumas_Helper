"""Preferences for the current Maa task. Never change the process environment."""

import os
from contextlib import contextmanager
from contextvars import ContextVar

_settings = ContextVar('produce_preferences', default=None)


def active():
    return _settings.get() is not None


def get(key, default=None, *, env=None):
    settings = _settings.get()
    if settings is not None and key in settings:
        return settings[key]
    return (os.environ if env is None else env).get(key, default)


def enabled(key, default=True):
    return get(key, '1' if default else '0') != '0'


def rules_enabled():
    # Disabling simulations only suppresses estimates. The task still needs the
    # actual support effects and exam criteria. Standalone readers can opt out.
    return active() or os.getenv('GKH_SIM') != '0'


@contextmanager
def bind(values):
    """The campaign, formation and strategy each own only their settings."""
    token = _settings.set({**(_settings.get() or {}), **values})
    try:
        yield
    finally:
        _settings.reset(token)


def task_options(options, *, finals=False):
    """Only active controls reach this map. Explicit defaults override inherited values."""
    values = options if options.get('custom') is True else {}
    cap = str(values.get('retries'))
    gap = str(values.get('gap')) if finals else None
    wait = str(values.get('wait'))
    wait = wait if wait in ('30', '60', '120', '180', '300') else '60'
    return {
        'GKH_UNREAD_STORY': 'stop' if values.get('story') == 'stop' else 'skip',
        'GKH_UNREAD_TIMEOUT_S': wait,
        'GKH_PRODUCE_LIVE_TIMEOUT_S': wait,
        'GKH_PHOTO_TIMEOUT_S': wait,
        'GKH_RETRY_HANDOFF': '1' if values.get('handoff') is True else '0',
        'GKH_RETRY_HANDOFF_TIMEOUT_S': wait,
        'GKH_CARD_SEARCH_FILTER': '0',
        'GKH_DRINK_FULL_AUTO': '0' if values.get('drink') == 'manual' else '1',
        'GKH_RETRY_GAP_MAX': {'10': '0.1', '20': '0.2'}.get(gap, '0.3'),
        # Retries still require the mode-specific task permission. A stale launcher
        # must not switch the selected NIA route or suppress its existing retry setting.
        'GKH_NIA_RETRY': '1',
        'GKH_HAJIME_NIA_CARD_PICK': '1',
        'GKH_HAJIME_NIA_STATE': '1',
        'GKH_RETRY_MAX': cap if cap in ('0', '1', '2', '3') else '3',
        'GKH_DECK_REVIEW': '1' if values.get('review') == 'first' else 'auto',
        'GKH_EXAM_SCHEDULE_PROBE': '1' if values.get('probe') is True else '0',
        'GKH_SEARCH_KNOWN_TURNS': '0' if values.get('known_turns') is False else '1',
    }


def formation_options(options, *, support, memory):
    """Explicit formation settings are independent of the in-run card strategy."""
    filters = []
    if options.get('filter_idol') is True:
        filters.append('idol')
    if support and options.get('filter_support') is True:
        filters.append('support')
    by_value = (support or memory) and options.get('formation') == 'value'
    result = {
        'GKH_CARD_SEARCH_FILTER': ','.join(filters) or '0',
        'GKH_MEMORY_SLICES': '0' if memory and options.get('memory_scan') == 'whole' else '1',
        'GKH_MEMORY_SCAN_RESUME': '0' if memory and options.get('scan_resume') is False else '1',
        'GKH_GUIDES': '1',
        'GKH_PLAN_METHOD': 'value' if by_value else 'auto',
        'GKH_PLAN_GUIDES': '0' if by_value else '1',
    }
    if support:
        refreshes = str(options.get('refreshes'))
        result['GKH_RENTAL_REFRESHES'] = refreshes if refreshes in ('0', '3', '10') else '10'
        result['GKH_RENTAL_FALLBACK'] = '0' if options.get('fallback') is False else '1'
    return result
