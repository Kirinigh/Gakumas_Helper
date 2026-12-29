"""Compatibility names for the fixed data revision and the single Maa task owner.

The immutable upstream checkout belongs to offline comparisons. Application
imports resolve to GKH services and never inspect the upstream source tree.
"""

import sys
from importlib import import_module
from threading import RLock
from contextlib import contextmanager

from agent.production import paths

# Existing saves and source tools refer to these names. The resource reader
# and the native builder use the same revision from production.paths.
HIRO_REVISION = paths.REFERENCE_REVISION
HIRO_MASTER_REVISION = paths.MASTER_REVISION
HIRO_NATIVE_MASTER = paths.NATIVE_MASTER
_RUNTIME_OWNER = RLock()


def hiro_runtime_root():
    return paths.root()


def hiro_module(name):
    """Resolve the existing public plugin lookup against the local application."""
    if name == 'sim' or name.startswith(('search.', 'bench_bridge.')):
        paths.prepare_rules()
    return import_module(f'agent.production.{name}')


def hiro_route_file(relative):
    reference = paths.resource(relative)
    if not reference.is_file():
        raise FileNotFoundError(f'Cultivation asset unavailable: {reference}')
    return reference


@contextmanager
def hiro_ui_templates():
    from agent.production.vision import ui_templates

    yield ui_templates


@contextmanager
def hiro_binding(binding):
    from agent.production.devices import active

    with _RUNTIME_OWNER, active.bound(binding):
        yield


# Both Maa import styles must use the same owner and lock.
if __name__ == 'live_decision.hiro_runtime':
    sys.modules[__name__] = import_module('agent.live_decision.hiro_runtime')
