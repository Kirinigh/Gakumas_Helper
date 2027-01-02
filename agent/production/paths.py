"""Locate data, native rules and local observations, independently of the working directory."""

import os
import sys
from pathlib import Path
from functools import lru_cache
from threading import RLock
from importlib.util import module_from_spec, spec_from_file_location

from agent.utils.runtime_paths import resolve_packaged_runtime_path

REFERENCE_REVISION = 'df0d2ae9d50f2898c8ef196311a0a6a3b349ae19'
MASTER_REVISION = '0ba551c6c3f80abbc17ff046393c5a7461cf4167'
NATIVE_MASTER = f'master-{MASTER_REVISION}-c7a32ed6.json'
_rules_lock = RLock()


def root():
    return resolve_packaged_runtime_path(
        Path('.local/task275-rust/runtime') / REFERENCE_REVISION,
        Path('data/idol_road/rust_gnrpa') / REFERENCE_REVISION,
    )


def resource(relative):
    """The app consumes data only. Raw source checkouts belong to the offline comparator."""
    directory = root()
    path = Path(relative)
    if path.parts and path.parts[0] in ('vision', 'defaults', 'contracts', 'state', 'brain'):
        return directory / 'data' / 'production' / path
    return directory / path


def require_resource(relative):
    path = resource(relative)
    if not path.is_file():
        raise FileNotFoundError(f'Cultivation asset unavailable: {path}')
    return path


def user_root():
    from agent.utils.local_data import DEFAULT_RUNTIME_ROOT

    return Path(DEFAULT_RUNTIME_ROOT)


def inventory_database(directory):
    """Open the account inventory in place. A read must never fork the account history."""
    current = Path(directory) / 'inventory.sqlite3'
    old = current.with_name('hiro.db')
    return old if not current.is_file() and old.is_file() else current


def formation_root():
    # Use one directory for the support/memory store, locks and scan settings.
    if directory := os.getenv('GKH_PRODUCE_HOME'):
        return Path(directory)
    root = user_root()
    new, old = root / 'formation', root / 'hiro-formation'
    if inventory_database(new).is_file():
        return new
    # Keep the original account locks and settings even if the DB is not created yet.
    if inventory_database(old).is_file() or (old.is_dir() and not new.is_dir()):
        return old
    return new


@lru_cache(maxsize=1)
def _install_rules(directory):
    """Select the approved game rules, without adding a page runner to Python's search path."""
    from agent.live_decision.packed_master import master_directory

    player = directory / 'vendor/gakumas-player'
    if not (player / 'gakumas_exam/battle.py').is_file():
        raise ImportError(f'Exam rule package unavailable at {player}')
    catalog = master_directory(directory, MASTER_REVISION)
    os.environ.update(
        GAKUMAS_PLAYER=str(player), GAKUMAS_MASTER_DIR=str(catalog),
        GAKUMAS_MASTER_COMMIT=MASTER_REVISION,
        GAKUMAS_EXAM_RS_CACHE=str(directory / 'native-master'),
    )
    if str(player) not in sys.path:
        sys.path.insert(0, str(player))
    # The simulator performs an absolute import of this one extension.
    # Loading only that file keeps unrelated source and launchers out of the process.
    name = 'gakumas_exam_rs'
    native = directory / 'src' / (name + '.pyd')
    if native.is_file() and name not in sys.modules:
        spec = spec_from_file_location(name, native)
        if spec is None or spec.loader is None:
            raise ImportError(f'No native loader for {native.name}')
        engine = module_from_spec(spec)
        spec.loader.exec_module(engine)
        sys.modules[name] = engine
    return directory


def prepare_rules():
    with _rules_lock:
        return _install_rules(root())
