"""Locate only the packaged GKH rules and their pinned master.

Consumer contract from matto49/hiro-gakumas-hero df0d2ae9
(state/master_dir.py, AGPL-3.0-or-later).
"""

import json
from pathlib import Path
from dataclasses import dataclass

from agent.production.paths import MASTER_REVISION, resource
from agent.live_decision.packed_master import _valid, master_directory


@dataclass(frozen=True)
class Location:
    dir: Path
    mode: str = 'repo'
    writable: None = None


def engine_root() -> Path:
    return resource('vendor/gakumas-player')


def source_root() -> Path:
    return resource('.')


def locate() -> Location:
    # The existing restorer publishes catalog.tables under .local/runtime-data
    # when necessary; no game.db or pointer is ever written next to the assets.
    return Location(master_directory(source_root(), MASTER_REVISION))


def read_pointer(directory: Path) -> dict | None:
    try:
        data = json.loads((directory / 'current.json').read_bytes())
    except (OSError, ValueError):
        return None
    if (isinstance(data, dict) and data.get('commit') == MASTER_REVISION
            and data.get('database') == f'{MASTER_REVISION}/catalog.sqlite'):
        return data
    return None


def catalog_path(directory: Path | None = None) -> Path | None:
    root = directory if directory is not None else locate().dir
    pointer = read_pointer(root)
    if pointer is None:
        return None
    path = root / pointer['database']
    return path if _valid(path, pointer.get('database_sha256')) else None
