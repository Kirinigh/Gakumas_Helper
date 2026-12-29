"""GKH's SQL reader and the retained rules library share one master revision."""

import sqlite3

from agent.production.paths import MASTER_REVISION
from agent.live_decision.live_core.master import ExamMaster
from agent.live_decision.hiro_master_assets import _MasterView

from .master_dir import source_root
from .master_dir import catalog_path as sim_catalog_path

__all__ = ['open_master', 'sim_catalog_path']


def open_master() -> sqlite3.Connection:
    snapshot = ExamMaster(source_root(), MASTER_REVISION)
    try:
        return _MasterView(snapshot)
    except sqlite3.Error:
        snapshot.close()
        raise
