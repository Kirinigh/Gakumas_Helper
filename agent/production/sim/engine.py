"""Open an HIF simulation using GKH's mounted exam rules and pinned catalog.

Opening contract from matto49/hiro-gakumas-hero df0d2ae9, sim/engine.py
(AGPL-3.0-or-later). The retained rule library handles the actual deal.
"""

import sqlite3
from copy import deepcopy
from random import Random
from functools import cache

from agent.production.paths import MASTER_REVISION, prepare_rules


@cache
def rules():
    prepare_rules()
    from gakumas_exam.master import Master

    # Interval drink estimates may start on a worker thread after a live exam.
    # Own this connection, leaving the host's thread-bound shared master intact.
    master = Master()
    master.catalog.db.close()
    if master.commit != MASTER_REVISION:
        raise ValueError('模拟考试主表与当前规则版本不一致')
    master.catalog.db = sqlite3.connect(
        master.catalog.path.as_uri() + '?mode=ro&immutable=1',
        uri=True, check_same_thread=False, cached_statements=0,
    )
    return master


@cache
def _definitions(master):
    # FidelityBattle normally shares the first catalog by revision, even if it
    # belongs to the live host. Only a simulation may use this private adapter.
    from gakumas_exam.battle import _Library

    return _Library(master)


def master_commit() -> str:
    return rules().commit


class Exam:
    """Reuse the opening configuration, never a played position."""

    def __init__(self, observation: dict):
        master = rules()
        from gakumas_exam.examconfig import exam_meta

        self.observation = deepcopy(observation)
        self.commit = master.commit
        self.meta = exam_meta(self.observation, catalog=master.catalog)

    def episode(self, seed: int, *, keep_first: bool = True):
        master = rules()
        from gakumas_exam.battle import FidelityBattle
        from gakumas_exam.examconfig import turn_attributes

        schedule = turn_attributes(self.meta, Random(seed), keep_first=keep_first)
        battle = FidelityBattle.episode_from_observation(
            self.observation, master, seed, draw=self.meta['draw'], turn_attributes=schedule,
        )
        if battle.lib.master is not master:
            battle.lib = _definitions(master)
        return battle
