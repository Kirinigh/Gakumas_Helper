"""Structured reads of the same snapshot used by the GKH exam.

Lookup semantics from matto49/hiro-gakumas-hero df0d2ae9
(state/catalog.py, AGPL-3.0-or-later).
"""

import json
import sqlite3
from functools import lru_cache

from agent.production.defaults.assets import source
from agent.live_decision.hiro_master_assets import _identifier


class CatalogUnavailable(RuntimeError):
    """The configured master source could not supply its database."""


def _value(value):
    if isinstance(value, str) and value.startswith(('[', '{')):
        try:
            return json.loads(value)
        except ValueError:
            pass  # A text field can start with a bracket.
    return value


def _database() -> sqlite3.Connection:
    db = source().master_db()
    if db is None:
        raise CatalogUnavailable('缺少固定主数据')
    return db


class Catalog:
    def __init__(self, db: sqlite3.Connection | None = None):
        self.db = db if db is not None else _database()
        self.db.row_factory = sqlite3.Row

    def _select(self, table, key=()):
        sql = f'SELECT * FROM {_identifier(table)}'
        if key:
            sql += ' WHERE id = ?'
        cursor = self.db.execute(sql, key)
        return [{k: _value(v) for k, v in dict(row).items()} for row in cursor]

    def rows(self, table: str) -> list[dict]:
        return self._select(table)

    def _available(self, table, key=()):
        try:
            return self._select(table, key)
        except sqlite3.OperationalError as exc:
            if str(exc).startswith('no such table:'):
                return []
            raise

    def rows_merged(self, table: str) -> list[dict]:
        # In GKH both the SQL interface and the simulator use this exact snapshot.
        return self._available(table)

    def by_id(self, table: str, key: str) -> list[dict]:
        return self._available(table, (key,))

    def one(self, table: str, key: str, variant: int | None = None) -> dict:
        matches = self.by_id(table, key)
        if variant is not None and matches and 'upgradeCount' in matches[0]:
            matches = [r for r in matches if r['upgradeCount'] == variant]
        if len(matches) != 1:
            raise KeyError(f'{table}:{key} 找到 {len(matches)} 行')
        return matches[0]

    def card(self, card_id: str, upgrade: int = 0) -> dict:
        return self.one('ProduceCard', card_id, upgrade)

    def card_nearest(self, card_id: str, upgrade: int = 0) -> dict:
        """For summaries only. Upgrading and replacing a card require card()."""
        variants = [r for r in self.by_id('ProduceCard', card_id) if 'upgradeCount' in r]
        if not variants:
            raise KeyError(card_id)

        def preference(row):
            level = row['upgradeCount'] or 0
            return level > upgrade, abs(upgrade - level)

        return min(variants, key=preference)


@lru_cache(maxsize=1)
def _shared(db: sqlite3.Connection) -> Catalog:
    return Catalog(db)


def catalog() -> Catalog:
    return _shared(_database())
