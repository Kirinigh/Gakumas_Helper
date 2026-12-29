"""Expose the fixed GKH master as a lazy, read-only, in-memory SQL view."""

import json
import sqlite3
from threading import RLock

from .live_core.master import ExamMaster


def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


def _cell(value):
    """Retain the game.db representation for SQL readers, including JSON columns."""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return int(value) if isinstance(value, bool) else value


class _MasterCursor(sqlite3.Cursor):
    """Keep a read step from clearing a concurrent lazy table lookup's SQLite error."""

    def __next__(self):
        with self.connection._lock:
            return super().__next__()

    def fetchone(self):
        with self.connection._lock:
            return super().fetchone()

    def fetchmany(self, *args, **kwargs):
        with self.connection._lock:
            return super().fetchmany(*args, **kwargs)

    def fetchall(self):
        with self.connection._lock:
            return super().fetchall()


class _MasterView(sqlite3.Connection):
    def __init__(self, catalog: ExamMaster):
        # CPython 3.12 can reuse a cached statement while another thread is fetching it.
        super().__init__(':memory:', check_same_thread=False, cached_statements=0)
        super().execute('PRAGMA temp_store = MEMORY')
        super().execute('PRAGMA query_only = ON')
        self.row_factory = sqlite3.Row
        self._catalog = catalog
        self._tables = {name.casefold(): name for name, count in catalog.counts.items() if count}
        self._loaded = set()
        self._lock = RLock()

    def execute(self, sql, parameters=(), /):
        with self._lock:
            cursor = self.cursor(factory=_MasterCursor)
            while True:
                try:
                    return cursor.execute(sql, parameters)
                except sqlite3.OperationalError as error:
                    prefix = 'no such table: '
                    message = str(error)
                    if not message.startswith(prefix):
                        raise
                    requested = message.removeprefix(prefix).removeprefix('main.')
                    table = self._tables.get(requested.casefold())
                    if table is None or table in self._loaded:
                        raise
                    super().execute('PRAGMA query_only = OFF')
                    try:
                        self._read_table(table)
                    finally:
                        super().execute('PRAGMA query_only = ON')

    def _read_table(self, table):
        rows = self._catalog.rows(table)
        columns = list(dict.fromkeys(key for row in rows for key in row))
        names = ', '.join(map(_identifier, columns))
        placeholders = ', '.join('?' for _ in columns)
        quoted = _identifier(table)
        with self:
            super().execute('BEGIN')
            super().execute(f'CREATE TABLE {quoted} ({names})')
            if 'id' in columns:
                super().execute(f'CREATE INDEX {_identifier(table + "_id")} ON {quoted} (id)')
            super().executemany(f'INSERT INTO {quoted} ({names}) VALUES ({placeholders})', (
                tuple(_cell(row.get(column)) for column in columns) for row in rows
            ))
        self._loaded.add(table)

    def close(self):
        with self._lock:
            self._catalog.close()
            super().close()


def mounted_asset_source():
    """Use the same source as recognition and route decisions."""
    from agent.production.defaults.assets import source

    return source()
