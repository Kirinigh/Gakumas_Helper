"""Read the pinned exam snapshot without loading a simulator or changing its globals."""

import json
import zlib
import sqlite3
from pathlib import Path
from threading import RLock
from contextlib import closing

from ..packed_master import _valid, master_directory


class ExamMaster:
    """One read-only snapshot. The rule engine and art reader use these same rows."""

    def __init__(self, runtime: Path, revision: str):
        root = master_directory(runtime, revision)
        pointer = json.loads((root / 'current.json').read_bytes())
        if (not isinstance(pointer, dict) or pointer.get('commit') != revision
                or pointer.get('database') != f'{revision}/catalog.sqlite'):
            raise ValueError('Rule master pointer does not match the pinned snapshot')
        path = root / pointer['database']
        if not _valid(path, pointer.get('database_sha256')):
            raise ValueError('Rule master database does not match its pinned digest')
        self._db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True, check_same_thread=False)
        try:
            row = self._db.execute("SELECT value FROM metadata WHERE key = 'snapshot'").fetchone()
            snapshot = json.loads(row[0]) if row else {}
            if (not isinstance(snapshot, dict) or snapshot.get('commit') != revision
                    or snapshot.get('manifest_sha256') != pointer.get('manifest_sha256')
                    or not isinstance(snapshot.get('table_counts'), dict)):
                raise ValueError('Rule master snapshot metadata does not match its pointer')
            self.counts = snapshot['table_counts']
        except (sqlite3.Error, ValueError, TypeError):
            self.close()
            raise

    def rows(self, name: str) -> list[dict]:
        # A known empty table and a table absent from this revision are different.
        if name not in self.counts:
            raise ValueError(f'Missing exam master table: {name}')
        records = self._db.execute(
            'SELECT payload FROM records WHERE table_name = ? ORDER BY ordinal', (name,),
        )
        rows = [json.loads(zlib.decompress(payload)) for payload, in records]
        if len(rows) != self.counts[name]:
            raise ValueError(f'Incomplete exam master table: {name}')
        return rows

    def close(self):
        self._db.close()


def read_master_tables(*names: str) -> dict[str, list[dict]]:
    """Read fresh rows from a single revision, retaining repeated IDs and variants."""
    from agent.production.paths import MASTER_REVISION
    from agent.production.paths import root as rule_root

    with closing(ExamMaster(rule_root(), MASTER_REVISION)) as master:
        return {name: master.rows(name) for name in names}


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


class MasterView(sqlite3.Connection):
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
