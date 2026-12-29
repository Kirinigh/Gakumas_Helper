"""Read the pinned exam snapshot without loading a simulator or changing its globals."""

import json
import zlib
import sqlite3
from pathlib import Path
from contextlib import closing

from ..packed_master import _valid, master_directory


class ExamMaster:
    """One read-only snapshot. The rule engine and art reader use these same rows."""

    def __init__(self, runtime: Path, revision: str):
        root = master_directory(runtime, revision)
        pointer = json.loads((root / 'current.json').read_bytes())
        if (not isinstance(pointer, dict) or pointer.get('commit') != revision
                or pointer.get('database') != f'{revision}/catalog.sqlite'):
            raise ValueError('Hiro master pointer does not match the pinned snapshot')
        path = root / pointer['database']
        if not _valid(path, pointer.get('database_sha256')):
            raise ValueError('Hiro master database does not match its pinned digest')
        self._db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True, check_same_thread=False)
        try:
            row = self._db.execute("SELECT value FROM metadata WHERE key = 'snapshot'").fetchone()
            snapshot = json.loads(row[0]) if row else {}
            if (not isinstance(snapshot, dict) or snapshot.get('commit') != revision
                    or snapshot.get('manifest_sha256') != pointer.get('manifest_sha256')
                    or not isinstance(snapshot.get('table_counts'), dict)):
                raise ValueError('Hiro master snapshot metadata does not match its pointer')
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
    from ..hiro_runtime import HIRO_MASTER_REVISION, hiro_runtime_root

    with closing(ExamMaster(hiro_runtime_root(), HIRO_MASTER_REVISION)) as master:
        return {name: master.rows(name) for name in names}
