"""Account-bound formation snapshots and resumable memory scans.

Database layout and import semantics follow matto49/hiro-gakumas-hero df0d2ae9
cli/store.py and cli/cmd_info.py (AGPL-3.0-or-later). Only the active Maa
task can supply a store. Opening a reader never discovers a different home.
"""

from __future__ import annotations

import json
import time
import sqlite3
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar('formation_inventory', default=None)
_timestamp = '%Y-%m-%d %H:%M:%S'
_tables = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS snapshots(
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, scanned_at TEXT NOT NULL,
    source TEXT NOT NULL, complete INTEGER, count INTEGER NOT NULL, account TEXT);
CREATE INDEX IF NOT EXISTS snapshots_kind ON snapshots(kind,id);
CREATE TABLE IF NOT EXISTS rows(
    snapshot_id INTEGER NOT NULL REFERENCES snapshots(id), idx INTEGER NOT NULL,
    data TEXT NOT NULL, PRIMARY KEY(snapshot_id,idx));
CREATE TABLE IF NOT EXISTS raw(snapshot_id INTEGER PRIMARY KEY REFERENCES snapshots(id), data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS memory_slices(
    account TEXT NOT NULL, slice TEXT NOT NULL, idx INTEGER NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS memory_slices_key ON memory_slices(account,slice);
CREATE TABLE IF NOT EXISTS slice_coverage(
    account TEXT NOT NULL, slice TEXT NOT NULL, scanned_at TEXT NOT NULL, full_at TEXT,
    mode TEXT NOT NULL, complete INTEGER, context TEXT, read INTEGER NOT NULL,
    added INTEGER NOT NULL, resume TEXT, PRIMARY KEY(account,slice));
"""


def open_store() -> Store | None:
    return _active.get()


@contextmanager
def bind_store(store):
    token = _active.set(store)
    try:
        yield store
    finally:
        _active.reset(token)


def _now():
    return datetime.now().strftime(_timestamp)


def _dump(value):
    return json.dumps(value, ensure_ascii=False)


def _context_key(context):
    if context.get('empty'):
        return ()
    return context.get('mode'), context.get('formation_set'), context.get('cards')


def _correct_stats(entry, offset):
    seen = entry.get('stats') or {}
    stats = {k: v - int(offset.get(k) or 0) if isinstance(v, (float, int)) else v for k, v in seen.items()}
    return dict(entry, stats=stats, stats_read=seen)


def _memory_row(entry):
    card = entry.get('card') or {}
    if not card.get('card_id') and entry.get('card_text'):
        from .vision.deck import card_from_name

        card = card_from_name(entry['card_text'], allow_prefix=True) or {}
    abilities = [a.get('text') for a in entry.get('abilities') or () if not a.get('disabled')]
    return dict(card_id=card.get('card_id'), card=card.get('name') or entry.get('card_text'),
                timing=entry.get('timing'), timing_text=entry.get('timing_text'), stats=entry.get('stats'),
                abilities=abilities, page=entry.get('page'), slot=entry.get('slot'))


def _support_row(key, tile):
    rarity = tile.get('rarity')
    return dict(id=tile.get('support_card_id') or key, name=tile.get('name'),
                rarity=str(rarity).rsplit('_', 1)[-1].upper() if rarity else None,
                attr=tile.get('attr'), type=tile.get('type'), level=tile.get('level'), breaks=tile.get('breaks'))


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(_tables)
        with self.db:
            for table, column in (('snapshots', 'account'), ('slice_coverage', 'resume')):
                if not any(row[1] == column for row in self.db.execute(f'PRAGMA table_info({table})')):
                    self.db.execute(f'ALTER TABLE {table} ADD COLUMN {column} TEXT')
        # An overlapping task may update meta.account while this connection
        # is in use. Its writes still belong to the P-ID read by this task.
        self._account = self._meta('account')

    def bound(self):
        return bind_store(self)

    def _meta(self, key):
        row = self.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)', (key, value))

    def current_account(self):
        return self._account

    def switch_account(self, producer_id):
        previous = self._meta('account')
        with self.db:
            self._set_meta('account', producer_id)
            if previous is not None and previous != producer_id:
                self._set_meta('account_switched_at', str(time.time()))
        self._account = producer_id
        return previous != producer_id

    def account_switched_at(self):
        try:
            return float(self._meta('account_switched_at'))
        except (TypeError, ValueError):
            return None

    def save_snapshot(self, kind, rows, source, *, scanned_at=None, complete=None, raw=None):
        if kind not in ('account', 'idols', 'supports', 'memories', 'affection', 'game_settings', 'formations'):
            raise ValueError(f'未知类别 {kind}')
        with self.db:
            sid = self.db.execute(
                'INSERT INTO snapshots(kind,scanned_at,source,complete,count,account) VALUES (?,?,?,?,?,?)',
                (kind, scanned_at or _now(), source, None if complete is None else int(complete), len(rows), self._account),
            ).lastrowid
            self.db.executemany('INSERT INTO rows(snapshot_id,idx,data) VALUES (?,?,?)',
                                ((sid, i, _dump(row)) for i, row in enumerate(rows)))
            if raw is not None:
                self.db.execute('INSERT INTO raw(snapshot_id,data) VALUES (?,?)', (sid, _dump(raw)))
        return sid

    def _snapshots(self, kind, *, raw=False):
        fields = 'r.data' if raw else 's.id,s.scanned_at,s.source,s.complete,s.count'
        join = 'JOIN raw r ON r.snapshot_id=s.id' if raw else ''
        return self.db.execute(
            f'SELECT {fields} FROM snapshots s {join} WHERE s.kind=? AND (? IS NULL OR s.account=?) ORDER BY s.id DESC',
            (kind, self._account, self._account))

    @staticmethod
    def _header(row):
        sid, at, source, complete, count = row
        return dict(snapshot=sid, scanned_at=at, source=source,
                    complete=None if complete is None else bool(complete), count=count)

    def history(self, kind):
        return [self._header(row) for row in self._snapshots(kind)]

    def latest(self, kind):
        header = self._snapshots(kind).fetchone()
        if header is None:
            return None, []
        rows = self.db.execute('SELECT data FROM rows WHERE snapshot_id=? ORDER BY idx', (header[0],))
        return self._header(header), [json.loads(row[0]) for row in rows]

    def latest_raw(self, kind):
        row = self._snapshots(kind, raw=True).fetchone()
        return json.loads(row[0]) if row else None

    @property
    def _owner(self):
        return self._account or ''

    def arena_switch_original(self):
        """One unreturned set of game preferences per actual formation account."""
        if not self._owner:
            raise ValueError('Switch 没有已确认的账号。')
        value = self._meta('arena_switch:' + self._owner)
        return json.loads(value) if value is not None else None

    def bind_arena_switch(self, trace, original, changed):
        """Retain the first value of each touched pair across title recovery or interruption."""
        saved = self.arena_switch_original()
        if saved is None:
            saved = dict(trace=trace, original={})
        if saved['trace'] != trace:
            raise ValueError('上一次练卡的 Switch 尚未恢复。')
        for key in changed:
            saved['original'].setdefault(key, original[key])
        with self.db:
            self._set_meta('arena_switch:' + self._owner, _dump(saved))

    def clear_arena_switch(self, trace):
        saved = self.arena_switch_original()
        if not saved or saved['trace'] != trace:
            raise ValueError('Switch 恢复记录与当前任务不一致。')
        with self.db:
            self.db.execute('DELETE FROM meta WHERE key=?', ('arena_switch:' + self._owner,))

    def unlocks(self):
        from .state import unlocks

        value = self._meta('unlocks:' + self._owner)
        try:
            return json.loads(value) if value else unlocks.empty()
        except ValueError:
            return unlocks.empty()

    def save_unlocks(self, partial):
        from .state import unlocks

        old = self.unlocks()
        merged = unlocks.merge(old, partial)
        merged['checked_at'] = _now()
        with self.db:
            for mode in merged['modes']:
                key = f'modes.{mode}'
                if unlocks.state_of(old, key) != unlocks.LOCKED or unlocks.state_of(merged, key) != unlocks.OPEN:
                    continue
                for piece, row in self.slice_coverage().items():
                    if piece.endswith(':' + mode) and row['context'].get('locked_skip'):
                        self.db.execute('DELETE FROM slice_coverage WHERE account=? AND slice=?', (self._owner, piece))
            self._set_meta('unlocks:' + self._owner, _dump(merged))
        return merged

    def slice_entries(self, slice_key):
        rows = self.db.execute('SELECT data FROM memory_slices WHERE account=? AND slice=? ORDER BY idx',
                               (self._owner, slice_key))
        return [json.loads(row[0]) for row in rows]

    def slice_coverage(self):
        rows = self.db.execute(
            'SELECT c.slice,c.scanned_at,c.full_at,c.mode,c.complete,c.context,c.read,c.added,'
            '(SELECT count(*) FROM memory_slices m WHERE m.account=c.account AND m.slice=c.slice) '
            'FROM slice_coverage c WHERE c.account=?', (self._owner,))
        return {key: dict(scanned_at=at, full_at=full, mode=mode, complete=bool(ok), context=json.loads(ctx or '{}'),
                          read=read, added=added, count=count)
                for key, at, full, mode, ok, ctx, read, added, count in rows}

    def slice_resume(self, slice_key):
        row = self.db.execute('SELECT resume FROM slice_coverage WHERE account=? AND slice=?',
                              (self._owner, slice_key)).fetchone()
        if not row or not row[0]:
            return None
        try:
            entries = json.loads(row[0])
        except ValueError:
            return None
        positions = [entry['cell'][0] for entry in entries if isinstance(entry, dict) and entry.get('cell')]
        return dict(row=max(positions), entries=entries) if positions else None

    def save_slice(self, slice_key, entries, *, mode, complete, context=None, scanned_at=None):
        """Never combine two unaligned reads. Complete full scans replace stale copies."""
        from .produce.memory_sig import KnownSet

        key = self._owner, slice_key
        stamp = scanned_at or _now()
        before = self.slice_entries(slice_key)
        previous = self.slice_coverage().get(slice_key, {})
        original_context = previous.get('context') or {}
        context = context or {}
        full = mode == 'full'
        replace = full and complete
        resume = _dump(entries) if full and not complete and any(e.get('cell') for e in entries) else None
        known = KnownSet(before).fit(entries)
        matches = [known.take(e) for e in entries]
        if not replace and before:
            changed = _context_key(original_context) != _context_key(context)
            if full or changed or known.offset is None or not any(matches):
                # An interrupted reread only advances its cursor. The last
                # complete scan is still the planner's source of truth.
                with self.db:
                    self.db.execute(
                        'UPDATE slice_coverage SET scanned_at=?,mode=?,complete=0,read=?,added=0,resume=? '
                        'WHERE account=? AND slice=?', (stamp, mode, len(entries), None if changed else resume, *key))
                return dict(read=len(entries), added=0)
        if replace:
            added = matches.count(False)
            output = [dict(e, slice=slice_key) for e in entries]
        else:
            # Acquisition order is newest first. A mismatch past the first
            # known copy may be an OCR variant and must not shift later cells.
            prefix = entries[:matches.index(True)] if True in matches else entries
            if before and any((known.offset or {}).values()):
                prefix = [_correct_stats(e, known.offset) for e in prefix]
                context = original_context
            added = len(prefix)
            merged = [dict(e, slice=slice_key) for e in prefix] + before
            output = [dict(e, slot=slot, cell=list(divmod(slot, 3))) for slot, e in enumerate(merged)]
        with self.db:
            self.db.execute('DELETE FROM memory_slices WHERE account=? AND slice=?', key)
            self.db.executemany('INSERT INTO memory_slices(account,slice,idx,data) VALUES (?,?,?,?)',
                                ((*key, i, _dump(entry)) for i, entry in enumerate(output)))
            self.db.execute(
                'INSERT OR REPLACE INTO slice_coverage(account,slice,scanned_at,full_at,mode,complete,context,read,added,resume) '
                'VALUES (?,?,?,?,?,?,?,?,?,?)', (*key, stamp, stamp if replace else previous.get('full_at'),
                                                 mode, int(complete), _dump(context), len(entries), added, resume))
        return dict(read=len(entries), added=added)

    def memories_for_plan(self, plan):
        from .state.memory_slices import slices_for_plan

        required = slices_for_plan(plan)
        coverage = self.slice_coverage()
        whole = self._snapshots('memories').fetchone()
        for key in required:
            full_at = coverage.get(key, {}).get('full_at')
            if not full_at or (whole and whole[1] > full_at):
                return self.latest_raw('memories')
        return dict(entries=[entry for key in required for entry in self.slice_entries(key)],
                    complete=True, source='slices', scanned_at=min(coverage[k]['scanned_at'] for k in required),
                    slices=required)

    def _import_slices(self, inv):
        from .state import unlocks

        context = inv.get('context') or {}
        scanned_at = inv.get('scanned_at')
        accepted = [piece for piece in inv['slices'] if not piece.get('rejected')]
        read = added = 0
        for piece in accepted:
            receipt = piece.get('stored')
            if not receipt:
                complete = piece['complete']
                mode = 'full' if complete and not piece.get('stopped') else piece['mode']
                receipt = self.save_slice(piece['key'], piece['entries'], mode=mode, complete=complete,
                                          context=context, scanned_at=scanned_at)
            read += int(receipt.get('read') or 0)
            added += int(receipt.get('added') or 0)
        skipped = [piece['key'] for piece in inv.get('skipped') or ()]
        if skipped:
            archive, coverage = self.unlocks(), self.slice_coverage()
            for key in skipped:
                mode = key.rpartition(':')[-1]
                if unlocks.state_of(archive, f'modes.{mode}') == unlocks.LOCKED and not coverage.get(key, {}).get('count'):
                    self.save_slice(key, [], mode='full', complete=True, context=dict(context, locked_skip=True),
                                    scanned_at=scanned_at)
        return dict(kind='memories', count=read, added=added, pending=inv.get('pending') or [],
                    slices=len(accepted), skipped=skipped)

    def import_inventory(self, kind, inv, source):
        complete = inv.get('complete')
        if kind == 'memories':
            if 'slices' in inv:
                return self._import_slices(inv)
            rows = [_memory_row(entry) for entry in inv.get('entries') or ()]
        elif kind == 'supports':
            rows = [_support_row(key, tile) for key, tile in (inv.get('cards') or {}).items()]
            if complete is None:
                complete = inv.get('source') == 'list'
        else:
            raise ValueError(f'未知的编成库存类别 {kind}')
        at = inv.get('scanned_at')
        if not at and isinstance(inv.get('generated'), (int, float)):
            at = datetime.fromtimestamp(inv['generated']).strftime(_timestamp)
        sid = self.save_snapshot(kind, rows, source, scanned_at=at, complete=complete, raw=inv)
        return dict(kind=kind, snapshot=sid, count=len(rows))
