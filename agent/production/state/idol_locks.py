"""账号作用域、续跑归属和偶像锁。文件格式依据 matto49/hiro-gakumas-hero
df0d2ae9 state/idol_locks.py、cli/store.py (AGPL-3.0-or-later)。
"""

import json
import math
import time
import sqlite3
from pathlib import Path
from contextlib import closing, suppress, contextmanager
from contextvars import ContextVar

FILE = 'idol-locks.json'
TTL_DAYS = 3
FUTURE_SLACK_S = 60
_MODES = {'hif': 'H.I.F', 'hajime': '初', 'nia': 'N.I.A'}
_LEVELS = {'regular': 'レギュラー', 'pro': 'プロ', 'master': 'マスター', 'legend': 'レジェンド'}
_task_profile = ContextVar('cultivation_profile', default=None)


@contextmanager
def cultivation_profile():
    """每项培育从未知账号开始。只保留本轮资料页读数，不延长库存连接的寿命。"""
    from agent.production.store import bind_store

    with bind_store(None):
        token = _task_profile.set((None, None))
        try:
            yield
        finally:
            _task_profile.reset(token)


def remember_profile(account: str | None) -> None:
    if _task_profile.get() is not None:
        # 本轮只确认了 P-ID。库里最近切换时间可能来自并行任务。
        _task_profile.set((account, None))


def _home() -> Path:
    from agent.production.paths import formation_root

    return formation_root()


def path(home: Path | None = None) -> Path:
    return (_home() if home is None else Path(home)) / FILE


def current_account_info(home: Path | None = None) -> tuple[str | None, float | None]:
    """默认仅接受当前任务绑定的账号。显式目录用于读取指定的历史档案。"""
    try:
        if home is None:
            from agent.production.store import open_store

            store = open_store()
            if store is None:
                return _task_profile.get() or (None, None)
            return store.current_account() or None, store.account_switched_at()
        from agent.production.paths import inventory_database

        database = inventory_database(home)
        if not database.is_file():
            return None, None
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            meta = dict(db.execute("SELECT key, value FROM meta WHERE key IN ('account', 'account_switched_at')"))
    except (sqlite3.Error, OSError):
        return None, None
    try:
        since = float(meta.get('account_switched_at'))
    except (TypeError, ValueError, OverflowError):
        since = None
    return meta.get('account') or None, since


def current_account(home: Path | None = None) -> str | None:
    return current_account_info(home)[0]


def _load(path: Path, *, for_write=False) -> dict:
    """文件暂时无法访问时，禁止拿空表覆盖其他账号。"""
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return {}
    except OSError:
        if for_write:
            raise
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_atomic(p: Path, data: dict) -> None:
    from agent.utils.local_data import LocalCaptureStore

    LocalCaptureStore._atomic_write(p, json.dumps(data, ensure_ascii=False, indent=1).encode('utf-8'))


def trace_matches_account(trace_dir: Path, account: str | None, since: float | None) -> bool:
    if not account:
        return True
    trace = _load(Path(trace_dir) / 'run.json')
    if recorded := trace.get('account'):
        return account == recorded
    started = trace.get('started')
    return since is None or not isinstance(started, (int, float)) or started >= since


def scope_for(mode: str, difficulty: str | None) -> str | None:
    if mode == 'hif':
        return mode
    if difficulty and mode in {'hajime', 'nia'}:
        return f'{mode}:{difficulty}'
    return None


def scope_label(scope: str) -> str:
    family, _, level = scope.partition(':')
    return ' '.join(filter(None, (_MODES.get(family, family), _LEVELS.get(level, level))))


def card_key(idol: str) -> str:
    return idol.replace('i_card-skin-', 'i_card-', 1)


def key(idol: str, scope: str, account: str) -> str:
    return '|'.join((card_key(idol), scope, account))


def _update(idol, scope, home, at):
    if not (account := current_account(home)):
        return
    target = path(home)
    entry = key(idol, scope, account)
    with suppress(OSError):
        locks = _load(target, for_write=True)
        if at is not None:
            locks[entry] = dict(at=at)
        elif locks.pop(entry, None) is None:
            return
        _write_atomic(target, locks)


def record(idol: str, scope: str, *, home=None, now=None) -> None:
    _update(idol, scope, home, time.time() if now is None else now)


def clear(idol: str, scope: str, *, home=None) -> None:
    _update(idol, scope, home, None)


def locked(idol: str, scope: str, *, home=None, now=None) -> float | None:
    if not (account := current_account(home)):
        return None
    entry = _load(path(home)).get(key(idol, scope, account))
    stamp = entry.get('at') if isinstance(entry, dict) else None
    if type(stamp) not in (int, float):
        return None
    try:
        elapsed = (time.time() if now is None else now) - float(stamp)
    except OverflowError:
        return None
    if math.isfinite(elapsed) and -FUTURE_SLACK_S <= elapsed < 86400 * TTL_DAYS:
        return float(stamp)
    return None
