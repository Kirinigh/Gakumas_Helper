"""NIA 近期试镜记录。存档格式与回读语义参照 matto49/hiro-gakumas-hero
df0d2ae9 state/nia_tiers.py (AGPL-3.0-or-later)。是否回避由选档方决定。
"""

import os
import time
from pathlib import Path
from collections import Counter

from . import idol_locks

SWITCH = 'HIRO_NIA_TIER_HISTORY'
FILE = 'nia-tier-history.json'
KEEP_DAYS = 14
MAX_PER_KEY = 20
MIN_FAIL = 2
DEDUP_S = 600


def enabled() -> bool:
    return os.getenv(SWITCH, '').strip().lower() in ('true', 'yes', 'on', '1')


def path(home: Path | None = None) -> Path:
    return (idol_locks._home() if home is None else Path(home)) / FILE


def key(account: str, mode: str, stage: str) -> str:
    return '|'.join((account, mode, stage))


def _account(home):
    return idol_locks.current_account(home)


def _recent(data: dict, scope: str, now: float) -> list[dict]:
    entries = data.get(scope)
    recent = []
    if isinstance(entries, list):
        for item in entries:
            if not isinstance(item, dict):
                continue
            try:
                int(item['n'])
                if now - float(item['t']) <= 86400 * KEEP_DAYS:
                    recent.append(item)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
    return recent


def _same_result(previous: dict, current: dict) -> bool:
    """名次一致时允许后续读数补全分数。两次明确不同的挑战不合并。"""
    if not 0 <= current['t'] - float(previous['t']) <= DEDUP_S:
        return False
    if 'a' in current and previous.get('a') is not None and previous['a'] != current['a']:
        return False
    if any(previous.get(k) != current.get(k) for k in ('n', 'ok', 'r')):
        return False
    if 'r' not in current:
        return 's' in current and current['s'] == previous.get('s')
    return previous.get('s') is None or 's' not in current or previous['s'] == current['s']


def record(
    mode: str | None,
    stage: str | None,
    number: int | None,
    passed: bool,
    *,
    score: int | None = None,
    rank: int | None = None,
    attempt: int | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    if not mode or not stage or number is None or not (account := _account(home)):
        return False
    timestamp = time.time() if now is None else now
    target = path(home)
    scope = key(account, mode, stage)
    try:
        data = idol_locks._load(target, for_write=True)
    except OSError:
        return False
    rows = _recent(data, scope, timestamp)
    result = {'n': int(number), 'ok': bool(passed), 't': timestamp}
    for name, value in (('s', score), ('r', rank), ('a', attempt)):
        if value is not None:
            result[name] = int(value)
    if rows and _same_result(rows[-1], result):
        if 's' not in result or rows[-1].get('s') is not None:
            return False
        rows[-1]['s'] = result['s']
        if 'a' in result:
            rows[-1]['a'] = result['a']
    else:
        rows.append(result)
    data[scope] = rows[-MAX_PER_KEY:]
    try:
        idol_locks._write_atomic(target, data)
    except OSError:
        return False
    return True


def failing(mode: str | None, stage: str | None, *, home: Path | None = None, now: float | None = None) -> set[int]:
    if not mode or not stage or not (account := _account(home)):
        return set()
    rows = _recent(idol_locks._load(path(home)), key(account, mode, stage), time.time() if now is None else now)
    counts = Counter(int(row['n']) for row in rows)
    passed = {int(row['n']) for row in rows if row.get('ok')}
    return {number for number, count in counts.items() if count >= MIN_FAIL} - passed
