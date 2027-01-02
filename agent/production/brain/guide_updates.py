"""HIF guide feed. The game thread only binds the last complete snapshot.

Protocol: matto49/hiro-gakumas-hero df0d2ae9, brain/guides.py
(schema 1, Gakumas Bench manifest and per-mode payload, 24 h freshness).
No user, task, idol or play log is sent to the publisher.
"""

import os
import re
import ssl
import gzip
import json
import time
import hashlib
import logging
import tempfile
import threading
import http.client
import urllib.request
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass

from agent.production import paths, preferences

from . import guides

BASE = 'https://hiro.matto.top/gkbench/api/guides/'
FRESH = 24 * 3600
_log = logging.getLogger(__name__)
_job = None
_lock = threading.Lock()


@dataclass(frozen=True)
class Snapshot:
    rows: tuple
    version: str = ''
    updated: float = 0
    checked: float = 0
    published: str = ''
    source: str = 'builtin'


def cache_path() -> Path:
    return paths.user_root() / 'guides' / 'hif.json'


def _entries(body):
    if body.get('schema') != 1 or body.get('mode', 'hif') != 'hif' or not isinstance(body.get('entries'), list):
        raise ValueError('HIF 攻略格式不兼容')
    rows = tuple(guides.Entry(item) for item in body['entries'])
    if not rows or not any(entry.decision == 'card_pick' for entry in rows):
        raise ValueError('HIF 攻略缺少选牌条目')
    for entry in rows:
        if not isinstance(entry.content, dict) or not entry.decision or entry.scope.get('mode', 'hif') != 'hif':
            raise ValueError('HIF 攻略条目不完整')
        # Validate the values that decision code converts after lookup. An
        # unusable update must not evict a working pack or fail mid-cultivation.
        for ev in entry.raw.get('evidence') or ():
            int(ev.get('n') or 0)
        for side in ('prefer', 'avoid'):
            items = entry.content.get(side) or []
            if not isinstance(items, list):
                raise ValueError('HIF 攻略候选列表无法读取')
            for item in items:
                if isinstance(item, str):
                    continue
                if not isinstance(item.get('id'), str):
                    raise ValueError('HIF 攻略条目缺少标识')
                if item.get('weight') is not None:
                    int(item['weight'])
                if item.get('keep'):
                    int(item['keep'])
                if item.get('custom'):
                    int(item.get('levels') or 1)
                    if not isinstance(item['custom'], list) or not isinstance(item.get('note', ''), str):
                        raise ValueError('HIF 强化条目无法读取')
                share = (item.get('stat') or {}).get('share')
                if share is not None:
                    round(100 * float(share))
    return rows


def _snapshot(stored):
    head, body = stored['pack'], stored['body']
    rows = _entries(body)
    if head.get('version') and body.get('version') and str(head['version']) != str(body['version']):
        raise ValueError('HIF 攻略版本与清单不一致')
    if head.get('entries') is not None and len(rows) != head['entries']:
        raise ValueError('HIF 攻略条目数量不一致')
    return Snapshot(rows, str(head.get('version') or head['name']), float(stored['updated']),
                    float(stored['checked']), body.get('generated_at') or '', 'online')


def _read(path):
    try:
        stored = json.loads(path.read_bytes())
        return _snapshot(stored), stored
    except (OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError, OverflowError):
        return Snapshot(()), None


def current():
    saved, _ = _read(cache_path())
    if not saved.rows:
        # A pre-existing local v1 pack is a read-only fallback, never a download target.
        directory = guides.cache_dir()
        try:
            head = json.loads((directory / 'manifest.json').read_bytes())['packs']['hif']
            name = head['name']
            if name and Path(name).name == name:
                path = directory / f'{name}.json'
                body = json.loads(path.read_bytes())
                saved = Snapshot(_entries(body), str(head.get('version') or name), path.stat().st_mtime,
                                 published=body.get('generated_at') or '', source='local')
        except (OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError, OverflowError):
            pass
    return saved


def _get(name):
    # The feed supports compressed JSON. Its published digest covers the decoded bytes.
    # Retry an interrupted read once within the same request budget.
    request = urllib.request.Request(BASE + name, headers={'Accept-Encoding': 'gzip'})
    deadline = time.monotonic() + 10
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=max(0.1, deadline - time.monotonic())) as response:
                raw = response.read()
                return gzip.decompress(raw) if response.headers.get('Content-Encoding') == 'gzip' else raw
        except (OSError, http.client.IncompleteRead, EOFError) as exc:
            cause = getattr(exc, 'reason', exc)
            if attempt or time.monotonic() >= deadline or not isinstance(cause, (
                ssl.SSLEOFError, ConnectionResetError, http.client.IncompleteRead, EOFError,
            )):
                raise


def _commit(path, data):
    # Publish the pack and its timestamps together. Never discard the last usable
    # package when downloading or writing a newer one fails.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        staging = Path(out.name)
    try:
        staging.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf-8')
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def fresh(snapshot):
    return snapshot.source == 'online' and 0 <= time.time() - snapshot.checked < FRESH


def refresh(*, manual=False):
    """Called on a background worker or by the explicit client command."""
    try:
        path = cache_path()
        snapshot, stored = _read(path)
        if not manual and fresh(snapshot):
            return 'fresh'
        now = time.time()
        manifest = json.loads(_get('manifest'))
        pack = manifest['packs']['hif']
        name = pack['name']
        if manifest.get('schema') != 1 or not re.fullmatch(r'hif-\d[\d-]*', name):
            raise ValueError('HIF 攻略清单格式不支持')
        if (stored and stored['pack']['name'] == name
                and stored['pack'].get('sha256') == pack.get('sha256')):
            stored['checked'] = now
            result = 'unchanged'
        else:
            payload = _get(name)
            if pack.get('sha256') and hashlib.sha256(payload).hexdigest() != pack['sha256']:
                raise ValueError('HIF 攻略下载不完整')
            stored = dict(pack=pack, body=json.loads(payload), updated=now, checked=now)
            _snapshot(stored)
            result = 'updated'
        # The settings window and the task run in different processes.
        # A completed newer check takes precedence over a late reply.
        if path.is_file() and _read(path)[0].checked > now:
            return 'unchanged'
        _commit(path, stored)
        return result
    except Exception as exc:
        _log.warning('联网攻略更新未完成，保留原有策略。%s', exc)
        return 'failed'


def request_background(snapshot):
    global _job
    if fresh(snapshot) or not preferences.enabled('GKH_GUIDES_FETCH') or not guides.enabled():
        return
    with _lock:
        if _job is None or not _job.is_alive():
            _job = threading.Thread(target=refresh, name='hif-guide-refresh', daemon=True)
            _job.start()


@contextmanager
def bind_online(*, refresh=True):
    snapshot = current()
    try:
        if refresh:
            request_background(snapshot)
    except RuntimeError:
        _log.warning('暂时无法启动攻略更新，沿用已有策略。')
    with guides.hif_snapshot(snapshot):
        yield snapshot
