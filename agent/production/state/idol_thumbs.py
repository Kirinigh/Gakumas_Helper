"""按账号保存偶像卡衣装特征。文件和检索键沿用 matto49/hiro-gakumas-hero
df0d2ae9 state/idol_thumbs.py (AGPL-3.0-or-later)。
"""

import time
import base64
import logging
from pathlib import Path

import numpy as np

from . import idol_locks

FILE = 'learned-idol-thumbs.json'
logger = logging.getLogger(__name__)


def path(home: Path | None = None) -> Path:
    return idol_locks.path(home).with_name(FILE)


def _group(data, key):
    if not isinstance(data.get(key), dict):
        data[key] = {}
    return data[key]


def _decode(raw, dim):
    if isinstance(raw, dict) and isinstance(raw.get('desc'), str):
        try:
            blob = base64.b64decode(raw['desc'], validate=True)
            vector = np.frombuffer(blob, dtype=np.float32)
        except ValueError:
            return None
        if vector.size == dim and np.isfinite(vector).all():
            return vector.copy()
    return None


class LearnedThumbs:
    def __init__(self, *, dim: int, account: str = '', entries=None, file: Path | None = None):
        self.account = account
        self.dim = dim
        self.file = file
        self.entries = dict(entries or {})

    def get(self, card: str):
        return self.entries.get(card)

    def has(self, card: str):
        return card in self.entries

    def table(self):
        if self.entries:
            cards, vectors = zip(*sorted(self.entries.items()))
            return tuple(f'i_card-skin-{card}_learned.png' for card in cards), np.stack(vectors)
        return None

    def learn(self, card: str, desc: np.ndarray) -> None:
        vector = np.asarray(desc, dtype=np.float32).reshape(-1)
        if vector.size != self.dim or not np.isfinite(vector).all():
            return
        self.entries[card] = vector.copy()
        if self.file is None:
            return
        try:
            # 不回写整个旧快照，保留期间新增的其他服装及账号。
            data = idol_locks._load(self.file, for_write=True)
            mine = _group(_group(data, 'accounts'), self.account)
            mine[card] = dict(desc=base64.b64encode(vector.tobytes()).decode('ascii'), at=time.time())
            idol_locks._write_atomic(self.file, data)
        except OSError as exc:
            logger.info('本次衣装特征只保存在内存中，%s', exc)


def load(home: Path | None = None, *, dim: int) -> LearnedThumbs:
    try:
        account = idol_locks.current_account(home) or ''
        if home is None and not account:
            # 未确认当前账号时，学习结果只留在本次选人中，不共用旧档的匿名槽。
            return LearnedThumbs(dim=dim)
        file = path(home)
    except (OSError, RuntimeError):
        return LearnedThumbs(dim=dim)
    stored = _group(_group(idol_locks._load(file), 'accounts'), account)
    valid = {card: desc for card, raw in stored.items() if (desc := _decode(raw, dim)) is not None}
    return LearnedThumbs(dim=dim, account=account, entries=valid, file=file)
