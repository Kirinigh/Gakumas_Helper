"""Per-profile Tower formations, daily seeds, verified records and input checkpoints."""

from __future__ import annotations

import json
import hashlib
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass

from agent.utils.local_data import DEFAULT_RUNTIME_ROOT
from agent.live_decision.hiro_runtime import HIRO_REVISION, HIRO_MASTER_REVISION
from agent.live_decision.idol_road_navigation import tower_game_day

from .engine import Route

# Invalidate cached simulations when the engine, data or Tower rules change.
VERSION = f"{HIRO_REVISION}/{HIRO_MASTER_REVISION}/gakumas-b9d8a91a/tower-3"
ROOT = DEFAULT_RUNTIME_ROOT / "idol-road-search"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS decks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    fingerprint TEXT NOT NULL,
    document TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_content ON decks(fingerprint);
CREATE TABLE IF NOT EXISTS deck_order (
    deck INTEGER PRIMARY KEY REFERENCES decks(id) ON DELETE CASCADE,
    position INTEGER NOT NULL UNIQUE
);
-- Stable IDs remain the keys in saved Maa tasks, seeds and checkpoints.
-- Old archives and newly recognized decks have no explicit rank and append in creation order.
CREATE TEMP VIEW numbered_decks AS
SELECT d.id, d.name, d.fingerprint, d.document,
       ROW_NUMBER() OVER (ORDER BY o.position IS NULL, o.position, d.id) AS number
FROM decks AS d LEFT JOIN deck_order AS o ON o.deck=d.id;
CREATE TABLE IF NOT EXISTS selected (
    slot INTEGER PRIMARY KEY CHECK(slot=1),
    deck INTEGER REFERENCES decks(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS seeds (
    deck INTEGER PRIMARY KEY REFERENCES decks(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    version TEXT NOT NULL,
    seed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS best (
    deck INTEGER NOT NULL REFERENCES seeds(deck) ON DELETE CASCADE,
    objective TEXT NOT NULL,
    route TEXT NOT NULL,
    PRIMARY KEY (deck, objective)
);
CREATE TABLE IF NOT EXISTS checkpoint (
    slot INTEGER PRIMARY KEY CHECK(slot=1),
    deck INTEGER NOT NULL REFERENCES decks(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    version TEXT NOT NULL,
    state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deck INTEGER REFERENCES decks(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    seed INTEGER NOT NULL,
    expected INTEGER NOT NULL,
    actual INTEGER NOT NULL,
    stars INTEGER
);
"""


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(document):
    # The order of physical cards and items affects the opening. The order of
    # entries inside one card's customization map does not.
    config = {key: document[key] for key in (
        "tower_id", "layer", "mechanic", "idol_card_id", "exam", "max_stamina", "starting_stamina",
        "produce_item_ids", "score_bonus_permils",
    )}
    config["drink_ids"] = document.get("drink_ids", [])
    config["produce_cards"] = [
        (card["id"], card["upgrade_count"], sorted((c["id"], c["customize_count"]) for c in card.get("customizes", [])))
        for card in document["produce_cards"]
    ]
    return hashlib.sha256(canonical(config).encode()).hexdigest()


@dataclass(frozen=True)
class Deck:
    id: int
    name: str
    fingerprint: str
    document: dict
    number: int


class Archive:
    def __init__(self, profile=1, *, root=ROOT, clock=tower_game_day):
        if type(profile) is not int or not 1 <= profile <= 999999:
            raise ValueError("档案编号应为 1 至 999999")
        self.clock = clock
        self.directory = Path(root) / str(profile)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / "formations.sqlite3", timeout=10, isolation_level=None)
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(_SCHEMA)
            # Only replace an incompatible seed when locking a new one. Opening
            # an archive in another build must never erase an uncertain input.
            self.db.execute("DELETE FROM seeds WHERE day<>?", (clock(),))
        except (sqlite3.Error, ValueError, OSError):
            self.db.close()
            raise

    def close(self):
        self.db.close()

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        with self.db:
            yield

    def selected(self):
        row = self.db.execute("SELECT deck FROM selected WHERE slot=1").fetchone()
        return row[0] if row else None

    @staticmethod
    def _decode(row):
        if not row:
            raise ValueError("尚未选用有效编成，请先识别、导入或指定编号")
        deck = Deck(*row[:3], json.loads(row[3]), row[4])
        if fingerprint(deck.document) != deck.fingerprint:
            raise ValueError("本地编成内容与指纹不符")
        return deck

    def get(self, deck_id=0):
        if not deck_id:
            deck_id = self.selected()
        return self._decode(self.db.execute("SELECT * FROM numbered_decks WHERE id=?", (deck_id,)).fetchone())

    def by_number(self, number):
        if number == 0:
            return self.get()
        return self._decode(self.db.execute("SELECT * FROM numbered_decks WHERE number=?", (number,)).fetchone())

    def list_decks(self):
        return [self._decode(row) for row in self.db.execute("SELECT * FROM numbered_decks ORDER BY number")]

    def reorder(self, previous, ordered):
        """Replace a complete ordering only if it still describes this archive."""
        if (not isinstance(previous, list) or not isinstance(ordered, list)
                or any(type(item) is not int for item in previous + ordered)
                or len(previous) != len(ordered) or set(previous) != set(ordered)):
            raise ValueError("编成排序无效，请刷新后再操作")
        with self._transaction():
            current = [row[0] for row in self.db.execute("SELECT id FROM numbered_decks ORDER BY number")]
            if current != previous:
                raise ValueError("编成列表已变化，请刷新后再排序")
            self.db.execute("DELETE FROM deck_order")
            self.db.executemany("INSERT INTO deck_order(position, deck) VALUES(?, ?)", enumerate(ordered, 1))

    def select(self, deck_id):
        with self._transaction():
            if deck_id is None:
                self.db.execute("DELETE FROM selected")
            else:
                self._select(self.get(deck_id).id)

    def _select(self, deck_id):
        self.db.execute("INSERT OR REPLACE INTO selected VALUES(1, ?)", (deck_id,))

    def save(self, document, *, specified=0, name=None, duplicate=False, select=True):
        key = fingerprint(document)
        with self._transaction():
            if specified:
                deck = self.get(specified)
                if deck.fingerprint != key:
                    raise ValueError("实机编成与指定编号不一致，已停止")
                deck_id = deck.id
            else:
                row = self.db.execute(
                    "SELECT id FROM numbered_decks WHERE fingerprint=? ORDER BY id IS ? DESC, number LIMIT 1",
                    (key, self.selected()),
                ).fetchone()
                if row and not duplicate:
                    deck_id = row[0]
                else:
                    label = name.strip() if name else f"{document['tower_id']} · {document['layer']}F · {key[:8]}"
                    if not label:
                        raise ValueError("编成名不能为空")
                    deck_id = self.db.execute(
                        "INSERT INTO decks(name, fingerprint, document) VALUES(?,?,?)",
                        (label, key, canonical(document)),
                    ).lastrowid
            if select:
                self._select(deck_id)
            return self.get(deck_id)

    def edit(self, deck_id, *, name=None, document=None):
        with self._transaction():
            deck = self.get(deck_id)
            content = deck.document if document is None else document
            label = deck.name if name is None else name.strip()
            if not label:
                raise ValueError("编成名不能为空")
            key = fingerprint(content)
            if key != deck.fingerprint:
                self._protect_deck(deck_id)
                self.db.execute("DELETE FROM seeds WHERE deck=?", (deck_id,))
                self.db.execute("DELETE FROM checkpoint WHERE deck=?", (deck_id,))
            self.db.execute("UPDATE decks SET name=?, fingerprint=?, document=? WHERE id=?",
                            (label, key, canonical(content), deck_id))
            return self.get(deck_id)

    def _protect_deck(self, deck_id):
        row = self.db.execute("SELECT state FROM checkpoint WHERE deck=?", (deck_id,)).fetchone()
        if row:
            state = json.loads(row[0])
            # Legacy empty sample markers have never issued a command.
            if state != {"phase": "sample"}:
                raise ValueError("该编成有未确认的操作，请先核对任务进度")

    def delete(self, deck_id):
        with self._transaction():
            deck = self.get(deck_id)
            self._protect_deck(deck.id)
            self.db.execute("DELETE FROM decks WHERE id=?", (deck.id,))

    def _check(self, deck, day):
        if day != self.clock():
            raise ValueError("已跨过北京时间 04:00，原任务已停止")
        if self.get(deck.id).fingerprint != deck.fingerprint:
            raise ValueError("任务运行期间编成已改变")

    def seed(self, deck, day):
        self._check(deck, day)
        row = self.db.execute("SELECT seed FROM seeds WHERE deck=? AND day=? AND version=?",
                              (deck.id, day, VERSION)).fetchone()
        return row[0] if row else None

    def lock(self, deck, day, seed, *, previous=None):
        if type(seed) is not int or not 0 < seed < 2**32:
            raise ValueError("种子超出可用范围")
        with self._transaction():
            self.require_checkpoint(deck, day, previous)
            if self.seed(deck, day) != seed:
                self.db.execute("DELETE FROM seeds WHERE deck=?", (deck.id,))
                self.db.execute("INSERT INTO seeds VALUES(?,?,?,?)", (deck.id, day, VERSION, seed))

    def best(self, deck, day, seed, objective):
        if objective not in ("score", "stars"):
            raise ValueError("未知搜索目标")
        if seed is None or self.seed(deck, day) != seed:
            raise ValueError("今日种子缺失或已改变，请重新锁种")
        row = self.db.execute(
            "SELECT route FROM best JOIN seeds USING(deck) WHERE deck=? AND day=? AND seed=? AND objective=? AND version=?",
            (deck.id, day, seed, objective, VERSION),
        ).fetchone()
        return Route.decode(json.loads(row[0])) if row else None

    def publish(self, deck, day, seed, objective, route, engine):
        if fingerprint(engine.document) != deck.fingerprint:
            raise ValueError("搜索引擎与存档编成不一致")
        engine.verify(seed, route)
        with self._transaction():
            previous = self.best(deck, day, seed, objective)
            if previous and (route.score <= previous.score or previous.rank(objective) >= route.rank(objective)):
                return previous
            self.db.execute("INSERT OR REPLACE INTO best VALUES(?,?,?)", (deck.id, objective, canonical(route.encode())))
            return route

    def checkpoint_info(self):
        """Include old versions and days for explicit review, never automatic resumption."""
        row = self.db.execute("SELECT deck, day, version, state FROM checkpoint WHERE slot=1").fetchone()
        return (*row[:3], json.loads(row[3])) if row else None

    def require_checkpoint(self, deck, day, previous):
        self._check(deck, day)
        expected = (deck.id, day, VERSION, previous) if previous is not None else None
        if self.checkpoint_info() != expected:
            raise ValueError("有未确认操作或任务进度已变化，已停止")

    def checkpoint(self, deck, day, state, *, previous=None):
        """Compare and replace within one write transaction, including a first claim."""
        payload = canonical(state)
        with self._transaction():
            self.require_checkpoint(deck, day, previous)
            self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?,?,?)",
                            (deck.id, day, VERSION, payload))
        return json.loads(payload)

    def pending(self, day):
        row = self.checkpoint_info()
        if row is None or row[1:3] != (day, VERSION):
            return None
        deck = self.get(row[0])
        self._check(deck, day)
        return deck, row[3]

    def clear_reviewed(self, snapshot):
        """Local manager only. Refuse to clear a job that advanced during review."""
        with self._transaction():
            if not snapshot or self.checkpoint_info() != snapshot:
                raise ValueError("待核对进度已变化，请重新检查")
            self.db.execute("DELETE FROM checkpoint WHERE slot=1")

    def complete_sample(self, deck, day, seed, *, previous):
        with self._transaction():
            self.require_checkpoint(deck, day, previous)
            if (self.seed(deck, day) != seed or previous.get("phase") != "retry"
                    or previous.get("seed") != seed):
                raise ValueError("返回编成页后采样进度已变化，已停止")
            self.db.execute("DELETE FROM checkpoint WHERE slot=1")

    def finish(self, deck, day, seed, route, score, stars, *, previous=None):
        with self._transaction():
            self.require_checkpoint(deck, day, previous)
            if (self.seed(deck, day) != seed or (previous is not None and (
                    previous.get("phase") != "settlement" or previous.get("seed") != seed
                    or previous.get("route") != route.encode() or previous.get("actual") != score))):
                raise ValueError("结算记录与当前任务不一致")
            self.db.execute("INSERT INTO results(deck, day, seed, expected, actual, stars) VALUES(?,?,?,?,?,?)",
                            (deck.id, day, seed, route.score, score, stars))
            # Observed stars are authoritative. A prediction error alone does
            # not leave an unacknowledged input or an unfinished battle.
            if previous is not None and score != route.score:
                review = dict(previous, phase="review", stars=stars)
                self.db.execute("UPDATE checkpoint SET state=? WHERE slot=1", (canonical(review),))
            else:
                self.db.execute("DELETE FROM checkpoint WHERE deck=?", (deck.id,))
