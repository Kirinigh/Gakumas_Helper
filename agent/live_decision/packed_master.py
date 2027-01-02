"""Materialize the pinned Hiro master once, outside the updater's managed files."""

import os
import re
import json
import zlib
import hashlib
import sqlite3
import zipfile
import tempfile
from pathlib import Path
from threading import RLock
from contextlib import closing

# Preserve the page layout from the pinned gakumas-player build-master schema.
# Never execute SQL from the downloaded table data.
_SCHEMA = """
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE records(table_name TEXT,row_id TEXT,variant INTEGER,ordinal INTEGER,payload BLOB NOT NULL,
                             PRIMARY KEY(table_name,ordinal));
        CREATE INDEX lookup ON records(table_name,row_id,variant);
        CREATE TABLE cards(card_id TEXT,upgrade_count INTEGER,name TEXT,rarity TEXT,plan TEXT,category TEXT,
                           hidden INTEGER,ordinal INTEGER,PRIMARY KEY(card_id,upgrade_count));
        CREATE INDEX card_names ON cards(name);
"""
_LOCK = RLock()
_verified = {}


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid(path, expected):
    if not path.is_file():
        return False
    stat = path.stat()
    stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, expected)
    if _verified.get(path) == stamp:
        return True
    if _digest(path) != expected:
        return False
    _verified[path] = stamp
    return True


def _restore(source, temporary, pointer):
    with zipfile.ZipFile(source) as archive, closing(sqlite3.connect(temporary)) as db:
        data = dict(json.loads(archive.read("stored-metadata.json")))
        snapshot, hashes = json.loads(data["snapshot"]), json.loads(data["table_sha256"])
        counts = snapshot["table_counts"]
        if (snapshot["commit"] != pointer["commit"] or snapshot["manifest_sha256"] != pointer["manifest_sha256"]
                or set(hashes) != {k for k, n in counts.items() if n}):
            raise ValueError("Incorrect master table set")
        db.executescript(_SCHEMA)
        # Keep the payload's original UTF-8 representation, including whitespace.
        decoder = json.JSONDecoder()
        total = 0
        for table, count in counts.items():
            if not count:
                continue
            checksum = hashlib.sha256()
            records = 0
            with archive.open(f"tables/{table}.jsonl") as block:
                for line in block:
                    checksum.update(line)
                    row = line.decode("utf-8")
                    if not row.startswith("[") or not row.endswith("]\n"):
                        raise ValueError("Invalid table record")
                    key, pos = decoder.raw_decode(row, 1)
                    if not isinstance(key, str) or row[pos] != ",":
                        raise ValueError("Invalid table identity")
                    variant, ordinal, raw = row[pos + 1:-2].split(",", 2)
                    db.execute("INSERT INTO records VALUES(?,?,?,?,?)",
                               (table, key, int(variant), int(ordinal), zlib.compress(raw.encode("utf-8"), 6)))
                    if table == "ProduceCard":
                        card = json.loads(raw)
                        db.execute("INSERT INTO cards VALUES(?,?,?,?,?,?,?,?)",
                                   (card["id"], card["upgradeCount"], card["name"], card["rarity"], card["planType"],
                                    card["category"], card["libraryHidden"], int(ordinal)))
                    records += 1
            if records != count or checksum.hexdigest() != hashes[table]:
                raise ValueError(f"Master table verification failed for {table}")
            db.commit()
            total += records
        if total != snapshot["rows"]:
            raise ValueError("Incorrect master row count")
        db.executemany("INSERT INTO metadata VALUES(?,?)", data.items())
        db.commit()


def _publish(path, writer, valid):
    if valid(path):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".building-", dir=path.parent) as work:
        temporary = Path(work) / path.name
        writer(temporary)
        if not valid(temporary):
            raise ValueError("Rebuilt master differs from the pinned release. Check the bundled Python runtime.")
        _verified.pop(temporary, None)
        # Another Agent may have finished first. Never truncate an open database.
        if not valid(path):
            try:
                os.replace(temporary, path)
            except OSError:
                if not valid(path):
                    raise


def master_directory(runtime, revision):
    """Retain the upstream directory layout for Python, Rust and any subprocess."""
    original = runtime / "vendor/gakumas-player/data/master"
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Invalid master revision")
    packed = original / revision / "catalog.tables"
    if not packed.is_file():
        return original
    pointer = json.loads((original / "current.json").read_bytes())
    expected = pointer.get("database_sha256")
    if (pointer.get("commit") != revision or pointer.get("database") != f"{revision}/catalog.sqlite"
            or not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected)):
        raise ValueError("Invalid packaged master pointer")
    local = Path(__file__).resolve().parents[2] / ".local/runtime-data"
    root = local / "rules-master" / expected
    with _LOCK:
        old = local / "hiro-master" / expected
        if not (root / pointer["database"]).is_file() and (old / pointer["database"]).is_file():
            root = old
        _publish(root / pointer["database"], lambda path: _restore(packed, path, pointer), lambda path: _valid(path, expected))
        for name in ("build.json", "manifest.json", "source-files.json", "current.json"):
            relative = Path(name) if name == "current.json" else Path(revision) / name
            # The release assembler accepts snapshots without a build report.
            # The pointer, provenance and actual database remain mandatory.
            if name == "build.json" and not (original / relative).exists():
                continue
            data = (original / relative).read_bytes()
            if name == "manifest.json" and hashlib.sha256(data).hexdigest() != pointer["manifest_sha256"]:
                raise ValueError("Incorrect packaged master manifest")
            _publish(root / relative, lambda path: path.write_bytes(data), lambda path: path.is_file() and path.read_bytes() == data)
        return root
