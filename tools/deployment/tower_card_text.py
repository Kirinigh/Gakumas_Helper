"""Refresh localized fields omitted by GKA. Only new or changed text is stored."""

import re
import sys
import gzip
import json
import hashlib
import zipfile
import argparse
from pathlib import Path
from collections import Counter

# Same verified extraction as the shared gallery. Other gameplay fields must
# come from the arena rules. Keep the full fragment structure for both readers.
FIELDS = {
    "ProduceCard": ("produceDescriptions",),
    "ProduceExamEffect": ("produceDescriptions", "customizeProduceDescriptions"),
    "ProduceExamStatusEnchant": ("produceDescriptions",),
    "ProduceItem": ("produceDescriptions",),
}
SOURCE = Path(__file__).with_suffix(".json")


def _read(path):
    return json.loads(path.read_bytes())


def _rows(verified, name, record, keys):
    # PyYAML is needed only for regenerating the reviewed input, never on the client.
    import yaml

    raw = gzip.decompress((verified / f"{name}.yaml.verified.gz").read_bytes())
    if not record["ok"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"Wrong verified game master for {name}")
    ids = {key for key, _ in keys}
    for part in re.split(r"(?m)^- id: ", raw.decode("utf-8-sig"))[1:]:
        if part.partition("\n")[0].strip().strip('"') in ids:
            row, = yaml.load("- id: " + part, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            yield row


def generate(verified, arena_master, existing, added):
    from tools.deployment.tower_card_master import _key, _check_rule

    records = _read(verified / "source-snapshot.json") | _read(verified / "effect-snapshot.json")
    revision = records["ProduceCard"]["commit"]
    tables, parts = {}, []
    for table, fields in FIELDS.items():
        expected = {_key(row): row for group in (existing, added) for row in group.get(table, [])}
        if not expected:
            continue
        if records[table]["commit"] != revision:
            raise ValueError(f"Different game revisions for {table}")
        rows = []
        for raw in _rows(verified, table, records[table], expected):
            key = _key(raw)
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate {table} grade {key}")
            prior = expected.pop(key)
            _check_rule(table, prior, raw)
            columns = {field: raw[field] for field in fields}
            if all(prior.get(field) == value for field, value in columns.items()):
                continue
            rows.append([*key, columns])
            for fragments in columns.values():
                parts.extend(fragments)
        if expected:
            raise ValueError(f"Missing verified text for {table}: {next(iter(expected))}")
        if rows:
            tables[table] = sorted(rows, key=lambda row: row[:2])

    # Most of a fragment is repeated enum defaults. Store them only once and
    # leave text, origin IDs, cost flags and all non-default fields readable.
    defaults = {}
    if parts:
        for key in parts[0]:
            if key != "text" and all(key in part for part in parts):
                defaults[key] = Counter(part[key] for part in parts).most_common(1)[0][0]
        for part in parts:
            for key, value in defaults.items():
                if part[key] == value:
                    del part[key]
    return dict(revision=revision, arena_master=arena_master, defaults=defaults, tables=tables)


def apply_text(existing, added, arena_master, source=SOURCE):
    """A new card, grade or removed reference requires reviewing the changed text too."""
    payload = _read(source)
    if payload["arena_master"] != arena_master:
        raise ValueError("Refresh tower text with the paired arena rules")
    tables = payload["tables"]
    if not set(tables) <= FIELDS.keys() or any(added.get(t) and t not in tables for t in FIELDS):
        raise ValueError("Unexpected or missing text tables")
    replacements = {}
    for table, records in tables.items():
        rows = {(key, grade): columns for key, grade, columns in records}
        if len(rows) != len(records):
            raise ValueError(f"Duplicate text for {table}")

        def restore(key):
            fields = rows.pop(key, {})
            if set(fields) != set(FIELDS[table]) or not fields["produceDescriptions"]:
                raise ValueError(f"Missing tower text for {table}/{key}")
            return {field: [payload["defaults"] | part for part in parts] for field, parts in fields.items()}

        for row in added.get(table, ()):
            key = row["id"], row.get("upgradeCount", -1)
            row.update(restore(key))
        for position, row in enumerate(existing.get(table, ())):
            key = row["id"], row.get("upgradeCount", -1)
            if key in rows:
                updated = row | restore(key)
                if updated != row:
                    replacements.setdefault(table, {})[position] = updated
        if rows:
            raise ValueError(f"Stale tower text for {table}/{next(iter(rows))}")
    return payload["revision"], replacements


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.sync_skill_card_catalog import arena_rules
    from tools.deployment.tower_card_master import additions, read_tables

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Hiro input catalog.tables before staging")
    parser.add_argument("node", type=Path, help="GKArenaTool data/runtime/node directory")
    parser.add_argument("verified", type=Path, help="Verified official source and effect extraction directory")
    parser.add_argument("output", type=Path, help="Review before replacing tower_card_text.json")
    parser.add_argument("--gallery", type=Path,
                        default=Path(__file__).resolve().parents[2] / "assets/data/skill_card_classification.json")
    args = parser.parse_args()
    rules, _ = arena_rules(args.node)
    with zipfile.ZipFile(args.catalog) as archive:
        existing = read_tables(archive)
    extra = additions(existing, rules["tables"], _read(args.gallery)["cards"])
    content = generate(args.verified, rules["master"], existing, extra)
    args.output.write_bytes((json.dumps(content, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    apply_text(existing, extra, rules["master"], args.output)


if __name__ == "__main__":
    main()
