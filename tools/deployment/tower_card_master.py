"""Build a single tower card snapshot from the two staged arena catalogs.

Run only on the verified copy made by formation_art.stage_runtime. Keep all
existing tower records and ordinals. Never load an arena component at play time.
"""

import io
import os
import sys
import json
import shutil
import hashlib
import zipfile
import tempfile
from pathlib import Path
from collections import defaultdict

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.deployment import formation_art as art
from tools.deployment import hiro_master_build_input as inputs
from tools.sync_skill_card_catalog import sync
from tools.deployment.compact_runtime import put
from tools.deployment.tower_card_text import apply_text
from agent.live_decision.packed_master import _restore

# Only card and exam dependencies. Never import PvP settings, opponents, stage
# configs or the arena's ranking seeds into Tower.
TABLES = (
    "IdolCard", "ProduceCard", "ProduceCardSearch", "ProduceCardPool",
    "ProduceCardCustomize", "ProduceCardGrowEffect", "ProduceCardStatusEnchant",
    "ProduceExamEffect", "ProduceExamTrigger", "ProduceExamStatusEnchant",
    "ProduceItem", "ProduceItemEffect",
)
REFERENCES = {name.lower() + "id": name for name in TABLES}
REFERENCES["producecardrandompoolid"] = "ProduceCardPool"


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())


def _arena(root, work):
    data = root / "data"
    catalog = root / "assets/arena-winrate/node_modules/gakumas-data/json"
    local = work / "skill_cards.csv"
    definitions = work / "customizations.json"
    payload, faces = sync(data, catalog, local, node=root / "assets/arena-gka/data/runtime/node",
                          options_output=definitions)
    if local.read_text(encoding="utf-8-sig") != (data / local.name).read_text(encoding="utf-8-sig"):
        raise ValueError("Update skill_cards.csv with tools/sync_skill_card_catalog.py before building Tower")
    if _read(definitions) != _read(data / definitions.name):
        raise ValueError("Update customizations.json with tools/sync_skill_card_catalog.py before building Tower")
    return payload, faces


def _references(value, key=""):
    if isinstance(value, dict):
        if key == "produceCardRatios":
            yield "ProduceCard", value["id"]
        for field, item in value.items():
            yield from _references(item, field)
    elif isinstance(value, list):
        for item in value:
            yield from _references(item, key)
    elif isinstance(value, str) and value:
        field = key.lower().removesuffix("s")
        for suffix, table in REFERENCES.items():
            if field.endswith(suffix):
                yield table, value
                break


def _key(row):
    return row["id"], row.get("upgradeCount", row.get("customizeCount", -1))


def _index(source, label):
    result = {}
    for table in TABLES:
        rows = defaultdict(dict)
        for row in source[table]:
            key, grade = _key(row)
            if grade in rows[key]:
                raise ValueError(f"Duplicate {label} data for {table}/{key}/{grade}")
            rows[key][grade] = row
        result[table] = rows
    return result


def _enum_key(value):
    return value.replace("_", "").casefold()


def _vocabulary(rows):
    # These are the source-format differences between the two readers.
    names = {}
    for key in ("rarity", "cardRarities", "staminaMinMaxType", "maxIdolCardLevelLimitRank"):
        if rows and key in rows[0]:
            names[key] = {_enum_key(v): v for row in rows if key in row
                          for v in (row[key] if isinstance(row[key], list) else [row[key]])}
    return names


def _normalise(source, names):
    row = dict(source)
    for key, spellings in names.items():
        if key in row:
            value = row[key]
            row[key] = ([spellings[_enum_key(v)] for v in value] if isinstance(value, list)
                        else spellings[_enum_key(value)])
    return row


def _check_rule(name, old, row):
    # GKA does not serialize the localized description fragments. Every
    # non-display field, including a removed field, must agree with Hiro.
    fields = {k for k in old.keys() | row.keys() if not k.lower().endswith("producedescriptions")}
    changed = sorted(k for k in fields if k not in row or k not in old or old[k] != row[k])
    if changed:
        raise ValueError(f"Different tower/arena rules for {name}/{_key(row)}: {', '.join(changed)}")


def _check_grades(name, key, rows):
    if name == "ProduceCard":
        # Refinements are a separate 0/+ family. Ordinary upgradeable cards
        # have two additional tiers, which may have their own customizations.
        if 0 not in rows:
            raise ValueError(f"Missing original card for {key}")
        expected = {0} if len(rows) == 1 else {0, 1} if rows[0].get("isRefine") else {0, 1, 2, 3}
        if set(rows) != expected:
            raise ValueError(f"Incomplete upgrade grades for {key}")
        if any(r["assetId"] != rows[0]["assetId"] for r in rows.values()):
            raise ValueError(f"Mismatched grade artwork for {key}")
    if name == "ProduceCardCustomize":
        if set(rows) != set(range(1, len(rows) + 1)) or any(not r["produceCardGrowEffectIds"] for r in rows.values()):
            raise ValueError(f"Incomplete customization growth for {key}")


def additions(existing, arena, gallery):
    """Follow old and new cards through every tier, branch, and exam dependency."""
    old = _index(existing, "tower")
    native = _index(arena, "arena")
    names = {table: _vocabulary(existing[table]) for table in TABLES}
    todo = []
    for face in gallery:
        card, asset = face["internal_id"], face["asset_id"]
        if not card or not asset:
            continue
        grade = int(face["upgraded"])
        row = native["ProduceCard"].get(card, {}).get(grade)
        if row is None:
            raise ValueError(f"Missing or duplicate arena card for {(card, grade)}")
        if row["assetId"] != asset:
            raise ValueError(f"Mismatched tower card artwork for {(card, grade)}")
        todo.append(("ProduceCard", card))

    added = defaultdict(list)
    seen = set()
    while todo:
        name, key = todo.pop()
        if (name, key) in seen:
            continue
        seen.add((name, key))
        group = native[name].get(key)
        previous = old[name].get(key, {})
        if not group or not previous.keys() <= group.keys():
            raise ValueError(f"Missing arena exam dependency {name}/{key}")
        _check_grades(name, key, group)
        for grade, source in group.items():
            row = _normalise(source, names[name])
            todo.extend(_references(row))
            if name == "ProduceCardPool":
                for target in row["produceCardRatios"]:
                    if target["upgradeCount"] not in native["ProduceCard"].get(target["id"], {}):
                        raise ValueError(f"Missing pool card in {key}: {target['id']}/{target['upgradeCount']}")
            if grade in previous:
                _check_rule(name, previous[grade], row)
                continue
            for field in existing[name][0] if existing[name] else ():
                if field.lower().endswith("producedescriptions"):
                    row.setdefault(field, [])
            added[name].append(row)

    for rows in added.values():
        rows.sort(key=_key)
    return dict(added)


def read_tables(archive):
    return {name: [json.loads(line)[-1] for line in archive.open(f"tables/{name}.jsonl")] for name in TABLES}


def _encoded(record):
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _table_block(original, replacements):
    if not replacements:
        return bytearray(original)
    lines = original.splitlines(keepends=True)
    for position, row in replacements.items():
        record = json.loads(lines[position])
        if _key(row) != _key(record[-1]):
            raise ValueError(f"Wrong tower text position for {_key(row)}")
        lines[position] = _encoded([*record[:-1], row])
    return bytearray(b"".join(lines))


def _update_tables(packed, work, arena, gallery):
    with zipfile.ZipFile(packed) as source:
        metadata = json.loads(source.read("stored-metadata.json"))
        info = json.loads(metadata["snapshot"])
        hashes = json.loads(metadata["table_sha256"])
        counts = info["table_counts"]
        existing = read_tables(source)
        extra = additions(existing, arena["tables"], gallery)
        info["arena_text_revision"], replacements = apply_text(existing, extra, arena["master"])
        cards = extra.get("ProduceCard", [])
        info["card_variants"] += len(cards)
        info["card_base_ids"] += len({row["id"] for row in cards} - {row["id"] for row in existing["ProduceCard"]})
        info["arena_master"] = arena["master"]
        info["arena_additions"] = {name: len(rows) for name, rows in sorted(extra.items())}
        changes = {}
        for name in sorted(extra.keys() | replacements.keys()):
            entry = f"tables/{name}.jsonl"
            block = _table_block(source.read(entry), replacements.get(name))
            for row in extra.get(name, ()):
                record = [row["id"], row.get("upgradeCount", -1), counts[name], row]
                block.extend(_encoded(record))
                counts[name] += 1
                info["rows"] += 1
            hashes[name] = hashlib.sha256(block).hexdigest()
            changes[entry] = bytes(block)
        metadata["snapshot"] = json.dumps(info, ensure_ascii=False)
        metadata["table_sha256"] = json.dumps(hashes)
        changes["stored-metadata.json"] = json.dumps(metadata, ensure_ascii=False).encode()
        target = work / packed.name
        with zipfile.ZipFile(target, "x") as result:
            for path in source.namelist():
                put(result, path, changes[path] if path in changes else source.read(path), zipfile.ZIP_DEFLATED)
    shutil.copyfile(target, packed)
    return info, existing["ProduceCard"]


def _bind_card_index(features, pointer, old_hash, previous, packed, work):
    """Reuse a verified index only if no indexed artwork or render style changed."""
    import numpy as np

    from agent.production.vision import prebuilt_card_art

    with np.load(features, allow_pickle=False) as bank:
        if (str(bank["hiro"]), str(bank["master"]), str(bank["master_pointer_sha256"])) != (
                art.HIRO_REVISION, art.MASTER, old_hash):
            raise ValueError("Card index does not match the input master")
        # Include the base names used by the renderer for character variants.
        bases = set()
        for name in prebuilt_card_art.labels(bank):
            while name:
                bases.add(name)
                name = name.rpartition("-")[0]

    def bindings(cards):
        return {_key(r): (r["assetId"], r["isCharacterAsset"], r["rarity"], r["category"])
                for r in cards if r["assetId"] in bases}

    with zipfile.ZipFile(packed) as archive, archive.open("tables/ProduceCard.jsonl") as table:
        if bindings(previous) != bindings(json.loads(line)[-1] for line in table):
            raise ValueError("Card artwork or render style changed; regenerate the card indexes")

    # Keep every other NPY member byte-for-byte, including aliases, OpenCV,
    # labels and all three pixel matrices. The rendered archive stays untouched.
    replacement = io.BytesIO()
    np.save(replacement, np.asarray(art.digest(pointer)), allow_pickle=False)
    target = work / features.name
    with zipfile.ZipFile(features) as source, zipfile.ZipFile(target, "x") as output:
        for name in source.namelist():
            data = replacement.getvalue() if name == "master_pointer_sha256.npy" else source.read(name)
            put(output, name, data, zipfile.ZIP_DEFLATED)
    shutil.copyfile(target, features)


def _export(root, runtime, work):
    # Fresh interpreter. Both native exporters see exactly the reconstructed
    # catalog, independent of developer caches or the current installation.
    sys.path.insert(0, str(runtime / "vendor/gakumas-player"))
    os.environ.update(GAKUMAS_MASTER_DIR=str(work), GAKUMAS_MASTER_COMMIT=art.MASTER,
                      GAKUMAS_EXAM_RS_CACHE=str(work / "native"))
    from gakumas_exam import native
    from gakumas_exam.master import Master

    from tools.idol_road.pack_master import build_pack
    from agent.production.bench_bridge import tower

    master = Master()
    try:
        destination = runtime / inputs.NATIVE_MASTER.format(revision=art.MASTER)
        exported = Path(native.master_path(master))
        if exported.name != destination.name:
            raise ValueError("Different native exam export format")
        shutil.copyfile(exported, destination)
        road = root / art.ROAD
        build_pack(road / art.WORKER, road / "tower-master.gkmp", master=tower.Master(catalog=master.catalog))
    finally:
        master.catalog.db.close()
    return destination


def project(root):
    runtime = root / art.HIRO
    manifest = art.bound_card_files(root, art.HIRO_SHA)
    pointer = root / art.MASTER_POINTER
    features = root / art.CARD_FEATURES
    old_hash = art.digest(pointer)
    packed = root / art.CATALOG
    build = packed.with_name("build.json")
    with tempfile.TemporaryDirectory(prefix="tower-cards-", dir=root.parent) as scratch:
        work = Path(scratch)
        arena, gallery = _arena(root, work)
        info, previous = _update_tables(packed, work, arena, gallery)
        current = _read(pointer)
        database = work / current["database"]
        database.parent.mkdir()
        _restore(packed, database, current)
        current["database_sha256"] = art.digest(database)
        _write(pointer, current)
        _bind_card_index(features, pointer, old_hash, previous, packed, work)
        _write(work / pointer.name, current)
        _write(build, dict(info, database_sha256=current["database_sha256"], database_bytes=database.stat().st_size))
        native = _export(root, runtime, work)

    path = runtime / inputs.RUNTIME_MANIFEST
    manifest["source_revisions"]["arena_master"] = arena["master"]
    manifest["source_revisions"]["arena_text"] = info["arena_text_revision"]
    for file in (packed, build, pointer, features, native):
        manifest["files"][file.relative_to(runtime).as_posix()] = art.digest(file)
    _write(path, manifest)
    return {"additions": info["arena_additions"], "runtime": art.digest(path),
            "master": art.digest(root / art.ROAD / "tower-master.gkmp"), "native": art.digest(native)}


if __name__ == "__main__":
    print(json.dumps(project(Path(sys.argv[1]).resolve())))
