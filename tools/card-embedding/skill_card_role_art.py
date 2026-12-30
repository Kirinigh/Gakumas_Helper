"""Offline, append-only illustrations for existing skill-card business IDs.

A role batch augments artwork, never classification, UI crops or model rows.
Consumers pass the pinned dataset manifest and their existing source_inventory
bindings to load_role_art(). The result is original image bytes by logical
asset name (without extension). Do not put this layer in the training lineage.
"""

import io
import re
import json
import hashlib
import zipfile
from pathlib import Path
from collections import defaultdict

from PIL import Image

if __package__:
    from . import build_formation_card_art as formation
else:
    import build_formation_card_art as formation

DOMAIN = "SKILL_CARD_ROLE_ART"
USAGE = "LOCAL_VALIDATION_ONLY"


def _parents(changes):
    """A new suffix belongs to the complete, pre-existing native family."""
    families = {}
    by_wire = defaultdict(dict)
    for row in changes:
        wire, grade, asset = row["internal_id"], row["upgrade_count"], row["asset_id"]
        labels, extra = row["asset_variants"], row["added_variants"]
        if (
            not re.fullmatch(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", asset)
            or not row["is_character_asset"]
            or type(grade) is not int
            or grade not in (0, 1)
            or grade in by_wire[wire]
            or not extra
            or len(labels) <= len(extra)
            or labels[-len(extra) :] != extra
            or len(set(labels)) != len(labels)
            or any(not re.fullmatch(re.escape(asset) + "-[a-z0-9_]+", n) for n in labels)
        ):
            raise ValueError(f"Invalid role binding: {wire}@{grade}")
        by_wire[wire][grade] = row
        for name in extra:
            if families.setdefault(name, wire) != wire:
                raise ValueError(f"Role illustration crosses native IDs: {name}")
    for wire, grades in by_wire.items():
        if 0 not in grades or any(
            (r["asset_id"], r["added_variants"], set(r["asset_variants"]))
            != (grades[0]["asset_id"], grades[0]["added_variants"], set(grades[0]["asset_variants"]))
            for r in grades.values()
        ):
            raise ValueError(f"Unequal ordinary and upgraded role variants: {wire}")
    return families, by_wire


def _native_roles(catalog, additions, by_wire):
    with zipfile.ZipFile(catalog) as archive:
        meta = dict(json.loads(archive.read("stored-metadata.json")))
        characters = formation.read_table(archive, meta, "Character")
        cards = formation.read_table(archive, meta, "ProduceCard")
    available = {c["id"] for c in characters if c.get("isPlayable") is True}
    roles = {n.rsplit("-", 1)[1] for n in additions}
    if len({c["id"] for c in characters}) != len(characters) or not roles <= available:
        raise ValueError(f"Unknown or inactive role: {sorted(roles - available)}")
    seen = set()
    for native in cards:
        wire, grade = native["id"], native["upgradeCount"]
        if wire not in by_wire:
            continue
        key = wire, grade
        if type(grade) is not int or grade < 0 or key in seen:
            raise ValueError(f"Invalid native grade: {key}")
        seen.add(key)
        prior = by_wire[wire].get(min(grade, 1))
        if (
            not prior
            or native["assetId"] != prior["asset_id"]
            or native["isCharacterAsset"] is not True
            or native["libraryHidden"] is not False
            or native["isRefine"] is not False
            or (grade <= 1 and native["name"] != prior["api_name"])
        ):
            raise ValueError(f"Unbound, hidden or changed native role: {key}")
    if any((wire, grade) not in seen for wire, grades in by_wire.items() for grade in grades):
        raise ValueError("Missing native ordinary or upgraded row")
    return json.loads(meta["snapshot"])["commit"], sorted(roles)


def _sprites(root, catalog, names):
    # The frozen archive covers the original tower master, before arena additions.
    snapshot, roles, rows = formation.catalog_rows(catalog)
    if isinstance(snapshot, str):
        # The earlier display builder returned only the revision.
        with zipfile.ZipFile(catalog) as archive:
            snapshot = json.loads(dict(json.loads(archive.read("stored-metadata.json")))["snapshot"])
    count = len(rows) - snapshot.get("arena_additions", {}).get("ProduceCard", 0)
    if not 0 < count <= len(rows):
        raise ValueError("Invalid original tower rows")
    labels = set()
    for row in rows[:count]:
        asset = row["assetId"]
        if row["isCharacterAsset"]:
            labels.update(f"{asset}-{role}" for role in roles)
        else:
            labels.add(asset)
    if not names or not names <= labels:
        raise ValueError("Role supplement is outside the pinned original catalog")
    return formation._read_sprites(root, snapshot["commit"], labels, names)


def _dimensions(data, kind):
    # The production supplement reads 256px art. A tower preview cannot supply it.
    with Image.open(io.BytesIO(data), formats=[kind]) as image:
        image.load()
        if (
            image.width != image.height
            or image.width < 256
            or image.mode not in ("RGBA", "RGB")
            or image.is_animated
            or (kind == "PNG" and image.width != 256)
            or not image.getbbox()
        ):
            raise ValueError("Invalid role illustration")
        return image.width, image.height, image.mode


def _carry_forward(previous, changes, official):
    """A later idol can arrive after the pinned archive's master has changed."""
    directory, pin = previous
    manifest, rows, payloads = _read_batch(directory, pin)
    current = {row["business_id"]: row for row in changes}
    for old in rows:
        row = current.get(old["business_id"])
        fields = ("internal_id", "upgrade_count", "asset_id", "api_name", "catalog_name")
        if not row or any(old[k] != row[k] for k in fields):
            raise ValueError("Prior role identity changed")
        additions = row["added_variants"]
        previous_labels = old["asset_variants"][: -len(old["added_variants"])]
        if previous_labels != row["asset_variants"][: -len(additions)] or not set(old["added_variants"]) <= set(additions):
            raise ValueError("Prior role illustration removed or reassigned")
        row["added_variants"] = old["added_variants"] + sorted(set(additions) - set(old["added_variants"]))
        row["asset_variants"] = previous_labels + row["added_variants"]
    carried = {}
    for entry in manifest["art"]["images"]:
        name = entry["asset_name"]
        obj = official[name]
        if (entry["official_object_name"], entry["official_bundle_md5"], entry["official_bundle_size"]) != (
            obj["objectName"],
            obj["md5"].upper(),
            obj["size"],
        ):
            raise ValueError(f"Prior role object changed: {name}")
        carried[name] = payloads[name], entry
    return carried


def role_files(changes, catalog, sprites, official, originals, previous, mixed):
    carried = _carry_forward(previous, changes, official) if previous else {}
    if carried.keys() & originals.keys():
        raise ValueError("Cannot replace a prior role illustration")
    families, by_wire = _parents(changes)
    revision, roles = _native_roles(catalog, families, by_wire)
    missing = families.keys() - originals.keys() - carried.keys()
    sources = {"native_master": revision, "network_access": "NONE"}
    if previous:
        if not mixed and carried.keys() == families.keys():
            raise ValueError("No new role illustrations since previous batch")
        sources["base_role_art_sha256"] = previous[1].upper()
    if sprites:
        extras = _sprites(sprites, catalog, missing)
        sources["sprites"] = {
            "dataset": formation.SPRITE_DATASET,
            "archive_sha256": formation.SPRITE_ARCHIVE,
            "manifest_sha256": formation.SPRITE_MANIFEST,
        }
    elif missing:
        raise ValueError(f"Missing verified original art: {sorted(missing)[:5]}")
    files, records, owners = {}, [], {}
    for name, wire in sorted(families.items()):
        obj = official[name]
        if (
            obj.get("state") in {"REMOVE", "DELETE"}
            or not isinstance(obj["objectName"], str)
            or not obj["objectName"]
            or type(obj["size"]) is not int
            or obj["size"] <= 0
            or not re.fullmatch("[0-9a-fA-F]{32}", obj["md5"])
        ):
            raise ValueError(f"Missing or inactive official asset: {name}")
        if name in carried:
            data, original = carried[name]
            kind = "WEBP" if original["source"] == "official_raw_art" else "PNG"
        elif name in originals:
            data, original = originals[name]
            kind = "WEBP"
            formation.checked(data, original["sha256"], name)
        else:
            data = extras[name]
            kind = "PNG"
        width, height, mode = _dimensions(data, kind)
        sha = hashlib.sha256(data).hexdigest().upper()
        if owners.setdefault(sha, wire) != wire:
            raise ValueError(f"Identical role bytes across native families: {name}")
        path = name + "." + kind.lower()
        files[path] = data
        records.append(
            {
                "asset_name": name,
                "path": path,
                "width": width,
                "height": height,
                "mode": mode,
                "sha256": sha,
                "source": "official_raw_art" if kind == "WEBP" else formation.SPRITE_DATASET,
                "official_object_name": obj["objectName"],
                "official_bundle_size": obj["size"],
                "official_bundle_md5": obj["md5"].upper(),
            }
        )
    return files, {
        "schema_version": 1,
        "source_domain": DOMAIN,
        "sources": sources,
        "scope": {"business_ids": sorted(r["business_id"] for r in changes), "roles": roles},
        "art": {"root": "art", "images": records, "count": len(records)},
        "validation": {"status": USAGE},
    }


def _read_batch(directory, manifest_sha256):
    directory = Path(directory)
    path = directory / "dataset_manifest.json"
    manifest = json.loads(formation.checked(path.read_bytes(), manifest_sha256, path.name))
    if (
        manifest["schema_version"] != 1
        or manifest["source_domain"] != DOMAIN
        or manifest["validation"]["status"] != USAGE
        or manifest["art"]["root"] != "art"
        or manifest["mapping"]["crosswalk_path"] != "crosswalk.json"
    ):
        raise ValueError("Not a local role-art batch")
    mapping = directory / "crosswalk.json"
    rows = json.loads(formation.checked(mapping.read_bytes(), manifest["mapping"]["crosswalk_sha256"], mapping.name))
    families, _ = _parents(rows)
    ids = [row["business_id"] for row in rows]
    if (
        not families
        or ids != sorted(set(ids))
        or ids != manifest["scope"]["business_ids"]
        or sorted({k.rsplit("-", 1)[1] for k in families}) != manifest["scope"]["roles"]
    ):
        raise ValueError("Inconsistent role-art scope")
    art = directory / "art"
    result = {}
    expected = set()
    for record in manifest["art"]["images"]:
        name = record["asset_name"]
        if name not in families or name in result:
            raise ValueError(f"Unbound or duplicate role illustration: {name}")
        kind = "WEBP" if record["source"] == "official_raw_art" else "PNG"
        if kind == "PNG" and record["source"] != formation.SPRITE_DATASET:
            raise ValueError(f"Unpinned role sprite: {name}")
        filename = name + "." + kind.lower()
        file = art / filename
        if record["path"] != filename or file.is_symlink() or not file.is_file():
            raise ValueError(f"Unexpected role path: {name}")
        data = formation.checked(file.read_bytes(), record["sha256"], name)
        if _dimensions(data, kind) != (record["width"], record["height"], record["mode"]):
            raise ValueError(f"Role metadata changed: {name}")
        result[name] = data
        expected.add(filename)
    if len(result) != manifest["art"]["count"] or result.keys() != families.keys() or {p.name for p in art.iterdir()} != expected:
        raise ValueError("Incomplete or surplus role art")
    return manifest, rows, result


def load_role_art(directory: Path, manifest_sha256: str, classification: dict, bindings: dict) -> dict[str, bytes]:
    """Check the same ordinary/upgraded identities against a consumer's frozen inventory.

    Use the producer's manifest pin, not one calculated from the incoming batch.
    No mutations to the caller's bindings, art dictionary or classifier.
    """
    _, rows, result = _read_batch(directory, manifest_sha256)
    cards = {card["business_id"]: card for card in classification["cards"]}
    if len(cards) != len(classification["cards"]):
        raise ValueError("Duplicate classification ID")
    for row in rows:
        wire, grade = row["internal_id"], row["upgrade_count"]
        card = cards.get(row["business_id"])
        old = set(row["asset_variants"]) - set(row["added_variants"])
        if (
            not card
            or card["internal_id"] != wire
            or card["asset_id"] != row["asset_id"]
            or card["name"] != row["catalog_name"]
            or card["upgraded"] is not bool(grade)
            or card["source"].get("temporary_placeholder") is not None
            or bindings.get((wire, grade)) != (row["asset_id"], True, old)
        ):
            raise ValueError(f"Incompatible role identity: {wire}@{grade}")
    actual = {(r["internal_id"], r["upgrade_count"]) for r in rows}
    if any((wire, 1) in bindings and (wire, 1) not in actual for wire, _ in actual):
        raise ValueError("Incomplete upgraded role bindings")
    return result
