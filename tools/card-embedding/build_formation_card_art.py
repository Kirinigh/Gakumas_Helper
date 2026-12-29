"""Build tower UI thumbnails from pinned sources, never a player's data.

Use --catalog <catalog.tables> --classification <skill_card_classification.json>
--dataset <dir> ... --output <new card-art dir>. @file takes one argument per line.
For the matching tower master, one extra --dataset may contain the pinned
KAA manifest.json (saved verbatim as dataset_manifest.json) and skill_cards.zip
from https://github.com/kotonebot/kaa-game-data/releases/tag/data-<master>.
Keep every classifier-bound GKH dataset in the arguments. The extra source
appears last in the build report with source_type=formation_display_only.
Use --verify to compare an existing directory without writing it. The JSON printed
to stdout is for the build review only. These inputs do not grant distribution rights.
"""

import io
import re
import json
import time
import hashlib
import zipfile
import argparse
import tempfile
from pathlib import Path
from collections import Counter

from PIL import Image, features

# The project pins the public sprite release to the very same tower master.
# This supplements previews alone. It does not extend the skill classifier.
SPRITE_MASTER = "0ba551c6c3f80abbc17ff046393c5a7461cf4167"
SPRITE_MANIFEST = "21aec019ac0a8518c37baf8d4fcbca41c125ca9d2c8cc554d9dfe62f9e34da53"
SPRITE_ARCHIVE = "b6a4d9d8cae0916e20904c8626864f39e1c3f757a602e6412af1f40271a045d3"
SPRITE_DATASET = "kaa-game-data/skill_cards@" + SPRITE_MASTER


def checked(data: bytes, expected: str, label: str) -> bytes:
    if hashlib.sha256(data).hexdigest() != expected.lower():
        raise ValueError(f"{label}: SHA-256 mismatch")
    return data


def read_table(archive, metadata, name):
    raw = archive.read(f"tables/{name}.jsonl")
    checked(raw, json.loads(metadata["table_sha256"])[name], name)
    rows = []
    for index, line in enumerate(raw.splitlines()):
        key, grade, ordinal, row = json.loads(line)
        if (key, grade, ordinal) != (row["id"], row.get("upgradeCount", -1), index):
            raise ValueError(f"{name}: inconsistent catalog row {index}")
        rows.append(row)
    if not rows or len(rows) != json.loads(metadata["snapshot"])["table_counts"][name]:
        raise ValueError(f"{name}: incomplete catalog")
    return rows


def catalog_rows(path: Path):
    with zipfile.ZipFile(path) as archive:
        metadata = dict(json.loads(archive.read("stored-metadata.json")))
        towers = read_table(archive, metadata, "Tower")
        cards = read_table(archive, metadata, "ProduceCard")
    # FormationWindow gets its suffix from tower_id, not from the character table.
    for tower in towers:
        role = tower["characterId"]
        if not re.fullmatch("[a-z0-9_]+", role) or tower["id"].split("-")[-1] != role:
            raise ValueError(f"Invalid tower character: {tower['id']}")
    roles = sorted({row["characterId"] for row in towers})
    if len({(row["id"], row["upgradeCount"]) for row in cards}) != len(cards):
        raise ValueError("Duplicate card ID and upgrade count")
    return json.loads(metadata["snapshot"]), roles, cards


def art_names(classification, datasets):
    """Follow the classifier's ordered, frozen dataset manifests. Never read icons/."""
    sources = classification["sources"]["datasets"]
    pins = {row["dataset_id"]: row["manifest_sha256"] for row in sources}
    catalog = {row["business_id"]: row for row in classification["cards"]}
    if not pins or len(pins) != len(sources) or len(catalog) != len(classification["cards"]):
        raise ValueError("Empty dataset list or duplicate dataset/business ID")
    roots = {}
    for root in datasets:
        raw = (root / "dataset_manifest.json").read_bytes()
        manifest = json.loads(raw)
        dataset = manifest["dataset_id"]
        if dataset not in pins or dataset in roots:
            raise ValueError(f"Unexpected or duplicate dataset: {dataset}")
        checked(raw, pins[dataset], dataset)
        roots[dataset] = (root, manifest)
    if set(roots) != set(pins):
        raise ValueError(f"Missing datasets: {sorted(pins.keys() - roots.keys())}")

    bindings = {}
    art = {}
    reports = []
    for dataset in pins:
        root, manifest = roots[dataset]
        if manifest["validation"]["status"] != "CLEAR" or manifest["art"]["root"] != "art":
            raise ValueError(f"Invalid art dataset: {dataset}")
        mapping = checked((root / "crosswalk.json").read_bytes(), manifest["mapping"]["crosswalk_sha256"], dataset + "/crosswalk")
        variants = set()
        for row in json.loads(mapping):
            business_id = row["business_id"]
            entry = catalog[business_id]
            grade = row["upgrade_count"]
            key = row["internal_id"], grade
            asset = row["asset_id"]
            if type(grade) is not int or type(entry["upgraded"]) is not bool:
                raise ValueError(f"{dataset}: invalid upgrade for {business_id}")
            if not key[0] or key in bindings or (*key, asset) != (entry["internal_id"], int(entry["upgraded"]), entry["asset_id"]):
                raise ValueError(f"{dataset}: conflicting card identity {business_id}")
            if not re.fullmatch("img_general_skillcard_[a-z0-9_-]+", asset) or type(row["is_character_asset"]) is not bool:
                raise ValueError(f"{dataset}: invalid asset for {key}")
            names = set(row["asset_variants"])
            if row["is_character_asset"]:
                if not names or any(not re.fullmatch(re.escape(asset) + "-[a-z0-9_]+", n) for n in names):
                    raise ValueError(f"{dataset}: invalid character asset for {key}")
            elif names != {asset}:
                raise ValueError(f"{dataset}: invalid shared asset for {key}")
            variants.update(names)
            bindings[key] = (asset, row["is_character_asset"], names)

        images = manifest["art"]["images"]
        if len(images) != manifest["art"]["count"] or len(images) != len(variants) or {r["asset_name"] for r in images} != variants:
            raise ValueError(f"{dataset}: art inventory disagrees with crosswalk")
        for row in images:
            name = row["asset_name"]
            if name in art or row["path"] != name + ".webp":
                raise ValueError(f"{dataset}: duplicate or invalid art path for {name}")
            art[name] = (dataset, root / "art" / row["path"], row)

        provenance = manifest.get("sources")
        server = provenance.get("official_asset_server") if isinstance(provenance, dict) else None
        reports.append(
            {
                "dataset": dataset,
                "manifest_sha256": pins[dataset],
                "art_names": len(images),
                "redistribution": server.get("redistribution") if isinstance(server, dict) else None,
            }
        )
    return bindings, art, reports


def required_names(roles, cards, bindings):
    """Higher upgrades may reuse an illustration only for the same card and asset."""
    names = set()
    for row in cards:
        card, grade = row["id"], row["upgradeCount"]
        if type(grade) is not int or grade < 0 or type(row["isCharacterAsset"]) is not bool:
            raise ValueError(f"Invalid definition: {card}, {grade}")
        # The GKH crosswalk has ordinary and enhanced records. The tower grade
        # itself stays in the master, only the illustration may be shared.
        binding = bindings.get((card, min(grade, 1)))
        if binding is None or binding[:2] != (row["assetId"], row["isCharacterAsset"]):
            raise ValueError(f"Unbound card or changed art: {card}, {grade}, {row['assetId']}")
        asset, character, variants = binding
        required = {f"{asset}-{role}" for role in roles} if character else {asset}
        if not required <= variants:
            raise ValueError(f"{card}, {grade}: missing variants {sorted(required - variants)}")
        names.update(required)
    return names


def _display_bindings(roles, cards, bindings, art):
    """Extend the display lookup only for the new tower and master-only refinements."""
    display = bindings.copy()
    missing = set()
    refinements = {}
    for row in cards:
        card, grade, asset = row["id"], row["upgradeCount"], row["assetId"]
        if type(grade) is not int or grade < 0:
            raise ValueError(f"Invalid display grade: {card}, {grade}")
        key = card, min(grade, 1)
        bound = bindings.get(key)
        if bound is None:
            if not (
                row.get("libraryHidden") is True
                and row.get("isRefine") is True
                and row["isCharacterAsset"] is False
                and grade in (0, 1)
                and re.fullmatch(r"p_card-01-ref-[123]_[0-9]{3}", card)
                and asset == "img_general_skillcard_" + card.removeprefix("p_card-01-")
                and asset not in art
                and (card, 0) not in bindings
                and (card, 1) not in bindings
            ):
                raise ValueError(f"Unbound card cannot use display sprites: {card}, {grade}")
            display[key] = (asset, False, {asset})
            refinements.setdefault(asset, set()).add(grade)
            missing.add(asset)
        elif bound[1] and "hkne" in roles:
            variant = asset + "-hkne"
            if variant not in bound[2]:
                if variant in art:
                    raise ValueError(f"Conflicting GKH variant: {variant}")
                display[key] = (bound[0], True, bound[2] | {variant})
                missing.add(variant)
    # This reuses the ordinary ID, grade, asset and suffix checks for every
    # definition. No missing primary source may be borrowed from the archive.
    names = required_names(roles, cards, display)
    if missing != names - art.keys() or not missing:
        raise ValueError("Unexpected display-only coverage")
    if any(grades != {0, 1} for grades in refinements.values()):
        raise ValueError("Incomplete hidden refinement pair")
    return names, missing, set(refinements)


def _read_sprites(root, revision, names, missing):
    if revision != SPRITE_MASTER:
        raise ValueError("Display sprite release does not match this catalog")
    manifest_path = root / "dataset_manifest.json"
    archive_path = root / "skill_cards.zip"
    if manifest_path.is_symlink() or archive_path.is_symlink():
        raise ValueError("Unexpected display sprite link")
    meta = json.loads(checked(manifest_path.read_bytes(), SPRITE_MANIFEST, "display sprite manifest"))
    required = {name + ".png" for name in names}
    members = {key.removeprefix("skill_cards/"): value for key, value in meta["files"].items() if key.startswith("skill_cards/")}
    if meta["version"] != revision or members.keys() != required:
        raise ValueError("Display sprite manifest differs from full tower inventory")
    extra = {}
    with archive_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SPRITE_ARCHIVE.lower():
            raise ValueError("Display sprite archive SHA-256 mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            files = archive.namelist()
            if len(files) != len(required) or set(files) != required:
                raise ValueError("Unexpected display sprite file list")
            for name in sorted(missing):
                path = name + ".png"
                data = archive.read(path)
                row = members[path]
                if len(data) != row["size"] or hashlib.md5(data, usedforsecurity=False).hexdigest() != row["md5"]:
                    raise ValueError(f"Display sprite differs from manifest: {name}")
                extra[name] = data
    return extra


def thumbnail(raw, row, *, sprite=False):
    modes = ("RGBA", "RGB") if sprite else (row["mode"],)
    with Image.open(io.BytesIO(raw), formats=["PNG" if sprite else "WEBP"]) as image:
        if (
            image.size != (row["width"], row["height"])
            or image.width != image.height
            or image.width < 72
            or image.mode not in modes
            or image.is_animated
        ):
            raise ValueError(f"Invalid illustration: {row['asset_name']}")
        small = image.convert("RGBA").resize((72, 72), Image.Resampling.BOX)
    if not small.getchannel("A").getbbox():
        raise ValueError(f"Transparent illustration: {row['asset_name']}")
    small.info.clear()
    png = io.BytesIO()
    small.save(png, format="PNG", compress_level=9)
    return png.getvalue()


def render(names, art, sprites=None):
    files, originals, aliases = {}, {}, {}
    sprites = sprites or {}
    selected = Counter()
    for name in sorted(names):
        if name in sprites:
            if name in art:
                raise ValueError(f"Cannot replace a primary GKH illustration: {name}")
            dataset, raw = SPRITE_DATASET, sprites[name]
            row = {"width": 256, "height": 256, "asset_name": name}
            digest = hashlib.sha256(raw).hexdigest()
        else:
            dataset, path, row = art[name]
            raw = checked(path.read_bytes(), row["sha256"], name)
            digest = row["sha256"].lower()
        selected[dataset] += 1
        # Share only verified identical source bytes. Keep each logical name.
        if digest in originals:
            aliases[name] = originals[digest]
        else:
            files[name + ".png"] = thumbnail(raw, row, sprite=name in sprites)
            originals[digest] = name
    if aliases:
        files["aliases.json"] = (json.dumps(aliases, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return files, selected, len(aliases)


def deliver(files, output: Path, verify: bool):
    if verify:
        entries = {p.name: p for p in output.iterdir()}
        if entries.keys() != files.keys():
            raise ValueError(f"Wrong files: {sorted(entries.keys() ^ files.keys())[:10]}")
        for name, data in files.items():
            path = entries[name]
            if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                raise ValueError(f"Unexpected content: {name}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "card-art"
        staged.mkdir()
        for name, data in files.items():
            (staged / name).write_bytes(data)
        # Match the offline badge builder's bounded Windows retry. Keep this
        # Pillow-only tool independent of the recognition runtime and OpenCV.
        for attempt in range(3):
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            try:
                staged.rename(output)
                return
            except PermissionError as error:
                if (getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 2
                        or not staged.is_dir() or output.exists()):
                    raise
                time.sleep(0.1 * (attempt + 1))


def _usage(reports):
    """Summarize pinned declarations for logical names, including aliases. Release approval is separate."""
    selected = [row for row in reports if row["selected_names"] > 0]
    if selected and all(row.get("redistribution") == "PUBLIC_DISPLAY" for row in selected):
        return "PUBLIC_DISPLAY"
    return "LOCAL_VALIDATION_ONLY"


def build(catalog, classification, datasets, output, verify=False):
    if not verify and output.exists():
        raise FileExistsError(f"Use a new directory or --verify: {output}")
    snapshot, roles, cards = catalog_rows(catalog)
    revision = snapshot["commit"]
    index = json.loads(classification.read_bytes())
    primary, supplements = [], []
    for root in datasets:
        if (root / "skill_cards.zip").is_file() and "dataset_id" not in json.loads((root / "dataset_manifest.json").read_bytes()):
            supplements.append(root)
        else:
            primary.append(root)
    if len(supplements) > 1:
        raise ValueError("Duplicate display sprite archive")
    bindings, art, reports = art_names(index, primary)
    sprites = {}
    if supplements:
        # The frozen display archive describes only the original tower snapshot.
        # Appended arena cards must resolve through the same primary art as recognition.
        original = len(cards) - snapshot.get("arena_additions", {}).get("ProduceCard", 0)
        if not 0 < original <= len(cards):
            raise ValueError("Invalid original tower inventory")
        archive_names, missing, refinements = _display_bindings(roles, cards[:original], bindings, art)
        names = archive_names | required_names(roles, cards[original:], bindings)
        sprites = _read_sprites(supplements[0], revision, archive_names, missing)
        # Report the separate, unapproved display source last. It must never
        # acquire classifier trust or inherit an older gallery's approval.
        reports.append(
            {
                "dataset": SPRITE_DATASET,
                "source_type": "formation_display_only",
                "manifest_sha256": SPRITE_MANIFEST,
                "archive_sha256": SPRITE_ARCHIVE,
                "art_names": len(archive_names),
                "role_variants": len(sprites) - len(refinements),
                "hidden_refinements": len(refinements),
                "redistribution": None,
            }
        )
    else:
        names = required_names(roles, cards, bindings)
    files, selected, alias_count = render(names, art, sprites)
    for report in reports:
        report["selected_names"] = selected[report["dataset"]]
    result = {
        "usage": _usage(reports),
        "action": "verify" if verify else "build",
        "catalog": revision,
        "classification": index["revision"],
        "roles": roles,
        "definitions": len(cards),
        "grade_counts": dict(Counter(r["upgradeCount"] for r in cards)),
        "positions": len(roles) * len(cards),
        "names": len(names),
        "png": len(names) - alias_count,
        "aliases": alias_count,
        "bytes": sum(map(len, files.values())),
        "encoder": {"pillow": Image.__version__, "webp": features.version("webp"), "zlib": features.version("zlib")},
        "datasets": reports,
    }
    deliver(files, output, verify)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@", allow_abbrev=False)
    parser.add_argument("--catalog", required=True, type=Path, help="Tower runtime's packed catalog.tables")
    parser.add_argument("--classification", required=True, type=Path, help="GKH skill_card_classification.json")
    parser.add_argument(
        "--dataset",
        required=True,
        action="append",
        type=Path,
        help="Repeat for all GKH datasets and the optional pinned display archive directory",
    )
    parser.add_argument("--output", required=True, type=Path, help="Isolated data/idol_road/card-art directory")
    parser.add_argument("--verify", action="store_true", help="Recompute and compare all file names and bytes without writing")
    args = parser.parse_args()
    try:
        result = build(args.catalog, args.classification, args.dataset, args.output, args.verify)
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
