"""Build local tower UI test thumbnails from pinned GKH art, never a player's data.

Use --catalog <catalog.tables> --classification <skill_card_classification.json>
--dataset <dir> ... --output <new card-art dir>. @file takes one argument per line.
Use --verify to compare an existing directory without writing it. The JSON printed
to stdout is for the build review only. These inputs do not grant distribution rights.
"""

import io
import re
import json
import hashlib
import zipfile
import argparse
import tempfile
from pathlib import Path
from collections import Counter

from PIL import Image, features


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
    return json.loads(metadata["snapshot"])["commit"], roles, cards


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


def thumbnail(raw, row):
    with Image.open(io.BytesIO(raw), formats=["WEBP"]) as image:
        if (
            image.size != (row["width"], row["height"])
            or image.width != image.height
            or image.width < 72
            or image.mode != row["mode"]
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


def render(names, art):
    files, originals, aliases = {}, {}, {}
    selected = Counter()
    for name in sorted(names):
        dataset, path, row = art[name]
        raw = checked(path.read_bytes(), row["sha256"], name)
        selected[dataset] += 1
        # Share only verified identical source bytes. Keep each logical name.
        digest = row["sha256"].lower()
        if digest in originals:
            aliases[name] = originals[digest]
        else:
            files[name + ".png"] = thumbnail(raw, row)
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
        staged.rename(output)


def _usage(reports):
    """Summarize pinned declarations for logical names, including aliases. Release approval is separate."""
    selected = [row for row in reports if row["selected_names"] > 0]
    if selected and all(row.get("redistribution") == "PUBLIC_DISPLAY" for row in selected):
        return "PUBLIC_DISPLAY"
    return "LOCAL_VALIDATION_ONLY"


def build(catalog, classification, datasets, output, verify=False):
    if not verify and output.exists():
        raise FileExistsError(f"Use a new directory or --verify: {output}")
    revision, roles, cards = catalog_rows(catalog)
    index = json.loads(classification.read_bytes())
    bindings, art, reports = art_names(index, datasets)
    names = required_names(roles, cards, bindings)
    files, selected, alias_count = render(names, art)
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
    parser.add_argument("--dataset", required=True, action="append", type=Path, help="Repeat for each frozen GKH dataset directory")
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
