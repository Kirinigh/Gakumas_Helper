"""Compare previously verified local inputs for daily tower art collection.

Run on PC deltas even when the tower master or recognition IDs have not
changed. Use the full display source inventory, not just sendable artwork.
This is a read-only discovery aid. It cannot activate a card or approve art.
"""

import re
import sys
import gzip
import json
import argparse
from pathlib import Path

NAME = re.compile(r"img_general_skillcard_[a-z0-9_-]+")


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)


def gallery_names(root):
    direct = {p.stem for p in root.glob("*.png") if p.is_file() and NAME.fullmatch(p.stem) and p.stat().st_size}
    aliases = root / "aliases.json"
    mapping = read_json(aliases) if aliases.exists() else {}
    if not direct or any(not NAME.fullmatch(name) or name in direct or target not in direct for name, target in mapping.items()):
        raise ValueError("Incomplete gallery or invalid one-hop alias")
    return direct | mapping.keys()


def sprites(path):
    files = read_json(path)["files"]
    values = {}
    for key, row in files.items():
        if not key.startswith("skill_cards/"):
            continue
        name = key.removeprefix("skill_cards/").removesuffix(".png")
        if not NAME.fullmatch(name) or key != f"skill_cards/{name}.png" or not row["size"] or not row["md5"]:
            raise ValueError(f"Invalid skill sprite record: {key}")
        values[name] = row["size"], row["md5"].lower()
    if not values:
        raise ValueError("No skill sprites in source manifest")
    return values


def compare(gallery, *, deltas=(), current=None, previous=None):
    if previous and not current:
        raise ValueError("A previous sprite manifest requires a current manifest")
    if not deltas and not current:
        raise ValueError("Provide a PC delta or a sprite manifest")
    present = gallery_names(gallery)
    new = sprites(current) if current else {}
    old = sprites(previous) if previous else {}
    changed = {name for name in old.keys() & new.keys() if old[name] != new[name]}
    seen = set()
    for path in deltas:
        for row in read_json(path)["assetBundleList"]:
            name = row.get("name", "")
            if not name.startswith("img_general_skillcard_"):
                continue
            if not NAME.fullmatch(name):
                raise ValueError(f"Invalid PC skill sprite name: {name}")
            state = row["state"]
            if state in ("ADD", "UPDATE"):
                seen.add(name)
            elif state not in ("DELETE", "REMOVE"):
                raise ValueError(f"Unknown PC delta state: {state}")
    # Old, still-unresolved names must survive a day with no source changes.
    missing = (seen | new.keys()) - present
    return {
        "gallery_names": len(present),
        "sprite_names": len(new) if current else None,
        "pc_changed": sorted(seen),
        "sprite_changed": sorted(changed),
        "missing": sorted(missing),
        "review_existing": sorted((changed | seen) & present),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", required=True, type=Path, help="Verified card-art folder, including aliases")
    parser.add_argument("--pc-delta", action="append", type=Path, default=[], help="Verified PC delta JSON or JSON.gz, repeatable")
    parser.add_argument("--sprites", type=Path, help="Current KAA manifest.json, including role variants and hidden cards")
    parser.add_argument("--previous-sprites", type=Path, help="Previous KAA manifest.json for same-name changes")
    group = parser.add_argument_group("Optional offline recognition reconciliation")
    group.add_argument("--assets", type=Path, help="Approved inline assets root including classification and text")
    group.add_argument("--compact-assets", type=Path, help="Corresponding compact assets root")
    group.add_argument("--previous-assets", type=Path, help="Previous inline or compact assets for row-level deltas")
    group.add_argument("--catalog", type=Path, help="Frozen gakumas-data/json directory")
    group.add_argument("--official", type=Path, help="Verified daily card-master-short and item-identity-short directory")
    group.add_argument("--previous-official", type=Path, help="Previous daily native tables")
    group.add_argument("--lineage", type=Path, help="Existing ordered dataset paths and sha256s, e.g. lineage-ready.json")
    group.add_argument("--dataset", action="append", type=Path, default=[], help="Pinned skill dataset directory, repeatable")
    group.add_argument("--badge-dataset", action="append", type=Path, default=[], help="Verified fixed-icon dataset to replay, repeatable")
    group.add_argument("--plus-csv", type=Path, help="Latest verified second-upgrade CSV")
    group.add_argument("--media", type=Path, help="Existing daily-media.jsonl and optional variants.json directory")
    args = parser.parse_args()
    if args.assets:
        if not (args.catalog and args.official and (args.lineage or args.dataset)):
            parser.error("--assets needs --catalog, --official and --lineage or --dataset")
    elif any((args.compact_assets, args.previous_assets, args.catalog, args.official, args.previous_official,
              args.lineage, args.dataset, args.badge_dataset, args.plus_csv, args.media)):
        parser.error("Recognition inputs require --assets")
    result = compare(args.gallery, deltas=args.pc_delta, current=args.sprites, previous=args.previous_sprites)
    if args.assets:
        # -I does not put the script directory on the import path. Keep the display-only path dependency-free.
        script = Path(__file__).resolve()
        sys.path[:0] = [str(script.parent), str(script.parents[2])]
        from recognition_asset_audit import audit

        events = {}
        for path in args.pc_delta:
            for row in read_json(path)["assetBundleList"]:
                if row["name"].startswith(("img_general_skillcard_", "img_general_pitem_")):
                    events[row["name"]] = row["state"]
        result["recognition"] = audit(args, gallery_names(args.gallery), sprites(args.sprites) if args.sprites else {},
                                      sprites(args.previous_sprites) if args.previous_sprites else {}, events)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
