"""Find support landscapes in verified PC inputs and optionally cache official bundles.

Use the complete SupportCard table and original PC delta files, not the skill/P-item
summary. A cached object is not an enabled reference. Decode and verify the native
bindings separately before building the compact support gallery.
"""

import re
import gzip
import json
import hashlib
import argparse
import tempfile
import http.client
import urllib.request
from pathlib import Path

import yaml

URL = "https://object.asset.game-gakuen-idolmaster.jp/{o}"
LANDSCAPE = re.compile(r"img_general_(csprt-\d+-\d+)_thumb-landscape")


def read(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Unexpected redirect from official asset service")


def download(url, size):
    with urllib.request.build_opener(NoRedirect).open(url, timeout=30) as response:
        if response.status != 200 or response.geturl() != url:
            raise ValueError("Unexpected asset response")
        return response.read(size + 1)


def acquire(row, cache, fetch):
    name, size, md5 = row["objectName"], row["size"], row["md5"]
    if (
        not re.fullmatch("[A-Za-z0-9]+", name)
        or type(size) is not int
        or size <= 0
        or not re.fullmatch("[0-9a-fA-F]{32}", md5)
        or row["uploadVersionId"] != 705100
    ):
        raise ValueError("Invalid PC support object")
    url = URL.format(o=name)
    path = cache / (name + ".unity3d")
    if path.is_symlink():
        raise ValueError("Unexpected link in bundle cache")
    exists = path.is_file()
    if not exists and not fetch:
        return {"status": "pending", "url": url}
    data = path.read_bytes() if exists else download(url, size)
    if len(data) != size or hashlib.md5(data, usedforsecurity=False).hexdigest() != md5.lower():
        raise ValueError("Bundle size or MD5 mismatch")
    if not exists:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(data)
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
            staged.rename(path)
    return {"status": "cached" if exists else "downloaded", "url": url, "path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def inspect(master, index, deltas, cache, *, fetch=False):
    cards = yaml.load(read(master), Loader=yaml.CSafeLoader if hasattr(yaml, "CSafeLoader") else yaml.SafeLoader)
    stock = json.loads(read(index))
    if not cards or not isinstance(cards, list) or not isinstance(stock, dict):
        raise ValueError("Expected SupportCard rows and a gallery index")
    targets = {}
    for row in cards:
        name = "img_general_" + row["assetId"] + "_thumb-landscape"
        if not LANDSCAPE.fullmatch(name) or name in targets or not row.get("id"):
            raise ValueError(f"Invalid or duplicate support art: {name}")
        targets[name] = row
    if len({r["id"] for r in cards}) != len(cards):
        raise ValueError("Duplicate support ID")
    events = {}
    for file in deltas:
        doc = json.loads(read(file))
        if doc["urlFormat"] != URL:
            raise ValueError("Unexpected PC asset host")
        version = doc["revision"]
        end = version[0] if isinstance(version, list) else version
        if type(end) is not int:
            raise ValueError("Invalid PC revision")
        for obj in doc["assetBundleList"]:
            name = obj["name"]
            if LANDSCAPE.fullmatch(name):
                events.setdefault(name, []).append((end, obj))
    rows = []
    for name in sorted(targets.keys() | events.keys() | stock.keys()):
        card = targets.get(name)
        existing = stock.get(name)
        history = events.get(name, [])
        if history:
            version = max(rev for rev, _ in history)
            latest = [r for rev, r in history if rev == version]
            obj = latest[0]
        record = {"name": name, "id": card["id"] if card else None}
        if card and card["id"] != "s_card-" + card["assetId"].removeprefix("csprt-"):
            record["status"] = "identity_conflict"
        elif existing is not None and (not card or any(card[k] != existing.get(k) for k in ("id", "name", "type", "rarity"))):
            record["status"] = "identity_conflict"
        elif not history:
            if existing:
                continue
            record["status"] = "missing_object"
        else:
            record.update(revision=version, object=obj)
            if any(
                (r.get("objectName"), r.get("size"), r.get("md5"), r.get("state") in ("ADD", "UPDATE"))
                != (obj.get("objectName"), obj.get("size"), obj.get("md5"), obj.get("state") in ("ADD", "UPDATE"))
                for r in latest
            ):
                record["status"] = "object_conflict"
            elif obj.get("state") in ("REMOVE", "DELETE"):
                record["status"] = "withdrawn"
            elif obj.get("state") not in ("ADD", "UPDATE"):
                record["status"] = "unknown_state"
            elif existing and not any(r.get("state") == "UPDATE" or r.get("md5") != obj.get("md5") for _, r in history):
                continue
            else:
                record["reason"] = "changed" if existing else "missing" if card else "awaiting_master"
                try:
                    record.update(acquire(obj, cache, fetch))
                except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
                    record.update(status="failed", error=str(exc))
        rows.append(record)
    return {"master": len(cards), "indexed": len(stock), "review": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("master", "index", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pc-delta", type=Path, action="append", default=[])
    parser.add_argument("--download", action="store_true", help="Cache only verified official PC landscape bundles")
    args = parser.parse_args()
    print(json.dumps(inspect(args.master, args.index, args.pc_delta, args.cache, fetch=args.download), ensure_ascii=False, indent=2))
