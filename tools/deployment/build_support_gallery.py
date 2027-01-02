"""Build a local support-gallery overlay from the mounted compact bank and verified PC art.

Run build_support_gallery.py <directory containing source.json and originals/> <new output>.
Pass --verify to compare a previous result without writing. The three replacement
files are relative to the same pinned Hiro runtime. No installation or release.
"""
from __future__ import annotations

import io
import sys
import json
import argparse
import tempfile
from hashlib import sha256
from pathlib import Path

from PIL import Image

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.production.paths import MASTER_REVISION as HIRO_MASTER_REVISION
from agent.production.paths import REFERENCE_REVISION as HIRO_REVISION
from agent.production.paths import root as rule_root
from agent.production.vision import support_bank
from tools.deployment.compact_runtime import check, support_features
from agent.live_decision.live_core.master import read_master_tables
from tools.task275.live_core_gallery_audit import support_coverage

SUPPORT = Path("assets/pack/support")
INDEX = SUPPORT / "index.json"
FEATURES = SUPPORT / "support_features.npz"
MANIFEST = Path("runtime-manifest.json")
TABLES = f"vendor/gakumas-player/data/master/{HIRO_MASTER_REVISION}/catalog.tables"
TABLE_NAMES = ("SupportCard", "SupportCardLevelLimit", "ProduceItem", "ProduceEventSupportCard")
_FIELDS = ("id", "name", "type", "rarity")
_NATIVE = (*_FIELDS, "assetId", "planType", "supportCardLevelLimitId", "characterIds")


def _original(source, record, row, data):
    """Bind one landscape thumbnail to the native support, rank caps and events."""
    sid = row["id"]
    label = f"img_general_{row['assetId']}_thumb-landscape"
    expected = {key: row[key] for key in _FIELDS}
    check(record["index"] == expected and record["native"] == {key: row[key] for key in _NATIVE}
          and record["asset_id"] == row["assetId"] and record["name"] == row["name"],
          f"Support identity mismatch: {sid}")
    caps = sorted(r["levelLimit"] for r in data["SupportCardLevelLimit"]
                  if r["id"] == row["supportCardLevelLimitId"])
    check(record["levels"] == caps and len(caps) == 5, f"Support level limits mismatch: {sid}")
    items = [r for r in data["ProduceItem"] if r.get("originSupportCardId") == sid]
    item = record["native_item"]
    check(len(items) == 1 and item["originSupportCardId"] == sid and item["id"] == items[0]["id"]
          and all(items[0][key] == value for key, value in item.items()), f"Support item mismatch: {sid}")
    events = [r for r in data["ProduceEventSupportCard"] if r["supportCardId"] == sid]
    check(record["events"] == events, f"Support event mismatch: {sid}")
    relative = f"originals/{label}.png"
    check(record["texture_name"] == record["official_object"]["name"] == label and record["image"] == relative,
          f"Wrong support texture: {sid}")
    file = source / relative
    check(not file.is_symlink() and file.is_file(), f"Missing support art: {sid}")
    payload = file.read_bytes()
    check(sha256(payload).hexdigest() == record["sha256"], f"Support image changed: {sid}")
    with Image.open(io.BytesIO(payload), formats=["PNG"]) as image:
        check(image.mode == "RGBA" and list(image.size) == record["size"] == [256, 128]
              and not image.is_animated and sha256(image.tobytes()).hexdigest() == record["rgba_sha256"],
              f"Invalid support landscape: {sid}")
    return file, expected


def _payloads(runtime, source, data):
    manifest = json.loads((runtime / MANIFEST).read_bytes())
    pins = manifest["source_revisions"]
    check(pins["hiro"] == HIRO_REVISION and pins["master"] == HIRO_MASTER_REVISION, "Mismatched runtime")
    for file in (INDEX, FEATURES, Path(TABLES)):
        check(sha256((runtime / file).read_bytes()).hexdigest() == manifest["files"][file.as_posix()],
              f"Changed base support input: {file.name}")
    doc = json.loads((source / "source.json").read_bytes())
    check(doc["source"] == "OFFICIAL_PC_SUPPORT_THUMB_LANDSCAPE" and doc["usage"] == "LOCAL_VALIDATION_ONLY"
          and doc["master"] == HIRO_MASTER_REVISION and doc["mounted_table_sha256"] == manifest["files"][TABLES],
          "Wrong support source or mounted master")
    base = support_bank.load(runtime / SUPPORT)
    check(not any((runtime / SUPPORT).glob("*.png")), "Expected a compact support bank")
    cards = data["SupportCard"]
    before = support_coverage(runtime / SUPPORT, cards, data["SupportCardLevelLimit"])
    check(before["bound"] == len(base.index) == doc["stock"] and len(cards) == doc["expected"]
          and not before["invalid_limits"], "Incomplete or inconsistent base support bank")
    missing = set(before["missing_ids"])
    inputs = {record["id"]: record for record in doc["records"]}
    check(missing and missing == inputs.keys() and len(inputs) == len(doc["records"]),
          "Support update must cover the missing IDs exactly once")
    index = dict(base.index)
    files = []
    for row in cards:
        if row["id"] in inputs:
            path, entry = _original(source, inputs[row["id"]], row, data)
            files.append(path)
            index[path.stem] = entry
    check({f.name for f in files} == {f.name for f in (source / "originals").iterdir()},
          "Unexpected support input files")
    # Retain the original index order and line endings when adding the new rows.
    original = (runtime / INDEX).read_bytes()
    newline = "\r\n" if b"\r\n" in original else "\n"
    text = json.dumps(index, ensure_ascii=False, indent=1).replace("\n", newline)
    if original.endswith(b"\n"):
        text += newline
    with io.BytesIO() as stream:
        support_features(files, stream, base=base)
        updates = {FEATURES: stream.getvalue(), INDEX: text.encode()}
    for name, payload in updates.items():
        manifest["files"][name.as_posix()] = sha256(payload).hexdigest()
    updates[MANIFEST] = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    return updates, sorted(missing)


def build(source, output, *, verify=False):
    runtime = rule_root()
    data = read_master_tables(*TABLE_NAMES)
    updates, added = _payloads(runtime, source, data)

    def validate(folder):
        # Loose images override the compact rows in both live readers.
        check(not any((folder / SUPPORT).glob("*.png")), "Loose support art would override the result")
        report = support_coverage(folder / SUPPORT, data["SupportCard"], data["SupportCardLevelLimit"])
        check(report["bound"] == report["index"] == report["master"], "Incomplete support result")
        return {"usage": "LOCAL_VALIDATION_ONLY", "added": added, "coverage": report}

    if verify:
        for name, payload in updates.items():
            check((output / name).read_bytes() == payload, f"Mismatch in {name}")
        return validate(output)
    check(not output.exists() and not output.is_symlink(), "Use a new support output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "overlay"
        (stage / SUPPORT).mkdir(parents=True)
        for name, payload in updates.items():
            (stage / name).write_bytes(payload)
        result = validate(stage)
        stage.rename(output)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, verify=args.verify), ensure_ascii=False, indent=2))
