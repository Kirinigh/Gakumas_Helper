"""Build lossless recognition inputs and grouped master tables from a verified portable tree."""

import io
import sys
import json
import hashlib
import sqlite3
import zipfile
import argparse
from pathlib import Path
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

HIRO = Path("data/idol_road/rust_gnrpa/df0d2ae9d50f2898c8ef196311a0a6a3b349ae19")
MASTER = "0ba551c6c3f80abbc17ff046393c5a7461cf4167"
IDOLS = HIRO / "resources/game_data/idol_cards"
SUPPORT = HIRO / "assets/pack/support"
BADGE_BLANK = (0.55, 0.4)  # hiro.vision.support_screens, 編成中 on the top-right corner.
ITEMS = HIRO / "assets/pack/icons/pitem"
HUD = Path("data/hif_item_icons")
DRINKS = Path("data/hif_drink_icons")
TABLES = HIRO / "vendor/gakumas-player/data/master"
CATALOG = TABLES / MASTER / "catalog.sqlite"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def decode(data, mode=cv2.IMREAD_UNCHANGED):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), mode)
    check(image is not None, "Invalid icon")
    return image


def stock(source):
    def paths(folder, size, pattern="*.png"):
        files = sorted((source / folder).glob(pattern))
        check(len(files) == size, f"Unreviewed stock count in {folder}")
        return files

    idols = paths(IDOLS, 551)
    support = paths(SUPPORT, 218)
    items = paths(ITEMS, 532)
    common = {p.stem for p in items}
    hud = [p for p in paths(HUD / "official-art", 540, "*.webp") if p.stem in common]
    check(len(hud) == 531, "Keep all extra formation icons")
    drinks = paths(DRINKS, 29)
    mapping = json.loads((source / DRINKS / "manifest.json").read_bytes())["source_files"]
    for file in drinks:
        other = source / ITEMS.parent / "drink" / mapping[file.stem]
        check(other.parent == source / ITEMS.parent / "drink" and file.read_bytes() == other.read_bytes(),
              f"Drink source mismatch for {file.name}")
    return idols, support, items, hud, drinks


def replaced_files(source):
    return {path.relative_to(source) for group in stock(source) for path in group} | {CATALOG}


def idol_features(files, destination):
    counts = []
    for path in files:
        hsv = cv2.cvtColor(decode(path.read_bytes(), cv2.IMREAD_COLOR), cv2.COLOR_BGR2HSV)
        height, width = hsv.shape[:2]
        tiles = []
        for i in range(3):
            for j in range(3):
                tile = hsv[i * height // 3:(i + 1) * height // 3, j * width // 3:(j + 1) * width // 3]
                hist = cv2.calcHist([tile], [0, 1, 2], None, [8] * 3, [0, 180, 0, 256, 0, 256])
                check(hist.max() <= 65535 and hist.sum() == tile.shape[0] * tile.shape[1], "Invalid idol histogram")
                tiles.append(hist.astype(np.uint16))
        counts.append(tiles)
    np.savez_compressed(destination, keys=[p.name for p in files], counts=np.asarray(counts), opencv=cv2.__version__)


def support_features(files, destination, *, base=None):
    """Generate all three views, optionally retaining an already compacted gallery."""
    keys = []
    hiro, masked, qualifier = [], [], []
    if base is not None:
        keys.extend(base.keys)
        check(set(keys) == base.index.keys(), "Incomplete base support artwork")
        for name, target in (("hiro", hiro), ("masked", masked), ("qualifier", qualifier)):
            rows = base.rows(name, blank=BADGE_BLANK if name == "masked" else None)
            target.extend(rows[key] for key in keys)
    for path in files:
        keys.append(path.stem)
        raw = path.read_bytes()
        image = decode(raw)
        height = int(image.shape[0] * .55)
        # The two readers deliberately convert to greyscale in different orders.
        art = image[:height, :, :3]
        scaled = cv2.resize(art, (64, 20), interpolation=cv2.INTER_AREA)
        hiro.append(cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY))
        # Follow Hiro's blank_corner before resampling so border pixels match.
        covered = art.copy()
        covered[:int(height * BADGE_BLANK[1]), int(art.shape[1] * BADGE_BLANK[0]):] = 128
        scaled = cv2.resize(covered, (64, 20), interpolation=cv2.INTER_AREA)
        masked.append(cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY))
        grey = cv2.cvtColor(decode(raw, cv2.IMREAD_COLOR)[:height], cv2.COLOR_BGR2GRAY)
        qualifier.append(cv2.resize(grey, (64, 20), interpolation=cv2.INTER_AREA))
    check(len(keys) == len(set(keys)), "Duplicate support artwork")
    np.savez_compressed(destination, keys=keys, hiro=hiro, masked=masked,
                        badge_blank=BADGE_BLANK, qualifier=qualifier, opencv=cv2.__version__)


def put(archive, key, data, compression=zipfile.ZIP_STORED):
    info = zipfile.ZipInfo(key, (2024, 1, 1, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=compression, compresslevel=9)


def icons(files, destination, *, hud):
    def templates(path):
        source = decode(path.read_bytes())
        check(source.shape[2] == 4, "Expected transparent item art")
        result = {}
        for size in ((44, 52, 66) if hud else (44, 66)):
            image = cv2.resize(source, (size, size), interpolation=cv2.INTER_AREA)
            if hud:
                mask = cv2.erode((image[:, :, 3] > 180).astype(np.uint8), np.ones((3, 3), np.uint8))
            else:
                mask = (image[:, :, 3] > 128).astype(np.uint8)
            image[:, :, 3] = 255 * mask
            data = io.BytesIO()
            # Pixels under the mask contribute to neighbouring high-pass responses.
            Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)).save(data, "WEBP", lossless=True, exact=True, method=5)
            check(np.array_equal(decode(data.getvalue()), image), "WebP altered pixels")
            result[f"{size}/{path.stem}"] = data.getvalue()
        return result

    with zipfile.ZipFile(destination, "x") as archive, ThreadPoolExecutor(max_workers=4) as pool:
        for group in pool.map(templates, files):
            for name, data in group.items():
                put(archive, name, data)
        put(archive, "order.json", json.dumps([p.stem for p in files]).encode())


def catalog(source, destination):
    vendor = source / HIRO / "vendor/gakumas-player"
    sys.path.insert(0, str(vendor))
    try:
        from gakumas_exam import tables
        check(Path(tables.__file__).resolve().is_relative_to(vendor), "Unexpected table codec")
    finally:
        sys.path.pop(0)
    pointer = json.loads((source / TABLES / "current.json").read_bytes())
    database = source / CATALOG
    with database.open("rb") as stream:
        check(pointer["commit"] == MASTER and hashlib.file_digest(stream, "sha256").hexdigest() == pointer["database_sha256"],
              "Master does not match the pinned source")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata ORDER BY rowid"))
        snapshot = json.loads(metadata["snapshot"])
        digests = tables.stored_hashes(db)
        counts = snapshot["table_counts"]
        check(snapshot["commit"] == MASTER and set(digests) == {k for k, n in counts.items() if n}, "Invalid table set")
        with zipfile.ZipFile(destination, "x") as archive:
            put(archive, "stored-metadata.json", json.dumps(metadata, ensure_ascii=False).encode(), zipfile.ZIP_DEFLATED)
            for name, count in counts.items():
                if count:
                    block = b"".join(tables.table_lines(db, name))
                    check(block.count(b"\n") == count and hashlib.sha256(block).hexdigest() == digests[name], name)
                    put(archive, f"tables/{name}.jsonl", block, zipfile.ZIP_DEFLATED)


def build(source, output):
    source, output = source.resolve(), output.resolve()
    check(not output.exists() and not output.is_relative_to(source), "Use a new output directory outside the input")
    check(cv2.__version__ == "5.0.0" and np.__version__ == "2.5.5", "Use the pinned image runtime")
    cv2.setNumThreads(1)
    idols, support, items, hud, _ = stock(source)
    for folder in (IDOLS, SUPPORT, ITEMS, HUD, CATALOG.parent):
        (output / folder).mkdir(parents=True, exist_ok=True)
    idol_features(idols, output / IDOLS / "idol_hist.npz")
    support_features(support, output / SUPPORT / "support_features.npz")
    icons(items, output / ITEMS / "pitem.library", hud=False)
    icons(hud, output / HUD / "hud.library", hud=True)
    catalog(source, output / CATALOG.with_suffix(".tables"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    build(arguments.source, arguments.output)
