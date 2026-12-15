"""Offline compatibility checks for compact client resources."""

import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.deployment import privacy_gate
from agent.live_decision import item_hud, drink_icons, hiro_runtime, packed_master
from agent.route.qualifier_support import SupportGallery
from tools.deployment.compact_runtime import icons, support_features


def art():
    image = np.random.default_rng(12).integers(0, 256, (103, 131, 4), np.uint8)
    image[8:-9, 9:-10, 3] = 255
    return image


def test_support_qualification_keeps_index_order(tmp_path):
    index = {}
    for key in ("zz", "aa"):
        index[key] = {"id": f"s_card-{key}", "type": "SupportCardType_Vocal", "name": key}
        (tmp_path / f"{key}.png").write_bytes(cv2.imencode(".png", art())[1].tobytes())
    (tmp_path / "index.json").write_text(json.dumps(index))
    full = SupportGallery(tmp_path)
    files = sorted(tmp_path.glob("*.png"))
    support_features(files, tmp_path / "support_features.npz")
    for path in files:
        path.unlink()
    compact = SupportGallery(tmp_path)
    assert compact.cards == full.cards
    assert compact.matrix.tobytes() == full.matrix.tobytes()


def test_hud_masks_match_after_compaction(tmp_path):
    folder = tmp_path / "official-art"
    folder.mkdir()
    mapping = []
    for key in ("a", "b", "c"):
        (folder / f"{key}.webp").write_bytes(cv2.imencode(".webp", art(), [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes())
        mapping.append({"asset_name": key, "business_id": str(len(mapping))})
    (tmp_path / "crosswalk.json").write_text(json.dumps(mapping))
    sizes = (44, 52, 66)
    before, ids = item_hud.load_hud_references(tmp_path, frozenset(), sizes)
    files = [folder / "a.webp", folder / "c.webp"]
    icons(files, tmp_path / "hud.library", hud=True)
    for path in files:
        path.unlink()
    item_hud.load_hud_references.cache_clear()
    after, other = item_hud.load_hud_references(tmp_path, frozenset(), sizes)
    assert ids == other
    for size in sizes:
        for old, new in zip(before[size], after[size], strict=True):
            assert old[0] == new[0]
            assert old[1].tobytes() == new[1].tobytes()
            assert old[2].tobytes() == new[2].tobytes()


def test_shared_drinks_only_in_the_stock_directory(tmp_path, monkeypatch):
    root = tmp_path / "data/idol_road/rust_gnrpa/revision"
    monkeypatch.setattr(hiro_runtime, "hiro_runtime_root", lambda: root)
    stock = root / "assets/pack/icons/drink"
    stock.mkdir(parents=True)
    folder = tmp_path / "data/hif_drink_icons"
    folder.mkdir()
    names = {"1": "b.png", "2": "a.png"}
    for key, name in names.items():
        (stock / name).write_bytes(cv2.imencode(".png", art())[1].tobytes())
    manifest = {"schema": 1, "source": "sample", "ids": list(names), "source_files": names}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    assert drink_icons.load_default_drink_icons(folder, tuple(names))._ids == list(names)
    custom = tmp_path / "custom"
    shutil.copytree(folder, custom)
    with pytest.raises(ValueError):
        drink_icons.load_default_drink_icons(custom, tuple(names))
    for key, name in names.items():
        shutil.copyfile(stock / name, custom / f"{key}.png")
    assert drink_icons.load_default_drink_icons(custom, tuple(names))._ids == list(names)


def test_failed_materialization_preserves_existing_bytes(tmp_path):
    path = tmp_path / "catalog.sqlite"
    path.write_bytes(b"old")
    with pytest.raises(ValueError):
        packed_master._publish(path, lambda p: p.write_bytes(b"bad"), lambda p: p.read_bytes() == b"valid")
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
    assert packed_master.master_directory(tmp_path, "a" * 40) == Path(tmp_path, "vendor/gakumas-player/data/master")
    with pytest.raises(ValueError):
        packed_master.master_directory(tmp_path, "../other")


@pytest.mark.parametrize("name", ("catalog.tables", "hud.library", "pitem.library"))
def test_compact_archive_privacy(tmp_path, name):
    def scan(path):
        privacy_gate._scan_archive(
            path, Path(path.name), (b"private-marker",),
            scan_personal_text=True, allowed_emails=(), allow_embedded_container=False,
        )

    archive = tmp_path / name
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as data:
        data.writestr("tables/index.jsonl", '{"id":1}')
    scan(archive)
    unknown = tmp_path / "other.library"
    shutil.copyfile(archive, unknown)
    with pytest.raises(privacy_gate.PrivacyGateError, match="unsupported suffix"):
        scan(unknown)
    with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_DEFLATED) as data:
        data.writestr("nested/body.jsonl", '{"label":"private-marker"}')
    with pytest.raises(privacy_gate.PrivacyGateError, match="private|machine"):
        scan(archive)
    archive.write_bytes(b"invalid")
    with pytest.raises(privacy_gate.PrivacyGateError, match="invalid nested archive"):
        scan(archive)
