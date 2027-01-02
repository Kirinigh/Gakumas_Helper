"""Offline compatibility checks for compact client resources."""

import json
import shutil
import zipfile
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.production import paths as resource_paths
from tools.deployment import privacy_gate
from tools.deployment import hiro_master_build_input as master
from tools.deployment import hiro_cultivation_build_input as cultivation
from agent.live_decision import item_hud, drink_icons, packed_master
from agent.route.qualifier_support import SupportGallery
from tools.deployment.compact_runtime import icons, support_features


def art():
    image = np.random.default_rng(12).integers(0, 256, (103, 131, 4), np.uint8)
    image[8:-9, 9:-10, 3] = 255
    return image


def test_packaged_native_export_includes_the_same_random_pools_as_hiro(tmp_path):
    revision = resource_paths.MASTER_REVISION
    name = f'native-master/{resource_paths.NATIVE_MASTER}'
    assert name in master.master_paths(revision)
    assert f'native-master/master-{revision}.json' not in master.master_paths(revision)
    # A cached export from a previous Hiro can have the same master revision.
    for path in (master.MASTER_ROOT / 'current.json', master.MASTER_ROOT / revision / 'manifest.json', name):
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(dict(commit=revision, database=f'{revision}/catalog.sqlite',
                                        tables={'ProduceCard': [{}]}, rules={})), encoding='utf-8')
    with pytest.raises(master.BuildError, match='tables and rules'):
        master._check_master_pair(tmp_path, revision, {})


def test_fixed_native_export_matches_the_upstream_cache_name_and_rows():
    runtime = resource_paths.root()
    if not runtime.is_dir():
        pytest.skip('requires the pinned Hiro runtime')
    resource_paths.prepare_rules()
    from gakumas_exam import native

    filename = f'master-{resource_paths.MASTER_REVISION}-{native.EXPORT}.json'
    assert filename == resource_paths.NATIVE_MASTER
    path = runtime / 'native-master' / filename
    assert path.is_file()
    from agent.production.search import exam_env
    catalog = exam_env._master()
    assert Path(native.master_path(catalog)) == path
    tables = json.loads(path.read_bytes())['tables']
    assert tables['ProduceCardPool'] == list(catalog.table('ProduceCardPool'))
    assert {s['produceCardPoolId'] for s in tables['ProduceCardSearch'] if s.get('produceCardPoolId')} <= {
        pool['id'] for pool in tables['ProduceCardPool']}
    assert all(s['fixMoveCardDeckRandomPositionEnable'] for s in tables['ExamSetting'])


def test_hiro_schedule_compares_the_declared_tables_with_the_packaged_master(tmp_path):
    revision = 'c' * 40
    manifest = {"source_revisions": {"master": revision}}
    calendar, wiki, drinks = cultivation.HIF_RUNTIME_DATA
    files = {wiki: b"[]\n", drinks: b'{"by_class":{"item":1}}'}
    schedule = {"master_commit": "a" * 40, "provenance": {"calendar_source_sha256": sha256(files[wiki]).hexdigest()}}
    files[calendar] = json.dumps(schedule).encode()
    with pytest.raises(cultivation.HiroCultivationBuildError, match="different packaged master"):
        cultivation._validate_pair(files, manifest, tmp_path)
    tables = {"Produce": b"lesson\n", "ProduceSetting": b"options\n", "ProduceStepOpenLesson": b"rewards\n"}
    folder = tmp_path / "vendor/gakumas-player/data/master" / revision
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "catalog.tables", "w") as archive:
        for table, content in tables.items():
            archive.writestr(f"tables/{table}.jsonl", content)
    schedule["master_tables"] = {name: sha256(data).hexdigest() for name, data in tables.items()}
    files[calendar] = json.dumps(schedule).encode()
    cultivation._validate_pair(files, manifest, tmp_path)
    schedule["master_commit"] = revision
    schedule["master_tables"]["ProduceStepOpenLesson"] = sha256(b"changed reward").hexdigest()
    files[calendar] = json.dumps(schedule).encode()
    with pytest.raises(cultivation.HiroCultivationBuildError, match="master tables do not match"):
        cultivation._validate_pair(files, manifest, tmp_path)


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


def test_support_badge_is_masked_at_source_resolution(tmp_path):
    original = art()
    source = tmp_path / "support.png"
    source.write_bytes(cv2.imencode(".png", original)[1].tobytes())
    destination = tmp_path / "support_features.npz"
    support_features([source], destination)
    top = original[:int(original.shape[0] * .55), :, :3].copy()
    with np.load(destination, allow_pickle=False) as bank:
        assert tuple(bank["badge_blank"]) == (.55, .4)
        for name in ("hiro", "masked"):
            if name == "masked":
                top[:int(top.shape[0] * .4), int(top.shape[1] * .55):] = 128
            scaled = cv2.resize(top, (64, 20), interpolation=cv2.INTER_AREA)
            np.testing.assert_array_equal(bank[name][0], cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY))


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
    monkeypatch.setattr(resource_paths, "root", lambda: root)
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
