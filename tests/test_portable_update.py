"""Release manifests, one-time migration, and safe Python metadata cleanup."""

import json
import zipfile

import pytest

from tools.deployment import file_update
from agent.portable_dependencies import prune_empty_metadata


def _client(root, version, legacy):
    root.mkdir()
    (root / "GAKUMAS_HELPER_BUILD.json").write_text(json.dumps({"derived_version": version}))
    (root / "interface.json").write_text(json.dumps({"version": version}))
    site = root / "python/Lib/site-packages"
    (site / "cv2").mkdir(parents=True)
    (site / "pip-1.dist-info").mkdir()
    (site / "pip-1.dist-info/METADATA").write_text("Name: pip\nVersion: 1\n")
    (site / "cv2/library.pyd").write_bytes(b"unchanged")
    file_update.write_state(root, version, legacy_refresh=legacy)
    return site


def test_legacy_client_gets_only_the_changed_files_and_no_unused_repairs(tmp_path):
    first, second, third = (tmp_path / name for name in ("one", "two", "three"))
    _client(first, "v1.0.1", True)
    _client(second, "v1.0.2", False)
    last = _client(third, "v1.0.3", False)
    (last / "pip-1.dist-info/METADATA").write_text("updated")
    file_update.write_state(third, "v1.0.3")
    migration = file_update.build_adjacent(second, first, tmp_path)
    assert not migration["target"]["runtime_refresh"]
    assert "repairs" not in migration["delta"]
    with zipfile.ZipFile(tmp_path / migration["delta"]["asset"]) as archive:
        assert not any(key.startswith("python/") for key in archive.namelist())
    next_update = file_update.build_adjacent(third, second, tmp_path)["delta"]
    assert set(next_update["repairs"]) == {"cv"}
    with zipfile.ZipFile(tmp_path / next_update["repairs"]["cv"]["name"]) as archive:
        assert archive.namelist() == ["python/Lib/site-packages/cv2/library.pyd"]
    with zipfile.ZipFile(tmp_path / next_update["asset"]) as archive:
        assert "python/Lib/site-packages/pip-1.dist-info/METADATA" in archive.namelist()


@pytest.mark.parametrize("name,group", [
    ("cv2/module", "cv"), ("onnxruntime/lib", "ort"), ("numpy.libs/file", "numpy"),
    ("faiss/lib", "faiss"), ("PIL/file", "pillow"), ("PyYAML-1.dist-info/file", "pip-yaml"),
    ("yaml/module", "pip-yaml"), ("loguru/module", "small"),
])
def test_repair_groups_are_limited_to_managed_dependencies(name, group):
    assert file_update.repair_group("python/Lib/site-packages/" + name) == group
    with pytest.raises(ValueError):
        file_update.repair_group("config/" + name)


def test_first_start_only_removes_empty_obsolete_distribution_directories(tmp_path):
    root = tmp_path / "client"
    site = _client(root, "v1.0.2", False)
    (site / "pip-1.dist-info/METADATA").unlink()
    (site / "gone-1.dist-info/licenses").mkdir(parents=True)
    (site / "ordinary/licenses").mkdir(parents=True)
    (site / "extra-2.dist-info").mkdir()
    (site / "extra-2.dist-info/config.json").write_text("user")
    prune_empty_metadata(root)
    prune_empty_metadata(root)
    assert not (site / "gone-1.dist-info").exists()
    assert (site / "pip-1.dist-info").is_dir()
    assert (site / "ordinary/licenses").is_dir()
    assert (site / "extra-2.dist-info/config.json").read_text() == "user"
