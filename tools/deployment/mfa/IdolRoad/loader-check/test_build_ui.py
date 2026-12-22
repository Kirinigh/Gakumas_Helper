"""Input failures must stop before extraction or spawning a build tool."""
from pathlib import Path

import pytest

from tools.idol_road import build_ui


def test_missing_public_patch_on_development_tree(monkeypatch, tmp_path):
    monkeypatch.setattr(build_ui, "BASE_PATCH", tmp_path / "absent.patch")
    with pytest.raises(FileNotFoundError, match="--base-patch"):
        build_ui.build(tmp_path / "absent.zip", Path("dotnet"), tmp_path / "work", tmp_path / "out", None)
    assert not (tmp_path / "work").exists()
    assert not (tmp_path / "out").exists()


def test_explicit_patch_has_priority_and_must_match(monkeypatch, tmp_path):
    good = tmp_path / "public.patch"
    good.write_bytes(b"fixture\n")
    stale = tmp_path / "wrong.patch"
    stale.write_bytes(b"other revision\n")
    monkeypatch.setattr(build_ui, "BASE_PATCH_HASH", build_ui.digest(good))
    monkeypatch.setattr(build_ui, "BASE_PATCH", tmp_path / "absent.patch")
    assert build_ui.checked_patch(good) == good.resolve()
    monkeypatch.setattr(build_ui, "BASE_PATCH", good)
    assert build_ui.checked_patch() == good.resolve()
    with pytest.raises(ValueError, match="SHA-256"):
        build_ui.checked_patch(stale)
    with pytest.raises(FileNotFoundError, match="--base-patch"):
        build_ui.checked_patch(tmp_path / "missing.patch")


def test_wrong_archive_missing_feed_and_in_use_output_are_untouched(monkeypatch, tmp_path):
    patch = tmp_path / "test.patch"
    patch.write_bytes(b"fixture\n")
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"not the pinned source")
    monkeypatch.setattr(build_ui, "BASE_PATCH_HASH", build_ui.digest(patch))
    work = tmp_path / "work"
    output = tmp_path / "out"
    args = archive, tmp_path / "dotnet", work, output
    with pytest.raises(ValueError, match=r"MFAAvalonia v2\.15\.2"):
        build_ui.build(*args, None, base_patch=patch)
    monkeypatch.setattr(build_ui, "SOURCE_HASH", build_ui.digest(archive))
    with pytest.raises(FileNotFoundError, match="--source"):
        build_ui.build(*args, tmp_path / "no-feed", base_patch=patch)
    output.mkdir()
    existing = output / "MFAAvalonia.Core.dll"
    existing.write_bytes(b"unchanged")
    with pytest.raises(FileExistsError, match="empty GUI output"):
        build_ui.build(*args, None, base_patch=patch)
    assert existing.read_bytes() == b"unchanged" and not work.exists()
