"""The public tree must contain rebuild inputs, never local trial data."""
import re
from pathlib import Path

import pytest

from tools.deployment import build_public_source_snapshot as snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_native_rebuild_has_every_named_input_in_build_order():
    script = "tools/task275/build_tower_choice_runtime.ps1"
    text = (ROOT / script).read_text(encoding="utf-8")
    patches = ["tools/task275/" + name for name in re.findall(r"'(hiro-tower-[a-z-]+\.patch)'", text)]
    assert patches == [
        f"tools/task275/hiro-tower-{part}.patch" for part in (
            "choice", "live-state", "stamina-search", "previous-card", "deck-first", "pool-cost", "move-shortage",
        )
    ]
    for name in [*patches, script, "tools/task275/live_core_runtime.py"]:
        assert snapshot._is_allowlisted_public_file(Path(name))
        assert name in snapshot.FILE_ALLOWLIST
        assert (ROOT / name).is_file()
    assert (ROOT / "tools/deployment/isolated_cargo.py").is_file()
    assert "tools/deployment/isolated_cargo.py" in text and "storage_toolchain" not in text
    for name in ("live_core_package.py", "hiro-tower-unknown.patch", "live_core_replay.py", "trace.json"):
        assert not snapshot._is_allowlisted_public_file(Path("tools/task275") / name)


def test_generated_provenance_preserves_the_original_notices():
    template = (ROOT / "tools/deployment/public/ASSET_PROVENANCE.md").read_text(encoding="utf-8")
    assert (ROOT / "ASSET_PROVENANCE.md").read_text(encoding="utf-8") == template
    for version in ("v1.0.1", "v1.0.2", "v1.0.3", "v1.0.4", "v1.0.5"):
        assert version in template


def test_only_reviewed_advisor_regressions_can_be_copied(tmp_path):
    source, output = tmp_path / "input", tmp_path / "output"
    (source / "tests").mkdir(parents=True)
    output.mkdir()
    paths = {"tests/test_advisor_rpc.py", "tests/test_external_exam_advisor.py", "tests/test_ind_external_produce.py"}
    for name in paths | {"tests/test_private_advisor.py", "tests/observations.json"}:
        (source / name).write_bytes(b"example")
    snapshot._retain_public_inputs(source, output, set())
    assert {f.relative_to(output).as_posix() for f in output.rglob("*") if f.is_file()} == paths
    assert snapshot._validate_snapshot(output)["files_scanned"] == len(paths)
    with pytest.raises(snapshot.PublicSnapshotError, match="would drop"):
        snapshot._retain_public_inputs(source, output, {"tests/test_missing.py"})


def test_skill_card_sync_and_offline_checks_are_source_only():
    for name in (
        "tools/sync_skill_card_catalog.py", "tests/test_skill_card_customization_coverage.py",
        "tests/test_ind_interval_ack.py", "tests/test_ind_prodintervals.py",
        "tests/test_ind_cancel_receipts.py", "tests/test_live_core_daily.py",
        "tests/test_live_core_routes.py", "tests/test_live_core_tops.py",
        "tools/task275/live_core_tops.py", "tools/task275/live_core_reference.py",
    ):
        assert snapshot._is_allowlisted_public_file(Path(name))
        assert (ROOT / name).is_file()
    for name in ("tests/steps.jsonl", "tests/test_live_core_private.py", "tools/task275/live_core_replay.py",
                 "tools/sync_skill_card_catalog.local.py", "tools/task275/catalog.tables"):
        assert not snapshot._is_allowlisted_public_file(Path(name))


def test_local_support_inputs_are_excluded_from_source_exports(tmp_path):
    folder = Path("tools/card-embedding")
    assets = folder / "support-sources" / "pc-sample"
    (tmp_path / assets).mkdir(parents=True)
    (tmp_path / assets / "source.json").write_text("{}", encoding="utf-8")
    script = folder / "check_support_card_updates.py"
    (tmp_path / script).write_bytes(b"")
    output = tmp_path / "export"
    snapshot._copy_tree(tmp_path, output, folder.as_posix())
    assert (output / script).is_file()
    assert not (output / folder / "support-sources").exists()
    assert not snapshot._is_allowlisted_public_file(assets / "source.json")
    assert not snapshot._is_allowlisted_public_file(assets / "originals/card.png")
    assert snapshot._is_allowlisted_public_file(script)
