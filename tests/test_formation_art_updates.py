import gzip
import json
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "early_art", Path(__file__).resolve().parents[1] / "tools/card-embedding/check_formation_art_updates.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)

ROLE = "img_general_skillcard_act-2_009-"
REFINE = "img_general_skillcard_ref-1_096"


def write(path, value):
    data = json.dumps(value).encode()
    path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
    return path


def source(path, names):
    return write(path, {"files": {f"skill_cards/{k}.png": {"size": 80, "md5": v * 32} for k, v in names.items()}})


@pytest.fixture
def gallery(tmp_path):
    root = tmp_path / "card-art"
    root.mkdir()
    (root / (ROLE + "hski.png")).write_bytes(b"verified separately")
    write(root / "aliases.json", {ROLE + "ttmr": ROLE + "hski"})
    return root


def test_pc_delta_finds_old_card_with_new_role_before_master_changes(tmp_path, gallery):
    rows = [
        {"name": ROLE + "hkne", "state": "ADD"},
        {"name": ROLE + "ttmr", "state": "UPDATE"},
        {"name": "img_general_pitem_3-398", "state": "ADD"},
    ]
    delta = write(tmp_path / "delta.json.gz", {"assetBundleList": rows})
    report = audit.compare(gallery, deltas=[delta])
    assert report["missing"] == [ROLE + "hkne"]
    assert report["review_existing"] == [ROLE + "ttmr"]
    assert report["sprite_names"] is None


def test_full_source_keeps_unresolved_hidden_and_role_art_and_detects_replacement(tmp_path, gallery):
    first = {ROLE + "hski": "a", ROLE + "ttmr": "a", REFINE: "c"}
    old = source(tmp_path / "old.json", first)
    new = source(tmp_path / "new.json", {**first, ROLE + "hkne": "d", ROLE + "hski": "b"})
    report = audit.compare(gallery, current=new, previous=old)
    assert report["missing"] == [ROLE + "hkne", REFINE]
    assert report["review_existing"] == [ROLE + "hski"]
    assert audit.compare(gallery, current=new, previous=new)["missing"] == report["missing"]
    assert len(list(gallery.iterdir())) == 2


def test_incomplete_inputs_cannot_be_reported_as_no_change(tmp_path, gallery):
    with pytest.raises(ValueError, match="delta"):
        audit.compare(gallery)
    broken = write(tmp_path / "empty.json", {"files": {}})
    with pytest.raises(ValueError, match="No skill sprites"):
        audit.compare(gallery, current=broken)
    write(gallery / "aliases.json", {ROLE + "ttmr": ROLE + "hkne"})
    with pytest.raises(ValueError, match="alias"):
        audit.compare(gallery, current=broken)
