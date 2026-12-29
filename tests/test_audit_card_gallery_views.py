"""Small on-disk galleries, read by production loaders without model inference."""

import io
import json
import hashlib

import numpy as np
import pytest

from tools.audit_card_gallery_views import audit_card_gallery_views

BASE = "resource/base/model"
HAND = "classify/card_embedding"
ARENA = "embedding/arena_card"
MASKED = HAND + "/hif"
BADGE = "embedding/arena_badge_reference"
TABLE = "shared_upgrade_markers_v1.npz"
PROFILES = ((0, 20), (0, 28), (0, 32), (4, 28), (4, 32), (12, 20), (12, 32))


def write(path, data):
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest().upper()


def archive(**columns):
    stream = io.BytesIO()
    np.savez_compressed(stream, **columns)
    return stream.getvalue()


def fixture(root, compact):
    model = root / BASE
    model.mkdir(parents=True)
    table = np.arange(5, dtype=np.float32)[:, None, None, None] * np.ones((5, 24, 24, 3), dtype=np.float32) / 5
    if compact:
        table_sha = write(model / TABLE, archive(upgrade_marker_table=table))
    ids = np.array(["152", "153", "950", "951", "942"])
    groups = np.array(["role", "role", "card", "card", "temp"])
    grades = np.array([0, 1, 0, 1, 0], dtype=np.int8)
    names = np.array(["152_hski", "153_hski", "950", "951", "942_temp"])
    runtime = dict(temporary_reference_rule_version="temporary-placeholder-reference-v1",
                   temporary_placeholder_business_ids=[942])
    for folder in (HAND, ARENA):
        target = model / folder
        target.mkdir(parents=True)
        labels = names if folder == HAND else np.insert(names.astype("<U20"), 4, "152_hski_full_ui")
        rows = [0, 1, 2, 3, 4] if folder == HAND else [0, 1, 2, 3, 0, 4]
        columns = dict(class_names=labels, card_ids=ids[rows], visual_group_ids=groups[rows],
                       upgrade_counts=grades[rows], reference_enabled=ids[rows] != "942",
                       embeddings=np.eye(5, 128, dtype=np.float32)[rows])
        model_sha = write(target / "model.onnx", folder.encode())
        classes_sha = write(target / "classes.json", json.dumps(labels.tolist()).encode())
        file = "card_embedding_gallery.npz" if folder == HAND else "arena_card_embedding_gallery.npz"
        spec = dict(path=file, class_table_path="classes.json", class_table_sha256=classes_sha)
        raw = archive(**columns, upgrade_markers=table[rows])
        raw_sha = hashlib.sha256(raw).hexdigest().upper()
        if compact:
            spec.update(reconstructed_sha256=raw_sha, upgrade_marker_table_sha256=table_sha)
            raw = archive(**columns, upgrade_marker_indices=np.array(rows, np.uint16))
        spec["sha256"] = write(target / file, raw)
        write(target / "manifest.json", dict(schema_version=3 if compact else 2, gallery=spec,
                                             model=dict(path="model.onnx", sha256=model_sha),
                                             source=dict(business_card_ids=list(map(int, ids)), visual_identity_count=3),
                                             runtime=dict(runtime, upgrade_maximum_distance=0.1, upgrade_minimum_margin=0.01)))
        if folder == HAND:
            masked = model / MASKED
            masked.mkdir()
            channels = {f"embeddings_{x}_{y}": np.eye(4, 128, dtype=np.float32) for x, y in PROFILES}
            digest = write(masked / "gallery.npz", archive(card_ids=ids[:4], class_names=names[:4],
                           visual_group_ids=groups[:4], upgrade_counts=grades[:4], **channels))
            write(masked / "manifest.json", dict(schema_version=2, revision="hif-card-art-exclusions-v1",
                                                 exclusion_boxes=[[0.0, 0.0, 0.7, 0.4]], mask_keys=PROFILES,
                                                 source_model_sha256=model_sha, source_classes_sha256=classes_sha,
                                                 source_gallery_sha256=raw_sha, gallery_sha256=digest))
    target = model / BADGE
    target.mkdir(parents=True)
    rows = [0, 1, 2, 3, 2, 3, 4]
    views = ["152_1.png", "153_1.png", "950.png", "951.png", "950.v2.png", "951.v2.png", "T0942"]
    file = "badge_reference_gallery.npz"
    digest = write(target / file, archive(reference_names=views, business_ids=ids[rows].astype(np.int16),
                   visual_group_ids=groups[rows], reference_enabled=ids[rows] != "942",
                   top_coarse=np.zeros((7, 8, 16, 3), np.uint8), green_masks=np.zeros((7, 96, 96), np.uint8)))
    write(target / "manifest.json", dict(schema_version=2, gallery=dict(path=file, sha256=digest),
          runtime=dict(runtime, reference_rule_version="task410-r10-card-identity-only-v1", maximum_coarse_error=12,
                       maximum_zero_coarse_error=14, minimum_group_margin=1, minimum_high_error_group_margin=3)))
    return root


@pytest.fixture
def pair(tmp_path):
    return fixture(tmp_path / "assets", False), fixture(tmp_path / "inventory", True)


def edit(root, folder, mutate):
    """Refresh the component digest too. A check of the manifest alone must not pass."""
    target = root / BASE / folder
    manifest = target / "manifest.json"
    data = json.loads(manifest.read_bytes())
    file = target / ("gallery.npz" if folder == MASKED else data["gallery"]["path"])
    with np.load(file, allow_pickle=False) as src:
        columns = dict(src)
    mutate(columns)
    digest = write(file, archive(**columns))
    if folder == MASKED:
        data["gallery_sha256"] = digest
    else:
        data["gallery"]["sha256"] = digest
    write(manifest, data)


def test_inline_and_shared_markers_load_with_all_views_and_no_writes(pair):
    paths = [p for root in pair for p in root.rglob("*") if p.is_file()]
    before = {p: p.read_bytes() for p in paths}
    for a, b in (pair, pair[::-1], (pair[1], pair[1])):
        report = audit_card_gallery_views(a, b)
        assert json.loads(json.dumps(report)) == report
        assert report["status"] == "PASS", report["issues"]
        assert not report["issues"]
        for counts in report["counts"].values():
            assert counts["hand"]["rows"] == 5
            assert counts["masked"]["profiles"] == 7
            assert counts["arena"]["rows"] == 6
            assert counts["badge"]["rows"] == 7
            assert {c["enabled_ids"] for c in counts.values()} == {4}
    assert before == {p: p.read_bytes() for root in pair for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("folder, field, name", [
    (ARENA, "upgrade_marker_indices", "950"),
    (ARENA, "embeddings", "950"),
    (HAND, "upgrade_counts", "950"),
    (MASKED, "embeddings_12_32", "950"),
    (BADGE, "top_coarse", "950.png"),
    (BADGE, "green_masks", "950.png"),
])
def test_same_id_new_content_even_with_valid_digest(pair, folder, field, name):
    def change(data):
        column = data[field]
        if field.startswith("embeddings"):
            column[[2, 3]] = column[[3, 2]]
        elif column.ndim == 1:
            column[2] = column[3]
        else:
            column[2].flat[0] = 1

    edit(pair[1], folder, change)
    report = audit_card_gallery_views(*pair)
    assert report["status"] == "REVIEW"
    view = {HAND: "hand", ARENA: "arena", BADGE: "badge", MASKED: "masked"}[folder]
    pixel_field = "upgrade_markers" if field == "upgrade_marker_indices" else field
    assert name in report["issues"][f"{view}.{pixel_field}"]["examples"]


@pytest.mark.parametrize("relative, view", [
    (TABLE, "hand"),
    (HAND + "/model.onnx", "hand"),
    (MASKED + "/gallery.npz", "masked"),
    (ARENA + "/manifest.json", "arena"),
    (BADGE + "/badge_reference_gallery.npz", "badge"),
])
def test_missing_component_does_not_mask_other_views(pair, relative, view):
    missing = pair[1] / BASE / relative
    missing.rename(missing.with_name("not-installed"))
    report = audit_card_gallery_views(*pair)
    assert report["status"] == "REVIEW"
    assert relative.rsplit("/", 1)[-1] in report["issues"][f"inventory.{view}"]
    if relative == TABLE:
        assert TABLE in report["issues"]["inventory.arena"]
        assert "inventory.masked.reader" in report["issues"]
    assert len(report["counts"]["assets"]) == 4


def test_wrong_table_with_updated_hash_is_detected_by_restored_pixels(pair):
    model = pair[1] / BASE
    with np.load(model / TABLE) as f:
        pixels = f["upgrade_marker_table"]
    pixels[2, 0, 0, 0] += 0.001
    digest = write(model / TABLE, archive(upgrade_marker_table=pixels))
    for folder in (HAND, ARENA):
        file = model / folder / "manifest.json"
        data = json.loads(file.read_bytes())
        data["gallery"]["upgrade_marker_table_sha256"] = digest
        write(file, data)
    report = audit_card_gallery_views(*pair)
    assert report["status"] == "REVIEW"
    assert set(report["issues"]) == {"hand.upgrade_markers", "arena.upgrade_markers"}
    assert report["issues"]["hand.upgrade_markers"] == {"changed": 1, "examples": ["950"]}


def test_compact_index_outside_table_is_review_not_exception(pair):
    edit(pair[1], ARENA, lambda data: data["upgrade_marker_indices"].fill(65535))
    report = audit_card_gallery_views(*pair)
    assert report["status"] == "REVIEW"
    assert "indices" in report["issues"]["inventory.arena"]


def test_different_model_even_if_new_digest_is_consistent(pair):
    root = pair[1] / BASE / ARENA
    data = json.loads((root / "manifest.json").read_bytes())
    data["model"]["sha256"] = write(root / "model.onnx", b"other-model")
    write(root / "manifest.json", data)
    assert "arena.model" in audit_card_gallery_views(*pair)["issues"]


def test_missing_badge_view_does_not_hide_changed_role_pixels(pair):
    def revise(data):
        for key, values in data.items():
            data[key] = np.delete(values, (4, 5), axis=0)
        data["green_masks"][0, 0, 1] = 1

    edit(pair[1], BADGE, revise)
    report = audit_card_gallery_views(*pair)
    assert report["issues"]["badge.names"]["missing"] == ["950.v2.png", "951.v2.png"]
    assert report["issues"]["badge.retained.green_masks"]["examples"] == ["152_1.png"]


def test_swapped_role_and_mixed_enablement_are_not_silently_accepted(pair):
    def revise(data):
        data["reference_enabled"][4] = False
        data["reference_names"][0] = "152_9.png"
        data["visual_group_ids"][2] = "role"

    edit(pair[1], BADGE, revise)
    report = audit_card_gallery_views(*pair)
    assert report["status"] == "REVIEW"
    assert "inventory.badge.reader" in report["issues"]
    assert report["issues"]["inventory.badge.identities"] == [950]
    assert report["issues"]["badge.reference_enabled"]["examples"] == ["950.v2.png"]
    assert report["issues"]["badge.names"] == {"missing": ["152_1.png"], "extra": ["152_9.png"]}


def test_truncated_mask_profile_and_missing_mask_data_are_review(pair):
    edit(pair[1], MASKED, lambda data: data.pop("embeddings_12_20"))
    edit(pair[1], BADGE, lambda data: data.pop("green_masks"))
    report = audit_card_gallery_views(*pair)
    assert report["status"] == "REVIEW"
    assert "inventory.masked.mask_vectors" in report["issues"]
    assert "green_masks" in report["issues"]["inventory.badge"]


def test_manifest_cannot_redirect_the_runtime_reader(pair):
    path = pair[1] / BASE / ARENA / "manifest.json"
    data = json.loads(path.read_bytes())
    data["model"]["path"] = "../arena_card/model.onnx"
    write(path, data)
    assert "inventory.arena" in audit_card_gallery_views(*pair)["issues"]


def test_shared_table_reordering_with_correct_indices_preserves_pixels(pair):
    root = pair[1]
    model = root / BASE
    with np.load(model / TABLE) as data:
        table = data["upgrade_marker_table"]
    new_digest = write(model / TABLE, archive(upgrade_marker_table=table[::-1]))
    for folder in (HAND, ARENA):
        edit(root, folder, lambda data: data.update(upgrade_marker_indices=len(table) - 1 - data["upgrade_marker_indices"]))
        path = model / folder / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["gallery"]["upgrade_marker_table_sha256"] = new_digest
        write(path, manifest)
    result = audit_card_gallery_views(*pair)
    assert result["status"] == "PASS", result["issues"]


def test_damaged_inputs_still_return_serializable_review_and_unaffected_counts(pair):
    root = pair[1] / BASE
    (root / ARENA / "arena_card_embedding_gallery.npz").write_bytes(b"truncated")
    (root / MASKED / "manifest.json").write_bytes(b"{")
    edit(pair[1], BADGE, lambda data: data.update(reference_names=data["reference_names"].astype("S16")))
    report = audit_card_gallery_views(*pair)
    assert json.loads(json.dumps(report)) == report
    assert report["status"] == "REVIEW"
    assert report["counts"]["inventory"]["hand"]["rows"] == 5
    for view in ("arena", "masked", "badge"):
        assert "inventory." + view in report["issues"]
        assert report["counts"]["inventory"][view] is None


def test_order_within_one_id_still_matters(pair):
    def change(data):
        labels = data["reference_names"]
        labels[[2, 4]] = labels[[4, 2]]

    edit(pair[1], BADGE, change)
    result = audit_card_gallery_views(*pair)
    assert result["status"] == "REVIEW"
    assert result["issues"]["badge.reference_names"]["examples"] == ["950.png", "950.v2.png"]
