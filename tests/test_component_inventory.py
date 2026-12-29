"""Regression cases for the release inventory, without a client install."""

from __future__ import annotations

import io
import copy
import json
import hashlib

import numpy as np
import pytest

from tools.deployment import build_release_asset as release
from tools.deployment import card_gallery_validation as gallery
from tools.deployment import validate_component_inventory as cli


def _digest(data):
    return hashlib.sha256(data).hexdigest().upper()


def _packed(rows):
    stream = io.BytesIO()
    np.savez_compressed(stream, **rows)
    return stream.getvalue()


def _marker_table():
    return np.stack([np.full((24, 24, 3), value, dtype=np.float32) for value in (0, 0.5, 1)])


def _inline_and_compact():
    cards = np.array(["1", "2", "4", "5"])
    table = _marker_table()
    indices = np.array([2, 0, 1, 0], dtype=np.uint16)
    raw = {"card_ids": cards, "upgrade_markers": table[indices], "reference_enabled": np.array([True, True, False, False])}
    compact = {"card_ids": cards, "upgrade_marker_indices": indices, "reference_enabled": raw["reference_enabled"]}
    return raw, compact, table


def test_expand_preserves_bytes_including_repeated_indices_and_order():
    raw, compact, table = _inline_and_compact()
    expanded = gallery._expanded(compact, table)
    assert _packed(expanded) == _packed(raw)
    assert "upgrade_markers" not in compact
    compact["upgrade_marker_indices"][0] = 1
    changed = gallery._expanded(compact, table)
    with pytest.raises(gallery.GalleryValidationError, match="digest differs"):
        gallery._verify_archives([("expanded", changed, _digest(_packed(raw)))])


@pytest.mark.parametrize(
    "indices",
    [
        np.array([0, 0, 1], dtype=np.uint16),
        np.array([0, 0, 1, 2], dtype=np.int16),
        np.array([0, 0, 1, 3], dtype=np.uint16),
        np.array([[0, 0, 1, 2]], dtype=np.uint16),
    ],
)
def test_reject_invalid_marker_indices(indices):
    _, compact, table = _inline_and_compact()
    compact["upgrade_marker_indices"] = indices
    with pytest.raises(gallery.GalleryValidationError, match="indices"):
        gallery._expanded(compact, table)


def test_reject_ambiguous_or_missing_markers():
    raw, compact, table = _inline_and_compact()
    with pytest.raises(gallery.GalleryValidationError, match="representation"):
        gallery._expanded({**compact, **raw}, table)
    del compact["upgrade_marker_indices"]
    with pytest.raises(gallery.GalleryValidationError, match="representation"):
        gallery._expanded(compact, table)


@pytest.mark.parametrize("invalid", ["dtype", "shape", "nan", "empty", "extra"])
def test_shared_table_contract(tmp_path, invalid):
    path = tmp_path / "table.npz"
    table = _marker_table()
    np.savez_compressed(path, upgrade_marker_table=table)
    np.testing.assert_array_equal(gallery._marker_table(path), table)
    archive = {"upgrade_marker_table": table}
    if invalid == "dtype":
        archive["upgrade_marker_table"] = table.astype(np.float64)
    elif invalid == "shape":
        archive["upgrade_marker_table"] = table[:, :23]
    elif invalid == "nan":
        table[0, 0, 0, 0] = np.nan
    elif invalid == "empty":
        archive["upgrade_marker_table"] = table[:0]
    else:
        archive["unbound"] = np.array([5])
    np.savez_compressed(path, **archive)
    with pytest.raises(gallery.GalleryValidationError, match="marker table"):
        gallery._marker_table(path)


def test_mask_checks_actual_identity_order_and_exclusion():
    raw, _, _ = _inline_and_compact()

    def validate():
        gallery._check_mask(raw, "card_ids", 2, {1, 2}, [4, 5])

    validate()
    for flags in [np.array([1, 1, 0, 0]), np.array([True, False, True, False]), np.ones(4, bool)]:
        raw["reference_enabled"] = flags
        with pytest.raises(gallery.GalleryValidationError, match="mask"):
            validate()
    raw["reference_enabled"] = np.array([True, True, False, False])
    for ids in ([1, 2, 5, 4], [1, 2, 2, 5], [1, 1, 4, 5]):
        raw["card_ids"] = np.array(ids)
        with pytest.raises(gallery.GalleryValidationError, match="IDs"):
            validate()


def _classification():
    def pending(bid, family):
        return {"business_id": bid, "source": {"temporary_placeholder": {"provisional_family_id": family}}}

    before = {
        1: {"business_id": 1, "source": {}},
        2: pending(2, "temp:2"),
        3: pending(3, "temp:2"),
        4: pending(4, "temp:4"),
        5: pending(5, "temp:4"),
    }
    after = copy.deepcopy(before)
    for bid in (2, 3):
        after[bid]["source"] = {}
    return before, after


def test_transition_is_derived_from_two_classifications():
    before, after = _classification()
    assert gallery._check_transition(before, after, gallery._disabled(after)) == {2, 3}
    with pytest.raises(gallery.GalleryValidationError, match="partially activated"):
        gallery._check_transition(before, after, [3, 4, 5])
    after[1]["source"]["name"] = "changed"
    with pytest.raises(gallery.GalleryValidationError, match="unrelated classification"):
        gallery._check_transition(before, after, [4, 5])


def _append_pair():
    before, _ = _classification()
    after = copy.deepcopy(before)
    start = len(after) + 1
    for bid in (start, start + 1):
        after[bid] = {
            "business_id": bid, "name": "Event" + ("+" if bid != start else ""),
            "upgraded": bid != start, "kind": "other", "plan": "sense", "rarity": "SR",
            "source": {"catalog_source_type": "tops", "catalog_p_idol_id": None, "card_type": "active",
                       "temporary_placeholder": {"provisional_family_id": f"provisional:{start}"}},
        }
    return before, after


def test_append_only_preserves_every_old_classification_and_requires_intact_pairs():
    before, after = _append_pair()
    assert gallery._check_transition(before, after, gallery._disabled(after)) == set()
    for changed in ("old", "activate", "partial", "group", "upgrade", "identity", "type", "active_suffix"):
        bad = copy.deepcopy(after)
        if changed == "old":
            bad[1]["name"] = "other"
        elif changed == "activate":
            bad[2]["source"] = {}
        elif changed == "partial":
            bad.pop(len(bad))
        elif changed == "group":
            bad[len(bad)]["source"]["temporary_placeholder"]["provisional_family_id"] = "provisional:2"
        elif changed == "upgrade":
            bad[len(bad)]["upgraded"] = False
        elif changed == "identity":
            bad[len(bad)]["name"] = "Other+"
        elif changed == "type":
            bad[len(bad)]["source"]["card_type"] = "mental"
        else:
            bad[len(bad)]["source"] = {}
        with pytest.raises(gallery.GalleryValidationError):
            gallery._check_transition(before, bad, gallery._disabled(bad))


@pytest.mark.parametrize("field, payload", [
    ("card_ids", "upgrade_marker_indices"), ("card_ids", "embeddings"), ("business_ids", "green_masks"),
])
def test_append_requires_unchanged_prefix_and_neutral_suffix(field, payload):
    old = {field: np.array([1, 2, 3]), "reference_enabled": np.array([True, False, False]), payload: np.array([2, 5, 5])}
    new = {k: np.concatenate([v, v[-2:]]) for k, v in old.items()}
    new[field][-2:] = [4, 5]
    gallery._verify_previous_rows(old, new, set(), field, (4, 5))
    for key, pos in ((field, -1), (payload, 0), (payload, 1), (payload, -1), ("reference_enabled", -1)):
        changed = copy.deepcopy(new)
        changed[key][pos] = 1
        with pytest.raises(gallery.GalleryValidationError):
            gallery._verify_previous_rows(old, changed, set(), field, (4, 5))


def test_appended_rows_require_their_own_catalog_binding_and_exact_badge_name():
    new_source = {"revision": "b" * 40}
    row = {"name": "A", "upgraded": False, "source": {"temporary_placeholder": {
        "reference_enabled": False, "rule_version": gallery.MASK_RULE, "provisional_family_id": "provisional:3",
        "image_sha256": "neutral", "catalog": new_source,
    }}}
    ref = dict(business_id=3, name="A", upgraded=False, visual_group_id="provisional:3", reference_enabled=False, catalog=new_source)
    declaration = {"business_ids": [3], "references": [ref], "image_sha256": "neutral", "catalog": {"revision": "a" * 40}}
    manifest = {"source": {"temporary_placeholders": declaration}, "build": {"current_catalog_source": new_source}}
    previous = gallery.PriorGalleries(None, {}, "pinned", [2], {1}, set(), (3,))
    data = {"visual_group_ids": ["provisional:3"], "reference_names": ["T0003"]}

    def check():
        gallery._check_disabled_rows(manifest, data, 0, {3: row}, [3], previous)

    check()
    data["reference_names"][0] = "T0001"
    with pytest.raises(gallery.GalleryValidationError, match="badge name"):
        check()
    data["reference_names"][0] = "T0003"
    manifest["build"]["current_catalog_source"] = declaration["catalog"]
    with pytest.raises(gallery.GalleryValidationError, match="catalog binding"):
        check()
    manifest["build"]["current_catalog_source"] = new_source
    ref.pop("catalog")
    with pytest.raises(gallery.GalleryValidationError, match="binding"):
        check()


def test_transition_preserves_all_unrelated_array_rows():
    old = {
        "card_ids": np.array(["1", "4", "5", "2", "3"]),
        "reference_enabled": np.array([True, False, False, False, False]),
        "marker_ids": np.array([1, 2, 2, 2, 2]),
    }
    new = {
        "card_ids": np.array(["1", "2", "3", "4", "5"]),
        "reference_enabled": np.array([True, True, True, False, False]),
        "marker_ids": np.array([1, 3, 4, 2, 2]),
    }
    gallery._verify_previous_rows(old, new, {2, 3}, "card_ids")
    new["marker_ids"][3] = 4
    with pytest.raises(gallery.GalleryValidationError, match="marker_ids"):
        gallery._verify_previous_rows(old, new, {2, 3}, "card_ids")
    old["reference_enabled"][4] = True
    with pytest.raises(gallery.GalleryValidationError, match="transition"):
        gallery._verify_previous_rows(old, new, {2, 3}, "card_ids")


def test_baseline_is_not_selected_by_directory_name(tmp_path):
    base = tmp_path / "input"
    file = base / gallery.CLASSIFICATION
    file.parent.mkdir(parents=True)
    file.write_bytes(b"original")
    with pytest.raises(gallery.GalleryValidationError, match="wrong gallery baseline"):
        gallery._baseline_reader(tmp_path, base, _digest(b"other"))
    with pytest.raises(gallery.GalleryValidationError, match="gallery-baseline"):
        gallery._baseline_reader(base, None, _digest(b"original"))
    read = gallery._baseline_reader(tmp_path, base, _digest(b"original"))
    assert read(gallery.CLASSIFICATION) == b"original"
    with pytest.raises(gallery.GalleryValidationError, match="invalid gallery path"):
        read("../outside.npz")


@pytest.mark.parametrize("component", ["card_vision", "arena_card_vision", "arena_badge_reference"])
def test_only_the_inventory_may_defer_temporary_handoff(component):
    manifest = {"schema_version": 2, "production_handoff": {"status": release.static_handoff.TEMPORARY_PLACEHOLDER_STATUS}}
    release._validate_component_production_handoff(component, manifest, allow_inactive_placeholders=True)
    with pytest.raises(release.ReleaseBuildError):
        release._validate_component_production_handoff(component, manifest)
    manifest["schema_version"] = 3
    if component == "arena_badge_reference":
        with pytest.raises(release.ReleaseBuildError):
            release._validate_component_production_handoff(component, manifest, allow_inactive_placeholders=True)
    else:
        release._validate_component_production_handoff(component, manifest, allow_inactive_placeholders=True)
    with pytest.raises(release.ReleaseBuildError):
        release._validate_component_production_handoff(component, manifest)
    for invalid in (True, 1, 4, 3.0, "3"):
        manifest["schema_version"] = invalid
        with pytest.raises(release.ReleaseBuildError):
            release._validate_component_production_handoff(component, manifest, allow_inactive_placeholders=True)


@pytest.mark.parametrize("schemas", [(3, 2, 2), (2, 3, 2), (3, 3, 3), (True, True, 2), (2.0, 2, 2)])
def test_mixed_or_invalid_versions_fail_before_loading_archives(tmp_path, schemas):
    manifests = {k: {"schema_version": version} for k, version in zip(gallery.COMPONENTS, schemas, strict=True)}
    with pytest.raises(gallery.GalleryValidationError, match="schemas"):
        gallery.validate_retained_galleries(
            tmp_path / "payload",
            assets=tmp_path / "source",
            baseline=None,
            manifests=manifests,
            paths=release.COMPONENT_MANIFESTS,
            catalog_path=tmp_path / "absent",
            status="test",
            placeholder_sha256="",
        )


def test_rejects_a_bundle_that_is_its_own_trusted_source(tmp_path):
    with pytest.raises(gallery.GalleryValidationError, match="independent"):
        gallery.validate_retained_galleries(
            tmp_path,
            assets=tmp_path,
            baseline=None,
            manifests={},
            paths={},
            catalog_path=tmp_path / "absent",
            status="test",
            placeholder_sha256="",
        )


def test_common_gallery_contract_still_checks_schema_two_and_expanded_arrays(tmp_path):
    inline, compact, table = _inline_and_compact()
    for obj in (inline, compact):
        obj.update(
            class_names=np.asarray(["1", "2", "4_temp", "5_temp"]),
            embeddings=np.eye(4, 128, dtype=np.float32),
            visual_group_ids=np.asarray(["art-a", "art-a", "provisional:4", "provisional:4"]),
            upgrade_counts=np.array([0, 1, 0, 1]),
        )
    path = tmp_path / "raw.npz"
    np.savez_compressed(path, **inline)
    args = dict(label="test", allow_inactive_placeholders=True)
    expanded = gallery._expanded(compact, table)
    assert release._load_skill_card_gallery_contract(path, **args) == release._load_skill_card_gallery_contract(expanded, **args)
    expanded["embeddings"][0] = 0
    with pytest.raises(release.ReleaseBuildError, match="L2-normalised"):
        release._load_skill_card_gallery_contract(expanded, **args)


def test_reference_comparison_is_exact_and_never_substitutes_for_validation(tmp_path, monkeypatch, capsys):
    checked = []

    def inspect(root, **kwargs):
        checked.append(root)
        return {"status": "PASS_COMPACT_2_PLUS_2", "components": {"example": {"mask": False}}}

    monkeypatch.setattr(cli, "validate_component_inventory", inspect)
    ref = tmp_path / "proof.json"
    args = ["--candidate", str(tmp_path), "--expected-inventory", str(ref)]
    good = {"components": {"example": {"mask": False}}, "status": "PASS_COMPACT_2_PLUS_2"}
    ref.write_text(json.dumps(good), encoding="utf8")
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out) == good
    good["components"]["example"]["mask"] = 0
    ref.write_text(json.dumps(good), encoding="utf8")
    assert cli.main(args) == 1
    captured = capsys.readouterr()
    assert not captured.out and "differs" in captured.err
    assert checked == [tmp_path, tmp_path]


def test_no_partial_success_on_missing_candidate(tmp_path, capsys):
    folder = tmp_path / "missing"
    assert cli.main(["--candidate", str(folder)]) == 1
    result = capsys.readouterr()
    assert "rejected" in result.err and not result.out
    assert not folder.exists()


def test_activate_in_the_same_order_without_duplicate_rows():
    old = {"card_ids": np.array([1, 2, 3]), "reference_enabled": np.array([True, False, False])}
    new = {"card_ids": np.array([1, 2, 3]), "reference_enabled": np.ones(3, bool)}
    gallery._verify_previous_rows(old, new, {2, 3}, "card_ids")
    for changed in ([1, 3, 2], [1, 2, 3, 3]):
        new = {"card_ids": np.array(changed), "reference_enabled": np.ones(len(changed), bool)}
        with pytest.raises(gallery.GalleryValidationError, match="transition"):
            gallery._verify_previous_rows(old, new, {2, 3}, "card_ids")


def test_prior_table_checks_indices_and_pixels_separately():
    raw, compact, table = _inline_and_compact()
    activated = {4}
    current = {**compact, "reference_enabled": np.array([True, True, True, False])}
    proof = {
        "manifest_sha256": "prior-manifest",
        "gallery_sha256": _digest(_packed(raw)),
        "disabled_business_ids": [4, 5],
        "enabled_business_ids": [1, 2],
        "rule_version": gallery.MASK_RULE,
    }
    build = {"retained_classification_sha256": "classification", "retained_disabled_reference_proof": proof}
    prior = gallery.PriorGalleries(
        lambda _: _packed(compact), {"skill-base": dict(proof, row_count=4)}, "classification", [4, 5], {1, 2}, activated
    )

    def compare(old_table):
        checks = []
        prior.compare("old.npz", build, "skill-base", "card_ids", current, gallery._expanded(current, table), old_table, checks)
        gallery._verify_archives(checks)

    compare(table)
    changed = table.copy()
    changed[0, 0, 0, 0] = 1
    with pytest.raises(gallery.GalleryValidationError, match="upgrade_markers"):
        compare(changed)
    # Even an alias with identical pixels may not change an unrelated row's index.
    table[1] = table[0]
    current["upgrade_marker_indices"] = np.array([2, 1, 1, 0], dtype=np.uint16)
    with pytest.raises(gallery.GalleryValidationError, match="upgrade_marker_indices"):
        compare(table)


def test_offline_history_matches_classification_and_cannot_fetch(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    calls = []

    def read(cmd, *, env, stderr):
        assert env["GIT_NO_LAZY_FETCH"] == "1" and env["GIT_ALLOW_PROTOCOL"] == ""
        assert cmd[:4] == ["git", "--no-optional-locks", "-C", str(tmp_path)]
        calls.append(cmd[4:])
        if cmd[4] == "log":
            assert "--first-parent" in cmd
            return b"latest\nprevious\n"
        assert cmd[4:6] == ["cat-file", "blob"]
        return {
            "latest:assets/" + gallery.CLASSIFICATION: b"wrong",
            "previous:assets/" + gallery.CLASSIFICATION: b"approved",
            "previous:assets/model.npz": b"previous-gallery",
        }[cmd[-1]]

    monkeypatch.setattr(gallery.subprocess, "check_output", read)
    select = gallery._baseline_reader(tmp_path / "assets", None, _digest(b"approved"))
    assert select("model.npz") == b"previous-gallery" and len(calls) == 4
    with pytest.raises(gallery.GalleryValidationError, match="gallery-baseline"):
        gallery._baseline_reader(tmp_path / "assets", None, _digest(b"unavailable"))


def test_refresh_declaration_requires_the_same_catalog_and_paired_role():
    _, rows = _classification()
    for bid in (2, 3):
        rows[bid].update(asset_id="art", internal_id="card", upgraded=bid == 3)
    index = {"cards": list(rows.values()), "sources": {"preserved": 1}}
    names = ["2_7.png", "3_7.png"]
    assert gallery._badge_refresh_targets(index, index, names) == {"2_7.png": (2, "card"), "3_7.png": (3, "card")}
    for bad in ([], names[::-1], names[:1], names * 2, ["2_7.png", "3_8.png"], ["2.png", "3.png"], ["4_7.png", "5_7.png"]):
        with pytest.raises(gallery.GalleryValidationError):
            gallery._badge_refresh_targets(index, index, bad)
    with pytest.raises(gallery.GalleryValidationError, match="classification"):
        gallery._badge_refresh_targets(index, dict(index, sources={}), names)
    rows[3]["upgraded"] = False
    with pytest.raises(gallery.GalleryValidationError, match="normal/"):
        gallery._badge_refresh_targets(index, index, names)
    with pytest.raises(gallery.GalleryValidationError, match="activation set"):
        gallery._check_transition(rows, rows, [4, 5])


def test_additional_badge_requires_exactly_one_existing_native_pair_and_a_distinct_view():
    _, rows = _classification()
    for bid in (2, 3):
        rows[bid].update(asset_id="art", internal_id="card", upgraded=bid == 3)
    index = {"cards": list(rows.values())}
    names = ["2.v2.png", "3.v2.png"]
    targets = gallery._badge_refresh_targets(index, index, names, adding=True)
    assert targets == {"2.v2.png": (2, "card"), "3.v2.png": (3, "card")}
    for bad in (names[:1], names * 2, names[::-1], ["2_1.png", "3_1.png"], ["2.png", "3.png"],
                ["2.v2.png", "3.v3.png"], ["4.v2.png", "5.v2.png"]):
        with pytest.raises(gallery.GalleryValidationError):
            gallery._badge_refresh_targets(index, index, bad, adding=True)
    with pytest.raises(gallery.GalleryValidationError):
        gallery._badge_refresh_targets(index, index, names)
    rows[3]["asset_id"] = "other"
    with pytest.raises(gallery.GalleryValidationError, match="normal/"):
        gallery._badge_refresh_targets(index, index, names, adding=True)


def test_additional_badge_preserves_every_original_including_disabled_and_live_rows():
    old = dict(business_ids=np.array([2, 3, 1, 4]), visual_group_ids=np.array(["pair", "pair", "live", "held"]),
               reference_names=np.array(["2.png", "3.png", "L0001", "T0004"], dtype="U12"),
               reference_enabled=np.array([True, True, True, False]),
               top_coarse=np.zeros((4, 8, 16, 3), np.uint8), green_masks=np.zeros((4, 96, 96), np.uint8))
    old["top_coarse"][0] = 15
    new = {key: v[[0, 1, 0, 1, 2, 3]] for key, v in old.items()}
    new["reference_names"][2:4] = ["2.v2.png", "3.v2.png"]
    new["top_coarse"][2], new["top_coarse"][3] = 9, 10
    names = {"2.v2.png": (2, "pair"), "3.v2.png": (3, "pair")}
    gallery._verify_badge_additions(old, new, names, 1)
    with pytest.raises(gallery.GalleryValidationError):
        gallery._verify_badge_additions(old, new, names, 2)
    for key, index, value in (("business_ids", 3, 2), ("visual_group_ids", 2, "live"),
                              ("reference_names", 2, "3.v2.png"), ("reference_enabled", 3, False),
                              ("reference_enabled", 5, True), ("green_masks", 0, 1), ("top_coarse", 5, 1),
                              ("top_coarse", 2, 15), ("top_coarse", 3, 9), ("reference_names", 4, "L0002")):
        bad = copy.deepcopy(new)
        bad[key][index] = value
        with pytest.raises(gallery.GalleryValidationError):
            gallery._verify_badge_additions(old, bad, names, 1)
    with pytest.raises(gallery.GalleryValidationError):
        gallery._verify_badge_additions(old, {key: arr[:-1] for key, arr in new.items()}, names, 1)


def test_refresh_cannot_hide_changes_to_a_mask_embedding_or_neighbor():
    before = dict(business_ids=np.array([2, 3, 2, 4]), reference_enabled=np.array([True, True, True, False]),
                  visual_group_ids=np.array(["card"] * 3 + ["held"]), reference_names=np.array(["2_7.png", "3_7.png", "2.png", "T0004"]),
                  top_coarse=np.zeros((4, 8, 16, 3), np.uint8), green_masks=np.zeros((4, 96, 96), np.uint8))
    after = copy.deepcopy(before)
    after["top_coarse"][:2] = 9
    after["green_masks"][:2] = 1
    targets = {"2_7.png": (2, "card"), "3_7.png": (3, "card")}
    gallery._verify_refresh_rows(before, after, targets)
    with pytest.raises(gallery.GalleryValidationError, match="identity"):
        gallery._verify_refresh_rows(before, after, dict(targets, **{"3_7.png": (2, "card")}))
    with pytest.raises(gallery.GalleryValidationError, match="approved names"):
        gallery._verify_refresh_rows(before, before, targets)
    for field, i, value in (("top_coarse", 2, 1), ("green_masks", 3, 1), ("reference_enabled", 3, True),
                            ("business_ids", 0, 3), ("reference_names", 1, "3_6.png"), ("visual_group_ids", 1, "other")):
        bad = copy.deepcopy(after)
        bad[field][i] = value
        with pytest.raises(gallery.GalleryValidationError):
            gallery._verify_refresh_rows(before, bad, targets)
    for field in ("embeddings", "upgrade_markers", "upgrade_marker_indices"):
        with pytest.raises(gallery.GalleryValidationError, match="retained"):
            gallery._verify_refresh_rows({field: np.zeros(1)}, {field: np.ones(1)}, {})


def test_retained_p_item_pairs_must_be_recognized_as_disabled():
    marker = {"rule_version": "catalog-only-blank-reference-v1", "reference_enabled": False}
    index = {
        "temporary_missing_references": {
            **marker, "status": "USER_AUTHORIZED_TEMPORARY_MISSING_REFERENCES", "business_ids": [532, 533],
        },
        "items": [
            {
                "business_id": bid, "name": "道具" + ("+" if bid == 533 else ""), "upgraded": bid == 533,
                "plan": "anomaly", "kind": "p_idol", "reference_available": False, "paired_business_id": partner,
                "source": {
                    "catalog_plan": "anomaly", "catalog_mode": "stage", "catalog_source_type": "pIdol",
                    "catalog_p_idol_id": 172, "catalog_rarity": "SSR", "official": None,
                    "official_mapping": "catalog_only_temporary_missing_reference",
                    "temporary_missing_reference": {**marker, "reason": "VERIFIED_IDENTITY_AND_UI_PENDING"},
                },
            }
            for bid, partner in ((532, 533), (533, 532))
        ],
    }
    gallery._check_p_item_exclusions(index, [])
    for patch in ({"paired_business_id": 716}, {"paired_business_id": None}, {"upgraded": True}, {"reference_available": True}):
        bad = copy.deepcopy(index)
        bad["items"][0].update(patch)
        with pytest.raises(gallery.GalleryValidationError, match="disabled pairs"):
            gallery._check_p_item_exclusions(bad, [])


def test_retained_tops_items_cannot_fall_back_to_unknown_kind():
    active = dict(id=696, name="TOPS", mode="stage", sourceType="tops", pIdolId="", plan="sense", rarity="SR", upgraded=False)
    row = {
        "business_id": 696, "name": "TOPS", "plan": "sense", "upgraded": False, "kind": "other",
        "reference_available": False, "paired_business_id": None,
        "source": dict(catalog_plan="sense", catalog_mode="stage", catalog_source_type="tops", catalog_rarity="SR", catalog_p_idol_id=None),
    }
    gallery._check_p_item_exclusions({"items": [row]}, [active])
    gallery._check_p_item_exclusions({"items": []}, [{**active, "mode": "produce"}])
    for items in ([], [dict(row, kind="p_idol")], [dict(row, name="old")], [dict(row, paired_business_id=532)],
                  [dict(row, reference_available=True)], [dict(row, plan="logic")]):
        with pytest.raises(gallery.GalleryValidationError, match="TOPS P-item"):
            gallery._check_p_item_exclusions({"items": items}, [active])


def test_confirmed_text_does_not_enable_missing_images(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    coverage = {"manifest_sha256": "manifest", "gallery_sha256": "gallery"}
    (folder / "p_item_classification.json").write_text(json.dumps({"gallery_coverage": coverage}))
    (folder / "p_item_detail_text.json").write_text(json.dumps({"rows": [{"id": 1}, {"id": 3}]}))
    entry = {"manifest_sha256": "manifest", "temporary_missing_references": {"business_ids": [2, 3]}}
    manifest = {"reference_gallery": {"sha256": "gallery"}}
    text = {"temporary_missing_ids": [2], "missing_ids": [], "binding_mismatch_ids": []}
    release._validate_retained_p_item_coverage(tmp_path, manifest, entry, text)
    for changed in ({"temporary_missing_ids": [2, 3]}, {"missing_ids": [1]}, {"binding_mismatch_ids": [3]}):
        with pytest.raises(release.ReleaseBuildError, match="text exceptions"):
            release._validate_retained_p_item_coverage(tmp_path, manifest, entry, {**text, **changed})
    entry["manifest_sha256"] = "another"
    with pytest.raises(release.ReleaseBuildError, match="gallery differs"):
        release._validate_retained_p_item_coverage(tmp_path, manifest, entry, text)
