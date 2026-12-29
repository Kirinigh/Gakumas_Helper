"""Keep disabled placeholders and unrelated active references intact across updates."""

from __future__ import annotations

import json
import shutil
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("temporary_card_placeholders", ROOT / "tools/card-embedding/append_temporary_card_placeholders.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
REVISION = "a" * 40


def retained_gap_inputs(tmp_path):
    args, old, _, catalog = make_inputs(tmp_path)
    parent = args["output"]
    TOOL.build(**args)
    old_raw = tmp_path / "old-raw"
    shutil.copytree(args["base_root"], old_raw)
    legend = dict(id=5, name="Real legend", upgraded=False, plan="anomaly", rarity="L", type="mental", sourceType="pIdol", pIdolId=147, actions="verified source")
    accepted = catalog[:2] + [legend]
    TOOL.write(args["catalog"], catalog + [legend])
    TOOL.write(args["accepted_catalog"], accepted)
    old["cards"].append(dict(business_id=5, name=legend["name"], upgraded=False, internal_id="official:5", asset_id="art:5", plan="anomaly", rarity="L", kind="other", source={"real_legend": True}))
    old["sources"]["catalog_sha256"] = TOOL.sha(args["accepted_catalog"])
    TOOL.write(args["classification_path"], old)
    for root in (args["base_root"], args["arena_root"], args["badge_root"]):
        manifest = TOOL.read(root / "manifest.json")
        with np.load(root / "gallery.npz", allow_pickle=False) as payload:
            arrays = {k: payload[k].copy() for k in payload.files}
        for key, value in list(arrays.items()):
            extra = value[:1].copy()
            if key == "class_names":
                extra[:] = "5"
            elif key == "card_ids":
                extra[:] = "5"
            elif key == "business_ids":
                extra[:] = 5
            elif key == "visual_group_ids":
                extra[:] = "real:5"
            elif key == "reference_names":
                extra[:] = "R0005"
            arrays[key] = np.concatenate((value, extra), axis=0)
        np.savez_compressed(root / "gallery.npz", **arrays)
        manifest["gallery"]["sha256"] = TOOL.sha(root / "gallery.npz")
        if "class_names" in arrays:
            TOOL.write(root / "classes.json", arrays["class_names"].tolist())
            manifest["gallery"]["class_table_sha256"] = TOOL.sha(root / "classes.json")
        TOOL.write(root / "manifest.json", manifest)
    args["output"] = tmp_path / "retained"
    args["retained_placeholder_roots"] = [parent / name for name in ("skill-base", "skill-arena", "badge-reference")]
    args["retained_classification_path"] = parent / "skill_card_classification.json"
    return args, old_raw


def test_retained_disabled_proof_allows_real_single_legend_above_gap_without_reencoding(tmp_path):
    args, _ = retained_gap_inputs(tmp_path)
    class NoPlaceholderEncoder:
        def __init__(self, *args, **kwargs):
            raise AssertionError("retained disabled rows must not be encoded again")
    args["embedder_factory"] = NoPlaceholderEncoder
    result = TOOL.build(**args)
    assert [r["business_id"] for r in result["cards"]] == [1, 2, 3, 4, 5]
    assert result["cards"][-1]["kind"] == "other" and result["cards"][-1]["rarity"] == "L"
    retained = TOOL.read(args["retained_classification_path"])
    assert result["cards"][:4] == retained["cards"]
    assert result["sources"]["temporary_placeholder_catalog"] == retained["sources"]["temporary_placeholder_catalog"]
    for name in ("skill-base", "skill-arena", "badge-reference"):
        with np.load(args["output"] / name / "gallery.npz", allow_pickle=False) as payload:
            key = "card_ids" if "card_ids" in payload else "business_ids"
            assert list(map(int, payload[key])) == [1, 2, 5, 3, 4]
            assert payload["reference_enabled"].tolist() == [True, True, True, False, False]
        manifest = TOOL.read(args["output"] / name / "manifest.json")
        assert manifest["build"]["retained_disabled_reference_proof"]["disabled_business_ids"] == [3, 4]


def disabled_suffix_args(tmp_path):
    args, _, _, catalog = make_inputs(tmp_path)
    parent = args["output"]
    TOOL.build(**args)
    suffix = [
        dict(row, id=row["id"] + 2, sourceType="tops", name="α" + ("+" if row["upgraded"] else ""))
        for row in catalog[-2:]
    ]
    previous = args["catalog"]
    args.update(
        retained_placeholder_roots=[parent / name for name in ("skill-base", "skill-arena", "badge-reference")],
        retained_classification_path=parent / "skill_card_classification.json",
        retained_catalog=previous, catalog=tmp_path / "next.json", catalog_revision="b" * 40,
        output=tmp_path / "extended",
    )
    TOOL.write(args["catalog"], catalog + suffix)
    return args


def test_disabled_suffix_preserves_both_disabled_and_active_rows(tmp_path):
    args = disabled_suffix_args(tmp_path)
    before = TOOL.read(args["retained_classification_path"])
    result = TOOL.build(**args)
    assert result["cards"][:4] == before["cards"]
    assert result["sources"] == before["sources"]
    for root in args["retained_placeholder_roots"]:
        new = args["output"] / root.name
        manifest = TOOL.read(new / "manifest.json")
        current = manifest["build"]["current_catalog_source"]
        assert current["sha256"] == TOOL.sha(args["catalog"]) and current["revision"] == "b" * 40
        refs = manifest["source"]["temporary_placeholders"]["references"]
        assert refs[:2] == TOOL.read(root / "manifest.json")["source"]["temporary_placeholders"]["references"]
        assert all(ref["catalog"] == current for ref in refs[2:])
        assert all(row["source"]["temporary_placeholder"]["catalog"] == current for row in result["cards"][4:])
        with np.load(root / "gallery.npz") as old, np.load(new / "gallery.npz") as after:
            for k in old.files:
                np.testing.assert_array_equal(after[k][:4], old[k], strict=True)
            assert after["reference_enabled"].tolist() == [True] * 2 + [False] * 4
    # A further append must retain the first suffix's own catalog binding.
    args.update(retained_placeholder_roots=[args["output"] / r.name for r in args["retained_placeholder_roots"]],
                retained_classification_path=args["output"] / "skill_card_classification.json",
                retained_catalog=args["catalog"], catalog=tmp_path / "third.json", catalog_revision="c" * 40,
                output=tmp_path / "third")
    prior = TOOL.read(args["retained_catalog"])
    TOOL.write(args["catalog"], prior + [dict(r, id=r["id"] + 2, name="β" + r["name"]) for r in prior[-2:]])
    assert TOOL.build(**args)["cards"][:6] == result["cards"]


@pytest.mark.parametrize(("case", "message"), [
    ("no_proof", "delta differs"),
    ("wrong_binding", "parent catalog"),
    ("changed", "retained catalog prefix"),
    ("missing_plus", "complete pairs"),
    ("bad_group", "invalid disabled pair"),
    ("two_owners", "invalid disabled pair"),
    ("owner", "invalid TOPS"),
    ("bad_source", "invalid catalog source"),
    ("different_parent", "validated active parent"),
])
def test_disabled_suffix_rejects_unproven_or_changed_input(tmp_path, case, message):
    args = disabled_suffix_args(tmp_path)
    rows = TOOL.read(args["catalog"])
    if case == "no_proof":
        args.pop("retained_catalog")
    elif case == "wrong_binding":
        with args["retained_catalog"].open("ab") as stream:
            stream.write(b" ")
    elif case == "changed":
        rows[2]["actions"] = "edited"
    elif case == "missing_plus":
        rows.pop()
    elif case == "bad_group":
        rows[-1]["type"] = "active"
    elif case == "two_owners":
        rows[-2].update(sourceType="pIdol", pIdolId=101)
        rows[-1].update(sourceType="pIdol", pIdolId=102)
    elif case == "owner":
        rows[-1]["pIdolId"] = 19
    elif case == "bad_source":
        rows[-1]["sourceType"] = "unknown"
    else:
        with (args["base_root"] / "manifest.json").open("ab") as stream:
            stream.write(b" ")
    TOOL.write(args["catalog"], rows)
    with pytest.raises(ValueError, match=message):
        TOOL.build(**args)


def partial_pair_inputs(tmp_path, promoted=(5, 6)):
    args, old, arrays, catalog = make_inputs(tmp_path, new_count=6)
    parent = args["output"]
    TOOL.build(**args)
    accepted = [r for r in catalog if r["id"] <= 2 or r["id"] in promoted]
    TOOL.write(args["accepted_catalog"], accepted)
    old["sources"]["catalog_sha256"] = TOOL.sha(args["accepted_catalog"])
    for r in accepted[2:]:
        old["cards"].append(dict(business_id=r["id"], name=r["name"], upgraded=r["upgraded"],
                                 internal_id="official:5", asset_id="art:5", source={}, **TOOL.labels(r)))
    TOOL.write(args["classification_path"], old)
    roots = (args["base_root"], args["arena_root"], args["badge_root"])
    for root, data in zip(roots, arrays, strict=True):
        manifest = TOOL.read(root / "manifest.json")
        for field, values in data.items():
            added = values[:len(promoted)].copy()
            if field in ("card_ids", "business_ids", "class_names"):
                added[:] = promoted
            elif field == "reference_names":
                added[:] = [f"R{n:04d}" for n in promoted]
            elif field == "visual_group_ids":
                added[:] = "official:5"
            elif field == "upgrade_counts":
                added[:] = [n - 5 for n in promoted]
            data[field] = np.concatenate((values, added))
        np.savez_compressed(root / "gallery.npz", **data)
        manifest["gallery"]["sha256"] = TOOL.sha(root / "gallery.npz")
        if "class_names" in data:
            TOOL.write(root / "classes.json", data["class_names"].tolist())
            manifest["gallery"]["class_table_sha256"] = TOOL.sha(root / "classes.json")
        TOOL.write(root / "manifest.json", manifest)
    args.update(output=tmp_path / "retained",
                retained_placeholder_roots=[parent / name for name in ("skill-base", "skill-arena", "badge-reference")],
                retained_classification_path=parent / "skill_card_classification.json")
    return args


def test_complete_pair_can_replace_middle_placeholders_without_changing_other_rows(tmp_path):
    args = partial_pair_inputs(tmp_path)
    parent = TOOL.read(args["retained_classification_path"])
    result = TOOL.build(**args)
    for card in result["cards"]:
        bid = card["business_id"]
        if bid in (5, 6):
            assert card["internal_id"] == "official:5"
            assert "temporary_placeholder" not in card["source"]
        else:
            assert card == parent["cards"][bid - 1]
    for root in args["retained_placeholder_roots"]:
        output = args["output"] / root.name
        with np.load(root / "gallery.npz") as before, np.load(output / "gallery.npz") as after:
            key = "card_ids" if "card_ids" in after else "business_ids"
            assert list(map(int, after[key])) == [1, 2, 5, 6, 3, 4, 7, 8]
            assert after["reference_enabled"].tolist() == [True] * 4 + [False] * 4
            for field in before.files:
                np.testing.assert_array_equal(before[field][[0, 1, 2, 3, 6, 7]], after[field][[0, 1, 4, 5, 6, 7]])
        assert TOOL.read(output / "manifest.json")["runtime"]["temporary_placeholder_business_ids"] == [3, 4, 7, 8]


def test_promoting_half_of_a_disabled_pair_is_rejected(tmp_path):
    args = partial_pair_inputs(tmp_path, (5,))
    with pytest.raises(ValueError, match="split a placeholder family"):
        TOOL.build(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("field, value", [("internal_id", None), ("asset_id", ""), ("internal_id", "another:5")])
def test_replacing_placeholders_requires_a_bound_native_pair(tmp_path, field, value):
    args = partial_pair_inputs(tmp_path)
    current = TOOL.read(args["classification_path"])
    current["cards"][-1][field] = value
    TOOL.write(args["classification_path"], current)
    with pytest.raises(ValueError, match="replacement"):
        TOOL.build(**args)
    assert not args["output"].exists()


def test_mismatched_upgrade_in_one_replacement_gallery_is_rejected(tmp_path):
    args = partial_pair_inputs(tmp_path)
    arena = args["arena_root"]
    with np.load(arena / "gallery.npz", allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["upgrade_counts"][-1] = 0
    np.savez_compressed(arena / "gallery.npz", **arrays)
    manifest = TOOL.read(arena / "manifest.json")
    manifest["gallery"]["sha256"] = TOOL.sha(arena / "gallery.npz")
    TOOL.write(arena / "manifest.json", manifest)
    with pytest.raises(ValueError, match="replacement upgrade state"):
        TOOL.build(**args)
    assert not args["output"].exists()


def test_sparse_accepted_catalog_still_fails_without_retained_proof(tmp_path):
    args, _ = retained_gap_inputs(tmp_path)
    args.pop("retained_placeholder_roots")
    args.pop("retained_classification_path")
    with pytest.raises(ValueError, match="contiguous"):
        TOOL.build(**args)


def test_badge_refresh_is_separate_from_suffix_or_activation(tmp_path):
    args = disabled_suffix_args(tmp_path)
    args["badge_refresh_manifest"] = tmp_path / "unread.json"
    with pytest.raises(ValueError, match="unchanged catalog"):
        TOOL.build(**args)
    args.pop("retained_catalog")
    with pytest.raises(ValueError, match="placeholder delta"):
        TOOL.build(**args)
    assert not args["output"].exists()


def test_extra_fixed_pair_cannot_also_refresh_existing_references(tmp_path):
    args = disabled_suffix_args(tmp_path)
    args["badge_addition_manifest"] = tmp_path / "additional.json"
    with pytest.raises(ValueError, match="unchanged catalog"):
        TOOL.build(**args)
    args["badge_refresh_manifest"] = tmp_path / "replacement.json"
    with pytest.raises(ValueError, match="add and replace"):
        TOOL.build(**args)
    assert not args["output"].exists()


def test_additional_badges_verify_both_new_pngs_and_keep_the_live_and_disabled_suffixes():
    from types import SimpleNamespace

    old = dict(business_ids=np.array([1, 2, 7, 8]), visual_group_ids=np.array(["pair", "pair", "live", "held"]),
               reference_names=np.array(["1.png", "2.png", "L0001", "T0008"], dtype="U12"),
               top_coarse=np.zeros((4, 8, 16, 3), np.uint8), green_masks=np.zeros((4, 96, 96), np.uint8),
               reference_enabled=np.array([True, True, True, False]))
    old["top_coarse"][2:] = 17
    proof = dict(arrays=old, flags=old["reference_enabled"], ids=old["business_ids"],
                 manifest={"source": {"live_reference_updates": [{"added_reference_count": 1}]}})
    current = {key: old[key][[0, 1, 0, 1, 2]] for key in TOOL.REFERENCE_KEYS}
    names = ["1.v2.png", "2.v2.png"]
    current["reference_names"][2:4] = names
    current["top_coarse"][2], current["top_coarse"][3] = 3, 4
    current["green_masks"][2] = 1
    extra = [SimpleNamespace(reference_name=name, business_id=i + 1, visual_group_id="pair",
                             top_coarse=current["top_coarse"][i + 2].copy(),
                             green_mask=current["green_masks"][i + 2].copy()) for i, name in enumerate(names)]
    assert TOOL.verify_extra_badge_rows(current, proof, extra) == names
    result = TOOL.append_retained_disabled(current, proof, [{"id": 8}])
    for key in old:
        assert result[key][[0, 1, 4, 5]].tobytes() == old[key].tobytes()
    assert result["reference_enabled"].tolist() == [True] * 5 + [False]
    for field, pos, value in (("reference_names", 2, "1_2.png"), ("top_coarse", 3, 3),
                              ("top_coarse", 0, 11), ("green_masks", 2, 0), ("business_ids", 3, 1),
                              ("visual_group_ids", 3, "live"), ("green_masks", 4, 1)):
        changed = {key: arr.copy() for key, arr in current.items()}
        changed[field][pos] = value
        with pytest.raises(ValueError, match="additional badge"):
            TOOL.verify_extra_badge_rows(changed, proof, extra)


def test_refresh_reproduces_only_existing_paired_png_features():
    from types import SimpleNamespace

    cards = {bid: dict(internal_id="card", asset_id="art", upgraded=bid == 2) for bid in (1, 2)}
    old = dict(business_ids=np.array([1, 2, 1, 3]), visual_group_ids=np.array(["card"] * 3 + ["held"]),
               reference_names=np.array(["1_6.png", "2_6.png", "1.png", "T0003"]),
               top_coarse=np.zeros((4, 8, 16, 3), np.uint8), green_masks=np.zeros((4, 96, 96), np.uint8),
               reference_enabled=np.array([True, True, True, False]))
    proof = dict(arrays=old, flags=old["reference_enabled"], ids=old["business_ids"])
    arrays = {key: old[key][:3].copy() for key in TOOL.REFERENCE_KEYS}
    arrays["top_coarse"][:2] = 7
    arrays["green_masks"][:2] = 1
    refs = [SimpleNamespace(reference_name=f"{n}_6.png", class_name=f"{n}_6", business_id=n, visual_group_id="card",
                            top_coarse=arrays["top_coarse"][n-1].copy(), green_mask=arrays["green_masks"][n-1].copy())
            for n in (1, 2)]
    updates = TOOL.verify_badge_rows(arrays, proof, cards, refs)
    result = TOOL.append_retained_disabled(arrays, proof, [{"id": 3}], badge_updates=updates)
    assert set(updates) == {"1_6.png", "2_6.png"}
    for key in old:
        assert result[key][2:].tobytes() == old[key][2:].tobytes()
    assert not old["top_coarse"].any()
    with pytest.raises(ValueError, match="complete changed"):
        TOOL.verify_badge_rows(arrays, proof, cards, refs[:1])
    with pytest.raises(ValueError, match="complete changed"):
        TOOL.verify_badge_rows(arrays, proof, {**cards, 2: dict(cards[2], asset_id="other")}, refs)
    arrays["green_masks"][0] = 0
    with pytest.raises(ValueError, match="verified PNG"):
        TOOL.verify_badge_rows(arrays, proof, cards, refs)
    arrays["green_masks"][0] = 1
    arrays["top_coarse"][2] = 9
    with pytest.raises(ValueError, match="retained active top_coarse"):
        TOOL.append_retained_disabled(arrays, proof, [{"id": 3}], badge_updates=updates)
    arrays["reference_names"][:2] = arrays["reference_names"][:2][::-1]
    with pytest.raises(ValueError, match="identities or order"):
        TOOL.verify_badge_rows(arrays, proof, cards, refs)


def test_retained_proof_rejects_changed_old_active_reference(tmp_path):
    args, _ = retained_gap_inputs(tmp_path)
    root = args["base_root"]
    with np.load(root / "gallery.npz", allow_pickle=False) as payload:
        arrays = {k: payload[k].copy() for k in payload.files}
    arrays["upgrade_markers"][0, 0, 0, 0] += 1
    np.savez_compressed(root / "gallery.npz", **arrays)
    manifest = TOOL.read(root / "manifest.json")
    manifest["gallery"]["sha256"] = TOOL.sha(root / "gallery.npz")
    TOOL.write(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="retained active upgrade_markers changed"):
        TOOL.build(**args)


def test_gap_proof_requires_exact_disabled_ids_and_unchanged_base_arrays(tmp_path):
    args, old_raw = retained_gap_inputs(tmp_path)
    import sys
    sys.path.insert(0, str(ROOT / "tools/card-embedding"))
    from disabled_reference_proof import validate_gap_proof
    kwargs = dict(base_ids=[1, 2], gap_ids={3, 4}, base_gallery_manifest_path=old_raw / "manifest.json")
    evidence = validate_gap_proof(args["retained_placeholder_roots"][0], **kwargs)
    assert evidence["disabled_business_ids"] == [3, 4]
    with pytest.raises(ValueError, match="exactly"):
        validate_gap_proof(args["retained_placeholder_roots"][0], **{**kwargs, "gap_ids": {3}})
    with pytest.raises(ValueError, match="enabled IDs"):
        validate_gap_proof(args["retained_placeholder_roots"][0], **{**kwargs, "base_ids": [1]})


def test_interior_restoration_requires_complete_disabled_family_and_original_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ROOT / "tools/card-embedding"))
    from disabled_reference_proof import validate_gap_proof

    args, _ = retained_gap_inputs(tmp_path)
    TOOL.build(**args)
    root = args["output"] / "skill-base"
    kwargs = dict(base_ids=[1, 2, 5], gap_ids=set(), base_gallery_manifest_path=args["base_root"] / "manifest.json")
    normal = SimpleNamespace(name="New 3", upgraded=False)
    plus = SimpleNamespace(name="New 3+", upgraded=True)
    pair = {3: normal, 4: plus}
    evidence = validate_gap_proof(root, replacements=pair, **kwargs)
    assert evidence["disabled_business_ids"] == [3, 4]
    assert evidence["enabled_business_ids"] == [1, 2, 5]
    assert evidence["gallery_sha256"] == json.loads((root / "manifest.json").read_bytes())["gallery"]["sha256"]
    for invalid, reason in (
        ({3: normal}, "split"),
        ({**pair, 5: normal}, "disabled IDs only"),
        ({**pair, 6: normal}, "disabled IDs only"),
        ({**pair, 3: SimpleNamespace(name="renamed", upgraded=False)}, "identity"),
        ({**pair, 4: SimpleNamespace(name=plus.name, upgraded=False)}, "upgrade"),
    ):
        with pytest.raises(ValueError, match=reason):
            validate_gap_proof(root, replacements=invalid, **kwargs)
    with pytest.raises(ValueError, match="unrelated gaps"):
        validate_gap_proof(root, replacements=pair, **{**kwargs, "gap_ids": {6}})


def test_dataset_source_gap_requires_actual_disabled_parent_not_arbitrary_sparse_ids(tmp_path):
    args, old_raw = retained_gap_inputs(tmp_path)
    spec = importlib.util.spec_from_file_location("gap_source_fixture", ROOT / "tests/test_card_embedding_extension_dataset.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    case = fixtures.ExtensionDatasetMaterializerTests()
    case.setUp()
    try:
        rows = TOOL.read(case.paths["catalog_path"])
        rows = rows[:2] + [{**rows[2], "id": 5, "rarity": "L"}]
        TOOL.write(case.paths["catalog_path"], rows)
        TOOL.write(case.paths["pcard_path"], TOOL.read(case.paths["pcard_path"])[:3])
        shutil.copyfile(case.paths["fixed_icon_root"] / "3.png", case.paths["fixed_icon_root"] / "5.png")
        base = TOOL.read(case.paths["base_gallery_manifest_path"])
        raw = TOOL.read(old_raw / "manifest.json")
        shutil.copyfile(old_raw / "gallery.npz", case.root / "proof-base.npz")
        base["gallery"] = {"path": "proof-base.npz", "sha256": raw["gallery"]["sha256"]}
        base["model"] = raw["model"]
        TOOL.write(case.paths["base_gallery_manifest_path"], base)
        with pytest.raises(fixtures.MATERIALIZER.ExtensionDatasetError, match="contiguous"):
            case._build("without-proof")
        result = case._build("with-proof", disabled_reference_proof_root=args["retained_placeholder_roots"][0], catalog_repository="https://github.com/unoeins/gakumas-tools")
        assert result.extension_business_ids == (5,)
        assert result.manifest["sources"]["disabled_reference_gap_proof"]["disabled_business_ids"] == [3, 4]
        assert result.manifest["sources"]["catalog"]["repository"] == "https://github.com/unoeins/gakumas-tools"
    finally:
        case.tearDown()


def test_retained_parent_role_must_match_each_output_component(tmp_path):
    args, _ = retained_gap_inputs(tmp_path)
    args["retained_placeholder_roots"][:2] = reversed(args["retained_placeholder_roots"][:2])
    # The retained index can reject swapped roles before component copying.
    with pytest.raises(ValueError, match="component role|bound to the supplied parent components"):
        TOOL.build(**args)


def test_declared_disabled_id_cannot_have_any_enabled_reference(tmp_path):
    args, _ = retained_gap_inputs(tmp_path)
    root = args["retained_placeholder_roots"][0]
    with np.load(root / "gallery.npz", allow_pickle=False) as payload:
        arrays = {k: payload[k].copy() for k in payload.files}
    arrays["reference_enabled"][2] = True
    np.savez_compressed(root / "gallery.npz", **arrays)
    manifest = TOOL.read(root / "manifest.json")
    manifest["gallery"]["sha256"] = TOOL.sha(root / "gallery.npz")
    TOOL.write(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="disabled proof"):
        TOOL.build(**args)


def test_retained_classification_must_bind_all_three_parent_components(tmp_path):
    args, _ = retained_gap_inputs(tmp_path)
    old = TOOL.read(args["retained_classification_path"])
    old["gallery_coverage"][1]["manifest_sha256"] = "A" * 64
    TOOL.write(args["retained_classification_path"], old)
    with pytest.raises(ValueError, match="not bound"):
        TOOL.build(**args)


def test_accepted_hash_bound_overlay_keeps_identity_but_rejects_changed_native_id(tmp_path):
    spec = importlib.util.spec_from_file_location("overlay_source_fixture", ROOT / "tests/test_card_embedding_extension_dataset.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    case = fixtures.ExtensionDatasetMaterializerTests()
    case.setUp()
    try:
        original = case.paths["base_dataset_manifest_path"]
        overlay = case.root / "overlay"
        shutil.copytree(original.parent, overlay)
        latest = overlay / original.name
        definition = TOOL.read(latest)
        definition["dataset_revision"] = "identity-preserving-ui-refresh"
        TOOL.write(latest, definition)
        gallery = TOOL.read(case.paths["base_gallery_manifest_path"])
        gallery["source"].update(dataset_manifest_mode="EXTENSION", dataset_manifest_sha256=TOOL.sha(latest))
        gallery["build"] = {"base_dataset_lineage_manifest_sha256s": [TOOL.sha(original)]}
        rows = fixtures.MATERIALIZER._load_base_crosswalk_lineage(gallery, [original, latest])
        assert set(rows) == {1, 2}
        crosswalk = latest.parent / definition["mapping"]["crosswalk_path"]
        changed = TOOL.read(crosswalk)
        changed[0]["internal_id"] = "wrong-native-family"
        TOOL.write(crosswalk, changed)
        definition["mapping"]["crosswalk_sha256"] = TOOL.sha(crosswalk)
        TOOL.write(latest, definition)
        gallery["source"]["dataset_manifest_sha256"] = TOOL.sha(latest)
        with pytest.raises(fixtures.MATERIALIZER.ExtensionDatasetError, match="overlay identity changed"):
            fixtures.MATERIALIZER._load_base_crosswalk_lineage(gallery, [original, latest])
    finally:
        case.tearDown()


class FakeEmbedder:
    def __init__(self, path, *, expected_model_sha256, source_color_order):
        assert TOOL.sha(path) == expected_model_sha256
        assert source_color_order == "RGB"

    def embed(self, image, box):
        assert image.shape == (130, 130, 3) and box == (0, 0, 130, 130)
        return np.ones(128, dtype=np.float32) / np.sqrt(128)


def make_inputs(tmp_path, *, accepted_count=2, new_count=2):
    assert accepted_count % 2 == new_count % 2 == 0
    accepted = [dict(id=i, name=f"Existing {i}", upgraded=False, plan="free", rarity="N", type="active", sourceType="produce", pIdolId="", actions="old actions") for i in range(1, accepted_count + 1)]
    new = []
    for first in range(accepted_count + 1, accepted_count + new_count + 1, 2):
        for upgraded in (False, True):
            new.append(dict(id=first + int(upgraded), name=f"New {first}" + ("+" if upgraded else ""), upgraded=upgraded, plan="logic", rarity="R", type="mental", sourceType="produce", pIdolId="", actions="unverified preview"))
    accepted_path, catalog_path = tmp_path / "accepted.json", tmp_path / "catalog.json"
    TOOL.write(accepted_path, accepted)
    TOOL.write(catalog_path, accepted + new)
    old_cards = [dict(business_id=r["id"], name=r["name"], upgraded=False, internal_id=f"official:{r['id']}", asset_id=f"art:{r['id']}", plan="free", rarity="N", kind="other", source={"opaque_history": {"unchanged": r["id"]}}) for r in accepted]
    old = dict(schema_version=1, revision="accepted", status="OFFLINE_VALIDATED", sources={"catalog_sha256": TOOL.sha(accepted_path), "dataset_history": ["unchanged"]}, facets={"plan": {k: k for k in TOOL.PLANS}, "kind": {k: k for k in ("p_idol", "support", "basic", "other")}, "rarity": {k: k for k in TOOL.RARITIES}}, cards=old_cards, runtime_filtering_enabled=False)
    classification = tmp_path / "classification.json"
    TOOL.write(classification, old)
    original_arrays = []
    roots = []
    for name, embedding in (("base", True), ("arena", True), ("badge", False)):
        root = tmp_path / name
        root.mkdir()
        roots.append(root)
        ids = np.arange(1, accepted_count + 1)
        groups = np.asarray([f"existing:{i}" for i in ids], dtype="U32")
        if embedding:
            arrays = dict(embeddings=np.repeat(np.ones((1, 128), dtype=np.float32) / np.sqrt(128), accepted_count, axis=0), class_names=np.asarray(list(map(str, ids)), dtype="U8"), card_ids=np.asarray(list(map(str, ids)), dtype="U3"), visual_group_ids=groups, upgrade_counts=np.zeros(accepted_count, dtype=np.int8), upgrade_markers=np.zeros((accepted_count, 24, 24, 3), dtype=np.float32))
        else:
            arrays = dict(business_ids=ids.astype(np.int16), visual_group_ids=groups, reference_names=np.asarray([f"R{i:04d}" for i in ids], dtype="U10"), top_coarse=np.zeros((accepted_count, 8, 16, 3), dtype=np.uint8), green_masks=np.zeros((accepted_count, 96, 96), dtype=np.uint8))
        original_arrays.append(arrays)
        np.savez_compressed(root / "gallery.npz", **arrays)
        manifest = dict(schema_version=1, component=name, gallery=dict(path="gallery.npz", sha256=TOOL.sha(root / "gallery.npz")), runtime={"minimum_margin": 0.75, "reference_rule_version": "task095-provisional-shared-identity-v1"}, source={"opaque_history": "retain", "business_card_id_count": accepted_count}, promotion={"old_conclusion": "PASS"}, evaluation={"status": "PASS"}, production_handoff={"status": "READY_WITH_REAL_SAMPLES_PENDING"})
        if embedding:
            TOOL.write(root / "classes.json", arrays["class_names"].tolist())
            (root / "model.onnx").write_bytes((name + " model unchanged").encode())
            manifest["model"] = dict(path="model.onnx", sha256=TOOL.sha(root / "model.onnx"))
            manifest["gallery"].update(class_table_path="classes.json", class_table_sha256=TOOL.sha(root / "classes.json"))
        TOOL.write(root / "manifest.json", manifest)
    return dict(catalog=catalog_path, accepted_catalog=accepted_path, classification_path=classification, base_root=roots[0], arena_root=roots[1], badge_root=roots[2], output=tmp_path / "candidate", catalog_revision=REVISION, embedder_factory=FakeEmbedder), old, original_arrays, accepted + new


@pytest.mark.parametrize("accepted_count,new_count", [(2, 2), (886, 22)])
def test_complete_catalog_preserves_rows_and_disables_only_appended_references(tmp_path, accepted_count, new_count):
    args, old, original, catalog = make_inputs(tmp_path, accepted_count=accepted_count, new_count=new_count)
    result = TOOL.build(**args)
    assert result["cards"][:accepted_count] == old["cards"]
    assert [row["business_id"] for row in result["cards"]] == list(range(1, accepted_count + new_count + 1))
    assert result["status"] == TOOL.STATUS and not result["runtime_filtering_enabled"]
    for row in result["cards"][accepted_count:]:
        assert row["internal_id"] is row["asset_id"] is None
        assert row["source"]["official_plan"] is None
        assert row["source"]["temporary_placeholder"]["reference_enabled"] is False
    for facet, values in result["indexes"].items():
        assert sorted(i for ids in values.values() for i in ids) == list(range(1, len(catalog) + 1))
        assert all(result["counts"][facet][v] == len(ids) for v, ids in values.items())
    output_roots = [args["output"] / name for name in ("skill-base", "skill-arena", "badge-reference")]
    for position, root in enumerate(output_roots):
        manifest = TOOL.read(root / "manifest.json")
        assert manifest["schema_version"] == 2
        assert manifest["runtime"]["temporary_reference_rule_version"] == TOOL.RULE
        assert manifest["runtime"]["temporary_placeholder_business_ids"] == list(range(accepted_count + 1, len(catalog) + 1))
        assert manifest["runtime"]["minimum_margin"] == 0.75
        assert manifest["source"]["opaque_history"] == "retain"
        assert "promotion" not in manifest and "evaluation" not in manifest
        assert manifest["production_handoff"]["status"] == TOOL.STATUS
        input_root = (args["base_root"], args["arena_root"], args["badge_root"])[position]
        inherited = manifest["build"]["inherited_validation"]
        parent_manifest = root / inherited["manifest_path"]
        assert parent_manifest.read_bytes() == (input_root / "manifest.json").read_bytes()
        assert TOOL.sha(parent_manifest) == inherited["manifest_sha256"]
        assert inherited["gallery_sha256"] == TOOL.read(parent_manifest)["gallery"]["sha256"]
        assert inherited["row_count"] == accepted_count
        assert inherited["scope"] == "enabled_original_rows_only"
        assert inherited["array_relation"] == "EXACT_PREFIX"
        if position == 2:
            arena_manifest_path = args["output"] / "skill-arena/manifest.json"
            assert manifest["source"]["arena_component_manifest_sha256"] == TOOL.sha(arena_manifest_path)
            assert manifest["source"]["arena_gallery_sha256"] == TOOL.read(arena_manifest_path)["gallery"]["sha256"]
        with np.load(root / "gallery.npz", allow_pickle=False) as payload:
            for key, value in original[position].items():
                assert payload[key].dtype == value.dtype
                assert payload[key][:accepted_count].tobytes() == value.tobytes()
            mask = payload["reference_enabled"]
            assert mask.dtype == np.bool_ and mask.shape == (len(catalog),)
            assert mask[:accepted_count].all() and not mask[accepted_count:].any()
            assert len(set(payload["visual_group_ids"])) == accepted_count + new_count // 2
        if position < 2:
            old_root = args["base_root"] if position == 0 else args["arena_root"]
            assert (root / "model.onnx").read_bytes() == (old_root / "model.onnx").read_bytes()
    with Image.open(args["output"] / "temporary-card.png") as image:
        assert image.size == (130, 130) and image.mode == "RGB" and not image.info
    assert TOOL.read(args["catalog"]) == catalog
    assert catalog[-1]["actions"] == "unverified preview"


def test_decoded_identity_only_bound_when_actual_row_exists(tmp_path):
    args, _, _, _ = make_inputs(tmp_path)
    decoded = tmp_path / "master.json"
    TOOL.write(decoded, [dict(id="p_card-real-3", name="New 3", upgradeCount=0, assetId="img-real-3", planType="ProducePlanType_Plan2", rarity="ProduceCardRarity_R")])
    result = TOOL.build(**args, decoded_master=decoded)
    normal, upgraded = result["cards"][-2:]
    assert normal["internal_id"] == "p_card-real-3" and normal["asset_id"] == "img-real-3"
    assert normal["source"]["temporary_placeholder"]["official_identity_status"] == "FROZEN_DECODED_MASTER"
    assert upgraded["internal_id"] is upgraded["asset_id"] is None


def test_native_single_state_legend_can_follow_disabled_pairs(tmp_path):
    args, _, _, catalog = make_inputs(tmp_path)
    legend = dict(catalog[-2], id=5, name="Legend", rarity="L", sourceType="pIdol")
    TOOL.write(args["catalog"], [*catalog, legend])
    decoded = tmp_path / "master.json"
    native = dict(
        id="native-legend", name="Legend", upgradeCount=0, assetId="img-legend",
        planType="ProducePlanType_Plan2", rarity="ProduceCardRarity_Legend",
    )
    for records in ([], [native, dict(native, name="Legend+", upgradeCount=1)]):
        TOOL.write(decoded, records)
        with pytest.raises(ValueError, match="native single-state Legend"):
            TOOL.build(**args, decoded_master=decoded)
    TOOL.write(decoded, [native])
    result = TOOL.build(**args, decoded_master=decoded)
    card = result["cards"][-1]
    assert (card["business_id"], card["internal_id"], card["kind"], card["upgraded"]) == (5, "native-legend", "other", False)
    placeholder = card["source"]["temporary_placeholder"]
    assert placeholder["provisional_family_id"] == "provisional:5"
    assert placeholder["reference_enabled"] is False
    for name in ("skill-base", "skill-arena", "badge-reference"):
        manifest = TOOL.read(args["output"] / name / "manifest.json")
        assert manifest["runtime"]["temporary_placeholder_business_ids"] == [3, 4, 5]


def layered_badge_inputs(tmp_path):
    args, old, original, _ = make_inputs(tmp_path)
    base, arena, badge = (args[name] for name in ("base_root", "arena_root", "badge_root"))
    raw = arena / "preserved_base"
    raw.mkdir()
    for name in ("manifest.json", "gallery.npz", "classes.json"):
        shutil.copyfile(arena / name, raw / name)
    arena_manifest = TOOL.read(arena / "manifest.json")
    union = {key: np.concatenate((value, value[:1]), axis=0) for key, value in original[1].items()}
    union["class_names"] = np.asarray([*original[1]["class_names"], "1_full_ui"], dtype="U16")
    np.savez_compressed(arena / "gallery.npz", **union)
    TOOL.write(arena / "classes.json", union["class_names"].tolist())
    arena_manifest["gallery"].update(sha256=TOOL.sha(arena / "gallery.npz"),
                                     class_table_sha256=TOOL.sha(arena / "classes.json"))
    arena_manifest["build"] = dict(tool_contract="task095-arena-full-ui-union-v1",
                                  base_manifest_sha256=TOOL.sha(raw / "manifest.json"),
                                  base_gallery_sha256=TOOL.sha(raw / "gallery.npz"), preserved_rows=2, appended_rows=1)
    TOOL.write(arena / "manifest.json", arena_manifest)

    inherited = badge / "inherited"
    inherited.mkdir()
    shutil.copyfile(badge / "gallery.npz", inherited / "gallery.npz")
    inner = TOOL.read(badge / "manifest.json")
    inner["source"].update(arena_component="arena", arena_component_manifest_sha256=TOOL.sha(raw / "manifest.json"),
                           arena_gallery_sha256=TOOL.sha(raw / "gallery.npz"))
    report = dict(status="PASS", components={"candidate": {
        "gallery_sha256": inner["gallery"]["sha256"], "reference_row_count": 2,
    }}, legacy_live_evidence="unchanged")
    report_name = "hard_negative_evaluation.json"
    TOOL.write(inherited / report_name, report)
    shutil.copyfile(inherited / report_name, badge / report_name)
    inner["evaluation"] = dict(status="PASS", path=report_name, sha256=TOOL.sha(inherited / report_name))
    TOOL.write(inherited / "manifest.json", inner)
    outer = TOOL.read(inherited / "manifest.json")
    outer.pop("evaluation")
    outer["schema_version"] = 2
    outer["runtime"].update(temporary_reference_rule_version=TOOL.RULE, temporary_placeholder_business_ids=[])
    outer["source"].update(arena_component_manifest_sha256=TOOL.sha(arena / "manifest.json"),
                           arena_gallery_sha256=TOOL.sha(arena / "gallery.npz"))
    proof = dict(scope="enabled_original_rows_only", array_relation="EXACT_PREFIX", row_count=2,
                 manifest_path="inherited/manifest.json", manifest_sha256=TOOL.sha(inherited / "manifest.json"),
                 gallery_sha256=TOOL.sha(inherited / "gallery.npz"))
    outer["build"] = dict(base_manifest_sha256=proof["manifest_sha256"], base_gallery_sha256=proof["gallery_sha256"],
                          inherited_validation=proof)
    np.savez_compressed(badge / "gallery.npz", **original[2], reference_enabled=np.ones(2, dtype=np.bool_))
    outer["gallery"]["sha256"] = TOOL.sha(badge / "gallery.npz")
    TOOL.write(badge / "manifest.json", outer)
    old["gallery_coverage"] = [
        dict(component=name, manifest_sha256=TOOL.sha(root / "manifest.json"),
             gallery_sha256=TOOL.sha(root / "gallery.npz"), row_count=count, business_id_count=2, join_key="business_id")
        for name, root, count in (("skill-base", base, 2), ("skill-arena", arena, 3), ("badge-reference", badge, 2))
    ]
    TOOL.write(args["classification_path"], old)
    return args


def test_layered_all_enabled_badge_preserves_inner_evaluation_and_rebinds_outer(tmp_path):
    args = layered_badge_inputs(tmp_path)
    TOOL.build(**args)
    new_badge = args["output"] / "badge-reference"
    new_arena = args["output"] / "skill-arena"
    for key, candidate, paths in (
        ("badge_root", new_badge, ("manifest.json", "gallery.npz", "hard_negative_evaluation.json")),
        ("arena_root", new_arena, ("manifest.json", "gallery.npz", "classes.json")),
    ):
        subtree = "inherited" if key == "badge_root" else "preserved_base"
        for path in paths:
            assert (candidate / subtree / path).read_bytes() == (args[key] / subtree / path).read_bytes()
    report_path = "hard_negative_evaluation.json"
    assert (new_badge / report_path).read_bytes() == (args["badge_root"] / report_path).read_bytes()
    manifest = TOOL.read(new_badge / "manifest.json")
    inherited = manifest["build"]["inherited_validation"]
    assert inherited == TOOL.read(args["badge_root"] / "manifest.json")["build"]["inherited_validation"]
    assert manifest["build"]["enabled_parent_validation"]["manifest_sha256"] == TOOL.sha(args["badge_root"] / "manifest.json")
    assert manifest["source"]["arena_component_manifest_sha256"] == TOOL.sha(new_arena / "manifest.json")
    assert manifest["source"]["arena_gallery_sha256"] == TOOL.sha(new_arena / "gallery.npz")
    with np.load(new_badge / "gallery.npz", allow_pickle=False) as new, np.load(
        args["badge_root"] / "gallery.npz", allow_pickle=False,
    ) as old:
        assert all(new[key][:2].dtype == old[key].dtype and new[key][:2].tobytes() == old[key].tobytes() for key in old.files)
        assert new["business_ids"][~new["reference_enabled"]].tolist() == [3, 4]


@pytest.mark.parametrize(("mutation", "message"), [
    ("mask", "strictly all enabled"),
    ("outer", "supplied arena component"),
    ("evaluation", "evaluation binding mismatch"),
    ("raw", "preserved raw arena component"),
])
def test_layered_badge_rejects_unproven_inheritance(tmp_path, mutation, message):
    args = layered_badge_inputs(tmp_path)
    root = args["badge_root"]
    manifest = TOOL.read(root / "manifest.json")
    if mutation == "mask":
        path = root / "gallery.npz"
        with np.load(path, allow_pickle=False) as old:
            arrays = {key: old[key] for key in old.files}
        arrays["reference_enabled"] = np.asarray([True, False])
        np.savez_compressed(path, **arrays)
        manifest["gallery"]["sha256"] = TOOL.sha(path)
    elif mutation == "outer":
        manifest["source"]["arena_component_manifest_sha256"] = "A" * 64
    elif mutation == "evaluation":
        (root / "hard_negative_evaluation.json").write_text("{}", encoding="utf-8")
    else:
        (args["arena_root"] / "preserved_base/classes.json").write_text("[]", encoding="utf-8")
    TOOL.write(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match=message):
        TOOL.build(**args)
    assert not args["output"].exists()


def test_changed_accepted_catalog_is_rejected_before_output(tmp_path):
    args, _, _, catalog = make_inputs(tmp_path)
    catalog[0]["actions"] = "changed unrelated old field"
    TOOL.write(args["catalog"], catalog)
    with pytest.raises(ValueError, match="accepted catalog history changed"):
        TOOL.build(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("mutation", ["schema2", "mask", "declaration"])
def test_existing_availability_or_duplicate_append_never_silently_changes(tmp_path, mutation):
    args, _, _, _ = make_inputs(tmp_path)
    root = args["base_root"]
    manifest = TOOL.read(root / "manifest.json")
    if mutation == "schema2":
        manifest["schema_version"] = 2
    elif mutation == "declaration":
        manifest["runtime"]["temporary_placeholder_business_ids"] = [1]
    else:
        with np.load(root / "gallery.npz", allow_pickle=False) as payload:
            arrays = {k: payload[k] for k in payload.files}
        arrays["reference_enabled"] = np.asarray([True, False])
        np.savez_compressed(root / "gallery.npz", **arrays)
        manifest["gallery"]["sha256"] = TOOL.sha(root / "gallery.npz")
    TOOL.write(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="schema-1|temporary declaration|already extended"):
        TOOL.build(**args)
    assert not args["output"].exists()


def test_duplicate_append_to_existing_output_is_rejected(tmp_path):
    args, _, _, _ = make_inputs(tmp_path)
    TOOL.build(**args)
    before = TOOL.sha(args["output"] / "skill_card_classification.json")
    with pytest.raises(ValueError, match="output already exists"):
        TOOL.build(**args)
    assert TOOL.sha(args["output"] / "skill_card_classification.json") == before


def test_component_path_escape_rejected(tmp_path):
    args, _, _, _ = make_inputs(tmp_path)
    manifest_path = args["base_root"] / "manifest.json"
    manifest = TOOL.read(manifest_path)
    manifest["gallery"]["path"] = "../outside.npz"
    TOOL.write(manifest_path, manifest)
    with pytest.raises(ValueError, match="escapes its root"):
        TOOL.build(**args)
    assert not args["output"].exists()


def test_legend_catalog_rule_still_other():
    assert TOOL.labels(dict(name="基本", plan="logic", rarity="L", sourceType="pIdol"))["kind"] == "other"
