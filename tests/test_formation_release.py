"""Synthetic data exercises packaging boundaries. Actual Core is checked in every release."""

import io
import sys
import json
import shutil
import zipfile
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from tools.deployment import file_update as update
from tools.deployment import formation_art as art
from tools.deployment import build_release_asset as release
from tools.deployment import build_derived_package as derived
from tools.deployment import build_public_source_snapshot as snapshot

ROOT = Path(__file__).resolve().parents[1]
A, B, C = ("img_general_skillcard_test_" + suffix for suffix in ("a", "b-amao", "b-hski"))
PIN = "1" * 64
NOTICE = "Synthetic images for this test only"
UI = {"option": {"formation": {"inputs": [{"name": "road_deck"}, {"name": "road_profile"}]}}}


def image(color, size=72, *, empty=False):
    raw = io.BytesIO()
    img = Image.new("RGBA", (size, size), color)
    if not empty:
        img.paste("white", (0, 0, 20, 20))
    img.save(raw, "PNG")
    return raw.getvalue()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())


def sample(path):
    write(path / (A + ".png"), image("red"))
    write(path / (B + ".png"), image("blue"))
    write(path / "aliases.json", {C: B})
    return path


def test_flat_gallery_and_optional_aliases(tmp_path):
    path = sample(tmp_path)
    assert art.gallery(path, {A, B, C})[0] == {A: A, B: B, C: B}
    (path / "aliases.json").unlink()
    write(path / (C + ".png"), image("yellow"))
    assert art.gallery(path, {A, B, C})[0][C] == C


@pytest.mark.parametrize("contents", [
    b"", b"damaged", image("red")[:-7], image("red") + b"private",
    image("white", empty=True), image((0, 0, 0, 0), empty=True), image("red", 80),
])
def test_empty_bad_and_wrong_size_images(tmp_path, contents):
    path = sample(tmp_path)
    write(path / (A + ".png"), contents)
    with pytest.raises(ValueError):
        art.gallery(path, {A, B, C})


@pytest.mark.parametrize("mapping", [
    {C: "../" + A}, {C: "X:/" + B}, {C: A + ".png"}, {A: B, C: A}, {C: C},
    {C: B, A: B}, {C: None}, {}, [], ('{"%s":"%s","%s":"%s"}' % (C, A, C, B)).encode(),
])
def test_unsafe_ambiguous_and_chained_aliases(tmp_path, mapping):
    path = sample(tmp_path)
    write(path / "aliases.json", mapping)
    with pytest.raises(ValueError):
        art.gallery(path, {A, B, C})


@pytest.mark.parametrize("name", ["extra.png", "unrelated.webp", ".local/user.png", C.upper() + ".PNG", C + ".png"])
def test_personal_raw_extra_or_shadow_files(tmp_path, name):
    path = sample(tmp_path)
    write(path / name, image("green"))
    with pytest.raises(ValueError):
        art.gallery(path, {A, B, C})


def test_missing_branch_and_unapproved_data(tmp_path):
    gallery = sample(tmp_path / "input")
    with pytest.raises(ValueError):
        art.gallery(gallery, {A, B, C, C + "_new"})
    write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": [{"manifest_sha256": PIN}]}})
    _, hashes = art.gallery(gallery, {A, B, C})
    source = {"manifest_sha256": PIN, "selected_names": 3, "redistribution": "PUBLIC_DISPLAY"}
    # A declaration from the input is never sufficient.
    with pytest.raises(ValueError, match="grant"):
        art.admit(tmp_path, {"datasets": [source], "usage": "PUBLIC_DISPLAY"}, hashes)
    for restriction in [None, "prohibited; local validation/training only"]:
        with pytest.raises(ValueError, match="local-only"):
            art.admit(tmp_path, {"datasets": [dict(source, redistribution=restriction)], "usage": "PUBLIC_DISPLAY"}, hashes)
    with pytest.raises(ValueError, match="local-only"):
        art.admit(tmp_path, {"datasets": [source], "usage": "LOCAL_VALIDATION_ONLY"}, hashes)


def test_derived_gallery_is_bound_to_its_output_and_contributors(tmp_path, monkeypatch):
    _, files = art.gallery(sample(tmp_path / "gallery"), {A, B, C})
    second, placeholder = "2" * 64, "3" * 64
    selected = (PIN, second)
    monkeypatch.setattr(art, "GKH_GALLERY_SOURCES", selected)
    monkeypatch.setitem(art.PUBLIC_ART, selected, (art._output_id(files), NOTICE))
    report = {"usage": "LOCAL_VALIDATION_ONLY", "datasets": [
        {"manifest_sha256": PIN, "selected_names": 2, "redistribution": "prohibited; local validation/training only"},
        {"manifest_sha256": second, "selected_names": 1, "redistribution": None},
    ]}
    write(tmp_path / "ASSET_PROVENANCE.md", NOTICE.encode())

    def sync_classifier():
        write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": [
            {"manifest_sha256": row["manifest_sha256"]} for row in report["datasets"]
        ]}})

    sync_classifier()
    before = json.dumps(report)
    claim = art.admit(tmp_path, report, files)
    assert claim == {"sources": list(selected), "notice": NOTICE}
    assert json.dumps(report) == before
    report["datasets"].append({"manifest_sha256": placeholder, "selected_names": 0})
    with pytest.raises(ValueError, match="classifier"):
        art.admit(tmp_path, report, files)
    sync_classifier()
    assert art.admit(tmp_path, report, files) == claim
    assert art._approval(tmp_path, files, selected) == NOTICE
    for unexpected in (dict(files, **{"aliases.json": PIN}), dict(files, raw=PIN)):
        with pytest.raises(ValueError, match="Unapproved"):
            art.admit(tmp_path, report, unexpected)
    report["datasets"][1]["selected_names"] = 0
    report["datasets"][2]["selected_names"] = 1
    with pytest.raises(ValueError, match="local-only"):
        art.admit(tmp_path, report, files)


def test_project_release_notice_covers_the_frozen_output_only(tmp_path):
    output, notice = art.PUBLIC_ART[art.GKH_GALLERY_SOURCES]
    assert len(art.GKH_GALLERY_SOURCES) == 12
    assert output == "c09bba08496422982676ea89988ff50aa74b97c993846bd623c2630e551627a5"
    for path in ("ASSET_PROVENANCE.md", "tools/deployment/public/ASSET_PROVENANCE.md"):
        assert notice in (ROOT / path).read_text(encoding="utf-8")
    rows = [{"manifest_sha256": key, "selected_names": 1} for key in art.GKH_GALLERY_SOURCES]
    write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": rows}})
    write(tmp_path / "ASSET_PROVENANCE.md", notice.encode())
    with pytest.raises(ValueError, match="Unapproved"):
        art.admit(tmp_path, {"datasets": rows, "usage": "LOCAL_VALIDATION_ONLY"}, {"other.png": PIN})


@pytest.fixture
def reviewed_supplement(tmp_path, monkeypatch):
    rows = [{"manifest_sha256": key, "selected_names": count}
            for key, count in zip(art.CLASSIFIER_V2, art.DISPLAY_COUNTS, strict=True)]
    write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": rows}})
    selected = {
        "dataset": "kaa-game-data/skill_cards@" + art.DISPLAY_MASTER,
        "source_type": "formation_display_only",
        "manifest_sha256": art.DISPLAY_MANIFEST,
        "archive_sha256": art.DISPLAY_ARCHIVE,
        "art_names": 2328, "role_variants": 141, "hidden_refinements": 10,
        "redistribution": None, "selected_names": 151,
    }
    report = {"datasets": rows + [selected], "catalog": art.DISPLAY_MASTER, "usage": "LOCAL_VALIDATION_ONLY",
              "names": 2328, "png": 2039, "aliases": 289}
    _, files = art.gallery(sample(tmp_path / "gallery"), {A, B, C})
    monkeypatch.setitem(art.PUBLIC_ART, art.GALLERY_V2, (art._output_id(files), NOTICE))
    write(tmp_path / "ASSET_PROVENANCE.md", NOTICE.encode())
    return report, files


def test_reviewed_supplement_is_distinct_from_classifier_and_does_not_relicense_inputs(tmp_path, reviewed_supplement):
    report, files = reviewed_supplement
    immutable = json.dumps(report)
    claim = art.admit(tmp_path, report, files)
    assert json.dumps(report) == immutable
    assert len(art.CLASSIFIER_V2) == 15 and len(art.GALLERY_V2) == 15
    assert claim["sources"] == [*art.CLASSIFIER_V2[:-1], art.DISPLAY_MANIFEST]
    assert art.DISPLAY_MANIFEST not in art._classifier_sources(tmp_path)
    assert art._approval(tmp_path, files, tuple(claim["sources"])) == NOTICE
    # A new, unused source must match the complete classifier before it can be ignored.
    report["datasets"].insert(-1, {"manifest_sha256": PIN, "selected_names": 0})
    with pytest.raises(ValueError, match="classifier"):
        art.admit(tmp_path, report, files)
    write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": report["datasets"][:-1]}})
    assert art.admit(tmp_path, report, files) == claim


@pytest.mark.parametrize("change", [
    "order", "catalog", "supplement", "duplicate", "archive", "purpose", "count", "unused", "distribution",
    "aliases", "notice", "approved", "classifier", "retarget", "role", "hidden", "source",
])
def test_display_grant_is_limited_to_fixed_sources_and_output(tmp_path, reviewed_supplement, change):
    report, files = reviewed_supplement
    rows = report["datasets"]
    if change == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif change == "catalog":
        report["catalog"] = "a" * 40
    elif change == "supplement":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[-1])
    elif change == "archive":
        rows[-1]["archive_sha256"] = PIN
    elif change == "purpose":
        rows[-1]["source_type"] = "classifier"
    elif change == "count":
        rows[0]["selected_names"] -= 1
        rows[1]["selected_names"] += 1
    elif change == "unused":
        rows[-2]["manifest_sha256"] = PIN
        write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": rows[:-1]}})
    elif change == "distribution":
        rows[-1]["redistribution"] = "PUBLIC_DISPLAY"
    elif change == "aliases":
        files["aliases.json"] = PIN
    elif change == "notice":
        write(tmp_path / "ASSET_PROVENANCE.md", b"earlier gallery")
    elif change == "approved":
        report["usage"] = "PUBLIC_DISPLAY"
    elif change == "classifier":
        write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": rows}})
    elif change == "retarget":
        rows[-1]["dataset"] = "another archive"
    elif change == "role":
        rows[-1]["role_variants"] = 140
    elif change == "hidden":
        rows[-1]["hidden_refinements"] = 9
    elif change == "source":
        rows[-1]["manifest_sha256"] = PIN
    with pytest.raises(ValueError):
        art.admit(tmp_path, report, files)


def test_display_cli_uses_its_own_release_tree_in_isolated_mode(tmp_path):
    args = [sys.executable, "-I", "-B", str(ROOT / "tools/deployment/formation_art.py"), "--help"]
    assert b"--formation-art-dataset" in subprocess.check_output(args, cwd=tmp_path, timeout=15)


def test_display_grant_binds_the_actual_notice_and_exact_output():
    sha, tag = art.PUBLIC_ART[art.GALLERY_V2]
    assert sha == "041fce017123d012a5285dcb5672668e127349ed2318cffac36d7b8303a3619f"
    assert art.DISPLAY_MASTER == art.MASTER
    for key in ("ASSET_PROVENANCE.md", "tools/deployment/public/ASSET_PROVENANCE.md"):
        notice = (ROOT / key).read_text("utf8")
        for field in (art.DISPLAY_MASTER, art.DISPLAY_MANIFEST, art.DISPLAY_ARCHIVE, tag, sha):
            assert field in notice


def test_controls_cannot_be_downgraded_to_legacy(tmp_path):
    assert art.validate_package(tmp_path, {}, {"version": "v1.0.5"}) is None
    assert not art.has_controls({"option": {"other": {"inputs": None}}})
    for partial in ({"option": {"tower": {"inputs": [{"name": "road_profile"}]}}},
                    {"option": {"tower": {"pipeline_override": {"IdolRoadSearch": {}}}}}):
        with pytest.raises(ValueError, match="controls"):
            art.has_controls(partial)
    with pytest.raises(ValueError, match="missing"):
        art.validate_package(tmp_path, {}, UI)
    sample(tmp_path / art.ART)
    with pytest.raises(ValueError, match="missing"):
        art.validate_package(tmp_path, {}, {})
    write(tmp_path / "GAKUMAS_HELPER_BUILD.json", {})
    update.write_state(tmp_path, "v0.1.1")
    with pytest.raises(ValueError, match="missing"):
        update.build_adjacent(tmp_path, None, tmp_path)
    write(tmp_path / "interface.json", UI)
    update.write_state(tmp_path, "v0.1.1")
    with pytest.raises(ValueError, match="missing"):
        update.build_adjacent(tmp_path, None, tmp_path)
    for personal in (".local/card-art.txt", ".local/card-art/custom.png",
                     ".local/runtime-data/idol-road-search/1/formations.sqlite3", "config/settings.json"):
        with pytest.raises(ValueError):
            update.safe_path(personal)


def test_snapshot_accepts_only_selected_tower_sources_and_tests(tmp_path):
    paths = snapshot.FORMATION_SOURCE + snapshot.FORMATION_TESTS + (art.GENERATOR,)
    for path in paths:
        write(tmp_path / path, b"offline source")
    assert snapshot._validate_snapshot(tmp_path)["files_scanned"] == len(paths)
    for extra in ("tools/idol_road/tests/private.py", "tools/idol_road/engine/src/sample.rs",
                  "tools/idol_road/engine/target/worker.exe", ".local/card-art/user.png",
                  art.ART + "/raw.png", "assets/" + art.ART + "/aliases.json"):
        assert not snapshot._is_allowlisted_public_file(Path(extra))


def test_worker_requires_verified_digest_and_matching_export(tmp_path):
    runtime = tmp_path / "runtime"
    source = tmp_path / "tools/idol_road/engine"
    inputs = {}
    for name in ("Cargo.toml", "Cargo.lock", "tower.patch", "src/main.rs"):
        write(source / name, name.encode())
        inputs[name] = art.digest(source / name)
    write(runtime / art.WORKER, b"worker")
    write(runtime / "LICENSE.gakumas-engine", b"license")
    approved_hash = art.digest(runtime / art.WORKER)
    report = dict(revision=art.ENGINE_REVISION, inputs=inputs, binary=approved_hash,
                  license=art.digest(runtime / "LICENSE.gakumas-engine"))
    write(runtime / "build.json", report)
    art._worker_input(tmp_path, runtime, approved_hash)
    with pytest.raises(ValueError):
        art._worker_input(tmp_path, runtime, PIN)
    write(source / "src/missing.rs", b"unbound")
    with pytest.raises(ValueError):
        art._worker_input(tmp_path, runtime, approved_hash)


def test_ui_report_must_bind_the_exported_window_and_dll(tmp_path):
    output = tmp_path / "ui"
    dll = output / derived.MFA_CORE_BUNDLE_PAYLOAD_PATH
    write(dll, b"synthetic control")
    report = {"revision": derived.MFA_CORE_UPSTREAM["commit"], "sdk": derived.MFA_CORE_SDK_VERSION,
              "base_patch": art.digest(ROOT / derived.MFA_CORE_PATCH_PATH), "inputs": art.ui_inputs(ROOT), "sha256": art.digest(dll)}
    write(output / "build.json", report)
    derived._formation_core(ROOT, output, tmp_path / "bundle")
    derived._validate_mfa_core_bundle(tmp_path / "bundle")
    for key in ("inputs", "sha256", "base_patch", "revision", "sdk"):
        write(output / "build.json", dict(report, **{key: None}))
        with pytest.raises(derived.BuildError):
            derived._formation_core(ROOT, output, tmp_path / "invalid")


@pytest.fixture
def approved(tmp_path, monkeypatch):
    # Stub only the synthetic input provider, master and renderer, never the release gates.
    root = tmp_path / "target"
    reference = sample(tmp_path / "source")
    _, files = art.gallery(reference, {A, B, C})
    monkeypatch.setitem(art.PUBLIC_ART, (PIN,), (art._output_id(files), NOTICE))
    monkeypatch.setattr(art, "catalog", lambda root: (["tower_001-amao"], {"test": {}}, {A, B, C}))
    monkeypatch.setattr(art, "RUNTIME", {})
    probes = []

    def display(root, hiro, towers, cards, names, *, frame=None):
        probes.append(names)
        return {"module_id": "fixture"}

    def generate(snapshot, root, datasets, output):
        shutil.copytree(reference, output)
        return {"usage": "PUBLIC_DISPLAY",
                "datasets": [{"manifest_sha256": PIN, "selected_names": 3, "redistribution": "PUBLIC_DISPLAY"}]}

    monkeypatch.setattr(art, "generate", generate)
    monkeypatch.setattr(art.formation_probe, "display", display)
    for name in art._critical({}):
        write(root / name, b"fixture")
    write(root / "ASSET_PROVENANCE.md", NOTICE.encode())
    write(root / art.CLASSIFIER, {"sources": {"datasets": [{"manifest_sha256": PIN}]}})
    write(root / "interface.json", UI)
    build = art.stage_art(ROOT, root, [], {"inputs": art.ui_inputs(ROOT), "sha256": art.digest(root / art.CORE)})
    write(root / "GAKUMAS_HELPER_BUILD.json", build)
    return root, build, probes


@pytest.mark.parametrize("key", ["hiro_revision", "hiro_master_revision", "hiro_runtime_manifest_sha256",
                                 "idol_road_engine_sha256"])
def test_unpaired_runtime_fails_even_when_art_matches(approved, key):
    root, build, _ = approved
    build["source"].pop(key)
    with pytest.raises(ValueError, match="Unpaired"):
        art.validate_package(root, build, UI)


def test_derived_release_zip_and_cold_display_binding(tmp_path, approved):
    root, build, probes = approved
    art.validate_package(root, build, UI)
    assert probes == [{A: A, B: B, C: B}] * 2
    package = tmp_path / "fixture.zip"
    release._write_deterministic_zip(root, package)
    release._validate_written_zip(root, package, expected_mfa_core_sha256=art.digest(root / art.CORE))
    build["formation_art"]["display"]["module_id"] = "different"
    with pytest.raises(ValueError, match="display"):
        art.validate_package(root, build, UI)
    write(root / "GAKUMAS_HELPER_BUILD.json", build)
    update.write_state(root, "v0.1.1")
    with pytest.raises(ValueError, match="display"):
        update.build_adjacent(root, None, tmp_path)


@pytest.mark.parametrize("change", ["alias", "swap", "missing", "unbound", "wrong-notice", "extra"])
def test_valid_but_wrong_content_fails_resealing(approved, change):
    root, build, _ = approved
    folder = root / art.ART
    a, b = (folder / (key + ".png") for key in (A, B))
    if change == "alias":
        write(folder / "aliases.json", {C: A})
    elif change == "swap":
        first = a.read_bytes()
        write(a, b.read_bytes())
        write(b, first)
    elif change == "missing":
        a.unlink()
    elif change == "unbound":
        del build["critical_files"][art.CLASSIFIER]
    elif change == "wrong-notice":
        write(root / "ASSET_PROVENANCE.md", b"unrelated notice")
    else:
        write(folder / "source.webp", b"raw")
    for path in folder.iterdir():
        build["critical_files"][path.relative_to(root).as_posix()] = art.digest(path)
    with pytest.raises(ValueError):
        art.validate_package(root, build, UI)


def test_delta_add_modify_delete_and_corrupt_readback(tmp_path, approved):
    target, _, _ = approved
    previous, output = tmp_path / "previous", tmp_path / "assets"
    output.mkdir()
    write(previous / "GAKUMAS_HELPER_BUILD.json", {})
    write(previous / "interface.json", {})
    write(previous / art.ART / "retired.png", image("purple"))
    write(previous / art.ART / (A + ".png"), image("green"))
    old = update.write_state(previous, "v0.1.1")
    new = update.write_state(target, "v0.1.2")
    delta = update.build_adjacent(target, previous, output)["delta"]
    with zipfile.ZipFile(output / delta["asset"]) as z:
        members = {p: z.read(p) for p in z.namelist()}
    changes = json.loads(members["changes.json"])
    assert art.ART + "/aliases.json" in changes["added"]
    assert art.ART + "/" + A + ".png" in changes["modified"]
    assert changes["deleted"] == [art.ART + "/retired.png"]
    for mutation in ("wrong", "personal", "stale", "mislabelled"):
        payload = members.copy()
        if mutation == "wrong":
            payload[art.ART + "/aliases.json"] = b"{}"
        elif mutation == "personal":
            payload[".local/card-art.txt"] = b"path"
        elif mutation == "mislabelled":
            payload["changes.json"] = json.dumps(dict(
                changes, added=changes["added"] + changes["modified"], modified=[],
            )).encode()
        else:
            payload["changes.json"] = json.dumps(dict(changes, deleted=[])).encode()
        damaged = tmp_path / mutation
        with zipfile.ZipFile(damaged, "x") as z:
            for name, data in payload.items():
                z.writestr(name, data)
        with pytest.raises(ValueError):
            update._verify_delta(damaged, old["files"], new["files"], update.digest(target / update.STATE))
