"""Synthetic data exercises packaging boundaries. Actual Core is checked in every release."""

import io
import sys
import gzip
import json
import shutil
import hashlib
import zipfile
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.deployment import file_update as update
from tools.deployment import formation_art as art
from tools.deployment import tower_card_text, tower_card_master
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


def test_arena_projection_uses_all_grades_and_only_their_exam_dependencies():
    base = {table: [{"id": "old"}] for table in tower_card_master.TABLES}
    base["ProduceCard"] = [dict(id="old", upgradeCount=0, assetId=A, rarity="Rarity_Ssr", produceDescriptions=["old"])]
    base["ProduceExamEffect"][0]["effectValue1"] = 3
    base["IdolCard"][0]["maxIdolCardLevelLimitRank"] = "IdolCardLevelLimitRank__6"
    arena = {table: [] for table in base}
    arena["ProduceCard"] = [
        dict(id="new", upgradeCount=i, assetId=B, rarity="Rarity_SSR", originIdolCardId="idol",
             playEffects=[{"produceExamEffectId": "old"}, {"produceExamEffectId": "create"}])
        for i in (3, 0, 2, 1)]
    arena["ProduceCard"].append(dict(id="generated", upgradeCount=0, assetId=C))
    arena["ProduceExamEffect"] = [
        dict(id="old", effectValue1=99), dict(id="create", targetProduceCardId="generated"),
        dict(id="count", produceCardSearchId="lost"), dict(id="unrelated")]
    arena["ProduceCardSearch"] = [dict(id="lost", produceCardIds=["generated"])]
    arena["IdolCard"] = [dict(id="idol", produceCardId="new", beforeProduceItemId="item",
                              maxIdolCardLevelLimitRank="IdolCardLevelLimitRank_6")]
    arena["ProduceItem"] = [dict(id="item", produceItemEffectIds=["on"]), dict(id="other")]
    arena["ProduceItemEffect"] = [dict(id="on", produceExamStatusEnchantId="enchant")]
    arena["ProduceExamStatusEnchant"] = [dict(id="enchant", produceExamTriggerId="turn", produceExamEffectIds=["count"])]
    arena["ProduceExamTrigger"] = [dict(id="turn")]
    faces = [dict(internal_id="new", upgraded=True, asset_id=B),
             dict(internal_id="disabled", upgraded=False, asset_id="")]
    # An existing record still wins over a blind overwrite. A conflicting
    # battle value must now be surfaced before exporting either engine.
    with pytest.raises(ValueError, match="Different tower/arena rules.*effectValue1"):
        tower_card_master.additions(base, arena, faces)
    assert base["ProduceExamEffect"][0]["effectValue1"] == 3
    arena["ProduceExamEffect"][0]["effectValue1"] = 3
    result = tower_card_master.additions(base, arena, faces)
    assert [r["id"] for r in result["ProduceItem"]] == ["item"]
    assert [r["id"] for r in result["ProduceExamEffect"]] == ["count", "create"]
    assert result["ProduceExamTrigger"] == [{"id": "turn"}]
    assert result["ProduceCardSearch"] == arena["ProduceCardSearch"]
    assert result["IdolCard"][0]["maxIdolCardLevelLimitRank"] == "IdolCardLevelLimitRank__6"
    generated, *cards = result["ProduceCard"]
    assert generated["id"] == "generated"
    assert [r["upgradeCount"] for r in cards] == list(range(4))
    assert all(r["rarity"] == "Rarity_Ssr" and r["produceDescriptions"] == [] for r in cards)
    assert base["ProduceExamEffect"][0]["effectValue1"] == 3
    assert arena["ProduceCard"][0]["rarity"] == "Rarity_SSR"
    for table, rows in result.items():
        base[table].extend(rows)
    assert tower_card_master.additions(base, arena, faces) == {}
    arena["ProduceExamTrigger"].clear()
    with pytest.raises(ValueError, match="Missing arena exam dependency ProduceExamTrigger/turn"):
        tower_card_master.additions(base, arena, faces)


def test_arena_projection_rejects_wrong_face_and_missing_or_ambiguous_dependencies():
    base = {table: [{"id": "old"}] for table in tower_card_master.TABLES}
    arena = {table: [] for table in base}
    faces = [dict(internal_id="new", upgraded=True, asset_id=B)]
    row = dict(id="new", upgradeCount=0, assetId=A, playEffects=[{"produceExamEffectId": "missing"}])
    arena["ProduceCard"].append(row)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        tower_card_master.additions(base, arena, faces)
    row["upgradeCount"] = 1
    with pytest.raises(ValueError, match="artwork"):
        tower_card_master.additions(base, arena, faces)
    row["assetId"] = B
    arena["ProduceCard"].extend(dict(row, upgradeCount=i) for i in (0, 2, 3))
    with pytest.raises(ValueError, match="Missing arena exam dependency"):
        tower_card_master.additions(base, arena, faces)
    arena["ProduceExamEffect"] = [{"id": "missing"}] * 2
    with pytest.raises(ValueError, match="Duplicate"):
        tower_card_master.additions(base, arena, faces)


def test_matched_card_rechecks_upper_levels_growth_and_random_pool_members():
    base = {table: [{"id": "prior"}] for table in tower_card_master.TABLES}
    arena = {table: [] for table in base}
    faces = [dict(internal_id="owned", upgraded=True, asset_id=B)]
    base["ProduceCard"] = [
        dict(id="owned", upgradeCount=n, assetId=B,
             produceCardCustomizeIds=["higher"] if n == 3 else []) for n in range(4)]
    arena["ProduceCard"] = [dict(row) for row in base["ProduceCard"]]
    arena["ProduceCardCustomize"] = [
        dict(id="higher", customizeCount=1, produceCardGrowEffectIds=["growth"])]
    arena["ProduceCardGrowEffect"] = [dict(id="growth", playProduceExamEffectId="create")]
    arena["ProduceExamEffect"] = [dict(id="create", produceCardSearchId="search")]
    arena["ProduceCardSearch"] = [dict(id="search", produceCardRandomPoolId="pool")]
    target = dict(id="refinement", upgradeCount=1)
    arena["ProduceCardPool"] = [dict(id="pool", produceCardRatios=[target])]
    arena["ProduceCard"].extend(dict(id="refinement", upgradeCount=i, assetId=C, isRefine=True) for i in (0, 1))
    result = tower_card_master.additions(base, arena, faces)
    assert [r["id"] for r in result["ProduceCard"]] == ["refinement", "refinement"]
    assert result["ProduceCardPool"] == arena["ProduceCardPool"]
    target["upgradeCount"] = 3
    with pytest.raises(ValueError, match="Missing pool card"):
        tower_card_master.additions(base, arena, faces)
    target["upgradeCount"] = 1
    for table in ("ProduceCardGrowEffect", "ProduceCardCustomize", "ProduceCardPool"):
        with pytest.raises(ValueError, match="Missing arena exam dependency"):
            tower_card_master.additions(base, {**arena, table: []}, faces)
    arena["ProduceCard"][3]["assetId"] = A
    with pytest.raises(ValueError, match="grade artwork"):
        tower_card_master.additions(base, arena, faces)
    arena["ProduceCard"].pop(3)
    with pytest.raises(ValueError, match="Missing arena exam dependency"):
        tower_card_master.additions(base, arena, faces)
    with pytest.raises(ValueError, match="Incomplete upgrade grades"):
        tower_card_master.additions({**base, "ProduceCard": []}, arena, faces)


def test_existing_refs_cannot_mask_a_missing_wire_or_duplicate_native_grade():
    base = {table: [{"id": "old"}] for table in tower_card_master.TABLES}
    arena = {table: [] for table in base}
    faces = [dict(internal_id="wire", upgraded=False, asset_id=B)]
    base["ProduceCard"] = [dict(id="wire", upgradeCount=0, assetId=B)]
    with pytest.raises(ValueError, match="Missing or duplicate"):
        tower_card_master.additions(base, arena, faces)
    arena["ProduceCard"] = base["ProduceCard"] * 2
    with pytest.raises(ValueError, match="Duplicate arena"):
        tower_card_master.additions(base, arena, faces)


def test_text_refresh_rechecks_old_grades_and_keeps_their_original_ordinals(tmp_path):
    old = dict(id="wire", upgradeCount=1, stamina=2, produceDescriptions=[{"text": "prior"}])
    new = dict(id="wire", upgradeCount=2, stamina=1, produceDescriptions=[])
    existing = {"ProduceCard": [old]}
    additions = {"ProduceCard": [new]}
    raw = (b'- id: wire\n  upgradeCount: 1\n  stamina: 2\n'
           b'  produceDescriptions: [{text: corrected, isCost: true, isOnlyOutGame: false}]\n'
           b'- id: wire\n  upgradeCount: 2\n  stamina: 1\n'
           b'  produceDescriptions: [{text: upgrade, isCost: false, isOnlyOutGame: false}]\n')
    source = tmp_path / "ProduceCard.yaml.verified.gz"
    source.write_bytes(gzip.compress(raw))
    write(tmp_path / "source-snapshot.json",
          {"ProduceCard": dict(commit="game", ok=True, sha256=hashlib.sha256(raw).hexdigest())})
    write(tmp_path / "effect-snapshot.json", {})
    payload = tower_card_text.generate(tmp_path, "native", existing, additions)
    saved = tmp_path / "supplement.json"
    write(saved, payload)
    revision, changes = tower_card_text.apply_text(existing, additions, "native", saved)
    assert revision == "game"
    assert new["produceDescriptions"] == [dict(text="upgrade", isCost=False, isOnlyOutGame=False)]
    original = tower_card_master._encoded(["wire", 1, 42, old])
    block = tower_card_master._table_block(original, changes["ProduceCard"])
    fixed = json.loads(block)
    assert fixed[:3] == ["wire", 1, 42]
    assert fixed[-1] == dict(old, produceDescriptions=[dict(text="corrected", isCost=True, isOnlyOutGame=False)])
    assert old["produceDescriptions"] == [{"text": "prior"}]
    assert tower_card_text.generate(tmp_path, "native", {"ProduceCard": [fixed[-1], new]}, {})["tables"] == {}
    with pytest.raises(ValueError, match="Refresh"):
        tower_card_text.apply_text(existing, additions, "wrong", saved)
    with pytest.raises(ValueError, match="Stale tower text"):
        tower_card_text.apply_text({}, additions, "native", saved)
    with pytest.raises(ValueError, match="Different tower/arena rules.*stamina"):
        tower_card_text.generate(tmp_path, "native", {"ProduceCard": [dict(old, stamina=6)]}, additions)
    payload["tables"]["ProduceCard"].pop()
    write(saved, payload)
    with pytest.raises(ValueError, match="Missing tower text"):
        tower_card_text.apply_text(existing, additions, "native", saved)
    source.write_bytes(gzip.compress(raw + b"\n"))
    with pytest.raises(ValueError, match="Wrong verified"):
        tower_card_text.generate(tmp_path, "native", existing, additions)


@pytest.fixture
def stock_cards(tmp_path, monkeypatch):
    import cv2

    from agent.production import paths
    from agent.production.vision import prebuilt_card_art as bank
    from agent.production.defaults.assets import PublicAssetSource

    runtime = tmp_path / art.HIRO
    monkeypatch.setattr(paths, "root", lambda: runtime)
    monkeypatch.setattr(bank, "ROOT", runtime)
    write(runtime / "assets/pack/sprites/example", b"sprite")
    source = PublicAssetSource()
    monkeypatch.setattr(bank.assets, "source", lambda: source)
    write(tmp_path / art.MASTER_POINTER, {"database": "old/catalog.sqlite"})
    features = tmp_path / art.CARD_FEATURES
    features.parent.mkdir(parents=True)
    rng = np.random.default_rng(14)
    pixels = {key: rng.integers(256, size=(2, *shape), dtype=np.uint8) for key, shape in bank._SHAPES.items()}
    np.savez_compressed(features, names=[A, B, C], rows=np.array([0, 1, 1], dtype=np.uint16), **pixels,
                        hiro=art.HIRO_REVISION, master=art.MASTER, opencv=cv2.__version__,
                        master_pointer_sha256=art.digest(tmp_path / art.MASTER_POINTER))
    np.savez_compressed(tmp_path / art.CARD_RENDERS, names=[A, B, C],
                        imgs=rng.integers(256, size=(3, 48, 48, 3), dtype=np.uint8))
    previous = [dict(id="first", upgradeCount=0, assetId=A, rarity="Sr", category="ActiveSkill", isCharacterAsset=False),
                dict(id="second", upgradeCount=0, assetId=B.rsplit("-", 1)[0], rarity="N",
                     category="MentalSkill", isCharacterAsset=True)]

    def catalog(cards):
        with zipfile.ZipFile(tmp_path / art.CATALOG, "w") as archive:
            archive.writestr("tables/ProduceCard.jsonl", b"".join(
                tower_card_master._encoded([card["id"], 0, i, card]) for i, card in enumerate(cards)))

    (tmp_path / art.CATALOG).parent.mkdir(parents=True)
    catalog(previous)
    files = {p.relative_to(runtime).as_posix(): art.digest(p) for p in runtime.rglob("*") if p.is_file()}
    write(tmp_path / art.HIRO_MANIFEST, dict(files=files, source_revisions=dict(hiro=art.HIRO_REVISION, master=art.MASTER)))
    monkeypatch.setattr(art, "HIRO_SHA", art.digest(tmp_path / art.HIRO_MANIFEST))
    return bank, previous, catalog


def test_projected_master_keeps_the_card_readers_and_all_pixels(tmp_path, stock_cards, monkeypatch):
    from agent.production.vision import card_icon_render

    bank, previous, catalog = stock_cards
    original = {key: bank._load(key) for key in bank._SHAPES}
    rendered = card_icon_render.templates()
    assert all(original.values()) and rendered is not None
    old_hash = art.digest(tmp_path / art.MASTER_POINTER)

    def project_tables(*_):
        catalog([*previous, dict(previous[0], id="new", assetId="not_in_index")])
        return dict(arena_text_revision="text", arena_additions={"ProduceCard": 1}), previous

    def export(root, runtime, work):
        write(root / art.ROAD / "tower-master.gkmp", b"worker data")
        native = runtime / "native.json"
        write(native, {})
        return native

    monkeypatch.setattr(tower_card_master, "_arena", lambda *_: ({"master": "arena"}, []))
    monkeypatch.setattr(tower_card_master, "_update_tables", project_tables)
    monkeypatch.setattr(tower_card_master, "_restore", lambda _, db, __: db.write_bytes(b"projected"))
    monkeypatch.setattr(tower_card_master, "_export", export)
    result = tower_card_master.project(tmp_path)
    art.bound_card_files(tmp_path, result["runtime"])
    assert art.digest(tmp_path / art.MASTER_POINTER) != old_hash
    assert bank._load(None)[0] == [A, B, C]
    for key, (labels, pixels) in original.items():
        current, actual = bank._load(key)
        assert current == labels == [A, B, C]
        np.testing.assert_array_equal(pixels, actual)
        np.testing.assert_array_equal(actual[1], actual[2])
    assert bank.render_archive() == tmp_path / art.CARD_RENDERS
    labels, pixels = card_icon_render.templates()
    assert labels == rendered[0]
    np.testing.assert_array_equal(pixels, rendered[1])


@pytest.mark.parametrize("change", [
    {"id": "other"}, {"assetId": "elsewhere"}, {"isCharacterAsset": False},
    {"rarity": "Ssr"}, {"category": "ActiveSkill"}, {"upgradeCount": 1}, None,
])
def test_card_binding_rejects_wrong_source_or_changed_rendering(tmp_path, stock_cards, change):
    _, previous, catalog = stock_cards
    pointer = tmp_path / art.MASTER_POINTER
    features = tmp_path / art.CARD_FEATURES
    before = art.digest(features)
    old_hash = art.digest(pointer) if change else "a" * 64
    catalog([previous[0], previous[1] | (change or {})])
    with pytest.raises(ValueError, match="render style" if change else "input master"):
        tower_card_master._bind_card_index(features, pointer, old_hash, previous, tmp_path / art.CATALOG, tmp_path)
    assert art.digest(features) == before


@pytest.mark.parametrize("name", [art.MASTER_POINTER, art.CARD_FEATURES, art.CARD_RENDERS])
def test_card_reader_input_must_match_the_manifest(tmp_path, stock_cards, name):
    write(tmp_path / name, b"wrong")
    with pytest.raises(ValueError, match="master or index"):
        art.bound_card_files(tmp_path, art.HIRO_SHA)


def test_shipped_text_keeps_normal_and_upgraded_cost_and_effect_fragments():
    text = json.loads(tower_card_text.SOURCE.read_bytes())
    added = {name: [dict(id=key, upgradeCount=grade) for key, grade, _ in group]
             for name, group in text["tables"].items()}
    _, changes = tower_card_text.apply_text({}, added, text["arena_master"])
    assert not changes
    family = {row["upgradeCount"]: row["produceDescriptions"] for row in added["ProduceCard"]
              if row["id"] == "p_card-01-ido-3_340"}
    assert set(family) == {0, 1, 2, 3}
    for level, amount in ((0, 2), (1, 6)):
        assert "集中消費1" in "".join(part["text"] for part in family[level] if part["isCost"])
        assert f"元気+{amount}" in "".join(part["text"] for part in family[level] if not part["isCost"])


def test_current_gallery_includes_arena_primary_images_without_expanding_the_supplement(
        tmp_path, reviewed_supplement, monkeypatch):
    report, files = reviewed_supplement
    rows = [dict(manifest_sha256=key, selected_names=n) for key, n in
            zip(art.CLASSIFIER_V3, (*art.DISPLAY_COUNTS[:-1], 1, 4), strict=True)]
    write(tmp_path / art.CLASSIFIER, {"sources": {"datasets": rows}})
    report.update(names=2333, png=2044, datasets=rows + report["datasets"][-1:])
    digest, tag = art.PUBLIC_ART[art.GALLERY_V3]
    for name in ("ASSET_PROVENANCE.md", "tools/deployment/public/ASSET_PROVENANCE.md"):
        notice = (ROOT / name).read_text(encoding="utf-8")
        assert digest in notice and tag in notice
    monkeypatch.setitem(art.PUBLIC_ART, art.GALLERY_V3, (art._output_id(files), NOTICE))
    assert art.admit(tmp_path, report, files)["sources"] == list(art.GALLERY_V3)
    report["datasets"][-1]["art_names"] = report["names"]
    with pytest.raises(ValueError, match="supplement"):
        art.admit(tmp_path, report, files)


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
