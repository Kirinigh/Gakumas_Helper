"""Generate and qualify the managed tower gallery. The CLI is a read-only local rehearsal."""

from __future__ import annotations

import io
import re
import sys
import json
import stat
import shutil
import hashlib
import zipfile
import argparse
import tempfile
import subprocess
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Resolve the release checkout even with -I and an unrelated working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from tools.deployment import formation_probe
except ModuleNotFoundError:
    import formation_probe

ROAD = "data/idol_road"
ART = ROAD + "/card-art"
CORE = "libs/MFAAvalonia.Core.dll"
TOOLS = ("FormationManager.cmd", "library_bridge.py", "manage.py", "route_import.py")
GENERATOR = "tools/card-embedding/build_formation_card_art.py"
CLASSIFIER = "data/skill_card_classification.json"
HIRO_REVISION = "df0d2ae9d50f2898c8ef196311a0a6a3b349ae19"
MASTER = "0ba551c6c3f80abbc17ff046393c5a7461cf4167"
HIRO = ROAD + "/rust_gnrpa/" + HIRO_REVISION
CATALOG = HIRO + "/vendor/gakumas-player/data/master/" + MASTER + "/catalog.tables"
HIRO_MANIFEST = HIRO + "/runtime-manifest.json"
MASTER_POINTER = HIRO + "/vendor/gakumas-player/data/master/current.json"
CARD_FEATURES = HIRO + "/assets/pack/card-index-v1/features.npz"
CARD_RENDERS = HIRO + "/assets/pack/card-index-v1/rendered-memory.npz"
# Building a data-only candidate must remain reproducible after selecting
# its output as the package target. Never accept both in the release check.
HIRO_SOURCE_SHA = "89e92029039ef815102508c4dbac04d040b629a853b918d62843462e4af9d4eb"
HIRO_SHA = "b9d5609283c299d4741d4ae435e89f0a667f2bf5461140854836efed2053a4eb"
# The verified rule input remains reproducible by itself. Only the derived
# runtime containing the paired arena card additions is a release target.
TOWER_SHA = "97b9a446d567eab2ed5267eed28e96731b89702d3851a2f1d6816c91329cffe1"
WORKER = "idol-road-engine.exe"
ENGINE_REVISION = "b9d8a91a6326a56b91e7497f2e20f805179469fa"
RUNTIME = {
    "seedlock_fast.exe": "68662a102e12ca7d3796c4bf6e2e82dc169f4556bec949a897871dd338b4737f",
    "tower-master.gkmp": "941601ce0315e45fe910e4e089a4ce0b48426fdf5e9076ea529f1dd8187b5d7d",
    "LICENSE.gakumas-engine": "d8cc0cdaf759e418969d0ca1434be4951efb3d65899184acdfefc8a917820df1",
    "LICENSE.seedlock-fast": "d8cc0cdaf759e418969d0ca1434be4951efb3d65899184acdfefc8a917820df1",
}
NAME = re.compile(r"img_general_skillcard_[a-z0-9_-]+")
# Release scope is the derived 72px gallery, never the source datasets.
# These are the contributing manifests in v1.0.5 classifier order. A new
# classifier-only placeholder batch must not change an unchanged gallery.
GKH_GALLERY_SOURCES = (
    "98418ecc67af1da574766c5cb060aeecdb9692a798ccc453a733d9061492bbf1",
    "06148f80d44fcea0f053047ab546e6ccbdb51bd1809d2c1a8b8adaa4291f0667",
    "68666c7d9cbfeec09978933896ca731272ec50eceebd7cb5307bd94723ae3e28",
    "f27805f9762dfc44be2f7c1733024b0be41bd517ac55b53c5bab11b80cbf6aa0",
    "81eb160957a3545e0c080c9e7f5d3f01f46d4832ae8e76acd9b806384249297c",
    "48160be76dadeb23c2b326d29c862f704bc8f8dbb3e2edc18df2b7fa436d98b0",
    "2fa9fc4abf623f80bfccc3fc5ddfe388ece58be749a0df11c9565dcff7f6ef23",
    "de434954d1aaf9deeb8b104ec7fe4947b61c91a4294e168a76d141055d855aa7",
    "fc5a23f6c675d07aa9bee9bb6fe3deb50ece0421692eef6fa5412542f4201c25",
    "e3c73345bcb4ae37673cadd9b9e4b7fefe8a16aaaf8a6512efa3f59e77f3526b",
    "72762bf61e609526c71ca7c012f53b7312e57582f0443d3f1e14a4b4c3d329dc",
    "faf06670ae7ee19444b5c0de9cc9342df08020b36288f8accb3375463b4a0397",
)
# The classifier still covers the entire ordered list, including the batch
# that supplies zero thumbnails. The last archive serves display only.
CLASSIFIER_V2 = GKH_GALLERY_SOURCES + (
    "d8d3ea5d2f371499c15721d1fd8e921117f81d8236a326bbaffd7a2a5573e172",
    "2cc9e6666975ad0defe15053e6afb18a65b43613e30aaa8453c5d9a2f7096ea1",
    "0fcdcc93363ed43ae55981ec3109e8b81c813e7fbe9df3aaf3d2d879142f61a4",
)
DISPLAY_MASTER = "0ba551c6c3f80abbc17ff046393c5a7461cf4167"
DISPLAY_MANIFEST = "21aec019ac0a8518c37baf8d4fcbca41c125ca9d2c8cc554d9dfe62f9e34da53"
DISPLAY_ARCHIVE = "b6a4d9d8cae0916e20904c8626864f39e1c3f757a602e6412af1f40271a045d3"
DISPLAY_COUNTS = (2061, 4, 3, 2, 2, 2, 3, 1, 85, 4, 3, 4, 2, 1, 0)
GALLERY_V2 = CLASSIFIER_V2[:-1] + (DISPLAY_MANIFEST,)
CLASSIFIER_V3 = CLASSIFIER_V2 + ("d42512de854db193c33133310aa998896f94601248c3e8076f0473c65363b975",)
GALLERY_V3 = CLASSIFIER_V3 + (DISPLAY_MANIFEST,)
DISPLAY_COVERAGE = {
    GALLERY_V2: (DISPLAY_COUNTS, 2328, 2039),
    GALLERY_V3: (DISPLAY_COUNTS[:-1] + (1, 4), 2333, 2044),
}
PUBLIC_ART: dict[tuple[str, ...], tuple[str, str]] = {
    GKH_GALLERY_SOURCES: (
        "c09bba08496422982676ea89988ff50aa74b97c993846bd623c2630e551627a5",
        "GKH-formation-thumbnails-72-v1",
    ),
    GALLERY_V2: (
        "041fce017123d012a5285dcb5672668e127349ed2318cffac36d7b8303a3619f",
        "GKH-formation-thumbnails-72-v2",
    ),
    GALLERY_V3: (
        "3c07d511436bae1826fbf5bbad064bd49ee8f7d565c9cf3c140db88c0722a0fa",
        "GKH-formation-thumbnails-72-v3",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _regular(path: Path, *, directory: bool = False) -> None:
    info = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    if not check(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Unexpected link or file type: {path.name}")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate thumbnail alias")
    return obj


def _thumbnail(path: Path) -> None:
    from PIL import Image

    if not 0 < path.stat().st_size <= 64 * 1024:
        raise ValueError(f"Empty or oversized card thumbnail: {path.name}")
    raw = path.read_bytes()
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as img:
            if img.size != (72, 72) or img.mode != "RGBA" or img.is_animated:
                raise ValueError("Expected one 72x72 RGBA image")
            img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            if img.info or not raw.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
                raise ValueError("Unexpected PNG metadata or trailer")
            visible = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
            if not img.getchannel("A").getbbox() or all(a == b for a, b in visible.getextrema()[:3]):
                raise ValueError("Blank card thumbnail")
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"Invalid thumbnail {path.name}: {error}") from error


def gallery(folder: Path, required: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    """One level, canonical filenames, one hop. No unreferenced files or shadows."""
    _regular(folder, directory=True)
    direct, aliases, files = {}, {}, {}
    for path in sorted(folder.iterdir()):
        _regular(path)
        if path.name == "aliases.json":
            if path.stat().st_size > 1024 * 1024:
                raise ValueError("Oversized thumbnail aliases")
            aliases = json.loads(path.read_bytes(), object_pairs_hook=_unique)
            if not isinstance(aliases, dict) or not aliases:
                raise ValueError("Omit aliases.json when there are no aliases")
        elif path.suffix == ".png" and NAME.fullmatch(path.stem):
            _thumbnail(path)
            direct[path.stem] = path.stem
        else:
            raise ValueError(f"Unexpected gallery file: {path.name}")
        files[path.name] = digest(path)
    for name, target in aliases.items():
        if (not NAME.fullmatch(name) or not isinstance(target, str) or name in direct or target not in direct):
            raise ValueError(f"Invalid or indirect thumbnail alias: {name}")
    physical = direct | aliases
    if not required or physical.keys() != required:
        raise ValueError(f"Incomplete or extra card art: {sorted(physical.keys() ^ required)[:4]}")
    return physical, files


def bound_card_files(root: Path, expected: str) -> dict:
    """Check both sides of the card reader's binding against the pinned manifest."""
    _regular(root / HIRO_MANIFEST)
    if digest(root / HIRO_MANIFEST) != expected:
        raise ValueError("Unexpected tower runtime manifest")
    manifest = json.loads((root / HIRO_MANIFEST).read_bytes())
    for name in (CATALOG, MASTER_POINTER, CARD_FEATURES, CARD_RENDERS):
        _regular(root / name)
        if digest(root / name) != manifest["files"].get(name.removeprefix(HIRO + "/")):
            raise ValueError(f"Wrong formation master or index: {name}")
    return manifest


def catalog(root: Path) -> tuple[list, dict, set]:
    """Independent oracle from the exact tables which the packaged bridge opens."""
    bound_card_files(root, TOWER_SHA)
    with zipfile.ZipFile(root / CATALOG) as archive:
        def rows(table):
            return [json.loads(line)[-1] for line in archive.read(f"tables/{table}.jsonl").splitlines()]

        towers = sorted(row["id"] for row in rows("Tower"))
        definitions = rows("ProduceCard")
    cards = {(c["id"], c["upgradeCount"]): (c["name"], c["assetId"], c["isCharacterAsset"]) for c in definitions}
    if not towers or not cards or len(cards) != len(definitions):
        raise ValueError("Empty or duplicate tower card definitions")
    required = {asset + ("-" + tower.split("-")[-1] if character else "")
                for _, asset, character in cards.values() for tower in towers}
    return towers, cards, required


def _output_id(files: dict) -> str:
    # An alias redirected to an existing, decodable image must also invalidate approval.
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def generate(snapshot: Path, root: Path, datasets, output: Path) -> dict:
    """Generate from explicit classifier inputs and a separately pinned display supplement."""
    if not datasets or not (snapshot / GENERATOR).is_file():
        raise ValueError("Formation UI requires the committed card generator and --formation-art-dataset inputs")
    command = [sys.executable, "-I", "-B", "-X", "utf8", snapshot / GENERATOR, "--catalog", root / CATALOG,
               "--classification", root / CLASSIFIER, "--output", output]
    for dataset in datasets:
        _regular(dataset, directory=True)
        _regular(dataset / "dataset_manifest.json")
        command.extend(("--dataset", dataset.resolve(strict=True)))
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=600)
    if result.returncode:
        raise ValueError("Formation gallery generator failed: " + result.stderr[-800:])
    return json.loads(result.stdout)


def _classifier_sources(root: Path) -> tuple[str, ...]:
    source = json.loads((root / CLASSIFIER).read_bytes())["sources"]["datasets"]
    return tuple(row["manifest_sha256"].lower() for row in source)


def _approval(root: Path, files: dict, pins: tuple[str, ...]) -> str:
    classifier = _classifier_sources(root)
    if DISPLAY_MANIFEST in classifier or len(set(classifier)) != len(classifier):
        raise ValueError("Invalid formation classifier inventory")
    if pins in DISPLAY_COVERAGE:
        reviewed = CLASSIFIER_V3 if pins == GALLERY_V3 else CLASSIFIER_V2
        if MASTER != DISPLAY_MASTER or classifier[:len(reviewed)] != reviewed:
            raise ValueError("Reviewed formation classifier or master changed")
    else:
        participating = set(pins)
        if (not pins or len(pins) != len(participating)
                or pins != tuple(key for key in classifier if key in participating)):
            raise ValueError("Formation thumbnail provenance does not match the shipped classifier")
    record = PUBLIC_ART.get(pins)
    if not record or not record[1] or record[1] not in (root / "ASSET_PROVENANCE.md").read_text(encoding="utf-8-sig"):
        raise ValueError("Missing reviewed formation thumbnail grant or provenance notice")
    if record[0] != _output_id(files):
        raise ValueError("Unapproved image bytes or thumbnail aliases")
    return record[1]


def admit(root: Path, report: dict, files: dict) -> dict:
    """Check the source inventory and the project's exact derived-art decision separately."""
    sources = report["datasets"]
    if (not sources or any(type(row.get("selected_names")) is not int or row["selected_names"] < 0 for row in sources)
            or not any(row["selected_names"] for row in sources)):
        raise ValueError("Missing selected thumbnail source counts")
    classifier = _classifier_sources(root)
    primary = sources[:len(classifier)]
    extra = sources[len(classifier):]
    if (tuple(row["manifest_sha256"].lower() for row in primary) != classifier
            or any("source_type" in row for row in primary)
            or any(row.get("source_type") != "formation_display_only" for row in extra)):
        raise ValueError("Formation generator input does not match the shipped classifier")
    selected = [row for row in sources if row["selected_names"]]
    pins = tuple(row["manifest_sha256"].lower() for row in selected)
    if extra:
        # Recheck the build report independently of the generator. Source flags
        # describe the raw inputs and never authorize publishing the originals.
        expected = {
            "source_type": "formation_display_only",
            "dataset": "kaa-game-data/skill_cards@" + DISPLAY_MASTER,
            "manifest_sha256": DISPLAY_MANIFEST,
            "archive_sha256": DISPLAY_ARCHIVE,
            "selected_names": 151, "role_variants": 141, "hidden_refinements": 10,
            "art_names": 2328, "redistribution": None,
        }
        if pins not in DISPLAY_COVERAGE:
            raise ValueError("Unexpected formation thumbnail source order")
        coverage, names, png = DISPLAY_COVERAGE[pins]
        counts = tuple(row["selected_names"] for row in primary)
        if (extra != [expected] or report.get("catalog") != DISPLAY_MASTER
                or report.get("usage") != "LOCAL_VALIDATION_ONLY"
                or counts[:len(coverage)] != coverage or sum(counts) != sum(coverage)
                or (report.get("names"), report.get("png"), report.get("aliases")) != (names, png, 289)):
            raise ValueError("Unexpected formation display supplement or coverage")
    # The historical dataset builder stamps local use on its raw training inputs.
    # Preserve that report. The project reviewed only the exact derivative below.
    if pins != GKH_GALLERY_SOURCES and pins not in DISPLAY_COVERAGE and (
        report.get("usage") != "PUBLIC_DISPLAY"
        or any(row.get("redistribution") != "PUBLIC_DISPLAY" for row in selected)
    ):
        raise ValueError("Formation inputs are local-only and no derived gallery has been reviewed")
    return {"sources": list(pins), "notice": _approval(root, files, pins)}


def check_display(root: Path, reference: Path, *, frame: Path | None = None) -> dict:
    towers, cards, required = catalog(root)
    expected, approved = gallery(reference, required)
    actual, files = gallery(root / ART, required)
    if actual != expected or files != approved:
        raise ValueError("Packaged card art or aliases differ from the independently generated gallery")
    return formation_probe.display(root, HIRO, towers, cards, expected, frame=frame)


def has_controls(interface: dict) -> bool:
    controls = {"road_profile", "road_deck"}
    for option in interface.get("option", {}).values():
        names = {row.get("name") for row in option.get("inputs") or []}
        if names & controls:
            if not controls <= names:
                raise ValueError("Incomplete formation controls")
            return True
    if "IdolRoadSearch" in json.dumps(interface):
        raise ValueError("Tower search requires the formation controls")
    return False


def _payload(path: Path, expected: str) -> None:
    _regular(path)
    raw = path.read_bytes()
    if path.name.startswith("LICENSE."):
        raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Wrong tower runtime or license: {path.name}")


def _worker_input(snapshot: Path, runtime: Path, expected: str) -> None:
    """Bind the reviewed executable to build_engine.py's report and the frozen adapter."""
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("Use the verified tower engine SHA-256")
    _regular(runtime / "build.json")
    report = json.loads((runtime / "build.json").read_bytes())
    folder = snapshot / "tools/idol_road/engine"
    paths = ["Cargo.toml", "Cargo.lock", "tower.patch", *(p.relative_to(folder).as_posix()
             for p in (folder / "src").rglob("*.rs"))]
    inputs = {name: digest(folder / name) for name in paths}
    if report != {"revision": ENGINE_REVISION, "inputs": inputs, "binary": expected,
                  "license": digest(runtime / "LICENSE.gakumas-engine")}:
        raise ValueError("Tower engine report does not match the approved binary and exported sources")
    _payload(runtime / WORKER, expected)


def stage_runtime(snapshot: Path, root: Path, runtime: Path, engine_sha256: str) -> None:
    """Rebuild both tower masters from the verified rules and the staged arena data."""
    import subprocess

    from tools.deployment import hiro_master_build_input as master

    _regular(runtime, directory=True)
    _worker_input(snapshot, runtime, engine_sha256)
    hiro = runtime / "rust_gnrpa" / HIRO_REVISION
    _regular(hiro, directory=True)
    revision, tables, other = master._manifest(hiro, HIRO_SHA)
    if revision != MASTER:
        raise ValueError("Mismatched tower master")
    master._check_inventory(hiro, tables | other)
    (root / ROAD).mkdir(parents=True, exist_ok=False)
    shutil.copyfile(runtime / WORKER, root / ROAD / WORKER)
    for name, expected in RUNTIME.items():
        if name == "tower-master.gkmp":
            continue  # Regenerated below. The previous build's pack is never copied.
        _payload(runtime / name, expected)
        shutil.copyfile(runtime / name, root / ROAD / name)
    master._copy_verified(hiro, root / HIRO, tables | other)
    builder = snapshot / "tools/deployment/tower_card_master.py"
    result = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", builder, root.resolve()],
                            capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise ValueError("Tower card projection failed: " + result.stderr[-1200:])
    bound_card_files(root, TOWER_SHA)
    _payload(root / ROAD / "tower-master.gkmp", RUNTIME["tower-master.gkmp"])
    target = root / "tools/idol_road"
    target.mkdir(parents=True, exist_ok=False)
    for name in TOOLS:
        shutil.copyfile(snapshot / "tools/idol_road" / name, target / name)


def ui_inputs(snapshot: Path) -> dict:
    folder = snapshot / "tools/deployment/mfa/IdolRoad"
    return {p.name: digest(p) for p in sorted(folder.iterdir()) if p.suffix in (".cs", ".patch")}


def _critical(files: dict) -> list[str]:
    return [CORE, HIRO_MANIFEST, CATALOG, CLASSIFIER, "data/skill_cards.csv", "data/customizations.json", ROAD + "/" + WORKER,
            *(f"tools/idol_road/{name}" for name in TOOLS), *(f"{ROAD}/{name}" for name in RUNTIME),
            *(f"{ART}/{name}" for name in files)]


def stage_art(snapshot: Path, root: Path, datasets, ui: dict) -> dict:
    """Run before signing off a derived build. Never copy a user's caches or source trees."""
    if ui["inputs"] != ui_inputs(snapshot) or ui["sha256"] != digest(root / CORE):
        raise ValueError("Formation UI does not match this exported source and installed Core")
    with tempfile.TemporaryDirectory(prefix="gallery-", dir=root.parent) as temp:
        generated = Path(temp) / "card-art"
        report = generate(snapshot, root, datasets, generated)
        _, _, required = catalog(root)
        _, files = gallery(generated, required)
        provenance = admit(root, report, files)
        if sum(row["selected_names"] for row in report["datasets"]) != len(required):
            raise ValueError("Incomplete thumbnail source coverage")
        shutil.copytree(generated, root / ART)
        display = check_display(root, generated)
    return {
        "source": dict(hiro_revision=HIRO_REVISION, hiro_runtime_manifest_sha256=TOWER_SHA,
                       hiro_master_revision=MASTER, idol_road_engine_sha256=digest(root / ROAD / WORKER)),
        "formation_art": dict(provenance, ui_inputs=ui["inputs"], display=display),
        "critical_files": {name: digest(root / name).upper() for name in _critical(files)},
    }


def validate_binding(root: Path, build: dict, interface: dict) -> tuple | None:
    """Check the target itself. A historical source of an upgrade need not have art."""
    controls = has_controls(interface)
    if not (controls or "formation_art" in build or (root / ART).exists() or (root / formation_probe.BRIDGE).exists()
            or (root / "agent/idol_road_search").exists()):
        return  # Historical packages without the formation window.
    claim = build.get("formation_art")
    if not controls or not isinstance(claim, dict) or set(claim) != {"sources", "notice", "ui_inputs", "display"}:
        raise ValueError("Formation UI, art or source approval missing from release")
    if claim["ui_inputs"] != ui_inputs(Path(__file__).resolve().parents[2]):
        raise ValueError("Rebuild Core from this release checkout's exported formation inputs")
    source = build.get("source", {})
    if (source.get("hiro_revision") != HIRO_REVISION or source.get("hiro_runtime_manifest_sha256") != TOWER_SHA
            or source.get("hiro_master_revision") != MASTER
            or source.get("idol_road_engine_sha256") != digest(root / ROAD / WORKER)):
        raise ValueError("Unpaired formation runtime or engine")
    if {p.name for p in (root / "tools/idol_road").iterdir()} != set(TOOLS):
        raise ValueError("Unexpected tower bridge files")
    if ({p.name for p in (root / ROAD).iterdir()} != {*RUNTIME, WORKER, "card-art", "rust_gnrpa"}
            or {p.name for p in (root / ROAD / "rust_gnrpa").iterdir()} != {HIRO_REVISION}):
        raise ValueError("Unexpected tower runtime files")
    for name, expected in RUNTIME.items():
        _payload(root / ROAD / name, expected)
    towers, cards, required = catalog(root)
    physical, files = gallery(root / ART, required)
    notice = _approval(root, files, tuple(claim["sources"]))
    if notice != claim["notice"] or any(
        build["critical_files"].get(name, "").lower() != digest(root / name) for name in _critical(files)
    ):
        raise ValueError("Unbound formation provenance or payload")
    return towers, cards, physical


def validate_package(root: Path, build: dict, interface: dict) -> None:
    """Run the actual display check even for candidates assembled outside the CLI."""
    binding = validate_binding(root, build, interface)
    if binding and build["formation_art"]["display"] != formation_probe.display(root, HIRO, *binding):
        raise ValueError("Packaged formation display differs from the derived build")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, fromfile_prefix_chars="@")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--formation-art-dataset", type=Path, action="append", required=True)
    parser.add_argument("--frame", type=Path)
    args = parser.parse_args()
    root = args.candidate.resolve(strict=True)
    if args.frame and args.frame.resolve().is_relative_to(root):
        parser.error("Use an evidence path outside the candidate")
    with tempfile.TemporaryDirectory(prefix="gkh-gallery-") as scratch:
        reference = Path(scratch) / "card-art"
        report = generate(Path(__file__).resolve().parents[2], root, args.formation_art_dataset, reference)
        display = check_display(root, reference, frame=args.frame)
        try:
            approval = admit(root, report, {p.name: digest(p) for p in reference.iterdir()})
            gallery_release = {"approved": True, "notice": approval["notice"]}
        except (OSError, ValueError) as error:
            gallery_release = {"approved": False, "reason": str(error)}
        print(json.dumps({"diagnostic_only": True, "source_usage": report["usage"],
                          "gallery_release": gallery_release, "display": display}))


if __name__ == "__main__":
    _main()
