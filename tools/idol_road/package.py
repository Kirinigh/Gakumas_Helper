"""Prepare a separate, local-only Windows test build. Never update an installed client."""

import sys
import json
import shutil
import zipfile
import argparse
import tempfile
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from idol_road import build_engine
from idol_road.build import REVISION, sha256, build_scanner
from idol_road.build_ui import REVISION as MFA_REVISION
from idol_road.build_ui import BASE_PATCH_HASH, inputs

ARCHIVE_SHA256 = "13b91735eb8a20c10b5b39836ee104d8f51ba88f52ad53e2cff11073563ca19a"
NATIVE_SHA256 = "0844f8fb711b36da3a7e0f1dd0cace819e437fea65fa235c890e8e69fb95ca4f"

OVERLAY = (
    "agent/custom/action/produce.py",
    "agent/live_decision/high_score/gkms_master_forms.py",
    "agent/live_decision/hiro_maa_exam.py",
    "agent/live_decision/idol_road_choice.py",
    "agent/live_decision/idol_road_formation.py",
    "agent/live_decision/idol_road_maa.py",
    "agent/live_decision/idol_road_native.py",
    "agent/live_decision/idol_road_navigation.py",
    "assets/interface.json",
    "assets/lang/zh-CN.json",
    "assets/lang/zh-Hant.json",
    "assets/resource/base/pipeline/IdolRoad.json",
    "tools/idol_road/manage.py",
    "tools/idol_road/route_import.py",
    "tools/idol_road/library_bridge.py",
    "tools/idol_road/pack_master.py",
    "THIRD_PARTY_NOTICES/IDOL-ROAD-SEEDLOCK.md",
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def gui_component(directory):
    binary = directory / "MFAAvalonia.Core.dll"
    metadata = json.loads((directory / "build.json").read_bytes())
    if (metadata["revision"] != MFA_REVISION or metadata["base_patch"] != BASE_PATCH_HASH
            or metadata["inputs"] != inputs() or metadata["sha256"] != sha256(binary)):
        raise ValueError("Rebuild the Idol Road GUI against the current inputs")
    return binary, metadata


def create(archive, engine, destination, gui, worker):
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Expected the official unmodified Windows x86_64 v1.0.5 release")
    if destination.exists():
        raise FileExistsError(f"Choose a new destination. Existing files will not be replaced: {destination}")
    component, details = gui_component(gui)
    backend = build_engine.verify(worker)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        build_dir = Path(work) / "build"
        build_scanner(engine, build_dir)
        app = Path(work) / "client"
        with zipfile.ZipFile(archive) as package:
            package.extractall(app)
        native, = app.glob("data/idol_road/rust_gnrpa/*/src/gakumas_exam_rs.pyd")
        if sha256(native) != NATIVE_SHA256:
            raise ValueError("Unexpected Hiro binary")
        files = {name.removeprefix("assets/"): ROOT / name for name in OVERLAY}
        files["libs/MFAAvalonia.Core.dll"] = component
        for source in (ROOT / "agent/idol_road_search").glob("*.py"):
            files[source.relative_to(ROOT).as_posix()] = source
        files["FormationManager.cmd"] = Path(__file__).with_name("FormationManager.cmd")
        for name in (build_engine.BINARY, build_engine.LICENSE):
            files["data/idol_road/" + name] = worker / name
        for name in ("seedlock_fast.exe", "LICENSE.seedlock-fast"):
            files["data/idol_road/" + name] = build_dir / name
        hashes = {}
        for relative, source in files.items():
            target = app / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            hashes[relative] = sha256(target)
        # Use the release's own Python and catalog, independent of the host
        # Python version and any separately installed Hiro or MainWheel.
        pack_name = "data/idol_road/tower-master.gkmp"
        subprocess.run([app.resolve() / "python/python.exe", "-B", "-X", "utf8",
                        "tools/idol_road/pack_master.py", "data/idol_road/" + build_engine.BINARY, pack_name],
                       cwd=app, check=True)
        hashes[pack_name] = sha256(app / pack_name)
        manifest_path = app / "GAKUMAS_HELPER_BUILD.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["source"]["scope"] = "local Idol Road development build on v1.0.5"
        manifest["source"]["seedlock_revision"] = REVISION
        manifest["source"]["idol_road_engine"] = dict(backend, master=hashes[pack_name])
        manifest["source"]["idol_road_gui"] = details
        manifest["mfa_core"]["status"] = "LOCAL_DEVELOPMENT"
        manifest["mfa_core"]["payload"].update(sha256=details["sha256"].upper(), size=component.stat().st_size)
        manifest["critical_files"].update({key: value.upper() for key, value in hashes.items()})
        write_json(manifest_path, manifest)
        update = app / "GAKUMAS_HELPER_UPDATE.json"
        index = json.loads(update.read_bytes())
        index["files"].update(hashes)
        index["files"][manifest_path.name] = sha256(manifest_path)
        write_json(update, index)
        # The test client has local files that an official update would replace.
        write_json(app / "config/config.json", dict(CurrentLanguage="zh-CN", ResourceUpdateChannelInitialized=True,
                                                    EnableAutoUpdateResource=False))
        write_json(app / "config/pip_config.json", dict(enable_pip_update=False, enable_pip_install=False,
                                                        last_version="v1.0.5", mirror="", backup_mirrors=[]))
        app.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("engine", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--gui", type=Path, required=True, help="Output directory of build_ui.py")
    parser.add_argument("--worker", type=Path, required=True, help="Output directory of build_engine.py")
    args = parser.parse_args()
    create(args.archive, args.engine, args.destination, args.gui, args.worker)
    print(args.destination.resolve())
