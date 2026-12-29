"""Stage the pinned offline GK calculator. Never start the workbench or import its plugins."""
from __future__ import annotations

import json
import hashlib
import zipfile
import argparse
import tempfile
import subprocess
from pathlib import Path

VERSION = "1.0.52"
ARCHIVE_NAME = f"GKArenaTool-{VERSION}-user-Windows-x64.zip"
SOURCE = f"https://github.com/BriAutumn/GKArenaTool/releases/tag/v{VERSION}"
ARCHIVE_SHA256 = "257abcd0eafe9d778e7066f1d33349eafc51a0092c91bfa72801ee88795bb6ee"
_MODULES = {
    "src/gkshot": ("__init__", "arena_strategy", "game_master", "models", "native_update", "workbench_lifetime"),
    "src/gkshot/adapters": ("__init__", "arena_binary"),
    "tools/arena_cpp": ("__init__", "compile_rules", "engine"),
    "tools/arena_effects": (
        "__init__", "auto_play", "choices", "compiler", "hold", "match",
        "native_rules", "payments", "scoring", "settlement", "worker",
    ),
}


def calculator_files(candidate: Path, interface: dict) -> set[str]:
    """Require the default engine in both clean and incrementally assembled candidates."""
    choice = interface.get("option", {}).get("竞技场模拟引擎")
    if choice is None and not (candidate / "agent/arena_winrate/gka_adapter.py").is_file():
        return set()  # A legacy, RIS-only package.
    if not isinstance(choice, dict) or choice.get("default_case") != "gka":
        raise ValueError("Missing GKArenaTool default selection")
    selected = {case["name"]: case["pipeline_override"]["ChallengeEngineConfig"]["attach"].get("engine")
                for case in choice["cases"]}
    if selected != {"gka": "gka", "ris": "ris"}:
        raise ValueError("Invalid simulator selection overrides")
    root = candidate / "assets/arena-gka"
    info = json.loads((root / "release.json").read_bytes())
    data = json.loads((root / "data/runtime/node/manifest.json").read_bytes())
    if (info["archive_sha256"] != ARCHIVE_SHA256 or info["workbench_version"] != VERSION
            or info["engine_api"] != 3 or info["data"]["engine"] != data["revision"]
            or info["data"]["master"] != data["master"]):
        raise ValueError("Mismatched GK calculator and native tables")
    required = {
        "release.json", "portable/arena-cpp/arena.exe", "THIRD_PARTY.md", "licenses/GKTools.txt",
        "data/runtime/node/manifest.json",
        *(f"{folder}/{name}.py" for folder, modules in _MODULES.items() for name in modules),
        *(f"data/runtime/node/{name}" for name in _data_names(data)),
    }
    return {"agent/arena_winrate/gka_adapter.py", "agent/arena_winrate/_gka_worker.py",
            "agent/arena_winrate/_gka_scores.py", *(f"assets/arena-gka/{name}" for name in required)}


def _data_names(manifest):
    names = manifest["files"]
    if not isinstance(names, dict) or not {"catalog/stages.json", "native-rules.json"} <= names.keys():
        raise ValueError("Missing GK data")
    for name in names:
        if not name.endswith(".json") or ".." in Path(name).parts or Path(name).anchor:
            raise ValueError("Invalid GK data path")
    return names


def stage_gka(archive: Path, destination: Path) -> dict:
    """Extract just the local scoring dependency into a new staging directory."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"Unexpected {ARCHIVE_NAME} content")
        with zipfile.ZipFile(stream) as package:
            def file(name):
                return package.read("GKArenaTool/" + name)

            meta = json.loads(file("release.json"))
            prefix = "portable/seed/runtime/node/"
            manifest = json.loads(file(prefix + "manifest.json"))
            if (meta["workbench_version"] != VERSION or meta["engine_api"] != 3
                    or meta["data"]["engine"] != manifest["revision"] or meta["data"]["master"] != manifest["master"]):
                raise ValueError("Inconsistent GK calculator and bundled catalog")
            binary = "portable/arena-cpp/arena.exe"
            payload = {binary: file(binary), "THIRD_PARTY.md": file("THIRD_PARTY.md"),
                       "licenses/GKTools.txt": file("licenses/GKTools.txt")}
            if hashlib.sha256(payload[binary]).hexdigest() != meta["arena_cpp_sha256"]:
                raise ValueError("Incorrect GK simulator executable")
            for folder, names in _MODULES.items():
                for module in names:
                    name = f"{folder}/{module}.py"
                    payload[name] = file(name)
            payload["data/runtime/node/manifest.json"] = file(prefix + "manifest.json")
            for name, digest in _data_names(manifest).items():
                raw = file(prefix + name)
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError(f"GK data mismatch: {name}")
                payload["data/runtime/node/" + name] = raw
            info = {k: meta[k] for k in ("workbench_version", "engine_api", "arena_cpp_sha256", "data")}
            info.update(source=SOURCE, archive_sha256=ARCHIVE_SHA256)
            payload["release.json"] = (json.dumps(info, indent=2) + "\n").encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "arena-gka"
        for relative, content in payload.items():
            target = root / relative
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(content)
        root.rename(destination)
    return info


def check_runtime(candidate: Path, cwd: Path, env: dict[str, str]) -> None:
    """Exercise the packaged bridge and the 499 translation with the embedded interpreter."""
    root = candidate / "assets/arena-gka"
    manifest = json.loads((root / "release.json").read_bytes())
    if manifest["workbench_version"] != VERSION or manifest["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("Unexpected GK input for the release")
    loadout = {
        "params": [2100, 1700, 2300, 60], "pItemIds": [381, 0, 0, 0],
        "skillCardIdGroups": [[735, 499, 0, 0, 0, 0], [0] * 6],
        "customizationGroups": [[{}, {"42": 1}, {}, {}, {}, {}], [{}] * 6],
    }
    request = {
        "request_id": "offline-smoke", "revision": manifest["data"]["engine"],
        "stream": 0, "seed": 400, "season": 58, "simulations": 1,
        "team": {"supportBonus": 0.05, "stages": [{"stageId": 223, "members": [{"loadout": loadout}]}]},
    }
    proc = subprocess.run(
        (str(candidate / "python/python.exe"), "-I", "-B", "-X", "utf8",
         str(candidate / "agent/arena_winrate/_gka_worker.py"), str(root), str(candidate / "data"),
         str(candidate / "assets/arena-winrate/node_modules/gakumas-data/json"), "--arena-round"),
        cwd=cwd, env=env, input=json.dumps(request).encode() + b"\n", capture_output=True, timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise ValueError((proc.stdout or proc.stderr).decode(errors="replace")[-500:])
    result = json.loads(proc.stdout)
    if (result["request_id"] != request["request_id"] or result["revision"] != request["revision"]
            or len(result["scores"]) != 1 or len(result["scores"][0]) != 1
            or type(result["scores"][0][0]) is not int or result["scores"][0][0] < 0):
        raise ValueError("GK did not return a complete score sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage_gka(args.archive, args.output), indent=2))
