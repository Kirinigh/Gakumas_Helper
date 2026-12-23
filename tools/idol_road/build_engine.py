"""Build the high-score worker from an isolated, pinned gakumas-engine tree."""

import os
import sys
import json
import shutil
import zipfile
import argparse
import tempfile
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from idol_road.build import REVISION, sha256, portable_flags

SOURCE = Path(__file__).with_name("engine")
BINARY = "idol-road-engine.exe"
LICENSE = "LICENSE.gakumas-engine"


def inputs():
    files = ["Cargo.toml", "Cargo.lock", "tower.patch"]
    files += [source.relative_to(SOURCE).as_posix() for source in sorted((SOURCE / "src").rglob("*.rs"))]
    return {relative: sha256(SOURCE / relative) for relative in files}


def verify(output):
    manifest = json.loads((output / "build.json").read_bytes())
    if (manifest["revision"] != REVISION or manifest["inputs"] != inputs()
            or manifest["binary"] != sha256(output / BINARY) or manifest["license"] != sha256(output / LICENSE)):
        raise ValueError("Rebuild the Tower worker with the current adapter and pinned engine")
    return manifest


def build_worker(engine, output, *, offline=False, portable=False):
    engine = engine.resolve(strict=True)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        archive = work / "engine.zip"
        subprocess.run(["git", "-C", engine, "archive", "--format=zip", f"--output={archive}", REVISION,
                        "Cargo.lock", "Cargo.toml", "LICENSE", "crates"], check=True)
        tree = work / "gakumas-engine"
        with zipfile.ZipFile(archive) as files:
            files.extractall(tree)
        adapter = work / "adapter"
        sources = inputs()
        for relative in sources:
            path = adapter / relative
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(SOURCE / relative, path)
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(work), CARGO_TARGET_DIR=str(work / "target"))
        if portable:
            cargo_home = Path(env.get("CARGO_HOME", Path.home() / ".cargo")).resolve(strict=True)
            env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([
                *portable_flags(work), f"--remap-path-prefix={cargo_home}=/_/cargo",
            ])
        for flags in (["--check"], []):
            subprocess.run(["git", "apply", *flags, adapter / "tower.patch"], cwd=tree, env=env, check=True)
        cmd = ["cargo", "build", "--locked", "--release"]
        if offline:
            cmd.append("--offline")
        subprocess.run(cmd, cwd=adapter, env=env, check=True)
        shutil.copyfile(work / "target/release" / BINARY, output / BINARY)
        shutil.copyfile(tree / "LICENSE", output / LICENSE)
        manifest = dict(revision=REVISION, inputs=sources, license=sha256(output / LICENSE),
                        binary=sha256(output / BINARY))
        (output / "build.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return verify(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path, help="Local gakumas-engine checkout containing the pinned commit")
    parser.add_argument("output", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--portable", action="store_true", help="Path-independent Windows MSVC release input")
    args = parser.parse_args()
    print(build_worker(args.engine, args.output, offline=args.offline, portable=args.portable)["binary"])
