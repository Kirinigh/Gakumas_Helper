"""Seed the isolated exam build from the explicit offline toolchain and Cargo.lock."""

import os
import re
import stat
import shutil
import hashlib
import tomllib
import argparse
from pathlib import Path


def _local_path(path: Path) -> Path:
    if not path.is_absolute() or ".." in path.parts or (os.name == "nt" and path.drive.lower() != "c:"):
        raise ValueError(f"Expected a project input on C: {path}")
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Redirected build input: {item}")
    return path


def _index_key(name):
    name = name.lower()
    if len(name) < 3:
        return Path(str(len(name)), name)
    if len(name) == 3:
        return Path("3", name[0], name)
    return Path(name[:2], name[2:4], name)


def _cargo_files(home, lock):
    """Leave optional crates absent on this host to cargo --locked --offline."""
    registry = home / "registry"
    indexes = [p for p in _local_path(registry / "index").iterdir()
               if re.fullmatch(r"index[.]crates[.]io-[0-9a-f]{16}", p.name)]
    if not indexes:
        raise FileNotFoundError("Missing offline crates.io index")
    files = {}
    for index in indexes:
        files[index / "config.json"] = None
        for package in lock["package"]:
            if "source" not in package:
                continue
            name, version, digest = package["name"], package["version"], package["checksum"]
            if (package["source"] != "registry+https://github.com/rust-lang/crates.io-index"
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
                    or not re.fullmatch(r"[0-9][0-9A-Za-z.+-]*", version)
                    or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError("Expected a locked crates.io dependency")
            entry = index / ".cache" / _index_key(name)
            crate = registry / "cache" / index.name / f"{name}-{version}.crate"
            if _local_path(entry).is_file():
                files[entry] = None
            if _local_path(crate).is_file():
                files[crate] = digest
    return {_local_path(path): digest for path, digest in files.items()}


def prepare_cargo(*, scratch: Path, manifest: Path, toolchain: Path) -> None:
    """Copy only registry index entries and locked archives into a fresh Cargo home."""
    root = _local_path(toolchain.absolute())
    origin = root / "cargo-home"
    lock = tomllib.loads(_local_path(manifest.absolute().with_name("Cargo.lock")).read_text("utf-8"))
    files = _cargo_files(origin, lock)
    scratch = _local_path(scratch.absolute())
    if scratch.is_relative_to(origin) or shutil.disk_usage(scratch).free < sum(p.stat().st_size for p in files):
        raise ValueError("Cargo needs an independent temporary directory with sufficient space")
    destination = scratch / "cargo-home"
    destination.mkdir()
    for path, expected in files.items():
        target = destination / path.relative_to(origin)
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source, target.open("xb") as output:
            shutil.copyfileobj(source, output)
        if expected:
            with target.open("rb") as copied:
                if hashlib.file_digest(copied, "sha256").hexdigest() != expected:
                    raise ValueError(f"Cargo.lock checksum differs for {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--toolchain", type=Path, required=True)
    prepare_cargo(**vars(parser.parse_args()))
