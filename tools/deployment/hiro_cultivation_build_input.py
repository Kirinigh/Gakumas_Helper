"""Stage the fixed Hiro data consumed by the HIF cultivation runtime."""

from __future__ import annotations

import re
import json
import tarfile
import argparse
from hashlib import sha256
from pathlib import Path


class HiroCultivationBuildError(RuntimeError):
    pass


_CALENDAR = "vendor/gakumas-player/data/schedules/hif.json"
_CALENDAR_SOURCE = "vendor/gakumas-player/data/community/hif-wiki-tables.json"
_DRINK_SCALE = "data/value_tables/drink_scale.json"
HIF_RUNTIME_DATA = (_CALENDAR, _CALENDAR_SOURCE, _DRINK_SCALE)
_BUILD_MANIFEST = "GAKUMAS_HELPER_BUILD.json"


def _runtime(candidate: Path, build: dict) -> tuple[str, Path] | None:
    revision = build["source"].get("hiro_revision")
    if revision is None:
        return None
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise HiroCultivationBuildError("candidate has no full fixed Hiro revision")
    runtime = candidate / "data" / "idol_road" / "rust_gnrpa" / revision
    return revision, runtime


def _manifest(runtime: Path, revision: str) -> tuple[bytes, dict]:
    raw = (runtime / "runtime-manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["source_revisions"]["hiro"] != revision:
        raise HiroCultivationBuildError("candidate Hiro runtime and build select different revisions")
    return raw, manifest


def _validate_pair(files: dict[str, bytes], manifest: dict) -> None:
    calendar = json.loads(files[_CALENDAR])
    if calendar["master_commit"] != manifest["source_revisions"]["master"]:
        raise HiroCultivationBuildError("Hiro HIF calendar was generated for a different packaged master")
    source_digest = sha256(files[_CALENDAR_SOURCE].replace(b"\r\n", b"\n")).hexdigest()
    if source_digest != calendar["provenance"]["calendar_source_sha256"]:
        raise HiroCultivationBuildError("Hiro HIF calendar and wiki source table do not match")
    if not json.loads(files[_DRINK_SCALE])["by_class"]:
        raise HiroCultivationBuildError("Hiro interval drink scale table is empty")


def validate_hiro_cultivation_payload(candidate: Path, build: dict) -> None:
    """Validate the three data inputs of the staged product before sealing it."""
    entry = _runtime(candidate, build)
    if entry is None:
        return
    revision, runtime = entry
    try:
        raw, manifest = _manifest(runtime, revision)
        files = {}
        for name in HIF_RUNTIME_DATA:
            path = runtime / name
            if not path.is_file():
                raise HiroCultivationBuildError(f"missing Hiro cultivation runtime data: {name}")
            data = files[name] = path.read_bytes()
            if manifest["files"].get(name) != sha256(data).hexdigest():
                raise HiroCultivationBuildError(f"Hiro runtime manifest does not match {name}")
        _validate_pair(files, manifest)
        if build["source"].get("hiro_runtime_manifest_sha256") != sha256(raw).hexdigest():
            raise HiroCultivationBuildError("build manifest does not match the Hiro runtime manifest")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise HiroCultivationBuildError(f"cannot verify Hiro cultivation runtime data: {error}") from error


def stage_hiro_cultivation_data(candidate: Path, archive: Path) -> tuple[str, ...]:
    """Copy only live inputs from the fixed source archive before generating update state."""
    build_path = candidate / _BUILD_MANIFEST
    try:
        build = json.loads(build_path.read_bytes())
        entry = _runtime(candidate, build)
        if entry is None:
            raise HiroCultivationBuildError("candidate build has no fixed Hiro revision")
        revision, runtime = entry
        _, manifest = _manifest(runtime, revision)
        files = {}
        with tarfile.open(archive) as upstream:
            for name in HIF_RUNTIME_DATA:
                member = upstream.getmember(f"hiro-gakumas-hero-{revision}/{name}")
                if not member.isfile():
                    raise HiroCultivationBuildError(f"Hiro source archive entry is not a regular file: {name}")
                with upstream.extractfile(member) as stream:
                    files[name] = stream.read()
        _validate_pair(files, manifest)
        critical = build.get("critical_files", {})
        prefix = runtime.relative_to(candidate)
        for name, data in files.items():
            path = runtime / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            digest = manifest["files"][name] = sha256(data).hexdigest()
            relative = (prefix / name).as_posix()
            if relative in critical:
                critical[relative] = digest.upper()
        raw = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        manifest_name = "runtime-manifest.json"
        (runtime / manifest_name).write_bytes(raw)
        digest = build["source"]["hiro_runtime_manifest_sha256"] = sha256(raw).hexdigest()
        relative = (prefix / manifest_name).as_posix()
        if relative in critical:
            critical[relative] = digest.upper()
        build_path.write_bytes((json.dumps(build, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        validate_hiro_cultivation_payload(candidate, build)
    except (OSError, KeyError, TypeError, ValueError, tarfile.TarError) as error:
        raise HiroCultivationBuildError(f"cannot stage fixed Hiro cultivation data: {error}") from error
    return HIF_RUNTIME_DATA


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("source_archive", type=Path)
    args = parser.parse_args()
    try:
        for staged in stage_hiro_cultivation_data(args.candidate, args.source_archive):
            print(staged)
    except HiroCultivationBuildError as error:
        parser.exit(1, f"{error}\n")
