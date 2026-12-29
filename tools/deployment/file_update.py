"""File-level release inventories and adjacent delta assets (no binary patches)."""
from __future__ import annotations

import re
import json
import hashlib
import zipfile
from pathlib import Path

try:
    from tools.deployment import formation_art
except ModuleNotFoundError:
    import formation_art

STATE = "GAKUMAS_HELPER_UPDATE.json"
PROTOCOL = 1
MUTABLE = frozenset({".local", "config", "logs", "log", "cache", "captures", "screenshots",
                     "profiles", "userdata", "user_data", "runtime-data", "temp", "tmp",
                     "temp_res", "temp_mfa", "temp_maafw", "backup", "debug"})
MUTABLE_FILES = frozenset({"config.json", "appsettings.json", "maa.log", "gui.log"})


def runtime_refresh_path(relative: str) -> bool:
    """Managed paths which may drift during normal execution."""
    return relative.casefold() == "interface.json" or relative.casefold().startswith(
        ("python/lib/site-packages/", "python/scripts/")
    )


def protected(relative: str) -> bool:
    parts = relative.lower().split("/")
    return ((len(parts) == 2 and parts[0] == "resource" and parts[1] in {"changelog.md", "release.md"})
            or parts[0] in MUTABLE or parts[-1] in MUTABLE_FILES
            or "__pycache__" in parts or parts[-1].endswith((".pyc", ".backupmfa")))


def safe_path(relative: str) -> str:
    if (not relative or "\\" in relative or ":" in relative
            or any(part in {"", ".", ".."} or part.endswith((".", " ")) for part in relative.split("/"))
            or protected(relative) or relative.casefold() in {"changes.json", STATE.casefold()}):
        raise ValueError(f"Invalid or mutable update path: {relative}")
    return relative


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root: Path) -> dict[str, str]:
    files = {}
    seen = set()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Update payload cannot contain links")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative == STATE:
            continue
        safe_path(relative)
        if relative.casefold() in seen:
            raise ValueError("Update payload contains case-colliding paths")
        seen.add(relative.casefold())
        files[relative] = digest(path)
    return files


def version(value: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", value)
    if not match:
        raise ValueError("File updates require a stable semantic version")
    return tuple(map(int, match.groups()))


def write_state(root: Path, release_version: str, *, legacy_refresh: bool = False) -> dict:
    version(release_version)
    build = json.loads((root / "GAKUMAS_HELPER_BUILD.json").read_text(encoding="utf-8-sig"))
    # Runtime/framework/layout changes require a full package; the GUI/Core may change in a delta.
    files = inventory(root)
    state = {"schema_version": PROTOCOL, "version": release_version, "runtime_refresh": legacy_refresh,
             "compatibility": {"layout": "gkh-portable-v1", "platform": "win-x86_64",
                               "framework": build.get("framework"),
                               "runtime_refresh": 1,
                               "runtime_files": {p: h for p, h in files.items()
                                                 if not runtime_refresh_path(p) and (p.startswith(("python/", "runtimes/", "libs/System.", "libs/Microsoft."))
                                                     or p.endswith(".runtimeconfig.json")
                                                     or p.rsplit("/", 1)[-1].lower() in {"coreclr.dll", "hostfxr.dll", "hostpolicy.dll", "clrjit.dll"})}},
             "files": files}
    (root / STATE).write_text(json.dumps(state, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return state


def load_state(root: Path) -> dict:
    state = json.loads((root / STATE).read_text(encoding="utf-8-sig"))
    if type(state.get("schema_version")) is not int or state["schema_version"] != PROTOCOL or state.get("files") != inventory(root):
        raise ValueError("Release inventory does not match actual package bytes")
    version(state["version"])
    return state


def repair_group(relative: str) -> str:
    """Match the desktop client's fixed, independently repairable Python groups."""
    if not runtime_refresh_path(relative):
        raise ValueError("Repair can only replace managed Python or interface files")
    path = relative.lower()
    if path == "interface.json" or path.startswith("python/scripts/"):
        return "pip-yaml"
    name = path.split("/")[3]
    for group, prefixes in (
        ("pip-yaml", ("pip", "yaml", "pyyaml")),
        ("cv", ("cv2", "opencv")),
        ("ort", ("onnxruntime",)),
        ("pillow", ("pillow", "pil")),
        ("faiss", ("faiss",)),
        ("numpy", ("numpy",)),
    ):
        if name.startswith(prefixes):
            return group
    return "small"


def _repair_packs(candidate, output, base, target, *, reuse=None):
    groups = {}
    for path, sha in target["files"].items():
        if runtime_refresh_path(path) and base["files"].get(path) == sha:
            groups.setdefault(repair_group(path), []).append(path)
    repairs = {}
    for group, paths in sorted(groups.items()):
        name = f"GakumasHelper-repair-{target['version']}-{group}.gkhrepair"
        destination = output / name
        if reuse is not None and reuse.copy_group(group, paths, target, destination):
            repairs[group] = {"name": name, "bytes": destination.stat().st_size, "sha256": digest(destination)}
            continue
        with zipfile.ZipFile(destination, "x") as archive:
            for relative in sorted(paths):
                member = zipfile.ZipInfo(relative, (2024, 1, 1, 0, 0, 0))
                member.external_attr = 0o100644 << 16
                archive.writestr(member, (candidate / relative).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        repairs[group] = {"name": name, "bytes": destination.stat().st_size, "sha256": digest(destination)}
    return repairs


def _verify_delta(path: Path, old: dict, target: dict, state_hash: str) -> None:
    """Reconstruct the managed inventory from the written archive, including removed aliases."""
    with zipfile.ZipFile(path) as archive:
        changes = json.loads(archive.read("changes.json"))
        changed = changes["added"] + changes["modified"]
        deleted = changes["deleted"]
        if (set(changes) != {"added", "modified", "deleted", "added_dir", "deleted_dir"}
                or set(changes["added"]) != (target.keys() - old.keys()) | {STATE}
                or set(changes["deleted"]) != old.keys() - target.keys()
                or not set(changes["modified"]) <= old.keys() & target.keys()
                or sorted(archive.namelist()) != sorted([*changed, "changes.json"])
                or len(set(changed + deleted)) != len(changed + deleted)
                or STATE not in changes["added"] or changes["added_dir"] or changes["deleted_dir"]):
            raise ValueError("Unexpected delta members or operations")
        reconstructed = old.copy()
        for key in deleted:
            if reconstructed.pop(safe_path(key), None) is None:
                raise ValueError(f"Delta removes an unmanaged file: {key}")
        for key in changed:
            if key != STATE:
                safe_path(key)
            with archive.open(key) as payload:
                reconstructed[key] = hashlib.file_digest(payload, "sha256").hexdigest()
        if reconstructed.pop(STATE) != state_hash or reconstructed != target:
            raise ValueError("Written delta does not reproduce the full target inventory")


def previous_archive(previous: Path | None, build: dict):
    if __package__:
        from .archive_reuse import PublishedInput
    else:
        from archive_reuse import PublishedInput
    return PublishedInput.discover(previous, build)


def build_adjacent(candidate: Path, previous: Path | None, output: Path, *, require_full: bool = False, reuse=None) -> dict:
    target = load_state(candidate)

    def metadata(name):
        return json.loads((candidate / name).read_bytes()) if name in target["files"] else {}

    # Standalone delta builds must also exercise the clean target. Never inspect
    # a real user's archive or require a legacy base to implement the new UI.
    formation_art.validate_package(candidate, metadata("GAKUMAS_HELPER_BUILD.json"), metadata("interface.json"))
    result = {"protocol": PROTOCOL, "target": target,
              "state_sha256": digest(candidate / STATE), "delta": None}
    if previous is None or not (previous / STATE).is_file():
        return result  # Bootstrap is always a complete update.
    base = load_state(previous)
    left, right = version(base["version"]), version(target["version"])
    if left >= right:
        raise ValueError("Previous formal release must precede target")
    if require_full or left[:2] != right[:2] or base["compatibility"] != target["compatibility"]:
        return result
    old, new = base["files"], target["files"]
    added = sorted(new.keys() - old.keys())
    deleted = sorted(old.keys() - new.keys())
    modified = sorted(p for p in new.keys() & old.keys() if new[p] != old[p]
                      or (target.get("runtime_refresh") is True and runtime_refresh_path(p)))
    changes = {"added": added + [STATE], "modified": modified, "deleted": deleted,
               "added_dir": [], "deleted_dir": []}
    # Deliberately no OS/architecture token: every historical selector ranks the full ZIP higher.
    name = f"GakumasHelper-delta-{base['version']}-to-{target['version']}.gkhdelta"
    destination = output / name
    if destination.exists():
        raise ValueError("Delta output already exists")
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        payloads = {p: (candidate / p).read_bytes() for p in added + modified + [STATE]}
        payloads["changes.json"] = (json.dumps(changes, sort_keys=True) + "\n").encode()
        for relative, data in sorted(payloads.items()):
            info = zipfile.ZipInfo(relative, date_time=(2024, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    _verify_delta(destination, old, new, result["state_sha256"])
    result["delta"] = {"from": base["version"], "to": target["version"],
                       "base_state_sha256": digest(previous / STATE),
                       "base": base, "asset": name, "bytes": destination.stat().st_size,
                       "sha256": digest(destination)}
    # A pre-selective launcher verifies the entire base or fetches the full ZIP.
    # Its full update runs the new worker. No unused repair assets on this hop.
    if base.get("runtime_refresh") is False and target.get("runtime_refresh") is False:
        if reuse is None:
            reuse = previous_archive(previous, metadata("GAKUMAS_HELPER_BUILD.json"))
        if reuse is not None and (reuse.version != base["version"] or reuse.files != old):
            raise ValueError("Repair source is not the verified adjacent base")
        result["delta"]["repairs"] = _repair_packs(candidate, output, base, target, reuse=reuse)
    return result
