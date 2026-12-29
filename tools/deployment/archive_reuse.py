"""Reuse verified release members during packaging. Never imported by the client."""
from __future__ import annotations

import os
import re
import sys
import json
import stat
import shutil
import hashlib
import zipfile
from pathlib import Path
from contextlib import contextmanager


def _regular(path: Path) -> Path:
    if path.absolute() != path.resolve(strict=True) or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular file: {path.name}")
    return path


def _digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


class PublishedInput:
    """Old release bytes are optional, never the authority for the new payload."""

    def __init__(self, receipt: Path, repository: str, previous: Path, version: str):
        if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", version):
            raise ValueError("Invalid release version")
        published = json.loads(_regular(receipt).read_bytes())
        self.version = version
        self.revision = published["revision"]
        self.directory = receipt.parent / "assets"
        if receipt.parent.name == "publication" and not self.directory.exists():
            self.directory = receipt.parent.parent / "assets"
        self.assets = published["assets"]
        self.full = f"MaaGakumasu-win-x86_64-{version}.zip"
        if (published["status"] != "PASS_PUBLISHED" or published["version"] != version
                or published["url"] != f"{repository}/releases/tag/{version}"
                or published["revision"] != published["refs"][f"refs/tags/{version}"]):
            raise ValueError("Previous release identity mismatch")
        with self.open_asset(f"GakumasHelper-release-{version}.json") as stream:
            manifest = json.load(stream)
        update, release = manifest["file_update"], manifest["release"]
        state = _regular(previous / "GAKUMAS_HELPER_UPDATE.json").read_bytes()
        if (manifest["application"]["source_revision"] != published["revision"]
                or release["repository"] != repository or release["version"] != version
                or release["asset"] != self.full
                or release["asset_sha256"].lower() != self.assets[self.full]["sha256"].lower()
                or hashlib.sha256(state).hexdigest() != update["state_sha256"]
                or update["target"] != json.loads(state) or update["target"]["version"] != version):
            raise ValueError("Previous package differs from its release")
        self.files = update["target"]["files"]
        self.groups = (update["delta"] or {}).get("repairs", {})
        self.members_copied = self.groups_copied = 0

    @classmethod
    def discover(cls, previous, build):
        """Use only a receipt paired with this base. An ordinary unpacked ZIP is also valid."""
        if previous is None:
            return None
        previous = Path(previous).absolute()
        contract = build.get("update_contract", {})
        version = contract.get("previous_channel_version")
        repository = contract.get("repository")
        if not version or not repository or not (previous / "GAKUMAS_HELPER_UPDATE.json").is_file():
            return None
        paths = [previous.parent / part / "verified-publication.json" for part in ("", "publication")]
        found = [p for p in paths if os.path.lexists(p)]
        if not found:
            return None
        if len(found) != 1:
            raise ValueError("Ambiguous previous publication receipts")
        result = cls(found[0], repository, previous, version)
        revision = build.get("source", {}).get("public_previous_revision")
        if revision and revision != result.revision:
            raise ValueError("Base publication revision differs from the release reference")
        return result

    @contextmanager
    def open_asset(self, name):
        record = self.assets[name]
        path = _regular(self.directory / name)
        with path.open("rb") as stream:
            if path.stat().st_size != record["size"] or _digest(stream) != record["sha256"].lower():
                raise ValueError(f"Changed release asset: {name}")
            stream.seek(0)
            yield stream

    @contextmanager
    def members(self):
        with self.open_asset(self.full) as stream, zipfile.ZipFile(stream) as source:
            expected = self.files.keys() | {"GAKUMAS_HELPER_UPDATE.json"}
            if len(source.infolist()) != len(expected) or set(source.namelist()) != expected:
                raise ValueError("Invalid previous ZIP inventory")
            yield source

    def copy_group(self, group, paths, target, destination):
        entry = self.groups.get(group)
        if not entry:
            return False
        name = f"GakumasHelper-repair-{self.version}-{group}.gkhrepair"
        if (entry["name"] != name or entry["sha256"] != self.assets[name]["sha256"]
                or entry["bytes"] != self.assets[name]["size"]):
            raise ValueError("Repair archive differs from the publication receipt")
        with self.open_asset(name) as stream:
            with zipfile.ZipFile(stream) as z:
                if z.namelist() != sorted(paths):
                    return False
                for key in paths:
                    with z.open(key) as item:
                        if _digest(item) != target["files"][key]:
                            return False
            stream.seek(0)
            with destination.open("xb") as output:
                shutil.copyfileobj(stream, output, 1024 * 1024)
        with destination.open("rb") as copied:
            if _digest(copied) != entry["sha256"]:
                raise ValueError("Incomplete repair copy")
        self.groups_copied += 1
        return True

    def copy_member(self, old, new, source, info):
        """Take only a checked DEFLATE stream. Rebuild all metadata from the new tree."""
        if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12)
                or info.filename not in self.files or info.compress_type != zipfile.ZIP_DEFLATED):
            return False
        entry = old.getinfo(info.filename)
        if (entry.compress_type != info.compress_type or entry.extra or entry.comment
                or entry.flag_bits not in (0, 0x800) or entry.date_time != info.date_time
                or entry.file_size != source.stat().st_size or entry.is_dir()
                or not stat.S_ISREG(entry.external_attr >> 16)):
            return False
        with source.open("rb") as stream:
            if _digest(stream) != self.files[info.filename]:
                return False
        # CPython 3.12 recreates the central directory on close. Only accept
        # contiguous streams from the exact ZIP64 layout of the release writer.
        src = old.fp
        header = entry.FileHeader(zip64=True)
        src.seek(entry.header_offset)
        if (src.read(len(header)) != header or src.tell() + entry.compress_size != entry._end_offset
                or entry._end_offset > old.start_dir):
            return False
        info.CRC, info.file_size, info.compress_size = entry.CRC, entry.file_size, entry.compress_size
        info.header_offset = new.start_dir
        new.fp.seek(new.start_dir)
        new.fp.write(info.FileHeader(zip64=True))
        remaining = info.compress_size
        while remaining:
            chunk = src.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError("Short read in previous archive")
            new.fp.write(chunk)
            remaining -= len(chunk)
        new.start_dir = new.fp.tell()
        new.filelist.append(info)
        new.NameToInfo[info.filename] = info
        self.members_copied += 1
        return True
