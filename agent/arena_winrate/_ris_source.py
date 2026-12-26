"""Reuse RIS bytes only when they are the exact file in the requested Git tree."""

from __future__ import annotations

import json
import base64
import hashlib
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Iterable

from .component_builder import original_source_candidate


@dataclass(frozen=True)
class SourceBlob:
    oid: str
    size: int

    def matches(self, data: bytes) -> bool:
        if len(data) != self.size:
            return False
        # The deployment commit alone cannot identify unchanged files across releases.
        # Use Git's existing blob identity, including its object header.
        digest = hashlib.sha1(f"blob {self.size}\0".encode("ascii"), usedforsecurity=False)
        digest.update(data)
        return digest.hexdigest() == self.oid

    def local_bytes(self, path: str, bundles: Iterable[Path], *, limit: int) -> bytes | None:
        relative = (
            Path("THIRD_PARTY_NOTICES/gakumas-tools-LICENSE")
            if path == "LICENSE" else Path("node_modules") / path.removeprefix("packages/")
        )
        rewritten = relative.suffix == ".js" or relative.name == "package.json"
        for bundle in bundles:
            try:
                source = (bundle / relative).resolve()
                if not source.is_relative_to(bundle) or not source.is_file():
                    continue
                size = source.stat().st_size
                if size > limit or (size != self.size and not rewritten):
                    continue
                with source.open("rb") as stream:
                    data = stream.read(size + 1)
                if len(data) != size:
                    continue
                if self.matches(data):
                    return data
                if rewritten:
                    original = original_source_candidate(relative.name, data)
                    if original is not None and self.matches(original):
                        return original
            except (OSError, ValueError, RuntimeError):
                # A missing, inaccessible or malformed local file is just a cache miss.
                continue
        return None

    def from_api(self, response: bytes) -> bytes:
        obj = json.loads(response)
        if (not isinstance(obj, dict) or obj.get("sha") != self.oid or obj.get("size") != self.size
                or obj.get("encoding") != "base64" or not isinstance(obj.get("content"), str)):
            raise ValueError("unexpected RIS blob metadata")
        data = base64.b64decode("".join(obj["content"].split()), validate=True)
        if not self.matches(data):
            raise ValueError("RIS blob contents differ from the production tree")
        return data
