"""Finish legacy file-only updates before Python enumerates installed packages."""

import json
from pathlib import Path


def _plain(directory):
    return directory.is_dir() and not directory.is_symlink() and not directory.is_junction()


def _empty_tree(directory):
    if not _plain(directory):
        return False
    return all(_empty_tree(child) for child in directory.iterdir())


def _remove_empty(directory):
    if not _plain(directory):
        return
    for child in directory.iterdir():
        _remove_empty(child)
    directory.rmdir()


def prune_empty_metadata(root: Path):
    """Older updaters can leave an empty pip or maafw .dist-info after deleting its last file."""
    state = root / "GAKUMAS_HELPER_UPDATE.json"
    if not state.is_file():
        return
    try:
        release = json.loads(state.read_bytes())
        if (release.get("schema_version") != 1 or release.get("runtime_refresh") is not False
                or release.get("compatibility", {}).get("runtime_refresh") != 1):
            return
        prefix = "python/lib/site-packages/"
        entries = {key.lower()[len(prefix):].split("/", 1)[0] for key in release["files"]
                   if key.lower().startswith(prefix)}
        if not any(entry.endswith(".dist-info") for entry in entries):
            return
        directory = root
        for component in ("python", "Lib", "site-packages"):
            directory = directory / component
            if not _plain(directory):
                return
        for child in directory.glob("*.dist-info"):
            try:
                if child.name.lower() not in entries and _empty_tree(child):
                    _remove_empty(child)
            except OSError:
                # A concurrent install owns the path. Never remove a file.
                continue
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return
