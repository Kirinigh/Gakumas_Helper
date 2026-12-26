"""Resolve local-only development artifacts across linked Git worktrees.

Tracked source files belong to each checkout, while licensed datasets and
other ignored immutable inputs live once below the primary repository's
``.local`` directory.  Callers must not assume that ``checkout/.local`` is
that shared directory when running from a linked worktree.
"""

from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Mapping

LOCAL_DATA_ROOT_ENV = "GAKUMAS_LOCAL_DATA_ROOT"
REQUIRE_LOCAL_ARTIFACTS_ENV = "GAKUMAS_REQUIRE_LOCAL_ARTIFACTS"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


class LocalArtifactConfigurationError(RuntimeError):
    """Raised when a checkout's Git worktree metadata is malformed."""


def _git_directory(checkout_root: Path) -> Path | None:
    marker = checkout_root / ".git"
    if marker.is_dir():
        return marker.resolve()
    if not marker.exists():
        return None
    if not marker.is_file():
        raise LocalArtifactConfigurationError(f"unsupported .git marker: {marker}")
    try:
        label, raw_path = marker.read_text(encoding="utf-8").strip().split(":", 1)
    except (OSError, ValueError) as error:
        raise LocalArtifactConfigurationError(f"invalid linked-worktree marker: {marker}") from error
    if label.strip().lower() != "gitdir" or not raw_path.strip():
        raise LocalArtifactConfigurationError(f"invalid linked-worktree marker: {marker}")
    git_directory = Path(raw_path.strip())
    if not git_directory.is_absolute():
        git_directory = checkout_root / git_directory
    return git_directory.resolve()


def _common_git_directory(git_directory: Path) -> Path:
    marker = git_directory / "commondir"
    if not marker.exists():
        return git_directory
    try:
        raw_path = marker.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise LocalArtifactConfigurationError(f"could not read Git commondir: {marker}") from error
    if not raw_path:
        raise LocalArtifactConfigurationError(f"empty Git commondir: {marker}")
    common_directory = Path(raw_path)
    if not common_directory.is_absolute():
        common_directory = git_directory / common_directory
    return common_directory.resolve()


def shared_local_data_root(
    checkout_root: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Return the one shared ``.local`` root for a main or linked checkout."""

    environment = os.environ if environ is None else environ
    override = environment.get(LOCAL_DATA_ROOT_ENV, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    checkout = Path(checkout_root).resolve()
    git_directory = _git_directory(checkout)
    if git_directory is None:
        return checkout / ".local"
    return _common_git_directory(git_directory).parent / ".local"


def shared_local_artifact(
    checkout_root: str | Path,
    relative_path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a relative shared artifact path without allowing root escape."""

    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("shared local artifact path must stay relative to the local data root")
    return shared_local_data_root(checkout_root, environ=environ) / relative


def local_artifacts_required(*, environ: Mapping[str, str] | None = None) -> bool:
    """Return whether missing local-only fixtures must fail instead of skip."""

    environment = os.environ if environ is None else environ
    value = environment.get(REQUIRE_LOCAL_ARTIFACTS_ENV, "").strip().lower()
    return value in _TRUE_VALUES
