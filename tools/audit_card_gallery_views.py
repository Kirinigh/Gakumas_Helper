"""Compare the four card views in mounted assets and a staged inventory offline.

The caller owns master/catalog checks. This check reads only the two model
trees. It neither changes the import path nor loads code from the inputs.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from zipfile import BadZipFile
from importlib import import_module

import numpy as np

from agent.card_selection.model import ModelIntegrityError
from agent.card_selection.embedding import SHARED_UPGRADE_MARKER_FILE, EmbeddingCardRecognizer
from agent.live_decision.masked_art import FrozenMaskedArt
from agent.arena_winrate.badge_reference import BadgeReferenceError, BadgeReferenceGallery
from tools.deployment.card_gallery_validation import _file

# The source audit uses "base" for the hand and "hand" for the masked bundle.
_SOURCE = import_module("tools.card-embedding.recognition_asset_audit")
_KINDS = {"hand": "base", "masked": "hand", "arena": "arena", "badge": "badge"}
_INPUT_ERRORS = (OSError, ValueError, TypeError, LookupError, AttributeError, OverflowError, EOFError, BadZipFile,
                 zlib.error, BadgeReferenceError, ModelIntegrityError)


def _directory(root, kind):
    """Validate every manifest-controlled path before passing it to a reader."""
    relative = _SOURCE.MODEL / _SOURCE.GALLERIES[kind]
    _file(root, relative.as_posix())
    manifest = _SOURCE.read(_file(root, (relative.parent / "manifest.json").as_posix()))
    if kind != "hand" and manifest["gallery"]["path"] != relative.name:
        raise ValueError("unexpected gallery path")
    if kind in ("base", "arena"):
        for name in (manifest["model"]["path"], manifest["gallery"]["class_table_path"]):
            if not name or Path(name).name != name:
                raise ValueError("unexpected model or class table path")
            _file(root, (relative.parent / name).as_posix())
        if manifest["schema_version"] == 3:
            _file(root, (_SOURCE.MODEL / SHARED_UPGRADE_MARKER_FILE).as_posix())
    return root / relative.parent


def _read(root, view, base, issues, key):
    kind = _KINDS[view]
    directory = _directory(root, kind)
    # Read the stored vectors before any reader normalisation, plus badge
    # green_masks (not exposed by BadgeReferenceGallery). Reuse the daily
    # audit's validation and expansion of inline / table-indexed markers.
    findings = {"conflicts": []}
    rows, manifest = _SOURCE.gallery(root, kind, findings)
    for _, reason, *_ in findings["conflicts"]:
        issues[f"{key}.{reason}"] = True

    if view == "badge":
        count = len(rows["business_ids"])
        green = rows["green_masks"]
        if green.dtype != np.uint8 or green.shape != (count, 96, 96):
            raise ValueError("invalid badge green_masks")
        if len(set(rows["reference_names"].tolist())) != count:
            raise ValueError("duplicate badge reference names")
    elif view == "masked":
        profiles = manifest["mask_keys"]
        if len(profiles) != 7:
            issues[f"{key}.profile_count"] = len(profiles)
        # Masked archives contain only active rows, with no disabled suffix.
        rows.setdefault("reference_enabled", np.ones(len(rows["card_ids"]), dtype=bool))
        if not rows["reference_enabled"].all():
            raise ValueError("masked gallery contains disabled references")

    try:
        if view == "badge":
            BadgeReferenceGallery.load(directory)
        elif view == "masked":
            if base is None:
                raise ValueError("cannot bind masks without a readable hand model")
            FrozenMaskedArt.load(base, directory)
        else:
            # Loads the same model, class list, gallery and upgrade table as
            # the application. The inference session is lazy and stays closed.
            reader = EmbeddingCardRecognizer.load(directory)
            if view == "hand":
                base = reader
    except _INPUT_ERRORS as error:
        # Still report the affected logical names if a stale digest was the
        # first thing the production reader noticed.
        issues[f"{key}.reader"] = str(error)
    return rows, manifest, base


def _identities(view, rows, hand, issues, key):
    ids = rows["business_ids" if view == "badge" else "card_ids"]
    flags = rows["reference_enabled"]
    if flags.dtype != np.bool_ or ids.ndim != 1 or ids.shape != flags.shape or not flags.any():
        raise ValueError("invalid enabled references")
    # Badge rows have no grade column. Join by the real business ID, never by
    # a digit in a filename or by the position of one of several variants.
    groups = rows["visual_group_ids"]
    names = rows["reference_names" if view == "badge" else "class_names"]
    if any(column.shape != ids.shape or column.dtype.kind != "U" for column in (names, groups)):
        raise ValueError("invalid gallery row labels")
    if ids.dtype.kind not in ("i", "u", "U"):
        raise ValueError("invalid business ID type")
    grades = None if view == "badge" else rows["upgrade_counts"]
    if grades is not None and (grades.shape != ids.shape or grades.dtype.kind not in "iu" or not np.isin(grades, (0, 1)).all()):
        raise ValueError("invalid row grades")
    present, bad = {}, set()
    for i, (number, group, active) in enumerate(zip(ids, groups, flags, strict=True)):
        number = int(number)
        if number < 1:
            raise ValueError("invalid business ID")
        expected = hand.get(number)
        grade = int(grades[i]) if grades is not None else (expected[1] if expected else None)
        identity = str(group), grade, bool(active)
        if present.setdefault(number, identity) != identity or (hand and expected != identity):
            bad.add(number)
    if view != "hand" and hand:
        expected_ids = {n for n, (_, _, active) in hand.items() if active or view != "masked"}
        bad.update(expected_ids ^ present.keys())
    if bad:
        issues[f"{key}.identities"] = sorted(bad)
    if view == "hand":
        hand.update(present)
    return {"rows": len(ids), "enabled_rows": int(flags.sum()), "enabled_ids": len(set(ids[flags].tolist()))}


def _compare(view, left, right, issues):
    if view in ("hand", "arena") and left[1]["model"]["sha256"].upper() != right[1]["model"]["sha256"].upper():
        issues[f"{view}.model"] = "different embedding models"
    findings = {"conflicts": [], "changes": {}, "review": []}
    _SOURCE.check_parity(view, left[0], right[0], findings)
    for _, reason, field, *details in findings["conflicts"]:
        if reason == "compact_names":
            issues[f"{view}.names"] = field
            if field["missing"] or field["extra"]:
                # A newly added view can hide a simultaneous same-name edit
                # from an array-shape comparison. Keep the original row order check.
                _SOURCE.previous_rows(view, left[0], right[0], findings)
                for column, names in findings["changes"][view]["changed"].items():
                    issues[f"{view}.retained.{column}"] = {"changed": len(names), "examples": names[:32]}
        elif details:
            names = details[0]
            issues[f"{view}.{field}"] = {"changed": len(names), "examples": names[:32]}
        else:
            issues[f"{view}.{field}"] = "missing or different array layout"


def audit_card_gallery_views(assets: Path, inventory: Path) -> dict:
    """Return a JSON-ready PASS/REVIEW report, including per-side counts and problems.

    Both roots directly contain resource/base/model. The input inventory is
    the candidate root itself, not its nested assets/ directory. Counts for
    unreadable views are null. A reader error still permits raw row diagnostics
    when the underlying archive is readable. The first 32 changed names are shown.
    """
    roots = {"assets": Path(assets), "inventory": Path(inventory)}
    issues = {}
    counts = {side: dict.fromkeys(_KINDS) for side in roots}
    hand_ids = {side: {} for side in roots}
    readers = {}
    for view in _KINDS:
        pair = {}
        for side, root in roots.items():
            key = f"{side}.{view}"
            try:
                rows, manifest, base = _read(root, view, readers.get(side), issues, key)
                if view == "hand":
                    readers[side] = base
                info = _identities(view, rows, hand_ids[side], issues, key)
                info["schema"] = manifest["schema_version"]
                if view == "masked":
                    info["profiles"] = len(manifest["mask_keys"])
                counts[side][view] = info
                pair[side] = rows, manifest
            except _INPUT_ERRORS as error:
                issues[key] = f"{type(error).__name__}: {error}"
        if len(pair) == 2:
            try:
                _compare(view, pair["assets"], pair["inventory"], issues)
            except _INPUT_ERRORS as error:
                issues[view] = f"{type(error).__name__}: {error}"
        if view == "masked":
            readers.clear()
    return {"status": "REVIEW" if issues else "PASS", "issues": issues, "counts": counts}
