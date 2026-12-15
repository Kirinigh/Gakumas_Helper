"""Compact clean-card identity gallery used by the arena reader.

The historical asset directory retains ``arena_badge_reference`` for package
compatibility, but this runtime module has no badge-presence or badge-residual
API. Customization presence is owned exclusively by ``customization_badge``.
"""

from __future__ import annotations

import json
import hashlib
from copy import deepcopy
from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Mapping, Sequence


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


class BadgeReferenceError(RuntimeError):
    """The compact clean-card identity asset is invalid or inconclusive."""


REFERENCE_RULE_VERSION = "task410-r10-card-identity-only-v1"
SHARED_REFERENCE_RULE_VERSION = "task095-provisional-shared-identity-v1"
TEMPORARY_REFERENCE_RULE_VERSION = "temporary-placeholder-reference-v1"


def _temporary_reference_enabled(manifest: Any, payload: Any) -> Any | None:
    """Validate inactive placeholder rows without changing complete ID metadata."""

    import numpy as np

    schema = manifest.get("schema_version")
    runtime = manifest.get("runtime", {})
    if not isinstance(runtime, Mapping):
        raise BadgeReferenceError("card reference runtime metadata is invalid")
    keys = ("temporary_reference_rule_version", "temporary_placeholder_business_ids")
    if schema == 1:
        if "reference_enabled" in payload or any(key in runtime for key in keys):
            raise BadgeReferenceError("temporary references require manifest schema 2")
        return None
    if schema != 2 or runtime.get(keys[0]) != TEMPORARY_REFERENCE_RULE_VERSION:
        raise BadgeReferenceError("unsupported temporary reference manifest contract")
    if "reference_enabled" not in payload:
        raise BadgeReferenceError("temporary reference enabled mask is missing")
    enabled = np.asarray(payload["reference_enabled"])
    ids = tuple(map(int, payload["business_ids"]))
    if enabled.dtype != np.bool_ or enabled.shape != (len(ids),) or not enabled.any():
        raise BadgeReferenceError("temporary reference enabled mask is invalid")
    declared = runtime.get(keys[1])
    if (
        not isinstance(declared, list)
        or any(type(value) is not int or value < 1 for value in declared)
        or declared != sorted(set(declared))
        or set(declared) != {value for value, flag in zip(ids, enabled, strict=True) if not flag}
        or {value for value, flag in zip(ids, enabled, strict=True) if flag}.intersection(declared)
    ):
        raise BadgeReferenceError("temporary placeholder IDs disagree with disabled references")
    return enabled


@dataclass(frozen=True, slots=True)
class _IdentityGroupRanking:
    names: tuple[str, ...]
    row_order: Any
    starts: Any

    @classmethod
    def from_groups(cls, groups: dict[str, Any]) -> _IdentityGroupRanking:
        import numpy as np

        # A stable sort of family minima must resolve equal errors by name.
        names = tuple(sorted(groups))
        members = tuple(groups[name] for name in names)
        starts = np.cumsum([0, *(len(rows) for rows in members[:-1])])
        return cls(names, np.concatenate(members), starts)


class CardIdentityCache:
    """One slot's most recent identity match within a stability capture."""

    def __init__(self) -> None:
        self._key: tuple[BadgeReferenceGallery, frozenset[int] | None, bytes] | None = None
        self._match: tuple[str, dict[str, Any]] | None = None

    def resolve(
        self, gallery: BadgeReferenceGallery, query: Any, eligible_card_ids: frozenset[int] | None,
    ) -> tuple[str, dict[str, Any]]:
        scope = None if eligible_card_ids is None else frozenset(eligible_card_ids)
        pixels = query.tobytes()
        key = self._key
        match = self._match
        if match is None or key is None or key[0] is not gallery or key[1] != scope or key[2] != pixels:
            match = gallery._resolve_identity_query(query, scope)
            self._key = (gallery, scope, pixels)
            self._match = match
        visual_group, identity = match
        return visual_group, deepcopy(identity)


class BadgeReferenceGallery:
    """Resolve clean-card visual families without inspecting badge pixels."""

    def __init__(
        self,
        *,
        business_ids: Any,
        visual_group_ids: Any,
        reference_names: Any,
        top_coarse: Any,
        maximum_coarse_error: float,
        minimum_group_margin: float,
        maximum_zero_coarse_error: float | None = None,
        minimum_high_error_group_margin: float = 3.0,
        provisional_shared_pairs: Sequence[tuple[int, int]] = (),
        reference_enabled: Any | None = None,
    ) -> None:
        import numpy as np

        self.business_ids = np.asarray(business_ids, dtype=np.int16)
        self.visual_group_ids = tuple(str(value) for value in visual_group_ids)
        self.reference_names = tuple(str(value) for value in reference_names)
        self.top_coarse = np.asarray(top_coarse, dtype=np.uint8)
        count = len(self.business_ids)
        if (
            count < 1
            or len(self.visual_group_ids) != count
            or len(self.reference_names) != count
            or self.top_coarse.shape != (count, 8, 16, 3)
        ):
            raise BadgeReferenceError("card reference arrays are inconsistent")
        zero_ceiling = (
            maximum_coarse_error
            if maximum_zero_coarse_error is None
            else maximum_zero_coarse_error
        )
        if (
            maximum_coarse_error <= 0
            or zero_ceiling < maximum_coarse_error
            or minimum_group_margin < 0
            or minimum_high_error_group_margin < 0
        ):
            raise BadgeReferenceError("card reference thresholds are invalid")
        self.maximum_coarse_error = float(maximum_coarse_error)
        self.maximum_zero_coarse_error = float(zero_ceiling)
        self.minimum_group_margin = float(minimum_group_margin)
        self.minimum_high_error_group_margin = float(
            minimum_high_error_group_margin
        )
        enabled = np.ones(count, dtype=np.bool_) if reference_enabled is None else np.asarray(reference_enabled)
        if enabled.dtype != np.bool_ or enabled.shape != (count,) or not enabled.any():
            raise BadgeReferenceError("card reference enabled mask is invalid")
        active_ids = set(map(int, self.business_ids[enabled]))
        if active_ids.intersection(map(int, self.business_ids[~enabled])):
            raise BadgeReferenceError("one business ID cannot mix enabled and temporary references")
        self.reference_enabled = enabled.copy()
        self._active_indices = np.flatnonzero(enabled)
        self._active_top_coarse = self.top_coarse if enabled.all() else np.ascontiguousarray(self.top_coarse[enabled])
        groups: dict[str, list[int]] = {}
        for active_index, index in enumerate(self._active_indices):
            group = self.visual_group_ids[index]
            groups.setdefault(group, []).append(active_index)
        self._group_indices = {
            group: np.asarray(indices, dtype=np.int32)
            for group, indices in groups.items()
        }
        self._group_ranking = _IdentityGroupRanking.from_groups(self._group_indices)
        self._provisional_candidates: dict[str, tuple[int, ...]] = {}
        for source_id, target_id in provisional_shared_pairs:
            source_rows = np.flatnonzero(self.business_ids == source_id)
            target_rows = np.flatnonzero(self.business_ids == target_id)
            if len(source_rows) != 1 or len(target_rows) != 1 or source_id == target_id:
                raise BadgeReferenceError("provisional shared reference IDs are invalid")
            source_index, target_index = int(source_rows[0]), int(target_rows[0])
            if not enabled[source_index] or not enabled[target_index]:
                raise BadgeReferenceError("provisional shared references must be enabled")
            group = self.visual_group_ids[source_index]
            if group != self.visual_group_ids[target_index] or not np.array_equal(
                self.top_coarse[source_index], self.top_coarse[target_index]
            ):
                raise BadgeReferenceError("provisional shared references must have identical pixels and family")
            self._provisional_candidates[group] = tuple(sorted({source_id, target_id}))
        self._eligible_scopes: dict[frozenset[int], tuple[Any, Any, dict[str, Any]]] = {}
        self._eligible_rankings: dict[frozenset[int], _IdentityGroupRanking] = {}

    def _eligible_scope(self, eligible_card_ids: frozenset[int]):
        import numpy as np

        key = frozenset(eligible_card_ids)
        if not key:
            raise BadgeReferenceError("eligible card IDs contain no clean-card references")
        cached = self._eligible_scopes.get(key)
        if cached is not None:
            return cached
        indices = np.asarray([
            index for index in self._active_indices if int(self.business_ids[index]) in key
        ], dtype=np.int32)
        if not len(indices):
            raise BadgeReferenceError("eligible card IDs contain no clean-card references")
        groups: dict[str, list[int]] = {}
        for local_index, original_index in enumerate(indices):
            groups.setdefault(self.visual_group_ids[original_index], []).append(local_index)
        cached = (
            indices,
            self.top_coarse[indices].astype(np.int16),
            {group: np.asarray(members, dtype=np.int32) for group, members in groups.items()},
        )
        self._eligible_rankings[key] = _IdentityGroupRanking.from_groups(cached[2])
        self._eligible_scopes[key] = cached
        return cached

    @classmethod
    def load(cls, root: str | Path) -> "BadgeReferenceGallery":
        import numpy as np

        model_root = Path(root)
        manifest_path = model_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if type(manifest.get("schema_version")) is not int or manifest["schema_version"] not in {1, 2}:
            raise BadgeReferenceError("unsupported card reference manifest schema")
        gallery_info = manifest.get("gallery", {})
        gallery_path = model_root / str(gallery_info.get("path", ""))
        expected_hash = str(gallery_info.get("sha256", "")).upper()
        if not expected_hash or _sha256_file(gallery_path) != expected_hash:
            raise BadgeReferenceError("card reference gallery SHA-256 mismatch")
        runtime = manifest.get("runtime", {})
        if runtime.get("reference_rule_version") not in {REFERENCE_RULE_VERSION, SHARED_REFERENCE_RULE_VERSION}:
            raise BadgeReferenceError("card reference rule version mismatch")
        if runtime.get("provisional_shared_pairs") and runtime.get("reference_rule_version") != SHARED_REFERENCE_RULE_VERSION:
            raise BadgeReferenceError("provisional shared references require the compatible reader rule")
        with np.load(gallery_path, allow_pickle=False) as payload:
            return cls(
                business_ids=payload["business_ids"],
                visual_group_ids=payload["visual_group_ids"],
                reference_names=payload["reference_names"],
                top_coarse=payload["top_coarse"],
                maximum_coarse_error=float(runtime["maximum_coarse_error"]),
                minimum_group_margin=float(runtime["minimum_group_margin"]),
                maximum_zero_coarse_error=float(
                    runtime["maximum_zero_coarse_error"]
                ),
                minimum_high_error_group_margin=float(
                    runtime["minimum_high_error_group_margin"]
                ),
                provisional_shared_pairs=tuple(
                    tuple(pair) for pair in runtime.get("provisional_shared_pairs", ())
                ),
                reference_enabled=_temporary_reference_enabled(manifest, payload),
            )

    def _identity_result_from_errors(
        self,
        errors: Any,
        eligible_card_ids: frozenset[int] | None = None,
    ) -> dict[str, Any]:
        """Rank errors in the corresponding cached scope's row order."""
        import numpy as np

        if eligible_card_ids is None:
            reference_indices, selected_group_indices = self._active_indices, self._group_indices
            ranking = self._group_ranking
        else:
            reference_indices, _, selected_group_indices = self._eligible_scope(eligible_card_ids)
            ranking = self._eligible_rankings[frozenset(eligible_card_ids)]
        group_errors = np.minimum.reduceat(errors[ranking.row_order], ranking.starts).astype(float, copy=False)
        ranked_groups = np.argsort(group_errors, kind="stable")
        top_index = ranked_groups[0]
        top_error = float(group_errors[top_index])
        top_group = ranking.names[top_index]
        group_margin = (
            float("inf")
            if len(ranked_groups) < 2
            else float(group_errors[ranked_groups[1]]) - top_error
        )
        if top_error > self.maximum_zero_coarse_error:
            return {
                "status": "AMBIGUOUS_REFERENCE_IDENTITY",
                "top_group": top_group,
                "top_error": round(top_error, 6),
                "group_margin": round(group_margin, 6),
            }
        low_confidence_identity = bool(
            top_error > self.maximum_coarse_error
            and (
                len(ranked_groups) < 2
                or group_margin < self.minimum_high_error_group_margin
            )
        )
        candidate_groups = (
            ranked_groups[:1]
            if low_confidence_identity or group_margin >= self.minimum_group_margin
            else ranked_groups[group_errors[ranked_groups] - top_error <= self.minimum_group_margin]
        )
        measured = []
        for candidate_index in candidate_groups:
            candidate_error = float(group_errors[candidate_index])
            candidate_group = ranking.names[candidate_index]
            group_indices = selected_group_indices[candidate_group]
            reference_index = int(
                reference_indices[group_indices[int(np.argmin(errors[group_indices]))]]
            )
            result = {
                "status": "MEASURED",
                "reference_name": self.reference_names[reference_index],
                "reference_business_id": int(self.business_ids[reference_index]),
                "reference_visual_group": candidate_group,
                "identity_top_error": round(candidate_error, 6),
                "identity_group_margin": round(group_margin, 6),
                "identity_low_confidence": low_confidence_identity,
                "identity_resolution": "coarse_identity_only",
            }
            shared_ids = self._provisional_candidates.get(candidate_group)
            if shared_ids and eligible_card_ids is not None:
                shared_ids = tuple(card_id for card_id in shared_ids if card_id in eligible_card_ids)
            if shared_ids:
                # One temporary image cannot prove either upgrade state.
                # Keep both business IDs for the existing title fallback.
                measured.extend(
                    {**result, "reference_business_id": business_id,
                     "identity_resolution": "provisional_shared_reference"}
                    for business_id in shared_ids
                )
            else:
                measured.append(result)
        if len(measured) == 1:
            return measured[0]
        return {
            "status": "MEASURED_CANDIDATES",
            "top_group": top_group,
            "top_error": round(top_error, 6),
            "group_margin": round(group_margin, 6),
            "candidates": tuple(measured),
            "identity_resolution": "coarse_identity_candidates_only",
        }

    def content_signature(
        self,
        image: Any,
        box: tuple[int, int, int, int],
        *,
        eligible_card_ids: frozenset[int] | None = None,
    ) -> tuple[str, Any]:
        """Return a cheap temporal signature for one visible card."""

        visual_group, content_query, _ = self.content_signature_with_identity(
            image,
            box,
            eligible_card_ids=eligible_card_ids,
        )
        return visual_group, content_query

    def content_signature_with_identity(
        self,
        image: Any,
        box: tuple[int, int, int, int],
        *,
        eligible_card_ids: frozenset[int] | None = None,
        identity_cache: CardIdentityCache | None = None,
    ) -> tuple[str, Any, dict[str, Any]]:
        """Return temporal pixels and coarse identity from one shared pass."""

        import cv2
        import numpy as np

        array = np.asarray(image)
        x, y, width, height = box
        crop = array[y : y + height, x : x + width, :3]
        if crop.shape[:2] != (height, width) or width < 8 or height < 8:
            raise BadgeReferenceError("card content signature ROI is invalid")
        live = cv2.resize(
            np.ascontiguousarray(crop),
            (96, 96),
            interpolation=cv2.INTER_AREA,
        )
        identity_query = cv2.resize(
            live[:48],
            (16, 8),
            interpolation=cv2.INTER_AREA,
        ).astype(np.int16)
        if identity_cache is None:
            visual_group, identity = self._resolve_identity_query(identity_query, eligible_card_ids)
        else:
            visual_group, identity = identity_cache.resolve(self, identity_query, eligible_card_ids)
        content_query = cv2.resize(
            live,
            (16, 16),
            interpolation=cv2.INTER_AREA,
        ).astype(np.uint8)
        return visual_group, content_query, identity

    def _resolve_identity_query(
        self, query: Any, eligible_card_ids: frozenset[int] | None,
    ) -> tuple[str, dict[str, Any]]:
        import numpy as np

        if eligible_card_ids is None:
            reference_indices, references = self._active_indices, self._active_top_coarse.astype(np.int16)
        else:
            reference_indices, references, _ = self._eligible_scope(eligible_card_ids)
        errors = self._identity_errors(references, query)
        reference_index = int(reference_indices[np.argmin(errors)])
        return (
            self.visual_group_ids[reference_index],
            self._identity_result_from_errors(errors, eligible_card_ids),
        )

    @staticmethod
    def _identity_errors(references: Any, query: Any) -> Any:
        import numpy as np

        differences = references - query
        np.abs(differences, out=differences)
        return np.mean(differences, axis=(1, 2, 3))

    def corroborates_detail_family(
        self, queries: Sequence[Any], card_id: int, visual_ids: Sequence[int], eligible_card_ids: frozenset[int],
    ) -> bool:
        """Corroborate a known title only. Never infer an ID, upgrade or badge.

        The top half of each frozen 16x16 content signature has the same
        sampling grid as the gallery. Keep the centre clear of left icons,
        the border and right-hand numbers. Compare all legal families, not
        just the one suggested by the title.
        """
        import numpy as np

        if (len(queries) != 3 or card_id not in eligible_card_ids
                or any(not isinstance(q, np.ndarray) or q.dtype != np.uint8 or q.shape != (16, 16, 3)
                       for q in queries)):
            return False
        indices, references, groups = self._eligible_scope(eligible_card_ids)
        # A missing legal reference could otherwise hide the true rival.
        available = self.business_ids[indices]
        if not eligible_card_ids.issubset(map(int, available)):
            return False
        families = {self.visual_group_ids[i] for i in indices[available == card_id]}
        if len(families) != 1:
            return False
        family = families.pop()
        if (not family or family in self._provisional_candidates or len(groups) < 2
                or any(int(self.business_ids[i]) in visual_ids for i in indices[groups[family]])):
            return False

        def normalized(images):
            art = images[:, 1:8, 5:12].astype(np.float32)
            art -= art.mean(axis=(1, 2), keepdims=True)
            matrix = art.reshape(len(art), -1)
            norm = np.linalg.norm(matrix, axis=1, keepdims=True)
            # A flat centre cannot corroborate a title, even after scaling.
            return np.divide(matrix, norm, out=np.zeros_like(matrix), where=norm >= 8 * np.sqrt(matrix.shape[1]))

        vectors = normalized(np.stack(queries))
        templates = normalized(references)
        scores = np.einsum("ij,kj->ik", templates, vectors)
        ranking = self._eligible_rankings[frozenset(eligible_card_ids)]
        best = np.maximum.reduceat(scores[ranking.row_order], ranking.starts, axis=0)
        position = ranking.names.index(family)
        own = best[position].copy()
        best[position] = -np.inf
        # Close scores stay on the existing second-opening path. Every
        # independent source frame must pass, including the weakest one.
        if not (np.all(own >= .65) and np.all(own - best.max(axis=0) >= .12)):
            return False
        # A competitor can share this texture even when obscured in the
        # current frame. Beat every cross-family clean match for the title.
        members = groups[family]
        overlap = np.einsum("ij,kj->ik", templates[members], templates)
        overlap[:, members] = -np.inf
        return bool(np.all(own > overlap.max() + 1e-5))

    def measure_identity(
        self,
        image: Any,
        box: tuple[int, int, int, int],
        *,
        eligible_card_ids: frozenset[int] | None = None,
    ) -> dict[str, Any]:
        """Measure card identity only; badge pixels are outside the query."""

        import cv2
        import numpy as np

        array = np.asarray(image)
        x, y, width, height = box
        crop = array[y : y + height, x : x + width, :3]
        if crop.shape[:2] != (height, width) or width < 8 or height < 8:
            return {"status": "INVALID_ROI"}
        live = cv2.resize(
            np.ascontiguousarray(crop),
            (96, 96),
            interpolation=cv2.INTER_AREA,
        )
        query = cv2.resize(
            live[:48],
            (16, 8),
            interpolation=cv2.INTER_AREA,
        ).astype(np.int16)
        references = (self._active_top_coarse.astype(np.int16) if eligible_card_ids is None
                      else self._eligible_scope(eligible_card_ids)[1])
        errors = self._identity_errors(references, query)
        return self._identity_result_from_errors(errors, eligible_card_ids)


def stable_reference_business_candidates(
    references: Sequence[dict[str, Any]],
) -> tuple[int, ...]:
    """Return every high-confidence business ID shared by three frames."""

    if len(references) != 3:
        raise BadgeReferenceError(
            f"card identity requires three reference observations, found {len(references)}"
        )
    frame_candidates: list[set[int]] = []
    for reference in references:
        status = reference.get("status")
        raw_candidates: Sequence[dict[str, Any]]
        if status == "MEASURED":
            raw_candidates = (reference,)
        elif status == "MEASURED_CANDIDATES" and isinstance(
            reference.get("candidates"), Sequence
        ):
            raw_candidates = tuple(
                candidate
                for candidate in reference["candidates"]
                if isinstance(candidate, dict)
            )
        else:
            raw_candidates = ()
        candidate_ids = {
            int(candidate["reference_business_id"])
            for candidate in raw_candidates
            if candidate.get("identity_low_confidence") is not True
            and isinstance(candidate.get("reference_business_id"), int)
            and not isinstance(candidate.get("reference_business_id"), bool)
            and int(candidate["reference_business_id"]) > 0
        }
        if not candidate_ids:
            raise BadgeReferenceError(
                "fixed reference did not yield a high-confidence card identity"
            )
        frame_candidates.append(candidate_ids)
    stable_ids = set.intersection(*frame_candidates)
    if not stable_ids:
        raise BadgeReferenceError(
            "fixed reference card identity had no stable candidate across frames: "
            f"{tuple(sorted(values) for values in frame_candidates)!r}"
        )
    return tuple(sorted(stable_ids))


def stable_reference_business_identity(references: Sequence[dict[str, Any]]) -> int:
    """Return the one business ID shared by three high-confidence frames."""

    stable_ids = stable_reference_business_candidates(references)
    if len(stable_ids) != 1:
        raise BadgeReferenceError(
            "fixed reference card identity was not unique across stable frames: "
            f"{stable_ids!r}"
        )
    return stable_ids[0]
