"""P-item matching and bounded detail confirmation through the reader's live port.

Member observations, diagnostics and resource objects remain owned by the
reader. These components retain only explicit dependencies, never snapshots of
mutable state. Detail parsing and recovery reuse the existing detail session.
"""

from __future__ import annotations

import json
from typing import Any, Protocol
from pathlib import Path
from collections.abc import Mapping, Callable, Sequence, Collection

from agent.p_item_recognition import PItemReferenceError, PItemReferenceRuntime, PItemReferenceDecision
from agent.card_selection.model import frame_identifier

from .reader import TeamTarget
from .stages import ContestSeasonDefinition
from .catalog import ArenaEntityCatalog
from .geometry import p_item_screen_slot_to_engine_slot, p_item_screen_order_to_engine_order
from .task_log import arena_task_log
from ._reader_errors import ArenaReaderError
from ._p_item_detail_text import normalize
from ._p_item_detail_session import PItemBodyUnconfirmed

# Leave-family-out rendering exposed confident wrong matches up to 0.946.
# This extra gate applies only while the current slot can contain missing art;
# ordinary slots retain the gallery's original calibrated thresholds.
MISSING_REFERENCE_IDENTITY_THRESHOLDS = (0.95, 0.05)


def _missing_reference_confident(decision: PItemReferenceDecision) -> bool:
    # This only exempts an already accepted, stable and complete observation
    # from extra catalog-drift detail. It never resolves an ambiguous identity.
    return (
        decision.status == "ACCEPTED"
        and decision.p_item_id is not None
        and decision.similarity is not None
        and decision.margin is not None
        and decision.similarity >= MISSING_REFERENCE_IDENTITY_THRESHOLDS[0]
        and decision.margin >= MISSING_REFERENCE_IDENTITY_THRESHOLDS[1]
    )


def _primary_image_risk(
    decision: PItemReferenceDecision,
    catalog: ArenaEntityCatalog,
    domain: Collection[int],
    runtime: PItemReferenceRuntime | None,
) -> str | None:
    """Use only a competing title family observed in the stable first slot."""
    if decision.status == "EMPTY":
        return None
    rows = getattr(catalog, "_p_items_by_id", {})

    def competing_titles(first: int, second: int) -> bool:
        if first == second or first not in domain or second not in domain:
            return False
        names = tuple(normalize(str(rows[item_id].get("name") or "")).removesuffix("+")
                      for item_id in (first, second) if item_id in rows)
        return len(names) == 2 and all(names) and names[0] != names[1]

    scale = decision.scale_fallback
    if (scale and scale.get("outcome") == "accepted"
            and competing_titles(scale["original_id"], scale["expanded_id"])):
        return "scale_winner_changed"
    if scale and scale.get("accepted_review") and decision.p_item_id != scale["original_id"]:
        return "scale_review_winner_changed"
    if runtime is None or len(decision.top_k) < 2 or decision.margin is None:
        return None
    first, second = decision.top_k[:2]
    # Both identities clear the existing absolute score floor. A lead within
    # twice the calibrated margin remains weak even if the gallery accepts it.
    if (second.similarity >= runtime.identity_minimum_similarity
            and decision.margin <= 2 * runtime.identity_minimum_margin
            and competing_titles(first.p_item_id, second.p_item_id)):
        return "close_distinct_title_families"
    return None


class PItemWorkflowClock(Protocol):
    def monotonic(self) -> float: ...
    def perf_counter(self) -> float: ...


class PItemWorkflowLogger(Protocol):
    def info(self, message: str) -> Any: ...
    def warning(self, message: str) -> Any: ...
    def bind(self, **kwargs: Any) -> PItemWorkflowLogger: ...


class PItemReadPort(Protocol):
    """Only the reference reader, catalog scope and this member's result views."""

    p_item_reader: Any
    catalog: ArenaEntityCatalog
    season: ContestSeasonDefinition
    _p_item_source_ocr_cache: dict[Any, Any]
    _p_item_catalog_compatibility_checked: bool
    _p_item_reference_gallery_ids: tuple[int, ...]
    _p_item_reference_missing_arena_ids: tuple[int, ...]
    _p_item_reference_unknown_catalog_ids: tuple[int, ...]
    _p_item_reference_provisional_ids: tuple[int, ...]
    _p_item_diagnostics: tuple[dict[str, Any], ...]
    _p_item_generation_evidence: dict[str, Any]
    _member_failure_frames: dict[str, Any] | None

    def _capture(self) -> Any: ...
    def _increment(self, name: str) -> None: ...
    def _add_timing(self, name: str, elapsed: float) -> None: ...
    def _record_duration_sample(self, name: str, elapsed: float) -> None: ...
    def _load_static_resource(self, name: str, root: str | Path, factory: Callable[..., Any]) -> Any: ...
    def _assert_p_item_reference_catalog_compatibility(self) -> None: ...
    def _capture_stable_p_item_generation(
        self,
        boxes: Sequence[tuple[int, int, int, int]],
        *,
        initial_image: Any | None = None,
    ) -> tuple[tuple[Any, Any, Any], tuple[float, ...], int]: ...
    def _begin_detail_diagnostics(self, **position: Any) -> None: ...
    def _confirm_p_item_detail(self, box: tuple[int, int, int, int], **kwargs: Any) -> int: ...
    def _p_item_decision_evidence(
        self,
        slot: int,
        decision: PItemReferenceDecision,
        *,
        path: str,
        resolved_id: int | None = None,
        screen_slot: int | None = None,
    ) -> dict[str, Any]: ...


class PItemDetailPort(Protocol):
    """Existing live diagnostic/probe views and the detail-session entry point."""

    _runtime_duration_samples: Mapping[str, Sequence[float]]
    _detail_failure_frames: dict[str, Any] | None
    _recognition_probe: Any

    def _begin_detail_diagnostics(self, **position: Any) -> None: ...
    def _confirm_p_item_detail_once(self, box: tuple[int, int, int, int], **kwargs: Any) -> int: ...
    def _record_duration_sample(self, name: str, elapsed: float) -> None: ...
    def _persist_detail_failure(self, error: str) -> None: ...
    def _save_recognition_probe(self, detail: dict[str, Any], outcome: str, error: str | None) -> None: ...


def p_item_decision_evidence(
    slot: int,
    decision: PItemReferenceDecision,
    *,
    path: str,
    resolved_id: int | None = None,
    screen_slot: int | None = None,
) -> dict[str, Any]:
    evidence = {
        "slot": slot,
        "state": decision.status,
        "reason": decision.reason,
        "path": path,
        "p_item_id": decision.p_item_id if resolved_id is None else resolved_id,
        "candidates": list(decision.candidates),
        "similarity": (None if decision.similarity is None else round(decision.similarity, 6)),
        "margin": None if decision.margin is None else round(decision.margin, 6),
        "content_generation_max_mean_abs_error": round(
            decision.content_generation_max_mean_abs_error,
            6,
        ),
        "frames_byte_identical": decision.frames_byte_identical,
        "ranking_route": decision.ranking_route,
        "full_fallback_used": decision.full_fallback_used,
        "scale_fallback": decision.scale_fallback,
        "completeness": [
            {
                "foreground_fraction": round(item.foreground_fraction, 6),
                "minimum_opposite_half_fraction": round(
                    item.minimum_opposite_half_fraction,
                    6,
                ),
            }
            for item in decision.completeness
        ],
        "top_k": [
            {
                "p_item_id": hit.p_item_id,
                "similarity": round(hit.similarity, 6),
                "size": list(hit.size),
                "offset": list(hit.offset),
            }
            for hit in decision.top_k
        ],
    }
    if screen_slot is not None:
        evidence["screen_slot"] = screen_slot
    return evidence


class PItemReadWorkflow:
    """Match a stable four-slot generation, then confirm only authorized slots."""

    def __init__(
        self,
        port: PItemReadPort,
        *,
        clock: PItemWorkflowClock,
        logger: PItemWorkflowLogger,
        reference_root: str | Path,
        reader_factory: Callable[..., Any],
    ) -> None:
        self.port = port
        self.clock = clock
        self.logger = logger
        self.reference_root = reference_root
        self.reader_factory = reader_factory

    def prepare_reference(self) -> None:
        """Load only the immutable gallery, without consuming member evidence."""
        if self.port.p_item_reader is None:
            self.port.p_item_reader = self.port._load_static_resource(
                "p_item_reference",
                self.reference_root,
                self.reader_factory,
            )

    def assert_catalog_compatibility(self) -> None:
        """Record missing references; the current Plan and slot decide recovery."""

        if getattr(self.port, "_p_item_catalog_compatibility_checked", False):
            return
        gallery = getattr(self.port.p_item_reader, "gallery", None)
        raw_gallery_ids = getattr(gallery, "p_item_ids", None)
        if raw_gallery_ids is None:
            # Explicit injected readers are used by isolated tests and
            # diagnostics. Production Task085PItemReader always exposes its
            # fixed gallery and therefore cannot bypass this compatibility gate.
            return
        gallery_ids = frozenset(int(value) for value in raw_gallery_ids)
        catalog_ids = frozenset(self.port.catalog.p_item_business_ids())
        required_ids = frozenset(self.port.catalog.arena_p_item_reference_required_ids())
        missing = tuple(sorted(required_ids - gallery_ids))
        unknown = tuple(sorted(gallery_ids - catalog_ids))
        self.port._p_item_reference_missing_arena_ids = missing
        self.port._p_item_reference_unknown_catalog_ids = unknown
        self.port._p_item_reference_provisional_ids = tuple(sorted(gallery_ids.intersection(getattr(gallery, "provisional_p_item_ids", ()))))
        self.port._p_item_reference_gallery_ids = tuple(sorted(gallery_ids))
        self.port._p_item_catalog_compatibility_checked = True

    def request_binding_confirmation(self, target: TeamTarget, stage_number: int, slot: int) -> None:
        # Only the next fresh read of this member may consume this request.
        # The key contains location, never an expected item ID or owner.
        self.port._p_item_binding_confirmation_key = (
            getattr(target, "team_id", None), getattr(target, "opponent_position", None), stage_number, slot,
        )

    def read_ids(
        self,
        target: TeamTarget,
        stage_number: int,
        slot: int,
        *,
        confirm_primary: bool = False,
    ) -> Sequence[int]:
        key = (getattr(target, "team_id", None), getattr(target, "opponent_position", None), stage_number, slot)
        confirm_binding = getattr(self.port, "_p_item_binding_confirmation_key", None) == key
        self.port._p_item_binding_confirmation_key = None
        self.port._p_item_source_ocr_cache = {}
        self.prepare_reference()
        plan = self.port.season.stages[stage_number - 1].plan
        self.port._assert_p_item_reference_catalog_compatibility()
        catalog = getattr(self.port, "catalog", None)
        scope_resolver = getattr(catalog, "arena_p_item_candidate_ids", None)
        eligible_ids = scope_resolver(plan=plan) if scope_resolver is not None else None
        slot_domains = tuple(scope_resolver(plan=plan, slot_index=index) for index in range(4)) if scope_resolver is not None else None
        read_scope = {} if slot_domains is None else {"eligible_p_item_ids_by_slot": slot_domains}
        if getattr(self.port, "_p_item_catalog_compatibility_checked", False):
            gallery_ids = frozenset(getattr(self.port, "_p_item_reference_gallery_ids", ()))
            missing_reference_ids = tuple(sorted(frozenset(self.port.catalog.arena_p_item_reference_required_ids(plan=plan)) - gallery_ids))
        else:
            missing_reference_ids = tuple(getattr(self.port, "_p_item_reference_missing_arena_ids", ()))
        missing_by_slot = tuple(
            frozenset(missing_reference_ids) if slot_domains is None else frozenset(missing_reference_ids).intersection(domain)
            for domain in (slot_domains if slot_domains is not None else (None,) * 4)
        )
        if any(missing_by_slot):
            if slot_domains is not None:
                read_scope["identity_thresholds_by_slot"] = tuple(
                    MISSING_REFERENCE_IDENTITY_THRESHOLDS if missing else None for missing in missing_by_slot
                )
            if not getattr(self.port, "_p_item_gallery_warning_shown", False):
                from agent.utils import logger as visible_logger

                arena_task_log.gallery_fallback(
                    getattr(self.port, "context", None), missing_reference_ids, visible_logger, kind="P 道具"
                )
                self.port._p_item_gallery_warning_shown = True
        first = self.port._capture()
        height, width = first.shape[:2]
        icon = int(width * 0.09)
        boxes = tuple((int(width * x), int(height * 0.207), icon, icon) for x in (0.05, 0.147, 0.247, 0.34))
        decisions: tuple[PItemReferenceDecision, ...] = ()
        images: tuple[Any, ...] = ()
        scale_budget = [True] * 4
        scale_history: list[dict[str, Any]] = []
        generation_attempt = 0
        matching_seconds = 0.0
        runtime = getattr(getattr(self.port.p_item_reader, "gallery", None), "runtime", None)
        if slot_domains is not None and runtime is not None:
            def review_primary_scale(decision: PItemReferenceDecision) -> bool:
                return _primary_image_risk(
                    decision, catalog, slot_domains[0], runtime,
                ) == "close_distinct_title_families"

            read_scope["review_primary_scale"] = review_primary_scale
        content_generation_errors: tuple[float, ...] = ()
        content_generation_rejected_windows = 0
        while generation_attempt < 2:
            generation_attempt += 1
            (
                images,
                content_generation_errors,
                rejected_windows,
            ) = self.port._capture_stable_p_item_generation(
                boxes,
                initial_image=first if generation_attempt == 1 else None,
            )
            content_generation_rejected_windows += rejected_windows
            if slot_domains is not None:
                read_scope["scale_fallback_allowed_by_slot"] = tuple(scale_budget)
            started = self.clock.perf_counter()
            try:
                decisions = tuple(self.port.p_item_reader.read(images, boxes, plan=plan, **read_scope))
            except (PItemReferenceError, OSError, KeyError, TypeError, ValueError) as error:
                raise ArenaReaderError(
                    "p_item_reference_runtime_failed",
                    "fixed P-item reference matching failed",
                ) from error
            matching_seconds += self.clock.perf_counter() - started
            if len(decisions) != 4:
                raise ArenaReaderError(
                    "p_item_count_mismatch",
                    f"P-item reference reader returned {len(decisions)} slots",
                )
            for index, decision in enumerate(decisions):
                if decision.scale_fallback is not None:
                    scale_budget[index] = False
                    diagnostics = decision.scale_fallback
                    scale_history.append({"generation": generation_attempt, "screen_slot": index + 1, **diagnostics})
                    self.port._increment("p_item_scale_fallback_attempts")
                    self.port._increment("p_item_scale_fallback_" + str(diagnostics["outcome"]))
                    elapsed = float(diagnostics["duration_seconds"])
                    self.port._add_timing("p_item_scale_fallback", elapsed)
                    self.port._record_duration_sample("p_item_scale_fallback", elapsed)
                    self.logger.info(
                        json.dumps(
                            {
                                "event": "arena_p_item_scale_fallback",
                                "team_id": getattr(target, "team_id", None),
                                "opponent_position": getattr(target, "opponent_position", None),
                                "stage_number": stage_number,
                                "member_slot": slot,
                                "member_read_id": (getattr(self.port, "_member_failure_frames", None) or {}).get("read_id"),
                                "screen_slot": index + 1,
                                "generation": generation_attempt,
                                "p_item_id": decision.p_item_id,
                                **diagnostics,
                            },
                            ensure_ascii=False,
                        )
                    )
            if all(decision.accepted for decision in decisions):
                break
            if runtime is not None and all(
                decision.accepted or (
                    missing_by_slot[index]
                    and decision.reason in {"reference_similarity_below_threshold", "reference_margin_below_threshold"}
                    and decision.similarity is not None and decision.margin is not None
                    and decision.similarity >= runtime.identity_minimum_similarity
                    and decision.margin >= runtime.identity_minimum_margin
                )
                for index, decision in enumerate(decisions)
            ):
                # Stable images passed the ordinary gate; another capture
                # cannot supply the absent reference. Their same-frame size
                # retry has already run, so proceed directly to scoped detail.
                break
            if generation_attempt == 1:
                self.port._increment("p_item_generation_resamples")
                continue
            break
        self.port._add_timing("p_item_reference_matching", matching_seconds)
        ambiguous = tuple((index, decision) for index, decision in enumerate(decisions, start=1) if not decision.accepted)
        detail_eligible = tuple(
            (index, decision)
            for index, decision in ambiguous
            if decision.reason
            in {
                "reference_margin_below_threshold",
                "reference_similarity_below_threshold",
                "reference_domain_empty",
            }
            and decision.candidates
        )
        if len(detail_eligible) != len(ambiguous):
            raise ArenaReaderError(
                "p_item_unknown",
                "P-item slots stayed ambiguous after one fresh generation: "
                + ", ".join(
                    f"slot {index}={decision.reason}"
                    "("
                    f"content_error={decision.content_generation_max_mean_abs_error:.6f},"
                    f"similarity={decision.similarity!r},"
                    f"margin={decision.margin!r},"
                    f"candidates={decision.candidates!r},"
                    "top_k="
                    f"{tuple((hit.p_item_id, round(hit.similarity, 6)) for hit in decision.top_k)!r},"
                    "minimum_opposite_half="
                    f"{tuple(round(item.minimum_opposite_half_fraction, 6) for item in decision.completeness)!r}"
                    ")"
                    for index, decision in ambiguous
                ),
            )
        unknown_catalog_ids = frozenset(getattr(self.port, "_p_item_reference_unknown_catalog_ids", ()))
        provisional_reference_ids = frozenset(getattr(self.port, "_p_item_reference_provisional_ids", ()))
        visual_tiebreak_blocked_ids = tuple(sorted(frozenset(missing_reference_ids).union(provisional_reference_ids)))
        force_catalog_superset_detail = bool(unknown_catalog_ids)
        missing_detail_slots = {
            index for index, decision in enumerate(decisions, start=1)
            if missing_by_slot[index - 1] and decision.status != "EMPTY" and not _missing_reference_confident(decision)
        }
        provisional_plan_ids = frozenset(
            provisional_reference_ids.intersection(self.port.catalog.arena_p_item_reference_required_ids(plan=plan))
            if provisional_reference_ids
            else ()
        )
        detail_by_slot = dict(detail_eligible)
        primary_risk = (
            _primary_image_risk(decisions[0], catalog, slot_domains[0], runtime)
            if not (confirm_binding or confirm_primary) and slot_domains is not None else None
        )
        verify_primary = confirm_binding or confirm_primary or primary_risk is not None
        if verify_primary and decisions[0].status != "EMPTY":
            detail_by_slot[1] = decisions[0]
        global_detail_slots: set[int] = set()
        if verify_primary and 1 in detail_by_slot:
            # Neither image risk nor binding supplies the answer. The detail
            # transaction searches the complete plan/slot domain independently.
            global_detail_slots.add(1)
        if force_catalog_superset_detail:
            detail_by_slot.update((index, decision) for index, decision in enumerate(decisions, start=1) if decision.status != "EMPTY")
            global_detail_slots.update(detail_by_slot)
        else:
            # Plan reachability only says that a provisional ID may occur; it
            # does not authorize opening unrelated, already accepted slots.
            # Keep the provisional safety check local to the slot whose
            # accepted ID or unresolved candidate set actually observed it.
            for index, decision in enumerate(decisions, start=1):
                observed_ids = (decision.p_item_id,) if decision.accepted and decision.p_item_id is not None else decision.candidates
                if provisional_reference_ids.intersection(observed_ids):
                    detail_by_slot[index] = decision
                    global_detail_slots.add(index)
            # Include missing IDs in detail lookup, but only for reachable slots
            # whose image evidence did not satisfy the stronger identity gate.
            for index in missing_detail_slots:
                detail_by_slot[index] = decisions[index - 1]
                global_detail_slots.add(index)
        if confirm_binding:
            # Ownership contradicted an otherwise accepted image match. Use the
            # existing restored-page detail transaction over the full slot
            # domain, not just the previous visual shortlist or inferred owner.
            detail_by_slot[1] = decisions[0]
            global_detail_slots.add(1)
        detail_budget = self.port.p_item_reader.maximum_detail_fallbacks_per_member
        budgeted_detail_slots = set(detail_by_slot) - global_detail_slots
        if force_catalog_superset_detail or missing_detail_slots:
            # A missing domain may affect up to four slots; this never changes
            # the member's retry or any individual detail transaction budget.
            detail_budget = 4
            budgeted_detail_slots = set(detail_by_slot)
        if confirm_binding:
            budgeted_detail_slots.add(1)
        if len(budgeted_detail_slots) > detail_budget:
            raise ArenaReaderError(
                "p_item_detail_budget_exceeded",
                f"P-item bounded detail fallbacks {len(budgeted_detail_slots)} exceed the per-member budget {detail_budget}",
            )

        screen_resolved_ids: list[int] = []
        screen_diagnostics: list[dict[str, Any]] = []
        global_detail_candidates = self.port.catalog.arena_p_item_reference_required_ids(plan=plan) if global_detail_slots else ()
        resolve_detail_scope = getattr(catalog, "arena_p_item_detail_candidate_ids", None)
        independent_primary_candidates = (
            resolve_detail_scope(plan=plan, slot_index=0)
            if verify_primary and 1 in detail_by_slot and callable(resolve_detail_scope) else None
        )
        for screen_slot, (box, decision) in enumerate(
            zip(boxes, decisions, strict=True),
            start=1,
        ):
            engine_slot = p_item_screen_slot_to_engine_slot(screen_slot)
            if screen_slot in detail_by_slot:
                use_global_detail = screen_slot in global_detail_slots
                detail_candidates = global_detail_candidates if use_global_detail else decision.candidates
                if slot_domains is not None:
                    detail_candidates = tuple(item_id for item_id in detail_candidates if item_id in slot_domains[screen_slot - 1])
                independent_primary = verify_primary and screen_slot == 1
                risk_detail = independent_primary and primary_risk is not None
                if independent_primary and independent_primary_candidates is not None:
                    detail_candidates = tuple(sorted(independent_primary_candidates))
                decision_observed_ids = (decision.p_item_id,) if decision.accepted and decision.p_item_id is not None else decision.candidates
                visual_tiebreak_ids = decision_observed_ids if decision.accepted and not independent_primary else ()
                visual_id_if_body_missing = (
                    decision.p_item_id if risk_detail and decision.status == "ACCEPTED"
                    and screen_slot not in missing_detail_slots and not force_catalog_superset_detail
                    and decision.p_item_id not in provisional_reference_ids else None
                )
                path = (
                    "binding_conflict_detail_confirmation"
                    if independent_primary and (confirm_binding or confirm_primary)
                    else "primary_image_risk_detail_confirmation"
                    if risk_detail
                    else "catalog_drift_global_detail_confirmation"
                    if screen_slot in missing_detail_slots
                    else "catalog_superset_global_detail_confirmation"
                    if force_catalog_superset_detail
                    else "provisional_reference_global_detail_confirmation"
                    if use_global_detail
                    else "bounded_detail_confirmation"
                )
                self.port._begin_detail_diagnostics(
                    target=target,
                    stage_number=stage_number,
                    member_slot=slot,
                    kind="p_item",
                    screen_slot=screen_slot,
                    source=images[0],
                )
                try:
                    resolved_id = self.port._confirm_p_item_detail(
                        box,
                        candidate_ids=detail_candidates,
                        global_title_scope=use_global_detail,
                        visual_tiebreak_ids=visual_tiebreak_ids,
                        unrepresented_ids=detail_candidates if independent_primary else visual_tiebreak_blocked_ids,
                        source_images=images,
                        source_boxes=boxes,
                        plan=plan,
                        **({} if slot_domains is None else {"slot_index": screen_slot - 1}),
                        **({"allow_placeholder_details": True} if independent_primary and independent_primary_candidates is not None else {}),
                        **({"require_body": True} if risk_detail else {}),
                        **({"visual_id_if_body_missing": visual_id_if_body_missing} if visual_id_if_body_missing is not None else {}),
                    )
                except PItemBodyUnconfirmed as error:
                    if visual_id_if_body_missing is None or visual_id_if_body_missing not in error.compatible_ids:
                        raise
                    # The detail restored the source and observed a compatible
                    # title, but could not add a body vote. Keep the original
                    # image reading subject to the usual late ownership check.
                    self.port._increment("p_item_primary_image_risk_body_deferred")
                    resolved_id = visual_id_if_body_missing
                    path = "primary_image_risk_body_deferred"
                screen_resolved_ids.append(resolved_id)
                screen_diagnostics.append(self.port._p_item_decision_evidence(
                    engine_slot, decision, path=path, resolved_id=resolved_id, screen_slot=screen_slot,
                ))
                continue
            if decision.p_item_id is None:
                raise ArenaReaderError(
                    "p_item_unknown",
                    f"P-item screen slot {screen_slot} has no resolved business ID",
                )
            screen_resolved_ids.append(decision.p_item_id)
            path = (
                "stable_empty_slot" if decision.status == "EMPTY"
                else "catalog_drift_confident_reference" if missing_by_slot[screen_slot - 1]
                else "three_frame_rendered_reference"
            )
            if path == "catalog_drift_confident_reference":
                self.port._increment("p_item_catalog_drift_confident_references")
            self.port._increment("p_item_empty_slots" if decision.status == "EMPTY" else "p_item_exact_reference_resolutions")
            screen_diagnostics.append(
                self.port._p_item_decision_evidence(
                    engine_slot,
                    decision,
                    path=path,
                    screen_slot=screen_slot,
                )
            )
        if eligible_ids is not None:
            for screen_slot, resolved_id in enumerate(screen_resolved_ids, start=1):
                domain = independent_primary_candidates if screen_slot == 1 and independent_primary_candidates is not None else slot_domains[screen_slot - 1]
                if resolved_id != 0 and resolved_id not in domain:
                    raise ArenaReaderError(
                        "p_item_unknown",
                        f"P-item screen slot {screen_slot}: ID {resolved_id} is outside the {plan} arena domain",
                    )
        gallery = getattr(self.port.p_item_reader, "gallery", None)
        resolved_ids = p_item_screen_order_to_engine_order(screen_resolved_ids)
        self.port._p_item_diagnostics = p_item_screen_order_to_engine_order(screen_diagnostics)
        self.port._p_item_generation_evidence = {
            "frame_ids": [frame_identifier(image) for image in images],
            "fresh_resamples": generation_attempt - 1,
            "content_stable": True,
            "identity_resolved": True,
            "content_generation_errors": [round(value, 6) for value in content_generation_errors],
            "content_generation_threshold": (self.port.p_item_reader.content_generation_max_mean_abs_error),
            "content_generation_rejected_windows": (content_generation_rejected_windows),
            "eligible_candidate_count": None if eligible_ids is None else len(eligible_ids),
            "scale_fallbacks": scale_history,
            "primary_image_risk": primary_risk,
            "eligible_candidate_counts_by_screen_slot": (None if slot_domains is None else [len(domain) for domain in slot_domains]),
            "reference_gallery_sha256": getattr(gallery, "gallery_sha256", None),
            # Count the slot pool here, independently of per-slot candidate batches.
            "background_workers": getattr(self.port.p_item_reader, "slot_worker_limit", 2),
            "ranking_routes": [decision.ranking_route for decision in decisions],
            "full_fallbacks": sum(int(decision.full_fallback_used) for decision in decisions),
            "screen_slot_to_engine_slot": [1, 4, 3, 2],
            "matching_seconds": round(matching_seconds, 6),
            "binding_conflict_detail_confirmations": int(confirm_binding),
            "missing_arena_reference_ids": list(missing_reference_ids),
            "missing_reference_ids_by_screen_slot": [sorted(missing) for missing in missing_by_slot],
            "missing_reference_identity_thresholds": list(MISSING_REFERENCE_IDENTITY_THRESHOLDS),
            "unknown_catalog_gallery_ids": sorted(unknown_catalog_ids),
            "provisional_reference_ids": sorted(provisional_reference_ids),
            "provisional_plan_ids": sorted(provisional_plan_ids),
            "catalog_drift_global_detail_confirmations": len(missing_detail_slots),
            "catalog_superset_global_detail_confirmations": (len(global_detail_slots) if force_catalog_superset_detail else 0),
            "provisional_reference_global_detail_confirmations": (
                sum(
                    bool(
                        provisional_reference_ids.intersection(
                            (decision.p_item_id,) if decision.accepted and decision.p_item_id is not None else decision.candidates
                        )
                    )
                    for index, decision in enumerate(decisions, start=1)
                    if index in global_detail_slots
                )
                if not force_catalog_superset_detail
                else 0
            ),
        }
        return resolved_ids


class PItemDetailWorkflow:
    """Bracket the existing session with its original diagnostic/probe lifetime."""

    def __init__(
        self,
        port: PItemDetailPort,
        *,
        clock: PItemWorkflowClock,
        session_factory: Callable[..., Any],
        probe_factory: Callable[..., Any],
        probe_root: str | Path,
        logger: PItemWorkflowLogger | None = None,
    ) -> None:
        self.port = port
        self.clock = clock
        self.session_factory = session_factory
        self.probe_factory = probe_factory
        self.probe_root = probe_root
        self.logger = logger

    def confirm_detail(
        self,
        box: tuple[int, int, int, int],
        *,
        candidate_ids: Sequence[int],
        global_title_scope: bool = False,
        visual_tiebreak_ids: Sequence[int] = (),
        unrepresented_ids: Sequence[int] = (),
        source_images: Sequence[Any] = (),
        source_boxes: Sequence[tuple[int, int, int, int]] = (),
        plan: str | None = None,
        slot_index: int | None = None,
        allow_placeholder_details: bool = False,
        require_body: bool = False,
        visual_id_if_body_missing: int | None = None,
    ) -> int:
        started = self.clock.perf_counter()
        failed_before = len(getattr(self.port, "_runtime_duration_samples", {}).get("p_item_detail_failed_transaction", ()))
        if getattr(self.port, "_detail_failure_frames", None) is None:
            self.port._begin_detail_diagnostics(kind="p_item", box=list(box), source=source_images[0] if source_images else None)
        self.port._detail_failure_frames.pop("p_item_ordinary_title_fallback", None)
        probe = getattr(self.port, "_recognition_probe", None)
        if probe is None:
            probe = self.port._recognition_probe = self.probe_factory(self.probe_root)
        if probe.active():
            self.port._detail_failure_frames.update(
                probe_sources=tuple(source_images),
                probe_source_box=box,
                probe_row_boxes=tuple(source_boxes),
                probe_candidates=list(candidate_ids),
                probe_stage_plan=plan,
                probe_frames=[],
            )
        try:
            result = self.port._confirm_p_item_detail_once(
                box,
                candidate_ids=candidate_ids,
                global_title_scope=global_title_scope,
                visual_tiebreak_ids=visual_tiebreak_ids,
                unrepresented_ids=unrepresented_ids,
                source_images=source_images,
                source_boxes=source_boxes,
                plan=plan,
                **({} if slot_index is None else {"slot_index": slot_index}),
                **({"allow_placeholder_details": True} if allow_placeholder_details else {}),
                **({"require_body": True} if require_body else {}),
            )
        except Exception as error:
            if len(getattr(self.port, "_runtime_duration_samples", {}).get("p_item_detail_failed_transaction", ())) == failed_before:
                self.port._record_duration_sample("p_item_detail_failed_transaction", self.clock.perf_counter() - started)
            if isinstance(error, PItemBodyUnconfirmed) and visual_id_if_body_missing in error.compatible_ids:
                # This advisory read restored its source. A later member error
                # still owns its own evidence, so do not mark it as persisted.
                self.port._detail_failure_frames = None
            else:
                self.port._persist_detail_failure(str(error))
            raise
        self.port._save_recognition_probe(self.port._detail_failure_frames, "completed", None)
        self._log_ordinary_title_fallback(result)
        self.port._detail_failure_frames = None
        return result

    def _log_ordinary_title_fallback(self, result: int) -> None:
        detail = self.port._detail_failure_frames
        proof = detail.get("p_item_ordinary_title_fallback") if detail is not None else None
        if self.logger is None or not isinstance(proof, Mapping) or proof.get("assumed") is not True or proof.get("resolved_id") != result:
            return
        title = proof.get("title_text")
        if not isinstance(title, str) or not title.strip():
            return
        self.logger.info(json.dumps({
            "event": "arena_p_item_ordinary_title_fallback",
            "resolved_id": result,
            "title_text": title,
            "proof": dict(proof),
            "location": dict(detail.get("position", {})),
            "transaction_id": detail.get("transaction_id"),
            "member_read_id": detail.get("member_read_id"),
        }, ensure_ascii=False))
        self.logger.bind(ui_visible=True).warning(f"P 道具「{title}」正文未能区分普通／强化，已按普通态继续")

    def confirm_detail_once(
        self,
        box: tuple[int, int, int, int],
        *,
        candidate_ids: Sequence[int],
        global_title_scope: bool = False,
        visual_tiebreak_ids: Sequence[int] = (),
        unrepresented_ids: Sequence[int] = (),
        source_images: Sequence[Any] = (),
        source_boxes: Sequence[tuple[int, int, int, int]] = (),
        plan: str | None = None,
        slot_index: int | None = None,
        allow_placeholder_details: bool = False,
        require_body: bool = False,
    ) -> int:
        return self.session_factory(
            self.port,
            self.clock,
            box=box,
            candidate_ids=candidate_ids,
            global_title_scope=global_title_scope,
            plan=plan,
            slot_index=slot_index,
            source_boxes=source_boxes,
            source_images=source_images,
            unrepresented_ids=unrepresented_ids,
            visual_tiebreak_ids=visual_tiebreak_ids,
            **({"allow_placeholder_details": True} if allow_placeholder_details else {}),
            **({"require_body": True} if require_body else {}),
        ).run()
