"""One P-item opening, bounded observation, and mandatory source restoration."""

from __future__ import annotations

from enum import Enum, auto
from dataclasses import replace, dataclass

from .reader import ArenaReaderError
from ._reader_errors import ArenaSessionInvalid
from ._detail_title_region import isolated_p_item_body_region
from ._p_item_detail_evidence import PItemDetailEvidence, p_item_body_support, complete_p_item_body, resolve_p_item_ocr_body


class PItemBodyUnconfirmed(ArenaReaderError):
    """A stable detail title whose compatible IDs lack confirming body evidence."""

    def __init__(self, detail, compatible_ids):
        super().__init__("p_item_detail_ambiguous", detail)
        self.compatible_ids = compatible_ids


class _FrameStep(Enum):
    DETAIL = auto()
    SOURCE = auto()
    SOURCE_TRANSITION = auto()


@dataclass(frozen=True, slots=True)
class _NumericRecheck:
    item_id: int
    title: str
    outlier_image: object
    prior_image: object


class PItemDetailSession:
    def __init__(
        self,
        backend,
        clock,
        *,
        box,
        candidate_ids,
        global_title_scope,
        plan,
        slot_index,
        source_boxes,
        source_images,
        unrepresented_ids,
        visual_tiebreak_ids,
        allow_placeholder_details=False,
        require_body=False,
    ):
        self.backend = backend
        self.clock = clock
        self.box = box
        self.candidate_ids = candidate_ids
        self.global_title_scope = global_title_scope
        self.plan = plan
        self.slot_index = slot_index
        self.source_boxes = source_boxes
        self.source_images = source_images
        self.unrepresented_ids = unrepresented_ids
        self.visual_tiebreak_ids = visual_tiebreak_ids
        self.allow_placeholder_details = allow_placeholder_details
        self.require_body = require_body

    def run(self):
        self.slot_scope = {} if self.slot_index is None else {"slot_index": self.slot_index}
        if self.allow_placeholder_details:
            self.slot_scope["allow_placeholder_details"] = True
        if not self.candidate_ids:
            raise ArenaReaderError(
                "p_item_detail_candidates_missing",
                "P-item detail fallback requires fixed-reference candidates",
            )
        started = self.clock.perf_counter()

        self.evidence = PItemDetailEvidence(
            self.backend,
            self.candidate_ids,
            self.plan,
            self.source_images,
            self.slot_scope,
            self.source_boxes,
            self.global_title_scope,
            self.visual_tiebreak_ids,
            self.unrepresented_ids,
            self.clock,
        )
        self.evidence.prepare_source()
        safe_region = self.backend._p_item_interaction_box(self.box)
        self.interaction_point = self.backend._box_center_point(safe_region)
        self.backend._click(self.interaction_point, settle_seconds=0)
        self.backend._increment("p_item_detail_clicks")
        self.backend._increment("p_item_safe_region_clicks")
        self.transaction_states = ["SOURCE_STABLE", "CLICK_SENT"]
        self.deadline = self.clock.monotonic() + 3.0
        self.last_text = ""
        self.last_panel_text = ""
        self.last_title_text = ""
        self.last_error = "P-item detail OCR did not run"
        self.last_text_resolution = ""
        self.resolved: int | None = None
        self.candidate_title_seen = False
        self.detail_confirmed = False
        self.consecutive_source_reads = 0
        self.consecutive_non_source_reads = 0
        self.last_unique_match: int | None = None
        self.last_unique_image = None
        self.consecutive_unique_matches = 0
        self.unique_match_used_effect = False
        self.retried = False
        self.terminal_error: Exception | None = None
        self.last_source_visual_errors: tuple[float, ...] = ()
        self.last_source_match_route = "none"
        self.last_source_row_uncertain = False
        self.isolated_title_family_proven = False
        self.consecutive_source_transition_reads = 0
        self.last_frame_may_have_overlay = False
        self.last_family_title = None
        self.last_family_image = None
        self.consecutive_family_titles = 0
        self.last_text_result = None
        self.ordinary_title_fallback = None
        self.ordinary_fallback_blocked = False
        self.ordinary_fallback_family = None
        self.detail_conflicted_ids = set()
        self.numeric_recheck = None
        open_wait_started = self.clock.perf_counter()
        self._wait_for_detail()
        self.backend._add_timing(
            "p_item_detail_open_wait",
            self.clock.perf_counter() - open_wait_started,
        )
        recovery_started = self.clock.perf_counter()
        try:
            if self.detail_confirmed or self.terminal_error is not None or self.last_frame_may_have_overlay:
                self.backend._dismiss_skill_card_detail()
                self.transaction_states.append("DISMISS_SENT")
            if self.source_images and self.source_boxes:
                self.backend._assert_p_item_source_restored(
                    self.source_images,
                    self.source_boxes,
                )
            else:
                self.backend._assert_member_detail()
            self.transaction_states.append("SOURCE_RESTORED")
        except ArenaSessionInvalid:
            raise
        except ArenaReaderError as recovery_error:
            elapsed = self.clock.perf_counter() - started
            self.backend._add_timing("p_item_detail_transactions", elapsed)
            self.backend._add_timing(
                "p_item_detail_close_restore",
                self.clock.perf_counter() - recovery_started,
            )
            self.backend._record_duration_sample("p_item_detail_failed_transaction", elapsed)
            primary_error = self._read_failure(safe_region)
            detail = (
                "P-item detail transaction did not restore the original member page; "
                f"states={self.transaction_states!r}; cause={recovery_error}"
                if primary_error is None else f"{primary_error}; recovery also failed: {recovery_error}"
            )
            raise ArenaReaderError(
                "p_item_detail_recovery_failed",
                detail,
                primary_error=primary_error,
            ) from recovery_error
        self.backend._add_timing(
            "p_item_detail_close_restore",
            self.clock.perf_counter() - recovery_started,
        )
        elapsed = self.clock.perf_counter() - started
        self.backend._add_timing("p_item_detail_transactions", elapsed)
        failure = self._read_failure(safe_region)
        if failure is not None:
            self.backend._record_duration_sample("p_item_detail_failed_transaction", elapsed)
            raise failure from self.terminal_error
        if self.ordinary_title_fallback is not None:
            self.backend._increment("p_item_detail_ordinary_title_fallbacks")
            if self.diagnostic is not None:
                self.diagnostic["p_item_ordinary_title_fallback"] = self.ordinary_title_fallback
                self.diagnostic["position"]["p_item_name"] = self.last_title_text
        self.backend._record_duration_sample("p_item_detail_transaction", elapsed)
        return self.resolved

    def _read_failure(self, safe_region):
        """Describe only the observation result, before or after restoration."""
        if self.terminal_error is not None:
            error = ArenaReaderError(
                "p_item_detail_parser_failed",
                f"P-item detail parsing failed; states={self.transaction_states!r}; error={self.last_error}",
            )
            error.__cause__ = self.terminal_error
            return error
        if self.resolved is None:
            error_code = (
                "p_item_detail_ambiguous" if self.detail_confirmed or self.candidate_title_seen else "p_item_detail_open_or_title_failed"
            )
            detail = (
                f"P-item detail did not uniquely confirm {tuple(self.candidate_ids)!r}: "
                f"{self.last_error}; states={self.transaction_states!r}; "
                f"text_resolution={self.last_text_resolution!r}; "
                f"safe_box={safe_region!r}; click_point={self.interaction_point!r}; "
                f"retried={self.retried}; "
                f"source_match_route={self.last_source_match_route!r}; "
                f"source_row_uncertain={self.last_source_row_uncertain}; "
                f"source_visual_errors="
                f"{tuple(round(value, 6) for value in self.last_source_visual_errors)!r}; "
                f"title_OCR={self.last_title_text[:160]!r}; "
                f"panel_OCR={self.last_panel_text[:240]!r}; OCR={self.last_text[:400]!r}"
            )
            result = self.last_text_result
            if (self.require_body and self.consecutive_family_titles >= 2 and not self.detail_conflicted_ids
                    and not self.ordinary_fallback_blocked
                    and result is not None and result.status in {"unique", "ambiguous"}
                    and not result.diagnostics.get("unbound_reference_ids") and not p_item_body_support(result)):
                return PItemBodyUnconfirmed(detail, result.ids)
            return ArenaReaderError(error_code, detail)
        return None

    def _wait_for_detail(self):
        while self.clock.monotonic() < self.deadline:
            self.last_text_resolution = ""
            self.last_text_result = None
            self.diagnostic = getattr(self.backend, "_detail_failure_frames", None)
            if self.diagnostic is not None:
                self.diagnostic.pop("p_item_text", None)
            step = self._observe_detail()
            if step is not _FrameStep.DETAIL or self.last_text_result is None:
                self.numeric_recheck = None
            if self.terminal_error is not None:
                self._record_family_title(False)
                break
            self._record_family_title(step is _FrameStep.DETAIL)
            if step is _FrameStep.SOURCE:
                self.last_frame_may_have_overlay = False
                self.last_unique_match = None
                self.consecutive_unique_matches = 0
                self.unique_match_used_effect = False
                self.consecutive_source_reads += 1
                self.consecutive_non_source_reads = 0
                self.consecutive_source_transition_reads = 0
                self.last_error = "the original member page remained stable after the click"
            elif step is _FrameStep.SOURCE_TRANSITION:
                self.last_unique_match = None
                self.consecutive_unique_matches = 0
                self.unique_match_used_effect = False
                self.consecutive_source_reads = 0
                self.consecutive_non_source_reads = 0
                self.consecutive_source_transition_reads += 1
                self.backend._increment("p_item_source_transition_frames")
                self.last_error = "the frozen source title generation remained visible while source pixels were transitioning"
                if self.consecutive_source_transition_reads >= 8:
                    self.detail_confirmed = True
                    self.transaction_states.extend(("SOURCE_TRANSITION_EXHAUSTED", "AMBIGUOUS"))
                    break
            elif len(self.matches) == 1:
                self.consecutive_source_transition_reads = 0
                current_match = self.matches[0]
                if self.last_unique_match == current_match and self.image is self.last_unique_image:
                    self.backend._sleep(0.12)
                    continue
                if self.last_unique_match == current_match:
                    self.consecutive_unique_matches += 1
                    self.unique_match_used_effect = self.unique_match_used_effect or self.effect_disambiguated
                else:
                    self.consecutive_unique_matches = 1
                    self.unique_match_used_effect = self.effect_disambiguated
                self.last_unique_match = current_match
                self.last_unique_image = self.image
                if self.consecutive_unique_matches < 2:
                    self.candidate_title_seen = True
                    self.detail_confirmed = True
                    self.consecutive_source_reads = 0
                    self.last_error = f"P-item title needs a second consecutive targeted OCR confirmation for {current_match}"
                    self.backend._sleep(0.12)
                    continue
                self.resolved = self.matches[0]
                if self.diagnostic is not None:
                    self.diagnostic["position"]["p_item_name"] = self.last_title_text
                if self.unique_match_used_effect:
                    self.backend._increment("p_item_detail_effect_disambiguations")
                self.detail_confirmed = True
                self.transaction_states.extend(("DETAIL_CONFIRMED", "RESOLVED"))
                break
            elif self.matches or ((self.require_body or self.numeric_recheck is not None) and self.raw_matches):
                self.consecutive_source_transition_reads = 0
                self.last_unique_match = None
                self.consecutive_unique_matches = 0
                self.unique_match_used_effect = False
                self.candidate_title_seen = True
                self.detail_confirmed = True
                self.consecutive_source_reads = 0
                self.transaction_states.append("DETAIL_CONFIRMED")
                self.last_error = (
                    f"P-item title recognized; body unresolved: {self.last_text_resolution}"
                    if self.require_body and not self.matches
                    else f"P-item detail matched multiple candidate titles {self.matches!r}"
                )
            else:
                self.consecutive_source_transition_reads = 0
                self.last_unique_match = None
                self.consecutive_unique_matches = 0
                self.unique_match_used_effect = False
                self.consecutive_source_reads = 0
                self.consecutive_non_source_reads += 1
                if self.last_text:
                    if self.raw_matches and self.last_text_resolution:
                        self.last_error = f"P-item title recognized; body unresolved: {self.last_text_resolution}"
                    elif self.last_source_row_uncertain:
                        self.last_error = "P-item detail first changed row remained one OCR substitution from a frozen source row"
                    else:
                        self.last_error = f"P-item detail exposed no fixed candidate title within {tuple(self.candidate_ids)!r}"
                if self.consecutive_non_source_reads >= 2 and self.last_text:
                    self.detail_confirmed = True
                    self.transaction_states.extend(("DETAIL_CONFIRMED", "AMBIGUOUS"))
                    break
            if not self.retried and not self.detail_confirmed and self.consecutive_source_reads >= 3:
                self.backend._click(self.interaction_point, settle_seconds=0)
                self.backend._increment("p_item_detail_click_retries")
                self.backend._increment("p_item_safe_region_clicks")
                self.retried = True
                self.consecutive_source_reads = 0
                self.transaction_states.append("CLICK_SENT_RETRY")
            elif self.retried and self.consecutive_source_reads >= 3:
                self.transaction_states.append("OPEN_FAILED")
                break
            self.backend._sleep(0.12)
        else:
            if self.require_body:
                return
            self._try_ordinary_title_fallback()

    def _record_family_title(self, new_detail):
        """Track source-excluded title evidence, independently of diagnostics."""
        family = self.raw_matches if (
            new_detail and self.image is not None and self.source_images
            and not any(self.image is source for source in self.source_images)
            and (not self.last_source_row_uncertain or getattr(self, "isolated_title_family_proven", False))
            and self.last_title_text
        ) else ()
        rows = getattr(self.backend.catalog, "_p_items_by_id", {})
        catalog_titles = {self.evidence.normalize_title_row(str(rows.get(item_id, {}).get("name", ""))) for item_id in family}
        names = {name.removesuffix("+") for name in catalog_titles}
        title = self.evidence.normalize_title_row(self.last_title_text)
        signature = (family, title) if family and len(names) == 1 and title in catalog_titles and "" not in names else None
        if signature is None or signature != self.last_family_title:
            self.consecutive_family_titles = 0
            if self.diagnostic is not None:
                self.diagnostic.pop("p_item_family_name", None)
        if signature is not None and self.image is not self.last_family_image:
            self.consecutive_family_titles += 1
        if family:
            # A repaired title cannot authorize this assumption, but its
            # already accepted body evidence must still block a downgrade.
            self._track_ordinary_fallback_conflicts(family, title)
        self.last_family_title = signature
        self.last_family_image = self.image
        if signature is not None and self.consecutive_family_titles >= 2 and self.diagnostic is not None:
            self.diagnostic["p_item_family_name"] = {
                "name": next(iter(names)), "title_text": self.last_title_text,
                "candidate_ids": family, "confirmed_frames": 2,
            }

    def _ordinary_id(self, family, title):
        rows = getattr(self.backend.catalog, "_p_items_by_id", {})
        ids = []
        for item_id in family:
            row = rows.get(item_id, {})
            name = self.evidence.normalize_title_row(str(row.get("name", "")))
            upgraded = row.get("upgraded")
            if not isinstance(upgraded, bool):
                upgraded = name.endswith("+")
            if name == title and name and not name.endswith("+") and not upgraded:
                ids.append(item_id)
        return ids[0] if len(ids) == 1 else None

    def _track_ordinary_fallback_conflicts(self, family, title):
        # A later unreadable frame cannot erase earlier valid contradictory
        # evidence from this opening. Source/transition frames do not vote.
        if self.ordinary_fallback_family not in (None, family):
            self.ordinary_fallback_blocked = True
        self.ordinary_fallback_family = family
        ordinary = self._ordinary_id(family, title)
        result = self.last_text_result
        if title.endswith("+") or ordinary is None:
            self.ordinary_fallback_blocked = True
        if result is None:
            return
        diagnostics = result.diagnostics
        support = diagnostics.get("positive_support", {})
        conflicts = diagnostics.get("conflicts", {})
        if (
            result.status == "unknown"
            or diagnostics.get("unbound_reference_ids")
            or conflicts.get(ordinary, conflicts.get(str(ordinary), ()))
            or any(support.get(item_id, support.get(str(item_id), ())) for item_id in family if item_id != ordinary)
            or (result.status == "unique" and result.ids != (ordinary,))
        ):
            self.ordinary_fallback_blocked = True

    def _try_ordinary_title_fallback(self):
        """Apply the approved ordinary assumption only at natural budget end."""
        result = self.last_text_result
        if (
            self.resolved is not None or self.terminal_error is not None
            or self.ordinary_fallback_blocked or not self.detail_confirmed
            or self.consecutive_family_titles < 2 or self.last_family_title is None
            or result is None or result.status != "ambiguous"
            or result.reason != "insufficient_difference_evidence"
        ):
            return
        family, title = self.last_family_title
        ordinary = self._ordinary_id(family, title)
        if ordinary is None or ordinary not in result.ids or ordinary in result.diagnostics.get("body_required_ids", ()):
            return
        self.resolved = ordinary
        self.ordinary_title_fallback = {
            "assumed": True, "resolved_id": ordinary, "title_text": self.last_title_text,
            "confirmed_frames": self.consecutive_family_titles,
            "body_status": result.status, "body_reason": result.reason,
            "observation_budget_exhausted": True,
        }
        self.transaction_states.extend(("ORDINARY_TITLE_FALLBACK", "RESOLVED"))

    @staticmethod
    def _detail_conflict_ids(result):
        """Collect contradictions for the caller to commit after frame validation."""
        diagnostic = result.diagnostics
        family = diagnostic.get("plan_scoped_ids", ())
        conflicts = {
            item_id for item_id, entries in diagnostic.get("conflicts", {}).items() if entries
        }
        supported = {item_id for item_id, entries in diagnostic.get("positive_support", {}).items() if entries}
        if result.status == "unique" or len(supported) == 1:
            conflicts.update(item_id for item_id in family if item_id not in supported)
        return conflicts

    def _apply_detail_conflicts(self, result, exact_title):
        """A single bad value is never a vote. Only two new complete frames can win."""
        if self.evidence.disputed_variant_title == self.last_title_text:
            # The native rows are the only voting rows. A title-only native
            # read cannot turn a disputed upgrade into the ordinary timeout ID.
            self.ordinary_fallback_blocked = True
        pending = self.numeric_recheck
        candidate = result.diagnostics.get("isolated_numeric_candidate")
        conflicts = self._detail_conflict_ids(result)
        allow_complete_vote = False
        if pending is not None or candidate is not None:
            self.backend._check_cancelled()
            eligible = (exact_title and not self.last_source_row_uncertain and len(self.source_images) == 3
                        and not any(self.image is source for source in self.source_images)
                        and not result.diagnostics.get("native_detail_vetoes")
                        and not result.diagnostics.get("title_one_substitution_recovery")
                        and self.clock.monotonic() < self.deadline)
            if pending is not None:
                if (not eligible or self.last_title_text != pending.title
                        or result.status == "unknown" or pending.item_id not in result.ids or pending.item_id in conflicts
                        or self.image is pending.outlier_image or self.image is pending.prior_image):
                    self.numeric_recheck = None
                elif complete_p_item_body(result):
                    # Reuse the ordinary consecutive-image counter. Keep the
                    # conflict recorded so neither timeout fallback can vote.
                    allow_complete_vote = True
                    result = replace(result, diagnostics={**result.diagnostics, "numeric_recheck_id": pending.item_id})
                # A compatible title or partial body resets consecutive votes
                # in the wait loop, without turning absence into a second veto.
            elif eligible and candidate in conflicts and candidate not in self.detail_conflicted_ids:
                self.numeric_recheck = _NumericRecheck(candidate, self.last_title_text, self.image, self.last_unique_image)
                self.ordinary_fallback_blocked = True
        self.detail_conflicted_ids.update(conflicts)
        if (result.status == "unique" and not allow_complete_vote
                and any(item_id in self.detail_conflicted_ids for item_id in result.ids)):
            return replace(result, status="unknown", ids=(), reason="contradictory_detail_observations", diagnostics={
                **result.diagnostics, "opening_conflicted_ids": tuple(sorted(self.detail_conflicted_ids)),
            })
        return result

    def _classify_source_frame(self):
        """Use this capture and its existing OCR before interpreting detail text."""
        self.last_frame_may_have_overlay = True
        if self.source_images and self.source_boxes:
            visible, self.last_source_visual_errors = self.backend._p_item_source_frame_matches(
                self.source_images, self.image, self.source_boxes, self.member_anchors_visible,
            )
            if visible:
                self.last_source_match_route = "visual_frozen_generation"
                return _FrameStep.SOURCE
            if (self.member_anchors_visible and self.current_title_signature
                    and self.current_title_signature in self.evidence.stable_source_title_signatures):
                self.last_source_match_route = "semantic_source_transition"
                return _FrameStep.SOURCE_TRANSITION
            self.last_source_match_route = "none"
        elif ("体力" in self.last_text and "総合力" in self.last_text) or (
            self.backend._ocr(self.image, r"^体力$") and self.backend._ocr(self.image, r"^総合力$")
        ):
            return _FrameStep.SOURCE
        return _FrameStep.DETAIL

    def _observe_detail(self):
        self.isolated_title_family_proven = False
        try:
            self.image = self.backend._capture()
            ocr_started = self.clock.perf_counter()
            (
                self.last_text,
                self.last_panel_text,
                self.member_anchors_visible,
                current_rows,
                _,
                current_atoms,
            ) = self.evidence.observe_p_item(self.image, opened_detail=True)
            self.backend._add_timing(
                "p_item_detail_ocr",
                self.clock.perf_counter() - ocr_started,
            )
            self.current_title_signature = tuple(normalized for _, normalized, _, _ in current_rows)
            self.last_source_row_uncertain = False
            self.raw_matches = ()
            self.matches = ()
            self.effect_disambiguated = False
            self.last_title_text = ""
            step = self._classify_source_frame()
            if step is not _FrameStep.DETAIL:
                return step
            used_source_rows: set[int] = set()
            used_background_rows: set[tuple[int, int]] = set()
            reused_substituted_source = False
            for raw, normalized, row_box, components in current_rows:
                exact_sources = tuple(
                    (index,)
                    for index, (source_row, source_box) in enumerate(self.evidence.stable_source_title_rows)
                    if index not in used_source_rows and normalized == source_row and self.evidence.same_source_position(row_box, source_box)
                )
                if exact_sources:
                    (source_index,) = min(exact_sources)
                    used_source_rows.add(source_index)
                    continue
                extended_sources = tuple(
                    (index,)
                    for index, (source_row, source_box) in enumerate(self.evidence.stable_source_title_rows)
                    if index not in used_source_rows
                    and self.evidence.same_source_position(row_box, source_box)
                    and self.evidence.numeric_source_row_extension(normalized, source_row)
                )
                verified_extended_sources = tuple(
                    (index,)
                    for (index,) in extended_sources
                    if self.evidence.verified_numeric_source_row_extension(
                        components,
                        self.evidence.stable_source_title_rows[index][0],
                        self.evidence.stable_source_title_rows[index][1],
                    )
                )
                if verified_extended_sources:
                    if self.evidence.match_title_rows_exact(raw):
                        self.last_title_text = raw
                        break
                    # A numeric value can be misread as one Latin letter and
                    # joined to an unchanged source label (for example,
                    # ``総合力`` + ``15Z``). The independently positioned
                    # source label still proves this is a source-row
                    # extension, not the detail title.
                    (source_index,) = min(verified_extended_sources)
                    used_source_rows.add(source_index)
                    continue
                if extended_sources:
                    self.last_source_row_uncertain = True
                    break
                edited_sources = tuple(
                    index
                    for index, (source_row, source_box) in enumerate(self.evidence.stable_source_title_rows)
                    if index not in used_source_rows
                    and self.evidence.same_source_position(row_box, source_box)
                    and self.evidence.one_insertion_or_deletion(normalized, source_row)
                )
                if edited_sources:
                    # A genuine catalog title (including a new '+') wins
                    # over source-row reuse, even with identical pixels.
                    if self.evidence.match_title_rows_exact(raw):
                        self.last_title_text = raw
                        break
                    unchanged_source = next(
                        (index for index in edited_sources if self.evidence.source_row_pixels_unchanged(self.image, row_box, index)),
                        None,
                    )
                    if unchanged_source is not None:
                        used_source_rows.add(unchanged_source)
                        self.backend._increment("p_item_source_row_pixel_identity_reuses")
                        continue
                substituted_sources = tuple(
                    index
                    for index, (source_row, source_box) in enumerate(self.evidence.stable_source_title_rows)
                    if index not in used_source_rows
                    and self.evidence.same_source_position(row_box, source_box)
                    and self.evidence.one_substitution(normalized, source_row)
                )
                if substituted_sources:
                    unchanged_source = next(
                        (index for index in substituted_sources
                         if self.evidence.source_row_pixels_unchanged(self.image, row_box, index)),
                        None,
                    )
                    if unchanged_source is not None:
                        used_source_rows.add(unchanged_source)
                        self.backend._increment("p_item_source_row_pixel_identity_reuses")
                        reused_substituted_source = True
                        continue
                    # Without unchanged pixels, skipping this row could
                    # promote effect prose into the title slot.
                    self.last_source_row_uncertain = True
                    break
                extra_sources: set[tuple[int, int]] = set()
                for frame_id, background_rows in self.evidence.stable_source_background_frames:
                    candidates = tuple(
                        index
                        for index, (_, source_row, source_box, _) in enumerate(background_rows)
                        if normalized == source_row and self.evidence.same_source_position(row_box, source_box)
                    )
                    if len(candidates) != 1:
                        continue
                    source_index = candidates[0]
                    source_key = (frame_id, source_index)
                    source_box = background_rows[source_index][2]
                    if (
                        source_key in used_background_rows
                        or sum(
                            current_normalized == normalized and self.evidence.same_source_position(current_box, source_box)
                            for _, current_normalized, current_box, _ in current_rows
                        )
                        != 1
                        or any(
                            index in used_source_rows and source_row == normalized and self.evidence.same_source_position(source_box, old_box)
                            for index, (source_row, old_box) in enumerate(self.evidence.stable_source_title_rows)
                        )
                    ):
                        continue
                    extra_sources.add(source_key)
                if len(
                    {frame_id for frame_id, _ in extra_sources}
                ) >= self.evidence.background_majority_required and not self.evidence.match_title_rows_exact(raw):
                    used_background_rows.update(extra_sources)
                    self.backend._increment("p_item_source_background_row_reuses")
                    continue
                self.last_title_text = raw
                break
            # The first row newly introduced by the detail panel is the
            # identity row. Later rows are effect prose and can contain
            # other catalog titles, so they are never matching evidence.
            requires_unique_body = False
            self.raw_matches = self.evidence.match_title_rows(self.last_title_text)
            if (not self.raw_matches or reused_substituted_source) and self.source_images and current_atoms:
                isolated_row = self.backend._isolated_p_item_title_row(self.image, self.source_images, current_atoms)
                if isolated_row is not None:
                    self.last_title_text, row_box, isolated_components = isolated_row
                    components = tuple((text, self.evidence.normalize_title_row(text), bounds) for text, bounds in isolated_components)
                    self.raw_matches = self.evidence.match_title_rows(self.last_title_text)
                    exact_family = self.evidence.match_title_rows_exact(self.last_title_text)
                    rows = getattr(self.backend.catalog, "_p_items_by_id", {})
                    names = {
                        self.evidence.normalize_title_row(str(rows.get(item_id, {}).get("name", ""))).removesuffix("+")
                        for item_id in self.raw_matches
                    }
                    # A proved fuzzy family may retain contradictory evidence;
                    # it still cannot authorize an exact ordinary signature.
                    self.isolated_title_family_proven = bool(self.raw_matches and len(names) == 1 and "" not in names)
                    if exact_family == self.raw_matches and self.isolated_title_family_proven:
                        # The new panel's first row independently proves the
                        # title. Earlier OCR drift in a background source row
                        # no longer makes this same-frame title uncertain.
                        self.last_source_row_uncertain = False
                    self.backend._increment("p_item_isolated_title_reuses")
                elif reused_substituted_source and self.raw_matches:
                    # A neighboring background atom can straddle the panel
                    # without touching the selected header. Verify that exact
                    # title against the new panel, then require unique prose.
                    height, width = self.image.shape[:2]
                    title_box = tuple(
                        value * scale for value, scale in zip(row_box, (width / 720, height / 1280) * 2, strict=True)
                    )
                    exact_family = self.evidence.match_title_rows_exact(self.last_title_text)
                    panel = isolated_p_item_body_region(self.image, self.source_images, title_box) if exact_family else None
                    if panel is not None and title_box[1] - panel[1] <= height * .018:
                        requires_unique_body = True
                        self.last_source_row_uncertain = True
                    else:
                        self.last_title_text = ""
                        self.raw_matches = ()
                        self.last_source_row_uncertain = True
            self.matches = () if requires_unique_body or self.require_body else self.raw_matches
            self.effect_disambiguated = False
            text_resolver = getattr(self.backend.catalog, "resolve_clicked_p_item_text", None)
            if callable(text_resolver) and self.last_title_text and self.raw_matches:
                # The first new row was fixed above without consulting
                # effect prose. Merge only its original title components;
                # every other same-frame OCR atom retains its own boundary.
                title_components = {(value, tuple(box)) for value, _, box in components}
                text_atoms = [atom for atom in current_atoms if (str(atom["text"]).strip(), tuple(atom["box"])) not in title_components]
                title_index = len(text_atoms)
                if current_atoms:
                    text_atoms.append({"text": self.last_title_text, "box": row_box})
                sources = self.evidence.source_text_atoms()
                text_started = self.clock.perf_counter()
                exact_title = bool(self.evidence.match_title_rows_exact(self.last_title_text))
                text_result, panel_used = resolve_p_item_ocr_body(
                    text_resolver,
                    text_atoms,
                    image=self.image,
                    source_images=self.source_images,
                    title_index=title_index,
                    source_frames=sources,
                    plan=self.plan,
                    candidate_p_item_ids=self.candidate_ids,
                    **self.slot_scope,
                    visual_tiebreak_p_item_ids=self.visual_tiebreak_ids,
                    title_text=self.last_title_text,
                    detail_text=self.last_text,
                    allow_one_substitution=not exact_title,
                    require_body=self.require_body,
                    require_complete=self.numeric_recheck is not None,
                )
                if panel_used:
                    self.backend._increment("p_item_detail_panel_reuses")
                retain_conflicts = getattr(self.backend.catalog, "retain_clicked_p_item_native_body_conflicts", None)
                if (text_result.status == "ambiguous" and sources and not self.last_source_row_uncertain
                        and not text_result.diagnostics.get("native_detail_vetoes")
                        and callable(retain_conflicts) and self.clock.monotonic() < self.deadline):
                    retained = retain_conflicts(text_atoms, title_index=title_index, source_frames=sources,
                                                plan=self.plan, result=text_result, **self.slot_scope)
                    self.backend._check_cancelled()
                    if self.clock.monotonic() < self.deadline:
                        text_result = retained
                if text_result.diagnostics.get("native_detail_vetoes"):
                    self.backend._check_cancelled()
                    if self.clock.monotonic() >= self.deadline:
                        self.matches = ()
                        return _FrameStep.DETAIL
                text_result = self._apply_detail_conflicts(text_result, exact_title)
                self.backend._add_timing("p_item_detail_text", self.clock.perf_counter() - text_started)
                self.backend._increment(f"p_item_detail_text_{text_result.status}")
                self.last_text_result = text_result
                self.last_text_resolution = f"{text_result.status}: {text_result.reason}"
                if self.diagnostic is not None:
                    self.diagnostic["p_item_text"] = {
                        "status": text_result.status,
                        "reason": text_result.reason,
                        "ids": text_result.ids,
                        **text_result.diagnostics,
                    }
                if self.require_body:
                    if exact_title and p_item_body_support(text_result):
                        self.matches = text_result.ids
                        if requires_unique_body:
                            self.last_source_row_uncertain = False
                        self.effect_disambiguated = True
                elif text_result.status == "unique":
                    self.matches = text_result.ids
                    if requires_unique_body:
                        self.last_source_row_uncertain = False
                elif not requires_unique_body:
                    self.matches = self.raw_matches
                if not self.require_body:
                    if text_result.status != "unique" and len(self.matches) == 1:
                        self.matches = ()
                    self.effect_disambiguated = text_result.status == "unique" and (
                        len(self.raw_matches) != 1 or text_result.ids != self.raw_matches
                    )
        except ArenaSessionInvalid:
            raise
        except Exception as error:
            self.terminal_error = error
            self.last_error = str(error)
            self.raw_matches = ()
            self.matches = ()
            self.effect_disambiguated = False
            self.image = None
            self.current_title_signature = ()
            self.last_source_row_uncertain = False
        return _FrameStep.DETAIL
