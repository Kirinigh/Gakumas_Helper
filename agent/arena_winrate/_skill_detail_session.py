"""One skill-detail resolution session; evidence and budgets never cross openings."""

from __future__ import annotations

from enum import Enum, auto
from typing import Any
from collections import deque
from dataclasses import replace

from agent.live_decision.simd_ocr import limit_ocr_deadline, without_vulkan_cold_wait

from .reader import _NATIVE_GENERIC_COST_CANDIDATE, ArenaReaderError, ClickedSkillCard
from ._reader_errors import ArenaSessionInvalid


class _FrameStep(Enum):
    NEXT = auto()
    REPEAT = auto()
    STOP = auto()


from .catalog import _OCR_EFFECT_VIEW_BOUNDARY, ArenaCatalogError, StructuralOmissionFieldConflict, StructuralOmissionFieldUnreadable
from ._detail_identity import build_detail_identity_proof, matches_detail_identity_transaction
from ._reader_evidence import (
    _TitleBoundEffectRoiText,
    _DetailIdentityObservation,
    _SourceBackgroundOcrBudget,
    _effect_roi_observation_count,
)
from ._card_detail_state import card_detail_state
from ._detail_effect_layout import TierConflict, GrowthObservation, SplitTierConflict

_POSITIVE_CROP_OCR_SECONDS = 0.20
_POSITIVE_CROP_MINIMUM_REMAINING_SECONDS = 0.60
_GROWTH_DOMAIN = "detail_growth_domain"


class SkillDetailSession:
    def _recovered_full_detail_title_proof(self, full_detail_text):
        """Reuse an established title row without publishing a final result."""
        image = self.backend._card_detail_images.get(self.key)
        if image is None or image is not getattr(self, "detail_image", None):
            return None
        card_id = self.resolved.card_id
        recovered = getattr(self.backend, "_skill_card_recovered_title_frames", {}).get((id(image), card_id))
        if recovered is None or len(recovered) != 3 or recovered[0] is not image:
            return None
        normalize = self.backend.catalog.normalize_skill_card_title_text
        lines = tuple(normalize(line) for line in full_detail_text.splitlines())
        if lines.count(normalize(recovered[1])) != 1:
            return None
        source_box = self.backend._skill_card_source_box(self.key)
        if source_box is None or recovered[2] != self.backend._isolated_skill_card_title_key(image, self.key[0], source_box):
            return None
        current = self.backend._detail_identity_transaction(self.key)
        if (self.transaction_token is None or current.transaction_token != self.transaction_token
                or current.detail_image is not image):
            return None
        observation = self.backend._detail_identity_observation(self.key, self.candidate_ids, self.resolved)
        if observation is None or normalize(observation.title) != normalize(recovered[1]):
            return None
        proof = build_detail_identity_proof(self.resolved, (observation,), self.backend._same_proven_skill_card_title)
        if proof is None:
            return None
        current = self.backend._detail_identity_transaction(self.key)
        if (proof.detail_images[-1] is not self.detail_image
                or current.transaction_token != self.transaction_token
                or not matches_detail_identity_transaction(proof, current)):
            return None
        return proof

    def _consume_effect_roi_full_text(self) -> None:
        """Use only the replacement certified inside this same-frame ROI call."""
        if isinstance(self.roi_text, _TitleBoundEffectRoiText):
            replacement = self.roi_text.recovered_full_text
            if replacement is not None:
                self.text = replacement

    def _resolve_source_background_coverage(self, card_id, error):
        recover = getattr(self.backend, "_recover_source_background_effect_roi", None)
        if (recover is None or self.generic_cost_fallback_policy is None
                or "covered optional-row zero proof" not in str(error)
                or getattr(self, "same_frame_source_background_attempted", False)
                or getattr(self.roi_text, "source_binding", None) is None):
            return False
        self.same_frame_source_background_attempted = True
        confirmation = None

        def accept(recovered):
            nonlocal confirmation
            native_text = recovered.recovered_full_text
            context = (native_text, recovered, _effect_roi_observation_count(recovered))
            combined = self.backend._merge_skill_card_effect_detail_views(card_id, (native_text, recovered))
            try:
                resolved = self.backend._resolve_clicked_card_text(
                    self.candidate_ids, combined,
                    expected_customization_count=self.expected_customization_count,
                    allow_zero_without_badge_count=self.allow_zero_without_badge_count,
                    allow_auxiliary_badge_glyph=False,
                    generic_cost_fallback_policy=self.generic_cost_fallback_policy,
                    allow_generic_cost_fallback=self.auxiliary_badge_glyph_allowed,
                    generic_cost_coverage_context=context, key=self.key,
                )
            except ArenaReaderError as source_error:
                if source_error.code == "skill_card_detail_ambiguous":
                    return False
                raise
            confirmation = (native_text, context, combined, resolved)
            return True

        recovered = recover(
            self.detail_image, card_id, self.roi_text, budget=self.source_background_ocr_budget, accept=accept,
        )
        if recovered is None or confirmation is None:
            return False
        self.roi_text = recovered
        self.text, self.same_frame_effect_roi_context, self.combined_text, self.resolved = confirmation
        return True

    def __init__(
        self,
        backend,
        key,
        candidate_ids,
        *,
        expected_customization_count,
        timeout_seconds,
        allow_zero_without_badge_count,
        target,
        stage_number,
        member_slot,
        clock,
    ):
        self.backend = backend
        self.clock = clock
        self.allow_zero_without_badge_count = allow_zero_without_badge_count
        self.candidate_ids = candidate_ids
        self.expected_customization_count = expected_customization_count
        self.key = key
        self.member_slot = member_slot
        self.stage_number = stage_number
        self.target = target
        self.timeout_seconds = timeout_seconds

    @without_vulkan_cold_wait()
    def run(self) -> ClickedSkillCard:
        """Resolve the accepted overlay text, rereading only while effects settle."""

        diagnostic = getattr(self.backend, "_detail_failure_frames", None)

        if diagnostic is not None:
            diagnostic["position"]["phase"] = "body"

        self.resolution_started = self.clock.perf_counter()

        self.detail_identity_observations: list[_DetailIdentityObservation] = []

        self.opened_image = self.backend._card_detail_images.get(self.key)

        self.opened_capture_time = getattr(self.backend, "_card_detail_capture_started_at", {}).get(self.key)

        self.transaction_token = getattr(self.backend, "_card_transaction_tokens", {}).get(self.key)

        self.source_guard_frames = getattr(self.backend, "_card_source_guard_frames", {}).get(self.key[0])

        self.recent_detail_frames: deque[tuple[float, Any]] = deque(maxlen=2)

        self.deadline = self.clock.monotonic() + self.timeout_seconds

        self.last_contact_released_at = getattr(
            self.backend,
            "_card_detail_last_contact_released_at",
            {},
        ).get(self.key)

        self.frame_capture_started_at = self.opened_capture_time
        self.capture_counters = card_detail_state(self.backend).capture_counter
        self.frame_counter = self.capture_counters.get(self.key)

        self.frame_is_settled = (
            self.last_contact_released_at is not None
            and self.frame_capture_started_at is not None
            and self.frame_capture_started_at >= self.last_contact_released_at + 0.60
        )

        self.text = self.backend._card_detail_texts.get(self.key, "")

        self.last_error = "accepted overlay text was not cached"

        self.confirmation_candidate: ClickedSkillCard | None = None

        self.confirmation_reason: str | None = None

        self.confirmation_started = False

        self.resolution_reads = 0

        self.resolution_conflicts = 0

        self.effect_roi_failures = 0

        self.zero_candidate: ClickedSkillCard | None = None

        self.zero_confirmation_reads = 0

        self.zero_settle_wait_recorded = False

        self.zero_confirmation_extension_applied = False

        self.positive_candidate: ClickedSkillCard | None = None

        self.positive_confirmation_reads = 0

        self.positive_confirmation_extension_applied = False

        self.positive_confirmation_started_at: float | None = None

        self.positive_confirmation_wait_from_capture = False

        self.positive_crop_confirmation = None
        self.growth_observation: GrowthObservation | None = None
        self.growth_recovery: ClickedSkillCard | None = None
        self.exhausted_growth_card_id: int | None = None
        self.growth_wait_credit = 0.0

        self.cost_fallback_candidate: ClickedSkillCard | None = None

        self.cost_fallback_confirmation_reads = 0

        self.cost_fallback_confirmation_extension_applied = False

        self.terminal_error: ArenaReaderError | None = None
        self.tier_conflict: TierConflict | None = None

        self.pending_title_error: ArenaReaderError | None = None

        self.numeric_recovery_started = False

        self.body_recovery_active = False

        self.same_frame_body_recovery_attempted = False

        self.frame_confirmation_reads = (0, 0, 0, 0)

        self.frame_confirmation_counter_names = (
            "skill_card_detail_zero_confirmation_reads",
            "skill_card_detail_zero_confirmations",
            "skill_card_detail_positive_confirmation_reads",
            "skill_card_detail_positive_confirmations",
            "skill_card_cost_fallback_confirmation_reads",
            "skill_card_cost_fallback_confirmations",
        )

        self.frame_confirmation_counts = {name: self.backend._runtime_counts.get(name) for name in self.frame_confirmation_counter_names}

        self.same_frame_effect_roi_attempted = False

        self.same_frame_enhanced_effect_roi_attempted = False

        self.same_frame_source_background_attempted = False
        self.source_background_ocr_budget = _SourceBackgroundOcrBudget()

        self.generic_cost_fallback_policy = (
            None if self.target is None else "assume_unenhanced" if self.target.is_own_team else "assume_enhanced"
        )

        self.same_frame_effect_roi_context: tuple[str, str, int] | None = None

        while True:
            if self.text:
                with limit_ocr_deadline(self.deadline, clock=self.clock.monotonic):
                    step = self._resolve_frame()
                if step is _FrameStep.REPEAT:
                    continue
                if step is _FrameStep.STOP:
                    break
                if step is not _FrameStep.NEXT:
                    return step
            if self.terminal_error is not None:
                break
            conflict = self.tier_conflict
            previous = self.frame_capture_started_at
            with limit_ocr_deadline(self.deadline, clock=self.clock.monotonic):
                read_next_frame = self._read_next_frame()
            if conflict is not None and not (
                read_next_frame and self.text and self.clock.monotonic() < self.deadline
                and self.frame_capture_started_at > previous
                and conflict.same_opening(self.backend, self.key, self.detail_image, self.transaction_token, self.last_contact_released_at)
                and conflict.clears(self.backend, self.detail_image)
            ):
                self.terminal_error = conflict
                break
            if not read_next_frame:
                break
        return self._raise_failure()

    def _resolve_frame(self):
        self.positive_confirmation_wait_from_capture = False
        self.auxiliary_badge_glyph_allowed = self.frame_is_settled
        try:
            if self.positive_crop_confirmation is not None:
                self.resolved, observations, proof = self.positive_crop_confirmation
                self.positive_crop_confirmation = None
                if not matches_detail_identity_transaction(proof, self.backend._detail_identity_transaction(self.key)):
                    raise ArenaReaderError("skill_card_detail_domain_unconfirmed", "positive confirmation opening changed")
                self.resolved_count = sum(self.resolved.customizations.values())
                self._confirm_positive_evidence()
                self.detail_identity_observations.extend(observations)
                self.backend._increment("skill_card_detail_positive_confirmation_crop_acceptances")
                return self._finish_without_count_override(identity_observed=True)
            if self.growth_recovery is not None:
                # Reuse this frame's ordinary cost, count and confirmation
                # checks without re-running OCR or rewriting the source text.
                self.resolved, self.growth_recovery = self.growth_recovery, None
            else:
                step = self._resolve_current_text()
                if step is not _FrameStep.NEXT:
                    return step
            self.conservative_cost_assumption = getattr(
                self.resolved,
                "conservative_cost_assumption",
                None,
            )
            step = self._read_cost_effect_evidence()
            if step is not _FrameStep.NEXT:
                return step
            self.pending_title_error = None
            self.resolved_count = sum(int(value) for value in self.resolved.customizations.values())
            self.conservative_cost_assumption = getattr(
                self.resolved,
                "conservative_cost_assumption",
                None,
            )
            if self.cost_fallback_candidate is not None and self.conservative_cost_assumption is None:
                raise ArenaReaderError(
                    "skill_card_cost_fallback_frame_conflict",
                    "a settled fallback frame was followed by a different non-fallback resolution",
                )
            step = self._confirm_cost_assumption()
            if step is not _FrameStep.NEXT:
                return step
            step = self._confirm_zero_count()
            if step is not _FrameStep.NEXT:
                return step
            self.evidence_customization_count = self.expected_customization_count
            if self.evidence_customization_count is None and self.resolved.resolution_source.endswith("_auxiliary_badge_glyph"):
                self.auxiliary = self.backend._badge_glyph_count_diagnostics.get(self.key, {})
                self.auxiliary_count = self.auxiliary.get("resolved_count")
                if type(self.auxiliary_count) is not int:
                    raise ArenaReaderError(
                        "skill_card_badge_glyph_evidence_missing",
                        "an auxiliary badge-glyph resolution has no cached count",
                    )
                self.evidence_customization_count = self.auxiliary_count
            self.count_mismatch = self.expected_customization_count is not None and self.resolved_count != self.expected_customization_count
            cost_fallback_confirmed = (
                getattr(
                    self.resolved,
                    "conservative_cost_assumption",
                    None,
                )
                is not None
                and self.resolved.resolution_source == "generic_cost_conservative_fallback_confirmed"
            )
            if (
                self.count_mismatch
                and not cost_fallback_confirmed
                and (
                    self.resolved.resolution_source
                    not in {
                        "detail_unique",
                        "detail_card_face_unique",
                    }
                    or self.resolved_count < 1
                )
            ):
                raise ArenaReaderError(
                    "skill_card_detail_count_conflict",
                    "a badge-count mismatch was not resolved by one unique positive detail",
                )

            try:
                self.generic_cost_frame_values = self.backend._certify_card_face_generic_cost(
                    self.key,
                    self.resolved.card_id,
                    self.resolved.customizations,
                )
            except ArenaReaderError as error:
                if error.code != "skill_card_cost_evidence_inconclusive":
                    raise
                # Detail semantics and the bounded auxiliary badge count
                # may already prove a unique group.  An inconclusive
                # optional cost carrier must not preempt those independent
                # paths; any later branch that truly needs cost evidence
                # still fails inside the external-evidence certifier.
                self.backend._increment("skill_card_face_cost_optional_inconclusive")
                self.generic_cost_frame_values = None
                self.generic_cost_evidence_error = str(error)
            else:
                self.generic_cost_evidence_error = None

            step = self._confirm_negative_evidence()
            if step is not _FrameStep.NEXT:
                return step
            step = self._confirm_positive_evidence()
            if step is not _FrameStep.NEXT:
                return step
            if self.count_mismatch and cost_fallback_confirmed:
                assert self.expected_customization_count is not None
                self.backend._record_detail_count_override(
                    self.key,
                    self.expected_customization_count,
                    self.resolved,
                )
            reason = "badge_count_override" if self.count_mismatch and not cost_fallback_confirmed else None
            if reason is None:
                return self._finish_without_count_override()

            self.resolution_reads += 1
            if not self.confirmation_started:
                self.confirmation_started = True
                self.backend._increment("skill_card_detail_semantic_confirmations")
            if self.backend._same_clicked_card_resolution(
                self.confirmation_candidate,
                self.resolved,
            ):
                confirmed = ClickedSkillCard(
                    self.resolved.card_id,
                    dict(self.resolved.customizations),
                    resolution_source=f"{self.resolved.resolution_source}_confirmed",
                    detail_confirmation_reads=self.resolution_reads,
                    detail_evidence_mode=self.resolved.detail_evidence_mode,
                    conservative_cost_assumption=getattr(
                        self.resolved,
                        "conservative_cost_assumption",
                        None,
                    ),
                )
                self.backend._record_detail_semantic_confirmation(
                    self.key,
                    confirmed,
                    reason=reason,
                    resolution_conflicts=self.resolution_conflicts,
                )
                if self.count_mismatch:
                    assert self.expected_customization_count is not None
                    self.backend._record_detail_count_override(
                        self.key,
                        self.expected_customization_count,
                        confirmed,
                    )
                self.backend._record_cost_customization_fallback(
                    self.key,
                    confirmed,
                    target=self.target,
                    stage_number=self.stage_number,
                    member_slot=self.member_slot,
                )
                self.backend._maybe_register_badge_glyph_exemplar(
                    self.key,
                    confirmed,
                    target=self.target,
                    stage_number=self.stage_number,
                    member_slot=self.member_slot,
                )
                return self.finish_resolution(confirmed)
            if self.confirmation_candidate is not None:
                self.resolution_conflicts += 1
                self.backend._increment("skill_card_detail_semantic_conflicts")
            self.confirmation_candidate = self.resolved
            self.confirmation_reason = reason
            self.last_error = self.backend._detail_confirmation_wait_message(
                reason,
                expected_customization_count=self.expected_customization_count,
                resolved_count=self.resolved_count,
            )
        except ArenaReaderError as error:
            self.confirmation_candidate = None
            self.confirmation_reason = None
            self.last_error = str(error)
            if error.code == "skill_card_detail_positive_unconfirmed" and self._awaiting_growth():
                # This frame already passed body repair and communication handling.
                return _FrameStep.NEXT
            self.pending_title_error = (
                error if error.code in {"skill_card_detail_upgrade_mark_missing", "skill_card_detail_title_unresolved"} else None
            )
            if self.pending_title_error is not None:
                # Do not bridge confirmation votes across an uncertain
                # identity. Retry only within the existing deadline;
                # no ROI/body repair or extra budget can turn it valid.
                self.zero_candidate = self.positive_candidate = self.cost_fallback_candidate = None
                self.detail_identity_observations.clear()
            if (
                self.frame_is_settled
                and not self.same_frame_body_recovery_attempted
                and error.code
                in {
                    "skill_card_detail_ambiguous",
                    "skill_card_badge_glyph_domain_invalid",
                    "skill_card_badge_glyph_ambiguous",
                    "skill_card_badge_glyph_exemplar_transition_conflict",
                }
            ):
                self.same_frame_body_recovery_attempted = True
                self.repaired_text = self.backend._recover_failed_skill_card_body_text(self.key)
                if self.repaired_text is not None:
                    # Re-run this frame through the ordinary parser and
                    # validators. A prior vote from its unrepaired text
                    # cannot act as an independent confirmation frame.
                    self.zero_candidate = self.positive_candidate = self.cost_fallback_candidate = None
                    (
                        self.resolution_reads,
                        self.zero_confirmation_reads,
                        self.positive_confirmation_reads,
                        self.cost_fallback_confirmation_reads,
                    ) = self.frame_confirmation_reads
                    for name, previous_count in self.frame_confirmation_counts.items():
                        if previous_count is None:
                            self.backend._runtime_counts.pop(name, None)
                        else:
                            self.backend._runtime_counts[name] = previous_count
                    self.body_recovery_active = True
                    self.text = self.repaired_text
                    self.backend._card_detail_texts[self.key] = self.text
                    if self.same_frame_effect_roi_context is not None:
                        self.same_frame_effect_roi_context = (
                            self.text,
                            self.same_frame_effect_roi_context[1],
                            self.same_frame_effect_roi_context[2],
                        )
                    return _FrameStep.REPEAT
            image_evidence = self.backend._cached_full_frame_ocr_evidence(self.backend._card_detail_images.get(self.key))
            if image_evidence is not None and self.backend._retry_transient_communication_items(image_evidence.filtered_items):
                self.text = ""
                self.zero_candidate = self.positive_candidate = self.cost_fallback_candidate = None
                self.positive_confirmation_wait_from_capture = False
                return _FrameStep.REPEAT
            if self.exhausted_growth_card_id is not None and error.code == "skill_card_detail_ambiguous":
                self.growth_recovery = self._recover_missing_growth(self.exhausted_growth_card_id)
                self.exhausted_growth_card_id = None
                if self.growth_recovery is not None:
                    return _FrameStep.REPEAT
            if (isinstance(error, TierConflict) and self.tier_conflict is None and self.frame_is_settled
                    and error.dispute.card_id in self.candidate_ids and self.clock.monotonic() + 0.08 < self.deadline
                    and error.same_opening(self.backend, self.key, error.images[0], self.transaction_token, self.last_contact_released_at)):
                # Two views of this image cannot settle a disagreement. Discard
                # the whole observation and every vote before it. Use only the
                # existing capture path, deadline and confirmation requirements.
                self.tier_conflict = error
                self.text = ""
                self.zero_candidate = self.positive_candidate = self.cost_fallback_candidate = None
                self.positive_crop_confirmation = None
                self.positive_confirmation_wait_from_capture = False
                self.detail_identity_observations.clear()
                self.backend._increment("skill_card_detail_tier_refreshes")
                return _FrameStep.NEXT
            if error.code in {
                "skill_card_detail_id_changed",
                "skill_card_cost_fallback_changed",
                "skill_card_cost_fallback_contract_invalid",
                "skill_card_cost_fallback_frame_conflict",
                "skill_card_cost_fallback_location_missing",
                "skill_card_cost_fallback_roi_conflict",
                "skill_card_detail_effect_view_conflict",
                "skill_card_detail_structural_field_conflict",
            }:
                self.terminal_error = error
                return _FrameStep.STOP
            if error.code == "skill_card_detail_positive_evidence_missing":
                if self.effect_roi_failures < 1:
                    # The title can become readable before the effect rows
                    # finish animating. Retry the complete evidence pair on
                    # one fresh frame; never join full/ROI text across frames.
                    self.effect_roi_failures += 1
                    self.backend._increment("skill_card_detail_effect_roi_retries")
                else:
                    self.terminal_error = error
                    return _FrameStep.STOP
        return _FrameStep.NEXT

    def _awaiting_growth(self) -> bool:
        return (self.growth_observation is not None and self.positive_candidate is not None
                and self.positive_candidate.resolution_source == _GROWTH_DOMAIN)

    def _read_next_frame(self):
        self.exhausted_growth_card_id = None
        wait_seconds = 0.08
        clean_positive = self.positive_confirmation_wait_from_capture
        if clean_positive and self.frame_capture_started_at is not None:
            # Count the first positive frame's capture/OCR processing
            # toward the existing 80 ms interval. The next vote
            # still needs a new capture and OCR; settle/recovery waits stay fixed.
            if self.frame_counter is not None:
                wait_seconds = max(0.0, self.frame_counter + 0.08 - self.clock.perf_counter())
            elif self.transaction_token is None:
                # Legacy observations have only a monotonic timestamp.
                wait_seconds = max(0.0, self.frame_capture_started_at + 0.08 - self.clock.monotonic())
        # One-shot permission: a failed capture/OCR must use the ordinary wait.
        self.positive_confirmation_wait_from_capture = False
        # A failed inferred vote must not squeeze an extra read into the
        # original retry window. Restore the credited interval once on retry.
        if self.growth_wait_credit:
            wait_seconds += self.growth_wait_credit
            self.growth_wait_credit = 0.0
        if self._awaiting_growth():
            if clean_positive:
                self.growth_wait_credit = max(0.0, 0.08 - wait_seconds)
                clean_positive = False  # Never use a confirmation crop for a missing amount.
            else:
                # The immediately following frame failed. No later frame
                # may bridge that gap, even if the opening appears to match.
                self.positive_candidate = None
        if self.clock.monotonic() + wait_seconds >= self.deadline:
            return False
        self.backend._sleep(wait_seconds)
        if self.clock.monotonic() >= self.deadline:
            return False
        self.backend._increment("skill_card_detail_ocr_rereads")
        try:
            previous_capture_started_at = self.frame_capture_started_at
            detail_capture_started_at = self.clock.monotonic()
            capture_counter = self.clock.perf_counter()
            if previous_capture_started_at is not None:
                self.backend._record_duration_sample(
                    "skill_card_detail_capture_start_span",
                    capture_counter - self.frame_counter if self.frame_counter is not None
                    else detail_capture_started_at - previous_capture_started_at,
                )
            self.detail_image = self.backend._capture()
            if self.clock.monotonic() >= self.deadline:
                raise ArenaReaderError("ocr_empty", "skill-card detail OCR deadline expired")
            cropped = None
            options = {}
            if clean_positive:
                try:
                    if self.positive_candidate is not None and self.positive_candidate.resolution_source == "detail_card_face_unique":
                        check = self._cost_confirmation_check(detail_capture_started_at)
                        if check is not None:
                            options["cost_check"] = check
                    else:
                        cropped = self._try_positive_confirmation_crop(detail_capture_started_at)
                except ArenaSessionInvalid:
                    raise
                except (ArenaCatalogError, ArenaReaderError):
                    # An optional proof may be inconclusive. Keep the newly
                    # captured frame for the established full observation.
                    pass
            if cropped is None:
                self.text = self.backend._skill_card_detail_ocr_text(self.detail_image, phase="reread", key=self.key, **options)
            else:
                self.text, self.positive_crop_confirmation = cropped
        except ArenaSessionInvalid:
            raise
        except ArenaReaderError as error:
            self.text = ""
            self.last_error = str(error)
        else:
            self.backend._card_detail_texts[self.key] = self.text
            self.backend._card_detail_images[self.key] = self.detail_image
            self.recent_detail_frames.append((detail_capture_started_at, self.detail_image))
            capture_times = getattr(
                self.backend,
                "_card_detail_capture_started_at",
                None,
            )
            if capture_times is None:
                capture_times = {}
                self.backend._card_detail_capture_started_at = capture_times
            capture_times[self.key] = detail_capture_started_at
            self.frame_capture_started_at = detail_capture_started_at
            self.capture_counters[self.key] = self.frame_counter = capture_counter
            self.frame_is_settled = (
                self.last_contact_released_at is not None and self.frame_capture_started_at >= self.last_contact_released_at + 0.60
            )
            self.same_frame_body_recovery_attempted = False
            self.frame_confirmation_reads = (
                self.resolution_reads,
                self.zero_confirmation_reads,
                self.positive_confirmation_reads,
                self.cost_fallback_confirmation_reads,
            )
            self.frame_confirmation_counts = {name: self.backend._runtime_counts.get(name) for name in self.frame_confirmation_counter_names}
            if self.body_recovery_active and self.frame_is_settled:
                self.same_frame_body_recovery_attempted = True
                self.repaired_text = self.backend._recover_failed_skill_card_body_text(self.key)
                if self.repaired_text is not None:
                    self.text = self.repaired_text
                    self.backend._card_detail_texts[self.key] = self.text
            self.same_frame_effect_roi_attempted = False
            self.same_frame_enhanced_effect_roi_attempted = False
            self.same_frame_source_background_attempted = False
            self.same_frame_effect_roi_context = None
        return True

    def _cost_confirmation_check(self, capture_started_at):
        """Allow only a clean second read, using the cost certified on this contact."""
        expected = self.positive_candidate
        values = getattr(self, "generic_cost_frame_values", None)
        if (self.transaction_token is None or self.positive_confirmation_reads != 1
                or expected.detail_evidence_mode != "positive_unique" or expected.conservative_cost_assumption is not None
                or not isinstance(values, tuple) or len(values) != 3
                or not all(type(v) is int and v == values[0] for v in values)
                or self.deadline - self.clock.monotonic() < _POSITIVE_CROP_MINIMUM_REMAINING_SECONDS):
            return None
        import numpy as np

        previous = self.backend._card_detail_images.get(self.key)
        if (self.backend._card_detail_open_ids.get(self.key) != expected.card_id
                or previous is not self.opened_image or not isinstance(previous, np.ndarray)
                or not isinstance(self.detail_image, np.ndarray) or previous.shape != self.detail_image.shape
                or previous.dtype != self.detail_image.dtype or np.shares_memory(previous, self.detail_image)):
            return None
        evidence = self.backend._cached_full_frame_ocr_evidence(previous)
        if (evidence is None or evidence.image is not previous or evidence.kind != "detail_capture"
                or not evidence.hit or not evidence.all_items):
            return None
        before = self.backend._detail_identity_observation(self.key, self.candidate_ids, expected)
        if (before is None or before.detail_image is not previous or before.transaction_token != self.transaction_token
                or before.source_guard_frames is not self.source_guard_frames or before.capture_started_at != self.opened_capture_time
                or before.customizations != tuple(sorted(expected.customizations.items()))
                or before.evidence_mode != expected.detail_evidence_mode
                or before.capture_started_at >= capture_started_at):
            return None
        proof = build_detail_identity_proof(expected, (before,), self.backend._same_proven_skill_card_title)
        if proof is None or not matches_detail_identity_transaction(proof, self.backend._detail_identity_transaction(self.key)):
            return None

        def check(card_id, title, body, full):
            catalog = self.backend.catalog
            return (
                card_id == expected.card_id == self.backend._card_detail_open_ids.get(self.key)
                and catalog.confirm_clicked_skill_card_by_exact_title(title) == card_id
                and catalog.confirm_clicked_skill_card_by_exact_title(before.title) == card_id
                and catalog.has_complete_cost_bound_view(card_id, body, full, values, expected.customizations)
                and matches_detail_identity_transaction(proof, self.backend._detail_identity_transaction(self.key))
            )

        return check

    def _try_positive_confirmation_crop(self, capture_started_at):
        if self.tier_conflict is not None:
            # A limited crop cannot establish that a disputed location cleared.
            return None
        expected = self.positive_candidate
        read_crop = getattr(self.backend, "_read_positive_confirmation_crop", None)
        previous = self.backend._card_detail_images.get(self.key)
        now = self.clock.monotonic()
        if (read_crop is None or previous is None or expected is None
                or expected.resolution_source != "detail_unconstrained"
                or self.deadline - now < _POSITIVE_CROP_MINIMUM_REMAINING_SECONDS):
            return None
        evidence = self.backend._cached_full_frame_ocr_evidence(previous)
        if evidence is None or evidence.kind != "detail_capture" or not evidence.hit:
            return None
        before = self.backend._detail_identity_observation(self.key, self.candidate_ids, expected)
        if (before is None or before.detail_image is not previous
                or before.transaction_token != self.transaction_token):
            return None
        titles_match = self.backend._same_proven_skill_card_title
        first_proof = build_detail_identity_proof(expected, (before,), titles_match)
        if first_proof is None or not matches_detail_identity_transaction(first_proof, self.backend._detail_identity_transaction(self.key)):
            return None
        # Preserve the existing full-frame fallback reserve if the helper
        # stalls or the cropped observation does not complete the proof.
        with limit_ocr_deadline(now + _POSITIVE_CROP_OCR_SECONDS, clock=self.clock.monotonic):
            cropped = read_crop(previous, self.detail_image, expected)
        if cropped is None or not matches_detail_identity_transaction(first_proof, self.backend._detail_identity_transaction(self.key)):
            return None
        text, title, resolved = cropped
        after = before._replace(title=title, detail_image=self.detail_image, capture_started_at=capture_started_at)
        proof = build_detail_identity_proof(resolved, (before, after), titles_match)
        if proof is None:
            return None
        return text, (resolved, (before, after), proof)

    def _raise_failure(self):
        self.backend._record_duration_sample(
            "skill_card_detail_failed_resolution_phase",
            self.clock.perf_counter() - self.resolution_started,
        )
        self.backend._increment("skill_card_detail_failed_resolutions")
        if self.terminal_error is not None:
            # The detail transaction owns this terminal decision. Propagate it
            # through both direct and badge paths without renewing the budget.
            self.terminal_error.retry_whole_read = False
            raise self.terminal_error
        if self.tier_conflict is not None:
            raise self.tier_conflict
        if self.pending_title_error is not None:
            self.pending_title_error.retry_whole_read = False
            raise self.pending_title_error
        if self.backend._skill_card_detail_disappeared(
            self.key,
            self.opened_image,
            self.opened_capture_time,
            self.transaction_token,
            self.source_guard_frames,
            tuple(self.recent_detail_frames),
        ):
            self.backend._increment("skill_card_detail_disappeared_before_confirmation")
            raise ArenaReaderError(
                "skill_card_detail_disappeared",
                f"group {self.key[0]}/slot {self.key[1]}: the accepted detail disappeared "
                "before confirmation; the last two captured frames match the "
                "frozen member page; no extra observation was taken; "
                f"original_error={self.last_error}",
            )
        raise ArenaReaderError(
            "skill_card_detail_ambiguous",
            "card detail did not become uniquely resolvable within the bounded settle window: "
            f"{self.last_error}; pending_confirmation={self.confirmation_reason!r}; "
            f"OCR={self.text[:400]!r}",
        )

    def _finish_without_count_override(self, *, identity_observed: bool = False):
        self.backend._record_cost_customization_fallback(
            self.key, self.resolved, target=self.target, stage_number=self.stage_number, member_slot=self.member_slot,
        )
        self.backend._maybe_register_badge_glyph_exemplar(
            self.key, self.resolved, target=self.target, stage_number=self.stage_number, member_slot=self.member_slot,
        )
        return self.finish_resolution(self.resolved, identity_observed=identity_observed)

    def finish_resolution(self, value: ClickedSkillCard, *, identity_observed: bool = False) -> ClickedSkillCard:
        # Exact title proves only the business ID.  Reuse the already
        # accepted detail frame for every customization evidence mode;
        # never add a click, capture, or reread solely to create this proof.
        if not identity_observed:
            identity_observation = self.backend._detail_identity_observation(
                self.key, self.candidate_ids, value,
            )
            if identity_observation is not None:
                self.detail_identity_observations.append(identity_observation)
                del self.detail_identity_observations[:-2]
        self.backend._record_detail_identity_proof(
            self.key,
            value,
            self.detail_identity_observations,
        )
        self.backend._record_duration_sample(
            "skill_card_detail_resolution_phase",
            self.clock.perf_counter() - self.resolution_started,
        )
        return value

    @staticmethod
    def _empty_effect_roi(error):
        return error.code in {"ocr_empty", "skill_card_detail_effect_roi_empty"}

    def _read_enhanced_effect_roi(self, card_id):
        if (
            not self.frame_is_settled
            or self.same_frame_enhanced_effect_roi_attempted
            or self.clock.monotonic() >= self.deadline
        ):
            return None
        self.same_frame_enhanced_effect_roi_attempted = True
        try:
            text = self.backend._skill_card_title_anchored_enhanced_effect_roi_text(self.detail_image, card_id)
        except ArenaReaderError as error:
            if not self._empty_effect_roi(error):
                raise
        else:
            if text.strip():
                return text
        self.backend._increment("skill_card_detail_enhanced_effect_roi_empty")
        return None

    def _read_ordinary_effect_roi(self, card_id, *, allow_enhanced_when_empty):
        if self.clock.monotonic() >= self.deadline:
            raise ArenaReaderError(
                "skill_card_detail_effect_roi_empty", "no time remained for a title-bound effect reread",
            )
        try:
            text = self.backend._skill_card_title_anchored_effect_roi_text(self.detail_image, card_id)
            if not text.strip():
                raise ArenaReaderError(
                    "skill_card_detail_effect_roi_empty", "ordinary title-bound effect reread returned no observation",
                )
        except ArenaReaderError as error:
            if not allow_enhanced_when_empty or not self._empty_effect_roi(error):
                raise
            # The enhanced crop alone cannot reconcile a disputed raw operand.
            # Recheck the original frame's validator before using that crop.
            validate_native = getattr(self.text, "validate", None)
            if validate_native is not None:
                validate_native(card_id, self.key)
            text = self._read_enhanced_effect_roi(card_id)
            if text is None:
                raise
            return text, True
        return text, False

    def _separate_source_caption(self) -> bool:
        """Try a column boundary only after a full native detail failed to resolve."""
        if (type(self.text) is not str or "固定\n元気+" not in self.text
                or self.expected_customization_count is not None or self.cost_fallback_candidate is not None
                or type(self.transaction_token) is not int or self.clock.monotonic() >= self.deadline):
            return False
        import re

        from ._reader_visual import _box, _text
        from ._skill_card_effect_recovery import separate_source_caption

        reader, key = self.backend, self.key
        image = reader._card_detail_images.get(key)
        card_id = getattr(reader, "_card_detail_open_ids", {}).get(key)
        sources = getattr(reader, "_card_detail_source_frames", {}).get(key)
        if (image is None or type(card_id) is not int or not isinstance(sources, tuple)
                or len(sources) != 3 or card_id not in self.candidate_ids):
            return False

        def current():
            page = getattr(reader, "_card_page_source_frames", {}).get(key[0], ())
            return (reader._card_detail_images.get(key) is image and reader._card_detail_texts.get(key) is self.text
                    and reader._card_detail_open_ids.get(key) == card_id
                    and reader._card_transaction_tokens.get(key) == self.transaction_token
                    and reader._card_detail_source_frames.get(key) is sources and len(page) == 3
                    and all(a is b for a, b in zip(sources, page, strict=True)))

        if not current():
            return False
        evidence = reader._cached_full_frame_ocr_evidence(image)
        if (evidence is None or evidence.image is not image or evidence.kind != "detail_capture"
                or not evidence.hit or type(evidence.reco_id) is not int or evidence.reco_id <= 0
                or "\n".join(_text(row) for row in evidence.all_items) != self.text):
            return False
        diagnostic = getattr(reader, "_card_face_cost_diagnostics", {}).get(key, {})
        values = diagnostic.get("frame_values")
        catalog = reader.catalog
        if (diagnostic.get("card_id") != card_id or not isinstance(values, list) or len(values) != 3
                or any(type(value) is not int or value != values[0] for value in values)
                or not isinstance(diagnostic.get("hypotheses"), list) or values[0] not in diagnostic["hypotheses"]
                or tuple(diagnostic["hypotheses"]) != tuple(catalog.generic_cost_hypotheses(card_id))):
            return False
        values = tuple(values)
        reader._check_cancelled()
        try:
            pattern = catalog.skill_card_title_anchor_pattern(card_id)
            atoms = tuple((_text(row), _box(row)) for row in evidence.all_items)
            titles = [(t, box) for t, box in atoms if re.fullmatch(pattern, t)]
            if len(titles) != 1 or catalog.confirm_clicked_skill_card_by_exact_title(titles[0][0]) != card_id:
                return False
            title = titles[0][1]
            roi = reader._title_anchored_effect_roi(image.shape[1], image.shape[0], title)
            text = separate_source_caption(atoms, title, roi, image, sources)
            if text is None:
                return False
            # A scoped reading is a cross-check of the very same observation.
            # Neither reading can elect an optional absence or cast a new vote.
            scoped = reader._native_skill_card_omission_text(image, card_id, preserve_body_boundaries=True)
            pair = catalog.resolve_generic_cost_ambiguity(card_id, text, observed_badge_count=None)
            if (pair.uses_independent_optional_absence or not pair.unenhanced_customizations
                    or pair != catalog.resolve_generic_cost_ambiguity(card_id, scoped, observed_badge_count=None)):
                return False
            local = catalog.resolve_effective_customizations_with_generic_cost_evidence(
                card_id, scoped, generic_cost_frame_values=values,
            )
            if not local or catalog.effective_customization_evidence_mode(
                card_id, scoped, expected_count=sum(local.values()), resolved=local,
            ) != "positive_unique":
                return False
            resolved = reader._resolve_clicked_card_text(
                self.candidate_ids, text, expected_customization_count=None,
                allow_zero_without_badge_count=self.allow_zero_without_badge_count,
                allow_auxiliary_badge_glyph=False, allow_generic_cost_fallback=False, key=key,
            )
        except ArenaCatalogError:
            return False
        except ArenaReaderError as error:
            if error.code not in {"skill_card_detail_ambiguous", "skill_card_detail_positive_evidence_missing"}:
                raise
            return False
        reader._check_cancelled()
        if (resolved.card_id != card_id or resolved.resolution_source != "detail_card_face_unique"
                or resolved.detail_evidence_mode != "positive_unique" or resolved.customizations != local
                or resolved.conservative_cost_assumption is not None or self.clock.monotonic() >= self.deadline
                or not current() or reader._cached_full_frame_ocr_evidence(image) is not evidence):
            return False
        self.resolved = resolved
        self.text = reader._card_detail_texts[key] = text
        reader._increment("skill_card_detail_source_caption_separations")
        return True

    def _same_tier_opening(self, error):
        return error.same_opening(
            self.backend, self.key, self.detail_image, self.transaction_token, self.last_contact_released_at,
        )

    def _resolve_current_text(self):
        try:
            self.resolved = self.backend._resolve_clicked_card_text(
                self.candidate_ids,
                self.text,
                expected_customization_count=self.expected_customization_count,
                allow_zero_without_badge_count=(self.allow_zero_without_badge_count),
                # Full-detail semantics and the title-bound effect
                # panel both get first refusal. The fallible card-
                # face glyph is only a final disambiguator after the
                # same frame has exhausted those two text views.
                allow_auxiliary_badge_glyph=False,
                generic_cost_fallback_policy=(self.generic_cost_fallback_policy),
                allow_generic_cost_fallback=(self.auxiliary_badge_glyph_allowed),
                key=self.key,
            )
        except ArenaReaderError as initial_error:
            if initial_error.code not in {
                "skill_card_detail_ambiguous",
                "skill_card_detail_effect_view_conflict",
                "skill_card_detail_numeric_boundary_unconfirmed",
            }:
                raise
            if initial_error.code != "skill_card_detail_ambiguous" and self.clock.monotonic() >= self.deadline:
                raise
            if initial_error.code == "skill_card_detail_ambiguous" and self._separate_source_caption():
                return _FrameStep.NEXT
            if not self.frame_is_settled:
                self.backend._increment("skill_card_detail_render_incomplete_rereads")
                raise ArenaReaderError(
                    "skill_card_detail_render_incomplete",
                    "the captured detail frame predates the semantic settle boundary and has no unique full-detail result",
                ) from initial_error
            if self.same_frame_effect_roi_attempted:
                raise
            self.same_frame_effect_roi_attempted = True
            self.detail_image = self.backend._card_detail_images.get(self.key)
            if self.detail_image is None:
                raise
            card_id = self.backend._confirm_skill_card_detail_identity(
                self.text,
                self.candidate_ids,
                expected_customization_count=(self.expected_customization_count),
                source_group_index=self.key[0],
                detail_image=self.detail_image,
                source_card_box=self.backend._skill_card_source_box(self.key),
                source_card_slot=self.key[1],
            )
            try:
                self.roi_text, enhanced_without_ordinary = self._read_ordinary_effect_roi(
                    card_id, allow_enhanced_when_empty=initial_error.code == "skill_card_detail_ambiguous",
                )
            except ArenaReaderError as roi_error:
                if initial_error.code == "skill_card_detail_ambiguous" or not self._empty_effect_roi(roi_error):
                    raise
                if not isinstance(initial_error, SplitTierConflict) or not self._same_tier_opening(initial_error):
                    raise initial_error from roi_error
                # Only the complete, positioned pair can use enhancement here.
                # A plain crop, even a readable one, cannot replace raw digits.
                self.roi_text = self._read_enhanced_effect_roi(card_id)
                if not getattr(self.roi_text, "recovered_full_text", None):
                    raise initial_error from roi_error
                enhanced_without_ordinary = True
            if isinstance(initial_error, SplitTierConflict) and not self._same_tier_opening(initial_error):
                raise initial_error
            self._consume_effect_roi_full_text()
            self.same_frame_effect_roi_context = (
                self.text,
                self.roi_text,
                _effect_roi_observation_count(self.roi_text),
            )
            self.combined_text = self.backend._merge_skill_card_effect_detail_views(
                card_id,
                (self.text, self.roi_text),
            )
            try:
                self.resolved = self.backend._resolve_clicked_card_text(
                    self.candidate_ids,
                    self.combined_text,
                    expected_customization_count=(self.expected_customization_count),
                    allow_zero_without_badge_count=(self.allow_zero_without_badge_count),
                    allow_auxiliary_badge_glyph=False,
                    generic_cost_fallback_policy=(self.generic_cost_fallback_policy),
                    allow_generic_cost_fallback=(self.auxiliary_badge_glyph_allowed),
                    generic_cost_coverage_context=(self.same_frame_effect_roi_context),
                    key=self.key,
                )
            except ArenaReaderError as combined_error:
                if combined_error.code != "skill_card_detail_ambiguous":
                    raise
                try:
                    source_recovered = self._resolve_source_background_coverage(card_id, combined_error)
                except ArenaReaderError as source_error:
                    if source_error.code != "skill_card_detail_ambiguous":
                        raise
                    combined_error = source_error
                else:
                    if source_recovered:
                        self.text = self.combined_text
                        self.backend._card_detail_texts[self.key] = self.combined_text
                        self.backend._increment("skill_card_detail_same_frame_effect_roi_recoveries")
                        return _FrameStep.NEXT
                enhanced_resolved: ClickedSkillCard | None = None
                unresolved_error = combined_error
                enhanced_roi_text = self._read_enhanced_effect_roi(card_id)
                if enhanced_roi_text is not None:
                    self.roi_text = _TitleBoundEffectRoiText(
                        self.backend._merge_skill_card_effect_detail_views(
                            card_id,
                            (self.roi_text, enhanced_roi_text),
                        ),
                        _effect_roi_observation_count(self.roi_text) + 1,
                        recovered_full_text=getattr(self.roi_text, "recovered_full_text", None),
                        source_binding=getattr(self.roi_text, "source_binding", None),
                        scoped_native_text=getattr(self.roi_text, "scoped_native_text", ""),
                        scoped_body_text=_OCR_EFFECT_VIEW_BOUNDARY.join(filter(None, (
                            getattr(self.roi_text, "scoped_body_text", ""),
                            getattr(enhanced_roi_text, "scoped_body_text", ""),
                        ))),
                    )
                    self.combined_text = self.backend._merge_skill_card_effect_detail_views(
                        card_id,
                        (self.text, self.roi_text),
                    )
                    self.same_frame_effect_roi_context = (
                        self.text,
                        self.roi_text,
                        _effect_roi_observation_count(self.roi_text),
                    )
                    try:
                        enhanced_resolved = self.backend._resolve_clicked_card_text(
                            self.candidate_ids,
                            self.combined_text,
                            expected_customization_count=(self.expected_customization_count),
                            allow_zero_without_badge_count=(self.allow_zero_without_badge_count),
                            allow_auxiliary_badge_glyph=False,
                            generic_cost_fallback_policy=(self.generic_cost_fallback_policy),
                            allow_generic_cost_fallback=(self.auxiliary_badge_glyph_allowed),
                            generic_cost_coverage_context=(self.same_frame_effect_roi_context),
                            key=self.key,
                        )
                    except ArenaReaderError as enhancement_error:
                        if enhancement_error.code != "skill_card_detail_ambiguous":
                            raise
                        unresolved_error = enhancement_error
                    else:
                        self.backend._increment("skill_card_detail_enhanced_effect_roi_recoveries")
                if enhanced_resolved is not None:
                    self.resolved = enhanced_resolved
                else:
                    if not self.auxiliary_badge_glyph_allowed:
                        raise unresolved_error
                    try:
                        self.resolved = self.backend._resolve_clicked_card_text(
                            self.candidate_ids,
                            self.combined_text,
                            expected_customization_count=(self.expected_customization_count),
                            allow_zero_without_badge_count=(self.allow_zero_without_badge_count),
                            allow_auxiliary_badge_glyph=True,
                            generic_cost_fallback_policy=(self.generic_cost_fallback_policy),
                            allow_generic_cost_fallback=True,
                            generic_cost_coverage_context=(self.same_frame_effect_roi_context),
                            key=self.key,
                        )
                    except ArenaReaderError as exhausted_error:
                        if not self.numeric_recovery_started and exhausted_error.code in {
                            "skill_card_detail_ambiguous",
                            "skill_card_badge_glyph_domain_invalid",
                            "skill_card_badge_glyph_ambiguous",
                        }:
                            self.numeric_recovery_started = True
                            self.backend._increment("skill_card_error_numeric_transactions")
                        recovery = self.backend._recover_failed_skill_card_effect_text(
                            self.key,
                            card_id,
                            exhausted_error,
                            expected_customization_count=(self.expected_customization_count),
                            allow_zero_without_badge_count=(self.allow_zero_without_badge_count),
                        )
                        if recovery is None:
                            if (initial_error.code == exhausted_error.code == "skill_card_detail_ambiguous"
                                    and enhanced_roi_text is not None and not enhanced_without_ordinary):
                                # Cached body repair and communication handling
                                # still get first refusal in _resolve_frame.
                                self.exhausted_growth_card_id = card_id
                            raise
                        self.combined_text, self.resolved = recovery
                        # Recovery admits positive signatures only.
                        # Discard the failed views instead of feeding
                        # them into later coverage/cost certificates.
                        self.same_frame_effect_roi_context = None
            self.text = self.combined_text
            self.backend._card_detail_texts[self.key] = self.combined_text
            if enhanced_without_ordinary:
                self.backend._increment("skill_card_detail_enhanced_effect_roi_recoveries")
            self.backend._increment("skill_card_detail_same_frame_effect_roi_recoveries")
        return _FrameStep.NEXT

    def _growth_frame(self, card_id: int, *, binding=None) -> GrowthObservation | None:
        return GrowthObservation.current(
            self.backend, self.key, self.detail_image, card_id, self.transaction_token,
            self.last_contact_released_at, self.frame_capture_started_at, binding=binding,
        )

    def _recover_missing_growth(self, card_id: int) -> ClickedSkillCard | None:
        """Try scoped evidence once after the normal and cached repairs failed."""
        view = self.roi_text
        if (self.tier_conflict is not None or not self.frame_is_settled or self.clock.monotonic() >= self.deadline
                or (self.expected_customization_count is None and not self.allow_zero_without_badge_count)):
            return None
        # Never borrow a prior ordinary vote, or restart inference after an
        # interrupted pair. The original reader remains free to recover.
        if self.growth_observation is not None or self.positive_candidate is not None:
            if not self._awaiting_growth():
                return None
        if (getattr(self.backend, "_card_face_cost_optional_errors", {}).get(self.key)
                or not isinstance(view, _TitleBoundEffectRoiText) or view.observation_count != 3
                or view.source_binding is None):
            return None
        native_title, _, native = view.scoped_native_text.partition("\n")
        bodies = view.scoped_body_text.split(_OCR_EFFECT_VIEW_BOUNDARY)
        if len(bodies) != 2 or not native or not all(bodies):
            return None
        catalog = self.backend.catalog
        try:
            if native_title.strip() != catalog.skill_card_title(card_id):
                return None
            frame = self._growth_frame(card_id, binding=view.source_binding)
            if frame is None:
                return None
            group = catalog.infer_missing_growth_group(card_id, (native, bodies[0], bodies[1]), self.combined_text)
        except ArenaCatalogError:
            return None
        if (not group or self.clock.monotonic() >= self.deadline
                or (self.expected_customization_count is not None and self.expected_customization_count != sum(group.values()))):
            return None
        candidate = ClickedSkillCard(card_id, group, resolution_source=_GROWTH_DOMAIN, detail_evidence_mode="positive_unique")
        if self.growth_observation is None:
            self.growth_observation = frame
        elif (not frame.confirms(self.growth_observation)
              or not self.backend._same_clicked_card_resolution(self.positive_candidate, candidate)):
            self.positive_candidate = None
            return None
        return candidate

    def _confirm_native_omission(self, *, preserve_body_boundaries=False):
        if self.count_mismatch:
            raise ArenaReaderError(
                "skill_card_detail_count_conflict",
                "a native omission cannot override a known badge count",
            )
        self.detail_image = self.backend._card_detail_images.get(self.key)
        full_detail_text = self.backend._native_skill_card_omission_text(
            self.detail_image, self.resolved.card_id, preserve_body_boundaries=preserve_body_boundaries,
        )
        combined_text = self.backend._merge_skill_card_effect_detail_views(
            self.resolved.card_id, (full_detail_text,),
        )
        try:
            local_resolution = self.backend._resolve_clicked_card_text(
                self.candidate_ids,
                combined_text,
                expected_customization_count=self.expected_customization_count,
                allow_zero_without_badge_count=self.allow_zero_without_badge_count,
                allow_auxiliary_badge_glyph=False,
                key=self.key,
            )
        except ArenaReaderError as error:
            if error.code != "skill_card_detail_ambiguous":
                raise
            raise ArenaReaderError(
                "skill_card_detail_positive_evidence_missing",
                "the accepted native title and body did not resolve one customization group",
            ) from error
        if not self.backend._same_clicked_card_resolution(self.resolved, local_resolution):
            raise ArenaReaderError(
                "skill_card_detail_positive_evidence_missing",
                "native details outside the accepted title range affected the resolution",
            )
        self._certify_negative_evidence(full_detail_text, None, effect_roi_title_bound=False)
        self.text = self.backend._card_detail_texts[self.key] = combined_text

    def _has_structural_omission(self):
        has_omission = getattr(self.backend.catalog, "has_structural_omission", None)
        return has_omission is not None and has_omission(self.resolved.card_id, self.resolved.customizations) is True

    def _inferred_omission_needs_body(self):
        # A unique group at the total inferred from that same group is not
        # independent evidence that the missing rows are deliberate omissions.
        return (
            self.resolved.detail_evidence_mode == "catalog_unique"
            and self.evidence_customization_count != self.resolved_count
            and self._has_structural_omission()
        )

    def _confirm_negative_evidence(self):
        inferred_omission = self._inferred_omission_needs_body()
        if self.resolved.detail_evidence_mode != "negative_dependent" and not inferred_omission:
            return _FrameStep.NEXT

        field_conflict = None
        allow_empty_enhancement = True
        if self.same_frame_effect_roi_context is None and (inferred_omission or self._has_structural_omission()):
            try:
                self._confirm_native_omission(preserve_body_boundaries=inferred_omission)
            except ArenaReaderError as error:
                if error.code not in {
                    "skill_card_detail_effect_view_conflict",
                    "skill_card_detail_numeric_boundary_unconfirmed",
                    "skill_card_detail_structural_field_conflict",
                } and not (inferred_omission and error.code in {
                    "skill_card_detail_positive_evidence_missing",
                    "skill_card_detail_count_conflict",
                }):
                    raise
                if not self.frame_is_settled and error.code != "skill_card_detail_structural_field_conflict":
                    raise ArenaReaderError(
                        "skill_card_detail_render_incomplete",
                        "native omission could not be confirmed before the detail settled",
                    ) from error
                if self.same_frame_effect_roi_attempted or self.clock.monotonic() >= self.deadline:
                    raise
                if error.code == "skill_card_detail_structural_field_conflict":
                    field_conflict = error
                allow_empty_enhancement = error.code not in {
                    "skill_card_detail_effect_view_conflict",
                    "skill_card_detail_numeric_boundary_unconfirmed",
                    "skill_card_detail_structural_field_conflict",
                    "skill_card_detail_count_conflict",
                }
                self.backend._increment("skill_card_detail_native_omission_fallbacks")
            else:
                return _FrameStep.NEXT

        enhanced_without_ordinary = False
        if self.same_frame_effect_roi_context is not None:
            full_detail_text, self.roi_text, _ = self.same_frame_effect_roi_context
            effect_roi_title_bound = True
            self.combined_text = self.backend._merge_skill_card_effect_detail_views(
                self.resolved.card_id,
                (full_detail_text, self.roi_text),
            )
        else:
            self.detail_image = self.backend._card_detail_images.get(self.key)
            if self.detail_image is None:
                raise ArenaReaderError(
                    "skill_card_detail_positive_evidence_missing",
                    "the accepted detail page has no cached image for an "
                    "independent effect-ROI OCR; "
                    f"key={self.key!r}; card_id={self.resolved.card_id}; "
                    f"customizations={dict(self.resolved.customizations)!r}; "
                    f"expected_badge_count={self.evidence_customization_count!r}",
                )
            # A fixed screen column is not a valid coverage
            # boundary: live detail panels shift horizontally,
            # and a fresh frame cannot repair a cropped panel.
            # Every structural-omission pass is therefore bound
            # to the uniquely resolved title, including the
            # first pass. A bounded fresh-frame retry remains
            # only for genuinely incomplete effect animation.
            effect_roi_title_bound = True
            self.same_frame_effect_roi_attempted = True
            try:
                self.roi_text, enhanced_without_ordinary = self._read_ordinary_effect_roi(
                    self.resolved.card_id, allow_enhanced_when_empty=allow_empty_enhancement,
                )
            except ArenaReaderError as error:
                if field_conflict is None or error.code == "skill_card_detail_id_changed":
                    raise
                raise field_conflict from error
            if field_conflict is not None:
                # A new view that omits a complete, contradictory field
                # cannot disprove the original observed value.
                raise field_conflict
            self._consume_effect_roi_full_text()
            full_detail_text = self.text
            self.combined_text = self.backend._merge_skill_card_effect_detail_views(
                self.resolved.card_id,
                (self.text, self.roi_text),
            )
            evidence_views = (full_detail_text, self.roi_text)
            if inferred_omission:
                # Re-resolve against scoped atoms so detached numbers cannot
                # supply positive evidence and bypass the omission check.
                evidence_views = (
                    getattr(self.roi_text, "scoped_native_text", ""),
                    getattr(self.roi_text, "scoped_body_text", ""),
                )
                self.combined_text = self.backend._merge_skill_card_effect_detail_views(
                    self.resolved.card_id, evidence_views,
                )
            coverage_context = (*evidence_views, _effect_roi_observation_count(self.roi_text))
            try:
                self.resolved = self.backend._resolve_clicked_card_text(
                    self.candidate_ids,
                    self.combined_text,
                    expected_customization_count=(self.expected_customization_count),
                    allow_zero_without_badge_count=(self.allow_zero_without_badge_count),
                    allow_auxiliary_badge_glyph=False,
                    generic_cost_fallback_policy=(self.generic_cost_fallback_policy),
                    allow_generic_cost_fallback=(self.auxiliary_badge_glyph_allowed),
                    generic_cost_coverage_context=coverage_context,
                    key=self.key,
                )
            except ArenaReaderError as combined_error:
                if combined_error.code != "skill_card_detail_ambiguous" or not self.auxiliary_badge_glyph_allowed:
                    raise
                self.resolved = self.backend._resolve_clicked_card_text(
                    self.candidate_ids,
                    self.combined_text,
                    expected_customization_count=(self.expected_customization_count),
                    allow_zero_without_badge_count=(self.allow_zero_without_badge_count),
                    allow_auxiliary_badge_glyph=True,
                    generic_cost_fallback_policy=(self.generic_cost_fallback_policy),
                    allow_generic_cost_fallback=True,
                    generic_cost_coverage_context=coverage_context,
                    key=self.key,
                )
        self.resolved_count = sum(int(value) for value in self.resolved.customizations.values())
        self.evidence_customization_count = self.expected_customization_count
        if self.evidence_customization_count is None and self.resolved.resolution_source.endswith("_auxiliary_badge_glyph"):
            self.auxiliary = self.backend._badge_glyph_count_diagnostics.get(self.key, {})
            self.auxiliary_count = self.auxiliary.get("resolved_count")
            if type(self.auxiliary_count) is not int:
                raise ArenaReaderError(
                    "skill_card_badge_glyph_evidence_missing",
                    "an auxiliary badge-glyph reread has no cached count",
                )
            self.evidence_customization_count = self.auxiliary_count
        self.count_mismatch = self.expected_customization_count is not None and self.resolved_count != self.expected_customization_count
        inferred_omission = self._inferred_omission_needs_body()
        if self.resolved.detail_evidence_mode == "negative_dependent" or inferred_omission:
            # The merged ROI text also contains full-screen atoms for conflict
            # checks. Only the separately scoped crop can prove a readable body.
            effect_text = getattr(self.roi_text, "scoped_body_text", "") if inferred_omission else self.roi_text
            self._certify_negative_evidence(
                full_detail_text, effect_text, effect_roi_title_bound=effect_roi_title_bound,
            )
        self.text = self.backend._card_detail_texts[self.key] = self.combined_text
        if enhanced_without_ordinary:
            self.backend._increment("skill_card_detail_enhanced_effect_roi_recoveries")
        return _FrameStep.NEXT

    def _certify_negative_evidence(self, full_detail_text, effect_roi_text, *, effect_roi_title_bound):
        certifier = getattr(self.backend.catalog, "certify_structural_omission_evidence", None)
        certified_mode = None
        certification_error = "catalog has no structural omission certifier"
        if certifier is not None:
            title_proof = self._recovered_full_detail_title_proof(full_detail_text)
            title_proof_kwargs = {} if title_proof is None else {"full_detail_title_proof": title_proof}
            try:
                certified_mode = certifier(
                    self.resolved.card_id,
                    full_detail_text=full_detail_text,
                    effect_roi_text=effect_roi_text,
                    expected_count=(
                        self.resolved_count
                        if self.evidence_customization_count is None
                        else self.evidence_customization_count
                    ),
                    resolved=self.resolved.customizations,
                    generic_cost_frame_values=self.generic_cost_frame_values,
                    effect_roi_title_bound=effect_roi_title_bound,
                    **title_proof_kwargs,
                )
            except StructuralOmissionFieldUnreadable as error:
                if effect_roi_text is None:
                    raise ArenaReaderError("skill_card_detail_numeric_boundary_unconfirmed", str(error)) from error
                certification_error = str(error)
            except StructuralOmissionFieldConflict as error:
                raise ArenaReaderError("skill_card_detail_structural_field_conflict", str(error)) from error
            except ArenaCatalogError as error:
                certification_error = str(error)
        if self.generic_cost_evidence_error is not None:
            certification_error = f"{certification_error}; card_face_cost={self.generic_cost_evidence_error}"
        if certified_mode not in {
            "native_omission_unique",
            "structural_omission_unique",
            "card_face_generic_cost_unique",
            "external_evidence_unique",
        }:
            detail = (
                "native detail did not confirm a UI-defined structural omission"
                if effect_roi_text is None else
                "full-screen and enlarged effect-ROI OCR both lacked positive evidence and "
                "did not certify a UI-defined structural omission or independent card-face cost"
            )
            raise ArenaReaderError(
                "skill_card_detail_positive_evidence_missing",
                f"{detail}; key={self.key!r}; card_id={self.resolved.card_id}; "
                f"customizations={dict(self.resolved.customizations)!r}; "
                f"expected_badge_count={self.evidence_customization_count!r}; "
                f"certification={certification_error}; "
                f"effect_roi={None if effect_roi_text is None else effect_roi_text[:240]!r}",
            )
        self.resolved = ClickedSkillCard(
            self.resolved.card_id,
            dict(self.resolved.customizations),
            resolution_source=self.resolved.resolution_source,
            detail_confirmation_reads=self.resolved.detail_confirmation_reads,
            detail_evidence_mode=certified_mode,
            conservative_cost_assumption=getattr(self.resolved, "conservative_cost_assumption", None),
        )
        if certified_mode == "native_omission_unique":
            self.backend._increment("skill_card_detail_native_omission_certifications")
        else:
            self.backend._increment("skill_card_detail_external_evidence_certifications")
        if certified_mode in {"structural_omission_unique", "external_evidence_unique"}:
            self.backend._increment("skill_card_detail_structural_omission_certifications")

    def _confirm_positive_evidence(self):
        inferred = self.resolved.resolution_source == _GROWTH_DOMAIN
        if not inferred and self._awaiting_growth():
            # A fresh complete reading can confirm the inferred vote, but
            # the pair must never teach the badge classifier a glyph.
            frame = self._growth_frame(self.resolved.card_id)
            if (frame is None or not frame.confirms(self.growth_observation)
                    or not self.backend._same_clicked_card_resolution(self.positive_candidate, self.resolved)):
                self.positive_candidate = None
            elif self.resolved.resolution_source == "detail_unconstrained":
                self.resolved = replace(self.resolved, resolution_source=_GROWTH_DOMAIN)
        if (
            (inferred or (self.allow_zero_without_badge_count and self.expected_customization_count is None))
            and self.resolved_count > 0
            and self.resolved.detail_evidence_mode == "positive_unique"
        ):
            # This branch supplies the badge count as well as the
            # concrete customization IDs.  A single transitional OCR
            # frame must not become self-authenticating positive
            # evidence, so require the same business resolution once
            # more from a fresh frame.  Structural-omission and
            # card-face-cost modes already carry independent channels.
            # This adds no navigation or broad retry.
            same_positive_resolution = self.backend._same_clicked_card_resolution(
                self.positive_candidate,
                self.resolved,
            )
            self.positive_confirmation_reads += 1
            self.backend._increment("skill_card_detail_positive_confirmation_reads")
            if same_positive_resolution:
                self.resolved = ClickedSkillCard(
                    self.resolved.card_id,
                    dict(self.resolved.customizations),
                    resolution_source=(f"{self.resolved.resolution_source}_positive_confirmed"),
                    detail_confirmation_reads=(self.positive_confirmation_reads),
                    detail_evidence_mode=self.resolved.detail_evidence_mode,
                    conservative_cost_assumption=getattr(
                        self.resolved,
                        "conservative_cost_assumption",
                        None,
                    ),
                )
                self.backend._increment("skill_card_detail_positive_confirmations")
                if self.positive_confirmation_started_at is not None:
                    self.backend._record_duration_sample(
                        "skill_card_detail_positive_confirmation_phase",
                        self.clock.perf_counter() - self.positive_confirmation_started_at,
                    )
            else:
                self.positive_confirmation_wait_from_capture = (
                    self.positive_candidate is None
                    and self.conservative_cost_assumption is None
                    and (inferred or (not self.same_frame_effect_roi_attempted
                                      and not self.same_frame_body_recovery_attempted
                                      and not self.body_recovery_active))
                )
                if self.positive_candidate is not None:
                    self.backend._increment("skill_card_detail_positive_confirmation_conflicts")
                self.positive_candidate = self.resolved
                if self.positive_confirmation_started_at is None:
                    self.positive_confirmation_started_at = self.clock.perf_counter()
                if not inferred and not self.positive_confirmation_extension_applied:
                    # This is deadline grace, not a minimum capture interval.
                    self.deadline = max(
                        self.deadline,
                        self.clock.monotonic() + 0.25,
                    )
                    self.positive_confirmation_extension_applied = True
                    self.backend._increment("skill_card_detail_positive_confirmation_extensions")
                raise ArenaReaderError(
                    "skill_card_detail_positive_unconfirmed",
                    "an unconstrained positive detail requires one fresh semantically identical frame",
                )
        return _FrameStep.NEXT

    def _read_cost_effect_evidence(self):
        if self.conservative_cost_assumption is not None and self.same_frame_effect_roi_context is None:
            self.detail_image = self.backend._card_detail_images.get(self.key)
            if self.detail_image is None:
                raise ArenaReaderError(
                    "skill_card_cost_fallback_detail_image_missing",
                    "generic-cost fallback has no accepted detail image",
                )
            allow_empty_enhancement = True
            if self.resolved.detail_evidence_mode == _NATIVE_GENERIC_COST_CANDIDATE:
                native_confirmed, allow_empty_enhancement = self._confirm_native_cost_effects()
                if native_confirmed:
                    return _FrameStep.NEXT
            self.roi_text, enhanced_without_ordinary = self._read_ordinary_effect_roi(
                self.resolved.card_id, allow_enhanced_when_empty=allow_empty_enhancement,
            )
            self._consume_effect_roi_full_text()
            self.same_frame_effect_roi_context = (
                self.text,
                self.roi_text,
                _effect_roi_observation_count(self.roi_text),
            )
            self.combined_text = self.backend._merge_skill_card_effect_detail_views(
                self.resolved.card_id,
                (self.text, self.roi_text),
            )
            combined_resolved = self._resolve_cost_effect_text(
                self.combined_text,
            )
            if not self.backend._same_clicked_card_resolution(
                self.resolved,
                combined_resolved,
            ):
                raise ArenaReaderError(
                    "skill_card_cost_fallback_roi_conflict",
                    "full detail and title-bound effect ROI do not leave the same generic-cost pair",
                )
            self.resolved = combined_resolved
            self.text = self.combined_text
            self.backend._card_detail_texts[self.key] = self.combined_text
            if enhanced_without_ordinary:
                self.backend._increment("skill_card_detail_enhanced_effect_roi_recoveries")
            self.backend._increment("skill_card_cost_fallback_title_bound_roi_confirmations")
        return _FrameStep.NEXT

    def _resolve_cost_effect_text(self, text):
        return self.backend._resolve_clicked_card_text(
            self.candidate_ids,
            text,
            expected_customization_count=self.expected_customization_count,
            allow_zero_without_badge_count=self.allow_zero_without_badge_count,
            allow_auxiliary_badge_glyph=self.auxiliary_badge_glyph_allowed,
            generic_cost_fallback_policy=self.generic_cost_fallback_policy,
            allow_generic_cost_fallback=True,
            generic_cost_coverage_context=self.same_frame_effect_roi_context,
            key=self.key,
        )

    def _confirm_native_cost_effects(self):
        # Recheck the accepted frame's title-bound cached boxes. Whole optional
        # fields need no confirmation crop, but observed fragments still do.
        try:
            native_text = self.backend._native_skill_card_omission_text(
                self.detail_image, self.resolved.card_id, preserve_body_boundaries=True,
            )
            scoped_resolved = self._resolve_cost_effect_text(native_text)
        except ArenaReaderError as error:
            if error.code in {"skill_card_detail_id_changed", "skill_card_detail_domain_unconfirmed"}:
                raise
            return False, error.code not in {
                "skill_card_detail_effect_view_conflict",
                "skill_card_detail_numeric_boundary_unconfirmed",
                "skill_card_detail_structural_field_conflict",
                "skill_card_detail_count_conflict",
            }
        if not self.backend._same_clicked_card_resolution(self.resolved, scoped_resolved):
            return False, False
        self.resolved = replace(scoped_resolved, detail_evidence_mode="conservative_generic_cost_bound")
        self.text = self.backend._card_detail_texts[self.key] = native_text
        self.backend._increment("skill_card_cost_fallback_native_confirmations")
        return True, False

    def _confirm_cost_assumption(self):
        if self.conservative_cost_assumption is not None:
            if any(
                candidate is not None
                for candidate in (
                    self.confirmation_candidate,
                    self.zero_candidate,
                    self.positive_candidate,
                )
            ):
                raise ArenaReaderError(
                    "skill_card_cost_fallback_frame_conflict",
                    "a non-fallback confirmation candidate was followed by a generic-cost fallback resolution",
                )
            self.cost_fallback_confirmation_reads += 1
            self.backend._increment("skill_card_cost_fallback_confirmation_reads")
            if self.backend._same_clicked_card_resolution(
                self.cost_fallback_candidate,
                self.resolved,
            ):
                self.resolved = ClickedSkillCard(
                    self.resolved.card_id,
                    dict(self.resolved.customizations),
                    resolution_source=("generic_cost_conservative_fallback_confirmed"),
                    detail_confirmation_reads=(self.cost_fallback_confirmation_reads),
                    detail_evidence_mode=(self.resolved.detail_evidence_mode),
                    conservative_cost_assumption=dict(self.conservative_cost_assumption),
                )
                self.backend._increment("skill_card_cost_fallback_confirmations")
            else:
                if self.cost_fallback_candidate is not None:
                    self.backend._increment("skill_card_cost_fallback_confirmation_conflicts")
                    raise ArenaReaderError(
                        "skill_card_cost_fallback_frame_conflict",
                        "settled detail frames leave different generic-cost bounds",
                    )
                self.cost_fallback_candidate = self.resolved
                if not self.cost_fallback_confirmation_extension_applied:
                    self.deadline = max(
                        self.deadline,
                        self.clock.monotonic() + 0.45,
                    )
                    self.cost_fallback_confirmation_extension_applied = True
                    self.backend._increment("skill_card_cost_fallback_confirmation_extensions")
                raise ArenaReaderError(
                    "skill_card_cost_fallback_unconfirmed",
                    "generic-cost fallback requires one fresh settled detail frame with the same bounded pair",
                )
        return _FrameStep.NEXT

    def _confirm_zero_count(self):
        if self.allow_zero_without_badge_count and self.resolved_count == 0 and self.conservative_cost_assumption is None:
            # A detail title becomes readable before its effect rows are
            # guaranteed to finish animating.  The prior context-action
            # overhead happened to hide this race; direct point dispatch
            # exposed it as a false zero.  Zero therefore crosses both a
            # minimum render boundary and one fresh, semantically
            # identical detail frame.
            if not self.frame_is_settled:
                if not self.zero_settle_wait_recorded:
                    self.zero_settle_wait_recorded = True
                    self.backend._increment("skill_card_detail_zero_settle_waits")
                raise ArenaReaderError(
                    "skill_card_detail_zero_before_settle",
                    "an unconstrained zero detail arrived before the effect-render settle boundary",
                )
            same_zero_resolution = self.backend._same_clicked_card_resolution(
                self.zero_candidate,
                self.resolved,
            )
            self.zero_confirmation_reads += 1
            self.backend._increment("skill_card_detail_zero_confirmation_reads")
            if same_zero_resolution:
                self.resolved = ClickedSkillCard(
                    self.resolved.card_id,
                    dict(self.resolved.customizations),
                    resolution_source=(f"{self.resolved.resolution_source}_zero_confirmed"),
                    detail_confirmation_reads=self.zero_confirmation_reads,
                    detail_evidence_mode=self.resolved.detail_evidence_mode,
                    conservative_cost_assumption=getattr(
                        self.resolved,
                        "conservative_cost_assumption",
                        None,
                    ),
                )
                self.backend._increment("skill_card_detail_zero_confirmations")
            else:
                if self.zero_candidate is not None:
                    self.backend._increment("skill_card_detail_zero_confirmation_conflicts")
                self.zero_candidate = self.resolved
                if not self.zero_confirmation_extension_applied:
                    # The base deadline covers positive-effect settling.
                    # Once a post-settle zero actually exists, reserve
                    # exactly one additional OCR frame for its required
                    # confirmation instead of widening every detail read.
                    self.deadline = max(self.deadline, self.clock.monotonic() + 0.45)
                    self.zero_confirmation_extension_applied = True
                    self.backend._increment("skill_card_detail_zero_confirmation_extensions")
                raise ArenaReaderError(
                    "skill_card_detail_zero_unconfirmed",
                    "an unconstrained zero detail requires one fresh semantically identical post-settle frame",
                )
        return _FrameStep.NEXT
