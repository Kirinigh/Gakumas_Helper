"""P-item observations and return guards using the current reader-owned evidence.

Capture/OCR order, page-evidence ownership and deadlines remain here.
Pixel/geometry decisions continue through the existing pure source-evidence
functions; this component neither owns an input budget nor copies frame state.
"""

from __future__ import annotations

from typing import Any, Protocol
from collections.abc import Sequence

from agent.p_item_recognition import PItemReferenceError
from agent.card_selection.model import frame_identifier
from agent.live_decision.simd_ocr import without_vulkan_cold_wait
from agent.live_decision.ocr_nodes import OcrRows, read_ocr_node

from ._reader_io import read_navigation_ocr
from ._reader_errors import ArenaReaderError
from ._reader_visual import _text, check_game_session, p_item_detail_ocr_atoms
from ._arena_page_flow import member_detail_ocr_visible
from ._reader_evidence import _PItemPanelRow, _PItemOcrObservation
from ._p_item_detail_text import PItemSourceTextFrames, normalize, same_source_position
from ._p_item_detail_evidence import complete_p_item_body, resolve_p_item_ocr_body
from ._p_item_source_evidence import p_item_source_frame_evidence, p_item_source_generation_evidence


class PItemObservationClock(Protocol):
    def monotonic(self) -> float: ...
    def perf_counter(self) -> float: ...


class PItemObservationPort(Protocol):
    """Capture/OCR capabilities and the live P-item evidence destinations only."""

    p_item_reader: Any
    _p_item_generation_evidence: dict[str, Any]
    _detail_failure_frames: dict[str, Any] | None
    _last_p_item_restore_anchors: dict[str, Any] | None

    def _capture(self) -> Any: ...
    def _sleep(self, seconds: float) -> None: ...
    def _increment(self, name: str) -> None: ...
    def _add_timing(self, name: str, elapsed: float) -> None: ...
    def _ocr(self, image: Any, expected: str) -> Sequence[Any]: ...
    def _run_recognition(self, entry: str, image: Any, **kwargs: Any) -> Any: ...
    def _observe_recognition_probe(self, image: Any, items: Any, *, reco_id: Any = None) -> None: ...
    def _p_item_detail_panel_rows(
        self,
        image: Any,
        items: Sequence[Any],
        *,
        background_only: bool = False,
    ) -> tuple[_PItemPanelRow, ...]: ...
    def _cached_full_frame_ocr_evidence(self, image: Any) -> Any: ...
    def _p_item_source_frame_matches(
        self,
        source_images: Sequence[Any],
        image: Any,
        boxes: Sequence[tuple[int, int, int, int]],
        member_anchors_visible: bool | None = None,
    ) -> tuple[bool, tuple[float, ...]]: ...


class PItemPageObservation:
    def __init__(self, port: PItemObservationPort, *, clock: PItemObservationClock) -> None:
        self.port = port
        self.clock = clock

    def capture_stable_generation(
        self,
        boxes: Sequence[tuple[int, int, int, int]],
        *,
        initial_image: Any | None = None,
        timeout_seconds: float = 1.5,
        interval_seconds: float = 0.08,
    ) -> tuple[tuple[Any, Any, Any], tuple[float, ...], int]:
        """Wait for three consecutive frames from one P-item render generation."""

        if self.port.p_item_reader is None:
            raise ArenaReaderError(
                "p_item_reader_missing",
                "P-item content stability requires an initialized reader",
            )
        threshold = float(self.port.p_item_reader.content_generation_max_mean_abs_error)
        frames: list[Any] = []
        rejected_windows = 0
        last_errors: tuple[float, ...] = ()
        deadline = self.clock.monotonic() + timeout_seconds
        started = self.clock.perf_counter()
        pending = initial_image
        while self.clock.monotonic() < deadline:
            image = pending if pending is not None else self.port._capture()
            pending = None
            frames.append(image)
            if len(frames) > 3:
                frames.pop(0)
            if len(frames) == 3:
                try:
                    last_errors = tuple(
                        float(value)
                        for value in self.port.p_item_reader.content_generation_errors(
                            frames,
                            boxes,
                        )
                    )
                except (PItemReferenceError, TypeError, ValueError) as error:
                    raise ArenaReaderError(
                        "p_item_content_generation_measurement_failed",
                        "P-item content-generation measurement failed",
                    ) from error
                if len(last_errors) != len(boxes):
                    raise ArenaReaderError(
                        "p_item_content_generation_count_mismatch",
                        f"P-item content-generation measurement returned {len(last_errors)} slots for {len(boxes)} boxes",
                    )
                if all(value <= threshold for value in last_errors):
                    self.port._add_timing(
                        "p_item_content_stable_wait",
                        self.clock.perf_counter() - started,
                    )
                    return (
                        (frames[0], frames[1], frames[2]),
                        last_errors,
                        rejected_windows,
                    )
                rejected_windows += 1
                self.port._increment("p_item_content_generation_resets")
            if interval_seconds > 0:
                self.port._sleep(interval_seconds)
        self.port._add_timing(
            "p_item_content_stable_wait",
            self.clock.perf_counter() - started,
        )
        self.port._p_item_generation_evidence = {
            "frame_ids": [frame_identifier(image) for image in frames],
            "content_stable": False,
            "identity_resolved": False,
            "content_generation_errors": [round(value, 6) for value in last_errors],
            "content_generation_threshold": threshold,
            "content_generation_rejected_windows": rejected_windows,
        }
        raise ArenaReaderError(
            "p_item_content_generation_unstable",
            "P-item slots did not yield three consecutive stable frames within "
            f"{timeout_seconds:.2f}s; threshold={threshold:.6f}; "
            f"last_errors={[round(value, 6) for value in last_errors]!r}",
        )

    @without_vulkan_cold_wait()
    def ocr_observation(
        self, image: Any, *, source_images=(), source_frames=(), plan=None, slot_index=None,
        allow_placeholder_details=False,
    ) -> _PItemOcrObservation:
        """OCR one frame once and retain full text, title geometry and anchors."""

        override = {"recognition": "OCR", "expected": r".+", "order_by": "Vertical"}
        detail = None
        disputed_variant_title = ""
        body_read = None

        def read_native():
            nonlocal detail
            detail = self.port._run_recognition(
                "ArenaReaderOCR", image, pipeline_override={"ArenaReaderOCR": override},
            )
            return OcrRows(tuple(detail.all_results or detail.filtered_results or ()) if detail and detail.hit else ())

        def panel_ready(rows):
            nonlocal disputed_variant_title, body_read
            check_game_session(rows)
            catalog = self.port.catalog
            panel = self.port._p_item_detail_panel_rows(image, rows)
            scope = {"allow_placeholder_details": True} if allow_placeholder_details else {}
            titles = [row for row in panel if catalog.p_item_detail_title_family_ids(row[0], **scope)]
            if len(panel) < 2 or len(titles) != 1:
                return False
            title, box, components = titles[0]
            title_atoms = set(components)
            atoms = [
                atom for atom in p_item_detail_ocr_atoms(image, rows)
                if (atom["text"].strip(), atom["box"]) not in title_atoms
            ]
            title_index = len(atoms)
            atoms.append({"text": title, "box": box})
            # Check body ownership against the already frozen source frames
            # before treating an apparent short reference field as a conflict.
            # The session still owns final title and transaction confirmation.
            result, _ = resolve_p_item_ocr_body(
                catalog.resolve_clicked_p_item_text, atoms,
                image=image, source_images=source_images, title_index=title_index,
                source_frames=source_frames, plan=plan, slot_index=slot_index,
                **scope,
            )
            if result.diagnostics.get("variant_glyph_only"):
                if result.reason == "unconfirmed_variant_glyph":
                    disputed_variant_title = title
                if disputed_variant_title or complete_p_item_body(result):
                    body_read = (rows, atoms[title_index])
                return False
            if (result.reason == "explicit_or_protected_field_conflict"
                    and result.diagnostics.get("layout", {}).get("panel_box")
                    and any(conflict["reason"] == "explicit_reference_field_conflict"
                            and "強" in "".join(conflict["literal_fragments"])
                            for entries in result.diagnostics["conflicts"].values() for conflict in entries)):
                body_read = (rows, atoms[title_index])
            return result.status == "unique" and len(result.ids) == 1

        observed = read_ocr_node(
            getattr(self.port, "context", None), image, "ArenaReaderOCR", override=override,
            accept=panel_ready, all_results=True, prefer_gpu=True, native_read=read_native,
        ).rows
        if not observed and not (detail and detail.hit):
            raise ArenaReaderError("ocr_empty", "full-screen OCR returned no text")
        items = list(observed)
        check_game_session(items)
        if body_read is not None and source_frames and items:
            # A native read of the same header alone cannot erase a complete
            # body or a numeric veto. Any other new atom leaves native evidence
            # authoritative, including a detached '+' or a conflicting value.
            fast_rows, header = body_read
            sources = source_frames if isinstance(source_frames, PItemSourceTextFrames) else PItemSourceTextFrames(source_frames)
            height = header["box"][3]
            new = [atom for atom in p_item_detail_ocr_atoms(image, items)
                   if len(sources.matching_frames(atom, height)) < 2]
            if (len(new) == 1 and normalize(new[0]["text"]) == normalize(header["text"])
                    and same_source_position(new[0], header, height)):
                items = list(fast_rows)
                detail = None
        self.port._observe_recognition_probe(image, items, reco_id=getattr(detail, "reco_id", None))
        full_text = "\n".join(_text(item) for item in items)
        panel_rows = self.port._p_item_detail_panel_rows(image, items)
        background_rows = self.port._p_item_detail_panel_rows(
            image,
            items,
            background_only=True,
        )
        title_text = "\n".join(text for text, _, _ in panel_rows)
        exact_ocr_rows = {_text(item).strip() for item in items}
        member_anchors_visible = "体力" in exact_ocr_rows and "総合力" in exact_ocr_rows
        return _PItemOcrObservation(
            full_text,
            title_text,
            member_anchors_visible,
            panel_rows,
            background_rows,
            disputed_variant_title=disputed_variant_title,
            all_items=tuple(items),
        )

    def assert_source_restored(
        self,
        source_images: Sequence[Any],
        boxes: Sequence[tuple[int, int, int, int]],
        timeout_seconds: float = 8.0,
    ) -> None:
        """Prove a P-item overlay closed before another slot can be clicked."""

        if not boxes:
            raise ArenaReaderError(
                "p_item_source_restore_evidence_missing",
                "P-item detail recovery requires the accepted source-row boxes",
            )
        threshold = self.port.p_item_reader.content_generation_max_mean_abs_error
        # Keep the original two-frame fast path. After four transition/jitter
        # observations, allow one more complete two-frame proof window within
        # the existing deadline; never combine nonconsecutive matches.
        maximum_observations = 6
        deadline = self.clock.monotonic() + timeout_seconds
        consecutive = 0
        last_errors: tuple[float, ...] = ()
        restore_observations: list[dict[str, Any]] = []
        diagnostic = getattr(self.port, "_detail_failure_frames", None)
        if diagnostic is not None:
            diagnostic["p_item_restore"] = restore_observations
            diagnostic["probe_phase"] = "return"
        for observation_index in range(maximum_observations):
            if self.clock.monotonic() >= deadline:
                break
            image = self.port._capture()
            self.port._last_p_item_restore_anchors = None
            matches_source, last_errors = self.port._p_item_source_frame_matches(
                source_images,
                image,
                boxes,
            )
            restore_observations.append(
                {
                    "matches_source": matches_source,
                    "anchors": getattr(self.port, "_last_p_item_restore_anchors", None),
                    "errors": tuple(round(value, 6) for value in last_errors),
                    "consecutive_before": consecutive,
                }
            )
            # An in-flight capture/OCR cannot be preempted here, but its late
            # result must not authorize the next slot after the time budget.
            remaining = deadline - self.clock.monotonic()
            if remaining <= 0:
                break
            if matches_source:
                consecutive += 1
                if consecutive >= 2:
                    return
            else:
                consecutive = 0
            if observation_index + 1 < maximum_observations:
                self.port._sleep(min(0.12, remaining))
        raise ArenaReaderError(
            "p_item_source_restore_unproven",
            "member anchors and two stable source-row generations did not return: "
            f"errors={tuple(round(value, 6) for value in last_errors)!r}; "
            f"threshold={threshold}; observations={restore_observations!r}",
        )

    def assert_source_generation_stable(
        self,
        source_images: Sequence[Any],
        boxes: Sequence[tuple[int, int, int, int]],
    ) -> None:
        if len(source_images) < 2:
            return
        threshold = self.port.p_item_reader.content_generation_max_mean_abs_error
        evidence = p_item_source_generation_evidence(
            source_images,
            boxes,
            threshold=threshold,
        )
        if not evidence.matches:
            raise ArenaReaderError(
                "p_item_source_generation_unstable",
                "P-item frozen source frames changed in an item or detail-panel "
                f"guard region: errors={tuple(round(value, 6) for value in evidence.errors)!r}; "
                f"threshold={threshold}",
            )

    def source_frame_matches(
        self,
        source_images: Sequence[Any],
        image: Any,
        boxes: Sequence[tuple[int, int, int, int]],
        member_anchors_visible: bool | None = None,
    ) -> tuple[bool, tuple[float, ...]]:
        """Prove one frame is the frozen member page, not a visible detail."""

        if not boxes:
            raise ArenaReaderError(
                "p_item_source_restore_evidence_missing",
                "P-item source-page evidence requires the accepted source-row boxes",
            )
        if member_anchors_visible is None:
            # Both labels belong to this same frozen frame. Reuse its full
            # OCR result instead of recognizing the whole image twice.
            items = read_navigation_ocr(
                getattr(self.port, "context", None), self.port._ocr, image, member_detail_ocr_visible,
            )
            exact_rows = {_text(item) for item in items}
            anchors_visible = "体力" in exact_rows and "総合力" in exact_rows
            evidence = self.port._cached_full_frame_ocr_evidence(image)
            self.port._last_p_item_restore_anchors = {
                "visible": anchors_visible,
                "filtered_texts": sorted(exact_rows),
                "ocr_hit": evidence.hit if evidence is not None else None,
                "reco_id": evidence.reco_id if evidence is not None else None,
                "all_texts": [_text(item) for item in evidence.all_items] if evidence is not None else None,
            }
        else:
            anchors_visible = member_anchors_visible
        evidence = p_item_source_frame_evidence(
            source_images,
            image,
            boxes,
            member_anchors_visible=anchors_visible,
            threshold=self.port.p_item_reader.content_generation_max_mean_abs_error,
        )
        if evidence.border_animation_accepted:
            self.port._increment("p_item_source_border_animation_acceptances")
        return evidence.matches, evidence.errors
