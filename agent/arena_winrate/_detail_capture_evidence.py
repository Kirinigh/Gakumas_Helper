"""Capture-bound OCR observations and title-anchor cache coordination.

The port is the sole owner of cache dictionaries. Calls retain the backend's
dynamic hooks, so replacing a hook or a cache view remains visible immediately.
"""

from __future__ import annotations

import re
from typing import Any, Protocol, NamedTuple
from collections import Counter
from collections.abc import Callable, Sequence

from agent.live_decision.simd_ocr import ocr_deadline_expired
from agent.live_decision.ocr_nodes import OcrRows, read_ocr_node

from .catalog import ArenaCatalogError
from ._reader_errors import ArenaReaderError, ArenaSessionInvalid
from ._reader_visual import _text, check_game_session


class _FullFrameOcrEvidence(NamedTuple):
    """One immutable OCR observation bound to one frozen capture object."""

    image: Any
    kind: str
    hit: bool
    filtered_items: tuple[Any, ...]
    all_items: tuple[Any, ...]
    reco_id: int | None = None
    skill_domain: Any = None
    skill_domain_binding: tuple | None = None
    skill_body_repair: Any = None


class _TitleAnchorOcrEvidence(NamedTuple):
    """One title-specific fallback bound to the same frozen capture object."""

    image: Any
    matches: tuple[Any, ...]
    native_items: tuple[Any, ...]


class _TrustedSkillCardTitleRowsEvidence(NamedTuple):
    """One semantic title result bound to one frozen capture object."""

    image: Any
    rows: tuple[str, ...]
    unmatched_rows: tuple[tuple[str, tuple[int, int, int, int]], ...] = ()


class FrameEvidenceState:
    """Member-local frame evidence owned by the backend, never a component.

    Recognition methods retain their existing keys, identity checks, negative
    observations and entry limits. Grouping their dictionaries here only makes
    their shared ownership and member lifetime explicit.
    """

    full_frame_ocr_evidence: dict[int, _FullFrameOcrEvidence]
    title_anchor_ocr_evidence: dict[tuple[int, str], _TitleAnchorOcrEvidence]
    trusted_skill_card_title_rows_cache: dict[
        tuple[int, tuple[int, ...], tuple[int, int, int, int] | None],
        _TrustedSkillCardTitleRowsEvidence,
    ]
    skill_card_recovered_title_frames: dict[tuple[int, int], tuple[Any, str] | tuple[Any, str, tuple]]
    upgrade_title_roi_evidence: dict[tuple, tuple[Any, str | None, int | None]]
    isolated_title_evidence: dict[tuple, tuple[Any, ...]]

    def __init__(self) -> None:
        self.full_frame_ocr_evidence = {}
        self.title_anchor_ocr_evidence = {}
        self.trusted_skill_card_title_rows_cache = {}
        self.skill_card_recovered_title_frames = {}
        self.upgrade_title_roi_evidence = {}
        self.isolated_title_evidence = {}
        self.source_batch = None

    def clear_member_observations(self) -> None:
        """Release captures in the established order, retaining cache views."""
        self.full_frame_ocr_evidence.clear()
        self.title_anchor_ocr_evidence.clear()
        self.trusted_skill_card_title_rows_cache.clear()
        self.skill_card_recovered_title_frames.clear()
        self.upgrade_title_roi_evidence.clear()
        self.isolated_title_evidence.clear()
        self.source_batch = None


def frame_evidence_state(owner: Any) -> FrameEvidenceState:
    """Lazily support legacy backends constructed without ``__init__``."""
    state = getattr(owner, "_frame_evidence_state", None)
    if state is None:
        state = FrameEvidenceState()
        owner._frame_evidence_state = state
    return state


def frame_evidence_field(name: str) -> property:
    """Forward a legacy field to its current dictionary without copying it."""
    if name not in FrameEvidenceState.__annotations__:
        raise ValueError(f"unknown frame evidence state field: {name}")

    def get(owner: Any) -> Any:
        return getattr(frame_evidence_state(owner), name)

    def set_(owner: Any, value: Any) -> None:
        setattr(frame_evidence_state(owner), name, value)

    return property(get, set_)


def read_skill_detail_capture_text(port, image, phase, key, validate):
    """Route a card capture only when its transaction supplies candidate IDs."""
    options = {}
    expired = ocr_deadline_expired()
    if phase == "reread" and expired:
        raise ArenaReaderError("ocr_empty", "skill-card detail OCR deadline expired")
    # An opening iteration admitted before source preparation retains its
    # first native observation even when preparation used the SIMD budget.
    if not expired and callable(getattr(getattr(port, "context", None), "get_node_data", None)):
        confirmed = port._card_detail_open_ids.get(key) if phase == "reread" else None
        ids = (confirmed,) if confirmed is not None else port._skill_detail_visual_ids(key)
        if ids:
            port._check_cancelled()

            def accept(rows):
                port._check_cancelled()
                check_game_session(rows)
                return validate(image, rows, ids)

            options["accept"] = accept
            if phase == "open":
                options["finish_native_on_deadline"] = True
    text = port._with_full_frame_ocr_kind("detail_capture", port._full_ocr_text, image, **options)
    if options:
        port._check_cancelled()
    check_game_session(text)
    return text


class _EvidenceClock(Protocol):
    def perf_counter(self) -> float: ...


class DetailCaptureEvidencePort(Protocol):
    """Only the state views and operations used by this responsibility."""

    def _add_timing(self, name: str, elapsed: float) -> None: ...

    def _cached_full_frame_ocr_evidence(self, image: Any) -> _FullFrameOcrEvidence | None: ...
    def _check_cancelled(self) -> None: ...

    _card_count_frames: dict[int, tuple[Any, Any, Any]]

    _card_source_ocr_counts: dict[int, dict[str, int]]

    _full_frame_ocr_evidence: dict[int, _FullFrameOcrEvidence]

    _full_frame_ocr_kind_hint: str | None

    def _increment(self, name: str) -> None: ...

    def _isolated_skill_card_title_atoms(self, image: Any, title_pattern: str) -> Any: ...

    def _observe_recognition_probe(self, image: Any, items: Any, *, reco_id: Any = None) -> None: ...

    def _ocr_detail(self, image: Any, expected: str, *, roi: tuple[int, int, int, int] | None = None, only_rec: bool = False) -> Any: ...

    def _record_full_frame_ocr_cache_hit(self, evidence: _FullFrameOcrEvidence) -> None: ...

    def _run_recognition(self, *args: Any, **kwargs: Any) -> Any: ...

    _runtime_counts: dict[str, int]

    _runtime_timing_seconds: dict[str, float]

    _title_anchor_ocr_evidence: dict[tuple[int, str], _TitleAnchorOcrEvidence]

    def _trusted_skill_card_title_rows(
        self, image: Any, *, candidate_card_ids: Sequence[int] = (), source_card_box: tuple[int, int, int, int] | None = None
    ) -> tuple[str, ...]: ...

    def _with_full_frame_ocr_kind(self, kind: str, operation: Any, *args: Any, **kwargs: Any) -> Any: ...


class DetailCaptureEvidence:
    def __init__(self, port: DetailCaptureEvidencePort, *, clock: _EvidenceClock, validate_skill_detail=None) -> None:
        self.port = port
        self.clock = clock
        self.validate_skill_detail = validate_skill_detail

    def _stable_skill_card_source_ocr_counts(
        self,
        group_index: int,
    ) -> dict[str, int]:
        cache = getattr(self.port, "_card_source_ocr_counts", None)
        if cache is None:
            cache = {}
            self.port._card_source_ocr_counts = cache
        cached = cache.get(group_index)
        if cached is not None:
            return dict(cached)
        frames = getattr(self.port, "_card_count_frames", {}).get(group_index, ())
        if len(frames) != 3:
            raise ArenaCatalogError(f"group {group_index} has no frozen three-frame OCR source")
        started = self.clock.perf_counter()
        try:
            frame_counts = []
            for frame in frames:
                rows = self.port._with_full_frame_ocr_kind(
                    "skill_card_source", self.port._trusted_skill_card_title_rows, frame,
                )
                # Title selection drops dialog lines. Check the actual full
                # observation even when a previous caller read this frame.
                evidence = self._cached_full_frame_ocr_evidence(frame)
                if evidence is not None:
                    check_game_session(evidence.all_items)
                frame_counts.append(Counter(rows))
        except ArenaSessionInvalid:
            raise
        except Exception as error:
            # Title filtering itself can fail. A complete session notice
            # in the captured raw rows must still stop this transaction.
            evidence = self._cached_full_frame_ocr_evidence(frame)
            if evidence is not None:
                check_game_session(evidence.all_items)
            raise ArenaCatalogError(f"group {group_index} source OCR could not be frozen") from error
        stable = {
            line: max(counts[line] for counts in frame_counts)
            for line in set().union(*(counts.keys() for counts in frame_counts))
            if max(counts[line] for counts in frame_counts) > 0
        }
        cache[group_index] = stable
        self.port._increment("skill_card_source_title_ocr_batches")
        self.port._add_timing(
            "skill_card_source_title_ocr",
            self.clock.perf_counter() - started,
        )
        return dict(stable)

    def _cached_full_frame_ocr_evidence(
        self,
        image: Any,
    ) -> _FullFrameOcrEvidence | None:
        cache = getattr(self.port, "_full_frame_ocr_evidence", None)
        if cache is None:
            return None
        evidence = cache.get(id(image))
        if evidence is None or evidence.image is not image:
            return None
        return evidence

    def _record_full_frame_ocr_cache_hit(
        self,
        evidence: _FullFrameOcrEvidence,
    ) -> None:
        if not hasattr(self.port, "_runtime_counts"):
            return
        self.port._increment("broad_ocr_cache_hits")
        self.port._increment(f"{evidence.kind}_broad_ocr_cache_hits")

    def _with_full_frame_ocr_kind(
        self,
        kind: str,
        operation: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Tag one OCR call without changing the callable's public signature."""

        had_previous = hasattr(self.port, "_full_frame_ocr_kind_hint")
        previous = getattr(self.port, "_full_frame_ocr_kind_hint", None)
        self.port._full_frame_ocr_kind_hint = kind
        try:
            return operation(*args, **kwargs)
        finally:
            if had_previous:
                self.port._full_frame_ocr_kind_hint = previous
            else:
                del self.port._full_frame_ocr_kind_hint

    def _full_frame_ocr_evidence_for(
        self, image: Any, *, accept: Callable[[Sequence[Any]], bool] | None = None,
        finish_native_on_deadline: bool = False,
    ) -> _FullFrameOcrEvidence:
        """Recognize a frozen frame once while keeping fresh frames isolated."""

        cached = self.port._cached_full_frame_ocr_evidence(image)
        if cached is not None:
            self.port._record_full_frame_ocr_cache_hit(cached)
            return cached

        cache = getattr(self.port, "_full_frame_ocr_evidence", None)
        if cache is None:
            cache = {}
            self.port._full_frame_ocr_evidence = cache
        started = self.clock.perf_counter()
        kind = str(getattr(self.port, "_full_frame_ocr_kind_hint", "generic"))
        override = {"recognition": "OCR", "expected": r".+", "order_by": "Vertical"}
        evidence = None

        def recognize():
            return self.port._run_recognition(
                "ArenaReaderOCR", image, pipeline_override={"ArenaReaderOCR": override},
            )

        def native_read():
            nonlocal evidence
            batch = frame_evidence_state(self.port).source_batch if kind == "skill_card_source" and accept is None else None
            detail = batch.read(self.port, image, recognize) if batch is not None else recognize()
            hit = bool(detail and detail.hit)
            filtered = tuple(detail.filtered_results or detail.all_results or ()) if hit else ()
            raw = tuple(detail.all_results or detail.filtered_results or ()) if hit else ()
            evidence = _FullFrameOcrEvidence(image, kind, hit, filtered, raw, getattr(detail, "reco_id", None))
            return OcrRows(raw)

        if accept is None:
            native_read()
        else:
            self.port._check_cancelled()
            rows = read_ocr_node(
                getattr(self.port, "context", None), image, "ArenaReaderOCR", override=override,
                accept=accept, all_results=True, prefer_gpu=True, native_read=native_read,
                finish_native_on_deadline=finish_native_on_deadline,
            ).rows
            self.port._check_cancelled()
            if evidence is None and rows:
                filtered = tuple(row for row in rows if row.score >= 0.3)
                evidence = _FullFrameOcrEvidence(image, kind, True, filtered or rows, rows)
                self.port._increment(f"{kind}_simd_ocr_acceptances")
            if evidence is None:
                evidence = _FullFrameOcrEvidence(image, kind, False, (), ())
        cache[id(image)] = evidence
        self.port._observe_recognition_probe(image, evidence.all_items, reco_id=evidence.reco_id)
        # Retain enough member-local entries for both accepted source groups,
        # their detail confirmations and transformed ROI views without holding
        # captures beyond the member transaction.
        while len(cache) > 64:
            oldest_key = next(iter(cache))
            if oldest_key == id(image):
                break
            cache.pop(oldest_key, None)
        if hasattr(self.port, "_runtime_counts"):
            self.port._increment("broad_ocr_backend_calls")
            self.port._increment(f"{evidence.kind}_broad_ocr_backend_calls")
        if hasattr(self.port, "_runtime_timing_seconds"):
            self.port._add_timing(
                "broad_ocr_backend",
                self.clock.perf_counter() - started,
            )
        return evidence

    def _skill_card_title_anchor_evidence(
        self,
        image: Any,
        title_pattern: str,
    ) -> tuple[list[Any], list[Any]]:
        """Reuse raw boxes from the exact detail frame for title geometry.

        The broad full-frame OCR is the authoritative observation for the
        accepted capture.  A title-specific backend call remains a fail-safe
        fallback only when those raw boxes do not produce one unique anchor;
        this preserves the prior failure semantics for unusual OCR layouts.
        """

        isolated = self.port._isolated_skill_card_title_atoms(image, title_pattern)
        if isolated is not None:
            return isolated
        evidence = self.port._cached_full_frame_ocr_evidence(image)
        if evidence is not None and evidence.hit:
            native_items = list(evidence.all_items)
            matches = [item for item in native_items if re.fullmatch(title_pattern, _text(item).strip()) is not None]
            if len(matches) == 1:
                if hasattr(self.port, "_runtime_counts"):
                    self.port._record_full_frame_ocr_cache_hit(evidence)
                    self.port._increment("skill_card_detail_title_anchor_cache_hits")
                return matches, native_items
        cache = getattr(self.port, "_title_anchor_ocr_evidence", None)
        cache_key = (id(image), title_pattern)
        cached = None if cache is None else cache.get(cache_key)
        if cached is not None and cached.image is image:
            if hasattr(self.port, "_runtime_counts"):
                self.port._increment("skill_card_detail_title_anchor_cache_hits")
            return list(cached.matches), list(cached.native_items)

        if hasattr(self.port, "_runtime_counts"):
            self.port._increment("skill_card_detail_title_anchor_backend_fallbacks")
        from ._reader_io import read_validated_ocr_detail

        def title_view_ready(view):
            if self.validate_skill_detail is None or len(view.filtered_results) != 1:
                return False
            try:
                card_id = self.port.catalog.confirm_clicked_skill_card_by_exact_title(_text(view.filtered_results[0]))
            except ArenaCatalogError:
                return False
            return self.validate_skill_detail(image, view.all_results, (card_id,))

        detail = read_validated_ocr_detail(
            getattr(self.port, "context", None), image, title_pattern,
            accept=title_view_ready, native_read=lambda: self.port._ocr_detail(image, title_pattern),
        )
        matches = [] if not detail or not detail.hit else list(detail.filtered_results or detail.all_results or [])
        native_items = [] if not detail or not detail.hit else list(detail.all_results or detail.filtered_results or [])
        if cache is None:
            cache = {}
            self.port._title_anchor_ocr_evidence = cache
        cache[cache_key] = _TitleAnchorOcrEvidence(
            image,
            tuple(matches),
            tuple(native_items),
        )
        while len(cache) > 16:
            oldest_key = next(iter(cache))
            if oldest_key == cache_key:
                break
            cache.pop(oldest_key, None)
        return matches, native_items
