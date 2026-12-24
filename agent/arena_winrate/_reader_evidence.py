"""Shared immutable OCR evidence types; no controller dependency."""

from typing import Any, NamedTuple
from dataclasses import dataclass

_PItemPanelRow = tuple[
    str,
    tuple[float, float, float, float],
    tuple[tuple[str, tuple[float, float, float, float]], ...],
]


_NormalizedPItemRow = tuple[
    str,
    str,
    tuple[float, float, float, float],
    tuple[tuple[str, str, tuple[float, float, float, float]], ...],
]


class _PItemOcrObservation(NamedTuple):
    """One OCR call, with separate title and size-excluded source evidence."""

    full_text: str
    panel_text: str
    anchors_visible: bool
    panel_rows: tuple[_PItemPanelRow, ...]
    background_rows: tuple[_PItemPanelRow, ...] = ()
    disputed_variant_title: str = ""
    all_items: tuple[Any, ...] = ()


class _DetailIdentityObservation(NamedTuple):
    """One exact-title semantic observation from the active click transaction."""

    transaction_token: int
    transaction_started: float
    source_card_box: tuple[int, int, int, int]
    interaction_box: tuple[int, int, int, int]
    contact_released_at: float
    capture_started_at: float
    detail_image: Any
    source_guard_frames: Any
    restoration_signatures: Any
    identity_frames: Any
    title: str
    card_id: int
    customizations: tuple[tuple[str, int], ...]
    evidence_mode: str


class _DetailIdentityProof(NamedTuple):
    """Exact-title observations bound to one physical click transaction."""

    transaction_token: int
    transaction_started: float
    source_card_box: tuple[int, int, int, int]
    interaction_box: tuple[int, int, int, int]
    contact_released_at: float
    capture_started_at: tuple[float, ...]
    detail_images: tuple[Any, ...]
    source_guard_frames: Any
    restoration_signatures: Any
    identity_frames: Any
    title: str
    card_id: int
    customizations: tuple[tuple[str, int], ...]
    resolution_source: str
    evidence_mode: str
    detail_confirmation_reads: int


class _EffectRoiSourceBinding(NamedTuple):
    """Native text and frozen source objects from one active detail frame."""

    key: tuple[int, int]
    transaction_token: int
    card_id: int
    detail_image: Any
    source_frames: tuple[Any, ...]
    effect_roi: tuple[int, int, int, int]
    native_items: tuple[Any, ...]
    full_text: str


@dataclass
class _SourceBackgroundOcrBudget:
    remaining: int = 2


class _EffectRowText(str):
    """Only completed (card, addition) proofs survive a merge, never partial row counts."""

    confirmed_additions: frozenset[tuple[int, int]]

    def __new__(cls, text: str, additions: frozenset[tuple[int, int]]):
        value = super().__new__(cls, text)
        value.confirmed_additions = additions
        return value


class _TitleBoundEffectRoiText(_EffectRowText):
    """Merged ROI text and the separate scoped body evidence from its crop."""

    observation_count: int
    recovered_full_text: str | None
    scoped_body_text: str
    scoped_native_text: str
    source_binding: _EffectRoiSourceBinding | None

    def __new__(
        cls, value: str, observation_count: int, *, recovered_full_text: str | None = None,
        source_binding: _EffectRoiSourceBinding | None = None,
        scoped_body_text: str = "",
        scoped_native_text: str = "",
    ) -> "_TitleBoundEffectRoiText":
        instance = super().__new__(cls, value, getattr(value, "confirmed_additions", frozenset()))
        instance.observation_count = observation_count
        instance.recovered_full_text = recovered_full_text
        instance.source_binding = source_binding
        instance.scoped_body_text = scoped_body_text
        instance.scoped_native_text = scoped_native_text
        return instance


def _effect_roi_observation_count(value: str) -> int:
    count = getattr(value, "observation_count", 1)
    return count if type(count) is int and count > 0 else 1
