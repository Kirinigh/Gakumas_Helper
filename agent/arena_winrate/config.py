"""Validated runtime parameters for the arena win-rate UI mode."""

from __future__ import annotations

from typing import Any, Mapping, Protocol
from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "assets" / "arena-winrate"
DEFAULT_THRESHOLD_PERCENT = 70
DEFAULT_LOWER_THRESHOLD_PERCENT = 20
DEFAULT_SIMULATIONS = 2000
DEFAULT_TIMEOUT_SECONDS = 300
DEFAULT_SEASON_SELECTION = "latest"
DEFAULT_RATING_STRATEGY = "first_qualified"
DEFAULT_ENGINE = "gka"
RIS_ENGINE = "ris"
PT_AFTER_THREE = "pt_after_three"
EXPECTED_PT_STRATEGY = "expected_pt"
RATING_STRATEGIES = (DEFAULT_RATING_STRATEGY, PT_AFTER_THREE, EXPECTED_PT_STRATEGY)
MIN_ARENA_GRADE = 1
MAX_ARENA_GRADE = 7


def _integer(value: object, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    raise ValueError(f"{field} must be an integer")


def _season_selection(value: object) -> str | int:
    if value == DEFAULT_SEASON_SELECTION:
        return DEFAULT_SEASON_SELECTION
    season = _integer(value, field="season")
    if season < 1:
        raise ValueError("season must be 'latest' or a positive integer")
    return season


def _grade_override(value: object) -> int | None:
    if value is None:
        return None
    grade = _integer(value, field="grade_override")
    if not MIN_ARENA_GRADE <= grade <= MAX_ARENA_GRADE:
        raise ValueError(
            f"grade_override must be from {MIN_ARENA_GRADE} to {MAX_ARENA_GRADE}"
        )
    return grade


class ArenaGradeState(Protocol):
    recognized_grade: int | None
    grade_override: int | None
    effective_grade: int | None
    source: str


class ArenaGradeCache(Protocol):
    def get_grade_state(self) -> ArenaGradeState: ...

    def set_grade_override(self, value: int | None) -> ArenaGradeState: ...


def resolve_cached_arena_grade(
    cache_store: ArenaGradeCache,
    grade_override: object,
) -> tuple[int, ArenaGradeState]:
    """Persist the selected override and require one effective cached Grade."""

    normalized_override = _grade_override(grade_override)
    state = cache_store.get_grade_state()
    if state.grade_override != normalized_override:
        state = cache_store.set_grade_override(normalized_override)
    grade = state.effective_grade
    if type(grade) is not int or not MIN_ARENA_GRADE <= grade <= MAX_ARENA_GRADE:
        raise ValueError(
            "cached arena Grade is unrecognized; recalculate the own lineup "
            "or select a Grade override"
        )
    return grade, state


@dataclass(frozen=True)
class ArenaRuntimeConfig:
    season: str | int = DEFAULT_SEASON_SELECTION
    grade_override: int | None = None
    threshold_percent: int | None = DEFAULT_THRESHOLD_PERCENT
    simulations: int = DEFAULT_SIMULATIONS
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    bundle_dir: Path = DEFAULT_BUNDLE_DIR
    lower_threshold_percent: int | None = DEFAULT_LOWER_THRESHOLD_PERCENT
    rating_strategy: str = DEFAULT_RATING_STRATEGY
    engine: str = DEFAULT_ENGINE

    @property
    def threshold(self) -> float | None:
        return None if self.threshold_percent is None else self.threshold_percent / 100

    @property
    def lower_threshold(self) -> float | None:
        return None if self.lower_threshold_percent is None else self.lower_threshold_percent / 100

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ArenaRuntimeConfig":
        engine = value.get("engine", DEFAULT_ENGINE)
        if engine not in (DEFAULT_ENGINE, RIS_ENGINE):
            raise ValueError("竞技场模拟引擎无效")
        season = _season_selection(value.get("season", DEFAULT_SEASON_SELECTION))
        rating_strategy = value.get("rating_strategy", DEFAULT_RATING_STRATEGY)
        # Saved comparison-only settings chose the first qualified opponent.
        if rating_strategy == "shadow":
            rating_strategy = DEFAULT_RATING_STRATEGY
        if rating_strategy not in RATING_STRATEGIES:
            raise ValueError("竞技场积分选敌策略无效")
        grade_override = _grade_override(value.get("grade_override"))
        # Saved profiles may still carry inactive inputs after switching strategies.
        threshold_percent = lower = None
        if rating_strategy != EXPECTED_PT_STRATEGY:
            threshold_percent = _integer(
                value.get("threshold_percent", DEFAULT_THRESHOLD_PERCENT), field="threshold_percent",
            )
            if not 0 <= threshold_percent <= 100:
                raise ValueError("threshold_percent must be from 0 to 100")
            lower = _integer(
                value.get("lower_threshold_percent", DEFAULT_LOWER_THRESHOLD_PERCENT), field="lower_threshold_percent",
            )
            if not 0 <= lower <= threshold_percent:
                raise ValueError("快速选择下限必须在0与胜率门槛之间")
        simulations = _integer(value.get("simulations", DEFAULT_SIMULATIONS), field="simulations")
        timeout_seconds = _integer(
            value.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
            field="timeout_seconds",
        )
        if simulations < 1000:
            raise ValueError("simulations must be at least 1000")
        if timeout_seconds < 1:
            raise ValueError("timeout_seconds must be positive")

        bundle_value = value.get("bundle_path", DEFAULT_BUNDLE_DIR)
        if not isinstance(bundle_value, (str, Path)) or not str(bundle_value).strip():
            raise ValueError("bundle_path must be a non-empty path")
        bundle_dir = Path(bundle_value)
        if not bundle_dir.is_absolute():
            bundle_dir = PROJECT_ROOT / bundle_dir
        return cls(
            engine=engine,
            season=season,
            grade_override=grade_override,
            threshold_percent=threshold_percent,
            simulations=simulations,
            timeout_seconds=timeout_seconds,
            bundle_dir=bundle_dir.resolve(),
            lower_threshold_percent=lower,
            rating_strategy=rating_strategy,
        )
