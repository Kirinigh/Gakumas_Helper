"""Resolve clicked skill-card details against the version-matched engine data."""

from __future__ import annotations

import re
import json
import itertools
from typing import Any
from decimal import Decimal
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import replace, dataclass
from collections.abc import Mapping, Sequence

if __package__.startswith('agent.'):
    from agent.utils.effect_text import normalize_score_effect_text
else:
    from utils.effect_text import normalize_score_effect_text

from .card_cost import GenericCostReferenceError, majority_generic_cost_value
from ._reader_evidence import _EffectRowText, _DetailIdentityProof
from ._p_item_detail_text import PItemDetailTextIndex, PItemDetailTextResult
from ._p_item_eligibility import ArenaPItemEligibility
from ._skill_card_eligibility import ArenaSkillCardEligibility
from ._skill_card_title_recovery import SkillCardTitleRecoveryIndex


class ArenaCatalogError(ValueError):
    """Raised when clicked detail text cannot resolve one exact engine ID."""


class ConflictingEffectTiers(ArenaCatalogError):
    """The observed text assigns different visible levels to the same effect."""

    def __init__(self, message: str, *, customization_id: int | None = None):
        super().__init__(message)
        self.customization_id = customization_id


class StructuralOmissionFieldConflict(ArenaCatalogError):
    """A rendered field contradicts a proposed UI omission."""


class StructuralOmissionFieldUnreadable(ArenaCatalogError):
    """A rendered structural field needs another observation."""


class PIdolBindingError(ArenaCatalogError):
    """Raised when a member's P-item and intrinsic card cannot share an owner."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class CustomizationObservation:
    name: str
    count: int
    detail_text: str = ""


@dataclass(frozen=True)
class EffectiveCustomizationResolution:
    """One authoritative detail resolution and how the badge count was used."""

    customizations: Mapping[str, int]
    resolved_count: int
    source: str
    observed_badge_count: int
    badge_count_match: bool
    evidence_mode: str = "negative_dependent"


@dataclass(frozen=True)
class GenericCostAmbiguityResolution:
    """The only two exact states left after detail, differing by generic cost."""

    generic_customization_id: int
    unenhanced_customizations: Mapping[str, int]
    enhanced_customizations: Mapping[str, int]
    uses_independent_optional_absence: bool = False


@dataclass(frozen=True)
class CustomizationEvidenceInventoryEntry:
    """One legal catalog state and every evidence carrier it may require.

    The inventory is generated from the fixed engine catalog.  It deliberately
    classifies unsupported detail DSL as ``unsupported_fail_closed`` instead
    of silently treating a missing matcher as negative evidence.
    """

    card_id: int
    expected_count: int
    group: tuple[tuple[str, int], ...]
    carriers: tuple[str, ...]
    unsupported_customization_ids: tuple[int, ...] = ()
    legacy_partial_customization_ids: tuple[int, ...] = ()


_TEXT_NORMALIZATION_REPLACEMENTS = {
    "值": "値",
    "增": "増",
    "查": "査",
    "絕": "絶",
    "％": "%",
    "⁺": "+",
    "＋": "+",
    "﹢": "+",
    "（": "(",
    "）": ")",
    "ァ": "ア",
    "ベ": "べ",
    "！": "!",
    "？": "?",
    "～": "~",
}
_TEXT_TRANSLATION = str.maketrans(_TEXT_NORMALIZATION_REPLACEMENTS)
# The fixed RIS catalog and the authoritative in-game/API titles differ for a
# small, already-frozen set of skill-card names.  The card-gallery training
# pipeline has to apply the same four mappings before joining its official
# rows.  Keep the runtime title resolver on that exact bounded contract as
# well; generic edit-distance or one-glyph insertion recovery would allow an
# unrelated card title to satisfy a detail click.
_SKILL_CARD_RENDERED_TITLE_REPLACEMENTS = {
    "ストレッチ談義": "ストレッチ談議",
    "愛をこめて": "愛を込めて",
    "月明りに包まれて": "月明かりに包まれて",
    "夢と現境界線": "夢と現の境界線",
}
# Title OCR uses either middle dot. RIS 8827b07f and 83184797 also
# disagree on ampersand width. Keep the index, queries and raw anchors
# aligned without changing the alphabet of effects or P-item names.
_TITLE_REPLACEMENTS = {**_TEXT_NORMALIZATION_REPLACEMENTS, "·": "・", "＆": "&"}
_TITLE_TRANSLATION = str.maketrans(_TITLE_REPLACEMENTS)
_anchor_variant_sources: defaultdict[str, list[str]] = defaultdict(list)
for _source_character, _normalized_character in _TITLE_REPLACEMENTS.items():
    _anchor_variant_sources[_normalized_character].append(_source_character)
_TITLE_ANCHOR_PARTS = {
    normalized: rf"(?:{'|'.join(re.escape(char) for char in (normalized, *sources))})"
    for normalized, sources in _anchor_variant_sources.items()
}
_TITLE_ANCHOR_PARTS[" "] = "(?: |　)?"
_OCR_NUMERIC_TOKEN_BOUNDARY = "\u2063"
# Keep separately reconstructed OCR views lexically isolated.  A plain newline
# is removed by ``_normalise_effect_text`` and could otherwise manufacture a
# token from the end of one view and the start of another.
_OCR_EFFECT_VIEW_BOUNDARY = "\u241e"
_ADDED_NUMERIC_EFFECT_LABELS = {
    "goodConditionTurns": ("好調", "ターン"),
    "goodImpressionTurns": ("好印象+", ""),
    "perfectConditionTurns": ("絶好調", "ターン"),
    "concentration": ("集中+", ""),
    "genki": ("元気+", ""),
    "motivation": ("やる気+", ""),
    "fullPowerCharge": ("全力値+", ""),
    "halfCostTurns": ("消費体力減少", "ターン"),
    "turnsRemaining": ("ターン追加+", ""),
    "score": ("スコア+", ""),
}
_NUMERIC_EFFECT_MARKERS = tuple(sorted(
    ("固定元気+", "熱意追加+", *(value[0] for value in _ADDED_NUMERIC_EFFECT_LABELS.values())),
    key=len, reverse=True,
))
_ADDED_NUMERIC_EFFECT_MARKERS = re.compile(
    "|".join(re.escape(prefix) for prefix in _NUMERIC_EFFECT_MARKERS)
)
# Use the same longest-label rule for validation and actual value matching.
# Otherwise 絶好調 also teaches 好調, or 固定元気+ teaches ordinary 元気+.
_NUMERIC_EFFECT_LABELS = tuple(marker.removesuffix("+") for marker in _NUMERIC_EFFECT_MARKERS)
_NUMERIC_EFFECT_LABEL_GUARDS = {
    marker: "".join(
        rf"(?<!{re.escape(longer[:-len(marker)])})"
        for longer in _NUMERIC_EFFECT_LABELS
        if len(longer) > len(marker) and longer.endswith(marker)
    )
    for marker in _NUMERIC_EFFECT_LABELS
    if any(len(longer) > len(marker) and longer.endswith(marker)
           for longer in _NUMERIC_EFFECT_LABELS)
}
_ADDED_NUMERIC_INTEGER = re.compile(r"-?[0-9]+(?!\d|[.,．，。]\d)")
_DIRECT_GROWTH_FIELDS = {
    label: (field, suffix) for field, (label, suffix) in _ADDED_NUMERIC_EFFECT_LABELS.items()
    if field != "turnsRemaining"
}
_DIRECT_GROWTH_ATOM = re.compile(
    "(" + "|".join(map(re.escape, _DIRECT_GROWTH_FIELDS)) + r")([1-9][0-9]*)(ターン)?"
)
_PROPORTIONAL_SCORE_LABELS = ("好印象の", "元気の", "やる気の")
_PROPORTIONAL_SCORE_ATOM = re.compile(
    "(" + "|".join(map(re.escape, _PROPORTIONAL_SCORE_LABELS)) + r")([1-9][0-9]*)%分スコア"
)
_OCR_LINE_BREAK = r"[^\S\r\n]*(?:(?:\r\n|\r|\n)[^\S\r\n]*)+"
_TARGET_GROWTH_VALUE_ATOM_END = re.compile(
    r"(?P<value>(?:コ\s*ア|パ\s*ラ\s*メ\s*ー\s*タ)\s*値\s*増\s*加\s*[+−-]*\s*[0-9]+)"
    rf"{_OCR_LINE_BREAK}"
)
_TARGET_GROWTH_SCOPE_PATTERN = (
    r"(?P<hand>手札(?:にある|の)(?:スキルカードの)?)"
    r"|(?P<held>保留(?:にある|中の|の)(?:スキルカードの)?)"
    r"|(?P<all>(?:すべて|全て)の(?:スキルカードの)?)"
)
_TARGET_GROWTH_SCOPE_ATOM = re.compile(_TARGET_GROWTH_SCOPE_PATTERN)
_TARGET_GROWTH_FIELD = re.compile(
    rf"(?:{_TARGET_GROWTH_SCOPE_PATTERN}"
    r"|(?P<self>自身の|自分の)|(?P<other>の))?"
    r"(?:スコア|パラメータ|複コア|(?<![ァ-ヺ])コア)"
    # A complete value label speaks for itself. A shorter prefix is evidence
    # only at a boundary, never inside 上昇回数, 値減少 or another field.
    r"(?:(?P<value_label>値増加)|(?:値増?)?(?=$|[+・、。()\u2063\u241e]))"
    r"(?P<amount>[+−-]*(?:[0-9]+(?:[.,．，。][0-9]+)?"
    r"(?:[%％倍]|ターン|回|枚|個|以上|以下|未満|[+−/／×xX-][0-9]+)?)?)"
)
_TRAILING_TARGET_GROWTH_SCOPE = re.compile(
    r"\u2063?(?:(?P<hand>手札の)|(?P<held>保留(?:にある|中の|の))|(?P<all>(?:すべて|全て)の))"
    r"(?=$|[・、。\u2063\u241e])"
)


def _target_growth_fields(compact: str) -> tuple[tuple[str | None, str, bool], ...]:
    fields = []
    for field in _TARGET_GROWTH_FIELD.finditer(compact):
        scope = next((name for name in ("hand", "held", "all", "self", "other") if field[name]), None)
        complete_label = field["value_label"] is not None
        if scope == "self" or (scope in (None, "other") and not complete_label):
            continue
        if scope is None and field["amount"]:
            # The detector can order a short target label after its amount.
            # Require immediate adjacency and the end of that field/view.
            suffix = _TRAILING_TARGET_GROWTH_SCOPE.match(compact, field.end())
            if suffix is not None:
                scope = suffix.lastgroup
        fields.append((scope, field["amount"], complete_label))
    return tuple(fields)


def _target_growth_level_matches(
    compact: str, scope: str, count: int, levels: Mapping[int, int], *, allow_unscoped: bool = False,
) -> bool:
    fields = _target_growth_fields(compact)
    if count == 0:
        return not any(owner == scope or (owner is None and allow_unscoped) for owner, _, _ in fields)
    value = levels.get(count)
    return value is not None and any(
        complete_label and (owner == scope or (owner is None and allow_unscoped)) and amount == f"+{value}"
        for owner, amount, complete_label in fields
    )


def _normalise_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    compact = "".join(value.split())
    return compact.translate(_TEXT_TRANSLATION)


def _normalise_skill_card_title_text(value: object) -> str:
    """Normalize only fixed catalog-to-rendered skill-card title aliases."""

    if not isinstance(value, str):
        return ""
    compact = "".join(value.split()).translate(_TITLE_TRANSLATION)
    for source, rendered in _SKILL_CARD_RENDERED_TITLE_REPLACEMENTS.items():
        compact = compact.replace(source, rendered)
    return compact


def _normalise_effect_text(value: object) -> str:
    """Compact skill-card effect OCR without joining independent numeric lines."""

    if not isinstance(value, str):
        return ""
    if isinstance(value, _EffectRowText) and value.confirmed_additions:
        # Normalize the plain string once, preserving the proof separately
        # from the OCR characters (including any downstream label aliases).
        return _EffectRowText(_normalise_effect_text(str(value)), value.confirmed_additions)
    translated = value.translate(_TEXT_TRANSLATION)
    # OCR lines are independent lexical tokens.  Joining every whitespace
    # boundary can turn a valid value followed by an unrelated numeric line
    # (for example ``集中消費1\n2848``) into the false token ``12848``.
    protected = re.sub(
        rf"(?<=\d){_OCR_LINE_BREAK}(?=\d)",
        _OCR_NUMERIC_TOKEN_BOUNDARY,
        translated,
    )
    # Skill detail serializers put each OCR atom on its own line. A complete
    # growth operand ends at that atom's boundary, whatever the next box
    # contains. The label and first value can still wrap across atoms. Any
    # suffix already part of the value atom is left for numeric validation.
    protected = _TARGET_GROWTH_VALUE_ATOM_END.sub(r"\g<value>" + _OCR_NUMERIC_TOKEN_BOUNDARY, protected)
    compact = "".join(protected.split())
    return normalize_score_effect_text(compact)


@dataclass(frozen=True)
class _RepeatedAddition:
    customization_id: int
    token: str
    pattern: re.Pattern[str]
    base_values: frozenset[str]
    required_rows: int


def _numeric_effect_label_pattern(prefix: str) -> str:
    return "".join(
        guard for marker, guard in _NUMERIC_EFFECT_LABEL_GUARDS.items()
        if prefix.startswith(marker)
    ) + re.escape(prefix)


def _contains_exact_integer_token(
    compact: str,
    prefix: str,
    value: int,
    suffix: str = "",
) -> bool:
    """Match a complete effect label and integer, including shared suffixes."""

    return (
        re.search(
            rf"{_numeric_effect_label_pattern(prefix)}{re.escape(str(value))}"
            rf"(?!\d|[.,．，。]\d){re.escape(suffix)}",
            compact,
        )
        is not None
    )


def _exact_title_anchor_branch(value: str) -> str:
    return "".join(_TITLE_ANCHOR_PARTS.get(char) or re.escape(char) for char in value)


def _selected_level_patch(value: object, level: int) -> str:
    """Return one level body, or the whole single-level patch."""

    text = str(value or "")
    if level < 1:
        return ""
    markers = tuple(re.finditer(r"level:([1-9]\d*)\s*\{", text))
    if not markers:
        return text if level == 1 else ""
    marker = next((item for item in markers if int(item.group(1)) == level), None)
    if marker is None:
        return ""
    start = marker.end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index]
    return ""


def _first_integer_increment(value: object, field: str) -> int | None:
    match = re.search(rf"(?<![.A-Za-z]){re.escape(field)}\+=(-?[0-9]+)", str(value or ""))
    return int(match.group(1)) if match else None


# These existing compound carriers have not yet been independently verified
# against complete detail text. Preserve their exact catalog structures while
# preventing a changed/new DSL from borrowing a coincidental integer witness.
# This is a migration boundary, not a grammar for arbitrary compound actions.
_LEGACY_PARTIAL_ADDED_ACTIONS = {
    "at:endOfTurn{score+=5;fixedStamina-=1;limit:4}": ("score", 5),
    "at:turn{score+=5;limit:2}": ("score", 5),
    "motivationMultiplier=1.5;genki+=3": ("genki", 3),
    "@baseat:startOfTurn{if:stamina>=maxStamina*0.5{concentration+=2}}": ("concentration", 2),
    "@baseat:cardUsed[active]{effectCounter+=1};+at:cardUsed[active]"
    "{if:effectCounter%3==2{genki+=12*cardsUsed+2};limit:2}": ("genki", 12),
    "@baseat:motivationIncreased{if:isDirectEffect{motivation+=3};limit:5}": ("motivation", 3),
    "@triggerat:cardUsed{score+=goodImpressionTurns*0.5;goodImpressionTurns+=1}": ("goodImpressionTurns", 1),
    "@baseat:afterCardUsed{if:cardHasEffect(genki){goodImpressionTurns+=2}}": ("goodImpressionTurns", 2),
}


def _added_action_contract(definition: Mapping[str, Any]) -> tuple[str, int, str] | None:
    """Admit complete single additions or explicitly unmigrated structures."""

    if (
        type(definition.get("max")) is not int
        or definition.get("max") != 1
        or any(
            definition.get(key) not in (None, "")
            for key in ("conditions", "cost", "effects", "limit")
        )
        or definition.get("forceInitialHand") not in (None, "", False)
    ):
        return None
    actions = _normalise_text(definition.get("actions"))
    scalar = re.fullmatch(r"([A-Za-z]+)\+=([0-9]+);?", actions)
    if scalar is not None:
        return scalar[1], int(scalar[2]), "literal_addition"
    legacy = _LEGACY_PARTIAL_ADDED_ACTIONS.get(actions.rstrip(";"))
    if legacy is not None:
        return *legacy, "legacy_partial"
    return None


def _added_score_formula_contract(definition: Mapping[str, Any]) -> tuple[str, int] | None:
    """Describe one pure formula addition with an exact integer UI percentage."""

    if (
        type(definition.get("max")) is not int
        or definition["max"] != 1
        or any(definition.get(key) not in (None, "")
               for key in ("conditions", "cost", "effects", "limit"))
        or definition.get("forceInitialHand") not in (None, "", False)
    ):
        return None
    match = re.fullmatch(
        r"score\+=(goodImpressionTurns|motivation|genki)\*([0-9]+)(?:\.([0-9]+))?;?",
        _normalise_text(definition.get("actions")),
    )
    if match is None:
        return None
    fraction = (match[3] or "").rstrip("0")
    if len(fraction) > 2:
        return None
    percent = int(match[2]) * 100 + int((fraction + "00")[:2])
    return (match[1], percent) if percent > 0 else None


def _added_score_formula_is_visible(compact: str, label: str, percent: int) -> bool:
    """Validate each present formula row before using its positive evidence."""

    marker = f"{label}の"
    pattern = re.compile(rf"{re.escape(marker)}([0-9]+)%分スコア")
    visible = False
    for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY):
        if marker not in view:
            continue
        if view.count(marker) != 1 or pattern.findall(view) != [str(percent)]:
            raise ArenaCatalogError("malformed added score formula effect")
        visible = True
    return visible


def _added_target_growth_contract(definition: Mapping[str, Any]) -> tuple[str, tuple[int, ...]] | None:
    if (
        any(definition.get(key) not in (None, "") for key in ("conditions", "cost", "effects", "limit"))
        or definition.get("forceInitialHand") not in (None, "", False)
    ):
        return None
    maximum = int(definition["max"])
    parsed = tuple(
        re.fullmatch(
            r"target:(all|hand|held)\{g\.score\+=([1-9][0-9]*);?\};?",
            _normalise_text(_selected_level_patch(definition.get("actions"), level)),
        )
        for level in range(1, maximum + 1)
    )
    if not all(parsed) or len({match[1] for match in parsed}) != 1 or len({match[2] for match in parsed}) != maximum:
        return None
    return parsed[0][1], tuple(int(match[2]) for match in parsed)


def _all_integer_increments(value: object, field: str) -> tuple[int, ...]:
    return tuple(
        int(match.group(1))
        for match in re.finditer(
            rf"(?<![.A-Za-z]){re.escape(field)}\+=(-?[0-9]+)",
            str(value or ""),
        )
    )


def _all_literal_integer_increments(value: object, field: str) -> tuple[int, ...]:
    """Return only assignments whose complete right-hand side is an integer."""

    compact = _normalise_text(value)
    return tuple(
        int(match.group(1))
        for match in re.finditer(
            rf"(?<![.A-Za-z]){re.escape(field)}\+=(-?[0-9]+)(?=;|}}|$)",
            compact,
        )
    )


def _card_used_scalar_sections(
    actions: object, field: str,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Separate literal initial actions from one terminal card-used trigger.

    Growth on the card changes its initial action, not an action registered
    for a later card use. Keep the existing behavior for other DSL carriers.
    """

    program = _normalise_text(actions)
    match = re.fullmatch(
        r"((?:[A-Za-z]+\+=[1-9][0-9]*;)+)"
        r"at:cardUsed(?:\[(?:active|mental)\])?\{(.*)\};?",
        program,
    )
    if match is None:
        return None
    depth = 0
    for character in match[2]:
        depth += (character == "{") - (character == "}")
        if depth < 0:
            return None
    if depth:
        return None
    initial = _all_literal_integer_increments(match[1], field)
    triggered = _all_literal_integer_increments(match[2], field)
    return (initial, triggered) if initial and triggered else None


def _card_used_detail_section(
    compact: str, *, triggered: bool = False, require_boundary: bool = False,
) -> str:
    """Keep each OCR view's initial and later-use rows in separate scopes.

    Reuse the rendered card-used anchors, including wrapped OCR text. Without
    a boundary a value shared by both actions cannot prove either scope.
    Distinct values retain the existing partial-token behavior. Independent
    views cannot borrow each other's boundary.
    """

    sections: list[str] = []
    for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY):
        marker = re.search(
            r"以降|(?:アクティ[ブプ]|メンタル)?スキルカード使用時",
            view,
        )
        sections.append(
            ("" if require_boundary else view) if marker is None
            else view[marker.start():] if triggered
            else view[:marker.start()]
        )
    return _OCR_EFFECT_VIEW_BOUNDARY.join(sections)


def _initial_scalar_detail_text(
    compact: str, prefix: str, suffix: str,
    sections: tuple[tuple[int, ...], tuple[int, ...]],
    *, require_boundary: bool,
) -> str:
    """Exclude later-use values without hiding a contradictory trigger row."""

    for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY):
        triggered = _card_used_detail_section(view, triggered=True, require_boundary=True)
        for token in re.finditer(
            rf"{_numeric_effect_label_pattern(prefix)}(-?[0-9]+)"
            rf"(?!\d|[.,．，。]\d){re.escape(suffix)}", triggered,
        ):
            if int(token[1]) not in sections[1]:
                raise ArenaCatalogError(
                    f"card-used trigger contains a conflicting {prefix} value: {token[1]}"
                )
    return _card_used_detail_section(compact, require_boundary=require_boundary)


def _stance_triggered_score_growth(definition: Mapping[str, Any]) -> tuple[str, tuple[int, ...]] | None:
    """Identify conditional self-growth separately from the initial score."""
    effects = definition.get("effects")
    levels = tuple(
        re.fullmatch(
            r"at:stanceChanged\{if:(isDirectEffect&isStrength|stance==fullPower)\{"
            r"target:this\{g\.score\+=([1-9][0-9]*);?\};?\};?\};?",
            _normalise_text(_selected_level_patch(effects, level)),
        )
        for level in range(1, int(definition["max"]) + 1)
    )
    if not levels or any(match is None for match in levels) or len({match[1] for match in levels}) != 1:
        return None
    stance = "強気" if levels[0][1] == "isDirectEffect&isStrength" else "全力"
    return stance, tuple(int(match[2]) for match in levels)


def _direct_prestage_target_this_increment(
    value: object,
    field: str,
    level: int,
) -> int | None:
    """Return one positive direct card-growth increment, or fail closed.

    ``scoreTimes`` seeded on the card applies to the first score action.  The
    same token inside ``@grow``, another timing scope, or another target has a
    different meaning and cannot certify that rendered action row.  The fixed
    catalog's direct patches are deliberately required to be exactly one
    ``at:prestage -> target:this -> g.FIELD+=N`` body.
    """

    selected = _normalise_text(_selected_level_patch(value, level))
    match = re.fullmatch(
        rf"at:prestage\{{target:this\{{g\.{re.escape(field)}\+="
        r"([1-9][0-9]*);?\}\};?",
        selected,
    )
    return int(match.group(1)) if match is not None else None


def _arena_index(rows: Sequence[Mapping[str, Any]], kind: str) -> tuple[dict[int, dict], frozenset[int]]:
    """Keep the full ID inventory, but never index TOPS event rows for ordinary contests."""
    candidates = {}
    event_ids = set()
    for row in rows:
        number = row.get("id")
        if type(number) is not int or number < 1 or number in candidates or number in event_ids:
            raise ArenaCatalogError(f"bundled {kind} IDs must be unique positive integers")
        if row.get("sourceType") == "tops":
            event_ids.add(number)
        else:
            candidates[number] = dict(row)
    return candidates, frozenset(event_ids)


class ArenaEntityCatalog:
    """A strict lookup view over bundled ``gakumas-data`` JSON files."""

    DATA_DIRECTORY = Path("node_modules") / "gakumas-data" / "json"
    _PURE_GENERIC_COST_EFFECT = re.compile(
        r"at:prestage\{target:this\{g\.cost\+=([1-9][0-9]*);?\}\}"
    )
    _GENERIC_COST_EMPTY_FIELDS = (
        "forceInitialHand",
        "conditions",
        "cost",
        "actions",
        "limit",
    )

    def __init__(
        self,
        skill_cards: Sequence[Mapping[str, Any]],
        customizations: Sequence[Mapping[str, Any]],
        p_items: Sequence[Mapping[str, Any]] = (),
        *,
        p_item_text_reference: Mapping[str, Any] | None = None,
    ) -> None:
        self._cards_by_id, self._event_cards = _arena_index(skill_cards, "skill-card")
        self._cards = tuple(self._cards_by_id.values())
        self._arena_skill_card_eligibility: ArenaSkillCardEligibility | None = None
        self._added_numeric_effect_domain_cache: dict[
            int, tuple[dict[str, tuple[int, ...]], dict[str, str]]
        ] = {}
        self._effective_detail_matchers: dict[tuple[int, int], Any] = {}
        self._repeated_additions: dict[int, tuple[_RepeatedAddition, ...]] = {}
        self._p_items_by_id, self._event_items = _arena_index(p_items, "P-item")
        self._p_items = tuple(self._p_items_by_id.values())
        self._p_item_text_reference = p_item_text_reference
        self._arena_p_item_eligibility: ArenaPItemEligibility | None = None
        self._p_item_detail_text_index: PItemDetailTextIndex | None = None
        self._p_item_detail_text_index_loaded = False
        self._p_item_detail_text_index_error: str | None = None
        self._p_item_detail_fuzzy_titles: dict[int, tuple[tuple[str, int], ...]] | None = None
        self._customizations = {int(row["id"]): dict(row) for row in customizations}
        if len(self._customizations) != len(customizations):
            raise ArenaCatalogError("bundled customization IDs must be unique positive integers")
        by_display_title: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for card in self._cards:
            by_display_title[self._skill_card_display_title(card)].append(card)
        self._cards_by_display_title = {
            title: tuple(owners) for title, owners in by_display_title.items()
        }
        self._skill_card_title_aliases = self._build_skill_card_title_aliases()
        self._skill_card_title_patterns: dict[int, str] = {}
        self._skill_card_terminal_note_titles = {
            "".join(note.groups()): card_id
            for card_id, card in self._cards_by_id.items()
            if (note := re.fullmatch(
                r"([^♪+]{3,})♪(\+?)", self._skill_card_display_title(card)
            )) is not None
            and "".join(note.groups()) in self._skill_card_title_aliases[card_id][1:]
        }
        self._skill_card_title_recovery_index: SkillCardTitleRecoveryIndex | None = None
        by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for card in self._cards:
            by_name[_normalise_skill_card_title_text(card.get("name"))].append(card)
        self._cards_by_name = {name: tuple(rows) for name, rows in by_name.items()}
        self._validate_customization_index()

    @classmethod
    def from_bundle(cls, bundle_dir: str | Path) -> "ArenaEntityCatalog":
        root = Path(bundle_dir) / cls.DATA_DIRECTORY
        try:
            cards = json.loads((root / "skill_cards.json").read_text(encoding="utf-8"))
            customizations = json.loads((root / "customizations.json").read_text(encoding="utf-8"))
            p_items = json.loads((root / "p_items.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArenaCatalogError(f"bundled entity catalog is unavailable or invalid: {root}") from error
        if not all(isinstance(rows, list) for rows in (cards, customizations, p_items)):
            raise ArenaCatalogError("bundled entity catalogs must be JSON arrays")
        from .p_item_text_component import load_reference, bundle_reference_path

        try:
            reference_path = bundle_reference_path(Path(bundle_dir))
            reference = load_reference(reference_path) if reference_path is not None else None
        except (OSError, ValueError) as error:
            raise ArenaCatalogError("bundled P-item text reference is invalid") from error
        return cls(cards, customizations, p_items, p_item_text_reference=reference)

    def _added_numeric_effect_domains(
        self,
        card_id: int,
    ) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
        """Prove complete domains only for optional literal-added action rows.

        Base-field references and other same-field DSL keep their established
        resolver paths. In particular, the first integer of an expression is
        never treated as the expression's complete set of rendered values.
        The cache belongs to this version-matched catalog instance only.
        """
        cached = self._added_numeric_effect_domain_cache.get(card_id)
        if cached is not None:
            return cached
        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(f"skill-card ID is absent from the bundled catalog: {card_id}")
        definitions = tuple(
            self._customizations[identifier]
            for identifier in self.available_customization_ids(card_id)
        )
        domains: dict[str, tuple[int, ...]] = {}
        exclusions: dict[str, str] = {}
        dsl_fields = ("conditions", "cost", "actions", "effects")
        for field, (prefix, _) in _ADDED_NUMERIC_EFFECT_LABELS.items():
            direct_assignment = re.compile(rf"(?<![.A-Za-z0-9_]){field}\+=")
            if not any(direct_assignment.search(_normalise_text(row.get("actions"))) for row in definitions):
                continue
            reference = re.compile(rf"(?<![A-Za-z0-9_]){field}(?![A-Za-z0-9_])")
            if any(reference.search(str(card.get(key) or "")) for key in dsl_fields):
                exclusions[field] = "base_mentions_field"
                continue
            if prefix in _normalise_skill_card_title_text(card.get("name")):
                exclusions[field] = "effect_marker_in_card_title"
                continue
            values: set[int] = set()
            for definition in definitions:
                if not any(reference.search(str(definition.get(key) or "")) for key in dsl_fields):
                    continue
                literal = re.fullmatch(
                    rf"{field}\+=(-?[0-9]+);?",
                    _normalise_text(definition.get("actions")),
                )
                if literal is None or any(
                    reference.search(str(definition.get(key) or ""))
                    for key in ("conditions", "cost", "effects")
                ):
                    exclusions[field] = "complex_same_field_customization"
                    break
                if definition.get("max") != 1:
                    exclusions[field] = "multi_level_added_action"
                    break
                values.add(int(literal.group(1)))
            if field not in exclusions and values:
                domains[field] = tuple(sorted(values))
        result = (domains, exclusions)
        self._added_numeric_effect_domain_cache[card_id] = result
        return result

    def conflicting_growth_tiers(self, card_id: int, detail_text: str) -> tuple[str, ...]:
        """Two full, different levels of one initial action cannot coexist.

        Never infer a second level from bare digits, a wrapped suffix, an
        unrelated action, or two different recognition views.
        """
        if not isinstance(detail_text, str) or (
            detail_text.count("+") + detail_text.count("＋") < 2 and detail_text.count("ターン") < 2
        ):
            return ()
        conflicts = []
        for view in detail_text.split(_OCR_EFFECT_VIEW_BOUNDARY):
            view = view.replace("＋", "+")
            if not any(view.find(match[1], match.end()) >= 0 for match in _DIRECT_GROWTH_ATOM.finditer(view)):
                continue
            seen: dict[str, set[str]] = {}
            for line in view.splitlines():
                if "+" not in line and "ターン" not in line:
                    continue
                atom = line.strip().lstrip("★☆✦◆◇・").lstrip()
                fields = tuple(_DIRECT_GROWTH_ATOM.finditer(atom))
                if (not fields or sum(len(match[0]) for match in fields) != len(atom)
                        or any((match[3] or "") != _DIRECT_GROWTH_FIELDS[match[1]][1] for match in fields)):
                    continue
                for match in fields:
                    seen.setdefault(match[1], set()).add(match[2])
            for label, values in seen.items():
                if len(values) < 2:
                    continue
                field, suffix = _DIRECT_GROWTH_FIELDS[label]
                card = self._cards_by_id.get(card_id)
                if card is None:
                    return ()
                actions = _normalise_text(card.get("actions"))
                base = _all_literal_integer_increments(actions, field)
                if (len(base) != 1 or actions.count(field) != 1
                        or any(field in str(card.get(key) or "") for key in ("conditions", "cost", "effects"))):
                    continue
                # A single immediate conditional assignment is still one
                # initial effect. Do not apply this to a registered trigger.
                if "{" in actions.partition(field)[0] and not re.fullmatch(
                    rf"(?:[^{{}}]+;)?if:[A-Za-z]\w*(?:[<>]=?|==)\d+\{{{field}\+=\d+;?\}};?", actions,
                ):
                    continue
                definitions = [self._customizations[key] for key in self.available_customization_ids(card_id)]
                # A separately rendered growth of hand/held cards is not
                # another assignment to this card's own initial score.
                carriers = [definition for definition in definitions if any(
                    field in str(definition.get(key) or "") for key in ("conditions", "cost", "actions", "effects")
                ) and not (field == "score" and _added_target_growth_contract(definition) is not None)]
                if len(carriers) != 1:
                    continue
                definition = carriers[0]
                levels = {str(base[0])}
                limit = min(int(definition["max"]), self.maximum_customization_count(card_id))
                for tier in range(1, limit + 1):
                    delta = _direct_prestage_target_this_increment(definition.get("effects"), field, tier)
                    if delta is not None:
                        levels.add(str(base[0] + delta))
                common = levels & values
                if len(common) > 1:
                    conflicts.extend(label + number + suffix for number in sorted(common))
        return tuple(conflicts)

    def competing_effect_atoms(self, card_id: int, detail_text: str) -> tuple[str, ...]:
        """Name a pair of whole, mutually exclusive boxes for positional rereads."""
        direct = self.conflicting_growth_tiers(card_id, detail_text)
        if direct:
            return direct
        # A compound action may have a second, legitimate row. Require a
        # proven catalog conflict AND a distinct visible level per whole box.
        rows: dict[str, list[str]] = defaultdict(list)
        initial_lines = len(_card_used_detail_section(detail_text).splitlines())
        for index, line in enumerate(detail_text.splitlines()):
            atom = line.strip().replace("＋", "+")
            scalar = _DIRECT_GROWTH_ATOM.fullmatch(atom)
            if scalar and (scalar[3] or "") == _DIRECT_GROWTH_FIELDS[scalar[1]][1]:
                if index >= initial_lines and self._card_used_growth(card_id, scalar[1]) is not None:
                    continue
                rows[scalar[1]].append(atom)
            elif formula := _PROPORTIONAL_SCORE_ATOM.fullmatch(atom):
                rows[formula[1]].append(atom)
        pairs = [(label, atoms) for label, atoms in rows.items() if len(set(atoms)) > 1]
        if len(pairs) != 1 or len(pairs[0][1]) != 2:
            return ()
        label, atoms = pairs[0]
        try:
            self._matching_effect_groups(card_id, detail_text)
        except ConflictingEffectTiers as conflict:
            cid = conflict.customization_id
        except ArenaCatalogError:
            return ()
        else:
            return ()
        if cid is None:
            return ()
        card = self._cards_by_id[card_id]
        if label in _DIRECT_GROWTH_FIELDS:
            field, suffix = _DIRECT_GROWTH_FIELDS[label]
            original = _all_literal_integer_increments(card.get("actions"), field)
            if len(set(original)) > 1 and any(f"{label}{v}{suffix}" in atoms for v in original[1:]):
                return ()
        matcher = self._cached_effective_detail_matcher(card, cid)
        try:
            a, b = (self._visible_effect_levels(card, cid, matcher, atom) for atom in atoms)
        except ArenaCatalogError:
            return ()
        return tuple(atoms) if a and b and a != b else ()

    def _card_used_growth(self, card_id: int, label: str) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        if label not in _DIRECT_GROWTH_FIELDS:
            return None
        field, _ = _DIRECT_GROWTH_FIELDS[label]
        return _card_used_scalar_sections(self._cards_by_id[card_id].get("actions"), field)

    def repeated_score_count(self, card_id: int) -> int | None:
        """Count consecutive identical literal score actions before any trigger."""
        program = _normalise_text(self._cards_by_id[card_id].get("actions"))
        head = program.partition("{")[0]
        hits = tuple(re.finditer(r"(?:^|;)score\+=([1-9]\d*)(?=;|$)", head))
        if (len(hits) < 2 or program.count("score") != len(hits)
                or len({hit[1] for hit in hits}) != 1
                or any(a.end() != b.start() for a, b in zip(hits, hits[1:], strict=False))):
            return None
        return len(hits)

    def end_turn_growth_clause(self, card_id: int) -> str | None:
        """Render the independent, conditional end-turn effect of a scalar card."""
        actions = _normalise_text(self._cards_by_id[card_id].get("actions"))
        match = re.fullmatch(
            r"([A-Za-z]+)\+=\d+;at:endOfTurn\{if:\1>=(\d+)\{\1\+=(\d+);?\};?\};?", actions,
        )
        if match:
            for label, (field, suffix) in _DIRECT_GROWTH_FIELDS.items():
                if field == match[1] and not suffix and label.endswith("+"):
                    return f"以降、ターン終了時、{label[:-1]}が{match[2]}以上の場合、{label}{match[3]}"
        return None

    def has_separate_trigger_value(self, card_id: int, label: str, text: str) -> bool:
        """Allow a later-use row only past its marker and with its own exact amount."""
        sections = self._card_used_growth(card_id, label)
        if not sections or len(sections[1]) != 1:
            return False
        _, suffix = _DIRECT_GROWTH_FIELDS[label]
        compact = _normalise_effect_text(text)
        triggered = _card_used_detail_section(compact, triggered=True, require_boundary=True)
        return (compact.count(label) == 2 and triggered.count(label) == 1
                and _contains_exact_integer_token(triggered, label, sections[1][0], suffix))

    def _validate_added_numeric_effects(self, card_id: int, detail_text: str) -> None:
        """Reject corrupt present optional rows without redefining absent rows."""
        conflicts = self.conflicting_growth_tiers(card_id, detail_text)
        if conflicts:
            raise ConflictingEffectTiers(
                f"card {card_id} has conflicting levels of one initial effect: "
                f"{', '.join(conflicts)} are mutually exclusive in one OCR view"
            )
        self._validate_fixed_enthusiasm_effect(card_id, detail_text)
        self._validate_good_impression_buff_effect(card_id, detail_text)
        domains, _ = self._added_numeric_effect_domains(card_id)
        if not domains or not isinstance(detail_text, str):
            return
        by_marker = {
            _ADDED_NUMERIC_EFFECT_LABELS[field][0]: (
                field, _ADDED_NUMERIC_EFFECT_LABELS[field][1], values,
            )
            for field, values in domains.items()
        }
        for view_index, view in enumerate(detail_text.split(_OCR_EFFECT_VIEW_BOUNDARY)):
            compact = _normalise_effect_text(view)
            # The longest marker wins: 絶好調 is not 好調, and 固定元気+ is
            # not 元気+. A marker outside the optional domains stays untouched.
            for occurrence in _ADDED_NUMERIC_EFFECT_MARKERS.finditer(compact):
                domain = by_marker.get(occurrence.group())
                if domain is None:
                    continue
                field, suffix, values = domain
                tail = compact[occurrence.end():]
                number = _ADDED_NUMERIC_INTEGER.match(tail)
                if (
                    number is None
                    or number.group() != str(int(number.group()))
                    or int(number.group()) not in values
                    or not tail[number.end():].startswith(suffix)
                ):
                    raise ArenaCatalogError(
                        "malformed added numeric effect: "
                        f"card {card_id}, field {field}, view {view_index}, "
                        f"marker {occurrence.group()!r}, payload {tail[:32]!r}, "
                        f"allowed_values={values!r}, suffix={suffix!r}"
                    )

    def _validate_partial_optional_effects(self, card_id: int, detail_text: str) -> None:
        """Treat a visible fragment as incomplete until another view supplies its value."""
        domains, _ = self._added_numeric_effect_domains(card_id)
        signed_domains = {
            field: values for field, values in domains.items() if _ADDED_NUMERIC_EFFECT_LABELS[field][0].endswith("+")
        }
        if not signed_domains:
            return
        views = tuple(dict.fromkeys(view.strip() for view in detail_text.split(_OCR_EFFECT_VIEW_BOUNDARY) if view.strip()))
        compact_views = tuple(_normalise_effect_text(view) for view in views)
        for field, values in signed_domains.items():
            marker, suffix = _ADDED_NUMERIC_EFFECT_LABELS[field]
            label = _numeric_effect_label_pattern(marker[:-1])
            bare_label = r"(?:スコア?|コア)" if field == "score" else label
            bare = re.compile(
                rf"(?:^|(?<=[\s{_OCR_NUMERIC_TOKEN_BOUNDARY}])){bare_label}[ \t]*"
                rf"(?=$|[\r\n{_OCR_NUMERIC_TOKEN_BOUNDARY}])(?!\s*\+)"
            )
            unsigned = re.compile(rf"{label}([−-]?[0-9]+(?:[.,][0-9]+)?)")
            for index, (view, compact) in enumerate(zip(views, compact_views, strict=True)):
                recognized_numbers = set(unsigned.findall(compact))
                if not recognized_numbers and not bare.search(view.translate(_TEXT_TRANSLATION)):
                    continue
                complete = {
                    str(value)
                    for other_index, other in enumerate(compact_views)
                    if other_index != index
                    for value in values
                    if _contains_exact_integer_token(other, marker, value, suffix)
                }
                if len(complete) != 1 or recognized_numbers - complete:
                    raise ArenaCatalogError(
                        f"malformed added numeric effect: card {card_id}, field {field}, "
                        f"view {index} has an unresolved fragment for {marker[:-1]!r}"
                    )

    def independent_growth_targets(self, card_id: int) -> dict[str, int]:
        """Added growth targets distinct from an existing base growth effect."""
        card = self._cards_by_id[card_id]
        base = ";".join(_normalise_text(card.get(key)) for key in ("actions", "effects", "conditions", "cost"))
        targets = {}
        if "g.score+=" not in base:
            return targets
        for cid in self.available_customization_ids(card_id):
            target = _added_target_growth_contract(self._customizations[cid])
            if target is not None and f"target:{target[0]}{{" not in base:
                targets[target[0]] = cid
        return targets

    def infer_missing_growth_group(
        self, card_id: int, views: tuple[str, str, str], combined_text: str,
    ) -> dict[str, int] | None:
        """Last resort for one explicit added recipient whose amount never rendered in OCR.

        Keep each title-scoped observation independent. Neither an absent row
        nor a badge total may eliminate a competing legal group here.
        """
        targets = self.independent_growth_targets(card_id)
        if len(targets) != 1 or len(views) != 3 or any(_OCR_EFFECT_VIEW_BOUNDARY in view for view in views):
            return None
        scope, growth = next(iter(targets.items()))
        if any(owner == scope and (not complete or amount not in ("", "+"))
               for owner, amount, complete in _target_growth_fields(_normalise_effect_text(combined_text))):
            return None
        card = self._cards_by_id[card_id]
        identifiers = self.available_customization_ids(card_id)
        if any(self._pure_generic_cost_delta(cid) is not None for cid in identifiers):
            return None
        base = ";".join(_normalise_text(card.get(key)) for key in ("actions", "effects"))
        observed: dict[str, int] = {}
        for view in views:
            tokens = self._missing_growth_tokens(view, scope, base)
            if not tokens:
                return None
            positive: dict[str, int] = {}
            for cid in identifiers:
                if cid == growth:
                    continue
                matcher = self._cached_effective_detail_matcher(card, cid)
                if matcher is None:
                    return None
                levels = self._visible_effect_levels(card, cid, matcher, view)
                if not levels or levels == {0}:
                    continue
                (level,) = levels
                if not self._unique_growth_anchor(tokens, matcher, level):
                    return None
                positive[str(cid)] = level
            if not positive or (observed and observed != positive):
                return None
            observed = positive

        matches = [
            group for count in range(self.maximum_customization_count(card_id) + 1)
            for group in self.legal_customization_groups(card_id, expected_count=count)
            if str(growth) in group and all(group.get(key) == level for key, level in observed.items())
        ]
        if len(matches) != 1 or set(matches[0]) != observed.keys() | {str(growth)}:
            return None
        return matches[0]

    @staticmethod
    def _unique_growth_anchor(tokens: tuple[str, ...], matcher: Any, level: int) -> bool:
        # Full-body matchers can find 全力値+5 inside 全力値+5以上. The
        # independent positive signature must consume a whole OCR span.
        anchors = [t for t in tokens if matcher(t, level)]
        if len(anchors) != 1:
            return False
        anchor = anchors[0]
        if matcher(anchor[1:], level) or matcher(anchor[:-1], level):
            return False
        # A second value for that same field can be outside every legal
        # level, so looking only at the catalog's matches would miss it.
        parts = re.split(r"[+−-]?[0-9]+", anchor)
        return len(parts) == 1 or sum(re.split(r"[+−-]?[0-9]+", t) == parts for t in tokens) == 1

    @staticmethod
    def _missing_growth_tokens(view: str, scope: str, base: str) -> tuple[str, ...]:
        """Require a complete owner and label in one spatially assembled span."""
        boundary = _OCR_NUMERIC_TOKEN_BOUNDARY
        tokens = []
        missing = 0
        for line in view.splitlines():
            raw = _normalise_effect_text(line)
            token = raw.strip(boundary + "★☆✦◆◇・")
            if not token:
                continue
            if re.fullmatch(r"[+−-]*[0-9]*", token) and not (raw.startswith(boundary) and raw.endswith(boundary)):
                return ()
            tokens.append(token)
            for field in _TARGET_GROWTH_FIELD.finditer(token):
                if field[scope]:
                    if (field[0] != token or not field["value_label"] or field["amount"] not in ("", "+")
                            or not field[scope].endswith("スキルカードの")):
                        return ()
                    missing += 1
                elif field["value_label"]:
                    # A separately owned base effect is allowed only at its
                    # literal value. A bare score cannot identify its owner.
                    owner = next((k for k in ("self", "all", "hand", "held") if field[k]), None)
                    if owner is None or not re.fullmatch(r"\+[1-9][0-9]*", field["amount"]):
                        return ()
                    target = "this" if owner == "self" else owner
                    if not re.search(rf"target:{target}\{{g\.score\+={field['amount'][1:]}(?:;|\}})", base):
                        return ()
        return tuple(tokens) if missing == 1 else ()

    def _check_mixed_growth_values(self, card_id: int, compact: str) -> None:
        """Base growth may explain a bare value, never two values for one added target."""
        if compact.count("値増加") < 2:
            return
        for target, cid in self.independent_growth_targets(card_id).items():
            amounts = {
                amount for scope, amount, complete in _target_growth_fields(compact)
                if scope == target and complete and re.fullmatch(r"[+−-][0-9]+", amount)
            }
            if len(amounts) > 1:
                raise ConflictingEffectTiers(
                    f"card {card_id} detail has conflicting added target growth values for {target}",
                    customization_id=cid,
                )

    def _check_independent_optional_effects(
        self, card_id: int, matchers: Mapping[int, Any], compact: str,
        *, matched_levels: Mapping[int, tuple[int, ...]] | None = None,
    ) -> frozenset[int]:
        """Validate partial rows and identify wholly unseen independent additions."""
        card = self._cards_by_id[card_id]
        base_program = ";".join(_normalise_text(card.get(key)) for key in ("actions", "effects", "conditions", "cost"))
        domains, _ = self._added_numeric_effect_domains(card_id)
        absent: set[int] = set()
        target_growth: dict[int, tuple[str, tuple[int, ...], Any]] = {}
        for customization_id, matcher in matchers.items():
            definition = self._customizations[customization_id]
            addition = _added_action_contract(definition)
            formula = _added_score_formula_contract(definition)
            action = _normalise_text(definition.get("actions"))
            if "target:" in action and "g.score+=" not in base_program:
                target = _added_target_growth_contract(definition)
                if target is not None:
                    target_growth[customization_id] = (*target, matcher)
            zero_matches = 0 in matched_levels[customization_id] if matched_levels is not None else matcher(compact, 0)
            if not zero_matches:
                continue
            if addition is not None and addition[2] == "literal_addition" and addition[1] > 0:
                if addition[0] in domains or (addition[0] == "cardUsesRemaining" and "cardUsesRemaining" not in base_program):
                    absent.add(customization_id)
            elif formula is not None and not re.search(rf"score\+={formula[0]}(?:\*|[;}}]|$)", base_program):
                absent.add(customization_id)
            elif action == "upgradeHand" and self._upgrade_hand_detail_signature(card, "") is False:
                absent.add(customization_id)
            elif definition.get("forceInitialHand") is True and card.get("forceInitialHand") is not True:
                if "試験・ステージ開始時手" in compact:
                    raise ArenaCatalogError(f"card {card_id} detail has an unreadable initial-hand field")
                absent.add(customization_id)
        if target_growth:
            self._validate_partial_target_growth(card_id, compact, target_growth)
            fields = _target_growth_fields(compact)
            absent.update(
                identifier for identifier, (scope, _, _) in target_growth.items()
                if not any(owner in (None, "other", scope) for owner, _, _ in fields)
            )
        return frozenset(absent)

    @staticmethod
    def _validate_partial_target_growth(
        card_id: int, compact: str, targets: Mapping[int, tuple[str, tuple[int, ...], Any]],
    ) -> None:
        views = tuple(dict.fromkeys(view for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY) if view))
        fields_by_view = tuple(_target_growth_fields(view) for view in views)
        if not any(fields_by_view):
            return
        readings = [
            {
                (identifier, direction, value)
                for identifier, (direction, values, matcher) in targets.items()
                for level, value in enumerate(values, 1)
                if matcher(view, level)
            }
            for view in views
        ]
        observed = set().union(*readings)
        if len({identifier for identifier, _, _ in observed}) != len(observed):
            raise ArenaCatalogError(f"card {card_id} detail has conflicting added target growth values")
        for index, (fields, valid) in enumerate(zip(fields_by_view, readings, strict=True)):
            for scope, amount, _ in fields:
                if any(scope in (None, direction) and amount == f"+{value}" for _, direction, value in valid):
                    continue
                others = set().union(*(entry for i, entry in enumerate(readings) if i != index))
                compatible = {
                    (identifier, direction, value) for identifier, direction, value in others
                    if scope in (None, direction) and amount in ("", "+", str(value), f"+{value}")
                }
                if len(compatible) == 1:
                    continue
                raise ArenaCatalogError(f"card {card_id} detail has an unreadable added target growth field")

    def _fixed_enthusiasm_effect_values(self, card_id: int) -> tuple[int, ...]:
        card = self._cards_by_id.get(card_id, {})
        return tuple(int(value) for value in re.findall(
            r"setEnthusiasmBonus\(([0-9]+)\)", str(card.get("actions", "")),
        ))

    def _validate_fixed_enthusiasm_effect(self, card_id: int, detail_text: str) -> None:
        """Keep each visible fixed enthusiasm operand literal and unitless.

        This is the invariant ``setEnthusiasmBonus(N)`` carrier only. The
        separate duration-bearing DSL and missing OCR rows keep their existing
        contracts; an intact row cannot hide another present corrupt value.
        """
        card = self._cards_by_id.get(card_id, {})
        values = self._fixed_enthusiasm_effect_values(card_id)
        if not values or not isinstance(detail_text, str):
            return
        continuations = tuple(
            _normalise_effect_text(anchor)
            for anchor in self._detail_coverage_anchors(card, {})
            if not anchor.startswith("熱意追加")
        )

        def starts_available_positive_carrier(suffix: str) -> bool:
            # Reuse the existing target-growth carrier and matcher rather
            # than demanding the baseline action's spelling/value. Narrow
            # OCR may retain only that carrier's distinctive numeric label.
            prefixes = {
                "hand": ("手札の", "スコア値増加+"),
                "held": ("保留", "スコア値増加+"),
                "all": ("すべてのスキルカードの", "スコア値増加+", "コア値増加+"),
            }
            for identifier in self.available_customization_ids(card_id):
                definition = self._customizations[identifier]
                matcher = self._cached_effective_detail_matcher(card, identifier)
                if matcher is None:
                    continue
                for level in range(1, int(definition["max"]) + 1):
                    carrier = re.fullmatch(
                        r"target:(hand|held|all)\{g\.score\+=([0-9]+);?\}",
                        _normalise_text(_selected_level_patch(definition.get("actions"), level)),
                    )
                    if (
                        carrier is not None and suffix.startswith(prefixes[carrier[1]])
                        and matcher(suffix, level) and not matcher(suffix, 0)
                    ):
                        return True
            return False

        for view_index, view in enumerate(detail_text.split(_OCR_EFFECT_VIEW_BOUNDARY)):
            # A separate footer or background atom is not a value suffix.
            # Preserve existing label/sign-to-integer OCR splits, but never
            # join two already present integers. Within a complete value row,
            # only another DSL-derived invariant can follow the integer.
            lines = iter(view.splitlines())
            for line in lines:
                compact = _normalise_effect_text(line)
                while re.search(r"熱意追加\+?$", compact) is not None:
                    following = next(lines, None)
                    if following is None:
                        break
                    compact += _normalise_effect_text(following)
                for occurrence in re.finditer("熱意追加", compact):
                    tail = compact[occurrence.end():]
                    number = _ADDED_NUMERIC_INTEGER.match(tail[1:]) if tail.startswith("+") else None
                    suffix = tail[1 + number.end():] if number is not None else ""
                    if (
                        number is None
                        or number.group() != str(int(number.group()))
                        or int(number.group()) not in values
                        or (suffix and not suffix.startswith(continuations)
                            and not starts_available_positive_carrier(suffix))
                    ):
                        raise ArenaCatalogError(
                            f"malformed fixed enthusiasm effect: card {card_id}, "
                            f"view {view_index}, payload {tail[:32]!r}, allowed_values={values!r}"
                        )

    def p_item_business_ids(self) -> tuple[int, ...]:
        """Return every P-item business ID declared by the active engine data."""

        return tuple(sorted(self._p_items_by_id.keys() | self._event_items))

    def validate_arena_sources(self, loadout: Mapping[str, Any]) -> None:
        """Check saved lineups too, including uncustomized cards and non-first item slots."""
        if self._event_cards and any(
            not self._event_cards.isdisjoint(group) for group in loadout["skillCardIdGroups"]
        ):
            raise ArenaCatalogError("TOPS skill cards cannot enter an arena lineup")
        if self._event_items and not self._event_items.isdisjoint(loadout["pItemIds"]):
            raise ArenaCatalogError("TOPS P-items cannot enter an arena lineup")

    def validate_p_idol_binding(
        self, p_item_id: int, skill_card_id: int,
    ) -> dict[str, int]:
        """Check two independently resolved IDs against their active-catalog owner."""

        item = self._p_items_by_id.get(p_item_id) if type(p_item_id) is int and p_item_id > 0 else None
        card = self._cards_by_id.get(skill_card_id) if type(skill_card_id) is int and skill_card_id > 0 else None
        descriptions = []
        owners = []
        for kind, entity_id, row in (("P-item", p_item_id, item), ("skill card", skill_card_id, card)):
            row = row or {}
            owner = row.get("pIdolId")
            descriptions.append(
                f"{kind} {row.get('name', '<unknown>')!r} "
                f"(id={entity_id!r}, sourceType={row.get('sourceType')!r}, pIdolId={owner!r})"
            )
            owners.append(owner if row.get("sourceType") == "pIdol" and type(owner) is int and owner > 0 else None)
        detail = "; ".join(descriptions)
        if any(owner is None for owner in owners):
            raise PIdolBindingError(
                "p_item_intrinsic_owner_unavailable",
                f"P-idol ownership is unavailable: {detail}",
            )
        if owners[0] != owners[1]:
            raise PIdolBindingError(
                "p_item_intrinsic_owner_mismatch",
                f"P-item and first-group intrinsic card belong to different P-idols: {detail}",
            )
        return {"p_item_id": p_item_id, "skill_card_id": skill_card_id, "p_idol_id": owners[0]}

    def validate_p_idol_loadout(self, loadout: Mapping[str, Any]) -> dict[str, int]:
        """Bind the primary item, resolving a proven duplicate upper first card."""

        def is_array(value: object, length: int) -> bool:
            return isinstance(value, (list, tuple)) and len(value) == length

        if isinstance(loadout, Mapping):
            p_items = loadout.get("pItemIds")
            groups = loadout.get("skillCardIdGroups")
            if is_array(p_items, 4) and is_array(groups, 2) and all(is_array(group, 6) for group in groups):
                duplicates = loadout.get("excludedDuplicateGroups")
                if duplicates is not None and not (
                    is_array(duplicates, 2)
                    and all(
                        is_array(group, 6) and all(type(flag) is bool for flag in group)
                        for group in duplicates
                    )
                ):
                    raise PIdolBindingError(
                        "p_item_intrinsic_owner_unavailable",
                        "P-idol ownership is unavailable: invalid excludedDuplicateGroups",
                    )
                card_id = groups[0][0]
                if duplicates is not None and duplicates[0][0]:
                    # Arena has two groups, each with its intrinsic card first.
                    # A duplicate upper first card refers to the lower first;
                    # keep the excluded slot's simulation ID at zero.
                    if type(card_id) is not int or card_id != 0 or duplicates[1][0]:
                        raise PIdolBindingError(
                            "p_item_intrinsic_owner_unavailable",
                            "P-idol ownership is unavailable: the excluded upper first "
                            "card must be zero and the lower first card must not be excluded",
                        )
                    card_id = groups[1][0]
                return self.validate_p_idol_binding(p_items[0], card_id)
        raise PIdolBindingError(
            "p_item_intrinsic_owner_unavailable",
            "P-idol ownership is unavailable: loadout must contain four pItemIds "
            "and two six-card skillCardIdGroups",
        )

    def arena_p_item_reference_required_ids(
        self,
        *,
        plan: str | None = None,
    ) -> tuple[int, ...]:
        """Return arena P-items requiring real image coverage, excluding placeholders.

        The engine EntityBank arena selector requests ``modes: ["stage"]``;
        its coverage and generated-suite tests use the same reachability rule.
        Produce-mode rewards and H.I.F. fixtures therefore stay outside the
        contestant P-item reference domain.
        """

        return tuple(sorted(self.arena_p_item_candidate_ids(plan=plan)))

    def _get_arena_p_item_eligibility(self) -> ArenaPItemEligibility:
        if self._arena_p_item_eligibility is None:
            self._arena_p_item_eligibility = ArenaPItemEligibility(self._p_items)
        return self._arena_p_item_eligibility

    def arena_p_item_candidate_ids(
        self, *, plan: str | None = None, slot_index: int | None = None,
    ) -> frozenset[int]:
        if plan not in (None, "free", "sense", "logic", "anomaly"):
            raise ArenaCatalogError(f"unsupported arena P-item plan: {plan!r}")
        eligibility = self._get_arena_p_item_eligibility()
        if slot_index is None:
            return eligibility.candidate_sets[plan]
        if type(slot_index) is not int or not 0 <= slot_index < 4:
            raise ArenaCatalogError(f"invalid P-item screen slot index: {slot_index!r}")
        return eligibility.slot_candidate_sets[(plan, slot_index)]

    def arena_p_item_detail_candidate_ids(
        self, *, plan: str | None = None, slot_index: int | None = None,
    ) -> frozenset[int]:
        """Include declared missing-image P-idol items for independent detail confirmation."""
        self.arena_p_item_candidate_ids(plan=plan, slot_index=slot_index)
        return self._get_arena_p_item_eligibility().detail_candidates(plan, slot_index)

    def _p_item_text_scope(self, plan, slot_index, allow_placeholder_details):
        if slot_index is None and not allow_placeholder_details:
            return {}
        resolve = self.arena_p_item_detail_candidate_ids if allow_placeholder_details else self.arena_p_item_candidate_ids
        return {"eligible_ids": resolve(plan=None if plan == "" else plan, slot_index=slot_index)}

    def _get_p_item_detail_text_index(self) -> PItemDetailTextIndex | None:
        """Build the full active-catalog text relation once, only when needed."""

        if not self._p_item_detail_text_index_loaded:
            self._p_item_detail_text_index_loaded = True
            try:
                self._p_item_detail_text_index = PItemDetailTextIndex(
                    self._p_items,
                    candidate_ids_by_plan=self._get_arena_p_item_eligibility().candidate_sets,
                    **({"reference_data": self._p_item_text_reference}
                       if self._p_item_text_reference is not None else {}),
                )
            except (OSError, ValueError) as error:
                # A missing asset must not cause repeated filesystem work for
                # each detail. It also must not invalidate image-only reads.
                self._p_item_detail_text_index_error = f"{type(error).__name__}: {error}"
        return self._p_item_detail_text_index

    def p_item_detail_title_family_ids(
        self,
        title_text: str,
        *,
        plan: str | None = None,
        slot_index: int | None = None,
        allow_one_substitution: bool = False,
        allow_placeholder_details: bool = False,
    ) -> tuple[int, ...]:
        """Find the complete title family in the active catalog, before images.

        Exact titles never depend on icon candidates. The optional legacy OCR
        substitution recovery retains its equal-length, suffix-preserving,
        globally unique restriction; its caller still owns the old additional
        visual boundary for that approximate-title path only.
        """

        scope = self._p_item_text_scope(plan, slot_index, allow_placeholder_details)
        index = self._get_p_item_detail_text_index()
        if index is None:
            return ()
        family = index.family_ids_for_title(title_text, plan=plan, **scope)
        if family or not allow_one_substitution:
            return family
        recovered = self._recover_p_item_title_one_substitution(title_text)
        return index.family_ids_for_title(recovered, plan=plan, **scope) if recovered else ()

    def _recover_p_item_title_one_substitution(self, title_text: str) -> str | None:
        """Keep the original global title ambiguity rule for legacy recovery."""

        title = _normalise_text(title_text)
        core = title[:-1] if title.endswith("+") else title
        if len(core) < 4:
            return None
        if self._p_item_detail_fuzzy_titles is None:
            by_length: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
            for item in self._p_items:
                normalized = _normalise_text(item.get("name"))
                if normalized:
                    by_length[len(normalized)].append((normalized, int(item["id"])))
            self._p_item_detail_fuzzy_titles = {
                length: tuple(rows) for length, rows in by_length.items()
            }
        same_length = self._p_item_detail_fuzzy_titles.get(len(title), ())
        if any(expected == title for expected, _ in same_length):
            return None
        recovered = [
            expected
            for expected, _ in same_length
            if expected.endswith("+") == title.endswith("+")
            and sum(a != b for a, b in zip(expected, title, strict=True)) == 1
        ]
        if len(recovered) != 1:
            return None
        return recovered[0]

    def retain_clicked_p_item_native_body_conflicts(
        self, atoms, *, title_index, source_frames, plan, slot_index=None, result,
        allow_placeholder_details=False,
    ):
        """Check native negative evidence inside the original plan/slot scope."""
        index = self._get_p_item_detail_text_index()
        if index is None or type(title_index) is not int or not 0 <= title_index < len(atoms):
            return result
        scope = self._p_item_text_scope(plan, slot_index, allow_placeholder_details)
        return index.retain_native_body_conflicts(
            atoms, title_index=title_index, source_frames=source_frames,
            plan=plan, result=result, **scope,
        )

    def resolve_clicked_p_item_text(
        self,
        atoms: Sequence[Mapping[str, Any]],
        *,
        title_index: int,
        source_frames: Any = (),
        plan: str | None = None,
        slot_index: int | None = None,
        candidate_p_item_ids: Sequence[int] = (),
        visual_tiebreak_p_item_ids: Sequence[int] = (),
        title_text: str | None = None,
        detail_text: str | None = None,
        allow_one_substitution: bool = False,
        panel_box: tuple[int, int, int, int] | None = None,
        detail_image: Any = None,
        detail_coordinate_size: tuple[int, int] | None = None,
        allow_placeholder_details: bool = False,
    ) -> PItemDetailTextResult:
        """Resolve attributed detail text without image candidate preselection.

        Production supplies same-frame atoms and source observations. The text
        adapter exists for callers that historically have no geometry; it is
        never used to replace failed geometry from a real observation.
        """

        scope = self._p_item_text_scope(plan, slot_index, allow_placeholder_details)
        index = self._get_p_item_detail_text_index()
        title_recovery = None
        if index is not None and allow_one_substitution:
            observed_title = title_text if not atoms else None
            if (
                atoms
                and isinstance(title_index, int)
                and not isinstance(title_index, bool)
                and 0 <= title_index < len(atoms)
            ):
                observed_title = str(atoms[title_index].get("text", ""))
            if observed_title and not index.family_ids_for_title(observed_title, plan=plan, **scope):
                recovered = self._recover_p_item_title_one_substitution(observed_title)
                if recovered and index.family_ids_for_title(recovered, plan=plan, **scope):
                    title_recovery = {"observed": observed_title, "recovered": recovered}
                    if atoms:
                        substituted_atoms = list(atoms)
                        substituted_atoms[title_index] = {
                            **atoms[title_index],
                            "text": recovered,
                        }
                        atoms = substituted_atoms
                    else:
                        title_text = recovered
        if index is None:
            result = PItemDetailTextResult(
                status="unknown",
                ids=(),
                reason="reference_unavailable",
                diagnostics={"load_error": self._p_item_detail_text_index_error},
            )
        elif not atoms and title_text is not None and detail_text is not None:
            result = index.match_text(title_text, detail_text, plan=plan, **scope)
        else:
            result = index.match(
                atoms,
                title_index=title_index,
                source_frames=source_frames,
                plan=plan, **scope, **({"panel_box": panel_box} if panel_box is not None else {}),
                **({"detail_image": detail_image} if detail_image is not None else {}),
                **({"detail_coordinate_size": detail_coordinate_size} if detail_coordinate_size is not None else {}),
            )
        placeholders = (
            self._get_arena_p_item_eligibility().reference_placeholder_ids.intersection(result.ids)
            if allow_placeholder_details else frozenset()
        )
        if placeholders and result.status == "unique":
            item_id = result.ids[0]
            effects = self._p_items_by_id[item_id].get("effects")
            support = result.diagnostics.get("positive_support", {}).get(item_id, ())
            if not isinstance(effects, str) or not effects.strip():
                result = replace(result, status="ambiguous", reason="placeholder_effect_data_unavailable")
            elif title_recovery is not None or not {"complete_reference_positive", "reference_difference"}.intersection(support):
                result = replace(result, status="ambiguous", reason="placeholder_body_unconfirmed")
        return replace(
            result,
            diagnostics={
                **result.diagnostics,
                "visual_candidate_ids_diagnostic_only": tuple(candidate_p_item_ids),
                "visual_tiebreak_ids_diagnostic_only": tuple(visual_tiebreak_p_item_ids),
                "title_one_substitution_recovery": title_recovery,
                **({"body_required_ids": tuple(sorted(placeholders))} if placeholders else {}),
            },
        )

    def confirm_clicked_p_item_candidates(
        self,
        detail_text: str,
        *,
        candidate_p_item_ids: Sequence[int],
    ) -> int:
        """Resolve one clicked P-item title within the rendered-icon candidates."""

        candidate_ids = tuple(dict.fromkeys(candidate_p_item_ids))
        matches = self.clicked_p_item_candidate_matches(
            detail_text,
            candidate_p_item_ids=candidate_ids,
        )
        if len(matches) != 1:
            raise ArenaCatalogError(
                "clicked P-item detail must resolve exactly once within "
                f"icon candidates {candidate_ids!r}"
            )
        return matches[0]

    def clicked_p_item_candidate_matches(
        self,
        detail_text: str,
        *,
        candidate_p_item_ids: Sequence[int],
    ) -> tuple[int, ...]:
        """Return candidate IDs whose fixed title is visible in clicked detail text."""

        compact = _normalise_text(detail_text)
        candidate_ids = tuple(dict.fromkeys(candidate_p_item_ids))
        if not candidate_ids or any(
            isinstance(p_item_id, bool) or not isinstance(p_item_id, int) or p_item_id < 1
            for p_item_id in candidate_ids
        ):
            raise ArenaCatalogError("icon prediction contains no valid P-item candidate IDs")
        candidate_id_set = set(candidate_ids)
        candidates = [
            item
            for p_item_id in candidate_ids
            if (item := self._p_items_by_id.get(p_item_id)) is not None
            and _normalise_text(item.get("name"))
            and _normalise_text(item.get("name")) in compact
        ]
        if candidates:
            longest = max(len(_normalise_text(item.get("name"))) for item in candidates)
            candidates = [
                item
                for item in candidates
                if len(_normalise_text(item.get("name"))) == longest
            ]
            visible_base_titles = {
                _normalise_text(item.get("name"))
                for item in candidates
                if not _normalise_text(item.get("name")).endswith("+")
            }
            if visible_base_titles:
                candidates.extend(
                    item
                    for item in self._p_items
                    if int(item["id"]) in candidate_id_set
                    and _normalise_text(item.get("name"))
                    in {f"{title}+" for title in visible_base_titles}
                )
        if not candidates:
            # P-item detail titles are short, isolated OCR rows. Recover one
            # substitution only when the complete normalized row is equal in
            # length, preserves the upgraded ``+`` suffix, is not another
            # exact catalog title, and has exactly one match across the entire
            # fixed P-item catalog. The visual candidate family remains a
            # mandatory second boundary; insertions/deletions stay rejected.
            exact_titles = {
                _normalise_text(item.get("name"))
                for item in self._p_items
                if _normalise_text(item.get("name"))
            }
            candidate_id_set = set(candidate_ids)
            recovered: list[dict[str, Any]] = []
            lines = {
                normalized
                for line in str(detail_text or "").splitlines()
                if (normalized := _normalise_text(line))
            }
            for line in lines:
                core = line[:-1] if line.endswith("+") else line
                if len(core) < 4 or line in exact_titles:
                    continue
                global_matches = [
                    item
                    for item in self._p_items
                    if (title := _normalise_text(item.get("name")))
                    and len(title) == len(line)
                    and title.endswith("+") == line.endswith("+")
                    and sum(left != right for left, right in zip(title, line, strict=True))
                    == 1
                ]
                if (
                    len(global_matches) == 1
                    and int(global_matches[0]["id"]) in candidate_id_set
                ):
                    recovered.append(global_matches[0])
            candidates = list(
                {
                    int(item["id"]): item
                    for item in recovered
                }.values()
            )
        return tuple(int(item["id"]) for item in candidates)

    def clicked_p_item_global_detail_matches(
        self,
        detail_text: str,
        *,
        candidate_p_item_ids: Sequence[int],
        visual_tiebreak_p_item_ids: Sequence[int] = (),
        unrepresented_p_item_ids: Sequence[int] = (),
        allow_one_substitution: bool = False,
    ) -> tuple[int, ...]:
        """Resolve a clicked title across a broad catalog-drift candidate set.

        Unlike the rendered-icon candidate path, this recovery requires the
        complete normalized title to occupy one OCR line.  That lets a newer
        arena P-item absent from the fixed gallery resolve by its authoritative
        engine-data title without allowing effect prose elsewhere in the
        detail panel to masquerade as the title. ``unrepresented_p_item_ids``
        also blocks visual tie-breaking for provisional references whose
        pixels cannot yet prove a base/``+`` identity.
        """

        candidate_ids = tuple(dict.fromkeys(candidate_p_item_ids))
        if not candidate_ids or any(
            isinstance(p_item_id, bool) or not isinstance(p_item_id, int) or p_item_id < 1
            for p_item_id in candidate_ids
        ):
            raise ArenaCatalogError("detail recovery contains no valid P-item candidate IDs")
        candidate_id_set = set(candidate_ids)
        visual_tiebreak_ids = frozenset(visual_tiebreak_p_item_ids)
        visual_tiebreak_blocked_ids = frozenset(unrepresented_p_item_ids)
        for label, values in (
            ("visual tiebreak", visual_tiebreak_ids),
            ("visual tiebreak blocked", visual_tiebreak_blocked_ids),
        ):
            if any(
                isinstance(p_item_id, bool)
                or not isinstance(p_item_id, int)
                or p_item_id < 1
                for p_item_id in values
            ):
                raise ArenaCatalogError(
                    f"detail recovery contains invalid {label} P-item IDs"
                )
        lines = {
            normalized
            for line in str(detail_text or "").splitlines()
            if (normalized := _normalise_text(line))
        }
        candidates = [
            item
            for p_item_id in candidate_ids
            if (item := self._p_items_by_id.get(p_item_id)) is not None
            and (title := _normalise_text(item.get("name")))
            and title in lines
        ]
        if candidates:
            longest = max(len(_normalise_text(item.get("name"))) for item in candidates)
            candidates = [
                item
                for item in candidates
                if len(_normalise_text(item.get("name"))) == longest
            ]
            direct_candidate_ids = {int(item["id"]) for item in candidates}
            visible_base_titles = {
                _normalise_text(item.get("name"))
                for item in candidates
                if not _normalise_text(item.get("name")).endswith("+")
            }
            if visible_base_titles:
                candidates.extend(
                    item
                    for item in self._p_items
                    if int(item["id"]) in candidate_id_set
                    and _normalise_text(item.get("name"))
                    in {f"{title}+" for title in visible_base_titles}
                )
            if len(candidates) > 1 and not any(
                int(item["id"]) in visual_tiebreak_blocked_ids
                for item in candidates
            ):
                visual_matches = [
                    item
                    for item in candidates
                    if int(item["id"]) in visual_tiebreak_ids
                    and int(item["id"]) in direct_candidate_ids
                ]
                if len(visual_matches) == 1:
                    candidates = visual_matches
            return tuple(int(item["id"]) for item in candidates)
        if not allow_one_substitution:
            return ()

        exact_titles = {
            _normalise_text(item.get("name"))
            for item in self._p_items
            if _normalise_text(item.get("name"))
        }
        recovered: list[dict[str, Any]] = []
        for line in lines:
            core = line[:-1] if line.endswith("+") else line
            if len(core) < 4 or line in exact_titles:
                continue
            matches = [
                item
                for item in self._p_items
                if (title := _normalise_text(item.get("name")))
                and len(title) == len(line)
                and title.endswith("+") == line.endswith("+")
                and sum(
                    left != right
                    for left, right in zip(title, line, strict=True)
                )
                == 1
            ]
            if (
                len(matches) == 1
                and int(matches[0]["id"]) in candidate_id_set
            ):
                recovered.append(matches[0])
        recovered = list({int(item["id"]): item for item in recovered}.values())
        if len(recovered) != 1:
            return ()
        recovered_item = recovered[0]
        recovered_title = _normalise_text(recovered_item.get("name"))
        if not recovered_title.endswith("+"):
            plus_siblings = [
                item
                for p_item_id in candidate_ids
                if (item := self._p_items_by_id.get(p_item_id)) is not None
                and _normalise_text(item.get("name")) == f"{recovered_title}+"
            ]
            if plus_siblings:
                recovered.extend(plus_siblings)
        if len(recovered) > 1 and not any(
            int(item["id"]) in visual_tiebreak_blocked_ids
            for item in recovered
        ):
            visual_matches = [
                item
                for item in recovered
                if int(item["id"]) in visual_tiebreak_ids
                and item is recovered_item
            ]
            if len(visual_matches) == 1:
                recovered = visual_matches
        return tuple(int(item["id"]) for item in recovered)

    def resolve_skill_card(self, name: str, *, upgraded: bool) -> int:
        candidates = self._cards_by_name.get(
            _normalise_skill_card_title_text(name),
            (),
        )
        candidates = tuple(card for card in candidates if card.get("upgraded") is upgraded)
        if len(candidates) != 1:
            raise ArenaCatalogError(
                f"clicked skill-card detail must resolve exactly once: name={name!r}, upgraded={upgraded}"
            )
        card_id = candidates[0].get("id")
        if isinstance(card_id, bool) or not isinstance(card_id, int) or card_id < 1:
            raise ArenaCatalogError("resolved skill-card ID is invalid")
        return card_id

    def skill_card_title(self, card_id: int) -> str:
        """Return the fixed detail title for one catalogued skill-card ID."""

        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        title = str(card.get("name", "")).strip()
        if not title:
            raise ArenaCatalogError(f"skill-card {card_id} has no fixed title")
        return title

    def is_skill_card_upgrade_pair(self, base_id: int, upgraded_id: int) -> bool:
        """Check a unique catalog pair; this does not recover an observed ID."""

        base = self._cards_by_id.get(base_id)
        upgraded = self._cards_by_id.get(upgraded_id)
        if (base is None or upgraded is None
                or base.get("upgraded") is not False
                or upgraded.get("upgraded") is not True):
            return False
        base_title = self._skill_card_display_title(base)
        upgraded_title = self._skill_card_display_title(upgraded)
        return bool(
            base_title and not base_title.endswith("+")
            and upgraded_title == base_title + "+"
            and len(self._cards_by_display_title.get(base_title, ())) == 1
            and len(self._cards_by_display_title.get(upgraded_title, ())) == 1
        )

    def skill_card_business_ids(self) -> tuple[int, ...]:
        """Return every skill-card business ID declared by the active catalog."""

        return tuple(sorted(self._cards_by_id.keys() | self._event_cards))

    def arena_skill_card_reference_required_ids(self) -> tuple[int, ...]:
        """Require arena references for cards outside the explicit L/N/T domain."""

        return self._get_arena_skill_card_eligibility().required_ids

    def _get_arena_skill_card_eligibility(self) -> ArenaSkillCardEligibility:
        if self._arena_skill_card_eligibility is None:
            self._arena_skill_card_eligibility = ArenaSkillCardEligibility(self._cards)
        return self._arena_skill_card_eligibility

    def arena_skill_card_candidates(
        self, *, plan: str, slot_index: int | None = None,
    ) -> frozenset[int]:
        """Combine the stage plan plus free cards with the repeated six-slot roles."""

        if not isinstance(plan, str) or plan not in {"sense", "logic", "anomaly"}:
            raise ArenaCatalogError(f"unsupported contest plan: {plan!r}")
        if slot_index is not None and (type(slot_index) is not int or not 0 <= slot_index <= 5):
            raise ArenaCatalogError(f"invalid arena skill-card slot index: {slot_index!r}")
        return self._get_arena_skill_card_eligibility().candidate_sets[(plan, slot_index)]

    def arena_skill_card_unknown_classification_ids(self) -> frozenset[int]:
        """Expose cards retained with at least one unproven classification facet."""

        return self._get_arena_skill_card_eligibility().unknown_ids

    def skill_card_source_type(self, card_id: int) -> str:
        """Return the authoritative deck-source class for one skill card."""

        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        source_type = card.get("sourceType")
        if not isinstance(source_type, str) or not source_type.strip():
            raise ArenaCatalogError(
                f"skill-card {card_id} has no valid sourceType"
            )
        return source_type.strip()

    @staticmethod
    def normalize_skill_card_title_text(value: object) -> str:
        """Expose the catalog's sole title normalization contract to readers."""

        return _normalise_skill_card_title_text(value)

    @staticmethod
    def _skill_card_display_title(card: Mapping[str, Any]) -> str:
        """Return the normalized title rendered by the detail overlay."""

        title = _normalise_skill_card_title_text(card.get("name"))
        if card.get("upgraded") is True and not title.endswith("+"):
            return f"{title}+"
        return title

    def skill_card_title_anchor_pattern(self, card_id: int) -> str:
        """Return one exact OCR anchor pattern with shared upgrade-mark aliases."""

        # Only the catalog defines the aliases. Match each observed row anew.
        cached = self._skill_card_title_patterns.get(card_id)
        if cached is not None:
            return cached
        aliases = self.skill_card_title_aliases(card_id)
        # A raw box can retain a catalog word boundary which exact lookup
        # compacts away. Only the complete title owns that boundary.
        raw = self.skill_card_title(card_id)
        if " " in raw or "　" in raw:
            words = tuple(_normalise_skill_card_title_text(word) for word in raw.split())
            if "".join(words) == aliases[0]:
                aliases = (" ".join(words), *aliases[1:])
        branches = []
        for alias in aliases:
            if alias.endswith("+"):
                branches.append(
                    rf"{_exact_title_anchor_branch(alias[:-1])}(?:\+|⁺|＋|﹢)?"
                )
            else:
                branches.append(_exact_title_anchor_branch(alias))
        pattern = rf"^(?:{'|'.join(branches)})$"
        self._skill_card_title_patterns[card_id] = pattern
        return pattern

    def skill_card_title_aliases(self, card_id: int) -> tuple[str, ...]:
        """Return the exact title and globally unique bounded OCR aliases."""

        if card_id not in self._cards_by_id:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        return self._skill_card_title_aliases[card_id]

    def _build_skill_card_title_aliases(self) -> dict[int, tuple[str, ...]]:
        full_title_owners: defaultdict[str, set[int]] = defaultdict(set)
        weak_title_owners: defaultdict[str, set[int]] = defaultdict(set)
        normalized_titles: dict[int, str] = {}
        terminal_note_aliases: dict[int, str] = {}
        for card_id, card in self._cards_by_id.items():
            title = _normalise_skill_card_title_text(card.get("name"))
            if not title:
                raise ArenaCatalogError(f"skill-card {card_id} has no fixed title")
            normalized_titles[card_id] = title
            full_title_owners[title].add(card_id)
            full_title_owners[self._skill_card_display_title(card)].add(card_id)
            dropped = title[1:]
            dropped_core = dropped[:-1] if dropped.endswith("+") else dropped
            # OCR can lose the single horizontal stroke of a leading 一 even
            # in a four-character title. Keep this exception confined to that
            # glyph; all aliases still need a globally unique complete row.
            if len(dropped_core) >= 4 or (
                title.startswith("一") and len(dropped_core) >= 3
            ):
                weak_title_owners[dropped].add(card_id)
                if title.startswith("一"):
                    # A leading horizontal stroke can be rendered by OCR as
                    # ASCII '-'. Keep this a complete-title alias; ordinary
                    # minus signs and exact-title rebinding stay unchanged.
                    weak_title_owners[f"-{dropped}"].add(card_id)
            # A settled detail can omit its terminal music note even when the
            # same transaction's opening frame read it. Keep every other
            # character, including the rendered upgrade mark, and require the
            # complete OCR line. Global recovery uses its own restricted index;
            # other weak aliases remain confined to the visual family.
            note = re.fullmatch(
                r"([^♪+]{3,})♪(\+?)", self._skill_card_display_title(card)
            )
            if note is not None:
                note_alias = "".join(note.groups())
                terminal_note_aliases[card_id] = note_alias
                weak_title_owners[note_alias].add(card_id)
        aliases: dict[int, tuple[str, ...]] = {}
        for card_id, title in normalized_titles.items():
            values = [title]
            dropped = title[1:]
            if (
                weak_title_owners.get(dropped) == {card_id}
                and dropped not in full_title_owners
            ):
                values.append(dropped)
            stroke_alias = f"-{dropped}"
            if (
                title.startswith("一")
                and weak_title_owners.get(stroke_alias) == {card_id}
                and stroke_alias not in full_title_owners
            ):
                values.append(stroke_alias)
            note_alias = terminal_note_aliases.get(card_id)
            if (
                note_alias is not None
                and weak_title_owners.get(note_alias) == {card_id}
                and note_alias not in full_title_owners
            ):
                values.append(note_alias)
            aliases[card_id] = tuple(values)
        return aliases

    def _skill_card_title_match_length(
        self,
        card: Mapping[str, Any],
        detail_text: str,
        *,
        allow_missing_lead_alias: bool,
    ) -> int:
        card_id = int(card["id"])
        aliases = self._skill_card_title_aliases[card_id]
        compact = _normalise_skill_card_title_text(detail_text)
        matches = [len(aliases[0])] if aliases[0] in compact else []
        if allow_missing_lead_alias:
            # A bounded OCR alias is deliberately narrower than the exact
            # title path: it must occupy one complete OCR line.  This prevents
            # effect text or an unrelated longer title from satisfying the
            # recovery merely because it contains the same substring.
            lines = {
                normalized
                for line in str(detail_text or "").splitlines()
                if (normalized := _normalise_skill_card_title_text(line))
            }
            matches.extend(
                len(alias)
                for alias in aliases[1:]
                if alias in lines
            )
        return max(matches, default=0)

    def _normal_title_has_upgraded_mark(
        self,
        card: Mapping[str, Any],
        compact: str,
    ) -> bool:
        card_id = int(card["id"])
        return any(
            not alias.endswith("+") and f"{alias}+" in compact
            for alias in self._skill_card_title_aliases[card_id]
        )

    def skill_card_candidates_for_plan(
        self,
        candidate_card_ids: Sequence[int],
        *,
        plan: str,
    ) -> tuple[int, ...]:
        """Apply the stage's authoritative plan constraint to visual candidates."""

        if plan not in {"sense", "logic", "anomaly"}:
            raise ArenaCatalogError(f"unsupported contest plan: {plan!r}")
        candidate_ids = tuple(dict.fromkeys(candidate_card_ids))
        if not candidate_ids or any(
            isinstance(card_id, bool) or not isinstance(card_id, int) or card_id < 1
            for card_id in candidate_ids
        ):
            raise ArenaCatalogError(
                "visual identity contains no valid skill-card candidate IDs"
            )
        matches = []
        for card_id in candidate_ids:
            card = self._cards_by_id.get(card_id)
            if card is None:
                raise ArenaCatalogError(
                    f"visual identity references unknown skill card {card_id}"
                )
            card_plan = str(card.get("plan", ""))
            if card_plan in {plan, "free"}:
                matches.append(card_id)
        return tuple(matches)

    def confirm_clicked_skill_card(self, detail_text: str, *, predicted_card_id: int) -> int:
        """Require the clicked detail name and icon prediction to name the same ID."""

        return self.confirm_clicked_skill_card_candidates(
            detail_text,
            candidate_card_ids=(predicted_card_id,),
        )

    def confirm_clicked_skill_card_candidates(
        self,
        detail_text: str,
        *,
        candidate_card_ids: Sequence[int],
    ) -> int:
        """Resolve one clicked title within the recognizer's visual-family IDs.

        Customized arena overlays obscure the card's normal/``+`` marker, so
        The arena custom-card recognizer deliberately returns a visual family rather than an exact
        business ID.  The clicked title is the only place where that pair may
        be resolved.  IDs outside the retrieved family are never accepted.
        """

        compact = _normalise_skill_card_title_text(detail_text)
        candidate_ids = tuple(dict.fromkeys(candidate_card_ids))
        if not candidate_ids or any(
            isinstance(card_id, bool) or not isinstance(card_id, int) or card_id < 1
            for card_id in candidate_ids
        ):
            raise ArenaCatalogError("icon prediction contains no valid skill-card candidate IDs")
        candidates = [
            card
            for card in self._cards
            if card.get("id") in candidate_ids
            and self._skill_card_title_match_length(
                card,
                detail_text,
                allow_missing_lead_alias=True,
            )
            > 0
        ]
        if not candidates:
            raise ArenaCatalogError(
                f"clicked skill-card text disagrees with icon candidates {candidate_ids!r}"
            )
        longest = max(
            self._skill_card_title_match_length(
                card,
                detail_text,
                allow_missing_lead_alias=True,
            )
            for card in candidates
        )
        candidates = [
            card
            for card in candidates
            if self._skill_card_title_match_length(
                card,
                detail_text,
                allow_missing_lead_alias=True,
            )
            == longest
        ]
        if len(candidates) == 1:
            if (
                candidates[0].get("upgraded") is False
                and self._normal_title_has_upgraded_mark(candidates[0], compact)
            ):
                raise ArenaCatalogError(
                    f"clicked skill-card text disagrees with icon candidates {candidate_ids!r}"
                )
        if len(candidates) > 1:
            names = {
                _normalise_skill_card_title_text(card.get("name"))
                for card in candidates
            }
            upgraded_states = {card.get("upgraded") for card in candidates}
            if len(names) == 1 and upgraded_states == {False, True}:
                name = next(iter(names))
                title_is_upgraded = f"{name}+" in compact
                candidates = [card for card in candidates if card.get("upgraded") is title_is_upgraded]
        if len(candidates) != 1:
            raise ArenaCatalogError(
                f"clicked skill-card detail must resolve exactly once within icon candidates {candidate_ids!r}"
            )
        return int(candidates[0]["id"])

    def confirm_clicked_skill_card_by_exact_title(self, detail_text: str) -> int:
        """Resolve one catalog card from one exact clicked-detail title line.

        The fixed visual gallery can lag behind the active RIS catalog.  In
        that case a newly added card may be projected onto an older visual
        family even though its clicked detail exposes an authoritative title.
        Rebinding is allowed only for one authoritative normalized display-title
        row selected by the caller and only when that row resolves to exactly
        one catalog ID. Embedded substrings, lossy aliases, multiple OCR rows,
        and duplicate display titles remain fail-closed.

        Some upstream rows keep the same raw ``name`` for the normal and
        upgraded IDs.  The detail overlay renders ``+`` for the upgraded row,
        so the active catalog's ``upgraded`` flag is part of the display-title
        key instead of relying on a fixed list of known card IDs.
        """

        lines = tuple(
            normalized
            for line in str(detail_text or "").splitlines()
            if (normalized := _normalise_skill_card_title_text(line))
        )
        if len(lines) != 1:
            raise ArenaCatalogError(
                "clicked skill-card exact title requires one authoritative OCR line"
            )
        (title_line,) = lines
        candidates = self._cards_by_display_title.get(title_line, ())
        if len(candidates) != 1:
            raise ArenaCatalogError(
                "clicked skill-card exact title must resolve exactly once "
                "across the active catalog"
            )
        card_id = candidates[0].get("id")
        if isinstance(card_id, bool) or not isinstance(card_id, int) or card_id < 1:
            raise ArenaCatalogError("resolved skill-card ID is invalid")
        return card_id

    def confirm_clicked_skill_card_by_terminal_note_title(self, detail_text: str) -> int:
        """Recover only one globally unique omitted terminal music note.

        The caller must first prove a new popup title row from frame geometry
        and source-page text. This is not a general weak-title lookup: exact
        names, other missing characters and joined OCR lines cannot enter it.
        """
        lines = tuple(
            normalized
            for line in str(detail_text or "").splitlines()
            if (normalized := _normalise_skill_card_title_text(line))
        )
        if len(lines) == 1:
            card_id = self._skill_card_terminal_note_titles.get(lines[0])
            if card_id is not None:
                return card_id
        raise ArenaCatalogError(
            "clicked skill-card terminal-note title requires one globally unique OCR line"
        )

    def recover_skill_card_title_one_character(self, detail_text: str) -> int:
        """Recover one unique display title after exact matching has failed.

        This is opt-in and only for a whole, geometrically proven popup title.
        Do not apply to body text, joined rows, upgrade marks or visual Top-K.
        """
        lines = str(detail_text or "").strip().splitlines()
        if len(lines) != 1:
            raise ArenaCatalogError("skill_card_title_unrecognized: expected one complete title row")
        observed = _normalise_skill_card_title_text(lines[0])
        if observed in self._cards_by_display_title:
            raise ArenaCatalogError("skill_card_title_unrecognized: exact title must use exact matching")
        if self._skill_card_title_recovery_index is None:
            self._skill_card_title_recovery_index = SkillCardTitleRecoveryIndex({
                title: tuple(int(card["id"]) for card in cards)
                for title, cards in self._cards_by_display_title.items()
            })
        candidates = self._skill_card_title_recovery_index.candidates(observed)
        if len(candidates) != 1:
            reason = "ambiguous" if candidates else "unrecognized"
            raise ArenaCatalogError(
                f"skill_card_title_{reason}: one-character recovery for {observed!r} "
                f"has candidates {candidates!r}"
            )
        return candidates[0]

    def confirm_clicked_customizable_skill_card(
        self,
        detail_text: str,
        *,
        expected_count: int,
    ) -> int:
        """Resolve one clicked customizable card from its authoritative title.

        This is a fail-closed fallback for cases where the icon recognizer's
        Top-K family missed the card.  It is only valid after a positive badge
        count has already authorized the detail click, and only considers
        bundled cards that admit at least one legal group with that count.
        """

        if (
            isinstance(expected_count, bool)
            or not isinstance(expected_count, int)
            or expected_count < 1
        ):
            raise ArenaCatalogError(
                "clicked customizable-card fallback requires a positive badge count"
            )
        compact = _normalise_skill_card_title_text(detail_text)
        candidates = [
            card
            for card in self._cards
            if self._skill_card_title_match_length(
                card,
                detail_text,
                allow_missing_lead_alias=False,
            )
            > 0
            and self.legal_customization_groups(
                int(card["id"]),
                expected_count=expected_count,
            )
        ]
        if candidates:
            longest = max(
                self._skill_card_title_match_length(
                    card,
                    detail_text,
                    allow_missing_lead_alias=False,
                )
                for card in candidates
            )
            candidates = [
                card
                for card in candidates
                if self._skill_card_title_match_length(
                    card,
                    detail_text,
                    allow_missing_lead_alias=False,
                )
                == longest
            ]
        if len(candidates) != 1:
            raise ArenaCatalogError(
                "clicked customizable skill-card title must resolve exactly once "
                f"for badge count {expected_count}"
            )
        return int(candidates[0]["id"])

    def confirm_clicked_customizable_skill_card_without_badge_count(
        self,
        detail_text: str,
    ) -> int:
        """Resolve a unique customizable title without trusting its face digit.

        The caller must already have authorized a bounded detail click from
        independent badge-presence evidence. This fallback only repairs an
        icon-family miss; it never decides whether a card should be clicked.
        """

        compact = _normalise_skill_card_title_text(detail_text)
        candidates = [
            card
            for card in self._cards
            if self._skill_card_title_match_length(
                card,
                detail_text,
                allow_missing_lead_alias=False,
            )
            > 0
            and self.available_customization_ids(int(card["id"]))
        ]
        if candidates:
            longest = max(
                self._skill_card_title_match_length(
                    card,
                    detail_text,
                    allow_missing_lead_alias=False,
                )
                for card in candidates
            )
            candidates = [
                card
                for card in candidates
                if self._skill_card_title_match_length(
                    card,
                    detail_text,
                    allow_missing_lead_alias=False,
                )
                == longest
            ]
        if len(candidates) > 1:
            names = {
                _normalise_skill_card_title_text(card.get("name"))
                for card in candidates
            }
            upgraded_states = {card.get("upgraded") for card in candidates}
            if len(names) == 1 and upgraded_states == {False, True}:
                name = next(iter(names))
                title_is_upgraded = f"{name}+" in compact
                candidates = [
                    card
                    for card in candidates
                    if card.get("upgraded") is title_is_upgraded
                ]
        if len(candidates) != 1:
            raise ArenaCatalogError(
                "clicked customizable skill-card title must resolve exactly once "
                "without a badge-count constraint"
            )
        return int(candidates[0]["id"])

    def available_customization_ids(self, card_id: int) -> tuple[int, ...]:
        """Return the version-matched engine customization IDs for one card."""

        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(f"skill-card ID is absent from the bundled catalog: {card_id}")
        return tuple(
            int(value)
            for value in str(card.get("availableCustomizations", "")).split(",")
            if value
        )

    def maximum_customization_count(self, card_id: int) -> int:
        """Return the largest legal badge count for one card."""

        available = self.available_customization_ids(card_id)
        catalog_maximum = sum(int(self._customizations[item]["max"]) for item in available)
        rarity = self._cards_by_id[card_id].get("rarity")
        rarity_maximum = {"R": 3, "SR": 2, "SSR": 2, "L": 2}.get(rarity) if isinstance(rarity, str) else None
        return min(catalog_maximum, rarity_maximum) if rarity_maximum is not None else catalog_maximum

    def legal_customization_groups(
        self,
        card_id: int,
        *,
        expected_count: int,
    ) -> tuple[dict[str, int], ...]:
        """Enumerate engine-ready groups whose selected levels sum to the badge count."""

        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0:
            raise ArenaCatalogError("expected customization count must be a non-negative integer")
        if expected_count > self.maximum_customization_count(card_id):
            return ()
        available = self.available_customization_ids(card_id)
        if not available:
            return ({},) if expected_count == 0 else ()
        levels = [range(int(self._customizations[customization_id]["max"]) + 1) for customization_id in available]
        return tuple(
            {
                str(customization_id): count
                for customization_id, count in zip(available, counts, strict=True)
                if count
            }
            for counts in itertools.product(*levels)
            if sum(counts) == expected_count
        )

    def customization_resolution_requires_confirmation(
        self,
        card_id: int,
        *,
        expected_count: int,
    ) -> bool:
        """Return whether one badge count still admits multiple engine states.

        A single OCR read is sufficient when the static catalog proves that the
        observed count maps to exactly one customization group.  When two or
        more groups share that count, the final-effect OCR is the only
        discriminator and must be confirmed from a fresh frame.
        """

        return len(
            self.legal_customization_groups(
                card_id,
                expected_count=expected_count,
            )
        ) > 1

    def customization_evidence_inventory(
        self,
    ) -> tuple[CustomizationEvidenceInventoryEntry, ...]:
        """Enumerate every legal zero and positive customization state.

        This is the G1 coverage surface for the fixed ``gakumas-data``
        revision.  A state is never left unclassified: unknown detail DSL is
        explicitly assigned the fail-closed carrier, while generic cost and
        structural omissions are separated from ordinary rendered effects.
        """

        entries: list[CustomizationEvidenceInventoryEntry] = []
        for card_id, card in sorted(self._cards_by_id.items()):
            available = self.available_customization_ids(card_id)
            if not available:
                continue
            maximum_total = self.maximum_customization_count(card_id)
            unsupported = tuple(
                customization_id
                for customization_id in available
                if self._cached_effective_detail_matcher(card, customization_id) is None
            )
            legacy_partial = tuple(
                customization_id
                for customization_id in available
                if (contract := _added_action_contract(self._customizations[customization_id]))
                is not None and contract[2] == "legacy_partial"
            )
            for expected_count in range(maximum_total + 1):
                legal_groups = self.legal_customization_groups(
                    card_id,
                    expected_count=expected_count,
                )
                for group in legal_groups:
                    carriers: set[str] = set()
                    if len(legal_groups) == 1:
                        carriers.add("catalog_unique")
                    if unsupported:
                        carriers.add("unsupported_fail_closed")
                    for customization_id in available:
                        carrier = self._customization_evidence_carrier(
                            card,
                            customization_id,
                            group.get(str(customization_id), 0),
                            group,
                        )
                        carriers.add(carrier)
                    entries.append(
                        CustomizationEvidenceInventoryEntry(
                            card_id=card_id,
                            expected_count=expected_count,
                            group=tuple(sorted(group.items())),
                            carriers=tuple(sorted(carriers)),
                            unsupported_customization_ids=unsupported,
                            legacy_partial_customization_ids=legacy_partial,
                        )
                    )
        return tuple(entries)

    def _customization_evidence_carrier(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        level: int,
        group: Mapping[str, int],
    ) -> str:
        definition = self._customizations[customization_id]
        if self._cached_effective_detail_matcher(card, customization_id) is None:
            return "unsupported_fail_closed"
        addition = _added_action_contract(definition)
        if (
            addition is not None and addition[2] == "literal_addition"
            and addition[1] in _all_literal_integer_increments(card.get("actions"), addition[0])
        ):
            # Only the extra physical row supplies positive evidence. A single
            # base occurrence never proves that an addition is absent.
            return "detail_positive" if level > 0 else "badge_constraint_only"
        if self._pure_generic_cost_delta(customization_id) is not None:
            return "card_face_generic_cost"
        if _normalise_text(definition.get("actions")) == "upgradeHand":
            if self._upgrade_hand_detail_signature(card, "") is None:
                return "badge_constraint_only"
            return "detail_positive" if level > 0 else "no_direct_zero_evidence"
        if level == 0:
            return (
                "visible_baseline"
                if self._customization_has_visible_baseline(
                    card,
                    customization_id,
                )
                else "no_direct_zero_evidence"
            )
        if level > 0:
            descriptor = self._typed_cost_descriptor(card)
            if descriptor is not None and customization_id in descriptor[2]:
                if (
                    self._effective_typed_cost(
                        group,
                        base_value=descriptor[1],
                        deltas=descriptor[2],
                    )
                    == 0
                ):
                    return "structural_omission"
            if definition.get("limit") == 0 and card.get("limit") == 1:
                return "structural_omission"
        return "detail_positive"

    def _customization_has_visible_baseline(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> bool:
        definition = self._customizations[customization_id]
        descriptor = self._typed_cost_descriptor(card)
        if descriptor is not None and customization_id in descriptor[2]:
            return True
        scalar_fields = (
            "goodConditionTurns",
            "goodImpressionTurns",
            "perfectConditionTurns",
            "concentration",
            "genki",
            "motivation",
            "fullPowerCharge",
            "halfCostTurns",
            "score",
        )
        maximum = int(definition["max"])
        for field in scalar_fields:
            if any(
                _direct_prestage_target_this_increment(definition.get("effects"), field, level)
                is not None
                for level in range(1, maximum + 1)
            ):
                return _first_integer_increment(card.get("actions"), field) is not None
        if self._named_action_threshold_descriptor(card, customization_id) is not None:
            return True
        if (
            "g.scoreByGoodImpressionTurns+=" in str(definition.get("effects", ""))
            and "score+=goodImpressionTurns*" not in str(card.get("actions", ""))
        ):
            return self._good_impression_score_coefficient(card) is not None
        return definition.get("limit") == 0 and card.get("limit") == 1

    def generic_cost_hypotheses(
        self,
        card_id: int,
    ) -> tuple[int, int] | None:
        """Return the only two card-face costs allowed by the fixed DSL."""
        definition = self._generic_cost_definition(card_id)
        return definition[1] if definition is not None else None

    def _generic_cost_definition(self, card_id: int) -> tuple[int, tuple[int, int]] | None:
        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        generic = tuple(
            (customization_id, delta)
            for customization_id in self.available_customization_ids(card_id)
            if (delta := self._pure_generic_cost_delta(customization_id)) is not None
        )
        if not generic:
            return None
        if len(generic) != 1:
            raise ArenaCatalogError(
                f"card {card_id} has multiple generic-cost customizations "
                f"{tuple(customization_id for customization_id, _delta in generic)!r}"
            )
        customization_id, delta = generic[0]
        base_match = re.fullmatch(
            r"(?:cost|stamina)-=([0-9]+)",
            str(card.get("cost", "")),
        )
        if base_match is None:
            raise ArenaCatalogError(
                f"card {card_id} generic-cost DSL has no visible card-face hypothesis"
            )
        base_value = int(base_match.group(1))
        customized_value = max(0, base_value - delta)
        if customized_value == base_value:
            raise ArenaCatalogError(
                f"card {card_id} generic-cost hypotheses are not distinguishable"
            )
        return customization_id, (base_value, customized_value)

    def validate_generic_cost_fallback_pair(
        self,
        card_id: int,
        *,
        generic_customization_id: int,
        unenhanced: Mapping[str, int],
        enhanced: Mapping[str, int],
        cost_hypotheses: Sequence[int],
        observed_badge_count: int | None,
    ) -> None:
        """Revalidate a serialized generic-cost bound against this catalog."""

        mappings_valid = all(
            isinstance(group, Mapping)
            and all(
                isinstance(key, str)
                and key.isdigit()
                and str(int(key)) == key
                and not isinstance(level, bool)
                and isinstance(level, int)
                and level > 0
                for key, level in group.items()
            )
            for group in (unenhanced, enhanced)
        )
        hypotheses_valid = (
            isinstance(cost_hypotheses, Sequence)
            and not isinstance(cost_hypotheses, (str, bytes))
            and len(cost_hypotheses) == 2
            and all(
                not isinstance(value, bool) and isinstance(value, int) and value >= 0
                for value in cost_hypotheses
            )
        )
        observed_valid = observed_badge_count is None or (
            not isinstance(observed_badge_count, bool)
            and isinstance(observed_badge_count, int)
            and observed_badge_count > 0
        )
        if (
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
            or card_id < 1
            or isinstance(generic_customization_id, bool)
            or not isinstance(generic_customization_id, int)
            or generic_customization_id < 1
            or not mappings_valid
            or not hypotheses_valid
            or not observed_valid
        ):
            raise ArenaCatalogError("generic-cost fallback pair has invalid types")

        available = self.available_customization_ids(card_id)
        generic_ids = tuple(
            customization_id
            for customization_id in available
            if self._pure_generic_cost_delta(customization_id) is not None
        )
        if generic_ids != (generic_customization_id,):
            raise ArenaCatalogError(
                f"card {card_id} does not bind generic-cost customization {generic_customization_id}"
            )
        expected_hypotheses = self.generic_cost_hypotheses(card_id)
        if expected_hypotheses is None or tuple(cost_hypotheses) != expected_hypotheses:
            raise ArenaCatalogError(
                f"card {card_id} generic-cost hypotheses do not match the catalog"
            )
        generic_key = str(generic_customization_id)
        expected_enhanced = dict(unenhanced)
        expected_enhanced[generic_key] = 1
        if generic_key in unenhanced or dict(enhanced) != expected_enhanced:
            raise ArenaCatalogError(
                f"card {card_id} fallback pair is not the catalog generic-cost bit"
            )
        for label, group in (("unenhanced", unenhanced), ("enhanced", enhanced)):
            legal = self.legal_customization_groups(
                card_id,
                expected_count=sum(group.values()),
            )
            if dict(group) not in legal:
                raise ArenaCatalogError(
                    f"card {card_id} {label} fallback state is not catalog-legal"
                )
        if observed_badge_count is not None and observed_badge_count not in {
            sum(unenhanced.values()),
            sum(enhanced.values()),
        }:
            raise ArenaCatalogError(
                f"card {card_id} observed badge count is outside the fallback pair"
            )

    def card_face_cost_descriptor(self, card_id: int) -> tuple[str, int] | None:
        """Return the rendered generic/stamina cost kind and base value."""

        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        match = re.fullmatch(
            r"(cost|stamina)-=([0-9]+)",
            str(card.get("cost", "")),
        )
        if match is None:
            return None
        return match.group(1), int(match.group(2))

    def generic_cost_card_ids(self) -> tuple[int, ...]:
        """Return every card whose fixed DSL changes the card-face cost."""

        return tuple(
            card_id
            for card_id in sorted(self._cards_by_id)
            if self.generic_cost_hypotheses(card_id) is not None
        )

    def _observed_generic_cost(
        self, card_id: int, frame_values: Sequence[int | None],
    ) -> tuple[str, tuple[int, int], int]:
        definition = self._generic_cost_definition(card_id)
        if definition is None:
            raise ArenaCatalogError(
                f"card {card_id} has no generic-cost customization to certify"
            )
        customization_id, hypotheses = definition
        if any(value is not None and value not in hypotheses for value in frame_values):
            raise ArenaCatalogError("generic-cost evidence contains a value outside the card's hypotheses")
        try:
            observed_cost = majority_generic_cost_value(frame_values)
        except GenericCostReferenceError as error:
            raise ArenaCatalogError(str(error)) from error
        return str(customization_id), hypotheses, observed_cost

    def certify_card_face_generic_cost(
        self,
        card_id: int,
        *,
        resolved: Mapping[str, int],
        frame_values: Sequence[int | None],
    ) -> str:
        """Require a majority of stable card-face reads to match the legal group."""

        key, hypotheses, observed_cost = self._observed_generic_cost(card_id, frame_values)
        selected_level = int(resolved.get(key, 0))
        if selected_level not in (0, 1):
            raise ArenaCatalogError(
                f"card {card_id} generic-cost level is invalid: {selected_level}"
            )
        expected_value = hypotheses[selected_level]
        if observed_cost != expected_value:
            raise ArenaCatalogError(
                f"card {card_id} card-face cost {observed_cost} disagrees with "
                f"resolved generic-cost level {selected_level} (expected {expected_value})"
            )
        return "card_face_generic_cost_unique"

    def effective_customization_evidence_mode(
        self,
        card_id: int,
        detail_text: str,
        *,
        expected_count: int,
        resolved: Mapping[str, int],
    ) -> str:
        """Classify whether visible positive effects uniquely prove a group.

        ``catalog_unique`` means the supplied total has one legal group. The
        caller must distinguish a badge observation from a total inferred
        from the group itself. ``positive_unique`` is selected by one or
        more explicitly rendered customized values or explicitly
        rendered unchanged baseline values that exclude another legal group. A
        ``negative_dependent`` result still relies on a missing or unchanged
        row. The caller must distinguish UI-defined omissions from effects
        that need other evidence.
        """
        self._validate_added_numeric_effects(card_id, detail_text)
        self._validate_partial_optional_effects(card_id, detail_text)

        legal_groups = self.legal_customization_groups(
            card_id,
            expected_count=expected_count,
        )
        normalized_resolved = {
            str(key): int(value)
            for key, value in resolved.items()
            if int(value) > 0
        }
        if normalized_resolved not in legal_groups:
            raise ArenaCatalogError(
                f"resolved customizations are not legal for card {card_id} "
                f"and badge count {expected_count}: {normalized_resolved!r}"
            )
        if len(legal_groups) == 1:
            return "catalog_unique"

        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        compact = _normalise_effect_text(detail_text)
        typed_cost_candidates = self._visible_typed_cost_groups(
            card,
            compact,
            legal_groups,
        )
        if typed_cost_candidates == (normalized_resolved,):
            return "positive_unique"
        visible_levels: dict[int, frozenset[int]] = {}
        for customization_id in self.available_customization_ids(card_id):
            matcher = self._cached_effective_detail_matcher(card, customization_id)
            if matcher is None:
                return "negative_dependent"
            maximum = int(self._customizations[customization_id]["max"])
            zero_matches = matcher(compact, 0)
            visible_levels[customization_id] = frozenset(
                (
                    (0,)
                    if zero_matches
                    and self._zero_signature_is_visible(
                        card,
                        customization_id,
                        compact,
                    )
                    else ()
                )
                + tuple(
                    level
                    for level in range(1, maximum + 1)
                    if not zero_matches
                    and matcher(compact, level)
                    and self._positive_signature_is_visible(
                        card,
                        customization_id,
                        compact,
                        level,
                        resolved=normalized_resolved,
                    )
                )
            )
        if not any(visible_levels.values()):
            return "negative_dependent"
        candidates = tuple(
            group
            for group in legal_groups
            if all(
                not visible_levels[customization_id]
                or group.get(str(customization_id), 0)
                in visible_levels[customization_id]
                for customization_id in visible_levels
            )
        )
        return (
            "positive_unique"
            if candidates == (normalized_resolved,)
            else "negative_dependent"
        )

    def has_structural_omission(
        self, card_id: int, resolved: Mapping[str, int],
    ) -> bool:
        """Identify groups that use a catalogued zero-cost or limit omission."""
        card = self._cards_by_id.get(card_id)
        return card is not None and any(
            level > 0 and self._customization_evidence_carrier(card, int(identifier), level, resolved)
            == "structural_omission"
            for identifier, level in resolved.items()
        )

    def _assert_typed_detail_cost_atoms(
        self, card_id: int, atoms: Sequence[str], *, expected_cost: int | None = None,
    ) -> None:
        descriptor = self._typed_cost_descriptor(self._cards_by_id.get(card_id, {}))
        if descriptor is None:
            return
        label, base_cost, _ = descriptor
        invalid_suffix = r"[+.%％,−/×÷秒-]|回|囘|倍|以上|以下"
        if label not in {"好調消費", "好印象消費", "絶好調消費"}:
            invalid_suffix += r"|ターン"
        pattern = _numeric_effect_label_pattern(label) + r"([+−-]?[0-9]+)"
        costs = set()
        for text in atoms:
            atom = _normalise_effect_text(text)
            for marker in re.finditer(pattern, atom):
                value = marker.group(1)
                if not value.isdecimal() or int(value) > base_cost or re.match(invalid_suffix, atom[marker.end():]):
                    raise StructuralOmissionFieldConflict(f"card {card_id} detail has a conflicting typed cost")
                costs.add(int(value))
        if len(costs) > 1 or (expected_cost is not None and costs - {expected_cost}):
            raise StructuralOmissionFieldConflict(f"card {card_id} detail has a conflicting typed cost")

    def certify_structural_omission_evidence(
        self,
        card_id: int,
        *,
        full_detail_text: str,
        effect_roi_text: str | None,
        expected_count: int,
        resolved: Mapping[str, int],
        generic_cost_frame_values: Sequence[int | None] | None = None,
        effect_roi_title_bound: bool = False,
        full_detail_title_proof: _DetailIdentityProof | None = None,
    ) -> str:
        """Certify selected UI-defined omissions or independent costs.

        A typed cost reduced to zero and a removed once-per-stage footer are
        intentionally omitted by the contest detail UI. Absence alone is not
        evidence: both the full detail OCR and the independently enlarged
        effect ROI must contain the card title and every derivable invariant
        action anchor when structural omission evidence is required. The full
        detail pass binds the exact card title. A transaction-verified title
        proof may preserve a previously established unique one-character
        recovery of that whole row; it cannot supply body or cost evidence.
        When the caller used a fixed
        ROI, that ROI must repeat the title before absence inside the effect
        panel can be evidence. A ROI geometrically constructed from the unique
        exact title anchor may instead carry ``effect_roi_title_bound=True``;
        invariant action anchors are still mandatory. Every selected
        customization must then be either one of
        those certified omissions, have its own explicitly rendered positive
        signature, or be backed by an independently certified three-frame
        card-face generic-cost value. A customization indistinguishable from
        an identical base action (for example, another ``upgradeHand`` when
        the base already contains it) remains fail-closed.

        A missing ROI argument value (None) selects native omission handling.
        The accepted title and a recognized body anchor bind that observation.
        Unseen features are absent for the UI-defined omissions in this mode.
        """
        native_omission = effect_roi_text is None
        if effect_roi_text is None:
            effect_roi_text = ""
        self._validate_added_numeric_effects(card_id, full_detail_text)
        self._validate_added_numeric_effects(card_id, effect_roi_text)
        self._validate_partial_optional_effects(card_id, _OCR_EFFECT_VIEW_BOUNDARY.join((full_detail_text, effect_roi_text)))

        legal_groups = self.legal_customization_groups(
            card_id,
            expected_count=expected_count,
        )
        normalized_resolved = {
            str(key): int(value)
            for key, value in resolved.items()
            if int(value) > 0
        }
        if normalized_resolved not in legal_groups:
            raise ArenaCatalogError(
                f"resolved customizations are not legal for card {card_id} "
                f"and badge count {expected_count}: {normalized_resolved!r}"
            )
        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        full_compact = _normalise_effect_text(full_detail_text)
        roi_compact = _normalise_effect_text(effect_roi_text)
        full_title_compact = _normalise_skill_card_title_text(full_detail_text)
        roi_title_compact = _normalise_skill_card_title_text(effect_roi_text)
        title = _normalise_skill_card_title_text(card.get("name"))
        anchors = self._detail_coverage_anchors(card, normalized_resolved)
        descriptor = self._typed_cost_descriptor(card)
        typed_label = descriptor[0] if descriptor is not None else None
        typed_deltas = descriptor[2] if descriptor is not None else {}
        effective_typed_cost = (
            self._effective_typed_cost(
                normalized_resolved,
                base_value=descriptor[1],
                deltas=typed_deltas,
            )
            if descriptor is not None
            else None
        )
        selected_generic_costs = tuple(
            int(customization_text)
            for customization_text, level in normalized_resolved.items()
            if int(level) > 0
            and self._pure_generic_cost_delta(int(customization_text)) is not None
        )
        selected_structural_omissions = tuple(
            customization_id
            for customization_text, level in normalized_resolved.items()
            if int(level) > 0
            for customization_id in (int(customization_text),)
            if (
                customization_id in typed_deltas
                and effective_typed_cost == 0
            )
            or (
                self._customizations[customization_id].get("limit") == 0
                and card.get("limit") == 1
            )
        )
        field_atoms = tuple(
            _normalise_effect_text(atom)
            for view in (full_detail_text, effect_roi_text)
            for separate_view in view.split(_OCR_EFFECT_VIEW_BOUNDARY)
            for atom in separate_view.splitlines()
        )
        evidence_sources = (full_compact,) if native_omission else (full_compact, roi_compact)
        if (native_omission or selected_structural_omissions) and typed_label is not None:
            self._assert_typed_detail_cost_atoms(card_id, field_atoms, expected_cost=effective_typed_cost)
        selected_limit_omission = card.get("limit") == 1 and any(
            self._customizations[identifier].get("limit") == 0 for identifier in selected_structural_omissions
        )
        if selected_limit_omission:
            limit_label = r"試験[・·]?ステージ中"
            if any(re.search(limit_label + r"[+−-]?[0-9]+[回囘]", atom) for atom in field_atoms):
                raise StructuralOmissionFieldConflict(f"card {card_id} detail has a visible once-per-stage limit")
            if any(re.search(limit_label + r"(?=[0-9()回囘+−-]|$)", atom) for atom in field_atoms):
                raise StructuralOmissionFieldUnreadable(f"card {card_id} detail has an unreadable once-per-stage limit")
        if native_omission and not selected_structural_omissions:
            raise ArenaCatalogError(f"card {card_id} has no UI-defined omission for native confirmation")
        if not anchors and (
            selected_structural_omissions or not selected_generic_costs
        ):
            raise ArenaCatalogError(
                f"card {card_id} lacks an invariant action anchor for omission coverage"
            )
        recovered_title_visible = False
        if title and title not in full_title_compact and isinstance(full_detail_title_proof, _DetailIdentityProof):
            proof = full_detail_title_proof
            observed = _normalise_skill_card_title_text(proof.title)
            lines = tuple(_normalise_skill_card_title_text(line) for line in full_detail_text.splitlines())
            if (proof.card_id == card_id and lines.count(observed) == 1
                    and not any(line in self._cards_by_display_title for line in lines)
                    and len(proof.detail_images) == len(proof.capture_started_at) == 1
                    and proof.contact_released_at < proof.capture_started_at[0]):
                try:
                    recovered_title_visible = self.recover_skill_card_title_one_character(proof.title) == card_id
                except ArenaCatalogError:
                    pass
        if not title or (title not in full_title_compact and not recovered_title_visible):
            raise ArenaCatalogError(
                f"card {card_id} full detail OCR lacks the exact title anchor"
            )
        roi_upgraded_title = (
            title.endswith("+")
            and title in full_title_compact
            and title[:-1] in roi_title_compact
        )
        if (
            selected_structural_omissions
            and not native_omission
            and title not in roi_title_compact
            and not roi_upgraded_title
            and not effect_roi_title_bound
        ):
            raise ArenaCatalogError(
                f"card {card_id} effect ROI OCR lacks the exact title anchor"
            )
        if native_omission:
            if not any(
                self._detail_coverage_anchor_present(card, normalized_resolved, anchor, full_compact)
                for anchor in anchors
            ):
                raise ArenaCatalogError(f"card {card_id} native detail OCR lacks a recognized body anchor")
        else:
            # The enlarged ROI is the coverage channel for the two-view path.
            # Keep row searches within each view rather than joining their text.
            roi_missing = tuple(
                anchor
                for anchor in anchors
                if not self._detail_roi_coverage_anchor_present(
                    card, normalized_resolved, anchor, full_compact=full_compact, roi_compact=roi_compact,
                )
            )
            if roi_missing and not any(
                self._detail_counted_score_anchor_present(card, normalized_resolved, anchor, roi_compact)
                for anchor in anchors
            ):
                raise ArenaCatalogError(
                    f"card {card_id} effect ROI OCR lacks invariant anchors {roi_missing!r}"
                )
            uncovered_full_missing = tuple(
                anchor
                for anchor in anchors
                if not any(
                    self._detail_coverage_anchor_present(card, normalized_resolved, anchor, compact)
                    for compact in evidence_sources
                )
            )
            if uncovered_full_missing:
                raise ArenaCatalogError(
                    f"card {card_id} covered detail OCR lacks invariant anchors {uncovered_full_missing!r}"
                )
        certified_omissions = 0
        certified_generic_costs = 0
        for customization_text, level in normalized_resolved.items():
            customization_id = int(customization_text)
            definition = self._customizations[customization_id]
            generic_cost = self._pure_generic_cost_delta(customization_id) is not None
            if generic_cost and generic_cost_frame_values is not None:
                self.certify_card_face_generic_cost(
                    card_id,
                    resolved=normalized_resolved,
                    frame_values=generic_cost_frame_values,
                )
                certified_generic_costs += 1
                continue
            typed_cost_omitted = (
                customization_id in typed_deltas
                and effective_typed_cost == 0
                and typed_label is not None
                and typed_label not in full_compact
                and typed_label not in roi_compact
            )
            once_footer_omitted = (
                definition.get("limit") == 0
                and card.get("limit") == 1
            )
            if typed_cost_omitted or once_footer_omitted:
                certified_omissions += 1
                continue
            matcher = self._cached_effective_detail_matcher(card, customization_id)
            channel_has_positive_signature = matcher is not None and any(
                not matcher(compact, 0)
                and matcher(compact, int(level))
                and self._positive_signature_is_visible(
                    card,
                    customization_id,
                    compact,
                    int(level),
                    resolved=normalized_resolved,
                )
                for compact in evidence_sources
            )
            if not channel_has_positive_signature:
                raise ArenaCatalogError(
                    f"card {card_id} selected customization {customization_id} "
                    "has neither a certified structural omission nor an explicit "
                    "positive signature"
                )
        if certified_omissions < 1 and certified_generic_costs < 1:
            raise ArenaCatalogError(
                f"card {card_id} has no selected external evidence to certify"
            )
        if native_omission:
            if not certified_omissions:
                raise ArenaCatalogError(f"card {card_id} native detail contradicts the proposed omissions")
            return "native_omission_unique"
        if certified_omissions and certified_generic_costs:
            return "external_evidence_unique"
        if certified_generic_costs:
            return "card_face_generic_cost_unique"
        return "structural_omission_unique"

    def _visible_typed_cost_groups(
        self,
        card: Mapping[str, Any],
        compact: str,
        legal_groups: Sequence[Mapping[str, int]],
    ) -> tuple[Mapping[str, int], ...]:
        descriptor = self._typed_cost_descriptor(card)
        if descriptor is None:
            return ()
        label, base_value, deltas = descriptor
        match = re.search(rf"{_numeric_effect_label_pattern(label)}([0-9]+)", compact)
        if match is None:
            return ()
        observed = int(match.group(1))
        return tuple(
            group
            for group in legal_groups
            if self._effective_typed_cost(
                group,
                base_value=base_value,
                deltas=deltas,
            )
            == observed
        )

    def _typed_cost_descriptor(
        self,
        card: Mapping[str, Any],
    ) -> tuple[str, int, Mapping[int, int]] | None:
        typed_cost = re.fullmatch(
            r"(concentration|cost|stamina|fullPowerCharge|goodConditionTurns|goodImpressionTurns|motivation|perfectConditionTurns)-=([0-9]+)",
            str(card.get("cost", "")),
        )
        if typed_cost is None:
            return None
        labels = {
            "concentration": "集中消費",
            "cost": "体力消費",
            "stamina": "体力消費",
            "fullPowerCharge": "全力値消費",
            "goodConditionTurns": "好調消費",
            "goodImpressionTurns": "好印象消費",
            "motivation": "やる気消費",
            "perfectConditionTurns": "絶好調消費",
        }
        deltas: dict[int, int] = {}
        for customization_id in (
            int(value)
            for value in str(card.get("availableCustomizations", "")).split(",")
            if value
        ):
            match = re.search(
                r"g\.typedCost\+=([0-9]+)",
                str(self._customizations[customization_id].get("effects", "")),
            )
            if match is not None:
                deltas[customization_id] = int(match.group(1))
        if not deltas:
            return None
        return labels[typed_cost.group(1)], int(typed_cost.group(2)), deltas

    @staticmethod
    def _effective_typed_cost(
        group: Mapping[str, int],
        *,
        base_value: int,
        deltas: Mapping[int, int],
    ) -> int:
        return max(
            0,
            base_value
            - sum(
                delta * int(group.get(str(customization_id), 0))
                for customization_id, delta in deltas.items()
            ),
        )

    def _detail_coverage_anchors(
        self,
        card: Mapping[str, Any],
        resolved: Mapping[str, int],
    ) -> tuple[str, ...]:
        actions = str(card.get("actions", ""))
        anchors: list[str] = []
        scalar_labels = {
            "goodConditionTurns": ("好調", "ターン"),
            "goodImpressionTurns": ("好印象+", ""),
            "perfectConditionTurns": ("絶好調", "ターン"),
            "concentration": ("集中+", ""),
            "genki": ("元気+", ""),
            "motivation": ("やる気+", ""),
            "fullPowerCharge": ("全力値+", ""),
            "score": ("スコア+", ""),
        }
        for field, (prefix, suffix) in scalar_labels.items():
            base_values = _all_integer_increments(actions, field)
            if not base_values:
                continue
            selected_delta = self._selected_direct_growth_increment(resolved, field)
            sections = _card_used_scalar_sections(actions, field)
            anchors.extend(
                f"{prefix}{value + selected_delta}{suffix}"
                for value in (
                    sections[0] if sections is not None else base_values
                )
            )
            if sections is not None:
                anchors.extend(f"{prefix}{value}{suffix}" for value in sections[1])
        score_by_genki = re.search(
            r"score\+=genki\*([0-9]+(?:\.[0-9]+)?)",
            actions,
        )
        if score_by_genki is not None:
            percent = int(round(float(score_by_genki.group(1)) * 100))
            anchors.append(f"元気の{percent}%分スコア")
        if re.search(
            r"(?:^|[;{])cardUsesRemaining\+=1(?:[;}]|$)",
            _normalise_text(actions),
        ):
            # Narrow detail OCR may split or drop the trailing ``追加`` while
            # preserving the action row's stable semantic prefix and +1.
            # Other title/action/limit anchors are still required together.
            anchors.append("スキルカード使用数")
        if re.search(r"(?:^|;)turnsRemaining\+=1(?:;|$)", _normalise_text(actions)):
            anchors.append("ターン追加")
        if re.search(r"(?:^|;)drawCard(?:;|$)", _normalise_text(actions)):
            anchors.append("スキルカードを")
        stance = re.search(r"(?:^|;)setStance\((strength|preservation)\)", actions)
        if stance is not None:
            anchors.append("強気に変更" if stance.group(1) == "strength" else "温存に変更")
        enthusiasm = re.search(r"setEnthusiasmBonus\(([0-9]+)\)", actions)
        if enthusiasm is not None:
            anchors.append(f"熱意追加+{int(enthusiasm.group(1))}")
        if re.search(r"target:all\s*\{\s*g\.cost\+=([0-9]+)", actions):
            anchors.append("すべてのスキルカードの")
        return tuple(dict.fromkeys(anchors))

    def _card_used_scalar_coverage_texts(
        self,
        card: Mapping[str, Any],
        resolved: Mapping[str, int],
        anchor: str,
        compact: str,
    ) -> tuple[str, ...] | None:
        """Bind a repeated scalar coverage anchor to its actual action scope."""

        for field, (prefix, suffix) in _ADDED_NUMERIC_EFFECT_LABELS.items():
            sections = _card_used_scalar_sections(card.get("actions"), field)
            if sections is None:
                continue
            delta = self._selected_direct_growth_increment(resolved, field)
            expected = (
                tuple(f"{prefix}{value + delta}{suffix}" for value in sections[0]),
                tuple(f"{prefix}{value}{suffix}" for value in sections[1]),
            )
            texts = tuple(
                _card_used_detail_section(
                    compact, triggered=bool(index),
                    require_boundary=bool(set(sections[0]) & set(sections[1])),
                )
                for index, anchors in enumerate(expected)
                if anchor in anchors
            )
            if texts:
                return texts
        return None

    def _detail_coverage_anchor_present(
        self,
        card: Mapping[str, Any],
        resolved: Mapping[str, int],
        anchor: str,
        compact: str,
    ) -> bool:
        """Accept an exact row or the UI's counted rendering of repeated rows."""

        enthusiasm = re.fullmatch(r"熱意追加\+([0-9]+)", anchor)
        if enthusiasm is not None:
            return _contains_exact_integer_token(compact, "熱意追加+", int(enthusiasm.group(1)))

        scoped_texts = self._card_used_scalar_coverage_texts(card, resolved, anchor, compact)
        if scoped_texts is not None:
            return all(
                re.search(rf"{re.escape(anchor)}(?!\d|[.,．，。]\d)", text) is not None
                for text in scoped_texts
            )
        if score := re.fullmatch(r"スコア\+([0-9]+)", anchor):
            return _contains_exact_integer_token(compact, "スコア+", int(score[1])) or (
                self._detail_counted_score_anchor_present(card, resolved, anchor, compact)
            )
        if anchor in compact:
            return True
        if anchor == "スキルカード使用数":
            return re.search(r"スキルカ(?:ード)?[^+]{0,8}\+1", compact) is not None
        if anchor == "ターン追加":
            return "ターン追力" in compact
        return self._detail_counted_score_anchor_present(
            card,
            resolved,
            anchor,
            compact,
        )

    def _detail_roi_coverage_anchor_present(
        self,
        card: Mapping[str, Any],
        resolved: Mapping[str, int],
        anchor: str,
        *,
        full_compact: str,
        roi_compact: str,
    ) -> bool:
        """Accept one bounded ROI-only OCR intrusion backed by exact full text.

        The enlarged effect crop can include a neighbouring one-glyph counter
        between a scalar label and its signed value (for example
        ``集中1+5``).  This is coverage evidence only when the same accepted
        frame's full-detail OCR contains the exact scalar anchor.  The inserted
        glyph must be exactly one digit before ``+``; a changed value, a
        multi-digit insertion, or any non-scalar anchor remains rejected.
        """

        if self._detail_coverage_anchor_present(card, resolved, anchor, roi_compact):
            return True
        scalar = re.fullmatch(
            r"(好調|好印象|絶好調|集中|元気|やる気|全力値|スコア)"
            r"\+([0-9]+)(ターン)?",
            anchor,
        )
        if scalar is None:
            return False
        prefix, value, suffix = scalar.groups()
        full_views = self._card_used_scalar_coverage_texts(card, resolved, anchor, full_compact)
        roi_views = self._card_used_scalar_coverage_texts(card, resolved, anchor, roi_compact)
        return all(
            re.search(rf"{re.escape(anchor)}(?![0-9])", full_view) is not None
            and re.search(
                rf"{re.escape(prefix)}[0-9]\+{re.escape(value)}"
                rf"{re.escape(suffix or '')}(?![0-9])", roi_view,
            ) is not None
            for full_view, roi_view in zip(
                full_views or (full_compact,), roi_views or (roi_compact,), strict=True,
            )
        )

    @staticmethod
    def _literal_score_good_condition_annotation(
        card: Mapping[str, Any],
        base_score: int,
    ) -> str:
        """Bind a rendered annotation to its adjacent, sole literal score action."""

        actions = _normalise_text(card.get("actions"))
        if len(re.findall(r"(?<![.A-Za-z0-9_])score\+=", actions)) != 1:
            return ""
        multiplier = re.search(
            r"(?:^|;)goodConditionTurnsMultiplier=([1-9][0-9]*(?:\.[0-9]+)?);"
            rf"score\+={base_score}(?=;|$)",
            actions,
        )
        if multiplier is None:
            return ""
        return f"(好調効果を{multiplier.group(1)}倍適用)"

    def _detail_counted_score_anchor_present(
        self,
        card: Mapping[str, Any],
        resolved: Mapping[str, int],
        anchor: str,
        compact: str,
    ) -> bool:
        """Recognize the UI's explicit ``N 回`` compaction of repeated scores."""

        score = re.fullmatch(r"スコア\+([0-9]+)", anchor)
        if score is None:
            return False
        expected_value = int(score.group(1))
        # Both counted spellings below require the literal amount and 回.
        if "回" not in compact or f"+{expected_value}" not in compact:
            return False
        actions = str(card.get("actions", ""))
        selected_delta = self._selected_direct_growth_increment(resolved, "score")
        effective_scores = tuple(
            value + selected_delta
            for value in _all_literal_integer_increments(actions, "score")
        )
        base_repetitions = effective_scores.count(expected_value)

        # The active engine seeds ``scoreTimes`` on the card, applies its extra
        # hits to the first score action, then consumes it. Identical rendered
        # score actions therefore collapse to ``base count + D``: two existing
        # ``score+=N`` actions plus ``g.scoreTimes+=1`` render as ``3回``.
        score_times_increment = self._selected_direct_growth_increment(
            resolved,
            "scoreTimes",
        )
        repetitions = base_repetitions + (
            score_times_increment
            if effective_scores and expected_value == effective_scores[0]
            else 0
        )
        if repetitions < 2:
            return False
        if (
            re.search(
                rf"(?:スコア)?\+{expected_value}[（(]?{repetitions}回(?!まで)",
                compact,
            )
            is not None
        ):
            return True
        if "好調効果を" not in compact:
            return False
        annotation = self._literal_score_good_condition_annotation(
            card,
            expected_value - selected_delta,
        )
        return bool(
            annotation
            and re.search(
                # OCR may omit either annotation bracket. The complete words
                # and multiplier still come from this adjacent catalog action;
                # no arbitrary text or other effect row may bridge to N 回.
                rf"(?:スコア)?\+{expected_value}\(?{re.escape(annotation[1:-1])}\)?"
                rf"[（(]?{repetitions}回(?!まで)",
                compact,
            )
        )

    def _selected_direct_growth_increment(
        self,
        resolved: Mapping[str, int],
        field: str,
    ) -> int:
        return sum(
            delta
            for customization_text, level in resolved.items()
            if (
                delta := _direct_prestage_target_this_increment(
                    self._customizations[int(customization_text)].get("effects"),
                    field,
                    int(level),
                )
            )
            is not None
        )

    def _detail_uncounted_score_anchor_present(
        self,
        card: Mapping[str, Any],
        score: int,
        compact: str,
    ) -> bool:
        """Require an intact score row before treating repetition as absent.

        A number followed by a broken annotation or a detached ``(N回)``
        fragment is incomplete evidence, even when the positive matcher
        cannot bind that fragment to its score. Atomic view boundaries remain
        closed; a complete row in another observation cannot repair this one.
        """

        base_scores = _all_literal_integer_increments(card.get("actions"), "score")
        annotation = (
            self._literal_score_good_condition_annotation(card, base_scores[0])
            if base_scores else ""
        )
        anchor = re.compile(rf"スコア\+{score}(?![0-9]|[.,．，。][0-9])")
        # A count immediately attached to another numeric effect has its own
        # carrier. Unattached parenthetical counts cannot prove this score's
        # absence, and must not be reassigned by proximity or majority vote.
        count_owner = re.compile(
            r"(?:スコア|元気|集中|やる気|好印象|全力値)\+[0-9]+"
            r"(?:\(?(?:好調|集中)効果を[0-9]+(?:\.[0-9]+)?倍適用\)?)?$"
        )
        for atomic_view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY):
            if any(
                count_owner.search(atomic_view[:claim.start()]) is None
                for claim in re.finditer(r"\([0-9]+回", atomic_view)
            ):
                continue
            for match in anchor.finditer(atomic_view):
                tail = atomic_view[match.end():]
                if annotation and tail.startswith(annotation):
                    tail = tail[len(annotation):]
                elif annotation and tail.startswith(annotation[1:-1]):
                    tail = tail[len(annotation) - 2:]
                    if tail.startswith(")"):
                        tail = tail[1:]
                # Both incomplete and unsupported annotations remain unknown.
                # Plain complete scores and exact complete catalog annotations
                # still provide independent zero evidence.
                if re.match(r"[()0-9]|(?:好調|集中)効果|倍適用|回", tail):
                    continue
                return True
        return False

    def _positive_signature_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        compact: str,
        level: int,
        *,
        resolved: Mapping[str, int] | None = None,
    ) -> bool:
        """Reject matcher branches that become true only because text is absent."""

        definition = self._customizations[customization_id]
        typed_cost = re.fullmatch(
            r"(concentration|cost|stamina|fullPowerCharge|goodConditionTurns|goodImpressionTurns|motivation|perfectConditionTurns)-=([0-9]+)",
            str(card.get("cost", "")),
        )
        cost_delta = re.search(
            r"g\.typedCost\+=([0-9]+)",
            str(definition.get("effects", "")),
        )
        if typed_cost and cost_delta:
            labels = {
                "concentration": "集中消費",
                "cost": "体力消費",
                "stamina": "体力消費",
                "fullPowerCharge": "全力値消費",
                "goodConditionTurns": "好調消費",
                "goodImpressionTurns": "好印象消費",
                "motivation": "やる気消費",
                "perfectConditionTurns": "絶好調消費",
            }
            expected = max(
                0,
                int(typed_cost.group(2)) - int(cost_delta.group(1)) * level,
            )
            if expected == 0:
                return _contains_exact_integer_token(
                    compact,
                    labels[typed_cost.group(1)],
                    0,
                )
        customization_effects = str(definition.get("effects", ""))
        if re.search(r"g\.scoreTimes\+=([1-9][0-9]*)", customization_effects):
            if self._dynamic_full_power_score_times_descriptor(
                card,
                customization_id,
            ) is not None:
                return self._dynamic_full_power_score_times_level_is_visible(
                    card,
                    customization_id,
                    compact,
                    level,
                )
            base_scores = _all_literal_integer_increments(
                card.get("actions"),
                "score",
            )
            if "@grow" not in customization_effects:
                selected = (
                    dict(resolved)
                    if resolved is not None
                    else {str(customization_id): int(level)}
                )
                selected_score_delta = self._selected_direct_growth_increment(
                    selected,
                    "score",
                )
                if not base_scores:
                    return False
                return self._detail_counted_score_anchor_present(
                    card,
                    selected,
                    f"スコア+{base_scores[0] + selected_score_delta}",
                    compact,
                )
            return any(
                re.search(
                    rf"(?:スコア|スコア値増加)\+{score}"
                    rf"(?![0-9]|[.,．，。][0-9])\(2回\)",
                    compact,
                )
                is not None
                for score in base_scores
            )
        if definition.get("limit") == 0 and card.get("limit") == 1:
            return "試験・ステージ中1回" in compact
        return True

    def _view_merge_positive_signature_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        compact: str,
        level: int,
    ) -> bool:
        """Recognize positive rows without changing the legacy fallback surface."""

        definition = self._customizations[customization_id]
        conditional_multipliers = self._conditional_score_multipliers_descriptor(card, customization_id)
        if conditional_multipliers is not None:
            return self._conditional_score_multipliers_level_is_visible(compact, level, conditional_multipliers)
        applied_score = self._good_condition_applied_score_descriptor(
            card,
            customization_id,
        )
        if applied_score is not None:
            base_score, multiplier, coefficient = applied_score
            return self._good_condition_applied_score_level_is_visible(
                compact,
                level,
                base_score=base_score,
                multiplier=multiplier,
                coefficient=coefficient,
            )
        direct_score_times = _direct_prestage_target_this_increment(
            definition.get("effects"),
            "scoreTimes",
            level,
        )
        if direct_score_times is not None:
            if self._dynamic_full_power_score_times_descriptor(
                card,
                customization_id,
            ) is not None:
                return self._dynamic_full_power_score_times_level_is_visible(
                    card,
                    customization_id,
                    compact,
                    level,
                )
            base_scores = _all_literal_integer_increments(
                card.get("actions"),
                "score",
            )
            if not base_scores:
                return False
            card_id = int(card["id"])
            maximum_total = self.maximum_customization_count(card_id)
            return any(
                self._detail_counted_score_anchor_present(
                    card,
                    group,
                    f"スコア+{base_scores[0] + self._selected_direct_growth_increment(group, 'score')}",
                    compact,
                )
                for expected_count in range(1, maximum_total + 1)
                for group in self.legal_customization_groups(
                    card_id,
                    expected_count=expected_count,
                )
                if int(group.get(str(customization_id), 0)) == level
            )
        if _normalise_text(definition.get("actions")) == "upgradeHand":
            return self._upgrade_hand_detail_signature(card, compact) is True
        if self._pure_generic_cost_delta(customization_id) is not None:
            return False
        for field in (
            "goodConditionTurns",
            "goodImpressionTurns",
            "perfectConditionTurns",
            "concentration",
            "genki",
            "motivation",
            "fullPowerCharge",
            "halfCostTurns",
            "turnsRemaining",
            "score",
        ):
            added_value = _first_integer_increment(definition.get("actions"), field)
            if (
                added_value is not None
                and _first_integer_increment(card.get("actions"), field)
                == added_value
            ):
                return False
        card_use_delta = re.fullmatch(
            r"cardUsesRemaining\+=([0-9]+)",
            _normalise_text(definition.get("actions")),
        )
        if card_use_delta and re.search(
            rf"(?:^|;)cardUsesRemaining\+={card_use_delta.group(1)}(?:;|$)",
            _normalise_text(card.get("actions")),
        ):
            return False
        return self._positive_signature_is_visible(
            card,
            customization_id,
            compact,
            level,
        )

    def _zero_signature_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        compact: str,
    ) -> bool:
        """Accept level zero only when the unchanged value is rendered.

        This is not an absence test.  It covers catalog alternatives where a
        baseline number is visibly present, such as ``やる気+5`` proving that
        a ``やる気+`` growth customization was not selected.  Invisible
        actions, missing rows and generic cost changes remain unproven.
        """

        definition = self._customizations[customization_id]
        named_threshold = self._named_action_threshold_descriptor(card, customization_id)
        if named_threshold is not None:
            field, base_threshold, _ = named_threshold
            return self._named_action_threshold_is_visible(compact, field, base_threshold)
        typed_cost = re.fullmatch(
            r"(concentration|cost|stamina|fullPowerCharge|goodConditionTurns|goodImpressionTurns|motivation|perfectConditionTurns)-=([0-9]+)",
            str(card.get("cost", "")),
        )
        cost_delta = re.search(
            r"g\.typedCost\+=([0-9]+)",
            str(definition.get("effects", "")),
        )
        if typed_cost and cost_delta:
            labels = {
                "concentration": "集中消費",
                "cost": "体力消費",
                "stamina": "体力消費",
                "fullPowerCharge": "全力値消費",
                "goodConditionTurns": "好調消費",
                "goodImpressionTurns": "好印象消費",
                "motivation": "やる気消費",
                "perfectConditionTurns": "絶好調消費",
            }
            return _contains_exact_integer_token(
                compact,
                labels[typed_cost.group(1)],
                int(typed_cost.group(2)),
            )

        scalar_labels = {
            "goodConditionTurns": ("好調", "ターン"),
            "goodImpressionTurns": ("好印象+", ""),
            "perfectConditionTurns": ("絶好調", "ターン"),
            "concentration": ("集中+", ""),
            "genki": ("元気+", ""),
            "motivation": ("やる気+", ""),
            "fullPowerCharge": ("全力値+", ""),
            "halfCostTurns": ("消費体力減少", "ターン"),
            "score": ("スコア+", ""),
        }
        for field, (prefix, suffix) in scalar_labels.items():
            maximum = int(definition["max"])
            # Only a direct patch changes the action's displayed base value.
            # A conditional @grow patch can leave that same value visible at
            # every level; it cannot prove that the growth was not selected.
            if not any(
                _direct_prestage_target_this_increment(definition.get("effects"), field, level)
                is not None
                for level in range(1, maximum + 1)
            ):
                continue
            base_value = _first_integer_increment(card.get("actions"), field)
            sections = _card_used_scalar_sections(card.get("actions"), field)
            return base_value is not None and _contains_exact_integer_token(
                _initial_scalar_detail_text(
                    compact, prefix, suffix, sections,
                    require_boundary=base_value in sections[1],
                )
                if sections is not None
                else compact,
                prefix,
                base_value,
                suffix,
            )

        percentage_growths = (
            (
                "scoreByGenki",
                "genki",
                "元気の",
            ),
            (
                "scoreByMotivation",
                "motivation",
                "やる気の",
            ),
            (
                "scoreByGoodImpressionTurns",
                "goodImpressionTurns",
                "好印象の",
            ),
        )
        for growth_field, action_field, prefix in percentage_growths:
            if not any(
                re.search(
                    rf"g\.{re.escape(growth_field)}\+=",
                    _selected_level_patch(definition.get("effects"), level),
                )
                for level in range(1, int(definition["max"]) + 1)
            ):
                continue
            if (
                action_field == "goodImpressionTurns"
                and "score+=goodImpressionTurns*" not in str(card.get("actions", ""))
            ):
                coefficient = self._good_impression_score_coefficient(card)
                return coefficient is not None and self._good_impression_score_is_visible(
                    compact, int(round(coefficient * 100)),
                )
            base = re.search(
                rf"score\+={re.escape(action_field)}\*([0-9]+(?:\.[0-9]+)?)",
                str(card.get("actions", "")),
            )
            if base is None:
                return False
            return _contains_exact_integer_token(
                compact,
                prefix,
                int(round(float(base.group(1)) * 100)),
                "%分スコア",
            )

        if "g.stanceLevel+=1" in str(definition.get("effects", "")):
            base_stance = re.search(
                r"setStance\((strength|preservation)\)",
                str(card.get("actions", "")),
            )
            if base_stance is None:
                return False
            label = "強気" if base_stance.group(1) == "strength" else "温存"
            return (
                f"{label}に変更" in compact and f"{label}2段階目に変更" not in compact
            )

        if definition.get("limit") == 0 and card.get("limit") == 1:
            return "試験・ステージ中1回" in compact
        return False

    @staticmethod
    def _covered_optional_row_detail_views(
        card: Mapping[str, Any],
        *,
        combined_detail_text: str,
        full_detail_text: str | None,
        effect_roi_text: str | None,
        effect_roi_title_bound: bool,
        effect_roi_observation_count: int,
    ) -> tuple[str, ...]:
        """Bind the exact merged text to full detail and independent ROI views."""

        if (
            not effect_roi_title_bound
            or not isinstance(full_detail_text, str)
            or not isinstance(effect_roi_text, str)
            or not full_detail_text.strip()
            or not effect_roi_text.strip()
            or _OCR_EFFECT_VIEW_BOUNDARY in full_detail_text
            or type(effect_roi_observation_count) is not int
            or effect_roi_observation_count < 2
        ):
            return ()
        roi_views = tuple(
            dict.fromkeys(
                view.strip()
                for view in effect_roi_text.split(_OCR_EFFECT_VIEW_BOUNDARY)
                if view.strip()
            )
        )
        combined_views = tuple(
            dict.fromkeys(
                view.strip()
                for view in combined_detail_text.split(_OCR_EFFECT_VIEW_BOUNDARY)
                if view.strip()
            )
        )
        coverage_views = tuple(dict.fromkeys((full_detail_text.strip(), *roi_views)))
        # Two independent passes may have identical text. Their observation
        # count survives compatibility-merger deduplication, but a stale tuple
        # cannot authenticate text from another detail frame.
        if combined_views != coverage_views:
            return ()
        title = _normalise_skill_card_title_text(card.get("name"))
        if not title or title not in _normalise_skill_card_title_text(full_detail_text):
            return ()
        return coverage_views

    def _covered_target_growth_zero_signature_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        *,
        resolved: Mapping[str, int],
        combined_detail_text: str,
        full_detail_text: str | None,
        effect_roi_text: str | None,
        effect_roi_title_bound: bool,
        effect_roi_observation_count: int,
        native_only: bool = False,
    ) -> bool:
        """Prove one omitted target-growth row from provenance-bound OCR views.

        ``成長追加`` appends one visible ``target:hand/held/all`` score-growth
        row at every positive level.  Its level-zero UI has no replacement row,
        so one OCR pass cannot distinguish a real zero from an omitted positive
        row.  A zero is admitted here only when the complete full-frame detail
        and a uniquely title-bound effect ROI are provided separately.  The ROI
        must carry at least two non-empty independent observations (native plus
        an independently rerun enlarged or contrast-enhanced OCR view).  Every
        observation must cover all invariant actions of the resolved card and
        show neither a known positive value nor even the target-growth marker.
        The generic-cost runtime still confirms the same bounded pair on one
        fresh settled frame before applying its side-specific conservative
        policy.

        The DSL gate is intentionally exact.  Extra actions, another patch
        carrier, non-positive values, or mixed targets remain unsupported.
        """

        definition = self._customizations[customization_id]
        contract = _added_target_growth_contract(definition)
        if contract is None:
            return False
        scope, _ = contract
        maximum = int(definition["max"])

        views = self._native_optional_row_detail_view(card, combined_detail_text) if native_only else self._covered_optional_row_detail_views(
            card,
            combined_detail_text=combined_detail_text,
            full_detail_text=full_detail_text,
            effect_roi_text=effect_roi_text,
            effect_roi_title_bound=effect_roi_title_bound,
            effect_roi_observation_count=effect_roi_observation_count,
        )
        if not views:
            return False
        anchors = self._detail_coverage_anchors(card, resolved)
        if not anchors:
            return False
        matcher = self._cached_effective_detail_matcher(card, customization_id)
        if matcher is None:
            return False
        for view in views:
            compact = _normalise_effect_text(view)
            # Target words (手札／保留／すべて) are more fragile than the
            # shared suffix.  Losing only that word must not turn a real
            # positive row into a hand/held zero, so any growth marker blocks
            # the covered-absence certificate before target-specific matching.
            if any(owner in (None, "other", scope) for owner, _, _ in _target_growth_fields(compact)):
                return False
            if not matcher(compact, 0):
                return False
            if any(matcher(compact, level) for level in range(1, maximum + 1)):
                return False
            if any(
                not self._detail_coverage_anchor_present(
                    card,
                    resolved,
                    anchor,
                    compact,
                )
                for anchor in anchors
            ):
                return False
        return True

    def _covered_direct_score_zero_signature_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        *,
        resolved: Mapping[str, int],
        combined_detail_text: str,
        full_detail_text: str | None,
        effect_roi_text: str | None,
        effect_roi_title_bound: bool,
        effect_roi_observation_count: int,
        native_only: bool = False,
    ) -> bool:
        """Certify an absent literal/formula score row in a covered scalar body.

        Only a pure score addition and complete scalar base actions with an
        optional card-used scalar trigger are supported. Each independent
        view must contain the whole ordered body and its catalog-defined footer.
        Initial growth changes the top-level action, never the trigger's
        amount. More complex action programs remain unsupported here.
        """

        contract = _added_action_contract(self._customizations[customization_id])
        formula = _added_score_formula_contract(self._customizations[customization_id])
        if (
            (formula is None and (
                contract is None or contract[0] != "score" or contract[1] <= 0
                or contract[2] != "literal_addition"
            ))
            or any(_normalise_text(card.get(field)) for field in ("conditions", "effects"))
            or (card.get("limit") != 1 if formula is None else card.get("limit") not in (None, "", 1))
        ):
            return False
        actions = re.fullmatch(
            r"([A-Za-z]+)\+=([1-9][0-9]*)"
            r"(?:;at:cardUsed\[(active|mental)\]\{([A-Za-z]+)\+=([1-9][0-9]*);?\})?;?",
            _normalise_text(card.get("actions")),
        )
        if actions is not None:
            field, raw_value, trigger, trigger_field, trigger_value = actions.groups()
            initial = {field: int(raw_value)}
        elif formula is not None and re.fullmatch(
            r"[A-Za-z]+\+=[1-9][0-9]*(?:;[A-Za-z]+\+=[1-9][0-9]*)*;?",
            _normalise_text(card.get("actions")),
        ):
            pairs = re.findall(r"([A-Za-z]+)\+=([0-9]+)", _normalise_text(card.get("actions")))
            initial = {field: int(value) for field, value in pairs}
            if len(initial) != len(pairs):
                return False
            trigger = trigger_field = trigger_value = None
        else:
            return False
        if any(
            scalar is not None
            and (scalar == "score" or scalar not in _ADDED_NUMERIC_EFFECT_LABELS)
            for scalar in (*initial, trigger_field)
        ):
            return False
        base_fields = tuple(initial)
        for identifier, level in resolved.items():
            if not level or self._pure_generic_cost_delta(int(identifier)) is not None:
                continue
            definition = self._customizations[int(identifier)]
            addition = _added_action_contract(definition) if formula is not None else None
            if (
                addition is not None and addition[2] == "literal_addition"
                and addition[0] in _ADDED_NUMERIC_EFFECT_LABELS
                and addition[0] != "score" and addition[1] > 0
                and addition[0] not in initial and level == 1
            ):
                initial[addition[0]] = addition[1]
                continue
            deltas = {
                field: delta for field in base_fields
                if (delta := _direct_prestage_target_this_increment(definition.get("effects"), field, level))
                is not None
            }
            if len(deltas) != 1 or any(
                definition.get(key) not in (None, "", False)
                for key in ("actions", "conditions", "cost", "limit", "forceInitialHand")
            ):
                return False
            field, delta = next(iter(deltas.items()))
            initial[field] += delta

        protected_formula_tail = re.compile(
            r"[0-9%％+\-−‐‑‒–—－/／×*]|ターン|回|枚|倍|以上|以下|未満"
        )

        def scalar_pattern(scalar: str, amount: int) -> str:
            prefix, suffix = _ADDED_NUMERIC_EFFECT_LABELS[scalar]
            return (
                rf"{_numeric_effect_label_pattern(prefix)}{amount}"
                rf"(?!\d|[.,．，。]\d){re.escape(suffix)}"
                + (r"(?![%％+\-−‐‑‒–—－/／×*]|ターン|回|枚|倍|以上|以下|未満)" if formula is not None else "")
            )

        body_patterns = [scalar_pattern(field, value) for field, value in initial.items()]
        if trigger is not None:
            # Fixed voiced/unvoiced OCR confusion inside the complete active
            # trigger phrase; no general fuzzy match or missing-word recovery.
            trigger_label = "アクティ[ブプ]" if trigger == "active" else "メンタル"
            body_patterns.append(
                rf"以降[、,]?(?:A)?{trigger_label}スキルカード使用時[、,]?"
                + scalar_pattern(trigger_field, int(trigger_value))
            )
        if card.get("limit") == 1:
            body_patterns.append(
                ("重複不可" if card.get("unique") else "(?:重複不可)?")
                + r"試験・ステージ中1回(?!\d)"
            )
        elif card.get("unique"):
            body_patterns.append("重複不可")
        views = self._native_optional_row_detail_view(card, combined_detail_text) if native_only else self._covered_optional_row_detail_views(
            card,
            combined_detail_text=combined_detail_text,
            full_detail_text=full_detail_text,
            effect_roi_text=effect_roi_text,
            effect_roi_title_bound=effect_roi_title_bound,
            effect_roi_observation_count=effect_roi_observation_count,
        )
        if not views:
            return False
        expected_markers = Counter(
            _ADDED_NUMERIC_EFFECT_LABELS[scalar][0]
            for scalar in (*initial, trigger_field)
            if scalar is not None
        )
        for view in views:
            compact = _normalise_effect_text(view)
            # A damaged or partial score label is not evidence of absence.
            if (
                "コア" in compact or "スコ" in compact
                or formula is not None and re.search(r"(?:好印象|やる気|元気)の|%分", compact)
            ):
                return False
            if Counter(_ADDED_NUMERIC_EFFECT_MARKERS.findall(compact)) != expected_markers:
                # Correct rows alongside conflicting/duplicate amounts do not
                # certify a complete, unambiguous view. In particular a bad
                # value outside a sibling's legal levels can escape its matcher.
                return False
            if (
                compact.count("試験・ステージ中") != int(card.get("limit") == 1)
                or compact.count("以降") != int(trigger is not None)
            ):
                return False
            offset = 0
            for pattern in body_patterns:
                match = re.search(pattern, compact[offset:])
                if match is None:
                    return False
                if formula is not None and offset and protected_formula_tail.search(
                    compact[offset:offset + match.start()],
                ):
                    return False
                offset += match.end()
            if formula is not None:
                # Check numeric continuations within the source OCR line,
                # stopping at the next known body row. Background columns on
                # other lines remain outside this field's numeric ownership.
                for line in view.splitlines():
                    atom = _normalise_effect_text(line)
                    for pattern in body_patterns[:len(initial)]:
                        for match in re.finditer(pattern, atom):
                            tail = atom[match.end():]
                            next_rows = (
                                candidate.start() for next_pattern in body_patterns
                                if (candidate := re.search(next_pattern, tail)) is not None
                            )
                            tail = tail[:min(next_rows, default=len(tail))]
                            if protected_formula_tail.search(tail):
                                return False
        return True

    @staticmethod
    def _native_optional_row_detail_view(card: Mapping[str, Any], text: str) -> tuple[str, ...]:
        title = _normalise_skill_card_title_text(card.get("name"))
        if title and _OCR_EFFECT_VIEW_BOUNDARY not in text and title in _normalise_skill_card_title_text(text):
            return (text,)
        return ()

    def _covered_view_merge_zero_signature_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        *,
        resolved: Mapping[str, int],
        combined_detail_text: str,
        full_detail_text: str | None,
        effect_roi_text: str | None,
        effect_roi_title_bound: bool,
        effect_roi_observation_count: int,
    ) -> bool:
        """Certify a pure score-repetition zero in each complete detail view.

        The view-merger knows other zero families too. They cannot inherit this
        certificate: a repeated threshold in another action is not proof of a
        missing condition row. Only one literal score and a pure +1 repetition
        patch are supported here. Existing generic-cost confirmation and the
        side-specific cost policy still run after this non-cost proof.
        """

        definition = self._customizations[customization_id]
        if (
            type(definition.get("max")) is not int
            or definition["max"] != 1
            or _direct_prestage_target_this_increment(
                definition.get("effects"), "scoreTimes", 1,
            ) != 1
            or any(definition.get(key) not in (None, "")
                   for key in ("actions", "conditions", "cost", "limit"))
            or definition.get("forceInitialHand") not in (None, "", False)
            or any(_normalise_text(card.get(key)) for key in ("conditions", "effects"))
            or len(_all_literal_integer_increments(card.get("actions"), "score")) != 1
        ):
            return False
        views = self._covered_optional_row_detail_views(
            card,
            combined_detail_text=combined_detail_text,
            full_detail_text=full_detail_text,
            effect_roi_text=effect_roi_text,
            effect_roi_title_bound=effect_roi_title_bound,
            effect_roi_observation_count=effect_roi_observation_count,
        )
        if not views:
            return False

        # Inventory complete numeric rows, not just the presence of a good
        # substring. A correct +2 beside an incorrect +20 must stay rejected.
        rows: Counter[tuple[str, str, int]] = Counter()
        base_fields: set[str] = set()
        actions = _normalise_text(card.get("actions"))
        for field, (prefix, suffix) in _ADDED_NUMERIC_EFFECT_LABELS.items():
            values = _all_literal_integer_increments(actions, field)
            if len(values) != len(re.findall(rf"(?<![.A-Za-z0-9_]){field}\+=", actions)):
                return False
            if len(values) > 1:
                return False
            if values:
                base_fields.add(field)
                rows[prefix, suffix, values[0] + self._selected_direct_growth_increment(resolved, field)] += 1
        for identifier, level in resolved.items():
            if not level or self._pure_generic_cost_delta(int(identifier)) is not None:
                continue
            sibling = self._customizations[int(identifier)]
            if (
                any(sibling.get(key) not in (None, "", False)
                    for key in ("conditions", "cost", "limit", "forceInitialHand"))
            ):
                return False
            if not _normalise_text(sibling.get("actions")) and any(
                _direct_prestage_target_this_increment(sibling.get("effects"), field, level) is not None
                for field in base_fields
            ):
                continue
            hand_growth = re.fullmatch(
                r"target:hand\{g\.score\+=([1-9][0-9]*);?\};?",
                _normalise_text(_selected_level_patch(sibling.get("actions"), level)),
            )
            if hand_growth is None or _normalise_text(sibling.get("effects")):
                return False
            rows["手札のスコア値増加+", "", int(hand_growth[1])] += 1

        matcher = self._cached_effective_detail_matcher(card, customization_id)
        if matcher is None:
            return False
        markers = {
            **dict(_ADDED_NUMERIC_EFFECT_LABELS.values()),
            "固定元気+": "", "手札のスコア値増加+": "",
        }
        marker_pattern = re.compile("|".join(
            _numeric_effect_label_pattern(prefix)
            for prefix in sorted(markers, key=len, reverse=True)
        ))
        anchors = self._detail_coverage_anchors(card, resolved)
        for view in views:
            compact = _normalise_effect_text(view)
            if (
                not matcher(compact, 0) or matcher(compact, 1)
                or not self._view_merge_zero_signature_is_visible(card, customization_id, compact)
                or any(not self._detail_coverage_anchor_present(card, resolved, anchor, compact)
                       for anchor in anchors)
            ):
                return False
            for identifier, level in resolved.items():
                if not level or self._pure_generic_cost_delta(int(identifier)) is not None:
                    continue
                sibling_matcher = self._cached_effective_detail_matcher(card, int(identifier))
                if (
                    sibling_matcher is None or not sibling_matcher(compact, level)
                    or not self._positive_signature_is_visible(
                        card, int(identifier), compact, level, resolved=resolved,
                    )
                ):
                    return False
            observed: Counter[tuple[str, str, int]] = Counter()
            spans: list[tuple[int, int]] = []
            for marker in marker_pattern.finditer(compact):
                suffix = markers[marker[0]]
                number = _ADDED_NUMERIC_INTEGER.match(compact, marker.end())
                if (
                    number is None or number[0] != str(int(number[0]))
                    or not compact[number.end():].startswith(suffix)
                ):
                    return False
                observed[marker[0], suffix, int(number[0])] += 1
                spans.append((marker.start(), number.end() + len(suffix)))
            if observed != rows:
                return False
            remainder = compact
            for start, end in reversed(spans):
                remainder = remainder[:start] + remainder[end:]
            # Damaged score labels and detached repetition tails cannot turn
            # into a zero merely because a different complete row was read.
            remainder = remainder.replace("試験・ステージ中1回", "")
            if re.search(r"スコ|コア|回|スキルカード使用数", remainder):
                return False
        return True

    def _view_merge_zero_signature_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        compact: str,
    ) -> bool:
        """Recognize explicit zero rows only for independent OCR-view checks."""

        if self._zero_signature_is_visible(card, customization_id, compact):
            return True
        definition = self._customizations[customization_id]
        direct_score_times = _direct_prestage_target_this_increment(
            definition.get("effects"),
            "scoreTimes",
            1,
        )
        if direct_score_times is not None:
            base_scores = _all_literal_integer_increments(
                card.get("actions"),
                "score",
            )
            if not base_scores:
                return False
            card_id = int(card["id"])
            maximum_total = self.maximum_customization_count(card_id)
            visible_zero_scores: set[int] = set()
            for expected_count in range(maximum_total + 1):
                for group in self.legal_customization_groups(
                    card_id,
                    expected_count=expected_count,
                ):
                    if int(group.get(str(customization_id), 0)) != 0:
                        continue
                    selected_score_delta = self._selected_direct_growth_increment(
                        group,
                        "score",
                    )
                    effective_scores = tuple(
                        score + selected_score_delta for score in base_scores
                    )
                    if (
                        effective_scores
                        and effective_scores.count(effective_scores[0]) == 1
                    ):
                        visible_zero_scores.add(effective_scores[0])
            return any(
                self._detail_uncounted_score_anchor_present(card, score, compact)
                for score in visible_zero_scores
            )

        condition_match = re.fullmatch(
            r"@usable if:(goodConditionTurns|goodImpressionTurns|genki|preservationTimes)>=([0-9]+)",
            str(definition.get("conditions", "")),
        )
        if condition_match:
            field = condition_match.group(1)
            base_match = re.search(
                rf"@usable if:{re.escape(field)}>=([0-9]+)",
                str(card.get("conditions", "")),
            )
            if base_match is None:
                return False
            threshold = int(base_match.group(1))
            labels = {
                "goodConditionTurns": f"好調が{threshold}ターン以上",
                "goodImpressionTurns": f"好印象が{threshold}以上",
                "preservationTimes": f"温存になった回数が{threshold}回以上",
                "genki": f"元気が{threshold}以上",
            }
            return re.search(_numeric_effect_label_pattern(labels[field]), compact) is not None

        trigger_condition_match = re.fullmatch(
            r"@trigger if:(goodImpressionTurns)>=([0-9]+)",
            str(definition.get("actions", "")),
        )
        if trigger_condition_match:
            field = trigger_condition_match.group(1)
            base_match = re.search(
                rf"@trigger if:{re.escape(field)}>=([0-9]+)",
                str(card.get("actions", "")),
            )
            return (
                base_match is not None
                and f"好印象が{int(base_match.group(1))}以上" in compact
            )

        coefficient_levels = tuple(
            re.search(
                r"score\+=genki\*([0-9]+(?:\.[0-9]+)?)",
                _selected_level_patch(definition.get("actions"), level),
            )
            for level in range(1, int(definition["max"]) + 1)
        )
        if any(match is not None for match in coefficient_levels):
            base_match = re.search(
                r"score\+=genki\*([0-9]+(?:\.[0-9]+)?)",
                str(card.get("actions", "")),
            )
            return (
                base_match is not None
                and f"元気の{int(round(float(base_match.group(1)) * 100))}%分スコア"
                in compact
            )

        if "g.stanceLevel+=1" in str(definition.get("effects", "")):
            base_stance = re.search(
                r"setStance\((strength|preservation)\)",
                str(card.get("actions", "")),
            )
            if base_stance is None:
                return False
            label = "強気" if base_stance.group(1) == "strength" else "温存"
            return f"{label}に変更" in compact
        return False

    def observe_customizations_from_clicked_text(
        self,
        card_id: int,
        detail_text: str,
    ) -> tuple[CustomizationObservation, ...]:
        """Extract only card-eligible customization rows from a clicked detail."""
        self._validate_added_numeric_effects(card_id, detail_text)

        import re

        compact = _normalise_effect_text(detail_text)
        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(f"skill-card ID is absent from the bundled catalog: {card_id}")
        available = tuple(
            int(value)
            for value in str(card.get("availableCustomizations", "")).split(",")
            if value
        )
        if not available:
            return ()
        if "カスタマイズ" not in compact:
            raise ArenaCatalogError("clicked skill-card detail is missing the customization section anchor")
        observations: list[CustomizationObservation] = []
        seen_names: set[str] = set()
        for customization_id in available:
            definition = self._customizations.get(customization_id)
            if definition is None:
                raise ArenaCatalogError(f"customization {customization_id} is absent from the bundled catalog")
            name = _normalise_text(definition.get("name"))
            if not name or name not in compact or name in seen_names:
                continue
            seen_names.add(name)
            maximum = definition.get("max")
            if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
                raise ArenaCatalogError(f"customization {customization_id} has an invalid maximum")
            count = 1
            if maximum > 1:
                tail = compact[compact.index(name) + len(name) :][:20]
                match = re.search(r"(?:Lv\.?|レベル|×|x)([1-9]\d*)", tail, re.IGNORECASE)
                if match is None:
                    raise ArenaCatalogError(
                        f"clicked customization {customization_id} requires an explicit level/count"
                    )
                count = int(match.group(1))
            observations.append(CustomizationObservation(name, count, compact))
        return tuple(observations)

    def resolve_customizations(
        self,
        card_id: int,
        observations: Sequence[CustomizationObservation],
    ) -> dict[str, int]:
        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(f"skill-card ID is absent from the bundled catalog: {card_id}")
        available = tuple(
            int(value)
            for value in str(card.get("availableCustomizations", "")).split(",")
            if value
        )
        resolved: dict[str, int] = {}
        for observation in observations:
            if isinstance(observation.count, bool) or observation.count < 1:
                raise ArenaCatalogError("customization count must be a positive integer")
            candidates = [
                customization_id
                for customization_id in available
                if _normalise_text(self._customizations.get(customization_id, {}).get("name"))
                == _normalise_text(observation.name)
            ]
            candidates = self._disambiguate_same_name(candidates, observation.detail_text)
            if len(candidates) != 1:
                raise ArenaCatalogError(
                    f"clicked customization detail must resolve exactly once for card {card_id}: {observation.name!r}"
                )
            customization_id = candidates[0]
            maximum = self._customizations[customization_id].get("max")
            if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= observation.count <= maximum:
                raise ArenaCatalogError(
                    f"customization {customization_id} count {observation.count} exceeds bundled maximum"
                )
            key = str(customization_id)
            if key in resolved:
                raise ArenaCatalogError(f"customization {customization_id} appears more than once in clicked details")
            resolved[key] = observation.count
        if sum(resolved.values()) > self.maximum_customization_count(card_id):
            raise ArenaCatalogError(f"card {card_id} exceeds the total customization limit")
        return resolved

    def resolve_effective_customizations(
        self,
        card_id: int,
        detail_text: str,
        *,
        expected_count: int,
    ) -> dict[str, int]:
        """Resolve a clicked contest card from its final, already-applied effect text.

        Contest details do not expose customization names.  This method only
        accepts cards whose every legal customization has a supported visible
        signature, enumerates every legal combination matching the badge count,
        and requires exactly one combination to agree with the final text.
        Unsupported or non-unique cards fail closed.
        """
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0:
            raise ArenaCatalogError("expected customization count must be a non-negative integer")
        groups = self._matching_effect_groups(card_id, detail_text)
        return self._group_at_count(card_id, groups, expected_count)

    def _group_at_count(
        self, card_id: int, groups: Sequence[dict[str, int]], expected_count: int,
    ) -> dict[str, int]:
        candidates = [group for group in groups if sum(group.values()) == expected_count]
        if len(candidates) == 1:
            return candidates[0]
        if expected_count == 0:
            raise ArenaCatalogError(
                f"final skill-card effects do not match the uncustomized form of card {card_id}"
            )
        if not self.available_customization_ids(card_id):
            raise ArenaCatalogError(
                f"card {card_id} cannot have {expected_count} customizations in the bundled catalog"
            )
        raise ArenaCatalogError(
            f"final skill-card effects must resolve exactly once for card {card_id} "
            f"and badge count {expected_count}; strict_candidates={candidates!r}"
        )


    def merge_compatible_effect_detail_views(
        self,
        card_id: int,
        detail_texts: Sequence[str],
    ) -> str:
        """Merge independent OCR views without inventing or conflicting evidence.

        A native-resolution view and an enlarged view can have complementary
        omissions.  Missing positive evidence is therefore allowed, but two
        views that visibly identify different level sets for the same
        catalog customization must fail closed.  Non-empty level sets must be
        exactly equal: accepting only an overlap or a union would let a later
        badge count select a level that one OCR view did not support.
        """

        if isinstance(detail_texts, (str, bytes)):
            raise ArenaCatalogError("effect detail views must be a sequence of strings")
        views: list[str] = []
        validated: list[str] = []
        for view_index, value in enumerate(detail_texts):
            if not isinstance(value, str):
                raise ArenaCatalogError(
                    f"effect detail OCR view {view_index} is not a string"
                )
            if value in validated:
                continue
            self._validate_added_numeric_effects(card_id, value)
            validated.append(value)
            # A title-bound ROI may already contain independently certified
            # native and enlarged observations.  Flatten nested merges so the
            # outer full-detail/ROI gate still reasons over every source view.
            for atomic_view in value.split(_OCR_EFFECT_VIEW_BOUNDARY):
                atomic_view = atomic_view.strip()
                if atomic_view and atomic_view not in views:
                    views.append(atomic_view)
        if not views:
            raise ArenaCatalogError("effect detail OCR views are all empty")

        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        available = tuple(
            int(value)
            for value in str(card.get("availableCustomizations", "")).split(",")
            if value
        )
        compact_views: tuple[str, ...] = ()
        checked = []
        for customization_id in available:
            matcher = self._cached_effective_detail_matcher(card, customization_id)
            if matcher is None:
                continue
            if not compact_views:
                compact_views = tuple(_normalise_effect_text(view) for view in views)
            maximum = int(self._customizations[customization_id]["max"])
            evidence_by_view: list[tuple[int, frozenset[int]]] = []
            positive_matches = []
            for view_index, compact in enumerate(compact_views):
                matched = frozenset(level for level in range(1, maximum + 1) if matcher(compact, level))
                positive_matches.append(matched)
                visible_levels = self._visible_matched_effect_levels(
                    card, customization_id, compact, matched,
                )
                if visible_levels:
                    evidence_by_view.append((view_index, visible_levels))
            if evidence_by_view and any(
                levels != evidence_by_view[0][1]
                for _, levels in evidence_by_view[1:]
            ):
                raise ArenaCatalogError(
                    "effect detail OCR views disagree for "
                    f"card {card_id} customization {customization_id}: "
                    f"{evidence_by_view!r}"
                )
            checked.append((customization_id, matcher, maximum, positive_matches))

        merged = f"\n{_OCR_EFFECT_VIEW_BOUNDARY}\n".join(views)
        # Identical text can have different box layouts. Transfer only proofs
        # earned within one input, even if its text was deduplicated above.
        additions = frozenset(
            key for view in detail_texts if isinstance(view, _EffectRowText)
            for key in view.confirmed_additions if key[0] == card_id
        )
        if additions:
            merged = _EffectRowText(merged, additions)
        if not checked:
            return merged
        merged_compact = compact_views[0] if len(views) == 1 else _normalise_effect_text(merged)
        self._check_mixed_growth_values(card_id, merged_compact)
        if len(views) == 1:
            return merged
        # The merged view can only manufacture evidence across a boundary.
        # Reuse raw positive matches, never the filtered visible levels above.
        for customization_id, matcher, maximum, positive_matches in checked:
            source_levels = tuple(
                matched.union((0,)) if matcher(compact, 0) else matched
                for compact, matched in zip(compact_views, positive_matches, strict=True)
            )
            merged_levels = frozenset(
                level
                for level in range(maximum + 1)
                if matcher(merged_compact, level)
            )
            source_union = frozenset().union(*source_levels)
            manufactured_levels = merged_levels - source_union
            if manufactured_levels:
                raise ArenaCatalogError(
                    "effect detail OCR views manufacture cross-view evidence for "
                    f"card {card_id} customization {customization_id}: "
                    f"source_levels={source_levels!r}; merged_levels={merged_levels!r}"
                )
        return merged

    def _visible_effect_levels(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        matcher: Any,
        detail_text: str,
    ) -> frozenset[int]:
        """Return only independently visible zero-or-positive level evidence."""

        compact = _normalise_effect_text(detail_text)
        maximum = int(self._customizations[customization_id]["max"])
        matched = frozenset(level for level in range(1, maximum + 1) if matcher(compact, level))
        return self._visible_matched_effect_levels(card, customization_id, compact, matched)

    def _visible_matched_effect_levels(
        self, card: Mapping[str, Any], customization_id: int, compact: str, matched: frozenset[int],
    ) -> frozenset[int]:
        # Zero evidence is recognized from its own rendered signature, not
        # from matcher(..., 0).  Several legacy matchers express zero as
        # ``base present AND positive absent``; using them here would erase an
        # explicit base row whenever the same OCR view also contained a
        # contradictory positive row.
        zero_visible = self._view_merge_zero_signature_is_visible(
            card,
            customization_id,
            compact,
        )
        positive_visible = frozenset(
            level
            for level in matched
            if self._view_merge_positive_signature_is_visible(
                card,
                customization_id,
                compact,
                level,
            )
        )
        levels = frozenset(((0,) if zero_visible else ())) | positive_visible
        if len(levels) > 1:
            raise ConflictingEffectTiers(
                "one effect detail OCR view contains mutually exclusive levels for "
                f"card {card['id']} customization {customization_id}: {sorted(levels)!r}",
                customization_id=customization_id,
            )
        return levels

    def _matching_effect_groups(
        self, card_id: int, detail_text: str,
    ) -> tuple[dict[str, int], ...]:
        """Match every legal group against this observation, before selecting a total.

        A total with several matches is not an impossible total. Dropping it
        can turn the only remaining singleton into a false positive, even zero.
        Only the static matchers are shared between observations.
        """
        self._validate_added_numeric_effects(card_id, detail_text)
        self._validate_partial_optional_effects(card_id, detail_text)
        available = self.available_customization_ids(card_id)
        if not available:
            return ({},)
        card = self._cards_by_id[card_id]
        matchers = {cid: self._cached_effective_detail_matcher(card, cid) for cid in available}
        unsupported = [cid for cid, matcher in matchers.items() if matcher is None]
        if unsupported:
            raise ArenaCatalogError(
                f"card {card_id} has unsupported final-effect signatures for customizations {unsupported}"
            )
        compact = _normalise_effect_text(detail_text)
        self._check_mixed_growth_values(card_id, compact)
        maximum_total = self.maximum_customization_count(card_id)
        levels: dict[int, tuple[int, ...]] = {}
        for cid, matcher in matchers.items():
            limit = min(int(self._customizations[cid]["max"]), maximum_total)
            levels[cid] = tuple(level for level in range(limit + 1) if matcher(compact, level))
        # Validate present fragments even when no level matched. Otherwise the
        # reader loses the specific unreadable-field diagnostic on a partial row.
        self._check_independent_optional_effects(card_id, matchers, compact, matched_levels=levels)
        groups = tuple(
            {str(cid): count for cid, count in zip(available, counts, strict=True) if count}
            for counts in itertools.product(*levels.values())
            if sum(counts) <= maximum_total
        )
        if len({sum(group.values()) for group in groups}) != len(groups):
            # Neither a badge nor a fee can arbitrate contradictory visible
            # tiers. A genuinely unrendered choice remains badge-eligible.
            for cid, matches in levels.items():
                if len(matches) > 1 and self._pure_generic_cost_delta(cid) is None:
                    self._visible_effect_levels(card, cid, matchers[cid], detail_text)
        return groups

    def _resolve_failed_detail_unique_customizations(
        self,
        card_id: int,
        detail_text: str,
    ) -> dict[str, int]:
        """Error-only solve. Never start a new badge search."""
        positive = [group for group in self._matching_effect_groups(card_id, detail_text) if group]
        if not positive:
            raise ArenaCatalogError(f"card {card_id} has no strict positive detail group")
        if len(positive) > 1:
            raise ArenaCatalogError(f"card {card_id} has multiple strict positive detail groups")
        return positive[0]

    def resolve_effective_customizations_without_badge_count(
        self,
        card_id: int,
        detail_text: str,
    ) -> dict[str, int]:
        """Infer one positive combination and its total from final-effect text."""
        positive = [group for group in self._matching_effect_groups(card_id, detail_text) if group]
        if len(positive) != 1:
            raise ArenaCatalogError(
                f"clicked card {card_id} must resolve exactly one positive customization count"
            )
        return positive[0]

    def resolve_effective_customizations_with_generic_cost_evidence(
        self,
        card_id: int,
        detail_text: str,
        *,
        generic_cost_frame_values: Sequence[int | None],
    ) -> dict[str, int]:
        """Resolve one positive group from detail plus the same card's face cost."""
        groups = self._matching_effect_groups(card_id, detail_text)
        return self._group_at_cost(card_id, groups, generic_cost_frame_values)

    def _group_at_cost(
        self, card_id: int, groups: Sequence[dict[str, int]], frame_values: Sequence[int | None],
    ) -> dict[str, int]:
        key, hypotheses, observed = self._observed_generic_cost(card_id, frame_values)
        level = hypotheses.index(observed)
        matches = [group for group in groups if group and group.get(key, 0) == level]
        if len(matches) != 1:
            raise ArenaCatalogError(
                f"clicked card {card_id} detail and card-face cost must resolve "
                "exactly one positive customization state"
            )
        return matches[0]


    def resolve_clicked_customizations(
        self,
        card_id: int,
        detail_text: str,
        *,
        observed_badge_count: int,
        generic_cost_frame_values: Sequence[int | None] | None = None,
    ) -> EffectiveCustomizationResolution:
        """Resolve detail truth before using the fallible card-face digit.

        A unique positive final-effect combination is authoritative. The
        observed badge count is used only when the detail admits more than one
        legal positive combination. This keeps count-only disambiguation for
        effects that are not visibly rendered while preventing a wrong face
        digit from discarding a unique detail result.
        """
        if (
            isinstance(observed_badge_count, bool)
            or not isinstance(observed_badge_count, int)
            or observed_badge_count < 1
        ):
            raise ArenaCatalogError(
                "clicked customization resolution requires a positive observed badge count"
            )
        groups = self._matching_effect_groups(card_id, detail_text)
        customizations = None
        if generic_cost_frame_values is not None:
            try:
                customizations = self._group_at_cost(card_id, groups, generic_cost_frame_values)
                source = "detail_card_face_unique"
            except ArenaCatalogError:
                pass
        if customizations is None:
            positive = [group for group in groups if group]
            if len(positive) == 1:
                customizations = positive[0]
                source = "detail_unique"
            else:
                customizations = self._group_at_count(card_id, groups, observed_badge_count)
                source = "badge_constrained"
        resolved_count = sum(int(value) for value in customizations.values())
        if resolved_count < 1:
            raise ArenaCatalogError(
                f"clicked card {card_id} did not resolve a positive customization state"
            )
        return EffectiveCustomizationResolution(
            customizations=dict(customizations),
            resolved_count=resolved_count,
            source=source,
            observed_badge_count=observed_badge_count,
            badge_count_match=resolved_count == observed_badge_count,
            evidence_mode=self.effective_customization_evidence_mode(
                card_id,
                detail_text,
                expected_count=resolved_count,
                resolved=customizations,
            ),
        )

    def admissible_clicked_customization_counts(
        self,
        card_id: int,
        detail_text: str,
        *,
        generic_cost_frame_values: Sequence[int | None] | None = None,
    ) -> tuple[int, ...]:
        """Return every positive badge count still compatible with detail truth.

        A count belongs to this domain only when resolving the same clicked
        detail under that observed count produces a state whose total still
        equals the observation.  A detail-unique state returned under a
        contrary observation is therefore excluded instead of silently
        widening the later glyph classifier to every integer below the static
        maximum.
        """
        self._validate_added_numeric_effects(card_id, detail_text)

        maximum_total = self.maximum_customization_count(card_id)
        admissible: list[int] = []
        for observed_count in range(1, maximum_total + 1):
            try:
                resolution = self.resolve_clicked_customizations(
                    card_id,
                    detail_text,
                    observed_badge_count=observed_count,
                    generic_cost_frame_values=generic_cost_frame_values,
                )
            except ArenaCatalogError:
                continue
            if (
                resolution.badge_count_match
                and resolution.resolved_count == observed_count
            ):
                admissible.append(observed_count)
        return tuple(admissible)

    def resolve_effective_customizations_unconstrained(
        self,
        card_id: int,
        detail_text: str,
    ) -> dict[str, int]:
        """Resolve zero or one unique positive combination without badge input."""
        groups = self._matching_effect_groups(card_id, detail_text)
        if len(groups) != 1:
            raise ArenaCatalogError(
                f"clicked card {card_id} must resolve exactly one zero-or-positive customization state"
            )
        return groups[0]


    def has_complete_skill_card_effect_view(self, card_id: int, body: str) -> bool:
        """Require one legal group and the visible rows at the selected levels."""
        try:
            resolved = self.resolve_effective_customizations_unconstrained(card_id, body)
        except ArenaCatalogError:
            return False
        card = self._cards_by_id[card_id]
        anchors = self._detail_coverage_anchors(card, resolved)
        compact = _normalise_effect_text(body)
        missing = tuple(
            anchor for anchor in anchors
            if not self._detail_coverage_anchor_present(card, resolved, anchor, compact)
        )
        if not missing:
            return bool(anchors)
        if len(missing) != 1 or len(resolved) != 1 or not missing[0].startswith("元気の"):
            return False
        # A selected coefficient replaces the printed base row. It cannot
        # substitute for other action rows, or for an independent capture.
        key, level = next(iter(resolved.items()))
        try:
            return self._selected_genki_score_visible(
                card, self._customizations[int(key)], level, compact,
            ) and self.effective_customization_evidence_mode(
                card_id, body, expected_count=level, resolved=resolved,
            ) == "positive_unique"
        except ArenaCatalogError:
            return False

    def _selected_genki_score_visible(
        self, card: Mapping[str, Any], definition: Mapping[str, Any], level: int, compact: str,
    ) -> bool:
        """Cover only a pure self increment or the same timed action at a new level."""
        if (any(definition.get(k) for k in ("conditions", "cost", "limit", "forceInitialHand"))
                or card.get("effects") or _OCR_EFFECT_VIEW_BOUNDARY in compact
                or compact.count("元気の") != 1 or compact.count("%分スコア") != 1):
            return False
        cost = self._typed_cost_descriptor(card)
        if not cost or compact.count(cost[0]) != 1 or not _contains_exact_integer_token(compact, cost[0], cost[1]):
            return False
        self._assert_typed_detail_cost_atoms(card["id"], (compact,), expected_cost=cost[1])
        condition = _normalise_text(card.get("conditions"))
        if condition:
            threshold = re.fullmatch(r"(?:@usable)?if:genki>=([0-9]+)", condition)
            if (not threshold or compact.count("元気が") != 1
                    or not _contains_exact_integer_token(compact, "元気が", int(threshold[1]), "以上の場合、使用可")):
                return False
        actions = _normalise_text(card.get("actions"))
        coefficient = r"([0-9]+)(?:\.([0-9]{1,2}))?"
        formula = rf"score\+=genki\*{coefficient}"
        selected = _normalise_text(_selected_level_patch(definition.get("actions"), level))
        growth = _normalise_text(_selected_level_patch(definition.get("effects"), level))

        def percent(match: re.Match[str]) -> int:
            return 100 * int(match[1]) + int(((match[2] or "") + "00")[:2])

        if growth and not selected:
            base = re.fullmatch(formula + r";(?:genki=0|at:turn\{drawCard\(([1-9][0-9]*)\);limit:1\})", actions)
            change = re.fullmatch(r"at:prestage\{target:this\{g\.scoreByGenki\+=" + coefficient + r"\}\}", growth)
            if not base or not change or not percent(change):
                return False
            if base[3] is None:
                if compact.count("元気を") != 1 or "元気を0にする" not in compact:
                    return False
            elif (compact.count("枚引く") != 1
                  or not re.search(rf"次のターン、スキルカードを{_OCR_NUMERIC_TOKEN_BOUNDARY}?{base[3]}枚引く", compact)):
                return False
            expected = percent(base) + percent(change)
        elif selected and not growth:
            timed = r"@triggerat:startOfTurn\{" + formula + r";limit:([1-9][0-9]*)\}"
            base = re.fullmatch(r"genki\+=[0-9]+;" + timed, actions)
            change = re.fullmatch(timed, selected)
            if not base or not change or base[3] != change[3]:
                return False
            # Word wrapping must not turn a different scalar or duration
            # into the required one. Keep numeric boundaries intact.
            value, = _all_integer_increments(actions, "genki")
            if compact.count("元気+") != 1 or not _contains_exact_integer_token(compact, "元気+", value):
                return False
            prefix = rf"以降の{base[3]}ターンの間、ターン開{_OCR_NUMERIC_TOKEN_BOUNDARY}?始時、"
            if compact.count("以降の") != 1 or not re.search(prefix + rf"{_OCR_NUMERIC_TOKEN_BOUNDARY}?元気の", compact):
                return False
            expected = percent(change)
        else:
            return False
        return (
            expected > 0 and _added_score_formula_is_visible(compact, "元気", expected)
            and re.search(rf"元気の{expected}%分スコア上{_OCR_NUMERIC_TOKEN_BOUNDARY}?昇", compact) is not None
        )

    def delayed_genki_score_rows(self, card_id: int, body: str, full: str) -> tuple[str, ...]:
        """Require positive independent resolutions before checking a wrapped score row."""
        titles = [line for line in full.splitlines() if _normalise_skill_card_title_text(line) in self._cards_by_display_title]
        if len(titles) != 1 or self.confirm_clicked_skill_card_by_exact_title(titles[0]) != card_id:
            return ()
        card = self._cards_by_id[card_id]
        if (card.get("conditions") or card.get("effects") or card.get("forceInitialHand")
                or card.get("limit") != 1 or card.get("unique") is not True):
            return ()
        action = re.fullmatch(
            r"at:startOfTurn\{genki\+=([1-9][0-9]*);limit:([1-9][0-9]*)\};"
            r"at:turn\{score\+=genki\*([0-9]+)(?:\.([0-9]{1,2}))?;delay:([1-9][0-9]*);limit:1\}",
            _normalise_text(card.get("actions")),
        )
        cost = re.fullmatch(r"stamina-=([1-9][0-9]*)", _normalise_text(card.get("cost")))
        if not action or not cost or action[2] != action[5]:
            return ()
        percent = int(action[3]) * 100 + int(((action[4] or "") + "00")[:2])
        if not percent or _OCR_EFFECT_VIEW_BOUNDARY in body or _OCR_EFFECT_VIEW_BOUNDARY in full:
            return ()
        resolved = self.resolve_effective_customizations_unconstrained(card_id, body)
        if len(resolved) != 1 or self.resolve_effective_customizations_unconstrained(card_id, full) != resolved:
            return ()
        key, level = next(iter(resolved.items()))
        definition = self._customizations[int(key)]
        if any(definition.get(k) for k in ("conditions", "cost", "effects", "limit", "forceInitialHand")):
            return ()
        extra = re.fullmatch(
            r"genki\+=([1-9][0-9]*)", _normalise_text(_selected_level_patch(definition.get("actions"), level)),
        )
        if not extra or extra[1] == action[1] or any(
            self.effective_customization_evidence_mode(
                card_id, text, expected_count=level, resolved=resolved,
            ) != "positive_unique" for text in (body, full)
        ):
            return ()
        # Neither the resolver's input nor any general numeric boundary changes.
        return (
            f"体力消費{cost[1]}", f"以降の{action[2]}ターンの間、ターン開", f"始時、元気+{action[1]}",
            f"{int(action[5]) + 1}ターン後、元気の", f"{percent}%分スコア上昇", f"元気+{extra[1]}",
            "重複不可試験・ステージ中1回",
        )

    def _direct_exchange_rows(self, card, expected):
        """Only the literal exchange sequence and a single, direct scalar increase."""
        if (len(expected) != 1 or card.get("conditions") or card.get("effects")
                or card.get("limit") != 1 or card.get("unique") is not True):
            return None
        action = re.fullmatch(
            r"([A-Za-z]+)\+=([1-9][0-9]*);exchangeHand;(drawCard;)?cardUsesRemaining\+=1;?",
            _normalise_text(card.get("actions")),
        )
        if not action or action[1] not in _ADDED_NUMERIC_EFFECT_LABELS:
            return None
        key, level = next(iter(expected.items()))
        definition = self._customizations.get(int(key))
        if not definition or any(definition.get(k) for k in ("conditions", "cost", "actions", "limit", "forceInitialHand")):
            return None
        delta = _direct_prestage_target_this_increment(definition.get("effects"), action[1], level)
        if not delta:
            return None
        prefix, suffix = _ADDED_NUMERIC_EFFECT_LABELS[action[1]]
        scalar = f"{prefix}{int(action[2]) + delta}{suffix}"
        return (prefix, scalar, bool(action[3]))

    @staticmethod
    def _complete_exchange_view(compact, rows):
        prefix, scalar, draw = rows
        # An extra scalar outside the catalog domain can survive a unique
        # match. Count *all* markers and operands, including the wrapped +1.
        if (_ADDED_NUMERIC_EFFECT_MARKERS.findall(compact) != [prefix]
                or compact.count("スキルカード使用数") != 1 or compact.count("スキルカードを") != int(draw)
                or compact.count("手札を") != 1 or compact.count("試験・ステージ中") != 1
                or compact.count("重複不可") != 1 or "消費" in compact
                or len(re.findall(r"\+(?=\d)", compact)) != 1 + int(prefix.endswith("+"))):
            return False
        # The two icons beside these rows produced standalone glyphs in
        # both orders. Never skip a digit, a unit or an unknown character.
        gap = rf"{_OCR_NUMERIC_TOKEN_BOUNDARY}?(?:[★十令又中]{_OCR_NUMERIC_TOKEN_BOUNDARY}?)?"
        sequence = [re.escape(scalar) + r"(?!\d|[.,．，。]\d)", "手札をすべて入れ替える"]
        if draw:
            sequence.append("スキルカードを引く")
        sequence.extend(("スキルカード使用数追加", r"\+1(?!\d|[.,．，。]\d)", "重複不可試験・ステージ中1回"))
        return re.search(gap.join(sequence), compact) is not None

    def has_complete_cost_bound_view(
        self, card_id: int, body: str, full: str, values: tuple[int, ...], expected: Mapping[str, int],
    ) -> bool:
        """Admit a fresh positive view only when one measured cost is the sole ambiguity."""
        if len(values) != 3 or not all(type(v) is int and v == values[0] for v in values):
            return False
        try:
            self.certify_card_face_generic_cost(card_id, resolved=expected, frame_values=values)
            card = self._cards_by_id[card_id]
            rows = self._direct_exchange_rows(card, expected)
            if rows is None:
                return False
            titles = [line for line in full.splitlines() if _normalise_skill_card_title_text(line) in self._cards_by_display_title]
            if len(titles) != 1 or self.confirm_clicked_skill_card_by_exact_title(titles[0]) != card_id:
                return False
            for text in (body, full):
                if not self._complete_exchange_view(_normalise_effect_text(text), rows):
                    return False
                pair = self.resolve_generic_cost_ambiguity(card_id, text, observed_badge_count=None)
                if (pair.uses_independent_optional_absence or not pair.unenhanced_customizations
                        or expected not in (pair.unenhanced_customizations, pair.enhanced_customizations)):
                    return False
                resolved = self.resolve_effective_customizations_with_generic_cost_evidence(
                    card_id, text, generic_cost_frame_values=values,
                )
                if resolved != expected or self.effective_customization_evidence_mode(
                    card_id, text, expected_count=sum(resolved.values()), resolved=resolved,
                ) != "positive_unique":
                    return False
        except ArenaCatalogError:
            return False
        return True

    def resolve_generic_cost_ambiguity(
        self,
        card_id: int,
        detail_text: str,
        *,
        observed_badge_count: int | None,
        full_detail_text: str | None = None,
        effect_roi_text: str | None = None,
        effect_roi_title_bound: bool = False,
        effect_roi_observation_count: int = 0,
    ) -> GenericCostAmbiguityResolution:
        """Prove that one unreadable card-face cost is the only open bit.

        The result is deliberately a pair rather than an inferred truth.  It
        is valid only when the fixed catalog, settled detail text and every
        non-cost customization leave exactly two legal states.  Those states
        must differ solely by one single-level ``g.cost+=`` customization.
        """
        self._validate_added_numeric_effects(card_id, detail_text)
        self._validate_added_numeric_effects(card_id, full_detail_text or "")
        self._validate_added_numeric_effects(card_id, effect_roi_text or "")
        observation_text = _OCR_EFFECT_VIEW_BOUNDARY.join((detail_text, full_detail_text or "", effect_roi_text or ""))
        self._validate_partial_optional_effects(card_id, observation_text)

        if observed_badge_count is not None and (
            isinstance(observed_badge_count, bool)
            or not isinstance(observed_badge_count, int)
            or observed_badge_count < 1
        ):
            raise ArenaCatalogError(
                "generic-cost ambiguity requires a positive badge count or no count"
            )
        card = self._cards_by_id.get(card_id)
        if card is None:
            raise ArenaCatalogError(
                f"skill-card ID is absent from the bundled catalog: {card_id}"
            )
        available = self.available_customization_ids(card_id)
        generic_ids = tuple(
            customization_id
            for customization_id in available
            if self._pure_generic_cost_delta(customization_id) is not None
        )
        if len(generic_ids) != 1:
            raise ArenaCatalogError(
                f"card {card_id} must have exactly one generic-cost customization"
            )
        generic_id = generic_ids[0]
        if int(self._customizations[generic_id]["max"]) != 1:
            raise ArenaCatalogError(
                f"card {card_id} generic-cost customization must be single-level"
            )
        # This also proves that the fixed DSL exposes two distinct card-face
        # hypotheses.  The caller separately proves that their visual carrier
        # was attempted but remained inconclusive.
        self.generic_cost_hypotheses(card_id)

        matchers = {
            customization_id: self._cached_effective_detail_matcher(
                card,
                customization_id,
            )
            for customization_id in available
        }
        unsupported = tuple(
            customization_id
            for customization_id, matcher in matchers.items()
            if matcher is None
        )
        if unsupported:
            raise ArenaCatalogError(
                f"card {card_id} has unsupported final-effect signatures for customizations {unsupported!r}"
            )
        compact = _normalise_effect_text(detail_text)
        maximum_total = self.maximum_customization_count(card_id)
        candidates = tuple(
            group
            for expected_count in range(maximum_total + 1)
            for group in self.legal_customization_groups(
                card_id,
                expected_count=expected_count,
            )
            if all(
                matchers[customization_id](
                    compact,
                    group.get(str(customization_id), 0),
                )
                for customization_id in available
            )
        )
        if len(candidates) != 2:
            raise ArenaCatalogError(
                f"card {card_id} detail must leave exactly two generic-cost states; candidates={candidates!r}"
            )

        by_generic_level: dict[int, dict[str, int]] = {}
        non_cost_states: set[tuple[tuple[str, int], ...]] = set()
        for candidate in candidates:
            generic_level = int(candidate.get(str(generic_id), 0))
            if generic_level not in (0, 1) or generic_level in by_generic_level:
                raise ArenaCatalogError(
                    f"card {card_id} detail does not leave one state per generic-cost level"
                )
            normalized = {
                str(key): int(value)
                for key, value in candidate.items()
                if int(value) > 0
            }
            by_generic_level[generic_level] = normalized
            non_cost_states.add(
                tuple(
                    sorted(
                        (key, value)
                        for key, value in normalized.items()
                        if key != str(generic_id)
                    )
                )
            )
        if set(by_generic_level) != {0, 1} or len(non_cost_states) != 1:
            raise ArenaCatalogError(
                f"card {card_id} detail ambiguity is not limited to generic cost"
            )
        if observed_badge_count is not None and observed_badge_count not in {
            sum(candidate.values()) for candidate in by_generic_level.values()
        }:
            raise ArenaCatalogError(
                f"card {card_id} badge count {observed_badge_count} is outside the two generic-cost states"
            )

        # Unseen independent additions are absent. Baseline modifiers still
        # need a rendered baseline or their established scoped proof.
        representative = by_generic_level[0]
        observed = _normalise_effect_text(observation_text)
        absent = self._check_independent_optional_effects(card_id, matchers, observed)
        uses_independent_optional_absence = False
        native_only = full_detail_text is None and effect_roi_text is None
        coverage_kwargs = {
            "resolved": representative,
            "combined_detail_text": detail_text,
            "full_detail_text": full_detail_text,
            "effect_roi_text": effect_roi_text,
            "effect_roi_title_bound": effect_roi_title_bound,
            "effect_roi_observation_count": effect_roi_observation_count,
        }
        for customization_id in available:
            if customization_id == generic_id:
                continue
            level = int(representative.get(str(customization_id), 0))
            if level > 0:
                visible = self._positive_signature_is_visible(
                    card,
                    customization_id,
                    compact,
                    level,
                    resolved=representative,
                )
            else:
                visible = self._zero_signature_is_visible(
                    card,
                    customization_id,
                    compact,
                )
                definition = self._customizations[customization_id]
                addition = _added_action_contract(definition)
                independent_field = (
                    (addition is not None and addition[0] != "score")
                    or definition.get("forceInitialHand") is True
                )
                if not visible and customization_id in absent and independent_field:
                    uses_independent_optional_absence = visible = True
                if not visible and (
                    self._covered_target_growth_zero_signature_is_visible(
                        card, customization_id, **coverage_kwargs, native_only=native_only,
                    ) or self._covered_direct_score_zero_signature_is_visible(
                        card, customization_id, **coverage_kwargs, native_only=native_only,
                    )
                ):
                    uses_independent_optional_absence |= native_only
                    visible = True
                visible = visible or self._covered_view_merge_zero_signature_is_visible(
                    card, customization_id, **coverage_kwargs,
                )
            if not visible:
                raise ArenaCatalogError(
                    f"card {card_id} non-cost customization {customization_id} "
                    f"level {level} lacks an explicit detail signature or a "
                    "covered optional-row zero proof"
                )

        if uses_independent_optional_absence:
            title = _normalise_skill_card_title_text(card.get("name"))
            if not title or title not in _normalise_skill_card_title_text(detail_text):
                raise ArenaCatalogError(f"card {card_id} detail lacks the exact title anchor for optional effects")
            if not any(
                self._detail_coverage_anchor_present(card, representative, anchor, compact)
                for anchor in self._detail_coverage_anchors(card, representative)
            ):
                raise ArenaCatalogError(f"card {card_id} detail lacks a recognized body anchor for optional effects")

        return GenericCostAmbiguityResolution(
            generic_customization_id=generic_id,
            unenhanced_customizations=dict(by_generic_level[0]),
            enhanced_customizations=dict(by_generic_level[1]),
            uses_independent_optional_absence=uses_independent_optional_absence,
        )

    def _validate_customization_index(self) -> None:
        """Reject a mismatched or incomplete fixed ``gakumas-data`` snapshot."""

        if any(customization_id < 1 for customization_id in self._customizations):
            raise ArenaCatalogError("bundled customization IDs must be unique positive integers")
        referenced: set[int] = set()
        for card_id, card in self._cards_by_id.items():
            raw_ids = tuple(
                value
                for value in str(card.get("availableCustomizations", "")).split(",")
                if value
            )
            try:
                customization_ids = tuple(int(value) for value in raw_ids)
            except ValueError as error:
                raise ArenaCatalogError(
                    f"card {card_id} has a non-integer customization reference"
                ) from error
            if len(customization_ids) != len(set(customization_ids)):
                raise ArenaCatalogError(f"card {card_id} repeats a customization ID")
            missing = [value for value in customization_ids if value not in self._customizations]
            if missing:
                raise ArenaCatalogError(f"card {card_id} references missing customizations {missing!r}")
            referenced.update(customization_ids)
        for customization_id, definition in self._customizations.items():
            maximum = definition.get("max")
            if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
                raise ArenaCatalogError(f"customization {customization_id} has an invalid maximum")
            self._pure_generic_cost_delta(customization_id)
        unreferenced = sorted(set(self._customizations) - referenced)
        if unreferenced:
            raise ArenaCatalogError(f"bundled customizations are unreferenced: {unreferenced!r}")

    def _pure_generic_cost_delta(self, customization_id: int) -> int | None:
        """Return one pure card-face cost delta or reject an impure definition."""

        definition = self._customizations.get(customization_id)
        if definition is None:
            raise ArenaCatalogError(
                f"customization {customization_id} is absent from the bundled catalog"
            )
        effects = definition.get("effects")
        compact_effects = _normalise_text(effects)
        if "g.cost+=" not in compact_effects:
            return None
        empty_fields = tuple(
            field
            for field in self._GENERIC_COST_EMPTY_FIELDS
            if (value := definition.get(field)) is not None
            and (not isinstance(value, str) or bool(value.strip()))
        )
        maximum = definition.get("max")
        match = self._PURE_GENERIC_COST_EFFECT.fullmatch(compact_effects)
        if (
            definition.get("type") != "cost"
            or isinstance(maximum, bool)
            or not isinstance(maximum, int)
            or maximum != 1
            or empty_fields
            or match is None
        ):
            raise ArenaCatalogError(
                f"customization {customization_id} generic-cost DSL is not a pure "
                "single-level card-face cost change"
            )
        return int(match.group(1))

    def _move_random_to_top_descriptor(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> tuple[str, int] | None:
        definition = self._customizations.get(customization_id)
        if definition is None:
            raise ArenaCatalogError(
                f"customization {customization_id} is absent from the bundled catalog"
            )
        action = re.fullmatch(
            r"moveRandomToTopOfDeck\[(SSR|SR|T|N|R|L)&"
            r"\((deck|discarded)\|(deck|discarded)\)\]"
            r"\(([1-9][0-9]*)\);?",
            _normalise_text(definition.get("actions")),
        )
        if action is None:
            return None
        rarity, first_source, second_source, card_count_text = action.groups()
        extra_fields = tuple(
            field
            for field in (
                "conditions",
                "cost",
                "effects",
                "limit",
                "forceInitialHand",
            )
            if (value := definition.get(field)) not in (None, "", False)
        )
        maximum = definition.get("max")
        if (
            definition.get("type") != "effect"
            or isinstance(maximum, bool)
            or not isinstance(maximum, int)
            or maximum != 1
            or {first_source, second_source} != {"deck", "discarded"}
            or extra_fields
            or "moveRandomToTopOfDeck[" in _normalise_text(card.get("actions"))
        ):
            return None
        return rarity, int(card_count_text)

    def _conditional_score_multipliers_descriptor(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> tuple[int, int, int, int] | None:
        """Bind both tagged replacement rows and the inherited good-condition branch."""
        definition = self._customizations[customization_id]
        actions = _normalise_text(definition.get("actions"))
        if "goodConditionTurnsMultiplier" not in actions or "concentrationMultiplier" not in actions:
            return None
        base = re.fullmatch(
            r"@basescore\+=([1-9][0-9]*);@bonusif:goodConditionTurns>=1"
            r"\{score\+=([1-9][0-9]*)\};?",
            _normalise_text(card.get("actions")),
        )
        replacement = re.fullmatch(
            r"@basedo\{goodConditionTurnsMultiplier=([2-9][0-9]*);score\+=([1-9][0-9]*)\};"
            r"@bonusdo\{concentrationMultiplier=([2-9][0-9]*);score\+=([1-9][0-9]*)\};?",
            actions,
        )
        if (
            base is None or replacement is None
            or definition.get("type") != "effect"
            or type(definition.get("max")) is not int or definition["max"] != 1
            or any(definition.get(field) not in (None, "", False)
                   for field in ("conditions", "cost", "effects", "limit", "forceInitialHand"))
        ):
            return None
        base_score, bonus_score = map(int, base.groups())
        good_multiplier, replaced_base, concentration_multiplier, replaced_bonus = map(int, replacement.groups())
        if (base_score, bonus_score) != (replaced_base, replaced_bonus):
            return None
        return base_score, bonus_score, good_multiplier, concentration_multiplier

    @staticmethod
    def _conditional_score_multipliers_level_is_visible(
        compact: str, level: int, operands: tuple[int, int, int, int],
    ) -> bool:
        if level not in (0, 1):
            return False
        base_score, bonus_score, good_multiplier, concentration_multiplier = operands
        conditional_row = rf"(?<!絶)好調状態の場合[、,]?スコア\+{bonus_score}(?![0-9]|[.,．，。][0-9])"
        base_row = rf"スコア\+{base_score}(?![0-9]|[.,．，。][0-9])"
        base_annotation = rf"\(?好調効果を{good_multiplier}倍適用\)?"
        bonus_annotation = rf"\(?集中効果を{concentration_multiplier}倍適用\)?"
        complete_base = False
        complete_positive = False
        annotated = False
        conflicting = False
        for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY):
            complete_base |= bool(re.search(base_row, view) and re.search(conditional_row, view))
            complete_positive |= bool(
                re.search(base_row + base_annotation, view)
                and re.search(conditional_row + bonus_annotation, view)
            )
            annotated |= "好調効果を" in view or "集中効果を" in view
            for label, expected in (("好調", good_multiplier), ("集中", concentration_multiplier)):
                conflicting |= any(int(value) != expected for value in re.findall(rf"{label}効果を([0-9]+)倍適用", view))
        if level == 1:
            return complete_positive and not conflicting
        return complete_base and not annotated

    def _good_condition_applied_score_descriptor(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> tuple[int, int, int] | None:
        """Describe one exact ``@base do`` good-condition score replacement.

        This customization family keeps the base score and proportional
        good-condition score, but applies a visible multiplier annotation to
        the base score row.  Bind every operand in both catalog actions so the
        annotation can be positive evidence without relying on a card ID or
        on the absence of a sibling row.
        """

        definition = self._customizations.get(customization_id)
        if definition is None:
            raise ArenaCatalogError(
                f"customization {customization_id} is absent from the bundled catalog"
            )
        base = re.fullmatch(
            r"@basescore\+=([1-9][0-9]*);"
            r"score\+=goodConditionTurns\*([1-9][0-9]*);?",
            _normalise_text(card.get("actions")),
        )
        replacement = re.fullmatch(
            r"@basedo\{goodConditionTurnsMultiplier=([2-9][0-9]*);"
            r"score\+=([1-9][0-9]*)\};"
            r"do\{score\+=goodConditionTurns\*([1-9][0-9]*)\};?",
            _normalise_text(definition.get("actions")),
        )
        extra_fields = tuple(
            field
            for field in (
                "conditions",
                "cost",
                "effects",
                "limit",
                "forceInitialHand",
            )
            if (value := definition.get(field)) not in (None, "", False)
        )
        maximum = definition.get("max")
        if (
            definition.get("type") != "effect"
            or isinstance(maximum, bool)
            or not isinstance(maximum, int)
            or maximum != 1
            or base is None
            or replacement is None
            or extra_fields
        ):
            return None
        base_score, base_coefficient = (int(value) for value in base.groups())
        multiplier, replaced_score, replaced_coefficient = (
            int(value) for value in replacement.groups()
        )
        if (
            replaced_score != base_score
            or replaced_coefficient != base_coefficient
        ):
            return None
        return base_score, multiplier, base_coefficient

    @staticmethod
    def _good_condition_applied_score_level_is_visible(
        compact: str,
        level: int,
        *,
        base_score: int,
        multiplier: int,
        coefficient: int,
    ) -> bool:
        """Match one complete multiplier-annotated score view.

        Independent OCR views may omit the parenthetical annotation. One
        complete positive view therefore overrides a plain view, while the
        score row and its proportional companion must still occur together
        inside the same atomic view. Operands split across the protected view
        boundary never manufacture positive evidence.
        """

        if level not in (0, 1):
            return False
        positive_row = re.compile(
            rf"スコア\+{base_score}"
            rf"\(好調効果を{multiplier}倍適用\)"
        )
        annotation_prefix = f"スコア+{base_score}(好調効果を"
        proportional_row = f"好調の{coefficient * 100}%分スコア上昇"
        complete_base_view_seen = False
        positive_view_seen = False
        conflicting_annotation_seen = False
        for atomic_view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY):
            base_visible = _contains_exact_integer_token(
                atomic_view,
                "スコア+",
                base_score,
            )
            complete_base_view_seen = complete_base_view_seen or (
                base_visible and proportional_row in atomic_view
            )
            positive_view_seen = positive_view_seen or (
                base_visible
                and proportional_row in atomic_view
                and positive_row.search(atomic_view) is not None
            )
            conflicting_annotation_seen = conflicting_annotation_seen or (
                annotation_prefix in atomic_view
                and positive_row.search(atomic_view) is None
            )
        if level == 1:
            return positive_view_seen
        return (
            complete_base_view_seen
            and not positive_view_seen
            and not conflicting_annotation_seen
        )

    def _dynamic_full_power_score_times_descriptor(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> tuple[int, int, int] | None:
        """Describe one strictly rendered dynamic-score repetition patch.

        The contest UI renders ``score+=B+cumulativeFullPowerCharge*M`` as
        one score row whose operands remain visible, then appends ``(N回)``
        when a direct prestage ``scoreTimes`` patch repeats that row. Keep
        this family narrower than the general score grammar so an unrelated
        dynamic expression can never inherit the carrier.
        """

        definition = self._customizations.get(customization_id)
        if definition is None:
            raise ArenaCatalogError(
                f"customization {customization_id} is absent from the bundled catalog"
            )
        increment = _direct_prestage_target_this_increment(
            definition.get("effects"),
            "scoreTimes",
            1,
        )
        actions = _normalise_text(card.get("actions"))
        score_actions = tuple(
            re.finditer(r"(?<![.A-Za-z])score\+=", actions)
        )
        dynamic = re.search(
            r"(?:^|;)score\+=([1-9][0-9]*)"
            r"\+cumulativeFullPowerCharge\*([0-9]+(?:\.[0-9]+)?)"
            r"(?=;|$)",
            actions,
        )
        extra_fields = tuple(
            field
            for field in (
                "conditions",
                "cost",
                "actions",
                "limit",
                "forceInitialHand",
            )
            if (value := definition.get(field)) not in (None, "", False)
        )
        maximum = definition.get("max")
        if (
            definition.get("type") != "score"
            or isinstance(maximum, bool)
            or not isinstance(maximum, int)
            or maximum != 1
            or increment is None
            or len(score_actions) != 1
            or dynamic is None
            or extra_fields
        ):
            return None

        multiplier_text = dynamic.group(2)
        whole, separator, fraction = multiplier_text.partition(".")
        scale = 10 ** len(fraction) if separator else 1
        numerator = int(whole) * scale + (int(fraction) if fraction else 0)
        scaled_percent = numerator * 100
        if numerator <= 0 or scaled_percent % scale:
            return None
        return int(dynamic.group(1)), scaled_percent // scale, increment

    @staticmethod
    def _visible_dynamic_full_power_score_repetitions(
        compact: str,
        *,
        base_score: int,
        full_power_percent: int,
    ) -> int | None:
        """Read the repetition count only from one complete atomic UI row."""

        score_anchor = (
            rf"スコア\+{base_score}(?![0-9]|[.,．，。][0-9])"
        )
        canonical = (
            score_anchor
            + rf"\(累積全力値の(?:[＊*×])?{full_power_percent}%分"
            + r"(?:、|,|，)スコア上昇量増加\)"
        )
        # Vertical OCR orders boxes by their top edge. In the live panel the
        # right-side ``全力値の`` fragment can be one pixel higher than the
        # left-side ``スコア+B（累積`` fragment, yielding this deterministic
        # row-local permutation. Keep the alternative contiguous and bind the
        # same complete operands; do not accept freely scattered anchors.
        vertical_ocr = (
            "全力値の"
            + score_anchor
            + rf"\(累積(?:[＊*×])?{full_power_percent}%分"
            + r"(?:、|,|，)スコア上昇量増加\)"
        )
        row = re.compile(rf"(?:{canonical}|{vertical_ocr})")
        repetitions: list[int] = []
        for atomic_view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY):
            matches = tuple(row.finditer(atomic_view))
            if len(matches) > 1:
                # Multiple carriers inside one OCR observation are ambiguous.
                # The same carrier repeated once per independently certified
                # view is not: the boundary must remain semantic here instead
                # of turning compatible full/ROI observations into duplicates.
                return None
            if not matches:
                continue
            tail = atomic_view[matches[0].end() :]
            if not tail.startswith("("):
                repetitions.append(1)
                continue
            repetition = re.match(r"\(([1-9][0-9]*)回(まで)?\)", tail)
            if repetition is None:
                # One enlarged title-bound ROI can splice a clipped
                # background row into the repetition suffix (for example
                # ``(2-ジ3回)``).  That atomic OCR view proves no count; it
                # must not erase a complete, agreeing count from another
                # independently certified view.  With no complete view the
                # method still returns ``None`` below.
                continue
            if repetition.group(2) is not None:
                return None
            repetitions.append(int(repetition.group(1)))
        if not repetitions or len(set(repetitions)) != 1:
            return None
        return repetitions[0]

    def _dynamic_full_power_score_times_level_is_visible(
        self,
        card: Mapping[str, Any],
        customization_id: int,
        compact: str,
        level: int,
    ) -> bool:
        descriptor = self._dynamic_full_power_score_times_descriptor(
            card,
            customization_id,
        )
        if descriptor is None or level not in (0, 1):
            return False
        base_score, full_power_percent, increment = descriptor
        repetitions = self._visible_dynamic_full_power_score_repetitions(
            compact,
            base_score=base_score,
            full_power_percent=full_power_percent,
        )
        return repetitions == 1 + increment * level

    @staticmethod
    def _upgrade_hand_detail_signature(
        card: Mapping[str, Any],
        compact: str,
    ) -> bool | None:
        # An existing base action cannot prove whether an identical optional
        # action was added. Preserve that real ambiguity for such catalogs.
        if re.search(
            r"\bupgradeHand\b",
            f"{card.get('actions', '')};{card.get('effects', '')}",
        ):
            return None
        # Match one complete hand-wide action, not scattered background words.
        # Normalization already joins legal OCR line wraps and retains the
        # non-collapsible boundary between independently recognized views.
        return re.search(
            r"手札(?:(?:の|にある)スキルカード)?をすべて"
            r"(?:試験・ステージ中|レッスン中|ステージ中)?強化",
            compact,
        ) is not None

    @staticmethod
    def _good_impression_score_coefficient(card: Mapping[str, Any]) -> float | None:
        # A bare operand is multiplication by one.  Do not truncate a larger
        # expression or assign one visible percentage to two scoring actions.
        actions = str(card.get("actions", ""))
        bare = re.findall(
            r"(?:^|[;{])\s*score\+=goodImpressionTurns\s*(?=[;}]|$)", actions,
        )
        if not bare:
            # Preserve the established explicit-multiplier path, including
            # cards with repeated equal scores in different conditional blocks.
            explicit = re.search(r"score\+=goodImpressionTurns\*([0-9]+(?:\.[0-9]+)?)", actions)
            return float(explicit.group(1)) if explicit else None
        if len(bare) != 1 or actions.count("score+=goodImpressionTurns") != 1:
            return None
        return 1.0

    @staticmethod
    def _good_impression_score_is_visible(compact: str, percent: int) -> bool:
        views = tuple(view for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY) if "好印象の" in view)
        if any(len(set(re.findall(r"好印象の([0-9]+)%分スコア", view))) > 1 for view in views):
            raise ArenaCatalogError("one effect detail OCR view contains mutually exclusive good-impression percentages")
        return bool(views) and all(
            view.count("好印象の") == 1
            and re.findall(r"好印象の([0-9]+)%分スコア", view) == [str(percent)]
            for view in views
        )

    def _named_action_threshold_descriptor(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> tuple[str, int, int] | None:
        """Bind a pure threshold replacement to one uniquely rendered field.

        Anchors are DSL identities, not displayed text.  Repeated conditions
        on the same field cannot be attributed from their text alone.
        """
        definition = self._customizations[customization_id]
        if int(definition["max"]) != 1 or any(
            definition.get(key) not in (None, "")
            for key in ("conditions", "effects", "cost", "limit", "forceInitialHand")
        ):
            return None
        patch = re.fullmatch(
            r"@([A-Za-z_][A-Za-z_0-9]*)\s+if:"
            r"(concentration|goodConditionTurns)>=([0-9]+)",
            str(definition.get("actions", "")).strip(),
        )
        if patch is None:
            return None
        anchor, field, custom_text = patch.groups()
        actions = str(card.get("actions", ""))
        base = re.findall(
            rf"@{re.escape(anchor)}\s+if:{field}>=([0-9]+)\s*\{{", actions,
        )
        if (
            len(base) != 1
            or len(re.findall(rf"@{re.escape(anchor)}\b", actions)) != 1
            or len(re.findall(rf"\bif:{field}\b", actions)) != 1
            or re.search(rf"\bif:{field}\b", str(card.get("conditions", "")))
        ):
            return None
        base_threshold, custom_threshold = int(base[0]), int(custom_text)
        if base_threshold == custom_threshold:
            return None
        for other_id in self.available_customization_ids(int(card["id"])):
            if other_id != customization_id and re.search(
                rf"@{re.escape(anchor)}\b",
                str(self._customizations[other_id].get("actions", "")),
            ):
                return None
        return field, base_threshold, custom_threshold

    @staticmethod
    def _named_action_threshold_is_visible(compact: str, field: str, threshold: int) -> bool:
        label, unit = (
            ("集中", "") if field == "concentration" else ("好調", "ターン")
        )
        prefix = rf"(?<!絶){label}が"
        views = tuple(view for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY) if re.search(prefix, view))
        return bool(views) and all(
            len(re.findall(prefix, view)) == 1
            and re.search(rf"{prefix}{threshold}{unit}以上", view) is not None
            for view in views
        )

    def _good_impression_buff_descriptor(
        self, card: Mapping[str, Any], customization_id: int,
    ) -> tuple[int, int] | None:
        """Bind the real preview's 好印象強化 sentence to its DSL operands."""
        definition = self._customizations[customization_id]
        action = re.fullmatch(
            r"setGoodImpressionTurnsEffectBuff\(([0-9]+(?:\.[0-9]+)?),([1-9][0-9]*)\);?",
            _normalise_text(definition.get("actions")),
        )
        if (
            action is None or definition.get("max") != 1
            or any(definition.get(field) not in (None, "", False) for field in (
                "conditions", "cost", "effects", "forceInitialHand", "limit",
            ))
            or any("setGoodImpressionTurnsEffectBuff" in str(card.get(field) or "")
                   for field in ("actions", "effects"))
        ):
            return None
        percent = Decimal(action.group(1)) * 100
        if percent <= 0 or percent != percent.to_integral_value():
            return None
        return int(percent), int(action.group(2))

    def _validate_good_impression_buff_effect(self, card_id: int, detail_text: str) -> None:
        # Absence retains the existing complete-detail contract. A present but
        # damaged row must not be filled from a badge count or another effect.
        if not isinstance(detail_text, str) or "強" not in detail_text or "好" not in detail_text:
            return
        compact = _normalise_effect_text(detail_text)
        if "好印象強化" not in compact:
            return
        card = self._cards_by_id.get(card_id)
        if card is None:
            return
        operands = {
            descriptor for identifier in self.available_customization_ids(card_id)
            if (descriptor := self._good_impression_buff_descriptor(card, identifier)) is not None
        }
        if not operands:
            return
        patterns = tuple(re.compile(rf"好印象強化\+{percent}%\({turns}ターン\)")
                         for percent, turns in operands)
        for view_index, view in enumerate(compact.split(_OCR_EFFECT_VIEW_BOUNDARY)):
            markers = tuple(re.finditer("好印象強化", view))
            if len(markers) > 1 or any(
                not any(pattern.match(view, marker.start()) for pattern in patterns)
                for marker in markers
            ):
                raise ArenaCatalogError(
                    f"malformed good-impression buff effect: card {card_id}, view {view_index}"
                )

    def repeated_action_literals(self, card_id: int) -> tuple[_RepeatedAddition, ...]:
        """Cache only catalog descriptors, never OCR observations or counts."""
        if card_id not in self._repeated_additions:
            card = self._cards_by_id[card_id]
            self._repeated_additions[card_id] = tuple(
                literal
                for cid in self.available_customization_ids(card_id)
                if (literal := getattr(
                    self._cached_effective_detail_matcher(card, cid), "repeated_literal", None,
                )) is not None
            )
        return self._repeated_additions[card_id]

    def _cached_effective_detail_matcher(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> Any:
        """Reuse static matchers for this fixed catalog; never cache observations.

        A different bundle creates a new catalog and therefore a new cache.
        Detached rows use the original builder, including diagnostic DSL probes.
        Mutating this catalog's private rows is not a runtime update mechanism.
        """
        card_id = card.get("id")
        if not isinstance(card_id, int) or self._cards_by_id.get(card_id) is not card:
            return self._effective_detail_matcher(card, customization_id)
        key = (card_id, customization_id)
        if key not in self._effective_detail_matchers:
            self._effective_detail_matchers[key] = self._effective_detail_matcher(card, customization_id)
        return self._effective_detail_matchers[key]

    def _effective_detail_matcher(
        self,
        card: Mapping[str, Any],
        customization_id: int,
    ) -> Any:
        definition = self._customizations.get(customization_id)
        if definition is None:
            raise ArenaCatalogError(
                f"customization {customization_id} is absent from the bundled catalog"
            )

        if "moveRandomToTopOfDeck[" in _normalise_text(
            definition.get("actions")
        ):
            move_random_to_top = self._move_random_to_top_descriptor(
                card,
                customization_id,
            )
            if move_random_to_top is None:
                return None
            rarity, card_count = move_random_to_top
            visible_pattern = re.compile(
                rf"ランダムな山札か捨(?:て)?札にある"
                rf"スキルカード\({re.escape(rarity)}\)"
                rf"{card_count}枚を山札の[一ー]番上に移動"
            )

            def match_move_random_to_top(
                compact: str,
                count: int,
                *,
                rarity: str = rarity,
                card_count: int = card_count,
                visible_pattern: Any = visible_pattern,
            ) -> bool:
                # This action has a stable, fully rendered contest-detail row.
                # Bind every semantic operand from the DSL instead of matching
                # loose words or fragments from independent OCR views.
                del rarity, card_count
                visible = visible_pattern.search(compact) is not None
                return visible is (count > 0)

            return match_move_random_to_top

        normalized_customization_actions = _normalise_text(
            definition.get("actions")
        )
        if (
            "goodConditionTurnsMultiplier" in normalized_customization_actions
            and "concentrationMultiplier" in normalized_customization_actions
        ):
            operands = self._conditional_score_multipliers_descriptor(card, customization_id)
            if operands is None:
                # Never mistake an unhandled replacement for a scalar addition
                # merely because it retains the base score literal.
                return None

            def match_conditional_score_multipliers(compact: str, count: int) -> bool:
                return self._conditional_score_multipliers_level_is_visible(compact, count, operands)

            return match_conditional_score_multipliers
        if "setGoodImpressionTurnsEffectBuff" in normalized_customization_actions:
            impression_buff = self._good_impression_buff_descriptor(card, customization_id)
            if impression_buff is None:
                return None
            percent, turns = impression_buff
            visible_pattern = re.compile(
                rf"好印象強化\+{percent}%\({turns}ターン\)"
            )

            def match_good_impression_buff(compact: str, count: int) -> bool:
                if count not in (0, 1):
                    return False
                visible = visible_pattern.search(compact) is not None
                return visible if count else "好印象強化" not in compact

            return match_good_impression_buff
        good_condition_applied_score = (
            self._good_condition_applied_score_descriptor(
                card,
                customization_id,
            )
        )
        if good_condition_applied_score is not None:
            base_score, multiplier, coefficient = good_condition_applied_score

            def match_good_condition_applied_score(
                compact: str,
                count: int,
                *,
                base_score: int = base_score,
                multiplier: int = multiplier,
                coefficient: int = coefficient,
            ) -> bool:
                return self._good_condition_applied_score_level_is_visible(
                    compact,
                    count,
                    base_score=base_score,
                    multiplier=multiplier,
                    coefficient=coefficient,
                )

            return match_good_condition_applied_score
        if re.fullmatch(
            r"@basedo\{goodConditionTurnsMultiplier=[2-9][0-9]*;"
            r"score\+=[1-9][0-9]*\};"
            r"do\{score\+=goodConditionTurns\*[1-9][0-9]*\};?",
            normalized_customization_actions,
        ):
            # A complex replacement row must never fall through to the simple
            # additive matcher merely because both DSLs contain ``score+=N``.
            # Unsupported or impure variants remain explicitly fail-closed.
            return None

        typed_cost = re.fullmatch(
            r"(concentration|cost|stamina|fullPowerCharge|goodConditionTurns|goodImpressionTurns|motivation|perfectConditionTurns)-=([0-9]+)",
            str(card.get("cost", "")),
        )
        cost_delta = re.search(
            r"g\.typedCost\+=([0-9]+)", str(definition.get("effects", ""))
        )
        if typed_cost and cost_delta:
            labels = {
                "concentration": "集中消費",
                "cost": "体力消費",
                "stamina": "体力消費",
                "fullPowerCharge": "全力値消費",
                "goodConditionTurns": "好調消費",
                "goodImpressionTurns": "好印象消費",
                "motivation": "やる気消費",
                "perfectConditionTurns": "絶好調消費",
            }
            label = labels[typed_cost.group(1)]
            base_value = int(typed_cost.group(2))
            delta = int(cost_delta.group(1))

            def match_typed_cost(compact: str, count: int) -> bool:
                expected = max(0, base_value - delta * count)
                if expected == 0:
                    return label not in compact or _contains_exact_integer_token(
                        compact,
                        label,
                        0,
                    )
                return _contains_exact_integer_token(
                    compact,
                    label,
                    expected,
                )

            return match_typed_cost

        if re.search(
            r"g\.scoreTimes\+=([1-9][0-9]*)",
            str(definition.get("effects", "")),
        ):
            if self._dynamic_full_power_score_times_descriptor(
                card,
                customization_id,
            ) is not None:

                def match_dynamic_full_power_score_times(
                    compact: str,
                    count: int,
                ) -> bool:
                    return self._dynamic_full_power_score_times_level_is_visible(
                        card,
                        customization_id,
                        compact,
                        count,
                    )

                return match_dynamic_full_power_score_times

            customization_effects = str(definition.get("effects", ""))
            base_score_values = _all_literal_integer_increments(
                card.get("actions"),
                "score",
            )
            base_growth_score = (
                re.search(
                    r"@grow\s+.*?target:this\s*\{\s*g\.score\+=([0-9]+)",
                    str(card.get("effects", "")),
                )
                if "@grow" in customization_effects
                else None
            )
            direct_score_times = _direct_prestage_target_this_increment(
                definition.get("effects"),
                "scoreTimes",
                1,
            )
            if "@grow" not in customization_effects and direct_score_times is None:
                return None
            if direct_score_times is not None and not base_score_values:
                # A dynamic score expression needs a frozen UI carrier; its
                # leading constant is not an independently rendered score.
                return None
            if direct_score_times is not None and int(definition["max"]) != 1:
                return None

            direct_score_times_groups: tuple[
                tuple[Mapping[str, int], tuple[str, ...]],
                ...,
            ] = ()
            if direct_score_times is not None:
                card_id = int(card["id"])
                maximum_total = self.maximum_customization_count(card_id)
                signatures: list[tuple[Mapping[str, int], tuple[str, ...]]] = []
                # Observe a repeated score even when adding that repetition
                # would exceed the cap. Its presence must still rule out zero.
                for expected_count in range(maximum_total + 1):
                    for other_levels in self.legal_customization_groups(
                        card_id,
                        expected_count=expected_count,
                    ):
                        if str(customization_id) in other_levels:
                            continue
                        group = {**other_levels, str(customization_id): 1}
                        selected_score_delta = self._selected_direct_growth_increment(
                            group,
                            "score",
                        )
                        anchors = (
                            f"スコア+{base_score_values[0] + selected_score_delta}",
                        )
                        signatures.append((group, anchors))
                direct_score_times_groups = tuple(signatures)

            def match_score_times(compact: str, count: int) -> bool:
                if base_growth_score is None:
                    if not base_score_values:
                        return False
                    repeated = any(
                        self._detail_counted_score_anchor_present(
                            card,
                            group,
                            anchor,
                            compact,
                        )
                        for group, anchors in direct_score_times_groups
                        for anchor in anchors
                    )
                    if repeated or count > 0:
                        return repeated is (count > 0)
                    # A visible but unsupported repetition is not evidence
                    # for zero. Otherwise a missed annotation can teach a
                    # two-customization glyph as count one to the task pool.
                    unchanged_repeated = any(
                        self._detail_counted_score_anchor_present(
                            card,
                            {key: value for key, value in group.items() if key != str(customization_id)},
                            anchor,
                            compact,
                        )
                        for group, anchors in direct_score_times_groups
                        for anchor in anchors
                    )
                    score_anchor_seen = any(
                        re.search(re.escape(anchor) + r"(?![0-9])", compact)
                        for _, anchors in direct_score_times_groups
                        for anchor in anchors
                    )
                    # Missing rows remain compatible with level zero for the
                    # existing badge-constrained combination solver. They do
                    # not become visible zero evidence in the cross-view gate.
                    # A present but broken suffix has no such compatibility.
                    return not score_anchor_seen or unchanged_repeated or any(
                        self._detail_uncounted_score_anchor_present(
                            card, int(anchor.removeprefix("スコア+")), compact,
                        )
                        for _, anchors in direct_score_times_groups
                        for anchor in anchors
                    )
                score = int(base_growth_score.group(1))
                base_visible = _contains_exact_integer_token(
                    compact,
                    "スコア値増加+",
                    score,
                )
                times_visible = (
                    _contains_exact_integer_token(
                        compact,
                        "スコア上昇回数増加+",
                        1,
                    )
                    and "2回まで" in compact
                )
                return (
                    base_visible and times_visible
                    if count > 0
                    else base_visible and not times_visible
                )

            return match_score_times

        stance_growth = _stance_triggered_score_growth(definition)
        if stance_growth is not None:
            stance, values = stance_growth

            def match_stance_triggered_growth(compact: str, count: int) -> bool:
                sections = tuple(
                    section for view in compact.split(_OCR_EFFECT_VIEW_BOUNDARY)
                    for section in view.split("成長")[1:]
                )
                if not sections:
                    return count == 0 and "スコア値増加" not in compact
                observed = {
                    value
                    for section in sections
                    if stance in section.partition("スコア値増加")[0]
                    for value in re.findall(r"スコア値増加([+−-]?[0-9]+(?:[.,][0-9]+)?)", section)
                }
                return 1 <= count <= len(values) and observed == {f"+{values[count - 1]}"}

            return match_stance_triggered_growth

        scalar_labels = {
            "goodConditionTurns": ("好調", "ターン"),
            "goodImpressionTurns": ("好印象+", ""),
            "perfectConditionTurns": ("絶好調", "ターン"),
            "concentration": ("集中+", ""),
            "genki": ("元気+", ""),
            "motivation": ("やる気+", ""),
            "fullPowerCharge": ("全力値+", ""),
            "halfCostTurns": ("消費体力減少", "ターン"),
            "score": ("スコア+", ""),
        }
        for field, (prefix, suffix) in scalar_labels.items():
            maximum = int(definition["max"])
            deltas = {
                level: _direct_prestage_target_this_increment(definition.get("effects"), field, level)
                for level in range(1, maximum + 1)
            }
            if not any(value is not None for value in deltas.values()):
                continue
            base_value = _first_integer_increment(card.get("actions"), field)
            if base_value is None:
                return None
            card_used_sections = _card_used_scalar_sections(card.get("actions"), field)
            require_boundary = card_used_sections is not None and any(
                base_value + delta in card_used_sections[1]
                for delta in (0, *(value for value in deltas.values() if value is not None))
            )

            def match_scalar_growth(
                compact: str,
                count: int,
                *,
                base_value: int = base_value,
                deltas: Mapping[int, int | None] = deltas,
                prefix: str = prefix,
                suffix: str = suffix,
                card_used_sections: tuple[tuple[int, ...], tuple[int, ...]] | None = card_used_sections,
                require_boundary: bool = require_boundary,
            ) -> bool:
                delta = 0 if count == 0 else deltas.get(count)
                if delta is None:
                    return False
                return _contains_exact_integer_token(
                    _initial_scalar_detail_text(
                        compact, prefix, suffix, card_used_sections,
                        require_boundary=require_boundary,
                    )
                    if card_used_sections is not None else compact,
                    prefix,
                    base_value + delta,
                    suffix,
                )

            return match_scalar_growth

        simple_action_labels = {
            "goodConditionTurns": ("好調", "ターン"),
            "goodImpressionTurns": ("好印象+", ""),
            "perfectConditionTurns": ("絶好調", "ターン"),
            "concentration": ("集中+", ""),
            "genki": ("元気+", ""),
            "motivation": ("やる気+", ""),
            "fullPowerCharge": ("全力値+", ""),
            "halfCostTurns": ("消費体力減少", "ターン"),
            "turnsRemaining": ("ターン追加+", ""),
            "score": ("スコア+", ""),
        }
        added_contract = _added_action_contract(definition)
        if added_contract is not None and added_contract[0] in simple_action_labels:
            field, added_value, contract_kind = added_contract
            prefix, suffix = simple_action_labels[field]
            base_values = _all_literal_integer_increments(card.get("actions"), field)
            base_has_same_token = added_value in base_values
            if base_has_same_token and contract_kind != "literal_addition":
                # A replacement sharing one literal needs its own descriptor;
                # compatibility must not admit a new ambiguous base pairing.
                return None

            def match_added_action(
                compact: str,
                count: int,
                *,
                prefix: str = prefix,
                added_value: int = added_value,
                suffix: str = suffix,
                base_has_same_token: bool = base_has_same_token,
            ) -> bool:
                if count not in (0, 1):
                    return False
                visible = _contains_exact_integer_token(
                    compact,
                    prefix,
                    added_value,
                    suffix,
                )
                if base_has_same_token:
                    # Bare text, overlapping boxes and repeated crops of a
                    # single line are still ambiguous. A separately located
                    # addition excludes zero for inference AND certification.
                    confirmed = isinstance(compact, _EffectRowText) and (
                        card.get("id"), customization_id
                    ) in compact.confirmed_additions
                    return visible and (count == 1 or not confirmed)
                return visible is (count > 0)

            if base_has_same_token:
                match_added_action.repeated_literal = _RepeatedAddition(
                    customization_id, f"{prefix}{added_value}{suffix}",
                    re.compile(
                        rf"{_numeric_effect_label_pattern(prefix)}(-?[0-9]+)"
                        rf"(?!\d|[.,．，。]\d){re.escape(suffix)}"
                    ),
                    frozenset(map(str, base_values)), base_values.count(added_value) + 1,
                )
            match_added_action.action_contract = contract_kind
            return match_added_action

        if any(
            re.search(rf"(?<![.A-Za-z0-9_]){field}\+=[0-9]", normalized_customization_actions)
            for field in simple_action_labels
        ):
            # No later label-only branch may launder an unhandled scalar
            # expression or a compound patch into supported detail semantics.
            return None

        if definition.get("forceInitialHand") is True:

            def match_force_initial_hand(compact: str, count: int) -> bool:
                visible = "試験・ステージ開始時手札に入る" in compact
                return visible is (count > 0)

            return match_force_initial_hand

        card_use_delta = re.fullmatch(
            r"cardUsesRemaining\+=([0-9]+)",
            _normalise_text(definition.get("actions")),
        )
        if card_use_delta:
            added_uses = int(card_use_delta.group(1))
            base_has_same_addition = (
                re.search(
                    rf"(?:^|;)cardUsesRemaining\+={added_uses}(?:;|$)",
                    _normalise_text(card.get("actions")),
                )
                is not None
            )

            def match_card_use_addition(compact: str, count: int) -> bool:
                if base_has_same_addition:
                    return True
                # Full-screen contest OCR may interleave the right-hand +N
                # value with parameter columns. The label itself is absent
                # from the base card and therefore remains the stable signal.
                visible = "スキルカード使用数追加" in compact
                return visible is (count > 0)

            return match_card_use_addition

        named_threshold = self._named_action_threshold_descriptor(card, customization_id)
        if named_threshold is not None:
            field, base_threshold, custom_threshold = named_threshold
            named_thresholds = tuple(
                descriptor
                for other_id in self.available_customization_ids(int(card["id"]))
                if (descriptor := self._named_action_threshold_descriptor(card, other_id))
                is not None
            )

            def match_named_action_threshold(compact: str, count: int) -> bool:
                if count not in (0, 1):
                    return False
                # Preserve legacy completion for missing rows.  Only an
                # explicitly rendered invalid or conflicting peer value vetoes
                # positive evidence from another condition in the same card.
                if not all(
                    not re.search(rf"(?<!絶){'集中' if key == 'concentration' else '好調'}が", compact)
                    or any(self._named_action_threshold_is_visible(compact, key, value) for value in (base, custom))
                    for key, base, custom in named_thresholds
                ):
                    return False
                return self._named_action_threshold_is_visible(
                    compact, field, custom_threshold if count else base_threshold,
                )

            return match_named_action_threshold

        condition = str(definition.get("conditions", ""))
        condition_match = re.fullmatch(
            r"@usable if:(goodConditionTurns|goodImpressionTurns|genki|preservationTimes)>=([0-9]+)",
            condition,
        )
        if condition_match:
            field, custom_threshold_text = condition_match.groups()
            base_match = re.search(
                rf"@usable if:{re.escape(field)}>=([0-9]+)",
                str(card.get("conditions", "")),
            )
            if base_match is None:
                return None
            base_threshold = int(base_match.group(1))
            custom_threshold = int(custom_threshold_text)

            def match_condition_threshold(compact: str, count: int) -> bool:
                expected = custom_threshold if count > 0 else base_threshold
                if field == "goodConditionTurns":
                    return _contains_exact_integer_token(compact, "好調が", expected, "ターン以上")
                if field == "goodImpressionTurns":
                    return f"好印象が{expected}以上" in compact
                if field == "preservationTimes":
                    return f"温存になった回数が{expected}回以上" in compact
                return _contains_exact_integer_token(compact, "元気が", expected, "以上")

            return match_condition_threshold

        actions = str(definition.get("actions", ""))
        trigger_condition_match = re.fullmatch(
            r"@trigger if:(goodImpressionTurns)>=([0-9]+)",
            actions,
        )
        if trigger_condition_match:
            field, custom_threshold_text = trigger_condition_match.groups()
            base_match = re.search(
                rf"@trigger if:{re.escape(field)}>=([0-9]+)",
                str(card.get("actions", "")),
            )
            if base_match is None:
                return None
            base_threshold = int(base_match.group(1))
            custom_threshold = int(custom_threshold_text)

            def match_trigger_condition(compact: str, count: int) -> bool:
                expected = custom_threshold if count > 0 else base_threshold
                return f"好印象が{expected}以上" in compact

            return match_trigger_condition

        direct_good_impression_multiplier = re.search(
            r"@trigger at:goodImpressionTurnsIncreased\s*\{.*?"
            r"score\+=goodImpressionTurns\*([0-9]+(?:\.[0-9]+)?)",
            actions,
        )
        if direct_good_impression_multiplier:
            percent = int(round(float(direct_good_impression_multiplier.group(1)) * 100))

            def match_direct_good_impression_multiplier(compact: str, count: int) -> bool:
                visible = f"{percent}%分スコア" in compact
                if percent >= 100:
                    # Narrow contest OCR may lose the hundreds digit while
                    # preserving the distinguishing fractional percentage.
                    visible = visible or f"{percent % 100}%分スコア" in compact
                return visible is (count > 0)

            return match_direct_good_impression_multiplier

        added_good_impression_multiplier = re.fullmatch(
            r"score\+=goodImpressionTurns\*([0-9]+(?:\.[0-9]+)?);?",
            actions,
        )
        if added_good_impression_multiplier:
            formula = _added_score_formula_contract(definition)
            if formula is None:
                return None
            _, percent = formula

            def match_added_good_impression_multiplier(
                compact: str,
                count: int,
            ) -> bool:
                visible = _added_score_formula_is_visible(compact, "好印象", percent)
                return visible is (count > 0)

            return match_added_good_impression_multiplier

        direct_motivation_multiplier = re.fullmatch(
            r"score\+=motivation\*([0-9]+(?:\.[0-9]+)?);?",
            actions,
        )
        if direct_motivation_multiplier:
            formula = _added_score_formula_contract(definition)
            if formula is None:
                return None
            _, percent = formula

            def match_direct_motivation_multiplier(compact: str, count: int) -> bool:
                visible = _added_score_formula_is_visible(compact, "やる気", percent)
                return visible is (count > 0)

            return match_direct_motivation_multiplier

        direct_genki_multiplier = re.fullmatch(
            r"score\+=genki\*([0-9]+(?:\.[0-9]+)?);?",
            actions,
        )
        if direct_genki_multiplier:
            formula = _added_score_formula_contract(definition)
            if formula is None:
                return None
            _, percent = formula

            def match_direct_genki_multiplier(compact: str, count: int) -> bool:
                visible = _added_score_formula_is_visible(compact, "元気", percent)
                return visible is (count > 0)

            return match_direct_genki_multiplier

        coefficient_levels: dict[int, float] = {}
        for level in range(1, int(definition["max"]) + 1):
            selected = _selected_level_patch(actions, level)
            match = re.search(r"score\+=genki\*([0-9]+(?:\.[0-9]+)?)", selected)
            if match:
                coefficient_levels[level] = float(match.group(1))
        if coefficient_levels:
            base_match = re.search(
                r"score\+=genki\*([0-9]+(?:\.[0-9]+)?)",
                str(card.get("actions", "")),
            )
            if base_match is None:
                return None
            base_coefficient = float(base_match.group(1))

            def match_genki_coefficient(compact: str, count: int) -> bool:
                coefficient = base_coefficient if count == 0 else coefficient_levels.get(count)
                if coefficient is None:
                    return False
                percent = int(round(coefficient * 100))
                return f"元気の{percent}%分スコア" in compact

            return match_genki_coefficient

        score_by_genki_levels: dict[int, float] = {}
        for level in range(1, int(definition["max"]) + 1):
            selected = _selected_level_patch(definition.get("effects"), level)
            match = re.search(r"g\.scoreByGenki\+=([0-9]+(?:\.[0-9]+)?)", selected)
            if match:
                score_by_genki_levels[level] = float(match.group(1))
        if score_by_genki_levels:
            base_match = re.search(
                r"score\+=genki\*([0-9]+(?:\.[0-9]+)?)",
                str(card.get("actions", "")),
            )
            if base_match is None:
                return None
            base_coefficient = float(base_match.group(1))

            def match_score_by_genki_growth(compact: str, count: int) -> bool:
                increment = 0.0 if count == 0 else score_by_genki_levels.get(count)
                if increment is None:
                    return False
                percent = int(round((base_coefficient + increment) * 100))
                return f"元気の{percent}%分スコア" in compact

            return match_score_by_genki_growth

        score_by_motivation_levels: dict[int, float] = {}
        for level in range(1, int(definition["max"]) + 1):
            selected = _selected_level_patch(definition.get("effects"), level)
            match = re.search(
                r"g\.scoreByMotivation\+=([0-9]+(?:\.[0-9]+)?)",
                selected,
            )
            if match:
                score_by_motivation_levels[level] = float(match.group(1))
        if score_by_motivation_levels:
            base_match = re.search(
                r"score\+=motivation\*([0-9]+(?:\.[0-9]+)?)",
                str(card.get("actions", "")),
            )
            if base_match is None:
                return None
            base_coefficient = float(base_match.group(1))

            def match_score_by_motivation_growth(
                compact: str,
                count: int,
            ) -> bool:
                increment = (
                    0.0
                    if count == 0
                    else score_by_motivation_levels.get(count)
                )
                if increment is None:
                    return False
                percent = int(round((base_coefficient + increment) * 100))
                return f"やる気の{percent}%分スコア" in compact

            return match_score_by_motivation_growth

        score_by_good_impression_levels: dict[int, float] = {}
        for level in range(1, int(definition["max"]) + 1):
            selected = _selected_level_patch(definition.get("effects"), level)
            match = re.search(
                r"g\.scoreByGoodImpressionTurns\+=([0-9]+(?:\.[0-9]+)?)",
                selected,
            )
            if match:
                score_by_good_impression_levels[level] = float(match.group(1))
        if score_by_good_impression_levels:
            base_coefficient = self._good_impression_score_coefficient(card)
            if base_coefficient is None:
                return None
            bare_coefficient = "score+=goodImpressionTurns*" not in str(card.get("actions", ""))

            def match_score_by_good_impression_growth(
                compact: str,
                count: int,
            ) -> bool:
                increment = (
                    0.0
                    if count == 0
                    else score_by_good_impression_levels.get(count)
                )
                if increment is None:
                    return False
                percent = int(round((base_coefficient + increment) * 100))
                return (
                    self._good_impression_score_is_visible(compact, percent)
                    if bare_coefficient else f"好印象の{percent}%分スコア" in compact
                )

            return match_score_by_good_impression_growth

        hand_growth_levels: dict[int, int] = {}
        for level in range(1, int(definition["max"]) + 1):
            selected = _selected_level_patch(actions, level)
            match = re.search(r"target:hand\s*\{\s*g\.score\+=([0-9]+)", selected)
            if match:
                hand_growth_levels[level] = int(match.group(1))
        if hand_growth_levels:

            def match_hand_growth(compact: str, count: int) -> bool:
                return _target_growth_level_matches(compact, "hand", count, hand_growth_levels)

            return match_hand_growth

        held_growth_levels: dict[int, int] = {}
        for level in range(1, int(definition["max"]) + 1):
            selected = _selected_level_patch(actions, level)
            match = re.search(r"target:held\s*\{\s*g\.score\+=([0-9]+)", selected)
            if match:
                held_growth_levels[level] = int(match.group(1))
        if held_growth_levels:

            def match_held_growth(compact: str, count: int) -> bool:
                return _target_growth_level_matches(compact, "held", count, held_growth_levels)

            return match_held_growth

        all_growth_levels: dict[int, int] = {}
        for level in range(1, int(definition["max"]) + 1):
            selected = _selected_level_patch(actions, level)
            match = re.search(r"target:all\s*\{\s*g\.score\+=([0-9]+)", selected)
            if match:
                all_growth_levels[level] = int(match.group(1))
        if all_growth_levels:
            allow_unscoped = not any(
                "g.score+=" in _normalise_text(card.get(key))
                for key in ("actions", "effects", "conditions", "cost")
            ) and not any(
                other_id != customization_id and _added_target_growth_contract(self._customizations[other_id])
                for other_id in self.available_customization_ids(int(card["id"]))
            )

            def match_all_growth(compact: str, count: int) -> bool:
                return _target_growth_level_matches(
                    compact, "all", count, all_growth_levels, allow_unscoped=allow_unscoped,
                )

            return match_all_growth

        if "holdSelected[deck]" in actions:

            def match_hold_from_deck(compact: str, count: int) -> bool:
                visible = all(token in compact for token in ("山札", "選択", "保留"))
                return visible is (count > 0)

            return match_hold_from_deck

        if re.search(r"(?:^|[;{]\s*)setStance\(strength\)", actions):

            def match_strength_add(compact: str, count: int) -> bool:
                visible = "強気に変更" in compact
                return visible is (count > 0)

            return match_strength_add

        if _normalise_text(actions) == "setStance(preservation)":

            def match_preservation_add(compact: str, count: int) -> bool:
                visible = "温存に変更" in compact
                return visible is (count > 0)

            return match_preservation_add

        if "at:turn { setStance(preservation); limit:1 }" in actions:

            def match_next_turn_preservation(compact: str, count: int) -> bool:
                visible = "次のターン、温存に変更" in compact
                return visible is (count > 0)

            return match_next_turn_preservation

        if "g.stanceLevel+=1" in str(definition.get("effects", "")):
            base_stance = re.search(r"setStance\((strength|preservation)\)", str(card.get("actions", "")))
            if base_stance is None:
                return None
            label = "強気" if base_stance.group(1) == "strength" else "温存"

            def match_stance_level(compact: str, count: int) -> bool:
                advanced = f"{label}2段階目に変更" in compact
                base = f"{label}に変更" in compact
                return advanced if count > 0 else base and not advanced

            return match_stance_level

        if _normalise_text(definition.get("actions")) == "upgradeHand":

            def match_upgrade_hand(compact: str, count: int) -> bool:
                visible = self._upgrade_hand_detail_signature(card, compact)
                return visible is None or visible is (count > 0)

            return match_upgrade_hand

        if self._pure_generic_cost_delta(customization_id) is not None:

            def match_unrendered_generic_cost(compact: str, count: int) -> bool:
                del compact, count
                # Generic cost is carried by the card icon rather than a
                # stable OCR line in this detail layout.  Other alternatives
                # must make the legal group unique.
                return True

            return match_unrendered_generic_cost

        if definition.get("limit") == 0 and card.get("limit") == 1:

            def match_removed_once_limit(compact: str, count: int) -> bool:
                once_visible = "試験・ステージ中1回" in compact
                return once_visible is (count == 0)

            return match_removed_once_limit
        return None

    @staticmethod
    def _disambiguate_same_name(candidates: list[int], detail_text: str) -> list[int]:
        if len(candidates) <= 1:
            return candidates
        compact = _normalise_text(detail_text)
        # The fixed catalog has one same-card/name collision: 44 affects held
        # cards and 45 affects the hand.  The clicked detail must expose one of
        # these targets; otherwise the reader refuses to infer the ID.
        if set(candidates) == {44, 45}:
            if "保留" in compact and "手札" not in compact:
                return [44]
            if "手札" in compact and "保留" not in compact:
                return [45]
        return candidates
