"""Parse one visible HUD field at a time, independently of the OCR backend."""

import re

from agent.utils.effect_text import normalize_score_effect_text

from ..upgrade import compact_ocr_text

_EFFECT_GLYPHS = str.maketrans('增减态变絕', '増減態変絶')
_NUMBER_GLYPHS = str.maketrans('OoIl|', '00111')


def normalize_effect_text(text: str) -> str:
    """Comparison only. Keep signs, units and suffixes in the evidence."""
    return normalize_score_effect_text(compact_ocr_text(text).translate(_EFFECT_GLYPHS))


def unique_number(rows, parser):
    """Ignore unrelated rows, never splice detections or pick a larger reading."""
    values = {value for row in rows if (value := parser(row.text)) is not None}
    return next(iter(values)) if len(values) == 1 else None


def parse_integer(text: str) -> int | None:
    """A single unsigned column, with optional complete thousands groups."""
    value = compact_ocr_text(text)
    if re.fullmatch(r'[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+', value):
        return int(value.replace(',', ''))
    return None


def parse_score(text: str) -> int | None:
    """The result panel can use dots for thousands and read the t of Pt as I."""
    value = compact_ocr_text(text)
    if match := re.fullmatch(r'([0-9][0-9,.]*)([Pp][TtlI1]?)?', value):
        number, unit = match.groups()
        if (unit or len(number) >= 2) and not (',' in number and '.' in number):
            return parse_integer(number.replace('.', ','))
    return None


def parse_cost(text: str) -> int | None:
    """Preserve the printed minus. The caller decides whether a sign is required."""
    value = compact_ocr_text(text).replace('−', '-')
    return int(value) if re.fullmatch(r'-?[0-9]{1,2}', value) else None


def parse_multiplier_permil(text: str) -> int | None:
    """Auditions display a whole percent. The simulation uses thousandths."""
    if match := re.fullmatch(r'([0-9]{1,4})%', compact_ocr_text(text)):
        return int(match[1]) * 10
    return None


def parse_percent(text: str, *, decimals: int = 1) -> float | None:
    """A printed percent, never a fractional substring from a malformed value."""
    value = compact_ocr_text(text).strip('≈〜~入')
    if not any(char.isdecimal() for char in value):
        return None
    value = value.translate(_NUMBER_GLYPHS).replace(':', '.').replace(',', '.')
    fraction = rf'\.[0-9]{{{decimals}}}' if decimals else ''
    if re.fullmatch(r'[0-9]{1,3}' + fraction + '%', value):
        return float(value[:-1])
    return None
