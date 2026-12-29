"""只解析格式完整的数值，保留未读状态。规则和混淆表参考
matto49/hiro-gakumas-hero df0d2ae9 vision/parse.py (AGPL-3.0-or-later)。
"""

import re

_NUMERIC = str.maketrans('OolI|，,．:％／', '00111....%/')
_EDGE = r'[^\d.%/]*'


def normalize(text):
    return ''.join((text or '').split()).translate(_NUMERIC)


def _read(text, number):
    found = re.fullmatch(rf'{_EDGE}({number}){_EDGE}', normalize(text))
    return found[1] if found else None


def pct(text, *, decimals=1):
    fraction = rf'\.\d{{{decimals}}}' if decimals else ''
    raw = _read(text, rf'\d{{1,3}}{fraction}%')
    return float(raw[:-1]) if raw else None


def integer(text, *, digits=(1, 6)):
    low, high = digits
    raw = _read(text, rf'\d{{{low},{high}}}')
    return int(raw) if raw else None


def cap(text, *, digits=4):
    # 上限前的斜线在小画面中常被读成 1。
    found = re.fullmatch(rf'[^\d/]*[/1]?(\d{{{digits}}})\D*', normalize(text))
    return int(found[1]) if found else None
