"""页面关键词和牌名的文字比对。字形与容错阈值对照
matto49/hiro-gakumas-hero df0d2ae9 vision/textnorm.py (AGPL-3.0-or-later)。
"""

import unicodedata

CHAR_VARIANTS = str.maketrans('騷髙﨑德潛姬增', '騒高崎徳潜姫増')
_LABELS = str.maketrans('ヘベペ工拔姬增♥', 'へべぺエ抜姫増♡', ' 　')


def fold(text):
    return unicodedata.normalize('NFKC', text).upper().translate(_LABELS)


def max_errors(word):
    return min(2, len(fold(word)) // 5)


def distance(a, b):
    """整串编辑距离，输入原文不做字形替换。"""
    if len(a) > len(b):
        a, b = b, a
    row = list(range(len(a) + 1))
    for i, right in enumerate(b, start=1):
        diagonal, row[0] = row[0], i
        for j, left in enumerate(a, start=1):
            diagonal, row[j] = row[j], min(diagonal + (right != left), 1 + min(row[j - 1], row[j]))
    return row[-1]


def substring_distance(text, word):
    """允许匹配从任意位置起止。同等编辑数中选漏字最少的一组。

    每次编辑计一个单位，单位大于可能的全部漏字数，低位累计漏字。
    """
    unit = len(word) + 1
    row = [0] * (len(text) + 1)
    for i, expected in enumerate(word, start=1):
        diagonal, row[0] = row[0], i * (unit + 1)
        for j, found in enumerate(text, start=1):
            diagonal, row[j] = row[j], min(
                diagonal + (0 if expected == found else unit),
                row[j] + unit + 1,
                row[j - 1] + unit,
            )
    return divmod(min(row), unit)


def contains(text, word, max_err=None):
    haystack, needle = fold(text), fold(word)
    if needle in haystack:
        return True
    limit = max_errors(needle) if max_err is None else max_err
    if limit <= 0 or len(needle) - len(haystack) > limit // 2:
        return False
    edits, gaps = substring_distance(haystack, needle)
    return edits <= limit and gaps <= limit // 2


def contains_any(text, words):
    return any(contains(text, word) for word in words)


def same(text, word, max_err=None):
    actual, target = fold(text), fold(word)
    if actual == target:
        return True
    limit = max_errors(target) if max_err is None else max_err
    delta = len(actual) - len(target)
    return limit > 0 and -(limit // 2) <= delta <= limit and distance(actual, target) <= limit
