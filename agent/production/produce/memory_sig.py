"""编成与库存共用的回忆签名及属性偏移估计。

兼容 matto49/hiro-gakumas-hero df0d2ae9 的 produce/memory_sig.py
（AGPL-3.0-or-later）。投票用广度优先增广，认领另按真实库存份数扣减。
"""

from __future__ import annotations

import re
import json
import unicodedata
from collections import Counter, deque, defaultdict

_STATS = ('Vo', 'Da', 'Vi', 'hp')
_ZERO = (0, 0, 0, 0)
_NUMBERS = re.compile(r'\d+(?:\.\d+)?')
_CUT = re.compile(r'…[^…【]*?(?:もっとみる|(?=【)|$)|もっとみる')


def _strings(abilities):
    for item in abilities or ():
        value = item.get('text') if isinstance(item, dict) else item
        yield unicodedata.normalize('NFKC', str(value or ''))


def ability_numbers(abilities) -> list[str]:
    values = (n for text in _strings(abilities) for n in _NUMBERS.findall(text))
    return sorted(values, key=lambda n: (float(n), n))


def _diff(a: Counter, b: Counter) -> int:
    return sum(abs(a[n] - b[n]) for n in a.keys() | b.keys())


def screen_distance(screen_abilities, numbers, *, slack=1):
    """每处折叠最多遮住两个数字。折叠提示中的图标误读不参与比对。"""
    observed, hidden = Counter(), 0
    for text in _strings(screen_abilities):
        shown, cuts = _CUT.subn(' ', text.replace('...', '…'))
        observed.update(_NUMBERS.findall(shown))
        hidden += 2 * cuts
    expected = Counter(numbers or ())
    missing = (expected - observed).total()
    cost = (observed - expected).total() + max(missing - hidden, 0)
    return (cost, missing) if cost <= slack else None


def _parts(entry):
    card, stats = entry.get('card') or {}, entry.get('stats') or {}
    name = card.get('card_id') or entry.get('card_text')
    return (name, card.get('upgrade')), tuple(stats.get(k) for k in _STATS), ability_numbers(entry.get('abilities'))


def signature(entry: dict) -> str:
    identity, stats, numbers = _parts(entry)
    return json.dumps([*identity, stats, numbers], ensure_ascii=False)


class _Ballot:
    """一个偏移向量下的二分图。同内容的多份库存只能为这个偏移作证一次。"""

    def __init__(self):
        self.edges = []
        self.owner = {}
        self.contents = set()

    def add(self, options):
        root = len(self.edges)
        self.edges.append(options)
        self.contents.update(options)
        if len(self.owner) == len(self.contents):
            return
        queue, parent = deque([root]), {root: None}
        while queue:
            row = queue.popleft()
            for key in self.edges[row]:
                other = self.owner.get(key)
                if other is None:
                    self.owner[key] = row
                    while row != root:
                        row, key = parent[row]
                        self.owner[key] = row
                    return
                if other not in parent:
                    parent[other] = row, key
                    queue.append(other)


class KnownSet:
    """偏移为本次读数减库存读数。批量无法定夺后不再用局部样本推翻结论。"""

    def __init__(self, entries, offset=None):
        self._remaining = defaultdict(list)
        for identity, stats, numbers in map(_parts, entries):
            self._remaining[identity].append((stats, Counter(numbers)))
        self._shift = _ZERO if offset is False else None
        if isinstance(offset, dict):
            self._shift = tuple(int(offset.get(k) or 0) for k in _STATS)
        self._votes = defaultdict(_Ballot)
        self._fitted = False

    @property
    def offset(self):
        return None if self._shift is None else dict(zip(_STATS, self._shift))

    def _vote(self, identity, stats, query):
        groups = defaultdict(set)
        for old, nums in self._remaining.get(identity, ()):
            if _diff(query, nums) > 1:
                continue
            if old == stats:
                shift = _ZERO
            elif None in old or None in stats:
                continue
            else:
                shift = tuple(x - y for x, y in zip(stats, old))
            groups[shift].add((identity, old, frozenset(nums.items())))
        for shift, choices in groups.items():
            self._votes[shift].add(choices)

    def _decide(self):
        scores = Counter({k: len(v.owner) for k, v in self._votes.items()})
        if not scores:
            return
        (best, n), *rest = scores.most_common(2)
        runner_up = rest[0][1] if rest else 0
        if self._fitted and runner_up >= 2 and runner_up * 3 > n:
            return
        if scores[_ZERO] == n:
            self._shift = _ZERO
        elif n >= 2 and n > runner_up:
            self._shift = best

    def fit(self, entries) -> KnownSet:
        if self._shift is None:
            self._votes.clear()
            for identity, stats, numbers in map(_parts, entries):
                self._vote(identity, stats, Counter(numbers))
            self._fitted = True
            self._decide()
        return self

    def take_signature(self, sig: str) -> bool:
        try:
            card, level, stats, nums = json.loads(sig)
            if not isinstance(stats, list) or len(stats) != 4 or not isinstance(nums, list):
                return False
            return self._claim((card, level), tuple(stats), nums)
        except (TypeError, ValueError):
            return False

    def take(self, entry: dict) -> bool:
        return self._claim(*_parts(entry))

    def _claim(self, identity, stats, numbers):
        query = Counter(numbers)
        if self._shift is None and not self._fitted:
            self._vote(identity, stats, query)
            self._decide()
        if self._shift is None:
            return False
        target = tuple(x - d if x is not None else None for x, d in zip(stats, self._shift))
        copies = self._remaining.get(identity, ())
        distance, at = min(((_diff(query, n), i) for i, (s, n) in enumerate(copies) if s == target), default=(2, -1))
        if distance > 1:
            return False
        copies.pop(at)
        return True
