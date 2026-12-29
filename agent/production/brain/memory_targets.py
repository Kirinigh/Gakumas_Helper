"""Player-facing goals for the final generated memory. No OCR, input or run state."""

import re
import unicodedata
from decimal import Decimal
from dataclasses import field, asdict, dataclass

from .cards import description_text

_HIF_TRIGGER = 'p_trigger-start_audition-for_hif_memory'
_TRIGGER_CARD = re.compile(r'以降\d+回まで、(.+?)使用後')
_NUMBER = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)(?![\d.]|次)')
_GROUPS = ('inherited', 'ordinary', 'hif', 'stage')


def compact(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def effect_key(text):
    # The two badges can be on a separate line, below the visible effect.
    return compact(text).removesuffix('重複発動不可').removesuffix('H.I.F専用')


def _at_least(text, requested):
    # An audition ordinal such as 1次 is part of the trigger, not a magnitude.
    if (trigger := _TRIGGER_CARD.search(requested)) is not None:
        observed = _TRIGGER_CARD.search(text)
        if not observed or observed[1] != trigger[1]:
            return False
    actual, wanted = _NUMBER.split(text), _NUMBER.split(requested)
    return (actual[::2] == wanted[::2]
            and all(Decimal(a) >= Decimal(b) for a, b in zip(actual[1::2], wanted[1::2], strict=True)))


@dataclass
class MemoryCatalog:
    cards: dict[tuple[str, int], str] = field(default_factory=dict)
    ordinary: set[str] = field(default_factory=set)
    hif: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, master):
        catalog = cls()
        for card in master.rows('ProduceCard'):
            catalog.cards[card['id'], card['upgradeCount']] = compact(card['name'])
        wanted = {(row['skillId'], row['level']) for row in master.rows('MemoryAbility')}
        for skill in master.rows('ProduceSkill'):
            if (skill['id'], skill['level']) not in wanted:
                continue
            body = effect_key(description_text(skill['produceDescriptions']))
            group = catalog.hif if skill['produceTriggerId1'] == _HIF_TRIGGER else catalog.ordinary
            if body:
                group.add(body)
        return catalog

    def alternatives(self, group, text, minimum):
        if group in ('inherited', 'stage'):
            forms = [(key, grade) for (key, grade), name in self.cards.items() if name == text]
            if len(forms) != 1:
                raise ValueError(f'回忆结算：技能卡名或强化等级不明确「{text}」。')
            key, grade = forms[0]
            return frozenset(name for (family, level), name in self.cards.items()
                             if family == key and (level == grade or minimum and level > grade))

        effects = self.hif if group == 'hif' else self.ordinary
        if group == 'hif':
            # A convenient input abbreviation, never an inference from the
            # inherited card or a truncated description on the result screen.
            triggers = {body for body in effects if (m := _TRIGGER_CARD.search(body)) and m[1] == text}
            if len(triggers) == 1:
                return frozenset(triggers)
        possible = frozenset(body for body in effects if body == text or minimum and _at_least(body, text))
        if not possible:
            raise ValueError(f'回忆结算：主表中没有相符的{"专用能力" if group == "hif" else "普通词条"}「{text}」。')
        return possible


@dataclass(frozen=True)
class Target:
    group: str
    text: str
    matches: frozenset[str]
    quantity: int = 1


@dataclass(frozen=True)
class Memory:
    """None means unread or incomplete, including partially visible lists."""

    inherited: str | None = None
    ordinary: tuple[str, ...] | None = None
    hif: str | None = None
    stage: tuple[str, ...] | None = None
    timing: str | None = None

    def compare(self, target, minimum):
        values = getattr(self, target.group)
        if values is None:
            return None
        if isinstance(values, str):
            return values in target.matches
        count = sum(value in target.matches for value in values)
        if target.group == 'stage' and not minimum:
            return count == target.quantity
        return count >= target.quantity


@dataclass(frozen=True)
class Plan:
    targets: tuple[Target, ...]
    mode: str
    grade: str
    value: str
    quantity: str
    keep: str
    attempts: int
    tickets: int

    def requested(self, group):
        return any(t.group == group for t in self.targets)

    def settings(self):
        return dict(mode=self.mode, grade=self.grade, value=self.value, quantity=self.quantity,
                    keep=self.keep, attempts=self.attempts, tickets=self.tickets,
                    targets=[dict(group=t.group, text=t.text, quantity=t.quantity) for t in self.targets])

    def evaluate(self, memory):
        results = [memory.compare(t, self.quantity == 'minimum') for t in self.targets]
        known = None not in results
        satisfied = (all if self.mode == 'all' else any)(results) if known else None
        values = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(memory).items()}
        return dict(memory=values, matches=results, hits=results.count(True), satisfied=satisfied)

    def winner(self, results):
        if self.keep == 'manual' or not results or any(r['satisfied'] is None for r in results):
            return None
        # max returns the first occurrence, so the original wins an equal score.
        return max(range(len(results)), key=lambda index: results[index]['hits'])


def _choice(options, name, default, allowed):
    value = options.get(name, default)
    if value not in allowed:
        raise ValueError(f'回忆结算：设置项 {name} 无效。')
    return value


def _limit(options, name):
    value = options.get(name, '0')
    if type(value) not in (int, str) or not re.fullmatch(r'0|[1-9][0-9]?', str(value)):
        raise ValueError('回忆结算：每局重抽次数和用券上限请填写 0 到 99 的整数。')
    return int(value)


def configured(options):
    return options.get('mode', 'off') != 'off' and any(str(options.get(k, '')).strip() for k in _GROUPS)


def parse_plan(options, catalog, *, hif):
    """Validate active fields before opening a cultivation. Blank goals are inert."""
    if not configured(options):
        return None
    mode = _choice(options, 'mode', 'off', ('all', 'any'))
    grade, value, quantity = (_choice(options, k, 'exact', ('exact', 'minimum')) for k in ('grade', 'value', 'quantity'))
    keep = _choice(options, 'keep', 'manual', ('manual', 'best'))
    targets = []
    for group in _GROUPS:
        raw = options.get(group, '')
        if not isinstance(raw, str):
            raise ValueError('回忆结算：请填写游戏中的名称。')
        if not raw.strip():
            continue
        if group == 'hif' and not hif:
            raise ValueError('回忆结算：仅 H.I.F. 本战可设置专用能力。')
        for item in compact(raw).split(';'):
            name, amount = item, 1
            if group == 'stage':
                match = re.fullmatch(r'([^×*]+)(?:[×*]([1-9][0-9]?))?', item)
                if not match:
                    raise ValueError('回忆结算：舞台卡组请填写「卡名×张数」，多个目标用分号隔开。')
                name, amount = match[1], int(match[2] or 1)
            if group in ('ordinary', 'hif'):
                name = effect_key(name)
            minimum = (grade if group in ('stage', 'inherited') else value) == 'minimum'
            matches = catalog.alternatives(group, name, minimum)
            if group == 'hif' and len(matches) == 1 and not _TRIGGER_CARD.search(name):
                name, = matches  # Store the full trigger, count and effect even for short input.
            if any(t.group == group and t.matches & matches for t in targets):
                raise ValueError(f'回忆结算：目标重复或范围重叠「{item}」，请合并为一项。')
            if mode == 'all' and group in ('inherited', 'hif') and any(t.group == group for t in targets):
                raise ValueError('回忆结算：继承卡和专用能力各只有一项，多个备选请使用「任一满足」。')
            targets.append(Target(group, name, matches, amount))
    return Plan(tuple(targets), mode, grade, value, quantity, keep, _limit(options, 'attempts'), _limit(options, 'tickets'))
