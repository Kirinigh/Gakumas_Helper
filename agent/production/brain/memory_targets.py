"""Player-facing goals for the final generated memory. No OCR, input or run state."""

import re
import unicodedata
from decimal import Decimal
from dataclasses import field, asdict, dataclass

from .cards import description_text

_HIF_TRIGGER = 'p_trigger-start_audition-for_hif_memory'
_TRIGGER_CARD = re.compile(r'以降\d+回まで、(.+?)使用後')
_NUMBER = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)(?![\d.]|次)')
_GROUPS = ('inherited', 'ordinary', 'hif', 'stage', 'pitems')


def compact(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def permanent_grade(level):
    """A card can be permanently upgraded once. Lesson-only boosts stay in the exam catalog."""
    return type(level) is int and level in (0, 1)


def temporary_title(name):
    return compact(name).endswith('++')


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


@dataclass(frozen=True)
class MemoryItem:
    item_id: str
    asset: str
    support: str
    idol: str


@dataclass
class MemoryCatalog:
    cards: dict[tuple[str, int], str] = field(default_factory=dict)
    ordinary: set[str] = field(default_factory=set)
    hif: set[str] = field(default_factory=set)
    items: dict[str, MemoryItem] = field(default_factory=dict)
    item_icons: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, master):
        catalog = cls()
        for card in master.rows('ProduceCard'):
            if permanent_grade(card['upgradeCount']):
                catalog.cards[card['id'], card['upgradeCount']] = compact(card['name'])
        # Compare actual stage items, not a support name or an event prediction.
        # Keep all icon collisions, even if the other item isn't a selectable goal.
        seen = set()
        for row in master.rows('ProduceItem'):
            name, asset = compact(row['name']), row['assetId']
            if asset and name:
                catalog.item_icons.setdefault(asset, set()).add(name)
            if (not name or not row['isExamEffect'] or row['libraryHidden']
                    or row['id'].startswith('pitem_tower_')):
                continue
            if name in seen:
                catalog.items.pop(name, None)
                continue
            seen.add(name)
            catalog.items[name] = MemoryItem(row['id'], asset, row['originSupportCardId'], row['originIdolCardId'])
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
        if group == 'pitems':
            if text not in self.items:
                raise ValueError(f'回忆结算：P 道具名称不明确或不在考试道具目录「{text}」。')
            return frozenset([text])
        if group in ('inherited', 'stage'):
            if temporary_title(text):
                raise ValueError(f'回忆结算：「{text}」含临时强化，不能继承。请改选「{text.rstrip("+")}+」。')
            forms = [(key, grade) for (key, grade), name in self.cards.items() if name == text]
            if len(forms) != 1:
                raise ValueError(f'回忆结算：技能卡名或强化等级不明确「{text}」。')
            key, grade = forms[0]
            return frozenset(name for (family, level), name in self.cards.items()
                             if family == key and (level == grade or minimum and level == 1))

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
    pitems: tuple[str, ...] | None = None
    stage_custom: tuple[tuple[int, ...] | None, ...] | None = None
    stats: tuple[int, ...] | None = None
    pitem_variants: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        # Old receipts can predate the restriction. An impossible grade is
        # incomplete evidence, never a reason to spend a regeneration ticket.
        if self.inherited and temporary_title(self.inherited):
            object.__setattr__(self, 'inherited', None)
        if self.stage and any(temporary_title(name) for name in self.stage):
            object.__setattr__(self, 'stage', None)
            object.__setattr__(self, 'stage_custom', None)

    def compare(self, target, minimum):
        values = getattr(self, target.group)
        if target.group == 'pitems' and any(target.matches.intersection(names) for names in self.pitem_variants):
            return None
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
        if self.requested('pitems') and memory.pitem_variants:
            values['pitem_variants'] = [list(names) for names in memory.pitem_variants]
        else:
            values.pop('pitem_variants')
        if not self.requested('pitems'):
            values.pop('pitems')  # Previously saved candidates must still compare equal on resume.
        if not self.requested('stage_custom'):
            values.pop('stage_custom')
        if not self.requested('stats'):
            values.pop('stats')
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


def parse_plan(options, catalog, *, hif, allow_empty=False):
    """Validate active fields before opening a cultivation. Blank goals are inert."""
    if not configured(options) and not allow_empty:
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
