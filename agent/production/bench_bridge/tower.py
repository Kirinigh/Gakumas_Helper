"""Read the fixed exam catalog and resolve a Tower stage without a search client.

Stage identifiers, scoring and rank rules follow matto49/hiro-gakumas-hero
df0d2ae9, bench_bridge/tower.py (AGPL-3.0-or-later).
"""
import re
import json
import math
from bisect import bisect_left
from functools import cache, cached_property
from collections import defaultdict

from agent.production.paths import resource

COLUMNS = ('vocal', 'dance', 'visual')
_FAMILY = r'(?P<family>tower_\d+)'
_THEME = r'(?P<theme>.+?)'
_STAGE = r'stage_(?P<layer>\d+)'
_GIMMICK = re.compile(rf'p_exam_gimmick-{_FAMILY}-{_THEME}-(?P<slot>\d+)-{_STAGE}')
_ITEM = re.compile(rf'pitem_{_FAMILY}-{_THEME}-(?P<slot>\d+)-{_STAGE}(?:-\d+)?')
_RIVAL = re.compile(rf'p_npc_group-{_FAMILY}-[^-]+-{_THEME}-{_STAGE}')
_EXAM = re.compile(r'p_exam_battle_config-tower_\d+-(?:\d+_\d+_\d+-){2}turn_(\d+)')


def _catalog():
    from agent.production.paths import prepare_rules

    prepare_rules()
    from gakumas_exam.catalog import Catalog

    return Catalog()


class Master:
    """Keep numeric curves and layer indexes separate from the native enum tables."""

    def __init__(self, catalog=None, rows=None):
        self.cat = _catalog() if catalog is None and rows is None else catalog
        self._rows = rows

    def rows(self, table):
        return list(self.cat.rows(table) if self._rows is None else self._rows.get(table, ()))

    def _numbered(self, table, column, pattern=None):
        index = defaultdict(list)
        for row in self.rows(table):
            key = row.get('id')
            if key and (pattern is None or pattern.fullmatch(key)):
                index[key].append(row)
        for group in index.values():
            group.sort(key=lambda row: int(row.get(column) or 0))
        return index

    def _by_stage(self, table, pattern):
        groups = defaultdict(list)
        for row in self.rows(table):
            key = row.get('id')
            if key and (match := pattern.fullmatch(key)):
                groups[match['family'], match['theme'], int(match['layer'])].append(key)
        return groups

    @cached_property
    def _configs(self):
        result = {}
        for row in self.rows('ProduceExamBattleConfig'):
            result.setdefault(row.get('id'), row)
        return result

    def battle_config(self, config_id):
        return self._configs.get(config_id)

    @cached_property
    def _curves(self):
        return self._numbered('ProduceExamBattleScoreConfig', 'parameter')

    def score_points(self, score_config_id):
        return self._curves.get(score_config_id, [])

    @cached_property
    def _rivals(self):
        return self._numbered('ProduceExamBattleNpcGroup', 'number', _RIVAL)

    def npc_group(self, group_id):
        return self._rivals.get(group_id, [])

    @cached_property
    def _items(self):
        return self._by_stage('ProduceItem', _ITEM)

    def stage_items(self, family, mechanic, layer):
        return sorted(self._items.get((family, mechanic, int(layer)), ()))

    @cached_property
    def _variants(self):
        rows = self._by_stage('ProduceExamGimmickEffectGroup', _GIMMICK)
        # One group has several effect rows. The worker consumes one sorted ID
        # per schedule, retaining the catalog order of the stage groups.
        return {key: sorted(set(entries)) for key, entries in rows.items()}

    def _gimmicks(self):
        """The offline worker packer enumerates the complete schedule index."""
        return self._variants

    def gimmick_variants(self, family, mechanic, layer):
        schedule = 'exam_full_power' if mechanic == 'exam_preservation' else mechanic
        return list(self._gimmicks().get((family, schedule, int(layer)), ()))

    @cached_property
    def _requirements(self):
        result = defaultdict(list)
        for row in self.rows('ProduceExamTrigger'):
            if match := re.search(r'-for_tower_stage(\d+)$', row.get('id', '')):
                result[int(match[1])].append(row)
        return result

    def tower_triggers(self, layer):
        return list(self._requirements.get(int(layer), ()))

    def all_tower_triggers(self):
        return [row for group in self._requirements.values() for row in group]

    @cached_property
    def _themes(self):
        prefix = 'ProduceExamEffectType_Exam'
        result = {}
        for row in self.rows('IdolCard'):
            effect = row.get('examEffectType') or ''
            if effect.startswith(prefix):
                suffix = effect[len(prefix):]
                result.setdefault(row['id'], re.sub(r'(?<!^)(?=[A-Z])', '_', suffix).lower())
        return result

    @cached_property
    def _decks(self):
        decks = {}
        for row in self.rows('ExamInitialDeck'):
            decks.setdefault(row['id'], row.get('produceCardIds') or ())
        return decks

    def idol_initial_cards(self, idol_card_id):
        theme = self._themes.get(idol_card_id)
        if theme == 'card_play_aggressive':
            theme = 'aggressive'
        return list(self._decks.get(f'initial_deck-{theme}', ())) if theme else []

    @cached_property
    def _rarities(self):
        return {row['id']: row.get('rarity') for row in self.rows('ProduceCard') if row.get('id')}

    def card_rarity(self, card_id):
        return self._rarities.get(card_id)


@cache
def master():
    return Master()


def stage_params(main, subs=()):
    def values(row):
        return [int(row[name]) for name in COLUMNS] if isinstance(row, dict) else list(map(int, row))

    totals = values(main)
    for sub in subs:
        # Round each support separately before accumulating.
        totals = [v + math.floor(0.2 * bonus) for v, bonus in zip(totals, values(sub))]
    return totals


def _interpolate(points, column, value):
    def x(row):
        return int(row['parameter'])

    def y(row):
        return float(row[column + 'Permil'])

    if value >= x(points[-1]):
        return y(points[-1])
    index = bisect_left(points, value, key=x)
    if not index:
        return y(points[0])
    lower, upper = points[index - 1:index + 1]
    return y(lower) + (value - x(lower)) * (y(upper) - y(lower)) / (x(upper) - x(lower))


def shortfall(config, params):
    penalty = 0.0
    for attr, actual in zip(COLUMNS, params):
        target = int(config.get(attr) or 0)
        if target and actual < target:
            penalty += 0.25 - actual / target * 0.15
    return penalty


def score_bonus_permils(battle_config_id, params, m=None):
    tables = m or master()
    row = tables.battle_config(battle_config_id)
    if row is None:
        raise KeyError(battle_config_id)
    curve = row['produceExamBattleScoreConfigId']
    points = tables.score_points(curve)
    if not points:
        raise KeyError(curve)
    factor = 1.0 - shortfall(row, params)
    scaled = (_interpolate(points, name, value) * factor for name, value in zip(COLUMNS, params))
    return [10 * math.ceil((bonus + 1000) / 10) for bonus in scaled]


def parse_trigger(row):
    """Only count a recognized final turn requirement towards the third star."""
    def labels(name):
        return [value.get('name') if isinstance(value, dict) else value for value in row.get(name) or ()]

    text = ''.join(part.get('text') or '' for part in row.get('produceDescriptions') or ())
    condition = dict(trigger=row.get('id'), text=text, field=None, op=None, value=None)
    if labels('phaseTypes') != ['ProduceExamPhaseType_ExamEndTurn']:
        return condition
    remaining = 'ProduceExamFieldStatusType_RemainingTurn'
    terms = list(zip(labels('fieldStatusTypes'), row.get('fieldStatusValues') or ()))
    checks = [(kind, int(value)) for kind, value in terms if kind != remaining]
    if len(checks) != 1 or next((int(value) for kind, value in terms if kind == remaining), None) != 1:
        return condition
    kind, count = checks[0]
    if kind == 'ProduceExamFieldStatusType_DebuffCountUp':
        field = 'debuffs'
    elif kind == 'ProduceExamFieldStatusType_CardSearchCountUp' and labels('fieldStatusProduceCardSearchIds') == ['p_card_search-ssr-lost']:
        field = 'lost_ssr'
    else:
        return condition
    inverse = 'ProduceExamTriggerCheckType_Not' in labels('fieldStatusCheckTypes')
    return dict(condition, field=field, op='<=' if inverse else '>=', value=count - int(inverse))


def star_conditions(layer, m=None):
    return [parse_trigger(row) for row in (m or master()).tower_triggers(layer)]


def bindings_path():
    return resource('tower_bindings.json')


@cache
def _bindings():
    source = bindings_path()
    if not source.is_file():
        return {}
    records = json.loads(source.read_text(encoding='utf-8')).get('exams', ())
    # The formation replay indexes the same record by its complete identity.
    index = {}
    for entry in records:
        index[entry['tower_id'], int(entry['layer']), entry['mechanic']] = entry
    return index


def layer_mechanics(tower_id, layer):
    layer = int(layer)
    return sorted(theme for actor, number, theme in _bindings() if actor == tower_id and number == layer)


def stage_items_for(gimmick_id, family, mechanic, layer, m=None):
    match = _GIMMICK.fullmatch(gimmick_id or '')
    if not match:
        return []
    slot = int(match['slot'])
    items = (m or master()).stage_items(family, mechanic, layer)
    return [item for item in items if int(_ITEM.fullmatch(item)['slot']) == slot]


def layer_exam(tower_id, layer, mechanic=None, m=None):
    layer = int(layer)
    if mechanic is None:
        choices = layer_mechanics(tower_id, layer)
        if len(choices) != 1:
            return None
        mechanic = choices[0]
    family, _, actor = tower_id.partition('-')
    tables = m or master()
    record = _bindings().get((tower_id, layer, mechanic), {})
    choices = tables.gimmick_variants(family, mechanic, layer)
    gimmick = record.get('gimmick') or (choices[0] if len(choices) == 1 else None)
    config_id = record.get('battle_config')
    group = record.get('npc_group') or f'p_npc_group-{family}-{actor}-{mechanic}-stage_{layer:03}'
    exam = dict(produce_exam_battle_config_id=config_id,
                produce_exam_gimmick_effect_group_id=gimmick,
                produce_exam_battle_npc_group_id=group,
                produce_item_ids=stage_items_for(gimmick, family, mechanic, layer, tables) if gimmick else None)
    if record.get('exam_effect_type') is not None:
        exam['exam_effect_type'] = record['exam_effect_type']
    competitors = [[int(row['scoreMin']), int(row['scoreMax'])] for row in tables.npc_group(group)]
    config = tables.battle_config(config_id) if config_id else None
    length = _EXAM.fullmatch(config_id or '')
    return dict(tower_id=tower_id, layer=layer, mechanic=mechanic, turns=int(length[1]) if length else None,
                exam=exam, criteria=[int(config[key]) for key in COLUMNS] if config else None,
                border=competitors[0][1] + 1 if competitors else None, rivals=competitors, gimmick_variants=choices,
                star_conditions=star_conditions(layer, tables), source=record.get('source') or 'rule')
