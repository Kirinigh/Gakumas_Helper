"""Offline only. The catalog audit needs neither Hiro nor a controller.

Run python -m tools.task275.live_core_tops path/to/catalog.tables to list the
Refine routes and item → enchant → trigger → move chains. Panel examples use
observed item IDs and events, never a previous command or a synthesized job.
For offline images, indexed_opening_probe borrows the pinned Hiro reader
and its existing memory thumbnails. It never opens a game or installs an asset.
"""

import json
import zipfile
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Move:
    effect: str
    source: str
    destination: str
    minimum: int
    maximum: int


@dataclass(frozen=True)
class ItemMove:
    item: str
    name: str
    phase: str
    move: Move
    exam_limit: int
    turn_limit: int
    target: str | None = None
    interval: int | None = None
    refill_to: int | None = None

    def refill_shortage(self, hand_size, discarded):
        """Count only the shortage. Never infer which unseen cards were drawn."""
        if (self.refill_to is None or type(hand_size) is not int or type(discarded) is not int
                or not self.move.minimum <= discarded <= min(hand_size, self.move.maximum)):
            raise ValueError('not a valid discard and refill')
        return max(0, self.refill_to - (hand_size - discarded))


def panel_source(rules, *, mode, visible_items, phase, destination, turn, plays, used):
    """Return a unique explanation for this event, or none. No input or state updates.

    plays contains confirmed (turn, card ID) pairs through this event. used consists of
    (item, turn) pairs already resolved in this exam, including a zero-pick.
    """
    if mode != 'tops' or type(turn) is not int or turn < 1 or not visible_items or plays is None or used is None:
        return None
    if any(type(t) is not int or not 1 <= t <= turn or not card for t, card in plays):
        return None
    matches = []
    for item in visible_items:
        rule = rules.get(item)
        if not rule or (rule.phase, rule.move.destination) != (phase, destination):
            continue
        uses = [t for key, t in used if key == item]
        if (rule.exam_limit and len(uses) >= rule.exam_limit
                or rule.turn_limit and uses.count(turn) >= rule.turn_limit):
            continue
        if phase == 'StartExamPlay':
            if turn != 1 or plays:
                continue
        elif phase == 'ExamStartTurn':
            if any(t == turn for t, _ in plays):
                continue
        elif phase == 'ExamPlayCountInterval':
            if (not plays or tuple(plays[-1]) != (turn, rule.target) or not rule.interval
                    or sum(card == rule.target for _, card in plays) % rule.interval):
                continue
        else:
            continue
        matches.append(rule)
    return matches[0] if len(matches) == 1 else None


@contextmanager
def indexed_opening_probe():
    """Run only in a dedicated offline probe process, using the original TOPS thresholds.

    The compact runtime lacks game_data/skill_cards/*.png. Only redirect the
    opening reader's private gallery input for this comparison. The ordinary
    grid reader and other callers of card_db continue to see their own source.
    """
    from types import SimpleNamespace
    from unittest.mock import patch

    import cv2
    import numpy as np

    from tools.task275.live_core_reference import reference_module as hiro_module

    opening = hiro_module('vision.tops_opening')
    archive = hiro_module('vision.prebuilt_card_art').render_archive()
    if archive is None:
        raise opening.UnreadableOpening('TOPS probe requires the mounted rendered memory index')
    with np.load(archive, allow_pickle=False) as data:
        names, icons = data['names'].tolist(), data['imgs']
        if not names or icons.shape != (len(names), 48, 48, 3) or icons.dtype != np.uint8:
            raise opening.UnreadableOpening('invalid rendered memory index')
        keys = [opening.deck.base_asset(name) for name in names]
        matrix = np.stack([opening._art(icon) for icon in icons])
    squared = (matrix * matrix).sum(axis=1)[:, None]

    def index(path):
        if path != archive:
            raise opening.UnreadableOpening('unexpected TOPS index source')
        return keys, matrix, squared

    # The grid alone mislabels an unrepresented family in the 0ba551c6
    # comparison. Accept a grid recovery only with agreement from the
    # independently rendered colour templates at the same crop.
    rendered_match = opening._match

    def match_one(cell):
        try:
            match, = rendered_match([cell])
            return match
        except opening.UnreadableOpening:
            crop = cell[4:62, 4:62]
            deck = opening.deck
            ranks = deck.grid_art_scores(crop)
            if (len(ranks) < 2 or ranks[0][1] < deck.GRID_ART_MIN
                    or ranks[0][1] - ranks[1][1] < deck.GRID_ART_MARGIN):
                raise
            distance = squared[:, 0] - 2 * (matrix @ opening._art(crop))
            if {keys[i] for i in np.flatnonzero(distance == distance.min())} != {ranks[0][0]}:
                raise
            return ranks[0][0]

    # Only the TOPS reader requests a 48px item library. The compact bank has
    # 44 and 66px. Compare the same crops at the closest available size.
    items = opening.items
    library = items._library('pitem', 44)

    def icon_library(kind, size):
        if (kind, size) != ('pitem', 48):
            raise opening.UnreadableOpening('unexpected TOPS icon size')

        def match_many(crops):
            return library.match_many([cv2.resize(crop, (44, 44), interpolation=cv2.INTER_AREA) for crop in crops])

        return SimpleNamespace(match_many=match_many)

    icons = SimpleNamespace(_library=icon_library, MIN_SCORE=items.MIN_SCORE, MIN_MARGIN=items.MIN_MARGIN)
    with (patch.object(opening, 'card_db', SimpleNamespace(_card_dir=lambda: archive)),
          patch.object(opening, '_index', index), patch.object(opening, 'items', icons),
          patch.object(opening, '_match', lambda cells: [match_one(cell) for cell in cells])):
        yield opening


def _rows(catalog, table):
    with catalog.open(f'tables/{table}.jsonl') as stream:
        for line in stream:
            yield json.loads(line)[3]


def _routes(catalog):
    # RefineDefaultMemory also contains plans with no configured auditions.
    exams = {r['id'] for r in _rows(catalog, 'RefineStepAudition')}
    settings = {r['id']: r['minInitialProduceCardCount'] for r in _rows(catalog, 'RefineSetting')}
    return {name: settings[f'refine_setting-refine_plan{plan}']
            for plan, name in enumerate(('Sense', 'Logic', 'Anomaly'), 1)
            if f'refine_setting-refine_plan{plan}' in settings
            and all(f'refine_step_audition-refine_plan{plan}-section_{i:02d}' in exams for i in range(1, 11))}


def _selection(move, searches):
    source = searches[move['produceCardSearchId']]['cardPositionType'].removeprefix('ProduceCardPositionType_')
    return Move(move['id'], source, move['movePositionType'].removeprefix('ProduceCardMovePositionType_'),
                move['pickCountMin'], move['pickCountMax'])


def _item_rule(item, grant, enchant, trigger, moves, searches):
    phase, = trigger['phaseTypes']
    target = interval = refill = None
    if trigger['produceCardSearchId']:
        search = searches[trigger['produceCardSearchId']]
        target, = search['produceCardIds']
        interval, = trigger['phaseValues']
        if search['cardPositionType'] != 'ProduceCardPositionType_Target' or interval <= 0:
            raise ValueError('unsupported play counter')
    first, *after = enchant['produceExamEffectIds']
    if after:
        follow, = after
        draw = moves[follow]
        if (draw['pickRangeType'] != 'ProducePickRangeType_Random'
                or draw['pickCountType'] != 'ProducePickCountType_Shortage'
                or draw['pickCountReferenceProduceCardSearchId'] != 'p_card_search-hand'
                or draw['produceCardSearchId'] != 'p_card_search-deck'
                or draw['movePositionType'] != 'ProduceCardMovePositionType_Hand'
                or draw['pickCountMin'] != draw['pickCountMax']):
            raise ValueError('unsupported follow-up move')
        refill = draw['pickCountMax']
    move = moves[first]
    if not item['isRefine'] or move['pickRangeType'] != 'ProducePickRangeType_Select':
        raise ValueError('unexpected item move outside the reviewed TOPS chains')
    return ItemMove(item['id'], item['name'], phase.removeprefix('ProduceExamPhaseType_'), _selection(move, searches),
                    grant['effectCount'], grant['effectCountPerTurn'], target, interval, refill)


def inspect_catalog(path):
    """Scan direct item enchantments. Do not infer selectors from localized descriptions."""
    with zipfile.ZipFile(path) as catalog:
        metadata = dict(json.loads(catalog.read('stored-metadata.json')))
        revision = json.loads(metadata['snapshot'])['commit']
        moves = {r['id']: r for r in _rows(catalog, 'ProduceExamEffect')
                 if r['effectType'] == 'ProduceExamEffectType_ExamCardMove'}
        selected = {key for key, r in moves.items() if r['pickRangeType'] == 'ProducePickRangeType_Select'}
        enchants = {r['id']: r for r in _rows(catalog, 'ProduceExamStatusEnchant')
                    if selected.intersection(r['produceExamEffectIds'])}
        grants = {r['id']: r for r in _rows(catalog, 'ProduceItemEffect') if r['produceExamStatusEnchantId'] in enchants}
        trigger_ids = {e['produceExamTriggerId'] for e in enchants.values()}
        triggers = {r['id']: r for r in _rows(catalog, 'ProduceExamTrigger') if r['id'] in trigger_ids}
        searches = {r['id']: r for r in _rows(catalog, 'ProduceCardSearch')}
        rules = {}
        for item in _rows(catalog, 'ProduceItem'):
            for key in item['produceItemEffectIds']:
                if key not in grants:
                    continue
                grant = grants[key]
                enchant = enchants[grant['produceExamStatusEnchantId']]
                trigger = triggers[enchant['produceExamTriggerId']]
                if item['id'] in rules:
                    raise ValueError('ambiguous item source')
                rules[item['id']] = _item_rule(item, grant, enchant, trigger, moves, searches)
        # A real Hold move from the archived HIF drink is a negative control.
        tea, = (r for r in _rows(catalog, 'ProduceDrink') if r['id'] == 'pdrink_03-2-007')
        hold, = (r['produceExamEffectId'] for r in _rows(catalog, 'ProduceDrinkEffect')
                 if r['id'] in tea['produceDrinkEffectIds'] and r['produceExamEffectId'] in selected)
        return dict(revision=revision, minimum_cards=_routes(catalog), select_effects=len(selected), rules=rules,
                    green_tea=_selection(moves[hold], searches))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog')
    print(json.dumps(inspect_catalog(parser.parse_args().catalog), default=asdict, ensure_ascii=False, indent=2))
