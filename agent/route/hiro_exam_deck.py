"""Read the combat deck list in the game's own card zones."""

import re
import math
import time
import unicodedata
from types import SimpleNamespace
from functools import lru_cache
from itertools import product
from collections import Counter
from dataclasses import dataclass

from agent.production.vision import ocr, deck
from agent.production.vision import cards as card_vision
from agent.utils.effect_text import normalize_score_effect_text
from agent.production.devices import active
from agent.production.produce import ops
from agent.production.produce import deck_review as review
from agent.production.runtime import interrupts

_ZONE_NAMES = {'手札': 'hand', '山札': 'deck', '捨札': 'grave', '除外': 'lost', '保留': 'hold'}
_ZONE_LABEL = re.compile(r'(手札|山札|捨[札礼]|除外|保留)\s*\(\s*(\d+)\s*\)')
_PRECEDING_ZONE = {'deck': 'hand', 'grave': 'deck', 'lost': 'grave', 'hold': 'lost'}
_OPENING_ZONES = {'hand', 'deck', 'grave'}
_DECK_LAYOUT_JITTER = 4


def grid_upgrade_is_ambiguous(card):
    """A positive grid badge cannot distinguish the master's enhanced forms."""
    if card.get('upgrade') != 1 or not card.get('card_id'):
        return False
    return any(card_vision.card_version(card['card_id'], grade) is not None for grade in (2, 3))


def _exam_deck_thumbnail_upgrade(frames, card, plan_type):
    from agent.card_selection.model import ModelIntegrityError
    from agent.live_decision.inventory import InventoryThumbnailRecognizer
    from agent.live_decision.idol_road_formation import _PLANS, load_formation_thumbnail_matcher

    if plan_type not in _PLANS or len(frames) < 2:
        return None
    plan = _PLANS[plan_type].value.lower()
    try:
        matcher = load_formation_thumbnail_matcher()
        reader = InventoryThumbnailRecognizer(matcher.references, matcher.embedding)
        accepted = {'accepted', 'accepted_with_embedding_disambiguation'}
        first = tuple(card['rect'])
        fresh = tuple(card.get('fresh_rect', first))
        observations = [reader.identify(frame, fresh if index else first, plan=plan)
                        for index, frame in enumerate(frames)]
    except (ImportError, OSError, ModelIntegrityError):
        return None
    if any(row.card_id is None or row.reason not in accepted or row.marker_errors is None for row in observations):
        return None
    identities = {row.card_id for row in observations}
    if len(identities) != 1:
        return None
    form = matcher.cards.get(int(observations[0].card_id))
    if (not form or form.get('internal_id') != card['card_id'] or form.get('plan') not in (plan, 'free')
            or type(form.get('upgraded')) is not bool):
        return None
    upgrade = int(form['upgraded'])
    candidate = dict(card_id=card['card_id'], upgrade=upgrade)
    return upgrade if card_vision.card_version(card['card_id'], upgrade) is not None and not grid_upgrade_is_ambiguous(candidate) else None


def _exam_deck_detail_form(frame):
    from agent.live_decision.inventory import INVENTORY_DETAIL_TITLE_ROI

    choices = [match for row in ocr.screen_texts(frame, INVENTORY_DETAIL_TITLE_ROI)
               if (match := deck.card_from_name(row.text))]
    if not choices:
        # The combat preview can expand its title below the inventory strip.
        choices = [match for row in ocr.screen_texts(frame, (170, 95, 530, 140))
                   if (match := deck.card_from_name(row.text))]
    if len(choices) != 1:
        return None
    return choices[0]['card_id'], choices[0]['upgrade']


def _exam_deck_detail_upgrade(frames, card_id):
    if len(frames) < 2:
        return None
    forms = [_exam_deck_detail_form(frame) for frame in frames]
    if len(set(forms)) == 1 and forms[0] is not None and forms[0][0] == card_id:
        return forms[0][1]
    return None


def _exam_deck_cursor_cells(frame, zones):
    import cv2

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return tuple((name, cell['row'], cell['col'], cell['card_id'], cell.get('upgrade'))
                 for name, cards in zones.items() for cell in cards if cell.get('rect')
                 and deck._cursor_px(hsv, cell['rect']) >= deck.CURSOR_MIN_PX_118 * (cell['rect'][2] / 118) ** 2)


def _exam_deck_detail_customizations(runtime, frames, card_id, grade):
    """Read the variant from the current selected card's two detail views."""
    from agent.live_decision.inventory_customization import read_inventory_detail_text_rows

    context = getattr(getattr(runtime, 'raw_device', None), 'context', None)
    if context is None:
        return None
    observations = [read_inventory_detail_text_rows(context, frame) for frame in frames]
    variants = _detail_customization_variants(card_id, grade)
    move_variants = len({variant.move_limit for variant in variants}) > 1
    groups = []
    coverage = []
    for frame, rows in zip(frames, observations, strict=True):
        ordered = sorted(rows, key=lambda row: (row.box[1], row.box[0]))
        body = [_detail_compact(row.text) for row in ordered]
        # Keep low-confidence rows for conflict detection. Only the fields
        # that distinguish master variants require affirmative OCR confidence.
        corroborated = [value if math.isfinite(row.score) and .95 <= row.score <= 1 else '\n'
                        for value, row in zip(body, ordered, strict=True)]
        first_lines = tuple(value for value, row in zip(corroborated, ordered, strict=True)
                            if 155 <= row.box[1] <= 176)
        complete_body = count = None
        if move_variants:
            from agent.live_decision.inventory_customization import read_inventory_customization_count

            count = read_inventory_customization_count(context, frame)
            complete_body = _combat_detail_complete_body(frame, ordered)
            if complete_body:
                complete_body, widened_first = complete_body
                first_lines = (*first_lines, *widened_first)
            coverage.append((count, complete_body))
        groups.append(_customizations_from_detail(
            card_id, grade, body, corroborated=corroborated, first_lines=first_lines,
            customization_count=count, complete_body=complete_body))
    log = getattr(runtime.raw_device, 'log', None)
    if len(groups) == 2 and groups[0] is not None and groups[0] == groups[1]:
        if log is not None:
            log(dict(event='hiro_combat_deck_customization_verified', card_id=card_id, upgrade=grade,
                     customizations=groups[0]))
        return groups[0]
    if log is not None:
        log(dict(event='hiro_combat_deck_customization_unverified', card_id=card_id, upgrade=grade,
                 detail_text=[[(row.text, list(row.box), row.score) for row in rows] for rows in observations],
                 complete_details=coverage,
                 reread=[[row.text for row in ocr.screen_texts(frame, (175, 95, 525, 320), scale=2.0)] for frame in frames]))
    return None


def _detail_compact(text):
    compact = ''.join(unicodedata.normalize('NFKC', text).split())
    compact = re.sub(r'(?<=の)[♡♥❤](?=コスト値)', '', compact.replace('すベて', 'すべて').replace('コスト值', 'コスト値'))
    return normalize_score_effect_text(re.sub(r'消費:(?=\d)', '消費', compact))


def _combat_detail_complete_body(frame, rows):
    """Confirm the selected detail's wrapped body and its blank footer."""
    if getattr(frame, 'shape', ()) != (1280, 720, 3):
        return None
    import cv2

    fits = [row for row in rows if 150 <= row.box[1] and row.box[1] + row.box[3] <= 365]
    body = [(_detail_compact(row.text), row.box[1], row.box[1] + row.box[3]) for row in fits
            if .95 <= row.score <= 1]
    blur = cv2.GaussianBlur(frame, (0, 0), 1.5)
    sharp = cv2.addWeighted(frame, 2.7, blur, -1.7, 0)
    read = ocr.screen_texts
    if len(fits) >= 2 and all(.95 <= row.score <= 1 for row in fits[:2]):
        # Wrapped text begins at the left below the last sure row, even
        # when the previous row contains a glyph.
        bottom = body[-1][2]
        tail = read(sharp, (190, bottom, 488, 378 - bottom), scale=2.0)
        if any(not .95 <= row.conf <= 1 or row.rect.y2 > 350 for row in tail):
            return None
        body.extend((_detail_compact(row.text), row.rect.y1, row.rect.y2) for row in tail)
    else:
        widened = read(sharp, (190, 150, 488, 224), scale=2.0)
        if not widened or any(not .88 <= row.conf <= 1 or row.rect.y2 > 350 for row in widened):
            return None
        body = [(_detail_compact(row.text), row.rect.y1, row.rect.y2) for row in widened]
    if any(next_top - old_bottom > 26 for (_, _, old_bottom), (_, next_top, _) in zip(body, body[1:], strict=False)):
        return None
    end = max(y2 for _, _, y2 in body)
    if end > 350:
        return None
    # A dropped OCR row cannot certify absence: the white panel has room
    # for at least one more line and must contain no glyph below the read.
    pixels = cv2.cvtColor(frame[end + 3:378, 191:675], cv2.COLOR_BGR2GRAY)
    if pixels.size == 0:
        return None
    background = int(cv2.mean(pixels)[0])
    if background < 165 or cv2.countNonZero(cv2.inRange(pixels, 0, background - 32)) > 18:
        return None
    normalized = tuple(re.sub(r'^\+(?=\D)', '', text) for text, _, _ in body)
    return normalized, tuple(text for text, (_, top, _) in zip(normalized, body, strict=True) if 155 <= top <= 176)


def _detail_phrases(lines):
    lines = tuple(_detail_compact(text) if text != '\n' else None for text in lines)
    # OCR can split one wrapped phrase across adjacent boxes. A low-confidence
    # box remains a break and cannot lend text to a corroborated phrase.
    return {''.join(parts) for start in range(len(lines)) for length in (1, 2, 3)
            if (parts := lines[start:start + length]) and all(parts)}


def _render_detail_parts(parts, values, describe):
    rendered, verified = [], set()
    for part in parts:
        value_type = part['examDescriptionType']
        if value_type in values:
            field, old, new = values[value_type]
            if part[field] != old or part['text'] != str(old):
                return None
            part = {**part, 'text': str(new)}
            verified.add(value_type)
        rendered.append(part)
    return _detail_compact(describe(rendered)) if verified == values.keys() else None


@dataclass(frozen=True)
class _DetailCustomization:
    group: tuple
    cost: str
    effects: tuple
    added: tuple
    move_limit: str


def _detail_effect_phrase(original, effect, parts, value_slots, describe):
    values = {slot: (part_field, original[effect_field], effect[effect_field])
              for slot, (part_field, effect_field) in value_slots.items()
              if original[effect_field] != effect[effect_field]}
    return _render_detail_parts([part for part in parts if not part['isOnlyOutGame']], values, describe)


@lru_cache(maxsize=128)
def _detail_customization_variants(card_id, grade):
    from agent.production.brain.cards import description_text as describe
    from agent.production.search.exam_env import _master

    master = _master()
    from gakumas_exam.cards import ExamCard
    from gakumas_exam.master import E

    fixed = master.get('ProduceCard', card_id, grade)
    if fixed is None or not fixed['produceCardCustomizeIds']:
        return ()
    desc = E('ExamDescriptionType')
    value_slots = {desc[name]: (part_field, effect_field) for name, part_field, effect_field in (
        ('CustomizeEffectValue1', 'effectValue1', 'effectValue1'),
        ('CustomizeEffectValue2', 'effectValue2', 'effectValue2'),
        ('CustomizeEffectCount', 'effectCount', 'effectCount'), ('CustomizeTurn', 'turn', 'effectTurn'),
    )}
    branches = fixed['produceCardCustomizeIds']
    maximum = fixed['maxCustomizeCount']
    levels = [(0, *(count for count in range(1, maximum + 1) if master.customize(cid, count))) for cid in branches]
    base = ExamCard(master, card_id, grade, guid='detail').row()
    positions = E('ProduceCardMovePositionType')
    move_limits = {
        positions['Grave']: '',
        positions['Lost']: _detail_compact(describe([
            part for part in fixed['produceDescriptions'] if not part['isOnlyOutGame']
            and part['targetId'] == 'Label_ProduceCardMovePositionType_Lost'
        ])),
    }
    effects = base['_effects']
    costs = [part for part in fixed['produceDescriptions'] if part['isCost'] and not part['isOnlyOutGame']]
    base_cost = _detail_compact(describe(costs))
    variants = []
    for counts in product(*levels):
        if sum(counts) > maximum:
            continue
        group = tuple((cid, count) for cid, count in zip(branches, counts, strict=True) if count)
        card = ExamCard(master, card_id, grade, customize_counts=counts, guid='detail')
        row = card.row()
        if any(base[key] != value for key, value in row.items()
               if key not in {'costValue', 'stamina', 'forceStamina', '_effects', 'effectGroupIds',
                              'playMovePositionType'}):
            return ()
        move_limit = move_limits.get(row['playMovePositionType'], '')
        if (row['playMovePositionType'] != base['playMovePositionType']
                and (not move_limits[positions['Lost']]
                     or {row['playMovePositionType'], base['playMovePositionType']} != set(move_limits))):
            return ()
        cost = base_cost
        if (row['stamina'], row['forceStamina']) != (base['stamina'], base['forceStamina']):
            # Ordinary stamina costs can be printed only on the card face.
            return ()
        if row['costValue'] != base['costValue']:
            cost = _render_detail_parts(costs, {desc['CustomizeCostValue']:
                                               ('costValue', base['costValue'], row['costValue'])}, describe)
            if not cost:
                return ()
        resolved = row['_effects']
        if len(resolved) < len(effects):
            return ()
        phrases = []
        for before, after in zip(effects, resolved, strict=False):
            trigger, effect, once = after
            original = before[1]
            if (trigger, effect['id'], once) != (before[0], original['id'], before[2]):
                return ()
            phrase = _detail_effect_phrase(original, effect, original.get('produceDescriptions') or (),
                                           value_slots, describe)
            if original != effect and (trigger or once or not phrase):
                return ()
            phrases.append(phrase or '')
        added = []
        for trigger, effect, once in resolved[len(effects):]:
            original = master.effect(effect['id'])
            parts = original.get('customizeProduceDescriptions') or original.get('produceDescriptions') or ()
            phrase = _detail_effect_phrase(original, effect, parts, value_slots, describe)
            if trigger or once or not phrase or any(phrase in other or other in phrase
                                                     for other in (*phrases, *added) if other):
                return ()
            added.append(phrase)
        variants.append(_DetailCustomization(group, cost, tuple(phrases), tuple(added), move_limit))
    return tuple(variants)


def _detail_patterns(options):
    return tuple(re.compile(r'\d+'.join(map(re.escape, re.split(r'\d+', value)))) for value in options if value)


def _detail_phrase_value(options, raw, confirmed):
    patterns = _detail_patterns(options)
    matches = {phrase for phrase in raw if any(pattern.fullmatch(phrase) for pattern in patterns)}
    expected = matches.intersection(options)
    if len(matches) == 1 and expected and matches <= confirmed:
        return expected.pop()
    return None


def _customizations_from_detail(card_id, grade, body, *, corroborated=None, first_lines=(),
                                customization_count=None, complete_body=None):
    if grade not in (1, 2):
        return None
    variants = _detail_customization_variants(card_id, grade)
    if len(variants) < 2:
        return None
    if len({variant.move_limit for variant in variants}) > 1:
        if type(customization_count) is not int or customization_count < 1 or not complete_body:
            return None
        # The visible count witnesses the complete group. The fully read
        # body separates a changed post-play destination from an added effect.
        rendered = ''.join(_detail_compact(text) for text in complete_body)
        matches = []
        for variant in variants:
            if sum(count for _, count in variant.group) != customization_count:
                continue
            zero_cost = re.search(r'消費0(?:\D|$)', variant.cost)
            if zero_cost and (not variant.effects or variant.effects[0] not in first_lines):
                continue
            printed_cost = '' if zero_cost else variant.cost
            if rendered == ''.join((printed_cost, *variant.effects, *variant.added, variant.move_limit)):
                matches.append(variant.group)
        return dict(matches[0]) if len(matches) == 1 else None
    raw = _detail_phrases(body)
    confirmed = _detail_phrases(corroborated if corroborated is not None else body)
    costs = {variant.cost for variant in variants}
    observed_cost = None
    if len(costs) > 1:
        if any(pattern.search(phrase) for pattern in _detail_patterns(costs)
               for variant in variants for phrase in (*variant.effects, *variant.added)):
            return None
        observed_cost = _detail_phrase_value(costs, raw, confirmed)
        # A zero typed cost omits its own row. A positively read first effect
        # in the cost band can attest that position without OCR absence alone.
        if observed_cost is None and (first := variants[0].effects[:1]) and first[0] in first_lines:
            zero = [value for value in costs if re.search(r'消費0(?:\D|$)', value)]
            if len(zero) == 1 and not any(re.search(r'消費\d+', phrase) for phrase in raw):
                observed_cost = zero[0]
        if observed_cost is None:
            return None

    options = tuple({variant.effects[index] for variant in variants} for index in range(len(variants[0].effects)))
    direct = {}
    for index, values in enumerate(options):
        if len(values) <= 1:
            continue
        patterns = _detail_patterns(values)
        if (any(pattern.search(phrase) for pattern in patterns for variant in variants
                for phrase in (*variant.effects[:index], *variant.effects[index + 1:], *variant.added))
                or (seen := _detail_phrase_value(values, raw, confirmed)) is None):
            return None
        direct[index] = seen
    added_options = frozenset().union(*(variant.added for variant in variants))
    seen_added = added_options.intersection(raw)
    if not seen_added <= confirmed:
        return None
    matches = [variant for variant in variants if (len(costs) == 1 or variant.cost == observed_cost)
               and all(variant.effects[index] == phrase for index, phrase in direct.items())
               and seen_added.issubset(variant.added)]
    if len(matches) != 1 or set(matches[0].added) != seen_added or not matches[0].group:
        return None
    # The first two direct lines anchor an omitted or explicit zero cost.
    if observed_cost and re.search(r'消費0(?:\D|$)', observed_cost):
        if not matches[0].effects or not all(token in confirmed for token in matches[0].effects[:2]):
            return None
    return dict(matches[0].group)


def _detail_cost_and_score(text):
    costs = re.findall(r'体力消費(\d+)', text)
    scores = re.findall(r'(?:スコア|パラメータ)\+(\d+)', text)
    if len(costs) == len(scores) == 1:
        return int(costs[0]), int(scores[0])
    return None


def _exam_deck_grade_from_effects(runtime, frames, card_id):
    """Resolve a disputed badge only with a unique pinned cost/score form."""
    from agent.live_decision.inventory_customization import read_inventory_detail_text_rows

    context = getattr(getattr(runtime, 'raw_device', None), 'context', None)
    if context is None:
        return None
    observed = []
    for frame in frames:
        rows = sorted(read_inventory_detail_text_rows(context, frame), key=lambda row: (row.box[1], row.box[0]))
        text = ''.join(''.join(unicodedata.normalize('NFKC', row.text).split()) for row in rows)
        certain = ''.join(''.join(unicodedata.normalize('NFKC', row.text).split())
                          if math.isfinite(row.score) and .95 <= row.score <= 1 else '\n' for row in rows)
        pair = _detail_cost_and_score(text)
        if pair is None or pair != _detail_cost_and_score(certain):
            return None
        observed.append(pair)
    if len(observed) != 2 or observed[0] != observed[1]:
        return None

    from agent.production.brain.cards import description_text as describe
    from agent.production.search.exam_env import _master

    master = _master()
    signatures = {}
    templates = set()
    for grade in range(4):
        row = master.get('ProduceCard', card_id, grade)
        if row is not None:
            description = ''.join(describe(row['produceDescriptions']).split())
            signature = _detail_cost_and_score(description)
            if signature is None:
                return None
            signatures[grade] = signature
            templates.add(re.sub(r'(体力消費|(?:スコア|パラメータ)\+)\d+', r'\1#', description))
    matches = [grade for grade, signature in signatures.items() if signature == observed[0]]
    return matches[0] if len(templates) == 1 and len(signatures) > 1 and len(matches) == 1 else None


def _printed_detail_suffix(frame, roi, title):
    from agent.live_decision.opening_support import _cross, _components

    if getattr(frame, 'shape', ()) != (1280, 720, 3):
        return None
    x, y, width, height = roi
    left, top = max(x, title.x1), max(y, title.y1 - 3)
    right, bottom = min(x + width, title.x2 + 76), min(y + height, title.y2 + 3)
    if top >= bottom or left >= title.x2 or right <= title.x2 + 4:
        return None
    ink = frame[top:bottom, left:right, :3].min(axis=2) < 195
    parts = sorted(_components(ink, (left, top)), key=lambda part: part['box'][0])
    suffix = []
    while parts:
        sx, sy, sw, sh = parts[-1]['box']
        if (sx < title.x2 - 4 or not _cross(parts[-1], 7, 24)
                or abs(sy + sh / 2 - (title.y1 + title.y2) / 2) > 5 or sx + sw >= right - 2):
            break
        suffix.insert(0, parts.pop()['box'])
    if not suffix or len(suffix) > 3 or not parts:
        return None
    name_end = max(part['box'][0] + part['box'][2] for part in parts)
    if not 1 <= suffix[0][0] - name_end <= 24:
        return None
    if any(not 1 <= current[0] - (prior[0] + prior[2]) <= 16
           for prior, current in zip(suffix, suffix[1:])):
        return None
    return len(suffix)


def _exam_deck_read_positive_detail(frame, card_id, *, evidence=None):
    """Read a missing OCR suffix independently of the card-grid badge."""
    from agent.live_decision.inventory import INVENTORY_DETAIL_TITLE_ROI

    for region in (INVENTORY_DETAIL_TITLE_ROI, (170, 95, 530, 140)):
        rows = ocr.screen_texts(frame, region, scale=3.0)
        if evidence is not None:
            evidence.append([row.text for row in rows])
        choices = [(row, match) for row in rows if (match := deck.card_from_name(row.text))]
        if not choices:
            continue
        if len(choices) != 1 or choices[0][1]['card_id'] != card_id:
            return None
        row, match = choices[0]
        if grade := match['upgrade']:
            return grade
        if grade := _printed_detail_suffix(frame, region, row.rect):
            if card_vision.card_version(card_id, grade) is not None:
                return grade
    return None


def _exam_deck_offhand_grade(frames, card_id, grade):
    """Verify a disputed form independently of its grid badge."""
    from agent.live_decision.inventory import INVENTORY_DETAIL_TITLE_ROI

    if len(frames) != 2 or grade is None:
        return None
    positive = tuple(_exam_deck_read_positive_detail(frame, card_id) for frame in frames)
    if positive[0] is not None and positive[0] == positive[1]:
        return positive[0] if grade in (0, positive[0]) else None
    if any(value is not None for value in positive) or grade != 0:
        return None
    for frame in frames:
        if getattr(frame, 'shape', ()) != (1280, 720, 3):
            return None
        for region in (INVENTORY_DETAIL_TITLE_ROI, (170, 95, 530, 140)):
            rows = [(row, match) for row in ocr.screen_texts(frame, region, scale=3.0)
                    if (match := deck.card_from_name(row.text))]
            if not rows:
                continue
            if len(rows) != 1:
                return None
            (row, match), = rows
            title = row.rect
            if (not .95 <= row.conf <= 1 or match['card_id'] != card_id or match['upgrade'] != 0
                    or title.x2 + 64 > region[0] + region[2] or title.y2 - title.y1 < 12):
                return None
            # A base title has clear paper where all three suffix glyphs would
            # be printed. OCR omitting a glyph beside the title is insufficient.
            suffix = frame[title.y1 + 2:title.y2 - 2, title.x2 + 2:title.x2 + 64]
            if (suffix.min(axis=2) < 205).mean() > .01:
                return None
            break
        else:
            return None
    return 0


def _exam_deck_new_selection(frames, card_id):
    forms = [_exam_deck_detail_form(frame) for frame in frames]
    # A transition to a different title can identify a new preview. A prior
    # preview of this same family could belong to another physical copy.
    if any(form is not None for form in forms):
        return len(set(forms)) == 1 and forms[0][0] != card_id
    blank = 'スキルカードが選択されていません'
    witnesses = []
    for frame in frames:
        # The combat detail panel places the empty label at different heights.
        rows = ocr.screen_texts(frame, (130, 180, 460, 185))
        labels = [row.rect for row in rows if blank == ''.join(row.text.split()) and .95 <= row.conf <= 1]
        if len(labels) != 1:
            return False
        witnesses.extend(labels)
    if len(witnesses) != 2:
        return False
    first, second = (rect.center for rect in witnesses)
    return abs(first.x - second.x) <= 8 and abs(first.y - second.y) <= 8


def _combat_deck_button(image, opening_seen, find_stock):
    """Find Hiro's bag icon at either observed scale on the combat HUD."""
    import cv2

    point = find_stock(image)
    if point is not None:
        return point
    if (getattr(image, 'shape', None) != (1280, 720, 3) or not opening_seen(image)
            or deck.is_deck_list(image)):
        return None
    template = deck._tpl('owned_cards_button')
    if template is None:
        return None
    icon = deck._white(template)
    x1, y1, x2, y2 = deck.BUTTON_STRIP
    footer = deck._white(image[y1:y2, x1:x2])
    native = cv2.matchTemplate(footer, icon, cv2.TM_CCOEFF_NORMED)
    _, native_score, _, (native_x, native_y) = cv2.minMaxLoc(native)
    if native_score < .45:
        return None
    larger = cv2.resize(icon, None, fx=1.1, fy=1.1, interpolation=cv2.INTER_NEAREST)
    matches = cv2.matchTemplate(footer, larger, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(matches)
    half_h, half_w = (side // 2 for side in larger.shape)
    ref_x, ref_y = native_x + icon.shape[1] // 2, native_y + icon.shape[0] // 2
    if score < .82 or max(abs(x + half_w - ref_x), abs(y + half_h - ref_y)) > _DECK_LAYOUT_JITTER:
        return None
    matches[max(0, y - half_h):y + half_h + 1, max(0, x - half_w):x + half_w + 1] = -1
    if score - float(matches.max()) < .15:
        return None
    return x1 + x + half_w, y1 + y + half_h


def _same_deck_button(previous, current):
    return current is not None and all(abs(a - b) <= _DECK_LAYOUT_JITTER
                                       for a, b in zip(previous, current, strict=True))


def _deck_close_point(image, *, total, proposed=None):
    from agent.live_decision.live_core.choices import is_deck_close_label

    if not deck.is_deck_list(image) or (total is not None and deck.read_deck_size(image) != total):
        return None
    cx, cy = review.CLOSE_TAP

    def on_button(x, y):
        return abs(x - cx) <= 75 and abs(y - cy) <= 50

    targets = [((x1 + x2) // 2, (y1 + y2) // 2)
               for text, _, (x1, y1, x2, y2) in ops.ocr_boxes(image)
               if is_deck_close_label(text)]
    targets = [point for point in targets if on_button(*point)]
    if not targets:
        # The page reader can put the close icon and label in one OCR box.
        texts = ocr.screen_texts(image, (300, 1125, 170, 80))
        targets = [(row.rect.center.x, row.rect.center.y) for row in texts
                   if is_deck_close_label(row.text) and on_button(*row.rect.center)]
    if len(targets) == 1 and (proposed is None or on_button(*proposed)):
        return targets[0]
    return None


def _combat_deck_retry_state(frame):
    import cv2

    if not getattr(frame, 'has_dialog', False):
        return None
    from agent.production.loop import comm_error as comm
    from agent.production.vision import pages

    boxes = frame.boxes
    error = comm.comm_error(boxes)
    if error is None:
        return None
    if getattr(frame.img, 'shape', None) != (1280, 720, 3):
        return None
    header = pages.dialog_header(frame.img)
    if header is None:
        return None
    top, bottom = header
    words = [(''.join(unicodedata.normalize('NFKC', text).split()),
              ((x1 + x2) // 2, (y1 + y2) // 2)) for text, score, (x1, y1, x2, y2) in boxes if .8 <= score <= 1]
    if not (any(text in comm.TITLE_HINTS and top <= y <= bottom for text, (_, y) in words)
            and any(('E209' in text or 'アセット取得に失敗' in text) and y > bottom for text, (_, y) in words)):
        return None
    direct = [point for text, point in words if text.endswith(comm.RETRY)
              and len(text) <= len(comm.RETRY) + 2 and point[1] > bottom]
    template = deck._tpl('deck_list_title')
    if template is None:
        return None
    # Communication dialogs dim and blur the card title underneath, and may
    # cover the orange skill-card tab required by the normal panel detector.
    x1, y1, x2, y2 = deck.TITLE_BOX
    title = cv2.GaussianBlur(template, (9, 9), 0)
    seen = cv2.matchTemplate(frame.img[y1:y2, x1:x2], title, cv2.TM_CCOEFF_NORMED)
    if float(seen.max()) < .55:
        return None
    point = error['retry'] if error['kind'] == 'retry' and direct == [error['retry']] else None
    return bottom, point, error['kind'] == 'unknown'


def _combat_deck_retry_point(frame):
    state = _combat_deck_retry_state(frame)
    return state[1] if state is not None else None


def _settle_combat_deck_retry(frame, rt, *, forward=False):
    """Observe a bounded transition and return two matching direct retry reads."""
    state = _combat_deck_retry_state(frame)
    if state is None and not forward:
        return None
    if state is not None:
        bottom, point, waiting = state
        if point is None and (not waiting or not forward and frame.img.shape[0] - bottom >= 160):
            return None
    previous = (frame, state[1]) if state is not None and state[1] is not None else None
    cleared = not getattr(frame, 'has_dialog', False) and deck.is_deck_list(frame.img)
    for _ in range(6):
        rt.sleep(.25)
        frame = rt.screen.shot()
        if not getattr(frame, 'has_dialog', False):
            panel_visible = deck.is_deck_list(frame.img)
            if cleared and panel_visible:
                return frame, None, None
            previous, cleared = None, panel_visible
            continue
        cleared = False
        state = _combat_deck_retry_state(frame)
        if state is None:
            previous = None
            continue
        _, point, waiting = state
        if point is None:
            if not waiting:
                return None
            previous = None
            continue
        if previous is not None and _same_combat_deck_retry_point(previous[1], point):
            return previous[0], previous[1], frame
        previous = frame, point
    return None


def _same_combat_deck_retry_point(left, right):
    return right is not None and max(abs(x - y) for x, y in zip(left, right, strict=True)) <= 8


def _retry_combat_deck_dialog(frame, rt, point, *, confirmed=None):
    """Let the interrupt owner confirm this specific panel and account for one retry."""

    def confirm():
        fresh = rt.screen.shot() if confirmed is None else confirmed
        if not _same_combat_deck_retry_point(point, _combat_deck_retry_point(fresh)):
            return SimpleNamespace(has_dialog=False)
        return fresh

    outcome = interrupts.comm(frame, rt, confirm=confirm)
    return 'retry' if outcome == '通信エラー：retry' else 'no_input'


def _close_combat_list(shoot, tap, total, sleep, clock, *, recover_retry=False):
    """Use the normal deck-review close loop with the combat list's verified control."""
    from agent.production.runtime.frame import Frame

    after = point = None

    def visible(image):
        nonlocal after, point
        if recover_retry and Frame(image, clock()).has_dialog:
            raise ValueError('cultivation_hajime_deck_panel_changed')
        if not deck.is_deck_list(image):
            after = image
            return False
        # Keep the existing single visible 閉じる and deck-count checks. A
        # changed list cannot authorize the reviewer's default coordinate.
        point = _deck_close_point(image, total=total)
        return point is not None

    review._close(shoot, tap, lambda _: [(review.CLOSE_TEXTS[0], point)], sleep, clock, visible)
    return after


def close_open_hajime_combat_deck(device, ocr, *, recover_retry=False):
    """Close the current held combat panel and observe the return to the HUD."""
    from agent.production.runtime.frame import Frame
    from agent.live_decision.hiro_maa_device import hiro_maa_ocr

    with hiro_maa_ocr(ocr):
        before = device.screenshot()
        if recover_retry:
            frame = Frame(before, time.monotonic())
            if frame.has_dialog:
                rt = SimpleNamespace(screen=SimpleNamespace(shot=lambda: Frame(device.screenshot(), time.monotonic())),
                                     device=device, clock=time.monotonic, sleep=time.sleep, session=None)
                ready = _settle_combat_deck_retry(frame, rt)
                if ready is None:
                    return False
                frame, point, confirmed = ready
                if point is not None:
                    _retry_combat_deck_dialog(frame, rt, point, confirmed=confirmed)
                    frame = rt.screen.shot()
                before = frame.img
                if Frame(before, time.monotonic()).has_dialog or not deck.is_deck_list(before):
                    raise ValueError('cultivation_hajime_deck_panel_changed')
        if not deck.is_deck_list(before):
            return False
        total = deck.read_deck_size(before)
        if type(total) is int and _close_combat_list(
                device.screenshot, device.tap, total, time.sleep, time.monotonic,
                recover_retry=recover_retry) is not None:
            return True
    raise ValueError('cultivation_hajime_deck_control_changed')


def _combat_deck_forward_view(previous, current, pitch):
    """Require upward list motion before giving a new viewport its own retry."""
    if previous['total_cards'] is None or current['total_cards'] != previous['total_cards']:
        return False
    old_headings, new_headings = previous.get('headings', ()), current.get('headings', ())
    prior = {row['zone']: (row['count'], row['y']) for row in old_headings}
    if len(prior) != len(old_headings) or len({row['zone'] for row in new_headings}) != len(new_headings):
        return False
    shared = [(prior[row['zone']], (row['count'], row['y'])) for row in new_headings
              if row['zone'] in prior]
    if any(old[0] != new[0] for old, new in shared):
        return False
    shifts = [old[1] - new[1] for old, new in shared]
    if not shifts:
        def rows(page):
            sections = {zone: part['cards'] for zone, part in page.get('physical_zones', {}).items()}
            sections[None] = page.get('unlabelled_cards', ())
            return {zone: _exam_deck_viewport_rows(cells, pitch) for zone, cells in sections.items() if cells}

        new_rows = rows(current)
        for old_zone, old in rows(previous).items():
            for new_zone, new in new_rows.items():
                if old is not None and new is not None and (old_zone == new_zone or None in (old_zone, new_zone)):
                    step = _exam_deck_scroll_step(old, new, (), ())
                    if step is not None:
                        shifts.append(step[1])
    return bool(shifts) and min(shifts) > _DECK_LAYOUT_JITTER and max(shifts) - min(shifts) <= _DECK_LAYOUT_JITTER


def _combat_deck_view_positions(page):
    groups = {zone: part['cards'] for zone, part in page['physical_zones'].items()}
    groups[None] = page.get('unlabelled_cards', ())
    found = {(zone, card['row'], card['col']): card for zone, cards in groups.items() for card in cards}
    return found if len(found) == sum(map(len, groups.values())) else None


def _combat_deck_rebound_view(previous, current, *, max_shift=24, allow_unlabelled=False):
    """Identify the same physical viewport for navigation, even with unread cells."""
    if current is None or previous['total_cards'] is None or current['total_cards'] != previous['total_cards']:
        return False
    before, after = previous['headings'], current['headings']
    if (not before and (not allow_unlabelled or previous['physical_zones'] or current['physical_zones'])
            or [(row['zone'], row['count']) for row in before] != [(row['zone'], row['count']) for row in after]
            or len({row['zone'] for row in before}) != len(before)):
        return False
    shifts = [new['y'] - old['y'] for old, new in zip(before, after, strict=True)]

    old, new = _combat_deck_view_positions(previous), _combat_deck_view_positions(current)
    if old is None or new is None or old.keys() != new.keys():
        return False
    anchors, columns = set(), set()
    for key, a in old.items():
        b = new[key]
        if not a.get('center') or not b.get('center') or abs(a['center'][0] - b['center'][0]) > _DECK_LAYOUT_JITTER:
            return False
        shifts.append(b['center'][1] - a['center'][1])
        if a['card_id'] is not None and b['card_id'] is not None:
            if a['card_id'] != b['card_id']:
                return False
            anchors.add(a['card_id'])
            columns.add(key[2])
    return (len(anchors) >= 3 and len(columns) >= 2 and max(abs(shift) for shift in shifts) <= max_shift
            and max(shifts) - min(shifts) <= _DECK_LAYOUT_JITTER)


@dataclass(frozen=True)
class _CombatDeckDetailAttempt:
    previous: tuple
    target: tuple
    previous_customizations: tuple = ()
    origin: object = None


def _combat_deck_selected_detail(frame, layout):
    form = _exam_deck_detail_form(frame)
    cursor = _exam_deck_cursor_cells(frame, layout)
    if form is None or len(cursor) != 1 or cursor[0][3] != form[0]:
        return None
    return cursor[0][:4], form[1]


def _combat_deck_clipped_cursor(frame, layout, slot):
    """Find both surviving lower corners of an otherwise covered cursor."""
    import cv2

    h, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    orange = (h >= 8) & (h <= 22) & (s >= 150) & (v >= 180)
    expand, corner = deck.CURSOR_EXPAND, deck.CURSOR_CORNER
    target, other = None, 0.
    for zone, cells in layout.items():
        for card in cells:
            if not card.get('rect'):
                continue
            x, y, width, _ = card['rect']
            left, right = x - expand, x + width + expand - corner
            top, bottom = y - expand, y + width + expand - corner
            scale = (width / 118) ** 2

            def pixels(cx, cy):
                return float(orange[max(0, cy):cy + corner, max(0, cx):cx + corner].sum()) / scale

            lower = min(pixels(left, bottom), pixels(right, bottom))
            key = (zone, card['row'], card['col'], card['card_id'])
            if key == slot:
                target = lower, max(pixels(left, top), pixels(right, top))
            else:
                other = max(other, lower)
    minimum = .21 * deck.CURSOR_MIN_PX_118
    return (target is not None and target[0] >= minimum and target[1] < minimum
            and target[0] - other >= .07 * deck.CURSOR_MIN_PX_118)


def _combat_deck_consistent_partial_selection(frames, layouts, slot, markers):
    return all(marked == (slot,) or (not marked and _combat_deck_clipped_cursor(frame, layout, slot))
               for frame, layout, marked in zip(frames, layouts, markers, strict=True))


def _deck_texts(image):
    return [(text, ((x1 + x2) // 2, (y1 + y2) // 2))
            for text, _, (x1, y1, x2, y2) in ops.ocr_boxes(image)]


def review_hif_deck(capture_dir, plan_type, *, shoot, click, swipe):
    """Read a manual or resumed HIF deck, keeping the caller's badge reader."""
    from .chinai77 import current_campaign

    # A package and its review share the active produce session. Do not
    # infer this from capture_dir: a manual review can also disable captures.
    verify_zones = getattr(current_campaign(), 'package_mode', False) is True
    counts = {}

    def read_page(image):
        return read_exam_deck_page(image, counts, verify_zones=verify_zones)

    def merge_pages(pages):
        return finish_exam_deck(pages, verify_zones=verify_zones)

    with deck.readers(match=exam_deck_card_reader(deck.match_grid_card, plan_type)), ops.capture_scope(None):
        return review.review_deck(shoot=shoot, click=click, swipe=swipe, ocr_texts=_deck_texts,
                                  read_page=read_page, merge_pages=merge_pages, save_dir=capture_dir)


def review_combat_deck(rt, plan_type, *, capture_dir=None, opening_seen=None, inspect_hand_growth=None,
                       verify_offhand_forms=None):
    """Review the same panel in HIF and in an observed audition opening."""
    if inspect_hand_growth is not None:
        return _review_combat_hand_growth(rt, plan_type, opening_seen, inspect_hand_growth)

    def raw_shoot():
        return rt.screen.shot().img

    if opening_seen is None:
        return review_hif_deck(capture_dir, plan_type, shoot=raw_shoot, click=rt.device.tap, swipe=rt.device.swipe)

    sleep = active.sleep
    list_swipe = tuple(review.LIST_SWIPE)
    x1, y1, x2, y2 = list_swipe
    distance = y1 - y2
    stride = min(distance, round(deck.GEOMETRY['list']['row_pitch']))
    scan_swipe = (x1, y1, x2, y1 - stride)
    # Keep the original scan distance while leaving a full row for the strict merge.
    scan_limit = 1 + ((review.MAX_SCREENS - 1) * distance + stride - 1) // stride
    counts, totals, conflicts = {}, set(), set()
    log = getattr(getattr(rt, 'raw_device', None), 'log', None)
    panel_seen = False
    first_page_ready = False
    recovered_top = False
    top_verified = False
    closing = False
    screens = 0
    grade_conflicts = []
    detail_attempts = set()
    pages = []
    match_stock_card = deck.match_grid_card
    viewport, forward_pending, generation = None, False, 0
    viewport_frame = None
    forward_swipe = None
    retry_steps, progress_steps = set(), set()
    retry_count, retry_credits, owned_episode = 0, 0, None
    clock = getattr(rt, 'clock', time.monotonic)
    last_progress = clock()

    def shoot():
        nonlocal panel_seen, first_page_ready, recovered_top, top_verified
        image = panel_shot(viewport, forward=forward_pending) if viewport is not None else raw_shoot()
        if closing or first_page_ready or not deck.is_deck_list(image):
            return image
        if not panel_seen:
            panel_seen = True
            return image  # The panel reader still waits for the opening animation.
        first_page_ready = True
        headings = _exam_deck_headings(image, deck.LIST_VIEW)
        if not headings or headings[0][2] != 'hand':
            # Return the actual top frame before the reader stores its first image.
            # Otherwise it compares the next scrolled frame to the old bottom frame.
            recovered_top = True
            if log is not None:
                log(dict(event='hiro_combat_deck_top_recovery', headings=_heading_receipts(headings)))
            image = review._to_end(raw_shoot, swipe, sleep, rt.clock, up=True)
            if not deck.is_deck_list(image):
                raise ValueError('cultivation_hajime_deck_panel_changed')
            headings = _exam_deck_headings(image, deck.LIST_VIEW)
        top_verified = bool(headings and headings[0][2] == 'hand' and headings[0][3] > 0)
        return image

    def parts(read):
        zones = {name: zone['cards'] for name, zone in read.get('physical_zones', {}).items()}
        return {**zones, None: read.get('unlabelled_cards', ())}

    def read_strict_page(image, zone_counts):
        page = read_exam_deck_page(image, zone_counts)
        for name, cells in parts(page).items():
            for card in cells:
                known = (verify_offhand_forms or {}).get(card.get('card_id'), ())
                if (name in ('deck', None) and known and type(card.get('upgrade')) is int
                        and card['upgrade'] not in known):
                    card['offhand_grade_guess'] = card['upgrade']
                    card['upgrade'] = None
                if grid_upgrade_is_ambiguous(card):
                    card.update(upgrade=None, positive_upgrade_badge=True)
        return page

    def near(left, right):
        return len(left) == len(right) and all(abs(a - b) <= _DECK_LAYOUT_JITTER
                                               for a, b in zip(left, right, strict=True))

    def read_same_layout(frame, reference):
        if not deck.is_deck_list(frame):
            return None
        check = read_strict_page(frame, counts.copy())
        expected, current = reference['headings'], check['headings']
        if (check['total_cards'] != reference['total_cards']
                or [(r['zone'], r['count']) for r in current] != [(r['zone'], r['count']) for r in expected]
                or not near([r['y'] for r in expected], [r['y'] for r in current])):
            return None
        return parts(check)

    def panel_changed(reason, *, forward=None, detail=None, mismatches=None):
        if log is not None:
            event = dict(event='hiro_combat_deck_comm_stop', reason=reason,
                         forward=forward_pending if forward is None else forward, forward_pending=forward_pending,
                         viewport=generation, retries=retry_count, retry_credits=retry_credits)
            if detail is not None:
                event['detail_target'] = detail.target
            if mismatches:
                event['mismatches'] = mismatches
            log(event)
        raise ValueError('cultivation_hajime_deck_panel_changed')

    def check_action_window():
        if clock() - last_progress > interrupts.COMM_RETRY_MAX_S:
            panel_changed('scan_panel_deadline')

    def record_progress(kind, key):
        nonlocal owned_episode, retry_credits, last_progress
        mark = kind, key
        if mark in progress_steps:
            return
        progress_steps.add(mark)
        # Only distinct, verified progress renews the stale-control guard.
        # Never time out a progressing deck because earlier pages took time.
        last_progress = clock()
        if owned_episode is None or getattr(rt, '_comm_retry', None) is not owned_episode:
            return
        # Pinned Hiro treats confirmed progress as ending the consecutive
        # network episode. A scan still has its own page and retry limits.
        rt._comm_retry = None
        owned_episode = None
        retry_credits = min(retry_credits + 1, max(0, scan_limit - 1))
        if log is not None:
            log(dict(event='hiro_combat_deck_retry_progress', source=kind, viewport=generation,
                     retries=retry_count, retry_credits=retry_credits))

    def verify_panel(frame, reference, *, origin=None):
        if getattr(frame, 'has_dialog', False):
            panel_changed('restored_dialog_still_visible')
        layout = read_same_layout(frame.img, reference)
        expected = parts(reference)
        if layout is None or layout.keys() != expected.keys():
            panel_changed('restored_layout_changed', mismatches=[dict(total=reference['total_cards'],
                                                                       headings=reference['headings'])])
        mismatches = []
        for zone, cells in expected.items():
            confirmed = {(cell['row'], cell['col']): cell for cell in layout[zone]}
            if len(confirmed) != len(cells):
                panel_changed('restored_cells_changed', mismatches=[dict(zone=zone, expected=len(cells),
                                                                          observed=len(confirmed))])
            for cell in cells:
                current = confirmed.get((cell['row'], cell['col']))
                slot = zone, cell['row'], cell['col']
                if (current is None or not cell.get('center') or not current.get('center')
                        or not near(cell['center'], current['center'])):
                    panel_changed('restored_cells_changed', mismatches=[dict(slot=slot, expected_center=cell.get('center'),
                                                                              observed_center=(current or {}).get('center'))])
                if cell.get('card_id') is not None and current.get('card_id') != cell['card_id']:
                    mismatches.append(dict(slot=slot, center=cell['center'],
                                           expected=cell['card_id'], observed=current.get('card_id')))
        if not mismatches:
            return layout
        if origin is None:
            panel_changed('restored_cells_changed', mismatches=mismatches)

        # A clipped thumbnail may fluctuate while the panel stays in place.
        # The stock-only observations certify navigation, not the deck forms.
        before, after = stock_view(origin), stock_view(frame.img)
        before_cards = _combat_deck_view_positions(before) if before is not None else None
        after_cards = _combat_deck_view_positions(after) if after is not None else None
        accepted = _combat_deck_view_positions(reference)
        if before_cards is None or after_cards is None or accepted is None:
            panel_changed('restored_stock_layout_unverified', mismatches=mismatches)
        for mismatch in mismatches:
            slot = mismatch['slot']
            mismatch['prior_stock'] = before_cards.get(slot, {}).get('card_id')
            mismatch['restored_stock'] = after_cards.get(slot, {}).get('card_id')
        stock_conflicts = []
        for slot in after_cards:
            if slot not in before_cards:
                continue
            old, new = before_cards[slot]['card_id'], after_cards[slot]['card_id']
            prior = accepted.get(slot, {})
            exact = prior.get('card_id') if prior.get('identity_verified_by_detail') is True else None
            known = {card_id for card_id in (old, new, exact) if card_id is not None}
            if len(known) > 1:
                stock_conflicts.append(dict(slot=slot, center=after_cards[slot]['center'],
                                            prior_stock=old, restored_stock=new, verified_title=exact))
        if stock_conflicts:
            panel_changed('restored_stock_identity_conflict', mismatches=stock_conflicts)
        if not _combat_deck_rebound_view(before, after, max_shift=_DECK_LAYOUT_JITTER, allow_unlabelled=True):
            panel_changed('restored_stock_layout_unverified', mismatches=mismatches)
        if log is not None:
            log(dict(event='hiro_combat_deck_restore_nav_only', viewport=generation, total=reference['total_cards'],
                     mismatches=mismatches))
        return parts(after)

    def stock_view(image):
        if not deck.is_deck_list(image):
            return None
        with deck.readers(match=match_stock_card):
            return read_exam_deck_page(image, counts.copy())

    def reissue_rebounded_swipe(frame, reference, step):
        nonlocal forward_swipe
        if closing or forward_swipe is None or conflicts or len(totals) != 1:
            panel_changed('restored_forward_unverified')
        gesture, origin = forward_swipe
        before = stock_view(origin)
        first = stock_view(frame.img)
        if (not _combat_deck_rebound_view(reference, before)
                or not _combat_deck_rebound_view(before, first)
                or not _combat_deck_rebound_view(reference, first)):
            panel_changed('restored_forward_unverified')
        sleep(0.2)
        fresh = rt.screen.shot()
        second = None if getattr(fresh, 'has_dialog', False) else stock_view(fresh.img)
        if (not _combat_deck_rebound_view(before, second)
                or not _combat_deck_rebound_view(reference, second)
                or not _combat_deck_rebound_view(first, second, max_shift=_DECK_LAYOUT_JITTER)):
            panel_changed('rebound_panel_unstable')
        forward_swipe = None
        retry_steps.add(step)
        check_action_window()
        if rt.device.swipe(*gesture) is False:
            panel_changed('rebound_swipe_not_dispatched')
        if log is not None:
            log(dict(event='hiro_combat_deck_swipe_reissued', viewport=generation, total=reference['total_cards']))
        return review._still(lambda: panel_shot(reference, forward=True), sleep, rt.clock)

    def panel_shot(reference, *, forward=False, detail=None):
        nonlocal viewport, viewport_frame, forward_pending, generation, retry_count, owned_episode
        frame = rt.screen.shot()
        if (not getattr(frame, 'has_dialog', False)
                and (not forward or closing or deck.is_deck_list(frame.img))):
            return frame.img
        step = (generation, forward) if detail is None else (generation, 'detail', *detail.target[:3])
        check_action_window()
        if step in retry_steps:
            panel_changed('viewport_retry_used' if detail is None else 'detail_retry_used', forward=forward, detail=detail)
        if retry_count >= interrupts.COMM_RETRY_MAX + retry_credits:
            panel_changed('scan_retry_budget', forward=forward, detail=detail)
        ready = _settle_combat_deck_retry(frame, rt, forward=forward)
        if ready is None:
            panel_changed('dialog_unverified', forward=forward, detail=detail)
        restored, point, confirmed = ready
        outcome = 'cleared'
        if point is not None:
            check_action_window()
            retry_steps.add(step)
            if detail is not None:
                retry_steps.add((generation, False))
            outcome = _retry_combat_deck_dialog(restored, rt, point, confirmed=confirmed)
            if outcome == 'retry':
                retry_count += 1
                owned_episode = getattr(rt, '_comm_retry', None)
            restored = rt.screen.shot()
            if outcome != 'retry' and getattr(restored, 'has_dialog', False):
                panel_changed('retry_not_dispatched', forward=forward, detail=detail)
        if forward:
            if getattr(restored, 'has_dialog', False):
                panel_changed('restored_dialog_still_visible', forward=forward)
            if not deck.is_deck_list(restored.img):
                panel_changed('restored_panel_missing', forward=forward)
            source = restored.img
            fresh_page = read_strict_page(source, counts.copy())
            if fresh_page['total_cards'] != reference['total_cards']:
                panel_changed('restored_total_changed', forward=forward)
            if not any(card['card_id'] for cells in parts(fresh_page).values() for card in cells):
                panel_changed('restored_cards_unread', forward=forward)
            if not _combat_deck_forward_view(reference, fresh_page, deck.GEOMETRY['list']['row_pitch']):
                moved = reissue_rebounded_swipe(restored, reference, step)
                if not deck.is_deck_list(moved):
                    panel_changed('restored_panel_missing', forward=forward)
                source = moved
                fresh_page = read_strict_page(source, counts.copy())
                if not _combat_deck_forward_view(reference, fresh_page, deck.GEOMETRY['list']['row_pitch']):
                    panel_changed('reissued_swipe_forward_unverified', forward=forward)
            sleep(0.2)
            restored = rt.screen.shot()
            verify_panel(restored, fresh_page, origin=source)
            generation += 1
            if point is not None:
                retry_steps.add((generation, False))
            viewport, viewport_frame, forward_pending = fresh_page, restored.img, False
            record_progress('viewport', generation)
        else:
            origin = viewport_frame if detail is None else detail.origin
            layout = verify_panel(restored, reference, origin=origin)
            if detail is not None:
                first = restored.img
                selected = _combat_deck_selected_detail(restored.img, layout)
                if (selected is None and not detail.previous_customizations
                        or selected is not None and selected != detail.previous and selected[0] != detail.target):
                    panel_changed('restored_detail_unverified', detail=detail)
                sleep(0.2)
                restored = rt.screen.shot()
                stable = verify_panel(restored, reference, origin=origin)
                second = _combat_deck_selected_detail(restored.img, stable)
                if selected is None or selected != second:
                    prior_slot, prior_grade = detail.previous
                    frames, layouts = (first, restored.img), (layout, stable)
                    markers = [tuple(mark[:4] for mark in _exam_deck_cursor_cells(frame, cells))
                               for frame, cells in zip(frames, layouts, strict=True)]
                    same_prior = (detail.previous_customizations
                                  and _exam_deck_detail_upgrade(frames, prior_slot[3]) == prior_grade
                                  and _combat_deck_consistent_partial_selection(frames, layouts, prior_slot, markers))
                    group = (_exam_deck_detail_customizations(rt, frames, prior_slot[3], prior_grade)
                             if same_prior else None)
                    if not group or tuple(sorted(group.items())) != detail.previous_customizations:
                        panel_changed('restored_detail_unstable', detail=detail)
                    selected = detail.previous
        if log is not None:
            event = dict(event='hiro_combat_deck_comm_retry', outcome=outcome, total=reference['total_cards'],
                         forward=forward, viewport=generation, retries=retry_count)
            if detail is not None:
                event.update(detail_target=detail.target, detail_previous=detail.previous[0], detail_selected=selected[0])
            log(event)
        return restored.img

    def reread_upgrades(image, page):
        targets = [(name, cell) for name, cells in parts(page).items() for cell in cells
                   if (cell.get('card_id') and (cell.get('upgrade') is None or cell.get('customized') is True)
                       and type(cell.get('customized')) is bool and cell.get('rect') and cell.get('center'))]
        if not targets:
            return

        def same_slot(layout, zone, card):
            matches = [cell for cell in (layout or {}).get(zone, ())
                       if (cell['row'], cell['col']) == (card['row'], card['col'])]
            if len(matches) != 1:
                return None
            current, = matches
            if (current['card_id'] != card['card_id'] or current['customized'] is not card['customized']
                    or not current.get('rect') or not current.get('center')
                    or current['rect'][2:] != card['rect'][2:]
                    or not near(card['rect'][:2], current['rect'][:2]) or not near(card['center'], current['center'])):
                return None
            return current

        def read_fresh_layout():
            frame = panel_shot(page)
            if not deck.is_deck_list(frame):
                raise ValueError('cultivation_hajime_deck_panel_changed')
            return frame, read_same_layout(frame, page)

        def accept(zone, card, grade, witnesses, source):
            exact = {seen['upgrade'] for seen in witnesses if seen['upgrade'] is not None}
            positive = any(seen.get('positive_upgrade_badge') for seen in (card, *witnesses))
            effect_verified = source == 'detail_effects'
            disagrees = grade is not None and (bool(exact - {grade}) or grade == 0 and positive and not effect_verified)
            event = dict(zone=zone, row=card['row'], column=card['col'], card_id=card['card_id'],
                         upgrade=None if disagrees else grade, source=source)
            if card.get('identity_verified_by_detail'):
                event['identity_verified_by_detail'] = True
            if disagrees:
                grade_conflicts.append(dict(**event, candidate_grade=grade,
                                            grid_grades=sorted(exact | ({1} if positive else set()))))
            elif grade is not None:
                card['upgrade'] = grade
                if effect_verified:
                    card['upgrade_verified_by_detail_effects'] = True
            if log is not None:
                log(dict(event='hiro_combat_deck_upgrade_review', **event))

        fresh, layout = read_fresh_layout()
        if any(same_slot(layout, zone, card) is None for zone, card in targets):
            sleep(0.2)
            fresh, layout = read_fresh_layout()
        previews = (image, fresh)
        unresolved = []
        for zone, card in targets:
            observed = same_slot(layout, zone, card)
            if observed is None:
                if log is not None:
                    log(dict(event='hiro_combat_deck_upgrade_review', zone=zone, row=card['row'], column=card['col'],
                             card_id=card['card_id'], upgrade=None, source='grid',
                             reason='layout_changed' if layout is None else 'slot_changed'))
                continue
            grade = (_exam_deck_thumbnail_upgrade(previews, {**card, 'fresh_rect': observed['rect']}, plan_type)
                     if card.get('upgrade') is None
                     and 'offhand_grade_guess' not in card
                     and not any(seen.get('positive_upgrade_badge') for seen in (card, observed)) else None)
            accept(zone, card, grade, (observed,), 'thumbnail')
            if grade is None or card['customized']:
                unresolved.append((zone, card, observed))

        headings = tuple((row['zone'], row['count'], row['y']) for row in page['headings'])
        unlabelled = page.get('unlabelled_cards')
        if unlabelled:
            joined = finish_exam_deck([*pages, page], strict=True)
            unlabelled = not any(part['screen'] == len(pages) + 1 for part in joined['merged']['unassigned'])
        verified_detail, verified_customizations = None, ()
        for zone, card, observed in unresolved:
            target = (headings, zone, card['row'], card['col'], tuple(card['rect']), card['card_id'])
            current = same_slot(layout, zone, card)
            if (zone is None and not unlabelled or not top_verified or conflicts
                    or page['total_cards'] is None or len(totals) != 1
                    or target in detail_attempts
                    or current is None
                    or not _exam_deck_new_selection(previews, card['card_id'])):
                continue
            detail_attempts.add(target)
            slot = (zone, card['row'], card['col'], card['card_id'])
            detail = (_CombatDeckDetailAttempt(verified_detail, slot, verified_customizations, previews[-1])
                      if verified_detail is not None and verified_detail[0][:3] != slot[:3] and not grade_conflicts else None)
            verified_detail, verified_customizations = None, ()
            check_action_window()
            acknowledged = rt.device.tap(*current['center']) is not False
            if not acknowledged:
                detail = None
            sleep(0.5)
            first = panel_shot(page, detail=detail)
            sleep(0.2)
            second = panel_shot(page, detail=detail)
            previews = (first, second)
            layout = read_same_layout(second, page)
            if all(deck.is_deck_list(frame) and deck.read_deck_size(frame) == page['total_cards']
                   for frame in previews):
                layouts = (read_same_layout(first, page), layout)
                placed = [seen for candidate in layouts
                          if (seen := same_slot(candidate, zone, card)) is not None]
                if placed:
                    grade = _exam_deck_detail_upgrade(previews, card['card_id'])
                    markers = ()
                    if grade is not None and len(placed) == 2:
                        expected = (slot,)
                        markers = [tuple(mark[:4] for mark in _exam_deck_cursor_cells(frame, candidate))
                                   for frame, candidate in zip(previews, layouts, strict=True)]
                        if all(marked == expected for marked in markers):
                            card['identity_verified_by_detail'] = True
                            if acknowledged:
                                verified_detail = slot, grade
                    witnesses = (observed, current, *placed)
                    source = 'detail_title'
                    if 'offhand_grade_guess' in card:
                        grade = (_exam_deck_offhand_grade(previews, card['card_id'], grade)
                                 if acknowledged and markers and all(marked == (slot,) for marked in markers) else None)
                        if grade == 0 and card['offhand_grade_guess'] > 0:
                            grade = None
                        source = 'offhand_detail'
                        verified_detail = (slot, grade) if grade is not None else None
                    elif grade == 0 and any(seen.get('positive_upgrade_badge')
                                            for seen in (card, *witnesses)):
                        detail_text = []
                        reread = [_exam_deck_read_positive_detail(frame, card['card_id'], evidence=detail_text)
                                  for frame in previews]
                        if reread[0] is not None and reread[0] == reread[1]:
                            grade = reread[0]
                            source = 'detail_title_suffix'
                        elif (len(placed) == 2 and not card['customized']
                              and (from_effects := _exam_deck_grade_from_effects(rt, previews, card['card_id'])) is not None):
                            grade = from_effects
                            source = 'detail_effects'
                        elif log is not None:
                            log(dict(event='hiro_combat_deck_suffix_unverified', card_id=card['card_id'],
                                     grades=reread, detail_text=detail_text))
                    accept(zone, card, grade, witnesses, source)
                    if source == 'offhand_detail' and grade is not None and card.get('upgrade') == grade:
                        card['offhand_grade_verified'] = True
                    group = None
                    if len(placed) == 2 and grade is not None and grade == card.get('upgrade') and card['customized']:
                        group = _exam_deck_detail_customizations(rt, previews, card['card_id'], grade)
                        if group is not None:
                            card['customizations'] = group
                    if (verified_detail is None and acknowledged and group and source == 'detail_title' and markers
                            and _combat_deck_consistent_partial_selection(previews, layouts, slot, markers)):
                        verified_detail, verified_customizations = (slot, grade), tuple(sorted(group.items()))
                    if (verified_detail is not None and grade == card.get('upgrade') and not grade_conflicts
                            and (not card['customized'] or group)):
                        record_progress('detail', (card['card_id'], grade, tuple(sorted((group or {}).items()))))

    def read_page(image):
        nonlocal screens, viewport, viewport_frame, forward_pending, generation
        if not deck.is_deck_list(image):
            raise ValueError('cultivation_hajime_deck_panel_changed')
        previous = counts.copy()
        page = read_strict_page(image, counts)
        conflicts.update(zone for zone, count in previous.items() if counts[zone] != count)
        visible_counts = {}
        for heading in page.get('headings', ()):
            zone, count = heading['zone'], heading['count']
            if visible_counts.setdefault(zone, count) != count:
                conflicts.add(zone)
        if page['total_cards'] is not None:
            totals.add(page['total_cards'])
        if forward_pending and _combat_deck_forward_view(viewport, page, deck.GEOMETRY['list']['row_pitch']):
            generation += 1
            if not conflicts and len(totals) == 1:
                record_progress('viewport', generation)
        viewport, viewport_frame, forward_pending = page, image, False
        reread_upgrades(image, page)
        page.update(finish_exam_deck([page], strict=True))
        page['pieces'] = {name: _cell_receipt(cells) for name, cells in parts(page).items() if name is not None}
        pages.append(page)
        if log is not None:
            screens += 1
            log(dict(event='hiro_combat_deck_page', screen=screens, total=page['total_cards'],
                     headings=page.get('headings', []), pieces=page.get('pieces', {}),
                     unlabelled=_cell_receipt(page.get('unlabelled_cards', ()))))
        return page

    def find_button(image):
        return _combat_deck_button(image, opening_seen, deck.find_deck_button)

    def click(x, y):
        image = panel_shot(viewport, forward=forward_pending) if closing and viewport is not None else raw_shoot()
        if closing:
            if not deck.is_deck_list(image):
                return None
            count = next(iter(totals)) if len(totals) == 1 else None
            target = _deck_close_point(image, total=count, proposed=(x, y))
            if target is None:
                raise ValueError('cultivation_hajime_deck_control_changed')
            x, y = target
        else:
            current = find_button(image) if opening_seen(image) and not deck.is_deck_list(image) else None
            if not _same_deck_button((x, y), current):
                raise ValueError('cultivation_hajime_deck_control_changed')
            x, y = current
        check_action_window()
        return rt.device.tap(x, y)

    def swipe(*gesture):
        nonlocal forward_pending, forward_swipe
        image = panel_shot(viewport, forward=forward_pending) if viewport is not None else raw_shoot()
        if not deck.is_deck_list(image):
            raise ValueError('cultivation_hajime_deck_panel_changed')
        forward = gesture[:4] == list_swipe
        if forward:
            gesture = (*scan_swipe, *gesture[4:])
        check_action_window()
        result = rt.device.swipe(*gesture)
        forward_pending = forward and viewport is not None and result is not False
        forward_swipe = (gesture, image) if forward_pending else None
        return result

    def close(*args, **kwargs):
        nonlocal closing
        closing = True
        return review._close(*args, **kwargs)

    with deck.readers(match=exam_deck_card_reader(match_stock_card, plan_type)), ops.capture_scope(None):
        result = review.review_deck(shoot=shoot, click=click, swipe=swipe, ocr_texts=_deck_texts,
                                    read_page=read_page, merge_pages=lambda scans: finish_exam_deck(scans, strict=True),
                                    find_button=find_button, close=close, max_screens=scan_limit, save_dir=capture_dir,
                                    sleep=sleep, clock=clock)
    page = result.get('page') or {}
    zones = page.get('zones') or {}
    result['zone_witness'] = {}
    if first_page_ready and not top_verified:
        result = {**result, 'deck': None, 'deck_size': None,
                  'problems': [*result['problems'], 'combat deck hand heading missing at the top']}
    if conflicts or len(totals) > 1:
        result = {**result, 'deck': None, 'deck_size': None,
                  'problems': [*result['problems'], 'combat deck counts changed between pages']}
    if grade_conflicts:
        result = {**result, 'deck': None, 'deck_size': None,
                  'problems': [*result['problems'], 'conflicting combat deck upgrade observations']}
    merged = page.get('merged') or {}
    uncertain = {part['zone'] for part in merged.get('unassigned', ())}
    printed = {row['zone']: row['count'] for read in pages for row in read.get('headings', ())}
    total = page.get('total_cards')
    if (result.get('opened') is True and result.get('closed') is True and top_verified
            and not conflicts and not grade_conflicts and None not in uncertain
            and type(total) is int and totals == {total}
            and all(read['total_cards'] == total for read in pages)
            and _OPENING_ZONES <= printed.keys() and sum(printed.values()) == total
            and printed == {name: zone['count'] for name, zone in zones.items()}):
        # An incomplete draw pile cannot stand in for a complete deck, but it
        # does not undo individually resolved sections with their own counts.
        result['zone_witness'] = {name: zone for name, zone in zones.items()
                                  if zone['complete'] and name not in uncertain}
    if log is not None:
        log(dict(event='hiro_combat_deck_review', opened=result.get('opened'), closed=result.get('closed'),
                 screens=screens, returned_to_top=recovered_top, top_verified=top_verified,
                 scan_pixels=scan_swipe[1] - scan_swipe[3], screen_limit=scan_limit,
                 totals=sorted(totals), missing_headings=sorted(_OPENING_ZONES - zones.keys()),
                 conflicting_zone_counts=sorted(conflicts), merged=merged,
                 witnessed_zones=sorted(result['zone_witness']),
                 conflicting_upgrades=grade_conflicts,
                 deck_size=result.get('deck_size'), problems=result.get('problems', [])))
    return result


@dataclass(frozen=True)
class _HandGrowthWitness:
    cells: tuple
    center: tuple
    target: tuple
    selected: tuple
    preview: tuple | None


def _review_combat_hand_growth(rt, plan_type, opening_seen, inspection):
    """Inspect one card in the visible hand section, then return to battle."""
    result = dict(opened=False, closed=False, hand_growth=None)
    if (not callable(opening_seen) or not isinstance(inspection, tuple) or len(inspection) != 4):
        return result
    wire, grade, expected_hand, read_value = inspection
    if (not isinstance(wire, str) or type(grade) is not int or grade < 0
            or not callable(read_value)):
        return result
    expected = None
    if isinstance(expected_hand, tuple) and all(isinstance(cid, str) and cid for cid in expected_hand):
        expected = Counter(expected_hand)
        if expected[wire] != 1:
            return result
        hand_count = len(expected_hand)
    elif type(expected_hand) is int and expected_hand > 0:
        hand_count = expected_hand
    else:
        return result
    sleep = active.sleep
    log = getattr(getattr(rt, 'raw_device', None), 'log', None)

    def shoot():
        return rt.screen.shot().img

    before = shoot()
    def battle_button(image):
        if not opening_seen(image) or deck.is_deck_list(image):
            return None
        return _combat_deck_button(image, opening_seen, deck.find_deck_button)

    point = battle_button(before)
    if point is None:
        return result
    button = battle_button(shoot())
    if not _same_deck_button(point, button):
        return result
    ops.dispatch(rt.device.tap, button)
    start = rt.clock()
    deadline = start + review.OPEN_TIMEOUT + review.LATE_WATCH
    retried = False
    while rt.clock() < deadline:
        sleep(.5)
        first = shoot()
        if deck.is_deck_list(first):
            break
        if not retried and review.RETAP_AFTER <= rt.clock() - start < review.OPEN_TIMEOUT:
            latest = battle_button(first)
            if _same_deck_button(button, latest):
                ops.dispatch(rt.device.tap, latest)
                retried = True
    else:
        return result
    result['opened'] = True
    total = None

    def inspect(frame):
        receipt = dict(total=None, headings=(), hand=(), cursors=(), title=None)
        if not deck.is_deck_list(frame):
            return None, receipt
        receipt['total'] = deck.read_deck_size(frame)
        receipt['title'] = _exam_deck_detail_form(frame)
        if type(receipt['total']) is not int or (total is not None and receipt['total'] != total):
            return None, receipt
        page = read_exam_deck_page(frame)
        receipt['headings'] = page['headings']
        zones = page['physical_zones']
        cells = tuple(sorted(zones.get('hand', {}).get('cards', ()), key=lambda cell: (cell['row'], cell['col'])))
        receipt['hand'] = tuple((cell['row'], cell['col'], cell['card_id'], cell.get('upgrade'), cell.get('rect'))
                                for cell in cells)
        marked = _exam_deck_cursor_cells(frame, {name: zone['cards'] for name, zone in zones.items()})
        receipt['cursors'] = marked
        if not page['headings'] or (heading := page['headings'][0])['zone'] != 'hand':
            return None, receipt
        if (receipt['total'] < hand_count or heading['count'] != hand_count or len(cells) != hand_count
                or sum(row['zone'] == 'hand' for row in page['headings']) != 1
                or len({(cell['row'], cell['col']) for cell in cells}) != hand_count):
            return None, receipt
        if any(not cell.get('rect') or not cell.get('center') for cell in cells):
            return None, receipt
        known = Counter(cell['card_id'] for cell in cells if cell['card_id'])
        if (expected is None and sum(known.values()) != hand_count) or (expected is not None and known - expected):
            return None, receipt
        target = [cell for cell in cells if cell['card_id'] == wire]
        if len(target) != 1 or target[0]['upgrade'] not in (None, grade):
            return None, receipt
        target, = target
        target_key = ('hand', target['row'], target['col'], wire)
        return _HandGrowthWitness(receipt['hand'], tuple(target['center']), target_key, marked, receipt['title']), receipt

    def same_hand(left, right):
        if left is None or right is None or left.target != right.target:
            return False
        for a, b in zip(left.cells, right.cells, strict=True):
            if (a[:2] != b[:2] or any(x is not None and y is not None and x != y for x, y in zip(a[2:4], b[2:4]))
                    or a[4][2:] != b[4][2:]
                    or any(abs(x - y) > _DECK_LAYOUT_JITTER for x, y in zip(a[4][:2], b[4][:2]))):
                return False
        return True

    def selected_target(witness):
        return (len(witness.selected) == 1 and witness.selected[0][:4] == witness.target
                and witness.preview == (wire, grade))

    def ready_to_select(frames, left, right):
        if left.selected != right.selected or len(right.selected) > 1:
            return False
        if right.selected:
            _, _, _, family, selected_grade = right.selected[0]
            if (not family or family == wire or right.preview is None or right.preview[0] != family
                    or selected_grade not in (None, right.preview[1])):
                return False
        elif left.preview is not None or right.preview is not None:
            return False
        return _exam_deck_new_selection(frames, wire)

    def report(stage, reason, frames, receipts):
        if log is None:
            return
        read = ocr.screen_texts
        for frame, receipt in zip(frames, receipts, strict=True):
            if 'upper_text' in receipt:
                continue
            receipt['upper_text'] = [(row.text[:120], row.rect.xywh, row.conf)
                                     for row in read(frame, (15, 95, 681, 320))[:16]]
            receipt['section_text'] = [(row.text[:120], row.rect.xywh, row.conf)
                                       for row in read(frame, (15, 380, 235, 570))[:12]]
        log(dict(event='hiro_combat_hand_growth_view', stage=stage, reason=reason, card_id=wire,
                 upgrade=grade, expected_count=hand_count, views=receipts))

    try:
        with deck.readers(match=exam_deck_card_reader(deck.match_grid_card, plan_type)):
            sleep(.6)
            first = shoot()
            sleep(.2)
            latest = shoot()
            old, old_log = inspect(first)
            current, current_log = inspect(latest)
            if old is None and current is not None:
                first, old, old_log = latest, current, current_log
                sleep(.2)
                latest = shoot()
                current, current_log = inspect(latest)
            frames = first, latest
            receipts = old_log, current_log
            if old_log['total'] != current_log['total'] or not same_hand(old, current):
                report('before', 'hand_unverified', frames, receipts)
                return result
            total = current_log['total']
            if selected_target(old) and selected_target(current):
                report('before', 'already_selected', frames, receipts)
            elif ready_to_select(frames, old, current):
                report('before', 'target_confirmed', frames, receipts)
                rt.device.tap(*current.center)
                sleep(.5)
                first = shoot()
                sleep(.2)
                second = shoot()
                frames = first, second
                observed = tuple(inspect(frame) for frame in frames)
                selected, receipts = zip(*observed, strict=True)
                if not all(same_hand(current, seen) and selected_target(seen) for seen in selected):
                    report('selected', 'selection_unverified', frames, receipts)
                    return result
            else:
                report('before', 'selection_unverified', frames, receipts)
                return result
            values = tuple(read_value(frame) for frame in frames)
            if (all(type(value) is int or (
                    type(value) is tuple and len(value) == 2 and all(type(amount) is int for amount in value)
                    and value[0] < 0 and value[1] == -value[0]) for value in values)
                    and values[0] == values[1]):
                result['hand_growth'] = values[0]
            report('selected', 'value_unverified' if result['hand_growth'] is None else 'read', frames, receipts)
    finally:
        back = _close_combat_list(shoot, rt.device.tap, total, sleep, rt.clock)
        if back is not None:
            deadline = rt.clock() + 4
            while rt.clock() < deadline:
                if opening_seen(back):
                    result['closed'] = True
                    break
                sleep(.25)
                back = shoot()
                if deck.is_deck_list(back):
                    break
        if not result['closed']:
            result['hand_growth'] = None
    return result


def exam_deck_card_reader(original, plan_type):
    from agent.card_selection.model import ModelIntegrityError
    from agent.live_decision.idol_road_formation import load_formation_thumbnail_matcher

    def matches(card, category):
        return ((plan_type is None or card.plan_type in (plan_type, 'ProducePlanType_Common'))
                and (category is None or card.category == category))

    def read(cell, *, category=None):
        try:
            card = original(cell)
        except ModuleNotFoundError as error:
            if error.name != 'faiss':
                raise
            # The GKH thumbnail matcher does not depend on Hiro's FAISS index.
            card = None
        if card is not None and matches(card, category):
            return card
        if card is None:
            # Compare visible colour and texture before falling back
            # to the coarse top-half thumbnail. Keep the same plan policy.
            art = deck.match_exam_cell(cell)
            if art is not None and (category is None or matches(art, category)):
                return art
        try:
            family = load_formation_thumbnail_matcher().identify_deck_family(cell)
        except (ImportError, OSError, ModelIntegrityError):
            return card
        if family is not None:
            alternative = card_vision.card_version(family, 0)
            # With no category evidence, a missing first match keeps the full
            # gallery available for special cards outside the current plan.
            if alternative is not None and ((card is None and category is None) or matches(alternative, category)):
                return alternative
        return card

    return read


def _exam_deck_headings(image, view):
    left, top, _, bottom = view
    headings = []
    for row in ocr.screen_texts(image, (left + 16, top - 15, 215, bottom - top + 15)):
        if match := _ZONE_LABEL.search(unicodedata.normalize('NFKC', row.text)):
            label = match[1].replace('捨礼', '捨札')
            headings.append((row.rect.y1, row.rect.y2, _ZONE_NAMES[label], int(match[2])))
    return sorted(headings)


def _heading_receipts(headings):
    return [dict(zone=zone, count=count, y=y) for y, _, zone, count in headings]


def _cell_receipt(cards):
    unread = []
    for card in cards:
        missing = [name for name, kind in (('card_id', str), ('upgrade', int), ('customized', bool))
                   if type(card.get(name)) is not kind]
        if missing:
            unread.append(dict(row=card.get('row'), column=card.get('col'), missing=missing))
    return dict(cells=len(cards), unread=unread)


def read_exam_deck_page(image, known_counts=None, *, verify_zones=False):
    left, top, right, bottom = deck.LIST_VIEW

    def read_rows(region):
        # The zoned reader replaces Hiro's read_deck_list. Keep its row
        # filtering too: a clipped tile in column 3 is not a new last row.
        return deck._left_filled_rows(deck.read_card_grid(image, region, 'list'))

    headings = _exam_deck_headings(image, deck.LIST_VIEW)
    observed = _heading_receipts(headings)
    # After scrolling, the preceding section's heading can be above the
    # viewport. Its cells stop at the next visible section heading.
    if headings and known_counts is not None:
        preceding = _PRECEDING_ZONE.get(headings[0][2])
        if preceding in known_counts:
            headings.insert(0, (top, top, preceding, known_counts[preceding]))
    zones = {}
    for i, (_, start, zone, count) in enumerate(headings):
        end = min(bottom, headings[i + 1][0]) if i + 1 < len(headings) else bottom
        start = max(top, start)
        if count and end - start >= deck.GEOMETRY['list']['cell'] - 8:
            cells = read_rows((left, start, right, end))
        else:
            cells = []
        zones[zone] = {'count': count, 'cards': cells}
        if known_counts is not None:
            known_counts[zone] = count
    page = finish_exam_deck([{'total_cards': deck.read_deck_size(image), 'zones': zones}],
                            verify_zones=verify_zones)
    page['headings'] = observed
    page['physical_zones'] = zones
    page['pieces'] = {name: _cell_receipt(part['cards']) for name, part in zones.items()}
    if not headings and known_counts:
        # A long zone can fill the whole viewport after its heading scrolls away.
        cells = read_rows(deck.LIST_VIEW)
        if len(getattr(image, 'shape', ())) == 3:
            sample = image[top:bottom, left + 70:right - 70]
            pale = (sample.min(axis=2) > 200) & (sample.max(axis=2) - sample.min(axis=2) < 25)
            panel_rows = pale.mean(axis=1) > .75
            for cell in cells:
                if rect := cell.get('rect'):
                    _, y, _, height = rect
                    if panel_rows[max(0, y - top):y + height - top].sum() >= height / 2:
                        # The detail panel covers most of this tile's art. Its
                        # remaining location can align rows, not certify a face.
                        cell['preview_occluded'] = True
        page['unlabelled_cards'] = cells
    return page


def _verify_merged_cells(screens, merged):
    """Keep all exact readings of each cell in Hiro's overlapping rows."""
    rows_seen = 0
    observations = {}
    conflicts = {}
    for cards, added in zip(screens, merged['new_rows'], strict=True):
        rows = {row: index for index, row in enumerate(sorted({card['row'] for card in cards}))}
        offset = rows_seen + added - len(rows)
        for card in cards:
            if card['card_id'] is None:
                continue
            key = offset + rows[card['row']], card['col']
            recorded = observations.setdefault(key, {})
            for field in ('card_id', 'upgrade', 'customized', 'customizations'):
                value = card.get(field)
                if value is not None and recorded.setdefault(field, value) != value:
                    conflicts[(key, field)] = dict(row=key[0], column=key[1], field=field)
            if card.get('offhand_grade_verified'):
                recorded['offhand_grade_verified'] = True
            if card.get('positive_upgrade_badge'):
                recorded['positive_upgrade_badge'] = True
            if card.get('upgrade_verified_by_detail_effects'):
                recorded['upgrade_verified_by_detail_effects'] = True
        rows_seen += added
    for key, recorded in observations.items():
        if (recorded.get('positive_upgrade_badge') and recorded.get('upgrade') == 0
                and not recorded.get('upgrade_verified_by_detail_effects')):
            conflicts[(key, 'upgrade')] = dict(row=key[0], column=key[1], field='upgrade')
    if conflicts:
        return list(conflicts.values())
    for card in merged['cards']:
        fields = observations.get((card['row'], card['col']), {})
        card.update({name: value for name, value in fields.items()
                     if name not in ('positive_upgrade_badge', 'upgrade_verified_by_detail_effects')})
    return []


def _exam_deck_viewport_rows(cards, pitch, *, partial=False):
    rows = {}
    for card in cards:
        center = card.get('center')
        if not center or len(center) != 2:
            return None
        row = rows.setdefault(card['row'], {})
        if card['col'] in row:
            return None
        row[card['col']] = card
    ordered = [rows[index] for index in sorted(rows)]
    if not ordered or any(not row.keys() <= {0, 1, 2, 3}
                          or (not partial or i not in (0, len(ordered) - 1)) and set(row) != set(range(len(row)))
                          for i, row in enumerate(ordered)):
        return None
    if any(abs(cell['center'][1] - row[min(row)]['center'][1]) > _DECK_LAYOUT_JITTER
           for row in ordered for cell in row.values()):
        return None
    if any(abs(b[min(b)]['center'][1] - a[min(a)]['center'][1] - pitch) > _DECK_LAYOUT_JITTER
           for a, b in zip(ordered, ordered[1:], strict=False)):
        return None
    return ordered


def _exam_deck_scroll_step(previous, current, previous_headings, current_headings, *,
                           partial=False, bracketed=False, allow_unread_overlap=False):
    previous_y = {(row['zone'], row['count']): row['y'] for row in previous_headings}
    heading_shifts = [previous_y[key] - row['y'] for row in current_headings
                      if (key := (row['zone'], row['count'])) in previous_y]
    candidates = []
    for advance in range(len(previous)):
        overlap = tuple(zip(previous[advance:], current, strict=False))
        if not partial and any(old.keys() != new.keys() for old, new in overlap):
            continue
        intersections = [old.keys() & new.keys() for old, new in overlap]
        if not all(intersections):
            continue
        pairs = [(old[col], new[col]) for (old, new), columns in zip(overlap, intersections, strict=True)
                 for col in columns]
        shifts = [a['center'][1] - b['center'][1] for a, b in pairs] + heading_shifts
        if (min(shifts) < -_DECK_LAYOUT_JITTER or max(shifts) - min(shifts) > _DECK_LAYOUT_JITTER
                or any(abs(a['center'][0] - b['center'][0]) > _DECK_LAYOUT_JITTER for a, b in pairs)):
            continue
        families = {a['card_id'] for a, b in pairs if a['card_id'] is not None and a['card_id'] == b['card_id']
                    and all(not card.get('preview_occluded') or card.get('identity_verified_by_detail') is True
                            for card in (a, b))
                    and (a['upgrade'] is None or b['upgrade'] is None or a['upgrade'] == b['upgrade'])}
        unread_overlap = (allow_unread_overlap and heading_shifts and len(overlap) == len(current)
                          and all(new.keys() <= old.keys() for old, new in overlap)
                          and all(card['card_id'] is None for row in current for card in row.values()))
        if len(families) >= 2 or families and heading_shifts or unread_overlap:
            candidates.append((advance, min(shifts), families))
    if len(candidates) != 1:
        return None
    advance, shift, families = candidates[0]
    if len(families) < (2 if bracketed else 3) and not heading_shifts:
        return None
    return advance, max(0, shift), families


def _exam_deck_place_viewports(name, screens, headings, count, pitch, *, roles=()):
    """Bind scroll observations to the section's printed first row and row count."""
    if len(screens) < 2:
        return None
    observed_counts = {}
    for page in headings:
        for row in page:
            if observed_counts.setdefault(row['zone'], row['count']) != row['count']:
                return None
    roles = roles or [None] * len(screens)
    views = [_exam_deck_viewport_rows(cards, pitch, partial=role is not None)
             for cards, role in zip(screens, roles, strict=True)]
    first = [row['y'] for row in headings[0] if row['zone'] == name and row['count'] == count]
    if (any(view is None for view in views) or len(first) != 1
            or not 0 < views[0][0][min(views[0][0])]['center'][1] - first[0] < pitch):
        return None
    starts, shifts, witnesses = [0], [], []
    for index in range(1, len(views)):
        adjacent = roles[index - 1:index + 1]
        step = _exam_deck_scroll_step(views[index - 1], views[index], headings[index - 1], headings[index],
                                      partial=any(adjacent), bracketed='bridge' in adjacent,
                                      allow_unread_overlap=roles[index] == 'inferred')
        if step is None:
            return None
        starts.append(starts[-1] + step[0])
        shifts.append(step[1])
        witnesses.append(step[2])
    for index, role in enumerate(roles):
        if role != 'bridge' or index and roles[index - 1] == 'bridge':
            continue
        end = next((i for i in range(index + 1, len(roles)) if roles[i] != 'bridge'), len(roles))
        if (index == 0 or end == len(roles) or len(witnesses[index - 1]) < 2 or len(witnesses[end - 1]) < 2
                or len(witnesses[index - 1] | witnesses[end - 1]) < 5):
            return None
    cells, new_rows = {}, []
    for screen, (start, rows) in enumerate(zip(starts, views, strict=True)):
        added = 0
        for row, columns in enumerate(rows, start):
            width = min(4, count - 4 * row)
            partial = roles[screen] is not None and row in (start, start + len(rows) - 1)
            if not columns.keys() <= set(range(width)) or len(columns) != width and not partial:
                return None
            added += not any((row, col) in cells for col in range(width))
            for col, card in columns.items():
                cells.setdefault((row, col), []).append((card, screen))
        new_rows.append(added)
    return cells, new_rows, shifts


def _exam_deck_merge_viewports(layout):
    cells, new_rows, shifts = layout
    cards, conflicts = [], []
    for (row, col), sightings in sorted(cells.items()):
        recognized = [(card, screen) for card, screen in sightings if card['card_id'] is not None
                      and (not card.get('preview_occluded') or card.get('identity_verified_by_detail') is True)]
        exact = {card['card_id'] for card, _ in recognized if card.get('identity_verified_by_detail') is True}
        if len(exact) == 1:
            # A thumbnail that failed to verify a form cannot veto a precise
            # title on the same physical tile. Two exact forms still conflict.
            recognized = [(card, screen) for card, screen in recognized
                          if card['card_id'] in exact or card['upgrade'] is not None
                          or card.get('customizations') is not None]
        sample, origin = (recognized or sightings)[0]
        merged = {field: sample.get(field) for field in ('name', 'dimmed')}
        for field in ('card_id', 'upgrade', 'customized', 'customizations'):
            values = [card[field] for card, _ in recognized if card.get(field) is not None]
            if values and all(value == values[0] for value in values):
                merged[field] = values[0]
            else:
                if field != 'customizations':
                    merged[field] = None
                if values:
                    conflicts.append(dict(row=row, column=col, field=field))
        if (merged['upgrade'] == 0 and any(card.get('positive_upgrade_badge') for card, _ in recognized)
                and not any(card.get('upgrade_verified_by_detail_effects') for card, _ in recognized)):
            conflicts.append(dict(row=row, column=col, field='upgrade'))
        if any(card.get('offhand_grade_verified') and card.get('upgrade') == merged['upgrade']
               for card, _ in recognized):
            merged['offhand_grade_verified'] = True
        cards.append(dict(merged, deck_index=len(cards), row=row, col=col, screen=origin))
    return dict(cards=cards, complete=True, new_rows=new_rows, scroll_shifts=shifts, problems=[]), conflicts


def finish_exam_deck(pages, *, strict=False, verify_zones=False):
    """A complete zone has the on-screen count and no unresolved cell."""
    total = next((page['total_cards'] for page in pages if page['total_cards'] is not None), None)
    conflicts = []
    zones, merged_zones, zone_headings, zone_roles = {}, {}, {}, {}
    last_zone = None
    unassigned, provisional = [], []
    provisional_zone = None
    pitch = deck.GEOMETRY['list']['row_pitch'] if strict else None
    for screen, page in enumerate(pages, 1):
        if verify_zones and page['total_cards'] not in (None, total):
            conflicts.append(dict(screen=screen, field='total_cards', expected=total, observed=page['total_cards']))
        headings = page.get('headings', ())
        parts = page.get('physical_zones', page['zones']) if strict else page['zones']
        inferred = _PRECEDING_ZONE.get(headings[0]['zone']) if headings else None
        if provisional and (parts or not page.get('unlabelled_cards')):
            name = provisional_zone
            group = zones[name]
            right = parts.get(name)
            if (headings and name in (headings[0]['zone'], inferred) and right and right['cards']
                    and page['total_cards'] == total and right['count'] == group['count']):
                bridge = [cells for _, cells, _ in provisional]
                bridge_headings = [rows for _, _, rows in provisional]
                roles = ['bridge'] * len(bridge)
                layout = _exam_deck_place_viewports(name, [*group['cards'], *bridge, right['cards']],
                                                    [*zone_headings[name], *bridge_headings, headings],
                                                    group['count'], pitch,
                                                    roles=[*zone_roles[name], *roles,
                                                           'inferred' if name == inferred else None])
                if layout is not None:
                    group['cards'].extend(bridge)
                    zone_headings[name].extend(bridge_headings)
                    zone_roles[name].extend(roles)
                    for entry, _, _ in provisional:
                        unassigned.remove(entry)
            provisional.clear()
            provisional_zone = None
        for name, part in parts.items():
            group = zones.setdefault(name, {'count': part['count'], 'cards': []})
            if verify_zones and part['count'] != group['count']:
                conflicts.append(dict(screen=screen, zone=name, field='count',
                                      expected=group['count'], observed=part['count']))
            if group['count'] == part['count'] and part['cards']:
                group['cards'].append(part['cards'])
                zone_headings.setdefault(name, []).append(headings)
                zone_roles.setdefault(name, []).append('inferred' if name == inferred else None)
            last_zone = name
        cells = page.get('unlabelled_cards')
        if cells and last_zone is not None:
            group = zones[last_zone]
            screens = group['cards']
            # Attribute only rows that overlap the previous zone in Hiro's
            # grid matcher and fit the count printed on that zone's heading.
            joined = deck.merge_dialog_screens([*screens, cells])
            fits = screens and joined['complete'] and len(joined['cards']) <= group['count']
            if strict and screens and not fits:
                fits = _exam_deck_place_viewports(last_zone, [*screens, cells],
                                                  [*zone_headings[last_zone], headings], group['count'],
                                                  pitch, roles=[*zone_roles[last_zone], None]) is not None
            if fits:
                screens.append(cells)
                zone_headings[last_zone].append(headings)
                zone_roles[last_zone].append(None)
            else:
                issue = dict(screen=screen, zone=last_zone, problems=joined['problems'],
                             count=group['count'], joined=len(joined['cards']))
                unassigned.append(issue)
                if strict and screens and type(total) is int and page['total_cards'] == total:
                    provisional_zone = last_zone
                    provisional.append((issue, cells, headings))
                last_zone = None
        elif cells:
            issue = dict(screen=screen, zone=None)
            unassigned.append(issue)
            if provisional and page['total_cards'] == total:
                provisional.append((issue, cells, headings))
            else:
                provisional.clear()
                provisional_zone = None
    for name, group in zones.items():
        count = group['count']
        screens = group['cards']
        full = [cards for cards in screens if len(cards) == count]
        if full and not strict:
            # An overlapping tail can refute a full view. A fragment with
            # no readable card has no anchor to contradict that view.
            if verify_zones:
                screens = [view for view in screens if any(c.get('card_id') for c in view)] or full
            else:
                screens = full
        merged = deck.merge_dialog_screens(screens, expected=count)
        if verify_zones and len(screens) > 1 and merged['complete'] and len(merged['cards']) == count:
            conflicts.extend(dict(zone=name, **c) for c in _verify_merged_cells(screens, merged))
        cell_conflicts = _verify_merged_cells(screens, merged) if strict else []
        roles = zone_roles.get(name, ())
        bracketed = 'bridge' in roles
        if strict and (bracketed or not merged['complete'] or len(merged['cards']) != count or cell_conflicts
                       or _cell_receipt(merged['cards'])['unread']):
            layout = _exam_deck_place_viewports(name, screens, zone_headings.get(name, ()), count, pitch, roles=roles)
            if layout is not None and len(layout[0]) == count:
                merged, cell_conflicts = _exam_deck_merge_viewports(layout)
            elif bracketed:
                merged['complete'] = False
                merged['problems'].append('combat deck bridge placement unverified')
        cards = merged['cards']
        group['cards'] = cards
        receipt = _cell_receipt(cards)
        # The first view can have every title but no customization reading.
        # Let the usual scroll fill the missing badge before reporting a deck.
        unread = receipt['unread'] if strict or verify_zones else merged['unknown']
        group['aligned'] = merged['complete'] and len(cards) == count and not cell_conflicts
        group['complete'] = group['aligned'] and not unread
        merged_zones[name] = dict(count=count, **receipt, complete=group['complete'],
                                  new_rows=merged['new_rows'], problems=merged['problems'])
        if 'scroll_shifts' in merged:
            merged_zones[name]['scroll_shifts'] = merged['scroll_shifts']
        if cell_conflicts:
            merged_zones[name]['conflicting_cells'] = cell_conflicts
    complete = (total is not None and _OPENING_ZONES <= zones.keys()
                and sum(zone['count'] for zone in zones.values()) == total
                and all(zone['complete'] for zone in zones.values()) and not (strict and unassigned))
    return {'total_cards': total, 'zones': zones, 'deck_size': total if complete else None,
            'deck': [card for zone in zones.values() for card in zone['cards']] if complete else None,
            'merged': {'zones': merged_zones, 'unassigned': unassigned,
                       **({'conflicts': conflicts} if conflicts else {}),
                       'zone_count_sum': sum(zone['count'] for zone in zones.values())},
            'problems': [f'{name}: {len(zone["cards"])}/{zone["count"]}'
                         for name, zone in zones.items() if not zone['complete']]
                        + (['unassigned combat deck page'] if strict and unassigned else [])}
