"""Resolve a visible card's form and customization from its observed detail.

The caller owns selection and dismissal. These readers never click, advance a
turn or infer a new instance from a lone upgrade marker.
"""

import re
import math
import unicodedata
from functools import lru_cache
from itertools import product
from dataclasses import dataclass

from agent.production.vision import ocr, deck
from agent.production.vision import cards as card_vision
from agent.utils.effect_text import normalize_score_effect_text


def grid_upgrade_is_ambiguous(card):
    """A positive grid badge cannot distinguish the master's enhanced forms."""
    if card.get('upgrade') != 1 or not card.get('card_id'):
        return False
    return any(card_vision.card_version(card['card_id'], grade) is not None for grade in (2, 3))


def thumbnail_upgrade(frames, card, plan_type):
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


def detail_form(frame):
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


def detail_upgrade(frames, card_id):
    if len(frames) < 2:
        return None
    forms = [detail_form(frame) for frame in frames]
    if len(set(forms)) == 1 and forms[0] is not None and forms[0][0] == card_id:
        return forms[0][1]
    return None


def cursor_cells(frame, zones):
    import cv2

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return tuple((name, cell['row'], cell['col'], cell['card_id'], cell.get('upgrade'))
                 for name, cards in zones.items() for cell in cards if cell.get('rect')
                 and deck._cursor_px(hsv, cell['rect']) >= deck.CURSOR_MIN_PX_118 * (cell['rect'][2] / 118) ** 2)


def detail_customizations(runtime, frames, card_id, grade):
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
            complete_body = complete_body(frame, ordered)
            if complete_body:
                complete_body, widened_first = complete_body
                first_lines = (*first_lines, *widened_first)
            coverage.append((count, complete_body))
        groups.append(customizations_from_detail(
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


def complete_body(frame, rows):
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


def customizations_from_detail(card_id, grade, body, *, corroborated=None, first_lines=(),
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


def grade_from_effects(runtime, frames, card_id):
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


def read_positive_detail(frame, card_id, *, evidence=None):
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


def offhand_grade(frames, card_id, grade):
    """Verify a disputed form independently of its grid badge."""
    from agent.live_decision.inventory import INVENTORY_DETAIL_TITLE_ROI

    if len(frames) != 2 or grade is None:
        return None
    positive = tuple(read_positive_detail(frame, card_id) for frame in frames)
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


def new_selection(frames, card_id):
    forms = [detail_form(frame) for frame in frames]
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
