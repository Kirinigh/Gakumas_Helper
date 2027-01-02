"""Single-frame exam hand recognition. No controller, tracker or input dependencies."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .numbers import parse_cost
from ..upgrade import compact_ocr_text

HALF_WIDTH = 96


def retained_idle_hand(prior, current):
    """All previously held cards are still visible, with their multiplicities.

    A delayed deal can relocate a retained card while HUD counters settle.
    This only selects the ordinary observer. The rules must still bind the
    physical instances, grades, customizations and any newly visible cards.
    """
    return (prior.turns == current.turns and prior.attribute == current.attribute
            and sorted(prior.drinks) == sorted(current.drinks)
            and Counter(prior.hand) <= Counter(current.hand))


def _play_effect(wire, grade):
    from agent.production import master
    from agent.production.state.catalog import CatalogUnavailable

    try:
        card = master.card(wire, grade or 0)
        return (card, card.effect_display_text) if card else (None, None)
    except CatalogUnavailable:
        return None, None


def play_observable(wire, grade):
    """Hiro D34: unchanged HP and genki say nothing about a zero-effect card."""
    card, text = _play_effect(wire, grade)
    if card is None:
        return True
    cost = card.cost_value and (card.cost_type or '').rsplit('_', 1)[-1] not in ('', 'Unknown')
    effects = (card.produce_descriptions or '') + text
    return bool(card.stamina or card.force_stamina or cost or '元気' in effects or '体力' in effects)


def redraw_excluded(hand, slot):
    """Hiro 6e381a58 _play_not_taken: a redraw can hide a play at the right edge."""
    if not 0 <= slot < len(hand):
        return False
    wire, grade = hand[slot]
    if not wire:
        return False
    if any(other and other != wire for other, _ in hand[slot + 1:]):
        return True
    _, text = _play_effect(wire, grade)
    return text is not None and '手札' not in text and '引く' not in text


def untaken_hand(before, after, slot):
    return (len(before) == len(after)
            and all(a == b and (x is None or y is None or x == y) for (a, x), (b, y) in zip(before, after))
            and redraw_excluded(before, slot))


def changed_under_hand(before, after):
    """The prior effect can update the HUD after the next first tap."""
    return ((before.turns, before.attribute, before.hand, before.drinks) ==
            (after.turns, after.attribute, after.hand, after.drinks)
            and (before.stamina, before.genki, before.score) != (after.stamina, after.genki, after.score))


def same_skip_turn(before, after):
    """Hiro Frame.signature excludes rolling scores and late buff icons."""
    return (before.turns, before.attribute, before.stamina, before.genki, before.hand, before.playable, before.drinks) == (
        after.turns, after.attribute, after.stamina, after.genki, after.hand, after.playable, after.drinks)


def hand_or_empty(host, frame):
    if any(card is not None for card in frame.cards):
        return True
    # No letters in an animation do not establish an empty hand.
    if frame.empty_hand is None:
        result = host.context.run_recognition('ProduceRecognitionNoCards', frame.img)
        frame.empty_hand = bool(getattr(result, 'hit', False))
    return frame.empty_hand


def observed_card_slot(expected, observed, slot):
    """Hiro's slot preference, unique visible form and original-slot exclusion."""
    if len(expected) != len(observed) or not 0 <= slot < len(expected):
        return None
    target = expected[slot]
    # A blank neighbour is not a different hand. A visible new form or
    # an excess copy still needs a new decision.
    if not target or Counter(x for x in observed if x is not None) - Counter(expected):
        return None
    if observed[slot] == target:
        return slot
    if expected.count(target) != 1:
        return None
    if observed.count(target) == 1:
        return observed.index(target)
    if observed[slot] is None and all(a is not None and a == observed[i]
                                     for i, a in enumerate(expected) if i != slot):
        return slot
    return None


def hand_changed(before, current):
    """Use only actual conflicting cards, never turn a blank neighbour into progress."""
    return (len(before) != len(current)
            or any(a is not None and b is not None and a != b for a, b in zip(before, current)))


def faces(hand):
    """An upgrade or a change in playability is not the removal of a card."""
    return tuple(name.rstrip('+＋') if name else None for name, _ in hand)


def replacement_visible(old, new):
    incoming = Counter(filter(None, new)) - Counter(filter(None, old))
    if not old:
        return bool(incoming)
    return any(left and right and left != right and right in incoming for left, right in zip(old, new))


def new_hand_visible(before, current):
    """A changed row with a new face or copy, ignoring availability and upgrade suffixes."""
    return replacement_visible(faces(before), faces(current))


def superseded_row(old, new):
    """Use a positive append or a replaced row, never a blank neighbour or a permutation."""
    if len(new) > len(old):
        return any(new[len(old):])
    if not old or len(old) != len(new) or not all(old):
        return False
    visible = [value for value in new if value]
    return len(visible) >= min(2, len(old)) and set(old).isdisjoint(visible)


def screen_superseded(before, current):
    if before is current or not (hasattr(before, 'signature') and hasattr(current, 'signature')):
        return False
    return (dealt_on_extension(before, current)
            or superseded_row(faces(before.signature[3]), faces(current.signature[3])))


def resources_changed(prior, actual):
    # A masked digit, the rolling score and the playability tint are not evidence of payment.
    return any(a is not None and b is not None and a != b for a, b in zip(prior[1:3], actual[1:3]))


def _draw_text(source):
    from agent.production.brain.cards import parse_tags

    text = getattr(source, 'text', '') or ''
    if not text or any(term in text for term in ('の場合', 'ターン後', 'ターン開始時', '以降', '使用時')):
        return 0, False
    tags = getattr(source, 'tags', None) or parse_tags('', text)
    return tags.draws, '入れ替え' in text


def art_draw_hint(name):
    """If only the art is readable, use effects shared by every form. Never infer an instance."""
    from agent.production import master
    from agent.production.brain.cards import card_view
    from agent.production.state.catalog import CatalogUnavailable

    if not name:
        return 0, False
    try:
        variants = [_draw_text(card_view(0, row, available=True)) for row in master.cards()
                    if row.name.rstrip('+＋') == name]
    except CatalogUnavailable:
        return 0, False
    if not variants:
        return 0, False
    return min(count for count, _ in variants), all(exchange for _, exchange in variants)


def draw_hint(state, token, hand=()):
    """Read only the already bound slot. Optional or delayed effects do not require a draw."""
    if token == 'skip':
        return 0, False
    group, number = token.split(':')
    rows = getattr(state, 'hand' if group == 'play' else 'drinks', ())
    source = next((card for card in rows if card.slot == int(number)), None)
    if group == 'play' and not getattr(source, 'text', None) and int(number) < len(hand):
        return art_draw_hint(faces(hand)[int(number)])
    return _draw_text(source)


def arriving_hand(prior, actual, played, draws, exchange):
    """A bounded animation hint. An unrelated new hand is always passed to reconciliation."""
    if not (draws or exchange) or prior[0] != actual[0]:
        return False
    kept, new = faces(prior[3]), faces(actual[3])
    if played is not None:
        kept = kept[:played] + kept[played + 1:]
    if any(a and b and a != b for a, b in zip(kept, new)):
        return False
    return len(new) < min(5, len(kept) + draws) or (exchange and len(new) <= len(kept))


def dealt_on_extension(before, current):
    dial = getattr(before, 'turn_dial', None)
    if dial is None or getattr(current, 'turn_dial', None) != dial - 1:
        return False
    prior, actual = before.signature, current.signature
    if prior[4] != actual[4]:
        return False
    old, new = faces(prior[3]), faces(actual[3])
    # An entire hand may recur in another order. The order alone is not evidence.
    return replacement_visible(old, new) or (
        old != new and all(old) and Counter(old) == Counter(new) and resources_changed(prior, actual))


def visible_play(prior, actual, slot, *, confirmed, exchange=False, draws=0):
    """Use the physical survivors first. A redraw can cancel the net loss of a title."""
    old, new = faces(prior[3]), faces(actual[3])
    target = old[slot]
    kept = old[:slot] + old[slot + 1:]
    if not target:
        return confirmed and new == kept
    if not all(old) or not all(new):
        return False
    missing = Counter(old) - Counter(new)
    if missing == {target: 1}:
        return True
    if not confirmed or prior[4] != actual[4] or old == new:
        return False
    cost = resources_changed(prior, actual)
    if new[:len(kept)] == kept and target in new[len(kept):]:
        return bool(draws or cost or len(new) > len(old))
    # Whole-row exchange, e.g. a paid play followed by a completely new hand.
    return replacement_visible(old, new) and (exchange or (cost and missing[target] and sum(missing.values()) > 1))


def badge_layout(observed, detected, *, ready, same_box, preview=None):
    """Bind measured A/M/T badges to physical cards, ignoring only supported fragments."""
    slots = sorted(observed, key=lambda slot: slot.letter.center.x)
    if not 1 <= len(slots) <= 5:
        return None
    centers = [slot.letter.center.x for slot in slots]
    gaps = [right - left for left, right in zip(centers, centers[1:])]
    tops = [slot.letter.y1 for slot in slots]
    if preview is not None:
        # Keep the real Y of the selected thumbnail. The remaining cards
        # must still agree on the same baseline as a settled hand.
        if len(tops) < 2 or preview not in range(len(tops)):
            return None
        tops_for_row = tops[:preview] + tops[preview + 1:]
    else:
        tops_for_row = tops
    if (gaps and (min(gaps) < 100 or max(gaps) > 225 or max(gaps) - min(gaps) > 12)
            or max(tops_for_row) - min(tops_for_row) > 8):
        return None
    boxes = tuple((x - HALF_WIDTH, y - 200, 2 * HALF_WIDTH, 248)
                  for x, y in zip(centers, tops, strict=True))
    if not ready(boxes) or boxes[0][0] < 0 or boxes[-1][0] + boxes[-1][2] > 720:
        return None

    # The two edges must still agree with Maa. The badge proves a missing
    # interior slot on this very image, irrespective of the card's name.
    matched = {}
    fragments = []
    for candidate in detected:
        x, y, _, _ = candidate
        options = [i for i, (left, top, _, _) in enumerate(boxes) if abs(x - left) <= 26 and abs(y - top) <= 24]
        if not options:
            fragments.append(candidate)
        elif len(options) != 1 or options[0] in matched:
            return None
        else:
            matched[options[0]] = candidate
    if 0 not in matched or len(boxes) - 1 not in matched:
        return None
    # A narrow detection can be an extra piece of a card that already has a
    # complete physical slot. Do not let the fragment become an extra slot.
    if any(box[2] >= 135 or not any(abs(box[1] - boxes[i][1]) <= 24
               and same_box(box, boxes[i]) for i in matched) for box in fragments):
        return None
    return boxes, matched, [slot.available for slot in slots]


def hand_title_region(box, visible_right):
    """Return the visible nameplate and its centre for clipped suffix detection."""
    x, y, width, height = box
    if width == height:
        return (0, 0, 0, 0), None
    right = min(visible_right, x + width - 4) if visible_right is not None else x + width - 4
    center = width // 2 - 4 if right < x + width - 4 else None
    return (x + 4, y + height - 36, right - x - 4, 36), center


def measured_suffix_count(crop, reported):
    """Remove a full-size, multi-stroke letter counted immediately before real pluses."""
    if not reported or reported < 2 or not isinstance(crop, np.ndarray) or crop.shape[1] < 170:
        return reported
    from ..opening_support import _cross, _components

    # At the 720-pixel exam scale, normal '+' markers are 7–13 px. An
    # enlarged or partially covered title cannot establish a correction.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ink = cv2.inRange(hsv, (0, 0, 0), (180, 65, 95)) | cv2.inRange(hsv, (85, 100, 100), (112, 255, 255))
    components = sorted((r for r in _components(ink, (0, 0)) if r['area'] >= 3),
                        key=lambda r: r['box'][0])
    if len(components) < reported:
        return reported
    leading, *marks = components[-reported:]
    x, y, width, height = leading['box']
    if not (14 <= width <= 22 and 14 <= height <= 22 and 0 < y < y + height < ink.shape[0]):
        return reported
    # A single large cross still has only one horizontal bar. A full title
    # character can have several wide strokes separated by narrow columns.
    wide = np.count_nonzero(ink[y:y + height, x:x + width], axis=1) >= .65 * width
    if np.count_nonzero(wide[1:] & ~wide[:-1]) + int(wide[0]) < 2:
        return reported
    end = x + width
    for mark in marks:
        left, top, w, h = mark['box']
        if not 0 < left - end <= 5 or abs(top + h / 2 - y - height / 2) > 3:
            return reported
        if left + w >= ink.shape[1] or not 0 < top < top + h < ink.shape[0]:
            return None  # A letter was counted, but the rest of the suffix is cut.
        if not _cross(mark, 7, 13):
            return reported
        end = left + w
    return reported - 1


def select_markers(image, result, confirm_crop):
    """Return measured SELECT positions and presence separately, including opaque hits."""
    if not getattr(result, 'hit', False):
        return (), False
    rows = getattr(result, 'filtered_results', ()) or ()
    markers = []
    for row in rows:
        label = ''.join((row.text or '').split()).upper()
        if label.startswith('SELEC') and len(label) <= 10:
            markers.append(tuple(row.box))
            continue
        if (not isinstance(image, np.ndarray) or not label.endswith('SELECT')
                or row.box[2] < 105):
            continue
        x, top, width, height = map(int, row.box)
        y = top + height // 2
        if not 1080 < y < 1140:
            continue
        right = x + width
        left, right = max(0, right - 94), min(image.shape[1], right + 5)
        crop = image[y - 10:y + 25, left:right]
        if not crop.size:
            continue
        orange = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (14, 130, 178), (30, 255, 255))
        if cv2.countNonZero(orange) > 200:
            roi = (left, y - 10, right - left, 35)
            if confirm_crop(roi):
                markers.append(roi)
    return tuple(markers), bool(markers) or not rows


def _covered_title(image, box, right, key, titles, family):
    """A clipped exact name can be missing further pluses. Keep raw OCR and colour evidence separate."""
    left, top, width, height = box
    if (not isinstance(image, np.ndarray) or image.shape != (1280, 720, 3)
            or (width, height) != (2 * HALF_WIDTH, 248) or not 880 <= top <= 888
            or not 0 <= left < left + HALF_WIDTH < right <= image.shape[1]
            or len(titles.get(key, ())) != 1):
        return key

    try:
        from agent.production.vision import hif
    except (ImportError, FileNotFoundError):
        return key
    # Same badge origin as Hiro's _name_crop. Stop at the measured next face.
    name = key.rstrip('+')
    crop = image[top + 214:top + 244, left + 1:right]
    grade = hif.plus_by_layout(crop, name, center_x=HALF_WIDTH - 1)
    if grade is None or grade <= len(key) - len(name):
        return key
    full = name + '+' * grade
    matches = titles.get(full, ())
    if len(matches) == 1 and family(next(iter(matches))) == family(next(iter(titles[key]))):
        return full
    return key


def bind_titles(boxes, rows, titles, *, normalize, family, tracked_forms, recrop, image=None):
    """Resolve complete titles first. Request OCR only for clipped or joined cells."""
    identified = {}
    explicit_upgrades = set()
    prefixes = {}
    unresolved = {}
    tracked = None

    def unique_tracked(forms):
        nonlocal tracked
        if len({family(cid) for cid in forms}) != 1:
            return set()
        if tracked is None:
            tracked = set(tracked_forms())
        known = forms & tracked
        return known if len(known) == 1 else set()

    for slot, (left, top, width, height) in enumerate(boxes):
        right = min(left + width, boxes[slot + 1][0]) if slot + 1 < len(boxes) else left + width
        clipped = right < left + width - 4
        matches = set()
        marked = set()
        edge_prefixes = set()
        merged = False
        for row in rows:
            x, y, w, h = row.box
            if row.score < .90 or not top + height - 40 <= y + h / 2 <= top + height:
                continue
            if left <= x < x + w <= right:
                key = normalize(row.text or '')
                at_edge = clipped and row.score >= .95 and right - (x + w) <= 8
                if at_edge:
                    key = _covered_title(image, boxes[slot], right, key, titles, family)
                prefix = at_edge and len(key) >= 4
                if prefix and not key.endswith('+'):
                    edge_prefixes.add(key)
                exact = titles.get(key)
                if exact:
                    matches.update(exact)
                    if key.endswith('+'):
                        marked.update(exact)
                elif prefix:
                    # Hiro uses a prefix when the following card covers the end of the title.
                    forms = {cid for title, cids in titles.items() if title.startswith(key) for cid in cids}
                    matches.update(unique_tracked(forms))
            elif x < left < x + w or x < right < x + w:
                merged = True
        if len(matches) == 1:
            identified[slot], = matches
            if identified[slot] in marked:
                explicit_upgrades.add(slot)
        elif not matches and (clipped or merged):
            unresolved[slot] = clipped
        if len(edge_prefixes) == 1:
            prefixes[slot], = edge_prefixes

    if unresolved:
        reads = recrop(unresolved)
        for slot, clipped in unresolved.items():
            local = reads.get(slot, ())
            if len(local) != 1 or not local[0].score >= .90:
                continue
            key = normalize(local[0].text or '')
            if clipped and local[0].score >= .95:
                key = _covered_title(image, boxes[slot], boxes[slot + 1][0], key, titles, family)
            matches = titles.get(key, set())
            if clipped and local[0].score >= .95 and len(key) >= 4 and not key.endswith('+'):
                if slot not in prefixes or prefixes[slot] == key:
                    prefixes[slot] = key
                else:
                    del prefixes[slot]
            if clipped and not key.endswith('+') and (matches or (local[0].score >= .95 and len(key) >= 4)):
                # An unmarked crop can end before a longer name or its upgrade suffix.
                forms = {cid for title, cids in titles.items() if title.startswith(key) for cid in cids}
                if forms != matches:
                    matches = unique_tracked(forms)
            if len(matches) == 1:
                identified[slot], = matches
                if key.endswith('+'):
                    explicit_upgrades.add(slot)
    return identified, frozenset(explicit_upgrades), prefixes


def clipped_matches(titles, known, *, cards, normalize, fold, constrained):
    """Use the longest visible prefix in the given set without breaking ties by order."""
    names = {cid: normalize(cards[cid].name) for cid in known if cid in cards}
    marked = {cid for cid, name in names.items() if name.endswith('+') and name in titles}
    if marked:
        return marked
    if not constrained:
        names = {cid: name.rstrip('+') for cid, name in names.items()}
    found_cards = set()
    for title in titles:
        # Hiro's clipped-name fallback trims up to two misread trailing glyphs.
        for end in range(len(title), max(3, len(title) - 2) - 1, -1):
            prefix = fold(title[:end])
            matches = {cid for cid, name in names.items() if fold(name).startswith(prefix)}
            if matches:
                found_cards.update(matches)
                break
        found_cards.update(cid for cid, name in names.items() if name == title)
    return found_cards


def estimate_covered_forms(hand, unknown, *, catalog, counts, deck_ids, previous, turns):
    """Only estimate a grade for a measured family. Leave the live inventory untouched."""
    wire = {cid: key for key, forms in catalog.items() for cid in forms}
    held = Counter(wire[cid] for cid in hand if cid in wire)
    pool = (counts if counts is not None else Counter(wire[cid] for cid in deck_ids if cid in wire)) - held
    families = tuple(unknown.get(slot) or wire.get(cid, (None, 0))[0] for slot, cid in enumerate(hand))
    stable = (previous is not None and previous.turns == turns and
              tuple(wire.get(cid, (None, 0))[0] for cid in previous.hand) == families)
    estimates = set()
    resolved = list(hand)
    for slot, identifier in unknown.items():
        preferred = wire.get(previous.hand[slot], (identifier, 0)) if stable else (identifier, 0)
        # Exact grade first, then the closest lower grade, finally the smallest higher one.
        # The observed artwork already fixes the family. Never use a different family.
        grade = preferred[1]
        key = min((pair for pair, count in pool.items() if count > 0 and pair[0] == identifier),
                  key=lambda pair: (pair[1] > grade, abs(pair[1] - grade)), default=None)
        forms = catalog.get(key or (identifier, 0), ())
        if len(forms) == 1:
            resolved[slot] = forms[0]
            estimates.add(slot)
            if key is not None:
                pool[key] -= 1
    return tuple(resolved), frozenset(estimates)


@dataclass(frozen=True)
class HandEvidence:
    """Optical evidence, never a permanent inventory change or a payment receipt."""

    slot: int
    box: tuple
    candidate: str | None
    title: str | None
    resolved: str | None
    estimated: bool
    clipped: bool
    title_texts: tuple[str, ...]
    suffix_colors: tuple[str, ...]
    cost_roi: tuple | None
    cost_texts: tuple[str, ...]
    digit_cost: int | None
    displayed_cost: int | None

    @property
    def disagreement(self):
        return self.title is not None and self.candidate is not None and self.title != self.candidate

    @property
    def visible_upgrades(self):
        """Black (permanent), blue (temporary) glyph counts, never an effect receipt."""
        if self.estimated or self.title is None or len(self.title_texts) != 1:
            return None
        text = compact_ocr_text(self.title_texts[0]).strip('[]')
        count = len(text) - len(text.rstrip('+'))
        if count != len(self.suffix_colors) or not count and self.clipped:
            return None
        return self.suffix_colors.count('black'), self.suffix_colors.count('blue')


def _suffix_colors(image, title):
    """Measure visible black and blue crosses, independently of the OCR grade."""
    if not isinstance(image, np.ndarray) or image.shape != (1280, 720, 3):
        return ()
    from ..opening_support import _cross, _components

    x, y, w, h = title.box
    crop = image[y:y + h, x:x + w]
    if not crop.size:
        return ()
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    crosses = []
    for color, lower, upper in (('blue', (85, 100, 100), (112, 255, 255)),
                                ('black', (0, 0, 0), (180, 65, 95))):
        mask = cv2.inRange(hsv, lower, upper)
        for row in _components(mask, (0, 0)):
            if _cross(row, 7, 13):
                left, top, width, height = row['box']
                # A kanji immediately before a suffix can contain an inner
                # cross. A long vertical outer stroke belongs to the glyph.
                edges = mask[top:top + height, [left, left + width - 1]]
                if np.count_nonzero(edges, axis=0).max() > height / 2:
                    continue
                crosses.append((left, left + width, color))
    # Only count a contiguous suffix at the right end. An isolated cross in
    # the body of a title (e.g. a katakana glyph) is not an upgrade.
    colors = []
    right = w
    for left, end, color in sorted(crosses, reverse=True):
        if abs(right - end) > 4:
            break
        colors.append(color)
        right = left
    return tuple(reversed(colors))


def face_evidence(image, slot, box, *, candidate, title, resolved, estimated, rows, right):
    """Reuse the existing strip. A clipped heart or an unreadable charge stays unknown."""
    left, top, width, height = box
    boundary = min(left + width, right) if right is not None else left + width
    text_rows = []
    costs = []
    for row in rows:
        x, y, w, h = row.box
        if not (left <= x < x + w <= boundary and row.score >= .90):
            continue
        if top + height - 40 <= y + h / 2 <= top + height:
            text_rows.append(row)
        # Same face region as Task250SelectedEffectiveCost. Never use a HUD
        # delta, a projected payment, or an adjacent card's printed number.
        elif (boundary >= left + 190 and left + 140 <= x and x + w <= left + 190
              and top + 174 <= y and y + h <= top + 219 and row.score >= .95):
            costs.append(row.text)
    colors = _suffix_colors(image, text_rows[0]) if len(text_rows) == 1 else ()
    amount = compact_ocr_text(costs[0]) if len(costs) == 1 and costs[0] else ''
    cost = parse_cost(amount)
    if cost is not None and cost >= 0 and amount != '0':
        cost = None  # A positive digit may have lost its sign, and "-0" is not a proven zero.
    # Read only the complete, visible heart of a settled hand. An overlap,
    # raised card or square thumbnail has different geometry. This local
    # digit reader cannot request OCR, advance the screen or change a policy.
    roi = None
    digit_cost = None
    if (isinstance(image, np.ndarray) and image.shape == (1280, 720, 3)
            and width == 2 * HALF_WIDTH and height == 248 and 880 <= top <= 888
            and left >= 0 and left + width <= image.shape[1] and boundary >= left + width - 4):
        from ..idol_road_digits import read_cost_digits

        roi = (int(left + HALF_WIDTH + 47), int(top + 200 - 21), 44, 32)
        digit_cost = read_cost_digits(image, roi)
        if not costs:
            cost = digit_cost
        elif digit_cost is not None and digit_cost != cost:
            cost = None
    return HandEvidence(slot, tuple(map(int, box)), candidate, title, resolved, estimated,
                        boundary < left + width - 4, tuple(row.text or '' for row in text_rows), colors,
                        roi, tuple(costs), digit_cost, cost)


class HandFrame:
    """A single capture. Only cache optical results, never deck-dependent choices."""

    def __init__(self, image, sequence):
        self.image = image
        self.sequence = sequence
        self.strip = None
        self.strip_read = False
        self.rows = ()
        self.boxes = ()
        self.crops = None
        self.supplements = {}
        self.reads = {}

    def set_layout(self, boxes, rows=None):
        boxes = tuple(map(tuple, boxes))
        if boxes != self.boxes:
            self.reads.clear()
            self.crops = None
            self.rows = ()
        self.boxes = boxes
        if rows is not None:
            self.rows = rows

    def record(self, slot, box, candidate, title, resolved, *, estimated=False):
        observed = tuple(box), candidate, title, resolved, estimated
        if self.reads.get(slot) == observed:
            return False
        self.reads[slot] = observed
        return True

    def reconcile(self, boxes, hand, estimated):
        """Keep the first optical candidates when an overlap reread resolves the slot."""
        for slot, (box, candidate, title, _, _) in self.reads.items():
            if slot < len(boxes) and box == tuple(boxes[slot]):
                self.record(slot, box, candidate, title, hand[slot], estimated=slot in estimated)

    def slot_evidence(self, slot):
        box, candidate, title, resolved, estimated = self.reads[slot]
        right = None
        if slot + 1 < len(self.boxes) and self.boxes[slot] == box:
            right = self.boxes[slot + 1][0]
        return face_evidence(self.image, slot, box, candidate=candidate, title=title,
                             resolved=resolved, estimated=estimated, rows=self.rows, right=right)

    def evidence(self):
        return tuple(self.slot_evidence(slot) for slot in sorted(self.reads))
