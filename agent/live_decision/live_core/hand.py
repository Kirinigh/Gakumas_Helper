"""Single-frame exam hand recognition. No controller, tracker or input dependencies."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .numbers import parse_cost
from ..upgrade import compact_ocr_text

HALF_WIDTH = 96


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
        for row in _components(cv2.inRange(hsv, lower, upper), (0, 0)):
            if _cross(row, 7, 13):
                left, _, width, _ = row['box']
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
