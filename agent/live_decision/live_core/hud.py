"""One frame's exam readings, separate from the decisions based on them."""

from __future__ import annotations

import re
from collections import Counter
from contextvars import ContextVar
from dataclasses import field, replace, dataclass

import cv2

from .numbers import unique_number, parse_multiplier_permil
from ..upgrade import compact_ocr_text
from ..idol_road_status import PRIMARY_STATUS_FIELDS
from ..high_score.contracts import PlanType

_ATTRS = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}
_FRAME = (1280, 720, 3)


@dataclass(frozen=True, slots=True)
class Reading:
    value: object = None
    source: str = 'unread'
    derived: bool = False

    @property
    def kind(self):
        if self.value is None:
            return 'unknown'
        return 'derived' if self.derived else 'observed'


@dataclass(slots=True)
class ExamHud:
    frame_id: str
    scene: str
    fields: dict[str, Reading] = field(default_factory=dict)
    multipliers: dict[str, Reading] = field(default_factory=dict)
    schedule: dict[int, Reading] = field(default_factory=dict)
    item_uses: dict[str, Reading] = field(default_factory=dict)

    def read(self, key):
        return self.fields.get(key, Reading())


# The host has several position readers with a shared (attribute, score)
# contract. Collect their additional evidence only inside the matching read.
_active = ContextVar('exam_hud', default=None)


def current_hud(host, image):
    reading = _active.get()
    if reading is not None and reading[0] is host and reading[1] is image:
        return reading[2]
    return None


def live_ranking(host, image, reader, *, hiro):
    if current_hud(host, image) is not None and getattr(image, 'shape', ()) == _FRAME:
        return reader(image, host.ranking_number, hiro=hiro, include_columns=True)
    return reader(image, host.ranking_number, hiro=hiro)


def note_ranking(host, image, bars, *, score, source='ranking'):
    hud = current_hud(host, image)
    if hud is None:
        return
    bars = bars or {}
    source = bars.get('source', source)
    rank = bars.get('rank', bars.get('my_rank_index'))
    columns = bars.get('scores')
    rivals = bars.get('npc_scores')
    if columns is not None and type(rank) is int and 1 <= rank <= len(columns):
        rivals = [value for index, value in enumerate(columns, 1) if index != rank]
    # A missing self column cannot be filled from any of the other scores.
    hud.fields['rank'] = Reading(rank, source)
    hud.fields['rivals'] = Reading(tuple(rivals) if rivals else None, source)
    own = bars.get('score', bars.get('my_score'))
    hud.fields['score'] = Reading(score, source if own == score else 'score_fallback')


def read_multiplier(host, image):
    if getattr(image, 'shape', ()) != _FRAME:
        return None
    rows = host.ocr(image, roi=(103, 79, 117, 41), expected=r'\d{1,4}[%％]')
    return unique_number(rows, parse_multiplier_permil)


def note_multiplier(host, image, permil):
    if (hud := current_hud(host, image)) is not None:
        hud.fields['visible_permil'] = Reading(permil, 'attribute_hud')


def stance_slots(host, image, slots, *, cache):
    """Read the gauge only for an Anomaly model decision with a bound frame."""
    from ..high_score.policy_factory import describe_policy

    algorithm = getattr(host, 'algorithm', None)
    spec = describe_policy(algorithm)
    hud = current_hud(host, image)
    idol = getattr(getattr(host, 'loadout', None), 'idol', None)
    if (hud is None or getattr(image, 'shape', ()) != _FRAME or getattr(idol, 'plan', None) != PlanType.ANOMALY
            or algorithm == 'recorded' or (spec and spec.raw_engine)):
        return slots
    from .stance import read_stance

    shown, slots = read_stance(image, slots, cache=cache, lesson=getattr(host, 'lesson', None) is not None)
    hud.fields['stance'] = Reading(shown, 'stance_icon_and_gauge')
    return slots


def missing_status_values(host, image, slots, known):
    """Read plain counters beside positively identified, single status icons.

    The blue component detector can miss a diamond against blue scenery.
    The full rail reader still identifies its slot, even without a number.
    """

    counts = Counter(row.effect_type for row in slots)
    found = {}
    layout = None
    for row in slots:
        name = PRIMARY_STATUS_FIELDS.get((row.effect_type or '').removeprefix('ProduceExamEffectType_'))
        if (name not in ('motivation', 'good_impression_turns', 'concentration') or name in known
                or row.kind != 'status' or counts[row.effect_type] != 1 or row.value is not None
                or row.unit or row.turns is not None or row.faint or row.debuff or row.alternatives):
            continue
        if layout is None:
            from agent.production.vision import status as layout
        roi = (layout.SLOT_X + 11, layout._slot_y(row.slot) - 4, 68, 37)
        if (value := host.read_status_value(image, roi, percent=False)) is not None:
            found[name] = value
    return found


def schedule_texts(vision, texts):
    """Keep icon-prefix repair and loose cells, but never a malformed number's suffix."""
    cells = {}
    valid = []
    top, bottom = vision.PERMIL_Y
    for row in texts:
        x, y = row.rect.center.x, row.rect.center.y
        column = next((left for left, right in vision.PERMIL_X if left <= x < right), None)
        if column is None or not top <= y <= bottom:
            valid.append((None, row))
            continue
        value = compact_ocr_text(row.text)
        if re.search(r'\d[.,:]+\d|[-−+]\d|\d{6,}|%\d', value):
            continue
        # Two different amounts in one cell require the existing local reread.
        for amount in re.findall(r'\d{2,5}(?=%)', value):
            cells.setdefault(column, set()).add(int(amount))
        valid.append((column, row))
    return [row for column, row in valid if len(cells.get(column, ())) <= 1]


def _schedule(host, image, hud, frame, lesson):
    panel = getattr(host, 'opening_panel', None) or {}
    bonus = panel.get('permil') or {}
    bound = getattr(host, 'multipliers', None) or ()
    sources = getattr(host, 'multiplier_sources', None) or ()
    for index, (label, attr) in enumerate(_ATTRS.items()):
        value = bound[index] if index < len(bound) else None
        if index < len(sources):
            source = sources[index]
        elif value is not None and bonus.get(label) == value:
            source = 'schedule'
        else:
            source = 'bound'
        hud.multipliers[attr] = Reading(value, source, source not in ('schedule', 'briefing', 'hud'))

    for turn, attr in enumerate(panel.get('turn_types') or (), 1):
        hud.schedule[turn] = Reading(_ATTRS.get(attr), 'schedule')
    for turn, hint in (getattr(host, 'timeline', None) or {}).items():
        if turn not in hud.schedule and getattr(hint, 'attribute', None) in _ATTRS.values():
            hud.schedule[turn] = Reading(hint.attribute, 'bound_timeline', True)
    if not lesson and 'visible_permil' not in hud.fields:
        note_multiplier(host, image, read_multiplier(host, image))
    visible = hud.read('visible_permil')
    hud.fields['current_permil'] = (visible if visible.value is not None
                                    else hud.multipliers.get(frame.attribute, Reading()))
    if (not lesson and getattr(host, 'entry', None) is not None
            and getattr(image, 'shape', ()) == _FRAME):
        # As in Hiro, the rotating arrow may obscure a leading digit. Reuse
        # this image; an unread number is not a reason to delay the exam.
        from agent.production.vision import hif

        candidate = visible.value or hud.read('percent_without_unit').value
        bound = hud.multipliers.get(frame.attribute)
        if candidate and bound and bound.kind == 'observed' and bound.value == candidate:
            hud.fields['verified_permil'] = Reading(candidate, 'attribute_hud')
        elif candidate:
            pct, _ = hif._vote_multiplier(image, candidate // 10, None, frame.attribute)
            if pct and pct * 10 == candidate:
                hud.fields['verified_permil'] = Reading(candidate, 'attribute_hud')
        if 'verified_permil' in hud.fields:
            hud.fields['current_permil'] = hud.fields['verified_permil']


def read_turns(host, image, turns):
    """The separate +n capsule adds turns, not card plays on this turn."""
    if turns is None:
        return None
    extra = 0
    for roi in ((80, 112, 87, 52), (98, 120, 53, 34)):
        rows = host.ocr(image, roi=roi, expected=r'^\s*[+＋]\s*[1-9１-９]\d?\s*$')
        bonus = {int(match[1]) for row in rows if row.score >= .95
                 and (match := re.fullmatch(r'\+([1-9]\d?)', compact_ocr_text(row.text)))}
        if len(bonus) == 1:
            extra = bonus.pop()
            break
        if bonus:
            extra = None
    if extra == 0 and getattr(image, 'shape', ()) == _FRAME:
        # White stage lights alone do not identify the blue-on-white capsule.
        # A visible but illegible badge must not masquerade as a turn change.
        hsv = cv2.cvtColor(image[120:152, 100:146], cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        if (((s < 40) & (v > 220)).mean() >= .68
                and ((85 <= h) & (h <= 125) & (s >= 120) & (v >= 150)).mean() >= .05):
            extra = None
    if (hud := current_hud(host, image)) is not None:
        hud.fields['turn_dial'] = Reading(turns, 'turn_dial')
        hud.fields['extra_turns'] = Reading(extra, 'turn_badge')
    return None if extra is None else turns + extra


def observe_hud(host, image, blocked_slot):
    """Attach evidence after scenario-specific checks, including rejected scores."""
    hud = ExamHud(host.frame_id, getattr(host, 'label', None) or 'tower')
    token = _active.set((host, image, hud))
    try:
        screen = host._read_live(image, blocked_slot)
        if screen is None:
            return None
        frame = screen.observation
        lesson = getattr(host, 'lesson', None) is not None
        overview = getattr(getattr(host, 'loadout', None), 'overview', None)
        extra = bool(hud.read('extra_turns').value)
        hud.fields.update(
            remaining_turns=Reading(frame.turns, 'dial_plus_badge' if extra else 'countdown', extra),
            attribute=Reading(frame.attribute, 'lesson' if lesson else 'attribute_hud', lesson),
            stamina=Reading(frame.stamina, 'stamina_hud'),
            genki=Reading(frame.genki, 'genki_hud'),
            max_stamina=Reading(getattr(overview, 'max_stamina', None), 'loadout', True),
            statuses=Reading(frame.statuses or None, 'status_values'),
            status_slots=Reading(frame.status_slots if getattr(host, 'shared_exam', False) else None,
                                 'status_column'),
        )
        if frame.rejected_score is not None:
            hud.fields['rejected_score'] = Reading(frame.rejected_score, hud.read('score').source)
            hud.fields['score'] = Reading(frame.score, 'prior_accepted', True)
        elif 'score' not in hud.fields:
            hud.fields['score'] = Reading(frame.score, 'lesson_progress' if lesson else 'exam_score', lesson)
        _schedule(host, image, hud, frame, lesson)
        initial = getattr(host, 'item_uses', None)
        hud.fields['initial_item_uses'] = Reading(tuple(initial.items()) if initial else None, 'loadout', True)
        hud.item_uses = {key: Reading() for key in initial or ()}
        if 'stance' in hud.fields and frame.frame_id == hud.frame_id:
            shown = hud.read('stance').value
            # The host has already checked the lesson gauge independently.
            # Do not put the new visual reading into the rule resource map.
            if lesson and (points := dict(frame.statuses).get('full_power')) is not None:
                shown = dict(shown or {'type': None, 'step': None}, full_power_point=points)
                hud.fields['stance'] = Reading(shown, 'stance_icon_and_lesson_gauge')
            frame = replace(frame, stance=shown)
        return replace(screen, observation=frame, hud=hud)
    finally:
        _active.reset(token)


def counted_items(host):
    """The same bound finite items are eligible on formation and on later turns."""
    known = {key for key, uses in host.item_uses.items() if uses is not None}
    session = getattr(host, 'native_session', None)
    if session is not None and getattr(session, 'rules', None) is getattr(host, 'native_rules', None):
        known.update(host.item_uses.keys() & getattr(session, 'counted_items', ()))
    return known


def note_items(host, observed):
    """Item badges are sampled only when the existing rule path requests them."""
    screen = getattr(host, 'live_screen', None)
    hud = getattr(screen, 'hud', None)
    if (hud is not None and hud.frame_id == screen.observation.frame_id == host.frame_id
            and any(getattr(sample, 'hud', None) is hud for _, sample in getattr(host, '_live_reads', {}).values())):
        for key in hud.item_uses:
            hud.item_uses[key] = Reading(observed.get(key), 'item_badge')
    return observed


def session_fields(screen):
    """Hiro's ready observation bypasses the normal vision adapter. Only reuse this frame."""
    frame = screen.observation
    stats = dict(frame.statuses)
    fields = {'buffs': stats}
    for name, key in (('motivation', 'motivation'), ('good_impression_turns', 'impression')):
        if name in stats:
            fields[key] = stats[name]
    hud = getattr(screen, 'hud', None)
    if hud is None or hud.frame_id != frame.frame_id:
        return fields
    # An occluded percentage must not hide the attribute itself.
    attr = hud.read('attribute')
    if attr.kind == 'observed' and attr.value == frame.attribute:
        fields['attr'] = next((key for key, name in _ATTRS.items() if name == attr.value), None)
    if (rank := hud.read('rank')).kind == 'observed':
        fields['my_rank_index'] = rank.value
    if (rivals := hud.read('rivals')).kind == 'observed':
        fields['npc_scores'] = list(rivals.value)
    if (stance := hud.read('stance')).kind == 'observed':
        fields['stance'] = dict(stance.value)
    if (column := hud.read('status_slots')).kind == 'observed':
        from agent.production.vision.observe import statuses_observation

        rows = [row for row in column.value if not row.faint and not row.alternatives
                and (row.effect_type or row.card_id)]
        statuses = statuses_observation(dict(kind=row.kind, type=row.effect_type, value=row.value,
                                             unit=row.unit) for row in rows)
        for effect, row in zip(statuses, rows):
            if row.turns is not None:
                effect['turns'] = row.turns
            if row.card_id:
                effect['card_id'] = row.card_id
        if statuses or not column.value:
            fields['statuses'] = statuses
    return fields


def note_request(screen, request):
    """A rule state can supply actions and turn index, never a future HUD read."""
    hud = getattr(screen, 'hud', None)
    if hud is None or hud.frame_id != screen.observation.frame_id or hud.frame_id != request.snapshot_id:
        return
    state = request.state
    hud.fields['actions_remaining'] = Reading(getattr(state, 'actions_remaining', None), 'rules', True)
    hud.fields['turn'] = Reading(state.turn, 'rules', True)
    hud.fields.setdefault('scheduled_attribute', hud.schedule.get(state.turn, Reading()))
    hud.schedule[state.turn] = hud.read('attribute')
