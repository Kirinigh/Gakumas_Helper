"""Per-exam bindings for lessons and Hajime, NIA and HIF auditions."""

import re
import math
from itertools import product
from contextlib import contextmanager
from dataclasses import replace

from . import finals
from ..exam_loop import ExamSettlement

_ATTRIBUTES = {'vo': 'vocal', 'da': 'dance', 'vi': 'visual'}
_KINDS = ('normal', 'sp', 'hard')
_STEPS = {
    (legend, attribute, kind): first + index
    for legend, first, kinds in ((False, 1, _KINDS), (True, 29, _KINDS[:2]))
    for index, (attribute, kind) in enumerate(product(_ATTRIBUTES.values(), kinds))
}
_LESSON_LABELS = {
    step: f'hajime-lesson-{attribute[:2]}' + ('' if kind == 'normal' else f'-{kind}')
    for (_, attribute, kind), step in _STEPS.items()
}


def lesson_step(produce, attribute, kind):
    """LEGEND has its own normal / SP step numbers and no hard lessons."""
    return _STEPS[produce == 'produce-006', attribute, kind]


def lesson_attribute(label):
    return _ATTRIBUTES.get(label.removeprefix('hajime-lesson-').split('-', 1)[0])


def _project_rates(host, base, seen, sources):
    """Hiro advisor._exam_permils, keeping estimates out of the observed fields."""
    attrs = finals.ATTRS
    if host.label in finals.HIF_STAGES:
        from agent.production.bench_bridge import hif_permil as rule

        state = getattr(getattr(host, 'session', None), 'state', None)
        produce = getattr(state, 'produce', None) or {}
        # Only the existing exact, multi-attribute correction can update
        # the account. Hiro's default and fitted values stay exam-local.
        values, origins, _ = finals.resolve_multipliers(host.label, produce, base, seen, sources)
        if 'base' not in origins:
            return values, origins
        star = produce.get('star')
        estimate = rule.resolve(dict(zip(attrs, base)), seen,
                                star=star if type(star) is int and star >= 0 else None, stage=host.label)
        projected = estimate.permil or {}
    else:
        # Initial and NIA have no HIF star factor. Use Hiro's upper median
        # of the observed-to-base ratios only for the still unseen columns.
        ratios = sorted(seen[key] / value for key, value in zip(attrs, base) if key in seen)
        scale = ratios[len(ratios) // 2]
        projected = {key: 10 * math.ceil(value * scale / 10.) for key, value in zip(attrs, base)}
    return (tuple(seen.get(k, projected.get(k, value)) for k, value in zip(attrs, base)),
            tuple(sources.get(k, 'estimate' if k in projected else 'base') for k in attrs))


def _turn_rate(host, screen, base, values, origins):
    attr = screen.observation.attribute
    rate = screen.hud.read('verified_permil').value
    if type(rate) is not int or rate <= 0 or attr != screen.hud.read('attribute').value or attr not in _ATTRIBUTES.values():
        return
    index = tuple(_ATTRIBUTES.values()).index(attr)
    key = finals.ATTRS[index]
    if origins[index] in ('schedule', 'briefing', 'bound'):
        return (key, rate) if values[index] == rate else None
    if base and host.label in finals.HIF_STAGES:
        from agent.production.bench_bridge import hif_permil

        if not hif_permil.in_range(base[index], rate):
            return
    return key, rate


def sync_audition_rates(host, screen, *, box=None, memory=None):
    """Return the accepted (Vo/Da/Vi, permil) for this committed decision frame."""
    from agent.route.battle_policy import CHINAI_PROFILE

    label = getattr(host, 'label', '')
    if (not label or label not in finals.HIF_STAGES and not label.startswith(('nia-', 'hajime-'))
            or getattr(host, 'lesson', None) is not None or getattr(host, 'algorithm', None) == CHINAI_PROFILE
            or box is not None and box.pending_action is not None):
        return
    evidence = getattr(screen, 'hud', None)
    if evidence is None or evidence.scene != label:
        return
    frame = screen.observation
    if (evidence.frame_id != frame.frame_id
            or box is not None and box.request.snapshot_id != frame.frame_id):
        return
    values = tuple(host.multipliers)
    origins = tuple(getattr(host, 'multiplier_sources', ('bound',) * 3))
    attrs = finals.ATTRS
    sources = {k: src for k, src in zip(attrs, origins) if src in ('schedule', 'briefing', 'hud')}
    seen = {key: value for key, value in zip(attrs, values) if key in sources}
    if memory is not None:
        memory.attr_permil.update(seen)
    base = getattr(host, '_base_multipliers', None)
    accepted = _turn_rate(host, screen, base, values, origins)
    # A confirmed mid-exam panel may have supplied several new columns.
    # Apply them together only after the action has reached this exact frame.
    revised = False
    for k, name in zip(attrs, _ATTRIBUTES.values()):
        cell = evidence.multipliers.get(name)
        if cell is not None and cell.source == 'schedule' and cell.kind == 'observed':
            if seen.get(k) != cell.value or sources.get(k) != 'schedule':
                seen[k], sources[k], revised = cell.value, 'schedule', True
            if accepted and accepted[0] == k and accepted[1] != cell.value:
                accepted = None
    key, rate = accepted or (None, None)
    if accepted and seen.get(key) != rate:
        seen[key] = rate
        sources[key] = 'hud'
    elif not revised and not (base and seen and 'base' in origins):
        # Even a partial briefing can provide the first real rate before
        # the turn header becomes legible. Do not count that rate twice.
        return accepted
    if base:
        updated, updated_sources = _project_rates(host, base, seen, sources)
    else:
        # A resumed exam may have only the final factors. They cannot be
        # scaled a second time as if they were the base curve.
        updated = tuple(seen.get(k, v) for k, v in zip(attrs, values))
        updated_sources = tuple(sources.get(k, v) for k, v in zip(attrs, origins))
    if box is not None and updated != values:
        options = {'sources': updated_sources} if getattr(box, 'lifecycle', None) is not None else {}
        if not box.sync_audition_multipliers(updated, **options):
            return
    host.multipliers = host.loadout.overview.multiplier_permils = updated
    host.multiplier_sources = updated_sources
    host._saved_exam_frame = None
    if memory is not None:
        memory.attr_permil.update(seen)
    host.log(dict(event='audition_multipliers_updated', exam=label, frame_id=frame.frame_id,
                  attribute=key, observed=rate, previous=values, multipliers=updated, sources=updated_sources))
    return accepted


def hajime_opening_bonus(label, panel, attribute):
    """Take multipliers only from the current Hajime audition, never another stage's goal."""
    from .schedule import ATTRIBUTES

    if panel.get('current_turn') != 1:
        return None
    condition = ''.join((panel.get('pass_text') or '').split())
    if re.search(r'アイドルへの道|[0-9０-９]+階|選[抜拔]試験|オーディション', condition):
        return None
    for name, phase in (('中間試験', 'hajime-mid1'), ('最終試験', 'hajime-final')):
        if name in condition and phase != label:
            return None
    # A missed cell is different from a positive contradiction. Either the
    # single-page or the compiled reader can report the opening attribute.
    rows = panel.get('rows') or {}
    sequence = panel.get('turn_types') or ()
    if any(cell in ATTRIBUTES and ATTRIBUTES[cell] != attribute
           for cell in (rows.get(0), sequence[0] if sequence else None)):
        return None
    values = panel.get('permil') or {}
    if all(type(values.get(key)) is int and values[key] > 0 for key in ATTRIBUTES):
        return tuple(values[key] for key in ATTRIBUTES)
    return None


def exam_label(entry, exam):
    if exam.get('lesson'):
        return _LESSON_LABELS[exam['step']]
    stage = {'AUDITION_MID1': 'mid1', 'AUDITION_MID2': 'mid2', 'AUDITION_FINAL': 'final'}[exam['step']]
    if entry.produce in ('produce-004', 'produce-005'):
        suffix = f'#audition-{entry.audition_number}' if entry.audition_number is not None else ''
        return f'nia-{stage}{suffix}'
    return f'hajime-{stage}'


def update_exam_entry(entry, label, session):
    """Keep the original route entry immutable across lessons, tiers, retries and finals."""
    produce = session.state.produce or {}
    stats = produce.get('params') or {}
    parameters = tuple(stats.get(attr) for attr in ('Vo', 'Da', 'Vi'))
    stamina = produce.get('max_stamina')
    phase, _, detail = label.partition('#')
    lesson = phase.startswith('hajime-lesson')
    kind = None
    if lesson and lesson_attribute(phase):
        kind = phase.rsplit('-', 1)[-1] if phase.endswith(('-sp', '-hard')) else 'normal'
    return replace(entry,
        parameters=parameters if all(type(value) is int and value > 0 for value in parameters) else entry.parameters,
        max_stamina=stamina if type(stamina) is int and stamina > 0 else entry.max_stamina,
        round_key=None if lesson else phase.rsplit('-', 1)[-1],
        audition_number=int(detail.removeprefix('audition-')) if detail.startswith('audition-') else None,
        lesson_kind=kind)


def lesson_digit(image, field, *, primary=None):
    """Use the game font first and keep the original lesson crop for OCR fallback."""
    from agent.production.vision import digits as vision_digits
    from agent.production.vision import ui_templates as vision_ui_templates
    from agent.production.perception import lesson as perception_lesson

    box = vision_ui_templates.box('InProduce.InLesson.' + field)
    try:
        value = vision_digits.read_number(image, primary or tuple(box))
    except Exception:
        value = None
    return value if value is not None else perception_lesson._read_int(image, box)


def lesson_turns(image):
    """A bonus can be displayed separately. A two-digit count can lose one glyph."""
    from agent.production.vision import hif as vision_hif
    from agent.production.vision import ocr as vision_ocr
    from agent.production.vision import hajime as vision_hajime

    left, top, right, bottom = vision_hajime.LESSON_TURNS_BOX
    rows = vision_ocr.ocr(image[top:bottom, left:right], scale=2)
    text = ''.join(text for text, _ in rows).replace(' ', '')
    if re.fullmatch(r'\d{1,2}\+\d{1,2}', text):
        return sum(map(int, text.split('+')))
    number = lesson_digit(image, 'BoxRemainingTurns', primary=vision_hif.BOX_TURNS)
    if re.fullmatch(r'\d{2}', text) and (number is None or str(number) in text):
        return int(text)
    if number is None:
        number = lesson_digit(image, 'BoxRemainingTurns')
    return number


def lesson_hud_visible(image):
    from ..exam_hud import lesson_turns_shown

    def countdown(frame):
        from agent.production.vision import hif as vision_hif

        value = lesson_digit(frame, 'BoxRemainingTurns', primary=vision_hif.BOX_TURNS)
        return lesson_digit(frame, 'BoxRemainingTurns') if value is None else value

    return lesson_turns_shown(image, countdown)


def nia_frame_matches(battle, image, before, fresh):
    """Reject impossible marks before an overlap reread narrows the visible forms."""
    frame = fresh.observation
    if (image is None or image is not battle.image or frame.frame_id != battle.frame_id
            or frame.frame_id == before.snapshot_id):
        return False
    session = battle.native_session
    if session.unread_formation_cards == 0:
        return True
    from .zones import _native_keys
    from ..idol_road_battle import _wire_card

    # This is a necessary count only. The trial must still bind each mark
    # to the actual drawn GUID, excluding retained and inaccessible copies.
    available = {}
    for slot, cid in enumerate(frame.hand):
        card = battle.kernel.cards.get(cid)
        if card is None or session.draw_customization_badge(frame, slot) is not True:
            continue
        wire, grade = _wire_card(battle.kernel, cid, card.base_card_id not in (None, cid), native=True)
        if not session.rules.master.card(wire, grade)['produceCardCustomizeIds']:
            continue
        if wire not in available:
            copies = {guid for guid, key, *_ in session.native.cards_info() if key == wire}
            available[wire] = sum(key[2] for key in _native_keys(session.native, copies).values())
        if not available[wire]:
            return False
        available[wire] -= 1
    return True


@contextmanager
def draw_badges(battle, image, before, fresh):
    """Lend the native reconciler the current draw's visible marks only while it reads that frame."""
    native = getattr(battle, 'native_session', None)
    if native is None:
        yield
        return
    missing = object()
    original = getattr(native, 'draw_customization_badge', missing)
    observed = fresh.observation

    def badge(frame, slot):
        if (getattr(native, 'draw_customization_badge', None) is not badge
                or image is None or getattr(battle, 'image', None) is not image
                or frame.frame_id != observed.frame_id or observed.frame_id == before.snapshot_id
                or battle.frame_id != observed.frame_id
                or len(frame.hand) != len(observed.hand) or len(frame.hand) != len(fresh.boxes)):
            return None
        from agent.route.chinai77_review import hand_badge_at

        return hand_badge_at(image, fresh.boxes, slot)

    native.draw_customization_badge = badge
    try:
        yield
    finally:
        if original is missing:
            del native.draw_customization_badge
        else:
            native.draw_customization_badge = original


def _prepare_schedule(battle, label, session, *, screen=False):
    """Hiro restores exam_session.panel on page entry even after exam was cleared."""
    from agent.production.exec import schedule_probe as exec_schedule_probe

    from .memory import ExamJournal
    from .timing import schedule_probed

    current = getattr(getattr(session, 'state', None), 'exam_session', None)
    if not getattr(current, 'panel', None) or getattr(battle, 'opening_panel', None) is not None:
        return  # Includes the open R2 panel already bound by the resume route.
    if screen and ExamJournal.unfinished_label(session) == label:
        return
    if exec_schedule_probe.forget_panel(session):
        schedule_probed().discard(label)


def run_screen(battle, label, session, ended, policy):
    """A result reader belongs to one invocation, even for repeated lessons of the same type."""
    from .maa_exam import run_maa_screen_exam
    from ..cultivation_maa_exam import read_lesson_result

    _prepare_schedule(battle, label, session, screen=True)
    lesson_score = None

    def read_result(image):
        nonlocal lesson_score
        if label.startswith('hajime-lesson'):
            finished = ended(image)
            # A gain can disappear while the route waits for the lesson HUD to go away.
            if finished or not lesson_hud_visible(image):
                gain = read_lesson_result(battle.ocr(image), lesson_attribute(label))
                if gain is not None:
                    lesson_score = gain['score']
            else:
                lesson_score = None
            return ExamSettlement(None, lesson_score, None) if finished else None
        if label.startswith('lesson-'):
            return ExamSettlement(None, None, None) if ended(image) else None
        if not battle.result_page_ready(image):
            return None
        result = battle.read_result_page(image)
        if result is not None:
            return ExamSettlement(result['rank'], result['score'], None, failed=result.get('failed', False))

    return run_maa_screen_exam(battle, read_result, label=label, session=session, capture=battle.capture,
                               classify=battle.exam_classifier, policy=policy)


def run_native(battle, session):
    """Resume a committed native action or prepare one fresh opening. Never do both."""
    from .timing import schedule_probed
    from .opening import observe_opening_hold

    if (result := getattr(battle, 'recovered_result', None)) is not None:
        return result
    if getattr(battle, '_restored_exam_box', None) is not None:
        exam = battle.native_session.exam
        label = battle.exam_label(exam)
        schedule_probed().add(label)
        if session is not None:
            state = session.state
            state.produce = {**(state.produce or {}), 'max_stamina': battle.entry.max_stamina}
    else:
        _prepare_schedule(battle, getattr(battle, 'label', None), session)

        def can_open(image):
            if observe_opening_hold(battle, image, session=session):
                return None
            if battle.opening_skip_visible(image):
                return battle.bind_opening(image)

        def first_hand(image):
            # The deal may finish after the clock and the schedule appear.
            if not observe_opening_hold(battle, image, session=session):
                return battle.observe_live(image)

        exam = battle.poll(can_open, 'cultivation-opening-master')
        battle.live_screen = battle.poll(first_hand, 'cultivation-opening-hud')
        if (getattr(battle, 'require_unplayed_hajime_opening', False)
                and battle.live_screen.observation.score != 0):
            raise ValueError('cultivation_hajime_resume_opening_unverified')
        battle.bind_opening_cards(session, exam)
        label = battle.exam_label(exam)
        sync_audition_rates(battle, battle.live_screen)
    return battle.run_live_exam(exam=exam, exam_label=label, exam_session=session)
