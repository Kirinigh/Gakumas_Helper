"""Per-exam bindings for Hajime lessons and Hajime / NIA auditions."""

import re
from itertools import product
from contextlib import contextmanager
from dataclasses import replace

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
    from ..hiro_maa_exam import run_maa_screen_exam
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
                               classify=battle.hiro_classify, policy=policy)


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
    return battle.run_live_exam(exam=exam, hiro_label=label, hiro_session=session)
