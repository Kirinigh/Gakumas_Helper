"""Maa execution for all live exams. Routes own admission, retries and score handback."""
from __future__ import annotations

import re
import csv
import time
from types import SimpleNamespace
from pathlib import Path
from collections import Counter
from dataclasses import field, replace, dataclass

import cv2
import numpy as np

from agent.utils.runtime_paths import resolve_runtime_path
from agent.card_selection.model import ModelIntegrityError
from agent.card_selection.types import CandidateBox
from agent.card_selection.embedding import EmbeddingCardRecognizer, resolve_card_identity

from . import hud
from .hand import observed_card_slot
from .timing import same_position
from .choices import (
    ACTION_PANELS,
    NATIVE_PANELS,
    NATIVE_HEADINGS,
    control_hits,
    covers_point,
)
from .dialogs import battle_dialog_header
from .numbers import parse_integer, unique_number
from ..upgrade import (
    compact_ocr_text,
    fold_card_ocr_title,
    normalize_upgrade_title,
    detect_live_upgrade_marker,
)
from ..exam_hud import (
    EXAM_STAMINA_ROI,
    valid_stamina,
    outlined_number_roi,
    battle_choice_buttons,
)
from ..item_hud import read_bound_item_uses
from ..exam_hand import (
    hand_row_ready,
    anchor_exam_hand,
    preview_hand_boxes,
    read_hiro_hand_slot,
    exam_hand_title_crops,
    read_hiro_upgrade_suffix,
)
from ..exam_loop import (
    EXAM_STALL_TIMEOUT,
    ExamResult,
    ExamFeedback,
    ExamRecovery,
    ExamNoProgress,
    ExamReobserved,
    ExamCardConfirmation,
    select_exam_card,
    exam_drink_open_probe,
)
from ..inventory import _inventory_ocr
from .checkpoint import ExamCheckpoint
from .card_geometry import CardGeometry
from ..hif_card_retry import read_exam_hand_strip, same_readable_resources, read_exam_select_markers
from ..hif_entry_round import read_entry_turn
from ..hif_upstream_ui import HIRO_SKIP_BOX, HIF_SKIP_RECOGNITION, upstream_drink_actions
from ..hif_choice_panel import hif_choice_grid, _choice_selected_slot
from ..idol_road_battle import _wire_card, open_idol_road_battle
from ..idol_road_digits import read_ranking_digits
from ..idol_road_status import read_hiro_statuses, hiro_primary_statuses, read_tower_status_values
from ..high_score.kernel import KernelError
from ..idol_road_runtime import (
    ATTRIBUTES,
    TowerFrame,
    tower_legal,
    tower_opening,
    tower_branches,
    tower_live_step,
    tower_choice_step,
    tower_terminal_step,
    tower_observed_extra_action,
)
from ..hif_capture_adapter import HifWindowSizeChanged, adapt_hif_context
from ..idol_road_formation import load_formation_thumbnail_matcher
from ..high_score.contracts import (
    PlanType,
    ActionKind,
    DecisionKind,
    HighScoreContractError,
)
from ..idol_road_card_rules import TowerCardKernel, tower_skip_recovery, tower_card_definitions
from ..high_score.catalog_v2 import compile_skill_card_catalog
from ..high_score.decision_box import open_native_decision_box
from ..high_score.gkms_master_forms import PLAN_CODES


def _data(name):
    return resolve_runtime_path(Path('assets/data') / name, Path('data') / name)


def read_exam_card_catalog(plan, *, native):
    path = _data('skill_cards.csv')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = tuple(csv.DictReader(stream))
    free = tuple(row['id'] for row in rows if row['plan'] == 'free')
    cards = compile_skill_card_catalog(path, plan_type=plan, include_free_card_ids=free).cards
    if native:
        from ..high_score.gkms_master_forms import native_card_metadata

        # Native tracks effects and fees. Reuse the same metadata for visible
        # cards even when a legacy simulator has a different or missing rule.
        tower_cards = {cid: card for cid, card in tower_card_definitions().items() if card.plan is plan}
        cards.update(tower_cards)
        metadata = native_card_metadata(rows, plan, include_master_only=True)
        cards.update((cid, card) for cid, card in metadata.items() if cid.isdecimal() and cid not in tower_cards)
        # Keep existing IDs, including bindings supplied by the legacy card map.
        binding = SimpleNamespace(cards=cards)
        forms = set()
        for cid, card in cards.items():
            try:
                forms.add(_wire_card(binding, cid, card.name.endswith('+'), native=True))
            except ValueError:
                continue
        for cid, card in metadata.items():
            if cid.startswith('p_card-'):
                base = cid.rstrip('+')
                if (base, len(cid) - len(base)) not in forms:
                    cards[cid] = card
    return cards


def _turn_status_gap(frame, delta):
    """Hiro SimTracker.sync compares visible differences after binding a hand, excluding score."""
    gaps = [abs(delta[key]) for key, value in frame.statuses if value is not None and key in delta]
    return len(gaps), sum(gaps)


def _center(box):
    x, y, width, height = box
    return x + width // 2, y + height // 2


def _raised_card_matches(host, image, boxes, slot, expected):
    titles, _, _ = host.live_hand_titles(image, boxes)
    if slot in titles:
        return titles[slot] == expected
    return host._recorded_preview_title(image, boxes, slot, expected)


class _PartialDrinks(dict):
    """Keep the existing slot mapping while distinguishing unread and truly empty slots."""

    fully_observed = False


@dataclass(frozen=True)
class RecordedCardConfirmation(ExamCardConfirmation):
    job: int
    frame_id: str


@dataclass(frozen=True)
class ExamScreen:
    observation: TowerFrame
    boxes: tuple
    skip: tuple | None
    drinks: dict
    hud: hud.ExamHud | None = field(default=None, compare=False, repr=False)

    def same_hand_positions(self, boxes):
        """Use the tower's card centres and baselines, allowing one Hiro 8 px cell of jitter."""
        return (len(self.observation.hand) == len(self.boxes) == len(boxes)
                and all(abs(_center(old)[0] - _center(new)[0]) <= 8
                        and abs(old[1] + old[3] - new[1] - new[3]) <= 8
                        for old, new in zip(self.boxes, boxes, strict=True)))

    @property
    def visible_titles(self):
        """Only an unobscured suffix can disprove a permanent formation plus."""
        return frozenset(slot for slot, (left, _, width, _) in enumerate(self.boxes)
                         if slot not in self.observation.estimated_upgrade_slots
                         and (slot + 1 == len(self.boxes) or self.boxes[slot + 1][0] >= left + width - 4))


# Public screen type imported by tower playback and saved-session readers.
TowerScreen = ExamScreen


class MaaBattleHost(ExamCheckpoint, CardGeometry):
    """Use the calling task's controller and checkpoint for one actual exam."""

    tower_navigation = False

    def __init__(self, context, verify_input, *, log):
        self.base = context
        self.verify_input = verify_input
        self.context = adapt_hif_context(context, input_guard=lambda: self._authorized())
        self.log = log
        self.sequence = 0
        self.retry_available = False
        self.rust_stage = None
        self.choice_boxes = ()
        self.choice_is_hand = False
        self.loadout = None
        self.live_screen = None
        self.observed_types = []
        self.timeline = {}
        self.item_uses = {}
        self.native_rules = None
        self.native_session = None
        self.unread_formation_cards = 0
        self.card_confirmation = None
        self.exam_recovery = ExamRecovery()
        self.unplayable_drinks = set()
        self._ocr_regions = {}
        self._live_reads = {}

    def _authorized(self):
        return not self.context.tasker.stopping and self.verify_input(self.context.tasker.controller) is True

    def _capture_image(self):
        job = self.context.tasker.controller.post_screencap().wait()
        image = job.get() if job.succeeded else None
        if image is None:
            raise ValueError('idol_road_maa_capture_failed')
        return image

    def capture(self):
        try:
            image = self._capture_image()
        except HifWindowSizeChanged:
            # A resize during capture invalidates only that frame, never retry an input.
            if getattr(self, 'algorithm', None) != 'recorded' or self.context.tasker.stopping:
                raise
            image = self._capture_image()
        self.sequence += 1
        self.image = image
        self._captured_at = time.monotonic()
        self._live_reads.clear()
        return image

    @property
    def frame_id(self):
        return f'tower-frame-{self.sequence}'

    def click(self, point, *, purpose):
        pending = self._begin_tap(point, purpose)
        job = self.context.tasker.controller.post_click(*point).wait()
        self.log(dict(event='idol_road_maa_input', purpose=purpose, frame_id=self.frame_id,
                      job_id=job.job_id, succeeded=job.succeeded))
        if not job.succeeded:
            raise ValueError('idol_road_maa_click_failed:' + purpose)
        return self._finish_tap(pending, job.job_id)

    def recognition(self, node, image, override=None):
        kwargs = {} if override is None else {'pipeline_override': {node: override}}
        result = self.context.run_recognition(node, image, **kwargs)
        return result if result and result.hit else None

    def target(self, node, image, override=None):
        result = self.recognition(node, image, override)
        return tuple(result.best_result.box) if result else None

    def poll(self, read, purpose, *, duration=15.):
        # The base Maa battle uses a 15 second no-progress wait. Each real
        # action or page transition has its own wait, with no battle time cap.
        limit = time.monotonic() + duration
        while not self.context.tasker.stopping:
            image = self.capture()
            if self.tower_navigation or getattr(self, 'shared_exam', False):
                from .maa_exam import recover_communication

                if recover_communication(self, image):
                    limit = time.monotonic() + duration
                    continue
            observed = read(image)
            if observed is not None:
                return observed
            if time.monotonic() >= limit:
                break
            time.sleep(.1)
        raise ExamNoProgress('idol_road_no_progress:' + purpose)

    def ocr(self, image, **kwargs):
        # Hiro reuses unchanged HUD crops even while the stage behind them animates.
        roi = kwargs.get('roi')
        expected = kwargs.get('expected')
        if (not isinstance(image, np.ndarray) or not roi or kwargs.keys() - {'roi', 'expected', 'only_rec'}
                or not isinstance(expected, (str, type(None)))):
            return _inventory_ocr(self.context, image, 'IdolRoadOCR', **kwargs)
        x, y, width, height = roi
        crop = image[y:y + height, x:x + width]
        key = (tuple(roi), expected, kwargs.get('only_rec', False))
        previous = self._ocr_regions.get(key)
        if previous is not None and np.array_equal(crop, previous[0]):
            return previous[1]
        rows = _inventory_ocr(self.context, image, 'IdolRoadOCR', **kwargs)
        self._ocr_regions.pop(key, None)
        if rows:
            if len(self._ocr_regions) >= 64:
                self._ocr_regions.pop(next(iter(self._ocr_regions)))
            self._ocr_regions[key] = (crop.copy(), rows)
        return rows

    def numbers(self, image, roi, *, only_rec=False):
        rows = self.ocr(image, roi=roi, expected=r'[0-9０-９,，]+', only_rec=only_rec)
        return unique_number(rows, parse_integer)

    def ranking_number(self, image, roi):
        from .tower_vision import ranking_number

        def player_score(frame, box):
            from agent.production.vision import digits as vision_digits

            return vision_digits.read_score(frame, box)

        return ranking_number(image, roi, numbers=self.numbers, outlined=read_ranking_digits,
                              player_score=player_score if getattr(self, 'shared_exam', False) else None)

    def read_stamina(self, image):
        maximum = self.loadout.overview.max_stamina
        roi = EXAM_STAMINA_ROI if maximum < 100 else (573, 212, 74, 32)
        value = self.numbers(image, roi)
        if valid_stamina(value, maximum):
            return value
        if value is not None:
            self.log(dict(event='idol_road_stamina_ocr_out_of_range', frame_id=self.frame_id,
                          value=value, maximum=maximum))
        tight = outlined_number_roi(image, roi)
        if tight is None:
            return None
        fallback = self.numbers(image, tight)
        if value is None and fallback is None:
            # The detector can miss a lone digit even with a visible outline.
            # Recognize the original stamina field without detecting text boxes.
            fallback = self.numbers(image, roi, only_rec=True)
        return fallback if valid_stamina(fallback, maximum) else None

    def read_genki(self, image):
        # Hiro widens the HUD field for four digits and isolates glyphs from
        # the adjacent bar. Keep the viewport edge in the recognition crop.
        tight = outlined_number_roi(image, (641, 170, 79, 44))
        if tight is not None:
            value = self.numbers(image, (tight[0], 172, tight[2], 39), only_rec=True)
            if value is None or (tight[0] < 661 and 100 <= value < 1000):
                wide = self.numbers(image, tight)
                if wide is not None and (value is None or str(wide).startswith(str(value))):
                    return wide
            if value is not None:
                return value
        return self.numbers(image, (661, 172, 59, 39))

    @staticmethod
    def _art():
        model = Path('resource/base/model/classify/card_embedding')
        return EmbeddingCardRecognizer.load(resolve_runtime_path(Path('assets') / model, model))

    def _move_thumbnail(self, image, box):
        """Move lists have square cards and a right-hand badge, not a hand title strip."""
        from agent.production.vision import deck as vision_deck

        forms = getattr(getattr(self, 'native_rules', None), 'cards', None)
        if not forms or not isinstance(image, np.ndarray) or box[2] != box[3]:
            return None
        x, y, width, height = box
        cell = image[y:y + height, x:x + width]
        if cell.shape[:2] != (height, width):
            return None
        grade = vision_deck._plus(cell)
        if grade is None:
            return None
        wire = load_formation_thumbnail_matcher().identify_deck_family(cell)
        ids = forms.get((wire, grade), ())
        return ids[0] if len(ids) == 1 else None

    def choice_card_id(self, image, box, slot, possible_forms):
        if getattr(self, 'algorithm', None) != 'recorded' and (visible := self._move_thumbnail(image, box)) is not None:
            return visible if visible in possible_forms else None
        card_id = self.card_id(image, box, slot)
        if card_id in possible_forms:
            return card_id
        # These lists show square thumbnails, like the formation page.
        # Match the artwork against the live effect's known card instances.
        matcher = load_formation_thumbnail_matcher()
        numeric_forms = frozenset(int(cid) for cid in possible_forms if cid.isdecimal())
        match = matcher.identify_target(image, box, self.loadout.idol.plan, numeric_forms) if numeric_forms else None
        if match is not None or card_id is not None:
            return match

        # On a marked, shrunken card Hiro also reads the current detail. Resolve
        # the exact master form before consulting the eligible local IDs.
        from agent.production.vision import deck

        from ..hif_choice_panel import CHOICE_BOXES, selected_move_form
        from ..hif_choice_scroll import low_move_layout, move_viewport_at

        forms = getattr(getattr(self, 'native_rules', None), 'cards', None)
        if not forms or not isinstance(image, np.ndarray):
            return None
        boxes = move_viewport_at(slot, box) if low_move_layout(image) else dict(enumerate(CHOICE_BOXES))
        if boxes.get(slot) != tuple(box):
            return None
        detail = selected_move_form(image, boxes, {slot: (None, None)}, self.ocr)
        if detail is None:
            return None
        _, wire, grade = detail
        x, y, width, height = box
        cell = image[y:y+height, x:x+width]
        if deck._plus(cell) not in (None, grade) or matcher.identify_deck_family(cell) not in (None, wire):
            return None
        ids = forms.get((wire, grade), ())
        return ids[0] if len(ids) == 1 and ids[0] in possible_forms else None

    def observed_move_choice(self, image, before, action, record, *, known_menu=None):
        """Bind visible move-list cards or reconcile a known deck's in-exam grades."""
        from ..hif_choice_panel import CHOICE_BOXES
        from ..hif_choice_scroll import low_move_layout

        buttons = battle_choice_buttons(image)
        if buttons is None:
            return None
        pending = record['pending']
        if pending.get('choices') or pending.get('awaiting_choice_close'):
            return None
        confirmed = bool(pending.get('confirmed')) or getattr(self, 'card_confirmation', None) is not None
        if not self.native_session.can_observe_move(before, action, known_menu, confirmed_card=confirmed):
            return None
        if saved := pending.get('move_cards'):
            if known_menu is not None and self.native_session.move_deck is not None:
                return known_menu
            return self.native_session.bind_observed_move_cards(before, action, saved, confirmed_card=confirmed)
        if known_menu is not None and pending.get('choice_progress'):
            return None

        matcher = load_formation_thumbnail_matcher()
        plan = self.loadout.idol.plan
        found = {}
        offset = 0 if low_move_layout(image) else None
        complete = known_menu is not None and self.native_session.unread_formation_cards == 0
        count = len(known_menu.cards) if complete else len(CHOICE_BOXES)
        for slot in range(min(count, len(CHOICE_BOXES))):
            try:
                box = hif_choice_grid(image, expected_count=len(CHOICE_BOXES), target_slot=slot,
                                      scroll_offset=offset)[slot]
            except ValueError:
                # A clipped or occluded cell does not renumber later physical slots.
                continue
            card = (self._move_thumbnail(image, box) if complete
                    else matcher.identify_visible_target(image, box, plan))
            if card:
                found[str(slot)] = card
        if not found:
            return None
        menu = self.native_session.bind_observed_move_cards(before, action, found, confirmed_card=confirmed)
        if menu is not None and self.native_session.move_deck is not None:
            pending['move_cards'] = found
            if record is getattr(self, 'pending_record', None):
                self.write_pending_record()
        return menu

    def scoped_card_id(self, image, box, candidates, plan, *, dimmed):
        """Resolve artwork within the observed deck with the normal match cutoffs."""
        candidates = frozenset(int(cid) for cid in candidates if cid.isdecimal())
        if not candidates:
            return None
        x, y, width, height = box
        crop = image[y:y + height, x:x + width]
        if dimmed:
            crop = cv2.convertScaleAbs(crop, alpha=1.85)
        local_box = (0, 0, width, height)
        gallery = self.art.gallery
        hits = gallery.search(self.art.embedder.embed(crop, local_box),
                              eligible_card_ids=candidates)
        if (len(hits) < 2 or hits[0].similarity < .70
                or hits[0].similarity - hits[1].similarity < .05):
            return None
        upgraded = gallery.infer_upgrade_state(crop, local_box, hits[0],
            source_color_order=self.art.embedder.source_color_order,
            maximum_distance=self.art.upgrade_maximum_distance, minimum_margin=self.art.upgrade_minimum_margin)
        try:
            return resolve_card_identity(hits, plan=plan, upgraded=upgraded).card_id
        except ValueError:
            return None

    def card_id(self, image, box, slot, *, visible_right=None, possible_forms=None, dimmed=False):
        primary = self._gkh_card_id(image, box, slot, visible_right=visible_right,
                                    possible_forms=possible_forms, dimmed=dimmed)
        if primary is not None and (possible_forms is None or primary in possible_forms):
            return primary
        if box[2] == box[3]:
            return None  # Square choice cells have their own artwork and grade reader.
        return self.hiro_card_id(image, box, slot, possible_forms=possible_forms)

    def _hand_frame(self, image):
        from .hand import HandFrame

        frame = getattr(self, '_exam_hand_frame', None)
        sequence = getattr(self, 'sequence', None)
        if frame is None or frame.image is not image or frame.sequence != sequence:
            frame = self._exam_hand_frame = HandFrame(image, sequence)
        return frame

    def hand_evidence(self, image):
        """Already read positions only. Never capture or request OCR for a diagnostic."""
        frame = getattr(self, '_exam_hand_frame', None)
        if frame is None or frame.image is not image or frame.sequence != getattr(self, 'sequence', None):
            return ()
        return frame.evidence()

    def _supplement_hand_slot(self, image, box, slot):
        if image is None:
            return read_hiro_hand_slot(image, box, slot, self.ocr)
        frame = self._hand_frame(image)
        key = slot, tuple(box)
        if key not in frame.supplements:
            frame.supplements[key] = read_hiro_hand_slot(image, box, slot, self.ocr)
        return frame.supplements[key]

    def read_hand_strip(self, image):
        frame = self._hand_frame(image)
        if not frame.strip_read:
            frame.strip = read_exam_hand_strip(self.context, image)
            frame.strip_read = True
        return frame.strip

    def live_hand_titles(self, image, boxes):
        if not boxes or not getattr(self, 'shared_exam', False):
            return {}, frozenset(), {}
        result = self.read_hand_strip(image)
        rows = getattr(result, 'all_results', ()) or ()  # Includes titles when the SELECT filter has no hit.
        cards = self.kernel.cards
        cached = getattr(self, '_hand_title_catalog', None)
        if cached is None or cached[0] is not cards:
            titles = {}
            for cid, card in cards.items():
                key = self.normalize_hand_title(card.name)
                titles.setdefault(key, set()).add(cid)
            cached = self._hand_title_catalog = cards, titles
        titles = cached[1]
        from .hand import bind_titles

        frame = self._hand_frame(image)
        frame.set_layout(boxes, rows)

        def tracked_forms():
            session = getattr(self, 'native_session', None)
            yield from self.deck_ids
            if session is not None:
                yield from session.drawable_card_forms()

        def recrop(unresolved):
            if frame.crops is None:
                frame.crops = {slot: self.ocr(np.ascontiguousarray(crop), only_rec=True)
                               for slot, crop in exam_hand_title_crops(image, boxes) if slot in unresolved}
            return frame.crops

        return bind_titles(boxes, rows, titles, normalize=self.normalize_hand_title,
                           family=lambda cid: cards[cid].base_card_id or cid,
                           tracked_forms=tracked_forms, recrop=recrop,
                           image=image if getattr(self, 'native_rules', None) is not None else None)

    def normalize_hand_title(self, text):
        return normalize_upgrade_title(compact_ocr_text(text).strip('[]'),
                                       exact_grade=getattr(self, 'native_rules', None) is not None)

    def prefer_live_hand_title(self, artwork, title):
        if title is None or artwork is None or title == artwork:
            return title or artwork
        a, b = self.kernel.cards[artwork], self.kernel.cards[title]
        # A clipped suffix cannot downgrade a form independently supported by the artwork reader.
        if (a.base_card_id or artwork) == (b.base_card_id or title) and a.name.count('+') > b.name.count('+'):
            return artwork
        return title

    def hiro_visible_grade(self, image, box, slot, card):
        if self.native_rules is None:
            return None
        row = self._supplement_hand_slot(image, box, slot)
        if not row or (grade := row.get('plus')) is None or row.get('upgrade') != grade:
            return None
        return grade if card in self.native_rules.cards.get((row.get('card_id'), grade), ()) else None

    def read_live_hand_form(self, image, box, slot, artwork, title):
        preferred = self.prefer_live_hand_title(artwork, title)
        if title is not None and title != preferred and self.hiro_visible_grade(image, box, slot, title) is not None:
            preferred = title
        frame = self._hand_frame(image)
        changed = frame.record(slot, box, artwork, title, preferred)
        if (changed and artwork is not None and title is not None and artwork != title
                and callable(getattr(self, 'log', None))):
            from dataclasses import asdict

            self.log(dict(event='idol_road_hand_form_conflict', frame_id=getattr(self, 'frame_id', None),
                          **asdict(frame.slot_evidence(slot))))
        return preferred

    def hiro_card_id(self, image, box, slot, *, possible_forms=None, require_artwork=False):
        row = self._supplement_hand_slot(image, box, slot)
        if (not row or not row.get('card_id')
                or (require_artwork and row.get('source') not in ('art', 'art+name'))):
            return None
        identifier, grade = row['card_id'], row['upgrade']
        if row.get('plus') != grade:
            return None
        forms = getattr(getattr(self, 'native_rules', None), 'cards', None)
        if forms is None:
            # The Python policy uses the same master IDs but has no native inverse index.
            if not row.get('name'):
                return None
            forms = {}
            for cid, card in self.kernel.cards.items():
                if card.name.rstrip('+') != row['name'].rstrip('+'):
                    continue
                try:
                    form = _wire_card(self.kernel, cid, card.name.endswith('+'), native=True)
                except ValueError:
                    continue
                forms.setdefault(form, []).append(cid)
        if grade is None and possible_forms is None:
            session = self.native_session
            if session is not None and session.unread_formation_cards == 0:
                possible_forms = session.drawable_card_forms()
            elif self.unread_formation_cards == 0 and self.deck_ids:
                possible_forms = self.deck_ids
            else:
                return None
        candidates = {cid for (wire, count), local in forms.items() if wire == identifier
                      and (grade is None or grade == count) for cid in local}
        if possible_forms is not None:
            candidates.intersection_update(possible_forms)
        elif len(candidates) > 1:
            session = self.native_session
            known = session.drawable_card_forms() if session is not None else self.deck_ids
            candidates.intersection_update(known)
        return next(iter(candidates)) if len(candidates) == 1 else None

    def estimate_occluded_upgrades(self, image, boxes, hand, turns):
        """Use Hiro's tracked-form fallback after the physical card family is read."""
        rules = self.native_rules
        if rules is None or None not in hand:
            return hand, frozenset()
        unknown = {}
        for slot, cid in enumerate(hand):
            if cid is not None:
                continue
            row = self._supplement_hand_slot(image, boxes[slot], slot)
            if row and row.get('card_id') and row.get('upgrade') is None and row.get('plus') is None:
                unknown[slot] = row['card_id']
        if not unknown:
            return hand, frozenset()

        from .hand import estimate_covered_forms

        session = self.native_session
        resolved, estimates = estimate_covered_forms(hand, unknown, catalog=rules.cards,
            counts=session.drawable_card_counts() if session is not None else None,
            deck_ids=self.deck_ids if session is None else (),
            previous=self.live_screen.observation if self.live_screen is not None else None, turns=turns)
        if image is not None:
            frame = self._hand_frame(image)
            for slot in estimates:
                frame.record(slot, boxes[slot], None, None, resolved[slot], estimated=True)
        return resolved, estimates

    def fill_hiro_hand_slots(self, image, raw, controls):
        """Repair measured suffixes and supply artwork only for unread screen slots."""
        hand = raw.get('hand') or ()
        check_grades = any((row.get('plus') or 0) >= 2 for row in hand)
        if (raw.get('hand_layout') != 'ok' or len(hand) != len(controls)
                or not check_grades and all(row.get('card_id') for row in hand)):
            return raw
        if any(row.get('slot') != slot or control is None or (row.get('box') and (
            abs(control.rect.x1 - row['box'][0]) > 26 or abs(control.rect.y1 - row['box'][1]) > 24))
            for slot, (row, control) in enumerate(zip(hand, controls, strict=True))):
            return raw
        if check_grades:
            from agent.production.vision import hif

            from ..exam_hand import correct_full_grade
            fixed = [correct_full_grade(hif, image, control.letter,
                     controls[i + 1].letter.center.x if i + 1 < len(controls) else None, row)
                     for i, (row, control) in enumerate(zip(hand, controls, strict=True))]
            if any(old is not new for old, new in zip(hand, fixed, strict=True)):
                hand = fixed
                raw = {**raw, 'hand': fixed}
            if all(row.get('card_id') for row in hand):
                return raw
        plan_types = {f'ProducePlanType_Plan{code - 1}': PlanType(name) for name, code in PLAN_CODES.items()}
        visible = {plan_types[row['plan']] for row in hand if row.get('plan') in plan_types}
        if self.loadout is not None:
            visible.add(self.loadout.idol.plan)
        if len(visible) > 1:
            return raw
        art = getattr(self, 'art', None) or getattr(self, '_screen_hand_art', None)
        if art is None:
            try:
                art = self._screen_hand_art = self._art()
            except (ImportError, OSError, ModelIntegrityError):
                return raw
        catalogs = getattr(self, '_screen_hand_catalogs', None)
        if catalogs is None:
            catalogs = self._screen_hand_catalogs = {}
        from agent.production.vision import cards
        result = list(hand)
        for slot, (row, control) in enumerate(zip(hand, controls, strict=True)):
            if row.get('card_id'):
                continue
            letter = control.letter
            left, top = letter.center.x - 96, letter.y1 - 200
            next_left = controls[slot + 1].letter.center.x - 96 if slot + 1 < len(controls) else image.shape[1]
            width = min(192, image.shape[1] - left)
            if left < 0 or top < 0 or width < 1:
                continue
            forms = set()
            for plan in visible or PlanType:
                if plan not in catalogs:
                    try:
                        catalogs[plan] = SimpleNamespace(cards=read_exam_card_catalog(plan, native=True))
                    except (ImportError, OSError, ValueError):
                        return raw
                kernel = catalogs[plan]
                cid = self._gkh_card_id(image, (left, top, width, 248), slot,
                    visible_right=next_left if next_left < left + width - 4 else None,
                    dimmed=not row.get('available'), screen_catalog=(plan, kernel.cards, art))
                definition = kernel.cards.get(cid)
                if definition is not None:
                    try:
                        forms.add(_wire_card(kernel, definition.card_id, definition.name.endswith('+'), native=True))
                    except ValueError:
                        continue
            if len(forms) == 1:
                version = cards.card_version(*next(iter(forms)))
                if version is not None:
                    result[slot] = {**row, **cards.card_summary(version), 'source': 'gkh-hand'}
        if all(new is old for new, old in zip(result, hand, strict=True)):
            return raw
        return {**raw, 'hand': result, 'unrecognized_cards': sum(not row.get('card_id') for row in result)}

    def _gkh_card_id(self, image, box, slot, *, visible_right=None, possible_forms=None, dimmed=False,
                     screen_catalog=None):
        if screen_catalog is None:
            plan, cards, art = self.loadout.idol.plan, self.kernel.cards, self.art
            deck_ids, session = self.deck_ids, getattr(self, 'native_session', None)
        else:
            plan, cards, art = screen_catalog
            deck_ids, session = (), None
        plan = plan.value.lower()
        from .hand import clipped_matches, hand_title_region

        title_roi, covered_center = hand_title_region(box, visible_right)

        def read_form(card_id):
            # Hiro reads the visible title suffix separately from the artwork.
            definition = cards.get(card_id)
            upgrade = getattr(definition, 'upgrade_card_id', None)
            if (upgrade in cards and isinstance(image, np.ndarray)
                    and title_roi[2] > 0 and (possible_forms is None or upgrade in possible_forms)
                    and (detect_live_upgrade_marker(image, slot, box=title_roi).upgraded
                         or read_hiro_upgrade_suffix(image, title_roi, center_x=covered_center))):
                return upgrade
            return card_id

        prediction = art.classify(image, CandidateBox(slot, tuple(box)), frame_id=self.frame_id,
            plan=plan, acceptance_threshold=.70, min_margin=.05)
        if prediction.accepted:
            from ..idol_road_formation import gallery_hand_id

            card_id = read_form(prediction.card_id if box[2] == box[3] else gallery_hand_id(prediction.card_id, cards, plan))
            if (not deck_ids and card_id in cards
                    or prediction.card_id in deck_ids or card_id in deck_ids
                    or (possible_forms is not None and card_id in possible_forms)) and (
                    possible_forms is None or card_id in possible_forms):
                return card_id
        matched = None
        if isinstance(image, np.ndarray):
            known = possible_forms if possible_forms is not None else deck_ids
            matched = self.scoped_card_id(image, box, known, plan, dimmed=dimmed)
            # A close global art tie still needs Hiro's title cross-check,
            # even when the smaller deck slice returns a single hit.
            if matched and (visible_right is not None or getattr(prediction, 'reason', '') != 'below_margin_threshold'):
                return read_form(matched)

        if box[2] == box[3]:
            return matched  # No hand title or corner badge is calibrated for this list.

        def normalized(text):
            # Hiro normalizes width before comparing OCR text to master names.
            return self.normalize_hand_title(text)

        rows = self.ocr(image, roi=title_roi) if title_roi[2] > 0 else ()
        titles = {normalized(row.text) for row in rows if row.text}
        if len(rows) > 1:
            # Hiro combines the fragments of one card's cropped name strip.
            titles.add(normalized(''.join(row.text for row in sorted(rows, key=lambda row: row.box[0]))))
        if visible_right is not None:
            def match_known(known):
                return clipped_matches(titles, known, cards=cards, normalize=normalized,
                                       fold=fold_card_ocr_title, constrained=possible_forms is not None)

            candidates = set()
            if titles and possible_forms is None and session is not None:
                # The live zones can include a form learned or changed since formation.
                candidates = match_known(session.drawable_card_forms())
            if not candidates:
                known = possible_forms if possible_forms is not None else deck_ids
                candidates = match_known(known)
            if len(candidates) == 1:
                return next(iter(candidates))
            if candidates or possible_forms is not None:
                return None
        candidates = [card_id for card_id, definition in cards.items() if normalized(definition.name) in titles
                      and (possible_forms is None or card_id in possible_forms)]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates and titles:
            folded = {fold_card_ocr_title(title) for title in titles}
            candidates = [cid for cid, card in cards.items()
                          if fold_card_ocr_title(normalized(card.name)) in folded
                          and (possible_forms is None or cid in possible_forms)]
            if len(candidates) == 1:
                return candidates[0]
        if matched:
            return read_form(matched)
        return (read_form(prediction.card_id) if possible_forms is None and prediction.accepted
                 and prediction.card_id in cards else None)

    def read_overlapping_hand(self, image, fresh, branches):
        """Resolve a clipped title from the forms that can be present after the action."""
        frame = fresh.observation
        forms = Counter()
        for branch in branches:
            state = branch.state
            if (not state.terminal and state.pending_choice is None
                    and (state.turns_remaining, state.stamina, state.genki) == (frame.turns, frame.stamina, frame.genki)
                    and len(state.deck.hand) == len(frame.hand)):
                forms |= Counter(card.card_id for card in state.deck.hand)
        return self.read_overlapping_forms(image, fresh, forms)

    def read_overlapping_forms(self, image, fresh, forms, *, survivors=()):
        if not forms:
            return fresh
        frame = fresh.observation
        hand = list(frame.hand)
        known = set(forms)
        titles, explicit_upgrades, prefixes = self.live_hand_titles(image, fresh.boxes)
        retained_slots = set()
        for slot, candidate in enumerate(survivors):
            prefix = prefixes.get(slot)
            if slot in frame.estimated_upgrade_slots and slot not in explicit_upgrades and slot not in titles:
                # ScreenTracker estimated the grade, not the family. A narrow
                # crop must not replace a known artwork with a different card.
                card = hand[slot]
                if self.hiro_card_id(image, fresh.boxes[slot], slot, possible_forms={card},
                                     require_artwork=True) == card:
                    if self.hiro_card_id(image, fresh.boxes[slot], slot, possible_forms={candidate},
                                         require_artwork=True) == candidate:
                        hand[slot] = candidate
                    if hand[slot] in known:
                        retained_slots.add(slot)
                        continue
            if not prefix:
                continue
            cards = self.kernel.cards
            name = self.normalize_hand_title(cards[candidate].name)
            title = titles.get(slot)
            if title not in (None, candidate) and (slot in explicit_upgrades
                    or (cards[title].base_card_id or title) != (cards[candidate].base_card_id or candidate)):
                continue
            if name.startswith(prefix) and self.hiro_card_id(
                    image, fresh.boxes[slot], slot, possible_forms={candidate}, require_artwork=True) == candidate:
                hand[slot] = candidate
                retained_slots.add(slot)
        if isinstance(forms, Counter) and (excess := Counter(hand) - forms):
            unused = forms - Counter(hand)
            repairs = {}
            for slot, card in enumerate(hand):
                if slot in retained_slots or card not in excess or card not in known:
                    continue
                replacement = self.hiro_card_id(image, fresh.boxes[slot], slot, possible_forms=unused)
                if replacement is not None and self.prefer_live_hand_title(replacement, titles.get(slot)) == replacement:
                    repairs[slot] = replacement
            # Each repaired occurrence needs its own visual evidence and space in the observed zones.
            if Counter(hand[slot] for slot in repairs) <= excess and Counter(repairs.values()) <= unused:
                for slot, card in repairs.items():
                    hand[slot] = card
        for slot, box in enumerate(fresh.boxes):
            if slot in retained_slots:
                continue
            right = fresh.boxes[slot + 1][0] if slot + 1 < len(fresh.boxes) else None
            clipped = right is not None and right < box[0] + box[2] - 4
            if isinstance(forms, Counter):
                other = Counter(hand)
                other[hand[slot]] -= 1
                admissible = set(forms - other)
            else:
                admissible = known
            if hand[slot] not in known:
                read = self.card_id
            elif clipped and hand[slot] in admissible:
                read = self._gkh_card_id
            else:
                continue
            card = read(image, box, slot, visible_right=right if clipped else None,
                        possible_forms=admissible, dimmed=slot not in frame.playable)
            if card is not None:
                hand[slot] = self.prefer_live_hand_title(card, titles.get(slot))
        confirmed = frozenset(slot for slot in explicit_upgrades if hand[slot] == titles[slot])
        estimated = frame.estimated_upgrade_slots - confirmed
        if image is not None:
            self._hand_frame(image).reconcile(fresh.boxes, hand, estimated)
        return replace(fresh, observation=replace(frame, hand=tuple(hand), explicit_upgrade_slots=confirmed,
            estimated_upgrade_slots=estimated))

    def hand_boxes(self, image):
        result = self.recognition('ProduceRecognitionCards', image)
        rows = result.all_results if result else ()
        expanded = [SimpleNamespace(box=row.box, score=row.score, label='cards') for row in rows
                    if row.label in ('cards', 'suggestions', 'useless')]
        boxes = tuple(tuple(box) for box, _ in self._hif_card_boxes(expanded))
        playable = tuple(i for i, box in enumerate(boxes) if any(
            row.label in ('cards', 'suggestions') and self._hif_duplicate_box(box, row.box) for row in rows))
        anchored = anchor_exam_hand(image, rows, self,
                                    recover_bright_cards=getattr(self, 'algorithm', None) == 'recorded')
        if anchored is not None:
            boxes = tuple(row.box for row in anchored)
            self._hand_frame(image).set_layout(boxes)
            return boxes, tuple(i for i, row in enumerate(anchored) if row.label != 'useless')
        return boxes, playable

    def read_progress_signature(self, image, *, screen=None):
        """Read Hiro's round, HUD numbers and hand positions without identifying the cards."""
        if screen is not None:
            live = screen.observation
            hud, boxes = (live.turns, live.stamina, live.genki), screen.boxes
        else:
            turns = self.remaining_turns(image)
            if turns is None:
                return None
            boxes, _ = self.hand_boxes(image)
            if not boxes and not self.recognition('ProduceRecognitionNoCards', image):
                return None
            hud = turns, self.read_stamina(image), self.read_genki(image)
        return hud, tuple((_center(box)[0] // 8, (box[1] + box[3]) // 8) for box in boxes)

    def is_trouble_card(self, card_id):
        return getattr(self.kernel.cards.get(card_id), 'card_type', None) == 'trouble'

    @staticmethod
    def _hif_has_select(context, image, box):
        if CardGeometry._hif_has_select(context, image, box):
            return True
        markers, _ = read_exam_select_markers(context, image)
        return any(abs(_center(marker)[0] - _center(box)[0]) <= 70 for marker in markers)

    def remaining_turns(self, image):
        return hud.read_turns(self, image, read_entry_turn(self.context, image))

    def read_status_value(self, image, roi, *, percent, turns=False):
        from agent.production.vision import status as vision_status

        expected = r'^\s*\d{1,3}\s*[%％]\s*$' if percent else r'^\s*\d{1,3}\s*$'
        status = vision_status if turns else None
        if status is not None:
            expected = [expected, r'^\s*[0-9０-９ろOolI|S]{1,2}\s*ターン\s*$']
        values = set()
        for row in self.ocr(image, roi=roi, expected=expected):
            if row.score < .95:
                continue
            text = compact_ocr_text(row.text)
            if status is not None and (duration := status._turns_from_text(text)) is not None:
                values.add(duration)
            else:
                match = re.fullmatch(r'(\d{1,3})%' if percent else r'(\d{1,3})', text)
                if match is not None:
                    values.add(int(match[1]))
        return next(iter(values)) if len(values) == 1 else None

    def read_live_drinks(self, image, blocked_slot=None):
        observed = tuple(self.drink_reader.read_slots(image))
        if (evidence := hud.current_hud(self, image)) is not None:
            evidence.fields['drink_slots'] = hud.Reading(tuple(
                (row['state'], row.get('drink_id'), row.get('available')) for row in observed), 'drink_icons')
        occupied = {}
        complete = True
        for slot, row in enumerate(observed):
            if row['state'] == 'OCCUPIED':
                occupied[slot] = row
            elif row['state'] == 'UNKNOWN':
                if self.live_screen is None or slot == blocked_slot:
                    return None
                complete = False
                previous = self.live_screen.drinks.get(slot)
                if previous is not None:
                    # The current action did not touch this bottle. Keep its identity
                    # in the observation but require a readable icon before using it.
                    occupied[slot] = dict(previous, available=False)
        return occupied if complete else _PartialDrinks(occupied)

    def read_audition_attribute(self, image, roi):
        labels = self.ocr(image, roi=roi, expected=r'ボーカル|ダンス|ビジュアル')
        names = dict(zip(('ボーカル', 'ダンス', 'ビジュアル'), ATTRIBUTES, strict=True))
        found = {attr for row in labels for name, attr in names.items() if name in compact_ocr_text(row.text)}
        return next(iter(found)) if len(found) == 1 else None

    def observe_live(self, image, *, blocked_drink_slot=None, bound_slot=None):
        if bound_slot is not None:
            # A single-target proof must never populate the decision or feedback cache.
            return self._read_live(image, blocked_drink_slot, bound_slot=bound_slot)
        if image is not getattr(self, 'image', None):
            return hud.observe_hud(self, image, blocked_drink_slot)
        basis = self.live_screen
        cached = self._live_reads.get(blocked_drink_slot)
        if cached is not None and cached[0] is basis:
            return cached[1]
        observed = hud.observe_hud(self, image, blocked_drink_slot)
        self._live_reads[blocked_drink_slot] = basis, observed
        return observed

    def _read_live(self, image, blocked_drink_slot, *, bound_slot=None):
        skip = self.target('ProduceRecognitionSkipRound', image, HIF_SKIP_RECOGNITION)
        if skip is None and (battle_choice_buttons(image) or battle_dialog_header(image) is not None):
            return None
        boxes, playable = self.hand_boxes(image)
        if not hand_row_ready(boxes):
            return None
        if not boxes and not self.recognition('ProduceRecognitionNoCards', image):
            return None
        # The hand reader also binds the turn, attribute, score and resources.
        # A second independent health icon is not part of Hiro's playable test.
        return self._read_hand_frame(image, blocked_drink_slot, skip, boxes, playable, bound_slot)

    def _faded_hand_form(self, image, boxes, slot):
        """Cross-check an incomplete name on a white-flashed card using only this frame."""
        left, top, width, height = boxes[slot]
        if slot + 1 < len(boxes) and boxes[slot + 1][0] < left + width - 4:
            return None
        catalog = getattr(self, '_hand_title_catalog', None)
        if not catalog or catalog[0] is not self.kernel.cards:
            return None
        rows = getattr(self.read_hand_strip(image), 'all_results', ()) or ()
        titles = [row for row in rows if row.score >= .90 and left <= row.box[0]
                  and row.box[0] + row.box[2] <= left + width
                  and top + height - 40 <= row.box[1] + row.box[3] / 2 <= top + height]
        if len(titles) != 1 or titles[0].score < .95:
            return None
        text = self.normalize_hand_title(titles[0].text or '')
        stem = text.rstrip('+')
        if len(stem) < 4 or text == stem or text in catalog[1]:
            return None
        forms = {cid for name, ids in catalog[1].items() if name.endswith(text) for cid in ids}
        if len(forms) != 1:
            return None
        # The flash lifts even the dark pixels. Ignore the rounded border and
        # stretch only the artwork copy, keeping the original upgrade glyphs.
        crop = image[top:top + height, left:left + width]
        inside = crop[5:-5, 5:-5]
        if not inside.size:
            return None
        black = int(np.percentile(inside, 1))
        if not 128 <= black < 255:
            return None
        roi = (left + 4, top + height - 36, width - 8, 36)
        if read_hiro_upgrade_suffix(image, roi) != len(text) - len(stem):
            return None
        art = cv2.convertScaleAbs(cv2.subtract(crop, (black, black, black, 0)), alpha=255 / (255 - black))
        matched = self.scoped_card_id(art, (0, 0, width, height), self.deck_ids,
                                      self.loadout.idol.plan.value.lower(), dimmed=False)
        return matched if matched in forms else None

    def _read_hand_frame(self, image, blocked_drink_slot, skip, boxes, playable, bound_slot=None):
        from agent.production.vision import region_cache as vision_region_cache

        attribute, score = self.read_exam_position(image)
        turns = self.remaining_turns(image)
        stamina = self.read_stamina(image)
        genki = self.read_genki(image)
        if None in (turns, stamina, genki, attribute, score) or score < 0:
            return None
        hand = tuple(self.card_id(image, box, i, dimmed=i not in playable, visible_right=boxes[i + 1][0]
                     if i + 1 < len(boxes) and boxes[i + 1][0] < box[0] + box[2] - 4 else None)
                     for i, box in enumerate(boxes))
        recovered = getattr(self, '_recovered_hand', None)
        if (recovered is not None and (turns, stamina, genki, score) == recovered[0]
                and len(hand) == len(recovered[1]) and hand != recovered[1]):
            # Hiro can recover a hidden upgrade from the same visible card's
            # tracked form, including when the artwork reader guessed the base.
            hand = tuple(cid if cid == expected else (
                         self.hiro_card_id(image, boxes[slot], slot, possible_forms={expected}) or cid)
                         for slot, (cid, expected) in enumerate(zip(hand, recovered[1], strict=True)))
        titles, explicit_upgrades, _ = self.live_hand_titles(image, boxes)
        if None in hand and getattr(self, 'algorithm', None) == 'recorded' and hand_row_ready(boxes):
            for slot, cid in enumerate(hand):
                if cid is None and slot not in titles and (found := self._faded_hand_form(image, boxes, slot)):
                    titles[slot] = found
                    explicit_upgrades = explicit_upgrades | {slot}
        hand = tuple(self.read_live_hand_form(image, boxes[i], i, cid, titles.get(i)) for i, cid in enumerate(hand))
        hand, estimated_upgrades = self.estimate_occluded_upgrades(image, boxes, hand, turns)
        if None in hand:
            if (bound_slot is None or self.algorithm != 'recorded' or not 0 <= bound_slot < len(hand)
                    or hand[bound_slot] is None):
                return None
        # Hiro treats Trouble cards as playable despite their naturally gray art.
        playable = tuple(i for i, cid in enumerate(hand)
                         if i in playable or cid is not None and self.is_trouble_card(cid))
        visible_bottles = self.read_live_drinks(image, blocked_drink_slot)
        if visible_bottles is None:
            return None
        drinks = tuple((i, row['drink_id']) for i, row in visible_bottles.items())
        available = tuple(i for i, row in visible_bottles.items() if row['available'] is True)
        # A crop for the recovery number is not evidence that SKIP is visible.
        x, y, width, _ = skip or HIRO_SKIP_BOX
        recovery = self.numbers(image, (x + 13, y + 9, width - 26, 33))
        inferred = recovery is None and isinstance(self.kernel, TowerCardKernel)
        if inferred:
            recovery = tower_skip_recovery()
        statuses = read_tower_status_values(image, self.read_status_value)
        if (evidence := hud.current_hud(self, image)) is not None:
            evidence.fields['skip_recovery'] = hud.Reading(recovery, 'tower_rule' if inferred else 'skip_button',
                                                          inferred)
            evidence.fields['status_glyphs'] = hud.Reading(tuple(statuses.items()) or None, 'glyphs')
        status_slots = ()
        if getattr(self, 'shared_exam', False):
            cache = getattr(self, '_hiro_status_cache', None)
            if cache is None:
                cache = self._hiro_status_cache = vision_region_cache.RegionCache()
            status_slots = read_hiro_statuses(image, self.ocr, cache=cache)
            status_slots = hud.stance_slots(self, image, status_slots, cache=cache)
            statuses.update(hiro_primary_statuses(status_slots))
            if extra := hud.missing_status_values(self, image, status_slots, statuses):
                statuses.update(extra)
                if evidence is not None:
                    evidence.fields['status_counters'] = hud.Reading(tuple(extra.items()), 'slot_ocr')
        observation = TowerFrame(self.frame_id, turns, attribute, score, stamina, genki,
            hand, drinks, playable, available, skip_recovery=recovery, statuses=tuple(statuses.items()),
            status_slots=status_slots, estimated_upgrade_slots=estimated_upgrades, explicit_upgrade_slots=frozenset(
                slot for slot in explicit_upgrades if hand[slot] == titles[slot]))
        return ExamScreen(observation, boxes, skip, visible_bottles)

    def play_card(self, slot, *, before=None, action=None):
        dispatch_image = None

        def current_target(image):
            nonlocal dispatch_image
            if (ready := self.current_card_target(image, self.live_screen, slot)) is not None:
                dispatch_image = image
                return ready
            return self.reobserve_pending(image, before, action)

        ready = self.poll(current_target, 'current-card-target')
        if isinstance(ready, ExamReobserved):
            return ready
        first, slot, target = ready

        def selected(image):
            boxes, _ = self.hand_boxes(image)
            current = [box for box in boxes if abs(_center(box)[0] - _center(target)[0]) <= self.HIF_PREVIEW_X_TOLERANCE
                       and self._hif_has_select(self.context, image, box)]
            return (current[0] if len(current) == 1 else None), bool(current)

        def stopped():
            return self.context.tasker.stopping

        def retry_target(image):
            nonlocal target
            anchor = first
            if dispatch_image is not None:
                # Hiro compares against the frame used for the first click.
                anchor = replace(first, observation=replace(first.observation,
                    stamina=self.read_stamina(dispatch_image), genki=self.read_genki(dispatch_image)))
            retried = self.retry_selection_target(image, anchor, slot)
            if retried is not None:
                target = retried
            return retried

        def observe_selection(image):
            return selected(image)[0] or self.reobserve_pending(image, before, action, first_tap=True)

        def refresh():
            if not stopped():
                image = self.capture()
                return observe_selection(image) or self.reobserve_no_effect(before, action, self.observe_live(image))
            return None

        def reconcile():
            if self.native_session is None or before is None or stopped():
                raise ExamNoProgress('idol_road_no_progress:target-select')
            return ExamFeedback(observe_selection, refresh).wait(self.poll, 'target-select')

        def tap(box, *, purpose):
            recorded = purpose == 'confirm-card' and getattr(self, 'algorithm', None) == 'recorded'
            kwargs = {}
            point = _center(box)

            def current(image):
                if battle_choice_buttons(image) or battle_dialog_header(image) is not None:
                    return False
                if purpose == 'confirm-card':
                    found = selected(image)[0]
                    if not covers_point(found, point):
                        return False
                    boxes, playable = preview_hand_boxes(image, self, *self.hand_boxes(image), slot=slot,
                                                        count=len(first.boxes))
                    if len(boxes) != len(first.boxes) or slot not in playable or not covers_point(boxes[slot], point):
                        return False
                    if self._hif_card_is_raised(found):
                        return (self.remaining_turns(image) == first.observation.turns
                                and _raised_card_matches(self, image, boxes, slot, first.observation.hand[slot]))
                ready = self.current_card_target(image, first, slot)
                return ready is not None and ready[1] == slot and covers_point(ready[2], point)

            if getattr(self.click, 'replay_guard', False) is True and getattr(self, 'algorithm', None) == 'recorded':
                kwargs['revalidate'] = current
            job = self.click(point, purpose=purpose, **kwargs)
            if purpose == 'confirm-card':
                self.card_confirmation = (
                    RecordedCardConfirmation(tuple(box), time.monotonic(), job, self.frame_id)
                    if recorded else ExamCardConfirmation(tuple(box), time.monotonic()))

        return select_exam_card(target, tap=tap,
                                capture=self.capture, stopping=stopped, read_select=selected,
                                retry_target=retry_target, reconcile=reconcile)

    def reobserve_pending(self, image, before, action, *, first_tap=False):
        if self.native_session is None or before is None or before.decision_kind is not DecisionKind.LIVE:
            return None
        fresh = self.observe_live(image)
        if fresh is None:
            return None
        previous = self.live_screen.observation
        frame = fresh.observation
        if self.same_live(fresh, self.live_screen) and (frame.playable, frame.available_drinks) == (
                previous.playable, previous.available_drinks):
            return None
        step = None
        turn_item = None
        appended = extended = None
        settling_draw = False
        followup = None
        if first_tap:
            # A first tap can itself play a card. Only report it if the resulting
            # position is supported independently of an automatic turn advance.
            step = self.native_session.observe_frame(before, action, frame)
            candidate = self.native_session.candidate
            played_delta = self.native_session.observed_delta if step is not None else {}
            resources = {'stamina', 'genki'}
            played_values_match = step is not None and resources.isdisjoint(played_delta)
            same_origin = previous.frame_id == before.snapshot_id
            if not same_origin and getattr(self, 'algorithm', None) == 'gakumas-engine':
                # MaaExam.refresh_live retains the decision ID on an exact
                # preflight reread but stores the newer physical frame.
                seen = self.native_session.creation_preflight
                same_origin = (before.snapshot_id in seen and previous.frame_id in seen
                               and frame.frame_id not in seen
                               and previous.hand == tuple(c.card_id for c in before.state.deck.hand)
                               and (previous.turns, previous.stamina, previous.genki, previous.score) ==
                               (before.state.turns_remaining, before.state.stamina, before.state.genki, before.state.score))
            # An action granting another play can never produce the new deal
            # by itself. Try the automatic turn independently of that trial.
            compare_turn = (action.kind is ActionKind.PLAY_CARD and self.card_confirmation is None and same_origin
                            and frame.frame_id != previous.frame_id and frame.turns == previous.turns - 1
                            and not self.native_session.choice_receipts and self.native_session.move_deck is None
                            and self.native_session.creation_receipt is None)
            if (not played_values_match and action.kind is ActionKind.PLAY_CARD and self.card_confirmation is None
                    and frame.turns == previous.turns):
                if step is None and frame.genki > previous.genki:
                    turn_item = self.native_session.late_turn_item(before, action, previous, frame)
                elif (len(frame.hand) > len(previous.hand)
                      and (late_deal := getattr(self, '_late_hif_deal', None)) is not None):
                    settling_draw = (frame.frame_id != previous.frame_id
                                     and self.native_session.settling_draw_effects(previous, frame))
                    # A simulated redraw can reproduce the same names yet
                    # fail to explain the missing block from the chosen card.
                    if ((step is None and frame.stamina == previous.stamina)
                            or (settling_draw and (step is None or played_delta.get('genki', 0) < 0))):
                        appended = late_deal(previous, fresh, image=image)
                if (step is None and turn_item is None and appended is None and same_origin
                        and frame.hand != previous.hand and not self.native_session.choice_receipts
                        and self.native_session.move_deck is None and self.native_session.creation_receipt is None
                        and (deal := getattr(self, '_late_extended_deal', None)) is not None):
                    extended = deal(image, before, fresh)
                if turn_item is not None or appended is not None or extended is not None:
                    _, selected = read_exam_select_markers(self.context, image, read_strip=self.read_hand_strip)
                    if selected:
                        return None
                    if extended is not None:
                        request, fresh = extended
                        self.accept_live_screen(fresh, request)
                        return ExamReobserved(request, dispatch_no_effect=True)
                    if appended is not None:
                        fresh, frame = appended, appended.observation
            request = (self.native_session.observed_position(before, frame, allow_new_draw=appended is not None
                                                               or compare_turn and frame.end_available)
                       if compare_turn or turn_item is not None or appended is not None else None)
            passive_values_match = request is not None and (
                turn_item is not None or (appended is not None and settling_draw)
                or resources.isdisjoint(self.native_session.observed_delta))
            if compare_turn and played_values_match and passive_values_match:
                # Equal HP and genki need not mean equal effects. Use only
                # statuses actually read on this deal; never a guessed score.
                play_gap = _turn_status_gap(frame, played_delta)
                pass_gap = _turn_status_gap(frame, self.native_session.observed_delta)
                played_values_match, passive_values_match = play_gap < pass_gap, pass_gap < play_gap
                if played_delta == self.native_session.observed_delta:
                    # A zero-cost play and an automatic end can deal the
                    # very same hand. Use the preceding play's action source
                    # only when neither branch has different visible evidence.
                    followup = self.native_session.followup_source(before, action, previous, frame)
                    played_values_match = followup == 'rules'
                    passive_values_match = followup == 'survivors'
            if played_values_match == passive_values_match:
                self.native_session.candidate = None
                return None
            if passive_values_match:
                step = None
            else:
                request = None
                self.native_session.candidate = candidate
                self.native_session.observed_delta = played_delta
        else:
            observed = self.reobserve_visible(image, before, fresh)
            request, fresh = observed if observed is not None else (None, fresh)
            frame = fresh.observation
        if request is None and step is None:
            return None
        next_request = request if request is not None else step.request
        self.accept_live_screen(fresh, next_request)
        self.log(dict(event='idol_road_pending_action_reobserved', frame_id=frame.frame_id,
                      action=action.kind.value, first_tap_sent=first_tap, action_applied=step is not None,
                      **({'automatic_turn': True} if first_tap and request is not None and frame.turns < previous.turns
                         else {}),
                      **({'followup_source': followup} if followup else {}),
                      **({'turn_start_item': turn_item} if turn_item is not None else {}),
                      **({'late_draw': len(frame.hand) - len(previous.hand)} if appended is not None else {}),
                      turns=frame.turns, hand=frame.hand, score=frame.score,
                      observed_minus_model=self.native_session.observed_delta))
        if request is not None:
            return ExamReobserved(request, dispatch_no_effect=turn_item is not None or appended is not None)
        return step

    def accept_live_screen(self, fresh, request):
        from .schedule import note_observed_turn

        note_observed_turn(self.observed_types, request.state.turn, ATTRIBUTES.index(fresh.observation.attribute) + 1)
        previous = self.live_screen
        self.live_screen = fresh
        if previous is not None and not self.same_live(fresh, previous):
            self._recovered_hand = None

    def verified_hand_grades(self, image, fresh, prior):
        """Use Hiro's readable title grades on the same ordered hand."""
        frame = fresh.observation
        if (self.native_rules is None or len(frame.hand) != len(prior.hand)
                or (frame.turns, frame.attribute, frame.score, frame.stamina, frame.genki, frame.drinks) !=
                (prior.turns, prior.attribute, prior.score, prior.stamina, prior.genki, prior.drinks)):
            return {}
        verified = {}
        for slot, (old, seen) in enumerate(zip(prior.hand, frame.hand, strict=True)):
            if old == seen:
                continue
            old_card, seen_card = self.kernel.cards[old], self.kernel.cards[seen]
            if (old_card.base_card_id or old) != (seen_card.base_card_id or seen):
                return {}
            grade = self.hiro_visible_grade(image, fresh.boxes[slot], slot, seen)
            if grade is None:
                return {}
            verified[slot] = grade
        return verified

    def reobserve_visible(self, image, request, fresh):
        if self.native_session is None:
            return None
        frame = fresh.observation
        if self.live_screen is not None:
            grades = self.verified_hand_grades(image, fresh, self.live_screen.observation)
            if grades and (observed := self.native_session.observed_grades(
                    request, frame, grades, visible_titles=fresh.visible_titles)) is not None:
                self.log(dict(event='idol_road_observed_hand_grades', frame_id=frame.frame_id, slots=grades))
                return observed, fresh
        observed = self.native_session.observed_position(request, frame)
        if observed is None:
            forms = self.native_session.idle_hand_forms(request, frame)
            corrected = self.read_overlapping_forms(image, fresh, forms)
            if corrected != fresh:
                fresh = corrected
                observed = self.native_session.observed_position(request, fresh.observation)
        return (observed, fresh) if observed is not None else None

    def reobserve_no_effect(self, before, action, fresh, *, unconfirmed_image=None):
        if fresh is None or self.native_session is None:
            return None
        frame, prior = fresh.observation, self.live_screen.observation
        if (frame.attribute, frame.drinks) != (prior.attribute, prior.drinks):
            return None
        if unconfirmed_image is not None:
            # Use the ordered slots and the card identities Maa binds to them
            # as the hand signature in Hiro's missed-selection comparison.
            if frame.hand != prior.hand and len(frame.hand) == len(prior.hand):
                fresh = self.read_overlapping_forms(unconfirmed_image, fresh, Counter(prior.hand))
                frame = fresh.observation
            old = (prior.turns, prior.stamina, prior.genki), prior.hand
            new = (frame.turns, frame.stamina, frame.genki), frame.hand
            same = same_position(old, new)
        elif action.kind is ActionKind.END_TURN:
            from .hand import same_skip_turn

            same = same_skip_turn(prior, frame)
        else:
            same = (frame.turns, frame.stamina, frame.genki, frame.hand, frame.score) == (
                prior.turns, prior.stamina, prior.genki, prior.hand, prior.score)
        if not same:
            return None
        request = self.native_session.observed_position(before, frame)
        if request is None:
            return None
        self.accept_live_screen(fresh, request)
        kind = 'skip' if action.kind is ActionKind.END_TURN else 'card_select'
        self.log(dict(event=f'idol_road_{kind}_no_effect', frame_id=frame.frame_id,
                      turns=frame.turns, hand=frame.hand, score=frame.score))
        return ExamReobserved(request, dispatch_no_effect=True)

    def current_card_target(self, image, first, slot):
        """Bind the intended card to a current control before the first click."""
        before = first.observation
        if self.current_skip(image, before.turns) is None:
            return None
        boxes, playable = self.hand_boxes(image)
        if len(boxes) != len(first.boxes) or not hand_row_ready(boxes):
            return None

        target_id = before.hand[slot]
        titles, explicit, _ = self.live_hand_titles(image, boxes)
        if slot in before.estimated_upgrade_slots:
            if slot in explicit and titles[slot] != target_id:
                return None  # Let the normal observation update the model before dispatch.
            if (self.hiro_card_id(image, boxes[slot], slot, possible_forms={target_id}) == target_id
                    and (slot in playable or self.is_trouble_card(target_id))):
                return replace(first, boxes=boxes), slot, boxes[slot]
            return None
        # Try the expected physical slot first. Identity comparison catches a
        # same-width reorder, which geometry alone cannot see.
        def read_id(index):
            box = boxes[index]
            right = boxes[index + 1][0] if index + 1 < len(boxes) else None
            if right is not None and right < box[0] + box[2] - 4:
                card_id = self.card_id(image, box, index, visible_right=right, possible_forms=set(before.hand))
            else:
                card_id = self.card_id(image, box, index)
                if card_id not in before.hand:
                    card_id = self.card_id(image, box, index, possible_forms=set(before.hand))
            return self.read_live_hand_form(image, box, index, card_id, titles.get(index))

        at_slot = read_id(slot)
        if at_slot == target_id and (slot in playable or self.is_trouble_card(target_id)):
            return replace(first, boxes=boxes), slot, boxes[slot]
        if before.hand.count(target_id) != 1:
            return None
        observed = tuple(at_slot if index == slot else read_id(index) for index in range(len(boxes)))
        actual = observed_card_slot(before.hand, observed, slot)
        if actual is None:
            current = ExamScreen(replace(before, hand=observed, playable=playable), boxes, first.skip, first.drinks)
            observed = self.read_overlapping_forms(image, current, Counter(before.hand)).observation.hand
            actual = observed_card_slot(before.hand, observed, slot)
            if actual is None:
                return None
        if actual not in playable and not self.is_trouble_card(target_id):
            return None
        if observed[actual] is None:
            if getattr(self, 'algorithm', None) == 'recorded' or actual in titles:
                return None
            # Keep the previous decision anchor. Do not report an inferred card
            # as a freshly observed title or as proof of an action.
            return replace(first, boxes=boxes), actual, boxes[actual]
        self.log(dict(event='idol_road_current_card_rebound', previous_slot=slot, current_slot=actual,
                      card_id=target_id, frame_id=self.frame_id))
        return replace(first, boxes=boxes, observation=replace(before, hand=observed)), actual, boxes[actual]

    def current_skip(self, image, turns, *, sample=None):
        if turns is None or self.remaining_turns(image) != turns:
            return None
        skip = self.target('ProduceRecognitionSkipRound', image, HIF_SKIP_RECOGNITION)
        if sample is not None:
            if skip is None:
                return None
            boxes, _ = self.hand_boxes(image)
            return skip if hand_row_ready(boxes) and sample.same_hand_positions(boxes) else None
        if skip is not None:
            return skip
        if (getattr(self, 'live_screen', None) is None or battle_choice_buttons(image)
                or battle_dialog_header(image) is not None):
            return None
        boxes, _ = self.hand_boxes(image)
        if hand_row_ready(boxes) and (boxes or self.recognition('ProduceRecognitionNoCards', image)):
            return HIRO_SKIP_BOX
        return None

    def advance_exam_animation(self, image, *, ranking=False):
        purpose = 'advance-tower-finish-animation' if ranking else 'advance-tower-animation'

        def playing(frame):
            return (not self.target('ProduceRecognitionSkipRound', frame, HIF_SKIP_RECOGNITION)
                    and self.recognition('ProduceRecognitionHealthFlag', frame))

        def still_playing(frame):
            from .dialogs import resolve_overlay

            return (resolve_overlay(self, frame) is None and not read_exam_select_markers(self.context, frame)[1]
                    and (self.finished_rank_banner(frame) if ranking else playing(frame)))

        def pulse(point):
            if getattr(self.click, 'maa_tap_checked', False) is True:
                return self.click(point, purpose=purpose, revalidate=still_playing)
            return self.click(point, purpose=purpose)

        return self.exam_recovery.advance_animation(self.context, image, is_animating=lambda: ranking or playing(image),
                                                    click=pulse)

    def current_drink_target(self, image, action, turns):
        if self.current_skip(image, turns) is None:
            return None
        slot = action.source_slot
        drink = self.drink_reader.read_slots(image)[slot]
        if drink['state'] == 'OCCUPIED' and drink['available'] is True and drink['drink_id'] == action.drink_id:
            return drink['center']
        if drink['state'] == 'UNKNOWN' and self.live_screen is not None and self.live_screen.observation.turns == turns:
            from ..drink_icons import weak_slot_point

            previous = self.live_screen.drinks.get(slot)
            if previous and previous['available'] is True and previous['drink_id'] == action.drink_id:
                return weak_slot_point(image, slot, drink)
        return None

    def retry_selection_target(self, image, first, slot):
        boxes = self.retry_selection_boxes(image, first)
        if self.native_session and (fresh := self.observe_live(image)) is not None:
            before = first.observation
            fresh = self.read_overlapping_forms(image, fresh, Counter(before.hand))
            after = fresh.observation
            if (not same_readable_resources((before.stamina, before.genki), (after.stamina, after.genki))
                    or (before.turns, before.attribute) != (after.turns, after.attribute)):
                return None
            slot = observed_card_slot(before.hand, after.hand, slot)
            if slot is None:
                return None
            boxes = fresh.boxes
        if not boxes or any(self._hif_has_select(self.context, image, box) for box in boxes):
            return None
        if getattr(self, 'algorithm', None) == 'recorded':
            # Reply to the original tap only. A new card can occupy the same box.
            target = self.current_card_target(image, first, slot)
            return target[2] if target is not None and target[1] == slot else None
        return boxes[slot]

    def retry_selection_boxes(self, image, first):
        """Use Hiro's lightweight progress check on an unconfirmed first click."""
        before = first.observation
        if self.remaining_turns(image) != before.turns:
            return None
        boxes, _ = self.hand_boxes(image)
        if (not boxes or len(boxes) != len(first.boxes)
                or any(abs(old - new) > 8 for left, right in zip(boxes, first.boxes, strict=True)
                       for old, new in zip(_center(left), _center(right), strict=True))):
            return None
        stamina = self.read_stamina(image)
        genki = self.read_genki(image)
        if not same_readable_resources((before.stamina, before.genki), (stamina, genki)):
            return None
        return boxes

    @staticmethod
    def same_live(left, right):
        a, b = left.observation, right.observation
        return (a.turns, a.attribute, a.hand, a.drinks, a.score, a.stamina, a.genki, a.statuses, a.status_slots) == (
                b.turns, b.attribute, b.hand, b.drinks, b.score, b.stamina, b.genki, b.statuses, b.status_slots)

    def observed_item_uses(self):
        limited = hud.counted_items(self)
        image = getattr(self, 'image', None)
        if not limited or image is None:
            # A restored HUD may contain bound cards and no badge pixels.
            # Keep the actual trigger counts until there is a reading.
            return hud.note_items(self, {})
        try:
            observed = read_bound_item_uses(self.context, image, _data('hif_item_icons'), limited)
        except (OSError, ValueError, cv2.error):
            observed = {}
        return hud.note_items(self, observed)

    def opening_item_uses(self):
        observed = self.observed_item_uses()
        if not self.native_rules:
            observed = {item: count for item, count in observed.items() if count <= self.item_uses[item]}
        return self.item_uses | observed

    def submit(self, before, action):
        self.card_confirmation = None
        if action.kind is ActionKind.PLAY_CARD:
            return self.play_card(action.source_slot, before=before, action=action)
        elif action.kind is ActionKind.USE_DRINK:
            from .choices import covers_drink_point
            from .dialogs import visible_drink_use

            recorded = (getattr(self.click, 'replay_guard', False) is True
                        and getattr(self, 'algorithm', None) == 'recorded')

            def drink_tap(point, purpose):
                if not recorded:
                    return self.click(point, purpose=purpose)

                def same_drink(image):
                    if purpose == 'use-drink':
                        return visible_drink_use(self, image, upstream_drink_actions, point=point)[1] is not None
                    if battle_choice_buttons(image) or battle_dialog_header(image) is not None:
                        return False
                    target = self.current_drink_target(image, action, source.observation.turns)
                    return covers_drink_point(target, point)

                return self.click(point, purpose=purpose, revalidate=same_drink)

            target = self.poll(lambda image: self.current_drink_target(image, action, self.live_screen.observation.turns)
                               or self.reobserve_pending(image, before, action),
                               'current-drink-target')
            if isinstance(target, ExamReobserved):
                return target
            source = self.live_screen
            drink_tap(target, 'open-drink')

            def signature(hud):
                return ((hud.turns, hud.stamina, hud.genki),
                        (hud.attribute, hud.hand, hud.playable, hud.drinks, hud.score))

            def read_position(image):
                current = self.observe_live(image)
                if current is None:
                    return None
                position = signature(current.observation)
                if recorded:
                    # A planned route also needs its original score, resources and hand.
                    known = dict(source.observation.statuses)
                    if not same_position(signature(source.observation), position) or any(
                            name in known and known[name] != value for name, value in current.observation.statuses):
                        return None
                return position

            def retry_open(image):
                if self.context.tasker.stopping:
                    return
                point = self.current_drink_target(image, action, source.observation.turns)
                if point is None:
                    return False
                drink_tap(point, 'retry-open-drink')
                return True

            def opened(image):
                if recorded:
                    shown, point = visible_drink_use(self, image, upstream_drink_actions)
                    return {'use': point} if shown else {}
                return upstream_drink_actions(self.context, image)

            probe = exam_drink_open_probe(opened, lambda actions: actions.get('use'), retry_open,
                dialog_visible=lambda image: battle_dialog_header(image) is not None,
                before=signature(source.observation), read_position=read_position)
            try:
                use = self.poll(probe, 'drink-detail', duration=8.)
            except ExamNoProgress:
                if self.context.tasker.stopping:
                    raise
                frame = self.capture()
                if self.native_session and (observed := self.reobserve_no_effect(before, action, self.observe_live(frame))):
                    self.unplayable_drinks.add((before.state.turn, action.source_slot))
                    return observed
                raise
            job = drink_tap(use if recorded else _center(use), 'use-drink')
            if self.native_session is not None and job is not None:
                self.native_session.confirmed_drink = before.snapshot_id, action
        elif action.kind is ActionKind.END_TURN:
            skip = self.poll(lambda image: self.current_skip(image, self.live_screen.observation.turns)
                             or self.reobserve_pending(image, before, action), 'current-skip')
            if isinstance(skip, ExamReobserved):
                return skip
            self.click(_center(skip), purpose='skip-turn')
        elif before.decision_kind is DecisionKind.SECONDARY:
            self.submit_choice(before, action)
        else:
            raise ValueError('idol_road_action_unsupported:' + action.kind.value)

    def submit_choice(self, before, action):
        kind = before.state.pending_choice.action_kind
        if action.kind is ActionKind.FINISH_SELECTION:
            def cancel(image):
                buttons = battle_choice_buttons(image)
                if buttons is not None:
                    return buttons[0]
                if self.choice_visible(image, kind):
                    return self.choice_text(image, 'IdolRoadChoiceFinish',
                        r'キャンセル|スキップ|選択しない', (100, 1100, 520, 150))
                return None

            finish = self.poll(cancel, 'choice-finish')
            self.click(_center(finish), purpose='finish-choice')
            return
        slot = dict(before.card_slots)[action.card_instance_id]
        self.click(_center(self.choice_boxes[slot]), purpose='select-choice-card')

        def confirm(image):
            picked = (self._hif_has_select(self.context, image, self.choice_boxes[slot])
                      if self.choice_is_hand else _choice_selected_slot(image, self.choice_boxes) == slot)
            if not picked:
                return None
            buttons = battle_choice_buttons(image)
            if buttons is not None and buttons[0] is None:
                return buttons[1]
            if kind is ActionKind.MOVE_CARD:
                native = self.target('ProduceMoveCards', image)
                if native is not None:
                    return native
            if buttons is not None:
                return buttons[1]
            if not self.choice_visible(image, kind):
                return None
            return self.choice_text(image, 'IdolRoadChoiceCommit', ACTION_PANELS[kind].button,
                                    (200, 1105, 350, 150))

        target = self.poll(confirm, 'choice-confirm')
        self.click(_center(target), purpose='confirm-choice')

    def choice_text(self, image, node, pattern, roi):
        result = self.recognition(node, image,
            dict(recognition='OCR', roi=list(roi), expected=f'^(?:{pattern})$'))
        hits = control_hits(tuple(row.box) for row in result.filtered_results) if result else {}
        return next(iter(hits.values())) if len(hits) == 1 else None

    def choice_visible(self, image, kind):
        if kind is ActionKind.MOVE_CARD and (self.recognition('ProduceRecognitionChooseMoveCards', image)
                                             or self.target('ProduceMoveCards', image)):
            return True
        panel = ACTION_PANELS.get(kind)
        return panel is not None and self.choice_text(image, 'IdolRoadChoiceHeading', panel.heading, (0, 15, 720, 130)) is not None

    def native_target_choice_visible(self, image, heading):
        # The game also uses the shared selection dialog for native target
        # effects. The pending effect supplies the operation on those pages.
        if battle_choice_buttons(image) is not None:
            return True
        top = (0, 15, 720, 130)
        if self.choice_text(image, 'IdolRoadChoiceHeading', heading, top) is not None:
            return True
        if self.choice_text(image, 'IdolRoadChoiceHeading', r'選択.{0,1}', (35, 28, 175, 57)) is None:
            return False
        return (self.choice_text(image, 'IdolRoadChoiceCancel', r'.{0,2}キャンセル', (60, 1105, 300, 150)) is not None
                and self.choice_text(image, 'IdolRoadChoiceCommit', r'.{0,2}決定', (365, 1105, 285, 150)) is not None)

    def pending_dialog_button(self, image, action, *, slow=False):
        """Expose the shared exam reader's actionable controls to recorded play."""
        from .dialogs import resolve_overlay

        kind = action.kind if action is not None else None
        if kind not in (None, ActionKind.END_TURN, ActionKind.USE_DRINK, ActionKind.PLAY_CARD):
            return None
        # A read-only detail or danger cancellation belongs to the page even
        # before the first move. Only a live owner can match a confirmation.
        hit = resolve_overlay(self, image, kind=kind, slow=slow)
        if hit and hit.bounds and hit.phase in ('dialog-confirm', 'auxiliary', 'detail-close'):
            return hit.bounds, hit.phase
        return None

    def read_choice(self, image, before, branches, drinks, *, panel=False):
        kinds = {branch.state.pending_choice.action_kind for branch in branches if branch.state.pending_choice is not None}
        shown_kinds = list(kinds) if panel and len(kinds) == 1 else [kind for kind in kinds if self.choice_visible(image, kind)]
        if len(shown_kinds) != 1:
            return None
        kind, = shown_kinds
        candidates = tuple(branch for branch in branches if branch.state.pending_choice is not None
                           and branch.state.pending_choice.action_kind is kind)
        counts = {len(branch.state.pending_choice.candidate_instance_ids) for branch in candidates}
        expected = next(iter(counts)) if len(counts) == 1 else None
        as_hand = False
        try:
            boxes = hif_choice_grid(image, expected_count=expected)
        except ValueError:
            if kind is not ActionKind.HOLD_CARD:
                return None
            boxes, _ = self.hand_boxes(image)
            if not boxes or len(boxes) != expected:
                return None
            as_hand = True
        if before.decision_kind is DecisionKind.SECONDARY:
            selected = (any(self._hif_has_select(self.context, image, box) for box in boxes)
                        if as_hand else _choice_selected_slot(image, boxes) is not None)
            if selected:
                return None
        shown = tuple(self.card_id(image, box, i) for i, box in enumerate(boxes))
        if any(card is None for card in shown):
            return None
        step = tower_choice_step(before, candidates, self.frame_id, shown, drink_slots=drinks)
        if step:
            self.choice_boxes, self.choice_is_hand = boxes, as_hand
        return step

    def action_feedback(self, before, action, *, shared_ui=False):
        drinks = tuple(pair for pair in before.drink_slots
                       if action.kind is not ActionKind.USE_DRINK or pair[0] != action.source_slot)
        previous_frame = self.live_screen.observation
        recovery = previous_frame.skip_recovery if action.kind is ActionKind.END_TURN else None
        branches = {}
        next_animation = 0.
        next_dialog_click = 0.
        next_full_scan = 0.
        unread_since = None
        first_visible_successor = True
        confirmation = self.card_confirmation if action.kind is ActionKind.PLAY_CARD else None
        dialog_confirmed = False
        local_choice_record = {'pending': {}}
        previous_menu = None

        def native_choice(image, *, panel=False, choice_heading=None):
            from copy import copy

            from agent.route.battle_policy import CHINAI_PROFILE

            from ..idol_road_choice import confirm_move_limit, execute_native_choice, following_choice_visible

            nonlocal previous_menu
            record = getattr(self, 'pending_record', None)
            choice_record = record or local_choice_record
            pending = choice_record['pending']
            following = ...

            def advanced(frame):
                nonlocal following, previous_menu
                receipts = self.native_session.choice_receipts
                if not receipts:
                    return False
                if following is ...:
                    following = self.native_session.pending_choice(before, action)
                if following is None:
                    return False
                if previous_menu is None:
                    # Restored after the confirm job. Replay the preceding answers
                    # on a trial only, retaining every receipt in the real session.
                    prior = copy(self.native_session)
                    prior.choice_receipts = receipts[:-1]
                    previous_menu = prior.pending_choice(before, action)
                return following_choice_visible(self, frame, previous_menu, receipts[-1], following,
                                                headings=NATIVE_HEADINGS,
                                                choice_heading=choice_heading if frame is image else None)

            def finish_panel():
                if record:
                    self.choice_closed()
                else:
                    pending.pop('awaiting_choice_close', None)
                    pending.pop('move_limit', None)

            if pending.get('awaiting_choice_close'):
                if confirm_move_limit(self, image, pending):
                    return True
                if (panel or battle_choice_buttons(image) is not None) and not advanced(image):
                    return True
                finish_panel()
            menu = self.native_session.pending_choice(before, action) if following is ... else following
            if menu is None and panel:
                menu = self.observed_move_choice(image, before, action, choice_record)
            elif (menu is not None and menu.effect_type == 9
                  and (self.native_session.unread_formation_cards != 0
                       or (action.kind is ActionKind.USE_DRINK and getattr(self, 'algorithm', None) == CHINAI_PROFILE))):
                menu = self.observed_move_choice(image, before, action, choice_record, known_menu=menu) or menu
            if menu is None:
                return None
            selector = NATIVE_PANELS.get(menu.effect_type)
            if selector is None:
                return None
            kind, heading, button = selector
            if not panel:
                visible = (self.native_target_choice_visible(image, heading) if kind is ActionKind.CHOOSE_TARGET
                           else self.choice_visible(image, kind))
                if not visible:
                    return None

            def confirm(frame):
                buttons = battle_choice_buttons(frame)
                if buttons is not None and buttons[0] is None:
                    return buttons[1]
                if kind is ActionKind.MOVE_CARD:
                    native = self.target('ProduceMoveCards', frame)
                    if native is not None:
                        return native
                if buttons is not None:
                    return buttons[1]
                if kind is ActionKind.MOVE_CARD:
                    return None
                if kind is ActionKind.CHOOSE_TARGET:
                    return self.choice_text(frame, 'IdolRoadChoiceCommit', rf'.{{0,2}}(?:{button})', (365, 1105, 285, 150))
                return self.choice_text(frame, 'IdolRoadChoiceCommit', button, (200, 1105, 350, 150))

            slots = pending.get('move_cards') if not self.native_session.choice_receipts else None
            receipt = execute_native_choice(self, image, menu, kind, confirm=confirm, local_pending=pending,
                                            choice_heading=choice_heading,
                                            **({'observed_slots': tuple(sorted(map(int, slots)))} if slots else {}))
            self.record_native_choice(menu, receipt)
            previous_menu, following = menu, ...
            if not record:
                pending.pop('choice_progress', None)
                pending.pop('choice_scrolls', None)
                pending['awaiting_choice_close'] = True
                if menu.effect_type == 9 and 0 < len(receipt.slots) < menu.maximum:
                    pending['move_limit'] = {'move_job': receipt.job_id}

            def closed(frame):
                if confirm_move_limit(self, frame, pending):
                    return None
                if battle_choice_buttons(frame) is not None:
                    return 'next' if advanced(frame) else None
                return 'closed' if confirm(frame) is None else None

            # A consecutive page is read again on its own fresh observation.
            # Keep the old close marker until that observation also binds it.
            if self.poll(closed, 'move-choice-follow-up') == 'closed':
                finish_panel()
            return True

        def projected(frame=None):
            key = (frame.turns, frame.attribute) if frame else None
            if key not in branches:
                branches[key] = tower_branches(self.kernel, before, action, self.multipliers, observed=frame,
                                               skip_recovery=recovery or 0, timeline=self.timeline)
            return branches[key]

        def read(image, *, after_timeout=False, choices_only=False, choice_heading=None, confirmed_dialog=False):
            nonlocal next_animation, first_visible_successor, next_dialog_click, next_full_scan, unread_since
            nonlocal dialog_confirmed
            if choices_only:
                return self.native_session and native_choice(
                    image, panel=battle_choice_buttons(image) is not None, choice_heading=choice_heading)
            retry = bool(self.recognition('IdolRoadRetry', image))
            if retry or self.result_page_ready(image):
                result = self.read_result_page(image)
                if result and result['score'] is None:
                    return None  # The exam end handler owns unscored failures and lesson ends.
                if result:
                    self.retry_available = retry
                    if self.native_session:
                        receipt, modeled = self.native_session.observe_result(before, action, result)
                        self.log(dict(event='idol_road_maa_score', score=result['score'], modeled_score=modeled,
                                      difference=result['score'] - modeled if modeled is not None else None))
                        return receipt
                    try:
                        terminal = tower_terminal_step(before, projected(), self.frame_id, result['score'], drinks)
                    except (KernelError, HighScoreContractError):
                        terminal = None
                    if terminal:
                        step, modeled_score = terminal
                        self.log(dict(event='idol_road_maa_score', score=result['score'], modeled_score=modeled_score,
                                      difference=result['score'] - modeled_score))
                        return ExamResult(**result, terminal_step=step)
                    self.log(dict(event='idol_road_maa_score', score=result['score'],
                                  modeled_score=None, reason='game_ranking_without_modeled_terminal'))
                    return ExamResult(**result)
            if battle_choice_buttons(image) is not None:
                if after_timeout or shared_ui:
                    return None
                if self.native_session:
                    native_choice(image, panel=True)
                    return None
                return self.read_choice(image, before, projected(), drinks, panel=True)
            if (shared_ui and self.native_session and action.kind is ActionKind.PLAY_CARD and confirmation is None
                    and not confirmed_dialog and not self.native_session.choice_receipts):
                # A first tap alone can mean either a play or the game ending a turn.
                # Compare those explanations once instead of retrying as a confirmed play.
                return self.reobserve_pending(image, before, action, first_tap=True)
            now = time.monotonic()
            if not shared_ui and not after_timeout and now >= next_dialog_click:
                slow = unread_since is not None and now - unread_since >= 5 and now >= next_full_scan
                if slow:
                    next_full_scan = now + 3
                dialog = self.pending_dialog_button(image, action, slow=slow)
                if dialog is not None:
                    target, phase = dialog
                    if phase != 'dialog-confirm' or not dialog_confirmed:
                        job = self.click(_center(target), purpose='resolve-battle-dialog')
                        if phase == 'dialog-confirm' and job is not None:
                            dialog_confirmed = True
                        next_dialog_click = time.monotonic() + 1.
                    return None
            fresh = (self.observe_live(image, blocked_drink_slot=action.source_slot)
                     if action.kind is ActionKind.USE_DRINK else self.observe_live(image))
            if fresh is not None:
                unread_since = None
            elif unread_since is None:
                unread_since = now
            if fresh is None:
                if after_timeout or shared_ui:
                    return None
                if self.native_session:
                    if native_choice(image):
                        return None
                else:
                    choice = self.read_choice(image, before, projected(), drinks)
                    if choice is not None:
                        return choice
                ranking = before.state.turns_remaining == 1 and self.finished_rank_banner(image)
                # A stage tap can deselect a card while its confirmation is still pending.
                if (confirmation is None or ranking) and now >= next_animation and self.advance_exam_animation(
                        image, ranking=ranking):
                    next_animation = time.monotonic() + .4
                return None
            if before.decision_kind is DecisionKind.LIVE and self.same_live(fresh, self.live_screen):
                if after_timeout or (shared_ui and self.native_session):
                    return None
                if self.native_session:
                    native_choice(image)
                    return None
                return self.read_choice(image, before, projected(), drinks)
            frame = fresh.observation
            if first_visible_successor:
                self.log(dict(event='idol_road_visible_successor', frame_id=frame.frame_id,
                              action=action.kind.value, turns=frame.turns, hand=frame.hand, drinks=frame.drinks,
                              score=frame.score, stamina=frame.stamina, genki=frame.genki,
                              **({'rejected_score': frame.rejected_score} if frame.rejected_score is not None else {}),
                              estimated_upgrade_slots=sorted(frame.estimated_upgrade_slots)))
                first_visible_successor = False
            if self.native_session:
                return self.observe_native_successor(image, before, action, fresh, previous_frame,
                                                     confirmed=confirmation is not None or confirmed_dialog)
            candidates = projected(frame)
            step = tower_live_step(before, candidates, frame)
            if step is None:
                fresh = self.read_overlapping_hand(image, fresh, candidates)
                frame = fresh.observation
                step = tower_live_step(before, candidates, frame)
            if step is None:
                step = tower_observed_extra_action(self.kernel, before, action, frame)
                if step is not None:
                    self.log(dict(event='idol_road_observed_extra_action', frame_id=frame.frame_id))
            if step:
                corrected = {event.detail: event.amount for event in step.events
                             if event.event_type == 'TOWER_OBSERVED_VALUE'}
                if corrected:
                    self.log(dict(event='idol_road_maa_status_reconciled', frame_id=frame.frame_id,
                                  observed_minus_model=corrected))
                self.accept_live_screen(fresh, step.request)
                return step
            return None if after_timeout else self.read_choice(image, before, projected(), drinks)

        def refresh():
            if self.context.tasker.stopping:
                return None
            image = self.capture()
            if (observed := read(image, after_timeout=True)) is not None:
                return observed
            # Hiro keeps observing through the ending animation until the
            # result page or the exam stall limit. The usual action wait can
            # end while the result is still behind the cinematic.
            if (before.state.turns_remaining == 1 and (confirmation or action.kind is ActionKind.END_TURN)
                    and not self.recognition('ProduceRecognitionHealthFlag', image)
                    and battle_dialog_header(image) is None):
                return self.poll(lambda frame: read(frame, after_timeout=True), 'tower-final-result',
                                 duration=EXAM_STALL_TIMEOUT)
            return None

        return ExamFeedback(read, refresh)

    def finished_rank_banner(self, image):
        rank = self.ocr(image, roi=(270, 827, 116, 140), expected=r'^[1-6]$', only_rec=True)
        if not any(row.score >= .95 and re.fullmatch(r'[1-6]', row.text) for row in rank):
            return False
        return any(row.text == '位' and row.score >= .95 for row in self.ocr(
            image, roi=(390, 906, 47, 57), expected='^位$', only_rec=True))

    def observe_native_successor(self, image, before, action, fresh, previous_frame, *, confirmed,
                                 confirmed_genki=None, confirmed_draw_copies=None, confirmed_support_draw=(),
                                 confirmed_opening_bases=None, confirmed_full_power=None, confirmed_beginning_items=None,
                                 confirmed_draw_cost_growth=None, confirmed_draw_status_slots=()):
        """Reconcile an already-dispatched action without issuing any input."""
        frame = fresh.observation
        if (getattr(self, 'algorithm', None) == 'gakumas-engine'
                and self.native_session.creation_receipt is not None):
            # The missing random identity cannot be recovered by narrowing to
            # the predicted hand. Require the latest capture and its own reading.
            if not confirmed or image is None or image is not self.image or frame.frame_id != self.frame_id:
                return None
            step = self.native_session.observe_frame(before, action, frame, confirmed_card=True,
                                                     previous_frame=previous_frame)
            if step is not None:
                self.accept_live_screen(fresh, step.request)
            return step
        exam = getattr(self.native_session, 'exam', None) or {}
        # The first attempt can already succeed by registering a new face in
        # a partial deck. Give it the same real confirmation as a reread so
        # that known copies are reconciled before that fallback can run.
        played = confirmed and action.kind is ActionKind.PLAY_CARD
        confirmed_lesson = played and exam.get('lesson')
        receipt = {'previous_frame': previous_frame} if played or action.kind is ActionKind.END_TURN else {}
        if played:
            receipt['confirmed_card'] = True
        if confirmed_lesson:
            # Course effects can change the next action budget along with the visible hand.
            # Reconcile the confirmation before accepting a partial hand update.
            if confirmed_genki is not None:
                receipt['confirmed_genki'] = confirmed_genki
            if confirmed_draw_copies:
                receipt['confirmed_draw_copies'] = confirmed_draw_copies
            if confirmed_support_draw:
                receipt['confirmed_support_draw'] = confirmed_support_draw
                if confirmed_opening_bases:
                    receipt['confirmed_opening_bases'] = confirmed_opening_bases
            if confirmed_full_power is not None:
                receipt['confirmed_full_power'] = confirmed_full_power
            if confirmed_beginning_items:
                receipt['confirmed_beginning_items'] = confirmed_beginning_items
            if confirmed_draw_cost_growth:
                receipt['confirmed_draw_cost_growth'] = confirmed_draw_cost_growth
            if confirmed_draw_status_slots:
                receipt['confirmed_draw_status_slots'] = confirmed_draw_status_slots
        elif (played and exam.get('produce') not in (None, 'tower')
              and previous_frame is not None and action.source_slot in previous_frame.estimated_upgrade_slots):
            from agent.route.battle_policy import CHINAI_PROFILE

            # Preserve the original slot evidence alongside the confirmation.
            saved = getattr(self, 'pending_record', None)
            if (saved and getattr(self, 'algorithm', None) != CHINAI_PROFILE
                    and (saved.get('run') == getattr(self, 'position_owner', None)
                         or previous_frame.frame_id == f"{saved.get('run')}:{saved.get('frame_id')}")):
                receipt['covered_play'] = previous_frame, saved
        step = self.native_session.observe_frame(before, action, frame, **receipt)
        if step is None:
            confirmed_play = (played and previous_frame is not None and frame.end_available
                              and previous_frame.frame_id == before.snapshot_id
                              and frame.frame_id != previous_frame.frame_id and frame.turns == previous_frame.turns
                              and frame.attribute == previous_frame.attribute)
            forms, survivors = self.native_session.overlapping_hand_forms(
                before, action, frame, confirmed_play=confirmed_play)
            corrected = self.read_overlapping_forms(image, fresh, forms, survivors=survivors)
            frame_changed = corrected != fresh
            if frame_changed:
                if confirmed_support_draw or confirmed_beginning_items or confirmed_draw_cost_growth:
                    return None
                fresh, frame = corrected, corrected.observation
                receipt.pop('confirmed_genki', None)
                receipt.pop('confirmed_draw_copies', None)
                receipt.pop('confirmed_full_power', None)
                step = self.native_session.observe_frame(before, action, frame, **receipt)
        if step:
            if self.native_session.observed_delta:
                self.log(dict(event='idol_road_maa_status_reconciled', frame_id=frame.frame_id,
                              observed_minus_model=self.native_session.observed_delta))
            accepted = frame.hand
            if action.kind is ActionKind.USE_DRINK or getattr(self.native_session, 'moved_to_hand', ()):
                accepted = tuple(card.card_id for card in step.request.state.deck.hand)
            rebound = accepted != frame.hand
            if rebound:
                slots = (i for i, (seen, known) in enumerate(zip(frame.hand, accepted, strict=True)) if seen != known)
                self.log(dict(event='idol_road_hand_form_reconciled', frame_id=frame.frame_id, read=frame.hand,
                              accepted=accepted))
                frame = replace(frame, hand=accepted, estimated_upgrade_slots=frame.estimated_upgrade_slots.union(slots))
                fresh = replace(fresh, observation=frame)
            self.accept_live_screen(fresh, step.request)
            if rebound:
                self._recovered_hand = ((frame.turns, frame.stamina, frame.genki, frame.score), accepted)
        return step

    def save_committed_exam(self, request, frame):
        from ..idol_road_navigation import TowerLoadoutCache

        cache = self.exam_position_cache()
        if cache is None or self.native_session is None or getattr(self, '_saved_exam_frame', None) == frame.frame_id:
            return
        position = self.native_session.committed_position(request)
        if position is not None:
            try:
                if not getattr(self, 'position_owner', None):
                    from uuid import uuid4

                    self.position_owner = uuid4().hex
                cache.record_position(dict(
                    position, algorithm=self.algorithm, frame=TowerLoadoutCache._opening_key(frame),
                    frame_id=frame.frame_id, run=self.position_owner, boxes=getattr(self.live_screen, 'boxes', ()),
                    end_available=frame.end_available, skip_recovery=frame.skip_recovery,
                    faint_slots=[row.slot for row in frame.status_slots if row.faint],
                    explicit_upgrade_slots=sorted(frame.explicit_upgrade_slots),
                    estimated_upgrade_slots=sorted(frame.estimated_upgrade_slots)))
            except OSError as error:
                self.log(dict(event='idol_road_committed_position_not_saved', reason=str(error)))
                # An ordinary idle checkpoint can be recreated. After a real
                # opening pick this would erase the only evidence of Hold.
                if getattr(self, 'opening_hold', None) is not None:
                    raise
            else:
                self._saved_exam_frame = frame.frame_id
                self.pending_record = None

    def run_live_exam(self, *, attempts=None, exam=None, exam_label=None, exam_session=None):
        from .opening import opening_held_cards
        from .maa_exam import run_maa_exam

        if getattr(self, 'algorithm', None) == 'gakumas-engine' and (
                self.native_rules is None or self.rust_stage is None or self.unread_formation_cards != 0):
            raise ValueError('idol_road_engine_stage_unbound')
        # The label identifies the round in the log. It must not select a
        # different input loop, even for callers continuing a saved attempt.
        label = exam_label or getattr(self, 'label', None) or f'tower-{self.loadout.overview.layer}'
        self.shared_exam = True
        restored = getattr(self, '_restored_exam_box', None)
        if restored is not None:
            self._restored_exam_box = None
            return run_maa_exam(self, restored, self.native_legal_reader(), label=label, session=exam_session,
                                formation_max_stamina=self.loadout.overview.max_stamina)
        items = self.opening_item_uses()
        if isinstance(self.kernel, TowerCardKernel):
            self.kernel.use_stage_timeline(self.timeline)
        frame = self.live_screen.observation
        support_grades = getattr(self, 'opening_support_grades', None)
        opening_frame = replace(frame, hand=self.opening_base_hand) if support_grades else frame
        self.observed_types.append(ATTRIBUTES.index(frame.attribute) + 1)
        unread = self.unread_formation_cards
        opening_deck = self.deck_ids
        held = opening_held_cards(self, binding=True) if self.native_rules is not None else ()
        if unread != 0:
            observed = tuple((Counter((*opening_frame.hand, *held)) - Counter(opening_deck)).elements())
            if unread is not None and len(observed) > unread:
                raise ValueError('idol_road_opening_exceeds_unread_formation_cards')
            opening_deck += observed
            if unread is not None:
                unread -= len(observed)
        opening = tower_opening(self.kernel, self.loadout, opening_frame, opening_deck, item_uses=items,
                                timeline=self.timeline, native=self.native_rules is not None,
                                partial_deck=unread != 0, held=held)
        if self.native_rules:
            box, self.native_session = open_native_decision_box(self.algorithm, self.native_rules,
                opening, self.loadout, self.observed_types, item_uses=items, statuses=frame.statuses,
                status_slots=frame.status_slots, exam=exam, unknown_deck=unread, rust_stage=self.rust_stage,
                label=label, multiplier_sources=getattr(self, 'multiplier_sources', None),
                observed_opening=(frame, support_grades) if support_grades else None)

            if getattr(self, 'opening_hold', None) is not None:
                self.save_committed_exam(box.request, frame)
                self.opening_hold.finish()
                self.opening_hold = None
            legal = self.native_legal_reader()
        else:
            box = open_idol_road_battle(self.algorithm, loadout=self.loadout, kernel=self.kernel, opening=opening,
                planning_seed=time.time_ns(), deadline=float('inf'), observed_types=self.observed_types,
                rust_stage=self.rust_stage)

            def legal(request):
                hud.note_request(self.live_screen, request)
                return tower_legal(self.kernel, request, self.live_screen.observation)

        result = run_maa_exam(self, box, legal, label=label, session=exam_session,
                              formation_max_stamina=self.loadout.overview.max_stamina)
        if attempts is not None and result is not None:
            try:
                cache = getattr(self, '_tower_result_cache', None)
                series = cache.retry_series_id() if cache is not None else None
                count = attempts.record(self.loadout, result, series=series)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.log(dict(event='idol_road_daily_attempt_not_saved', reason=str(error)))
            else:
                self.retry_available = self.retry_available and count < attempts.limit
                self.log(dict(event='idol_road_daily_attempt', layer=self.loadout.overview.layer,
                              count=count, limit=attempts.limit))
        return result

    def native_legal_reader(self):
        last_item_observation = None

        def legal(request):
            nonlocal last_item_observation
            hud.note_request(self.live_screen, request)
            if getattr(self, 'algorithm', None) == 'gakumas-engine':
                self.loadout.check_visible_instances(request.card_slots)
            observed = self.live_screen.observation
            if last_item_observation != request.snapshot_id:
                last_item_observation = request.snapshot_id
                changes = self.native_session.sync_item_uses(self.observed_item_uses(), status_slots=observed.status_slots)
                if changes:
                    # A completed receipt may have saved this frame before its badge read.
                    self._saved_exam_frame = None
                    self.log(dict(event='exam_item_uses_reconciled', frame_id=request.snapshot_id,
                                  observed_minus_model=changes))
            return tuple(action for action in self.native_session.legal_actions(request, observed)
                         if action.kind is not ActionKind.USE_DRINK
                         or (request.state.turn, action.source_slot) not in self.unplayable_drinks)

        return legal
