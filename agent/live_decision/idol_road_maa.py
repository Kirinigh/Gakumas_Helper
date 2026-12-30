"""Maa's Idol Road battle callback, from formation through the ranking page."""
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

from .upgrade import compact_ocr_text, fold_card_ocr_title, normalize_upgrade_title, detect_live_upgrade_marker
from .exam_hud import EXAM_STAMINA_ROI, valid_stamina, outlined_number_roi, battle_choice_buttons
from .exam_hud import battle_dialog_header as _battle_dialog_header
from .item_hud import read_bound_item_uses
from .exam_hand import (
    hand_row_ready,
    anchor_exam_hand,
    preview_hand_boxes,
    read_hiro_hand_slot,
    exam_hand_title_crops,
    read_hiro_upgrade_suffix,
)
from .exam_loop import (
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
from .inventory import _inventory_ocr
from .live_core import hud
from .live_core import tower as tower_flow
from .drink_icons import EVENT_GREEN_JUICE_ID, load_default_drink_icons
from .hiro_maa_exam import guarded_sample_retry, guarded_tower_result
from .hif_card_retry import read_exam_hand_strip, same_readable_resources, read_exam_select_markers
from .live_core.hand import observed_card_slot
from .hif_entry_round import read_entry_turn
from .hif_upstream_ui import HIRO_SKIP_BOX, HIF_SKIP_RECOGNITION, upstream_drink_actions
from .hif_choice_panel import hif_choice_grid, _choice_selected_slot
from .hif_gkms_runtime import require_resources, require_uinet21_resources
from .idol_road_battle import (
    _wire_card,
    open_idol_road_battle,
    read_idol_road_loadout,
    read_idol_road_live_ranking,
    read_idol_road_result_frame,
)
from .idol_road_digits import read_ranking_digits
from .idol_road_status import read_hiro_statuses, hiro_primary_statuses, read_tower_status_values
from .live_core.timing import STABLE_GAP, same_position
from .high_score.kernel import KernelError, PythonNiaProKernel
from .idol_road_runtime import (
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
from .live_core.choices import ACTION_PANELS, NATIVE_PANELS, NATIVE_HEADINGS, control_hits, covers_point
from .live_core.dialogs import battle_dialog_header
from .live_core.numbers import parse_integer, unique_number
from .live_core.session import TargetChanged
from .idol_road_timeline import tower_field_rule, complete_formation_effects, read_formation_effects_page
from .hif_capture_adapter import HifWindowSizeChanged, adapt_hif_context
from .idol_road_formation import (
    read_formation_items,
    local_formation_items,
    formation_deck_at_edge,
    formation_item_metadata,
    read_formation_overview,
    formation_idol_from_card,
    scrolled_formation_row_top,
    has_fourth_formation_memory,
    load_formation_thumbnail_matcher,
    read_formation_fixed_item_assets,
)
from .high_score.contracts import PlanType, ActionKind, DecisionKind, HighScoreContractError
from .idol_road_card_rules import (
    TowerCardKernel,
    bind_tower_stage,
    tower_stage_rules,
    tower_item_catalog,
    tower_skip_recovery,
    has_tower_card_rules,
    stage_rule_supported,
    tower_card_definitions,
    tower_stage_descriptions,
)
from .idol_road_navigation import (
    RetryButtons,
    tower_exam_menu,
    tower_exam_retry,
    next_unseen_floor,
    tower_date_button,
    tower_entry_header,
    read_floor_overview,
    sample_retry_buttons,
    tower_retry_selected,
    read_tower_navigation,
    tower_retry_dialog_roi,
    read_tower_clear_result,
)
from .upstream_hif_card_ui import BattleRecognitionMixin
from .high_score.catalog_v2 import compile_item_catalog, compile_drink_catalog, compile_skill_card_catalog
from .high_score.decision_box import open_native_decision_box
from .high_score.policy_factory import supports_native_policy
from .high_score.gkms_master_forms import PLAN_CODES


def _data(name):
    return resolve_runtime_path(Path('assets/data') / name, Path('data') / name)


def read_exam_card_catalog(plan, *, native):
    path = _data('skill_cards.csv')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = tuple(csv.DictReader(stream))
    free = tuple(row['id'] for row in rows if row['plan'] == 'free')
    cards = compile_skill_card_catalog(path, plan_type=plan, include_free_card_ids=free).cards
    if native:
        from .high_score.gkms_master_forms import native_card_metadata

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


def _center(box):
    x, y, width, height = box
    return x + width // 2, y + height // 2


def watch_navigation(battle, receipt, unchanged, repeat, *, delay=2., timeout=12.):
    """Retry a reversible control once within its existing poll, never a battle input."""
    from .idol_road_navigation import tower_game_day

    sequence = getattr(battle, 'sequence', None)
    if type(receipt) is not int or receipt <= 0 or sequence is None:
        return None
    day, start = tower_game_day(), time.monotonic()
    first = None

    def observe(image, *args):
        nonlocal sequence, first
        # Any skipped frame (including communication recovery), changed view or
        # dispatched retry retires this observation for the rest of the poll.
        if sequence is None:
            return
        expected, sequence = sequence + 1, None
        if battle.sequence != expected or battle.context.tasker.stopping or not unchanged(image, *args):
            return
        now = time.monotonic()
        if now - start >= delay and first is None:
            first = now
        if first is None or now - first < STABLE_GAP:
            sequence = expected
            return
        if (battle.sequence != expected or battle.context.tasker.stopping or tower_game_day() != day
                or now - start >= timeout):
            return
        try:
            repeat(image, *args)
        except TargetChanged:
            # The guard refreshed before dispatch. Let the normal reader see the destination.
            return

    return observe


def _watch_retry_option(battle, source, jobs, purpose, read, *, check=None):
    """Only the radio label is reversible. The final OK never belongs to this watch."""
    from .hiro_maa_exam import confirmed_tower_job

    if not source.opposite or source.selected or source.ok is None:
        return None

    def repeat(image, _):
        if check is not None:
            check()
        battle.check_screen_retry_budget()

        def prepare():
            # The sample guard always refreshes. The result guard refreshes stale frames.
            if battle.image is not image and read(battle.image) != source:
                raise TargetChanged(purpose)

        job = confirmed_tower_job(battle.click(source.label, purpose=purpose, prepare=prepare))
        if job in jobs:
            raise ValueError('再挑战选项点击回执重复')
        jobs.append(job)

    return watch_navigation(battle, jobs[0], lambda image, seen: seen == source, repeat)


def _raised_card_matches(host, image, boxes, slot, expected):
    titles, _, _ = host.live_hand_titles(image, boxes)
    if slot in titles:
        return titles[slot] == expected
    return host._recorded_preview_title(image, boxes, slot, expected)


_RANKING_UPDATE_STABLE_S = .6
_RANKING_UPDATE_RETRY_S = 1.5


def _same_ranking_points(first, second):
    # Match the large total in the popup, allowing minor background animation.
    return cv2.absdiff(first, second).mean() <= 6


class _PartialDrinks(dict):
    """Keep the existing slot mapping while distinguishing unread and truly empty slots."""

    fully_observed = False


@dataclass(frozen=True)
class RecordedCardConfirmation(ExamCardConfirmation):
    job: int
    frame_id: str


@dataclass(frozen=True)
class TowerScreen:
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


@dataclass(frozen=True)
class TowerPreparation:
    loadout: object
    kernel: object
    deck_ids: tuple
    multipliers: tuple
    art: object
    drink_reader: object
    item_catalog: object
    item_metadata: tuple
    rust_stage: dict | None
    algorithm: str
    item_uses: dict
    timeline: dict
    native_rules: object | None = None
    unread_formation_cards: int = 0


class TowerDateChanged(RuntimeError):
    """The game interrupted an active Tower run with a return to title."""


class IdolRoadMaaBattle(BattleRecognitionMixin):
    """One native Maa task owns both the formation input and the battle."""

    guard_tower_controls = False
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
        self.check_tower_date(image)
        return image

    @property
    def frame_id(self):
        return f'tower-frame-{self.sequence}'

    def exam_position_cache(self):
        return getattr(self, '_tower_result_cache', None)

    def click(self, point, *, purpose, revalidate=None, prepare=None):
        from agent.production.runtime import guard as runtime_guard

        if self.guard_tower_controls and not getattr(self.click, 'hiro_tap_checked', False):
            from agent.production.runtime import frame as frames

            from .hiro_maa_device import hiro_maa_ocr, maa_guard_screen
            screen = frames.Screen(SimpleNamespace(screenshot=self.capture), time.monotonic)
            if self.sequence:
                screen.frame = frames.Frame(self.image, self._captured_at)
            original = screen.frame
            with hiro_maa_ocr(self.ocr):
                runtime_guard.check_tap(
                    maa_guard_screen(screen, self.context), *point, tower_flow.RETRY_COST_WORDS)
            if screen.frame is not original and revalidate is not None and not revalidate(screen.frame.img):
                raise TargetChanged(purpose)
        if prepare is not None:
            prepare()
        opening_cache = getattr(self, '_tower_opening_cache', None)
        if opening_cache is not None:
            opening_cache.update_opening(None)
            self._tower_opening_cache = None
        cache = self.exam_position_cache()
        if cache is not None and getattr(self, '_saved_exam_frame', None) is not None:
            cache.record_position(None)
            self._saved_exam_frame = None
        job = self.context.tasker.controller.post_click(*point).wait()
        self.log(dict(event='idol_road_maa_input', purpose=purpose, frame_id=self.frame_id,
                      job_id=job.job_id, succeeded=job.succeeded))
        if not job.succeeded:
            raise ValueError('idol_road_maa_click_failed:' + purpose)
        return job.job_id

    # A recorded action runs the existing tower guard here. The standard
    # exam adapter supplies its own guard and bypasses this inner one.
    click.replay_guard = True

    def recognition(self, node, image, override=None):
        kwargs = {} if override is None else {'pipeline_override': {node: override}}
        result = self.context.run_recognition(node, image, **kwargs)
        return result if result and result.hit else None

    def tap_visible_control(self, node, *, start_screen=None):
        # The pipeline's earlier box may refer to a different screen size or to a button that already disappeared.
        image = self.poll(lambda frame: frame, node)
        found = self.recognition(node, image)
        if found is not None and found.box is not None:
            if start_screen is not None:
                formation = None
                if getattr(image, 'shape', ()) == (1280, 720, 3):
                    try:
                        formation = read_formation_overview(self.formation_ocr(image))
                    except (OSError, RuntimeError, ValueError) as error:
                        self.log(dict(event='hiro_tower_screen_formation_unread', reason=str(error)))
                start_screen(formation)
            return self.click(_center(found.box), purpose=node)
        return None

    def target(self, node, image, override=None):
        result = self.recognition(node, image, override)
        return tuple(result.best_result.box) if result else None

    def poll(self, read, purpose, *, duration=15.):
        # The base Maa battle uses a 15 second no-progress wait. Each real
        # action or page transition has its own wait, with no battle time cap.
        limit = time.monotonic() + duration
        while not self.context.tasker.stopping:
            image = self.capture()
            if self.tower_navigation or getattr(self, 'hiro_policy_route', False):
                from .hiro_maa_exam import recover_communication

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
        from .live_core.tower_vision import ranking_number

        def player_score(frame, box):
            from agent.production.vision import digits as vision_digits

            return vision_digits.read_score(frame, box)

        return ranking_number(image, roi, numbers=self.numbers, outlined=read_ranking_digits,
                              player_score=player_score if getattr(self, 'hiro_policy_route', False) else None)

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

    def formation_ocr(self, image):
        return tuple(dict(text=row.text, box=tuple(row.box)) for row in self.ocr(image))

    def check_tower_date(self, image):
        if getattr(self, 'tower_date_watch', False) and tower_date_button(
                image, self.ocr, header=_battle_dialog_header) is not None:
            raise TowerDateChanged('idol_road_date_changed')

    def resume_tower_after_date(self, idol):
        from agent.production.runtime import play as runtime_play

        from .hiro_maa_device import HiroMaaDevice, hiro_maa_route

        def authorize():
            if not self._authorized():
                raise ValueError('the active Maa input endpoint changed')

        self.tower_date_watch = False
        from agent.production.loop import date_change as date
        session = SimpleNamespace(recover=lambda event, detail: self.log(dict(event='hiro_tower_' + event,
                                                                              detail=detail)))
        device = HiroMaaDevice(self.context, authorize, log=self.log)
        with hiro_maa_route(device, self.ocr, session=session, dialog_words=tower_flow.RETRY_COST_WORDS) as runtime:
            try:
                runtime_play.recover_date_change(runtime, session)
            except date.DataLinkBlocked as error:
                raise ValueError('idol_road_data_link_required') from error
        self.tower_navigation = True
        self.enter_idol_road(idol, header=_battle_dialog_header)

    def enter_idol_road(self, idol, *, header=tower_entry_header):
        settle = tower_flow.ENTRY_WAIT_S

        def read(image):
            if header(image) is not None:
                # Maa owns the resume click. Other dialogs can cover live navigation buttons.
                return ('resume', None) if self.recognition('IdolRoadResumeSaved', image) else None
            rows = self.ocr(image)
            if read_floor_overview(image, rows, None, idol=idol) is not None:
                return 'arrived', None

            def home_visible():
                from agent.production.vision import classify as vision_classify

                return vision_classify.at_home(image)

            return read_tower_navigation(rows, idol, home_visible=home_visible)

        def advance(page, point, destinations):
            purpose = 'tower-entry-' + page
            after = 'tower-entry-after-' + page

            def destination(image):
                branch = read(image)
                return branch if branch is not None and branch[0] in destinations else None

            self.click(point, purpose=purpose)
            try:
                return self.poll(destination, after, duration=settle)
            except ExamNoProgress:
                if self.context.tasker.stopping:
                    raise
                fresh = read(self.capture())
                if fresh is not None:
                    if fresh[0] in destinations:
                        return fresh
                    if fresh[0] == page and all(abs(a - b) <= 24 for a, b in zip(point, fresh[1], strict=True)):
                        self.click(fresh[1], purpose=purpose + '-retry')
                return self.poll(destination, after)

        terminal = ('arrived', 'resume')
        page, point = self.poll(read, 'tower-entry')
        if page == 'home':
            page, point = advance(page, point, ('contest', 'idols', 'idol-list', *terminal))
        if page == 'contest':
            page, point = advance(page, point, ('idols', 'idol-list', *terminal))
        if page == 'idol-list' and idol:
            # The DMM list shows fewer rows than Hiro's capture. Scroll this
            # list and use the same name-and-progress match in each viewport.
            for start, end in ((1110, 475), (475, 1110)):
                seen = set()
                while page == 'idol-list' and point not in seen:
                    seen.add(point)
                    job = self.context.tasker.controller.post_swipe(360, start, 360, end, 500).wait()
                    self.log(dict(event='idol_road_idol_list_swipe', job_id=job.job_id, succeeded=job.succeeded))
                    if not job.succeeded:
                        raise ValueError('idol_road_idol_list_swipe_failed')
                    time.sleep(1.25)
                    page, point = self.poll(read, 'tower-idol-list-after-swipe')
                if page != 'idol-list':
                    break
        if page == 'idols':
            page, point = advance(page, point, terminal)
        if page in terminal:
            return
        raise ValueError('idol_road_entry_did_not_reach_target')

    def enter_challengeable_floor(self, tower_run=None, *, attempts=None, target_stars=3, requested_layer=None, idol=None):
        from .live_core.device import held_swipe

        if attempts is not None:
            target_stars = attempts.target_stars
        navigation = tower_flow.FloorScroll()
        previous = None

        def read(image):
            nonlocal previous
            floor = read_floor_overview(image, self.ocr(image), self.target('IdolRoadStartFlag', image), idol=idol)
            if floor is None:
                previous = None
                return None
            now = time.monotonic()
            if previous is None or previous[0] != floor:
                previous = floor, now
            elif now - previous[1] >= STABLE_GAP:
                return floor
            return None

        floor = self.poll(read, 'floor-overview')
        origin = floor.number
        if requested_layer == 0:
            requested_layer = origin
        automatic = requested_layer is None and not getattr(tower_run, 'prefer_current', True)
        inspected = {}
        max_swipes = navigation.max_moves
        for moves in range(max_swipes + 1):
            while floor.challenge is None:
                # Hiro only counts a missing button twice on the same centered floor.
                next_view = self.poll(read, 'floor-challenge')
                same_floor = floor.number == next_view.number
                floor = next_view
                if same_floor:
                    break
            inspected[floor.number] = floor
            if requested_layer is not None:
                if floor.number == requested_layer and floor.challenge is None:
                    raise ValueError(f'第 {requested_layer} 层未解锁或无法确认挑战按钮')
                target = requested_layer
            elif automatic:
                target = tower_run.frontier_target(inspected, target_stars)
            else:
                eligible = floor.challenge is not None and floor.stars < target_stars
                if eligible and tower_run is not None:
                    eligible = tower_run.pick_layer([dict(layer=floor.number, stars=floor.stars, unlocked=True)]) is not None
                target = floor.number if eligible else next_unseen_floor(origin, inspected)
            if target == floor.number and floor.challenge is not None:
                self.click(floor.challenge, purpose=f'floor-challenge-{floor.number}')
                return
            if target is None or moves == max_swipes:
                break

            gesture = navigation.gesture(floor.number, target)
            detail = held_swipe(self.context, gesture, 500, 300)
            success = getattr(detail, 'success', None) is True
            self.log(dict(event='idol_road_floor_swipe', current=floor.number, target=target,
                          action_id=getattr(detail, 'action_id', None), succeeded=success))
            if not success:
                raise ValueError('idol_road_floor_swipe_failed')
            time.sleep(navigation.settle_s)
            previous = None
            after = self.poll(read, 'floor-after-swipe')
            navigation.observed(gesture, floor.number, after.number)
            floor = after
        if requested_layer is not None:
            raise ValueError(f'未能定位指定的第 {requested_layer} 层')
        goal = '未满三星' if target_stars == 3 else '未通关'
        raise ValueError(f'偶像之路总览未找到可挑战的{goal}楼层')

    def _formation_navigation_retry(self, source, receipt, *, page=2, slide=None, source_bottom=None):
        """The recorded and ordinary tower readers share the same reversible controls."""
        from agent.idol_road_search.formation import tooltip, same_grid

        recorded = self.tower_navigation and getattr(self, 'algorithm', None) == 'recorded'
        if not (recorded or getattr(self, 'hiro_policy_route', False)):
            return None
        if getattr(source, 'shape', None) != (1280, 720, 3):
            return None

        def position(image):
            if tower_entry_header(image) is not None:
                return None
            if page == 1 or not has_fourth_formation_memory(image):
                return () if slide is None else None
            top = formation_deck_at_edge(image, False)
            bottom = formation_deck_at_edge(image, True)
            if top == bottom or (source_bottom is not None and bottom != source_bottom):
                return None
            row = scrolled_formation_row_top(image, bottom)
            if row is not None:
                return bottom, row
            return None

        original = anchor = arrow = None

        def unchanged(frame, overview=None):
            nonlocal original, anchor, arrow
            if not same_grid(frame, source):
                return False
            if original is None:
                if tooltip(source) is not None:
                    return False
                original = read_formation_overview(self.formation_ocr(source))
                anchor = position(source)
            if not original or not original.layer or original.page != page or anchor is None or position(frame) != anchor:
                return False
            current = overview or read_formation_overview(self.formation_ocr(frame))
            if not current or current.layer != original.layer or current.page != page:
                return False
            arrow = current.previous_page if page == 2 else current.next_page
            if not arrow:
                return False
            return abs(arrow[0] - (262 if page == 2 else 457)) <= 17 and 655 <= arrow[1] <= 690

        def repeat(_frame, _overview=None):
            if slide is not None:
                slide(anchor)
            else:
                point = arrow
                self.click(point, purpose=f'formation-page-{3 - page}',
                           revalidate=lambda image: unchanged(image) and point == arrow)

        return watch_navigation(self, receipt, unchanged, repeat)

    def show_page(self, point, page):
        source = getattr(self, 'image', None)
        purpose = f'formation-page-{page}'
        receipt = self.click(point, purpose=purpose)
        retry = self._formation_navigation_retry(source, receipt, page=3 - page)

        def read(image):
            found = read_formation_overview(self.formation_ocr(image))
            if found and found.page == page:
                return image
            if retry:
                retry(image, found)
            return None

        return self.poll(read, purpose)

    def scroll_formation_deck(self, toward_bottom, *, swipe=True):
        def slide(anchor=None):
            start, end = (583, 430) if toward_bottom else (430, 583)
            if anchor is not None:
                # Move within the reobserved grid, not a stale row position.
                bottom, row = anchor
                offset = row - (460 if bottom else 375)
                start, end = start + offset, end + offset
            job = self.context.tasker.controller.post_swipe(550, start, 550, end, 350).wait()
            self.log(dict(event='idol_road_maa_input', purpose='scroll-formation-deck', frame_id=self.frame_id,
                          job_id=job.job_id, succeeded=job.succeeded))
            if not job.succeeded:
                raise ValueError('idol_road_formation_deck_scroll_failed')
            return job.job_id

        retry = None
        if swipe:
            retry = self._formation_navigation_retry(
                getattr(self, 'image', None), slide(), slide=slide, source_bottom=not toward_bottom)

        previous = None

        def stable_rows(frame):
            nonlocal previous, retry
            if formation_deck_at_edge(frame, toward_bottom):
                retry = None
                row = scrolled_formation_row_top(frame, toward_bottom)
            else:
                if retry:
                    retry(frame)
                row = None
            if row is None:
                previous = None
                return None
            now = time.monotonic()
            if previous is None or previous[0] != row:
                previous = (row, now)
            elif now - previous[1] >= STABLE_GAP:
                return frame
            return None

        return self.poll(stable_rows, 'formation-deck-rows')

    def restore_formation_error_view(self, overview, *, row=None):
        """Leave the relevant slots visible for Maa's existing failure screenshot."""
        page = 1 if row is None else 2

        def same_floor(image):
            found = read_formation_overview(self.formation_ocr(image))
            if found is None or overview.layer is None or found.layer != overview.layer:
                raise ValueError('idol_road_formation_error_view_unverified')
            return found

        try:
            image = self.capture()
            current = same_floor(image)
            if page == 1 and current.page == 2 and current.previous_page is not None:
                image = self.show_page(current.previous_page, 1)
                current = same_floor(image)
            if current.page != page:
                raise ValueError('idol_road_formation_error_view_unverified')
            if row is not None and has_fourth_formation_memory(image):
                toward_bottom = row >= 2
                if not formation_deck_at_edge(image, toward_bottom):
                    image = self.scroll_formation_deck(toward_bottom)
                    if same_floor(image).page != page:
                        raise ValueError('idol_road_formation_error_view_unverified')
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self.log(dict(event='idol_road_formation_error_view_unavailable', page=page, row=row, reason=str(error)))
        else:
            self.log(dict(event='idol_road_formation_error_view_restored', page=page, row=row))

    @staticmethod
    def _art():
        model = Path('resource/base/model/classify/card_embedding')
        return EmbeddingCardRecognizer.load(resolve_runtime_path(Path('assets') / model, model))

    def prepare(self, algorithm, *, cached=None, remember=None):
        from agent.production.bench_bridge import tower as bench_bridge_tower

        self.algorithm = algorithm
        self.rust_stage = None
        binding = None
        hiro_tables = None
        if algorithm == 'recorded':
            # Recorded runs only need the card catalog and screen reader.
            from agent.production.bench_bridge import tower as hiro_tables
        elif algorithm == 'gakumas-engine':
            from .idol_road_engine import require_public_engine
            from .high_score.tower_gnrpa import load_native_tower

            if not supports_native_policy(algorithm):
                raise ValueError('idol_road_engine_unavailable')
            require_public_engine()
            _, hiro_tables = load_native_tower()
        elif algorithm == 'rust-gnrpa':
            from .high_score.tower_gnrpa import load_rust_tower

            _, hiro_tables = load_rust_tower()
        elif supports_native_policy(algorithm):
            from .high_score.tower_gnrpa import load_native_tower

            if algorithm == 'uinet-1.1':
                require_resources()
            elif algorithm == 'uinet-2.1':
                require_uinet21_resources()
            _, hiro_tables = load_native_tower()
        elif algorithm != 'strong':
            raise ValueError('idol_road_unsupported_policy')
        self.art = self._art()
        native = hiro_tables is not None
        icons = _data('hif_item_icons')
        items_path = _data('p_items.csv')
        self.item_metadata = formation_item_metadata(items_path)
        stage = None
        item_ids = ()
        formation = None

        def on_overview(first_page, overview, _idol):
            nonlocal formation
            formation = first_page
            self.timeline = self.inspect_formation_effects(first_page, overview.layer)

        if algorithm == 'gakumas-engine':
            from .idol_road_engine import EngineLoadout, read_engine_formation

            self.loadout, self.timeline, item_ids, stage_id = (
                read_engine_formation(self) if cached is None else cached)
            if (not isinstance(self.loadout, EngineLoadout)
                    or getattr(self, 'target_idol', '') not in ('', self.loadout.overview.idol_name)):
                raise ValueError('idol_road_engine_formation_unverified')
            stage = tower_stage_rules(self.loadout.overview.layer, stage_id)
        elif cached is None:
            from .idol_road_formation import recover_formation_card

            master = (hiro_tables or bench_bridge_tower).master()
            idol_cards = {row['id']: row for row in master.rows('IdolCard')}
            initial_decks = master.rows('ExamInitialDeck')
            characters = master.rows('Character')

            def resolve_idol(overview, main, plan):
                wire = self.formation_card_wire(main, plan) if main is not None else None
                card_id, source = recover_formation_card(
                    overview, wire, characters=characters, idol_cards=idol_cards.values(),
                    produce_cards=master.rows('ProduceCard') if wire else ())
                if card_id is not None:
                    self.log(dict(event='idol_road_formation_idol_recovered', card_id=card_id, source=source))
                return formation_idol_from_card(idol_cards.get(card_id), initial_decks)

            self.loadout = read_idol_road_loadout(self.capture(), ocr=self.formation_ocr, show_page=self.show_page,
                identify=self.formation_card, characters=characters, idol_cards=idol_cards.values(),
                initial_decks=initial_decks, on_overview=on_overview, resolve_idol=resolve_idol,
                scroll_deck=self.scroll_formation_deck)
            overview = self.loadout.overview
            layer = overview.layer
            stage = bind_tower_stage(layer, self.timeline) if (native or layer >= 15) and self.timeline else None
            try:
                if native or stage is not None:
                    assets = read_formation_fixed_item_assets(formation, icons)
                    if stage is None and (self.timeline or assets):
                        raise ValueError('idol_road_native_gimmick_variant_unread')
                    if stage is not None and Counter(assets) != Counter(item['assetId'] for item in stage.fixed_items):
                        raise ValueError('idol_road_formation_fixed_items_mismatch')
                fixed_items = stage.fixed_items if stage is not None else () if native else None
                item_ids = read_formation_items(formation, icons, self.item_metadata, self.loadout.idol.plan,
                                                fixed_items=fixed_items)
            except (OSError, ValueError, cv2.error):
                self.restore_formation_error_view(overview)
                raise
        else:
            self.loadout, self.timeline, item_ids, stage_id = cached
            stage = tower_stage_rules(self.loadout.overview.layer, stage_id) if stage_id is not None else None
            if native and stage is None and self.timeline:
                raise ValueError('idol_road_native_gimmick_variant_unread')
        if native and algorithm != 'recorded':
            from .high_score.tower_gnrpa import RustTowerStageBindingMissing, resolve_rust_tower_stage

            try:
                binding = resolve_rust_tower_stage(hiro_tables, self.loadout, observed_stage=stage)
            except RustTowerStageBindingMissing as error:
                if algorithm == 'gakumas-engine':
                    from .idol_road_engine import observed_engine_binding

                    self.rust_stage = observed_engine_binding(self.loadout)
                elif algorithm == 'rust-gnrpa':
                    require_uinet21_resources()
                    self.algorithm = 'uinet-2.1'
                    self.log(dict(event='idol_road_policy_fallback', requested_algorithm=algorithm,
                                  algorithm=self.algorithm, reason=str(error)))
            else:
                if algorithm in ('rust-gnrpa', 'gakumas-engine'):
                    self.rust_stage = binding
        plan = self.loadout.idol.plan
        if stage is not None:
            stage_event = dict(event='idol_road_native_stage', id=stage.identity,
                               fixed_items=[item['id'] for item in stage.fixed_items],
                               backend='hiro-rust' if native else 'python')
            if season_label := getattr(self.loadout.overview, 'season_label', None):
                stage_event.update(season_label=season_label, layer=self.loadout.overview.layer, plan=plan.value)
            if not native:
                stage_event['python_unmapped'] = [turn for turn, row in stage.rows.items()
                                                  if not stage_rule_supported(row)]
            self.log(stage_event)
        cards = read_exam_card_catalog(plan, native=native)
        unread = [card for card in self.loadout.cards if card.card_id is None]
        if unread and (not native or algorithm == 'gakumas-engine'):
            if cached is None:
                self.restore_formation_error_view(self.loadout.overview, row=unread[0].row)
            raise ValueError('idol_road_formation_has_unread_or_unsupported_card')
        self.unread_formation_cards = len(unread)
        if unread:
            self.log(dict(event='idol_road_formation_unread_cards', slots=[(card.row, card.column) for card in unread]))
        formation_ids = tuple(card.card_id for card in self.loadout.cards if card.card_id is not None)
        if native and (missing := set(formation_ids) - cards.keys()):
            cards = self.bind_native_formation_catalog(cards, missing, plan)
        kernel_type = PythonNiaProKernel
        # The public engine uses Hiro's native state for all stage effects.
        # Keep its public request in the exact StrategyState resume schema.
        if algorithm != 'gakumas-engine' and (stage is not None or has_tower_card_rules(formation_ids)):
            if not native:
                cards.update((cid, card) for cid, card in tower_card_definitions().items() if card.plan is plan)
            kernel_type = TowerCardKernel
        drinks_path = _data('p_drinks.csv')
        drinks = compile_drink_catalog(drinks_path, plan_type=plan).drinks
        self.item_catalog = compile_item_catalog(items_path, plan_type=plan)
        if kernel_type is TowerCardKernel:
            self.item_catalog, self.item_metadata = tower_item_catalog(
                self.item_catalog, self.item_metadata, stage=None if native else stage, plan=plan)
        self.kernel = kernel_type(cards, drinks, self.item_catalog.items)
        if stage is not None and not native:
            self.kernel.use_native_stage(stage)
        native_items = {}
        if algorithm in ('recorded', 'gakumas-engine'):
            # Search documents already carry official IDs in physical slot order.
            bound_items = ((key, key) for key in item_ids)
        else:
            bound_items = local_formation_items(icons, self.item_metadata, plan, item_ids)
        for item_id, wire in bound_items:
            if native:
                native_items[item_id] = wire
            if item_id not in self.kernel.items and not native:
                raise ValueError('idol_road_formation_item_rule_unavailable:' + item_id)
            definition = self.kernel.items.get(item_id)
            effects = definition.persistent_effects if definition else ()
            limits = {effect.schedule_limit for effect in effects}
            if len(limits) > 1:
                raise ValueError('idol_road_formation_item_use_limit_ambiguous:' + item_id)
            self.item_uses[item_id] = next(iter(limits), None)
        if algorithm == 'recorded':
            from .idol_road_native import TowerCardCatalog

            self.native_rules = TowerCardCatalog(self.kernel)
        elif native:
            from .idol_road_native import NativeTowerRules

            self.native_rules = NativeTowerRules(self.kernel, stage, items=native_items)
            # Reuse the row checked at formation without passing a search
            # backend to a policy (e.g. UINet) that did not request one.
            self.native_rules.formation_stage = binding
        self.log(dict(event='idol_road_formation_items', items=self.item_uses))
        inverse_forms = self.native_rules.cards if native else {}
        if not native:
            for cid, definition in cards.items():
                try:
                    key = _wire_card(self.kernel, cid, definition.name.endswith('+'))
                except ValueError:
                    continue
                inverse_forms.setdefault(key, []).append(cid)
        basic = self.loadout.idol.initial_cards
        if basic is None or any(len(inverse_forms.get(key, ())) != 1 for key in basic):
            raise ValueError('idol_road_basic_deck_identity_unmapped')
        self.deck_ids = formation_ids + tuple(inverse_forms[key][0] for key in basic)
        if any(cid not in cards for cid in self.deck_ids):
            failing = [card for card in self.loadout.cards if card.card_id is not None and card.card_id not in cards]
            self.log(dict(event='idol_road_formation_unsupported_cards',
                          slots=[(card.row, card.column, card.card_id) for card in failing]))
            if cached is None:
                self.restore_formation_error_view(self.loadout.overview, row=failing[0].row if failing else None)
            raise ValueError('idol_road_formation_has_unread_or_unsupported_card')
        with drinks_path.open(encoding='utf-8-sig', newline='') as stream:
            drink_ids = tuple(row['id'] for row in csv.DictReader(stream))
        self.drink_reader = load_default_drink_icons(_data('hif_drink_icons'), (*drink_ids, EVENT_GREEN_JUICE_ID))
        self.multipliers = self.loadout.overview.multiplier_permils
        if not self.multipliers or not self.loadout.overview.max_stamina or not self.loadout.overview.turns:
            raise ValueError('idol_road_formation_turns_or_resources_unread')
        if algorithm == 'gakumas-engine':
            from .idol_road_engine import bind_engine_deck

            bind_engine_deck(self.native_rules, self.loadout, self.deck_ids, self.rust_stage)
            if cached is None and remember is not None:
                remember.save_engine(self.loadout)
        elif cached is None and remember is not None:
            remember.save(self.loadout, self.timeline, item_ids, stage)

    def bind_native_formation_catalog(self, cards, missing, plan):
        # Keep the numeric IDs used by the artwork readers, with exactly one
        # local definition per official form for Hiro's reverse lookup.
        from agent.production.bench_bridge import tower as bench_bridge_tower

        master = bench_bridge_tower.master().rows('ProduceCard')
        aliases = load_formation_thumbnail_matcher().native_card_aliases(missing, cards, plan, master)
        verified = {}
        for official, numeric in aliases.items():
            upgraded = official.endswith('+')
            definition = replace(cards[official], card_id=numeric)
            try:
                form = _wire_card(SimpleNamespace(cards={numeric: definition}), numeric, upgraded, native=True)
            except ValueError:
                continue
            if form == (official.removesuffix('+'), int(upgraded)):
                verified[official] = numeric
        result = cards.copy()
        for cid, card in cards.items():
            if cid in verified or card.base_card_id in verified or card.upgrade_card_id in verified:
                key = verified.get(cid, cid)
                result.pop(cid)
                result[key] = replace(card, card_id=key,
                    base_card_id=verified.get(card.base_card_id, card.base_card_id),
                    upgrade_card_id=verified.get(card.upgrade_card_id, card.upgrade_card_id))
        return result

    def preparation(self):
        return TowerPreparation(self.loadout, self.kernel, self.deck_ids, self.multipliers, self.art,
            self.drink_reader, self.item_catalog, self.item_metadata, self.rust_stage, self.algorithm,
            self.item_uses, self.timeline, self.native_rules, self.unread_formation_cards)

    def check_screen_retry_budget(self):
        cache = getattr(self, '_screen_attempt_cache', None)
        if cache is not None and cache.screen_challenge(retry=True)['count'] >= self._screen_retry_limit:
            raise ValueError('idol_road_retry_limit_reached')

    def enter_same_formation_retry(self):
        self.enter_formation_retry(rebuild=False)

    def retry_from_exam(self, remaining, *, rebuild, check):
        def menu(image):
            point = tower_exam_menu(image)
            if point and self.current_skip(image, remaining):
                return point
            return None

        self._tower_retry_result = None
        point = self.poll(menu, 'tower-exam-menu')
        check()
        self.click(point, purpose='tower-exam-menu')
        retry = self.poll(lambda image: tower_exam_retry(image, self.ocr), 'tower-exam-retry')
        check()
        self.click(retry, purpose='tower-exam-retry')
        self.confirm_sample_retry(rebuild=rebuild, check=check)

    def confirm_sample_retry(self, *, rebuild, check):
        def dialog(image):
            ok = self.target('IdolRoadSampleRetryConfirm', image)
            return sample_retry_buttons(image, self.ocr, rebuild=rebuild, ok_box=ok)

        def retry_point(confirm, watch=None):
            def read(image):
                seen = dialog(image)
                if watch is not None:
                    watch(image, seen)
                point = (seen.confirmation if confirm else seen.label) if seen else None
                return seen if point is not None else None

            stage = 'confirm' if confirm else 'option'
            return self.poll(read, f'tower-sample-retry-{stage}')

        with guarded_sample_retry(self, rebuild):
            self.check_screen_retry_budget()
            buttons = retry_point(False)
            check()
            purpose = 'retry-rebuild-formation' if rebuild else 'retry-same-formation'
            jobs = [self.click(buttons.label, purpose=purpose)]
            watch = _watch_retry_option(self, buttons, jobs, purpose, dialog, check=check)
            ok = retry_point(True, watch).confirmation
            check()
            self.click(ok, purpose='retry-confirm')

    @guarded_tower_result
    def enter_formation_retry(self, *, rebuild, reserve=None):
        option = '編成して再挑戦' if rebuild else '同じ編成で再挑戦'
        name = 'rebuild-formation' if rebuild else 'same-formation'

        def dialog(image):
            roi = tower_retry_dialog_roi(image)
            if roi is None:
                return None
            x, y, w, h = roi
            _, title_bottom = _battle_dialog_header(image)
            # Text near a rounded edge may overrun the last white row.
            # Count such cost warnings but never click a clipped option.
            visible = [(re.sub(r'\s+', '', row.text or ''), row.box) for row in self.ocr(image, roi=roi)
                       if x <= _center(row.box)[0] < x + w and y <= _center(row.box)[1] < y + h]
            rows = [(text, box) for text, box in visible
                    if x <= box[0] and box[0] + box[2] <= x + w and y <= box[1] and box[1] + box[3] <= y + h]
            title = ''.join(value for value, (_, top, _, height) in rows if top + height / 2 < title_bottom)
            body = ''.join(value for value, (_, top, _, height) in rows if top + height / 2 >= title_bottom)
            if '再挑戦' not in title or 'ステージを再挑戦' not in body:
                return None
            content = ''.join(text for text, _ in visible)
            if tower_flow.retry_cost_word(content):
                raise ValueError('idol_road_retry_dialog_shows_cost')
            if '破棄' in content:
                return None  # A mid-exam sample has its own explicit discard confirmation.
            # A merged OCR box covering both rows is not a safe click target.
            choices = [box for value, box in rows if option in value and value.count('再挑戦') == 1]
            ok = self.target('IdolRoadRetryConfirm', image)
            if len(choices) != 1 or ok is None:
                return None
            ox, oy = _center(ok)
            # Hiro locates the footer independently of the dialog text.
            # Rounded corners can end the white text region above the OK center.
            if x <= ox < x + w and 900 <= oy <= 1260:
                return RetryButtons(_center(choices[0]), (ox, oy), tower_retry_selected(image, choices[0]),
                                    tower_retry_selected(image, choices[0], opposite=True))
            return None

        def retry_page(image):
            found = dialog(image)
            receipt = getattr(self, '_tower_retry_result', None)
            if found is not None or receipt is None or tower_retry_dialog_roi(image) is not None:
                return found
            sent, layer, failed, stars, result = receipt
            if time.monotonic() - sent < tower_flow.RESULT_REDO_S:
                return None
            target = self.target('IdolRoadRetry', image)
            if target is None:
                return None
            if failed:
                current = self.read_result_page(image) or self.read_unscored_failure(image)
                same = current is not None and (current['rank'], current['score']) == (result.rank, result.score)
            else:
                same = read_tower_clear_result(image, self.ocr(image), ocr=self.ocr, layer=layer) == (layer, stars)
            if same:
                self.click(_center(target), purpose='tower-result-retry-repeat')
                self._tower_retry_result = None
            return None

        buttons = self.poll(retry_page, f'{name}-retry-dialog')
        self.check_screen_retry_budget()
        self._tower_retry_result = None
        purpose = f'retry-{name}'
        jobs = [self.click(buttons.label, purpose=purpose)]
        watch = _watch_retry_option(self, buttons, jobs, purpose, dialog)

        def selected(image):
            choice = dialog(image)
            if watch is not None:
                watch(image, choice)
            if choice is None or choice.opposite:
                return None
            # Older layouts without radios keep their original confirmation path.
            if reserve is None and not buttons.opposite and not buttons.selected:
                return choice.ok
            return choice.confirmation

        if reserve is None:
            ok = self.poll(selected, f'{name}-retry-confirm')
            self.click(ok, purpose='retry-confirm')
            return

        from .hiro_maa_exam import confirmed_tower_job

        jobs[0] = confirmed_tower_job(jobs[0])
        ok = self.poll(selected, f'{name}-retry-confirm')
        reserve()
        if confirmed_tower_job(self.click(ok, purpose='retry-confirm')) in jobs:
            raise ValueError('idol_road_engine_resume_unverified')

    def read_tower_opening(self, image):
        from agent.production.vision import hand_slots as vision_hand_slots

        opening = self.observe_live(image)
        if opening is None or opening.observation.turns != self.loadout.overview.turns:
            return None
        hand = opening.observation.hand
        if hand:
            # Hiro's hand signature is absent before the A/M/T badges are visible.
            if not vision_hand_slots.card_letters(image):
                return None
        unread = self.unread_formation_cards
        if unread is not None and sum((Counter(hand) - Counter(self.deck_ids)).values()) > unread:
            return None
        return opening

    def stable_tower_opening(self):
        from .live_core.opening import observe_opening_hold

        previous = None

        def read(image):
            nonlocal previous
            if observe_opening_hold(self, image, cache=getattr(self, '_opening_move_cache', None)):
                previous = None
                return None
            now = time.monotonic()
            opening = self.read_tower_opening(image)
            if opening is None:
                previous = None
                return None
            frame = opening.observation
            signature = (self.read_progress_signature(image, screen=opening), frame.attribute, frame.score,
                         frame.hand, frame.playable, frame.drinks, frame.available_drinks)
            if previous is None or previous[0] != signature:
                previous = signature, now
            elif now - previous[1] >= STABLE_GAP:
                return opening
            return None

        return read

    def after_retry(self, image, read_opening):
        opening = read_opening(image)
        if opening is not None:
            return 'live', opening
        if self.target('IdolRoadStart', image) and (page := read_formation_overview(self.formation_ocr(image))):
            expected = self.loadout.overview
            if page.layer is not None and expected.layer is not None and page.layer != expected.layer:
                raise ValueError('idol_road_retry_formation_changed')
            if (page.idol_name and expected.idol_name
                    and ''.join(page.idol_name.split()) != ''.join(expected.idol_name.split())):
                raise ValueError('idol_road_retry_formation_changed')
            return 'formation', None
        return None

    def formation_card(self, image, box, upgraded, plan, column):
        if not hasattr(self, 'formation_matcher'):
            self.formation_matcher = load_formation_thumbnail_matcher()
        return self.formation_matcher.identify(image, box, upgraded, plan, column)

    def formation_card_wire(self, card, plan):
        card_id = card.card_id
        if card_id.startswith('p_card-'):
            return card_id
        if not card_id.isdecimal():
            return None
        row = self.formation_matcher.cards.get(int(card_id), {})
        if wire := row.get('internal_id'):
            return wire
        cards = read_exam_card_catalog(plan, native=True)
        try:
            return _wire_card(SimpleNamespace(cards=cards), card_id, card.upgraded, native=True)[0]
        except ValueError:
            return None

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

        from .hif_choice_panel import CHOICE_BOXES, selected_move_form
        from .hif_choice_scroll import low_move_layout, move_viewport_at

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
        from .hif_choice_panel import CHOICE_BOXES
        from .hif_choice_scroll import low_move_layout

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
        from .live_core.hand import HandFrame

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
        if not boxes or not getattr(self, 'hiro_policy_route', False):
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
        from .live_core.hand import bind_titles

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

        from .live_core.hand import estimate_covered_forms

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

            from .exam_hand import correct_full_grade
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
        from .live_core.hand import clipped_matches, hand_title_region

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
            from .idol_road_formation import gallery_hand_id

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
        if BattleRecognitionMixin._hif_has_select(context, image, box):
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

    def read_exam_position(self, image):
        rank = hud.live_ranking(self, image, read_idol_road_live_ranking, hiro=True)
        attribute = self.read_audition_attribute(image, (95, 48, 141, 49))
        score = rank['score'] if rank is not None else None
        hud.note_ranking(self, image, rank, score=score)
        return attribute, score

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

    def read_recorded_preview(self, image, slot):
        """Read an already selected card only as evidence for the pending replay tap.

        Never cache this raised row as a playable hand or accept it as a successor.
        """
        if self.algorithm != 'recorded' or self.live_screen is None:
            return None
        boxes, playable = preview_hand_boxes(image, self, *self.hand_boxes(image), slot=slot,
                                            count=len(self.live_screen.boxes))
        raised = [i for i, box in enumerate(boxes) if self._hif_card_is_raised(box)]
        if raised != [slot] or slot not in playable or len(boxes) != len(self.live_screen.boxes):
            return None
        expected = self.live_screen.observation.hand[slot]
        if not _raised_card_matches(self, image, boxes, slot, expected):
            return None
        # The raised target, its title and the actual resources below identify
        # this preview. The SKIP region is only used to read its recovery value.
        return self._read_hand_frame(image, None, HIRO_SKIP_BOX, boxes, playable, slot)

    def _recorded_preview_title(self, image, boxes, slot, expected):
        # A full-strip text rectangle can extend past both edges of a raised
        # card. Re-read the visible title band, without borrowing a neighbour.
        left, top, width, height = boxes[slot]
        if slot + 1 < len(boxes):
            width = min(width, boxes[slot + 1][0] - left)
        catalog = getattr(self, '_hand_title_catalog', None)
        if width <= 0 or not catalog or catalog[0] is not self.kernel.cards:
            return False
        rows = [row for row in self.ocr(image, roi=(left, top + height - 40, width, 40)) if row.score >= .95]
        return len(rows) == 1 and catalog[1].get(self.normalize_hand_title(rows[0].text)) == {expected}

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
        if getattr(self, 'hiro_policy_route', False):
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
        return TowerScreen(observation, boxes, skip, visible_bottles)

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
        if first_tap:
            # A first tap can itself play a card. Only report it if the resulting
            # position is supported independently of an automatic turn advance.
            step = self.native_session.observe_frame(before, action, frame)
            candidate = self.native_session.candidate
            played_delta = self.native_session.observed_delta if step is not None else {}
            resources = {'stamina', 'genki'}
            played_values_match = step is not None and resources.isdisjoint(played_delta)
            passive = (frame.turns < previous.turns and (frame.stamina, frame.genki) ==
                       (previous.stamina, previous.genki))
            # This is the counterfactual for a first tap without SELECT. It
            # cannot learn cards to manufacture a second explanation for a play.
            request = self.native_session.observed_position(before, frame, allow_new_draw=False) if passive else None
            passive_values_match = request is not None and resources.isdisjoint(self.native_session.observed_delta)
            if played_values_match == passive_values_match:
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
                      turns=frame.turns, hand=frame.hand, score=frame.score,
                      observed_minus_model=self.native_session.observed_delta))
        return ExamReobserved(request) if request is not None else step

    def accept_live_screen(self, fresh, request):
        if request.state.turn > len(self.observed_types):
            self.observed_types.append(ATTRIBUTES.index(fresh.observation.attribute) + 1)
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
            current = TowerScreen(replace(before, hand=observed, playable=playable), boxes, first.skip, first.drinks)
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
            from .live_core.dialogs import resolve_overlay

            return (resolve_overlay(self, frame) is None and not read_exam_select_markers(self.context, frame)[1]
                    and (self.finished_rank_banner(frame) if ranking else playing(frame)))

        def pulse(point):
            if getattr(self.click, 'hiro_tap_checked', False) is True:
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
            from .drink_icons import weak_slot_point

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

    def inspect_formation_effects(self, image, layer):
        icons = cv2.cvtColor(image[45:106, 373:520], cv2.COLOR_BGR2HSV)
        if not (icons[:, :, 1] > 130).any():
            return {}
        self.click((409, 75), purpose='open-formation-effects')

        def read(frame):
            page = read_formation_effects_page(frame, self.ocr(frame))
            return page if page is not None and page.layer == layer else None

        page = self.poll(read, 'formation-effects')
        rows = {row.turn: row for row in page.rows}
        variants = tower_stage_descriptions(layer)
        try:
            completed = complete_formation_effects(rows, variants)
            while completed is rows and not page.at_bottom:
                job = self.context.tasker.controller.post_swipe(550, 846, 550, 410, 400).wait()
                self.log(dict(event='idol_road_maa_input', purpose='scroll-formation-effects',
                              frame_id=self.frame_id, job_id=job.job_id, succeeded=job.succeeded))
                if not job.succeeded:
                    raise ValueError('idol_road_formation_effects_scroll_failed')

                def advanced(frame):
                    observed = read(frame)
                    return observed if observed is not None and observed != page else None

                page = self.poll(advanced, 'formation-effects-scroll')
                rows.update({row.turn: row for row in page.rows})
                completed = complete_formation_effects(rows, variants)
        finally:
            self.click(page.close, purpose='close-formation-effects')
        self.poll(lambda frame: frame if (overview := read_formation_overview(self.formation_ocr(frame)))
                  and overview.page == 1 and overview.layer == layer else None, 'formation-after-effects')
        if not completed:
            raise ValueError('idol_road_native_gimmick_variant_unread')
        self.log(dict(event='idol_road_formation_effects', layer=layer, rows=[vars(row) for row in completed.values()],
                      master_completed=[turn for turn, row in completed.items() if rows.get(turn) != row],
                      unmapped=[row.turn for row in completed.values() if not tower_field_rule(row.description)]))
        return completed

    @staticmethod
    def same_live(left, right):
        a, b = left.observation, right.observation
        return (a.turns, a.attribute, a.hand, a.drinks, a.score, a.stamina, a.genki, a.statuses, a.status_slots) == (
                b.turns, b.attribute, b.hand, b.drinks, b.score, b.stamina, b.genki, b.statuses, b.status_slots)

    def observed_item_uses(self):
        limited = frozenset(item for item, limit in self.item_uses.items() if limit is not None)
        if not limited:
            return hud.note_items(self, {})
        try:
            observed = read_bound_item_uses(self.context, self.image, _data('hif_item_icons'), limited)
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
            from .live_core.choices import covers_drink_point
            from .live_core.dialogs import visible_drink_use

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
        from .live_core.dialogs import resolve_overlay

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

    def read_result_page(self, image):
        hiro = getattr(self, 'hiro_policy_route', False)
        next_seen = bool(self.recognition('IdolRoadAutoNext', image)) if hiro else None
        return read_idol_road_result_frame(self.ocr, image, idol_name=self._tower_result_name(),
                                           hiro=hiro, confirmed_next=next_seen)

    def _tower_result_name(self):
        overview = getattr(getattr(self, 'loadout', None), 'overview', None)
        return getattr(overview, 'idol_name', None) or getattr(self, 'screen_idol_name', None)

    def read_unscored_failure(self, image):
        from .exam_hud import exam_failed_header

        if (exam_failed_header(image, self.ocr) and tower_retry_dialog_roi(image) is None
                and not any(tower_flow.is_result_overlay(row.text) for row in self.ocr(image, roi=(0, 0, 720, 1280)))):
            return dict(rank=None, score=None, failed=True)
        return None

    def result_page_ready(self, image):
        return bool(self.recognition('IdolRoadRetry', image) or self.recognition('IdolRoadAutoNext', image))

    def read_hiro_tower_settlement(self, image):
        from .exam_loop import ExamSettlement

        if (self.recognition('ProduceRecognitionHealthFlag', image) or self.recognition('IdolRoadRankingUpdate', image)
                or tower_retry_dialog_roi(image) is not None):
            return None
        if self.result_page_ready(image):
            result = self.read_result_page(image)
            if result is not None:
                return ExamSettlement(result['rank'], result['score'], None, failed=result['rank'] > 3)
            if self.read_unscored_failure(image) is not None:
                return ExamSettlement(None, None, None, failed=True)
            if self.target('IdolRoadAutoNext', image):
                page = read_idol_road_result_frame(self.ocr, image, idol_name=self._tower_result_name(), hiro=True,
                                                   confirmed_next=True, allow_unscored=True)
                if page is not None and not page.get('failed'):
                    return ExamSettlement(page['rank'], page['score'], None)
        if self.target('IdolRoadBackToList', image):
            self.screen_clear = read_tower_clear_result(
                image, self.ocr(image), ocr=self.ocr, layer=getattr(self, 'last_settled_layer', None))
            if self.screen_clear is not None:
                return ExamSettlement(None, None, None)
        return None

    def run_hiro_screen_tower(self, *, retry, recommended=False, opening_drinks=False):
        """Resume the visible exam with Hiro when no usable model start exists."""
        from .hiro_maa_exam import run_maa_screen_exam

        self.screen_clear = None
        return run_maa_screen_exam(self, self.read_hiro_tower_settlement,
                                   label='tower-recommended' if recommended else 'tower-x', retry=retry,
                                   capture=self.capture, policy='recommended' if recommended else 'hiro-screen',
                                   opening_drinks=opening_drinks)

    @guarded_tower_result
    def confirm_ranking_update(self, *, layer=None, first=None):
        return self._confirm_ranking_update(layer=layer, first=first)

    def _confirm_ranking_update(self, *, layer=None, first=None):
        """Dismiss a stable ranking popup and read back the same settlement page."""
        stable, sent_points, previous_result = None, None, None
        sent_at, repeated = None, False

        def observe_popup(image, box):
            nonlocal stable, sent_points, sent_at, repeated
            if image.shape != (1280, 720, 3):
                stable = None
                return
            points = image[630:693, 235:485].copy()
            now = time.monotonic()
            if stable is None or box != stable[0] or not _same_ranking_points(points, stable[1]):
                stable = box, points, now
                return
            if now - stable[2] < _RANKING_UPDATE_STABLE_S:
                return
            if sent_at is not None:
                if repeated or now - sent_at < _RANKING_UPDATE_RETRY_S or not _same_ranking_points(points, sent_points):
                    return
                repeated = True
            self.click(_center(box), purpose='tower-ranking-update-ok-repeat' if repeated else 'tower-ranking-update-ok')
            sent_points, sent_at = points, time.monotonic()
            stable = None

        def read(image):
            nonlocal stable, previous_result
            update = self.recognition('IdolRoadRankingUpdate', image)
            if update is not None:
                previous_result = None
                observe_popup(image, tuple(update.box))
                return None
            stable = None
            result = None
            if self.target('IdolRoadBackToList', image):
                result = read_tower_clear_result(image, self.ocr(image), ocr=self.ocr, layer=layer)
            if result is not None and result == previous_result:
                self.log(dict(event='idol_road_ranking_update_confirmed', layer=result[0],
                              clicks=2 if repeated else int(sent_at is not None)))
                return result, image
            previous_result = result
            return None

        if first is not None:
            observe_popup(*first)
        return self.poll(read, 'tower-ranking-update-confirm')

    @guarded_tower_result
    def settle_hiro_tower(self, result, attempts, *, screen_run=None):
        """Resolve the Maa page corresponding to Hiro's result verdict."""
        layer = self.loadout.overview.layer if screen_run is None else getattr(self, 'last_settled_layer', None)
        failed = getattr(result, 'failed', False) or (result.rank is not None and result.rank > 3)
        cleared = not failed and (result.rank is not None or screen_run is not None)
        stars, overview = 0, False
        update_confirmed = False

        def ranking_update(image):
            nonlocal update_confirmed
            if not cleared:
                return None
            update = self.recognition('IdolRoadRankingUpdate', image)
            if update is None:
                return None
            if update_confirmed:
                raise ExamNoProgress('idol_road_no_progress:tower-ranking-update-confirm')
            confirmed = self._confirm_ranking_update(layer=layer, first=(image, tuple(update.box)))
            update_confirmed = True
            return confirmed

        def result_button(node, image):
            confirmed = ranking_update(image)
            return self.target(node, confirmed[1] if confirmed is not None else image)

        ready = self.screen_clear if screen_run is not None else None
        if cleared and ready is not None:
            if layer is not None and layer != ready[0]:
                raise ValueError('idol_road_displayed_result_unread')
            layer, stars = ready
        elif cleared:
            target = self.poll(lambda image: self.target('IdolRoadAutoNext', image), 'tower-ranking-next')
            self.click(_center(target), purpose='tower-ranking-next')

            previous_clear = None
            next_sent = time.monotonic()
            next_repeated = False

            def clear_page(image):
                nonlocal previous_clear, next_repeated
                confirmed = ranking_update(image)
                if confirmed is not None:
                    return confirmed[0], False
                rows = self.ocr(image)
                settled = read_tower_clear_result(image, rows, ocr=self.ocr, layer=layer)
                if settled is not None and settled[1] == 3:
                    return settled, False
                if settled is not None and settled == previous_clear:
                    return settled, False
                previous_clear = settled
                if settled is not None:
                    return None
                floor = read_floor_overview(image, rows, self.target('IdolRoadStartFlag', image))
                if floor is not None and floor.number == layer and floor.stars == 3:
                    return (layer, 3), True
                if not next_repeated and time.monotonic() - next_sent >= tower_flow.RESULT_REDO_S:
                    again = self.target('IdolRoadAutoNext', image)
                    current = self.read_result_page(image) if again else None
                    if current is not None and (current['rank'], current['score']) == (result.rank, result.score):
                        self.click(_center(again), purpose='tower-ranking-next-repeat')
                        next_repeated = True
                return None

            (layer, stars), overview = self.poll(clear_page, 'tower-clear-result')
        self.last_settled_layer = layer
        screen_idol = getattr(self, 'screen_tower_idol', None)
        cache = getattr(self, '_tower_result_cache', None)
        screen_cache = getattr(self, '_screen_attempt_cache', None)
        receipt = cache.active_id() if cache is not None else None
        series = cache.retry_series_id() if cache is not None else None
        if screen_run is None:
            verdict = attempts.hiro_result(self.loadout, result, stars=stars, receipt=receipt, series=series)
        elif layer is not None and screen_idol is not None:
            verdict = attempts.stage_result(attempts.stage_path(screen_idol, layer), layer, result,
                                            stars=stars, receipt=receipt, series=series)
        elif screen_cache is not None:
            verdict = screen_cache.screen_result(attempts, screen_run, layer, result, cleared=cleared, stars=stars)
        else:
            if layer is not None and None in screen_run.tries:
                screen_run.tries[layer] = screen_run.tries.pop(None)
                if None in screen_run.best:
                    screen_run.best[layer] = screen_run.best.pop(None)
            verdict = attempts.verdict(screen_run, layer, cleared, stars) if attempts else screen_run.after_result(
                layer, cleared=cleared, stars=stars)
        reported = 'complete' if verdict == 'stop' and getattr(self, 'algorithm', None) == 'recorded' else verdict
        self.log(dict(event='hiro_tower_result', layer=layer, rank=result.rank, score=result.score,
                      stars=stars, verdict=reported, failed=failed))
        if verdict == 'retry':
            target = self.poll(lambda image: result_button('IdolRoadRetry', image), 'tower-result-retry')
            self.click(_center(target), purpose='tower-result-retry')
            self._tower_retry_result = (time.monotonic(), layer, failed, stars, result)
        elif verdict == 'next' and not overview:
            target = self.poll(lambda image: result_button('IdolRoadBackToList', image), 'tower-result-overview')
            self.click(_center(target), purpose='tower-result-overview')
            start = time.monotonic()
            repeated = False

            def departure(image):
                nonlocal repeated
                if ranking_update(image) is not None:
                    # Resume the return-to-list wait from the confirmed result.
                    return False
                if any(self.recognition(node, image) for node in (
                        'IdolRoadFloorOverview', 'IdolRoadFormationPage', 'IdolRoadStartNextFlag')):
                    return True
                if repeated or time.monotonic() - start < tower_flow.RESULT_REDO_S:
                    return None
                again = self.target('IdolRoadBackToList', image)
                if again is None:
                    return None
                if failed:
                    current = self.read_result_page(image) or self.read_unscored_failure(image)
                    same = current is not None and (current['rank'], current['score']) == (result.rank, result.score)
                else:
                    same = read_tower_clear_result(image, self.ocr(image), ocr=self.ocr, layer=layer) == (layer, stars)
                if same:
                    self.click(_center(again), purpose='tower-result-overview-repeat')
                    repeated = True
                return None

            if self.poll(departure, 'tower-next-page') is False:
                self.poll(departure, 'tower-next-page')
        if cache is not None and verdict == 'next':
            cache.finish()
            self._tower_result_cache = None
        if screen_cache is not None and verdict == 'next':
            screen_cache.finish_screen_challenge()
        return verdict

    def action_feedback(self, before, action, *, hiro_ui=False):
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

            from .idol_road_choice import confirm_move_limit, execute_native_choice, following_choice_visible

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

        def read(image, *, after_timeout=False, choices_only=False, choice_heading=None):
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
                if after_timeout or hiro_ui:
                    return None
                if self.native_session:
                    native_choice(image, panel=True)
                    return None
                return self.read_choice(image, before, projected(), drinks, panel=True)
            if (hiro_ui and self.native_session and action.kind is ActionKind.PLAY_CARD and confirmation is None
                    and not self.native_session.choice_receipts):
                # A first tap alone can mean either a play or the game ending a turn.
                # Compare those explanations once instead of retrying as a confirmed play.
                return self.reobserve_pending(image, before, action, first_tap=True)
            now = time.monotonic()
            if not hiro_ui and not after_timeout and now >= next_dialog_click:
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
                if after_timeout or hiro_ui:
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
                if after_timeout or (hiro_ui and self.native_session):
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
                                                     confirmed=confirmation is not None)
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
        confirmed_lesson = confirmed and action.kind is ActionKind.PLAY_CARD and exam.get('lesson')
        receipt = {'previous_frame': previous_frame} if action.kind is ActionKind.END_TURN else {}
        if confirmed_lesson:
            # Course effects can change the next action budget along with the visible hand.
            # Reconcile the confirmation before accepting a partial hand update.
            receipt = {'confirmed_card': True, 'previous_frame': previous_frame}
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
        elif (confirmed and action.kind is ActionKind.PLAY_CARD and exam.get('produce') not in (None, 'tower')
              and previous_frame is not None and action.source_slot in previous_frame.estimated_upgrade_slots):
            from agent.route.battle_policy import CHINAI_PROFILE

            # Supply the original evidence without enabling the confirmed-play
            # fallback before the usual overlap reread.
            saved = getattr(self, 'pending_record', None)
            if (saved and getattr(self, 'algorithm', None) != CHINAI_PROFILE
                    and (saved.get('run') == getattr(self, 'position_owner', None)
                         or previous_frame.frame_id == f"{saved.get('run')}:{saved.get('frame_id')}")):
                receipt['covered_play'] = previous_frame, saved
        step = self.native_session.observe_frame(before, action, frame, **receipt)
        same_turn_upgrade = (confirmed and not confirmed_lesson and previous_frame is not None
                             and frame.turns == previous_frame.turns and frame.explicit_upgrade_slots)
        if step is None and same_turn_upgrade:
            # Use the new title evidence before narrowing the artwork
            # reader to the forms the simulation already knows.
            step = self.native_session.observe_frame(before, action, frame, confirmed_card=True,
                                                     previous_frame=previous_frame)
        if step is None:
            confirmed_play = (confirmed and previous_frame is not None and frame.end_available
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
            if step is None and confirmed and not confirmed_lesson and (frame_changed or not same_turn_upgrade):
                step = self.native_session.observe_frame(before, action, frame, confirmed_card=True,
                                                         previous_frame=previous_frame)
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

    def record_native_choice(self, menu, receipt):
        self.native_session.record_choice(menu, receipt)
        self.log(dict(event='idol_road_native_choice_receipt', **vars(receipt)))

    def restore_tower_opening(self, algorithm, client_size, cache):
        """Rebind only a recorded opening that has no later Maa input."""
        if not cache.has_verified_formation():
            return False
        pending_hold = cache.read_opening_hold()
        if not cache.has_opening() and not pending_hold:
            return False
        self.client_size, self.algorithm = client_size, algorithm
        self.prepare(algorithm, cached=cache.load(require_verified=True))
        if pending_hold:
            self._opening_move_cache = cache
            self.live_screen = self.poll(self.stable_tower_opening(), 'opening-hud')
            if cache.has_opening():
                if not cache.opening_matches(self.live_screen.observation):
                    raise ValueError('idol_road_opening_held_card_unverified')
            else:
                cache.update_opening(self.live_screen.observation)
            self._tower_opening_cache = cache
            return True
        fresh = self.read_tower_opening(self.capture())
        if fresh is None or not cache.opening_matches(fresh.observation):
            self.loadout = None
            return False
        self.live_screen = fresh
        self._tower_opening_cache = cache
        return True

    def save_committed_exam(self, request, frame):
        from .idol_road_navigation import TowerLoadoutCache

        cache = self.exam_position_cache()
        if cache is None or self.native_session is None or getattr(self, '_saved_exam_frame', None) == frame.frame_id:
            return
        position = self.native_session.committed_position(request)
        if position is not None:
            try:
                cache.record_position(dict(position, algorithm=self.algorithm, frame=TowerLoadoutCache._opening_key(frame),
                                           estimated_upgrade_slots=sorted(frame.estimated_upgrade_slots)))
            except OSError as error:
                self.log(dict(event='idol_road_committed_position_not_saved', reason=str(error)))
                # An ordinary idle checkpoint can be recreated. After a real
                # opening pick this would erase the only evidence of Hold.
                if getattr(self, 'opening_hold', None) is not None:
                    raise
            else:
                self._saved_exam_frame = frame.frame_id

    def restore_tower_position(self, algorithm, client_size, cache):
        """Bind an idle, previously committed position to a fresh Maa frame."""
        if not cache.has_verified_formation() or (saved := cache.committed_position()) is None:
            return False
        try:
            self.client_size, self.algorithm = client_size, algorithm
            if algorithm == 'gakumas-engine' and (
                    not saved.get('receipt') or saved['receipt'] != cache.active_id()
                    or saved.get('unknown_deck') != 0 or saved.get('algorithm') != algorithm):
                raise ValueError('idol_road_engine_resume_unverified')
            self.prepare(algorithm, cached=cache.load(require_verified=True))
            fresh = self.observe_live(self.capture())
            if (self.native_rules is not None and fresh is not None and saved['algorithm'] == self.algorithm
                    and saved['frame'] == cache._opening_key(fresh.observation)):
                frame = fresh.observation
                self.observed_types.clear()
                self._restored_exam_box, self.native_session = open_native_decision_box(
                    self.algorithm, self.native_rules, None, self.loadout, self.observed_types, item_uses={},
                    statuses=(), rust_stage=self.rust_stage, resumed=(saved, frame))
                self.live_screen = fresh
                self._tower_result_cache = cache
                self._saved_exam_frame = frame.frame_id
                return True
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            if isinstance(error, TowerDateChanged) or algorithm == 'gakumas-engine':
                raise
            self.log(dict(event='idol_road_committed_position_unavailable', reason=str(error)))
        if algorithm == 'gakumas-engine':
            # A committed position supersedes the opening. Never erase it or
            # reconstruct an older turn when a live comparison fails.
            raise ValueError('idol_road_engine_resume_unverified')
        cache.record_position(None)
        return False

    def run(self, algorithm, *, client_size, retry=None, attempts=None, saved=None, settle_in_route=False):
        if algorithm == 'recorded':
            raise ValueError('高分路线不能作为普通爬塔策略')
        engine = algorithm == 'gakumas-engine'
        # The continuous route counts a completed floor in settle_hiro_tower.
        # The single-exam caller has no external settlement handler.
        count_here = not (settle_in_route or engine)
        if engine:
            if retry is not None:
                # A bare in-memory preparation has neither an active receipt nor a retry series.
                raise ValueError('idol_road_engine_resume_unverified')
        self.hiro_policy_route = True
        self.unplayable_drinks.clear()
        self.observed_types.clear()
        self.native_session = None
        self.client_size = client_size
        self.algorithm = algorithm

        def check_retry_budget():
            if attempts is None:
                return
            try:
                series = saved[0].retry_series_id() if saved is not None else None
                allowed = attempts.allowed(self.loadout, series=series)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.log(dict(event='idol_road_daily_attempts_unread', reason=str(error)))
                raise ValueError('无法核对本轮重试次数，未确认再挑战。') from error
            if not allowed:
                raise ValueError('idol_road_retry_limit_reached')

        retrying = retry is not None or (saved is not None and saved[1])
        if retry is not None:
            self.__dict__.update(vars(retry))
            self.native_session = None
        self._opening_move_cache = saved[0] if saved is not None else None
        if retrying or self.live_screen is None:
            self.opening_hold = None
            self._opening_hold_checked = False
        read_opening = self.stable_tower_opening()
        if retrying:
            if retry is None:
                self.prepare(algorithm, cached=saved[0].load(require_verified=True))
            if engine:
                if attempts is None:
                    raise ValueError('idol_road_engine_resume_unverified')
                cache = saved[0]
                attempts.require_engine_retry(self.loadout, cache.retry_series_id(), cache.active_id())
                self.enter_formation_retry(rebuild=False, reserve=lambda: cache.reserve_engine_retry(self.loadout, attempts))
            else:
                check_retry_budget()
                if saved is not None:
                    saved[0].update_opening(None)
                self.enter_same_formation_retry()
            _, self.live_screen = self.poll(lambda image: self.after_retry(image, read_opening),
                                            'retry-opening-or-formation')
            if engine and self.live_screen is None:
                from .idol_road_engine import recheck_formation

                recheck_formation(self, self.loadout.document, report=lambda message: self.log(
                    dict(event='idol_road_engine_formation', message=message)))
        if self.live_screen is None:
            if not retrying:
                if saved is None:
                    self.prepare(algorithm)
                else:
                    self.prepare(algorithm, remember=saved[0])

            def challenge_target(image):
                target = self.target('IdolRoadStart', image)
                if engine and target:
                    overview = read_formation_overview(self.formation_ocr(image))
                    if overview is None or overview.page != 2 or tower_entry_header(image) is not None:
                        return None
                    if overview.layer != self.loadout.overview.layer:
                        raise ValueError('idol_road_engine_formation_unverified')
                return target

            target = self.poll(challenge_target, 'challenge')
            if engine:
                from .hiro_maa_exam import confirmed_tower_job
                from .idol_road_navigation import tower_game_day

                if self.loadout.day != tower_game_day():
                    raise ValueError('idol_road_engine_formation_unverified')
                confirmed_tower_job(self.click(_center(target), purpose='challenge'))
            else:
                self.click(_center(target), purpose='challenge')
            self.live_screen = self.poll(read_opening, 'opening-hud')
        if saved is not None and getattr(self, '_tower_opening_cache', None) is None:
            saved[0].update_opening(self.live_screen.observation)
            self._tower_opening_cache = saved[0]
        if saved is not None:
            self._tower_result_cache = saved[0]
        return self.run_live_exam(attempts=attempts if count_here else None,
                                  hiro_label=f'tower-{self.loadout.overview.layer}')

    def run_live_exam(self, *, attempts=None, exam=None, hiro_label=None, hiro_session=None):
        from .hiro_maa_exam import run_maa_exam
        from .live_core.opening import opening_held_cards

        if getattr(self, 'algorithm', None) == 'gakumas-engine' and (
                self.native_rules is None or self.rust_stage is None or self.unread_formation_cards != 0):
            raise ValueError('idol_road_engine_stage_unbound')
        # The label identifies the round in the log. It must not select a
        # different input loop, even for callers continuing a saved attempt.
        label = hiro_label or getattr(self, 'label', None) or f'tower-{self.loadout.overview.layer}'
        self.hiro_policy_route = True
        restored = getattr(self, '_restored_exam_box', None)
        if restored is not None:
            self._restored_exam_box = None
            return run_maa_exam(self, restored, self.native_legal_reader(), label=label, session=hiro_session,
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

        result = run_maa_exam(self, box, legal, label=label, session=hiro_session,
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
                    self.log(dict(event='exam_item_uses_reconciled', frame_id=request.snapshot_id,
                                  observed_minus_model=changes))
            return tuple(action for action in self.native_session.legal_actions(request, observed)
                         if action.kind is not ActionKind.USE_DRINK
                         or (request.state.turn, action.source_slot) not in self.unplayable_drinks)

        return legal
