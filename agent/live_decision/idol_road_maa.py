"""Maa's Idol Road battle callback, from formation through the ranking page."""
from __future__ import annotations

import re
import csv
import time
from types import SimpleNamespace
from collections import Counter
from dataclasses import replace, dataclass

import cv2

from .exam_hud import battle_dialog_header as _battle_dialog_header
from .exam_hand import preview_hand_boxes
from .exam_loop import ExamNoProgress
from .live_core import hud
from .live_core import tower as tower_flow
from .drink_icons import EVENT_GREEN_JUICE_ID, load_default_drink_icons
from .hif_upstream_ui import HIRO_SKIP_BOX
from .hif_gkms_runtime import require_resources, require_uinet21_resources
from .idol_road_battle import (
    _wire_card,
    read_idol_road_loadout,
    read_idol_road_live_ranking,
    read_idol_road_result_frame,
)
from .live_core.timing import STABLE_GAP
from .high_score.kernel import PythonNiaProKernel
from .live_core.session import TargetChanged
from .idol_road_timeline import tower_field_rule, complete_formation_effects, read_formation_effects_page
from .live_core.maa_exam import guarded_sample_retry, guarded_tower_result
from .live_core.maa_host import (
    TowerScreen as TowerScreen,
)
from .live_core.maa_host import (
    MaaBattleHost,
    _data,
    _center,
    _raised_card_matches,
    read_exam_card_catalog,
)
from .live_core.maa_host import (
    RecordedCardConfirmation as RecordedCardConfirmation,
)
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
from .idol_road_card_rules import (
    TowerCardKernel,
    bind_tower_stage,
    tower_stage_rules,
    tower_item_catalog,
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
from .high_score.catalog_v2 import compile_item_catalog, compile_drink_catalog
from .high_score.decision_box import open_native_decision_box
from .high_score.policy_factory import (
    prepare_policy,
    describe_policy,
    allows_screen_resume,
    supports_native_policy,
)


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
    from .live_core.maa_exam import confirmed_tower_job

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


_RANKING_UPDATE_STABLE_S = .6
_RANKING_UPDATE_RETRY_S = 1.5


def _same_ranking_points(first, second):
    # Match the large total in the popup, allowing minor background animation.
    return cv2.absdiff(first, second).mean() <= 6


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


class IdolRoadMaaBattle(MaaBattleHost):
    """Tower formation, navigation, free retry and result handback."""

    guard_tower_controls = False

    def capture(self):
        image = super().capture()
        self.check_tower_date(image)
        return image

    def exam_position_cache(self):
        return getattr(self, '_tower_result_cache', None)

    def click(self, point, *, purpose, revalidate=None, prepare=None):
        from agent.production.runtime import guard as runtime_guard

        if self.guard_tower_controls and not getattr(self.click, 'maa_tap_checked', False):
            from agent.production.runtime import frame as frames

            from .live_core.device import maa_ocr, maa_guard_screen
            screen = frames.Screen(SimpleNamespace(screenshot=self.capture), time.monotonic)
            if self.sequence:
                screen.frame = frames.Frame(self.image, self._captured_at)
            original = screen.frame
            with maa_ocr(self.ocr):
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
        return super().click(point, purpose=purpose)

    # A recorded action runs the existing tower guard here. The standard
    # exam adapter supplies its own guard and bypasses this inner one.
    click.replay_guard = True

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

    def formation_ocr(self, image):
        return tuple(dict(text=row.text, box=tuple(row.box)) for row in self.ocr(image))

    def check_tower_date(self, image):
        if getattr(self, 'tower_date_watch', False) and tower_date_button(
                image, self.ocr, header=_battle_dialog_header) is not None:
            raise TowerDateChanged('idol_road_date_changed')

    def resume_tower_after_date(self, idol):
        from agent.production.runtime import play as runtime_play

        from .live_core.device import MaaDevice, maa_route

        def authorize():
            if not self._authorized():
                raise ValueError('the active Maa input endpoint changed')

        self.tower_date_watch = False
        from agent.production.loop import date_change as date
        session = SimpleNamespace(recover=lambda event, detail: self.log(dict(event='hiro_tower_' + event,
                                                                              detail=detail)))
        device = MaaDevice(self.context, authorize, log=self.log)
        with maa_route(device, self.ocr, session=session, dialog_words=tower_flow.RETRY_COST_WORDS) as runtime:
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
        if not (recorded or getattr(self, 'shared_exam', False)):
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

    def prepare(self, algorithm, *, cached=None, remember=None):
        from agent.production.bench_bridge import tower as bench_bridge_tower

        self.algorithm = algorithm
        spec = describe_policy(algorithm)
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

            prepare_policy(algorithm)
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
                elif spec and spec.stage_fallback:
                    fallback = spec.stage_fallback
                    if fallback == 'uinet-2.1':
                        require_uinet21_resources()
                    else:
                        prepare_policy(fallback)
                    self.algorithm = fallback
                    spec = describe_policy(fallback)
                    self.log(dict(event='idol_road_policy_fallback', requested_algorithm=algorithm,
                                  algorithm=self.algorithm, reason=str(error)))
                elif spec and spec.requires_stage:
                    raise
            else:
                if spec and spec.requires_stage:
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
        if unread and (not native or (spec and spec.full_deck)):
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

        from .live_core.maa_exam import confirmed_tower_job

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

    def read_exam_position(self, image):
        rank = hud.live_ranking(self, image, read_idol_road_live_ranking, hiro=True)
        attribute = self.read_audition_attribute(image, (95, 48, 141, 49))
        score = rank['score'] if rank is not None else None
        hud.note_ranking(self, image, rank, score=score)
        return attribute, score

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

    def read_result_page(self, image):
        hiro = getattr(self, 'shared_exam', False)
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
        from .live_core.maa_exam import run_maa_screen_exam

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

    def _restore_tower_exam(self, saved, cache):
        """Let the same live observer handle a delivered action and a delayed idle update."""
        from uuid import uuid4

        from .live_core.hand import retained_idle_hand
        from .live_core.receipts import verify_pending_dispatch

        pending = saved.get('pending')
        if pending:
            verify_pending_dispatch(pending)
            before = self._prior_frame(saved)
            fresh = None
        else:
            image = self.capture()
            if image is None:
                # A cached HUD without a capture is not a new observation.
                return False
            fresh = self.observe_live(image)
            if fresh is None:
                return False
            now = fresh.observation
            key = cache._opening_key(now)
            # A mask is a fact of the new image. It changes no card identity or rule state.
            reobserve = self.needs_reobservation(saved, key)
            before = self._prior_frame(saved) if reobserve else now
            grades = None
            if reobserve and not retained_idle_hand(before, now):
                grades = self.verified_hand_grades(image, fresh, before)
                if not grades:
                    return False

        self.observed_types.clear()
        box, self.native_session = open_native_decision_box(
            self.algorithm, self.native_rules, None, self.loadout, self.observed_types, item_uses={},
            statuses=(), rust_stage=self.rust_stage, resumed=(saved, before),
            label=f'tower-{self.loadout.overview.layer}')
        self._tower_result_cache = cache
        self.position_owner = uuid4().hex
        self._saved_exam_frame = None
        if pending:
            self._restored_exam_box = box
            self.pending_record = saved
            self.bind_dispatched_exam_action(before, saved)
            self.resume_panel = saved
            return True
        if reobserve:
            if not self.restore_idle_screen(box, saved, before, image, fresh, grades=grades):
                box.close()
                return False
        else:
            self.live_screen = fresh
        self._restored_exam_box = box
        self.save_committed_exam(box.request, self.live_screen.observation)
        return True

    def restore_tower_position(self, algorithm, client_size, cache):
        """Bind only this active attempt. A receipt never falls through to a new opening."""
        if not cache.has_verified_formation() or (saved := cache.committed_position()) is None:
            return False
        pending = saved.get('pending')
        try:
            self.client_size, self.algorithm = client_size, algorithm
            if algorithm == 'gakumas-engine' and (
                    not saved.get('receipt') or saved['receipt'] != cache.active_id()
                    or saved.get('unknown_deck') != 0 or saved.get('algorithm') != algorithm):
                raise ValueError('idol_road_engine_resume_unverified')
            self.prepare(algorithm, cached=cache.load(require_verified=True))
            if self.native_rules is not None and saved['algorithm'] == self.algorithm:
                if self._restore_tower_exam(saved, cache):
                    return True
            if pending:
                raise ValueError('上次未核销的考试动作仍由原策略持有。')
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            if pending or isinstance(error, TowerDateChanged) or not allows_screen_resume(algorithm):
                raise
            self.log(dict(event='idol_road_committed_position_unavailable', reason=str(error)))
        if not allows_screen_resume(algorithm):
            if algorithm != 'gakumas-engine':
                raise ValueError(f'{algorithm} 未能还原原局，已保留考试记录。')
            raise ValueError('idol_road_engine_resume_unverified')
        self.native_session = self.live_screen = self._restored_exam_box = None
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
        self.shared_exam = True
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
                from .live_core.maa_exam import confirmed_tower_job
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
                                  exam_label=f'tower-{self.loadout.overview.layer}')
