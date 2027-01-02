"""Navigate the exam deck on the active Maa session using GKH card and zone readers."""

import time
import unicodedata
from types import SimpleNamespace
from collections import Counter
from dataclasses import dataclass

from agent.production.vision import ocr, deck
from agent.production.vision import cards as card_vision
from agent.production.devices import active
from agent.production.produce import ops
from agent.production.produce import deck_review as review
from agent.production.runtime import interrupts
from agent.live_decision.live_core import deck_zones, deck_detail
from agent.live_decision.live_core.deck_detail import grid_upgrade_is_ambiguous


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
    if score < .82 or max(abs(x + half_w - ref_x), abs(y + half_h - ref_y)) > deck_zones.LAYOUT_JITTER:
        return None
    matches[max(0, y - half_h):y + half_h + 1, max(0, x - half_w):x + half_w + 1] = -1
    if score - float(matches.max()) < .15:
        return None
    return x1 + x + half_w, y1 + y + half_h


def _same_deck_button(previous, current):
    return current is not None and all(abs(a - b) <= deck_zones.LAYOUT_JITTER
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
    from agent.live_decision.live_core.device import maa_ocr

    with maa_ocr(ocr):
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


@dataclass(frozen=True)
class _CombatDeckDetailAttempt:
    previous: tuple
    target: tuple
    previous_customizations: tuple = ()
    origin: object = None


def _combat_deck_selected_detail(frame, layout):
    form = deck_detail.detail_form(frame)
    cursor = deck_detail.cursor_cells(frame, layout)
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


def review_hif_deck(capture_dir, plan_type, *, shoot, click, swipe, verify_zones=False):
    """Read a manual or resumed HIF deck, keeping the caller's badge reader."""
    counts = {}

    def read_page(image):
        return deck_zones.read_page(image, counts, verify_zones=verify_zones)

    def merge_pages(pages):
        return deck_zones.finish(pages, verify_zones=verify_zones)

    with deck.readers(match=exam_deck_card_reader(deck.match_grid_card, plan_type)), ops.capture_scope(None):
        return review.review_deck(shoot=shoot, click=click, swipe=swipe, ocr_texts=_deck_texts,
                                  read_page=read_page, merge_pages=merge_pages, save_dir=capture_dir)


def review_combat_deck(rt, plan_type, *, capture_dir=None, opening_seen=None, inspect_hand_growth=None,
                       verify_offhand_forms=None):
    """Use a separate scan for each actual panel, never shared across runs."""
    if inspect_hand_growth is not None:
        return _review_combat_hand_growth(rt, plan_type, opening_seen, inspect_hand_growth)
    if opening_seen is None:
        return review_hif_deck(capture_dir, plan_type, shoot=lambda: rt.screen.shot().img,
                               click=rt.device.tap, swipe=rt.device.swipe)
    return _DeckScan(rt, plan_type, opening_seen, verify_offhand_forms, capture_dir).run()


class _DeckScan:
    """One panel owns the pending swipe, current viewport and detail observations.

    Reading a page, recovering communication and resuming a scroll must all
    refer to the same generation. Only observed progress renews the scan.
    """

    def __init__(self, rt, plan_type, opening_seen, verify_offhand_forms, capture_dir):
        self.rt = rt
        self.plan_type = plan_type
        self.opening_seen = opening_seen
        self.verify_offhand_forms = verify_offhand_forms
        self.capture_dir = capture_dir
        self.sleep = active.sleep
        self.list_swipe = tuple(review.LIST_SWIPE)
        x1, y1, x2, y2 = self.list_swipe
        distance = y1 - y2
        stride = min(distance, round(deck.GEOMETRY['list']['row_pitch']))
        self.scan_swipe = (x1, y1, x2, y1 - stride)
        # Keep the original scan distance while leaving a full row for the strict merge.
        self.scan_limit = 1 + ((review.MAX_SCREENS - 1) * distance + stride - 1) // stride
        self.counts, self.totals, self.conflicts = {}, set(), set()
        self.log = getattr(getattr(self.rt, 'raw_device', None), 'log', None)
        self.panel_seen = False
        self.first_page_ready = False
        self.recovered_top = False
        self.top_verified = False
        self.closing = False
        self.screens = 0
        self.grade_conflicts = []
        self.detail_attempts = set()
        self.pages = []
        self.match_stock_card = deck.match_grid_card
        self.viewport, self.forward_pending, self.generation = None, False, 0
        self.viewport_frame = None
        self.forward_swipe = None
        self.retry_steps, self.progress_steps = set(), set()
        self.retry_count, self.retry_credits, self.owned_episode = 0, 0, None
        self.clock = getattr(self.rt, 'clock', time.monotonic)
        self.last_progress = self.clock()

    def raw_shoot(self):
        return self.rt.screen.shot().img

    def shoot(self):
        image = self.panel_shot(self.viewport, forward=self.forward_pending) if self.viewport is not None else self.raw_shoot()
        if self.closing or self.first_page_ready or not deck.is_deck_list(image):
            return image
        if not self.panel_seen:
            self.panel_seen = True
            return image  # The panel reader still waits for the opening animation.
        self.first_page_ready = True
        headings = deck_zones.read_headings(image, deck.LIST_VIEW)
        if not headings or headings[0][2] != 'hand':
            # Return the actual top frame before the reader stores its first image.
            # Otherwise it compares the next scrolled frame to the old bottom frame.
            self.recovered_top = True
            if self.log is not None:
                self.log(dict(event='hiro_combat_deck_top_recovery', headings=deck_zones.heading_receipts(headings)))
            image = review._to_end(self.raw_shoot, self.swipe, self.sleep, self.rt.clock, up=True)
            if not deck.is_deck_list(image):
                raise ValueError('cultivation_hajime_deck_panel_changed')
            headings = deck_zones.read_headings(image, deck.LIST_VIEW)
        self.top_verified = bool(headings and headings[0][2] == 'hand' and headings[0][3] > 0)
        return image

    @staticmethod
    def parts(read):
        zones = {name: zone['cards'] for name, zone in read.get('physical_zones', {}).items()}
        return {**zones, None: read.get('unlabelled_cards', ())}

    def read_strict_page(self, image, zone_counts):
        page = deck_zones.read_page(image, zone_counts)
        for name, cells in self.parts(page).items():
            for card in cells:
                known = (self.verify_offhand_forms or {}).get(card.get('card_id'), ())
                if (name in ('deck', None) and known and type(card.get('upgrade')) is int
                        and card['upgrade'] not in known):
                    card['offhand_grade_guess'] = card['upgrade']
                    card['upgrade'] = None
                if grid_upgrade_is_ambiguous(card):
                    card.update(upgrade=None, positive_upgrade_badge=True)
        return page

    @staticmethod
    def near(left, right):
        return len(left) == len(right) and all(abs(a - b) <= deck_zones.LAYOUT_JITTER
                                               for a, b in zip(left, right, strict=True))

    def read_same_layout(self, frame, reference):
        if not deck.is_deck_list(frame):
            return None
        check = self.read_strict_page(frame, self.counts.copy())
        expected, current = reference['headings'], check['headings']
        if (check['total_cards'] != reference['total_cards']
                or [(r['zone'], r['count']) for r in current] != [(r['zone'], r['count']) for r in expected]
                or not self.near([r['y'] for r in expected], [r['y'] for r in current])):
            return None
        return self.parts(check)

    def panel_changed(self, reason, *, forward=None, detail=None, mismatches=None):
        if self.log is not None:
            event = dict(event='hiro_combat_deck_comm_stop', reason=reason,
                         forward=self.forward_pending if forward is None else forward, forward_pending=self.forward_pending,
                         viewport=self.generation, retries=self.retry_count, retry_credits=self.retry_credits)
            if detail is not None:
                event['detail_target'] = detail.target
            if mismatches:
                event['mismatches'] = mismatches
            self.log(event)
        raise ValueError('cultivation_hajime_deck_panel_changed')

    def check_action_window(self):
        if self.clock() - self.last_progress > interrupts.COMM_RETRY_MAX_S:
            self.panel_changed('scan_panel_deadline')

    def record_progress(self, kind, key):
        mark = kind, key
        if mark in self.progress_steps:
            return
        self.progress_steps.add(mark)
        # Only distinct, verified progress renews the stale-control guard.
        # Never time out a progressing deck because earlier pages took time.
        self.last_progress = self.clock()
        if self.owned_episode is None or getattr(self.rt, '_comm_retry', None) is not self.owned_episode:
            return
        # Pinned Hiro treats confirmed progress as ending the consecutive
        # network episode. A scan still has its own page and retry limits.
        self.rt._comm_retry = None
        self.owned_episode = None
        self.retry_credits = min(self.retry_credits + 1, max(0, self.scan_limit - 1))
        if self.log is not None:
            self.log(dict(event='hiro_combat_deck_retry_progress', source=kind, viewport=self.generation,
                     retries=self.retry_count, retry_credits=self.retry_credits))

    def verify_panel(self, frame, reference, *, origin=None):
        if getattr(frame, 'has_dialog', False):
            self.panel_changed('restored_dialog_still_visible')
        layout = self.read_same_layout(frame.img, reference)
        expected = self.parts(reference)
        if layout is None or layout.keys() != expected.keys():
            self.panel_changed('restored_layout_changed', mismatches=[dict(total=reference['total_cards'],
                                                                       headings=reference['headings'])])
        mismatches = []
        for zone, cells in expected.items():
            confirmed = {(cell['row'], cell['col']): cell for cell in layout[zone]}
            if len(confirmed) != len(cells):
                self.panel_changed('restored_cells_changed', mismatches=[dict(zone=zone, expected=len(cells),
                                                                          observed=len(confirmed))])
            for cell in cells:
                current = confirmed.get((cell['row'], cell['col']))
                slot = zone, cell['row'], cell['col']
                if (current is None or not cell.get('center') or not current.get('center')
                        or not self.near(cell['center'], current['center'])):
                    self.panel_changed('restored_cells_changed', mismatches=[dict(slot=slot, expected_center=cell.get('center'),
                                                                              observed_center=(current or {}).get('center'))])
                if cell.get('card_id') is not None and current.get('card_id') != cell['card_id']:
                    mismatches.append(dict(slot=slot, center=cell['center'],
                                           expected=cell['card_id'], observed=current.get('card_id')))
        if not mismatches:
            return layout
        if origin is None:
            self.panel_changed('restored_cells_changed', mismatches=mismatches)

        # A clipped thumbnail may fluctuate while the panel stays in place.
        # The stock-only observations certify navigation, not the deck forms.
        before, after = self.stock_view(origin), self.stock_view(frame.img)
        before_cards = deck_zones.view_positions(before) if before is not None else None
        after_cards = deck_zones.view_positions(after) if after is not None else None
        accepted = deck_zones.view_positions(reference)
        if before_cards is None or after_cards is None or accepted is None:
            self.panel_changed('restored_stock_layout_unverified', mismatches=mismatches)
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
            self.panel_changed('restored_stock_identity_conflict', mismatches=stock_conflicts)
        if not deck_zones.rebound_view(before, after, max_shift=deck_zones.LAYOUT_JITTER, allow_unlabelled=True):
            self.panel_changed('restored_stock_layout_unverified', mismatches=mismatches)
        if self.log is not None:
            self.log(dict(event='hiro_combat_deck_restore_nav_only', viewport=self.generation, total=reference['total_cards'],
                     mismatches=mismatches))
        return self.parts(after)

    def stock_view(self, image):
        if not deck.is_deck_list(image):
            return None
        with deck.readers(match=self.match_stock_card):
            return deck_zones.read_page(image, self.counts.copy())

    def reissue_rebounded_swipe(self, frame, reference, step):
        if self.closing or self.forward_swipe is None or self.conflicts or len(self.totals) != 1:
            self.panel_changed('restored_forward_unverified')
        gesture, origin = self.forward_swipe
        before = self.stock_view(origin)
        first = self.stock_view(frame.img)
        if (not deck_zones.rebound_view(reference, before)
                or not deck_zones.rebound_view(before, first)
                or not deck_zones.rebound_view(reference, first)):
            self.panel_changed('restored_forward_unverified')
        self.sleep(0.2)
        fresh = self.rt.screen.shot()
        second = None if getattr(fresh, 'has_dialog', False) else self.stock_view(fresh.img)
        if (not deck_zones.rebound_view(before, second)
                or not deck_zones.rebound_view(reference, second)
                or not deck_zones.rebound_view(first, second, max_shift=deck_zones.LAYOUT_JITTER)):
            self.panel_changed('rebound_panel_unstable')
        self.forward_swipe = None
        self.retry_steps.add(step)
        self.check_action_window()
        if self.rt.device.swipe(*gesture) is False:
            self.panel_changed('rebound_swipe_not_dispatched')
        if self.log is not None:
            self.log(dict(event='hiro_combat_deck_swipe_reissued', viewport=self.generation, total=reference['total_cards']))
        return review._still(lambda: self.panel_shot(reference, forward=True), self.sleep, self.rt.clock)

    def panel_shot(self, reference, *, forward=False, detail=None):
        frame = self.rt.screen.shot()
        if (not getattr(frame, 'has_dialog', False)
                and (not forward or self.closing or deck.is_deck_list(frame.img))):
            return frame.img
        step = (self.generation, forward) if detail is None else (self.generation, 'detail', *detail.target[:3])
        self.check_action_window()
        if step in self.retry_steps:
            self.panel_changed('viewport_retry_used' if detail is None else 'detail_retry_used', forward=forward, detail=detail)
        if self.retry_count >= interrupts.COMM_RETRY_MAX + self.retry_credits:
            self.panel_changed('scan_retry_budget', forward=forward, detail=detail)
        ready = _settle_combat_deck_retry(frame, self.rt, forward=forward)
        if ready is None:
            self.panel_changed('dialog_unverified', forward=forward, detail=detail)
        restored, point, confirmed = ready
        outcome = 'cleared'
        if point is not None:
            self.check_action_window()
            self.retry_steps.add(step)
            if detail is not None:
                self.retry_steps.add((self.generation, False))
            outcome = _retry_combat_deck_dialog(restored, self.rt, point, confirmed=confirmed)
            if outcome == 'retry':
                self.retry_count += 1
                self.owned_episode = getattr(self.rt, '_comm_retry', None)
            restored = self.rt.screen.shot()
            if outcome != 'retry' and getattr(restored, 'has_dialog', False):
                self.panel_changed('retry_not_dispatched', forward=forward, detail=detail)
        if forward:
            if getattr(restored, 'has_dialog', False):
                self.panel_changed('restored_dialog_still_visible', forward=forward)
            if not deck.is_deck_list(restored.img):
                self.panel_changed('restored_panel_missing', forward=forward)
            source = restored.img
            fresh_page = self.read_strict_page(source, self.counts.copy())
            if fresh_page['total_cards'] != reference['total_cards']:
                self.panel_changed('restored_total_changed', forward=forward)
            if not any(card['card_id'] for cells in self.parts(fresh_page).values() for card in cells):
                self.panel_changed('restored_cards_unread', forward=forward)
            if not deck_zones.forward_view(reference, fresh_page, deck.GEOMETRY['list']['row_pitch']):
                moved = self.reissue_rebounded_swipe(restored, reference, step)
                if not deck.is_deck_list(moved):
                    self.panel_changed('restored_panel_missing', forward=forward)
                source = moved
                fresh_page = self.read_strict_page(source, self.counts.copy())
                if not deck_zones.forward_view(reference, fresh_page, deck.GEOMETRY['list']['row_pitch']):
                    self.panel_changed('reissued_swipe_forward_unverified', forward=forward)
            self.sleep(0.2)
            restored = self.rt.screen.shot()
            self.verify_panel(restored, fresh_page, origin=source)
            self.generation += 1
            if point is not None:
                self.retry_steps.add((self.generation, False))
            self.viewport, self.viewport_frame, self.forward_pending = fresh_page, restored.img, False
            self.record_progress('viewport', self.generation)
        else:
            origin = self.viewport_frame if detail is None else detail.origin
            layout = self.verify_panel(restored, reference, origin=origin)
            if detail is not None:
                first = restored.img
                selected = _combat_deck_selected_detail(restored.img, layout)
                if (selected is None and not detail.previous_customizations
                        or selected is not None and selected != detail.previous and selected[0] != detail.target):
                    self.panel_changed('restored_detail_unverified', detail=detail)
                self.sleep(0.2)
                restored = self.rt.screen.shot()
                stable = self.verify_panel(restored, reference, origin=origin)
                second = _combat_deck_selected_detail(restored.img, stable)
                if selected is None or selected != second:
                    prior_slot, prior_grade = detail.previous
                    frames, layouts = (first, restored.img), (layout, stable)
                    markers = [tuple(mark[:4] for mark in deck_detail.cursor_cells(frame, cells))
                               for frame, cells in zip(frames, layouts, strict=True)]
                    same_prior = (detail.previous_customizations
                                  and deck_detail.detail_upgrade(frames, prior_slot[3]) == prior_grade
                                  and _combat_deck_consistent_partial_selection(frames, layouts, prior_slot, markers))
                    group = (deck_detail.detail_customizations(self.rt, frames, prior_slot[3], prior_grade)
                             if same_prior else None)
                    if not group or tuple(sorted(group.items())) != detail.previous_customizations:
                        self.panel_changed('restored_detail_unstable', detail=detail)
                    selected = detail.previous
        if self.log is not None:
            event = dict(event='hiro_combat_deck_comm_retry', outcome=outcome, total=reference['total_cards'],
                         forward=forward, viewport=self.generation, retries=self.retry_count)
            if detail is not None:
                event.update(detail_target=detail.target, detail_previous=detail.previous[0], detail_selected=selected[0])
            self.log(event)
        return restored.img

    def reread_upgrades(self, image, page):
        targets = [(name, cell) for name, cells in self.parts(page).items() for cell in cells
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
                    or not self.near(card['rect'][:2], current['rect'][:2]) or not self.near(card['center'], current['center'])):
                return None
            return current

        def read_fresh_layout():
            frame = self.panel_shot(page)
            if not deck.is_deck_list(frame):
                raise ValueError('cultivation_hajime_deck_panel_changed')
            return frame, self.read_same_layout(frame, page)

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
                self.grade_conflicts.append(dict(**event, candidate_grade=grade,
                                            grid_grades=sorted(exact | ({1} if positive else set()))))
            elif grade is not None:
                card['upgrade'] = grade
                if effect_verified:
                    card['upgrade_verified_by_detail_effects'] = True
            if self.log is not None:
                self.log(dict(event='hiro_combat_deck_upgrade_review', **event))

        fresh, layout = read_fresh_layout()
        if any(same_slot(layout, zone, card) is None for zone, card in targets):
            self.sleep(0.2)
            fresh, layout = read_fresh_layout()
        previews = (image, fresh)
        unresolved = []
        for zone, card in targets:
            observed = same_slot(layout, zone, card)
            if observed is None:
                if self.log is not None:
                    self.log(dict(event='hiro_combat_deck_upgrade_review', zone=zone, row=card['row'], column=card['col'],
                             card_id=card['card_id'], upgrade=None, source='grid',
                             reason='layout_changed' if layout is None else 'slot_changed'))
                continue
            grade = (deck_detail.thumbnail_upgrade(previews, {**card, 'fresh_rect': observed['rect']}, self.plan_type)
                     if card.get('upgrade') is None
                     and 'offhand_grade_guess' not in card
                     and not any(seen.get('positive_upgrade_badge') for seen in (card, observed)) else None)
            accept(zone, card, grade, (observed,), 'thumbnail')
            if grade is None or card['customized']:
                unresolved.append((zone, card, observed))

        headings = tuple((row['zone'], row['count'], row['y']) for row in page['headings'])
        unlabelled = page.get('unlabelled_cards')
        if unlabelled:
            joined = deck_zones.finish([*self.pages, page], strict=True)
            unlabelled = not any(part['screen'] == len(self.pages) + 1 for part in joined['merged']['unassigned'])
        verified_detail, verified_customizations = None, ()
        for zone, card, observed in unresolved:
            target = (headings, zone, card['row'], card['col'], tuple(card['rect']), card['card_id'])
            current = same_slot(layout, zone, card)
            if (zone is None and not unlabelled or not self.top_verified or self.conflicts
                    or page['total_cards'] is None or len(self.totals) != 1
                    or target in self.detail_attempts
                    or current is None
                    or not deck_detail.new_selection(previews, card['card_id'])):
                continue
            self.detail_attempts.add(target)
            slot = (zone, card['row'], card['col'], card['card_id'])
            detail = (_CombatDeckDetailAttempt(verified_detail, slot, verified_customizations, previews[-1])
                      if verified_detail is not None and verified_detail[0][:3] != slot[:3] and not self.grade_conflicts else None)
            verified_detail, verified_customizations = None, ()
            self.check_action_window()
            acknowledged = self.rt.device.tap(*current['center']) is not False
            if not acknowledged:
                detail = None
            self.sleep(0.5)
            first = self.panel_shot(page, detail=detail)
            self.sleep(0.2)
            second = self.panel_shot(page, detail=detail)
            previews = (first, second)
            layout = self.read_same_layout(second, page)
            if all(deck.is_deck_list(frame) and deck.read_deck_size(frame) == page['total_cards']
                   for frame in previews):
                layouts = (self.read_same_layout(first, page), layout)
                placed = [seen for candidate in layouts
                          if (seen := same_slot(candidate, zone, card)) is not None]
                if placed:
                    grade = deck_detail.detail_upgrade(previews, card['card_id'])
                    markers = ()
                    if grade is not None and len(placed) == 2:
                        expected = (slot,)
                        markers = [tuple(mark[:4] for mark in deck_detail.cursor_cells(frame, candidate))
                                   for frame, candidate in zip(previews, layouts, strict=True)]
                        if all(marked == expected for marked in markers):
                            card['identity_verified_by_detail'] = True
                            if acknowledged:
                                verified_detail = slot, grade
                    witnesses = (observed, current, *placed)
                    source = 'detail_title'
                    if 'offhand_grade_guess' in card:
                        grade = (deck_detail.offhand_grade(previews, card['card_id'], grade)
                                 if acknowledged and markers and all(marked == (slot,) for marked in markers) else None)
                        if grade == 0 and card['offhand_grade_guess'] > 0:
                            grade = None
                        source = 'offhand_detail'
                        verified_detail = (slot, grade) if grade is not None else None
                    elif grade == 0 and any(seen.get('positive_upgrade_badge')
                                            for seen in (card, *witnesses)):
                        detail_text = []
                        reread = [deck_detail.read_positive_detail(frame, card['card_id'], evidence=detail_text)
                                  for frame in previews]
                        if reread[0] is not None and reread[0] == reread[1]:
                            grade = reread[0]
                            source = 'detail_title_suffix'
                        elif (len(placed) == 2 and not card['customized']
                              and (from_effects := deck_detail.grade_from_effects(self.rt, previews, card['card_id'])) is not None):
                            grade = from_effects
                            source = 'detail_effects'
                        elif self.log is not None:
                            self.log(dict(event='hiro_combat_deck_suffix_unverified', card_id=card['card_id'],
                                     grades=reread, detail_text=detail_text))
                    accept(zone, card, grade, witnesses, source)
                    if source == 'offhand_detail' and grade is not None and card.get('upgrade') == grade:
                        card['offhand_grade_verified'] = True
                    group = None
                    if len(placed) == 2 and grade is not None and grade == card.get('upgrade') and card['customized']:
                        group = deck_detail.detail_customizations(self.rt, previews, card['card_id'], grade)
                        if group is not None:
                            card['customizations'] = group
                    if (verified_detail is None and acknowledged and group and source == 'detail_title' and markers
                            and _combat_deck_consistent_partial_selection(previews, layouts, slot, markers)):
                        verified_detail, verified_customizations = (slot, grade), tuple(sorted(group.items()))
                    if (verified_detail is not None and grade == card.get('upgrade') and not self.grade_conflicts
                            and (not card['customized'] or group)):
                        self.record_progress('detail', (card['card_id'], grade, tuple(sorted((group or {}).items()))))

    def read_page(self, image):
        if not deck.is_deck_list(image):
            raise ValueError('cultivation_hajime_deck_panel_changed')
        previous = self.counts.copy()
        page = self.read_strict_page(image, self.counts)
        self.conflicts.update(zone for zone, count in previous.items() if self.counts[zone] != count)
        visible_counts = {}
        for heading in page.get('headings', ()):
            zone, count = heading['zone'], heading['count']
            if visible_counts.setdefault(zone, count) != count:
                self.conflicts.add(zone)
        if page['total_cards'] is not None:
            self.totals.add(page['total_cards'])
        if self.forward_pending and deck_zones.forward_view(self.viewport, page, deck.GEOMETRY['list']['row_pitch']):
            self.generation += 1
            if not self.conflicts and len(self.totals) == 1:
                self.record_progress('viewport', self.generation)
        self.viewport, self.viewport_frame, self.forward_pending = page, image, False
        self.reread_upgrades(image, page)
        page.update(deck_zones.finish([page], strict=True))
        page['pieces'] = {name: deck_zones.cell_receipt(cells) for name, cells in self.parts(page).items() if name is not None}
        self.pages.append(page)
        if self.log is not None:
            self.screens += 1
            self.log(dict(event='hiro_combat_deck_page', screen=self.screens, total=page['total_cards'],
                     headings=page.get('headings', []), pieces=page.get('pieces', {}),
                     unlabelled=deck_zones.cell_receipt(page.get('unlabelled_cards', ()))))
        return page

    def find_button(self, image):
        return _combat_deck_button(image, self.opening_seen, deck.find_deck_button)

    def click(self, x, y):
        image = self.panel_shot(self.viewport, forward=self.forward_pending) if self.closing and self.viewport is not None else self.raw_shoot()
        if self.closing:
            if not deck.is_deck_list(image):
                return None
            count = next(iter(self.totals)) if len(self.totals) == 1 else None
            target = _deck_close_point(image, total=count, proposed=(x, y))
            if target is None:
                raise ValueError('cultivation_hajime_deck_control_changed')
            x, y = target
        else:
            current = self.find_button(image) if self.opening_seen(image) and not deck.is_deck_list(image) else None
            if not _same_deck_button((x, y), current):
                raise ValueError('cultivation_hajime_deck_control_changed')
            x, y = current
        self.check_action_window()
        return self.rt.device.tap(x, y)

    def swipe(self, *gesture):
        image = self.panel_shot(self.viewport, forward=self.forward_pending) if self.viewport is not None else self.raw_shoot()
        if not deck.is_deck_list(image):
            raise ValueError('cultivation_hajime_deck_panel_changed')
        forward = gesture[:4] == self.list_swipe
        if forward:
            gesture = (*self.scan_swipe, *gesture[4:])
        self.check_action_window()
        result = self.rt.device.swipe(*gesture)
        self.forward_pending = forward and self.viewport is not None and result is not False
        self.forward_swipe = (gesture, image) if self.forward_pending else None
        return result

    def close(self, *args, **kwargs):
        self.closing = True
        return review._close(*args, **kwargs)

    def run(self):
        with deck.readers(match=exam_deck_card_reader(self.match_stock_card, self.plan_type)), ops.capture_scope(None):
            result = review.review_deck(shoot=self.shoot, click=self.click, swipe=self.swipe, ocr_texts=_deck_texts,
                                        read_page=self.read_page, merge_pages=lambda scans: deck_zones.finish(scans, strict=True),
                                        find_button=self.find_button, close=self.close, max_screens=self.scan_limit, save_dir=self.capture_dir,
                                        sleep=self.sleep, clock=self.clock)
        page = result.get('page') or {}
        zones = page.get('zones') or {}
        result['zone_witness'] = {}
        if self.first_page_ready and not self.top_verified:
            result = {**result, 'deck': None, 'deck_size': None,
                      'problems': [*result['problems'], 'combat deck hand heading missing at the top']}
        if self.conflicts or len(self.totals) > 1:
            result = {**result, 'deck': None, 'deck_size': None,
                      'problems': [*result['problems'], 'combat deck counts changed between pages']}
        if self.grade_conflicts:
            result = {**result, 'deck': None, 'deck_size': None,
                      'problems': [*result['problems'], 'conflicting combat deck upgrade observations']}
        merged = page.get('merged') or {}
        uncertain = {part['zone'] for part in merged.get('unassigned', ())}
        printed = {row['zone']: row['count'] for read in self.pages for row in read.get('headings', ())}
        total = page.get('total_cards')
        if (result.get('opened') is True and result.get('closed') is True and self.top_verified
                and not self.conflicts and not self.grade_conflicts and None not in uncertain
                and type(total) is int and self.totals == {total}
                and all(read['total_cards'] == total for read in self.pages)
                and deck_zones.OPENING_ZONES <= printed.keys() and sum(printed.values()) == total
                and printed == {name: zone['count'] for name, zone in zones.items()}):
            # An incomplete draw pile cannot stand in for a complete deck, but it
            # does not undo individually resolved sections with their own counts.
            result['zone_witness'] = {name: zone for name, zone in zones.items()
                                      if zone['complete'] and name not in uncertain}
        if self.log is not None:
            self.log(dict(event='hiro_combat_deck_review', opened=result.get('opened'), closed=result.get('closed'),
                     screens=self.screens, returned_to_top=self.recovered_top, top_verified=self.top_verified,
                     scan_pixels=self.scan_swipe[1] - self.scan_swipe[3], screen_limit=self.scan_limit,
                     totals=sorted(self.totals), missing_headings=sorted(deck_zones.OPENING_ZONES - zones.keys()),
                     conflicting_zone_counts=sorted(self.conflicts), merged=merged,
                     witnessed_zones=sorted(result['zone_witness']),
                     conflicting_upgrades=self.grade_conflicts,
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
        receipt['title'] = deck_detail.detail_form(frame)
        if type(receipt['total']) is not int or (total is not None and receipt['total'] != total):
            return None, receipt
        page = deck_zones.read_page(frame)
        receipt['headings'] = page['headings']
        zones = page['physical_zones']
        cells = tuple(sorted(zones.get('hand', {}).get('cards', ()), key=lambda cell: (cell['row'], cell['col'])))
        receipt['hand'] = tuple((cell['row'], cell['col'], cell['card_id'], cell.get('upgrade'), cell.get('rect'))
                                for cell in cells)
        marked = deck_detail.cursor_cells(frame, {name: zone['cards'] for name, zone in zones.items()})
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
                    or any(abs(x - y) > deck_zones.LAYOUT_JITTER for x, y in zip(a[4][:2], b[4][:2]))):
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
        return deck_detail.new_selection(frames, wire)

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
