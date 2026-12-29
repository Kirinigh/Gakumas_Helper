"""One observed move page at a time for exams without a simulated deck."""

import re
from copy import deepcopy
from types import SimpleNamespace
from dataclasses import field, asdict, dataclass

import cv2

from agent.live_decision.live_core.session import TargetChanged

from .choices import (
    MOVE_LIMIT_CONFIRM,
    MoveFooter,
    MoveCellRecheck,
    control_hits,
    prompt_label,
    compact_label,
    move_tap_limit,
    rank_move_targets,
    is_move_limit_text,
)
from .choices import covers_point as _contains
from .dialogs import battle_dialog_header
from .receipts import tap_intent, checked_job, acknowledge_tap
from ..exam_hud import battle_choice_buttons
from ..hif_choice_panel import CHOICE_BOXES, hif_choice_grid, selected_move_form, _choice_selected_slot
from ..hif_choice_scroll import low_move_layout, visible_move_cells
from ..idol_road_formation import load_formation_thumbnail_matcher

_POSITIONS = {'Hand': 1, 'DeckFirst': 2, 'DeckRandom': 4, 'Grave': 5, 'Lost': 6, 'Hold': 7}
_LABELS = {'手札': 1, '山札の一番上': 2, 'ランダムな位置': 4, '捨札': 5, '除外': 6, '保留': 7}


@dataclass(frozen=True)
class _Move:
    destination: int
    minimum: int
    maximum: int
    source: str | None = None


def _effects(view, drink):
    """Follow the actual play or bottle. A search predicate is not a destination."""
    from agent.production.state import catalog as state_catalog

    if view is None or not (view.drink_id if drink else view.card_id) or (not drink and view.upgrade is None):
        return ()
    catalog = state_catalog.catalog()
    try:
        if drink:
            keys = catalog.one('ProduceDrink', view.drink_id)['produceDrinkEffectIds']
            effects = [catalog.one('ProduceDrinkEffect', key) for key in keys]
        else:
            effects = catalog.card(view.card_id, view.upgrade)['playEffects']
        moves = []
        for entry in effects:
            key = entry.get('produceExamEffectId')
            if not key:
                continue
            effect = catalog.one('ProduceExamEffect', key)
            if (effect['effectType'] == 'ProduceExamEffectType_ExamCardMove'
                    and effect['pickRangeType'] == 'ProducePickRangeType_Select'):
                position = effect['movePositionType'].removeprefix('ProduceCardMovePositionType_')
                moves.append(_Move(_POSITIONS[position], effect['pickCountMin'], effect['pickCountMax'],
                                   effect['produceCardSearchId']))
        return tuple(moves)
    except KeyError:
        # A generated card can lack a master row. Only an explicit move clause is useful here.
        text = compact_label(getattr(view, 'text', '') or '')
        dest = _destination(text) if '選択' in text else None
        count = re.search(r'(\d+)枚', text)
        return (_Move(dest, 1, int(count[1]) if count else 1),) if dest else ()


def _destination(text, known=None):
    found = {value for label, value in _LABELS.items() if re.search(label + '[へに]移動', text)}
    if '山札へ移動' in text:
        # Hiro groups generic deck moves with deck top for ranking. Do not
        # overwrite a known random insertion or infer any future draw.
        found.add(known if known in (2, 4) else 2)
    if len(found) > 1:
        raise ValueError('screen_move_destination_ambiguous')
    return next(iter(found), None)


def _center(box):
    x, y, width, height = box
    return x + width // 2, y + height // 2


def _cell_phase(count, previewed):
    if count is None:
        return None if previewed else 'select-move-choice'
    return 'select-move-choice' if previewed else 'preview-move-choice'


def _cells(image, *, required=None, read_ocr=None, preselected=False):
    """Keep physical indices even across unknown faces, duplicates and clipped rows."""
    from agent.production.vision import deck
    matcher = load_formation_thumbnail_matcher()
    low = low_move_layout(image)
    count = len(CHOICE_BOXES)
    boxes = dict(visible_move_cells(count, 0) if low else enumerate(CHOICE_BOXES))
    marked = _choice_selected_slot(image, tuple(boxes.values())) if preselected else None
    cells, missing = {}, {}
    visible_grid = False
    for slot, box in boxes.items():
        if required is not None and slot not in required:
            continue
        try:
            hif_choice_grid(image, expected_count=count, target_slot=slot, scroll_offset=0 if low else None,
                            allow_marked=required is not None or slot == marked)
        except ValueError:
            continue
        visible_grid = True
        x, y, width, height = box
        crop = image[y:y + height, x:x + width]
        if cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2].mean() < deck.DIM_V_MAX:
            continue
        grade = deck._plus(crop)
        wire = matcher.identify_deck_family(crop)
        if wire and grade is not None:
            cells[slot] = (wire, grade, box)
        else:
            missing[slot] = wire, grade
    if detail := selected_move_form(image, boxes, missing, read_ocr):
        slot, wire, grade = detail
        cells[slot] = wire, grade, boxes[slot]
        cells = dict(sorted(cells.items()))
    if not visible_grid and required is None:
        # The header can precede all card borders during a fade. The outer
        # owner will inspect a new frame, including if the page closes itself.
        raise TargetChanged('move-grid-loading')
    return cells


def _picks(move, cells):
    from agent.production.state import catalog as state_catalog
    from agent.production.state import knowledge as state_knowledge

    if not cells:
        raise ValueError('screen_move_candidates_unread')
    # These keys identify cells on this page only. They never enter a card zone.
    cards = [SimpleNamespace(instance_id=i, card_id=row[0]) for i, row in cells.items()]
    menu = SimpleNamespace(cards=cards, forms=[row[:2] for row in cells.values()],
                           destination=move.destination, maximum=move.maximum)
    visible = [(slot, row[0], slot) for slot, row in cells.items()]
    targets = rank_move_targets(menu, visible, knowledge=state_knowledge,
                                base_card=state_catalog.catalog().card)
    if len(targets) < move.minimum:
        raise ValueError('screen_move_targets_insufficient')
    return {slot: cells[slot] for slot, _, _ in targets}


@dataclass
class _Panel:
    move: _Move
    targets: dict
    boxes: dict
    quota: int | None
    selected: int = 0
    sent: list = field(default_factory=list)

    def cell_taps(self, slot):
        return sum(i == slot for _, i in self.sent)

    def repeatable(self, phase, slot):
        return (slot is not None and self.sent and self.sent[-1] == (phase, slot)
                and self.cell_taps(slot) < move_tap_limit(self.quota))

    @property
    def low(self):
        return any(box != CHOICE_BOXES[i] for i, box in self.boxes.items())

    def conflicting_mark(self, image):
        # Multiple-choice pages can preview another card without ticking it.
        # On single-choice pages inspect the corners of the physical layout,
        # including cells whose faces were unread when the target was bound.
        if self.move.maximum != 1:
            return False
        boxes = tuple(box for _, box in visible_move_cells(len(CHOICE_BOXES), 0)) if self.low else CHOICE_BOXES
        marked = _choice_selected_slot(image, boxes)
        return marked is not None and marked not in self.targets

    def snapshot(self):
        # Screen coordinates are never replayed. Rebuild the observed layout
        # from its physical indices, including gaps, before checking live cells.
        return dict(move=asdict(self.move), quota=self.quota, selected=self.selected, low=self.low,
                    visible=list(self.boxes), targets=[[i, wire, grade] for i, (wire, grade, _) in self.targets.items()],
                    steps=[list(key) for key in sorted(self.sent)])

    @classmethod
    def restore(cls, raw, receipts):
        move = _Move(**raw['move'])
        layout = dict(visible_move_cells(len(CHOICE_BOXES), 0) if raw['low'] else enumerate(CHOICE_BOXES))
        boxes = {i: layout[i] for i in raw['visible']}
        targets = {i: (wire, grade, boxes[i]) for i, wire, grade in raw['targets']}
        selected, quota, steps = raw['selected'], raw['quota'], raw['steps']
        if (type(raw['low']) is not bool or any(type(i) is not int for i in boxes)
                or len(targets) != len(raw['targets']) or not targets
                or any(type(i) is not int or not wire or not isinstance(wire, str)
                       or type(g) is not int or g < 0 for i, (wire, g, _) in targets.items())
                or any(type(n) is not int for n in (move.destination, move.minimum, move.maximum))
                or move.destination not in _POSITIONS.values() or not 0 <= move.minimum <= len(targets) <= move.maximum
                or (quota is not None and (type(quota) is not int or quota != move.maximum))
                or (quota is None and move.maximum > 1)
                or type(selected) is not int or not 0 <= selected <= len(targets)
                or not isinstance(steps, list) or len(steps) > len(receipts)):
            raise ValueError('screen_move_snapshot_invalid')
        panel = cls(move, targets, boxes, quota, selected)
        start = len(receipts) - len(steps)
        if start and receipts[start - 1]['phase'] not in ('confirm-move-choice', 'confirm-move-limit'):
            raise ValueError('screen_move_receipt_missing')
        for row in receipts[start:]:
            phase, slot = row['phase'], row['slot']
            confirmed = ('confirm-move-choice', None) in panel.sent
            if phase in ('preview-move-choice', 'select-move-choice'):
                valid = (not confirmed and slot in targets and tuple(row['point']) == _center(boxes[slot])
                         and (phase != 'preview-move-choice' or (quota and ('select-move-choice', slot) not in panel.sent)))
            elif phase == 'confirm-move-choice':
                valid = slot is None and selected == len(targets)
            else:
                valid = phase == 'confirm-move-limit' and confirmed and slot is None and quota and selected < quota
            repeated = (phase, slot) in panel.sent
            if (not valid or row['targets'] != list(targets)
                    or repeated != (row.get('retry') is True)
                    or repeated and not panel.repeatable(phase, slot)
                    or slot is not None and panel.cell_taps(slot) >= move_tap_limit(quota)):
                raise ValueError('screen_move_receipt_mismatch')
            panel.sent.append((phase, slot))
        if steps != [list(key) for key in sorted(panel.sent)]:
            raise ValueError('screen_move_receipt_mismatch')
        return panel


class VisibleMoves:
    """Observe the caller's fresh frame. Never poll, scroll or dispatch a primary action."""

    def __init__(self, host, tap, *, check_targets=None):
        self.host, self.tap = host, tap
        self.check_targets = check_targets
        self._sending = None
        self.remember(None, 'skip')

    def finish(self):
        """Release the source only after the host observed the primary outcome."""
        if self._sending is not None:
            raise ValueError('screen_move_receipt_missing')
        self.token = self.panel = self.view = self.moves = None
        self._last_sent_frame = None
        self._recheck = MoveCellRecheck()
        self.drink = self._rebind = False

    @property
    def independent(self):
        return self.token is None and self.panel is not None

    def remember(self, state, token):
        self.finish()
        self.token = token if state is not None else None
        self.receipts = []
        kind, _, number = token.partition(':')
        self.drink = kind == 'drink'
        if kind in ('play', 'drink') and number.isdecimal():
            views = state.drinks if self.drink else state.hand
            found = [v for v in views if v is not None and v.slot == int(number)]
            if len(found) > 1:
                raise ValueError('screen_move_source_ambiguous')
            if found:
                fields = ('drink_id',) if self.drink else ('card_id', 'upgrade')
                self.view = SimpleNamespace(slot=int(number), text=getattr(found[0], 'text', ''),
                                            **{k: getattr(found[0], k, None) for k in fields})

    def snapshot(self):
        """Only this primary action, including completed earlier panels in its chain."""
        if self.token is None and self.panel is None:
            return None
        return dict(token=self.token, source=vars(self.view).copy() if self.view else None,
                    remaining=[asdict(m) for m in self.moves] if self.moves is not None else None,
                    panel=self.panel.snapshot() if self.panel else None,
                    receipts=deepcopy(self.receipts), sending=deepcopy(self._sending))

    def restore(self, raw):
        """A saved intent without the dispatch receipt cannot authorize a retry."""
        if raw is None:
            return
        try:
            token, source = raw['token'], raw['source']
            if self._sending is not None or raw['sending'] is not None:
                raise ValueError('screen_move_receipt_missing')
            if self.token is not None and token != self.token:
                raise ValueError('screen_move_source_mismatch')
            drink = bool(token and token.startswith('drink:'))
            view = SimpleNamespace(**source) if source is not None else None
            if view and token != ('drink:' if drink else 'play:') + str(view.slot):
                raise ValueError('screen_move_source_mismatch')
            remaining = raw['remaining']
            moves = tuple(_Move(**m) for m in remaining) if remaining is not None else None
            receipts = deepcopy(raw['receipts'])
            seen = set()
            for row in receipts:
                key = row['run'], checked_job(row['job'])
                if key in seen or not row['frame'] or row['purpose'] != token:
                    raise ValueError('screen_move_receipt_mismatch')
                seen.add(key)
            panel = _Panel.restore(raw['panel'], receipts) if raw['panel'] is not None else None
            if (not panel and receipts) or (panel and moves is None):
                raise ValueError('screen_move_snapshot_invalid')
        except (AttributeError, KeyError, TypeError, IndexError) as error:
            raise ValueError('screen_move_snapshot_invalid') from error
        self.token, self.drink, self.view, self.moves = token, drink, view, moves
        self.panel, self.receipts = panel, receipts
        self._last_sent_frame = None  # The new device's frame sequence starts over.
        self._recheck = MoveCellRecheck()
        self._rebind = bool(panel and ('confirm-move-choice', None) not in panel.sent)

    def _save(self):
        save = getattr(self.host, 'save_screen_pending', None)
        if save:
            save()

    def before_dispatch(self, frame_id):
        """After the guard revalidates the point, persist its new frame before Maa posts."""
        if not frame_id or self._sending is None:
            raise ValueError('screen_move_frame_missing')
        if self._sending['frame'] != frame_id:
            self._sending['frame'] = frame_id
            self._save()

    def _send(self, phase, point, slot=None, *, retry=False):
        step = phase, slot
        if retry:
            if not self.panel.repeatable(phase, slot):
                return
        elif step in self.panel.sent:
            return
        if slot is not None and self.panel.cell_taps(slot) >= move_tap_limit(self.panel.quota):
            raise ValueError('move_selection_unconfirmed')
        if self.check_targets is not None:
            self.check_targets(self.panel.targets)
        frame = self.host.frame_id
        if not frame:
            raise ValueError('screen_move_frame_missing')
        self._sending = tap_intent(phase=phase, frame=frame, point=point, purpose=self.token,
                                   run=getattr(self.host, 'position_owner', None))
        self._sending.update(slot=slot, targets=list(self.panel.targets))
        if retry:
            self._sending['retry'] = True
        self._save()
        try:
            result = self.tap(*point, phase=phase)
        except TargetChanged:
            # Only the guard can attest that no job was posted. Preserve
            # earlier receipts and require the next observation to bind again.
            self._sending = None
            self._rebind = ('confirm-move-choice', None) not in self.panel.sent
            if phase == 'confirm-move-choice' and self.panel.quota is None:
                self.panel.selected = 0  # The bracket belonged to the withdrawn frame.
            self._save()
            raise
        receipt = acknowledge_tap(self._sending, result, self.receipts)
        self.receipts.append(receipt)
        self._sending = None
        self._last_sent_frame = receipt['frame']
        self.panel.sent.append(step)
        self._recheck.pending = None
        self._save()
        self.host.log(dict(event='screen_move_tap', **receipt))

    def _limit_buttons(self, image):
        panel = self.panel
        if (not panel or ('confirm-move-choice', None) not in panel.sent
                or not panel.quota or panel.selected >= panel.quota):
            return None
        rows = self.host.ocr(image, roi=(120, 780, 500, 420))
        if not is_move_limit_text(''.join(row.text for row in rows)):
            return None
        if ('confirm-move-limit', None) in panel.sent:
            return ()
        rows = self.host.ocr(image, roi=(380, 1100, 280, 110))
        return control_hits(tuple(row.box) for row in rows
                            if re.fullmatch(MOVE_LIMIT_CONFIRM, compact_label(row.text))).values()

    def _title(self, image):
        if battle_dialog_header(image) is not None:
            return ''
        return prompt_label(''.join(row.text for row in self.host.ocr(image, roi=(0, 25, 360, 65))))

    def _footer(self, image):
        rows = sorted(self.host.ocr(image, roi=(140, 1100, 520, 120)), key=lambda row: row.box[0])
        label = prompt_label(''.join(row.text for row in rows))
        return MoveFooter.parse(label) if '移動' in label else None

    def same_target(self, image, point, phase) -> bool:
        """Recheck only the pending tap on a replacement guard frame. Never advance the panel."""
        from agent.production.vision import card_move as vision_card_move

        panel, intent = self.panel, self._sending
        if (not panel or not intent or intent['phase'] != phase or tuple(intent['point']) != point
                or intent['purpose'] != self.token or intent['targets'] != list(panel.targets)
                or getattr(image, 'shape', None) != (1280, 720, 3)):
            return False
        if (phase, intent['slot']) in panel.sent and not (
                intent.get('retry') and panel.repeatable(phase, intent['slot'])):
            return False
        try:
            bubble = vision_card_move.bubble(image)
            if phase == 'confirm-move-limit':
                boxes = self._limit_buttons(image) if not bubble else None
                return bool(boxes and len(boxes) == 1 and _contains(next(iter(boxes)), point))
            if not bubble or ('confirm-move-choice', None) in panel.sent:
                return False
            title = self._title(image)
            buttons = battle_choice_buttons(image)
            if buttons is None or '移動' not in title:
                return False
            dest = _destination(title, panel.move.destination)
            if (dest is None and panel.move.source is None) or (dest and dest != panel.move.destination):
                return False
            if '山札へ移動' in title and panel.move.destination not in (2, 4):
                return False
            footer = self._footer(image)
            if (footer is None or footer.quota != panel.quota
                    or footer.selected is not None and footer.selected != panel.selected):
                return False
            slots = list(panel.targets)
            if panel.conflicting_mark(image):
                return False
            if phase == 'confirm-move-choice':
                if panel.selected != len(slots) or not buttons[1] or not _contains(buttons[1], point):
                    return False
                if panel.quota is None and _choice_selected_slot(image, (panel.boxes[slots[0]],)) != 0:
                    return False
            else:
                slot = intent['slot']
                if panel.selected >= len(slots) or slot != slots[panel.selected]:
                    return False
                box = panel.boxes[slot]
                previewed = _choice_selected_slot(image, (box,)) == 0
                if phase != _cell_phase(footer.selected, previewed) or not _contains(box, point):
                    return False
                if intent.get('retry') and footer.quota is None and buttons[1] is not None:
                    return False
                slots = [slot]
            cells = _cells(image, required=slots, read_ocr=self.host.ocr)
            return all(cells.get(i) == panel.targets[i] for i in slots)
        except ValueError:
            return False

    def handle(self, image, *, from_action=True, opening_hold=False) -> bool:
        from agent.production.vision import card_move as vision_card_move

        if self._sending is not None:
            raise ValueError('screen_move_receipt_missing')
        if getattr(image, 'shape', None) != (1280, 720, 3):
            return False
        if self._last_sent_frame is not None and self._last_sent_frame == self.host.frame_id:
            return True
        if not vision_card_move.bubble(image):
            boxes = self._limit_buttons(image)
            if boxes and len(boxes) == 1:
                self._send('confirm-move-limit', _center(next(iter(boxes))))
            return boxes is not None
        title = self._title(image)
        if '移動' not in title:
            return opening_hold  # A detected choice panel still covers SKIP.
        if opening_hold and _destination(title) != _POSITIONS['Hold']:
            return True
        if self.panel and ('confirm-move-choice', None) in self.panel.sent and not self.moves and not self.independent:
            return True  # Its fading count and grid no longer authorize or invalidate a tap.
        buttons = battle_choice_buttons(image)
        if buttons is None:
            return True
        footer = self._footer(image)
        if footer is not None:
            if opening_hold and (footer.cancel or footer.quota not in (None, 1)):
                return True
            self._move(image, title, footer, buttons[1], from_action=from_action)
        return True

    def _move(self, image, title, footer, button, *, from_action=True):
        panel = self.panel
        if self.moves is None:
            self.moves = _effects(self.view, self.drink) if from_action else ()
        known = panel.move if panel else next(iter(self.moves), None)
        dest = _destination(title, known.destination if known else None)
        cells = None
        if panel and ('confirm-move-choice', None) in panel.sent:
            if self.independent:
                # Two item prompts can be adjacent. A changed title alone
                # cannot re-arm a confirmed grid as its counter fades.
                if not dest or dest == panel.move.destination or footer.selected or button is not None:
                    return
                cells = _cells(image, read_ocr=self.host.ocr)
                # A deck-top choice can be the very first card on the next
                # discard page. A newly reset quota distinguishes those pages
                # even if the selected face has not changed. Never use an
                # unselected neighbour as evidence of a changed target.
                new_quota = footer.selected == 0 and footer.quota != panel.quota
                unchanged = all(i in cells and cells[i][:2] == target[:2] for i, target in panel.targets.items())
                if not cells or (unchanged and not new_quota):
                    return
            if dest is None or dest == panel.move.destination:
                # Identical consecutive moves need an actual second trigger and
                # a reset control with a different grid. A cover is not a reset.
                if footer.selected or (footer.selected is None and button is not None):
                    return
                cells = _cells(image, read_ocr=self.host.ocr)
                if not any(i in cells and cells[i][:2] != row[:2] for i, row in panel.targets.items()):
                    return
            panel = None
        if panel is None:
            if self.moves:
                move = self.moves[0]
            elif dest:
                known_source = self.view and (self.view.drink_id if self.drink else self.view.card_id)
                if self.token is None or not from_action or known_source:
                    # A visible item/turn event has no primary job. A bottle
                    # that was merely opened cannot supply the destination.
                    self.token = self.view = None
                    self.drink = False
                    if self.panel is None:
                        self.receipts = []
                count = re.search(r'(\d+)枚', title)
                maximum = int(count[1]) if count else footer.quota or 1
                move = _Move(dest, 0 if footer.cancel else 1, maximum)
            else:
                raise ValueError('screen_move_destination_unknown')
        else:
            move = panel.move
            if self.independent and not dest:
                return  # No primary action to disambiguate a generic title on re-entry.
        if (dest and dest != move.destination) or ('山札へ移動' in title and move.destination not in (2, 4)):
            raise ValueError('screen_move_destination_mismatch')
        if footer.quota is None and (move.maximum > 1 or panel and panel.quota):
            return
        if footer.quota is not None:
            if panel and panel.quota is not None and footer.quota != panel.quota:
                raise ValueError('screen_move_quota_mismatch')
            if not move.minimum <= footer.quota <= move.maximum:
                raise ValueError('screen_move_quota_mismatch')
            move = _Move(move.destination, move.minimum, footer.quota, move.source)
            if panel:
                panel.quota = footer.quota
        if panel is None:
            if cells is None:
                checked = footer.selected == 1 or (footer.quota is None and button is not None)
                cells = _cells(image, read_ocr=self.host.ocr, preselected=move.maximum == 1 and checked)
            targets = _picks(move, cells)
            boxes = {i: row[2] for i, row in cells.items()}
            self.panel = panel = _Panel(move, targets, boxes, footer.quota)
            self.moves = self.moves[1:]
            self.host.log(dict(event='screen_move_choice', action=self.token, source=move.source, quota=footer.quota,
                               destination=move.destination, visible=len(cells), targets=list(targets)))
        elif self._rebind or (button is not None and len(panel.targets) in (footer.selected, panel.selected)):
            # A full counter does not prove the selected cells still show the same forms.
            cells = _cells(image, required=panel.targets, read_ocr=self.host.ocr)
            if any(cells.get(i) != card for i, card in panel.targets.items()):
                raise ValueError('screen_move_target_changed')
            self._rebind = False
        self._select(image, footer.selected, button, cells)

    def _select(self, image, count, button, cells):
        panel = self.panel
        slots = list(panel.targets)
        if panel.conflicting_mark(image):
            raise ValueError('screen_move_selection_unbound')
        if count is not None:
            if not panel.selected <= count <= min(panel.selected + 1, len(slots)):
                raise ValueError('screen_move_selection_mismatch')
            if count > panel.selected:
                slot = slots[panel.selected]
                if (not any(i == slot for _, i in panel.sent)
                        and _choice_selected_slot(image, (panel.targets[slot][2],)) != 0):
                    raise ValueError('screen_move_selection_unbound')
                panel.selected = count
                if button is None:
                    self._save()
        if panel.selected < len(slots):
            slot = slots[panel.selected]
            box = panel.targets[slot][2]
            previewed = _choice_selected_slot(image, (box,)) == 0
            phase = _cell_phase(count, previewed)
            retry = (phase, slot) in panel.sent
            if retry:
                if (panel.sent[-1] != (phase, slot) or panel.quota is None and button is not None
                        or panel.quota is not None and count is None):
                    self._recheck.pending = None
                    return
                if not self._recheck.unchanged(self.host.frame_id, slot, phase, count, panel.quota,
                                               panel.cell_taps(slot)):
                    return
            elif phase == 'preview-move-choice' and ('select-move-choice', slot) in panel.sent:
                return  # A preview that vanished after the check is not a new first tap.
            if cells is None:
                cells = _cells(image, required=(slot,), read_ocr=self.host.ocr)
            if cells.get(slot) != panel.targets[slot]:
                raise ValueError('screen_move_target_changed')
            if phase is None:
                panel.selected = 1
                if button is None:
                    self._save()
                    return
            else:
                self._send(phase, _center(box), slot, retry=retry)
                return
        if button is not None:
            if panel.quota is None and _choice_selected_slot(image, (panel.boxes[slots[0]],)) != 0:
                return
            self._send('confirm-move-choice', _center(button))
