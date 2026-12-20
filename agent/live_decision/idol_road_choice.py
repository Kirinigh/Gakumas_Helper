"""Miyu's move-list input flow for a pending Hiro selection."""

import unicodedata
from collections import Counter, defaultdict

from .exam_hud import battle_choice_buttons
from .hif_choice_panel import CHOICE_BOXES, hif_choice_grid, _choice_selected_slot, _choice_selected_title_rows
from .idol_road_native import ChoiceReceipt
from .hif_choice_scroll import low_move_layout, scan_move_viewports
from .high_score.contracts import ActionKind


def _center(box):
    x, y, width, height = box
    return x + width // 2, y + height // 2


def _normalized_title(text):
    return ''.join(unicodedata.normalize('NFKC', text).split()).replace('顏', '顔')


def _copy_grid(battle, frame, menu):
    """Read every square thumbnail without restricting matches to the intended face."""
    boxes = hif_choice_grid(frame, expected_count=len(menu.cards))
    matcher = battle.formation_matcher
    ids = tuple(matcher.identify_visible_target(frame, box, battle.loadout.idol.plan) for box in boxes)
    if Counter(ids) != Counter(card.card_id for card in menu.cards):
        return None
    return boxes, ids


def _recorded_copy(battle, menu, guid, card_id, confirm):
    """The visible copy order may differ from the engine's candidate order."""
    previous = None

    def stable_grid(frame):
        nonlocal previous
        if battle_choice_buttons(frame) is None:
            previous = None
            return None
        try:
            grid = _copy_grid(battle, frame, menu)
        except ValueError:
            # The panel animates into position before its last rim is visible.
            previous = None
            return None
        if grid is None or grid != previous:
            previous = grid
            return None
        boxes, ids = grid
        if _choice_selected_slot(frame, boxes) is not None:
            raise ValueError('复制面板已选中其他卡，未确认')
        return boxes, ids.index(card_id)

    boxes, slot = battle.poll(stable_grid, 'recorded-copy-grid')
    title = _normalized_title(battle.kernel.cards[card_id].name)
    battle.click(_center(boxes[slot]), purpose='preview-recorded-copy')

    def verified_button(frame):
        if _choice_selected_slot(frame, boxes) != slot:
            return None
        rows = _choice_selected_title_rows(battle.context, frame)
        actual = _normalized_title(''.join(row.text for row in rows))
        if not actual or actual != title:
            return None
        # The highlighted slot alone does not prove the card identity. Only
        # authorize confirmation on the same frame that established the title.
        return confirm(frame)

    button = battle.poll(verified_button, 'recorded-copy-title')
    frame_id = battle.frame_id
    job = battle.click(_center(button), purpose='confirm-recorded-copy')
    return ChoiceReceipt(menu.effect, ((slot, guid),), frame_id, job, getattr(battle, 'position_owner', None))


def execute_native_choice(battle, image, menu, kind, *, confirm, observed_slots=None, requested=None):
    """Bind the visible slots and return the job that confirmed their selection."""
    by_id = defaultdict(list)
    for card, zone in zip(menu.cards, menu.source_zones, strict=True):
        by_id[card.card_id].append((card, zone))
    equivalent = {cid: [ref.instance_id for ref, _ in candidates]
                  for cid, candidates in by_id.items()
                  if len({(ref.semantic_key, zone) for ref, zone in candidates}) == 1}
    move = kind is ActionKind.MOVE_CARD
    low = move and low_move_layout(image)
    count = len(menu.cards)
    wanted = min(menu.maximum, count)
    eligible = equivalent
    if requested is not None:
        # Match against the complete visual candidate set. Filtering the
        # recognizer itself to one desired card would hide a wrong slot.
        wanted = len(requested)
        if not menu.minimum <= wanted <= menu.maximum or len(set(requested)) != wanted:
            raise ValueError('idol_road_recorded_choice_count')
        eligible = {key: [guid for guid in requested if guid in group] for key, group in equivalent.items()}
        if sum(map(len, eligible.values())) != wanted:
            raise ValueError('idol_road_recorded_choice_ambiguous')
        if menu.effect_type in (21, 30) and menu.maximum == 1 and wanted == 1:
            card_id, = (cid for cid, guids in eligible.items() if guids)
            return _recorded_copy(battle, menu, requested[0], card_id, confirm)
    record = getattr(battle, 'pending_record', None)
    scrolls = list(record['pending'].get('choice_scrolls', ())) if record else []

    def journal(_stage, payload):
        scrolls[:] = payload['choice_scrolls']
        if record:
            record['pending']['choice_scrolls'] = scrolls
            battle.write_pending_record()

    scroll = dict(capture=battle.capture, identify_frame=lambda *_: battle.frame_id, journal=journal,
                  client_size=battle.client_size)
    progress = record['pending'].get('choice_progress') if record else None
    # A screen-bound menu can contain only the identified subset of the grid.
    # Receipts and clicks keep the physical slot even if earlier cells were unread.
    slots = set(observed_slots) if observed_slots is not None else None
    if slots:
        count = max(count, max(slots) + 1)
    if progress is not None:
        if (progress['effect'] != menu.effect or any(
                guid not in eligible.get(card_id, ()) for _, card_id, guid in progress['targets'])):
            raise ValueError('idol_road_native_choice_receipt_mismatch')
        targets = progress['targets']
        if targets:
            count = max(count, max(slot for slot, _, _ in targets) + 1)
    else:
        if low and scrolls:
            # Target binding was interrupted while reading the list. Return
            # to its first slot using the recorded physical viewport.
            image, _, _ = next(scan_move_viewports(battle.context, image, count, **scroll,
                                                    previous=scrolls, target_slot=0))
        views = (scan_move_viewports(battle.context, image, count, **scroll, previous=scrolls) if low
                 else ((image, None, enumerate(CHOICE_BOXES[:count])),))
        targets = []
        for frame, offset, cells in views:
            for slot, box in cells:
                if slots is not None and slot not in slots:
                    continue
                try:
                    hif_choice_grid(frame, expected_count=count, target_slot=slot, scroll_offset=offset)
                except ValueError:
                    continue
                card_id = battle.choice_card_id(frame, box, slot, equivalent)
                guids = eligible.get(card_id)
                if guids:
                    targets.append((slot, card_id, guids.pop(0)))
                if len(targets) == wanted:
                    break
            if len(targets) == wanted:
                break
        if len(targets) < menu.minimum or (requested is not None and len(targets) != wanted):
            raise ValueError('idol_road_native_choice_targets_unbound')
        if requested is not None:
            targets.sort(key=lambda item: requested.index(item[2]))
        progress = dict(effect=menu.effect, targets=targets, steps={})
        if record:
            record['pending']['choice_progress'] = progress

    def sent(key):
        step = progress['steps'].get(key)
        if step is not None and not step['job']:
            raise ValueError(f'idol_road_choice_dispatch_receipt_missing:{key}')
        return step

    def tap(key, point, purpose):
        if previous := sent(key):
            return previous
        step = progress['steps'][key] = dict(frame=battle.frame_id, job=None, owner=getattr(battle, 'position_owner', None))
        if record:
            battle.write_pending_record()
        step['job'] = battle.click(point, purpose=purpose)
        if record:
            battle.write_pending_record()
        return step

    picked = tuple((slot, guid) for slot, _, guid in targets)
    if completed := sent('confirm'):
        return ChoiceReceipt(menu.effect, picked, completed['frame'], completed['job'], completed['owner'])
    if not targets:
        buttons = battle_choice_buttons(image)
        if buttons is not None and buttons[0] is None:
            raise ValueError('idol_road_native_choice_targets_unbound')
        cancel = tap('confirm', (220, 1160), 'cancel-move-choice')
        return ChoiceReceipt(menu.effect, (), cancel['frame'], cancel['job'], cancel['owner'])

    for slot, card_id, _ in targets:
        if menu.maximum > 1 and sent(f'select-{slot}'):
            continue
        current = battle.capture()
        offset = None
        if low:
            current, offset, _ = next(scan_move_viewports(battle.context, current, count, **scroll,
                                                          previous=scrolls, target_slot=slot))
        box = hif_choice_grid(current, expected_count=count, target_slot=slot, scroll_offset=offset)[slot]
        if battle.choice_card_id(current, box, slot, equivalent) != card_id:
            raise ValueError('idol_road_native_choice_slot_changed')
        tap(f'preview-{slot}', _center(box), 'preview-move-choice' if menu.maximum > 1 else 'select-move-choice')

        def selected(frame):
            # A single visible selection bracket on the freshly bound slot
            # proves the choice even when OCR adds a character to the title.
            if menu.maximum == 1 and _choice_selected_slot(frame, (box,)) == 0:
                return box
            rows = _choice_selected_title_rows(battle.context, frame)
            title = ''.join(''.join(row.text.split()) for row in rows).replace('顏', '顔')
            expected = ''.join(battle.kernel.cards[card_id].name.split()).replace('顏', '顔')
            return box if title == expected else None

        target = battle.poll(selected, 'move-choice-selected')
        if menu.maximum > 1:
            tap(f'select-{slot}', _center(target), 'select-move-choice')

    button = battle.poll(confirm, 'move-choice-confirm')
    committed = tap('confirm', _center(button), 'confirm-move-choice')
    return ChoiceReceipt(menu.effect, picked, committed['frame'], committed['job'], committed['owner'])
