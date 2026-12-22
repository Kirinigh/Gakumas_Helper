"""Miyu's move-list input flow for a pending Hiro selection."""

from collections import defaultdict

from .exam_hud import battle_choice_buttons
from .hif_choice_panel import CHOICE_BOXES, hif_choice_grid, _choice_selected_slot, _choice_selected_title_rows
from .idol_road_native import ChoiceReceipt
from .hif_choice_scroll import low_move_layout, scan_move_viewports
from .high_score.contracts import ActionKind


def _center(box):
    x, y, width, height = box
    return x + width // 2, y + height // 2


def _chinai_targets(battle, menu):
    from agent.route.battle_policy import CHINAI_PROFILE

    if getattr(battle, 'algorithm', None) != CHINAI_PROFILE or len(menu.cards) <= max(1, menu.minimum):
        return None
    from agent.route.chinai77 import current_campaign

    campaign = current_campaign()
    if campaign is None:
        return None
    policy = campaign.battle
    if not campaign.strict and not (campaign.hybrid or policy and policy.progress.get('retrieval')):
        return None
    if policy is None or policy.session is not battle.native_session:
        campaign.blocked('exam choice', 'inactive_choice_policy')
    try:
        selected = policy.select_cards(menu)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, OSError) as error:
        if not campaign.strict:
            campaign.issue('exam choice', error)
            return None
        campaign.blocked('exam choice', str(error)[:160])
    battle.log(dict(event='chinai77_exam_choice', source=policy.choice_source, effect=menu.effect,
                    candidates=len(menu.cards), selected=selected))
    return campaign, selected


def execute_native_choice(battle, image, menu, kind, *, confirm, observed_slots=None):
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
                guid not in equivalent.get(card_id, ()) for _, card_id, guid in progress['targets'])):
            raise ValueError('idol_road_native_choice_receipt_mismatch')
        targets = progress['targets']
        if targets:
            count = max(count, max(slot for slot, _, _ in targets) + 1)
    else:
        selection = _chinai_targets(battle, menu)
        to_bind = equivalent
        if selection is not None:
            campaign, guids_to_select = selection
            wanted = len(guids_to_select)
            # Keep the full gallery for recognition. Narrowing the recognizer to
            # a chosen ID could turn an unrelated slot into the requested card.
            to_bind = {cid: [guid for guid in guids_to_select if guid in guids] for cid, guids in equivalent.items()}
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
                if selection is not None and any(slot == bound[0] for bound in targets):
                    continue
                try:
                    hif_choice_grid(frame, expected_count=count, target_slot=slot, scroll_offset=offset)
                except ValueError:
                    continue
                card_id = battle.choice_card_id(frame, box, slot, equivalent)
                guids = to_bind.get(card_id)
                if guids:
                    targets.append((slot, card_id, guids.pop(0)))
                if len(targets) == wanted:
                    break
            if len(targets) == wanted:
                break
        if selection is not None and len(targets) != wanted:
            campaign.blocked('exam choice', 'idol_road_native_choice_targets_unbound')
        if len(targets) < menu.minimum:
            raise ValueError('idol_road_native_choice_targets_unbound')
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
