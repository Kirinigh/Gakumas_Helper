"""Miyu's move-list input flow for a pending Hiro selection."""

import unicodedata
from collections import Counter, defaultdict

from .exam_hud import battle_choice_buttons
from .hiro_maa_exam import recorded_tower_host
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


def _recorded_targets(menu, requested, equivalent):
    if not menu.minimum <= len(requested) <= menu.maximum or len(set(requested)) != len(requested):
        raise ValueError('idol_road_recorded_choice_count')
    # The caller already compares permanent edits. Equivalent copies from the
    # same zone can occupy either slot, but keep the requested instance order.
    eligible = {cid: [guid for guid in requested if guid in ids]
                for cid, ids in equivalent.items() if any(guid in ids for guid in requested)}
    if sum(map(len, eligible.values())) != len(requested):
        raise ValueError('idol_road_recorded_choice_ambiguous')
    return eligible


def _copy_target(battle, menu, card_id):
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

    return battle.poll(stable_grid, 'recorded-copy-grid')


def _confirm_copy(battle, menu, slot, card_id, confirm, *, bound_boxes):
    title = _normalized_title(battle.kernel.cards[card_id].name)

    def verified_button(frame):
        # The pressed thumbnail can shrink. Reuse the two matching pre-tap grids.
        boxes = bound_boxes
        if boxes is None:  # Resuming from a preview receipt without the original frame.
            try:
                boxes = hif_choice_grid(frame, expected_count=len(menu.cards))
            except ValueError:
                return None
        if _choice_selected_slot(frame, boxes) != slot:
            return None
        rows = _choice_selected_title_rows(battle.context, frame)
        actual = _normalized_title(''.join(row.text for row in rows))
        return confirm(frame) if actual and actual == title else None

    return battle.poll(verified_button, 'recorded-copy-title')


def _chinai_targets(battle, menu, verify_prompt):
    from agent.route.battle_policy import CHINAI_PROFILE

    if getattr(battle, 'algorithm', None) != CHINAI_PROFILE:
        return None
    from agent.route.chinai77 import current_campaign

    campaign = current_campaign()
    if campaign is None:
        return None
    policy = campaign.battle
    vinegar = getattr(policy, 'v3', False) is True and policy.needs_vinegar()
    if not vinegar and len(menu.cards) <= max(1, menu.minimum):
        return None
    if not campaign.strict and not (campaign.hybrid or policy and policy.progress.get('retrieval')):
        return None
    if policy is None or policy.session is not battle.native_session:
        campaign.blocked('exam choice', 'inactive_choice_policy')
    try:
        if vinegar:
            verify_prompt()
        selected = policy.select_cards(menu)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, OSError) as error:
        if not campaign.strict:
            campaign.issue('exam choice', error)
            return None
        campaign.blocked('exam choice', str(error)[:160])
    if getattr(policy, 'v3', False) is True:
        counts = policy.progress.setdefault('choice_proposals', {})
        counts[policy.choice_source] = counts.get(policy.choice_source, 0) + 1
        campaign.save(flush=True)
    battle.log(dict(event='chinai77_exam_choice', source=policy.choice_source, effect=menu.effect,
                    candidates=len(menu.cards), selected=selected))
    return campaign, selected


def execute_native_choice(battle, image, menu, kind, *, confirm, observed_slots=None, requested=None,
                          replay_record=None):
    """Bind the visible slots and return the job that confirmed their selection."""
    by_id = defaultdict(list)
    for card, zone in zip(menu.cards, menu.source_zones, strict=True):
        by_id[card.card_id].append((card, zone))
    equivalent = {cid: [ref.instance_id for ref, _ in candidates]
                  for cid, candidates in by_id.items()
                  if len({(ref.semantic_key, zone) for ref, zone in candidates}) == 1}
    recorded = requested is not None
    if not recorded and (replay_record is not None or getattr(battle, 'algorithm', None) == 'recorded'):
        raise ValueError('idol_road_recorded_choice_request_missing')
    if recorded:
        if not recorded_tower_host(battle):
            raise ValueError('idol_road_recorded_choice_outside_replay')
        requested = tuple(requested)
        eligible = _recorded_targets(menu, requested, equivalent)
    copy = recorded and menu.effect_type in (21, 30) and menu.maximum == 1 and bool(requested)
    copy_boxes = None
    move = kind is ActionKind.MOVE_CARD
    low = move and low_move_layout(image)
    count = len(menu.cards)
    wanted = len(requested) if recorded else min(menu.maximum, count)
    record = getattr(battle, 'pending_record', None)
    if replay_record is not None:
        pending, persist = replay_record
        if record is not None:
            raise ValueError('idol_road_native_choice_receipt_conflict')
        record = {'pending': pending}
    else:
        def persist():
            battle.write_pending_record()

    scrolls = list(record['pending'].get('choice_scrolls', ())) if record else []

    def journal(_stage, payload):
        scrolls[:] = payload['choice_scrolls']
        if record:
            record['pending']['choice_scrolls'] = scrolls
            persist()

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
        if recorded and (tuple(guid for _, _, guid in targets) != requested
                         or len({slot for slot, _, _ in targets}) != len(targets)
                         or any(type(slot) is not int or not 0 <= slot < count
                                or (slots is not None and slot not in slots) for slot, _, _ in targets)):
            raise ValueError('idol_road_native_choice_receipt_mismatch')
        if targets:
            count = max(count, max(slot for slot, _, _ in targets) + 1)
    elif copy:
        card_id, = eligible
        copy_boxes, slot = _copy_target(battle, menu, card_id)
        targets = [(slot, card_id, requested[0])]
    else:
        def verify_prompt():
            # A native effect lists predicted candidates. Require the entire visible multiset
            # before asking V3, even when it predicts just one card. The chosen slot is
            # checked again on a fresh frame below, as for all other selection paths.
            nonlocal image
            if (not move or menu.maximum != 1 or len(equivalent) != len(by_id)
                    or slots is not None and slots != set(range(len(menu.cards)))):
                raise ValueError('vinegar_candidate_identity_unverified')
            if low and scrolls:
                image, _, _ = next(scan_move_viewports(battle.context, image, count, **scroll,
                                                        previous=scrolls, target_slot=0))
            if low:
                pages = scan_move_viewports(battle.context, image, count, **scroll, previous=scrolls)
            else:
                boxes = hif_choice_grid(image, expected_count=count)
                pages = ((image, None, enumerate(boxes)),)
            read = {}
            for frame, offset, cells in pages:
                image = frame
                for slot, box in cells:
                    if low:
                        hif_choice_grid(frame, expected_count=count, target_slot=slot, scroll_offset=offset)
                    read[slot] = battle.choice_card_id(frame, box, slot, equivalent)
            if set(read) != set(range(count)) or Counter(read.values()) != Counter(c.card_id for c in menu.cards):
                raise ValueError('vinegar_candidates_incomplete')

        selection = None if recorded else _chinai_targets(battle, menu, verify_prompt)
        to_bind = eligible if recorded else equivalent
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
        for frame, offset, cells in (() if recorded and not wanted else views):
            for slot, box in cells:
                if slots is not None and slot not in slots:
                    continue
                if (recorded or selection is not None) and any(slot == bound[0] for bound in targets):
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
        if len(targets) < menu.minimum or (recorded and len(targets) != wanted):
            raise ValueError('idol_road_native_choice_targets_unbound')
        if recorded:
            targets.sort(key=lambda item: requested.index(item[2]))
    if progress is None:
        progress = dict(effect=menu.effect, targets=targets, steps={})
        if record:
            record['pending']['choice_progress'] = progress

    def sent(key):
        step = progress['steps'].get(key)
        if step is not None and (not step.get('job') or (recorded and (
                type(step['job']) is not int or step['job'] <= 0 or not step.get('frame')
                or step.get('owner') != getattr(battle, 'position_owner', None)))):
            raise ValueError(f'idol_road_choice_dispatch_receipt_missing:{key}')
        return step

    if recorded:
        jobs = [sent(key)['job'] for key in progress['steps']]
        if len(set(jobs)) != len(jobs):
            raise ValueError('idol_road_native_choice_receipt_mismatch')

    def tap(key, point, purpose):
        if previous := sent(key):
            return previous
        step = progress['steps'][key] = dict(frame=battle.frame_id, job=None, owner=getattr(battle, 'position_owner', None))
        if record:
            persist()
        job = battle.click(point, purpose=purpose)
        if recorded and (type(job) is not int or job <= 0 or any(
                prior['job'] == job for prior in progress['steps'].values())):
            raise ValueError(f'idol_road_choice_dispatch_receipt_missing:{key}')
        step['job'] = job
        if record:
            persist()
        return sent(key) if recorded else step

    picked = tuple((slot, guid) for slot, _, guid in targets)
    if completed := sent('confirm'):
        return ChoiceReceipt(menu.effect, picked, completed['frame'], completed['job'], completed.get('owner'))
    if copy:
        (slot, card_id, _), = targets
        preview = f'preview-{slot}'
        if not sent(preview):
            if copy_boxes is None:
                copy_boxes, current_slot = _copy_target(battle, menu, card_id)
                if slot != current_slot:
                    raise ValueError('idol_road_native_choice_slot_changed')
            tap(preview, _center(copy_boxes[slot]), 'preview-recorded-copy')
        button = _confirm_copy(battle, menu, slot, card_id, confirm, bound_boxes=copy_boxes)
        committed = tap('confirm', _center(button), 'confirm-recorded-copy')
        return ChoiceReceipt(menu.effect, picked, committed['frame'], committed['job'], committed['owner'])
    if not targets:
        buttons = battle_choice_buttons(image)
        if (recorded and not buttons) or (buttons is not None and buttons[0] is None):
            raise ValueError('idol_road_native_choice_targets_unbound')
        cancel = tap('confirm', _center(buttons[0]) if recorded else (220, 1160), 'cancel-move-choice')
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
            if recorded:
                actual = _normalized_title(''.join(row.text for row in rows))
                return box if actual and actual == _normalized_title(battle.kernel.cards[card_id].name) else None
            title = ''.join(''.join(row.text.split()) for row in rows).replace('顏', '顔')
            expected = ''.join(battle.kernel.cards[card_id].name.split()).replace('顏', '顔')
            return box if title == expected else None

        target = battle.poll(selected, 'move-choice-selected')
        if menu.maximum > 1:
            tap(f'select-{slot}', _center(target), 'select-move-choice')

    button = battle.poll(confirm, 'move-choice-confirm')
    committed = tap('confirm', _center(button), 'confirm-move-choice')
    return ChoiceReceipt(menu.effect, picked, committed['frame'], committed['job'], committed['owner'])
