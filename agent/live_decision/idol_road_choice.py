"""Bind native choices to the physical cells and Maa receipts of this panel."""

import re
from time import monotonic
from collections import Counter

import numpy as np

from .exam_hud import battle_choice_buttons
from .exam_loop import ExamNoProgress
from .hif_choice_panel import CHOICE_BOXES, hif_choice_grid, _choice_selected_slot, _choice_selected_title_rows
from .idol_road_native import ChoiceReceipt
from .hif_choice_scroll import low_move_layout, visible_move_cells, scan_move_viewports
from .live_core.choices import (
    NATIVE_HEADINGS,
    MOVE_LIMIT_CONFIRM,
    MoveFooter,
    MoveCellRecheck,
    prompt_label,
    compact_label,
    move_tap_limit,
    rank_move_targets,
    is_move_limit_text,
    equivalent_instances,
)
from .live_core.choices import covers_point as _inside
from .live_core.dialogs import battle_dialog_header
from .live_core.session import TargetChanged
from .live_core.receipts import checked_job, acknowledge_tap
from .high_score.contracts import ActionKind


def _center(box):
    x, y, width, height = box
    return x + width // 2, y + height // 2


def _crop(image, box):
    if not isinstance(image, np.ndarray):
        return None
    x, y, width, height = box
    return image[y:y + height, x:x + width]


def _hiro_move_targets(menu, visible):
    """Compatibility entry. Only the fixed ratings and card rows are external data."""
    from agent.production.state import catalog as state_catalog
    from agent.production.state import knowledge as state_knowledge

    return rank_move_targets(menu, visible, knowledge=state_knowledge,
                             base_card=state_catalog.catalog().card)


def _move_footer(image, read_ocr):
    if read_ocr is not None:
        rows = read_ocr(image, roi=(140, 1100, 520, 120))
        return MoveFooter.parse(''.join(row.text for row in sorted(rows, key=lambda row: row.box[0])))
    # Older standalone playback providers expose the two fields separately.
    from agent.production.vision import card_move as reader
    if hasattr(reader, '_band_text'):
        return MoveFooter.parse(reader._band_text(image, (140, 1100, 660, 1220)))
    cancel, quota = reader.footer_meta(image)
    return MoveFooter(cancel, reader.footer_selected_count(image), quota)


def move_limit_prompt(image, *, read_ocr=None):
    """Identify the under-quota modal, never the choice page behind it."""
    if not getattr(image, 'size', 0):
        return False
    from agent.production.vision import card_move as move
    if move.bubble(image):
        return False
    text = (''.join(row.text for row in read_ocr(image, roi=(120, 780, 500, 420))) if read_ocr
            else move._band_text(image, (120, 780, 620, 1200)))
    return is_move_limit_text(text)


def _issued_inputs(pending):
    """Expose existing job identities in the shared Maa receipt format."""
    yield from pending.get('taps', ())
    for receipt in pending.get('choices', ()):
        yield dict(run=receipt.get('owner'), job=receipt.get('job_id'))
    current = (pending.get('choice_progress') or {}).get('steps', {})
    for steps in (*pending.get('choice_steps', ()), current):
        for step in steps.values():
            yield dict(run=step.get('owner'), job=step.get('job'))
    if limit := pending.get('move_limit'):
        yield dict(run=limit.get('owner'), job=limit.get('job'))


def _choice_tap(battle, key, point, purpose, *, pending, fresh_check, progress=None, box=None):
    """Only attach a step once the guard authorizes its actual dispatch frame."""
    if key == 'limit':
        step = pending['move_limit']
        if 'job' in step:
            return _sent(step, key)
    else:
        if key in progress['steps']:
            return _sent(progress['steps'][key], key)
        step = {}
    record = getattr(battle, 'pending_record', None)
    previous = ()

    def prepare():
        nonlocal previous
        # Replay also journals this tap inside battle.click. Only compare
        # with receipts that existed before dispatch.
        previous = tuple(_issued_inputs(pending))
        step.update(frame=battle.frame_id, job=None, owner=getattr(battle, 'position_owner', None),
                    point=tuple(point), purpose=purpose)
        if box is not None:
            step['box'] = box
        if progress is not None:
            progress['steps'][key] = step
            pending['choice_progress'] = progress
        if record is not None:
            battle.write_pending_record()

    def revalidate(frame):
        try:
            return bool(fresh_check(frame))
        except ValueError:
            # A replacement image may no longer contain the grid or counter.
            return False

    click = battle.click
    if getattr(click, 'hiro_tap_checked', False) is True or getattr(click, 'replay_guard', False) is True:
        result = click(point, purpose=purpose, revalidate=revalidate, prepare=prepare)
    else:
        prepare()
        result = click(point, purpose=purpose)
    job = checked_job(result, error=f'idol_road_choice_dispatch_receipt_missing:{key}')
    step['job'] = acknowledge_tap(dict(run=step['owner'], job=None), job, previous)['job']
    if key == 'limit':  # Keep the completed legacy move_limit receipt shape.
        step.pop('point')
        step.pop('purpose')
    if record is not None:
        battle.write_pending_record()
    return _sent(step, key)


def _sent(step, key):
    if step is not None and (type(step.get('job')) is not int or step['job'] <= 0):
        raise ValueError(f'idol_road_choice_dispatch_receipt_missing:{key}')
    return step


def confirm_move_limit(battle, image, pending):
    """Keep the 移動 receipt and journal the separate 決定 only on its own dialog."""
    step = pending.get('move_limit') or {}
    if (type(step.get('move_job')) is not int or step['move_job'] <= 0
            or not move_limit_prompt(image, read_ocr=getattr(battle, 'ocr', None))):
        return False
    button = None
    if 'job' not in step and hasattr(battle, 'choice_text'):
        button = battle.choice_text(image, 'IdolRoadChoiceCommit', MOVE_LIMIT_CONFIRM, (380, 1100, 280, 110))
        if button is None:
            # The modal is still open. A negative read from an available
            # button reader cannot authorize a click on the old center.
            return True
    point = _center(button) if button is not None else (523, 1159)

    def same_limit(frame):
        if not hasattr(battle, 'choice_text') or not move_limit_prompt(frame, read_ocr=getattr(battle, 'ocr', None)):
            return False
        match = battle.choice_text(frame, 'IdolRoadChoiceCommit', MOVE_LIMIT_CONFIRM, (380, 1100, 280, 110))
        return _inside(match, point)

    _choice_tap(battle, 'limit', point, 'confirm-move-limit', pending=pending, fresh_check=same_limit)
    return True


def _heading_evidence(battle, image, menu, headings, *, choice_heading=None):
    """A visible heading may constrain a native prompt, never change its effect."""
    from .live_core.visible_moves import _destination

    if battle_dialog_header(image) is not None:
        return None
    if choice_heading is None:
        rows = battle.ocr(image, roi=(0, 25, 360, 65)) if getattr(image, 'size', 0) and hasattr(battle, 'ocr') else ()
        choice_heading = ''.join(row.text for row in sorted(rows, key=lambda row: row.box[0]))
    title = prompt_label(choice_heading)
    if is_move_limit_text(title) or any(word in title for word in ('削除', '変換', '変化', '日付', '通信', 'データ更新')):
        return None
    matching = {kind for kind, pattern in headings.items() if re.search(pattern, title)}
    if matching and menu.effect_type not in matching:
        return None
    destination = None
    if menu.effect_type == 9:
        destination = _destination(title, menu.destination)
        if destination is not None and menu.destination != destination:
            return None
    return matching, destination


def _same_panel(battle, frame, menu):
    evidence = _heading_evidence(battle, frame, menu, NATIVE_HEADINGS)
    return evidence is not None and (bool(evidence[0]) or battle_choice_buttons(frame) is not None)


def following_choice_visible(battle, image, previous, receipt, menu, *, headings, choice_heading=None):
    """Prove a new native prompt without waiting for a gap between two grids."""
    if (not previous or not menu or not menu.cards or previous.effect != receipt.effect
            or menu.effect_type not in headings
            or (battle.frame_id == receipt.frame_id and getattr(battle, 'position_owner', None) == receipt.owner)):
        return False
    evidence = _heading_evidence(battle, image, menu, headings, choice_heading=choice_heading)
    if evidence is None:
        return False
    matching, destination = evidence
    new_destination = destination is not None and previous.destination != destination

    footer = _move_footer(image, battle.ocr)
    if footer.selected or (footer.quota is not None and not menu.minimum <= footer.quota <= menu.maximum):
        return False
    new_heading = new_destination or (matching and previous.effect_type not in matching)

    # A disabled button by itself can be part of the previous page's closing
    # animation. Compare actual faces, never the native engine's candidate order.
    before = {card.instance_id: card.card_id for card in previous.cards}
    old_cells = {slot: before.get(guid) for slot, guid in receipt.slots}
    if None in old_cells.values():
        return False
    expected = Counter(card.card_id for card in menu.cards)
    old = Counter(before.values())
    faces = set(expected) | set(old)
    reset = bool(old_cells) and footer.selected == 0
    if not new_heading and expected == old and not old_cells:
        return False
    low = low_move_layout(image)
    count = len(menu.cards)
    seen = Counter()
    changed = False
    complete = None
    if not low and count <= len(CHOICE_BOXES):
        try:
            complete = hif_choice_grid(image, expected_count=count)
        except ValueError:
            pass  # A changed, independently readable target can still prove the swap.
    for slot in range(min(len(CHOICE_BOXES), count)):
        try:
            boxes = complete or hif_choice_grid(image, expected_count=count, target_slot=slot,
                                                scroll_offset=0 if low else None)
        except ValueError:
            continue
        box = boxes[slot]
        if _choice_selected_slot(image, (box,)) is not None:
            return False
        cid = battle.choice_card_id(image, box, slot, faces)
        if cid is None:
            continue
        seen[cid] += 1
        if seen[cid] > expected[cid]:
            return False
        if seen[cid] > old[cid] or (slot in old_cells and old_cells[slot] != cid):
            changed = True
    # Equal faces can recur across successive effects. Only a proved reset
    # of the selection count and a matching fresh grid disambiguate that case.
    # A shorter predicted list alone proves nothing. An actual complete page
    # ending before the previous confirmed cell is a visible boundary change.
    shortened = complete is not None and any(slot >= count for slot in old_cells)
    return changed or (bool(new_heading) and bool(seen)) or (seen == expected and (reset or shortened))


def _copy_grid(battle, frame, menu, *, bound=None):
    """Establish the full candidate order once. A refresh must still prove the bound slot."""
    boxes = hif_choice_grid(frame, expected_count=len(menu.cards))
    matcher = battle.formation_matcher
    ids = tuple(matcher.identify_visible_target(frame, box, battle.loadout.idol.plan) for box in boxes)
    expected = Counter(card.card_id for card in menu.cards)
    if bound is None:
        if Counter(ids) != expected:
            return None
    elif (len(ids) != len(menu.cards) or ids[bound[0]] != bound[1]
          or not Counter(cid for cid in ids if cid is not None) <= expected):
        # Unknown neighbours cannot invalidate an otherwise unchanged cell.
        # A contradictory ID or an extra visible copy is still a changed menu.
        return None
    return boxes, ids


def _bind_targets(menu, progress, *, resumed):
    """Keep the selected forms, source zones and rule identities across a torn confirmation."""
    from .high_score.hif_mcts_cache import same_json, json_value

    if resumed and 'target_rows' not in progress:
        return  # Older positions still carry the slot, local form and GUID.
    guids = {guid for _, _, guid in progress['targets']}
    forms = getattr(menu, 'forms', ()) or (None,) * len(menu.cards)
    identities = getattr(menu, 'instance_keys', {})
    rows = json_value({
        card.instance_id: (zone, form, card.semantic_key, identities.get(card.instance_id))
        for card, zone, form in zip(menu.cards, menu.source_zones, forms, strict=True)
        if card.instance_id in guids
    })
    if resumed:
        if not same_json(rows, progress['target_rows']):
            raise ValueError('idol_road_native_choice_receipt_mismatch')
    else:
        progress['target_rows'] = rows


def _wait_copy_preview(battle, probe, label, *, pending, progress, preview, point, eligible):
    """Hiro's second copy preview, only while the same cell is still unselected."""
    key = 'copy-retry'
    retried = _sent(progress['steps'].get(key), key)
    start = monotonic()

    def unselected(frame):
        if not battle.frame_id or (battle.frame_id == preview['frame']
                                   and getattr(battle, 'position_owner', None) == preview.get('owner')):
            return False
        buttons = battle_choice_buttons(frame)
        if buttons is None:
            return False
        title = compact_label(''.join(row.text for row in _choice_selected_title_rows(battle.context, frame)))
        if (title or buttons[1] is not None) and '選択されていません' not in title:
            return False
        return eligible(frame)

    def read(frame):
        nonlocal retried
        ready = probe(frame)
        if ready is not None or retried or progress.get('preview_selected') or monotonic() - start < 1.:
            return ready
        if unselected(frame):
            retried = _choice_tap(battle, key, point, preview['purpose'], pending=pending, progress=progress,
                                  fresh_check=unselected, box=preview.get('box'))
        return None

    return battle.poll(read, label)


def _recorded_copy(battle, menu, guid, card_id, confirm, pending):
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

    progress = pending.get('choice_progress')
    resumed = progress is not None
    if progress is None:
        boxes, slot = battle.poll(stable_grid, 'recorded-copy-grid')
        progress = dict(effect=menu.effect, targets=[(slot, card_id, guid)], copy_boxes=boxes, steps={})
    else:
        boxes = tuple(map(tuple, progress.get('copy_boxes', ())))
        if (progress['effect'] != menu.effect or len(progress['targets']) != 1
                or tuple(progress['targets'][0][1:]) != (card_id, guid)):
            raise ValueError('idol_road_native_choice_receipt_mismatch')
        slot = progress['targets'][0][0]
        if len(boxes) != len(menu.cards) or not 0 <= slot < len(boxes):
            raise ValueError('idol_road_native_choice_receipt_mismatch')

    steps = progress['steps']
    if committed := _sent(steps.get('confirm'), 'confirm'):
        return ChoiceReceipt(menu.effect, ((slot, guid),), committed['frame'], committed['job'], committed['owner'])
    _bind_targets(menu, progress, resumed=resumed)
    title = compact_label(battle.kernel.cards[card_id].name)
    point = _center(boxes[slot])

    def same_copy(frame):
        if not _same_panel(battle, frame, menu):
            return False
        fresh = _copy_grid(battle, frame, menu, bound=(slot, card_id))
        return (fresh is not None and _inside(fresh[0][slot], point)
                and _choice_selected_slot(frame, fresh[0]) is None)

    preview = _choice_tap(battle, 'preview', point, 'preview-recorded-copy',
                          pending=pending, progress=progress, fresh_check=same_copy)

    def verified_button(frame):
        if _choice_selected_slot(frame, boxes) != slot:
            return None
        progress['preview_selected'] = True
        rows = _choice_selected_title_rows(battle.context, frame)
        actual = compact_label(''.join(row.text for row in rows))
        if not actual or actual != title:
            return None
        if resumed:
            face = battle.formation_matcher.identify_visible_target(frame, boxes[slot], battle.loadout.idol.plan)
            if (face is not None and face != card_id) or not _same_panel(battle, frame, menu):
                raise ValueError('idol_road_native_choice_slot_changed')
        # The highlighted slot alone does not prove the card identity. Only
        # authorize confirmation on the same frame that established the title.
        return confirm(frame)

    button = _wait_copy_preview(battle, verified_button, 'recorded-copy-title', pending=pending,
                                progress=progress, preview=preview, point=point, eligible=same_copy)
    point = _center(button)

    def same_confirmation(frame):
        return _same_panel(battle, frame, menu) and _inside(verified_button(frame), point)

    committed = _choice_tap(battle, 'confirm', point, 'confirm-recorded-copy', pending=pending, progress=progress,
                            fresh_check=same_confirmation)
    return ChoiceReceipt(menu.effect, ((slot, guid),), committed['frame'], committed['job'], committed['owner'])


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
                          local_pending=None, choice_heading=None):
    """Bind the visible slots and return the job that confirmed their selection."""
    equivalent = equivalent_instances(menu)
    # The recognition set must include ambiguous faces: filtering them out
    # can turn a different visible card into a requested match.
    faces = {card.card_id for card in menu.cards}
    move = kind is ActionKind.MOVE_CARD
    edit = menu.effect_type in (11, 156)
    counted_panel = move or menu.maximum > 1
    read_ocr = getattr(battle, 'ocr', None)
    low = move and low_move_layout(image)
    count = len(menu.cards)
    wanted = min(menu.maximum, count)
    eligible = {cid: list(group) for cid, group in equivalent.items()}
    record = getattr(battle, 'pending_record', None)
    # An ordinary tower uses the in-flight action's local state. A failed
    # dispatch stays pending on re-observation, without creating a checkpoint.
    pending = record['pending'] if record is not None else local_pending
    if pending is None:
        pending = {}
    if requested is not None:
        # Match against the complete visual candidate set. Filtering the
        # recognizer itself to one desired card would hide a wrong slot.
        wanted = len(requested)
        if not menu.minimum <= wanted <= menu.maximum or len(set(requested)) != wanted:
            raise ValueError('idol_road_recorded_choice_count')
        eligible = {key: [guid for guid in requested if guid in group] for key, group in equivalent.items()}
        if sum(map(len, eligible.values())) != wanted:
            raise ValueError('idol_road_recorded_choice_ambiguous')
    # A shared orange button and matching art do not override an explicit
    # heading for another operation. Reuse the overlay read on this frame.
    # Empty or generic 選択 still leaves the operation to the native rule.
    saved_steps = (pending.get('choice_progress') or {}).get('steps', {})
    if ('confirm' not in saved_steps and _heading_evidence(
            battle, image, menu, NATIVE_HEADINGS, choice_heading=choice_heading) is None):
        raise ValueError('idol_road_native_choice_slot_changed' if saved_steps else 'idol_road_native_choice_heading_mismatch')
    if requested is not None and menu.effect_type in (21, 30) and menu.maximum == 1 and wanted == 1:
        card_id, = (cid for cid, guids in eligible.items() if guids)
        return _recorded_copy(battle, menu, requested[0], card_id, confirm, pending)
    # Scrolling or a communication retry can replace the frame. Retain the
    # heading of the actual incoming panel before scanning any viewport.
    heading_box = (0, 25, 360, 65)
    heading = _crop(image, heading_box)
    if heading is not None:
        heading = heading.copy()

    def check_heading(frame):
        if (heading is not None and isinstance(frame, np.ndarray)
                and not np.array_equal(heading, _crop(frame, heading_box))
                and _heading_evidence(battle, frame, menu, NATIVE_HEADINGS) is None):
            raise ValueError('idol_road_native_choice_heading_mismatch')

    scrolls = list(pending.get('choice_scrolls', ()))

    def journal(_stage, payload):
        scrolls[:] = payload['choice_scrolls']
        pending['choice_scrolls'] = scrolls
        if record:
            battle.write_pending_record()

    scroll = dict(capture=battle.capture, identify_frame=lambda *_: battle.frame_id, journal=journal,
                  client_size=battle.client_size)
    progress = pending.get('choice_progress')
    resumed = progress is not None
    # A screen-bound menu can contain only the identified subset of the grid.
    # Receipts and clicks keep the physical slot even if earlier cells were unread.
    slots = set(observed_slots) if observed_slots is not None else None
    physical = {}
    if slots:
        count = max(count, max(slots) + 1)
        if pending.get('move_cards'):
            physical = {int(slot): cid for slot, cid in pending['move_cards'].items()}
        elif session := getattr(battle, 'native_session', None):
            physical = getattr(getattr(session, 'move_deck', None), 'physical_slots', {})

    def read_slot(frame, box, slot):
        cid = battle.choice_card_id(frame, box, slot, faces)
        if cid is not None and slot in physical and physical[slot] != cid:
            raise ValueError('idol_road_native_choice_slot_changed')
        return cid

    if progress is not None:
        targets = progress['targets']
        ids = tuple(guid for _, _, guid in targets)
        positions = {slot for slot, _, _ in targets}
        if (progress['effect'] != menu.effect or not menu.minimum <= len(targets) <= menu.maximum
                or len(set(ids)) != len(targets) or len(positions) != len(targets)
                or any(type(slot) is not int or slot < 0 for slot in positions)
                or (requested is not None and ids != tuple(requested))
                or (slots is not None and not positions <= slots)
                or any(guid not in eligible.get(cid, ()) or physical.get(slot, cid) != cid
                       for slot, cid, guid in targets)):
            raise ValueError('idol_road_native_choice_receipt_mismatch')
        if targets:
            count = max(count, max(slot for slot, _, _ in targets) + 1)
    else:
        def verify_prompt():
            # A native effect lists predicted candidates. Require the entire visible multiset
            # before asking V3, even when it predicts just one card. The chosen slot is
            # checked again on a fresh frame below, as for all other selection paths.
            nonlocal image
            if (not move or menu.maximum != 1 or len(equivalent) != len(faces)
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
                check_heading(frame)
                image = frame
                for slot, box in cells:
                    if low:
                        hif_choice_grid(frame, expected_count=count, target_slot=slot, scroll_offset=offset)
                    read[slot] = read_slot(frame, box, slot)
            if set(read) != set(range(count)) or Counter(read.values()) != Counter(c.card_id for c in menu.cards):
                raise ValueError('vinegar_candidates_incomplete')

        selection = None if requested is not None else _chinai_targets(battle, menu, verify_prompt)
        rank_move = move and requested is None and selection is None and bool(getattr(menu, 'forms', ()))
        if selection is not None:
            campaign, guids_to_select = selection
            wanted = len(guids_to_select)
            if not menu.minimum <= wanted <= menu.maximum or len(set(guids_to_select)) != wanted:
                campaign.blocked('exam choice', 'idol_road_native_choice_targets_unbound')
            # Keep the full gallery for recognition. Narrowing the recognizer to
            # a chosen ID could turn an unrelated slot into the requested card.
            eligible = {cid: [guid for guid in guids_to_select if guid in guids] for cid, guids in equivalent.items()}
        if wanted and low and scrolls:
            # Target binding was interrupted while reading the list. Return
            # to its first slot using the recorded physical viewport.
            image, _, _ = next(scan_move_viewports(battle.context, image, count, **scroll,
                                                    previous=scrolls, target_slot=0))
        views = (scan_move_viewports(battle.context, image, count, **scroll, previous=scrolls) if low
                 else ((image, None, enumerate(CHOICE_BOXES[:count])),))
        targets = []
        visible_grid = False
        for frame, offset, cells in views if wanted else ():
            check_heading(frame)
            image = frame
            for slot, box in cells:
                if slots is not None and slot not in slots:
                    continue
                if any(slot == bound[0] for bound in targets):
                    continue
                try:
                    hif_choice_grid(frame, expected_count=count, target_slot=slot, scroll_offset=offset,
                                    allow_marked=move and wanted == 1)
                except ValueError:
                    continue
                visible_grid = True
                card_id = read_slot(frame, box, slot)
                guids = eligible.get(card_id)
                if guids:
                    targets.append((slot, card_id, guids.pop(0)))
                if not rank_move and len(targets) == wanted:
                    break
            if len(targets) >= (len(menu.cards) if rank_move else wanted):
                break
        if (move or edit) and wanted and not visible_grid and not scrolls and getattr(image, 'shape', None) == (1280, 720, 3):
            raise TargetChanged('move-grid-loading')
        if rank_move:
            targets = _hiro_move_targets(menu, targets)
        if selection is not None and len(targets) != wanted:
            campaign.blocked('exam choice', 'idol_road_native_choice_targets_unbound')
        if (wanted and not targets) or len(targets) < menu.minimum or (requested is not None and len(targets) != wanted):
            raise ValueError('idol_road_native_choice_targets_unbound')
        if requested is not None:
            targets.sort(key=lambda item: requested.index(item[2]))
        elif selection is not None:
            targets.sort(key=lambda item: guids_to_select.index(item[2]))
        progress = dict(effect=menu.effect, targets=targets, steps={})

    def sent(key):
        return _sent(progress['steps'].get(key), key)

    def tap(key, point, purpose, fresh_check, *, box=None):
        return _choice_tap(battle, key, point, purpose, pending=pending, fresh_check=fresh_check,
                           progress=progress, box=box)

    picked = tuple((slot, guid) for slot, _, guid in targets)
    if resumed and (move or edit or menu.effect_type in (21, 30)):
        # A later counter cannot supply a job for a torn cell retry.
        for key in progress['steps']:
            sent(key)
    if completed := sent('confirm'):
        return ChoiceReceipt(menu.effect, picked, completed['frame'], completed['job'], completed['owner'])
    _bind_targets(menu, progress, resumed=resumed)
    # Compare only the original title band and the touched cells. A new
    # guard frame or a restored selection always needs an independent bind.
    selected_pixels = {}

    def checked_count(frame):
        # Even a mandatory 1..1 move may display 1/1 after an interruption.
        # A visible limit above the rule maximum belongs to a different menu.
        footer = _move_footer(frame, read_ocr)
        if footer.quota is not None:
            if (not max(menu.minimum, len(targets)) <= footer.quota <= menu.maximum
                    or progress.get('quota') not in (None, footer.quota)):
                raise ValueError('idol_road_move_quota_mismatch')
            progress['quota'] = footer.quota
        else:
            progress.setdefault('quota', None)
        return footer.selected

    initial_count = checked_count(image) if counted_panel and getattr(image, 'size', 0) else None
    if initial_count and initial_count > len(targets):
        raise ValueError('idol_road_move_quota_mismatch')

    def same_panel(frame, selected_count):
        if not _same_panel(battle, frame, menu):
            return False
        if not counted_panel:
            return True
        footer = _move_footer(frame, read_ocr)
        return (footer.quota == progress.get('quota')
                and (footer.selected is None or footer.selected == selected_count))

    current_offset = scrolls[-1]['offset_after'] if scrolls else 0

    def current_cells():
        if not low:
            return dict(enumerate(CHOICE_BOXES[:count]))
        return {} if current_offset is None else dict(visible_move_cells(count, current_offset))

    def conflicting_marker(frame, allowed):
        others = tuple(box for i, box in current_cells().items() if i not in allowed)
        return bool(others) and _choice_selected_slot(frame, others) is not None

    if not targets:
        buttons = battle_choice_buttons(image)
        if buttons is None or buttons[0] is None:
            raise ValueError('idol_road_native_choice_targets_unbound')
        cancel_point = _center(buttons[0])

        def same_cancel(frame):
            fresh = battle_choice_buttons(frame)
            return (fresh is not None and _inside(fresh[0], cancel_point) and same_panel(frame, 0)
                    and not conflicting_marker(frame, ()))

        cancel = tap('confirm', cancel_point, 'cancel-move-choice', same_cancel)
        return ChoiceReceipt(menu.effect, (), cancel['frame'], cancel['job'], cancel['owner'])

    def remember_checked(number):
        if (move or edit) and progress.get('checked', 0) < number:
            # Publish with the next actual dispatch, never write another intent
            # while the guard is still allowed to withdraw that dispatch.
            progress['checked'] = number

    observed_box = None
    for number, (slot, card_id, _) in enumerate(targets, start=1):
        selected_job = sent(f'select-{slot}')
        already_previewed = sent(f'preview-{slot}')
        if (selected_job and (not (move or edit) or not progress.get('quota'))
                or (move or edit) and already_previewed and progress.get('checked', 0) >= number):
            if progress.get('quota'):
                battle.poll(lambda frame: True if (checked_count(frame) or 0) >= number else None,
                            'move-choice-count')
            continue
        current = battle.capture()
        checked = checked_count(current) if counted_panel and (
            progress.get('quota') or getattr(current, 'size', 0)) else None
        quota = progress.get('quota')
        preview = quota is not None or (menu.maximum > 1 and (not move or 'quota' not in progress))
        preselected = False
        if quota:
            if checked is None:
                def with_count(frame):
                    count = checked_count(frame)
                    return (frame, count) if count is not None else None

                current, checked = battle.poll(with_count, 'move-choice-count')
            if already_previewed and checked >= number:
                # A one-tap selection was already sent before the interruption.
                remember_checked(number)
                continue
            preselected = checked == number == len(targets) == 1
            if (not preselected and checked != number - 1) or (initial_count and number == 1 and not checked):
                raise ValueError('idol_road_move_quota_mismatch')
        # A one-tap target can shrink after selection, so its unselected
        # border no longer passes the grid reader. On restart use the stored
        # box only to *read* its marker. Never send from stored coordinates.
        if already_previewed and not preview and (stored_box := already_previewed.get('box')):
            if _choice_selected_slot(current, (tuple(stored_box),)) == 0:
                remember_checked(number)
                continue
        offset = None
        if low:
            current, offset, _ = next(scan_move_viewports(battle.context, current, count, **scroll,
                                                          previous=scrolls, target_slot=slot))
            current_offset = offset
        check_heading(current)

        if move and not quota and menu.maximum == 1 and not already_previewed:
            # Without a counter, a bracket on the requested cell is the
            # selection itself. Rebind its identity below; never toggle it.
            visible_cells = current_cells()
            marked = _choice_selected_slot(current, tuple(visible_cells.values()))
            if marked is not None:
                if tuple(visible_cells)[marked] != slot:
                    raise ValueError('idol_road_native_choice_slot_changed')
                preselected = True

        def bound_box(frame):
            return hif_choice_grid(frame, expected_count=count, target_slot=slot, scroll_offset=offset,
                                   allow_marked=preselected or bool(sent(f'preview-{slot}')))[slot]

        box = bound_box(current)
        if read_slot(current, box, slot) != card_id:
            raise ValueError('idol_road_native_choice_slot_changed')
        if not resumed and (pixels := _crop(current, box)) is not None:
            selected_pixels[slot] = pixels.copy()
        if preselected:
            # The count alone cannot identify an externally selected copy.
            # The current marker must be on the freshly matched physical cell.
            if _choice_selected_slot(current, (box,)) != 0:
                raise ValueError('idol_road_move_quota_mismatch')
            observed_box = box
            continue
        def same_cell(frame):
            if not same_panel(frame, number - 1) or (move and low_move_layout(frame) != low):
                return False
            fresh = bound_box(frame)
            return _inside(fresh, _center(box)) and read_slot(frame, fresh, slot) == card_id

        def same_preview(frame):
            return same_cell(frame) and not conflicting_marker(frame, {i for i, _, _ in targets[:number-1]})

        show_preview = preview and not (menu.minimum == menu.maximum == 1)
        initial_purpose = 'preview-move-choice' if show_preview else 'select-move-choice'
        if not selected_job:
            tap(f'preview-{slot}', _center(box), initial_purpose, same_preview, box=box)

        def selected(frame):
            if quota:
                count = checked_count(frame)
                if count == number:
                    return 'selected'
                if count != number - 1:
                    return None
            # A single visible selection bracket on the freshly bound slot
            # proves the choice even when OCR adds a character to the title.
            if (not preview or quota) and _choice_selected_slot(frame, (box,)) == 0:
                return box
            rows = _choice_selected_title_rows(battle.context, frame)
            title = compact_label(''.join(row.text for row in rows))
            expected = compact_label(battle.kernel.cards[card_id].name)
            return box if title and title == expected else None

        def observed_selection(frame):
            result = selected(frame)
            if resumed and preview and result == box and not same_cell(frame):
                raise ValueError('idol_road_native_choice_slot_changed')
            return result

        def cell_taps():
            return sum(1 for key in progress['steps'] if key.endswith(f'-{slot}')
                       and key.startswith(('select-', 'preview-', 'retap')) and sent(key))

        def wait_cell(probe, label, purpose, recheck):
            if menu.effect_type in (21, 30) and menu.maximum == 1:
                return _wait_copy_preview(battle, probe, label, pending=pending, progress=progress,
                                          preview=sent(f'preview-{slot}'), point=_center(box), eligible=recheck)
            if not (move or edit):
                return battle.poll(probe, label)
            retry = MoveCellRecheck()
            again = object()
            if edit:
                # Hiro card_ops: one re-pick after an ineffective preview or
                # check. A successful check or final commit is never toggled.
                from agent.production.produce.card_ops import CARD_OP_TIMEOUT

                retry_key = f'retap-{slot}'
                if sent(retry_key):
                    return battle.poll(probe, label)
                source = sent(f'select-{slot}') or sent(f'preview-{slot}')
                retry_at = monotonic() + CARD_OP_TIMEOUT

            def unchanged(frame):
                if edit and (not battle.frame_id or (
                        battle.frame_id == source['frame'] and getattr(battle, 'position_owner', None) == source.get('owner'))):
                    return False
                if quota and checked_count(frame) != number - 1:
                    return False
                if quota is None and confirm(frame) is not None:
                    return False  # No counter and the commit button is already lit.
                return recheck(frame) and probe(frame) is None

            def inspect(frame):
                result = probe(frame)
                if result is not None:
                    return result
                if edit:
                    return again if monotonic() >= retry_at and unchanged(frame) else None
                if not unchanged(frame):
                    retry.pending = None
                elif retry.unchanged(battle.frame_id, slot, purpose, number - 1, quota, cell_taps()):
                    return again

            while (result := battle.poll(inspect, label)) is again:
                if edit:
                    tap(retry_key, _center(box), purpose, unchanged, box=box)
                    return battle.poll(probe, label)
                tap(f'retap{cell_taps()}-{slot}', _center(box), purpose, unchanged, box=box)
            return result

        target = (box if selected_job else
                  wait_cell(observed_selection, 'move-choice-selected', initial_purpose, same_preview))
        if preview and target != 'selected':
            def same_selection(frame):
                return (same_cell(frame) and not conflicting_marker(frame, {i for i, _, _ in targets[:number]})
                        and selected(frame) == box)

            if not selected_job:
                if move and cell_taps() >= move_tap_limit(quota):
                    raise ValueError('move_selection_unconfirmed')
                tap(f'select-{slot}', _center(target), 'select-move-choice', same_selection)
            if quota:
                wait_cell(lambda frame: True if checked_count(frame) == number else None,
                          'move-choice-count', 'select-move-choice', same_selection)
        remember_checked(number)

    def same_selection_targets(frame, *, rebind):
        if move and low_move_layout(frame) != low:
            return False
        # A checked thumbnail can shrink. Read the actual face and marker at
        # its bound cell without requiring the unselected border to reappear.
        cells = current_cells()
        visible = [(i, cid) for i, cid, _ in targets if i in cells]
        if not visible:
            return False
        if len(targets) == 1:
            marked = _choice_selected_slot(frame, tuple(cells.values()))
            if marked is not None and tuple(cells)[marked] != visible[0][0]:
                return False
        elif conflicting_marker(frame, {i for i, _ in visible}):
            return False
        for slot, cid in visible:
            if not rebind and slot in selected_pixels and np.array_equal(selected_pixels[slot], _crop(frame, cells[slot])):
                continue
            face = read_slot(frame, cells[slot], slot)
            if face != cid and (rebind or face is not None):
                return False
        if rebind and len(targets) == 1:
            slot, card_id = visible[0]
            if not progress.get('quota') and marked is None:
                rows = _choice_selected_title_rows(battle.context, frame)
                title = compact_label(''.join(row.text for row in rows))
                return bool(title) and title == compact_label(battle.kernel.cards[card_id].name)
        return True

    def ready(frame):
        button = confirm(frame)
        if button is None:
            return None
        if counted_panel and (progress.get('quota') or getattr(frame, 'size', 0)):
            count = checked_count(frame)
            if progress.get('quota') and count != len(targets):
                return None
        if observed_box is not None and _choice_selected_slot(frame, (observed_box,)) != 0:
            return None
        # A previous preview can survive a rejected guard refresh or a
        # restart. Its counter alone does not identify the newly visible card.
        changed = resumed or heading is None or not np.array_equal(heading, _crop(frame, heading_box))
        if ((changed and not _same_panel(battle, frame, menu))
                or not same_selection_targets(frame, rebind=resumed)):
            raise ValueError('idol_road_native_choice_slot_changed')
        return button

    try:
        button = battle.poll(ready, 'move-choice-confirm')
    except (TimeoutError, ExamNoProgress):
        if record and progress.get('checked'):
            battle.write_pending_record()
        raise
    point = _center(button)

    def same_confirmation(frame):
        return (same_panel(frame, len(targets)) and _inside(confirm(frame), point)
                and same_selection_targets(frame, rebind=True))

    committed = tap('confirm', point, 'confirm-move-choice', same_confirmation)
    return ChoiceReceipt(menu.effect, picked, committed['frame'], committed['job'], committed['owner'])
