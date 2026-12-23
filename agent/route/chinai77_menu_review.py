"""Complete a ChinAI menu observation using Hiro's current produce screen."""

from collections import Counter
from dataclasses import replace

from agent.live_decision.hiro_runtime import hiro_module

from .chinai77_state import ChinaiState
from .hiro_exam_deck import exam_deck_card_reader

# These are produce menus with the normal resource header and the shopping
# bag. In particular do not read the bar through a deck grid or PDRINK_MAX.
_MENUS = {'ACTION_SELECT', 'STUDY', 'OUTING', 'EVENT_CHOICE', 'SELECT_PITEM',
          'SELECT_CARD', 'SELECT_DRINK', 'SKILL_CARD_CHANGE_1', 'CONSULT'}
_DECK = 'produce.deck'


def _frame(observation):
    from pathlib import Path

    import cv2

    path = observation.screenshot
    if path and Path(path).is_file():
        return cv2.imread(str(path))
    return None


def _params(image, *, compact):
    """HIF shows either a large bonus panel or a compact post-grant HUD."""
    if image is None:
        return None
    digits, ocr = hiro_module('vision.digits'), hiro_module('vision.ocr')
    x, pitch, y, width = (214, 160, 333, 50) if compact else (159, 224, 646, 68)
    params = {}
    for attr in ('Vo', 'Da', 'Vi'):
        box = x - width, y - 22, x + width, y + 22
        text, uncertain = digits.read_text(image, box)
        if not text.isdigit():
            return None
        if uncertain:
            # The wide four-digit reward box also clips the attribute icon
            # for a centered three-digit total. Check the same three glyphs
            # again without the icon before asking OCR to confirm them.
            if not compact and len(text) == 3:
                box = x - 50, y - 22, x + 50, y + 22
                if digits.read_text(image, box) != (text, False):
                    return None
            crop = image[box[1]:box[3], box[0]:box[2]]
            if ocr.ocr_line(crop, scale=4, languages=('en-US',)).strip() != text:
                return None
        params[attr] = int(text)
        x += pitch
    return params


def _reward_chain(session, state):
    """Only the completed selection exam immediately preceding this pick."""
    result = next((e for e in reversed(state.ledger) if e.kind == 'EXAM_RESULT'), None)
    if not result or not result.confirmed or not result.args.get('passed'):
        return None
    observe = hiro_module('vision.observe')
    day = observe.SELECTION_EXAM_STEPS.get(result.args.get('exam'))
    if not day or state.produce.get('mode') != observe.SELECTION or state.produce.get('step') not in (day - 1, day):
        return None
    if any(e.seq > result.seq and (e.origin == 'action' or e.kind in ('SHOP_BUY', 'PITEM_CUSTOMIZE'))
           for e in state.ledger):
        return None
    seen = [o for o in session._buffer if o.source == 'screen' and result.seq < o.seq < state.seq]
    bonus = next((o for o in reversed(seen)
                  if o.page.name == 'TRANSITION' and o.fields.get('kind') == 'select_bonus'), None)
    return (result, day, seen, bonus) if bonus else None


def _check_midterm(state, tracker, result):
    """The exam opening deck precedes mid-term grants. Only the panel can fill missing receipts."""
    if result.args.get('exam') != 1:
        return
    memories = tracker._run.get('facts', {}).get('memory_cards', {}).get('2', ())
    if not memories:
        return
    acquired = Counter()
    for event in state.ledger:
        if event.seq <= result.seq:
            continue
        if event.kind == 'DECK_REVIEW' and event.confirmed:
            return  # A fresh list overrides the expected grants.
        if event.kind == 'CARD_ACQUIRE' and event.confirmed and event.args.get('memory_effect'):
            acquired[event.args['card_id'], event.args.get('upgrade')] += 1
    if Counter((c['id'], c['up']) for c in memories) - acquired:
        from .hiro_cultivation import _mark_deck_pending

        _mark_deck_pending(state)


def _bonus_view(state, chain):
    """Use the last visible values in this result's reward chain for this pick only.

    STAR_GAIN is animated. Keep its observed provenance, never write it back
    as a verified total for later menus. The header of SELECT_PITEM shows a
    judging threshold instead. The next day has its own authoritative HUD.
    """
    result, day, seen, bonus = chain
    pending = set(state.pending_review)
    pending.update(k for k, v in state.field_status.items() if v in ('pending', 'predicted', 'unknown'))
    needs_params = any(k == 'produce.params' or k.startswith('produce.params.') for k in pending)
    sources, status, produce = dict(state.sources), dict(state.field_status), dict(state.produce)
    reviewed = set()
    prior = sources.get('produce.step')
    if produce.get('step') == day - 1 and (prior is None or prior.seq < result.seq):
        # Hiro retains the preceding action day through the exam. The first
        # bonus already contains mid-term memories and the completed score.
        produce['step'] = day
        sources['produce.step'] = hiro_module('contracts').Source('infer', result.seq)
        status['produce.step'] = 'verified'
        reviewed.add('produce.step')

    def read(key, value, seq):
        path = 'produce.' + key
        paths = {k for k in pending if k == path or k.startswith(path + '.')}
        if not paths or (sources.get(path) and sources[path].seq >= seq):
            return
        produce[key] = value
        sources[path] = hiro_module('contracts').Source('screen', seq)
        status.update(dict.fromkeys(paths, 'observed'))
        reviewed.update(paths)

    grant = max((o.seq for o in seen if o.page.name == 'ACQUIRE'), default=0)
    if needs_params and grant > bonus.seq:
        # A memory or support card awarded *after* select_bonus can change
        # the totals. Ignore the earlier panel, even if it looked complete.
        for o in reversed(seen):
            if o.seq > grant and o.page.name == 'commu':
                params = _params(_frame(o), compact=True)
                if params:
                    read('params', params, o.seq)
                    break
    elif needs_params and (params := _params(_frame(bonus), compact=False)):
        read('params', params, bonus.seq)

    star = next((o for o in reversed(seen) if o.page.name == 'STAR_GAIN'), None)
    if 'produce.star' in pending and star and star.seq > max(grant, bonus.seq):
        value = star.fields.get('star')
        if value is None and type(shown := star.fields.get('star_shown')) is int:
            image = _frame(star)
            if image is not None and hiro_module('vision.digits').read_number(image, (341, 778, 482, 838)) == shown:
                value = shown
        if type(value) is int:
            read('star', value, star.seq)
    return replace(state, produce=produce, sources=sources, field_status=status,
                   pending_review=[k for k in state.pending_review if k not in reviewed])


def _header(state, page, image):
    """A preceding action may have spent stamina, paid points or granted a drink."""
    if page in ('ACTION_SELECT', 'CONSULT'):
        return {}  # Hiro extracts the header and bar on these pages itself.
    observed = hiro_module('vision.pages').read_hud_resources(image)
    if page != 'SELECT_DRINK':
        # SELECT_DRINK has its own held list with physical slot numbers.
        bar = hiro_module('vision.items').read_bar_drinks(image)
        if bar.get('drink_capacity') and bar.get('drinks') is not None:
            observed.update(bar)
    fields = {}
    for key, value in observed.items():
        if value is None or state.page_fields.get(key) is not None:
            continue
        path = f'produce.{key}'
        prior = state.sources.get(path)
        if prior and prior.seq >= state.seq and prior.origin in ('screen', 'save'):
            continue
        fields[key] = value
    return fields


def _supported_upgrades(session, rows, guessed):
    """Only accept Hiro's vague '+' when a unique acquisition proves the level."""
    counts = Counter(c['card_id'] for c in rows)
    evidence = {}
    for index in guessed:
        card = rows[index]
        cid = card['card_id']
        if counts[cid] != 1:
            return None
        for event in reversed(session.state.ledger):
            args = event.args
            if event.kind == 'UNMODELED_CHANGE' and 'deck' in str(args.get('field', 'deck')):
                break
            if event.kind == 'CARD_AUTO_PROCESS':
                break
            if event.kind == 'DECK_REVIEW':
                candidates = [(i, c) for i, c in enumerate(args.get('deck') or ()) if c['card_id'] == cid]
                if len(candidates) != 1:
                    break
                i, prior = candidates[0]
                if i in (args.get('guessed') or ()):
                    continue
                if event.confirmed and type(prior.get('upgrade')) is int:
                    rows[index] = dict(card, upgrade=prior['upgrade'])
                    evidence[index] = event.seq
                break
            if cid not in (args.get('card_id'), args.get('remove_card_id')):
                continue
            # events_from_step only emits an action receipt after execution.ok.
            if (event.kind in ('CARD_ACQUIRE', 'SHOP_BUY') and event.confirmed is not False
                    and (event.origin == 'action' or event.confirmed) and type(args.get('upgrade')) is int):
                # Hiro pairs the confirmation animation outside the ledger.
                # The animation and the selected slot must not disagree.
                if any(e.kind == 'CARD_ACQUIRE' and e.confirmed and e.ref.get('paired') == event.seq
                       and e.args.get('card_id') == cid and e.args.get('upgrade') not in (None, args['upgrade'])
                       for e in session._events):
                    return None
                rows[index] = dict(card, upgrade=args['upgrade'])
                evidence[index] = event.seq
            break
        if index not in evidence:
            return None
    return evidence


def _review(session, tracker, image):
    from .hiro_cultivation import _replace

    state = session.state
    status = state.field_status.get(_DECK)
    stale = status in ('pending', 'unknown') or (_DECK in state.pending_review and status not in ('verified', 'observed'))
    rows = list((state.produce or {}).get('deck') or ())
    if status == 'predicted' or getattr(state.sources.get(_DECK), 'origin', None) == 'infer':
        # A resumed action may already be reflected in Hiro's projected deck
        # while the receipt tracker missed it. Read the list, never reissue it.
        held = Counter((c['id'], c['up']) for c in tracker._run.get('deck', ()))
        projected = Counter((c.get('card_id'), c.get('upgrade')) for c in rows if not c.get('deleted'))
        stale |= not tracker._run['deck_known'] or bool(held and projected and held != projected)
    if not stale:
        return
    # A just-completed day review can already contain all IDs. A distinct
    # receipt for the unread mark is enough; do not open the same panel again.
    last = next((event for event in reversed(state.ledger)
                 if event.kind in ('DECK_REVIEW', 'UNMODELED_CHANGE') or event.kind.startswith('CARD_')), None)
    proof = {}
    if (last and last.kind == 'DECK_REVIEW' and last.confirmed and last.args.get('guessed')
            and rows == last.args.get('deck')):
        proof = _supported_upgrades(session, rows, last.args['guessed'])
        if not proof:
            return
    else:
        deck = hiro_module('vision.deck')
        if deck.find_deck_button(image) is None:
            return
        device = hiro_module('devices.active').device
        review = hiro_module('produce.deck_review')
        hif = hiro_module('produce.hif')
        reader = exam_deck_card_reader(deck.match_grid_card, tracker.idol['planType'])
        with _replace(deck, 'match_grid_card', reader):
            result = review.review_deck(
                shoot=device.screenshot, click=device.click, swipe=device.swipe,
                ocr_texts=lambda frame: [(box.text, tuple(box.rect.center)) for box in hif.screen_texts(frame)])
        if not result['opened']:
            return
        if not result['closed']:
            from .chinai77_strict import ChinaiAcceptanceError

            raise ChinaiAcceptanceError('牌组一览未确认关闭')
        if not result['deck']:
            filled = deck.fill_vague_upgrades(result.get('page') or {}, rows)
            if not filled:
                return
            rows = filled['deck']
            proof = _supported_upgrades(session, rows, filled['guessed'])
            if not proof:
                return
        else:
            rows = result['deck']
    # This read is part of the original menu observation. A separate sequence
    # could overtake the action event that Hiro still records on that menu.
    _store_review(session, state, rows, 'menu_review', proof)


def _store_review(session, state, rows, source, proof=None):
    contracts = hiro_module('contracts')
    args = dict(deck=rows, deck_size=len(rows), source=source)
    if proof:
        args['upgrade_receipts'] = proof
    session.emit(contracts.Event(seq=state.seq, kind='DECK_REVIEW', origin='review',
                                 basis='observe_only', confirmed=True, args=args))
    current = session.state
    current.produce['deck_size'] = len(rows)
    current.sources[_DECK] = contracts.Source('screen', state.seq)
    current.sources['produce.deck_size'] = contracts.Source('screen', state.seq)
    current.field_status['produce.deck_size'] = 'verified'
    current.pending_review = [p for p in current.pending_review if p != 'produce.deck_size']


def _lesson_options(image, options):
    """Read the white secondary-stat pill below each HIF lesson's main icon."""
    if getattr(image, 'shape', ()) != (1280, 720, 3):
        return options
    action = hiro_module('vision.action')
    result = []
    for row in options:
        center = row.get('center')
        if (row.get('option') == 'training' and row.get('attr') in ('Vo', 'Da', 'Vi')
                and not row.get('sub') and isinstance(center, (list, tuple)) and len(center) == 2
                and all(isinstance(v, int) for v in center)):
            x, y = center
            if 60 <= x < image.shape[1] and 0 <= y <= image.shape[0] - 50:
                # Hiro's badge reader samples x+10..60, y-50..10. Isolate the
                # icon and arrow so the main label's colored band cannot vote.
                sub = action._attr_by_badge(image[y + 26:y + 50], x - 70, 50)
                if sub and sub.capitalize() != row['attr']:
                    row = dict(row, sub=sub.capitalize())
        result.append(row)
    return result


def review_menu(core, advisor, page, state):
    """Use the active session. Keep Hiro's menu, candidate order and caller's overrides."""
    if page not in _MENUS and page not in ('SKILL_CARD_CHANGE_2', 'SKILL_CARD_REMOVAL', 'SKILL_CARD_ENHANCE'):
        return state
    if state.page.name != page or state.pending_page or not state.produce:
        return state
    session = core.s
    if (session.img is None or session.state.seq != state.seq or not session.last
            or session.last.page.name != page or session.last.seq != state.seq):
        return state
    if page not in _MENUS:
        # A class can silently grant a trouble card before the exchange.
        # Keep the same complete grid in the session that applies CARD_CHANGE.
        grid = ChinaiState.dialog_rows(page, state.page_fields, state.produce)
        if grid:
            def forms(cards):
                return Counter((c.get('card_id'), c.get('upgrade'), bool(c.get('customized') or c.get('customize')))
                               for c in cards if not c.get('deleted'))

            if len(grid) != state.produce.get('deck_size') or forms(grid) != forms(state.produce.get('deck') or ()):
                rows = [dict(card_id=c['card_id'], upgrade=c['upgrade'], customized=c['customized']) for c in grid]
                _store_review(session, state, rows, 'dialog_grid')
                return session.state
        return state
    chain = _reward_chain(session, state) if page == 'SELECT_PITEM' else None
    if chain:
        _check_midterm(session.state, advisor.tracker, chain[0])
    fields = _header(state, page, session.img)
    options = (_lesson_options(session.img, state.page_fields.get('options') or ())
               if page == 'ACTION_SELECT' else None)
    _review(session, advisor.tracker, session.img)
    current = session.state
    if fields:
        source = hiro_module('contracts').Source('screen', state.seq)
        current.produce.update(fields)
        current.page_fields.update(fields)
        for key in fields:
            path = f'produce.{key}'
            current.field_status[path] = 'observed'
            current.sources[path] = source
        reviewed = {f'produce.{k}' for k in fields}
        current.pending_review = [p for p in current.pending_review if p not in reviewed]
    if current is not state:
        current = replace(current, page_fields={**state.page_fields, **fields})
    if options and options != current.page_fields.get('options'):
        current = replace(current, page_fields={**current.page_fields, 'options': options})
    return _bonus_view(current, chain) if chain else current
