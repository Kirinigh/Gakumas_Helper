"""Reconcile a missed day-menu review with the public HIF opening zones."""

from copy import deepcopy
from collections import Counter
from dataclasses import dataclass

from agent.live_decision.hiro_runtime import hiro_module


def _form(card):
    return card.get('card_id'), card.get('upgrade'), bool(card.get('customized') or card.get('customize'))


def hand_badge(battle, request, slot):
    """Read presence only. The branch and its level must come from the deck receipts."""
    import cv2

    screen = battle.live_screen
    hud = screen.observation
    boxes = screen.boxes
    instances = {i: guid for guid, i in request.card_slots}
    cards = {ref.instance_id: ref.card_id for ref in request.state.deck.hand}
    if (battle.frame_id != hud.frame_id or not 0 <= slot < len(boxes) or len(boxes) != len(hud.hand)
            or cards.get(instances.get(slot)) != hud.hand[slot]):
        return None
    x, y, width, height = boxes[slot]
    deck = hiro_module('vision.deck')
    cell = battle.image[y:y + height, x:x + width]
    if (cell.shape[:2] != (height, width) or min(width, height) <= 0
            or any(left < x + width * deck.CUSTOM_BOX[3] for left, *_ in boxes[slot + 1:])):
        return None
    # Hiro's thumbnail reader indexes both axes by the crop's height.
    # Normalize the live rectangle and restore brightness for disabled cards.
    cell = cv2.resize(cell, (125, 125), interpolation=cv2.INTER_AREA)
    brightness = float(cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    if brightness < deck.DIM_V_MAX:
        gain = min(deck.DIM_GAIN_MAX, deck.DIM_TARGET_V / max(brightness, 1.0))
        cell = cv2.convertScaleAbs(cell, alpha=gain)
    return deck._customized(cell)


def _badge_grid(battle, tracker, deck):
    """Recheck a disputed green marker on the same capture in Maa's saved format."""
    import cv2

    original = deck.read_card_grid
    state = battle.session.state
    if 'produce.deck' in state.pending_review or not tracker._run['deck_known']:
        return original
    observed = Counter(map(_form, (state.produce or {}).get('deck') or ()))
    if observed != Counter((c['id'], c['up'], bool(c['cz'])) for c in tracker._run['deck']):
        return original

    def read(image, region, geometry):
        cells = original(image, region, geometry)
        normalized = None
        for cell in cells:
            cid, up, marked = _form(cell)
            # No claim for an unknown copy, mixed badges, or a dimmed cell.
            if (not cid or up is None or cell.get('customized') is None or cell.get('dimmed')
                    or (cid, up, marked) in observed or (cid, up, not marked) not in observed):
                continue
            if normalized is None:
                ok, data = cv2.imencode('.jpg', image)
                if not ok:
                    break
                normalized = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if normalized is None:
                    break
            x, y, width, height = cell['rect']
            badge = deck._customized(normalized[y:y + height, x:x + width])
            battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='badge_recheck',
                            card_id=cid, upgrade=up, original=marked, same_frame=badge))
            if badge != marked:
                cell['customized'] = badge
        return cells

    return read


def _story_pending(state):
    seen = False
    for event in reversed(state.ledger):
        if event.kind == 'DECK_REVIEW':
            break
        if event.kind in ('UNMODELED_CHANGE', 'CARD_AUTO_PROCESS') and 'deck' in str(event.args.get('field', 'deck')):
            if not (event.kind == 'UNMODELED_CHANGE' and event.origin == 'inferred'
                    and event.basis == 'observe_only' and event.args.get('field') == 'produce.deck'
                    and event.args.get('why')):
                return False
            seen = True
    return seen


def _reconcile_produce(session, rows, resolved=()):
    # The exam list groups cards by zone. It is neither the order of
    # deckProduceCardIndex nor a reliable source of *permanent* additions.
    # Keep the original instances, including their customization receipts.
    state = session.state
    old = (state.produce or {}).get('deck') or ()
    if ('produce.deck' in state.pending_review and not _story_pending(state)
            or Counter(map(_form, old)) != Counter(map(_form, rows))):
        return None
    contracts = hiro_module('contracts')
    seq = session.trace.next_seq()
    args = dict(deck=old, deck_size=len(rows), source='exam_zones')
    if resolved:
        args['zone_upgrade_matches'] = list(resolved)
    session.emit(contracts.Event(seq=seq, kind='DECK_REVIEW', origin='review', basis='observe_only',
                                 confirmed=True, args=args))
    # Hiro's event updates the instances, but normally relies on the
    # ACTION_SELECT deck panel observation for the separately printed count.
    # Don't enter DECK_LIST here: leaving the exam would reset its turn/HUD.
    state = session.state
    # Hiro normally rejoins a branch to the first matching ID. The ledger
    # already has the right copy when two identical forms have different badges.
    state.produce['deck'] = [dict(row, customized=_form(row)[2]) for row in deepcopy(old)]
    state.produce['deck_size'] = len(rows)
    state.sources['produce.deck'] = contracts.Source('screen', seq)
    state.sources['produce.deck_size'] = contracts.Source('screen', seq)
    state.field_status['produce.deck_size'] = 'verified'
    state.pending_review = [key for key in state.pending_review if key != 'produce.deck_size']
    return state.produce['deck']


def _resolve_zone_upgrades(page, state, tracker):
    """Hiro HIF's fill_vague_upgrades, without its default to a guessed +0."""
    zones = page.get('zones', {})
    if (not {'hand', 'deck', 'grave'} <= zones.keys() or 'produce.deck' in state.pending_review
            or not tracker._run['deck_known'] or not all(g.get('aligned') for g in zones.values())):
        return None
    refs = [(zone, index, card) for zone, group in zones.items()
            for index, card in enumerate(group['cards'])]
    if (len(refs) != page.get('total_cards')
            or any(not card.get('card_id') or card.get('customized') is None for _, _, card in refs)):
        return None
    prior = (state.produce or {}).get('deck') or ()
    known = Counter((c['id'], c['up'], bool(c['cz'])) for c in tracker._run['deck'])
    if not known or known != Counter(map(_form, prior)):
        return None
    # Consume the readable copies first, including their customization badges.
    # Same art can occur at different grades and in different zones.
    cards = [card for _, _, card in refs]
    remaining = known.copy()
    remaining.subtract(_form(card) for card in cards if card.get('upgrade') is not None)
    if any(n < 0 for n in remaining.values()):
        return None
    for card in cards:
        cid, grade, custom = _form(card)
        if grade is None and len({up for (key, up, badge), n in remaining.items()
                                 if n and cid == key and badge == custom}) != 1:
            return None
    deck = hiro_module('vision.deck')
    raw = dict(cards=cards, deck_size=len(cards), **deck._finish(cards, len(cards), []))
    filled = deck.fill_vague_upgrades(raw, list(prior))
    if not filled or Counter(map(_form, filled['deck'])) != known:
        return None
    result = deepcopy(zones)
    resolved = []
    for i in filled['guessed']:
        zone, index, card = refs[i]
        upgrade = filled['deck'][i]['upgrade']
        result[zone]['cards'][index]['upgrade'] = upgrade
        resolved.append(dict(zone=zone, index=index, card_id=card['card_id'], upgrade=upgrade))
    return result, filled['deck'], tuple(resolved)


@dataclass
class OpeningReview:
    rows: tuple
    ids: tuple
    hand: Counter
    tracker: object
    resolved: tuple = ()

    def _hand_bases(self, battle):
        """Resolve a visible support enhancement against the hand zone only."""
        frame = battle.live_screen.observation
        if self.hand == Counter(frame.hand):
            return {}
        if self.hand.total() != len(frame.hand):
            return None
        forms = {cid: key for key, values in battle.native_rules.cards.items() for cid in values}
        if any(cid not in forms for cid in frame.hand):
            return None
        pool = Counter(forms[cid] for cid in self.hand.elements())
        pending = []
        for slot, cid in enumerate(frame.hand):
            key = forms[cid]
            # Reserve all exact copies before considering a temporary +.
            if pool[key]:
                pool[key] -= 1
            else:
                pending.append((slot, key))
        find = hiro_module('bench_bridge.screen').ScreenTracker._find
        bases = {}
        for slot, key in pending:
            base = find(pool, key)
            if (base is None or base[1] >= key[1] or slot not in getattr(frame, 'explicit_upgrade_slots', ())
                    or slot in getattr(frame, 'estimated_upgrade_slots', ())):
                return None
            bases[slot] = base
            pool[base] -= 1
        return bases

    def apply(self, battle):
        # The existing host reads a new HUD after the panel closes. Never
        # bind a copy by the zone's local index, or change the live hand order.
        bases = self._hand_bases(battle)
        if bases is None:
            battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='hand_changed'))
            return False
        rows = _reconcile_produce(battle.session, self.rows, self.resolved)
        if rows is None:
            previous = Counter(map(_form, (battle.session.state.produce or {}).get('deck') or ()))
            current = Counter(map(_form, self.rows))
            battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='zone_difference',
                            previous=list((previous - current).elements()),
                            current=list((current - previous).elements())))
        battle.native_rules.chinai77_deck = tuple(self.tracker.confirmed_deck(rows or self.rows, reviewed=True))
        battle.deck_ids = self.ids
        if bases:
            # The public request binds the actual buttons. Only the unobserved
            # pile keeps the original multiset, never its internal draw order.
            pile = Counter(self.ids) - self.hand
            battle.deck_ids = tuple(battle.live_screen.observation.hand) + tuple(pile.elements())
        battle.native_rules.opening_hand_bases = bases
        battle.unread_formation_cards = 0
        battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='known_composition',
                        count=len(self.ids), produce_reviewed=rows is not None, support_slots=sorted(bases)))
        return True


def opening_review(battle):
    """Only on a new exam, before any drink/card, in the existing Maa route."""
    from agent.live_decision.cultivation_maa_exam import PLAN_CODES

    from .chinai77 import current_campaign
    from .hiro_product import _review_hif_deck
    from .hiro_cultivation import _replace

    advisor = current_campaign()
    if advisor is None or getattr(battle, 'recovered_position', None) is not None:
        return None
    state = battle.session.state
    # A verified daily deck does not certify the current combat zones, the
    # opening hand or its temporary support upgrades. Only OpeningReview.apply
    # binds those observations to a complete native deck for the strict package.
    package = getattr(advisor, 'package_mode', False) is True
    if (not package
            and not {'produce.deck', 'produce.deck_size'}.intersection(state.pending_review)
            and state.field_status.get('produce.deck') == 'verified' and advisor.opening is None):
        return None
    if (getattr(battle, 'opening_panel', None) or {}).get('current_turn') not in (None, 1):
        return None
    device = hiro_module('devices.active').device
    plan = f'ProducePlanType_Plan{PLAN_CODES[battle.loadout.idol.plan.value] - 1}'
    deck = hiro_module('vision.deck')
    # Package review is required on every fresh exam. Do not implicitly opt
    # the user into Hiro's optional, separate archive of raw deck screenshots.
    capture_dir = None if package else battle.session.trace.dir / 'exam-deck'
    with _replace(deck, 'read_card_grid', _badge_grid(battle, advisor.tracker, deck)):
        review = _review_hif_deck(capture_dir, plan, shoot=device.screenshot,
                                  click=device.click, swipe=device.swipe, verify_zones=package)
    if review['opened'] and not review['closed']:
        raise ValueError('Hiro did not confirm closing the HIF deck panel')
    page = review.get('page') or {}
    if package and (conflicts := page.get('merged', {}).get('conflicts')):
        battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='zone_difference',
                        conflicts=conflicts))
        return None
    zones = page.get('zones', {})
    cards, resolved = review['deck'], ()
    # tower_opening represents the opening hand and an unordered draw pile.
    # A non-empty discard, held or lost zone cannot be folded into that pile.
    other = any(group['count'] for key, group in zones.items() if key not in ('hand', 'deck'))
    if not cards and not other and review['opened'] and review['closed']:
        if matched := _resolve_zone_upgrades(page, state, advisor.tracker):
            zones, cards, resolved = matched
            battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='matched_upgrades',
                            source='current_deck', matches=resolved))
    if not cards or other:
        # Counts alone can say "20/20" even when a grade or identity is
        # unreadable. Keep the actual unresolved fields in the local trace.
        unread = []
        for zone, group in zones.items():
            for index, card in enumerate(group['cards']):
                missing = [key for key in ('card_id', 'upgrade', 'customized') if card.get(key) is None]
                if missing:
                    unread.append(dict(zone=zone, index=index, card_id=card.get('card_id'), missing=missing))
        battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='partial',
                        problems=review['problems'], unread=unread))
        return None
    if package:
        # Deck size alone cannot attest a physical deal. The public merged
        # zones and their counters must agree, including empty off-hand zones.
        observed = [card for group in zones.values() for card in group['cards']]
        if (not review['opened'] or not review['closed'] or not {'hand', 'deck', 'grave'} <= zones.keys()
                or len(cards) != page.get('total_cards')
                or any(group['count'] != len(group['cards']) or not group.get('aligned') for group in zones.values())
                or any(type(c.get('customized')) is not bool for c in observed)
                or Counter(map(_form, observed)) != Counter(map(_form, cards))):
            battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='unverified_zones'))
            return None
    hand = zones['hand']['cards']
    rows = tuple(dict(card_id=cid, upgrade=up, customized=custom)
                 for cid, up, custom in sorted(map(_form, cards)))
    catalog = battle.native_rules.cards
    if any(len(catalog.get(_form(row)[:2], ())) != 1 for row in rows):
        battle.log(dict(event='chinai77_exam_review', exam=battle.label, status='unmapped'))
        return None
    return OpeningReview(rows, tuple(catalog[_form(row)[:2]][0] for row in rows),
                         Counter(catalog[_form(row)[:2]][0] for row in hand), advisor.tracker, resolved)


def review_unplayed_opening(battle):
    """A checkpoint made before V2 had a deck must not lose the review on resume."""
    from .chinai77 import current_campaign

    box = battle._restored_exam_box
    advisor = current_campaign()
    if not getattr(advisor, 'strict', False) or box.pending_action is not None or box.request.state.turn != 1:
        return
    exam = battle.native_session.exam
    stats = advisor.details['battle'].get(f"{exam['produce']}/{exam['step']}", {})
    if ((stats.get('last') or {}).get('reason') not in ('unknown_deck', 'customization_unresolved')
            or any(stats.get(k) for k in ('opening_v2', 'opening_v3', 'gkms77', 'gkms91', 'host'))):
        return
    # restore_committed_exam has already matched the live hand, HUD and
    # ownership. Only the unplayed, incomplete opening may be rebuilt.
    review = opening_review(battle)
    if review is not None:
        battle.live_screen = battle.poll(battle.observe_live, 'cultivation-opening-hud')
        if review.apply(battle):
            battle._restored_exam_box = battle.native_session = battle._recovered_hand = None
            battle.observed_types.clear()
