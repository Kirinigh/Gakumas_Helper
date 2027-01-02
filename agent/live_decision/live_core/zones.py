"""Physical card identity and observed-zone reconciliation for a native exam."""

import json
from collections import Counter
from dataclasses import replace

from .finals import HIF_MODES
from ..idol_road_battle import _wire_card
from ..idol_road_runtime import bind_tower_slots
from ..high_score.contracts import CardRef, DeckBelief, DeckKnowledge


def _rule_key(card, master=None):
    # A Rust row may have a lazily initialized empty effect. Its presence by
    # itself does not distinguish a copy. Initial deal order is not an effect.
    fields = ('card_id', 'base_upgrade', 'tmp_upgrade', 'support_upgrades',
              'custom_override', 'customize_counts', 'affect_grow', 'grow_after',
              'stamina_specify', 'move_used_in_turn', 'se')
    used = bool(card.get('play_count'))
    if used and master is not None and not (card.get('grow_after') or card.get('affect_grow')):
        # Rust consults play_count for one-use effects. Ordinary used cards
        # remain interchangeable with fresh copies when the pile reshuffles.
        grade = card['base_upgrade'] + card['tmp_upgrade'] + len(card['support_upgrades'])
        used = any(row['isOncePlayEffect'] for row in master.card(card['card_id'], grade)['playEffects'])
    return json.dumps([used, *(card.get(key) or None for key in fields)], sort_keys=True, separators=(',', ':'))


def _native_keys(native, guids, master=None):
    raw = json.loads(native.export_json())
    owners = {((e.get('trig') or {}).get('source') or {}).get('card_guid')
              for e in raw['status']['effects']}
    keys = {}
    for row in raw['cards']:
        guid = row['guid']
        if guid in guids:
            custom = row['custom_override']
            customized = bool(custom) if custom is not None else any(row['customize_counts'])
            keys[guid] = (_rule_key(row, master), guid if guid in owners else None, customized)
    if keys.keys() != guids:
        raise ValueError('idol_road_native_card_identity_unmapped')
    return keys


def instance_keys(native, cards, master=None):
    """Augment public card identities only for faces with competing instances."""
    counts = Counter(card.card_id for card in cards)
    competing = {card.instance_id: card for card in cards if counts[card.card_id] > 1}
    if not competing:
        return {}
    keys = _native_keys(native, competing.keys(), master)
    return {guid: (ref.semantic_key, keys[guid]) for guid, ref in competing.items()}


def equivalent_copies(native, matches, refs=None):
    """An occurrence number alone cannot resolve different growth or costs."""
    if len(matches) <= 1:
        return bool(matches)
    if refs and len({refs[g].semantic_key for g in matches}) != 1:
        return False
    return len(set(_native_keys(native, set(matches)).values())) == 1


def known_prefix(deck):
    count = len(deck.draw_pile) if deck.knowledge is DeckKnowledge.KNOWN_ORDER else deck.known_top_count
    return tuple(c.instance_id for c in deck.draw_pile[:count])


def apply_known_prefix(native, deck):
    """Respect the observed top of the pile without ordering any other copies."""
    prefix = known_prefix(deck)
    if not prefix:
        return
    pile = native.zone('deck')
    if not set(prefix) <= set(pile):
        raise ValueError('idol_road_native_zone_mismatch')
    if tuple(pile[:len(prefix)]) != prefix:
        native.set_zone('deck', [*prefix, *(g for g in pile if g not in prefix)])


def matches_saved_zones(snapshot, deck):
    """A reusable checkpoint is between actions, never in the middle of a play."""
    if snapshot['playing'] is not None or snapshot['pending_start']:
        return False
    rows = snapshot['cards']
    seen = set()
    for name, cards in (('hand', deck.hand), ('deck', deck.draw_pile), ('grave', deck.discard),
                        ('lost', deck.removed), ('hold', deck.held)):
        indices = snapshot['zones'][name]
        if any(type(i) is not int or not 0 <= i < len(rows) for i in indices):
            return False
        guids = [rows[i]['guid'] for i in indices]
        if (len(guids) != len(cards) or set(guids) != {c.instance_id for c in cards}
                or seen.intersection(guids)):
            return False
        seen.update(guids)
        if name == 'deck' and (prefix := known_prefix(deck)) and tuple(guids[:len(prefix)]) != prefix:
            return False
    return True


def rebind_hand(native, order):
    """Writing zones skips Rust's move_card. Undo only departing hand support."""
    departing = set(native.zone('hand')).difference(order)
    if departing and hasattr(native, 'set_card_upgrade'):
        for row in json.loads(native.export_json())['cards']:
            if row['guid'] in departing and row['support_upgrades']:
                native.set_card_upgrade(row['guid'], row['base_upgrade'] + row['tmp_upgrade'])
    native.set_zone('hand', order)


def align_visible_grades(trial, visible, eligible_grave, *, allow_swaps, empty_deal=False, new_deal=False,
                         support=None):
    """Resolve screen slots before touching the trial. Never swap a just-spent card."""
    hand = trial.zone('hand')
    observed_deal = (empty_deal and not hand) or (new_deal and len(hand) < len(visible))
    if len(hand) != len(visible) and not (allow_swaps and observed_deal):
        return False
    forms = {g: (wire, grade) for g, wire, grade, _ in trial.cards_info()}
    sources = {'hand': list(hand), 'deck': trial.zone('deck'), 'grave': trial.zone('grave')}
    available = set(hand)
    if allow_swaps:
        available.update(sources['deck'])
        available.update(eligible_grave)
    # Retain every available hand copy and exhaust the deck before an older
    # discard. Within those counts, reserve measured grades across all piles.
    needed = Counter(wire for wire, _ in visible) - Counter(forms[g][0] for g in hand)
    draw_counts = {}
    for origin in ('deck', 'grave'):
        draw_counts[origin] = needed & Counter(forms[g][0] for g in sources[origin] if g in available)
        needed -= draw_counts[origin]
    if needed:
        return False
    # Temporary blue marks disappear on leaving the hand. Reserve the
    # corresponding underlying copy before an uncoloured total can take it.
    bases = {slot: black for slot, (black, blue) in (support or {}).items()
             if visible[slot][1] == black + blue}
    if bases:
        grades = {c['guid']: c['base_upgrade'] + c['tmp_upgrade']
                  for c in json.loads(trial.export_json())['cards']}
    bound, swapped = {}, {}
    for phase in (('base', 'exact', 'family') if bases else ('exact', 'family')):
        for slot, (wire, grade) in enumerate(visible):
            if slot in bound or (phase == 'exact' and grade is None) or (phase == 'base' and slot not in bases):
                continue
            for origin, pile in sources.items():
                if origin != 'hand' and not draw_counts[origin][wire]:
                    continue
                matches = [g for g in pile if g in available and forms[g][0] == wire
                           and (phase != 'exact' or forms[g][1] == grade)
                           and (phase != 'base' or grades[g] == bases[slot])]
                if not matches:
                    continue
                if slot < len(hand) and hand[slot] in matches:
                    guid = hand[slot]
                elif equivalent_copies(trial, matches):
                    guid = matches[0]
                else:
                    return False
                available.remove(guid)
                bound[slot] = guid
                if origin != 'hand':
                    swapped[slot] = (origin, guid)
                    draw_counts[origin][wire] -= 1
                break
    if len(bound) != len(visible):
        return False
    outgoing = [g for g in hand if g in available]
    if len(hand) < len(visible):
        # Like _align_observed_draw on a shortfall, return unseen draws
        # to the deck. A projected card never entered the real discard.
        for origin, incoming in swapped.values():
            sources[origin].remove(incoming)
        sources['deck'].extend(outgoing)
    else:
        for slot, old in zip(sorted(swapped), reversed(outgoing), strict=True):
            origin, incoming = swapped[slot]
            pile = sources[origin]
            pile[pile.index(incoming)] = old
    ordered = [bound[slot] for slot in range(len(visible))]
    rebind_hand(trial, ordered)
    if swapped:
        for name in ('deck', 'grave'):
            trial.set_zone(name, sources[name])
    for i, (guid, (wire, grade)) in enumerate(zip(ordered, visible, strict=True)):
        if grade is not None and forms[guid][1] != grade:
            trial.set_card_upgrade(guid, grade)
            if trial.card_info(guid)[:2] != (wire, grade):
                # After a reshuffle the projected hand is a sample. Never
                # downgrade a permanent copy to impersonate its plain twin.
                if not new_deal or not allow_swaps:
                    return False
                deck = trial.zone('deck')
                twins = [g for g in deck if forms[g] == (wire, grade)]
                if not twins or not equivalent_copies(trial, twins):
                    return False
                ordered[i], deck[deck.index(twins[0])] = twins[0], guid
                rebind_hand(trial, ordered)
                trial.set_zone('deck', deck)
    return True


class NativeCardZones:
    """Map a trial's physical instances to observed forms without mutating the live engine."""

    def drawable_card_counts(self):
        """Official card forms and multiplicities in visible or drawable zones."""
        drawable = {guid for zone in ('hand', 'deck', 'hold', 'grave') for guid in self.native.zone(zone)}
        return Counter((card_id, upgrade) for guid, card_id, upgrade, _ in self.native.cards_info() if guid in drawable)

    def drawable_card_forms(self):
        return {form for key in self.drawable_card_counts() for form in self.rules.cards.get(key, ())}

    def card_refs(self, rx, before, visible=()):
        """Include a playing card during a trial, but never count a GUID twice."""
        previous = {card.instance_id: card for card in before.deck.all_cards}
        rows = rx.cards_info()
        refs = {guid: self._card_ref(guid, identifier, up, previous, visible)
                for guid, identifier, up, _ in rows}
        if len(refs) != len(rows):
            raise ValueError('idol_road_native_duplicate_instance')
        return refs

    _cards = card_refs

    def _matching_copies(self, native, candidates, frame, slots):
        """Resolve copies by current badges, then by elimination. No badge invents a branch."""
        if len(candidates) < 2:
            return dict.fromkeys(slots, candidates)
        keys = _native_keys(native, set(candidates), self.rules.master)
        if len(set(keys.values())) == 1:
            return dict.fromkeys(slots, candidates)
        read = getattr(self, 'draw_customization_badge', None)
        if read is None or len({key[2] for key in keys.values()}) < 2:
            return {}
        marks = {slot: read(frame, slot) for slot in slots}
        remaining = list(candidates)
        result = {}
        for slot in sorted(slots, key=lambda i: type(marks[i]) is not bool):
            mark = marks[slot]
            matches = [g for g in remaining if mark is None or keys[g][2] is mark]
            if len({keys[g] for g in matches}) != 1:
                return {}
            result[slot] = [g for g in candidates if keys[g] == keys[matches[0]]]
            remaining.remove(matches[0])
        return result

    def _draw_groups(self, native, pool, order, frame):
        if not pool.intersection(order):
            return
        groups = {}
        for guid, wire, grade, _ in native.cards_info():
            if guid in pool:
                groups.setdefault((wire, grade), []).append(guid)
        for candidates in groups.values():
            if len(candidates) > 1:
                slots = [i for i, g in enumerate(order) if g in candidates]
                if slots:
                    yield slots, self._matching_copies(native, candidates, frame, slots)

    def _partial_nia_draws(self, predicted, order):
        """Only newly visible NIA copies can fill holes in an unread formation."""
        if (not callable(getattr(self, 'draw_customization_badge', None))
                or self.unread_formation_cards == 0 or self.exam.get('produce') not in ('produce-004', 'produce-005')):
            return set()
        retained = self.native.zone('hand') if predicted.current_turn == self.native.current_turn else ()
        return set(order).difference(retained)

    def _draws_identified(self, before, frame, predicted, order, verified=()):
        """Check the fast path too. Newly discarded cards can join the next deal."""
        trusted = set(verified).union(self.moved_to_hand, self.moved_to_top, known_prefix(before.state.deck))
        available = set(order).union(predicted.zone('deck')) - trusted
        sources = [(self.native, available.intersection(self.native.zone('deck')))]
        grave = set(self.native.zone('grave'))
        if predicted.current_turn != self.native.current_turn:
            # Rust has already removed hand-only support from the old hand.
            # Only copies actually back in the draw pool may compete here.
            grave.update(self.native.zone('hand'))
            sources.append((predicted, available.intersection(grave)))
        else:
            sources.append((self.native, grave.intersection(available.union(predicted.zone('grave'))) - trusted))
        for native, pool in sources:
            for slots, matches in self._draw_groups(native, pool, order, frame):
                if any(order[slot] not in matches.get(slot, ()) for slot in slots):
                    return False
        # An unread formation can contain another copy even if the trial
        # only knows one. A mark identifies presence, never a branch or level.
        if drawn := self._partial_nia_draws(predicted, order):
            keys = _native_keys(predicted, drawn, self.rules.master)
            for slot, guid in enumerate(order):
                if guid not in drawn:
                    continue
                mark = self.draw_customization_badge(frame, slot)
                if mark is None or mark is keys[guid][2]:
                    continue
                form = predicted.card_info(guid)[:2]
                if keys[guid][2] or self.rules.master.card(*form)['produceCardCustomizeIds']:
                    return False
        return True

    def _order_reshuffle(self, pending, before, frame):
        """Constrain an actual reshuffle on the trial before its start-turn effects run.

        Applying the observed permutation to the pre-shuffle pile lets Rust replay
        costs, draw triggers and support on the correct GUIDs with the same RNG.
        """
        if not callable(getattr(self, 'draw_customization_badge', None)):
            return
        grave = pending.zone('grave')
        if len(grave) < 2 or len(pending.zone('deck')) >= len(frame.hand):
            return
        preview = pending.clone()
        preview.advance()
        if preview.ended or preview.pending_choice() is not None:
            return
        refs = self._cards(preview, before.state, frame.hand)
        cards = tuple(refs[g] for g in preview.zone('hand'))
        if Counter(c.card_id for c in cards) != Counter(frame.hand):
            return
        order = tuple(g for g, _ in bind_tower_slots(cards, frame.hand))
        pool = set(grave).intersection((*order, *preview.zone('deck')))
        assignments = {}
        for slots, matches in self._draw_groups(pending, pool, order, frame):
            if not matches:
                return
            for slot in slots:
                original = order[slot]
                available = [g for g in matches[slot] if g not in assignments.values()]
                if not available:
                    return
                assignments[original] = original if original in available else available[0]
        if not assignments:
            return
        # Complete each permutation so slots outside the hand remain a partition.
        for displaced in assignments.keys() - set(assignments.values()):
            incoming = assignments[displaced]
            while incoming in assignments:
                incoming = assignments[incoming]
            assignments[incoming] = displaced
        pending.set_zone('grave', [assignments.get(g, g) for g in grave])

    def _observed_deck(self, predicted, refs, order, unread, previous):
        """The simulator's shuffled suffix is never evidence of future draws."""
        zones = [tuple(refs[g] for g in predicted.zone(z)) for z in ('deck', 'grave', 'lost', 'hold')]
        prefix = ()
        if unread == 0:
            draw = tuple(ref.instance_id for ref in zones[0])
            # An explicit deck-top choice is ordered. A menu's display order
            # or a randomly inserted card gives no such information.
            if self.moved_to_top:
                prefix = self.moved_to_top
            elif not self.random_insertion:
                prefix = tuple(g for g in known_prefix(previous) if g in draw)
            if prefix != draw[:len(prefix)]:
                prefix = ()
        deck = DeckBelief(tuple(refs.values()), tuple(refs[g] for g in order), *zones,
                          known_top_count=len(prefix),
                          knowledge=DeckKnowledge.UNKNOWN if unread != 0 else DeckKnowledge.KNOWN_COMPOSITION)
        if not deck.conservation_valid:
            raise ValueError('idol_road_native_zone_mismatch')
        return deck

    def _card_ref(self, guid, identifier, up, previous, visible=()):
        options = self.rules.cards.get((identifier, up), ())
        old = previous.get(guid)
        if old is not None and old.card_id in options:
            return old
        if old is None and self.move_deck and (observed := self.move_deck.new_forms.get(guid)) in options:
            return CardRef(guid, observed, bool(up))
        candidates = [cid for cid in options if cid in visible] or options
        if len(candidates) != 1:
            raise ValueError(f'idol_road_native_card_identity_unmapped:{identifier}:{up}')
        cid, = candidates
        if old is not None and self._base_card_id(old.card_id) == self._base_card_id(cid):
            return replace(old, card_id=cid, upgraded=bool(up))
        return CardRef(guid, cid, bool(up))

    def _base_card_id(self, cid):
        card = self.rules.kernel.cards.get(cid)
        return getattr(card, 'base_card_id', None) or cid

    def _next_deal(self, before, frame, trial, *, played=None):
        """Match the turn boundary, not just the sum of normal and extra turns."""
        if (trial.ended or trial.current_turn != self.native.current_turn + 1
                or trial.remain_turn != frame.turns):
            return False
        if frame.turns == before.state.turns_remaining - 1:
            return True
        # A grant can leave the total unchanged (2 -> 1+1). A grant alone
        # is not a deal: the previous row or its survivors can still be on
        # screen while the old effects tick. Covered grades may change too.
        if (trial.extra_turn <= self.native.extra_turn or not frame.hand or not frame.end_available
                or frame.frame_id == before.snapshot_id):
            return False
        old = before.state.deck.hand
        visible = tuple(self._base_card_id(cid) for cid in frame.hand)
        prior = tuple(self._base_card_id(c.card_id) for c in old)
        if len(visible) == len(prior) - 1:
            return not any(visible == prior[:i] + prior[i + 1:] for i, card in enumerate(old)
                           if played is None or card.instance_id == played)
        return visible != prior

    def _observed_draw_prefix(self, rx, before, frame, *, played=None):
        refs = self._cards(rx, before.state, frame.hand)
        survivors = Counter(refs[guid].card_id for guid in rx.zone('hand') if guid != played)
        estimated = frame.estimated_upgrade_slots
        exact = survivors & Counter(cid for slot, cid in enumerate(frame.hand) if slot not in estimated)
        # As in Hiro, keep the existing instance when its visible form changes.
        # Reserve exact survivors first, leaving only unmatched slots for draws.
        card_key = self._base_card_id if frame.turns == before.state.turns_remaining else lambda cid: cid
        families = Counter(card_key(cid) for cid in (survivors - exact).elements())
        needed = []
        for slot, cid in enumerate(frame.hand):
            family = card_key(cid)
            if slot not in estimated and exact[cid]:
                exact[cid] -= 1
            elif families[family]:
                families[family] -= 1
            else:
                needed.append((slot, cid))
        deck = rx.zone('deck')
        bound = {}
        measured = [(slot, cid) for slot, cid in needed if slot not in estimated]
        for cid in dict.fromkeys(cid for _, cid in measured):
            slots = [slot for slot, form in measured if form == cid]
            matches = [g for g in deck if refs[g].card_id == cid]
            for slot, options in self._matching_copies(rx, matches, frame, slots).items():
                if selected := next((g for g in options if g in deck), None):
                    deck.remove(selected)
                    bound[slot] = selected
        for slot, cid in needed:
            if slot in bound:
                continue
            # A covered grade only identifies the family, even on a fresh deal.
            key = self._base_card_id if slot in estimated else card_key
            family = key(cid)
            candidates = [guid for guid in deck if key(refs[guid].card_id) == family]
            if equivalent_copies(rx, candidates, refs):
                selected = candidates[0]
                deck.remove(selected)
                bound[slot] = selected
        if bound:
            # This only constrains the trial draw. The actual effect must still
            # yield the observed forms before the same physical cards are committed.
            rx.set_zone('deck', [bound[slot] for slot in sorted(bound)] + deck)

    def _upgrade_observed_card(self, trial, guid, cid):
        wire, current = trial.card_info(guid)[:2]
        # Hiro sim.track._order_hand uses the total visible grade. Multiple
        # support triggers can raise a retained + directly to +++ in one play.
        grades = [level for (key, level), options in self.rules.cards.items()
                  if key == wire and level > current and cid in options]
        if len(grades) != 1:
            return False
        grade, = grades
        upgrade = getattr(trial, 'set_card_upgrade', None)
        return (tuple(self.rules.cards.get((wire, grade), ())) == (cid,) and upgrade is not None
                and upgrade(guid, grade) and trial.card_info(guid)[:2] == (wire, grade))

    def _align_partial_formation(self, before, frame, predicted, *, confirmed_draw=False):
        """As in Hiro, register an unmapped card only when it has appeared."""
        refs = self._cards(predicted, before.state, frame.hand)
        predicted_hand = predicted.zone('hand')
        pool = predicted_hand + predicted.zone('deck')
        missing = Counter(frame.hand) - Counter(refs[guid].card_id for guid in pool)
        limit = self.unread_formation_cards
        if not missing or not self.rules.kernel.cards.keys() >= missing.keys():
            return 0
        known = {card.card_id for card in refs.values()}
        same_turn = predicted.current_turn == self.native.current_turn
        # The host tries the raw frame before re-reading a covered grade
        # against the confirmation. Do not invent a second form on that pass.
        covered_draw = (self.exam['produce'] in HIF_MODES and same_turn
                        and len(frame.hand) >= len(predicted_hand) and frame.estimated_upgrade_slots)
        hif_draw = self.exam['produce'] in HIF_MODES and confirmed_draw and limit == 0
        if (self.exam['produce'] == 'tower' and (same_turn or confirmed_draw)) or covered_draw or hif_draw:
            old_hand = set(self.native.zone('hand')) if same_turn else set()
            tracked = (known if not same_turn or hif_draw else
                       {refs[guid].card_id for guid in predicted_hand if guid in old_hand})
            families = {self._base_card_id(cid) for cid in tracked}
            if any(self._base_card_id(cid) in families for cid in missing.keys() - known):
                # A known card with a different grade must be rebound to its
                # instance by the action receipt, without adding a second copy.
                return 0
        if limit is not None and missing.total() > limit:
            # Hiro registers visible cards missing from its tracked pools.
            # Keep the confirmed play and surviving slots while correcting an unseen draw.
            if not confirmed_draw or known & missing.keys() or len(frame.hand) != len(predicted_hand):
                return 0
            if predicted.current_turn == self.native.current_turn:
                survivors = Counter(card.card_id for card in before.state.deck.hand
                                    if card.instance_id in predicted_hand)
                if survivors - Counter(frame.hand):
                    return 0
        learned = 0
        hand = []
        support = frame.support_bases() if self.exam.get('produce') in HIF_MODES else {}
        for slot, card_id in enumerate(frame.hand):
            matches = [guid for guid in pool if refs[guid].card_id == card_id]
            observed = next((g for g in matches if g in predicted_hand), None)
            if observed is None and matches:
                if not equivalent_copies(predicted, matches, refs):
                    return 0
                observed = matches[0]
            if observed is None:
                card = self.rules.kernel.cards[card_id]
                upgraded = card.base_card_id not in (None, card_id)
                wire_id, grade = _wire_card(self.rules.kernel, card_id, upgraded, native=True)
                # A partial formation can first reveal a card while its
                # support is active. Do not make that bonus permanent.
                black, blue = support.get(slot, (grade, 0))
                observed = predicted.new_card(wire_id, black if black + blue == grade else grade)
                if blue and black + blue == grade:
                    predicted.set_card_upgrade(observed, grade)
                learned += 1
            else:
                pool.remove(observed)
            hand.append(observed)
        if learned:
            if (same_turn and limit != 0 and self.exam.get('produce') in ('produce-004', 'produce-005')
                    and len(predicted.drinks) < len(self.native.drinks)):
                # A drink that kept the entire hand may draw more from an
                # unread pile, but cannot lose a survivor or a proven draw.
                retained = set(self.native.zone('hand'))
                if retained.issubset(predicted_hand) and (len(hand) < len(predicted_hand) or not retained.issubset(hand)):
                    return 0
            rebind_hand(predicted, hand)
            predicted.set_zone('deck', pool)
            # New GUIDs only appear in cards_info() once zoned. Match them
            # alongside known copies without moving a survivor or bound draw.
            drawn = self._partial_nia_draws(predicted, hand)
            if drawn:
                drawn.difference_update(self.moved_to_hand, self.moved_to_top, known_prefix(before.state.deck))
                for slots, matches in self._draw_groups(predicted, drawn, hand, frame):
                    if not matches or all(hand[i] in refs for i in slots):
                        continue
                    used = set()
                    for slot in slots:
                        choices = [g for g in matches[slot] if g not in used]
                        hand[slot] = hand[slot] if hand[slot] in choices else choices[0]
                        used.add(hand[slot])
                if hand != predicted.zone('hand'):
                    predicted.set_zone('hand', hand)
        return learned

    def _align_observed_draw(self, before, frame, predicted, *, rebind_survivors=False, extra_discards=(),
                             held_draw=False, same_form=False):
        """Bind the visible hand from tracked pools after the action resolves."""
        hand, deck = predicted.zone('hand'), list(predicted.zone('deck'))
        if predicted.ended or predicted.remain_turn != frame.turns:
            return False
        shortfall = len(hand) - len(frame.hand)
        if shortfall and not (held_draw and shortfall < 0):
            if (predicted.current_turn != self.native.current_turn + 1
                    or not frame.end_available or not frame.hand):
                return False
            # A complete HIF turn can show the normal three cards even when
            # a projected extra draw did not fire. Follow Hiro's visible draw
            # and return unobserved instances to the deck below.
            full_hif_draw = (self.exam['produce'] in HIF_MODES and len(frame.hand) >= 3
                             and frame.frame_id != before.snapshot_id
                             and self._next_deal(before, frame, predicted))
            if shortfall > 0 and not full_hif_draw:
                # The first frame of a deal may show a partial hand. The previous
                # draw penalty explains when the stable opening can be shorter.
                effects = json.loads(self.native.export_json())['status']['effects']
                if not any(effect['cls'] == 'StartTurnCardDrawDownStatusEffect'
                           and effect['turn'] == 1 and effect['value'] == shortfall for effect in effects):
                    return False
        # Keep cards surviving a same-turn draw. At turn start the old hand
        # has already been discarded and can reappear in the new draw.
        old_hand = ({card.instance_id for card in before.state.deck.hand}
                    if predicted.current_turn == self.native.current_turn else set())
        refs = self._cards(predicted, before.state, frame.hand)
        missing = Counter(frame.hand)
        kept, replaced = [], []
        for guid in sorted(hand, key=lambda iid: iid not in old_hand):
            cid = refs[guid].card_id
            if missing[cid] > 0:
                missing[cid] -= 1
                kept.append(guid)
            elif guid in old_hand and not rebind_survivors:
                return False
            else:
                replaced.append(guid)
        grave = list(predicted.zone('grave'))
        older_discards = set(self.native.zone('grave'))
        for cid in missing.elements():
            matches = [g for g in deck if refs[g].card_id == cid]
            if matches:
                if not equivalent_copies(predicted, matches, refs):
                    return False
                guid = matches[0]
                deck.remove(guid)
            else:
                if held_draw and not same_form and self.exam.get('produce') not in HIF_MODES:
                    return False
                matches = [guid for guid in grave if guid in older_discards and refs[guid].card_id == cid]
                if not matches:
                    matches = [guid for guid in extra_discards if guid in grave and refs[guid].card_id == cid]
                if not equivalent_copies(predicted, matches, refs):
                    return False
                guid = matches[0]
                if shortfall or held_draw:
                    # Only an older discard can reappear. Return any simulated
                    # draw to the deck and leave the just-played card spent.
                    grave.remove(guid)
                else:
                    grave[grave.index(guid)] = replaced.pop()
            kept.append(guid)
        rebind_hand(predicted, kept)
        predicted.set_zone('deck', deck + replaced)
        predicted.set_zone('grave', grave)
        return True
