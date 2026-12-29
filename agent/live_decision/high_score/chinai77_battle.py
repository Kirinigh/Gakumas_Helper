"""One observed HIF action at a time. Only the host owns the battle and its receipts."""
from __future__ import annotations

import os
import sys
import json
import time
import queue
import weakref
import threading
import subprocess
from pathlib import Path
from collections import Counter, defaultdict

from agent.route.chinai77_policy import IDOL
from agent.route.chinai77_state_master import customizations
from agent.live_decision.live_core.rules import native_drink_ids, ordered_drink_slots
from agent.live_decision.live_core.chinai import ChinaiExamPlan
from agent.live_decision.live_core.policies import bind_native_token

from .contracts import ActionKind, GameAction, DecisionKind, DeckKnowledge
from .chinai77_opening import opening_frame, shared_top_token

_ATTRIBUTES = ('vocal', 'dance', 'visual')
_ZONES = ('hand', 'deck', 'grave', 'lost', 'hold')
_STEPS = {'AUDITION_MID1', 'AUDITION_MID2', 'AUDITION_FINAL'}


class _Unavailable(ValueError):
    """A local, non-sensitive reason suitable for the host's execution log."""


def _check(condition, reason):
    if not condition:
        raise _Unavailable(reason)


def _read_replies(stream, replies):
    try:
        for line in stream:
            replies.put(line)
    except (OSError, ValueError):
        pass
    finally:
        replies.put(None)


def _stop(process):
    try:
        process.stdin.close()
    except OSError:
        pass
    try:
        process.wait(timeout=0.7)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    finally:
        process.stdout.close()


class _Worker:
    """Keep only the parsed master and native library warm for this exam."""

    def __init__(self, root, python):
        _check(root is not None and Path(root).is_absolute(), 'solver_path_unavailable')
        root = Path(root).resolve(strict=True)
        worker = Path(__file__).resolve().with_name('chinai77_battle_worker.py')
        executable = Path(python or sys.executable)
        _check(executable.is_absolute() and executable.is_file(), 'python_path_unavailable')
        env = {k: os.environ[k] for k in ('SystemRoot', 'WINDIR') if k in os.environ}
        command = [str(executable), '-I', '-B', '-S', '-X', 'utf8', '-u', str(worker), str(root)]
        self.replies = queue.SimpleQueue()
        self.process = subprocess.Popen(command, cwd=worker.parent, env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.close = weakref.finalize(self, _stop, self.process)
        threading.Thread(target=_read_replies, args=(self.process.stdout, self.replies), daemon=True).start()
        try:
            self._receive()
        except Exception:
            self.close()
            raise

    def _receive(self, timeout=8):
        try:
            line = self.replies.get(timeout=timeout)
        except queue.Empty as exc:
            raise _Unavailable('search_timeout') from exc
        _check(line is not None, 'worker_stopped')
        reply = json.loads(line)
        _check(isinstance(reply, dict) and reply.get('rules') == 77, 'worker_protocol')
        if 'reason' in reply:
            raise _Unavailable(reply['reason'])
        return reply

    def _request(self, payload):
        self.process.stdin.write(json.dumps(payload, allow_nan=False).encode('ascii') + b'\n')
        self.process.stdin.flush()
        return self._receive(60 if 'planning' in payload else 8)

    def search(self, observation):
        return self._request(observation)

    def select_cards(self, menu):
        return self._request({'select': menu})

    def exam_bonuses(self, brief):
        return tuple(self._request({'briefing': brief})['permil'])


def _bind_tokens(session, request, legal):
    """Use the existing per-frame native token → host instance and physical slot bijection."""
    state = request.state
    hand = session.native.zone('hand')
    slots = dict(request.card_slots)
    _check(hand == [ref.instance_id for ref in state.deck.hand] and set(hand) == set(slots)
           and len(slots) == len(hand), 'unbound_hand')
    expected = {('play', i): GameAction(ActionKind.PLAY_CARD, guid, source_slot=slots[guid])
                for i, guid in enumerate(hand)}
    # Rust numbers every occupied physical slot, including unavailable bottles.
    expected.update({('drink', i): GameAction(ActionKind.USE_DRINK, drink_id=cid, source_slot=slot)
                     for i, (slot, cid) in enumerate(ordered_drink_slots(request.drink_slots))})
    expected[('end',)] = GameAction(ActionKind.END_TURN)
    bound = {key: action for key, action in session.actions.items() if action in legal}
    _check(bound and len(bound) == len(legal) and set(bound.values()) == set(legal)
           and all(expected.get(key) == action for key, action in bound.items()), 'unbound_legal_action')
    return bound


def _proposal(session, bound, token):
    try:
        token = bind_native_token(token, bound)
    except ValueError as error:
        raise _Unavailable('proposal_not_visible') from error
    _check(session.actions.get(token) == bound[token], 'proposal_not_visible')
    return bound[token]


def _zone_cards(raw, rules, zone):
    def form(row):
        return rules.uiobs.card_spec(row, lambda cid, grade: rules.master.card(cid, grade).get('produceCardCustomizeIds') or ())

    cards = [(raw['cards'][i], form(raw['cards'][i])) for i in raw['zones'].get(zone, [])]
    if zone != 'hand':
        cards.sort(key=lambda pair: rules.uiobs._sort_key(pair[1]))
    return cards


def _extra(origin):
    return dict(tmp=origin['tmp_upgrade'], supports=origin['support_upgrades'], moved=origin['move_used_in_turn'])


def _deck_key(card):
    return json.dumps(card, sort_keys=True)


def _card_details(raw, observation, rules):
    """Keep permanent, temporary, support and customized copies distinct even after a shuffle."""
    for zone in _ZONES:
        cards = _zone_cards(raw, rules, zone)
        for (origin, spec), public in zip(cards, observation[zone], strict=True):
            _check(spec == {k: v for k, v in public.items() if k != 'p'}, 'unbound_card_form')
            _check(not origin['stamina_specify'] and not origin['affect_grow'], 'unsupported_card_modifier')
            if not origin.get('custom_override'):
                _check(sum(origin.get('customize_counts') or ()) == sum(n for _, n in spec.get('c', ())),
                       'customization_unresolved')
            public.update(_extra(origin))


def _numbered_cards(session):
    """Rebuild Rule 77's one-based public import numbers, also after a committed-position restore."""
    native = session.move_deck.native if session.move_deck is not None else session.native
    raw = json.loads(native.export_json())
    numbered = {}
    position = {}
    for zone in _ZONES:
        entries = [(origin['guid'], dict(spec, **_extra(origin)))
                   for origin, spec in _zone_cards(raw, session.rules, zone)]
        if zone != 'hand':
            # As in _position, the draw pile is sorted again after adding modifiers.
            # Break exact ties by local instance identity, never by the hidden draw order.
            key = _deck_key if zone == 'deck' else session.rules.uiobs._sort_key
            entries.sort(key=lambda pair: (key(pair[1]), pair[0]))
        position[zone] = [card for _, card in entries]
        for guid, card in entries:
            numbered[guid] = len(numbered) + 1, card
    _bind_customizations(position, getattr(session.rules, 'chinai77_deck', ()))
    return numbered


def _confirmed_customizations(confirmed):
    groups = defaultdict(list)
    explicit = True
    for row in confirmed:
        if row.get('deleted'):
            continue
        branches = row.get('customize', row.get('customizes', row.get('cz', [])))
        try:
            signature = tuple(sorted(map(tuple, customizations(branches))))
        except (TypeError, ValueError) as error:
            raise _Unavailable('customization_unresolved') from error
        _check(not row.get('customized') or signature, 'customization_unresolved')
        _check(row.get('customized') is not False or not signature, 'customization_conflict')
        explicit &= any(key in row for key in ('customize', 'customizes', 'cz')) or row.get('customized') is False
        key = row.get('card_id', row.get('id')), row.get('upgrade', row.get('up', row.get('upgrade_count')))
        _check(not signature or (isinstance(key[0], str) and type(key[1]) is int), 'customization_unresolved')
        groups[key].append(signature)
    return groups, explicit


def _bind_customizations(observation, confirmed):
    """Join by visible form only. Hiro's deck index is not a physical hand instance."""
    copies = defaultdict(list)
    for zone in _ZONES:
        for card in observation.get(zone, ()):
            base = card['u'] - card['tmp'] - len(card['supports'])
            copies[card['id'], base].append(card)
    native = sum(bool(c.get('c')) for group in copies.values() for c in group)
    if not confirmed:
        return 'native_only' if native else 'unverified', native
    groups, explicit = _confirmed_customizations(confirmed)
    for key, signatures in groups.items():
        cards = copies.get(key, ())
        existing = [tuple(sorted(map(tuple, c.get('c', [])))) for c in cards]
        if any(existing):
            _check(Counter(existing) == Counter(signatures), 'customization_conflict')
        elif any(signatures):
            # Never guess which identical art in-hand has a different enhancement.
            _check(len(cards) == len(signatures) and len(set(signatures)) == 1, 'customization_ambiguous')
            for card in cards:
                card['c'] = [list(pair) for pair in signatures[0]]
            native += len(cards)
    complete = (explicit and groups.keys() == copies.keys()
                and all(len(group) == len(copies[k]) for k, group in groups.items()))
    return 'confirmed' if complete else 'partial', native


def _observed_customizations(raw, groups, slots, badge):
    """Resolve copies from the visible hand and the *bag* left in the draw pile."""
    cards = raw['cards']
    zones = {cards[i]['guid']: zone for zone in _ZONES for i in raw['zones'][zone]}
    _check({guid for guid, zone in zones.items() if zone == 'hand'} == slots.keys(), 'unbound_hand')
    by_form = defaultdict(list)
    for card in cards:
        by_form[card['card_id'], card['base_upgrade']].append(card)
    opening = (raw['current_turn'] == 1 and not raw['exam_card_play_count']
               and set(zones.values()) <= {'deck', 'hand'}
               and {k: len(v) for k, v in groups.items()} == {k: len(v) for k, v in by_form.items()})
    edits = {}
    for form, signatures in groups.items():
        if not any(signatures):
            continue
        copies = by_form[form]
        current = {c['guid']: tuple(sorted(map(tuple, c['custom_override'] or ()))) for c in copies}
        if Counter(current.values()) != Counter(signatures):
            _check(opening and not any(current.values()) and not any(c['customize_counts'] for c in copies),
                   'customization_conflict')
        elif len(set(signatures)) == 1:
            continue
        remaining = Counter(signatures)
        # A discarded, removed or held copy already has an actual history.
        for guid, signature in current.items():
            if zones[guid] not in ('deck', 'hand'):
                remaining[signature] -= 1
        remaining = +remaining
        assignment = {}
        hand = sorted(current.keys() & slots.keys(), key=slots.get)
        marks = {g: badge(slots[g]) for g in hand} if len(remaining) > 1 else {}
        for guid in sorted(hand, key=lambda g: marks.get(g) is None):
            marked = marks.get(guid)
            matches = [s for s in remaining if marked is None or bool(s) is marked]
            _check(len(matches) == 1, 'customization_ambiguous')
            signature, = matches
            assignment[guid] = signature
            remaining[signature] -= 1
            remaining = +remaining
        # Keep the simulator's existing binding when possible. Both lists
        # are independent of hidden pile order and of Hiro's inventory order.
        pile = sorted(g for g in current if zones[g] == 'deck')
        for guid in pile:
            if remaining[current[guid]]:
                assignment[guid] = current[guid]
                remaining[current[guid]] -= 1
        unbound = [g for g in pile if g not in assignment]
        assignment.update(zip(unbound, sorted(remaining.elements()), strict=True))
        edits.update({g: s for g, s in assignment.items() if s != current[g]})
    return edits


def sync_observed_customizations(session, request, badge):
    """Correct the native legal set and policy together, before committing a new action."""
    session.chinai77_binding_error = None
    confirmed = getattr(session.rules, 'chinai77_deck', ())
    if (not confirmed or request.state.deck.knowledge != DeckKnowledge.KNOWN_COMPOSITION
            or session.candidate is not None or session.move_deck is not None or session.choice_receipts):
        return ()
    try:
        groups, explicit = _confirmed_customizations(confirmed)
        if not explicit or not any(len(set(group)) > 1 for group in groups.values()):
            return ()
        source = session.native
        raw = json.loads(source.export_json())
        if raw['playing'] is not None or raw['ended'] or raw['pending_start']:
            return ()
        edits = _observed_customizations(raw, groups, dict(request.card_slots), badge)
        if not edits:
            return ()
        from gakumas_exam.native import master_path

        for card in raw['cards']:
            if card['guid'] in edits:
                card['custom_override'] = edits[card['guid']] or None
        session.native = type(source)(master_path(session.rules.master), json.dumps(raw))
        return tuple(sorted(edits))
    except _Unavailable as error:
        # Report through the same strict/ordinary policy path as other missing evidence.
        session.chinai77_binding_error = str(error)
        return ()


def prepare_opening_deck(rules, deck):
    """Give Hiro the same per-copy overrides as the decision observation, before setup."""
    if not rules.chinai77_deck:
        return
    cards = [dict(id=card.card_id, u=card.base_upgrade, tmp=0, supports=[],
                  c=[[row['id'], row['count']] for row in card.custom_override or ()]) for card in deck]
    try:
        _bind_customizations({'deck': cards}, rules.chinai77_deck)
    except _Unavailable:
        # Never move an ambiguous customization to a different copy.
        # The policy records the specific cause on its first observation.
        return
    for card, result in zip(deck, cards, strict=True):
        if result['c'] and not card.custom_override:
            card.custom_override = [dict(id=cid, count=level) for cid, level in result['c']]


def _position(session, request, bound, exam_provider=None):
    """Export only the current public projection, never the Rust random state or ordered draw pile."""
    state = request.state
    _check(session.observation_version == 2, 'public_observation_version')
    observation = session._observation(tuple(bound))
    exam, num = observation['exam'], observation['num']
    expected_idol = IDOL if exam_provider is None else exam_provider.idol
    _check(observation['v'] == 'uiobs.v2' and exam['idol'] == expected_idol
           and (exam_provider is not None or exam['plan'] == 2)
           and exam['produce'] in ('produce-007', 'produce-008') and exam['step'] in _STEPS,
           'unsupported_exam')
    _check((exam['turn'], exam['limit'], num['score'], num['stamina'], num['max_stamina'], num['block'])
           == (state.turn, state.turn + state.turns_remaining - 1, state.score, state.stamina, state.max_stamina, state.genki),
           'inconsistent_resources')
    _check(observation['drinks'] == native_drink_ids(getattr(session.rules, 'drink_forms', {}), request.drink_slots),
           'unbound_drink')
    _check(state.turn_attributes and len(state.turn_attributes) == state.turns_remaining
           and exam['types'][state.turn - 1] == _ATTRIBUTES.index(state.turn_attributes[0]) + 1, 'unknown_turn_type')
    # Use the host's public schedule forecast, including any actually observed turn corrections.
    exam['types'] = exam['types'][:state.turn - 1] + [_ATTRIBUTES.index(attr) + 1 for attr in state.turn_attributes]
    _check(tuple(session.multipliers) == tuple(exam['permil']) and len(exam['permil']) == 3
           and all(type(value) is int and value > 0 for value in exam['permil']), 'unknown_score_bonus')
    native = session.native
    for name, cards in zip(_ZONES, (state.deck.hand, state.deck.draw_pile, state.deck.discard,
                                    state.deck.removed, state.deck.held), strict=True):
        _check(set(native.zone(name)) == {card.instance_id for card in cards}
               and len(observation[name]) == len(cards), 'inconsistent_zones')
    raw = json.loads(native.export_json())
    _check(not raw['ended'] and raw['playing'] is None and not raw['pending_start'], 'pending_effect')
    _card_details(raw, observation, session.rules)
    observation['deck'].sort(key=_deck_key)
    observation['exam_plays'] = raw['exam_card_play_count']
    observation['generated'] = raw['status']['create_count']
    observation['counters'] = {name: raw['counters'][name] for name in
                               ('totalConsumeStamina', 'blockConsumptionSumCount', 'currentTurnTotalAddParameter')}
    # UIObs alone loses whether a buff was granted this turn, the item use count
    # within this turn, and counters for triggered effects.
    effects = raw['status']['effects']
    if exam_provider is not None:
        ui = session.rules.uiobs
        key = 'currentTurnTotalConsumeStamina'
        if key in raw['counters']:
            observation['counters'][key] = raw['counters'][key]
        # Preserve the lifetime of each visible layer, including an extra play
        # granted this turn. The single UIObs playable count loses that split.
        observation['layer_passing'] = [bool(row['passing']) for row in effects
                                        if row['cls'] in ui.LAYER_KIND and
                                        (not row.get('limited') or ui._turns(row) > 0)]
        observation['playable_base'] = raw['remaining_actions']
        observation['playable_add_passing'] = any(row.get('passing') for row in effects
                                                  if row['cls'] == 'PlayableValueAddStatusEffect' and row.get('value'))
    observation['passing'] = {row['cls']: row['passing'] for row in effects if row['cls'] in
                              ('ParameterBuffStatusEffect', 'ParameterBuffMultiplePerTurnStatusEffect')}
    observation['triggers'] = []
    for row in effects:
        trigger = row.get('trig')
        ui = session.rules.uiobs
        _check(trigger or row['cls'] in ui.VALUE_KIND or row['cls'] in ui.TURN_AMOUNT_KIND
               or row['cls'] in ui.FLAG_KIND or row['cls'] in ui.LAYER_KIND or row['cls'] in (
                   'ParameterBuffStatusEffect', 'SearchPlayCardStaminaConsumptionChangeStatusEffect',
                   'PlayCountBuffStatusEffect', 'PlayableValueAddStatusEffect'), 'unsupported_status')
        if not trigger or not trigger['limit_count'] or trigger['trigger']['phaseTypes'] in ([21], [42]):
            continue
        observation['triggers'].append({
            'id': trigger['enchant_id'], 'passing': row['passing'], 'turn': row['turn'] if row['limited'] else -1,
            'limit': trigger['limit_count'], 'per_turn': trigger['limit_in_turn'],
            'left': trigger['limit_in_turn_remain'], 'phases': trigger['phase_count'],
            'after_seen': trigger.get('after_seen_count'),
            'trigger': trigger['trigger']['id'], 'effects': [effect['id'] for effect in trigger['effects']],
        })
    return observation


def score_parts91(parts, before, after, current_turn_gain):
    """Split one observed score delta at a turn boundary, never guess across missing turns."""
    if (not before.turn_attributes or before.turn_attributes[0] not in _ATTRIBUTES
            or type(before.score) is not int or type(after.score) is not int or after.score < before.score):
        return None
    old = _ATTRIBUTES.index(before.turn_attributes[0])
    if parts is None and (before.turn == 1 or before.score == 0):
        parts = [0, 0, 0]
        parts[old] = before.score
    if (not isinstance(parts, list) or len(parts) != 3 or any(type(n) is not int or n < 0 for n in parts)
            or sum(parts) != before.score):
        return None
    updated = parts.copy()
    delta = after.score - before.score
    if after.turn == before.turn:
        updated[old] += delta
    elif after.turn == before.turn + 1 and after.turn_attributes and after.turn_attributes[0] in _ATTRIBUTES:
        new = _ATTRIBUTES.index(after.turn_attributes[0])
        if old == new or delta == 0:
            updated[old] += delta
        elif type(current_turn_gain) is int and 0 <= current_turn_gain <= delta:
            updated[old] += delta - current_turn_gain
            updated[new] += current_turn_gain
        else:
            return None
    else:
        return None
    return updated


class Chinai77Battle:
    """Proposal only. DecisionBox retains the ordinary NativeTowerSession as its rules owner."""

    def __init__(self, session, solver_root, *, python_executable=None, report=None, opening=None, strict=False,
                 hybrid=False, progress=None, persist=None, resources=None, screen_percent=None, exam_provider=None,
                 support_cards=None, worker_factory=None):
        _check(exam_provider is None or (opening is None and not hybrid), 'mixed_exam_profiles')
        self.exam_provider = exam_provider
        self.support_cards = support_cards
        self.session = session
        self.root = solver_root
        self.python = python_executable
        self.report = report
        self.opening = opening
        self.plan = ChinaiExamPlan.for_actor(opening, hybrid=hybrid, strict=strict or exam_provider is not None)
        self.v3 = self.plan.engine == 'v3'
        self.screen_percent = screen_percent
        self.strict = self.plan.strict
        self.hybrid = self.plan.engine == 'hybrid'
        self.progress = progress if progress is not None else {}
        self.resources = resources
        self.persist = persist
        self.choice_source = None
        self.restored_vinegar = None
        self._worker_factory = worker_factory
        self._worker = None
        self._stopped = False
        self.last_report = None

    def close(self):
        self._stopped = True
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def on_final_score(self, score):
        self.progress.pop('retrieval', None)
        self.progress.update(finished=True, displayed_score=score)
        if self.persist:
            self.persist()
        self.close()

    def committed(self, before, action, after):
        # DecisionBox calls this only after the rules accepted the actual
        # transition, including any separate target receipts. Proposals,
        # rejected taps and reobservations never advance the opening.
        self.plan.committed(self.progress, pending_choice=after.pending_choice)
        parts = self.progress.get('parts', [0, 0, 0])
        if self.exam_provider is not None:
            # The rules commit the accepted native snapshot before this callback.
            gain = None
            if after.turn != before.turn and not after.terminal:
                native = self.session.native
                if native.current_turn == after.turn and native.score == after.score:
                    gain = json.loads(native.export_json())['counters'].get('currentTurnTotalAddParameter')
            self.progress['parts'] = score_parts91(self.progress.get('parts'), before, after, gain)
        elif (parts and sum(parts) == before.score and before.turn_attributes
                and before.turn_attributes[0] in _ATTRIBUTES and after.score >= before.score):
            parts[_ATTRIBUTES.index(before.turn_attributes[0])] += after.score - before.score
            self.progress['parts'] = parts
        else:
            self.progress.pop('parts', None)
        self.progress['settled'] = dict(turn=before.turn, kind=action.kind.value, slot=action.source_slot,
                                        instance=action.card_instance_id, drink=action.drink_id,
                                        next_turn=after.turn, score=after.score)
        if self.persist:
            self.persist()

    def discard_unsubmitted(self, request, action):
        self.reobserve(request)

    def reobserve(self, request):
        if self.progress.pop('retrieval', None) is not None and self.persist:
            self.persist()

    def dispatched(self, record):
        """Count confirmed sends once per saved intent, even across pending-record rewrites."""
        pending = record['pending']
        primary = next((t for t in pending['taps'] if t.get('job') and t['phase'] in
                        ('primary', 'card-confirm', 'drink-use')), None)
        if not primary and pending.get('confirmed'):
            primary = dict(run=pending['run'], job=pending['confirmed'])
        if not primary:
            return
        receipt = [record['run'], record['frame_id'], primary['run'], primary['job']]
        progress = self.progress
        if progress.get('last_dispatch') != receipt:
            progress['last_dispatch'] = receipt
            progress['dispatched'] = progress.get('dispatched', 0) + 1
            progress['receipts_on_dispatch'] = 0
        elif progress.get('receipts_on_dispatch', 0) >= len(pending.get('choices', ())):
            return
        count = len(pending.get('choices', ()))
        progress['choice_receipts'] = progress.get('choice_receipts', 0) + count - progress['receipts_on_dispatch']
        progress['receipts_on_dispatch'] = count
        if self.persist:
            self.persist()

    def restored_dispatch(self, record, request):
        self.dispatched(record)
        saved = self.progress.get('retrieval')
        receipt = getattr(self.session, 'confirmed_drink', None)
        if ((self.v3 or self.exam_provider is not None) and saved and receipt and receipt[0] == request.snapshot_id
                and saved.get('snapshot') == record['frame_id'] and saved['slot'] == receipt[1].source_slot
                and saved['drink'] == receipt[1].drink_id):
            # The verified checkpoint namespaces its original frame by run on restore.
            self.restored_vinegar = saved['snapshot'], request.snapshot_id

    @staticmethod
    def _visible_key(card):
        return (card['id'], card['u'], tuple(sorted(map(tuple, card.get('c', ())))), tuple(sorted(card.get('g', ()))))

    def _retrieval_targets(self, menu, numbered, forms):
        ranked = self.progress.get('retrieval')
        if not ranked:
            return None
        if ranked.get('drink') is not None:
            receipt = getattr(self.session, 'confirmed_drink', None)
            confirmed = (receipt and receipt[1].drink_id == ranked['drink']
                         and receipt[1].source_slot == ranked['slot'])
            if self.exam_provider is not None:
                snapshot = ranked.get('snapshot')
                _check(confirmed and snapshot
                       and (receipt[0] == snapshot or self.restored_vinegar == (snapshot, receipt[0])),
                       'unconfirmed_drink')
            if not confirmed:
                return None
        elif not ranked.get('instance') or not any(
                a.card_instance_id == ranked['instance'] and a.source_slot == ranked['slot']
                for a in self.session.actions.values()):
            return None
        choices = list(zip(menu.cards, menu.source_zones, strict=True))

        def find(option, selected):
            return next((ref.instance_id for ref, zone in choices
                         if zone and zone.lower() == option['zone'] and ref.instance_id not in selected
                         and len(forms[ref.card_id]) == 1
                         and self._visible_key(numbered[ref.instance_id][1]) == self._visible_key(option['card'])), None)

        if self.v3:
            _check(ranked.get('drink') is not None and receipt[0]
                   and (receipt[0] == ranked['snapshot'] or self.restored_vinegar == (ranked['snapshot'], receipt[0]))
                   and menu.maximum == 1 and menu.effect_type == 9 and menu.destination == 1, 'unconfirmed_vinegar')
            prompt = dict(action=ranked['action'], deck=[], grave=[])
            for ref, zone in choices:
                zone = (zone or '').lower()
                _check(zone in ('deck', 'grave') and len(forms[ref.card_id]) == 1, 'unbound_vinegar_target')
                card = numbered[ref.instance_id][1]
                prompt[zone].append({k: v for k, v in card.items() if k in ('id', 'u', 'p', 'c', 'g')})
            for zone in ('deck', 'grave'):
                prompt[zone].sort(key=lambda card: json.dumps(card, sort_keys=True))
            reply = self.opening.exam(ranked['frame'], self.screen_percent, prompt)
            _check(reply['rates']['status'] == 'matched', 'unchecked_rates')
            self.progress['retrieval_estimate'] = reply['targets'][0].get('estimate')
            instance = find(reply['targets'][0], ())
            _check(instance is not None, 'unbound_vinegar_target')
            self.choice_source = 'opening_v3_retrieval'
            return (instance,)
        if 'targets' not in ranked:
            if menu.maximum == 1:
                for option in ranked['choices']:
                    if (instance := find(option, ())) is not None:
                        self.choice_source = 'opening_v2_retrieval'
                        return (instance,)
            return None
        index = len(self.session.choice_receipts)
        if index >= len(ranked['targets']):
            return None
        row = ranked['targets'][index]
        if menu.effect != row['effect'] or not menu.minimum <= len(row['cards']) <= menu.maximum:
            return None
        selected = []
        for target in row['cards']:
            instance = find(target, selected)
            if instance is None:
                return None
            selected.append(instance)
        self.choice_source = 'gkms91_search_target' if self.exam_provider is not None else 'gkms77_search_target'
        return tuple(selected)

    def needs_vinegar(self):
        if not self.v3:
            return False
        confirmed = getattr(self.session, 'confirmed_drink', None)
        return bool(self.progress.get('retrieval') or (
            confirmed and self.session.rules.drink_forms.get(confirmed[1].drink_id) == 'pdrink_01-3-012'))

    def _solver(self):
        if self.exam_provider is not None:
            return self.exam_provider
        if self._worker is None:
            self._worker = (self._worker_factory or _Worker)(self.root, self.python)
        return self._worker

    def select_cards(self, menu):
        """Resolve a separate target prompt, not an alternative to a failed primary action."""
        _check((self.strict or self.hybrid or self.progress.get('retrieval')) and not self._stopped,
               'inactive_choice_policy')
        numbered = _numbered_cards(self.session)
        candidates = {}
        forms = defaultdict(set)
        for ref in menu.cards:
            _check(ref.instance_id in numbered, 'unbound_choice_instance')
            number, card = numbered[ref.instance_id]
            _check(ref.card_id in self.session.rules.cards.get((card['id'], card['u']), ()), 'choice_form_changed')
            forms[ref.card_id].add(_deck_key(card))
            candidates[number] = ref, card
        _check(len(candidates) == len(menu.cards), 'duplicate_choice_instance')
        if (targets := self._retrieval_targets(menu, numbered, forms)) is not None:
            return targets
        _check(not self.needs_vinegar(), 'unconfirmed_vinegar')
        self.choice_source = 'greedy_select_policy'
        # Keep instance IDs local. The worker gets a bag of public candidates,
        # not the Rust zone order or the physical slots.
        reply = self._solver().select_cards(dict(
            effect=menu.effect, minimum=menu.minimum, maximum=menu.maximum,
            cards=[dict(candidates[n][1], number=n) for n in sorted(candidates)]))
        numbers = reply['numbers']
        _check(reply['rule'] == 'greedy_select_policy' and numbers and all(type(n) is int and n in candidates for n in numbers)
               and menu.minimum <= len(numbers) <= menu.maximum and len(set(numbers)) == len(numbers),
               'invalid_choice_response')
        selected = [candidates[n][0] for n in numbers]
        _check(all(len(forms[ref.card_id]) == 1 for ref in selected), 'choice_form_ambiguous')
        return tuple(ref.instance_id for ref in selected)

    def _try_opening(self, observation, bound, info):
        if info['scope'] != 'known_composition':
            info['opening'] = 'unknown_deck'
            return None
        try:
            frame = opening_frame(observation, self.session.native.limit_turn)
            if self.v3:
                info.update(rates='unchecked', handoff='no_verified_unique_state_or_replay',
                            permil=list(frame['exam']['permil']))
                _check(self.screen_percent is not None, 'unchecked_rates')
                info['rates'] = 'hold'
                try:
                    reply = self.opening.exam(frame, self.screen_percent)
                except ValueError as error:
                    raise _Unavailable(str(error)[:160]) from error
                info['rates'] = reply['rates']['status']
                _check(info['rates'] == 'matched', 'unchecked_rates')
                token = reply['action']
                action = _proposal(self.session, bound, token)
                if token[0] == 'drink' and frame['drinks'][token[1]] == 'pdrink_01-3-012':
                    self.progress['retrieval'] = dict(drink=action.drink_id, slot=action.source_slot,
                                                      snapshot=info['snapshot'], frame=frame, action=token)
                    info['estimate'] = reply.get('on_prompt', {}).get('estimate')
                    if self.persist:
                        self.persist()
                info.update(source='opening_v3', reason='public_policy', opening='selected',
                            model_phase='combination' if frame['exam']['turn'] <= 3 else 'late_policy')
                return action
            if self.hybrid and shared_top_token(self.opening, frame):
                info['opening'] = 'shared_action_embedding'
                return None
            token = tuple(self.opening.choose(frame))
            action = _proposal(self.session, bound, token)
            if token[0] == 'drink' and frame['drinks'][token[1]] == 'pdrink_01-3-012':
                choices = self.opening.retrieval(frame, token)
                if not isinstance(choices, list):
                    choices = []
                self.progress['retrieval'] = dict(drink=action.drink_id, slot=action.source_slot, choices=choices)
                info['retrieval_candidates'] = len(choices)
                if self.persist:
                    self.persist()
        except _Unavailable as error:
            info['opening'] = str(error)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError, RuntimeError):
            info['opening'] = 'invalid_public_frame_or_model'
        else:
            info.update(source='opening_v2', reason='public_policy', opening='selected')
            return action
        return None

    def _search(self, observation, bound, info):
        if 'exam' in observation:
            observation['planning'] = dict(resources=self.resources, parts=self.progress.get('parts'),
                                           used=self.progress.get('used', 0))
        reply = self._solver().search(observation)
        proposal = _proposal(self.session, bound, reply['action'])
        worlds, expansions = reply['worlds'], reply['expansions']
        if 'evaluation' in reply:
            info['evaluation'] = reply['evaluation']
            self.progress['used'] = self.progress.get('used', 0) + reply['evaluation'].get('extra_expansions', 0)
        package_drink = self.exam_provider is not None and proposal.kind is ActionKind.USE_DRINK
        if reply.get('targets') or package_drink:
            self.progress['retrieval'] = dict(drink=proposal.drink_id, slot=proposal.source_slot,
                                               instance=proposal.card_instance_id, targets=reply.get('targets', []))
            if package_drink:
                self.progress['retrieval']['snapshot'] = info['snapshot']
            if self.persist:
                self.persist()
        info.update(source='gkms91' if self.exam_provider is not None else 'gkms77',
                    reason='search', worlds=worlds, expansions=expansions)
        return proposal

    def choose(self, request, legal):
        started = time.perf_counter()
        session = self.session
        scope = ('known_composition' if session.unread_formation_cards == 0
                 and request.state.deck.knowledge == DeckKnowledge.KNOWN_COMPOSITION else 'visible_only')
        engine = 'solver91' if self.exam_provider is not None else self.plan.engine
        info = dict(event='chinai77_battle', source='host', engine=engine, scope=scope, turn=request.state.turn,
                    customization='unverified')
        action = None
        try:
            request.validate()
            _check(not self._stopped and request.decision_kind == DecisionKind.LIVE
                   and not request.state.terminal and not request.state.pending_choice and not session.choice_receipts
                   and session.candidate is None and session.move_deck is None, 'pending_or_closed')
            _check(request.capabilities.all_ready and request.state.deck.knowledge in
                   (DeckKnowledge.KNOWN_COMPOSITION, DeckKnowledge.UNKNOWN)
                   and not request.state.deck.known_top_count, 'unsupported_knowledge')
            if error := getattr(session, 'chinai77_binding_error', None):
                raise _Unavailable(error)
            bound = _bind_tokens(session, request, legal)
            if self.exam_provider is not None:
                _check(scope == 'known_composition', 'unknown_deck')
                observation = _position(session, request, bound, self.exam_provider)
                _check(self.support_cards is not None, 'missing_support_roster')
                observation['support_cards'] = self.support_cards
                # A display-only grade correction cannot identify which
                # support fired. Do not invent a current-turn reroll.
                observation['turn_used_supports'] = None
                info['rates'] = 'unchecked'
                _check(self.screen_percent is not None, 'unchecked_rates')
                _check(list(self.screen_percent) == [value // 10 for value in observation['exam']['permil']],
                       'screen_rate_mismatch')
                info['rates'] = 'matched'
            else:
                observation = _position(session, request, bound)
            confirmed = getattr(getattr(session, 'rules', None), 'chinai77_deck', None)
            info['customization'], info['customized_cards'] = _bind_customizations(observation, confirmed)
            if self.v3 or self.exam_provider is not None:
                info['snapshot'] = request.snapshot_id
            action = self.plan.propose(self.progress, turn=request.state.turn, plays=observation.get('exam_plays'),
                                       opening=lambda: self._try_opening(observation, bound, info),
                                       search=lambda: self._search(observation, bound, info))
            if action is None:
                raise _Unavailable(info['opening'])
        except _Unavailable as error:
            info.update(reason=str(error))
            if info['reason'].startswith('customization_'):
                info.update(customization='unresolved')
            if info['reason'] in {'search_timeout', 'worker_stopped', 'worker_protocol', 'runtime_unavailable'}:
                self.close()
        except (OSError, subprocess.SubprocessError):
            self.close()
            info.update(reason='worker_unavailable')
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError):
            info.update(reason='invalid_position')
        if self.strict and action is None:
            info['source'] = 'blocked'
        info.update(elapsed_ms=round(1000 * (time.perf_counter() - started), 2))
        self.last_report = info
        if self.report is not None:
            self.report(info.copy())
        if action is not None:
            return action
        if self.strict:
            from agent.route.chinai77_strict import ChinaiAcceptanceError

            raise ChinaiAcceptanceError(f"ChinAI {info['engine']} T{info['turn']}: {info['reason']}")
        return session.choose(request, legal)
