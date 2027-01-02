"""One native exam. Trials answer game rules only. They never propose or dispatch input."""

import json
from dataclasses import field, dataclass

from agent.production.paths import MASTER_REVISION, REFERENCE_REVISION

from .zones import NativeCardZones, instance_keys, apply_known_prefix
from ..exam_loop import ExamResult
from ..idol_road_runtime import ATTRIBUTES, TowerFrame
from ..high_score.contracts import CardRef, ActionKind, GameAction, DecisionKind

# The same upstream revision was used before and after GKH corrected the
# cost of UsePool and the number of cards moved by Shortage. Change this only
# when a saved intent could settle differently under the local rules.
NATIVE_RULES_REVISION = 1


def rule_source_revision(saved):
    """Old records identify the rule source by the application it came with."""
    return saved.get('rule_source_revision', saved.get('hiro'))


def require_position_rules(saved):
    if rule_source_revision(saved) != REFERENCE_REVISION:
        raise ValueError('idol_road_saved_rules_changed')
    if saved.get('pending') is not None and (
            saved.get('master') != MASTER_REVISION
            or type(saved.get('native_revision')) is not int or saved['native_revision'] != NATIVE_RULES_REVISION):
        raise ValueError('idol_road_saved_rules_changed: 未结动作与当前主表或本地结算规则不匹配，已保留原回执。')


def ordered_drink_slots(slots):
    """Physical bottle order, independent of how the request enumerated its rows."""
    ordered = {}
    for slot, cid in slots:
        if (type(slot) is not int or not 0 <= slot < 4 or slot in ordered
                or not isinstance(cid, str) or not cid):
            raise ValueError('idol_road_native_drink_slots_unbound')
        ordered[slot] = cid
    return tuple(sorted(ordered.items()))


def native_drink_ids(forms, slots):
    """One official wire ID per occupied slot. Keep identical bottles separate."""
    wires = [forms.get(cid) for _, cid in ordered_drink_slots(slots)]
    if any(not wire for wire in wires):
        raise ValueError('idol_road_native_drink_slots_unbound')
    return wires


@dataclass(frozen=True)
class NativeChoice:
    effect: str
    effect_type: int
    destination: int
    minimum: int
    maximum: int
    cards: tuple[CardRef, ...]
    source_zones: tuple[str | None, ...]
    # Preserve the actual forms on the pending Rust menu, including temporary
    # upgrades. A local artwork ID alone cannot supply Hiro's ranking input.
    forms: tuple[tuple[str, int], ...] = ()
    # Artwork does not encode custom branches, cost changes or growth.
    instance_keys: dict[str, tuple] = field(default_factory=dict, repr=False, hash=False)


@dataclass(frozen=True)
class ChoiceReceipt:
    effect: str
    slots: tuple[tuple[int, str], ...]
    frame_id: str
    job_id: int
    owner: str | None = None


@dataclass(frozen=True)
class CreationReceipt:
    snapshot_id: str
    action: GameAction
    job_id: int
    previous: TowerFrame
    confirm_frame_id: str


@dataclass
class ObservedMoveDeck:
    snapshot: str
    action: GameAction
    effect: str | None
    native: object
    new_forms: dict[str, str]
    physical_slots: dict[int, str]


class NativeRuleSession(NativeCardZones):
    """Only a matching host receipt may replace the committed Rust position."""

    tracker = None
    from_checkpoint = False
    result: ExamResult | None = None
    move_deck: ObservedMoveDeck | None = None
    moved_to_hand: frozenset[str] = frozenset()
    moved_to_top: tuple[str, ...] = ()
    random_insertion = False

    def __init__(self, rules, native, observed_types, *, exam):
        self.rules, self.native, self.exam = rules, native, exam
        self.unread_formation_cards = 0
        self.observed_types = observed_types
        self.candidate = None
        self.actions = {}
        self.visible_stance = None
        self.visible_status_slots = ()
        self.choice_receipts = []
        self.recovered_item_uses = {}
        self.creation_receipt = None
        self.creation_preflight = set()

    def committed_position(self, request):
        from ..high_score.hif_mcts_cache import public_request

        if (self.result is not None or self.candidate is not None or request.decision_kind is not DecisionKind.LIVE
                or self.choice_receipts or self.creation_receipt is not None or self.move_deck is not None
                or self.native.pending_choice() is not None):
            return None
        position = dict(rule_source_revision=REFERENCE_REVISION, master=MASTER_REVISION,
                        native_revision=NATIVE_RULES_REVISION,
                        native=self.native.export_json(), public=public_request(request),
                        card_slots=request.card_slots, observed_types=list(self.observed_types),
                        unknown_deck=self.unread_formation_cards)
        if lifecycle := getattr(self, 'strategy_session', None):
            position['strategy'] = lifecycle.checkpoint()
        return position

    def record_choice(self, choice, receipt):
        instances = {card.instance_id: card.card_id for card in choice.cards}
        slots, selected = zip(*receipt.slots) if receipt.slots else ((), ())
        if (receipt.effect != choice.effect or not receipt.frame_id or type(receipt.job_id) is not int or receipt.job_id <= 0
                or any(old.job_id == receipt.job_id and old.owner == receipt.owner for old in self.choice_receipts)
                or len(set(slots)) != len(slots) or any(type(slot) is not int or slot < 0 for slot in slots)
                or len(set(selected)) != len(selected) or any(guid not in instances for guid in selected)
                or (not self.choice_receipts and self.move_deck and self.move_deck.effect == choice.effect
                    and any(self.move_deck.physical_slots.get(slot) != instances[guid] for slot, guid in receipt.slots))
                or not choice.minimum <= len(selected) <= choice.maximum):
            raise ValueError('idol_road_native_invalid_choice_receipt')
        self.choice_receipts.append(receipt)
        if self.tracker is not None:
            self.tracker.notice('choice', choice, receipt)
        if choice.effect_type == 9 and choice.destination == 1:
            self.moved_to_hand |= frozenset(selected)
        if choice.effect_type == 9 and choice.destination == 2:
            self.moved_to_top = tuple(selected)
        if choice.effect_type == 9 and choice.destination == 4 and selected:
            self.random_insertion = True
            self.moved_to_top = ()
        if lifecycle := getattr(self, 'strategy_session', None):
            lifecycle.accepted_choice(choice, receipt, len(self.choice_receipts))

    def pending_choice(self, before, action):
        trial = self._fork(before, action, None)
        return trial if isinstance(trial, NativeChoice) else None

    def _drink_bindings(self, request):
        slots = ordered_drink_slots(request.drink_slots)
        native = getattr(self.native, 'drinks', None)
        if native is None or list(native) != native_drink_ids(self.rules.drink_forms, slots):
            raise ValueError('idol_road_native_drink_slots_unbound')
        return slots

    def legal_actions(self, request, frame):
        """Bind Rust indices to this hand and actual (possibly sparse) bottle slots."""
        self.actions = {}
        self.visible_stance = None
        self.visible_status_slots = ()
        if self.result is not None:
            return ()
        drinks = self._drink_bindings(request)
        if drinks != ordered_drink_slots(frame.drinks):
            raise ValueError('idol_road_native_drink_slots_unbound')
        bound = {}
        by_instance = dict(request.card_slots)
        visible = {ref.instance_id: ref.card_id for ref in request.state.deck.hand}
        order = self.native.zone('hand')
        if (len(order) != len(by_instance) or set(order) != by_instance.keys()
                or len(by_instance) != len(request.card_slots)
                or len(set(by_instance.values())) != len(by_instance)):
            raise ValueError('idol_road_native_hand_slots_unbound')
        for token in self.native.legal_actions():
            token = tuple(token)
            if token == ('end',):
                if frame.end_available:
                    bound[token] = GameAction(ActionKind.END_TURN)
                continue
            if len(token) != 2 or type(token[1]) is not int or token[1] < 0:
                raise ValueError('idol_road_native_action_unbound')
            kind, index = token
            if kind == 'play' and index < len(order):
                instance = order[index]
                slot = by_instance[instance]
                if (type(slot) is int and 0 <= slot < len(frame.hand) and slot in frame.playable
                        and visible.get(instance) == frame.hand[slot]):
                    bound[token] = GameAction(ActionKind.PLAY_CARD, instance, source_slot=slot)
            elif kind == 'drink' and index < len(drinks):
                slot, cid = drinks[index]
                if frame.available_drinks is None or any(type(i) is int and i == slot for i in frame.available_drinks):
                    bound[token] = GameAction(ActionKind.USE_DRINK, drink_id=cid, source_slot=slot)
            else:
                raise ValueError('idol_road_native_action_unbound')
        self.actions = bound
        self._bound_snapshot = request.snapshot_id
        self.visible_stance = getattr(frame, 'stance', None)
        if getattr(frame, 'frame_id', None) == request.snapshot_id:
            self.visible_status_slots = getattr(frame, 'status_slots', ())
        return tuple(bound.values())

    def _bound_token(self, before, action):
        matches = [token for token, bound in self.actions.items() if bound == action]
        if (len(matches) != 1 or self._bound_snapshot != before.snapshot_id
                or action.source_slot is not None and type(action.source_slot) is not int):
            raise ValueError('idol_road_native_action_unbound')
        if action.kind is ActionKind.USE_DRINK:
            bound = self._drink_bindings(before)
            index = matches[0][1]
            if index >= len(bound) or bound[index] != (action.source_slot, action.drink_id):
                raise ValueError('idol_road_native_drink_slots_unbound')
        return matches[0]

    def trial(self, before, action, frame=None, *, observed_draws=False, extra_action=False, observed_turn_end=False,
              source=None, prepare_turn_draw=None):
        """Replay one bound action with its existing receipts on a private engine copy.

        A pending menu is an observation request, never a partially committed state.
        Re-enter from the committed source after each new answer. In particular the
        native JSON format omits the engine's in-flight choice queue.
        """
        if source is None:
            move = self.move_deck
            source = move.native if move and (move.snapshot, move.action) == (before.snapshot_id, action) else self.native
        rx = source.clone()
        if extra_action:
            rx.remaining_actions += 1
        rx.begin_live_choices([(receipt.effect, [guid for _, guid in receipt.slots])
                               for receipt in self.choice_receipts])

        def pending():
            choice = rx.pending_choice()
            if choice is None:
                return None
            *rule, candidates = choice
            previous = {card.instance_id: card for card in before.state.deck.all_cards}
            cards = tuple(self._card_ref(guid, wire, up, previous) for guid, wire, up, _ in candidates)
            return NativeChoice(*rule, cards, tuple(zone for _, _, _, zone in candidates),
                                tuple((wire, grade) for _, wire, grade, _ in candidates),
                                instance_keys(rx, cards, self.rules.master))

        if observed_draws:
            self._observed_draw_prefix(rx, before, frame, played=action.card_instance_id if action else None)
        apply_known_prefix(rx, before.state.deck)
        if action is None:
            rx.end_observed_turn()
        else:
            token = self._bound_token(before, action)
            if action.kind is ActionKind.USE_DRINK and rx.drinks != self.native.drinks:
                raise ValueError('idol_road_native_drink_slots_unbound')
            rx.step(token)
        if (menu := pending()) is not None:
            return menu
        if observed_turn_end:
            rx.end_observed_turn()
            if (menu := pending()) is not None:
                return menu
        if frame is not None:
            state = json.loads(rx.export_json())
            if state['pending_start']:
                if prepare_turn_draw is not None:
                    prepared = prepare_turn_draw(rx, state)
                    if prepared is None:
                        return None
                    if prepared is not rx:
                        # Native import does not preserve unanswered prompts.
                        # All prior answers must have been consumed before switching.
                        rx.finish_live_choices()
                        rx = prepared
                        rx.begin_live_choices([])
                if observed_draws:
                    self._observed_draw_prefix(rx, before, frame)
                types = rx.turn_types
                index = rx.current_turn
                attribute = ATTRIBUTES.index(frame.attribute) + 1
                types += [types[-1]] * max(0, index + 1 - len(types))
                types[index] = attribute
                rx.turn_types = types
                if observed_draws:
                    self._order_reshuffle(rx, before, frame)
        rx.advance()
        if (menu := pending()) is not None:
            return menu
        rx.finish_live_choices()
        if rx.unimplemented > self.native.unimplemented:
            raise ValueError('idol_road_native_effect_not_implemented')
        return rx

    # Kept for existing observers and their diagnostic hooks.
    _fork = trial

    def reobserve(self, observed):
        if (self.candidate is None or self.candidate[1] is not None or self.candidate[2].request != observed
                or self.choice_receipts or self.creation_receipt is not None or self.move_deck is not None
                or getattr(self, 'confirmed_drink', None) is not None):
            raise ValueError('idol_road_native_observation_mismatch')
        self.native = self.candidate[3]
        self.unread_formation_cards = self.candidate[4]
        self.actions = {}
        self.visible_stance = None
        self.visible_status_slots = ()
        self.candidate = None

    def observe_transition(self, before, action, step):
        if action is None or self.candidate is None or self.candidate[:3] != (before, action, step):
            raise ValueError('idol_road_native_receipt_mismatch')
        self.native = self.candidate[3]
        self.unread_formation_cards = self.candidate[4]
        self.recovered_item_uses = self.candidate[5] or {}
        self.rules.items.extend((wire, wire) for wire in self.recovered_item_uses)
        self._clear_action()

    def _clear_action(self):
        self.actions = {}
        self.visible_stance = None
        self.visible_status_slots = ()
        self.confirmed_drink = None
        self.creation_receipt = None
        self.creation_preflight = set()
        self.candidate = None
        self.choice_receipts = []
        self.move_deck = None
        self.moved_to_hand = frozenset()
        self.moved_to_top = ()
        self.random_insertion = False

    def observe_result(self, before, action, result):
        """Ranking is an authoritative receipt even if the modeled final score differs."""
        receipt = ExamResult(**result)
        try:
            fork = self._fork(before, action, None)
        except (RuntimeError, ValueError):
            return receipt, None
        finally:
            self.result = receipt
            self._clear_action()
        if isinstance(fork, NativeChoice) or not fork.ended:
            return receipt, None
        modeled = fork.score
        fork.score = receipt.score
        self.native = fork
        return receipt, modeled
