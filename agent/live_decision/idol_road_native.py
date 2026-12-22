"""Hiro's battle simulator behind the Maa receipt and UINet decision interfaces."""

import json
from pathlib import Path
from functools import lru_cache
from itertools import product
from collections import Counter, defaultdict
from dataclasses import replace, dataclass
from collections.abc import Mapping

from agent.utils.runtime_paths import resolve_runtime_path

from .exam_loop import ExamResult
from .drink_icons import EVENT_GREEN_JUICE_ID
from .hiro_runtime import HIRO_REVISION, hiro_module
from .idol_road_battle import _wire_card
from .idol_road_runtime import _READY, ATTRIBUTES, TowerFrame, _turn_fields, _observed_fields, bind_tower_slots
from .high_score.contracts import CardRef, PlanType, ActionKind, BattleStep, DeckBelief, GameAction, DecisionKind, DeckKnowledge
from .high_score.tower_gnrpa import _deck_entry, load_native_tower
from .high_score.gkms_master_forms import PLAN_CODES, drink_id
from .high_score.gkms_continuous_policy import verify_model_output


@dataclass(frozen=True)
class LessonDrawInventory:
    copies: Counter
    families: Counter
    customizations: Mapping
    hand: tuple = ()
    played: tuple | None = None
    block_restriction: int | None = None
    zones: Mapping | None = None
    future_gimmick: tuple[int, Mapping] | None = None
    verified_offhand_forms: frozenset[tuple[str, str, int]] = frozenset()
    confirmed_permanent_copies: Counter | None = None


@lru_cache(maxsize=3)
def _green_juice_pool(plan):
    from gakumas_exam.carddefs import MasterAdapter

    _, upstream = load_native_tower()
    effect, = MasterAdapter(upstream.master().cat).drink('pdrink_00-3-005')['effects']
    return _plan_pool(effect, plan)


def _plan_pool(effect, plan):
    if effect['op'] != 'create_hand_pool':
        raise ValueError('Unexpected hand creation rule')
    plans = {'ProducePlanType_Common', f'ProducePlanType_Plan{PLAN_CODES[plan.value] - 1}'}
    return {candidate['definition_id'] for candidate in effect['candidates'] if candidate['plan'] in plans}


@lru_cache(maxsize=3)
def tower_creation_pools(plan):
    # The pinned Rust cards_at does not materialize RandomPool. Use Hiro's
    # master adapter for the exact search shape and plan, never to pick a card.
    from gakumas_exam.carddefs import MasterAdapter

    master = load_native_tower()[1].master()
    adapter = MasterAdapter(master.cat)
    searches = {row['id'] for row in master.rows('ProduceCardSearch')
                if row['cardPositionType'] == 'ProduceCardPositionType_RandomPool'}
    effects = {row['id']: row for row in master.rows('ProduceExamEffect')
               if row['effectType'] == 'ProduceExamEffectType_ExamCardCreateSearch'
               and row['produceCardSearchId'] in searches}
    pools = {}
    for card in master.rows('ProduceCard'):
        matching = [play for play in card['playEffects'] if play['produceExamEffectId'] in effects]
        if not matching:
            continue
        if len(matching) != 1 or matching[0]['produceExamTriggerId'] or matching[0]['isOncePlayEffect']:
            raise ValueError('idol_road_native_creation_not_supported')
        effect, = adapter.create_hand_pool(effects[matching[0]['produceExamEffectId']])
        pools[card['id'], card['upgradeCount']] = _plan_pool(effect, plan)
    return pools


def native_v2(uiobs, snapshot, exam, legal, *, customize_ids=None):
    """Use Hiro's native encoder for the shared fields and preserve V2 rule records."""
    observation = uiobs.from_engine(snapshot, exam, legal, customize_ids=customize_ids)
    observation['v'] = 'uiobs.v2'
    observation.update(timers=[], costs=[], pcount=[])
    enchants = []
    for status in snapshot['status']['effects']:
        trig = status.get('trig')
        if trig:
            trigger = trig['trigger']
            phases = trigger['phaseTypes']
            if phases in ([21], [42]):
                target, = trigger['phaseValues']
                remaining = target - trig['turn_count']
                if remaining >= 0:
                    observation['timers'].extend([remaining, effect['id'], int(phases == [42])]
                                                 for effect in trig['effects'])
            else:
                enchants.extend(uiobs.enchants({'status': {'effects': [status]}}))
        cls = status['cls']
        if cls == 'SearchPlayCardStaminaConsumptionChangeStatusEffect':
            extra = status['extra']
            observation['costs'].append([extra.get('_searchId') or None, status['value'], extra['_count']])
        elif cls == 'PlayCountBuffStatusEffect':
            extra = status['extra']
            observation['pcount'].append([extra['_searchId'], status['value'], extra['_count'], uiobs._turns(status)])
    observation['ench'] = enchants
    return observation


class TowerCardCatalog:
    """Map screen IDs to official cards without creating a simulation session."""

    def __init__(self, kernel):
        self.cards = {}
        for cid, card in kernel.cards.items():
            try:
                form = _wire_card(kernel, cid, card.name.endswith('+'), native=True)
            except ValueError:
                continue
            self.cards.setdefault(form, []).append(cid)


class NativeTowerRules(TowerCardCatalog):
    """Prepare a fixed native master and a fresh scenario without assuming an unseen hand."""

    def __init__(self, kernel, stage, *, items):
        rust, tables = load_native_tower()
        if not hasattr(rust.Exam, 'begin_live_choices'):
            raise ValueError('idol_road_native_choice_runtime_missing')
        from hiro.bench_bridge import uiobs
        from gakumas_exam.setup import new_exam
        from gakumas_exam.native import to_native
        from hiro.search.loadout import parse_deck_entry
        from hiro.search.exam_env import _master

        self.master = _master()
        self.uiobs = uiobs
        self.new_exam = new_exam
        self.start_enchants = None
        self.prepare_opening_deck = None
        self.opening_hand_bases = {}
        self.to_native = to_native
        self.parse_deck_entry = parse_deck_entry
        self.stage = stage
        self.kernel = kernel
        super().__init__(kernel)
        official_items = tuple(tables.master().rows('ProduceItem'))
        official_ids = {row['id'] for row in official_items}
        self.items = []
        for key, name in items.items():
            if key in official_ids or name in official_ids:
                self.items.append((key, key if key in official_ids else name))
                continue
            candidates = {row['id'] for row in official_items if row['name'] == name
                          and not row['id'].startswith('pitem_tower_')}
            if len(candidates) != 1:
                raise ValueError(f'idol_road_native_memory_item_unmapped:{key}:{name}')
            self.items.append((key, candidates.pop()))
        self.drink_forms = {cid: form for cid, definition in kernel.drinks.items()
                            if (form := drink_id(definition, native=True)) is not None}
        by_asset = defaultdict(list)
        for row in tables.master().rows('ProduceDrink'):
            by_asset[row['assetId']].append(row['id'])
            if row['id'] == EVENT_GREEN_JUICE_ID:
                self.drink_forms[EVENT_GREEN_JUICE_ID] = EVENT_GREEN_JUICE_ID
        # The visible bottle and Rust share Hiro's asset ID, including drinks whose
        # effects the Python rules cannot compile. Leave effect evaluation to Rust.
        manifest = Path('hif_drink_icons/manifest.json')
        icon_pack = resolve_runtime_path(Path('assets/data') / manifest, Path('data') / manifest)
        if icon_pack.is_file():
            for local, filename in json.loads(icon_pack.read_bytes())['source_files'].items():
                matches = by_asset.get(Path(filename).stem, ())
                if len(matches) == 1:
                    self.drink_forms[local] = matches[0]

    def _opening_customization(self, identifier, upgrade, evidence):
        error = 'idol_road_native_opening_customization_unverified'
        if not isinstance(evidence, Mapping) or not evidence:
            raise ValueError(error)
        card = self.master.get('ProduceCard', identifier, upgrade)
        if card is None:
            raise ValueError(error)
        allowed = card['produceCardCustomizeIds']
        if any(cid not in allowed or type(count) is not int or count < 1
               for cid, count in evidence.items()) or sum(evidence.values()) > card['maxCustomizeCount']:
            raise ValueError(error)
        # Match the branch order and exact level used by the native card row.
        customization = {cid: evidence[cid] for cid in allowed if cid in evidence}
        for cid, count in customization.items():
            row = self.master.customize(cid, count)
            if row is None or not row['produceCardGrowEffectIds'] or any(
                self.master.get('ProduceCardGrowEffect', gid) is None for gid in row['produceCardGrowEffectIds']
            ):
                raise ValueError(error)
        return customization

    def open(self, opening, loadout, model, observed_types, *, item_uses, statuses=(), status_slots=()):
        from gakumas_exam.cards import ExamCard

        opening.validate()
        initial = opening.state
        customizations = getattr(loadout, 'opening_customizations', None)
        if customizations is None:
            customizations = {}
        error = 'idol_road_native_opening_customization_unverified'
        if (not isinstance(customizations, Mapping) or customizations
                and initial.deck.knowledge not in (DeckKnowledge.KNOWN_COMPOSITION, DeckKnowledge.KNOWN_ORDER)):
            raise ValueError(error)
        if any(not isinstance(form, tuple) or len(form) != 2 or not isinstance(form[0], str)
               or type(form[1]) is not int or form[1] < 0 for form in customizations):
            raise ValueError(error)
        bound = set()
        deck = []
        slots = dict(opening.card_slots)
        hand_upgrades = {}
        for ref in initial.deck.all_cards:
            identifier, up, custom = self.parse_deck_entry(_deck_entry(ref, self.kernel, native=True))
            form = identifier, up
            if form in customizations:
                if form in bound:
                    raise ValueError(error)
                attested = self._opening_customization(*form, customizations[form])
                if custom and custom != attested:
                    raise ValueError(error)
                custom = attested
                bound.add(form)
            base = self.opening_hand_bases.get(slots.get(ref.instance_id))
            if base is not None:
                if base[0] != identifier or base[1] >= up:
                    raise ValueError('opening support upgrade does not match the hand slot')
                hand_upgrades[ref.instance_id], up = up, base[1]
            card = ExamCard(self.master, identifier, up, guid=ref.instance_id)
            card.custom_override = [{'id': cid, 'count': count} for cid, count in custom.items()] or None
            deck.append(card)
        if bound != customizations.keys():
            raise ValueError(error)
        if self.prepare_opening_deck is not None and initial.deck.knowledge == DeckKnowledge.KNOWN_COMPOSITION:
            self.prepare_opening_deck(self, deck)
        attributes = [ATTRIBUTES.index(attr) + 1 for attr in initial.turn_attributes]
        exam = self.new_exam(None, self.master, 0, deck=deck, max_stamina=initial.max_stamina,
            stamina=initial.max_stamina, plan_type=PLAN_CODES[opening.plan_type.value],
            turn_types=attributes, bonus_permil=dict(enumerate(loadout.overview.multiplier_permils, 1)),
            items=[wire for _, wire in self.items], start_enchants=self.start_enchants,
            gimmicks=[self.stage.identity] if self.stage else (),
            drinks=[self.drink_forms[cid] for cid in initial.drinks], exam_type=getattr(loadout, 'exam_type', 1))
        for local_id, wire_id in self.items:
            scheduled = [effect for effect in exam.status.effects
                         if getattr(effect, 'source', {}).get('item') == wire_id]
            uses = item_uses[local_id]
            if uses is not None and len(scheduled) == 1 and scheduled[0].limit_count >= 0:
                scheduled[0].limit_count = uses
        native = self.to_native(exam)
        native.advance()
        # Replace only the simulated opening deal. The inventory and its physical instances
        # came from formation, and the unseen suffix is still only a composition.
        hand = [card.instance_id for card in initial.deck.hand]
        pool = native.zone('hand') + native.zone('deck')
        for guid in hand:
            pool.remove(guid)
        native.set_zone('hand', hand)
        native.set_zone('deck', pool)
        # Hiro sim.track._order_hand uses set_card_upgrade for the observed
        # total. The native engine clears the support bonus on leaving hand.
        for guid, total in hand_upgrades.items():
            native.set_card_upgrade(guid, total)
        _read_resources(native, initial.score, initial.stamina, initial.genki, dict(statuses), status_slots=status_slots)
        return NativeTowerSession(self, native, model, loadout, observed_types)

    def restore(self, raw, frame, loadout, model, observed_types):
        from gakumas_exam.native import master_path

        from .high_score.hif_mcts_cache import request_from_public

        if raw['hiro'] != HIRO_REVISION:
            raise ValueError('idol_road_saved_rules_changed')
        request = request_from_public(raw['public'], self.kernel)
        state = request.state
        if (request.decision_kind is not DecisionKind.LIVE or state.terminal
                or (state.turns_remaining, state.stamina, state.genki, state.score) !=
                (frame.turns, frame.stamina, frame.genki, frame.score)
                or request.drink_slots != frame.drinks):
            raise ValueError('idol_road_saved_position_does_not_match_hud')
        slots = bind_tower_slots(state.deck.hand, frame.hand)
        if tuple(tuple(row) for row in raw['card_slots']) != slots:
            raise ValueError('idol_road_saved_hand_does_not_match_hud')
        rust, _ = load_native_tower()
        native = rust.Exam(master_path(self.master), raw['native'])
        if (native.ended or native.remain_turn != frame.turns or native.current_turn != state.turn
                or (native.stamina, native.block, native.score) != (frame.stamina, frame.genki, frame.score)
                or native.zone('hand') != [guid for guid, _ in slots]
                or native.drinks != [self.drink_forms[cid] for _, cid in frame.drinks]):
            raise ValueError('idol_road_saved_native_position_invalid')
        request = replace(request, snapshot_id=frame.frame_id, card_slots=slots, capabilities=_READY)
        request.validate()
        observed_types.extend(raw['observed_types'])
        return request, NativeTowerSession(self, native, model, loadout, observed_types)


_OBSERVED_STATUS = {
    'concentration': ('LessonBuffStatusEffect', False),
    'good_condition_turns': ('ParameterBuffStatusEffect', True),
    'full_power': ('FullPowerPointStatusEffect', False),
}
_REVIEW_MULTIPLIER = 'ReviewMultipleStatusEffect'
_PRIMARY_NATIVE_KINDS = frozenset(('lesson_buff', 'aggressive', 'review', 'parameter_buff', 'full_power_point'))
_DRAW_ENTHUSIASM = 'ProduceExamEffectType_ExamGimmickEnthusiastic'
_DRAW_ENTHUSIASM_ADDITIVE = 'ProduceExamEffectType_ExamEnthusiasticAdditive'


def _hiro_effect_kinds():
    mapping = hiro_module('bench_bridge.screen').EFFECT_KIND
    # The packed status icon is the stage effect. The engine maps it to the
    # same 熱意 class that Hiro exports as enthusiastic.
    return mapping | {'ProduceExamEffectType_ExamGimmickEnthusiastic':
                      mapping['ProduceExamEffectType_ExamEnthusiastic']}


def _read_status_slots(rx, slots, effects):
    mapping = _hiro_effect_kinds()
    uiobs = hiro_module('bench_bridge.uiobs')
    kinds = uiobs.VALUE_KIND | uiobs.TURN_AMOUNT_KIND | uiobs.FLAG_KIND | uiobs.LAYER_KIND
    visible = [(row, mapping[row.effect_type]) for row in slots if row.effect_type in mapping]
    counts = Counter(kind for _, (kind, _) in visible)
    active_kinds = {kinds.get(entry['cls']) for entry in effects}
    for row, (kind, how) in visible:
        if row.faint or counts[kind] != 1 or kind in _PRIMARY_NATIVE_KINDS:
            continue
        matched = [entry for entry in effects if kinds.get(entry['cls']) == kind and not entry.get('trig')]
        if len(matched) != 1:
            continue  # The panel can aggregate several native effects into one slot.
        if row.alternatives:
            icons = hiro_module('vision.status')._icon_index()[0]
            alternatives = {mapping.get(icons.get(key, {}).get('type'), (None, None))[0]
                            for key in row.alternatives}
            if active_kinds.intersection(alternatives - {kind, None}):
                continue
        active, = matched
        value = row.value
        if value is not None and ((how == 'pct' and row.unit == '%') or
                                  (how == 'value' and row.unit in (None, '回'))):
            native_value = value * 10 if how == 'pct' else value
            if active['value'] != native_value:
                rx.override_status(active['cls'], False, native_value)
                if native_value == 0:
                    continue
        duration = row.turns
        if duration is None and how in ('flag', 'turns') and row.unit in ('ターン', 'turns'):
            duration = value
        if duration is not None and active.get('limited') and uiobs._turns(active) != duration:
            native_turn = duration - (0 if active.get('passing') else 1)
            if native_turn > 0 or duration == 0:
                rx.override_status(active['cls'], True, native_turn if duration else 0)


def _read_resources(rx, score, stamina, genki, statuses, effects=None, *, status_slots=()):
    rx.score, rx.stamina, rx.block = score, stamina, genki
    if 'good_impression_turns' in statuses and rx.review != statuses['good_impression_turns']:
        rx.review = statuses['good_impression_turns']
    if 'motivation' in statuses and rx.aggressive != statuses['motivation']:
        rx.aggressive = statuses['motivation']
    for field, (rule, by_turn) in _OBSERVED_STATUS.items():
        if field in statuses:
            rx.override_status(rule, by_turn, statuses[field])
    if 'review_score_percent' in statuses:
        if effects is None:
            effects = json.loads(rx.export_json())['status']['effects']
        layers = [entry for entry in effects if entry['cls'] == _REVIEW_MULTIPLIER]
        # The HUD exposes the sum, not the expiry of each layer. Keep the
        # existing duration and source only when the value has one owner.
        if len(layers) == 1:
            observed = statuses['review_score_percent'] * 10
            if layers[0]['value'] != observed:
                rx.override_status(_REVIEW_MULTIPLIER, False, observed)
    if status_slots:
        if effects is None:
            effects = json.loads(rx.export_json())['status']['effects']
        _read_status_slots(rx, status_slots, effects)


def _native_observed_statuses(rx, effects):
    return {'good_impression_turns': rx.review, 'motivation': rx.aggressive,
            'concentration': rx.lesson_buff,
            'good_condition_turns': next((entry['turn'] for entry in effects
                if entry['cls'] == 'ParameterBuffStatusEffect'), 0),
            'full_power': next((entry['value'] for entry in effects
                if entry['cls'] == 'FullPowerPointStatusEffect'), 0)}


def _native_item_triggers(status):
    return {row['uid']: trigger for row in status['effects'] if (trigger := row.get('trig'))
            and trigger.get('source', {}).get('item') and trigger['limit_count'] >= 0}


def _visible_status_readouts(slots, kinds):
    rows = [(row, kinds[row.effect_type]) for row in slots if row.effect_type in kinds]
    counts = Counter(kind for _, (kind, _) in rows)
    readouts = {}
    for row, (kind, how) in rows:
        if kind in _PRIMARY_NATIVE_KINDS or counts[kind] != 1 or row.faint or row.alternatives:
            continue
        if row.value is not None and how == 'pct' and row.unit == '%':
            readouts[kind, 'value'] = row.value / 100
        elif row.value is not None and how == 'value' and row.unit in (None, '回'):
            readouts[kind, 'value'] = row.value
        duration = row.turns
        if duration is None and how == 'flag' and row.unit in ('ターン', 'turns'):
            duration = row.value
        if duration is not None:
            readouts[kind, 'turns'] = duration
    return readouts


def _native_status_readouts(uiobs, snapshot):
    rows = uiobs.statuses(snapshot)
    counts = Counter(kind for kind, _, _ in rows)
    return {(kind, field): amount for kind, value, turns in rows if counts[kind] == 1
            for field, amount in (('value', value), ('turns', turns)) if amount >= 0}


@dataclass(frozen=True)
class NativeChoice:
    effect: str
    effect_type: int
    destination: int
    minimum: int
    maximum: int
    cards: tuple[CardRef, ...]
    source_zones: tuple[str | None, ...]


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
    effect: str
    native: object
    new_forms: dict[str, str]
    physical_slots: dict[int, str]


class NativeTowerSession:
    """Only a matching host receipt may replace the committed Rust position."""

    move_deck: ObservedMoveDeck | None = None
    moved_to_hand: frozenset[str] = frozenset()

    def __init__(self, rules, native, model, loadout, observed_types):
        self.rules, self.native, self.model = rules, native, model
        self.search = None
        self.observation_version = 2
        self.unread_formation_cards = 0
        self.multipliers = loadout.overview.multiplier_permils
        self.exam = {'produce': 'tower', 'step': None, 'plan': 0, 'crit': [0, 0, 0],
                     'idol': loadout.idol.idol_card_id}
        self.observed_types = observed_types
        self.candidate = None
        self.actions = {}
        self.choice_receipts = []
        self.recovered_item_uses = {}
        self.creation_receipt = None
        self.creation_preflight = set()

    def committed_position(self, request):
        from .high_score.hif_mcts_cache import public_request

        if (self.candidate is not None or request.decision_kind is not DecisionKind.LIVE
                or self.choice_receipts or self.creation_receipt is not None):
            return None
        return dict(hiro=HIRO_REVISION, native=self.native.export_json(), public=public_request(request),
                    card_slots=request.card_slots, observed_types=list(self.observed_types),
                    unknown_deck=self.unread_formation_cards)

    def record_choice(self, choice, receipt):
        instances = {card.instance_id: card.card_id for card in choice.cards}
        slots, selected = zip(*receipt.slots) if receipt.slots else ((), ())
        if (receipt.effect != choice.effect or not receipt.frame_id or receipt.job_id <= 0
                or any(old.job_id == receipt.job_id and old.owner == receipt.owner for old in self.choice_receipts)
                or len(set(slots)) != len(slots) or min(slots, default=0) < 0
                or len(set(selected)) != len(selected) or any(guid not in instances for guid in selected)
                or (self.move_deck and self.move_deck.effect == choice.effect
                    and any(self.move_deck.physical_slots.get(slot) != instances[guid] for slot, guid in receipt.slots))
                or not choice.minimum <= len(selected) <= choice.maximum):
            raise ValueError('idol_road_native_invalid_choice_receipt')
        self.choice_receipts.append(receipt)
        if choice.effect_type == 9 and choice.destination == 1:
            self.moved_to_hand |= frozenset(selected)

    def pending_choice(self, before, action):
        trial = self._fork(before, action, None)
        return trial if isinstance(trial, NativeChoice) else None

    def _observed_move_grades(self, before, action, cards_by_slot):
        """Reconcile an observed grade difference without allocating or moving cards."""
        menu = self.pending_choice(before, action)
        if (menu is None or menu.effect_type != 9 or menu.destination != 1
                or len(menu.cards) != len(cards_by_slot)):
            return None
        visible = Counter(cards_by_slot.values())
        predicted = Counter(c.card_id for c in menu.cards)
        if visible == predicted:
            return None
        forms = {cid: key for key, ids in self.rules.cards.items() for cid in ids}
        if any(cid not in forms for cid in visible.keys() | predicted.keys()):
            return None
        # The game can show the same card twice, once permanently upgraded and
        # once with a randomly projected upgrade. Hiro's mutator cannot lower
        # the permanent copy. Only accept a uniquely reversible correction.
        native = self.native.clone()
        surplus = predicted - visible
        for cid in (visible - predicted).elements():
            wire, grade = forms[cid]
            candidates = []
            for card in menu.cards:
                guid = card.instance_id
                if not surplus[card.card_id] or forms[card.card_id][0] != wire:
                    continue
                trial = native.clone()
                if trial.set_card_upgrade(guid, grade) and trial.card_info(guid)[:2] == (wire, grade):
                    candidates.append((card.card_id, trial))
            if len(candidates) != 1:
                return None
            old, native = candidates[0]
            surplus[old] -= 1
        physical = {int(slot): cid for slot, cid in cards_by_slot.items()}
        self.move_deck = ObservedMoveDeck(before.snapshot_id, action, menu.effect, native, {}, physical)
        actual = self.pending_choice(before, action)
        if actual is None or actual.effect != menu.effect or Counter(c.card_id for c in actual.cards) != visible:
            self.move_deck = None
            return None
        return actual

    def bind_observed_move_cards(self, before, action, cards_by_slot):
        """Supply visible cards or grades before simulating an already consumed drink."""
        if (not cards_by_slot or self.choice_receipts
                or action.kind is not ActionKind.USE_DRINK
                or getattr(self, 'confirmed_drink', None) != (before.snapshot_id, action)):
            return self.pending_choice(before, action)
        if self.unread_formation_cards == 0:
            return self._observed_move_grades(before, action, cards_by_slot)
        master = self.rules.master
        drink = master.drink(self.rules.drink_forms[action.drink_id])
        effects = [master.effect(effect) for key in drink['produceDrinkEffectIds']
                   if (effect := master.drink_effect(key).get('produceExamEffectId'))]
        # Only a master-defined selection from the whole deck or deck/grave to hand
        # exposes these cards. Other menus may create a card or search a different zone.
        moves = [e for e in effects if e['effectType'] == 9 and e['movePositionType'] == 1
                 and e['pickRangeType'] == 1 and e['produceCardSearchId'] in
                 ('p_card_search-deck', 'p_card_search-deck_grave')]
        if len(moves) != 1:
            return self.pending_choice(before, action)
        effect, = moves
        native = self.native.clone()
        includes_grave = effect['produceCardSearchId'] == 'p_card_search-deck_grave'
        if includes_grave and (native.current_turn != 1 or native.exam_card_play_count or native.zone('grave')):
            # On a later mixed-source screen the art does not tell us which new
            # cards belong to the graveyard. Existing native instances remain usable.
            return self.pending_choice(before, action)
        refs = self._cards(native, before.state)
        deck = native.zone('deck')
        pool = deck + (native.zone('grave') if includes_grave else [])
        known = Counter(refs[guid].card_id for guid in pool)
        new_forms = {}
        # The panel shows the composition, not the draw order. Use canonical
        # form order and leave deck knowledge partial until other evidence fills it.
        for card_id in sorted(cards_by_slot.values()):
            if known[card_id]:
                known[card_id] -= 1
                continue
            card = self.rules.kernel.cards.get(card_id)
            if card is None:
                continue
            try:
                wire, grade = _wire_card(self.rules.kernel, card_id, card.name.endswith('+'), native=True)
            except ValueError:
                continue
            if card_id not in self.rules.cards.get((wire, grade), ()):
                continue
            guid = native.new_card(wire, grade)
            new_forms[guid] = card_id
            deck.append(guid)
        if not new_forms or (self.unread_formation_cards is not None and len(new_forms) > self.unread_formation_cards):
            return self.pending_choice(before, action)
        native.set_zone('deck', deck)
        physical = {int(slot): card_id for slot, card_id in cards_by_slot.items()}
        self.move_deck = ObservedMoveDeck(before.snapshot_id, action, effect['id'], native, new_forms, physical)
        menu = self.pending_choice(before, action)
        if menu is None or menu.effect != effect['id']:
            self.move_deck = None
            return self.pending_choice(before, action)
        return menu

    def overlapping_hand_forms(self, before, action, frame, *, confirmed_play=False):
        trial = self._fork(before, action, frame, observed_draws=frame.turns == before.state.turns_remaining)
        if (confirmed_play and action is not None and action.kind is ActionKind.PLAY_CARD
                and not isinstance(trial, NativeChoice) and frame.turns == before.state.turns_remaining
                and (trial.ended or trial.current_turn > self.native.current_turn)
                and self.exam.get('produce') == 'produce-008'):
            # Read covered titles against the same held-turn simulation as
            # observe_frame, not the different hand it projects for next turn.
            trial = self._fork(before, action, frame, observed_draws=True, extra_action=True)
        if isinstance(trial, NativeChoice) or trial.ended or trial.remain_turn != frame.turns:
            return Counter(), ()
        hand = trial.zone('hand')
        if len(hand) != len(frame.hand) and not (
                confirmed_play and action is not None and action.kind is ActionKind.PLAY_CARD
                and self.exam.get('produce') == 'produce-008' and trial.current_turn == self.native.current_turn
                and action.card_instance_id not in hand and len(hand) < len(frame.hand)):
            return Counter(), ()
        refs = self._cards(trial, before.state, frame.hand)
        older_discards = set(self.native.zone('grave'))
        forms = Counter(refs[guid].card_id for guid in (
            hand + trial.zone('deck') +
            [guid for guid in trial.zone('grave') if guid in older_discards]))
        survivors = ()
        if (confirmed_play and action is not None and action.kind is ActionKind.PLAY_CARD
                and trial.current_turn == self.native.current_turn and frame.turns == before.state.turns_remaining
                and action.card_instance_id not in hand):
            # Hiro aligns existing hand instances before looking in other piles.
            # A slot hint is valid only if the effect kept their original order
            # at the front of the hand and appended any new cards after them.
            retained = [card.instance_id for card in before.state.deck.hand if card.instance_id in hand]
            if hand[:len(retained)] == retained:
                survivors = tuple(refs[guid].card_id for guid in retained)
        return forms, survivors

    def idle_hand_forms(self, before, frame):
        if frame.turns == before.state.turns_remaining:
            deck = before.state.deck
            return Counter(card.card_id for card in (*deck.hand, *deck.draw_pile))
        if frame.turns == before.state.turns_remaining - 1:
            forms, _ = self.overlapping_hand_forms(before, None, frame)
            return forms
        return ()

    def drawable_card_counts(self):
        """Official card forms and multiplicities in visible or drawable zones."""
        drawable = {guid for zone in ('hand', 'deck', 'hold', 'grave') for guid in self.native.zone(zone)}
        return Counter((card_id, upgrade) for guid, card_id, upgrade, _ in self.native.cards_info() if guid in drawable)

    def drawable_card_forms(self):
        return {form for key in self.drawable_card_counts() for form in self.rules.cards.get(key, ())}

    def _observation(self, legal):
        uiobs = self.rules.uiobs

        def customize_ids(identifier, grade):
            return self.rules.master.card(identifier, grade).get('produceCardCustomizeIds') or ()

        snapshot = json.loads(self.native.export_json())
        if self.observation_version == 1:
            # Hiro now emits V2. Project its shared fields onto the V1 model schema.
            result = uiobs.from_engine(snapshot, self.exam, legal, customize_ids=customize_ids)
            result['v'] = 'uiobs.v1'
            result['exam']['idol'] = self.exam.get('idol')
            for field in ('timers', 'costs', 'pcount'):
                result.pop(field, None)
        else:
            result = native_v2(uiobs, snapshot, self.exam, legal, customize_ids=customize_ids)
        if self.exam.get('lesson'):
            result['exam'].update(types=[], permil=[0, 0, 0])
        elif self.exam['produce'] == 'tower':
            result['exam']['types'] = list(self.observed_types)
        return result

    def legal_actions(self, request, frame):
        self.actions = {}
        by_instance = dict(request.card_slots)
        order = self.native.zone('hand')
        for token in self.native.legal_actions():
            kind = token[0]
            if kind == 'play':
                instance = order[token[1]]
                slot = by_instance[instance]
                if slot in frame.playable:
                    self.actions[tuple(token)] = GameAction(ActionKind.PLAY_CARD, instance, source_slot=slot)
            elif kind == 'drink':
                slot, cid = request.drink_slots[token[1]]
                if frame.available_drinks is None or slot in frame.available_drinks:
                    self.actions[tuple(token)] = GameAction(ActionKind.USE_DRINK, drink_id=cid, source_slot=slot)
            elif kind == 'end' and frame.end_available:
                self.actions[('end',)] = GameAction(ActionKind.END_TURN)
        return tuple(self.actions.values())

    def choose(self, request, legal):
        tokens = tuple(token for token, action in self.actions.items() if action in legal)
        if len(tokens) == 1:
            return self.actions[tokens[0]]
        observation = self._observation(tokens)
        if self.search is not None:
            token = self.search(self.native, observation)
            if token not in tokens:
                raise ValueError('idol_road_native_search_action_not_visible')
            return self.actions[token]
        token = verify_model_output(self.model.decide(observation), observation)
        return self.actions[tuple(token)]

    def sync_item_uses(self, uses, *, status_slots=()):
        """Reconcile bound charges for items and uniquely identified card effects."""
        slots = [row for row in status_slots if row.kind == 'enchant' and row.card_id]
        if not uses and not slots:
            return {}
        from gakumas_exam.native import master_path

        visible = {wire: (key, uses[key]) for key, wire in self.rules.items if key in uses}
        state = json.loads(self.native.export_json())
        triggers = [entry['trig'] for entry in state['status']['effects'] if entry.get('trig')]
        changes = {}
        for wire, (key, observed) in visible.items():
            effects = [trigger for trigger in triggers if trigger.get('source', {}).get('item') == wire
                       and trigger['limit_count'] >= 0]
            if len(effects) != 1 or effects[0]['limit_count'] == observed:
                continue
            changes[key] = observed - effects[0]['limit_count']
            effects[0]['limit_count'] = observed
        observed_cards = Counter(row.card_id for row in slots)
        for row in slots:
            if observed_cards[row.card_id] != 1:
                continue
            matched = [entry for entry in state['status']['effects']
                       if ((entry.get('trig') or {}).get('source') or {}).get('card') == row.card_id]
            if len(matched) != 1:
                continue
            active, = matched
            trigger = active['trig']
            if row.unit == '回' and row.value is not None and trigger['limit_count'] >= 0:
                if trigger['limit_count'] != row.value:
                    changes[row.card_id] = row.value - trigger['limit_count']
                    trigger['limit_count'] = row.value
            duration = row.turns if row.turns is not None else row.value if row.unit == 'ターン' else None
            if duration is not None and active.get('limited'):
                remaining = self.rules.uiobs._turns(active)
                if duration != remaining:
                    changes[f'{row.card_id}:turns'] = duration - remaining
                    active['turn'] = duration - (0 if active.get('passing') else 1)
        if changes:
            self.native = type(self.native)(master_path(self.rules.master), json.dumps(state))
        return changes

    def _cards(self, rx, before, visible=()):
        previous = {card.instance_id: card for card in before.deck.all_cards}
        return {guid: self._card_ref(guid, identifier, up, previous, visible)
                for guid, identifier, up, _ in rx.cards_info()}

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

    def _observed_draw_prefix(self, rx, before, frame, *, played=None):
        refs = self._cards(rx, before.state, frame.hand)
        survivors = Counter(refs[guid].card_id for guid in rx.zone('hand') if guid != played)
        exact = survivors & Counter(frame.hand)
        # As in Hiro, keep the existing instance when its visible form changes.
        # Reserve exact survivors first, leaving only unmatched slots for draws.
        card_key = self._base_card_id if frame.turns == before.state.turns_remaining else lambda cid: cid
        families = Counter(card_key(cid) for cid in (survivors - exact).elements())
        needed = []
        for slot, cid in enumerate(frame.hand):
            family = card_key(cid)
            if exact[cid]:
                exact[cid] -= 1
            elif families[family]:
                families[family] -= 1
            else:
                needed.append((slot, cid))
        deck = rx.zone('deck')
        bound = {}
        for slot, cid in needed:
            if (selected := next((guid for guid in deck if refs[guid].card_id == cid), None)) is not None:
                deck.remove(selected)
                bound[slot] = selected
        for slot, cid in needed:
            if slot in bound:
                continue
            family = card_key(cid)
            candidates = [guid for guid in deck if card_key(refs[guid].card_id) == family]
            if len(candidates) == 1:
                selected, = candidates
                deck.remove(selected)
                bound[slot] = selected
        if bound:
            # This only constrains the trial draw. The actual effect must still
            # yield the observed forms before the same physical cards are committed.
            rx.set_zone('deck', [bound[slot] for slot in sorted(bound)] + deck)

    def _fork(self, before, action, frame, *, observed_draws=False, extra_action=False, observed_turn_end=False,
              source=None, prepare_turn_draw=None):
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
            return NativeChoice(*rule, cards, tuple(zone for _, _, _, zone in candidates))

        if observed_draws:
            self._observed_draw_prefix(rx, before, frame, played=action.card_instance_id if action else None)
        if action is None:
            rx.end_observed_turn()
        else:
            token, = [token for token, bound in self.actions.items() if bound == action]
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
                    rx = prepare_turn_draw(rx, state)
                    if rx is None:
                        return None
                if observed_draws:
                    self._observed_draw_prefix(rx, before, frame)
                types = rx.turn_types
                index = rx.current_turn
                attribute = ATTRIBUTES.index(frame.attribute) + 1
                types += [types[-1]] * max(0, index + 1 - len(types))
                types[index] = attribute
                rx.turn_types = types
        rx.advance()
        if (menu := pending()) is not None:
            return menu
        rx.finish_live_choices()
        if rx.unimplemented > self.native.unimplemented:
            raise ValueError('idol_road_native_effect_not_implemented')
        return rx

    def observe_frame(self, before, action, frame, *, confirmed_card=False, previous_frame=None,
                      confirmed_genki=None, confirmed_draw_copies=None, confirmed_support_draw=(),
                      confirmed_opening_bases=None, confirmed_full_power=None, confirmed_beginning_items=None,
                      confirmed_draw_cost_growth=None, confirmed_draw_status_slots=()):
        """Prepare a successor on a clone, retaining original until DecisionBox commits."""
        if confirmed_draw_status_slots and confirmed_draw_cost_growth is None:
            return None
        inventory = confirmed_draw_copies if isinstance(confirmed_draw_copies, LessonDrawInventory) else None
        source = None
        if inventory is not None and inventory.played is not None:
            if not confirmed_card or confirmed_beginning_items:
                return None
            source = self._confirmed_lesson_played_source(before, action, frame, previous_frame, inventory.played)
            if source is None:
                return None
        predicted = self._fork(before, action, frame, source=source)
        if isinstance(predicted, NativeChoice):
            return None
        if confirmed_beginning_items:
            if (confirmed_draw_cost_growth is not None or not confirmed_card
                    or not self._hajime_unseen_turn_draw(before, action, frame, predicted)):
                return None
            source = self._confirmed_beginning_item_source(before, previous_frame, confirmed_beginning_items)
            if source is None:
                return None
            return self._match_hajime_unseen_turn_draw(
                before, action, frame, previous_frame, confirmed_genki=None,
                confirmed_draw_copies=confirmed_draw_copies, source=source,
                recovered_item_uses={wire: uses[1] for wire, uses in confirmed_beginning_items.items()})
        if (action is not None and action.kind is ActionKind.USE_DRINK
                and getattr(self, 'confirmed_drink', None) == (before.snapshot_id, action)
                and frame.frame_id != before.snapshot_id and frame.turns == before.state.turns_remaining):
            frame = self._drink_draw_frame(before, frame, predicted)
        if (action is not None and action.kind is ActionKind.USE_DRINK
                and self.rules.drink_forms.get(action.drink_id) == 'pdrink_00-3-005'):
            if confirmed_draw_cost_growth is None:
                return self._observe_created_drink_card(before, action, frame, predicted)
            return None
        if item_triggers := self._unexplained_hajime_item_draw(before, action, frame, predicted):
            # Do not replace the hand/resources and commit a state in which the
            # item has not fired. The following action depends on its effects.
            if confirmed_card and confirmed_draw_cost_growth is None and source is None:
                return self._match_hajime_item_play(before, action, frame, predicted, previous_frame, item_triggers)
            return None
        ambiguous_draw = bool(confirmed_support_draw) or confirmed_draw_cost_growth is not None or source is not None
        reshuffle = self._hajime_reshuffle_needed(self.native, inventory)
        if self._hajime_unseen_turn_draw(before, action, frame, predicted, support_draw=ambiguous_draw,
                                        reshuffle=reshuffle):
            # A partial deck can make the ordinary trial reshuffle old cards
            # into the new hand. Preserve their actual discard on confirmation.
            if confirmed_card:
                return self._match_hajime_unseen_turn_draw(before, action, frame, previous_frame,
                                                           confirmed_genki=confirmed_genki,
                                                           confirmed_draw_copies=confirmed_draw_copies,
                                                           confirmed_support_draw=confirmed_support_draw,
                                                           confirmed_opening_bases=confirmed_opening_bases,
                                                           confirmed_full_power=confirmed_full_power,
                                                           source=source,
                                                           confirmed_draw_cost_growth=confirmed_draw_cost_growth,
                                                           confirmed_draw_status_slots=confirmed_draw_status_slots)
            return None
        if confirmed_draw_cost_growth is not None or source is not None:
            return None
        pool = self._played_creation_pool(action)
        if pool is not None:
            # A transient frame showing just the survivors also matches Rust's
            # incomplete prediction. Do not commit or try generic draw recovery.
            if not confirmed_card or self.creation_receipt is None:
                return None
            return self._observe_created_play_card(before, action, frame, previous_frame, predicted, pool)
        step = self._match(before, action, frame, predicted)
        if confirmed_support_draw:
            return step
        if (step is None and action is not None and action.kind is ActionKind.USE_DRINK
                and getattr(self, 'confirmed_drink', None) == (before.snapshot_id, action)
                and frame.frame_id != before.snapshot_id and frame.turns == before.state.turns_remaining
                and predicted.zone('hand') == [card.instance_id for card in before.state.deck.hand]):
            # A bottle can upgrade the entire hand before the new badges are
            # readable. The Rust transition identifies the affected instances.
            old = before.state.deck.hand
            refs = self._cards(predicted, before.state)
            expected = tuple(refs[card.instance_id].card_id for card in old)
            if (len(frame.hand) == len(old)
                    and any(refs[card.instance_id].card_id != card.card_id for card in old)
                    and all(self._base_card_id(card.card_id) == self._base_card_id(form)
                            and (read == form or (read == card.card_id and slot not in frame.explicit_upgrade_slots))
                            for slot, (card, form, read) in enumerate(zip(old, expected, frame.hand, strict=True)))):
                return self._match(before, action, replace(frame, hand=expected), predicted)
        if (step is None and self.moved_to_hand and predicted.remain_turn == frame.turns == before.state.turns_remaining
                and len(frame.hand) == len(predicted.zone('hand'))
                and set(predicted.zone('hand')) == ({card.instance_id for card in before.state.deck.hand}
                                                    | self.moved_to_hand)):
            # The confirmed transfer accounts for every card. Learning another
            # instance from a one-grade artwork difference would duplicate the pick.
            return self._match_moved_hand(before, action, frame, predicted)
        if step is None:
            # The next visible hand can constrain a draw. It never establishes the
            # unseen suffix or mutates the previously committed engine.
            predicted = self._fork(before, action, frame, observed_draws=True)
            if isinstance(predicted, NativeChoice):
                return None
            step = self._match(before, action, frame, predicted)
        if step is None and self._align_observed_draw(before, frame, predicted):
            step = self._match(before, action, frame, predicted)
        if step is None:
            step = self._match_confirmed_turn_draw(before, action, frame, predicted, previous_frame, confirmed_card)
        if (step is None and confirmed_card and action.kind is ActionKind.PLAY_CARD
                and frame.turns == before.state.turns_remaining - 1
                and predicted.current_turn == self.native.current_turn
                and predicted.remain_turn == before.state.turns_remaining
                and action.card_instance_id not in predicted.zone('hand')):
            # Like Hiro's observed-turn alignment, advance the simulation to
            # the visible round after the confirmed card. Use an automatic
            # turn end so the model does not add Skip recovery or an input.
            advanced = self._fork(before, action, frame, observed_draws=True, observed_turn_end=True)
            if not isinstance(advanced, NativeChoice):
                self._align_observed_draw(before, frame, advanced)
                step = self._match(before, action, frame, advanced)
                if step is None:
                    step = self._match_confirmed_turn_draw(before, action, frame, advanced, previous_frame,
                                                           confirmed_card)
                if step is None and not advanced.ended and advanced.remain_turn == frame.turns:
                    learned = self._align_partial_formation(before, frame, advanced, confirmed_draw=True)
                    if learned:
                        step = self._match(before, action, frame, advanced, learned=learned)
                if step is not None:
                    self.observed_delta['observed_turn_end'] = 1
        if step is None and confirmed_card:
            step = self._match_confirmed_same_turn(before, action, frame, predicted, previous_frame)
            if step is None:
                step = self._match_played_upgrade(before, action, frame, predicted, previous_frame)
        confirmed_play = (confirmed_card and action.kind is ActionKind.PLAY_CARD
                          and action.card_instance_id not in predicted.zone('hand'))
        # SKIP has no SELECT confirmation. Its dispatched action and a fresh
        # playable board one turn later provide the draw receipt instead.
        observed_turn_start = (action is not None and action.kind is ActionKind.END_TURN
                               and previous_frame is not None and previous_frame.frame_id == before.snapshot_id
                               and frame.frame_id != previous_frame.frame_id and frame.end_available
                               and frame.turns == previous_frame.turns - 1 == before.state.turns_remaining - 1
                               and predicted.current_turn == self.native.current_turn + 1)
        confirmed_draw = confirmed_play or observed_turn_start
        if (step is None and (self.unread_formation_cards != 0 or confirmed_draw)
                and not predicted.ended and predicted.remain_turn == frame.turns):
            learned = self._align_partial_formation(before, frame, predicted, confirmed_draw=confirmed_draw)
            if learned:
                step = self._match(before, action, frame, predicted, learned=learned)
        if (step is None and action.kind is ActionKind.PLAY_CARD and (frame.playable or frame.end_available)
                and frame.turns == before.state.turns_remaining
                and (predicted.ended or predicted.current_turn > self.native.current_turn)):
            # The next action can be a SKIP even if the remaining cards are
            # disabled. Keep the observed turn until that action is resolved.
            held = self._fork(before, action, frame, observed_draws=True, extra_action=True)
            if not isinstance(held, NativeChoice) and held.current_turn == self.native.current_turn:
                step = self._match(before, action, frame, held)
                if step is None and confirmed_card:
                    step = self._match_confirmed_same_turn(before, action, frame, held, previous_frame)
                    if step is None:
                        step = self._match_held_draw(before, action, frame, held, previous_frame)
                    if step is None:
                        step = self._match_hajime_lesson_item_draw(before, action, frame, held, previous_frame)
                if step is not None:
                    self.observed_delta['actions_remaining'] = 1
        return step

    def _drink_draw_frame(self, before, frame, predicted):
        # Draw and AddCard both append to the right. Use Hiro's retained
        # instances before the narrower row hides their upgrade badges.
        old = before.state.deck.hand
        n = len(old)
        if len(frame.hand) <= n or predicted.zone('hand')[:n] != [c.instance_id for c in old]:
            return frame
        refs = self._cards(predicted, before.state)
        previous = tuple(refs[c.instance_id].card_id for c in old)
        if all(seen == known or (slot not in frame.explicit_upgrade_slots
                   and self._base_card_id(seen) == self._base_card_id(known)
                   and (seen == self._base_card_id(known) or slot in frame.estimated_upgrade_slots))
               for slot, (seen, known) in enumerate(zip(frame.hand[:n], previous, strict=True))):
            return replace(frame, hand=previous + frame.hand[n:])
        return frame

    def _played_creation_pool(self, action):
        pools = getattr(self.rules, 'tower_creation_pools', None)
        if not pools or action is None or action.kind is not ActionKind.PLAY_CARD or self.exam['produce'] != 'tower':
            return None
        for guid, wire, grade, _ in self.native.cards_info():
            if guid == action.card_instance_id:
                return pools.get((wire, grade))
        return None

    def confirm_engine_card(self, before, action, job, previous, confirm_frame_id):
        if self._played_creation_pool(action) is None:
            return
        # MaaExam.refresh_live may have re-read an unchanged hand since the
        # decision. Bind that exact reading and the confirm tap to this intent.
        state = before.state
        if (self.creation_receipt is not None or type(job) is not int or job <= 0
                or not confirm_frame_id or previous is None or not previous.frame_id
                or self.actions.get(('play', action.source_slot)) != action
                or (action.card_instance_id, action.source_slot) not in before.card_slots
                or action.source_slot not in previous.playable or previous.drinks != before.drink_slots
                or previous.hand != tuple(card.card_id for card in state.deck.hand)
                or (previous.turns, previous.attribute, previous.score, previous.stamina, previous.genki) !=
                (state.turns_remaining, state.turn_attributes[0], state.score, state.stamina, state.genki)):
            raise ValueError('idol_road_native_receipt_mismatch')
        self.creation_receipt = CreationReceipt(before.snapshot_id, action, job, previous, confirm_frame_id)

    def _observe_created_play_card(self, before, action, frame, previous, predicted, pool):
        receipt = self.creation_receipt
        if ((receipt.snapshot_id, receipt.action, receipt.previous) != (before.snapshot_id, action, previous)
                or frame.frame_id in self.creation_preflight
                or not frame.frame_id or frame.frame_id in (
                    receipt.snapshot_id, receipt.previous.frame_id, receipt.confirm_frame_id)
                or frame.turns != previous.turns or frame.attribute != previous.attribute
                or not frame.end_available or predicted.current_turn != self.native.current_turn
                or self.unread_formation_cards != 0):
            return None
        hand = before.state.deck.hand
        retained = tuple(card for card in hand if card.instance_id != action.card_instance_id)
        if (len(retained) + 1 != len(hand) or len(frame.hand) != len(hand)
                or frame.hand[:-1] != tuple(card.card_id for card in retained)
                or predicted.zone('hand') != [card.instance_id for card in retained]
                or len(retained) in frame.estimated_upgrade_slots):
            return None
        cid = frame.hand[-1]
        card = self.rules.kernel.cards.get(cid)
        if card is None or cid in frame.hand[:-1]:
            return None
        wire, grade = _wire_card(self.rules.kernel, cid, card.name.endswith('+'), native=True)
        if f'{wire}@{grade}' not in pool or len(self.rules.cards.get((wire, grade), ())) != 1:
            return None
        # A card with this face may already exist in the deck. Creation must
        # allocate a fresh instance, never steal that known copy from the deck.
        predicted.set_zone('hand', predicted.zone('hand') + [predicted.new_card(wire, grade)])
        return self._match(before, action, frame, predicted, require_observed_agreement=True)

    def _observe_created_drink_card(self, before, action, frame, predicted):
        # The upstream Rust pool search currently consumes the drink without creating the card.
        # Bind the actual new instance instead of choosing a random card for the player.
        if (getattr(self, 'confirmed_drink', None) != (before.snapshot_id, action)
                or frame.frame_id == before.snapshot_id or frame.turns != before.state.turns_remaining):
            return None
        previous = tuple(card.card_id for card in before.state.deck.hand)
        old = Counter(previous)
        visible = Counter(frame.hand)
        if visible == old and len(frame.hand) == before.state.hand_limit:
            # Hiro's AddCard sends an overflowing card to the top of the deck.
            # The physical bottle receipt is known but its new card's identity is not.
            return self._match(before, action, frame, predicted, unseen_created=1)
        if old - visible or (visible - old).total() != 1:
            return None
        cid, = (visible - old).elements()
        card = self.rules.kernel.cards.get(cid)
        if card is None:
            return None
        wire, grade = _wire_card(self.rules.kernel, cid, card.name.endswith('+'), native=True)
        # HIF can give an off-plan SSR. Validate the actually displayed
        # card against its own official pool, keeping the idol's plan intact.
        plan = card.plan if self.exam['produce'] == 'produce-008' and card.plan else before.plan_type
        pool = _green_juice_pool(plan)
        # Hiro's creation pool lists the + form. In HIF the actual inserted
        # card can already show further upgrades. Bind the visible master
        # grade only for that new slot, never a covered survivor's estimate.
        raised = (self.exam['produce'] == 'produce-008' and grade > 1 and f'{wire}@1' in pool
                  and frame.hand[-1] == cid and len(frame.hand) - 1 in frame.explicit_upgrade_slots)
        if f'{wire}@{grade}' not in pool and not raised:
            return None
        hand = predicted.zone('hand')
        if hand == self.native.zone('hand'):
            predicted.set_zone('hand', hand + [predicted.new_card(wire, grade)])
        return self._match(before, action, frame, predicted)

    def _match_moved_hand(self, before, action, frame, predicted):
        hand = predicted.zone('hand')
        if frame.frame_id == before.snapshot_id:
            return None
        refs = self._cards(predicted, before.state, frame.hand)
        corrected = list(frame.hand)
        # The game may reorder the hand. Reserve unchanged slots and exact
        # identities first, then resolve only the remaining selected families.
        bound = {slot: guid for slot, guid in enumerate(hand) if refs[guid].card_id == frame.hand[slot]}
        unused = [guid for guid in hand if guid not in bound.values()]
        for slot, cid in enumerate(frame.hand):
            if slot not in bound and (guid := next((g for g in unused if refs[g].card_id == cid), None)):
                bound[slot] = guid
                unused.remove(guid)
        for slot, cid in enumerate(frame.hand):
            if slot in bound:
                continue
            candidates = [g for g in unused if g in self.moved_to_hand
                          and self._base_card_id(refs[g].card_id) == self._base_card_id(cid)]
            if len(candidates) != 1:
                return None
            guid, = candidates
            unused.remove(guid)
            bound[slot] = guid
            expected = refs[guid].card_id
            if slot in frame.explicit_upgrade_slots and slot not in frame.estimated_upgrade_slots:
                if not self._upgrade_observed_card(predicted, guid, cid):
                    return None
            else:
                corrected[slot] = expected
        predicted.set_zone('hand', [bound[slot] for slot in range(len(hand))])
        return self._match(before, action, replace(frame, hand=tuple(corrected)), predicted)

    def _match_held_draw(self, before, action, frame, held, previous_frame):
        # The confirmed play used the modeled last action, but the visible board still has
        # this turn and a newly drawn card. Keep the surviving instances as Hiro does.
        if (previous_frame is None or previous_frame.frame_id != before.snapshot_id
                or frame.frame_id == previous_frame.frame_id or frame.attribute != previous_frame.attribute
                or frame.turns != previous_frame.turns):
            return None
        old_hand = before.state.deck.hand
        played = next(card for card in old_hand if card.instance_id == action.card_instance_id)
        held_hand = set(held.zone('hand'))
        survivors = [card for card in old_hand if card.instance_id != played.instance_id]
        visible = Counter(frame.hand)
        kept = Counter(card.card_id for card in survivors)
        if (played.instance_id in held_hand or any(card.instance_id not in held_hand for card in survivors)
                or not kept < visible):
            return None
        same_form = visible[played.card_id] > kept[played.card_id]
        if same_form and (self.exam.get('produce') != 'produce-008' or frame.hand == previous_frame.hand
                          or frame.hand != (*[card.card_id for card in survivors], played.card_id)
                          or (frame.score, frame.stamina, frame.genki) == (
                              previous_frame.score, previous_frame.stamina, previous_frame.genki)):
            return None
        if self._align_observed_draw(before, frame, held, held_draw=True):
            return self._match(before, action, frame, held)
        if same_form:
            return None  # A second physical copy must already exist.
        learned = self._align_partial_formation(before, frame, held, confirmed_draw=True)
        return self._match(before, action, frame, held, learned=learned) if learned else None

    def _unexplained_hajime_item_draw(self, before, action, frame, predicted):
        if (self.exam.get('produce') not in ('produce-001', 'produce-002', 'produce-003', 'produce-006')
                or not self.exam.get('lesson') or action is None or action.kind is not ActionKind.PLAY_CARD
                or predicted.ended or predicted.current_turn != self.native.current_turn
                or frame.turns != before.state.turns_remaining or predicted.remain_turn != frame.turns
                or len(frame.hand) <= len(predicted.zone('hand')) or not self.rules.items):
            return {}

        from gakumas_exam.cards import ExamCard
        from gakumas_exam.master import E
        from gakumas_exam.triggers import target_search_ok

        after_play = E('ProduceExamPhaseType')['ExamCardPlayAfter']
        focus_up = E('ProduceExamFieldStatusType')['LessonBuffUp']
        kinds = E('ProduceExamEffectType')
        required = {kinds['ExamCardDraw'], kinds['ExamPlayableValueAdd']}
        concentration = _observed_fields(frame).get('concentration')
        modeled = _native_item_triggers(json.loads(predicted.export_json())['status'])
        owned = {wire for _, wire in self.rules.items}
        original = json.loads(self.native.export_json())
        info = self.native.card_info(action.card_instance_id)
        if info is None:
            return {}
        card = ExamCard(self.rules.master, *info, guid=action.card_instance_id)
        raw_card = next(row for row in original['cards'] if row['guid'] == action.card_instance_id)
        card.custom_override = [dict(id=key, count=count) for key, count in raw_card['custom_override'] or ()]
        available = {}
        for uid, item in _native_item_triggers(original['status']).items():
            trigger = item['trigger']
            values = trigger['fieldStatusValues']
            if (item['source']['item'] in owned and item['limit_count'] > 0 and uid in modeled
                    and modeled[uid]['limit_count'] == item['limit_count'] and trigger['phaseTypes'] == [after_play]
                    and trigger['fieldStatusTypes'] == [focus_up] and len(values) == 1
                    and predicted.lesson_buff < values[0] and (concentration is None or concentration >= values[0])
                    and required <= {effect['effectType'] for effect in item['effects']}
                    and target_search_ok(self.rules, trigger, card)):
                available[uid] = item
        return available

    def _match_hajime_item_play(self, before, action, frame, predicted, previous, available):
        if (len(available) != 1 or previous is None or previous.frame_id != before.snapshot_id
                or previous.frame_id == frame.frame_id
                or (previous.turns, previous.attribute) != (frame.turns, frame.attribute)
                or not frame.end_available or not frame.playable or self.choice_receipts or self.move_deck
                or 'concentration' in _observed_fields(previous)):
            return None
        concentration = _observed_fields(frame).get('concentration')
        if concentration is None:
            return None
        old_hand = before.state.deck.hand
        survivors = tuple(card for card in old_hand if card.instance_id != action.card_instance_id)
        retained = tuple(card.instance_id for card in survivors)
        draws = frame.hand[len(survivors):]
        if (previous.hand != tuple(card.card_id for card in old_hand)
                or frame.hand[:len(survivors)] != tuple(card.card_id for card in survivors)
                or predicted.zone('hand')[:len(survivors)] != list(retained)
                or action.source_slot in previous.estimated_upgrade_slots
                or any(slot >= len(survivors) for slot in frame.estimated_upgrade_slots)):
            return None

        source = self.native.clone()
        correction = concentration - predicted.lesson_buff
        source.override_status('LessonBuffStatusEffect', False, source.lesson_buff + correction)
        observed = self._bind_hajime_draw_prefix(source, draws)
        if observed is None:
            return None
        draw_ids, learned = observed
        trial = self._fork(before, action, frame, source=source)
        if (isinstance(trial, NativeChoice) or trial.ended or trial.current_turn != self.native.current_turn
                or trial.zone('hand') != [*retained, *draw_ids]
                or action.card_instance_id not in trial.zone('grave') + trial.zone('lost')):
            return None

        predicted_status = json.loads(predicted.export_json())['status']
        trial_status = json.loads(trial.export_json())['status']
        # Rust transfers one queued extra action into the immediate allowance.
        extra_actions = (trial.remaining_actions + self.rules.uiobs._extra_actions(trial_status)
                         - predicted.remaining_actions - self.rules.uiobs._extra_actions(predicted_status))
        modeled = {uid: item['limit_count'] for uid, item in _native_item_triggers(predicted_status).items()}
        replayed = {uid: item['limit_count'] for uid, item in _native_item_triggers(trial_status).items()}
        consumed = [uid for uid in modeled if modeled[uid] != replayed.get(uid)]
        if (extra_actions <= 0 or replayed.keys() != modeled.keys()
                or len(consumed) != 1 or consumed[0] not in available
                or replayed[consumed[0]] != modeled[consumed[0]] - 1):
            return None
        # The engine produced the item's charge, extra action and any temporary
        # effects together. Do not create those effects from HUD values alone.
        step = self._match(before, action, frame, trial, learned=learned, require_observed_agreement=True)
        if step is not None:
            self.observed_delta.update(concentration=correction, hajime_lesson_item_consumed=1,
                                       actions_remaining=extra_actions)
        return step

    def _confirmed_lesson_played_source(self, before, action, frame, previous, proof):
        from gakumas_exam.native import master_path

        if (not self.exam.get('lesson') or previous is None or previous.frame_id != before.snapshot_id
                or frame.turns != previous.turns - 1 or action is None or action.kind is not ActionKind.PLAY_CARD):
            return None
        form, destination, variants = proof
        if destination not in ('grave', 'lost') or action.card_instance_id not in self.native.zone('hand'):
            return None
        saved = json.loads(self.native.export_json())
        copies = [card for card in saved['cards'] if (card['card_id'], card['base_upgrade']) == form]
        if len(copies) != 1:
            return None
        card, = copies
        if (card['guid'] != action.card_instance_id or card['custom_override'] or card['customize_counts']
                or card['tmp_upgrade'] or card['support_upgrades'] or card['play_count']):
            return None
        try:
            validated = self.rules._opening_customization(*form, variants)
        except ValueError:
            return None
        card['custom_override'] = [[key, count] for key, count in validated.items()]
        return type(self.native)(master_path(self.rules.master), json.dumps(saved))

    def _hajime_draw_form(self, cid):
        definition = self.rules.kernel.cards.get(cid)
        if definition is None:
            return None
        try:
            form = _wire_card(self.rules.kernel, cid, definition.name.endswith('+'), native=True)
        except ValueError:
            return None
        return form if tuple(self.rules.cards.get(form, ())) == (cid,) else None

    def _bind_hajime_draw_prefix(self, source, draws, *, unseen_turn_draw=False, draw_choices=None):
        """Constrain only the physical draw prefix proved by the visible hand."""
        deck = source.zone('deck')
        if not unseen_turn_draw and len(draws) > len(deck):
            return None  # Item reconciliation cannot establish a reshuffle.
        prefix = []
        learned = 0
        for slot, cid in enumerate(draws):
            form = self._hajime_draw_form(cid)
            if form is None:
                return None
            copies = [guid for guid in deck if source.card_info(guid)[:2] == form]
            choice = (draw_choices or {}).get(slot)
            if choice is not None and choice not in copies or choice is None and len(copies) > 1:
                return None
            if copies:
                drawn = choice if choice is not None else copies[0]
                deck.remove(drawn)
            else:
                limit = self.unread_formation_cards
                if limit is not None and learned >= limit:
                    return None
                drawn = source.new_card(*form)
                learned += 1
            prefix.append(drawn)
        source.set_zone('deck', [*prefix, *deck])
        return prefix, learned

    @staticmethod
    def _hajime_reshuffle_needed(native, inventory):
        return (inventory is not None and inventory.zones is not None
                and len(native.zone('deck')) < len(inventory.hand)
                and len(native.zone('deck')) + len(native.zone('grave')) >= len(inventory.hand))

    def _hajime_unseen_turn_draw(self, before, action, frame, predicted, *, support_draw=False, reshuffle=False):
        if (self.exam.get('produce') not in ('produce-001', 'produce-002', 'produce-003', 'produce-006')
                or not self.exam.get('lesson') or action is None or action.kind is not ActionKind.PLAY_CARD
                or before.state.deck.knowledge is DeckKnowledge.BROKEN
                or not reshuffle and (before.state.deck.knowledge is not DeckKnowledge.UNKNOWN
                                      or self.unread_formation_cards == 0)
                or predicted.ended or not frame.hand
                or frame.turns != before.state.turns_remaining - 1
                or predicted.remain_turn != frame.turns or predicted.current_turn != self.native.current_turn + 1):
            return False
        if support_draw or reshuffle:
            return True
        known = {card.card_id for card in before.state.deck.all_cards}
        return not self.native.zone('deck') and known.isdisjoint(frame.hand)

    def _confirmed_beginning_item_source(self, before, previous, uses):
        """Recover finite turn-start items omitted from the saved opening."""
        from gakumas_exam.setup import item_enchants, permanent_enchants
        from gakumas_exam.master import E
        from gakumas_exam.native import master_path

        saved = json.loads(self.native.export_json())
        if (not isinstance(uses, Mapping) or previous is None or previous.frame_id != before.snapshot_id
                or (previous.stamina, previous.genki, previous.score, previous.drinks) !=
                (saved['stamina'], saved['block'], saved['score'], before.drink_slots)
                or saved['exam_type'] != 0 or saved['current_turn'] != before.state.turn or before.state.turn != 1
                or saved['exam_card_play_count'] or saved['play_log'] or saved['pending_start']
                or any(saved['zones'][zone] for zone in ('grave', 'lost', 'hold'))):
            return None
        effects = saved['status']['effects']
        start_turn = E('ProduceExamPhaseType')['ExamStartTurn']
        # The original order relative to another saved start-turn effect is unknown.
        if any(start_turn in (entry.get('trig') or {}).get('trigger', {}).get('phaseTypes', ()) for entry in effects):
            return None
        existing = {wire for wire, _ in saved['items']} | {wire for _, wire in self.rules.items}
        recover_types = E('ProduceExamEffectType')
        instant_recovery = {recover_types['ExamStaminaRecoverFix'], recover_types['ExamStaminaRecoverMultiple']}
        available = {}
        for wire, counts in uses.items():
            if (not isinstance(wire, str) or wire.startswith('pitem_tower_') or wire in existing
                    or not isinstance(counts, tuple) or len(counts) != 2 or any(type(n) is not int for n in counts)):
                return None
            definition = item_enchants(self.rules.master, wire)
            if definition is None or len(definition[1]) != 1 or permanent_enchants(self.rules.master, wire):
                return None
            (_, maximum, enchant), = definition[1]
            prior, after = counts
            if not 0 <= after <= prior <= maximum or prior - after > 1 or maximum - prior > 1:
                return None
            trigger = self.rules.master.trigger(enchant['produceExamTriggerId'])
            if trigger['phaseTypes'] != [start_turn]:
                return None
            if prior < maximum:
                # An opening charge can only be absent if its earlier effects
                # are exhausted in the opening health already on the HUD.
                payload = tuple(self.rules.master.effect(eid) for eid in enchant['produceExamEffectIds'])
                if not payload or any(row['effectType'] not in instant_recovery
                                      or row['chainProduceExamEffectId'] or row['chainProduceExamEffectIds']
                                      or row['effectTurn'] != 0 for row in payload):
                    return None
            available[wire] = maximum
        if not any(prior > after for prior, after in uses.values()):
            return None

        opened = self.rules.new_exam(None, self.rules.master, 0, deck=[], items=list(uses),
            max_stamina=saved['max_stamina'], stamina=saved['max_stamina'], plan_type=saved['plan_type'],
            turn_types=saved['turn_types'], exam_type=saved['exam_type'])
        initial = json.loads(self.rules.to_native(opened).export_json())
        attached = initial['status']['effects']
        if (initial['items'] != [[wire, 0] for wire in uses] or len(attached) != len(uses)
                or tuple((row.get('trig') or {}).get('source', {}).get('item') for row in attached) != tuple(uses)):
            return None
        for wire, row in zip(uses, attached, strict=True):
            trigger = row['trig']
            if trigger['limit_count'] != available[wire]:
                return None
            trigger['limit_count'] = uses[wire][0]
            saved['status']['create_count'] += 1
            row['uid'] = saved['status']['create_count']
            effects.append(row)
        saved['items'].extend(initial['items'])
        return type(self.native)(master_path(self.rules.master), json.dumps(saved))

    def _confirmed_hajime_opening_source(self, source, forms, evidence, owned_copies):
        """Correct a proven prior support grade on a single untouched deck card."""
        from gakumas_exam.native import master_path

        if evidence is None:
            return source
        if not isinstance(evidence, Mapping):
            return None
        if not evidence:
            return source
        deck = source.zone('deck')
        state = json.loads(source.export_json())
        cards = {card['guid']: card for card in state['cards']}
        corrected = set()
        for guid, form in evidence.items():
            if (not isinstance(form, tuple) or len(form) != 2 or not isinstance(form[0], str)
                    or type(form[1]) is not int or form[1] < 0):
                return None
            if form not in forms:
                continue
            card = cards.get(guid)
            if card is None or card['card_id'] != form[0]:
                return None
            if card['base_upgrade'] == form[1]:
                continue
            if (guid not in deck or not guid.startswith('formation:') or form in corrected
                    or card['base_upgrade'] != form[1] + 1
                    or any(card[field] for field in ('play_count', 'tmp_upgrade', 'support_upgrades', 'grow_after',
                                                     'affect_grow', 'customize_counts', 'custom_override',
                                                     'stamina_specify', 'se'))):
                return None
            # A possible alternative already in the pile would leave the
            # identity of the advertised draw ambiguous.
            if any(other != guid and cards[other]['card_id'] == form[0] for other in deck):
                return None
            card['base_upgrade'] = form[1]
            corrected.add(form)
        if not corrected:
            return source
        tracked = Counter((card['card_id'], card['base_upgrade']) for card in cards.values())
        # The opening record proves the corrected GUID itself. Any other
        # tracked copy of that form still needs independent ownership evidence.
        if any(type(owned := owned_copies.get(form, 0)) is not int or owned < tracked[form] - 1
               for form in corrected):
            return None
        return type(source)(master_path(self.rules.master), json.dumps(state))

    def _match_hajime_unseen_turn_draw(self, before, action, frame, previous, *, confirmed_genki,
                                      confirmed_draw_copies, confirmed_support_draw=(), confirmed_opening_bases=None,
                                      confirmed_full_power=None, source=None, recovered_item_uses=None,
                                      confirmed_draw_cost_growth=None, confirmed_draw_status_slots=(),
                                      draw_choices=None):
        old_hand = before.state.deck.hand
        if (previous is None or previous.frame_id != before.snapshot_id or previous.frame_id == frame.frame_id
                or (previous.turns, previous.attribute) != (before.state.turns_remaining, frame.attribute)
                or previous.hand != tuple(card.card_id for card in old_hand)
                or action.source_slot in previous.estimated_upgrade_slots or frame.estimated_upgrade_slots
                or not frame.end_available or self.choice_receipts or self.move_deck):
            return None
        draws = list(frame.hand)
        support_grades = {}
        support_forms = set()
        if any(slot not in frame.explicit_upgrade_slots or not 0 <= slot < len(draws)
               for slot in confirmed_support_draw):
            return None
        for slot in confirmed_support_draw:
            cid = draws[slot]
            card = self.rules.kernel.cards.get(cid)
            if card is None:
                return None
            try:
                wire, grade = _wire_card(self.rules.kernel, cid, card.name.endswith('+'), native=True)
            except ValueError:
                return None
            base = self.rules.cards.get((wire, grade - 1), ())
            if len(base) != 1 or tuple(self.rules.cards.get((wire, grade), ())) != (cid,):
                return None
            draws[slot], = base
            support_grades[slot] = grade
            support_forms.add((wire, grade - 1))
        inventory = confirmed_draw_copies if isinstance(confirmed_draw_copies, LessonDrawInventory) else None
        owned_copies = inventory.copies if inventory is not None else (
            confirmed_draw_copies if isinstance(confirmed_draw_copies, Counter) else Counter())
        source = source if source is not None else self.native.clone()
        if support_grades:
            source = self._confirmed_hajime_opening_source(source, support_forms, confirmed_opening_bases, owned_copies)
            if source is None:
                return None
        if confirmed_draw_cost_growth is not None and draw_choices is None:
            return self._match_hajime_draw_cost_growth(
                before, action, frame, previous, source, draws, confirmed_draw_cost_growth,
                confirmed_draw_copies=confirmed_draw_copies, confirmed_support_draw=confirmed_support_draw,
                confirmed_opening_bases=confirmed_opening_bases, confirmed_full_power=confirmed_full_power,
                confirmed_draw_status_slots=confirmed_draw_status_slots)
        tracked_ids = {guid: (wire, grade) for guid, wire, grade, _ in source.cards_info()}
        deck_forms = Counter(tracked_ids[guid] for guid in source.zone('deck'))
        tracked = Counter(tracked_ids.values())
        if support_grades:
            tracked = Counter((card['card_id'], card['base_upgrade'])
                              for card in json.loads(source.export_json())['cards'])
        reshuffle = not draw_choices and self._hajime_reshuffle_needed(source, inventory)
        if reshuffle:
            expected_zones = {}

            def prepare_turn_draw(native, state):
                prepared = self._prepare_hajime_reshuffle(native, state, source, action, inventory)
                if prepared is None:
                    return None
                native, zones = prepared
                expected_zones.update(zones)
                return native

            try:
                trial = self._fork(before, action, frame, source=source, prepare_turn_draw=prepare_turn_draw)
            except ValueError as error:
                if str(error) != 'idol_road_native_effect_not_implemented':
                    raise
                return None
            if (trial is None or isinstance(trial, NativeChoice) or not expected_zones
                    or any(trial.zone(zone) != guids for zone, guids in expected_zones.items())
                    or (trial.score, trial.stamina, trial.block) != (frame.score, frame.stamina, frame.genki)):
                return None
            if before.plan_type is PlanType.ANOMALY:
                full_power = dict(frame.statuses).get('full_power')
                model = _native_status_readouts(self.rules.uiobs, json.loads(trial.export_json()))
                if (type(full_power) is not int or confirmed_full_power != (frame.frame_id, full_power)
                        or model.get(('full_power_point', 'value'), 0) != full_power):
                    return None
            observed = expected_zones['hand'], 0
        else:
            observed = self._bind_hajime_draw_prefix(source, draws, unseen_turn_draw=True, draw_choices=draw_choices)
        if observed is None:
            return None
        draw_ids, learned = observed
        forms = tuple(source.card_info(guid)[:2] for guid in draw_ids)
        if inventory is not None and inventory.hand and forms != inventory.hand:
            return None
        checked_hand = inventory is not None and forms == inventory.hand
        known_wires = {wire for wire, _ in tracked}
        known_families = {self._base_card_id(card.card_id) for card in before.state.deck.all_cards}
        same_family = Counter(form for cid, form, guid in zip(draws, forms, draw_ids, strict=True)
                              if guid not in tracked_ids
                              and (form[0] in known_wires or self._base_card_id(cid) in known_families))
        if any(grade > 0 and (grade > 1 or (wire, grade) in same_family)
               and slot not in frame.explicit_upgrade_slots and not checked_hand
               for slot, (wire, grade) in enumerate(forms)):
            return None
        for form, needed in same_family.items():
            wire, grade = form
            owned = owned_copies.get(form, 0)
            # Another occurrence needs independently known ownership. The
            # ordinary sparse path additionally needs a distinct grade.
            if (not support_grades and not any(old_wire == wire and old_grade != grade for old_wire, old_grade in tracked)
                    or type(owned) is not int or owned < tracked[form] + needed):
                return None
            if (form in support_forms and (competing := (wire, grade + 1)) in deck_forms
                    and (type(owned_copies.get(competing)) is not int or owned_copies[competing] < tracked[competing])):
                # A competing grade in the tracked pile might be an earlier
                # unrecorded support upgrade. Do not duplicate that instance.
                return None
        if inventory is not None:
            learned_families = Counter(form[0] for form, guid in zip(forms, draw_ids, strict=True)
                                       if guid not in tracked_ids)
            tracked_families = Counter(wire for wire, _ in tracked_ids.values())
            if any(inventory.families[wire] < tracked_families[wire] + count
                   for wire, count in learned_families.items()):
                return None
            if not reshuffle:
                source = self._apply_lesson_draw_customizations(source, forms, draw_ids, tracked_ids, inventory)
                if source is None:
                    return None
        if not reshuffle:
            try:
                trial = self._fork(before, action, frame, source=source)
            except ValueError as error:
                if str(error) != 'idol_road_native_effect_not_implemented':
                    raise
                return None
        played = action.card_instance_id
        prior_unplayed = {card.instance_id for card in old_hand} - {played}
        if (isinstance(trial, NativeChoice) or trial.ended or trial.current_turn != self.native.current_turn + 1
                or trial.zone('hand') != draw_ids or not prior_unplayed.issubset(trial.zone('grave'))
                or played not in trial.zone('grave') + trial.zone('lost')):
            return None
        if inventory is not None and inventory.played is not None and played not in trial.zone(inventory.played[1]):
            return None
        for slot, grade in support_grades.items():
            guid = draw_ids[slot]
            observed_grade = trial.card_info(guid)[1]
            if observed_grade == grade - 1:
                trial.set_card_upgrade(guid, grade)
            if trial.card_info(guid)[1] != grade:
                return None
        snapshot = json.loads(trial.export_json())
        if draw_choices is not None:
            cards = {card['guid']: card for card in snapshot['cards']}
            for slot, guid in draw_choices.items():
                expected = confirmed_draw_cost_growth[slot]
                choices = expected if isinstance(expected, tuple) else (expected,)
                if self._ordinary_draw_cost_growth(trial, cards[guid]) not in choices:
                    return None
        if recovered_item_uses:
            modeled_uses = {trigger['source']['item']: trigger['limit_count']
                            for trigger in _native_item_triggers(snapshot['status']).values()
                            if trigger['source']['item'] in recovered_item_uses}
            if modeled_uses != recovered_item_uses:
                return None
        if inventory is not None and inventory.block_restriction is not None:
            turns = inventory.block_restriction
            if type(turns) is not int or not 1 <= turns <= 9:
                return None
            effects = snapshot['status']['effects']
            restriction = 'BlockRestrictionStatusEffect'
            existing = [effect for effect in effects if effect['cls'] == restriction]
            if existing:
                if len(existing) != 1 or self.rules.uiobs._turns(existing[0]) != turns:
                    return None
            else:
                from gakumas_exam.native import master_path

                trial.override_status(restriction, True, turns)
                snapshot = json.loads(trial.export_json())
                current, = [effect for effect in snapshot['status']['effects'] if effect['cls'] == restriction]
                current['passing'] = True
                trial = type(trial)(master_path(self.rules.master), json.dumps(snapshot))
        kinds = _hiro_effect_kinds()
        enthusiasm_delta = 0
        if confirmed_draw_status_slots:
            if draw_choices is None:
                return None
            proof = self._reconcile_confirmed_draw_enthusiasm(before, frame, trial, snapshot, confirmed_draw_status_slots)
            if proof is None:
                return None
            enthusiasm_delta, enthusiasm_turns = proof
            kinds = kinds | {_DRAW_ENTHUSIASM_ADDITIVE: ('enthusiastic_add', 'value')}
            snapshot = json.loads(trial.export_json())
        visible = _visible_status_readouts(frame.status_slots, kinds)
        model = _native_status_readouts(self.rules.uiobs, snapshot) if visible else {}
        if confirmed_draw_status_slots:
            model['enthusiastic', 'turns'] = enthusiasm_turns
        if any(model.get(key) != value for key, value in visible.items()):
            return None
        review_percent = dict(frame.statuses).get('review_score_percent')
        if review_percent is not None and review_percent * 10 != sum(
                effect['value'] for effect in snapshot['status']['effects'] if effect['cls'] == _REVIEW_MULTIPLIER):
            return None
        # Keep the status effects generated by the replay. The visible fields
        # corroborate that state without overwriting it from unreliable icons.
        observed = replace(frame, status_slots=(), statuses=tuple(_observed_fields(frame).items()))
        genki_delta = 0
        if type(frame.genki) is int and frame.genki >= 0 and confirmed_genki == (frame.frame_id, frame.genki):
            genki_delta = frame.genki - trial.block
            trial.block = frame.genki
        full_power_delta = 0
        full_power = dict(observed.statuses).get('full_power')
        if (before.plan_type is PlanType.ANOMALY and type(full_power) is int and full_power >= 0
                and confirmed_full_power == (frame.frame_id, full_power)
                and (trial.score, trial.stamina, trial.block) == (frame.score, frame.stamina, frame.genki)):
            if full_power > snapshot['counters'].get('fullPowerPointGetSumCount', 0):
                return None
            rule, by_turn = _OBSERVED_STATUS['full_power']
            gauges = [effect for effect in snapshot['status']['effects'] if effect['cls'] == rule]
            if len(gauges) > 1:
                return None
            if gauges and (full_power_delta := full_power - gauges[0]['value']):
                # Correct the visible gauge. The Rust replay still owns the
                # cumulative gain counter and every resulting trigger.
                trial.override_status(rule, by_turn, full_power)
        if reshuffle and inventory.future_gimmick is not None and not (genki_delta or full_power_delta or enthusiasm_delta):
            trial = self._attach_lesson_future_gimmick(trial, inventory.future_gimmick)
            if trial is None:
                return None
        step = self._match(before, action, observed, trial, learned=learned, require_observed_agreement=True,
                           recovered_item_uses=recovered_item_uses)
        if step is not None and genki_delta:
            self.observed_delta['genki'] = genki_delta
        if step is not None and full_power_delta:
            self.observed_delta['full_power'] = full_power_delta
        if step is not None and enthusiasm_delta:
            self.observed_delta['enthusiastic'] = enthusiasm_delta
        return step

    def _attach_lesson_future_gimmick(self, trial, evidence):
        from gakumas_exam.master import convert
        from gakumas_exam.native import master_path

        keys = {'id', 'produceExamEffectId', 'fieldStatusType', 'fieldStatusValue',
                'fieldStatusCheckType', 'fieldStatusProduceCardSearchId'}
        if not isinstance(evidence, tuple) or len(evidence) != 2:
            return None
        turn, row = evidence
        if (type(turn) is not int or not trial.current_turn < turn < trial.current_turn + trial.remain_turn
                or not isinstance(row, Mapping) or row.keys() != keys or not isinstance(row['id'], str)):
            return None
        records = self.rules.master.catalog.by_id('ProduceExamGimmickEffectGroup', row['id'])
        fixed = [convert({key: record[key] for key in keys}) for record in records
                 if record['startTurn'] == turn and not record['remainingTurn'] and not record['remainingTurnPermil']]
        if fixed != [row]:
            return None
        state = json.loads(trial.export_json())
        existing = [scheduled for at, scheduled in state['gimmick_schedule'] if at == turn]
        if existing:
            return trial if existing == [row] else None
        state['gimmick_schedule'].append([turn, dict(row)])
        return type(trial)(master_path(self.rules.master), json.dumps(state))

    def _prepare_hajime_reshuffle(self, trial, state, source, action, inventory):
        """Use complete zones to bind a draw from the exhausted deck and old discard pile."""
        zones = inventory.zones
        required = {'hand', 'deck', 'grave', 'lost'}
        if (not isinstance(zones, Mapping) or not required <= zones.keys() or zones.keys() - (required | {'hold'})
                or trial.zone('hand') or trial.zone('deck') != source.zone('deck')):
            return None
        if tuple(form[:2] for form in zones['hand']) != inventory.hand:
            return None

        cards = {card['guid']: card for card in state['cards']}

        def form(guid):
            card = cards[guid]
            custom = card['custom_override']
            if custom is None:
                ids = self.rules.master.get('ProduceCard', card['card_id'], card['base_upgrade'])
                ids = ids['produceCardCustomizeIds'] if ids else ()
                custom = [(wire, count) for wire, count in zip(ids, card['customize_counts']) if count]
            return card['card_id'], card['base_upgrade'], tuple(sorted(map(tuple, custom)))

        discard = source.zone('grave')
        pending_grave = set(trial.zone('grave'))
        grave = [guid for guid in trial.zone('grave') if guid not in discard]
        previous_hand = source.zone('hand')
        played = action.card_instance_id
        lost = trial.zone('lost')
        if (set(grave) != set(previous_hand) - set(lost)
                or not set(discard) <= pending_grave
                or played not in grave + lost
                or set(lost) != set(source.zone('lost')) | ({played} if played in lost else set())):
            return None
        hold = trial.zone('hold')
        if any(Counter(map(form, guids)) != Counter(zones.get(zone, ()))
               for zone, guids in (('grave', grave), ('lost', lost), ('hold', hold))):
            return None

        deck = source.zone('deck') + discard
        remaining = Counter(zones['deck'])
        known_remaining = Counter(map(form, deck)) - Counter(zones['hand'])
        trigger_owners = {(effect.get('trig') or {}).get('source', {}).get('card_guid')
                          for effect in state['status']['effects']}
        if missing := known_remaining - remaining:
            if not self._correct_provisional_reshuffle_grades(
                    state, cards, deck, missing, zones, trigger_owners, inventory):
                return None
            from gakumas_exam.native import master_path

            trial = type(trial)(master_path(self.rules.master), json.dumps(state))
            known_remaining = Counter(map(form, deck)) - Counter(zones['hand'])
            if known_remaining - remaining:
                return None
        untracked = remaining - known_remaining
        limit = self.unread_formation_cards
        if (untracked.keys() & set(zones['hand']) or limit is not None and untracked.total() > limit):
            return None

        hand = []
        for needed in zones['hand']:
            matches = [guid for guid in deck if form(guid) == needed]
            if not matches:
                return None
            if len(matches) > 1:
                # Equivalent copies keep their model history and existing GUIDs.
                states = [{key: value for key, value in cards[guid].items() if key != 'guid'} for guid in matches]
                if trigger_owners.intersection(matches) or any(value != states[0] for value in states[1:]):
                    return None
            chosen, *_ = matches
            hand.append(chosen)
            deck.remove(chosen)

        trial.set_zone('deck', hand + deck)
        trial.set_zone('grave', grave)
        return trial, {'hand': hand, 'deck': deck, 'grave': grave, 'lost': lost, 'hold': hold}

    def _correct_provisional_reshuffle_grades(self, state, cards, deck, missing, zones, trigger_owners, inventory):
        """Correct a provisional draw's base grade only with independently verified permanent detail."""
        permanent = inventory.confirmed_permanent_copies
        if (self.unread_formation_cards == 0 or not inventory.verified_offhand_forms
                or not isinstance(permanent, Counter)):
            return False
        from gakumas_exam.master import E

        growth_types = E('ProduceCardGrowEffectType')
        independent_growth = {growth_types[kind] for kind in ('LessonAdd', 'LessonReduce', 'CostReduce', 'CostAdd')}
        remaining = defaultdict(list)
        for form in zones['deck']:
            remaining[form[0]].append(form)
        observed_families = Counter(wire for zone in zones.values() for wire, _, _ in zone)
        native_families = Counter(card['card_id'] for card in cards.values())
        spent = {state['cards'][index]['guid'] for index in state['play_log']}
        for (wire, old_grade, custom), count in missing.items():
            owned = permanent.get((wire, old_grade), 0)
            if (count != 1 or custom or observed_families[wire] != 1 or native_families[wire] != 1
                    or not remaining[wire] or type(owned) is not int or owned != 0):
                return False
            (_, grade, observed_custom), = remaining[wire]
            if (observed_custom or not 0 <= grade < old_grade
                    or ('deck', wire, grade) not in inventory.verified_offhand_forms
                    or len(self.rules.cards.get((wire, grade), ())) != 1):
                return False
            candidates = [cards[guid] for guid in deck if cards[guid]['card_id'] == wire]
            if len(candidates) != 1:
                return False
            card, = candidates
            guid = card['guid']
            if (not guid.startswith('gen-') or guid in trigger_owners or guid in spent
                    or card['base_upgrade'] != old_grade
                    or any(card[key] for key in ('play_count', 'custom_override', 'customize_counts', 'tmp_upgrade',
                                                 'support_upgrades', 'stamina_specify', 'se', 'fixed_order',
                                                 'move_used_in_turn'))):
                return False
            for key in card['affect_grow']:
                growth = self.rules.master.get('ProduceCardGrowEffect', key)
                if growth is None or growth['effectType'] not in independent_growth:
                    return False
            if any(growth['effectType'] not in independent_growth for growth in card['grow_after']):
                return False
            card['base_upgrade'] = grade
        return True

    def _apply_lesson_draw_customizations(self, source, forms, draw_ids, tracked_ids, inventory):
        from gakumas_exam.native import master_path

        customs = {guid: (form, inventory.customizations[form])
                   for form, guid in zip(forms, draw_ids, strict=True)
                   if guid not in tracked_ids and form in inventory.customizations}
        if not customs:
            return source
        saved = json.loads(source.export_json())
        for card in saved['cards']:
            if card['guid'] in customs:
                form, evidence = customs[card['guid']]
                try:
                    verified = self.rules._opening_customization(*form, evidence)
                except ValueError:
                    return None
                card['custom_override'] = [[key, count] for key, count in verified.items()]
        return type(source)(master_path(self.rules.master), json.dumps(saved))

    def _reconcile_confirmed_draw_enthusiasm(self, before, frame, trial, snapshot, observed):
        from .idol_road_status import VisibleStatus

        if (before.plan_type is not PlanType.ANOMALY or not isinstance(observed, tuple) or len(observed) != 2
                or (trial.score, trial.stamina, trial.block) != (frame.score, frame.stamina, frame.genki)
                or any(not isinstance(row, VisibleStatus) or row.kind != 'status' or row.card_id is not None
                       or row.debuff or row.faint or row.alternatives or row.unit is not None
                       or type(row.value) is not int or row.value < 0 or row not in frame.status_slots for row in observed)
                or len({row.slot for row in observed}) != 2):
            return None
        typed = {row.effect_type: row for row in observed}
        if typed.keys() != {_DRAW_ENTHUSIASM, _DRAW_ENTHUSIASM_ADDITIVE}:
            return None
        active, additive = typed[_DRAW_ENTHUSIASM], typed[_DRAW_ENTHUSIASM_ADDITIVE]
        # A duplicate HUD effect is not an independent reading of the native owner.
        kinds = _hiro_effect_kinds()
        if (sum(kinds.get(row.effect_type) == ('enthusiastic', 'value') for row in frame.status_slots) != 1
                or sum(row.effect_type == _DRAW_ENTHUSIASM_ADDITIVE for row in frame.status_slots) != 1
                or active.value == 0 or type(active.turns) is not int or active.turns < 1 or additive.turns is not None):
            return None
        effects = snapshot['status']['effects']
        native_active = [row for row in effects if row['cls'] == 'EnthusiasticStatusEffect']
        native_additive = [row for row in effects if row['cls'] == 'EnthusiasticAdditiveStatusEffect']
        if len(native_active) != 1 or len(native_additive) != 1:
            return None
        native, = native_active
        modifier, = native_additive
        turns = self.rules.uiobs._turns(native)
        if (native.get('trig') or modifier.get('trig') or not native.get('limited')
                or turns != active.turns or modifier['value'] != additive.value):
            return None
        # Preserve the native duration, additive value, cumulative counters and any item effects.
        _read_status_slots(trial, (active,), effects)
        return active.value - native['value'], turns

    def _match_hajime_draw_cost_growth(self, before, action, frame, previous, source, draws, costs, **proof):
        def is_growth_reading(value):
            return (type(value) is int or (isinstance(value, tuple) and len(value) == 2
                    and all(type(amount) is int for amount in value) and value[0] == -value[1] < 0))

        if (not isinstance(costs, Mapping) or not costs
                or any(type(slot) is not int or not 0 <= slot < len(draws) or not is_growth_reading(value)
                       for slot, value in costs.items())):
            return None
        deck = source.zone('deck')
        possibilities = {}
        for slot, cid in enumerate(draws):
            if (form := self._hajime_draw_form(cid)) is None:
                return None
            copies = [guid for guid in deck if source.card_info(guid)[:2] == form]
            if len(copies) > 1:
                possibilities[slot] = copies
        if possibilities.keys() != costs.keys():
            return None
        accepted = None
        for guids in product(*possibilities.values()):
            if len(set(guids)) != len(guids):
                continue
            choices = dict(zip(possibilities, guids, strict=True))
            step = self._match_hajime_unseen_turn_draw(
                before, action, frame, previous, confirmed_genki=None, confirmed_draw_cost_growth=costs,
                draw_choices=choices, **proof)
            if step is not None:
                candidate, self.candidate = self.candidate, None
                if accepted is not None:
                    return None
                accepted = step, candidate, self.observed_delta
        if accepted is None:
            return None
        step, self.candidate, self.observed_delta = accepted
        return step

    def _ordinary_draw_cost_growth(self, trial, card):
        from gakumas_exam.master import E

        wire, grade, _ = trial.card_info(card['guid'])
        definition = self.rules.master.get('ProduceCard', wire, grade)
        if definition is None or definition['costType'] or definition['forceStamina']:
            return None
        grow = E('ProduceCardGrowEffectType')
        signs = {grow['CostAdd']: 1, grow['CostReduce']: -1}
        return sum(signs.get(row['effectType'], 0) * row['value'] for row in card['grow_after'])

    def _match_hajime_lesson_item_draw(self, before, action, frame, held, previous_frame):
        """Verify a same-form draw from the first mental play after reaching 13 concentration."""
        if (self.exam.get('produce') != 'produce-003' or not self.exam.get('lesson')
                or previous_frame is None or previous_frame.frame_id != before.snapshot_id
                or frame.frame_id == previous_frame.frame_id or frame.turns != previous_frame.turns
                or frame.attribute != previous_frame.attribute or not frame.end_available
                or self.choice_receipts or self.move_deck or not frame.playable):
            return None
        old = before.state
        played = next(card for card in old.deck.hand if card.instance_id == action.card_instance_id)
        survivors = tuple(card for card in old.deck.hand if card.instance_id != played.instance_id)
        kept = [card.instance_id for card in survivors]
        visible = tuple(card.card_id for card in survivors) + (played.card_id,)
        drawn_slot = len(survivors)
        if (frame.hand != visible or frame.hand == previous_frame.hand or held.zone('hand') != kept
                or action.source_slot in previous_frame.estimated_upgrade_slots
                or drawn_slot in frame.estimated_upgrade_slots
                or frame.stamina != held.stamina or frame.stamina >= old.stamina
                or frame.score != held.score or frame.genki <= held.block):
            return None

        concentration = _observed_fields(frame).get('concentration')
        if concentration is None or concentration <= held.lesson_buff or 'concentration' in _observed_fields(previous_frame):
            return None
        item = 'enchant-p_item_effect_01-3-163-0-enc01'

        def remaining(engine):
            effects = json.loads(engine.export_json())['status']['effects']
            uses = [trigger['limit_count'] for effect in effects if (trigger := effect.get('trig'))
                    and trigger['enchant_id'] == item]
            return uses[0] if len(uses) == 1 else None

        if remaining(self.native) != 1:
            return None
        source = self.native.clone()
        wire, grade = source.card_info(played.instance_id)[:2]
        if tuple(self.rules.cards.get((wire, grade), ())) != (played.card_id,):
            return None
        deck = source.zone('deck')
        copies = [guid for guid in deck if source.card_info(guid)[:2] == (wire, grade)]
        if len(copies) > 1 or not deck or not copies and self.unread_formation_cards == 0:
            return None
        if copies:
            drawn, = copies
            deck.remove(drawn)
        else:
            drawn = source.new_card(wire, grade)
        source.set_zone('deck', [drawn, *deck])
        correction = concentration - held.lesson_buff
        source.override_status('LessonBuffStatusEffect', False, source.lesson_buff + correction)
        trial = self._fork(before, action, frame, source=source)
        if (isinstance(trial, NativeChoice) or trial.zone('hand') != [*kept, drawn]
                or trial.current_turn != self.native.current_turn or remaining(trial) != 0):
            return None
        step = self._match(before, action, frame, trial, learned=int(not copies), require_observed_agreement=True)
        if step is not None:
            self.observed_delta.update(concentration=correction, hajime_lesson_item_consumed=1)
        return step

    def _match_confirmed_same_turn(self, before, action, frame, predicted, previous_frame):
        if action.kind is not ActionKind.PLAY_CARD:
            return None
        if (self.exam.get('produce') == 'produce-008' and frame.end_available and not predicted.ended
                and predicted.current_turn == self.native.current_turn and predicted.remain_turn == frame.turns
                and len(frame.hand) > len(predicted.zone('hand'))):
            # A bonus draw can also occur when the engine kept the turn.
            # Bind it from the same observed pools as a recovered held turn.
            step = self._match_held_draw(before, action, frame, predicted, previous_frame)
            if step is not None:
                return step
        step = self._match_same_turn_upgrades(before, action, frame, predicted, previous_frame)
        if step is None:
            if (self.exam.get('produce') == 'produce-008' and frame.end_available and frame.hand
                    and not predicted.ended and predicted.current_turn == self.native.current_turn
                    and predicted.remain_turn == frame.turns == before.state.turns_remaining
                    and previous_frame is not None and previous_frame.frame_id == before.snapshot_id
                    and frame.frame_id != previous_frame.frame_id and frame.attribute == previous_frame.attribute
                    and frame.turns == previous_frame.turns):
                # A projected trigger may draw an extra card that never
                # appears. Keep every surviving hand instance and put back
                # only the simulated draws that came from the deck.
                survivors = [c for c in before.state.deck.hand if c.instance_id != action.card_instance_id]
                hand = predicted.zone('hand')
                extra = hand[len(survivors):]
                if (extra and tuple(c.card_id for c in survivors) == frame.hand
                        and hand[:len(survivors)] == [c.instance_id for c in survivors]
                        and set(extra) <= set(self.native.zone('deck'))):
                    predicted.set_zone('hand', hand[:len(survivors)])
                    predicted.set_zone('deck', extra + predicted.zone('deck'))
                    # The confirmed play and exact remaining instances already
                    # identify the action. A simultaneous recovery or bonus can
                    # change HP and score. _match syncs these from the HUD.
                    step = self._match(before, action, frame, predicted)
                elif (extra and len(hand) == len(frame.hand)
                      and hand[:len(survivors)] == [c.instance_id for c in survivors]
                      and action.card_instance_id not in hand
                      and set(extra) <= set(self.native.zone('deck'))
                      and (frame.score, frame.stamina, frame.genki) != (
                          previous_frame.score, previous_frame.stamina, previous_frame.genki)):
                    # The draw can expose an earlier misread under the overlap.
                    # Require the confirmed card to have left and an actual new
                    # card from the deck. Rebind from known instances only.
                    played = next(c for c in before.state.deck.hand if c.instance_id == action.card_instance_id)
                    kept = Counter(c.card_id for c in survivors)
                    visible = Counter(frame.hand)
                    if (visible[played.card_id] <= kept[played.card_id] and kept & visible
                            and frame.hand[-1] in {c.card_id for c in before.state.deck.draw_pile}
                            and self._align_observed_draw(before, frame, predicted, rebind_survivors=True)):
                        step = self._match(before, action, frame, predicted)
        if step is None:
            if not self._confirmed_same_turn_play(before, action, frame, predicted, previous_frame):
                return None
            if self._align_observed_draw(before, frame, predicted, rebind_survivors=True):
                step = self._match(before, action, frame, predicted)
        if step is not None:
            self.observed_delta['hand_rebound'] = 1
        return step

    def _match_played_upgrade(self, before, action, frame, predicted, previous_frame):
        # An overlapping card can conceal its promotion mark. After SELECT has
        # been confirmed, the known draw and visible effects can distinguish it.
        if (action.kind is not ActionKind.PLAY_CARD or previous_frame is None
                or previous_frame.frame_id != before.snapshot_id or frame.frame_id == previous_frame.frame_id
                or action.source_slot in previous_frame.explicit_upgrade_slots or not frame.end_available
                or frame.turns != previous_frame.turns or frame.attribute != previous_frame.attribute
                or predicted.current_turn != self.native.current_turn or self.choice_receipts or self.move_deck):
            return None
        played = action.card_instance_id
        survivors = {card.instance_id for card in before.state.deck.hand} - {played}
        uncovered = self.exam.get('produce') == 'produce-008' and len(frame.hand) == len(survivors)
        if set(predicted.zone('hand')) != survivors or (not uncovered and len(frame.hand) <= len(survivors)):
            return None
        status = _observed_fields(frame)
        modeled = _native_observed_statuses(predicted, json.loads(predicted.export_json())['status']['effects'])
        if not any(modeled[key] != value for key, value in status.items()):
            return None

        wire, grade = self.native.card_info(played)[:2]
        forms = self.rules.cards.get((wire, grade + 1), ())
        source = self.native.clone()
        if len(forms) != 1 or not self._upgrade_observed_card(source, played, forms[0]):
            return None
        token, = (token for token, bound in self.actions.items() if bound == action)
        if token not in map(tuple, source.legal_actions()):
            return None
        try:
            trial = self._fork(before, action, frame, observed_draws=True, source=source)
        except ValueError as error:
            if str(error) != 'idol_road_native_effect_not_implemented':
                raise
            return None
        eligible = survivors | set(self.native.zone('deck')) | set(self.native.zone('grave'))
        if isinstance(trial, NativeChoice) or trial.current_turn != self.native.current_turn:
            return None
        hand = set(trial.zone('hand'))
        if uncovered:
            # When a five-card row opens up, both the grade of the spent
            # card and the identity of a covered neighbour can be corrected.
            # Use the visible costs and status changes, not predicted points.
            prior = _observed_fields(previous_frame)
            actual = _native_observed_statuses(trial, json.loads(trial.export_json())['status']['effects'])
            if (hand != survivors or (trial.stamina, trial.block) != (frame.stamina, frame.genki)
                    or not any(key in prior and prior[key] != value and modeled[key] != value
                               and actual[key] == value for key, value in status.items())
                    or any(actual[key] != value for key, value in status.items())
                    or not self._align_observed_draw(before, frame, trial, rebind_survivors=True)):
                return None
        elif not survivors < hand <= eligible:
            return None
        step = self._match(before, action, frame, trial, require_observed_agreement=not uncovered)
        if step is not None:
            self.observed_delta['played_card_grade'] = 1
        return step

    def _match_same_turn_upgrades(self, before, action, frame, predicted, previous_frame):
        played = action.card_instance_id
        hand = predicted.zone('hand')
        if (not frame.explicit_upgrade_slots or predicted.ended or not frame.end_available or played in hand
                or previous_frame is None or previous_frame.frame_id != before.snapshot_id
                or previous_frame.frame_id == frame.frame_id or previous_frame.attribute != frame.attribute
                or frame.turns != previous_frame.turns or frame.turns != predicted.remain_turn
                or len(hand) != len(frame.hand)):
            return None
        refs = self._cards(predicted, before.state, frame.hand)
        visible = Counter(frame.hand)
        missing = visible - Counter(refs[guid].card_id for guid in hand)
        explicit = Counter(frame.hand[slot] for slot in frame.explicit_upgrade_slots)
        if not missing or missing - explicit:
            return None

        # Synchronize instances only when the hand agrees by family.
        families = Counter(self._base_card_id(cid) for cid in frame.hand)
        if families != Counter(self._base_card_id(refs[guid].card_id) for guid in hand):
            return None
        survivors = set(self.native.zone('hand')) & set(hand)
        retained = [card for card in before.state.deck.hand if card.instance_id != played]
        kept = len(retained)
        stable_prefix = (hand[:kept] == [card.instance_id for card in retained]
                         and tuple(self._base_card_id(card.card_id) for card in retained) ==
                         tuple(self._base_card_id(cid) for cid in frame.hand[:kept]))
        stable_survivors = stable_prefix and kept == len(hand)
        # The same action may draw and upgrade a card. _observed_draw_prefix
        # has already selected the original instances, including base grades.
        drawn = (stable_prefix and kept < len(hand) and self.exam.get('produce') in ('produce-007', 'produce-008')
                 and set(hand[kept:]) <= set(self.native.zone('deck')))
        if stable_survivors or drawn:
            # Use Hiro's _order_hand, never infer a covered sibling's grade.
            siblings = {base for cid in missing if families[base := self._base_card_id(cid)] > 1}
            if (drawn or siblings) and all(
                    slot in frame.explicit_upgrade_slots and slot not in frame.estimated_upgrade_slots
                    for slot, cid in enumerate(frame.hand) if self._base_card_id(cid) in siblings):
                return self._match_hif_turn_hand(before, action, frame, predicted, set(), allow_swaps=False)
        if not stable_survivors and not self._confirmed_same_turn_play(before, action, frame, predicted, previous_frame):
            return None
        old_grave = set(self.native.zone('grave')) & set(predicted.zone('grave'))
        if not stable_survivors and missing.keys() & {refs[guid].card_id for guid in (*predicted.zone('deck'), *old_grave)}:
            return None  # An existing upgraded copy can explain the visible draw.
        trial = predicted.clone()
        for cid in missing:
            base = self._base_card_id(cid)
            if cid == base or families[base] != 1:
                return None
            matches = [guid for guid in survivors if self._base_card_id(refs[guid].card_id) == base]
            if len(matches) != 1 or not self._upgrade_observed_card(trial, matches[0], cid):
                return None
        return self._match(before, action, frame, trial)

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

    def _confirmed_same_turn_play(self, before, action, frame, predicted, previous_frame):
        if action.kind is not ActionKind.PLAY_CARD or predicted.current_turn != self.native.current_turn:
            return False
        old = before.state
        played = next(card for card in old.deck.hand if card.instance_id == action.card_instance_id)
        genki_matches = frame.genki == predicted.block
        resources = frame.stamina, frame.genki
        if (frame.stamina != predicted.stamina
                or frame.hand.count(played.card_id) >= sum(card.card_id == played.card_id for card in old.deck.hand)):
            return False
        paid = resources != (old.stamina, old.genki)
        scored = frame.score != old.score and frame.score == predicted.score
        if genki_matches and (paid or scored):
            return True
        if (frame.turns != old.turns_remaining or action.card_instance_id in predicted.zone('hand')
                or previous_frame is None or previous_frame.frame_id != before.snapshot_id
                or previous_frame.frame_id == frame.frame_id or previous_frame.attribute != frame.attribute
                or frame.score != predicted.score):
            return False
        # Some cards pay in status turns or add stacks without changing HP,
        # block or score. Verify these against HUD reads on both sides of the play.
        before_status = _observed_fields(previous_frame)
        after_status = _observed_fields(frame)
        common = before_status.keys() & after_status.keys()
        snapshot = json.loads(predicted.export_json())
        effects = snapshot['status']['effects']
        # A reduced Genki gain can round up in the game where Hiro rounds it down.
        # In that case the gain alone cannot confirm the play. Use the status evidence below.
        if not genki_matches and not (
                frame.genki == predicted.block + 1 and predicted.block > old.genki
                and any(effect['cls'] == 'BlockAddDownStatusEffect' for effect in effects)
                and any(row.effect_type == 'ProduceExamEffectType_ExamBlockAddDown' and not row.faint
                        for row in frame.status_slots)):
            return False
        expected = _native_observed_statuses(predicted, effects)
        comparisons = [(before_status[key], after_status[key], getattr(old, key), expected[key]) for key in common]
        if previous_frame.status_slots and frame.status_slots:
            kinds = _hiro_effect_kinds()
            before_slots = _visible_status_readouts(previous_frame.status_slots, kinds)
            after_slots = _visible_status_readouts(frame.status_slots, kinds)
            if (paired := before_slots.keys() & after_slots.keys()):
                old_model = _native_status_readouts(self.rules.uiobs, json.loads(self.native.export_json()))
                new_model = _native_status_readouts(self.rules.uiobs, snapshot)
                comparisons.extend((before_slots[key], after_slots[key], old_model[key], new_model[key])
                                   for key in paired & old_model.keys() & new_model.keys())
        return (all((observed_before, observed_after) == (model_before, model_after)
                    for observed_before, observed_after, model_before, model_after in comparisons)
                and any(observed_before != observed_after for observed_before, observed_after, _, _ in comparisons))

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
        covered_draw = (self.exam['produce'] == 'produce-008' and same_turn
                        and len(frame.hand) >= len(predicted_hand) and frame.estimated_upgrade_slots)
        hif_draw = self.exam['produce'] in ('produce-007', 'produce-008') and confirmed_draw and limit == 0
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
        for card_id in frame.hand:
            observed = next((guid for guid in pool if refs[guid].card_id == card_id), None)
            if observed is None:
                card = self.rules.kernel.cards[card_id]
                upgraded = card.base_card_id not in (None, card_id)
                wire_id, grade = _wire_card(self.rules.kernel, card_id, upgraded, native=True)
                observed = predicted.new_card(wire_id, grade)
                learned += 1
            else:
                pool.remove(observed)
            hand.append(observed)
        if learned:
            predicted.set_zone('hand', hand)
            predicted.set_zone('deck', pool)
        return learned

    def _match_hif_turn_hand(self, before, action, frame, predicted, eligible_grave, *, allow_swaps=True):
        """Let Hiro match by official ID and then adjust the dealt copies' support grades."""
        from types import SimpleNamespace

        track = hiro_module('sim.track')
        forms = {cid: form for form, ids in self.rules.cards.items() for cid in ids}
        if any(cid not in forms for cid in frame.hand):
            return None
        visible = [(forms[cid][0], forms[cid][1] if slot not in frame.estimated_upgrade_slots
                    and (not forms[cid][1] or slot in frame.explicit_upgrade_slots) else None)
                   for slot, cid in enumerate(frame.hand)]
        trial = predicted.clone()
        grave = trial.zone('grave')
        zones = {'hand': trial.zone('hand'), 'deck': trial.zone('deck'),
                 'grave': [guid for guid in grave if guid in eligible_grave]}
        env = SimpleNamespace(rx=trial, zones=zones,
                              cards={guid: f'{wire}@{up}' for guid, wire, up, _ in trial.cards_info()})
        notes = []
        if not track._match(env, visible):
            if not allow_swaps:
                return None
            # Mirror SimTracker._advance: try the draw pile before discards,
            # keeping the just-played instance outside the swap pool.
            if track._swap_in(env, [wire for wire, _ in visible], notes) is None:
                return None
            swapped = iter(zones['grave'])
            trial.set_zone('grave', [next(swapped) if g in eligible_grave else g for g in grave])
            trial.set_zone('deck', zones['deck'])
            trial.set_zone('hand', zones['hand'])
        track._order_hand(env, visible, notes)
        trial.set_zone('hand', zones['hand'])
        step = self._match(before, action, frame, trial)
        if step is not None:
            self.observed_delta['hand_rebound'] = 1
        return step

    def _match_confirmed_turn_draw(self, before, action, frame, predicted, previous_frame, confirmed_card):
        if (self.exam['produce'] not in ('tower', 'produce-007', 'produce-008')
                or predicted.ended or not frame.end_available or not frame.hand
                or previous_frame is None or previous_frame.frame_id != before.snapshot_id
                or frame.frame_id == previous_frame.frame_id
                or frame.turns != previous_frame.turns - 1 or frame.turns != before.state.turns_remaining - 1
                or predicted.remain_turn != frame.turns or predicted.current_turn != self.native.current_turn + 1):
            return None
        hand = predicted.zone('hand')
        played = action.card_instance_id
        if (len(hand) != len(frame.hand) or (action.kind is not ActionKind.END_TURN
                and (action.kind is not ActionKind.PLAY_CARD or not confirmed_card or played in hand))):
            return None

        # Hiro searches tracked piles by official card identity. Use the action
        # projection to distinguish prior cards or this effect's new discards.
        old_hand = set(self.native.zone('hand'))
        old_ids = {guid for guid, *_ in self.native.cards_info()}
        grave = predicted.zone('grave')
        new_discards = sorted((guid for guid in grave if guid != played and (guid in old_hand or guid not in old_ids)),
                              key=lambda guid: guid not in old_ids)
        eligible_grave = (set(grave) & set(self.native.zone('grave'))).union(new_discards)
        if self.exam['produce'] in ('produce-007', 'produce-008'):
            return self._match_hif_turn_hand(before, action, frame, predicted, eligible_grave)
        pool = hand + predicted.zone('deck') + sorted(eligible_grave)
        refs = self._cards(predicted, before.state, frame.hand)
        visible = Counter(frame.hand)
        missing = visible - Counter(refs[guid].card_id for guid in pool)
        trial = predicted.clone()
        for cid in missing.elements():
            base = self._base_card_id(cid)
            if cid == base or visible[base]:
                return None
            matches = [guid for guid in pool if guid != played and refs[guid].card_id == base]
            if len(matches) != 1:
                return None
            if not self._upgrade_observed_card(trial, matches[0], cid):
                return None
        if not self._align_observed_draw(before, frame, trial, extra_discards=new_discards):
            return None
        step = self._match(before, action, frame, trial)
        if step is not None:
            self.observed_delta['hand_rebound'] = 1
        return step

    def _align_observed_draw(self, before, frame, predicted, *, rebind_survivors=False, extra_discards=(),
                             held_draw=False):
        """Bind the visible hand from tracked pools after the action resolves."""
        hand, deck = predicted.zone('hand'), predicted.zone('deck')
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
            full_hif_draw = (self.exam['produce'] in ('produce-007', 'produce-008') and len(frame.hand) >= 3
                             and frame.frame_id != before.snapshot_id
                             and frame.turns == before.state.turns_remaining - 1)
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
        grave = predicted.zone('grave')
        older_discards = set(self.native.zone('grave'))
        for cid in missing.elements():
            guid = next((guid for guid in deck if refs[guid].card_id == cid), None)
            if guid is not None:
                deck.remove(guid)
            else:
                if held_draw and self.exam.get('produce') != 'produce-008':
                    return False
                matches = [guid for guid in grave if guid in older_discards and refs[guid].card_id == cid]
                if held_draw and len({refs[guid].semantic_key for guid in matches}) != 1:
                    return False
                if not matches:
                    matches = [guid for guid in extra_discards if guid in grave and refs[guid].card_id == cid]
                    if len({refs[guid].semantic_key for guid in matches}) > 1:
                        return False
                if not matches:
                    return False
                guid = matches[0]
                if shortfall or held_draw:
                    # Only an older discard can reappear. Return any simulated
                    # draw to the deck and leave the just-played card spent.
                    grave.remove(guid)
                else:
                    grave[grave.index(guid)] = replaced.pop()
            kept.append(guid)
        predicted.set_zone('hand', kept)
        predicted.set_zone('deck', deck + replaced)
        predicted.set_zone('grave', grave)
        return True

    def observe_confirmed_audition_zones(self, before, action, frame, zones):
        """Bind a confirmed draw to the actual card piles without inventing copies."""
        if (self.exam.get('lesson') or self.unread_formation_cards != 0
                or action.kind is not ActionKind.PLAY_CARD or frame.frame_id == before.snapshot_id
                or frame.turns != before.state.turns_remaining - 1 or not frame.end_available
                or frame.estimated_upgrade_slots or Counter(zones['hand']) != Counter(frame.hand)):
            return None
        trial = self._fork(before, action, frame, observed_draws=True)
        if (isinstance(trial, NativeChoice) or trial.ended or trial.remain_turn != frame.turns
                or trial.current_turn != self.native.current_turn + 1 or action.card_instance_id in trial.zone('hand')):
            return None
        refs = self._cards(trial, before.state)
        pools = {zone: trial.zone(zone) for zone in zones}
        current = {zone: Counter(refs[guid].card_id for guid in pool) for zone, pool in pools.items()}
        seen = {zone: Counter(cards) for zone, cards in zones.items()}
        if (sum(current.values(), Counter()) != sum(seen.values(), Counter())
                or any(current[zone] != seen[zone] for zone in ('lost', 'hold'))):
            return None
        if action.card_instance_id in pools['grave']:
            played = refs[action.card_instance_id].card_id
            if seen['grave'][played] < current['grave'][played]:
                return None

        assigned = {}
        remaining = defaultdict(list)
        needed = {}
        for zone in ('hand', 'deck', 'grave'):
            needed[zone] = seen[zone].copy()
            assigned[zone] = []
            for guid in pools[zone]:
                card_id = refs[guid].card_id
                if needed[zone][card_id]:
                    assigned[zone].append(guid)
                    needed[zone][card_id] -= 1
                else:
                    remaining[card_id].append(guid)
        for card_id, copies in remaining.items():
            if len({refs[guid].semantic_key for guid in copies}) != 1:
                return None
            for zone in assigned:
                for _ in range(needed[zone][card_id]):
                    assigned[zone].append(copies.pop(0))
        for zone, guids in assigned.items():
            trial.set_zone(zone, guids)
        return self._match(before, action, frame, trial, require_observed_agreement=True)

    def observe_confirmed_audition_turn_count(self, before, action, frame, *, schedule_turn, schedule_types,
                                             observed_turn_boundary=False):
        """Keep the verified action and bind the observed absolute turn and remainder."""
        from gakumas_exam.native import master_path

        if (self.exam.get('lesson') or action.kind is not ActionKind.PLAY_CARD
                or schedule_turn not in (before.state.turn, before.state.turn + 1)
                or schedule_turn == before.state.turn and not observed_turn_boundary
                or frame.frame_id == before.snapshot_id
                or frame.turns != before.state.turns_remaining or not frame.end_available
                or not frame.hand or frame.estimated_upgrade_slots):
            return None
        trial = self._fork(before, action, frame, observed_draws=True)
        if (isinstance(trial, NativeChoice) or trial.ended or trial.current_turn != before.state.turn + 1
                or trial.remain_turn != frame.turns - 1 or trial.block != frame.genki
                or action.card_instance_id not in trial.zone('grave') + trial.zone('lost')):
            return None
        snapshot = json.loads(trial.export_json())
        snapshot['extra_turn'] += schedule_turn - before.state.turn
        snapshot['current_turn'] = schedule_turn
        snapshot['remain_turn'] = frame.turns
        attrs = {'Vo': 1, 'Da': 2, 'Vi': 3}
        if schedule_types and len(schedule_types) == frame.turns and all(attr in attrs for attr in schedule_types):
            if attrs[schedule_types[0]] != ATTRIBUTES.index(frame.attribute) + 1:
                return None
            snapshot['turn_types'][schedule_turn - 1:] = [attrs[attr] for attr in schedule_types]
        trial = type(trial)(master_path(self.rules.master), json.dumps(snapshot))
        return self._match(before, action, frame, trial)

    def observed_grades(self, before, frame, grades, *, visible_titles):
        """Correct visible grades without replacing the physical card instances."""
        from gakumas_exam.native import master_path

        rx = self.native.clone()
        slots = {slot: guid for guid, slot in before.card_slots}
        corrections = {}
        for slot, grade in grades.items():
            guid = slots[slot]
            wire, old_grade = rx.card_info(guid)[:2]
            if tuple(self.rules.cards.get((wire, grade), ())) != (frame.hand[slot],):
                return None
            if grade == old_grade:
                continue
            rx.set_card_upgrade(guid, grade)
            if (difference := grade - rx.card_info(guid)[1]) != 0:
                corrections[guid] = difference
        if corrections:
            # Hiro's mutator only changes support grades. A red illustration
            # in an acquisition grid can be mistaken for a permanent plus.
            visible_bases = {slots[i] for i in visible_titles if grades.get(i) == 0}
            state = json.loads(rx.export_json())
            for card in state['cards']:
                if (difference := corrections.get(card['guid'])) is None:
                    continue
                learned = self.unread_formation_cards != 0 and card['guid'].startswith('gen-')
                base_misread = (
                    self.exam.get('produce') in ('produce-007', 'produce-008')
                    and card['guid'] in visible_bases
                    and card['guid'].startswith('formation:') and card['base_upgrade'] == 1 and difference == -1
                    and not (card['tmp_upgrade'] or card['support_upgrades'] or card['custom_override']
                             or card['customize_counts']))
                if (not (learned or base_misread) or card['play_count'] or card['base_upgrade'] + difference < 0):
                    return None
                card['base_upgrade'] += difference
            rx = type(rx)(master_path(self.rules.master), json.dumps(state))
        if any(rx.card_info(slots[slot])[1] != grade for slot, grade in grades.items()):
            return None
        step = self._match(before, None, frame, rx)
        return step.request if step is not None else None

    def observed_position(self, before, frame):
        """Rebuild a visible position reached without committing the pending action."""
        if frame.drinks != before.drink_slots:
            return None
        if frame.turns == before.state.turns_remaining:
            rx = self.native.clone()
            refs = self._cards(rx, before.state, frame.hand)
            pool = rx.zone('hand') + rx.zone('deck')
            retained = tuple(refs[g].card_id for g in rx.zone('hand'))
            late_deal = (self.exam['produce'] == 'produce-008' and frame.end_available
                         and 0 < len(retained) < len(frame.hand) and frame.hand[:len(retained)] == retained
                         and (frame.score, frame.genki) == (before.state.score, before.state.genki))
            grave = rx.zone('grave') if late_deal else []
            hand = []
            for cid in frame.hand:
                guid = next((guid for guid in pool if refs[guid].card_id == cid), None)
                if guid is None:
                    # Hiro prefers hand/deck before matching a revealed card
                    # from the discard pile. Never copy it or replay the effect.
                    matches = [g for g in grave if refs[g].card_id == cid]
                    if len({refs[g].semantic_key for g in matches}) != 1:
                        return None
                    guid = matches[0]
                    grave.remove(guid)
                else:
                    pool.remove(guid)
                hand.append(guid)
            rx.set_zone('hand', hand)
            rx.set_zone('deck', pool)
            if late_deal:
                rx.set_zone('grave', grave)
        elif frame.turns == before.state.turns_remaining - 1:
            rx = self._fork(before, None, frame, observed_draws=True)
            if isinstance(rx, NativeChoice):
                return None
            self._align_observed_draw(before, frame, rx)
        else:
            return None
        step = self._match(before, None, frame, rx)
        return step.request if step is not None else None

    def reobserve(self, observed):
        if self.candidate is None or self.candidate[1] is not None or self.candidate[2].request != observed:
            raise ValueError('idol_road_native_observation_mismatch')
        self.native = self.candidate[3]
        self.candidate = None

    def _match(self, before, action, frame, predicted, *, learned=0, unseen_created=0, require_observed_agreement=False,
               recovered_item_uses=None):
        if predicted.ended or predicted.remain_turn != frame.turns:
            return None
        refs = self._cards(predicted, before.state, frame.hand)
        hand = tuple(refs[guid] for guid in predicted.zone('hand'))
        if Counter(card.card_id for card in hand) != Counter(frame.hand):
            return None
        slots = bind_tower_slots(hand, frame.hand)
        order = tuple(guid for guid, _ in slots)
        predicted.set_zone('hand', list(order))
        expected_drinks = tuple(pair for pair in before.drink_slots
                                if action is None or action.kind is not ActionKind.USE_DRINK
                                or pair[0] != action.source_slot)
        if frame.drinks != expected_drinks and action is not None and action.kind is ActionKind.USE_DRINK:
            # When the game closes the gap after a drink, the same remaining
            # bottles can appear one slot earlier. Keep their order and IDs.
            expected_drinks = tuple(enumerate(cid for _, cid in expected_drinks))
        if frame.drinks != expected_drinks or predicted.drinks != [self.rules.drink_forms[c] for _, c in frame.drinks]:
            return None
        state = before.state
        attrs = tuple(ATTRIBUTES[i - 1] for i in predicted.turn_types[predicted.current_turn - 1:])
        if attrs and len(attrs) < predicted.remain_turn:
            attrs += (attrs[-1],) * (predicted.remain_turn - len(attrs))
        if not attrs or attrs[0] != frame.attribute:
            return None
        statuses = _observed_fields(frame)
        native_status = json.loads(predicted.export_json())['status']
        effects = native_status['effects']
        model_values = {'score': predicted.score, 'stamina': predicted.stamina, 'genki': predicted.block,
                        **_native_observed_statuses(predicted, effects)}
        observed_delta = {key: value - model_values[key] for key, value in (
            ('score', frame.score), ('stamina', frame.stamina), ('genki', frame.genki), *statuses.items())
            if value != model_values[key]}
        if require_observed_agreement and observed_delta:
            return None
        self.observed_delta = observed_delta
        _read_resources(predicted, frame.score, frame.stamina, frame.genki, dict(frame.statuses), effects,
                        status_slots=frame.status_slots)
        unread = self.unread_formation_cards
        if self.move_deck and (self.move_deck.snapshot, self.move_deck.action) == (before.snapshot_id, action):
            learned += len(self.move_deck.new_forms)
        unread = unread + unseen_created - learned if unread is not None and unread >= learned else None
        deck = DeckBelief(tuple(refs.values()), tuple(refs[guid] for guid in order),
            *(tuple(refs[guid] for guid in predicted.zone(zone)) for zone in ('deck', 'grave', 'lost', 'hold')),
            knowledge=DeckKnowledge.UNKNOWN if unread != 0 else DeckKnowledge.KNOWN_COMPOSITION)
        passion = state.passion
        if before.plan_type is PlanType.ANOMALY:
            model_statuses = self.rules.uiobs.statuses(json.loads(predicted.export_json()))
            passion = sum(value for kind, value, _ in model_statuses if kind == 'enthusiastic')
        after_state = replace(state, deck=deck, turn=predicted.current_turn, turns_remaining=frame.turns,
            stamina=frame.stamina, genki=frame.genki, score=frame.score, drinks=tuple(c for _, c in frame.drinks),
            actions_remaining=max(0, self.rules.uiobs._extra_actions(native_status) + predicted.remaining_actions),
            good_impression_turns=predicted.review, motivation=predicted.aggressive,
            concentration=statuses.get('concentration', model_values['concentration']),
            good_condition_turns=statuses.get('good_condition_turns', model_values['good_condition_turns']),
            full_power=statuses.get('full_power', model_values['full_power']), passion=passion,
            **_turn_fields(attrs[:frame.turns], self.multipliers))
        after = replace(before, snapshot_id=frame.frame_id, state=after_state, card_slots=slots, drink_slots=frame.drinks,
                        decision_kind=DecisionKind.LIVE)
        step = BattleStep(after, frame.score - state.score, False, ())
        self.candidate = (before.state, action, step, predicted, unread, recovered_item_uses)
        return step

    def observe_transition(self, before, action, step):
        if self.candidate is None or self.candidate[:3] != (before, action, step):
            raise ValueError('idol_road_native_receipt_mismatch')
        self.creation_receipt = None
        self.native = self.candidate[3]
        self.unread_formation_cards = self.candidate[4]
        self.recovered_item_uses = self.candidate[5] or {}
        self.rules.items.extend((wire, wire) for wire in self.recovered_item_uses)
        self.candidate = None
        self.choice_receipts.clear()
        self.move_deck = None
        self.moved_to_hand = frozenset()

    def observe_result(self, before, action, result):
        """Ranking is an authoritative receipt even if the modeled final score differs."""
        try:
            fork = self._fork(before, action, None)
        except (RuntimeError, ValueError):
            return ExamResult(**result), None
        if isinstance(fork, NativeChoice):
            return ExamResult(**result), None
        if fork.ended:
            self.native = fork
        self.choice_receipts.clear()
        self.move_deck = None
        self.moved_to_hand = frozenset()
        return ExamResult(**result), fork.score if fork.ended else None
