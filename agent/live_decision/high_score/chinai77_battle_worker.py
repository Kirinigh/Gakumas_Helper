"""Public HIF position import and search. The standalone worker remains pinned to Rule 77."""
from __future__ import annotations

import sys
import json
import math
import random
import importlib.util
from ctypes import c_float
from pathlib import Path
from functools import cache
from collections import defaultdict

_ZONES = ('hand', 'deck', 'grave', 'lost', 'hold')
_WORLDS = 5
_DEFAULT_IDOL = 'i_card-kcna-3-014'
_ROUNDS = {'AUDITION_MID1': 'Audition Mid1', 'AUDITION_MID2': 'Audition Mid2', 'AUDITION_FINAL': 'Audition Final'}
_TIMED = {
    'lesson_buff_gain_multiple': 'lesson_buff_additive_multiple',
    'parameter_buff_gain_multiple': 'parameter_buff_additive_multiple',
    'aggressive_gain_multiple': 'aggressive_additive_multiple',
    'review_gain_multiple': 'review_additive_multiple',
    'lesson_buff_gain_fix': 'lesson_buff_additive_fix',
    'aggressive_gain_fix': 'aggressive_additive_fix',
    'parameter_buff_gain_fix': 'parameter_buff_additive_fix',
    'enthusiastic_gain_permil': 'enthusiastic_multiple_permil',
}
_MULTIPLES = ('lesson_buff_multiple', 'review_multiple', 'lesson_parameter_multiple')


class Unsupported(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


def _count(value, minimum=0):
    return type(value) is int and minimum <= value < 2**63


def _deck(master, position):
    deck = []
    for zone in _ZONES:
        for card in position[zone]:
            wire, grade = card['id'], card['u']
            # Hiro can confirm the hand's upgrade without knowing which support fired.
            anonymous = zone == 'hand'
            require(_count(grade) and _count(card['tmp']) and isinstance(card['supports'], (list, tuple))
                    and all(isinstance(support, str) and (support or anonymous) for support in card['supports']),
                    'invalid_card_grade')
            base = grade - card['tmp'] - len(card['supports'])
            require(0 <= base <= grade and (wire, grade) in master.cards and (wire, base) in master.cards,
                    'card_not_in_exam_master')
            custom = card.get('c', [])
            row = master.cards[wire, base]
            require(len({cid for cid, _ in custom}) == len(custom)
                    and all(type(n) is int and n > 0 and (cid, n) in master.customizes
                            and cid in row.get('produceCardCustomizeIds', ()) for cid, n in custom)
                    and sum(n for _, n in custom) <= (row.get('maxCustomizeCount') or 1), 'customization_rule_mismatch')
            require(all(g in master.grow_effects for g in card.get('g', [])), 'unknown_card_modifier')
            deck.append(dict(produce_card_id=wire, base_upgrade_count=base,
                             customizes=[dict(id=cid, customize_count=n) for cid, n in custom]))
    return deck


def select_cards(master, menu):
    """The same picker as GakumasCLI.scenario.hif_live, with the actual panel's candidates."""
    from GakumasCLI.engine import card_data
    from GakumasCLI.engine.card_data import greedy_select_policy, resolve_card_customizes

    effect = master.effects.get(menu['effect'])
    require(effect is not None, 'unknown_choice_effect')
    observed = menu['cards']
    # core_effects.h takes the positive minimum if specified, otherwise the maximum.
    minimum, maximum = menu['minimum'], menu['maximum']
    numbers = [card['number'] for card in observed]
    require(_count(minimum) and _count(maximum) and minimum <= maximum
            and all(_count(n, 1) for n in numbers) and len(set(numbers)) == len(numbers), 'invalid_choice_menu')
    count = min(minimum or maximum, maximum, len(observed))
    require(0 < count and minimum <= count, 'unknown_choice_count')
    templates = _deck(master, {z: observed if z == 'hand' else [] for z in _ZONES})
    rows = []
    for candidate, card in zip(observed, templates, strict=True):
        card.update(number=candidate['number'], current_upgrade_count=candidate['u'],
                    dynamic_grow_effect_ids=candidate.get('g', []))
        # Keep the choice prompt in the same order as ExamLoading for this runtime.
        if hasattr(card_data, 'customizes_in_order'):
            card['customizes'] = card_data.customizes_in_order(master.cards, candidate['id'], card['customizes'])
        resolved = resolve_card_customizes(card, master.cards[candidate['id'], candidate['u']],
                                           master.customizes, master.grow_effects)
        rows.append(dict(card=card, resolved_card=resolved))
    picker = greedy_select_policy(master.cards)
    chosen = picker(rows, effect, effect.get('produceCardSearchId'), count)
    return dict(rule=picker.rule_name, numbers=[row['card']['number'] for row in chosen])


def _support_plan(master, position, hif):
    """Use the confirmed six-card lineup. Never infer an unidentified source from the tier."""
    if 'support_cards' not in position:
        require(position.get('turn_used_supports') is None, 'missing_support_roster')
        return [], None
    rows = position['support_cards']
    require(isinstance(rows, list) and len(rows) == 6 and all(
        isinstance(row, dict) and set(row) == {'support_card_id', 'permil'}
        and isinstance(row['support_card_id'], str) and row['support_card_id']
        and _count(row['permil']) and row['permil'] <= 1000 for row in rows), 'invalid_support_roster')
    keys = [row['support_card_id'] for row in rows]
    require(len(set(keys)) == len(keys), 'invalid_support_roster')
    resolved, unknown = hif.resolve_support_cards(master, rows)
    require(not unknown and [r['support_row_id'] for r in resolved] == keys, 'support_master_mismatch')
    used = position.get('turn_used_supports')
    if used is not None:
        require(isinstance(used, list) and all(s in keys for s in used)
                and len(set(used)) == len(used), 'invalid_support_usage')
    active = [s for card in position['hand'] for s in card['supports']]
    require(all(s in keys or s == '' for s in active), 'unbound_support_upgrade')
    if used is None or '' in active:
        # An observed upgrade can have no visible source. Disable further rolls
        # for this turn only. The native turn transition clears the consumed set.
        used = keys
    require(set(active) - {''} <= set(used), 'support_usage_conflict')
    return resolved, used


def _enable_supports(battle, resolved):
    """Finish the new, not-yet-cloned round descriptor before the next native edit."""
    rd = battle._round.rd
    require(rd.n_supports == len(resolved), 'support_count_mismatch')
    for i, (entry, config, deck) in enumerate(zip(resolved, battle.config.eligible_supports,
                                                 battle.deck.eligible_supports, strict=True)):
        expect = entry['support_row_id']
        require(config['support_row_id'] == deck['support_row_id'] == expect
                and rd.supports[i].row == battle._round.ctx.sid(expect), 'support_order_mismatch')
        rd.supports[i].permil = config['permil'] = deck['permil'] = entry['permil']


def _new_position(master, position, *, idol=_DEFAULT_IDOL):
    from GakumasCLI.scenario import hif
    from GakumasCLI.engine.card_data import greedy_select_policy
    from GakumasCLI.scenario.exam_session import ExamLoading, ProduceState, SegmentConfig, open_exam

    exam, num = position['exam'], position['num']
    produce, step = exam['produce'], exam['step']
    # Hiro labels R2 like its second-round encoder. The HIF difficulty row is the final.
    if produce == 'produce-008' and step == 'AUDITION_MID2':
        step = 'AUDITION_FINAL'
    require((produce, step) in hif.ROUND_LABELS and exam['idol'] == idol
            and exam['plan'] == hif.plan_type_for_idol_card(master.master_dir, idol), 'unsupported_exam')
    catalog = master.audition_catalog
    key = hif.difficulty_id_for_idol_card(master.master_dir, idol)
    difficulty = catalog.difficulty(key, step, produce)
    config_id = difficulty['produceExamBattleConfigId']
    crit = catalog.criteria(config_id)
    limit = int(catalog.battle_configs[config_id]['turn'])
    require(crit == dict(enumerate(exam['crit'], 1)) and _count(exam['turn'], 1)
            and _count(exam['limit'], exam['turn']) and len(exam['types']) == exam['limit']
            and all(type(t) is int and t in (1, 2, 3) for t in exam['types'])
            and len(exam['permil']) == 3 and all(_count(value, 1) for value in exam['permil']),
            'exam_master_mismatch')
    require(all(_count(num[name]) for name in ('score', 'stamina', 'max_stamina', 'plays', 'playable', 'block'))
            and num['stamina'] <= num['max_stamina'], 'invalid_resources')
    require(all(d in master.drinks for d in position['drinks']), 'unknown_drink')
    supports, used = _support_plan(master, position, hif)
    # The screen supplies the actual scoring multipliers. The campaign builder would
    # require unobserved training parameters and a campaign seed to calculate them.
    config = SegmentConfig(segment_id=f'{key}:{step}', segment_type=_ROUNDS[step], limit_turn=limit,
                           score_cap=None, parameter_type=None, seed=1, audition_parameter_values=crit,
                           audition_permils=dict(enumerate(exam['permil'], 1)), final_audition=step == 'AUDITION_FINAL',
                           gimmick_group_id=difficulty.get('produceExamGimmickEffectGroupId'),
                           upgrade_tiers=set(master.cards), drink_ids=tuple(position['drinks']),
                           eligible_supports=[dict(row, permil=0) for row in supports])
    state = ProduceState(stamina=num['stamina'], max_stamina=num['max_stamina'], deck_cards=_deck(master, position),
                         item_enchant_ids=[], plan_type=exam['plan'])
    loading = ExamLoading(master, state, config)
    require(not loading.state.unresolved_effects, 'unsupported_card_effect')
    loading.deck.select_policy = greedy_select_policy(master.cards)
    loading.deck.select_choices = []
    battle = open_exam(loading)
    if supports:
        # The disposable initial deal must not roll support upgrades. The public
        # hand is imported next and only *future* simulated draws use these rates.
        _enable_supports(battle, supports)
    return battle, limit, used


def _restore_moves(state, moved):
    """Layout 22 uses one uint64; layout 27 uses a word array for up to 256 slots."""
    bits = state.d_move_fired
    words = [0] * (1 if isinstance(bits, int) else len(bits))
    require(len(words) in (1, 4) and len(words) * 64 == len(state.cards), 'unsupported_move_layout')
    for slot in moved:
        require(type(slot) is int and 0 <= slot < len(state.cards), 'wrong_card_slot')
        word, offset = divmod(slot, 64)
        words[word] |= 1 << offset
    if isinstance(bits, int):
        state.d_move_fired = words[0]
    else:
        bits[:] = words


def _align_cards(view, position):
    """Rebind by per-copy number, not observe_import's first (id, grade) match."""
    deck, g, ctx = view.deck, view.g, view.deck._ctx
    by_number = {c['number']: c for zone in _ZONES for c in getattr(deck, zone)}
    require(len(by_number) == sum(len(position[z]) for z in _ZONES), 'opening_changed_deck')
    order = 0
    moved = []
    g.d_n_grow_registry = 0
    for zone in _ZONES:
        pile = []
        for card in position[zone]:
            order += 1
            entry = by_number[order]
            require(entry['produce_card_id'] == card['id'], 'wrong_card_instance')
            # Hiro's empty symbol represents a confirmed tier without a source ID.
            entry.update(temporary_upgrade_count=card['tmp'], support_upgrade_ids=[s or None for s in card['supports']])
            deck.refresh_card(entry)
            require(entry['current_upgrade_count'] == card['u'], 'wrong_card_upgrade')
            slot = entry['_slot']
            require(type(card['moved']) is bool, 'invalid_move_flag')
            if card['moved']:
                moved.append(slot)
            target = g.cards[slot]
            custom = sorted((ctx.s(target.customize_id[i]), target.customize_count[i]) for i in range(target.n_customizes))
            require(custom == sorted(map(tuple, card.get('c', ()))), 'customization_import_mismatch')
            grows = card.get('g', [])
            target.has_grows, target.n_grows = bool(grows), len(grows)
            if grows:
                require(len(grows) <= len(target.grows), 'too_many_growths')
                reg = g.d_grow_registry[g.d_n_grow_registry]
                g.d_has_grow_registry = 1
                g.d_n_grow_registry += 1
                reg.number, reg.n = target.number, len(grows)
                for i, growth in enumerate(grows):
                    reg.ids[i] = target.grows[i] = ctx.sid(growth)
            pile.append(entry)
        setattr(deck, zone, pile)
    _restore_moves(g, moved)


def _phase_counts(record, phases, trigger):
    """Translate Hiro's sparse per-phase pairs into native trigger fields."""
    counts = {}
    for phase, count in trigger['phases']:
        require(type(phase) is int and phase in phases and phase in (23, 25, 44, 52, 53, 59) and phase not in counts
                and _count(count), 'unknown_trigger_counter')
        counts[phase] = count
    # These phases share one counter. Only 25 resets on turn change.
    require(len({23, 25, 59} & phases) <= 1, 'unknown_trigger_counter')
    record.phase_count = counts.get(23, counts.get(25, counts.get(59, 0)))
    if 44 in phases:
        # Rust checks the count again after each play. A half-resolved
        # post-play trigger is not a decision point representable by 77.
        require(trigger['after_seen'] == counts.get(44, 0), 'unknown_trigger_counter')
    record.has_interval44 = 44 in counts
    record.interval44_count = counts.get(44, 0)
    record.interval52_count = counts.get(52, 0)
    record.interval53_count = counts.get(53, 0)


def _enchant_duration(turns, missing):
    # UIObs uses -1 for both permanent effects. Only trigger durations are
    # optional integers in the native layout: the turn-end code skips NONE.
    require(_count(turns, -1), 'invalid_enchant_duration')
    return missing if turns == -1 else turns


def _repeat_expiry(turn, duration):
    # Card-play repeats have an explicit infinite deadline. Passing NONE
    # instead would make the next card discard the effect as already expired.
    require(_count(duration, -1) and duration <= 2**63 - turn, 'invalid_repeat_duration')
    return -1 if duration == -1 else turn + duration - 1


def _triggers(view, position):
    """Restore active triggers and remaining uses without firing opening item effects a second time."""
    from GakumasCLI.native import layout

    st, ctx = view.g.st, view.deck._ctx
    master = view._session.master
    triggers = position['triggers']
    require(len(triggers) <= len(st.tes) and not st.n_tes, 'unsupported_opening_trigger')
    for i, trigger in enumerate(triggers):
        eid = trigger['id']
        enchant = master.enchants[eid]
        effects = trigger['effects']
        require(enchant['produceExamTriggerId'] == trigger['trigger'] and effects == enchant['produceExamEffectIds'],
                'enchant_rule_mismatch')
        phases = {p['number'] for p in master.triggers[trigger['trigger']]['phaseTypes']}
        record = st.tes[i]
        _phase_counts(record, phases, trigger)
        record.enchant_id = st.active_enchants[i] = ctx.sid(eid)
        record.trigger = ctx.sid(trigger['trigger'])
        record.origin = record.owner_card = -1
        require(len(effects) <= len(record.effect_ids), 'unsupported_enchant_size')
        record.n_effect_ids = len(effects)
        for j, effect in enumerate(effects):
            record.effect_ids[j] = ctx.sid(effect)
        total, per_turn, left = trigger['limit'], trigger['per_turn'], trigger['left']
        require(_count(total, -1) and _count(per_turn, -1) and _count(left, -1)
                and ((per_turn == -1 and left == -1) or 0 <= left <= per_turn), 'invalid_trigger_limit')
        record.limit_count = total
        record.limit_count_in_turn = per_turn
        record.spent_in_turn = per_turn - left
        record.remaining_turns = _enchant_duration(trigger['turn'], layout.NONE_I64)
        record.passing_turn_start = trigger['passing']
        record.status_change_fired_turn = layout.NONE_I64
    st.n_tes = st.n_active_enchants = len(triggers)


def _modifiers(view, position):
    st, ctx = view.g.st, view.deck._ctx
    require(len(position['costs']) <= len(st.play_card_cost_changes)
            and len(position['pcount']) <= len(st.effect_play_count_buffs), 'modifier_limit')
    st.n_play_card_cost_changes = len(position['costs'])
    for index, (search, value, remaining) in enumerate(position['costs']):
        row = st.play_card_cost_changes[index]
        row.search_id, row.value, row.remaining = ctx.sid(search), value, remaining
    st.n_effect_play_count_buffs = len(position['pcount'])
    for index, (search, value, remaining, duration) in enumerate(position['pcount']):
        row = st.effect_play_count_buffs[index]
        row.search_id, row.repeat_count, row.remaining_uses = ctx.sid(search), value, remaining
        row.until_turn = _repeat_expiry(st.turn, duration)
    for end_turn, queue in enumerate((st.effect_timer_queue, st.end_turn_timer_queue)):
        grouped = defaultdict(list)
        for left, eid, end in position['timers']:
            require(_count(left) and left < 2**63 - st.turn and type(end) is int and end in (0, 1),
                    'invalid_timer')
            if end == end_turn:
                grouped[st.turn + left].append(ctx.sid(eid))
        require(len(grouped) <= len(queue.turn), 'timer_limit')
        queue.n = len(grouped)
        for index, (turn, effects) in enumerate(grouped.items()):
            require(len(effects) <= len(queue.ids[index]), 'timer_effect_limit')
            queue.turn[index], queue.nids[index] = turn, len(effects)
            for i, effect in enumerate(effects):
                queue.ids[index][i] = effect


def _timed_gains(view, gains, layout):
    """Keep both the current bonus and its per-expiry contributions on subsequent turns."""
    st = view.g.st
    target = st.timed_gain_layers
    require(len(gains) <= len(target.name), 'too_many_gain_kinds')
    target.n = len(gains)
    for i, (key, rows) in enumerate(gains.items()):
        name = _TIMED[key]
        require(len(rows) <= len(target.value[i]), 'too_many_gain_layers')
        target.name[i] = view.deck._ctx.sid(name)
        target.nl[i] = len(rows)
        multiple = key.endswith('_multiple')
        total = 0
        for j, (value, expiry, fresh) in enumerate(rows):
            require(multiple or int(value) == value, 'invalid_gain_amount')
            amount = float(value) if multiple else int(value)
            layout._num_pack(amount, target.value[i][j])
            target.expire[i][j] = expiry
            target.fresh[i][j] = fresh
            total += amount
        setattr(st, name, c_float(1.0 + total).value if multiple else max(0, total))


def _restore_actions(st, position):
    # Updating only the displayed total loses additional plays when the first
    # card is consumed: the native core recomputes it from base and stock.
    total = position['num']['playable']
    base = position.get('playable_base', min(1, total))
    passing = position.get('playable_add_passing', False)
    require(_count(total) and _count(base) and base <= total and type(passing) is bool,
            'invalid_playable_count')
    st.turn_playable_base = base
    st.playable_add_stock = total - base
    st.playable_add_passing = passing


def _align(view, position, limit, used=None):
    from GakumasCLI.native import layout

    _align_cards(view, position)
    if used is not None:
        require(len(used) <= len(view.g.d_turn_used_support_ids), 'too_many_supports')
        view.g.d_n_turn_used_support_ids = len(used)
        for i, sid in enumerate(used):
            view.g.d_turn_used_support_ids[i] = view.deck._ctx.sid(sid)
    st = view.g.st
    _restore_actions(st, position)
    require(_count(position['exam_plays']) and _count(position['generated'])
            and _count(position['counters']['totalConsumeStamina'])
            and _count(position['counters']['blockConsumptionSumCount']), 'invalid_exam_counters')
    st.play_count = position['exam_plays']
    st.consumed_stamina = position['counters']['totalConsumeStamina']
    if hasattr(st, 'turn_consumed_stamina'):
        # No Refine missions are imported in ordinary HIF. A current-turn count
        # must come from the host, never from the cumulative exam total.
        turn_cost = position['counters'].get('currentTurnTotalConsumeStamina')
        if turn_cost is not None:
            require(_count(turn_cost) and turn_cost <= st.consumed_stamina, 'invalid_turn_stamina')
            st.turn_consumed_stamina = turn_cost
    st.block_consumption_sum = position['counters']['blockConsumptionSumCount']
    st.current_turn_total_add_parameter = position['counters']['currentTurnTotalAddParameter']
    view.g.d_generated_card_count = position['generated']
    st.n_turn_start_hand_numbers = 0
    st.parameter_buff_passing_turn_start = position['passing'].get('ParameterBuffStatusEffect', False)
    st.parameter_buff_multiple_per_turn = st.parameter_buff_multiple_until_turn != layout.NONE_I64
    if st.parameter_buff_multiple_per_turn and not position['passing']['ParameterBuffMultiplePerTurnStatusEffect']:
        st.parameter_buff_multiple_fresh_turn = st.turn
    layers, gains = defaultdict(list), defaultdict(list)
    passing = position.get('layer_passing')
    layer_number = 0
    for key, value, turns in position['status']:
        if key in ('lesson_buff', 'review', 'aggressive', 'full_power_point', 'parameter_buff', 'parameter_buff_multiple'):
            continue
        if key in ('anti_debuff', 'stamina_consumption_down_fix', 'block_add_down_fix', 'stamina_recover_add'):
            setattr(st, key, int(value))
        elif key == 'extra_turn':
            st.extra_turns = int(value)
        elif key in ('stamina_consumption_down', 'stamina_consumption_add', 'block_restriction', 'slump'):
            require(turns > 0, 'unknown_modifier_time')
            setattr(st, key, True)
            setattr(st, key + '_until_turn', st.turn + turns - 1)
            if key == 'stamina_consumption_add':
                st.stamina_consumption_add_active_from_turn = st.turn
        elif key in _MULTIPLES or key in _TIMED:
            require(type(turns) is int and (turns == -1 or turns > 0) and math.isfinite(value),
                    'invalid_gain_layer')
            require(passing is None or (layer_number < len(passing) and type(passing[layer_number]) is bool),
                    'unknown_layer_timing')
            fresh = st.turn if passing is not None and not passing[layer_number] else 0
            layer_number += 1
            expiry = st.turn + turns - 1 if turns > 0 else layout.NONE_I64
            if key in _TIMED:
                gains[key].append((value, expiry, fresh))
                continue
            row = [c_float(value).value, expiry if turns > 0 else 2147483647, fresh or None]
            if key == 'lesson_parameter_multiple':
                row += [len(layers[key]) + 1, round(1000 * value)]
            layers[key].append(row)
        else:
            raise Unsupported('unsupported_modifier')
    require(st.extra_turns + limit == position['exam']['limit'], 'exam_duration_mismatch')
    require(passing is None or layer_number == len(passing), 'unknown_layer_timing')
    _timed_gains(view, gains, layout)
    for key, values in layers.items():
        layout._pack_tuple_list(values, getattr(st, key + '_layers'), key)
        factor = 1.0
        for row in values:
            factor = c_float(factor + row[0]).value
        setattr(st, key, factor)
        if key == 'lesson_parameter_multiple':
            st.has__lpm_status_seq = True
            st._lpm_status_seq = len(values)
            st.lesson_parameter_multiple_until_turn = max(row[1] for row in values)
    _triggers(view, position)
    _modifiers(view, position)


def _shuffle(view, seed):
    rng = random.Random(seed)
    rng.shuffle(view.deck.deck)
    view.g.rng = rng.randrange(1, 2**32)


def _battle(master, position, *, idol=_DEFAULT_IDOL):
    from GakumasCLI.scenario.observe_import import SCHEMA, import_observation

    exam, num = position['exam'], position['num']
    battle, limit, used = _new_position(master, position, idol=idol)
    statuses = {key: int(value if key != 'parameter_buff_multiple' else turns)
                for key, value, turns in position['status'] if key in
                ('lesson_buff', 'review', 'aggressive', 'full_power_point', 'parameter_buff', 'parameter_buff_multiple')}
    statuses.update(stance=position['stance'][0], stance_step=position['stance'][1])
    import_observation(battle, dict(schema=SCHEMA, turn=exam['turn'], turn_parameter_types=exam['types'],
                                    score=num['score'], stamina=num['stamina'], block=num['block'],
                                    playable=num['playable'], turn_play_count=num['plays'], statuses=statuses))
    battle.edit(_align, position, limit, used)
    return battle


@cache
def _planner():
    spec = importlib.util.spec_from_file_location('chinai77_search', Path(__file__).with_name('chinai77_search.py'))
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    return planner


def _set_parts(view, parts):
    view.g.st.score_vocal, view.g.st.score_dance, view.g.st.score_visual = parts


def search(master, solver, position, *, idol=_DEFAULT_IDOL, planner=None):
    battle = _battle(master, position, idol=idol)
    exam = position['exam']
    planning = position.setdefault('planning', {})
    planning.setdefault('used', 0)
    score = position['num']['score']
    parts = planning.get('parts') if score else [0, 0, 0]
    known = (isinstance(parts, list) and len(parts) == 3 and all(type(n) is int and n >= 0 for n in parts)
             and sum(parts) == score)
    if known:
        battle.edit(_set_parts, parts)
    legal = set(map(tuple, position['legal']))
    require(legal <= set(battle.legal_actions()), 'host_rule_disagreement')

    def sample_world(world):
        # These are simulation seeds. They never read the game's RNG or actual draws.
        seed = 104729 + 2311 * world + 37 * exam['turn'] + position['exam_plays']
        sample = battle.clone()
        sample.edit(_shuffle, seed)
        return seed, sample

    if planner is None:
        planner = _planner()
        planner.load(Path(sys.argv[1]), master, solver)
    samples = [sample_world(i) for i in range(_WORLDS)]
    paired = [sample_world(i + _WORLDS) for i in range(_WORLDS)]
    reply = planner.decide(master, solver, position, samples, paired, legal, has_parts=known)
    require(reply is not None, 'no_legal_public_prefix')
    return reply


def exam_bonuses(master, brief):
    """Use the same catalogue, rounding and star thresholds as the supplied solver."""
    from GakumasCLI.produce import audition_eval, produce_effects

    stage = brief['stage']
    catalog = master.audition_catalog
    cfg = audition_eval.battle_config(catalog, brief['idol'], stage)
    params = dict(enumerate(brief['parameters'], 1))
    star = produce_effects.star_bonus(stage, brief['star'])
    result = audition_eval.permils(catalog, cfg, params, brief['effect'], star)
    return dict(permil=[result[str(i)] for i in params])


def _bundled_paths(root, executable, paths):
    # The Windows embedded distribution's pythonXY._pth explicitly imports
    # site, overriding -S. Only accept that layout inside this same installation.
    home = Path(executable).resolve().parent
    pth = home / f'python{sys.version_info.major}{sys.version_info.minor}._pth'
    return (home.name == 'python' and pth.is_file()
            and root.resolve() == home.parent / 'data' / 'chinai77' / 'solver77'
            and paths and all(Path(p).is_absolute() and Path(p).resolve().is_relative_to(home) for p in paths))


def _runtime(root):
    require(root.is_absolute() and sys.flags.isolated and sys.flags.no_user_site and sys.dont_write_bytecode
            and (sys.flags.no_site or _bundled_paths(root, sys.executable, sys.path)),
            'runtime_unavailable')
    folder = root / 'build/pick-preflight-upstream'
    ref = json.loads((folder / 'runtime-77.json').read_bytes())
    require(ref['wheel'] == '876146f8f71433af9229eb046a72f4d1160d7e99'
            and ref['mirror'] == 'bab2c70b46b4841958abce35594a2fbdef8611a9', 'runtime_unavailable')
    sys.path.insert(0, str(folder / 'runtime-77'))
    from GakumasCLI import paths
    from GakumasCLI.native import native_session
    from GakumasCLI.native.native_search import NativeSearch
    from GakumasCLI.scenario.exam_session import Master

    library = native_session._lib()
    require(library.exam_rules_version == 77, 'runtime_unavailable')
    return Master.load(paths.MASTER_DIR), NativeSearch(library)


def main():
    try:
        master, solver = _runtime(Path(sys.argv[1]))
    except Exception:
        print(json.dumps(dict(rules=77, reason='runtime_unavailable')), flush=True)
        return
    print(json.dumps(dict(rules=77)), flush=True)
    for raw in sys.stdin:
        try:
            request = json.loads(raw)
            if 'briefing' in request:
                result = exam_bonuses(master, request['briefing'])
            elif 'select' in request:
                result = select_cards(master, request['select'])
            else:
                result = search(master, solver, request)
        except Unsupported as exc:
            result = dict(reason=str(exc))
        except Exception:
            result = dict(reason='unsupported_native_state')
        print(json.dumps(dict(rules=77, **result)), flush=True)


if __name__ == '__main__':
    main()
