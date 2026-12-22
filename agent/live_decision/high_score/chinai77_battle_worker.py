"""Isolated Rule 77 search over the current public HIF position."""
from __future__ import annotations

import sys
import json
import random
import importlib.util
from pathlib import Path
from functools import cache
from collections import defaultdict

_ZONES = ('hand', 'deck', 'grave', 'lost', 'hold')
_WORLDS = 5
_ROUNDS = {'AUDITION_MID1': 'Audition Mid1', 'AUDITION_MID2': 'Audition Mid2', 'AUDITION_FINAL': 'Audition Final'}


class Unsupported(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


def _deck(master, position):
    deck = []
    for zone in _ZONES:
        for card in position[zone]:
            wire, grade = card['id'], card['u']
            base = grade - card['tmp'] - len(card['supports'])
            require(0 <= base <= grade and (wire, grade) in master.cards and (wire, base) in master.cards,
                    'card_not_in_rule77')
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
    from GakumasCLI.engine.card_data import greedy_select_policy, resolve_card_customizes

    effect = master.effects.get(menu['effect'])
    require(effect is not None, 'unknown_choice_effect')
    observed = menu['cards']
    # core_effects.h takes the positive minimum if specified, otherwise the maximum.
    minimum, maximum = menu['minimum'], menu['maximum']
    count = min(minimum or maximum, maximum, len(observed))
    require(0 < count and minimum <= count, 'unknown_choice_count')
    templates = _deck(master, {z: observed if z == 'hand' else [] for z in _ZONES})
    rows = []
    for candidate, card in zip(observed, templates, strict=True):
        card.update(number=candidate['number'], current_upgrade_count=candidate['u'],
                    dynamic_grow_effect_ids=candidate.get('g', []))
        resolved = resolve_card_customizes(card, master.cards[candidate['id'], candidate['u']],
                                           master.customizes, master.grow_effects)
        rows.append(dict(card=card, resolved_card=resolved))
    picker = greedy_select_policy(master.cards)
    chosen = picker(rows, effect, effect.get('produceCardSearchId'), count)
    return dict(rule=picker.rule_name, numbers=[row['card']['number'] for row in chosen])


def _new_position(master, position):
    from GakumasCLI.scenario import hif
    from GakumasCLI.engine.card_data import greedy_select_policy
    from GakumasCLI.scenario.exam_session import ExamLoading, ProduceState, SegmentConfig, open_exam

    exam, num = position['exam'], position['num']
    produce, idol, step = exam['produce'], exam['idol'], exam['step']
    # Hiro labels R2 like its second-round encoder. The HIF difficulty row is the final.
    if produce == 'produce-008' and step == 'AUDITION_MID2':
        step = 'AUDITION_FINAL'
    require((produce, step) in hif.ROUND_LABELS and idol == 'i_card-kcna-3-014'
            and exam['plan'] == hif.plan_type_for_idol_card(master.master_dir, idol), 'unsupported_exam')
    catalog = master.audition_catalog
    key = hif.difficulty_id_for_idol_card(master.master_dir, idol)
    difficulty = catalog.difficulty(key, step, produce)
    config_id = difficulty['produceExamBattleConfigId']
    crit = catalog.criteria(config_id)
    limit = int(catalog.battle_configs[config_id]['turn'])
    require(crit == dict(enumerate(exam['crit'], 1)) and 1 <= exam['turn'] <= exam['limit']
            and len(exam['types']) == exam['limit'] and all(t in (1, 2, 3) for t in exam['types']),
            'exam_master_mismatch')
    require(all(d in master.drinks for d in position['drinks']), 'unknown_drink')
    # The screen supplies the actual scoring multipliers. The campaign builder would
    # require unobserved training parameters and a campaign seed to calculate them.
    config = SegmentConfig(segment_id=f'{key}:{step}', segment_type=_ROUNDS[step], limit_turn=limit,
                           score_cap=None, parameter_type=None, seed=1, audition_parameter_values=crit,
                           audition_permils=dict(enumerate(exam['permil'], 1)), final_audition=step == 'AUDITION_FINAL',
                           gimmick_group_id=difficulty.get('produceExamGimmickEffectGroupId'),
                           upgrade_tiers=set(master.cards), drink_ids=tuple(position['drinks']))
    state = ProduceState(stamina=num['stamina'], max_stamina=num['max_stamina'], deck_cards=_deck(master, position),
                         item_enchant_ids=[], plan_type=exam['plan'])
    loading = ExamLoading(master, state, config)
    require(not loading.state.unresolved_effects, 'unsupported_card_effect')
    loading.deck.select_policy = greedy_select_policy(master.cards)
    loading.deck.select_choices = []
    battle = open_exam(loading)
    return battle, limit


def _align_cards(view, position):
    """Rebind by per-copy number, not observe_import's first (id, grade) match."""
    deck, g, ctx = view.deck, view.g, view.deck._ctx
    by_number = {c['number']: c for zone in _ZONES for c in getattr(deck, zone)}
    require(len(by_number) == sum(len(position[z]) for z in _ZONES), 'opening_changed_deck')
    order = 0
    g.d_move_fired = g.d_n_grow_registry = 0
    for zone in _ZONES:
        pile = []
        for card in position[zone]:
            order += 1
            entry = by_number[order]
            require(entry['produce_card_id'] == card['id'], 'wrong_card_instance')
            entry.update(temporary_upgrade_count=card['tmp'], support_upgrade_ids=card['supports'])
            deck.refresh_card(entry)
            require(entry['current_upgrade_count'] == card['u'], 'wrong_card_upgrade')
            slot = entry['_slot']
            if card['moved']:
                g.d_move_fired |= 1 << slot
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


def _phase_counts(record, phases, trigger):
    """Translate Hiro's sparse per-phase pairs into Rule 77's TES fields."""
    counts = {}
    for phase, count in trigger['phases']:
        require(phase in phases and phase in (23, 25, 44, 52, 53) and phase not in counts
                and type(count) is int and count >= 0, 'unknown_trigger_counter')
        counts[phase] = count
    # 23 and 25 share one slot in 77, but only 25 resets on turn change.
    require(not {23, 25} <= phases, 'unknown_trigger_counter')
    record.phase_count = counts.get(23, counts.get(25, 0))
    if 44 in phases:
        # Rust checks the count again after each play. A half-resolved
        # post-play trigger is not a decision point representable by 77.
        require(trigger['after_seen'] == counts.get(44, 0), 'unknown_trigger_counter')
    record.has_interval44 = 44 in counts
    record.interval44_count = counts.get(44, 0)
    record.interval52_count = counts.get(52, 0)
    record.interval53_count = counts.get(53, 0)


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
        record.limit_count = trigger['limit']
        record.limit_count_in_turn = trigger['per_turn']
        record.spent_in_turn = trigger['per_turn'] - trigger['left']
        record.remaining_turns, record.passing_turn_start = trigger['turn'], trigger['passing']
        record.status_change_fired_turn = layout.NONE_I64
    st.n_tes = st.n_active_enchants = len(triggers)


def _modifiers(view, position):
    from GakumasCLI.native import layout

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
        row.until_turn = st.turn + duration - 1 if duration >= 0 else layout.NONE_I64
    for end_turn, queue in enumerate((st.effect_timer_queue, st.end_turn_timer_queue)):
        grouped = defaultdict(list)
        for left, eid, end in position['timers']:
            if end == end_turn:
                grouped[st.turn + left].append(ctx.sid(eid))
        require(len(grouped) <= len(queue.turn), 'timer_limit')
        queue.n = len(grouped)
        for index, (turn, effects) in enumerate(grouped.items()):
            require(len(effects) <= len(queue.ids[index]), 'timer_effect_limit')
            queue.turn[index], queue.nids[index] = turn, len(effects)
            for i, effect in enumerate(effects):
                queue.ids[index][i] = effect


def _align(view, position, limit):
    from GakumasCLI.native import layout

    _align_cards(view, position)
    st = view.g.st
    st.play_count = position['exam_plays']
    st.consumed_stamina = position['counters']['totalConsumeStamina']
    st.block_consumption_sum = position['counters']['blockConsumptionSumCount']
    st.current_turn_total_add_parameter = position['counters']['currentTurnTotalAddParameter']
    view.g.d_generated_card_count = position['generated']
    st.n_turn_start_hand_numbers = 0
    st.parameter_buff_passing_turn_start = position['passing'].get('ParameterBuffStatusEffect', False)
    st.parameter_buff_multiple_per_turn = st.parameter_buff_multiple_until_turn != layout.NONE_I64
    if st.parameter_buff_multiple_per_turn and not position['passing']['ParameterBuffMultiplePerTurnStatusEffect']:
        st.parameter_buff_multiple_fresh_turn = st.turn
    layers = defaultdict(list)
    for key, value, turns in position['status']:
        if key in ('lesson_buff', 'review', 'aggressive', 'full_power_point', 'parameter_buff', 'parameter_buff_multiple'):
            continue
        if key in ('anti_debuff', 'stamina_consumption_down_fix', 'block_add_down_fix'):
            setattr(st, key, int(value))
        elif key == 'extra_turn':
            st.extra_turns = int(value)
        elif key in ('stamina_consumption_down', 'stamina_consumption_add', 'block_restriction', 'slump'):
            require(turns > 0, 'unknown_modifier_time')
            setattr(st, key, True)
            setattr(st, key + '_until_turn', st.turn + turns - 1)
            if key == 'stamina_consumption_add':
                st.stamina_consumption_add_active_from_turn = st.turn
        elif key in ('lesson_buff_multiple', 'review_multiple', 'lesson_parameter_multiple'):
            expiry = st.turn + turns - 1 if turns > 0 else 2147483647
            row = [float(value), expiry, None]
            if key == 'lesson_parameter_multiple':
                row += [len(layers[key]) + 1, round(1000 * value)]
            layers[key].append(row)
        else:
            raise Unsupported('unsupported_modifier')
    require(st.extra_turns + limit == position['exam']['limit'], 'exam_duration_mismatch')
    for key, values in layers.items():
        layout._pack_tuple_list(values, getattr(st, key + '_layers'), key)
        setattr(st, key, 1.0 + sum(row[0] for row in values))
    _triggers(view, position)
    _modifiers(view, position)


def _shuffle(view, seed):
    rng = random.Random(seed)
    rng.shuffle(view.deck.deck)
    view.g.rng = rng.randrange(1, 2**32)


def _battle(master, position):
    from GakumasCLI.scenario.observe_import import SCHEMA, import_observation

    exam, num = position['exam'], position['num']
    battle, limit = _new_position(master, position)
    statuses = {key: int(value if key != 'parameter_buff_multiple' else turns)
                for key, value, turns in position['status'] if key in
                ('lesson_buff', 'review', 'aggressive', 'full_power_point', 'parameter_buff', 'parameter_buff_multiple')}
    statuses.update(stance=position['stance'][0], stance_step=position['stance'][1])
    import_observation(battle, dict(schema=SCHEMA, turn=exam['turn'], turn_parameter_types=exam['types'],
                                    score=num['score'], stamina=num['stamina'], block=num['block'],
                                    playable=num['playable'], turn_play_count=num['plays'], statuses=statuses))
    battle.edit(_align, position, limit)
    return battle


@cache
def _planner():
    spec = importlib.util.spec_from_file_location('chinai77_search', Path(__file__).with_name('chinai77_search.py'))
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    return planner


def _set_parts(view, parts):
    view.g.st.score_vocal, view.g.st.score_dance, view.g.st.score_visual = parts


def search(master, solver, position):
    battle = _battle(master, position)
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
