"""Map the author's rule-77 setup_shot reference to actual Hiro inventory rows."""
from __future__ import annotations

from itertools import product

from agent.live_decision.hiro_runtime import hiro_module

from .chinai77_formation import MemoryBranches, memory_abilities
from .chinai77_state_master import customizations

_VO = ('Vo', 'fixed', 20)
_DA = ('Da', 'pct', 2.8)
_VI = ('Vi', 'pct', 2.8)
# Card, grant phase, exact custom branch, HIF trigger, ordinary memory effects.
_MEMORIES = (
    ('p_card-01-men-1_025', 'start', {}, 'p_card-01-men-1_025', (('Da', 'pct', 3.5), _VO, _VI)),
    ('p_card-01-men-2_011', 'mid',
     {'p_card_custom-040_070-g_effect-parameter_buff_turn_add-1-g_effect-parameter_buff_turn_add-3': 2},
     'p_card-01-act-2_059', (_VO, _DA, _VI)),
    ('p_card-01-act-2_001', 'mid', {'p_card_custom-040-g_effect-cost_lesson_buff_reduce-1': 1},
     'p_card-01-act-2_001', (_VO, _DA, ('Vi', 'fixed', 20))),
    ('p_card-01-act-2_059', 'start', {}, 'p_card-01-men-2_035', (_VO, _DA, _VI)),
)
_SUPPORTS = {'s_card-3-0030': (60, 4), 's_card-3-0069': (55, 3), 's_card-2-0007': (50, 4),
             's_card-3-0070': (55, 3), 's_card-3-0099': (40, 0)}
RENTAL = 's_card-3-0064'


def _levels(raw, resolver):
    for source in (raw, raw['card']):
        for field in ('cz', 'customize', 'customizes'):
            if source.get(field):
                return dict(customizations(source[field]))
    return resolver.resolve(raw['card'], raw.get('customized'), raw.get('effect'))


def _memory_fit(raw, spec, formation, advisor, resolver):
    cid, timing, expected, trigger, ordinary = spec
    card = raw['card']
    normalized = formation.normalize_memory(raw)
    try:
        levels = _levels(raw, resolver)
    except (LookupError, TypeError, ValueError):
        levels = None
    abilities = memory_abilities(raw, advisor)
    try:
        enchants = advisor.tracker.memory_enchants(abilities) if abilities is not None else None
    except (LookupError, TypeError, ValueError):
        enchants = None
    actual = normalized['params']
    hits = sum(actual.get(axis, {}).get(key) == value for axis, key, value in ordinary)
    enchant = f'enchant-p_ef-hif_memory-{trigger}-enc02'
    matches = dict(upgrade=card.get('upgrade') == 1, phase=raw.get('timing') == timing,
                   branch=levels == expected, trigger=enchant in (enchants or ()), attributes=hits)
    # The author provides a fixed lineup, not weights for substitute cards.
    # Compare copies of the same ID only. Never project the requested branch
    # or grant phase onto a different copy.
    quality = formation.memory_quality(normalized, profile='sense_spotlight')[0]
    rank = (matches['upgrade'], matches['phase'], matches['branch'], levels is not None, enchants is not None)
    info = dict(card_id=cid, timing=raw.get('timing'), upgrade=card.get('upgrade'), customize=levels,
                enchants=enchants, matched=matches)
    return rank, quality, raw, info


def reference_memories(inventory, advisor, plan):
    formation = hiro_module('brain.formation')
    resolver = MemoryBranches(advisor.tracker)
    rows = inventory['entries'] if isinstance(inventory, dict) else inventory
    pools, missing = [], []
    for spec in _MEMORIES:
        candidates = [_memory_fit(raw, spec, formation, advisor, resolver) for raw in rows
                      if (raw.get('card') or {}).get('card_id') == spec[0] and not raw.get('suspect')
                      and raw.get('timing') in ('start', 'mid') and 'cell' in raw and 'slot' in raw
                      and isinstance(raw.get('stats'), dict)]
        if not candidates:
            missing.append(spec[0])
            continue
        best = max(c[0] for c in candidates)
        pools.append([c for c in candidates if c[0] == best])
    if missing:
        return None, missing

    def compare(combo):
        enchants = {e for _, _, _, row in combo for e in row['enchants'] or ()}
        targets = {f'enchant-p_ef-hif_memory-{spec[3]}-enc02' for spec in _MEMORIES}
        return (len(enchants & targets), sum(c[3]['matched']['trigger'] for c in combo),
                sum(c[3]['matched']['attributes'] for c in combo), sum(c[1] for c in combo))

    chosen = max(product(*pools), key=compare)
    # Let Hiro construct the actual picker keys, signatures and positions.
    # Its uniqueness test must still use the *whole* inventory.
    result = formation.select_memories([c[2] for c in chosen], plan=plan['idol']['plan'], profile=plan['profile'])
    picks = {row['card_id']: row for row in result['chosen']}
    counts = formation._core_counts(rows)
    for _, _, raw, row in chosen:
        picks[row['card_id']].update(formation._inventory_position(raw, counts))
    result['chosen'] = [picks[spec[0]] for spec in _MEMORIES]
    result['cards'] = [row['card_id'] for row in result['chosen']]
    result.update(set=plan['memory']['set'], method='chinai77', reference=[c[3] for c in chosen])
    return result, []


def reference_support(inventory, plan):
    select = hiro_module('brain.support_select')
    cards = select.normalize_inventory(inventory)['cards']
    own = {c['support_card_id']: c for c in cards if c.get('level') and c['support_card_id'] in _SUPPORTS}
    missing = [k for k in _SUPPORTS if k not in own]
    if missing:
        return None, missing
    with select.using(plan['main_attr'], plan['idol']['plan']):
        result = select.evaluate([own[k] for k in _SUPPORTS] +
                                 [dict(support_card_id=RENTAL, level=60, rental=True)])
    if not result['valid'] or len(result['cards']) != 6:
        return None, [c['support_card_id'] for c in result['plan_mismatch']]
    cards = result.pop('cards')
    result.update(set=plan['support']['set'], main_attr=plan['main_attr'], own=cards[:5],
                  rental=cards[-1], rental_estimated=True, method='chinai77', reference={
                      k: dict(level=own[k]['level'], rank=own[k].get('breaks'), expected_level=level,
                              expected_rank=rank) for k, (level, rank) in _SUPPORTS.items()})
    return result, []


def apply_reference(plan, supports, memories, advisor):
    for kind, inventory, choose in [('support', supports, reference_support), ('memory', memories, reference_memories)]:
        if inventory is None:
            continue  # Manual slots stay under the user's control.
        selected, missing = choose(inventory, advisor, plan) if kind == 'memory' else choose(inventory, plan)
        if selected is None:
            reason = '未找到参考编成中的 ' + ', '.join(missing)
            if advisor.strict:
                advisor.blocked('formation', reason)
            advisor.issue('formation', reason)
            continue
        plan[kind] = selected
        advisor.details.setdefault('lineup', {})[kind] = selected['reference']
    plan.pop('guide_check', None)


def prefer_rental(scorer):
    """Preserve Hiro's exclusions and tiebreakers, prefer 0064 amongst real offers."""
    def score(row):
        value = scorer(row)
        if value is None:
            return None
        wanted = (row.get('card') or {}).get('support_card_id') == RENTAL
        return (2 if wanted else 0) + value / (1 + abs(value))

    return score
