"""Assemble the tower exam and its three-star target for the Maa strategies.

Formation and objective semantics follow matto49/hiro-gakumas-hero df0d2ae9,
search/tower.py (AGPL-3.0-or-later). The host owns the floor binding.
"""

from .exam_env import ExamUnsupported

_CONFIG = 'produce_exam_battle_config_id'
_EFFECT = 'produce_exam_gimmick_effect_group_id'
_LIMITS = {('lost_ssr', '<='): 'lost_ssr_max', ('debuffs', '>='): 'debuffs_min'}


class TowerExamUnknown(ExamUnsupported):
    """The selected floor has no usable exam configuration."""


def _floor(loadout):
    from agent.production.bench_bridge import tower

    return tower.layer_exam(loadout['tower_id'], int(loadout['layer']), loadout.get('mechanic')) or {}


def with_initial_cards(cards, idol):
    """The formation omits the idol's opening basics. A saved exam may already include them."""
    if not cards or not idol:
        return cards
    from agent.production.bench_bridge.tower import master

    from .loadout import parse_deck_entry

    existing = {parse_deck_entry(entry)[0] for entry in cards}
    return [*cards, *(card for card in master().idol_initial_cards(idol) if card not in existing)]


def complete_loadout(lo):
    """Preserve observed fields and only fill gaps from the fixed tower table."""
    result = lo.copy()
    exam = dict(lo.get('exam') or {})
    if not all(exam.get(key) for key in (_CONFIG, _EFFECT)):
        bound = _floor(lo).get('exam') or {}
        exam.update({key: value for key, value in bound.items() if value is not None and not exam.get(key)})
        items = list(lo.get('produce_item_ids') or ())
        for item in bound.get('produce_item_ids') or ():
            if item not in items:
                items.append(item)
        result['produce_item_ids'] = items
    if not exam.get(_CONFIG):
        raise TowerExamUnknown(f"偶像之路 {lo.get('tower_id')} 第 {lo.get('layer')} 层缺少考试设置")
    result['exam'] = exam
    result['produce_cards'] = with_initial_cards(list(lo.get('produce_cards') or ()), lo.get('idol_card_id'))
    return result


def objective(lo, rivals=None):
    """Use reported opponent scores first, otherwise each opponent's upper bound."""
    from agent.production.bench_bridge.tower import star_conditions

    scores = rivals or [high for _, high in _floor(lo).get('rivals') or ()]
    target = dict(rivals=sorted(map(int, scores), reverse=True), lost_ssr_max=None, debuffs_min=None)
    for rule in star_conditions(int(lo['layer'])):
        key = _LIMITS.get((rule.get('field'), rule.get('op')))
        if key:
            target[key] = int(rule['value'])
    return target


def tower_env(lo, seed):
    from .exam_env import exam_env

    return exam_env(lo, seed, guid_prefix='card-tower')
