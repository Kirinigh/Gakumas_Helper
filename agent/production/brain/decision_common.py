"""Common cultivation inputs and previews, independent of page execution.

Decision parameters from matto49/hiro-gakumas-hero df0d2ae9
(brain/deciders.py, AGPL-3.0-or-later).
"""

from agent.production import preferences
from agent.production.contracts import Action, Candidate
from agent.production.state.modes import NIA, HAJIME, family
from agent.production.state.produce import ATTRS, FINALS, SELECTION, ProduceState

INTERVAL_DRINK_RESERVE = 200
INTERVAL_REFRESH_MAX = 3
CHANGE_STUDY_DAYS = {(SELECTION, 10), (SELECTION, 17), (FINALS, 1), (FINALS, 4)}


def _is_hajime_nia(mode):
    return family(mode) in (HAJIME, NIA)


def _empty_state(idol, mode):
    """Preview a card without claiming an inventory, badge count or current step."""
    return ProduceState(
        idol_card_id=idol or '', mode=mode if mode == FINALS else SELECTION,
        step=1, stamina=0, max_stamina=0, produce_point=0,
        params=dict.fromkeys(ATTRS, 0), growth_permil=dict.fromkeys(ATTRS, 1000),
        star=0, wappen_left=0,
    )


def _sim_ready():
    if preferences.get('GKH_SIM') == '0':
        return False
    from agent.production.state.master_dir import catalog_path

    try:
        return catalog_path() is not None
    except (OSError, ValueError, RuntimeError):
        return False


def _r1_requirements(ps):
    from agent.production.state.context import _criteria

    return _criteria(ps, FINALS, 7)[1]


def _items(shelf, kind):
    return [item for item in shelf or () if not item.get('purchased') and item.get('kind') == kind]


def _affordable(item, p):
    price = item.get('price')
    return price is not None and price <= p and not item.get('purchased')


def _product(item):
    from agent.production.state.context import card_name, drink_name
    from agent.production.state.knowledge import YARUKI_CARDS, DRINK_CLASSES, drink_class

    if item.get('kind') == 'drink' and (key := item.get('drink_id')):
        info = DRINK_CLASSES[drink_class(key)]
        return drink_name(key), f"{info['label']}（默认 {info['tier']} 档）：{info['note']}"
    if item.get('kind') == 'card' and (key := item.get('card_id')):
        from . import flows
        from .cultivation_policy import active_flow

        if policy := active_flow():
            note = (flows.priority(policy.idol, key) or {}).get('role')
        else:
            note = YARUKI_CARDS.get(key, {}).get('note')
        return card_name(key, item.get('upgrade') or 0), note
    return item.get('name') or '（未识别）', None


def _shop_candidates(shelf, services, p, buy):
    result = []
    for item in shelf:
        name, note = _product(item)
        price = item.get('price')
        facts = {'商品': name, '价格': price, '买后P点': None if price is None else p - price,
                 'SALE': bool(item.get('sale')), '已购': bool(item.get('purchased')), '社区': note}
        result.append(Candidate(Action(buy, {'index': item.get('index')}),
                                preview={k: v for k, v in facts.items() if v is not None}))
    for service, offer in services.items():
        if offer:
            facts = {'服务': service, '价格': offer.get('price'), '可用': offer.get('available', True)}
            result.append(Candidate(Action(buy, {'service': service}), preview=facts))
    return result
