"""培育选牌、删换和强化，规则与档位依据 matto49/hiro-gakumas-hero
df0d2ae9 brain/deciders.py (AGPL-3.0-or-later)。

区分卡种、当前可见格、账本确认的张数。排序只引用可见格，绝不根据卡名重建格位。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from functools import cache
from collections import Counter, defaultdict

from .cards import card_view, description_text

if TYPE_CHECKING:
    from agent.production.state.produce import ProduceState

SLEEP_ID = 'p_card-00-acc-0_002'
TIER_RANK = {'S': 3, 'A': 2, 'B': 1}
CHANGE_JUNK_VALUE = 1.0
REDO_EFFECTS = ('e_effect-exam_playable_value_add', 'e_effect-exam_extra_turn')
SIGNATURE_BUFF = {
    'ProduceExamEffectType_ExamCardPlayAggressive': 'やる気',
    'ProduceExamEffectType_ExamReview': '好印象',
    'ProduceExamEffectType_ExamParameterBuff': '好調',
    'ProduceExamEffectType_ExamLessonBuff': '集中',
    'ProduceExamEffectType_ExamConcentration': '強気',
    'ProduceExamEffectType_ExamFullPower': '全力',
}
CULL_TIERS = {
    0: '眠気等トラブル',
    1: '非一次性、不带再動的牌',
    2: '冲突牌 / 纯好印象系',
    3: '初始卡 / 基础卡',
    4: '其余（按价值）',
    5: '核心牌的多余副本',
}
FLOW_CULL = {0: 'トラブル', 1: '基本卡', 2: '冲突卡（主打同プラン另一种 buff）', 3: '可复用、不是这个流派循环件的卡'}


def _base(card_id: str | None) -> dict:
    from agent.production.state.context import catalog

    if card_id:
        try:
            return catalog().card(card_id, 0)
        except (LookupError, RuntimeError, ValueError, TypeError):
            pass
    return {}


def _text(card_id: str | None) -> str:
    try:
        return description_text(_base(card_id).get('produceDescriptions'))
    except (TypeError, ValueError, AttributeError):
        return ''


def _card_label(c: dict) -> str:
    from agent.production.state.context import card_name

    if c.get('name'):
        return c['name']
    try:
        return card_name(c['card_id'], c.get('upgrade') or 0)
    except (LookupError, RuntimeError, ValueError, TypeError):
        return str(c.get('card_id'))


def _is_basic(card_id: str) -> bool:
    return '基本' in (_base(card_id).get('name') or '')


def _is_trouble_card(card_id: str) -> bool:
    return card_id == SLEEP_ID or _base(card_id).get('category') == 'ProduceCardCategory_Trouble'


@cache
def _card_rarity(card_id: str) -> int:
    ranks = {'ProduceCardRarity_R': 1, 'ProduceCardRarity_Sr': 2, 'ProduceCardRarity_Ssr': 3}
    return ranks.get(_base(card_id).get('rarity'), 0)


@cache
def _makes_sleep(card_id: str | None) -> bool:
    text = _text(card_id)
    return '眠気' in text and '生成' in text


def has_redo(card_id: str | None) -> bool:
    """使用数追加和追加回合都算再动，不能只看显示文字。"""
    effects = _base(card_id).get('playEffects') or ()
    return any(str(item.get('produceExamEffectId')).startswith(REDO_EFFECTS) for item in effects)


@cache
def _signature_buff(idol_card_id: str | None) -> str | None:
    from .flows import exam_effect

    return SIGNATURE_BUFF.get(exam_effect(idol_card_id))


def _card_plan(card_id: str) -> str | None:
    from .guides import PLAN_OF

    plan = _base(card_id).get('planType')
    return 'common' if plan == 'ProducePlanType_Common' else PLAN_OF.get(plan)


@cache
def _gives_buff(card_id: str, word: str) -> bool:
    return bool(re.search(re.escape(word) + r'(?:\+|\d+ターン)', _text(card_id)))


@cache
def _impression_main(card_id: str) -> bool:
    from .flows import buff_main

    return buff_main(card_id, '好印象')


def _impression(card_id: str) -> tuple[str, bool]:
    from agent.production import master

    try:
        view = card_view(0, master.card(card_id), available=True)
    except (LookupError, RuntimeError, ValueError, TypeError):
        return '', False
    return view.text, 'ExamReview' in str((view.extra_cost or {}).get('type'))


@cache
def _impression_role(card_id: str) -> tuple[bool, bool]:
    text, consumes = _impression(card_id)
    return '好印象+' in text, consumes


def is_pure_impression(card_id: str | None) -> bool:
    from agent.production.state.knowledge import OFF_PLAN_CARDS

    if not card_id:
        return False
    if card_id in OFF_PLAN_CARDS:
        return True
    text, consumes = _impression(card_id)
    return not consumes and '好印象+' in text and 'の場合、好印象+' not in text


def conflict_like(card_id: str | None) -> bool:
    from agent.production.state.knowledge import YARUKI_CARDS, CULL_AS_IMPRESSION, is_conflict

    if not card_id:
        return False
    if card_id in CULL_AS_IMPRESSION or is_conflict(card_id):
        return True
    # 已明确可搭配的卡、带再动的卡按原用途保留。
    return card_id not in YARUKI_CARDS and is_pure_impression(card_id) and not has_redo(card_id)


def _rating(card_id: str | None) -> dict:
    from agent.production.state.knowledge import YARUKI_CARDS

    return YARUKI_CARDS.get(card_id or '') or {}


def _tier_rank(card_id: str | None) -> int:
    entry = _rating(card_id)
    floor = TIER_RANK['A'] if entry.get('must') else 0
    return max(floor, TIER_RANK.get(entry.get('tier'), 0))


def wants_copy(card_id: str | None, copies: int) -> bool:
    entry = _rating(card_id)
    return copies <= 0 or (bool(entry.get('must')) and copies < int(entry.get('keep') or 1))


def _is_core_card(card_id: str | None, copies: int | None = None) -> bool:
    from agent.production.state.knowledge import CORE_ROLES

    entry = _rating(card_id)
    if _tier_rank(card_id) >= TIER_RANK['A'] or entry.get('role') in CORE_ROLES:
        return True
    return copies is not None and bool(entry.get('protect')) and copies < int(entry.get('keep') or 1)


def unwanted(card_id: str | None, copies: int = 0) -> str | None:
    from agent.production.state.knowledge import SMALL_DECK_CORE, is_once, core_keep, small_deck_reject

    if not card_id or _rating(card_id).get('must'):
        return None
    if conflict_like(card_id):
        return '冲突牌 / 好印象系（用户 2026-11-03：这张卡不该进牌组）'
    if card_id in SMALL_DECK_CORE and is_once(card_id) is False and copies >= core_keep(card_id):
        name = _rating(card_id).get('name') or SMALL_DECK_CORE[card_id].partition('：')[0]
        return f'{name} 已有 {copies} 张，可复用的牌再多会堵牌堆（小牌组）'
    return small_deck_reject(card_id)


def _pollution_key(card_id: str, bad: bool) -> tuple:
    from agent.production.state.knowledge import is_once

    return conflict_like(card_id), is_once(card_id) is not True, _makes_sleep(card_id), bad, -card_value(card_id)


def _keep_value(card_id: str, entry: dict) -> float:
    from agent.production.state.knowledge import CORE_CARDS, CONFLICT_CARDS, OFF_PLAN_CARDS

    if entry.get('value') is not None:
        return float(entry['value'])
    if card_id in CONFLICT_CARDS:
        return 0.0
    if entry.get('must') or card_id in CORE_CARDS:
        return 10.0
    if entry.get('tier'):
        return {'S': 8.0, 'A': 6.0, 'B': 3.0}.get(entry['tier'], 2.0)
    if entry:
        return 5.0 if entry.get('loop') else 2.0
    if card_id in OFF_PLAN_CARDS:
        return 1.0
    return 0.5 if _is_basic(card_id) else 1.5


def card_value(card_id: str | None, upgrade: int = 0) -> float:
    if not card_id:
        return 1.5
    return _keep_value(card_id, _rating(card_id)) + 0.5 * bool(upgrade)


def cull_tier(card_id: str | None) -> int:
    from agent.production.state.knowledge import is_once, small_deck_reject

    if not card_id:
        return 9
    if _is_trouble_card(card_id):
        return 0
    if _is_basic(card_id):
        return 3
    reject = small_deck_reject(card_id)
    if reject and not has_redo(card_id):
        return 1
    if conflict_like(card_id):
        return 2
    return 5 if not reject and is_once(card_id) is False else 4


def cull_key(card_id: str | None, upgrade: int = 0, *, finals: bool = False) -> tuple:
    from agent.production.state.knowledge import FINALS_DELETE

    rank = len(FINALS_DELETE)
    if finals and card_id in FINALS_DELETE:
        rank = FINALS_DELETE.index(card_id)
    return cull_tier(card_id), rank, card_value(card_id, upgrade)


def lean_deletable(card_id: str | None) -> bool:
    return cull_tier(card_id) <= 2


def qualify_consult_deletable(card_id: str | None, upgrade: int = 0) -> bool:
    tier = cull_tier(card_id)
    return tier <= 3 or (tier == 4 and not has_redo(card_id) and card_value(card_id, upgrade) <= CHANGE_JUNK_VALUE)


def deletable(card: dict) -> bool:
    from agent.production.state.knowledge import is_protected, small_deck_reject

    cid = card.get('card_id')
    if not cid or card.get('customized'):
        return False
    return not is_protected(cid) or bool(small_deck_reject(cid))


def _protected_slots(cards: list[dict], counts: dict | None = None) -> set[int]:
    """先锁定定制格，再按同名牌分组，从可见格里优先留下强化版。"""
    from agent.production.state.knowledge import CORE_CARDS, core_keep

    groups = defaultdict(list)
    protected = set()
    for pos, card in enumerate(cards):
        if cid := card.get('card_id'):
            groups[cid].append(pos)
            if card.get('customized'):
                protected.add(pos)
    for cid, positions in groups.items():
        if deletable({'card_id': cid}):
            continue
        confirmed = counts.get(cid) if counts is not None else None
        if (cid in CORE_CARDS or '-ido-' in cid or _rating(cid).get('must')
                or confirmed is None or confirmed < len(positions)):
            protected.update(positions)
            continue
        # 账本中超出保留数的张数才可移除。定制牌独立锁定，不吃普通格的保留名额。
        surplus = max(0, confirmed - core_keep(cid))
        need = max(0, len(positions) - surplus)
        ordinary = [p for p in positions if p not in protected]
        ordinary.sort(key=lambda p: cards[p].get('upgrade') or 0, reverse=True)
        protected.update(ordinary[:need])
    return protected


def cull_pool(cards: list[dict], op: str, *, counts: dict | None = None, finals: bool = False, deck_size: int | None = None) -> list[dict]:
    from agent.production.state.knowledge import FINALS_DELETE, CONFLICT_CARDS, FINALS_DECK_TARGET

    protected = _protected_slots(cards, counts)
    extra = finals and op != 'change' and deck_size is not None and deck_size > FINALS_DECK_TARGET
    result = []
    for pos, card in enumerate(cards):
        cid = card.get('card_id')
        if not cid or pos in protected:
            continue
        if op == 'change':
            if _is_trouble_card(cid):
                continue
        elif finals and not lean_deletable(cid):
            if not extra or (cid not in FINALS_DELETE and cid not in CONFLICT_CARDS):
                continue
        result.append(card)

    def order(card):
        key = cull_key(card['card_id'], card.get('upgrade') or 0, finals=finals)
        return key, card.get('index', 0)

    return sorted(result, key=order)


def _removable(cards: list[dict], counts: dict | None = None, *, finals: bool = False) -> tuple[float, dict] | None:
    pool = cull_pool(cards, 'change', counts=counts, finals=finals)
    if pool:
        first = pool[0]
        return card_value(first['card_id'], first.get('upgrade') or 0), first
    return None


def choose_cell_to_change(cards: list[dict]) -> dict | None:
    pool = cull_pool(cards or [], 'change')
    return pool[0] if pool else None


def choose_card_to_change(deck: list, incoming=None) -> str | None:
    if not deck:
        return None
    cells = [c if isinstance(c, dict) else dict(card_id=c.card_id, upgrade=c.upgrade, customized=c.customized) for c in deck]
    counts = None if isinstance(deck[0], dict) else Counter(c['card_id'] for c in cells)
    choice = _removable(cells, counts)
    if choice is None:
        return None
    value, cell = choice
    if incoming is not None:
        offered = incoming if isinstance(incoming, dict) else {'card_id': incoming}
        if card_value(offered.get('card_id'), offered.get('upgrade') or 0) <= value:
            return None
    return cell['card_id']


def _flow_delete_pool(cards: list[dict], idol_card_id: str | None, mode_id: str | None = None) -> list[dict]:
    """初和 NIA 按流派排除循环件、拿手效果牌，攻略的明确保留项最优先。"""
    from agent.production.state.knowledge import is_once

    from . import flows, guides
    from .idol_know import lookup

    rules = {item.id: item.side for item in guides.merge(lookup(mode_id, idol_card_id, 'card_remove'))}
    plan, _ = guides.idol_traits(idol_card_id)
    buff = _signature_buff(idol_card_id)
    loops = flows.loop_parts(idol_card_id)

    def tier(cid: str) -> int | None:
        if '-ido-' in cid or rules.get(cid) == 'prefer':
            return None
        if _is_trouble_card(cid):
            return 0
        if _is_basic(cid):
            return 1
        if rules.get(cid) == 'avoid' or flows.conflicts(cid, buff):
            return 2
        if rules.get('class:genki_cash') == 'avoid' and flows.buff_main(cid, '元気'):
            return 2
        if rules.get('class:off_plan') == 'avoid' and plan and _card_plan(cid) not in (None, plan, 'common'):
            return 2
        if cid in loops or is_once(cid) is not False:
            return None
        if buff and (_gives_buff(cid, buff) or flows.buff_main(cid, buff)):
            return None
        return 3

    result = []
    for cell in cards:
        cid = cell.get('card_id')
        if cid and not cell.get('customized') and (rank := tier(cid)) is not None:
            result.append(dict(cell, flow_tier=rank))
    return sorted(result, key=lambda card: (card['flow_tier'], card.get('index', 0)))


def _card_priority(card_id: str | None) -> float:
    entry = _rating(card_id)
    return TIER_RANK.get(entry.get('tier'), 0) + 3 * bool(entry.get('must')) + 0.5 * bool(entry.get('loop'))


def _upgrade_target(ps: ProduceState) -> tuple[int, str] | None:
    from agent.production.state.context import catalog
    from agent.production.state.knowledge import UPGRADE_ORDER

    from .cultivation_policy import active_deck

    policy = active_deck()
    bonuses = {cid: 10 * rank for rank, cid in enumerate(reversed(UPGRADE_ORDER), 1)}
    target = None
    highest = 0
    for index, card in enumerate(ps.deck):
        if card.upgrade:
            continue
        cid = card.card_id
        if policy and policy.adaptive:
            score = policy.upgrade_score(cid)
        else:
            score = bonuses.get(cid, 0) + _card_priority(cid)
        if score <= highest:
            continue
        try:
            catalog().card(cid, 1)
        except (LookupError, RuntimeError, ValueError, TypeError):
            continue
        target = index, _card_label(dict(card_id=cid)) if policy else _rating(cid)['name']
        highest = score
    return target
