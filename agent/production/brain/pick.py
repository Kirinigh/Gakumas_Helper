"""初、NIA 与启用偶像攻略的 HIF 奖励卡排序。

排序条件和说明依据 matto49/hiro-gakumas-hero df0d2ae9
brain/deciders.py 的 _select_card_hajime_nia (AGPL-3.0-or-later)。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..state.modes import NIA, MODES, family
from ..state.produce import ProduceState


@dataclass(frozen=True)
class Rating:
    order: tuple
    reason: str
    rules: tuple[str, ...] = ()

    @property
    def wanted(self) -> bool:
        return self.order[0] == 2

    def citations(self, mode_id: str) -> str:
        from . import hajime_nia_rules as rules

        mode = MODES.get(mode_id)
        group, level = family(mode_id), mode.difficulty if mode else None
        keys = ('nia.card_once_first', 'nia.card_loop_three', 'hajime.card_slim', *self.rules)
        return '；'.join(rules.cite(key) for key in keys if rules.applies(key, group, level))


class IdolRanking:
    """同页共用一份攻略上下文。未见完整张数时允许缺少循环件，不猜已持有副本。"""

    def __init__(self, ps: ProduceState, copies: dict | None):
        from . import flows
        from .guides import Ctx
        from .idol_know import card_know
        from .deck_value import _signature_buff
        from .cultivation_policy import active_flow

        self.policy = active_flow()
        self.idol = ps.idol_card_id
        self.copies = copies
        self.buff = _signature_buff(self.idol)
        self.nia = family(ps.mode) == NIA
        self.use_flow = flows.flow(self.idol) not in (None, 'yaruki')
        self.loops = flows.loop_parts(self.idol) if self.use_flow else ()
        deck = [card.card_id for card in ps.deck] if copies is not None else None
        ctx = Ctx(deck=deck, p_point=ps.produce_point, stamina=ps.stamina)
        self.guide = card_know(ps.mode, self.idol, ctx=ctx)

    def rate(self, card: dict) -> Rating:
        from . import flows
        from .deck_value import (
            TIER_RANK,
            _tier_rank,
            card_value,
            _gives_buff,
            _card_rarity,
            _makes_sleep,
            conflict_like,
            _impression_main,
            _is_trouble_card,
        )
        from ..state.knowledge import YARUKI_CARDS, SMALL_DECK_CORE, is_once, core_keep

        cid, upgrade = card['card_id'], card.get('upgrade') or 0
        count = self.copies.get(cid, 0) if self.copies is not None else 0
        once = is_once(cid) is True
        guide = self.guide
        if self.use_flow:
            row = flows.priority(self.idol, cid) or {}
            override = self.policy.weight_override(cid) if self.policy else None
            value = override if override is not None else max(int(row.get('weight') or 0), guide.weight(cid) if guide else 0)
            # 专项攻略可覆盖通用流派冲突，不能覆盖麻烦牌或显式回避。
            conflict = None if guide and cid in guide.prefer else flows.conflicts(cid, self.buff)
            if not conflict and _is_trouble_card(cid):
                conflict = 'トラブル'
            if not conflict and guide and guide.avoided(cid):
                conflict = f'攻略里避开（{guide.source(cid)}）'
            if conflict:
                return Rating((0, int(once), value), conflict)
            keep = (guide.keep(cid) if guide else None) or (1 if cid in self.loops else None)
        else:
            value = card_value(cid, upgrade)
            reliant = self.buff != '好印象' and _impression_main(cid)
            incompatible = guide.conflict(cid) if guide else conflict_like(cid)
            if reliant or incompatible or _is_trouble_card(cid):
                return Rating((0, int(not reliant), int(once), value), '主打好印象' if reliant else '冲突 / 好印象系')
            keep = guide.keep(cid) if guide else core_keep(cid) if cid in SMALL_DECK_CORE else None

        need = keep is not None and (self.copies is None or count < keep)
        if not once and not need:
            if keep is None:
                reason = '可复用、不是这个流派的循环卡' if self.use_flow else '可复用、不是循环卡'
            else:
                reason = '循环卡已经有了' if self.use_flow else '循环卡已够张数'
            return Rating((1, -_makes_sleep(cid), value), reason)

        if self.use_flow:
            strong = value >= flows.STRONG_WEIGHT or bool(override is None and guide and guide.strong(cid))
            source = guide.source(cid) if guide else None
            label = f'攻略 {source}' if source else f"社区优先表 {value}（{'、'.join(row.get('sources') or [])}）"
            if override is not None:
                label = f'临时方案权重 {override}'
        else:
            strong = guide.strong(cid) if guide else _tier_rank(cid) >= TIER_RANK['A']
            tier = guide.tier(cid) if guide else YARUKI_CARDS.get(cid, {}).get('tier')
            label = f"社区 {tier or '必拿'}"

        main = self.use_flow and bool(self.buff) and flows.buff_main(cid, self.buff)
        gives = bool(self.buff) and (_gives_buff(cid, self.buff) or main)
        duplicate = self.nia and once and count > 0
        order = (2, strong, need, gives, duplicate, _card_rarity(cid), value, upgrade)
        labels = [label] if strong else []
        reasons = []
        if once:
            labels.append('一次性')
        elif need:
            labels.append('还缺的循环卡')
        if self.use_flow and need:
            reasons.append('nia.card_loop_parts')
        if gives:
            labels.append(('主打' if main else '加') + self.buff)
            reasons.append('hajime.card_signature_buff')
        if duplicate:
            labels.append(f'牌组里已有 {count} 张')
            reasons.append('nia.card_dup_once')
        return Rating(order, '、'.join(labels), tuple(reasons))
