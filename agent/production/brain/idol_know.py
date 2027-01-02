"""给培育选牌、咨询、定制和编成提供偶像攻略的决策字段。

优先级、开关与字段映射依据 matto49/hiro-gakumas-hero df0d2ae9
brain/idol_know.py (AGPL-3.0-or-later)。
"""

import os
import logging
from dataclasses import field, dataclass

from . import guides
from ..state.modes import HIF, NIA, MODES, HAJIME, family

STRONG = 75
TIER_OF_WEIGHT = {60: 'B', 75: 'A', 90: 'S', 100: '必拿'}


def hif_on(env=None) -> bool:
    from .cultivation_policy import current

    policy = current()
    if env is None and policy is not None:
        return policy.use_guides
    settings = os.environ if env is None else env
    return settings.get('GKH_HIF_GUIDES') == '1'


def hif_other(mode_id, idol_card, env=None) -> bool:
    """按当前流派选择牌表。停用本地攻略时仍可使用内置流派规则。"""
    from .flows import flow
    from .cultivation_policy import current

    # The built-in-only option still follows the selected idol.
    policy = current() if env is None else None
    use_flow = policy.adaptive if policy is not None else hif_on(env)
    return family(mode_id) == HIF and use_flow and flow(idol_card) not in (None, 'yaruki')


def lookup(mode_id, idol_card, decision, ctx=None, pool=None) -> list[guides.Hit]:
    from agent.production import preferences

    from .cultivation_policy import current

    mode = MODES.get(mode_id)
    if mode is None:
        return []
    forming = decision.startswith('formation.')
    if forming and not preferences.enabled('GKH_PLAN_GUIDES'):
        return []
    policy = current() if forming else None
    if mode.family == HIF and (policy.adaptive if policy else hif_on()):
        difficulty = None  # 两个阶段共用本局偶像的攻略。
    elif mode.family in (HAJIME, NIA):
        difficulty = mode.difficulty
    else:
        return []
    try:
        return guides.lookup(mode=mode.family, difficulty=difficulty, idol_card=idol_card, decision=decision, ctx=ctx, pool=pool)
    except (ValueError, TypeError, OverflowError, LookupError, AttributeError):
        logging.getLogger(__name__).warning('攻略条目无法读取，沿用原有规则。', exc_info=True)
        return []


@dataclass
class CardKnow:
    prefer: dict = field(default_factory=dict)
    avoid: dict = field(default_factory=dict)
    entry_of: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def weight(self, cid: str) -> int:
        spec = self.prefer.get(cid, {})
        if spec.get('weight') is not None:
            return int(spec['weight'])
        share = (spec.get('stat') or {}).get('share')
        return round(100 * float(share)) if share is not None else 0

    def strong(self, cid: str) -> bool:
        return self.weight(cid) >= STRONG

    def tier(self, cid: str) -> str | None:
        return TIER_OF_WEIGHT.get(self.weight(cid))

    def source(self, cid: str) -> str | None:
        return self.entry_of.get(cid)

    def avoided(self, cid: str) -> bool:
        return cid in self.avoid

    def keep(self, cid: str) -> int | None:
        from ..state.knowledge import is_once

        copies = self.prefer.get(cid, {}).get('keep')
        if not copies or is_once(cid) is True:
            return None
        return int(copies)

    def conflict(self, cid: str) -> bool:
        from .deck_value import has_redo, is_pure_impression

        if cid in self.avoid or cid in self.prefer:
            return self.avoided(cid)
        return is_pure_impression(cid) and not has_redo(cid)


def card_know(mode_id, idol_card, ctx=None) -> CardKnow | None:
    hits = lookup(mode_id, idol_card, 'card_pick', ctx=ctx)
    if not hits:
        return None
    cards = CardKnow(notes=[hit.note for hit in hits if hit.note])
    for item in guides.merge(hits):
        target = cards.prefer if item.side == 'prefer' else cards.avoid
        target[item.id] = item.fields
        cards.entry_of[item.id] = item.entry.id
    return cards


def customize_plan(mode_id, idol_card) -> tuple[list, dict] | None:
    order, targets = [], {}
    for item in guides.merge(lookup(mode_id, idol_card, 'card_upgrade')):
        # 排行榜占比允许参与强化，只有明示定制键的条目才能进入定制清单。
        spec = item.fields
        if item.side != 'prefer' or not spec.get('custom'):
            continue
        note = spec.get('note') or ''
        name = note.partition('：')[0] or item.id
        order.append((item.id, name, list(spec['custom']), f'{note}（攻略 {item.entry.id}）'))
        level, full = int(spec.get('levels') or 1), bool(spec.get('full'))
        if full or level > 1:
            targets[item.id] = (level, full)
    return (order, targets) if order else None


def main_attr(mode_id, idol_card) -> tuple[str, str] | None:
    for hit in lookup(mode_id, idol_card, 'formation.main_attr'):
        for item in hit.entry.content.get('prefer') or ():
            attr = item if isinstance(item, str) else item.get('id')
            if attr and attr.lower() in ('vo', 'da', 'vi'):
                return attr.capitalize(), hit.entry.id
    return None
