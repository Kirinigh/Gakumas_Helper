"""Device-free policy boundaries for the optional Sora HIF campaign."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChinaiExamPlan:
    """The campaign and its native session must agree on the policy and fallback."""

    engine: str
    strict: bool

    @classmethod
    def for_actor(cls, opening, *, hybrid=False, strict=False):
        if getattr(opening, 'version', None) == 'v3':
            return cls('v3', True)
        return cls('hybrid' if hybrid else 'v2' if opening is not None else 'solver', strict)

    def propose(self, progress, *, turn, plays, opening, search):
        """An opening preference is not a solver result or a committed action."""
        if self.engine == 'solver':
            return search()
        if self.engine == 'hybrid' and (progress.get('phase') == 'search' or plays or turn > 1):
            progress['phase'] = 'search'
            return search()
        proposal = opening()
        if proposal is not None or self.strict and self.engine != 'hybrid':
            return proposal
        return search()

    def committed(self, progress, *, pending_choice):
        if self.engine == 'v3':
            progress['observed_transitions'] = progress.get('observed_transitions', 0) + 1
        if not pending_choice:
            progress.pop('retrieval', None)
            if self.engine == 'hybrid':
                progress['phase'] = 'search'


def menu_action(advisor, page, action, *, mismatch):
    """Consume a strict, page-local proposal once at the host's dispatch boundary."""
    if getattr(advisor, 'strict', False):
        expected = advisor.planned.pop(page, None)
        if expected is None or expected != action:
            advisor.blocked(page, mismatch)


def guidance_offer(advisor, card_index, item_index, *, levels, cards, customize_kind):
    """Bind the proposed customization to the selected visible copy and branch."""
    proposal, advisor.guidance = advisor.guidance, None
    if not getattr(advisor, 'strict', False):
        if proposal and (proposal['card_index'], proposal['item_index']) == (card_index, item_index):
            return proposal
        return None
    page = 'SPECIAL_GUIDANCE'
    expected = advisor.planned.pop(page, None)
    if (not proposal or expected is None or expected.kind is not customize_kind or expected.args != proposal
            or (proposal['card_index'], proposal['item_index'], proposal['levels']) != (card_index, item_index, levels)):
        return advisor.blocked(page, '定制目标或等级与 ChinAI 指令不符')
    rows = [row for row in cards or () if row.get('index') == card_index]
    if (len(rows) != 1 or rows[0].get('card_id') != proposal['card_id']
            or rows[0].get('upgrade') != proposal['upgrade']
            or [o.get('id') for o in rows[0].get('customizations', ()) if o.get('item_index') == item_index]
            != [proposal['customize_id']]):
        return advisor.blocked(page, '定制牌或分支与 ChinAI 指令不符')
    return proposal
