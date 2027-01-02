"""Session-owned cultivation decisions for the three GKH routes.

Page semantics, refusal rules and local parameters follow matto49/hiro-gakumas-hero
df0d2ae9, brain/deciders.py (AGPL-3.0-or-later). GKH owns the adviser and receipts.
"""

import time
import logging
from collections import Counter
from dataclasses import replace

from agent.production import preferences
from agent.production.contracts import Action, Decision, GameState, ActionKind
from agent.production.state.modes import family
from agent.production.state.produce import SELECTION, ProduceState
from agent.production.state.knowledge import STUDY_LAYOUT, OUTING_LAYOUT

from . import plugin_gate
from .deck_value import (
    cull_pool,
    _flow_delete_pool,
    choose_card_to_change,
    choose_cell_to_change,
)
from .card_choices import CardChoices
from .deck_choices import DeckChoices
from .daily_choices import DailyChoices
from .drink_choices import DrinkChoices, _best_drink, _resolve_held
from .event_choices import EventChoices
from .lineup_choices import LineupChoices
from .consult_choices import ConsultChoices
from .decision_common import _sim_ready, _is_hajime_nia
from .interval_choices import IntervalChoices

__all__ = [
    'PAGES', 'ProduceDeciders', 'choose_card_to_change', 'choose_cell_to_change',
    '_invalid_decision', '_resolve_held', '_sim_ready',
]

_logger = logging.getLogger(__name__)
HAJIME_NIA_STATE = True

# Use method names so that a route can specialize a choice without replacing
# either the dispatch table or a module global.
_METHODS = {
    'ACTION_SELECT': 'action_select',
    'SELECT_CARD': 'select_card',
    'SELECT_DRINK': 'select_drink',
    'CONSULT': 'consult',
    'STUDY': 'study',
    'OUTING': 'outing',
    'HIF_ROUND_INTERVAL': 'interval',
    'SELECT_PITEM': 'select_pitem',
    'PDRINK_MAX': 'drink_overflow',
    'SPECIAL_GUIDANCE': 'special_guidance',
    'FORMATION': 'formation',
    'QUALIFY_MEMORY': 'qualify_memory',
    'SKILL_CARD_CHANGE_1': 'change_pick',
    'SKILL_CARD_CHANGE_2': 'change_remove',
    'SKILL_CARD_REMOVAL': 'remove_card',
    'SKILL_CARD_ENHANCE': 'enhance_card',
    'PDRINK_MAX_CONFIRM': 'drink_overflow_confirm',
    'EVENT_CHOICE': 'event_choice',
    'EXAM_CARD_MOVE': 'card_move',
}
PAGES = tuple(_METHODS)
_METHODS.update(
    NIA_SALES_PLACE='sales_place', NIA_SALES_EVENT='sales_event',
    NIA_AUDITION_SELECT='audition_select', EXAM_RETRY='exam_retry',
)


def _invalid_decision(page: str, d: Decision, n: int | None, kw: dict) -> str | None:
    action = d.action
    if page in ('STUDY', 'OUTING'):
        if action.kind != ActionKind.EVENT_SELECT:
            return f'输出了 {action.kind.value}，不是 EventSelect'
        if n is not None and not 0 <= int(action.args.get('select', -1)) < n:
            return f"选项 {action.args.get('select')} 越界（共 {n} 项）"
    if page in ('SELECT_CARD', 'SELECT_DRINK', 'SELECT_PITEM') and n is not None and action.kind is ActionKind.ACTIVATE_EFFECT:
        index = (action.args.get('pick_indexes') or [-1])[0]
        if not 0 <= int(index) < n:
            return f'序号 {index} 越界（共 {n} 项）'
    if page == 'SELECT_DRINK' and kw.get('can_skip') is False and action.kind is ActionKind.EXCLUDE_CARD:
        return '这一页不能跳过，却输出了不拿'
    if page == 'SELECT_PITEM' and action.kind is ActionKind.WAIT:
        return action.args.get('why') or 'P 道具未识别'
    return None


class ProduceDeciders(DailyChoices, CardChoices, DrinkChoices, ConsultChoices, IntervalChoices, DeckChoices, EventChoices, LineupChoices):
    """One per cultivation run. The page actors alone submit the selected action."""

    def __init__(self, profile, llm=None, *, main_attr=None, unavailable_options=frozenset(), change_controlled=False):
        self.profile = profile
        self.main_attr = main_attr
        self.unavailable_options = frozenset(unavailable_options)
        self.change_controlled = change_controlled
        self.change_target = None
        self.consult_used = set()
        self.consult_delete_lean = False
        self.picked_musts = set()
        self.farm_picked = Counter()
        self._page_spend = {}
        self._last_reroll = {}
        self._last_left = {}
        self._zero_waited = set()

    def produce_state(self, state: GameState) -> ProduceState | None:
        data = dict(state.produce or {})
        if state.page_fields.get('drinks_full') and data.get('drinks') is not None:
            data['drink_capacity'] = len(data['drinks'])
        if not data.get('idol_card_id') and (idol := self._idol(state)):
            data['idol_card_id'] = idol
        if self.main_attr and not data.get('main_attr'):
            data['main_attr'] = self.main_attr
        use_start = preferences.enabled('GKH_HAJIME_NIA_STATE', HAJIME_NIA_STATE)
        if use_start and data.get('step') is None and _is_hajime_nia(data.get('mode')):
            data['step'] = 0
        if data.get('growth_permil') is None:
            data['growth_permil'] = {}
        return replace(state, produce=data).produce_state()

    @staticmethod
    def unknown_fields(state, ps):
        # Build this set from observations, never from the completed preview.
        unknown = set(state.unobserved_produce_fields())
        for field in ('rerolls_left', 'excludes_left'):
            if (remaining := state.page_fields.get(field)) is not None:
                setattr(ps, field, int(remaining))
                unknown.discard(field)
        return unknown

    def _idol(self, state, ps=None):
        key = (getattr(ps, 'idol_card_id', None) or (state.produce or {}).get('idol_card_id')
               or getattr(self.profile, 'idol_id', None))
        if not key:
            from .cultivation_policy import current

            if policy := current():
                key = policy.idol
        return key.replace('i_card-skin-', 'i_card-') if key else None

    def _upgrade_guide(self, state):
        from . import flows, guides, idol_know

        idol = self._idol(state)
        hits = idol_know.lookup((state.produce or {}).get('mode'), idol, 'card_upgrade')
        ratings = {}
        for hit in guides.merge(hits):
            if hit.side == 'prefer':
                weight = hit.fields.get('weight')
                share = (hit.fields.get('stat') or {}).get('share')
                ratings[hit.id] = float(share or 0) if weight is None else float(weight) / 100
        for card in flows.loop_parts(idol):
            ratings[card] = max(0.5, ratings.get(card, 0))
        return ratings

    def _hif_other(self, state, ps=None):
        from .idol_know import hif_other

        mode = getattr(ps, 'mode', None) or (state.produce or {}).get('mode')
        return hif_other(mode, self._idol(state, ps))

    def _cull(self, state, cards, op, **kw):
        from .cultivation_policy import current

        policy = current()
        if policy and policy.preferred:
            cards = [card for card in cards if not policy.preference(card.get('card_id'))]
        if self._hif_other(state):
            options = _flow_delete_pool(cards, self._idol(state), (state.produce or {}).get('mode'))
            return [row for row in options if op != 'change' or row['flow_tier'] > 0]
        return cull_pool(cards, op, **kw)

    def _plugin_view(self, page, state):
        if page != 'ACTION_SELECT':
            return state
        fields = dict(state.page_fields)
        rejected = set(fields.get('declined_options') or ())
        possible = [entry for entry in fields.get('options') or ()
                    if entry.get('option') and entry['option'] not in self.unavailable_options]
        fields['options'] = [entry for entry in possible if entry['option'] not in rejected] or possible
        return replace(state, page_fields=fields)

    def _plugin_context(self, state):
        from agent.production.state.modes import MODES

        produce = state.produce or {}
        mode = produce.get('mode')
        info = MODES.get(mode)
        return dict(mode=mode, family=family(mode), difficulty=info.difficulty if info else None,
                    idol=self._idol(state) or produce.get('idol'), profile=self.profile,
                    main_attr=self.main_attr or produce.get('main_attr'))

    def _prewarm(self, state):
        from .drinks import SIM

        if not SIM or (state.produce or {}).get('mode') != SELECTION:
            return
        try:
            if not _sim_ready():
                return
            ps = self.produce_state(state)
            if ps and ps.deck and ps.max_stamina:
                from ..sim.resource import prewarm

                prewarm('selection', deck=[(c.card_id, c.upgrade) for c in ps.deck], max_hp=ps.max_stamina)
        except Exception:
            _logger.debug('选拔模拟预热未完成', exc_info=True)

    def decide(self, page: str, state: GameState, *, n_options=None, **kw) -> Decision:
        choose = getattr(self, _METHODS[page])
        started = time.monotonic()
        if page == 'ACTION_SELECT':
            self.consult_used.clear()
        produce = state.produce or {}
        decision, decline = plugin_gate.produce_decide(
            page, self._plugin_view(page, state), n_options, kw,
            context=lambda: self._plugin_context(state), invalid=_invalid_decision, host=self,
            mode=family(produce.get('mode')), idol=getattr(self.profile, 'idol_id', None) or produce.get('idol'),
        )
        if decision is None:
            try:
                decision = choose(state, **kw)
                issue = _invalid_decision(page, decision, n_options, kw)
            except Exception as error:
                _logger.exception('培育页面 %s 决策异常', page)
                issue = f'决策器异常 {type(error).__name__}: {error}'
            if issue is not None:
                decision = self._page_fallback(page, state, n_options, issue, prior=decision)
            if decline is not None:
                decision.warnings.append(decline)
        if page == 'SELECT_DRINK':
            self.overflow_skip = decision.action.kind is ActionKind.EXCLUDE_CARD
        decision.seconds = round(time.monotonic() - started, 3)
        self._prewarm(state)
        return decision

    def _page_fallback(self, page, state, n_options, why, *, prior=None, **kw):
        warning = [f'规则失败（{why}），改用社区模板兜底']
        if prior is not None:
            warning.extend(prior.warnings)

        def answer(action, reason, confidence=0.4, name=None):
            return Decision(action, reason, 'fallback', confidence, warnings=warning, decider=name or page.lower())

        def valid(index):
            return n_options is None or 0 <= index < n_options

        if page in ('STUDY', 'OUTING'):
            if page == 'STUDY':
                slot = self._study_effect()[1]
                index = STUDY_LAYOUT.index(slot)
            else:
                ps = self.produce_state(state)
                slot = 'paid' if ps and ps.produce_point >= 150 else 'free'
                if ps and ps.mode == SELECTION and ps.step == 5:
                    slot = 'trouble'
                index = OUTING_LAYOUT.index(slot)
            if valid(index):
                return answer(Action.event_select(index), f'{page} 按固定布局选 {slot}')
        if page in ('SELECT_DRINK', 'SELECT_CARD'):
            raw = state.page_fields.get('candidates') or []
            if page == 'SELECT_DRINK':
                # This menu has three fixed boxes. A zero count has the same
                # legacy meaning as an omitted limit for the drink fallback.
                if (best := _best_drink(raw[:n_options or None])) is not None:
                    return answer(Action.activate_effect(best), f'饮料兜底：按饮料类别默认档位 / 稀有度选第 {best + 1} 瓶')
            elif known := [i for i, card in enumerate(raw) if valid(i) and card.get('card_id')]:
                best, reason = self._card_fallback(raw, known, state.page_fields.get('recommended'))
                return answer(Action.activate_effect(best), reason)
        if page == 'SELECT_PITEM':
            colors = ('yellow', 'green', 'red')
            items = state.page_fields.get('pitems') or []
            order = [(colors.index(item['color']), i) for i, item in enumerate(items)
                     if valid(i) and not item.get('custom') and item.get('color') in colors]
            if order:
                index = min(order)[1]
                return answer(Action.activate_effect(items[index].get('index', index)), '按背包颜色黄、绿、红的顺序选择')
        if page in ('SKILL_CARD_REMOVAL', 'SKILL_CARD_ENHANCE'):
            kind = ActionKind.REMOVE_CARD if page == 'SKILL_CARD_REMOVAL' else ActionKind.ENHANCE_CARD
            return answer(Action(kind, dict(cancel=True)), '牌位不明，取消本次选择', 0.2)
        if page == 'PDRINK_MAX_CONFIRM':
            return answer(Action(ActionKind.DIALOG, dict(kind='reward_skip', confirm=False)), '不确认跳过奖励', 0.2, 'drink_overflow')
        if prior is not None and prior.action.kind in {ActionKind.WAIT, ActionKind.SHOP_END, ActionKind.INTERVAL_END, ActionKind.CUSTOMIZE_END}:
            prior.warnings = warning
            return prior
        return answer(Action.ui(ActionKind.WAIT, why=why), f'{page} 没有可用的兜底模板：停下等主循环处理（不选第 0 项）', 0.1)
