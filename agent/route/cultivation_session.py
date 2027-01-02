"""Per-segment state used by the Maa cultivation loop.

Retain the original Session observations and trace. Presentation and strategy
hooks observe the same events as the current receipt owner.
"""

import json

from agent.production import contracts
from agent.production.loop import events
from agent.production.produce import hif
from agent.production.loop.session import Session
from agent.production.brain.deciders import ProduceDeciders

from .chinai77 import current_campaign


def _mark_deck_pending(state):
    # Pending decks are reviewed on a subsequent action page.
    if 'produce.deck' not in state.pending_review:
        state.pending_review.append('produce.deck')
    state.field_status['produce.deck'] = 'pending'


def _exact_deck_review(event):
    if event.kind != 'DECK_REVIEW' or event.confirmed is not True or event.args.get('guessed'):
        return None
    deck, size = event.args.get('deck'), event.args.get('deck_size')
    if not isinstance(deck, list) or not deck or type(size) is not int or len(deck) != size:
        return None
    if any(not isinstance(card, dict) or not isinstance(card.get('card_id'), str) or not card['card_id']
           or type(card.get('upgrade')) is not int or card['upgrade'] < 0 for card in deck):
        return None
    return json.dumps(deck, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _decision_state(core, page, state, advisor):
    if getattr(advisor, 'strict', False):
        from .chinai77_menu_review import review_menu

        state = review_menu(core, advisor, page, state)
    if page == 'CONSULT' and (services := state.page_fields.get('services')):
        # A visible 交換済 or an earlier receipt in this visit supersedes availability.
        done = getattr(core, '_consult_done', ())
        unavailable = {name for name, service in services.items() if service.get('used') or name in done}
        if unavailable:
            state.page_fields = {**state.page_fields, 'services': {
                name: {**service, 'available': False} if name in unavailable else service
                for name, service in services.items()
            }}
    return state


class RouteDeciders(ProduceDeciders):
    def __init__(self, core, mode, reward_policy, profile, **options):
        self.core = core
        self.segment = mode
        self.reward_policy = reward_policy
        super().__init__(profile, None, **options)

    def _note_spend(self, state, decision):
        # A pickup can replace a proposed exclusion/reroll. Only the
        # final decision may charge Hiro's local reward counters.
        if getattr(self.core, '_arena_training', None) and not getattr(current_campaign(), 'strict', False):
            self._pending_arena_spend = True
            return
        super()._note_spend(state, decision)

    def _cull(self, state, cards, op, **kw):
        pool = super()._cull(state, cards, op, **kw)
        arena = getattr(self.core, '_arena_training', None)
        if arena and not getattr(current_campaign(), 'strict', False):
            from agent.production.brain.arena_choices import cull_pool

            return cull_pool(arena, pool, op, getattr(self, 'change_target', None))
        return pool

    def decide(self, page, state, **kwargs):
        if self.segment not in ('main', 'qualify'):
            return super().decide(page, state, **kwargs)
        advisor = current_campaign()
        state = _decision_state(self.core, page, state, advisor)
        self._pending_arena_spend = False
        decision = super().decide(page, state, **kwargs)
        if (arena := getattr(self.core, '_arena_training', None)) and not getattr(advisor, 'strict', False):
            from agent.production.brain.arena_choices import prefer_reward

            decision = prefer_reward(arena, self, page, state, decision, n_options=kwargs.get('n_options'))
            if self._pending_arena_spend:
                super()._note_spend(state, decision)
        if page == 'PDRINK_MAX' and advisor is not None and getattr(decision, 'plugin', None):
            # Plugin results still need the ordinary overflow bookkeeping.
            return self.drink_overflow(state, decision=decision)
        return decision

    def select_card(self, state, *, change=False):
        if self.reward_policy == 'recommended' and not change:
            choices = state.page_fields.get('candidates') or ()
            target = state.page_fields.get('recommended')
            if type(target) is int and 0 <= target < len(choices):
                return contracts.Decision(contracts.Action.activate_effect(target), '游戏推荐奖励卡',
                                          'recommended', 1.0, decider='select_card')
        return super().select_card(state, change=change)


class RouteSession(Session):
    def __init__(self, trace, *, mode, arena, receipts, clock, sleep):
        super().__init__(trace, clock=clock, sleep=sleep)
        self.segment = mode
        self.arena = arena
        self.receipts = receipts
        self._interval_origin = None
        self._review_complete = False
        self._review_certificate = None

    def emit(self, event):
        before = self.state
        super().emit(event)
        if self.arena and self.state is not before and self.state.ledger:
            self.arena.observe(self.state.ledger[-1])
        if self._review_complete and event.kind == 'DECK_REVIEW':
            self._review_certificate = _exact_deck_review(event)

    def set_verified_deck(self, certificate):
        if self.segment == 'hajime':
            self.gkh_verified_hajime_deck = certificate
        elif self.segment == 'nia':
            self.gkh_verified_nia_deck = certificate

    def observe_complete(self, scene, required, **kwargs):
        observation = super().observe_complete(scene, required, **kwargs)
        if scene == 'HIF_ROUND_INTERVAL' and self.segment == 'main':
            self._interval_origin = (observation, self.state)
        if scene == 'ACTION_SELECT' and (current := self.left_page(scene, observation, ('options',))):
            raise hif.PageLeft(current)
        return observation

    def record(self, obs=None, *, execution=None, **kwargs):
        receipts = self.receipts
        if execution is not None and kwargs.get('decision') is not None and current_campaign() is not None:
            from .chinai77_execution import record_actual

            kwargs['decision'] = record_actual(self, obs or self.last, kwargs['decision'], execution)
        if execution is not None and execution.action.args.get('confirm_late'):
            # This action is emitted only after the late confirmation was sent.
            # Its page transition may still be unverified.
            events._CHANGE_IN.clear()
            _mark_deck_pending(self.state)
            self.emit(contracts.Event(
                seq=(obs or self.last).seq, kind='UNMODELED_CHANGE', origin='action',
                args={'field': 'produce.deck'}, note='换卡已补发延迟确认，实际生效和实体待核'))
        if execution is not None and execution.page_before == 'HIF_ROUND_INTERVAL':
            from agent.live_decision.live_core.finals import interval_purchase_origin

            snapshot, self._interval_origin = self._interval_origin, None
            if self._decision_state is None:
                self._decision_state = interval_purchase_origin(
                    snapshot, self.state, obs, kwargs.get('decision'), execution, receipts.pending if receipts else None)
        step = super().record(obs, execution=execution, **kwargs)
        if (receipts and receipts.pending and execution is not None
                and execution.page_before == receipts.pending['page']
                and execution.page_before in ('HIF_ROUND_INTERVAL', 'CONSULT')):
            if execution.ok:
                receipts.clear()
            else:
                receipts.release_store(self, execution.page_before)
        return step


class SegmentRecorder:
    """Keep the observed retry, defeat and ranking scope on this segment."""

    def __init__(self, session, log, previous_final):
        self.session = session
        self.dir = session.trace.dir
        self._log = log
        self._ranking_events = set()
        self.previous_final = previous_final
        self.defeat_exit_submitted = bool(getattr(session.receipts, 'report', {}).get('defeat'))

    def log(self, event, *, image=None, **data):
        trace = self.session.trace
        notes = self.session.notes

        if event in ('exam_enter', 'exam_retry'):
            self.previous_final = None
        if event == 'exam_failed' and self.session.segment in ('qualify', 'main'):
            self.defeat_exit_submitted = True
        if event == 'finals_round_result':
            key = (data.get('exam'), trace.exam_retries.get(data.get('exam'), 0), data.get('page_kind'))
            if key in self._ranking_events:
                return
            self._ranking_events.add(key)
            if data.get('exam') == 'r1' and data.get('page_kind') == 'round_result':
                trace.r1_recorded = True
        if event == 'exam_retry':
            label = data['exam']
            trace.exam_retries[label] = trace.exam_retries.get(label, 0) + 1
            # The original finals note has no round. Its counter otherwise misses
            # the pending note and counts it for both rounds after restart.
            if data.get('finals') and notes and notes[-1].startswith('本战敗退'):
                notes[-1] = label + ' ' + notes[-1].removeprefix('本战')
        self._log(dict(event=event, **data))
