"""Shared decision and actual-transition boundary for one battle policy."""

from dataclasses import replace

from . import policy_factory
from .contracts import ActionKind, GameAction, DecisionKind, DeckKnowledge, BattleStrategy
from ..live_core.policies import DecisionPhase, DecisionIntent, confirmed_dispatch

_USE_RULES_DECK_COUNT = object()


def open_native_decision_box(algorithm, rules, opening, loadout, observed_types, *, item_uses,
                             statuses, status_slots=(), exam=None, unknown_deck=_USE_RULES_DECK_COUNT,
                             model=None, rust_stage=None, resumed=None, observed_opening=None):
    """Share the native receipt and policy factory across cultivation and Tower."""
    pending = resumed[0].get('pending') if resumed is not None else None
    if pending is not None:
        from ..live_core.receipts import checked_job

        if pending.get('sending') or pending.get('dispatch'):
            raise ValueError('decision_box_restored_dispatch_unconfirmed')
        checked_job(pending.get('job'), error='decision_box_restored_dispatch_unconfirmed')
    policy = policy_factory.build_battle_policy(algorithm, backend='native', model=model, exam=exam)
    observed = {'statuses': statuses}
    if status_slots:
        observed['status_slots'] = status_slots
    if resumed is None:
        session = rules.open(opening, loadout, policy.model, observed_types, item_uses=item_uses, **observed)
        # A pool fill can expose its size without exposing any card identities.
        if getattr(session, 'unread_formation_cards', 0) and opening.state.deck.knowledge is not DeckKnowledge.UNKNOWN:
            if unknown_deck is not _USE_RULES_DECK_COUNT and unknown_deck is not None:
                unknown_deck = max(unknown_deck, session.unread_formation_cards)
            deck = replace(opening.state.deck, knowledge=DeckKnowledge.UNKNOWN, known_top_count=0)
            opening = replace(opening, state=replace(opening.state, deck=deck))
    else:
        saved, frame = resumed
        opening, session = rules.restore(saved, frame, loadout, policy.model, observed_types)
        unknown_deck = saved['unknown_deck']
    if policy.observation_version is not None:
        session.observation_version = policy.observation_version
    # An omitted count preserves the rules' opening knowledge. Explicit None
    # means an unread pile of unknown size, whereas zero means complete.
    if unknown_deck is not _USE_RULES_DECK_COUNT:
        session.unread_formation_cards = unknown_deck
    if exam is not None:
        session.exam = exam
    if observed_opening is not None:
        frame, grades = observed_opening
        effective = session.observed_grades(opening, frame, grades, visible_titles=())
        if effective is None:
            raise ValueError('cultivation_hajime_opening_support_upgrade_unverified')
        session.reobserve(effective)
        opening = effective
    if policy.open_search is not None:
        session.search = policy.open_search(rules, loadout, opening.state, rust_stage)
    if (open_session := getattr(policy, 'open_session_strategy', None)) is not None:
        strategy = open_session(session)
    elif policy.open_strategy is not None:
        strategy = policy.open_strategy(opening)
    else:
        strategy = session
    box = DecisionBox(strategy, opening, rules=session if strategy is not session else None,
                      physical_drinks=True, advisor=policy_factory.exam_advisor_for(algorithm, 'native'))
    if pending is not None:
        # Restore before exposing the session to the loop. The host still owns
        # receipt validation, choice replay and the first actual observation.
        from .hif_mcts_cache import action_from_json

        action = action_from_json(pending['action'])
        box.bind_restored_action(opening, action, session.legal_actions(opening, resumed[1]),
                                 confirmed=confirmed_dispatch(pending))
    return box, session


def open_decision_box(algorithm, *, kernel, opening, planning_seed, deadline, context=None, history=None,
                      model=None, model_path=None, model_sha256=None, exam_effects=None,
                      use_observed_hand_order=True):
    """Open a battle from the host's observed opening and physical slot bindings."""
    opening.validate()
    if (opening.ruleset_id != kernel.ruleset_id or opening.decision_kind is not DecisionKind.LIVE
            or opening.state.terminal or not opening.capabilities.all_ready
            or opening.state.deck.knowledge is not DeckKnowledge.KNOWN_COMPOSITION):
        raise ValueError('decision_box_unsupported_opening')
    if algorithm != 'uinet-2.1' and (model_path is not None or model_sha256 is not None or exam_effects is not None):
        raise ValueError('decision_box_v2_options_on_other_profile')
    if history is not None:
        history.validate(opening.state)
    order = tuple(iid for iid, _ in sorted(opening.card_slots, key=lambda pair: pair[1]))
    policy = policy_factory.build_battle_policy(algorithm, kernel=kernel, context=context, state=opening.state,
        source=history.source if history is not None else None, planning_seed=planning_seed,
        deadline=deadline, opening_hand_order=order, use_observed_hand_order=use_observed_hand_order, model=model,
        history=history, opening=opening,
        model_path=model_path, model_sha256=model_sha256, exam_effects=exam_effects)
    return DecisionBox(policy, opening)


class DecisionBox:
    """One episode. Advance only on a completed step supplied by its host."""

    def __init__(self, policy: BattleStrategy, opening, *, pending_action=None, rules=None, physical_drinks=False,
                 advisor=None):
        if not callable(getattr(policy, 'choose', None)):
            raise ValueError('decision_box_policy_interface_incomplete')
        self._policy = policy
        self._rules = rules
        self._request = opening
        self._physical_drinks = physical_drinks
        self.advisor = advisor
        self._intent = DecisionIntent(pending_action) if pending_action is not None else None
        self._phase = DecisionPhase.PROPOSED if self._intent is not None else DecisionPhase.READY
        self._final_score = None

    @property
    def request(self):
        return self._request

    @property
    def pending_action(self):
        return self._intent.action if self._intent is not None else None

    @property
    def pending_intent(self):
        return self._intent

    @property
    def phase(self):
        return self._phase

    @property
    def _inactive(self):
        return self._phase in (DecisionPhase.FAILED, DecisionPhase.CLOSED)

    @property
    def final_score(self):
        return self._final_score

    def record_final_score(self, score, *, observed_result=False):
        """Record the game's own settlement score after the last feedback."""
        if self._inactive or self._intent is not None or not (observed_result or self._request.state.terminal):
            raise ValueError('decision_box_cannot_settle_before_terminal_feedback')
        if type(score) is not int or score < 0:
            raise ValueError('decision_box_invalid_displayed_score')
        if self._final_score is not None and self._final_score != score:
            raise ValueError('decision_box_displayed_score_already_recorded')
        if self._final_score is None:
            self._settle(score)

    def finish_on_observed_result(self, before, action, score):
        """A game's ranking can close an action whose terminal state was not modeled."""
        if self._inactive or self._final_score is not None or self._intent is None or (
                before, action) != (self._request.state, self.pending_action):
            raise ValueError('decision_box_result_does_not_match_last_action')
        if type(score) is not int or score < 0:
            raise ValueError('decision_box_invalid_displayed_score')
        self._intent = None
        self._settle(score)

    def _settle(self, score):
        self._final_score = score
        self._phase = DecisionPhase.SETTLED
        if callable(settle := getattr(self._policy, 'on_final_score', None)):
            settle(score)
        if self.advisor is not None:
            self.advisor.resolve(True)
            self.advisor.finish(score)

    def close(self):
        """End an unscored or interrupted session without consuming its intent."""
        if self._phase is DecisionPhase.CLOSED:
            return
        self._phase = DecisionPhase.CLOSED
        if callable(close := getattr(self._policy, 'close', None)):
            close()
        if self.advisor is not None:
            self.advisor.finish(None)

    def choose(self, request, legal):
        if self._inactive or self._intent is not None or self._final_score is not None:
            raise ValueError('decision_box_previous_step_not_confirmed')
        if request != self._request or request.state.terminal:
            raise ValueError('decision_box_snapshot_not_ready')
        legal = tuple(legal)
        if not legal:
            raise ValueError('decision_box_legal_actions_missing')
        # A failed or timed-out provider may have mutated its private search.
        # The selected provider alone owns any explicitly configured fallback.
        self._phase = DecisionPhase.FAILED
        decision = self._policy.choose(request, legal)
        intent = decision if isinstance(decision, DecisionIntent) else DecisionIntent(decision)
        self._bind(request, intent, legal)
        return intent.action

    def bind_host_action(self, request, action, legal):
        """Record a legal recovery action selected by the execution loop."""
        if (self._inactive or self._intent is not None or self._final_score is not None
                or request != self._request or request.state.terminal):
            raise ValueError('decision_box_snapshot_not_ready')
        self._bind(request, DecisionIntent(action), legal)

    def bind_restored_action(self, request, action, legal, *, confirmed):
        """Attach a saved dispatch, or recheck its binding while restoring a secondary menu."""
        if self._intent is None:
            self.bind_host_action(request, action, legal)
        elif (self._phase not in (DecisionPhase.DISPATCHED, DecisionPhase.AWAITING_FEEDBACK)
              or action not in legal):
            raise ValueError('decision_box_snapshot_not_ready')
        self.mark_dispatched(request, action, confirmed=confirmed)

    def mark_dispatched(self, request, action, *, confirmed=False):
        """Reflect a checked host receipt. Even a confirmation is not a game effect."""
        if self._inactive or self._intent is None or (request, action) != (self._request, self.pending_action):
            raise ValueError('decision_box_feedback_does_not_match_intent')
        if confirmed:
            self._phase = DecisionPhase.AWAITING_FEEDBACK
        elif self._phase is DecisionPhase.PROPOSED:
            self._phase = DecisionPhase.DISPATCHED

    def discard_unsubmitted(self, request, action, *, observed_no_effect=False):
        if self._inactive or self._intent is None or (request, action) != (self._request, self.pending_action):
            raise ValueError('decision_box_feedback_does_not_match_intent')
        if self._phase is not DecisionPhase.PROPOSED and observed_no_effect is not True:
            raise ValueError('decision_box_dispatched_action_requires_observation')
        self._phase = DecisionPhase.FAILED
        if callable(discard := getattr(self._policy, 'discard_unsubmitted', None)):
            discard(request, action)
        self._intent, self._phase = None, DecisionPhase.READY
        if self.advisor is not None:
            self.advisor.resolve(False)

    def _bind(self, request, intent, legal):
        action = intent.action
        if (not isinstance(action, GameAction) or not isinstance(action.kind, ActionKind)
                or action.source_slot is not None and type(action.source_slot) is not int):
            raise ValueError('decision_box_invalid_action')
        action.validate()
        if action.kind is ActionKind.USE_DRINK:
            # Offline kernels collapse identical bottles into one rule. The
            # native legal mask is physical and can disable a single bottle.
            matched = (
                (action.source_slot, action.drink_id) in request.drink_slots
                and any(candidate.kind is ActionKind.USE_DRINK and candidate.drink_id == action.drink_id
                        and candidate.target_id == action.target_id and candidate.card_instance_id == action.card_instance_id
                        and (not self._physical_drinks or candidate.source_slot == action.source_slot)
                        for candidate in legal)
            )
        else:
            matched = action in legal
        if not matched:
            raise ValueError('decision_box_action_outside_legal_set')
        self._intent, self._phase = intent, DecisionPhase.PROPOSED

    def reobserve_unsubmitted(self, before, action, observed):
        """Replace a superseded position without adding a played-action record."""
        if self._inactive or (before, action) != (self._request, self.pending_action) or self._intent is None:
            raise ValueError('decision_box_reobservation_does_not_match_intent')
        self._reobserve(before, observed)

    def reobserve_idle(self, observed):
        """Use the current position if the game progressed between decisions."""
        if self._inactive or self._intent is not None or self._final_score is not None or self._request.state.terminal:
            raise ValueError('decision_box_snapshot_not_ready')
        self._reobserve(self._request, observed)

    def _reobserve(self, before, observed):
        observed.validate()
        if (observed.snapshot_id == before.snapshot_id or observed.ruleset_id != before.ruleset_id
                or observed.plan_type is not before.plan_type or observed.state.terminal):
            raise ValueError('decision_box_reobservation_inconsistent')
        self._phase = DecisionPhase.FAILED
        if self._rules is not None:
            self._rules.reobserve(observed)
        if callable(reobserve := getattr(self._policy, 'reobserve', None)):
            reobserve(observed)
        self._request, self._intent, self._phase = observed, None, DecisionPhase.READY
        if self.advisor is not None:
            self.advisor.resolve(False)

    def observe_transition(self, before, action, step):
        if self._inactive or self._intent is None or (before, action) != (self._request.state, self.pending_action):
            raise ValueError('decision_box_feedback_does_not_match_intent')
        after = step.request
        after.validate()
        if (after.snapshot_id == self._request.snapshot_id or after.ruleset_id != self._request.ruleset_id
                or after.plan_type is not self._request.plan_type or after.state.terminal != step.terminated
                or step.reward != after.state.score - before.score):
            raise ValueError('decision_box_feedback_inconsistent')
        # A policy may already have advanced part of its internal history if its
        # feedback hook throws. Reconstruct a new session from verified history.
        self._phase = DecisionPhase.FAILED
        if self._rules is not None:
            self._rules.observe_transition(before, action, step)
        if callable(observe := getattr(self._policy, 'observe_transition', None)):
            observe(before, action, step)
        elif callable(committed := getattr(self._policy, 'committed', None)):
            committed(before, action, after.state)
        self._request, self._intent = after, None
        self._phase = DecisionPhase.TERMINAL if step.terminated else DecisionPhase.COMMITTED
        if self.advisor is not None:
            self.advisor.resolve(True)
