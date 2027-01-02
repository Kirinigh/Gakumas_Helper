"""Shared decision and actual-transition boundary for one battle policy."""

from dataclasses import replace

from . import policy_factory
from .contracts import ActionKind, GameAction, DecisionKind, DeckKnowledge, BattleStrategy
from ..live_core.policies import DecisionPhase, DecisionIntent, confirmed_dispatch

_USE_RULES_DECK_COUNT = object()


def open_native_decision_box(algorithm, rules, opening, loadout, observed_types, *, item_uses,
                             statuses, status_slots=(), exam=None, unknown_deck=_USE_RULES_DECK_COUNT,
                             model=None, rust_stage=None, resumed=None, observed_opening=None,
                             label=None, multiplier_sources=None):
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
    spec = policy_factory.describe_policy(algorithm)
    if spec and spec.full_deck and opening.state.deck.knowledge is DeckKnowledge.UNKNOWN:
        raise ValueError('battle_policy_requires_known_deck')
    if spec and spec.requires_stage and rust_stage is None and algorithm not in ('gakumas-engine', 'rust-gnrpa'):
        raise ValueError('battle_policy_requires_tower_stage')
    if spec:
        session.raw_engine = spec.raw_engine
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
    project = None
    if (open_session := getattr(policy, 'open_session_strategy', None)) is not None:
        strategy = open_session(session)
    elif policy.open_strategy is not None:
        if callable(getattr(session, 'project_view', None)):
            from functools import partial

            from ..live_core.strategy_view import observed_request

            session.layer = getattr(getattr(loadout, 'overview', None), 'layer', None)
            session.exam_label = label or (resumed[0].get('label') if resumed else None)
            session.multiplier_sources = tuple(multiplier_sources) if multiplier_sources else None
            project = partial(observed_request, session)
            opening = project(opening)
        strategy = policy.open_strategy(opening)
    else:
        strategy = session
    registered = policy_factory.registered_profile(algorithm)
    box = DecisionBox(strategy, opening, rules=session if strategy is not session or registered else None,
                      physical_drinks=True, advisor=policy_factory.exam_advisor_for(algorithm, 'native'),
                      project=project, profile=algorithm)
    if pending is not None:
        # Restore before exposing the session to the loop. The host still owns
        # receipt validation, choice replay and the first actual observation.
        from .hif_mcts_cache import action_from_json

        action = action_from_json(pending['action'])
        box.bind_restored_action(opening, action, session.legal_actions(opening, resumed[1]),
                                 confirmed=confirmed_dispatch(pending))
    if project is not None or registered:
        actor = strategy if strategy is not session else session.search if session.search is not None else policy.model
        box.start_strategy(actor, resumed[0] if resumed is not None else None)
        session.strategy_session = box.lifecycle
    return box, session


def open_decision_box(algorithm, *, kernel, opening, planning_seed, deadline, context=None, history=None,
                      model=None, model_path=None, model_sha256=None, exam_effects=None,
                      use_observed_hand_order=True):
    """Open a battle from the host's observed opening and physical slot bindings."""
    opening.validate()
    spec = policy_factory.describe_policy(algorithm)
    shared = policy_factory.shared_policy_builder(algorithm)
    project = None
    if shared and (context is not None or policy_factory.registered_profile(algorithm)):
        from functools import partial

        from ..live_core.strategy_view import offline_request

        # Keep the Python host's original snapshot for equality and receipts.
        # Only the strategy sees the public projection of a raw simulation.
        project = partial(offline_request, context=context)
    if (opening.ruleset_id != kernel.ruleset_id or opening.decision_kind is not DecisionKind.LIVE
            or opening.state.terminal or not opening.capabilities.all_ready
            or not shared and opening.state.deck.knowledge is not DeckKnowledge.KNOWN_COMPOSITION
            or shared and spec.full_deck and opening.state.deck.knowledge not in (
                DeckKnowledge.KNOWN_COMPOSITION, DeckKnowledge.KNOWN_ORDER)):
        raise ValueError('decision_box_unsupported_opening')
    if (not spec or spec.version != 2 or 'python' not in spec.providers) and (
            model_path is not None or model_sha256 is not None or exam_effects is not None):
        raise ValueError('decision_box_v2_options_on_other_profile')
    if history is not None:
        history.validate(opening.state)
    order = tuple(iid for iid, _ in sorted(opening.card_slots, key=lambda pair: pair[1]))
    policy = policy_factory.build_battle_policy(algorithm, kernel=kernel, context=context, state=opening.state,
        source=history.source if history is not None else None, planning_seed=planning_seed,
        deadline=deadline, opening_hand_order=order, use_observed_hand_order=use_observed_hand_order, model=model,
        history=history, opening=project(opening) if project else opening,
        model_path=model_path, model_sha256=model_sha256, exam_effects=exam_effects)
    box = DecisionBox(policy, opening, project=project, profile=algorithm)
    if shared:
        box.start_strategy(policy)
    return box


class DecisionBox:
    """One episode. Advance only on a completed step supplied by its host."""

    def __init__(self, policy: BattleStrategy, opening, *, pending_action=None, rules=None, physical_drinks=False,
                 advisor=None, project=None, profile=None):
        if not callable(getattr(policy, 'choose', None)):
            raise ValueError('decision_box_policy_interface_incomplete')
        self._policy = policy
        self._project = project
        self.profile = profile
        self._rules = rules
        self._request = opening
        self._physical_drinks = physical_drinks
        self.advisor = advisor
        self._intent = DecisionIntent(pending_action) if pending_action is not None else None
        self._phase = DecisionPhase.PROPOSED if self._intent is not None else DecisionPhase.READY
        self._final_score = None
        self.lifecycle = None
        self.origin = None
        self._closed = False

    def start_strategy(self, actor, saved=None):
        from ..live_core.strategy_session import StrategySession

        self.lifecycle = StrategySession(self.profile, actor)
        try:
            self.lifecycle.start(self._request, saved, self.pending_action, self.phase)
        except Exception:
            self.lifecycle.close()
            raise
        if self._intent is not None:
            self._intent = DecisionIntent(self.pending_action, self.lifecycle.estimate)
            self.origin = 'restored'

    @property
    def _observer(self):
        """The model/search owns its private state. The rule session owns acceptance."""
        return self.lifecycle.actor if self.lifecycle else self._policy

    def _visible(self, request):
        return self._project(request) if self._project else request

    def checkpoint(self):
        """Optional JSON state for the existing, already scoped exam record."""
        return self.lifecycle.checkpoint() if self.lifecycle else None

    def _notify(self, name, **details):
        if self.lifecycle:
            self.lifecycle.notify(name, **details)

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

    def record_final_score(self, score, *, observed_result=False, rank=None, failed=None):
        """Record the game's own settlement score after the last feedback."""
        if self._inactive or self._intent is not None or not (observed_result or self._request.state.terminal):
            raise ValueError('decision_box_cannot_settle_before_terminal_feedback')
        if type(score) is not int or score < 0:
            raise ValueError('decision_box_invalid_displayed_score')
        if self._final_score is not None and self._final_score != score:
            raise ValueError('decision_box_displayed_score_already_recorded')
        if self._final_score is None:
            self._settle(score, rank, failed)

    def finish_on_observed_result(self, before, action, score, *, rank=None, failed=None):
        """A game's ranking can close an action whose terminal state was not modeled."""
        if self._inactive or self._final_score is not None or self._intent is None or (
                before, action) != (self._request.state, self.pending_action):
            raise ValueError('decision_box_result_does_not_match_last_action')
        if type(score) is not int or score < 0:
            raise ValueError('decision_box_invalid_displayed_score')
        # A score is authoritative even if the game ended before the first tap.
        # It cannot serve as proof that an unsubmitted proposal was played.
        if self._phase is DecisionPhase.PROPOSED and self.lifecycle:
            self.discard_unsubmitted(self._request, action)
        self._intent = None
        self._settle(score, rank, failed)

    def _settle(self, score, rank, failed):
        self._final_score = score
        self._phase = DecisionPhase.SETTLED
        self._notify('settled', score=score, rank=rank, failed=failed)
        try:
            if callable(settle := getattr(self._observer, 'on_final_score', None)):
                settle(score)
        except Exception as error:
            if not self.lifecycle:
                raise
            self.lifecycle.error('on_final_score', error)
        finally:
            if self.advisor is not None:
                self.advisor.resolve(True)
                self.advisor.finish(score)
            if self.lifecycle and not self._physical_drinks:
                self.close()

    def close(self, *, reason=None, interval=None, unscored=None):
        """Always release registered policies, including after scoring or an exception."""
        if self._closed:
            return
        self._closed = True
        if self._final_score is None:
            self._phase = DecisionPhase.CLOSED
            if unscored is None:
                self._notify('interrupted', reason=reason)
            else:
                self._notify('unscored', rank=unscored.rank, failed=unscored.failed)
        elif interval is not None:
            self._notify('interval', interval=interval, score=self._final_score)
        if self.lifecycle:
            self.lifecycle.close()
        elif self._final_score is None and callable(close := getattr(self._policy, 'close', None)):
            close()
        if self._final_score is None and self.advisor is not None:
            self.advisor.finish(None)

    def choose(self, request, legal):
        if self._inactive or self._intent is not None or self._final_score is not None:
            raise ValueError('decision_box_previous_step_not_confirmed')
        if request != self._request or request.state.terminal:
            raise ValueError('decision_box_snapshot_not_ready')
        legal = tuple(legal)
        if not legal:
            raise ValueError('decision_box_legal_actions_missing')
        if self.lifecycle and len(legal) == 1:
            self.bind_host_action(request, legal[0], legal, origin='only-legal')
            return legal[0]
        # A failed or timed-out provider may have mutated its private search.
        # The selected provider alone owns any explicitly configured fallback.
        self._phase = DecisionPhase.FAILED
        visible = self._visible(request)
        spec = policy_factory.describe_policy(self.profile)
        self.origin = 'policy'
        try:
            decision = self._policy.choose(visible, legal)
            intent = decision if isinstance(decision, DecisionIntent) else DecisionIntent(decision)
            self._bind(request, intent, legal)
        except (ValueError, RuntimeError, OSError, TypeError, LookupError) as error:
            if spec is None or spec.fallback is None:
                raise
            self.origin = 'fallback'
            self._notify('fallback', reason=type(error).__name__)
            decision = spec.fallback(visible, legal, error)
            intent = decision if isinstance(decision, DecisionIntent) else DecisionIntent(decision)
            self._bind(request, intent, legal, source='fallback')
        if self.lifecycle:
            self.lifecycle.propose(visible, intent, self.origin)
        return intent.action

    def bind_host_action(self, request, action, legal, *, origin='host'):
        """Record a legal recovery action selected by the execution loop."""
        if (self._inactive or self._intent is not None or self._final_score is not None
                or request != self._request or request.state.terminal):
            raise ValueError('decision_box_snapshot_not_ready')
        self._bind(request, DecisionIntent(action), legal, source=origin)
        self.origin = origin
        if self.lifecycle:
            self.lifecycle.propose(request, self._intent, origin)

    def bind_restored_action(self, request, action, legal, *, confirmed):
        """Attach a saved dispatch, or recheck its binding while restoring a secondary menu."""
        if self._intent is None:
            self.bind_host_action(request, action, legal, origin='restored')
        elif (self._phase not in (DecisionPhase.DISPATCHED, DecisionPhase.AWAITING_FEEDBACK)
              or (request, action) != (self._request, self.pending_action) or action not in legal):
            raise ValueError('decision_box_snapshot_not_ready')
        if self._phase is DecisionPhase.PROPOSED or confirmed and self._phase is DecisionPhase.DISPATCHED:
            self.mark_dispatched(request, action, confirmed=confirmed)

    def mark_dispatched(self, request, action, *, confirmed=False, job=None, phase=None):
        """Reflect a checked host receipt. Even a confirmation is not a game effect."""
        if self._inactive or self._intent is None or (request, action) != (self._request, self.pending_action):
            raise ValueError('decision_box_feedback_does_not_match_intent')
        if confirmed:
            self._phase = DecisionPhase.AWAITING_FEEDBACK
        elif self._phase is DecisionPhase.PROPOSED:
            self._phase = DecisionPhase.DISPATCHED
        self._notify('dispatched', phase=phase or self.phase.value, job=job)

    def discard_unsubmitted(self, request, action, *, observed_no_effect=False):
        if self._inactive or self._intent is None or (request, action) != (self._request, self.pending_action):
            raise ValueError('decision_box_feedback_does_not_match_intent')
        if self._phase is not DecisionPhase.PROPOSED and observed_no_effect is not True:
            raise ValueError('decision_box_dispatched_action_requires_observation')
        self._phase = DecisionPhase.FAILED
        if callable(discard := getattr(self._observer, 'discard_unsubmitted', None)):
            discard(self._visible(request), action)
        if self.lifecycle:
            self.lifecycle.resolve('ineffective' if observed_no_effect else 'discarded')
        self._intent, self._phase = None, DecisionPhase.READY
        if self.advisor is not None:
            self.advisor.resolve(False)

    def _bind(self, request, intent, legal, *, source=None):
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
        if source and not self._physical_drinks and callable(record := getattr(self._policy, 'record_host_action', None)):
            record(request, action, source=source)
        self._intent, self._phase = intent, DecisionPhase.PROPOSED

    def reobserve_unsubmitted(self, before, action, observed):
        """Replace a superseded position without adding a played-action record."""
        if self._inactive or (before, action) != (self._request, self.pending_action) or self._intent is None:
            raise ValueError('decision_box_reobservation_does_not_match_intent')
        self._reobserve(before, observed)

    def sync_audition_multipliers(self, values, *, sources=None):
        """Reprice this same idle observation without creating a transition or a receipt."""
        if (self._phase not in (DecisionPhase.READY, DecisionPhase.COMMITTED) or self._intent is not None
                or self._request.state.terminal or self._final_score is not None):
            return False
        rules = self._rules if self._rules is not None else self._policy
        update = getattr(rules, 'sync_audition_multipliers', None)
        if update is None or (request := update(self._request, values)) is None:
            return False
        if self._project and sources is not None:
            rules.multiplier_sources = tuple(sources)
        self._request = self._visible(request)
        self._notify('rates')
        if self.lifecycle and callable(update := getattr(self._observer, 'reobserve', None)):
            update(self._request)
        return True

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
        visible = self._visible(observed)
        if callable(reobserve := getattr(self._observer, 'reobserve', None)):
            reobserve(visible)
        if self._physical_drinks:
            observed = visible
        if self.lifecycle:
            self.lifecycle.resolve('reread')
            self.lifecycle.snapshot = observed.snapshot_id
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
        try:
            if self._project:
                if not self._physical_drinks:
                    before = self._visible(self._request).state
                step = replace(step, request=self._visible(after))
                if self._physical_drinks:
                    after = step.request
            if callable(observe := getattr(self._observer, 'observe_transition', None)):
                observe(before, action, step)
            elif callable(committed := getattr(self._observer, 'committed', None)):
                committed(before, action, step.request.state)
        except Exception as error:
            # Only a separate, successfully committed rules session (or a
            # completed offline host step) is authority to consume the intent.
            if not self.lifecycle:
                raise
            self.lifecycle.error('observe_transition', error)
            self.lifecycle.save = None
            if not step.terminated:
                self._request, self._intent = after, None
                self.lifecycle.resolve('accepted', score=after.state.score)
                self.lifecycle.snapshot = after.snapshot_id
                raise
            # At a terminal step there is no next decision. The confirmed
            # ranking must still reach the parent even if a listener failed.
        if self.lifecycle:
            self.lifecycle.resolve('accepted', score=after.state.score)
            self.lifecycle.snapshot = after.snapshot_id
        self._request, self._intent = after, None
        self._phase = DecisionPhase.TERMINAL if step.terminated else DecisionPhase.COMMITTED
        if self.advisor is not None:
            self.advisor.resolve(True)
