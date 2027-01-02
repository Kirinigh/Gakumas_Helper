"""Select battle policies from the observed state and the host's capabilities."""

import time
from dataclasses import dataclass
from collections.abc import Callable

from agent.strategy_registry import ProviderSpec, PolicyRegistry
from agent.route.battle_policy import (
    UINET_HN,
    FAST_PROFILE,
    CHINAI_PROFILE,
    STRONG_PROFILE,
    BATTLE_PROFILES,
    FORMAL_PROFILES,
    HIF_EXPERIMENTS,
    UINET21_PROFILE,
)

from .contracts import BattleStrategy, DecisionRequest


def network_observation_version(profile):
    """Both rule hosts use the same profile-to-UIObs contract."""
    spec = describe_policy(profile)
    if spec is None or spec.version is None:
        raise ValueError('decision_box_unknown_network_profile')
    return spec.version


def _check_version(model, version):
    # Runtime loaders label both versions. Keep lightweight unversioned
    # decision callbacks usable by offline hosts.
    declared = getattr(model, 'version', None)
    if declared is not None and (type(declared) is not int or declared != version):
        raise ValueError(f'decision_box_network_version_mismatch:uiobs.v{version}:model.v{declared}')


def _hif_network(profile, *, context, event, catalog_path):
    from .hif_fast_native import HifFastNativePolicy, observed_exam_context

    bundle = context.gkh_hif_opening_state
    candidate = getattr(context, 'gkh_hif_mcts_policy', None)
    if candidate is None:
        if event.get('event') != 'live_opening_state' or event.get('accepted') is not True:
            raise ValueError('fast_native_requires_complete_opening_or_history_cache')
        facts = observed_exam_context(bundle, context.gkh_hif_live_context,
            round_context=getattr(context, 'gkh_hif_round_context', None))
        candidate = HifFastNativePolicy(bundle, exam_context=facts, profile=profile,
                                        source=f'complete opening {bundle.run_id}:{bundle.revision}')
        context.gkh_hif_mcts_policy = candidate
    elif not isinstance(candidate, HifFastNativePolicy) or not candidate.matches_context(
            bundle.kernel, run_id=bundle.run_id, revision=bundle.revision, profile=profile):
        raise ValueError('fast_native_restored_profile_or_epoch_mismatch')
    else:
        # An in-memory handoff reuses a provider without going through its loader.
        _check_version(candidate.policy.model, network_observation_version(profile))
    candidate.before_secondary = getattr(context, 'gkh_hif_fast_secondary_start', None)
    candidate.after_secondary = getattr(context, 'gkh_hif_mcts_cache_sink', None)
    return candidate


def _hif_search(profile, *, context, event, catalog_path):
    from .hif_mcts_native import HifMctsNativePolicy, HifMctsSelectedIntentPolicy, profile_configuration

    _, configuration = profile_configuration(profile)
    bundle = context.gkh_hif_opening_state
    journal = getattr(context, 'gkh_hif_gray_selected_source', None)
    if journal is not None:
        candidate = HifMctsSelectedIntentPolicy(bundle, baseline=event, journal=journal, profile=profile)
        if profile == STRONG_PROFILE:
            verify_cache = getattr(context, 'gkh_hif_mcts_verify_selected_cache', None)
            if not callable(verify_cache):
                raise ValueError('strong_selected_intent_requires_complete_cache_verification')
            verify_cache(bundle, candidate)
        context.gkh_hif_mcts_policy = None
        return candidate

    candidate = getattr(context, 'gkh_hif_mcts_policy', None)
    if candidate is None or not candidate.matches_context(
            bundle.kernel, run_id=bundle.run_id, revision=bundle.revision, profile=profile):
        host_deadline = getattr(context, 'gkh_hif_mcts_session_deadline', None)
        deadline = host_deadline() if profile == STRONG_PROFILE and callable(host_deadline) else time.perf_counter() + 420.
        retrieval_ready = (getattr(context, 'gkh_hif_mcts_retrieval_ready', False) is True
            and callable(getattr(context, 'gkh_hif_choice_transaction', None))
            and callable(getattr(context, 'gkh_hif_choice_journal', None)))
        candidate = HifMctsNativePolicy(bundle.kernel, run_id=bundle.run_id, revision=bundle.revision,
            planning_seed=configuration['planning_seed_base'], profile=profile, deadline=deadline,
            secondary_ready=False, retrieval_ready=retrieval_ready,
            information_boundary_execution=getattr(context, 'gkh_hif_information_boundary_execution', False) is True)
        context.gkh_hif_mcts_policy = candidate
    if profile == STRONG_PROFILE:
        start_window = getattr(context, 'gkh_hif_mcts_window_start', None)
        if not callable(start_window):
            raise ValueError('strong_native_requires_persistent_window_budget')
        candidate.before_planning_window = start_window
    return candidate


def _frozen_hybrid(_profile, *, context, event, catalog_path):
    from .hif_hybrid import load_frozen_hif_candidate

    return load_frozen_hif_candidate(context.gkh_hif_opening_state.kernel,
                                    catalog_path.parent / 'hif_policy_candidates' / 'ppo-27502-v1.json')


def _visible_hybrid(_profile, *, context, event, catalog_path):
    from .hif_hybrid import load_visible_hif_candidate

    return load_visible_hif_candidate(context.gkh_hif_opening_state.kernel,
                                     catalog_path.parent / 'hif_policy_candidates' / 'ppo-27502-v1.json')


def _bind_hif_policy(factory, profile, *, context, event, catalog_path):
    """Bind the shared factory's policy to the HIF hand and receipt contract."""
    from .live_policy import BoundHifOpeningPolicy

    if (getattr(context, 'gkh_hif_information_boundary_execution', False) is True
            and profile not in FORMAL_PROFILES):
        raise ValueError('information boundary execution requires the strong reference experiment')
    context.gkh_hif_complete_opening_event = event if event.get('event') == 'live_opening_state' else None
    candidate = factory(profile, context=context, event=event, catalog_path=catalog_path)
    return BoundHifOpeningPolicy(context.gkh_hif_opening_state, action_order=event['core']['fields'][5],
        decision_policy=candidate, hold_ready=callable(getattr(context, 'gkh_hif_hold_transaction', None)))


def network_policy(profile, kernel, context, initial, *, source, planning_seed, deadline, model=None,
                   opening_hand_order=None, use_observed_hand_order=False, model_path=None,
                   model_sha256=None, exam_effects=None):
    from functools import partial

    from .. import hif_gkms_runtime as runtime
    from .gkms_v2_effects import CatalogV2RuleSources, effect_sources
    from .gkms_v2_observation import build_v2_observation
    from .gkms_continuous_policy import GkmsContinuousPolicy

    observation_builder = None
    v2_sources = None
    options = {}
    if getattr(context, 'use_host_legality', False):
        from ..idol_road_runtime import TowerChoicePolicy

        options['secondary_factory'] = TowerChoicePolicy
    version = network_observation_version(profile)
    if model is None:
        from .gkms_master_enchants import requires_memory_master

        native_memory = requires_memory_master(kernel)
        if version == 2:
            from ..idol_road_card_rules import TowerCardKernel

            model = runtime.load_uinet21(model_path, model_sha256=(
                runtime.UINET21_SHA256 if model_sha256 is None else model_sha256),
                native_rules=isinstance(kernel, TowerCardKernel) or native_memory)
        else:
            model = runtime.load_model(native_rules=True) if native_memory else runtime.load_model()
    _check_version(model, version)
    if version == 2:
        observation_builder = (runtime.uinet21_observation_builder() if exam_effects is None
            else partial(build_v2_observation, exam_effects=exam_effects))
        tables = runtime.uinet21_master()
        v2_sources = (CatalogV2RuleSources(kernel, tables) if getattr(context, 'use_host_legality', False)
                      else effect_sources(tables))
    return GkmsContinuousPolicy(kernel, model, context, initial, source=source,
        planning_seed=planning_seed, deadline=deadline, opening_hand_order=opening_hand_order,
        use_observed_hand_order=use_observed_hand_order, observation_builder=observation_builder,
        v2_sources=v2_sources, **options)


def _python_network(profile, *, kernel, planning_seed, deadline, context=None, state=None,
                    source=None, history=None, opening=None, **options):
    if context is None or state is None or not source:
        raise ValueError('decision_box_network_requires_exam_and_play_history')
    policy = network_policy(profile, kernel, context, state, source=source,
                            planning_seed=planning_seed, deadline=deadline, **options)
    if history is not None:
        policy.history = history
    return policy


def _python_strong(_profile, *, kernel, planning_seed, deadline, **_):
    from .gkms_continuous_policy import strong_policy

    return strong_policy(kernel, planning_seed=planning_seed, deadline=deadline)


def _python_rust(_profile, *, kernel, context=None, state=None, source=None, **_):
    from .tower_gnrpa import RustTowerPolicy

    if getattr(context, 'formation', None) is None or state is None or not source:
        raise ValueError('decision_box_rust_gnrpa_requires_tower_formation')
    return RustTowerPolicy(kernel, context, state, source=source)


@dataclass(frozen=True)
class NativePolicy:
    model: object
    observation_version: int | None
    open_search: Callable | None = None
    open_strategy: Callable[[DecisionRequest], BattleStrategy] | None = None
    open_session_strategy: Callable | None = None


def _native_network(profile, *, model=None, exam=None):
    from ..hif_gkms_runtime import load_model, load_uinet21

    version = network_observation_version(profile)
    if profile == UINET_HN:
        from .exam_models import hn_policy

        return hn_policy(model=model, exam=exam)
    if model is None:
        loader = load_uinet21 if version == 2 else load_model
        model = loader(native_rules=True)
        if version == 2 and exam:
            from .exam_models import fill_archetypes

            fill_archetypes(model, exam)
    _check_version(model, version)
    return NativePolicy(model, version)


def _native_chinai(_profile, *, model=None, exam=None):
    from agent.route.chinai77 import current_campaign
    from agent.route.chinai77_policy import IDOL

    campaign = current_campaign()
    if (campaign is None or not isinstance(exam, dict) or exam.get('idol') != IDOL
            or exam.get('produce') not in ('produce-007', 'produce-008') or exam.get('lesson')):
        raise ValueError('chinai77_requires_active_hif_exam')
    if getattr(campaign, 'strict', False):
        return NativePolicy(None, 2, open_session_strategy=campaign.open_battle)
    fallback = _native_network('uinet-2.1', model=model, exam=exam)
    return NativePolicy(fallback.model, fallback.observation_version, open_session_strategy=campaign.open_battle)


def _native_shuki(profile, **options):
    from .exam_models import shuki_policy

    return shuki_policy(profile, **options)


def _native_rust(_profile, *, model=None, exam=None):
    from .tower_gnrpa import open_native_tower_search

    if exam is not None:
        raise ValueError('decision_box_unknown_native_profile')
    return NativePolicy(model, 1, open_native_tower_search)


def _native_gakumas_engine(_profile, *, model=None, exam=None):
    if exam is not None:
        raise ValueError('decision_box_unknown_native_profile')
    from .tower_gakumas_engine import open_search

    return NativePolicy(None, 2, open_search)


def _screen_policy(profile, *, host, opening_drinks):
    from agent.production.brain import battle as brain_battle
    from agent.production.defaults import advisor as defaults_advisor


    brain = brain_battle.BattleBrain(None)
    base_advisor = defaults_advisor.RuleLLMAdvisor
    recommend = None
    if profile == 'recommended':
        from ..live_core.screen import game_recommendation

        recommend = game_recommendation(host, opening_drinks=opening_drinks)
    visual_only = recommend is not None

    class ScreenAdvisor(base_advisor):
        def __init__(self):
            self.brain, self.profile, self.round_no = brain, None, None

        def decide(self, state, memory, previews, legal):
            from agent.production import contracts

            if visual_only:
                return contracts.Decision(legal[0], source='recommended')
            return super().decide(state, memory, previews, legal)

    return brain, ScreenAdvisor(), recommend


def _visible_recommended(_profile, *, opening_drinks=False):
    from ..live_core.policies import ScreenRecommendation

    return ScreenRecommendation(opening_drinks=opening_drinks)


def _maa_recommended(_profile, *, card_info):
    def select(rows, *, wait_elapsed):
        suggested, unusable, playable, suggestion, best = card_info(rows)
        return (unusable > 0 and not (suggested or playable),
                suggestion if suggested else best if playable == 1 or wait_elapsed else None)

    return select


def _hif_joint_search(_profile, *, context, event, catalog_path):
    # BoundHifOpeningPolicy supplies the original joint-search planner.
    return None


_ORDINARY = frozenset({'hajime', 'nia'})
_HIF = frozenset({'qualify', 'main'})
_TOWER = frozenset({'tower'})
_MAIN = frozenset({'main'})
_ALL = _ORDINARY | _HIF | _TOWER | {'legend'}


@dataclass(frozen=True)
class PolicySpec(ProviderSpec):
    """One registration. Modes describe admission, not permission to dispatch."""

    requires_stage: bool = False
    full_deck: bool = False
    raw_engine: bool = False
    advisor: bool = False
    screen_resume: bool = False
    stage_fallback: str | None = None
    # Never intercept an accepted action. A fallback may only replace a new proposal.
    fallback: Callable | None = None


def _check_hn():
    from .exam_models import require_hn
    require_hn()


def _check_shuki():
    from .exam_models import require_shuki
    require_shuki()


def _check_fast():
    from agent.live_decision.hif_gkms_runtime import require_resources
    require_resources()


def _check_strong():
    from agent.route.battle_policy import preflight_strong_provider
    preflight_strong_provider()


def _network(modes, version, **options):
    return PolicySpec(dict(python=_python_network, native=_native_network), modes, version,
                      advisor=True, screen_resume=True, **options)


_BUILTINS = {
    CHINAI_PROFILE: PolicySpec(dict(native=_native_chinai), _HIF, 2, raw_engine=True, screen_resume=True),
    **{name: PolicySpec(dict(native=_native_shuki), _HIF, 2, preflight=_check_shuki,
                        advisor=True, screen_resume=True) for name in HIF_EXPERIMENTS},
    'uinet-1.1': _network(_ORDINARY | _TOWER | {'qualify'}, 1),
    'uinet-2.1': _network(_ALL, 2),
    UINET_HN: PolicySpec(dict(native=_native_network), _ORDINARY | {'legend'}, 2, preflight=_check_hn,
                         advisor=True, screen_resume=True),
    'strong': PolicySpec(dict(python=_python_strong), _TOWER, full_deck=True, screen_resume=True),
    'rust-gnrpa': PolicySpec(dict(python=_python_rust, native=_native_rust), _TOWER,
                             requires_stage=True, raw_engine=True, advisor=True, screen_resume=True, stage_fallback='uinet-2.1'),
    'gakumas-engine': PolicySpec(dict(native=_native_gakumas_engine), _TOWER,
                                 requires_stage=True, raw_engine=True, advisor=True, full_deck=True),
    'recommended': PolicySpec(dict(screen=_screen_policy, maa=_maa_recommended, visible=_visible_recommended),
                              _ALL - _MAIN, advisor=True, screen_resume=True),
    'hiro-screen': PolicySpec(dict(screen=_screen_policy), advisor=True),
    FAST_PROFILE: PolicySpec(dict(python=_python_network, hif=_hif_network), _MAIN, 1, preflight=_check_fast),
    UINET21_PROFILE: PolicySpec(dict(python=_python_network, native=_native_network, hif=_hif_network),
                                _MAIN, 2, advisor=True),
    STRONG_PROFILE: PolicySpec(dict(hif=_hif_search), _MAIN, preflight=_check_strong),
    'hif-mcts-v22-trial': PolicySpec(dict(hif=_hif_search)),
    'hybrid-ppo27502-adaptive-v1': PolicySpec(dict(hif=_frozen_hybrid)),
    'hybrid-ppo27502-visible-d-trial-v1': PolicySpec(dict(hif=_visible_hybrid)),
    'joint-search': PolicySpec(dict(hif=_hif_joint_search)),
}


# Built-in loaders have their own detailed diagnostics and some are also used
# outside their selectable modes in offline experiments.
_CATALOG = PolicyRegistry('battle', _BUILTINS, reserved=BATTLE_PROFILES)
_PROVIDERS = _CATALOG.providers


def register_policy(key, *, modes, shared=None, model_loader=None, native=None, python=None, version=None,
                    label=None, label_hant=None, preflight=None, requires_stage=False, full_deck=False, raw_engine=False,
                    advisor=False, screen_resume=False, stage_fallback=None, fallback=None):
    """Register trusted, local code. No discovery, downloads, devices or automatic mode promotion.

    Pass a shared(opening) strategy, a model_loader(exam) for an existing UIObs contract,
    or an explicit native(profile, *, model, exam) adapter. The latter two may also provide
    python(profile, **options). Optional fallback(request, legal, error) owns proposal failures.
    """
    modes = frozenset(modes)
    alternate = describe_policy(stage_fallback)
    if (not modes or not modes <= _ALL or sum(f is not None for f in (shared, native, model_loader)) != 1
            or any(f is not None and not callable(f) for f in (shared, native, model_loader, python, preflight, fallback))
            or (shared is not None and python is not None)
            or (version is not None and (type(version) is not int or version not in (1, 2)))
            or (raw_engine and native is None)
            or (requires_stage and (modes != _TOWER or native is None))
            or (stage_fallback is not None and (not requires_stage or not supports_native_policy(stage_fallback)
                                                or alternate.requires_stage))):
        raise ValueError('battle_policy_registration_invalid')
    if model_loader is not None:
        if version is None:
            raise ValueError('decision_box_unknown_observation_version')

        def network(exam, model):
            candidate = model if model is not None else model_loader(exam)
            _check_version(candidate, version)
            if not callable(getattr(candidate, 'decide', None)):
                raise ValueError('decision_box_policy_interface_incomplete')
            return candidate

        def native(_profile, *, model=None, exam=None):
            return NativePolicy(network(exam, model), version)

        if python is None:
            def python(profile, *, context, model=None, **options):
                # The loader already owns its artifact. Never silently ignore
                # a supplied checkpoint or load the built-in UINet in its place.
                if options.get('model_path') is not None or options.get('model_sha256') is not None:
                    raise ValueError('decision_box_registered_model_owns_weight')
                exam = None
                if getattr(context, 'produce', None) not in (None, 'tower'):
                    exam = dict(produce=context.produce, step=context.step, plan=context.plan,
                                idol=context.idol, crit=list(context.criteria))
                return _python_network(profile, context=context, model=network(exam, model), **options)

    providers = {k: v for k, v in dict(shared=shared, native=native, python=python).items() if v is not None}
    spec = PolicySpec(providers, modes, version, label, preflight, requires_stage, full_deck,
                      raw_engine=raw_engine, advisor=advisor, screen_resume=screen_resume,
                      stage_fallback=stage_fallback, fallback=fallback, label_hant=label_hant)
    return _CATALOG.register(key, spec)


def describe_policy(profile):
    spec = _CATALOG.describe(profile)
    # Old in-process experiments registered a bare mapping with just a shared builder.
    if isinstance(spec, dict):
        return PolicySpec(spec, _ALL if 'shared' in spec else frozenset())
    return spec


def registered_profile(profile):
    """A declared extension, distinct from old private builder-only experiments."""
    value = _CATALOG.extensions.get(profile) if isinstance(profile, str) else None
    return value is not None and not isinstance(value, dict)


def policy_options():
    """Stable IDs and display metadata, with no model loading at build time."""
    return tuple((key, describe_policy(key)) for key in _PROVIDERS)


def mode_for_exam(produce):
    if produce == 'tower':
        return 'tower'
    if produce in ('produce-007', 'produce-008'):
        return 'qualify' if produce == 'produce-007' else 'main'
    from agent.production.state.modes import MODES
    mode = MODES.get(produce)
    return ('legend' if mode.difficulty == 'legend' else mode.family) if mode else None


def supports_mode(profile, mode):
    spec = describe_policy(profile)
    return spec is not None and mode in spec.modes


def allows_screen_resume(profile):
    """The package or route may narrow this further when a dispatch is outstanding."""
    spec = describe_policy(profile)
    return spec is None or spec.screen_resume


def prepare_policy(profile):
    _CATALOG.prepare(profile)


def _providers(profile):
    return spec.providers if (spec := describe_policy(profile)) is not None else {}


def shared_policy_builder(profile):
    """A single shared registration can consume the common battle contract."""
    return _providers(profile).get('shared')


def use_exam_advisor(client, *, modes, timeout_s=30.):
    """Opt into local advice for selected modes in this task's context only."""
    from agent.production.exam_advisor import bind

    return bind(client, modes=modes, timeout_s=timeout_s)


def exam_advisor_for(profile, backend):
    """Do not intercept registered packages, custom planners or recorded actions."""
    from agent.production.exam_advisor import current

    spec = describe_policy(profile)
    if backend not in ('native', 'screen') or spec is None or not spec.advisor:
        return None
    if backend not in spec.providers and not (backend == 'native' and 'shared' in spec.providers):
        return None
    advisor = current()
    if advisor is not None:
        from agent.route.chinai77 import current_campaign

        # The campaign also owns the steps it delegates to its built-in fallback.
        if current_campaign() is not None:
            return None
    return advisor


def supports_native_policy(profile, *, cultivation=False):
    spec = describe_policy(profile)
    if not spec or not ('native' in spec.providers or 'shared' in spec.providers):
        return False
    return bool(spec.modes - _TOWER) if cultivation else 'tower' in spec.modes


def uses_hif_transaction(profile):
    """Whether the selected finals policy requires the existing HIF receipt contract."""
    providers = _providers(profile)
    return 'hif' in providers and not supports_native_policy(profile, cultivation=True)


def build_battle_policy(profile, *, backend='python', **options):
    """Construct one registered provider with the inputs its host supplies."""
    error = {'native': 'decision_box_unknown_native_profile', 'hif': 'unsupported_hif_policy_profile'}
    spec = describe_policy(profile)
    if registered_profile(profile):
        exam = options.get('exam')
        produce = exam.get('produce') if isinstance(exam, dict) else getattr(options.get('context'), 'produce', None)
        mode = mode_for_exam(produce) or getattr(getattr(options.get('opening'), 'facts', None), 'mode', None)
        if mode is not None and mode not in spec.modes:
            raise ValueError(error.get(backend, 'decision_box_unknown_profile'))
    factory = _providers(profile).get(backend)
    if factory is None:
        shared = shared_policy_builder(profile)
        if shared is not None and backend == 'native':
            return NativePolicy(None, None, open_strategy=shared)
        if shared is not None and backend == 'python':
            return shared(options['opening'])
        raise ValueError(error.get(backend, 'decision_box_unknown_profile'))
    if backend == 'hif':
        return _bind_hif_policy(factory, profile, **options)
    provider = factory(profile, **options)
    if backend == 'native' and registered_profile(profile) and spec.version is not None:
        if provider.observation_version != spec.version:
            raise ValueError('decision_box_observation_version_mismatch')
        if provider.model is not None:
            _check_version(provider.model, spec.version)
    return provider
