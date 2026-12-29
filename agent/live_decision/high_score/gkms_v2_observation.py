"""Versioned UIObs projection for the native and Python rule hosts.

Contract: GKMSUINet 1fc50378753bd35fb239bebb77cb315c019915ff,
gkms_uinet/data/uiobs.v2.schema.json, encode2.py and policy.py. No model runs here.
"""
from copy import deepcopy
from dataclasses import replace

from .gkms_v2_effects import V2EffectState
from .gkms_shadow_adapter import ShadowMappingError, schedule_mapping, build_shadow_observation
from .hif_support_planning import uses_hand_support_for_strategy

_COMMON = ('exam', 'num', 'stance', 'status', 'ench', 'hand', 'deck', 'grave',
           'hold', 'lost', 'played', 'drinks', 'legal')
_EXAM = ('produce', 'step', 'plan', 'turn', 'limit', 'types', 'permil', 'crit', 'idol')
_NUM = ('score', 'stamina', 'max_stamina', 'block', 'playable', 'plays')
_V2_ONLY = ('timers', 'costs', 'pcount')


def _missing_fields(source, version, *, require_identity=False):
    """Report the absent fields without treating zero, an empty pile or Tower's null step as missing."""
    if not isinstance(source, dict):
        return ('observation',)
    fields = ['v'] if source.get('v') != f'uiobs.v{version}' else []
    for name, keys in (('exam', _EXAM), ('num', _NUM)):
        row = source.get(name)
        if not isinstance(row, dict):
            fields.append(name)
            continue
        for key in keys:
            if key == 'idol' and not require_identity:
                continue
            if key == 'step' and (not require_identity or row.get('produce') == 'tower') and key in row:
                continue
            if row.get(key) is None or key == 'idol' and not row[key]:
                fields.append(f'{name}.{key}')
    arrays = _COMMON[2:] + (_V2_ONLY if version == 2 else ())
    fields.extend(key for key in arrays if not isinstance(source.get(key), list))
    return tuple(fields)


def project_native_uiobs(uiobs, snapshot, exam, legal, *, version, customize_ids, observed_types):
    """Encode only visible fields, retaining the original idol ID for the v1 provider."""
    if type(version) is not int or version not in (1, 2):
        raise ValueError('decision_box_unknown_observation_version')
    if version == 1:
        source = uiobs.from_engine(snapshot, exam, legal, customize_ids=customize_ids)
        result = {key: source[key] for key in _COMMON if key in source}
        result['v'] = 'uiobs.v1'
        if isinstance(result.get('exam'), dict):
            result['exam'] = dict(result['exam'], idol=exam.get('idol'))
    else:
        from ..idol_road_native import native_v2

        source = native_v2(uiobs, snapshot, exam, legal, customize_ids=customize_ids)
        result = {key: source[key] for key in ('v', *_COMMON, *_V2_ONLY) if key in source}
    if missing := _missing_fields(result, version):
        raise ValueError(f'uiobs.v{version}_fields_incomplete:' + ','.join(missing))
    if exam.get('lesson'):
        result['exam'].update(types=[], permil=[0, 0, 0])
    elif exam['produce'] == 'tower':
        result['exam']['types'] = list(observed_types)
    return result


def _timers(state, exam_effects, master_schedules):
    effects = {} if exam_effects is None else exam_effects
    rows = []
    for ref in state.scheduled_effects:
        if ref.remaining_turns == 0 or ref.remaining_uses == 0 or ref in master_schedules:
            continue
        mapping = schedule_mapping(ref)
        if mapping is None:
            raise ShadowMappingError('v2_scheduled_effect_unmapped')
        _, mode, phase, delay, _, _, _, installer_id = mapping
        if mode != 'timer_not_in_protocol':
            continue
        # The ordinary source validated a one-shot start-of-turn timer. The
        # visible payload is its child effect, not the installer effect ID.
        installer = effects.get(installer_id) or {}
        child = installer.get('chainProduceExamEffectId')
        if (phase != 'TURN' or ref.trigger_phase.value != phase or not ref.direct_on_trigger
                or ref.remaining_uses != 1 or not 1 <= ref.turns_until_fire <= delay
                or installer.get('id') != installer_id
                or installer.get('effectType') != 'ProduceExamEffectType_ExamEffectTimer'
                or installer.get('effectValue1') != delay or installer.get('effectValue2') != 0
                or installer.get('effectCount') != 1 or not isinstance(child, str)
                or not child or effects.get(child, {}).get('id') != child):
            raise ShadowMappingError('v2_timer_requires_verified_installer_and_child')
        rows.append([ref.turns_until_fire, child, 0])
    return rows


def project_v2(shadow, *, exam_effects=None, effects=None):
    """Reuse the verified roots and physical bindings from build_shadow_observation.

    The optional table is an already loaded, ID-indexed ProduceExamEffect table.
    Positive cost/play-count totals alone cannot identify the original target,
    layers or expiry. Such roots receive no mock model input.
    """
    state = shadow.request.state
    if ((shadow.status == 'supported' or any(reason.startswith('hand_support_tier_unmapped:816:')
                                            for reason in shadow.reason_codes))
            and any(not uses_hand_support_for_strategy(fact) for fact in state.hand_support)):
        # Partial correction of hand.u would retain legality computed using ++.
        return replace(shadow, status='unsupported', observation=None, bindings=(),
                       reason_codes=('v2_816_requires_original_plus_root',))
    if shadow.status != 'supported':
        return shadow
    source = shadow.observation
    try:
        if missing := _missing_fields(source, 1, require_identity=True):
            raise ShadowMappingError('v2_common_fields_incomplete:' + ','.join(missing))
        exam = source['exam']
        if exam['produce'] == 'tower':
            if exam['step'] is not None or type(exam['plan']) is not int or exam['plan'] != 0 or exam['crit'] != [0, 0, 0]:
                raise ShadowMappingError('v2_tower_exam_fields_invalid')
        if source['legal'] != [list(binding.token) for binding in shadow.bindings]:
            raise ShadowMappingError('v2_legal_list_differs_from_bindings')
        effects = V2EffectState.initial(state) if effects is None else effects
        if not effects.matches(state):
            raise ShadowMappingError('v2_effect_provenance_disagrees_with_state')
        reasons = tuple(reason for row, reason in (
            (effects.cost, 'v2_costs_source_and_layers_unresolved'),
            (effects.replay, 'v2_pcount_search_and_duration_unresolved'),
        ) if row is None)
        if reasons:
            return replace(shadow, status='unsupported', observation=None, bindings=(), reason_codes=reasons)
        timers = _timers(state, exam_effects, shadow.master_schedules)
    except ShadowMappingError as error:
        return replace(shadow, status='unsupported', observation=None, bindings=(), reason_codes=(str(error),))
    observation = {field: deepcopy(source[field]) for field in _COMMON}
    observation.update(v='uiobs.v2', timers=timers,
        costs=[list(effects.cost)] if effects.cost else [], pcount=[list(effects.replay)] if effects.replay else [])
    residuals = tuple(row for row in shadow.compression_evidence if row['local_field'] not in
        ('scheduled_effects.timer', 'nullify_cost_cards', 'double_card_effects_remaining'))
    return replace(shadow, observation=observation, compression_evidence=residuals)


def build_v2_observation(request, kernel, context, history, *, exam_effects=None, effects=None):
    """Rebuild from the ordinary 816+ when a historical input recorded live 816++."""
    state = request.state
    kept = tuple(fact for fact in state.hand_support if uses_hand_support_for_strategy(fact))
    if kept == state.hand_support or history is None or history.state != state:
        source = build_shadow_observation(request, kernel, context, history)
    else:
        request.validate()
        ordinary = replace(state, hand_support=kept)
        source = build_shadow_observation(replace(request, state=ordinary), kernel, context,
                                          replace(history, state=ordinary))
    projected = project_v2(source, exam_effects=exam_effects, effects=effects)
    if projected.status == 'supported' and hasattr(state, 'projected_stage_enchants'):
        projected.observation['ench'].extend(state.projected_stage_enchants())
    # Scored hand forms, playable flags and legal tokens come from the ordinary
    # root. The bind-time identity and last legality check use the caller's root.
    return replace(projected, request=request)
