"""Research helpers for the shared runtime UIObs v2 projection."""

from agent.live_decision.high_score.gkms_shadow_adapter import ShadowMappingError
from agent.live_decision.high_score.gkms_v2_observation import project_v2 as project_v2
from agent.live_decision.high_score.gkms_v2_observation import build_v2_observation as build_v2_observation
from agent.live_decision.high_score.gkms_continuous_policy import verify_model_output


def bind_mock_output(shadow, output, *, request, kernel):
    """Resolve the fake response's argmax to its original instance and physical slot."""
    if shadow.status != 'supported' or (shadow.observation or {}).get('v') != 'uiobs.v2':
        raise ShadowMappingError('v2_mock_requires_projected_ordinary_state')
    if shadow.observation['legal'] != [list(binding.token) for binding in shadow.bindings]:
        raise ShadowMappingError('v2_legal_list_differs_from_bindings')
    token = verify_model_output(output, shadow.observation)
    return shadow.bind_action(token, request=request, kernel=kernel)
