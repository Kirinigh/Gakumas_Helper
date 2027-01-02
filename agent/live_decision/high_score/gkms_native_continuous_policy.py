"""The catalog-backed variant of the common offline UI-network policy.

Use its own card mapping and history replay. Proposal, validation, secondary
selection and the receipt lifecycle stay in the common provider.
"""

from .gkms_v2_effects import V2EffectState
from .gkms_continuous_policy import VERSION as VERSION
from .gkms_continuous_policy import ObservedHandOrder as ObservedHandOrder
from .gkms_continuous_policy import GkmsContinuousPolicy as _ContinuousPolicy
from .gkms_continuous_policy import strong_policy as strong_policy
from .gkms_continuous_policy import verify_model_output as verify_model_output
from .gkms_native_shadow_adapter import TurnPlayHistory as TurnPlayHistory
from .gkms_native_shadow_adapter import build_shadow_observation


class GkmsContinuousPolicy(_ContinuousPolicy):
    default_observation = staticmethod(build_shadow_observation)

    def _initial_effects(self, state):
        return V2EffectState.initial(state)

    def _advance_history(self, action, step):
        return self.history.advance(action, step.request.state, step.events, cards=self.kernel.cards)
