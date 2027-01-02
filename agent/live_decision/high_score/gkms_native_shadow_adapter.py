"""Project catalog-backed UIObs through the common, device-free observation contract.

Always resolve card and bottle identity from this installation. Only the shared
mapper may attach a known effect, after checking the original card form.
"""

from . import gkms_shadow_adapter as _shared

UINET_REVISION = _shared.UINET_REVISION
MASTER_REVISION = _shared.MASTER_REVISION
ExamContext = _shared.ExamContext
ActionBinding = _shared.ActionBinding
ShadowMappingError = _shared.ShadowMappingError
ShadowObservation = _shared.ShadowObservation
TurnPlayHistory = _shared.TurnPlayHistory


def build_shadow_observation(request, kernel, context, history):
    return _shared.build_shadow_observation(request, kernel, context, history, catalog_only=True)
