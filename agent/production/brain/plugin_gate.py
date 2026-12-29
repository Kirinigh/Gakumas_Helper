"""Session-local injection of the already selected GKH campaign adviser.

Page and action pairs follow matto49/hiro-gakumas-hero df0d2ae9,
brain/plugin_gate.py (AGPL-3.0-or-later). No discovery or client creation.
"""

from contextlib import contextmanager
from contextvars import ContextVar

from agent.production.contracts import ActionKind as Kind

_adviser = ContextVar('cultivation_adviser', default=None)

# The local adviser checks its output against this page-specific vocabulary.
_COMMON = frozenset((Kind.WAIT, Kind.CONTINUE, Kind.NOOP))
ALLOWED_KINDS = {
    'ACTION_SELECT': _COMMON | {Kind.PRODUCE_NEXT},
    'SELECT_CARD': _COMMON | {Kind.ACTIVATE_EFFECT, Kind.EXCLUDE_CARD, Kind.REROLL},
    'SELECT_DRINK': _COMMON | {Kind.ACTIVATE_EFFECT, Kind.EXCLUDE_CARD, Kind.DISCARD_DRINK},
    'CONSULT': frozenset((Kind.REROLL, Kind.SHOP_BUY, Kind.SHOP_END, Kind.SHOP_UPGRADE_CARD)),
    'HIF_ROUND_INTERVAL': _COMMON | {Kind.REROLL, Kind.INTERVAL_BUY, Kind.INTERVAL_UPGRADE_CARD, Kind.INTERVAL_END},
    'SELECT_PITEM': _COMMON | {Kind.ACTIVATE_EFFECT},
    'EXAM_CARD_MOVE': _COMMON | {Kind.ACTIVATE_EFFECT},
    'PDRINK_MAX': _COMMON | {Kind.DISCARD_DRINK},
    'SPECIAL_GUIDANCE': frozenset((Kind.CUSTOMIZE_CARD, Kind.CUSTOMIZE_END)),
    'FORMATION': frozenset((Kind.SELECT_FORMATION,)),
    'QUALIFY_MEMORY': _COMMON | {Kind.SELECT_QUALIFY_MEMORY},
    'SKILL_CARD_CHANGE_1': _COMMON | {Kind.CHANGE_CARD},
    'SKILL_CARD_CHANGE_2': frozenset((Kind.CHANGE_CARD,)),
    'SKILL_CARD_REMOVAL': frozenset((Kind.REMOVE_CARD,)),
    'SKILL_CARD_ENHANCE': _COMMON | {Kind.ENHANCE_CARD},
    **dict.fromkeys(('PDRINK_MAX_CONFIRM', 'EXAM_RETRY'), frozenset((Kind.DIALOG,))),
    **dict.fromkeys(('STUDY', 'OUTING'), frozenset((Kind.EVENT_SELECT,))),
    **dict.fromkeys(('EVENT_CHOICE', 'NIA_SALES_PLACE', 'NIA_SALES_EVENT', 'NIA_AUDITION_SELECT'),
                    _COMMON | {Kind.EVENT_SELECT}),
}


@contextmanager
def bind(*, produce_decide, policy=None):
    session = None
    # ChinAI owns its whole segment, including any pages it delegates back
    # to the built-in decider. Do not chain a second adviser after a refusal.
    if produce_decide is None and policy is not None:
        from .external_produce import ProduceSession

        session = ProduceSession(policy)
    token = _adviser.set((produce_decide, session))
    try:
        yield session
    finally:
        _adviser.reset(token)
        if session is not None:
            session.end()


def produce_decide(page, state, n_options, kw, *, context, invalid, mode=None, idol=None, host=None):
    current = _adviser.get()
    if current is None:
        return None, None
    local, session = current
    if session is not None:
        return session.decide(page, state, n_options, kw, context=context, invalid=invalid, mode=mode, host=host)
    if local is not None:
        return local(page, state, n_options, kw, context=context, invalid=invalid, mode=mode, idol=idol)
    return None, None
