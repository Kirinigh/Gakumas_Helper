"""Simulation-only actions on the retained gakumas_exam battle interface.

Contract from matto49/hiro-gakumas-hero df0d2ae9, sim/env.py (AGPL-3.0-or-later).
"""


def clone(env):
    """Copy mutable battle state while retaining shared card definitions."""
    return env.clone()


def fast_apply(env, action: dict) -> None:
    """Advance a legal action on a private simulation branch."""
    env._apply(action)
