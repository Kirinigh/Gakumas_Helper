"""Coordinate an opt-in rule 91 provider over independent, public H.I.F. samples.

The provider is supplied by the isolated runtime, never by the request. Keep
the current screen's legal action tokens authoritative, even for a provider
whose scored line contains hypothetical follow-up moves.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from functools import cache


@cache
def _prefixes():
    # The isolated worker does not import the UI package. Reuse the existing
    # action/target mapping only, without installing a rule 77 runtime.
    spec = importlib.util.spec_from_file_location('hif_prefixes', Path(__file__).with_name('chinai77_search.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _valid_token(token):
    return (token == ('end',) or len(token) == 2 and token[0] in ('play', 'drink')
            and type(token[1]) is int and token[1] >= 0)


def decide(master, solver, position, samples, paired, legal, *, has_parts, provider):
    """Nominate on one group of samples and compare on a disjoint group."""
    _require(solver.nat.exam_rules_version == 91, 'wrong_exam_rules')
    _require(samples and len(samples) == len(paired)
             and len({seed for seed, _ in (*samples, *paired)}) == 2 * len(samples), 'incomplete_sample_bank')
    observed = tuple(map(tuple, position['legal']))
    _require(legal and len(observed) == len(legal) and all(map(_valid_token, observed))
             and legal == set(observed), 'changed_legal_actions')
    prefixes = _prefixes()
    stats = dict(rules=91, score_parts='receipt' if has_parts else 'unknown',
                 expansions=0, extra_expansions=0, simulated_shops=0, limitations=[])
    candidates = {}
    with provider.planning(master, solver, position, has_parts, samples[0][0], stats) as plan:
        for i, (seed, sample) in enumerate(samples):
            for line in plan.propose(sample, seed, primary=i == 0):
                key = prefixes.head(sample, line)
                if _valid_token(key[0]) and key[0] in legal and key not in candidates:
                    targets = prefixes._targets(position, key)
                    if not key[1] or targets:
                        candidates[key] = targets
        _require(candidates, 'no_legal_public_prefix')
        stats['public_candidates'] = len(candidates)
        chosen = next(iter(candidates))
        if len(candidates) > 1 or plan.compare_single or chosen[1]:
            chosen = plan.compare(prefixes, paired, tuple(candidates))
        _require(chosen in candidates and _valid_token(chosen[0]), 'unverified_exam_proposal')
    _require(chosen[0] in legal and type(stats['expansions']) is int and stats['expansions'] > 0
             and stats.get('objective'), 'incomplete_exam_evidence')
    return dict(action=chosen[0], targets=candidates[chosen], worlds=len(samples),
                expansions=stats['expansions'], evaluation=stats)
