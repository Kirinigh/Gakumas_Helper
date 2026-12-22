"""Adapt the pinned solver's planning functions to a fresh public snapshot.

Loaded only by the isolated Rule 77 worker. Simulation origins, target indexes
and continuation moves never become game inputs.
"""
from __future__ import annotations

import sys
from copy import deepcopy
from math import ceil
from types import SimpleNamespace
from pathlib import Path

_SOURCE = '3693a9893c04f81b2f6821636d9c4e66cb971c97140eb6c24de2ca04e68e98c2'
_PHASE = {'AUDITION_MID1': 'mid1', 'AUDITION_MID2': 'mid2', 'AUDITION_FINAL': 'final'}
_DEPTH = 7


def load(root, master, solver):
    # Only the distribution already checked by verify_solver. Keep its bare
    # module names and fidelity77's reversible patches out of the Maa process.
    base = root / 'engine/project/build/decision77/sources' / _SOURCE
    paths = [root / 'worker', *(base / part for part in
             ('decision77', 'pick_sampling77', 'pick2b_v3', 'pick2b', 'hif77_fix', 'screen77'))]
    home = Path(sys.executable).parent
    if home.name.lower() == 'scripts':
        paths.append(home.parent / 'Lib/site-packages')  # NumPy in the project's venv under -I -S
    for path in paths:
        if str(path) not in sys.path:
            sys.path.append(str(path))
    import v3
    v3.OUT = root / 'build/pick2b_v3'
    from GKMSPS.ps import exam

    exam._M.update(ns=solver, m=master)


def selection_rank(resources, stage, result):
    import rl_colors
    from GKMSPS.ps import sim
    from fidelity77 import rewards

    gains = sim.Sim.selection_gain_preview(SimpleNamespace(s=resources), stage, result['parts'])
    stars = rewards.star_gain(stage, result['score'], resources['star_permil'])
    return rl_colors._priority(resources, stage, result, gains, stars, 'ceiling')


def selection(sample, solver, stage, resources, seed, primary, stats):
    import rl_colors
    from GKMSPS.ps import exam
    from GakumasCLI.scenario import timeline
    from GakumasCLI.native.native_search import timeline_version

    lines = []
    for i, (split, allowance) in enumerate(rl_colors._searches(resources, stage, 'ceiling', 120000)):
        rules = rl_colors._rules(solver, timeline, timeline_version(solver.nat.lib), stage, split, 'ceiling')
        path, info = solver.policy_search(sample, seed=seed + i * 1877, transitions=allowance, levels=2, rules=rules)
        if info['status'] or not path:
            raise ValueError('incomplete_selection_search')
        copy = sample.clone()
        objective, *_ = rl_colors._play(copy, path, rules, primary)
        result = exam.result(copy)
        if objective != info['best_score'] or sum(result['parts']) != result['score']:
            raise ValueError('inconsistent_selection_search')
        stats['expansions'] += info['expansions']
        lines.append((selection_rank(resources, stage, result), path))
    stats['color_trials'] = len(lines)
    return [max(lines, key=lambda row: row[0])[1]]


def finalists(sample, stage, par, primary, seed, left, spent, stats):
    import policy
    import joint77
    import lines77
    import rl_deep

    calls = []
    base = joint77.proposals(sample, seed, par, stage, primary, calls, [])
    # Depth 7 is an allowance for an exam, not for every repeated UI read.
    # Keep the author's exploration and drink reserve profiles, and spread
    # the remaining extra calls over the still available turns.
    remaining = max(0, rl_deep.budgets(_DEPTH)[stage] * par['base'] - spent) // par['base']
    cap = ceil(remaining / left)
    candidates, record = rl_deep._extend(base, sample, par, stage, primary, calls, cap, lines77, policy.drink)
    stats.update(extra_expansions=record['extra_expansions'], starts=record['starts'], suffixes=record['suffixes'],
                 candidates=len(candidates), reserve_masks=record['masked'], additional_slots=cap)
    stats['expansions'] += sum(c[1] for c in calls)
    if stage:
        return [max(candidates, key=lambda c: c.raw).moves]
    return [c.moves for c in candidates]


def _trial(resources, position, par, j):
    """A hypothetical R1 close, never a resumed simulator save or an issued command."""
    import shop77
    from GKMSPS.ps import sim, exam

    data = sim.data()
    s = deepcopy(resources)
    # The account level affects hidden shop unlocks. Use only the author's
    # reference scenario for unobserved unlocks, not a claim about the user.
    profile = data.default_account()
    s.update(format=sim.FORMAT, root=shop77.sample_root(par['bank'], 'first', j), rng={}, step=7,
             shop=dict(shelf=None), actions=[], log=[], queue=[], continues=0, done=False,
             counts={}, skills=[], auditions={}, engine=False, formation={'account': profile},
             plan=data.plan_of(s['idol']), character=data.idols.character(s['idol']),
             next_card=max(c['n'] for c in s['deck']), memory_cards={}, rest_up=0,
             event_up=dict(param=0, pp=0, stamina=0), drinks=list(position['drinks']),
             max_stamina=position['num']['max_stamina'], stamina=position['num']['stamina'])
    for index, row in enumerate(s['supports']):
        for _, skill in data.M.support_skills(row['id'], row['level']):
            if skill and skill.phase != 'PRODUCE_START':
                s['skills'].append([f"support:{index}:{row['id']}", skill.id, skill.level])
    trial = shop77.VerifiedTrial(None, _state=s)
    task = dict(t='exam', stage='mid1', seed=trial.rng('r1').exam_seed(), npcs=exam.npc_scores(
        trial, 'mid1', trial.rng('rivals')), before=dict(stamina=s['stamina'], drinks=s['drinks']))
    task['try'] = 0
    s['queue'].extend([task, dict(t='next_step')])
    return trial, task


def future_values(lines, resources, position, par, cache, stats):
    """Evaluate all remaining inventory on a common bank of independent simulated shops."""
    import shop77
    import joint77
    from GKMSPS.ps import sim
    from fidelity77 import planner

    def continuation(line, j):
        trial, task = _trial(resources, position, par, j)
        rank = 1 + sum(n > line.raw for n in task['npcs'])
        # The pinned R1 projection depends on rank, reward bands, stamina
        # and ordered drinks. Only the R2 estimate is reusable. R1 rating
        # points still depend on the exact R1 score, even inside a band.
        key = j, rank, sim.main_mid1_reward(line.raw), line.result['stamina'], tuple(line.result['drinks_left'])
        if key in cache:
            carry = cache[key]
            return 0 if carry is None else carry + line.value(0)
        trial._exam_finish(task, deepcopy(line.result))
        if 'mid1_lost' in trial.s['auditions']:
            cache[key] = None
            return 0
        trial._run()
        inner = dict(par, bank=par['bank'] + '/nested-shop')
        mode, _, _ = joint77.plan_interval(trial, {}, dict(event=None), inner)
        shop77.shop(trial, None, {}, mode)
        value = shop77.value(trial, dict(par, future=par['opening_future']), j)
        stats['simulated_shops'] += 1
        cache[key] = value - line.value(0)
        return value

    _, rows = planner._pick_first(lines, par['nfirst'], continuation)
    return [sum(row[-1]) / len(row[-1]) for row in rows]


def head(sample, moves):
    """Translate simulated select indices *before* changing the sampled deck."""
    trial = sample.clone()
    trial.deck.select_choices = []
    targets = 0
    for move in moves:
        if move[0] == 'select':
            targets += 1
            trial.step(tuple(move), observe=False)
            continue
        if not targets:
            return tuple(move), ()
        trial.step(tuple(move), observe=False)
        rows = trial.deck.select_choices
        if len(rows) < targets:
            raise ValueError('incomplete_selection_prefix')
        return tuple(move), tuple((row['effect_id'], tuple(row['picked_numbers'])) for row in rows[:targets])
    raise ValueError('no_playable_prefix')


def advance(sample, key):
    move, selections = key
    trial = sample.clone()
    for effect, numbers in selections:
        probe = trial.clone()
        probe.deck.select_choices = []
        probe.step(move, observe=False)
        if not probe.deck.select_choices:
            return None
        choice = probe.deck.select_choices[0]
        candidates = choice['candidate_numbers']
        if (effect != choice['effect_id'] or not set(numbers) <= set(candidates)
                or len(numbers) < min(choice['pick_min'], len(candidates)) or len(numbers) > choice['pick_max']):
            return None
        trial.step(('select', [candidates.index(n) for n in numbers]), observe=False)
    trial.step(move, observe=False)
    return trial


def _targets(position, key):
    # Return form and zone, never a shuffled index or a simulated future hand.
    known = [(zone, card) for zone in ('hand', 'deck', 'grave', 'lost', 'hold') for card in position[zone]]
    rows = []
    for effect, numbers in key[1]:
        if not numbers or any(type(n) is not int or not 1 <= n <= len(known) for n in numbers):
            return []
        rows.append(dict(effect=effect, cards=[dict(zip(('zone', 'card'), known[n - 1], strict=True)) for n in numbers]))
    return rows


def _score(sample, solver, key, seed, stats):
    from lines77 import Line
    from GKMSPS.ps import exam

    game = advance(sample, key)
    if game is None:
        return None
    path = ()
    if not game.finished:
        path, info = solver.policy_search(game, seed=seed, transitions=8192)
        if info['status'] or not path:
            raise ValueError('incomplete_paired_search')
        stats['expansions'] += info['expansions']
        for move in path:
            game.step(tuple(move), observe=False)
    if not game.finished or game.result()['unresolved']:
        return None
    return Line(tuple(path), exam.result(game), 'visible', [])


def _rescore(samples, solver, keys, par, stats, resources, position, mode, stage):
    # All competing first steps see the same new draws, search budgets and
    # continuation scenarios. No majority quorum and no reuse of predicted UI.
    import policy
    import rl_deep

    rows = []
    for key in keys:
        lines = [_score(sample, solver, key, seed + 1, stats) for seed, sample in samples]
        if None not in lines:
            rows.append((key, lines))
    if not rows:
        return None
    if mode == 'joint_rating':
        cache = {}
        totals = [[] for _ in rows]
        for col in zip(*(lines for _, lines in rows), strict=True):
            vals = future_values(col, resources, position, par, cache, stats)
            for scores, value in zip(totals, vals, strict=True):
                scores.append(value)
        ranks = [(sum(values), sum(x.raw for x in lines)) for (_, lines), values in zip(rows, totals, strict=True)]
    elif mode == 'selection_ceiling':
        ranks = [tuple(map(sum, zip(*(selection_rank(resources, stage, line.result) for line in lines), strict=True)))
                 for _, lines in rows]
    elif mode == 'first_resources':
        # Without a complete carry state there is no priced R2. Preserve
        # the current-exam score objective, using inventory only to break ties.
        ranks = [(sum(x.raw for x in lines), sum(rl_deep._resource(x, policy.drink) for x in lines))
                 for _, lines in rows]
    else:
        ranks = [(sum(x.raw for x in lines),) for _, lines in rows]
    stats['paired'] = [dict(action=row[0], mean=[round(v / len(samples), 3) for v in rank])
                       for (row, _), rank in zip(rows, ranks, strict=True)]
    return rows[max(range(len(rows)), key=ranks.__getitem__)][0]


def decide(master, solver, position, samples, paired, legal, *, has_parts):
    import exam06
    import shop77
    import joint77
    import fidelity77
    from GKMSPS.ps import sim

    meta = position['exam']
    planning = position['planning']
    resources = planning.get('resources')
    primary = joint77.A[meta['idol']]['primary']
    stage = _PHASE[meta['step']]
    first = meta['produce'] == 'produce-008' and stage == 'mid1'
    mode = 'raw_score'
    if meta['produce'] == 'produce-007':
        if has_parts and resources:
            mode = 'selection_ceiling'
    elif first:
        mode = 'joint_rating' if resources else 'first_resources'
    elif has_parts:
        mode = 'final_portfolio'
    stats = dict(objective=mode, score_parts='receipt' if has_parts else 'unknown',
                 expansions=0, simulated_shops=0, extra_expansions=0)
    proposals = {}
    with fidelity77.active(fidelity77.Profile(), sim, shop=shop77, joint=joint77):
        par = exam06._settings('pilot', joint77.parameters(exam06._job('pilot')))
        par['seed'] = samples[0][0]
        for i, (seed, sample) in enumerate(samples):
            if i == 0 and mode == 'selection_ceiling':
                lines = selection(sample, solver, stage, resources, seed, primary, stats)
            elif i == 0 and has_parts and meta['produce'] == 'produce-008':
                left = meta['limit'] - meta['turn'] + 1
                lines = finalists(sample, int(not first), par, primary, seed, left, planning['used'], stats)
            else:
                path, info = solver.policy_search(sample, seed=seed + 1, transitions=8192)
                if info['status'] or not path:
                    raise ValueError('incomplete_search')
                stats['expansions'] += info['expansions']
                lines = [path]
            for line in lines:
                key = head(sample, line)
                if key[0] in legal:
                    proposals.setdefault(key, None)
        if not proposals:
            return None
        if mode == 'joint_rating':
            stats['forecast'] = 'simulated_opponents_shop_r2_reference_unlocks_and_unobserved_counters'
        chosen = next(iter(proposals))
        if len(proposals) > 1 or mode == 'joint_rating' or chosen[1]:
            chosen = _rescore(paired, solver, proposals, par, stats, resources, position, mode, stage)
        if chosen is None:
            return None
        return dict(action=chosen[0], targets=_targets(position, chosen), worlds=len(samples),
                    expansions=stats['expansions'], evaluation=stats)
