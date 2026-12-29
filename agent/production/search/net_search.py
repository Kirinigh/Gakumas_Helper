"""Deterministic parts of the HIF paired search used by GKH's PairedSearch.

Candidate equivalence, elimination rules and simulated play semantics adapted from
matto49/hiro-gakumas-hero df0d2ae9, search/net_search.py (AGPL-3.0-or-later).
The host owns the model, public observations, world sampling and deadlines.
"""

import json
import math
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

SECONDS = 15.0
ROUNDS = (8, 8, 16)
TOP_K = 4
P_MIN = 0.03
DROP_Z = Z = 1.5
MAX_DECISIONS = 300
START_PHASES = frozenset((6, 21))


def _without(record, key):
    return {field: value for field, value in record.items() if field != key}


def action_key(obs, a):
    """Ignore slot and playability only. Keep growth, upgrade and customization."""
    match a[0]:
        case 'play':
            return 'p' + json.dumps(_without(obs['hand'][a[1]], 'p'), sort_keys=True)
        case 'drink':
            return 'd' + json.dumps(obs['drinks'][a[1]])
        case _:
            return json.dumps(list(a))


def candidates(obs, acts, p, top_k=TOP_K, p_min=P_MIN):
    """Return original legal indices in model order, including its first choice."""
    by_effect = {}
    for i in sorted(range(len(acts)), key=p.__getitem__, reverse=True):
        if by_effect and (p[i] < p_min or len(by_effect) >= top_k):
            break
        by_effect.setdefault(action_key(obs, acts[i]), i)
    return list(by_effect.values())


def paired(d):
    """Mean score difference and standard error on the same sampled worlds."""
    count = len(d)
    mean = sum(d) / count
    if count == 1:
        return mean, math.inf
    variance = sum((value - mean) ** 2 for value in d) / (count - 1)
    return mean, math.sqrt(variance / count)


def compare(cand, play_round, rounds=ROUNDS):
    """Only accept complete batches. Dropped candidates keep their last statistics."""
    baseline, *challengers = cand
    scores = {index: [] for index in cand}
    stats = {}
    cut = False
    for size in rounds:
        first = len(scores[baseline])
        batch = play_round([baseline, *challengers], range(first, first + size))
        if batch is None:
            cut = True
            break
        remaining = []
        for column, index in enumerate([baseline, *challengers]):
            scores[index].extend(row[column] for row in batch)
            if index == baseline:
                continue
            delta = [x - y for x, y in zip(scores[index], scores[baseline])]
            mean, error = stats[index] = paired(delta)
            if mean > -DROP_Z * error:
                remaining.append(index)
        challengers = remaining
        if not challengers:
            break
    winner = baseline
    if scores[baseline] and challengers:
        # Test the largest mean only. A lower-ranked estimate cannot replace it.
        leader = max(challengers, key=lambda index: stats[index][0])
        mean, error = stats[leader]
        if mean > Z * error:
            winner = leader
    return winner, dict(vals=scores, diff=stats, cut=cut)


def canonical(rx, free):
    """Normalize hidden state on a private Rust clone before the host samples it."""
    board = rx.clone()
    cards = json.loads(board.export_json())['cards']
    faces = {card['guid']: json.dumps(_without(card, 'guid'), sort_keys=True) for card in cards}
    deck = sorted(board.zone('deck'), key=lambda guid: (faces.get(guid, ''), guid))
    board.set_zone('deck', deck)
    schedule = list(map(int, board.turn_types))
    unknown = [slot for slot in free if slot < len(schedule)]
    pool = sorted(schedule[slot] for slot in unknown)
    for slot, attribute in zip(unknown, pool):
        schedule[slot] = attribute
    board.turn_types = schedule
    board.rng_state = 1
    return board


def _enchantment_rows(master, items, enchants, skills):
    from gakumas_exam.setup import item_enchants, skill_enchants, permanent_enchants

    for key in items or ():
        try:
            source = item_enchants(master, key)
            attached = [effect[-1] for effect in source[1]] if source else []
            attached.extend(permanent_enchants(master, key))
        except Exception as error:
            logger.info('Cannot resolve opening item %s (%s)', key, error)
        else:
            yield from attached
    for key in enchants or ():
        try:
            row = master.enchant(key)
        except Exception as error:
            logger.info('Cannot resolve opening enchantment %s (%s)', key, error)
        else:
            yield row
    for key in skills or ():
        yield from skill_enchants(master, key)


def fired_at_start(items, enchants=(), skills=()):
    """Recover consumed model features in source order, including duplicate effects."""
    from .exam_env import _master

    master = _master()
    opened = []
    for row in _enchantment_rows(master, items, enchants, skills):
        trigger = master.trigger(row['produceExamTriggerId']) or {}
        phases = trigger.get('phaseTypes')
        if phases and START_PHASES.issuperset(phases):
            opened.append(row['id'])
    return opened


class _Board(ABC):
    """A rollout's turn-local card history. The GKH session supplies its own encoder."""

    __slots__ = ('rx', 'exam', 'turn', 'played', 'fired', 'view')

    def __init__(self, rx, job):
        self.rx = rx
        self.turn = int(rx.current_turn)
        self.exam = job['exam']
        self.fired = job['fired']
        self.played = list(job['played']) if job['played'] is not None else None
        self.view = None

    @abstractmethod
    def obs(self):
        """Project the simulated state using the bound session's card catalog."""

    def step(self, a):
        action = tuple(a)
        # Capture form before the play can upgrade a card or move it between piles.
        form = _without(self.obs()['hand'][action[1]], 'p') if action[0] == 'play' else None
        self.rx.step(action)
        self.rx.advance()
        self.view = None
        turn = int(self.rx.current_turn)
        if turn != self.turn:
            self.turn = turn
            self.played = []
        elif form is not None and self.played is not None:
            self.played.append(form)

    def ready(self):
        """Advance forced moves on this branch only. The host checks for termination."""
        for _ in range(MAX_DECISIONS):
            if self.rx.ended:
                break
            options = self.rx.legal_actions()
            if len(options) > 1:
                return True
            self.step(options[0])
        return False
