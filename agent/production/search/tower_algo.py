"""Project a Maa tower observation onto a private board for native GNRPA.

Matching priorities, turn apportionment, voting and search parameters follow
matto49/hiro-gakumas-hero df0d2ae9 search/tower_algo.py (AGPL-3.0-or-later).
All rollouts and exam effects are executed by the pinned gakumas_exam_rs.
"""

import json
import time
import random
from collections import Counter
from dataclasses import dataclass

from agent.production.paths import prepare_rules

WARM = 2.0
STEP_SECONDS = 5.0
_PILES = ('hand', 'deck', 'grave', 'lost')


@dataclass(frozen=True)
class Decision:
    action: tuple
    meta: dict


def allocate_turns(weights, n):
    """Largest remainder, preserving the table's attribute order on ties."""
    total = sum(map(float, weights.values()))
    if n <= 0 or total <= 0:
        return []
    quotas = {attr: n * float(weight) / total for attr, weight in weights.items()}
    counts = {attr: int(amount) for attr, amount in quotas.items()}
    priority = sorted(quotas, key=lambda attr: counts[attr] - quotas[attr])
    for attr in priority[:n - sum(counts.values())]:
        counts[attr] += 1
    return [attr for attr in sorted(counts) for _ in range(counts[attr])]


class _Inventory:
    """Spend each native instance at most once, in the original pile's order."""

    def __init__(self, rx, stats):
        self.rx, self.stats = rx, stats
        self.stock = {}
        for pile in _PILES:
            for guid in rx.zone(pile):
                card, grade = rx.card_info(guid)[:2]
                self.stock.setdefault((pile, card), []).append((guid, grade))

    def take(self, pile, card, upgrade, *, exact=False):
        # Same pile has priority even when another pile has the matching grade.
        origins = [pile, *(other for other in _PILES if other != pile)]
        for origin in origins:
            group = self.stock.get((origin, card))
            if group:
                index = 0
                if exact:
                    index = next((i for i, (_, u) in enumerate(group) if u == int(upgrade or 0)), 0)
                return group.pop(index)[0]
        try:
            guid = self.rx.new_card(card, int(upgrade or 0))
        except KeyError:
            return None
        self.stats['new_card'] += 1
        return guid

    def apply(self, obs):
        # Resolve confirmed forms before estimates, then restore physical slot order.
        faces = obs['hand']
        hand = [None] * len(faces)
        for slot, face in sorted(enumerate(faces), key=lambda pair: bool(pair[1].get('u_guess'))):
            hand[slot] = self.take('hand', face['id'], face.get('u'), exact=not face.get('u_guess'))
        piles = {
            pile: [self.take(pile, face['id'], face.get('u')) for face in obs.get(pile) or ()]
            for pile in ('grave', 'lost')
        }
        # The host exposes an unordered deck. Group duplicate IDs without
        # reconstructing a hidden order or drawing from a previous attempt.
        deck = obs.get('deck') or ()
        grades = {face['id']: face.get('u') for face in deck}
        grouped = Counter(face['id'] for face in deck).elements()
        piles['deck'] = [self.take('deck', card, grades[card]) for card in grouped]
        if None in hand:
            missing = [face['id'] for face, guid in zip(faces, hand) if guid is None]
            raise RuntimeError(f'手牌对不上引擎牌组：{missing}')
        for face, guid in zip(faces, hand):
            if face.get('u') is not None and not face.get('u_guess'):
                if self.rx.set_card_upgrade(guid, int(face['u'])):
                    self.stats['hand_upgrade'] += 1
        self.rx.set_zone('hand', hand)
        for pile, identifiers in piles.items():
            self.rx.set_zone(pile, list(filter(None, identifiers)))


def _apply_counters(rx, obs):
    for key in ('score', 'stamina', 'block'):
        setattr(rx, key, int(obs['num'][key]))
    # The rest of the effects evolve in the rules engine. Only these two
    # statuses have always been replaced by the host's observed values.
    values = {row[0]: row[1] for row in obs.get('status') or ()}
    for key in ('aggressive', 'review'):
        if key in values:
            setattr(rx, key, int(values[key]))
    drinks = [entry if isinstance(entry, str) else entry[0] for entry in obs.get('drinks') or ()]
    if drinks or rx.drinks:
        rx.drinks = drinks


def _action(result, legal, stats):
    chosen = tuple(result.get('best') or ('end',))
    if not legal or chosen in legal:
        return chosen
    stats['illegal'] += 1
    for token, *_ in result.get('votes') or ():
        if tuple(token) in legal:
            return tuple(token)
    return ('end',) if ('end',) in legal else min(legal)


def _summary(result, elapsed):
    worlds = result.get('worlds') or ()
    scores = sorted(world[4] for world in worlds if len(world) > 4)
    stars = Counter(world[5] for world in worlds if len(world) > 5)
    votes = [[list(token), count, mean] for token, count, mean in (result.get('votes') or ())[:4]]
    details = dict(algo=TowerGnrpa.name, seconds=round(elapsed, 2), worlds=len(worlds), votes=votes,
                   known_prefix=0, score_quantiles={'50%': int(scores[len(scores) // 2])} if scores else {},
                   stars=stars.most_common(3))
    return {**details, **(result.get('meta') or {})}


class TowerGnrpa:
    """One speculative board per exam. A native caller may rebind rx on every step."""

    name = 'hiro-tower-gnrpa'
    sees_seed = privileged = False

    def __init__(self, seconds=None, worlds=8, threads=0, warm=WARM, greedy=0.0):
        prepare_rules()
        import gakumas_exam_rs as native

        if not all(callable(getattr(native, method, None)) for method in ('search', 'plan_many')):
            raise RuntimeError('偶像之路 Rust 后端缺少 search 或 plan_many')
        self.native = native
        self.seconds = float(seconds) if seconds is not None else None
        self.worlds, self.threads = int(worlds), int(threads)
        self.warm, self.greedy = float(warm), float(greedy)
        self.stats = Counter()

    def begin(self, ctx):
        from .tower import objective, tower_env, complete_loadout

        self.lo = complete_loadout(ctx.loadout)
        self.obj = objective(self.lo, self.lo.get('rivals'))
        # This seed belongs to a disposable simulation, derived from the public deck.
        rng = random.Random(json.dumps(self.lo['produce_cards'], sort_keys=True))
        self.rx = tower_env(self.lo, rng.randrange(1, 2**31)).rx
        self.rx.advance()
        self.stats.clear()
        self.prev, self.policy = None, {}
        self.seen_types, self._turn_weights = {}, None

    def _schedule(self, turn, labels):
        from .exam_env import turn_weights

        if 1 <= turn <= len(labels):
            self.seen_types[turn] = int(labels[turn - 1])
        schedule = list(self.rx.turn_types)
        for number, attr in self.seen_types.items():
            if 1 <= number <= len(schedule):
                schedule[number - 1] = attr
        # Future colours in the observation can simply be repeated placeholders.
        limit = int(self.rx.limit_turn)
        self.free = list(range(min(turn, limit), limit))
        if self._turn_weights is None:
            self._turn_weights = turn_weights(self.lo) or {}
        for index, attr in zip(self.free, allocate_turns(self._turn_weights, len(self.free))):
            schedule[index] = attr
        self.rx.turn_types = schedule

    def _align(self, obs):
        turn = int(obs['exam']['turn'])
        for _ in range(4):
            if self.rx.ended or self.rx.current_turn >= turn:
                break
            self.rx.step(('end',))
            self.rx.advance()
        _Inventory(self.rx, self.stats).apply(obs)
        _apply_counters(self.rx, obs)
        self._schedule(turn, obs['exam'].get('types') or ())

    def _search(self, ctx):
        budget = self.seconds if self.seconds is not None else float(getattr(ctx, 'budget', None) or STEP_SECONDS)
        options = dict(self.obj, threads=self.threads, worlds=self.worlds, seconds=max(0.2, budget - 0.3),
                       seed=int(time.time()) & 0xFFFFFFFF)
        if self.warm and self.policy:
            options['prior'] = {key: self.warm * weight for key, weight in self.policy.items()}
        if self.greedy:
            options['greedy'] = self.greedy
        # Both Maa callers supply known_draws=(). No private prefix is available.
        return self.native.search(self.rx.clone(), 0, self.free, **options)

    def decide(self, ctx):
        started = time.monotonic()
        obs = ctx.obs
        if self.prev is not None and (self.rx.ended or self.rx.current_turn > int(obs['exam']['turn'])):
            self.rx = self.prev
            self.stats['rewind'] += 1
        self._align(obs)
        self.prev = self.rx.clone()
        result = self._search(ctx)
        self.policy = result.get('policy') or {}
        token = _action(result, set(map(tuple, obs.get('legal') or ())), self.stats)
        self.rx.step(token)
        self.rx.advance()
        return Decision(token, _summary(result, time.monotonic() - started))
