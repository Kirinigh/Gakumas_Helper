"""Pair Hiro's HIF search with a local model and the already bound Rust session.

The upstream multiprocessing bootstrap resolves a separate cache and master.
Keep the pinned policy in this process. Evaluate all candidates in a world on
clones, and batch across worlds using Hiro's own logits and elimination rules.
"""
from __future__ import annotations

import json
import math
import time
import random
import logging
from weakref import proxy

from .exam_models import HifModel, with_start_enchants
from .tower_gnrpa import load_native_tower
from .gkms_continuous_policy import verify_model_output

logger = logging.getLogger(__name__)


def bind_search(session):
    session.search = PairedSearch(session)
    return session


def _board_class(net, uiobs, customize):
    # The pinned worker uses a process-global customization resolver. Bind
    # ours locally. Hiro still handles forced actions and each played form.
    class Board(net._Board):
        __slots__ = ()

        def obs(self):
            if self.view is None:
                view = uiobs.from_engine(json.loads(self.rx.export_json()), self.exam, self.rx.legal_actions(),
                                         customize_ids=customize, played=self.played or ())
                if self.played is None:
                    self.played = list(view['played'])
                self.view = with_start_enchants(view, self.fired)
            return self.view

    return Board


def _canonical(net, native, view):
    """Keep observed cells, randomize the other future cells on cloned boards only."""
    current = native.current_turn
    known = view['exam']['types']
    free = [i for i in range(current, len(native.turn_types)) if i >= len(known) or not known[i]]
    base = net.canonical(native, free)
    table = list(base.turn_types)
    for i, value in enumerate(known[:len(table)]):
        if value:
            table[i] = value
    base.turn_types = table
    return base, free


class PairedSearch(HifModel):
    """One proposal at a time, never an action receipt or an external worker."""

    def __init__(self, session):
        from agent.production.search import net_search as search_net_search
        from agent.production.bench_bridge import uiobs as bench_bridge_uiobs
        from agent.production.bench_bridge import hif_model as bench_bridge_hif_model

        super().__init__(session)
        self.net = search_net_search
        self.model_api = bench_bridge_hif_model
        self.rs = load_native_tower()[0]
        self.seconds = self.net.SECONDS
        self.rounds = self.net.ROUNDS
        self.last = None
        self._session = proxy(session)
        master = self.rules.master
        self.board = _board_class(self.net, bench_bridge_uiobs,
                                  lambda card, up: master.card(card, up).get('produceCardCustomizeIds') or ())

    @property
    def have_formation(self):
        # A full hand can send a new unknown card directly into a pile. Use
        # the current receipt's knowledge, including after a reobservation.
        return self._session.unread_formation_cards == 0

    def __call__(self, native, observation):
        end = time.monotonic() + self.seconds
        view = self.view(native, observation)
        response = self.model.decide(view)
        first = verify_model_output(response, view)
        self.last = dict(reason='single', worlds=0, changed=False, cut=False)
        if not self.have_formation or not all(view['exam']['permil']):
            self.last['reason'] = 'incomplete_setup'
            return first
        legal = view['legal']
        candidates = self.net.candidates(view, legal, response['probs'])
        if len(candidates) == 1:
            return first
        try:
            base, free = _canonical(self.net, native, view)
            job = dict(exam=self.exam, fired=self.fired, played=view['played'])
            # A planning stream, independent of the live RNG, deck and candidate.
            seeds = self._world_seeds(base)

            def play_round(alive, worlds):
                return self._rollouts(base, free, job, view, [legal[i] for i in alive],
                                      [seeds[i] for i in worlds], end)

            best, result = self.net.compare(candidates, play_round, rounds=self.rounds)
        except (ValueError, RuntimeError, ArithmeticError, ImportError, KeyError, IndexError) as error:
            self.last['reason'] = 'search_error'
            logger.warning('HIF 配对搜索未完成，沿用同一模型的首选。%s', type(error).__name__)
            return first
        worlds = len(result['vals'][candidates[0]])
        self.last.update(worlds=worlds, changed=legal[best] != first, cut=result['cut'],
                         reason='paired' if worlds else 'timeout')
        return legal[best]

    def _world_seeds(self, base):
        label = (self.exam['produce'], self.exam['step'], self.exam['idol'])
        rng = random.Random(f'net/{label}/{base.current_turn}/{base.turn_card_play_count}/{len(base.drinks)}')
        return [rng.getrandbits(48) for _ in range(sum(self.rounds))]

    def _rollouts(self, base, free, job, view, actions, seeds, end):
        boards = []
        for seed in seeds:
            if time.monotonic() >= end:
                return None
            world = self.rs.sample_world(base, 0, free, seed)
            for action in actions:
                branch = self.board(world.clone(), job)
                branch.view = view
                branch.step(action)
                boards.append(branch)
        active = boards
        while active:
            if time.monotonic() >= end:
                return None
            active = [b for b in active if b.ready()]
            if not active:
                break
            batch = [b.obs() for b in active]
            try:
                logits = self.model_api.batch_logits(self.model, batch)
            except Exception as error:
                # ONNX Runtime's C++ exceptions derive directly from Exception.
                # Only this speculative batch can fall back to the checked root.
                raise RuntimeError('shuki_batch_inference_failed') from error
            for b, obs, row in zip(active, batch, logits, strict=True):
                if len(row) != len(obs['legal']) or not all(map(math.isfinite, row)):
                    raise ValueError('shuki_rollout_output_invalid')
                b.step(obs['legal'][max(range(len(row)), key=row.__getitem__)])
        if time.monotonic() >= end:
            return None
        if any(not b.rx.ended or b.rx.unimplemented > base.unimplemented for b in boards):
            raise ValueError('shuki_rollout_incomplete')
        scores = [math.log(max(1, b.rx.score)) for b in boards]
        return [scores[i:i + len(actions)] for i in range(0, len(scores), len(actions))]
