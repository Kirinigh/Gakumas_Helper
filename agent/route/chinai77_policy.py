"""Local, opt-in rule-77 resources. Never let a task or receipt name Python code."""
from __future__ import annotations

import json
import hashlib
from copy import copy
from types import ModuleType
from pathlib import Path
from itertools import product

from agent.route.battle_policy import CHINAI_PROFILE as PROFILE
from agent.utils.runtime_paths import resolve_packaged_runtime_path

__all__ = ['PROFILE', 'IDOL', 'MenuPolicy', 'resource_root']
IDOL = 'i_card-kcna-3-014'
ARCHIVE_SHA = 'af579214960ff12e5660f1da8eb7eb28b444e94757679a9b108e04df4ed23435'
MANIFEST_SHA = 'fa7e510622273a69378a2bd83cb6915c40b005663daa39af214e134d84dc3cc1'
MODEL_SHA = '37afbb33c625015e4c33c72df95dfe361b773e7a8a8a16ad62accc6e1354c1c9'


def resource_root():
    return resolve_packaged_runtime_path(Path('.local/chinai77'), Path('data/chinai77'))


def checked_bytes(path: Path, expected: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f'ChinAI 77 资源版本不符：{path.name}')
    return content


def verify_solver(root):
    """Check the original manifest before loading any supplied Python or native code."""
    manifest = checked_bytes(root / 'SHA256SUMS', MANIFEST_SHA)
    for line in manifest.decode('ascii').splitlines():
        digest, name = line.split('  ', 1)
        checked_bytes(root / name, digest)
    return root


def _module(path):
    # Only fixed files under the verified solver root. Neither module needs sys.path changes.
    module = ModuleType('chinai77_' + path.stem)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    return module


def _encoder(root):
    # Match chinai_client.encoder, including the ordering used by the embeddings.
    encoder = _module(root / 'policy/rl_features.py')
    data = json.loads((root / 'policy/features.json').read_bytes())
    encoder._vocab.update(data['vocab'])
    encoder._facts.update({(key, level): tuple(row) for key, level, row in data['facts']})
    original_id = encoder._id

    def identifier(key):
        # The encoder intentionally hashes synthetic verbs and memory effects.
        # Do not put a missing card/item into that reserved part of the vocabulary.
        if key not in encoder._vocab and not key.startswith(('calendar/', 'day/', 'service/', 'verb/', 'enchant-')):
            raise ValueError(f'ChinAI 77 词表缺少 {key}')
        return original_id(key)

    encoder._id = identifier
    return encoder


class MenuPolicy:
    """CPU inference on the author's encoder, with the original menu slot map."""

    def __init__(self, root):
        import onnxruntime as ort

        self.solver_root = verify_solver(root / 'solver77')
        self.features = _encoder(self.solver_root)
        self.backtracks = _module(self.solver_root / 'worker/world.py')._Backtracks
        model = checked_bytes(root / 'menu.onnx', MODEL_SHA)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(model, options, providers=['CPUExecutionProvider'])

    def choose(self, stage, game, slots):
        slots = list(slots)
        game.options()
        scoring = list(getattr(game, 'scoring_slots', slots))
        # The supplied feature encoder returns an empty vector for a missing
        # upgrade. Empty descriptions are valid for other kinds, not for cards.
        s = game.s
        task = s['queue'][0]
        cards = [c for c in s['deck'] if not c.get('deleted')]
        if stage == 'selection' and s['step'] < 7:
            cards.extend(s.get('memory_cards', {}).get('2', []))
        pairs = [(c['id'], c['up']) for c in cards]
        if task['t'] in ('target', 'offer'):
            pairs.extend(task.get('cands', ()))
        if task['t'] == 'change_confirm':
            pairs.append((task['new'], 0))
        if task['t'] in ('shop', 'interval', 'interval_target'):
            pairs.extend((c['id'], c.get('up', 0)) for c in s['shop']['shelf']
                         if c and c.get('what') == 'card')
        for key, level in pairs:
            if key.startswith('p_card-') and (key, level) not in self.features._facts:
                raise ValueError(f'ChinAI 77 没有该牌形态 {key}+{level}')
        # Standalone finals lack the two historical shop counts. Walk the
        # bounded selection calendar, keeping every other input and slot
        # fixed. Never store a hypothetical purchase or vote by majority.
        shop = s.get('shop', {})
        missing = [k for k in ('upgrade_count', 'delete_count') if isinstance(shop.get(k), tuple)]
        if not missing:
            return self.request(self.features.encode(stage, game, scoring), scoring, eligible=slots, trace=game)
        # The pinned encoder reads these counts only in _global. Encode the
        # full menu once, then evaluate all possible histories in one batch.
        histories = (dict(s, shop={**shop, **dict(zip(missing, values, strict=True))})
                     for values in product(*(shop[k] for k in missing)))
        candidate = copy(game)
        candidate.s = next(histories)
        observation = self.features.encode(stage, candidate, scoring)
        deck = sorted((c for c in s['deck'] if not c.get('deleted')), key=self.features._card_key)
        alternatives = [self.features._global(stage, state, task, deck, len(scoring)) for state in histories]
        return self.request(observation, scoring, eligible=slots, alternatives=alternatives, trace=game)

    def request(self, observation, slots, *, eligible=None, alternatives=(), trace=None):
        import numpy as np

        if (not slots or any(type(i) is not int or i < 0 for i in slots)
                or len(set(slots)) != len(slots) or len(slots) != len(observation['actions'])):
            raise ValueError('invalid original menu indices')
        if eligible is not None and (not eligible or any(type(slot) is not int or slot not in slots for slot in eligible)):
            raise ValueError('invalid executable menu indices')
        state = np.asarray([observation['global'], *alternatives], dtype=np.float32)
        batch = len(state)
        if state.shape != (batch, 80) or not np.isfinite(state).all():
            raise ValueError('invalid global vector')
        for mask in (state[:, :3], state[:, 3:20]):
            if not np.isin(mask, (0., 1.)).all() or not (mask.sum(axis=1) == 1).all():
                raise ValueError('invalid menu or phase')

        def rows(key, width):
            x = np.asarray(observation[key], dtype=np.float32)
            if key == 'entities' and x.shape == (0,):
                return np.empty((0, width), dtype=np.float32)
            if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
                raise ValueError('invalid vectors')
            ids = x[:, 0]
            if (ids < 0).any() or (ids >= 8192).any() or (ids != np.floor(ids)).any():
                raise ValueError('invalid vocabulary ID')
            return x

        entities, actions = rows('entities', 29), rows('actions', 73)
        scores, value = self.net.run(None, {
            'state': state, 'entities': np.broadcast_to(entities, (batch, *entities.shape)),
            'actions': np.broadcast_to(actions, (batch, *actions.shape)),
            'keep': np.ones((batch, len(entities) + len(actions) + 1), dtype=bool),
        })
        if scores.shape != (batch, len(slots)) or not np.isfinite(scores).all() or not np.isfinite(value).all():
            raise ValueError('invalid menu prediction')
        indexes = [i for i, slot in enumerate(slots) if eligible is None or slot in eligible]
        choices = scores[:, indexes].argmax(axis=1)
        if trace is not None:
            # Store one row on the existing local decision trace. For missing
            # historical service counts keep ranges, not hundreds of copies.
            trace.ranking = dict(slots=list(slots), eligible=list(eligible if eligible is not None else slots),
                                 preferred=sorted({slots[i] for i in scores.argmax(axis=1)}),
                                 scores=scores[0].tolist() if batch == 1 else None,
                                 ranges=list(zip(scores.min(axis=0).tolist(), scores.max(axis=0).tolist(), strict=True))
                                 if batch > 1 else None, histories=batch)
        if not (choices == choices[0]).all():
            raise ValueError('所选回忆未显示的商店次数会改变本次选择')
        return slots[indexes[int(choices[0])]]
