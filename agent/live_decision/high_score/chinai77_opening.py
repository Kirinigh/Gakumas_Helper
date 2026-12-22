"""Optional, local public-observation actor for the five Sora HIF exams."""
from __future__ import annotations

import json
import builtins
from types import ModuleType
from pathlib import Path

from agent.route.chinai77_policy import checked_bytes

# The archive includes a CLI and an example. Neither is a runtime dependency.
FILES = {
    'screen.py': 'e133093b1d0ab59072044b3a7b9c3aea24f87106fe9d0a1ce491f518db78e1f3',
    'public2.py': 'a47a8c52c5efeaea5d7056bc594ac5852f382d2f3c26e15b0d004b2e1e72d06c',
    'policy.json': '73c1a571c728eed4ed3373011a46ffa5aee08a1bb98a5427164f7c087347ca2c',
}


def load_opening(root: Path):
    """Load only the reviewed actor, keeping its bare 'screen' import local."""
    folder = Path(root) / 'opening-v2'
    files = {name: checked_bytes(folder / name, digest) for name, digest in FILES.items()}
    screen = ModuleType('chinai77_screen')
    public = ModuleType('chinai77_public2')

    def local_import(name, *args, **kwargs):
        if name == 'screen':
            return screen
        return builtins.__import__(name, *args, **kwargs)

    public.__builtins__ = dict(vars(builtins), __import__=local_import)
    for module, filename in ((screen, 'screen.py'), (public, 'public2.py')):
        module.__file__ = str(folder / filename)
        exec(compile(files[filename], module.__file__, 'exec'), module.__dict__)
    policy = public.PublicPolicy(json.loads(files['policy.json']))
    policy.action_token = lambda key: public.token(policy.tags, key)
    policy.fingerprint = FILES['policy.json']
    return policy


def shared_top_token(actor, frame):
    """A tied V2 embedding cannot distinguish different visible identities."""
    if not callable(getattr(actor, 'action_token', None)):
        return False
    ranked = actor.rank(frame)
    top = actor.action_token(ranked[0]['key'])
    return any(actor.action_token(row['key']) == top for row in ranked[1:])


def opening_frame(position, base_turns):
    """Strip rule-77 simulation metadata. Preserve visible slots and unordered public piles."""
    frame = {k: position[k] for k in ('v', 'num', 'status', 'stance', 'drinks', 'legal', 'ench', 'timers', 'costs', 'pcount')}
    exam = frame['exam'] = position['exam'].copy()
    if exam['produce'] == 'produce-008' and exam['step'] == 'AUDITION_MID2':
        # Hiro's R2 label differs from the final-round row in the author's master.
        exam['step'] = 'AUDITION_FINAL'
    # The actor extends the final attribute itself. Never drop an observed change.
    types = exam['types']
    if len(types) > base_turns:
        if any(t != types[base_turns - 1] for t in types[base_turns:]):
            raise ValueError('extra turn schedule not representable')
        exam['types'] = types[:base_turns]
    for zone in ('hand', 'deck', 'grave', 'lost', 'hold', 'played'):
        if zone == 'played' and zone not in position:
            continue
        cards = [{k: v for k, v in card.items() if k in ('id', 'u', 'p', 'c', 'g')} for card in position[zone]]
        if zone not in ('hand', 'played'):
            cards.sort(key=lambda card: json.dumps(card, sort_keys=True))
        frame[zone] = cards
    return frame
