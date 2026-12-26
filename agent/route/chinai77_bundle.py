"""Isolated, local adapters for the December HIF8/V3 bundle."""
from __future__ import annotations

import sys
import json
import math
import subprocess
from pathlib import Path
from collections import Counter

from agent.route.chinai77_policy import checked_bytes

MANIFEST = 'b9d2e236c7b47becb77324417c684c03c73e1e723f82d7b807439b7dbf03a6bb'
MODEL = 'sora.hif8.events.v2'


def final_scores(label, points, estimate=None):
    """The host passes the displayed *round increment*, never the cumulative total."""
    if label not in ('r1', 'r2') or type(points) is not int or points < 0:
        raise ValueError('invalid HIF round points')
    raw, source = points, 'round_increment'
    if label == 'r1':
        # floor(6s/5) is injective but not surjective. Do not round an invalid reading.
        raw, source = (points * 5 + 5) // 6, 'inverted_exact'
        if raw * 6 // 5 != points:
            raw, source = None, 'inconsistent'
    return dict(ranking_points=points, raw_score=raw, raw_source=source, model_estimate=estimate,
                raw_minus_estimate=None if estimate is None or raw is None else raw - estimate)


def _check_retrieval(frame, prompt, reply):
    def face(zone, card):
        return (zone, card['id'], card['u'], tuple(sorted(map(tuple, card.get('c', ())))),
                tuple(sorted(card.get('g', ()))))

    counts = Counter(face(zone, c) for zone in ('deck', 'grave') for c in prompt[zone])
    targets = reply.get('targets')
    if (reply.get('mode') != 'retrieval' or 'action' in reply or not targets
            or reply.get('on_prompt') != targets[0]):
        raise ValueError('invalid V3 retrieval')
    full = len(frame['hand']) == 5
    for target in targets:
        key = face(target['zone'], target['card'])
        if (type(target.get('copies')) is not int or target['copies'] != counts.pop(key, None)
                or not math.isfinite(target['margin'])
                or full != (target.get('estimate') == 'full_hand_leave_one_out')):
            raise ValueError('V3 retrieval identity mismatch')
    if counts:
        raise ValueError('V3 retrieval missing candidates')


class Bundle:
    version = 'v3'

    def __init__(self, root):
        self.root = root = Path(root).resolve(strict=True)
        manifest = checked_bytes(root / 'SHA256SUMS', MANIFEST)
        files = {}
        for line in manifest.decode().splitlines():
            digest, name = line.split('  ', 1)
            path = root / name
            if path.resolve(strict=True) != path:
                raise ValueError('redirected ChinAI resource')
            checked_bytes(path, digest)
            files[name] = digest
        # Bare imports in the vendor scripts must never resolve to a leftover module.
        for folder in ('exam', 'worker', 'policy', 'build/pick-preflight-upstream/runtime-77'):
            for path in (root / folder).rglob('*'):
                if path.is_file() and path.relative_to(root).as_posix() not in files:
                    raise ValueError('unexpected ChinAI resource')
        self.fingerprint = files['exam/policy.json']

    def _call(self, command, request):
        try:
            result = subprocess.run(command, input=json.dumps(request, allow_nan=False).encode() + b'\n',
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=True,
                                    cwd=self.root, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.SubprocessError as exc:
            raise ValueError('ChinAI worker unavailable') from exc
        reply = json.loads(result.stdout)
        if not isinstance(reply, dict):
            raise ValueError('invalid ChinAI response')
        if 'error' in reply:
            raise ValueError(str(reply['error'])[:180])
        return reply

    def exam(self, frame, screen_percent=None, prompt=None):
        request = dict(frame=frame)
        if screen_percent is not None:
            request['screen_percent'] = screen_percent
        if prompt is not None:
            request['prompt'] = prompt
        reply = self._call([sys.executable, '-I', '-B', '-S', '-X', 'utf8', 'exam/advise.py', '-'], request)
        if reply.get('mode') == 'hold':
            raise ValueError('V3 hold: ' + str(reply.get('reason', '')))
        if (reply.get('model') != self.fingerprint or reply.get('turn') != frame['exam']['turn']
                or reply.get('rates') != dict(status='unchecked' if screen_percent is None else 'matched',
                                              permil=list(frame['exam']['permil']))):
            raise ValueError('V3 response mismatch')
        if prompt is None:
            if reply.get('mode') != 'policy' or reply.get('action') not in list(map(list, frame['legal'])):
                raise ValueError('illegal V3 action')
        else:
            _check_retrieval(frame, prompt, reply)
        return reply

    def menu(self, python, observation, slots, *, send=None):
        if not Path(python).is_absolute():
            raise ValueError('HIF8 requires a local Python interpreter')
        if not slots or any(type(i) is not int or i < 0 for i in slots) or len(set(slots)) != len(slots):
            raise ValueError('invalid original slots')
        for name in ('actions', 'signals', 'plus', 'supply', 'hunt', 'hif8'):
            if len(observation.get(name, ())) != len(slots):
                raise ValueError('incomplete HIF8 observation: ' + name)
        request = dict(slots=slots, observation=observation)
        reply = (send(request) if send else self._call(
            [str(python), '-I', '-B', '-X', 'utf8', 'policy/predict.py', '--jsonl'], request))
        slot = reply.get('slot')
        if (reply.get('model') != MODEL or type(slot) is not int or slot not in slots
                or slot in reply['blocked_slots']):
            raise ValueError('invalid HIF8 decision')
        if not math.isfinite(reply['value']) or any(i not in slots for i in reply['blocked_slots']):
            raise ValueError('invalid HIF8 result')
        for name in ('logits', 'hif8_delta'):
            if len(reply[name]) != len(slots) or not all(map(math.isfinite, reply[name])):
                raise ValueError('invalid HIF8 scores')
        allowed = [i for i, candidate in enumerate(slots) if candidate not in reply['blocked_slots']]
        if slot != slots[max(allowed, key=reply['logits'].__getitem__)]:
            raise ValueError('HIF8 slot does not match scores')
        return reply


def public_menu(stage, game, slots, *, history=False):
    """Detach one GKH menu. Never serialize future tasks, random state or simulator handles."""
    state = game.s
    if stage not in ('selection', 'main', 'interval') or state['produce_id'] != (
            'produce-007' if stage == 'selection' else 'produce-008'):
        raise ValueError('HIF8 stage mismatch')
    task = state['queue'][0]
    options = game.options()
    allowed = []
    for slot in slots:
        if type(slot) is not int or not 0 <= slot < len(options) or slot in allowed:
            raise ValueError('invalid HIF8 slot')
        op = options[slot]
        if op.get('auto') or op.get('disabled'):
            continue
        if (task['t'] == 'shop' and 'buy' in op and len(state['drinks']) >= state['drink_limit']
                and state['shop']['shelf'][op['buy']]['what'] == 'drink'):
            continue
        allowed.append(slot)
    if not allowed:
        raise ValueError('no executable HIF8 slot')
    keys = ('idol produce_id step pp stamina max_stamina star star_permil growth params limit sp_rate audition_bonus '
            'wappen drinks drink_limit items citems deck supports memory_cards memory_enchants continues reroll exclude '
            'excluded idol_customize cz_discount_now auditions shop visit formation at_start rest_up lesson_pp_up '
            'log event_up').split()
    public = {key: state[key] for key in keys if key in state}
    # Never pass the simulator's full result rows, future tasks or random state.
    if history:
        from .hif_history import project

        public.update(project(stage, state))
        # The host binds the actual opening separately, before spending AP.
        public.pop('formation', None)
        public['log'] = [
            {key: value for key, value in entry.items()
             if key in ('kind', 'step', 'text', 'src', 'card') and (type(value) is int or isinstance(value, str))}
            for entry in state.get('log', ())
            if isinstance(entry, dict) and type(entry.get('step')) is int and 0 <= entry['step'] <= state['step']
        ]
    else:
        public['auditions'] = {key: {k: row[k] for k in ('score', 'rank', 'threshold') if k in row}
                               for key, row in state.get('auditions', {}).items()}
    public['queue'] = [{k: v for k, v in task.items() if k not in ('after', 'queue')}]
    quotes = {}
    if task['t'] in ('customize', 'customize_pick_card', 'customize_pick', 'interval'):
        for card in game._deck():
            quotes[str(card['n'])] = [game._customize_choices(card, raise_up=up) for up in (False, True)]
    return json.loads(json.dumps(dict(stage=stage, state=public, options=options, quotes=quotes, slots=allowed),
                                 allow_nan=False))


def replay_menu(bundle, python, history):
    """Rebuild one campaign from its opening, never from a different actor's cached event state."""
    if not history or history[0]['stage'] != 'selection' or history[0]['state']['step'] != 1:
        raise ValueError('HIF8 requires selection day one')
    first = history[0]['state']
    for key in ('formation', 'at_start', 'rest_up', 'lesson_pp_up'):
        if key not in first:
            raise ValueError('missing HIF8 opening: ' + key)
    for row in history:
        if 'log' not in row['state'] or 'event_up' not in row['state']:
            raise ValueError('missing HIF8 event history')
    worker = Path(__file__).with_name('chinai77_hif8_worker.py')
    if not Path(python).is_absolute():
        raise ValueError('HIF8 requires a local Python interpreter')
    request = bundle._call([str(python), '-I', '-B', '-S', '-X', 'utf8', str(worker)], history)
    if request['slots'] != history[-1]['slots']:
        raise ValueError('HIF8 slot disagreement')
    return bundle.menu(python, **request)
