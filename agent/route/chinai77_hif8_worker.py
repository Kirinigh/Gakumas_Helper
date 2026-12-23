"""Encode one ordered public HIF history in a fresh, site-free interpreter."""
import sys
import json
from pathlib import Path


class PublicMenu:
    def __init__(self, master, row):
        self.d = master
        self.s = row['state']
        self._options = row['options']
        self._quotes = row['quotes']

    def options(self):
        return self._options

    def _deck(self):
        return [c for c in self.s['deck'] if not c.get('deleted')]

    def _customize_choices(self, card, raise_up=False):
        return self._quotes[str(card['n'])][int(raise_up)]


def setup(root):
    sys.path[:0] = [str(root / 'worker'), str(root / 'build/pick-preflight-upstream/runtime-77'),
                    str(Path(__file__).resolve().parent)]
    import public_menu
    from GKMSPS.ps.sim import Sim
    from GKMSPS.ps.data import data

    PublicMenu._dearness_skills = Sim._dearness_skills
    PublicMenu._idol_skills = Sim._idol_skills
    public_menu.rl_features.setup(root)
    return data(), public_menu.MenuEncoder()


def _check_cards(game, facts):
    # Like the legacy policy, fail before a missing form can be encoded as
    # an empty description. A new card need not be in the deck yet.
    state = game.s
    task = state['queue'][0]
    pairs = [(c['id'], c['up']) for c in [*game._deck(), *state['memory_cards'].get('2', [])]]
    if task['t'] in ('offer', 'target'):
        pairs.extend(task.get('cands', ()))
    if task['t'] == 'change_confirm':
        pairs.append((task['new'], 0))
    if task['t'] in ('shop', 'interval', 'interval_target'):
        pairs.extend((c['id'], c.get('up', 0)) for c in state['shop']['shelf'] if c and c.get('what') == 'card')
    for key, level in pairs:
        if key.startswith('p_card-') and (key, level) not in facts:
            raise ValueError(f'HIF8: unknown card or upgrade {key}+{level}')


def encode(root, rows):
    master, encoder = setup(root)
    import rl_features

    for row in rows:
        game = PublicMenu(master, row)
        _check_cards(game, rl_features._facts)
        result = encoder.encode(row['stage'], game, row['slots'], game.options())
    return result


def _progress(last):
    """Only the prior evidence and confirmed event receipts are consumed on the next menu."""
    progress, events = last['progress'], last['ev']
    return dict(progress={k: progress[k] for k in ('stage', 'day', 'carried', 'evidence')},
                ev=dict(stage=events['stage'], day=events['day'], events=[
                    {k: row[k] for k in ('slot', 'support', 'number', 'kind', 'id', 'fired', 'received', 'actual')}
                    for row in events['events'] if row['fired'] and row['received'] is not None]))


def _visible_counts(progress, counters):
    """Use a witnessed remaining count, without inventing gain log lines or triggers."""
    import build8

    items = {item['id']: item for item in progress['items'] if item['source'] == 'item' and item.get('origin_support')}
    for key, left in counters.items():
        item = items[key]
        cap = item['cap']
        if (type(cap) is not int or type(left) is not int or not 0 <= left <= cap - item['used_min']
                or item['left'] is not None and left != item['left']):
            raise ValueError('HIF8: item counter disagrees with prior receipts')
        item.update(build8._evidence(cap, cap - left, True))
        progress['evidence']['item:' + key] = [cap - left, progress['stage'] == 'main']
    return progress


def _encode(encoder, game, row, counters):
    args = row['stage'], game, row['slots'], game.options()
    if not counters:
        return encoder.encode(*args)
    # Only this per-campaign, single-threaded worker sees the override. Leave the
    # author's progress, event and feature math intact outside this exact menu.
    import build8
    original = build8.progress

    def progress(*args):
        return _visible_counts(original(*args), counters)

    build8.progress = progress
    try:
        return encoder.encode(*args)
    finally:
        build8.progress = original


class HostEncoder:
    """One per active trace. Rebuild from the original public opening on a verified resume."""

    def __init__(self, root):
        self.master, self.encoder = setup(root)
        self.base = None

    def _begin(self, start):
        from chinai77_hif8_opening import opening

        game = PublicMenu(self.master, dict(state=start['state'], options=[], quotes={}))
        local, bonus, evidence, off_plan = opening(game, start['formation'])
        self.encoder.events.local = local
        self.base = dict(progress=dict(stage='selection', day=1, evidence=evidence))
        self.bonus = bonus
        self.off_plan = off_plan

    def request(self, payload):
        import rl_features
        from chinai77_hif8_opening import _equipped, formation, _gift_gains, event_bonus

        if 'preflight' in payload and self.base is None:
            game = PublicMenu(self.master, dict(state=payload['state'], options=[], quotes={}))
            idol, _, supports, memories = formation(game, payload['preflight'])
            _gift_gains(self.master, idol, supports, memories)
            _, off_plan = _equipped(game, dict(memories=memories))
            return dict(verified=True, off_plan=off_plan)
        if 'start' in payload:
            if self.base is not None:
                raise ValueError('HIF8: second opening')
            self._begin(payload['start'])
        if self.base is None:
            raise ValueError('HIF8: opening missing')
        if 'restore' in payload:
            return dict(ready=True, off_plan=self.off_plan)
        row = payload['row']
        game = PublicMenu(self.master, row)
        state = game.s
        expected = self.encoder.events.local['desc']['supports']
        if state['idol'] != 'i_card-kcna-3-014':
            raise ValueError('HIF8: idol changed')
        state['event_up'] = self.bonus
        for live, sc in zip(state['supports'], expected, strict=True):
            if any(live[k] != sc[k] for k in ('id', 'level', 'permil')):
                raise ValueError('HIF8: support changed')
            unlocked = {e['number'] for e in sc['events'] if e['unlocked']}
            if set(live['fired']) - unlocked:
                raise ValueError('HIF8: unbound support event')
            live['event_up'] = event_bonus(sc['skills'])
        _check_cards(game, rl_features._facts)
        self.encoder.events.last = payload.get('prior') or self.base.copy()
        result = _encode(self.encoder, game, row, payload.get('item_counters'))
        return dict(request=result, prior=_progress(self.encoder.events.last), off_plan=self.off_plan)


def serve():
    session = HostEncoder(Path.cwd())
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin.buffer:
        try:
            reply = session.request(json.loads(line))
            print(json.dumps(reply, allow_nan=False), flush=True)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as error:
            print(json.dumps(dict(error=str(error)[:180])), flush=True)
            break


if __name__ == '__main__':
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        raise SystemExit('isolated encoder required')
    if sys.argv[1:] == ['--jsonl']:
        serve()
    else:
        try:
            reply = encode(Path.cwd(), json.load(sys.stdin.buffer))
            print(json.dumps(reply, allow_nan=False))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            print(json.dumps(dict(error=str(error)[:180])))
