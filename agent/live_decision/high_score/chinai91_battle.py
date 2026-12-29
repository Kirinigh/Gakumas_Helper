"""Per-campaign rule 91 protocol. The registered local worker owns the simulator.

The host owns snapshot creation, visible action bindings, receipts and every input.
Only the public decision prefix crosses this boundary. The worker never receives
a native game session, an ordered draw pile, account data or an executable path.
"""
from __future__ import annotations

from threading import Lock

from .chinai77_battle import _check, _Unavailable

_ZONES = ('hand', 'deck', 'grave', 'lost', 'hold')
_FIELDS = ('v', 'exam', 'num', 'legal', 'drinks', 'status', 'stance', 'triggers', 'timers', 'costs', 'pcount',
           'exam_plays', 'generated', 'counters', 'passing', 'planning', 'layer_passing', 'playable_base',
           'playable_add_passing', 'support_cards', 'turn_used_supports', *_ZONES)


def _count(value, *, minimum=0):
    return type(value) is int and value >= minimum


def _action(token):
    return (isinstance(token, (list, tuple)) and (
        (len(token) == 1 and token[0] == 'end')
        or (len(token) == 2 and token[0] in ('play', 'drink') and _count(token[1]))))


def _search_result(reply, position):
    token = reply.get('action')
    legal = position['legal']
    _check(_action(token) and tuple(token) in map(tuple, legal), 'proposal_not_visible')
    _check(_count(reply.get('worlds'), minimum=1) and _count(reply.get('expansions'))
           and isinstance(reply.get('evaluation'), dict)
           and isinstance(reply['evaluation'].get('objective'), str)
           and _count(reply['evaluation'].get('extra_expansions', 0)), 'invalid_search_receipt')
    targets = reply.get('targets', [])
    _check(isinstance(targets, list) and (not targets or token[0] != 'end'), 'invalid_choice_response')
    for group in targets:
        _check(isinstance(group, dict) and isinstance(group.get('effect'), str)
               and isinstance(group.get('cards'), list) and group['cards'], 'invalid_choice_response')
        for item in group['cards']:
            _check(isinstance(item, dict) and item.get('zone') in _ZONES
                   and item.get('card') in position[item['zone']], 'unbound_choice_instance')
    return reply


class ExamProvider91:
    """One version-checked stream shared by briefing, three qualifiers and two finals."""

    def __init__(self, pkg):
        _check(pkg.exam == 'public91-v1', 'unsupported_exam_provider')
        self.idol = pkg.idol
        self.master = pkg.master
        self._lock = Lock()
        self._seq = 0
        self._stream = pkg.open_exam()

    def close(self):
        with self._lock:
            self._close()

    def _close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def _rpc(self, op, data):
        with self._lock:
            _check(self._stream is not None, 'worker_stopped')
            self._seq += 1
            request = dict(v=1, rules=91, master=self.master, idol=self.idol, seq=self._seq, op=op)
            try:
                reply = self._stream.send(dict(request, data=data))
                _check(isinstance(reply, dict) and all(type(reply.get(k)) is type(v) and reply[k] == v
                                                       for k, v in request.items()), 'worker_protocol')
                result = reply.get('result')
                _check(isinstance(result, dict), 'invalid_search_receipt')
                reason = result.get('reason')
                if reason is not None:
                    _check(isinstance(reason, str) and 0 < len(reason) <= 64 and reason.isascii()
                           and reason.replace('_', '').isalnum(), 'worker_protocol')
                    raise _Unavailable(reason)
                return result
            except _Unavailable:
                self._close()
                raise
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                self._close()
                raise _Unavailable('worker_protocol') from exc

    def search(self, observation):
        _check(observation.get('v') == 'uiobs.v2' and observation['exam']['idol'] == self.idol,
               'unsupported_exam')
        _check(observation['legal'] and all(map(_action, observation['legal'])), 'unbound_legal_action')
        # The native host projected all zones into UIObs before this call.
        position = {k: observation[k] for k in _FIELDS if k in observation}
        if 'played' in observation:
            # Only the public faces from this turn, never actor IDs or the native log.
            position['played'] = [{k: card[k] for k in ('id', 'u', 'c', 'g') if k in card}
                                  for card in observation['played']]
        return _search_result(self._rpc('search', position), position)

    def select_cards(self, menu):
        result = self._rpc('select', menu)
        numbers = result.get('numbers')
        candidates = {card['number'] for card in menu['cards']}
        _check(result.get('rule') == 'greedy_select_policy' and isinstance(numbers, list) and numbers
               and all(type(n) is int and n in candidates for n in numbers)
               and len(set(numbers)) == len(numbers) and menu['minimum'] <= len(numbers) <= menu['maximum'],
               'invalid_choice_response')
        return result

    def exam_bonuses(self, brief):
        _check(brief.get('idol') == self.idol, 'unsupported_exam')
        values = self._rpc('briefing', brief).get('permil')
        _check(isinstance(values, list) and len(values) == 3 and all(_count(v, minimum=1) for v in values),
               'unknown_score_bonus')
        return tuple(values)
