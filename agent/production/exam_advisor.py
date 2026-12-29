"""Optional local exam advice. Only explicitly selected sessions can consult it.

Hiro df0d2ae9 plugins_external_proxies.ExamProxy and exec.exam.GuardedAdvisor
(AGPL-3.0-or-later) define the call sequence and index convention. GKH projects
the screen separately and owns every physical action, retry and receipt.
"""

import math
import logging
from contextlib import contextmanager
from contextvars import ContextVar

from .contracts import Action
from .state.modes import family

_LOG = logging.getLogger(__name__)
_ACTIVE = ContextVar('gkh_exam_advisor', default=None)
_MODES = frozenset({'tower', 'hif', 'hajime', 'nia'})


@contextmanager
def bind(client, *, modes, timeout_s=30.):
    """The caller owns the client. A configuration file or save cannot start one."""
    modes = frozenset(modes)
    if not modes or not modes <= _MODES or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError('invalid_exam_advisor_settings')
    if not callable(getattr(client, 'call', None)) or not callable(getattr(client, 'notify', None)):
        raise ValueError('invalid_exam_advisor_client')
    token = _ACTIVE.set((client, modes, timeout_s))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def current():
    active = _ACTIVE.get()
    return ExamAdvisor(*active) if active is not None else None


def _mode(label, produce):
    if label.startswith('tower'):
        return 'tower'
    if label.startswith('tops'):
        return None
    known = family(produce)
    if known is not None:
        return known
    if label.startswith(('hajime-', 'nia-')):
        return label.split('-', 1)[0]
    if label in ('r1', 'r2') or label.startswith(('qualify-', 'hif-')):
        return 'hif'
    return None


class ExamAdvisor:
    """Single-round adapter. Resolve a pick only after the host resolves the action."""

    def __init__(self, client, modes, timeout_s):
        self.client, self.modes, self.timeout = client, modes, timeout_s
        self.started = self.finished = self.broken = False
        self.pending = None

    def _begin(self, label, mode):
        self.started = True
        self.broken = True
        reset = getattr(self.client, 'reset_budget', None)
        if callable(reset):
            reset()
        self.client.call('exam.round_start', {
            'round_no': 2 if label == 'r2' else 1, 'context': {'mode': mode, 'exam': label},
        }, self.timeout)
        self.broken = False

    def decide(self, label, keys, visible, *, produce=None):
        """Return a zero-based index into the caller's immutable candidate list."""
        if self.finished or self.broken or self.pending is not None or not keys:
            return None
        try:
            mode = _mode(label, produce)
            if mode not in self.modes:
                return None
            # Serialize only the whitelisted screen values. In particular, do
            # not call to_dict on a live memory, full request or native session.
            state = visible()
            if state is None:
                return None
            state['exam'] = label
            legal = [Action.from_legal(key).to_dict() for key in keys]
            if not self.started:
                self._begin(label, mode)
            result = self.client.call('exam.decide', {
                'state': state, 'legal': legal, 'memory': None, 'previews': None,
            }, self.timeout)
            if result is None:
                return None
            if not isinstance(result, dict) or result.get('hidden'):
                raise ValueError('invalid_advisor_response')
            pick = result.get('pick')
            if type(pick) is not int or not 0 <= pick < len(keys):
                raise ValueError('invalid_advisor_index')
        except Exception as error:
            # This guard is limited to the optional advisor. Fallback errors
            # must still reach the host and must never cause another decision.
            _LOG.warning('Exam advisor deferred (%s)', type(error).__name__)
            return None
        self.pending = pick
        return pick

    def resolve(self, applied):
        pick, self.pending = self.pending, None
        if pick is None or applied is None:
            return
        try:
            if applied:
                self.client.notify('exam.executed', {'pick': pick})
            else:
                self.client.notify('exam.not_executed', {'pick': pick, 'reason': 'not_applied'})
        except Exception as error:
            _LOG.warning('Exam advisor notification failed (%s)', type(error).__name__)

    def finish(self, score):
        if self.finished:
            return
        self.finished = True
        # A device job alone does not prove either outcome. An unconfirmed
        # proposal is never restored from the plugin or replayed on its behalf.
        self.pending = None
        if self.started and not self.broken:
            try:
                result = {'score': score} if type(score) is int and score >= 0 else None
                self.client.call('exam.round_end', {'result': result}, self.timeout)
            except Exception as error:
                _LOG.warning('Exam advisor finish failed (%s)', type(error).__name__)
