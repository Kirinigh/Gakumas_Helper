"""Optional strategy callbacks. Only the Maa host owns inputs and their receipts."""

from __future__ import annotations

import json
import logging
from dataclasses import replace, dataclass

from .policies import GameAction

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StrategyEvent:
    name: str
    profile: str
    snapshot: str
    origin: str | None
    action: GameAction | None
    estimate: float | None
    phase: str | None = None
    job: int | None = None
    score: int | None = None
    rank: int | None = None
    failed: bool | None = None
    slots: tuple = ()
    effect: str | None = None
    interval: tuple | None = None
    reason: str | None = None


def _copy_state(state):
    # Exactly what can survive the existing JSON checkpoint, never the instance,
    # its runtime, closures, search tree references, or a chain of previous saves.
    return json.loads(json.dumps(state, allow_nan=False, ensure_ascii=False))


class StrategySession:
    """One opt-in provider. No device, mutable host object or alternative job ledger."""

    def __init__(self, profile, actor):
        self.profile, self.actor = profile, actor
        self.action = self.estimate = self.origin = None
        self.snapshot = None
        self.choice = None
        self.closed = False
        self.last_error = None
        self.completed_choices = 0
        self.save = getattr(actor, 'save_state', None)
        self.load = getattr(actor, 'restore_state', None)
        if (self.save is not None or self.load is not None) and not (callable(self.save) and callable(self.load)):
            raise ValueError('battle_policy_requires_save_and_restore_pair')

    def notify(self, name, **details):
        if self.closed:
            return
        listener = getattr(self.actor, 'on_event', None)
        if callable(listener):
            event = StrategyEvent(name, self.profile, self.snapshot, self.origin, self.action, self.estimate, **details)
            try:
                listener(event)
            except Exception as exc:
                # A notification failure never invalidates an existing game receipt.
                self.error(name, exc)

    def error(self, name, exc):
        self.last_error = f'{name}:{type(exc).__name__}'
        _LOG.warning('Battle strategy %s callback %s failed (%s)', self.profile, name, type(exc).__name__)

    def start(self, request, saved, action, phase):
        self.snapshot = request.snapshot_id
        if saved is None:
            self.notify('begin')
            return
        prior = saved.get('strategy')
        if prior is not None:
            if prior.get('profile') != self.profile:
                raise ValueError('battle_policy_restore_profile_mismatch')
            if 'state' in prior:
                if not callable(self.load):
                    raise ValueError('battle_policy_restore_unavailable')
                self.load(_copy_state(prior['state']))
            if action is not None:
                self.completed_choices = prior.get('choices', 0)
                self.estimate = prior.get('estimate')
        self.action, self.origin = action, 'restored'
        self.notify('resume', phase=phase.value, job=(saved.get('pending') or {}).get('job'))

    def checkpoint(self):
        record = {'profile': self.profile}
        if self.save is not None:
            try:
                record['state'] = _copy_state(self.save())
            except Exception as error:
                # Never prevent the host from journaling a successful job.
                self.error('save_state', error)
        if self.last_error:
            record['callback_error'] = self.last_error
        if self.action is not None:
            record.update(choices=self.completed_choices, origin=self.origin)
            if self.estimate is not None:
                record['estimate'] = self.estimate
        return record

    def propose(self, request, intent, origin):
        self.snapshot = request.snapshot_id
        self.action, self.origin, self.estimate = intent.action, origin, intent.estimated_score
        self.notify('proposed')

    def resolve(self, name, *, score=None):
        self.notify(name, score=score)
        self.action = self.choice = None
        self.completed_choices = 0
        if name != 'accepted':
            self.estimate = None

    def select(self, menu):
        """Choose concrete GUIDs once. A reread binds the same proposal by identity."""
        select = getattr(self.actor, 'select_cards', None)
        if not callable(select) or self.action is None:
            return None
        # A prompt's internal list order may be the simulator draw order.
        order = sorted(range(len(menu.cards)), key=lambda i: menu.cards[i].instance_id)

        def ordered(values):
            return tuple(values[i] for i in order) if values else ()

        visible = replace(menu, cards=ordered(menu.cards), forms=ordered(menu.forms),
                          source_zones=ordered(menu.source_zones), instance_keys=dict(sorted(menu.instance_keys.items())))
        if self.choice is not None and self.choice[0] == visible:
            return self.choice[1]
        result = select(visible)
        if result is None:
            self.choice = visible, None
            return None
        valid = {c.instance_id for c in menu.cards}
        if (not isinstance(result, (tuple, list)) or not menu.minimum <= len(result) <= menu.maximum
                or any(not isinstance(key, str) or key not in valid for key in result)
                or len(set(result)) != len(result)):
            raise ValueError('battle_policy_invalid_choice')
        self.choice = visible, tuple(result)
        return self.choice[1]

    def accepted_choice(self, menu, receipt, number):
        if number <= self.completed_choices:
            return
        self.completed_choices = number
        self.choice = None
        self.notify('choice', job=receipt.job_id, slots=tuple(receipt.slots), effect=menu.effect)
        if callable(callback := getattr(self.actor, 'on_choice', None)):
            try:
                callback(receipt)
            except Exception as exc:
                self.error('on_choice', exc)

    def close(self):
        if not self.closed:
            self.notify('close')
            self.closed = True
            if callable(close := getattr(self.actor, 'close', None)):
                try:
                    close()
                except Exception as exc:
                    self.error('close', exc)
