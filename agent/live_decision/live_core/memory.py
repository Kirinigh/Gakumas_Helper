"""Per-exam memory and the existing cultivation Session's decision trace."""

import json
import time
from copy import deepcopy
from pathlib import Path

_SOURCES = {'gkh': 'bench', 'game-recommended': 'recommended', 'hiro-screen': 'rule'}
_PANEL_FIELDS = ('turn_types', 'turn_effects', 'attr_permil', 'pass_line')


def _memory_path(session):
    directory = getattr(getattr(session, 'trace', None), 'dir', None)
    return Path(directory) / 'exam_memory.json' if directory is not None else None


class ExamJournal:
    """The route selects the run and segment. Native dispatch receipts stay with their owner."""

    def __init__(self, session, label, log, *, host=None):
        self.session, self.label, self.log = session, label, log
        trace = getattr(session, 'trace', None)
        self.path = _memory_path(session)
        self.run = getattr(trace, 'produce_run_id', None)
        self.store = None
        if session is None and label.startswith('tower-'):
            cache = getattr(host, '_screen_attempt_cache', None)
            self.screen = cache is not None
            if not self.screen:
                cache = getattr(host, '_tower_result_cache', None)
            if hasattr(type(cache), 'read_exam_journal'):
                from uuid import uuid4

                self.store, self.run = cache, uuid4().hex
                self.algorithm = getattr(host, 'screen_resume_policy', None)
        self.retry = getattr(trace, 'exam_retries', {}).get(label, 0)
        self.restored = False
        self._stall = [label, 0]
        self._panel = None
        self._screen_pending = None

    @property
    def persistent(self):
        return self.path is not None or self.store is not None

    @property
    def screen_pending(self):
        # A rehydrated attempt appends to its receipt lists. It must not mutate
        # the last acknowledged checkpoint before the next replacement succeeds.
        return deepcopy(self._screen_pending)

    @staticmethod
    def _read(session, path):
        # Maa explicitly reopens trace_run/mode. A sibling with a similar name
        # is never authority for this exam, regardless of its modification time.
        if path is None or getattr(session, 'resume_broken', False):
            return None
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            return None

    def _unfinished(self, saved):
        if saved is None or saved['finished'] is not False or saved['label'] != self.label:
            return False
        # The route's retry count starts from zero in each new Maa task.
        if self.run is not None and saved.get('run') == self.run and saved.get('retry', 0) != self.retry:
            return False
        if not self.label or saved['memory']['exam'] != self.label:
            raise ValueError('考试记忆与所属场次不符。')
        return True

    @classmethod
    def unfinished_label(cls, session):
        """A move can hide the strip. Read the same record that open() would restore."""
        saved = cls._read(session, _memory_path(session))
        if not saved or not isinstance(saved.get('label'), str):
            return None
        journal = cls(session, saved['label'], None)
        return journal.label if journal._unfinished(saved) else None

    @classmethod
    def opening_hold(cls, session, label):
        """An opening move is distinct from a choice after a dispatched card."""
        journal = cls(session, label, None)
        saved = cls._read(session, journal.path)
        if not journal._unfinished(saved):
            return None
        pending = saved.get('screen_pending') or {}
        if pending.get('token') is None and (pending.get('moves') or {}).get('opening_hold') is True:
            from .screen_receipt import restore

            return restore(pending)

    def _load(self, initial):
        saved = (self.store.read_exam_journal(screen=self.screen) if self.store is not None
                 else self._read(self.session, self.path))
        if not self._unfinished(saved):
            return None
        data = saved['memory']
        memory = type(initial).from_dict(data)
        self._panel = saved.get('opening_panel')
        if saved.get('screen_pending') is not None:
            from .screen_receipt import restore

            self._screen_pending = restore(saved['screen_pending'])
        source = self.path.parent.name if self.path is not None else 'tower'
        self.log(dict(event='exam_memory_restored', exam=self.label, source=source,
                      turn=memory.turn, last_remaining=memory.last_remaining,
                      previous_run=saved.get('run'), run=self.run))
        return memory

    def open(self, initial):
        if initial.exam != self.label:
            raise ValueError('开场记忆与当前考试不符。')
        self._panel = None
        self._screen_pending = None
        return self._activate(initial, self._load(initial))

    def restart(self, initial):
        """The caller has established a new attempt before reducing its first frame."""
        from agent.production.exec.schedule_probe import forget_panel

        from .timing import schedule_probed

        if initial.exam != self.label:
            raise ValueError('重新开场的记忆与当前考试不符。')
        if self._screen_pending is not None:
            raise ValueError('screen_exam_resume_pending')
        # The reducer copies exam_session.panel on the next HIF_EXAM.
        # Reset that source together with the per-attempt memory.
        forget_panel(self.session)
        schedule_probed().discard(self.label)
        self._panel = None
        return self._activate(initial, None)

    def _activate(self, initial, memory):
        self.restored = memory is not None
        if memory is None:
            memory = initial
            self._stall = [self.label, 0]
        if self.session is not None:
            prior = getattr(self.session, 'exam_stall', None)
            state = self.session.state
            current = state.exam_session
            # A direct R1 -> R2 handoff or a retry can reuse Session without
            # reducing an intervening results page. Keep Produce/lesson data.
            if current.label not in (None, self.label) or (prior and not self.restored):
                state.exam = None
                state.sources = {key: value for key, value in state.sources.items() if not key.startswith('exam.')}
                current.turn, current.last_remaining = 0, None
                current.pending_remaining, current.unread_remaining, current.left_exam = None, 0, False
            if self.restored and prior and prior[0] == self.label:
                self._stall = prior
            self.session.exam_stall = self._stall
            current.label = self.label
            self._apply_panel()
            if memory.max_hp is None:
                maximum = (state.produce or {}).get('max_stamina')
                if initial.max_hp is not None:
                    memory.set_max_hp(initial.max_hp, initial.max_hp_source)
                elif type(maximum) is int and maximum > 0:
                    memory.set_max_hp(maximum, 'produce_screen')
        if memory.max_hp is not None:
            self.log(dict(event='exam_max_hp', exam=self.label, max_hp=memory.max_hp, source=memory.max_hp_source))
        return memory

    def progress(self):
        self._stall[1] = 0

    def stalled(self):
        self._stall[1] += 1
        return self._stall[1]

    def panel(self, memory, panel):
        """Merge actual opening readings. Preserve unknown positions and zero scores."""
        if not panel:
            return
        factors = {key: value for key, value in (panel.get('permil') or {}).items()
                   if key in ('Vo', 'Da', 'Vi') and type(value) is int and value > 0}
        memory.attr_permil.update(factors)
        if self.session is None:
            return
        state = self.session.state
        updates = {key: list(panel[key]) for key in ('turn_types', 'turn_effects') if panel.get(key)}
        if factors:
            updates['attr_permil'] = factors
        if panel.get('pass_text') or panel.get('pass_rank') is not None or panel.get('pass_score') is not None:
            updates['pass_line'] = dict(rank=panel.get('pass_rank'), score=panel.get('pass_score'),
                                        stage=panel.get('pass_text'))
        if updates:
            self._panel = dict(seq=state.seq, fields=updates)
            self._apply_panel(fresh=True)

    def _apply_panel(self, *, fresh=False):
        # The first HIF_EXAM reduction clears pre-entry fields. Keep their
        # original sequence, and never present them as readings of a later HUD.
        from agent.production import contracts as _contracts

        if self._panel is None:
            return
        state = self.session.state
        exam = dict(state.exam or {})
        source = _contracts.Source
        for key in _PANEL_FIELDS:
            if key not in self._panel['fields']:
                continue
            value = self._panel['fields'][key]
            if key == 'attr_permil':
                current = exam.get(key) or {}
                value = {**current, **value} if fresh else {**value, **current}
            elif not fresh and exam.get(key) is not None:
                continue
            if not fresh and value == exam.get(key):
                continue
            exam[key] = value
            state.sources[f'exam.{key}'] = source('screen', self._panel['seq'])
        state.exam = exam

    def align_turn(self, turn, remaining):
        """Apply the host's observed deal to the new decision, never the preceding action."""
        current = getattr(getattr(self.session, 'state', None), 'exam_session', None)
        if (current is not None and current.label == self.label and type(turn) is int and remaining is not None
                and getattr(current, 'last_remaining', None) == remaining and current.turn < turn):
            current.turn = turn

    def record(self, observation, token, *, taps, success, elapsed, reason=None, source='gkh'):
        """Attach only to the actual decision observation, never Session.last by default."""
        from agent.production.contracts import decision as contracts_decision

        if self.session is None:
            return
        if observation is None:
            self.log(dict(event='exam_observation_missing', exam=self.label, action=token))
            return
        if self._panel and observation.page.name == 'HIF_EXAM' and self.session.state.seq == observation.seq:
            self._apply_panel()
        from agent.production import contracts
        action = contracts.Action.from_legal(token)
        origin = _SOURCES.get(source, source)
        known = origin in contracts_decision.SOURCES
        decision = contracts.Decision(action, source=origin if known else 'bench',
                                      decider='battle' if known else source)
        execution = contracts.ExecutionResult(
            action, ok=success, taps=[[int(x), int(y)] for x, y in taps],
            seconds=elapsed, waited_s=elapsed, page_before=observation.page.name, error=reason if not success else None,
        )
        self.session.record(observation, decision=decision, execution=execution,
                            timings_ms={'wait_change': elapsed * 1000})

    def save(self, memory, *, finished=False, screen_pending=...):
        """An ordinary progress write or hand-back keeps any unsettled screen action."""
        from agent.route.ownership import publish_flushed_record

        if memory.exam != self.label:
            raise ValueError('不能将其他场次记忆写入当前考试。')
        pending = self._screen_pending
        if screen_pending is not ...:
            from .screen_receipt import restore

            pending = restore(screen_pending)
        if finished and pending is not None:
            raise ValueError('screen_exam_resume_pending')
        if not self.persistent:
            self._screen_pending = pending
            return
        data = dict(label=self.label, finished=finished, saved_at=time.time(), memory=memory.to_dict())
        if pending is not None:
            data['screen_pending'] = pending
        if self.run is not None:
            data.update(run=self.run, retry=self.retry)
        if self._panel is not None:
            data['opening_panel'] = self._panel
        if self.store is not None:
            if pending is not None:
                data['algorithm'] = self.algorithm
            self.store.record_exam_journal(data, screen=self.screen)
        else:
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            publish_flushed_record(temporary, self.path)
        self._screen_pending = pending
