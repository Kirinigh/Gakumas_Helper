"""Invocation-local observations for the two direct Maa cultivation exam nodes."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager
from collections import Counter


class _ExamTrace:
    def __init__(self, directory, log):
        self.dir, self.log = Path(directory), log
        self.seq = 0

    def next_seq(self):
        self.seq += 1
        return self.seq

    def save_frame(self, seq, image):
        # Capture and archival belong to the Maa owner.
        return None

    def write(self, step):
        if step.execution is not None:
            self.log(dict(event='hiro_exam_step', seq=step.seq, notes=step.notes,
                          timings_ms=step.timings_ms, execution=step.execution.to_dict()))


class _ExamSession:
    """Consume the host's fields and retain the pinned observation and Step contracts."""

    def __init__(self, trace):
        from agent.production import contracts
        from agent.production.loop import repeat_guard as loop_repeat_guard

        self.trace = trace
        self.clock, self.sleep = time.monotonic, time.sleep
        self.state = contracts.GameState()
        self.guard = loop_repeat_guard.Guard()
        self.recoveries, self.check_counts = Counter(), Counter()
        self.notes = []
        self.last = self.img = self.last_decision = None
        self.steps = self.repeat_streak = 0
        self._observations = []
        self._checks = []

    def note(self, message):
        self.notes.append(message)

    def recover(self, kind, detail):
        self.recoveries[kind] += 1
        self.note(f'recover:{kind}: {detail}')

    @staticmethod
    def _signature(state):
        from agent.production.loop import repeat_guard as loop_repeat_guard

        return loop_repeat_guard.state_sig(
            state.page.name, state.page_fields, state.exam, state.produce)

    def observe(self, *, scene, img=None, fields=False, area='produce', ready=False, source='screen',
                save_frame=True, seq=None, page_source=None):
        # The screen reader provides raw fields. The native bridge already
        # supplies converted ones. Neither path asks a plugin to overlay data.
        from agent.production.loop import events as loop_events
        from agent.production.loop import reduce as loop_reduce
        from agent.production.vision import extract as vision_extract
        from agent.production.vision import observe as vision_observe

        raw = fields if isinstance(fields, dict) else None
        timings = {}
        if fields is True and img is not None:
            raw, timings['extract'] = vision_extract.extract(scene, img)
        page = self.state.page
        obs = vision_observe.observation(
            self.trace.next_seq() if seq is None else seq, time.time(), scene, raw, area=area,
            stable_frames=page.frames + 1 if page.name == scene else 1, source=source,
            ready=ready, page_source=page_source, timings_ms=timings)
        # Battle actions have no Produce ledger prediction in the pinned rules.
        try:
            self.state, checks = loop_events.reduce_checked(self.state, obs, [])
        except Exception as error:
            # The optional cross-check may fail on an unfamiliar reading. As
            # in the route session, a failure of the actual reducer propagates.
            self.note(f'互验失败：{type(error).__name__}: {error}')
            self.state, checks = loop_reduce.reduce(self.state, obs), ()
        for check in checks:
            self.check_counts[check.verdict] += 1
            if check.verdict == 'read_error':
                self.note(f'读错拦截：{check.field}={check.observed!r}（{check.rule}，参考 {check.predicted!r}），不进状态与决策')
            if check.verdict in ('read_error', 'model_gap') or check.rule == 'model_permil':
                self._checks.append(check)
        self.guard.seen(self.state.page.name, self._signature(self.state))
        self.last = obs
        if img is not None:
            self.img = img
        # The reducer returns a new GameState. Keep its reference only until
        # the step is recorded, so later observations cannot replace its input.
        self._observations.append((obs, self.state))
        return obs

    def record(self, obs=None, *, decision=None, execution=None, timings_ms=None, previews=None):
        from agent.production import contracts

        if obs is None:
            obs = self.last
        index = next((i for i, (row, _) in enumerate(self._observations) if row is obs), None)
        if index is None:
            raise ValueError('没有可记录的考试观察。')
        decision_state = self._observations[index][1]
        if decision is not None:
            self.last_decision = obs.page.name, decision
            self.repeat_streak = 0
            if execution is not None:
                from agent.production.loop import repeat_guard as repeats
                self.repeat_streak = self.guard.attempt(
                    obs.page.name, self._signature(decision_state), repeats.action_key(decision.action))
                if self.repeat_streak >= repeats.REPEAT_MAX:
                    action = decision.action
                    detail = f'重复无效动作：{obs.page.name} 同一局面下 {action.kind.value}{action.args} 连续 {self.repeat_streak} 次'
                    self.recover('tap_no_effect', detail)
                    self.note(f'blunder:repeat_no_effect {detail}')
        observations = [row for row, _ in self._observations]
        self._observations.clear()
        notes, self.notes = self.notes, []
        checks, self._checks = self._checks, []
        step = contracts.Step(
            seq=obs.seq, t=time.time(), state=decision_state, observation=obs, decision=decision, execution=execution,
            state_after=self.state if self.state is not decision_state else None,
            observations_before=observations[:index], observations_after=observations[index + 1:],
            previews=list(previews or ()), notes=notes, checks=checks, timings_ms=dict(timings_ms or {}))
        self.trace.write(step)
        self.steps += 1
        return step

    def flush(self):
        if self._observations:
            self.record(self.last)


@contextmanager
def maa_exam_session(log, session=None):
    """A route retains its own durable trace. A direct node owns only this invocation."""
    if session is not None:
        yield session
        return
    with TemporaryDirectory(prefix='gkh-hiro-exam-') as directory:
        yield _ExamSession(_ExamTrace(directory, log))
