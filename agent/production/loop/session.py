"""GKH 培育会话。观察、回执与步骤语义对照 Hiro df0d2ae9 loop/session.py (AGPL-3.0-or-later)。

输入由 Maa 执行。这里读取本次动作前后的画面并把两者交给同一条记录，恢复时不重发动作。
"""

import time
from collections import Counter

from agent.production import preferences

from .ledger import recorded_action
from .transitions import successors, is_transient
from .repeat_guard import REPEAT_MAX, Guard, RepeatedNoEffect, state_sig, action_key


def _capture():
    from agent.production.devices.active import device

    return device.screenshot()


def _scene():
    from agent.production.vision.scene import classify_current

    hit = classify_current()
    return hit.scene, hit.area


def _extract(name, frame):
    from agent.production.vision.extract import extract

    return extract(name, frame)


def _signature(page, state):
    return state_sig(page, state.page_fields, state.exam, state.produce)


class Session:
    def __init__(self, trace, *, shoot=None, classify=None, extract=None, sleep=time.sleep, clock=time.monotonic):
        from agent.production.contracts import GameState

        self.trace, self.state = trace, GameState()
        self.shoot, self.classify, self.extract = shoot or _capture, classify or _scene, extract or _extract
        self.clock, self.sleep = clock, sleep
        self.guard = Guard(clock=None if clock is time.monotonic else clock)
        self.last = self.img = self.last_decision = None
        self.steps = self.repeat_streak = self.advance_taps = 0
        self.recoveries, self.check_counts = Counter(), Counter()
        self.notes, self.listeners = [], []
        # A daily reset can recreate the page host without leaving this segment.
        self.exam_count = self.lesson_count = 0
        self.retries_used = {}
        self.op_failed = {}
        self.resume_broken = False
        self.debug_recog = preferences.get('GKH_DEBUG_RECOG') == '1'
        self.predictions, self._recent_events = [], []
        # _buffer 也给 ChinAI 核对两次读数之间经过的实际画面。
        self._buffer = []
        self._exam_inputs = {}
        self._decision_state = self._last_exec_t = None
        self._checks, self._events, self._new_predictions = [], [], []

    def note(self, text):
        self.notes.append(text)

    def recover(self, kind, detail):
        self.recoveries[kind] += 1
        self.note(f'recover:{kind}: {detail}')

    def emit(self, event):
        """同一次获取的动作和弹窗均记入步骤，只调整一次持牌。"""
        from . import events

        prior = events.find_pair(event, self._recent_events)
        if prior is None:
            self.state, forecasts = events.apply_event(self.state, event)
            self.predictions.extend(forecasts)
            self._new_predictions.extend(forecasts)
            self._recent_events.append(event)
            del self._recent_events[:-20]
        else:
            prior.confirmed = event.confirmed = True
            prior.ref['paired'], event.ref['paired'] = event.seq, prior.seq
        self._events.append(event)

    def add_checks(self, checks):
        for check in checks:
            self.check_counts[check.verdict] += 1
            if self.debug_recog or check.rule == 'model_permil' or check.verdict in ('read_error', 'model_gap'):
                self._checks.append(check)
            if check.verdict == 'read_error':
                self.note(f'读错拦截：{check.field}={check.observed!r}（{check.rule}，参考 {check.predicted!r}），不进状态与决策')

    def _merge(self, obs):
        from agent.production.contracts import EVENT_KINDS
        from agent.production.vision.events import observed_events

        from .events import settle, to_event, reduce_checked
        from .reduce import reduce

        try:
            updated, checks = reduce_checked(self.state, obs, self.predictions)
        except ImportError:
            raise
        except Exception as error:
            # 互验失败允许按原读数继续。实际的状态归并失败仍交由宿主处理。
            self.note(f'互验失败：{type(error).__name__}: {error}')
            self.state = reduce(self.state, obs)
            return
        self.state = updated
        self.add_checks(checks)
        self.predictions = settle(self.predictions, checks)
        try:
            observed = observed_events(obs, self.last)
        except Exception as error:
            self.note(f'事件识别失败：{type(error).__name__}: {error}')
            return
        for reading in observed:
            event = to_event(reading)
            if event.kind in EVENT_KINDS:
                self.emit(event)

    def observe(self, *, scene=None, area='produce', img=None, fields=True, ready=False, source='screen',
                save_frame=True, seq=None, page_source=None):
        from agent.production.vision.observe import observation

        timings = {}
        if img is None and (scene is None or save_frame or fields is True):
            start = self.clock()
            img = self.shoot()
            timings['capture'] = (self.clock() - start) * 1000
        if scene is None:
            start = self.clock()
            scene, area = self.classify()
            timings['classify'] = (self.clock() - start) * 1000
            page_source = 'classify'
        raw = fields if isinstance(fields, dict) else None
        if img is not None and fields is True:
            raw, timings['extract'] = self.extract(scene, img)
        if seq is None:
            seq = self.trace.next_seq()
        shot = self.trace.save_frame(seq, img) if save_frame and img is not None else None
        page = self.state.page
        obs = observation(seq, time.time(), scene, raw, area=area, screenshot=shot, source=source,
                          stable_frames=1 + (page.frames if page.name == scene else 0),
                          timings_ms=timings, ready=ready, page_source=page_source)
        if fields is not False and source == 'screen':
            self._decision_state = None
        self._merge(obs)
        self.last = obs
        if scene == 'HIF_EXAM':
            # 考试由 ExamJournal 在效果核对后交回，可能已有下一帧读数。
            # 归并返回新对象，仅到本步落盘前保留输入引用，不复制整份牌组。
            self._exam_inputs[len(self._buffer)] = self.state
        self._buffer.append(obs)
        if img is not None:
            self.img = img
        page = self.state.page.name
        self.guard.seen(page, _signature(page, self.state))
        # 同局核对完成后回调可以自行注销。
        for listener in tuple(self.listeners):
            try:
                listener(self.state)
            except Exception as error:
                self.note(f'状态回调出错：{type(error).__name__}: {error}')
        return obs

    def observe_complete(self, scene, required, *, tries=5, interval=0.5, fields=True):
        if tries < 1:
            raise ValueError('至少需要一帧观察')
        for attempt in range(tries):
            if attempt:
                self.sleep(interval)
            obs = self.observe(scene=scene, fields=fields)
            missing = obs.missing(required)
            if not missing and obs.fields.get('complete') is not False:
                return obs
        self.recover('missing_fields', f'{scene} 连续 {tries} 帧缺 {missing}，带缺字段继续')
        return obs

    def left_page(self, scene, obs, required):
        if any(obs.fields.get(key) in (None, [], {}) for key in required):
            now = self.observe().page.name
            if now != scene:
                self.recover('page_misjudged', f'{scene} 页内连续读不到 {list(required)}，重新分类是 {now}：退出页内循环')
                return now
        return None

    def verify(self, action, *, page_before, taps=None, expect=None, timeout=8.0, interval=0.4, retries=0,
               stay_ok=False, left_ok=False):
        """仅核对已执行动作。已有提交凭据时允许用离开原页的转场帧交回，去向记为未知。"""
        from agent.production.contracts import ExecutionResult

        if self._decision_state is None:
            self._decision_state = self.state
        start = self.clock()
        after = page_before
        while True:
            img = self.shoot()
            name, area = self.classify()
            if is_transient(name):
                if left_ok and name != page_before:
                    after = None
                    break
            elif name != page_before or stay_ok:
                after = name
                self.observe(scene=name, area=area, img=img, fields=False, save_frame=False)
                break
            if self.clock() >= start + timeout:
                break
            self.sleep(interval)
        duration = round(self.clock() - start, 3)
        targets = successors(page_before) if expect is None else expect
        expected = after in targets if after is not None else None
        ok = after != page_before or stay_ok
        error = None
        if not ok:
            error = f'{timeout:.0f}s 内页面仍是 {page_before}'
        elif expected is False:
            error = f'执行后到了 {after}，不在 {page_before} 的允许后继里'
            self.recover('page_misjudged', error)
        return ExecutionResult(action=action, ok=ok, taps=list(taps or ()), page_before=page_before, page_after=after,
                               expected_transition=expected, waited_s=duration, seconds=duration, error=error, retries=retries)

    def _attempt(self, obs, before, decision, execution):
        from . import events

        page = obs.page.name
        self.last_decision = page, decision
        self.advance_taps = self.repeat_streak = 0
        if execution is None:
            return None
        action = recorded_action(decision.action.to_dict(), execution.action.to_dict())
        for event in events.events_from_step(page, action, execution.ok, before.page_fields, before.produce, seq=obs.seq):
            self.emit(event)
        if action['kind'] in ('Wait', 'Noop'):
            return None
        self.repeat_streak = self.guard.attempt(page, _signature(page, before), action_key(action))
        if self.repeat_streak < REPEAT_MAX or (execution.ok and page != 'HIF_EXAM'):
            return None
        detail = f"重复无效动作：{page} 同一局面下 {action['kind']}{action['args']} 连续 {self.repeat_streak} 次"
        self.recover('tap_no_effect', detail)
        self.note(f'blunder:repeat_no_effect {detail}')
        # 考试由本回合的禁用规则处理。考试外须先写出这一步的真实回执。
        return None if page == 'HIF_EXAM' else detail

    def record(self, obs=None, *, decision=None, execution=None, previews=None, timings_ms=None):
        from agent.production.contracts import Step

        obs = self.last if obs is None else obs
        if obs is None:
            raise ValueError('没有可记录的培育观察。')
        # 同一帧可有多份来源；嵌套饮料交换还可能已经写出了原购买帧。只按对象定位。
        frames = self._buffer
        at = next((i for i, frame in enumerate(frames) if frame is obs), len(frames))
        before = self._decision_state
        if before is None:
            before = self._exam_inputs.get(at, self.state) if decision is not None else self.state
        timings = dict(timings_ms or {})
        failure = None
        if decision is not None:
            if obs.page.name != 'HIF_EXAM':
                if self._last_exec_t is not None:
                    timings.setdefault('transition', max(0, obs.t - self._last_exec_t) * 1000)
                timings.setdefault('advance_taps', self.advance_taps)
            failure = self._attempt(obs, before, decision, execution)
        self._buffer = []
        self._exam_inputs.clear()
        step = Step(seq=obs.seq, t=time.time(), observation=obs, state=before,
                    state_after=self.state if self.state is not before else None,
                    observations_before=frames[:at], observations_after=frames[at + 1:],
                    decision=decision, execution=execution, previews=list(previews or ()), timings_ms=timings,
                    notes=self.notes, checks=self._checks, events=self._events, predictions=self._new_predictions)
        self.notes, self._checks, self._events, self._new_predictions = [], [], [], []
        self._decision_state = None
        if execution is not None:
            self._last_exec_t = step.t
        self.trace.write(step)
        self.steps += 1
        if failure:
            raise RepeatedNoEffect(f'{failure}，停机报警')
        return step

    def flush(self):
        """最后一场可能只剩名次页，仍需完整交还实分，不生成决策或动作。"""
        if self._buffer:
            self.record(self._buffer[-1])
