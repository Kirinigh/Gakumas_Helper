"""同一 Maa 培育任务的判页、等待、执行与回交。

行为对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/loop.py
（AGPL-3.0-or-later）以及 GKH 640642cd 的下载与通信恢复。只使用本地任务的
设备、会话和处理器。结算归所属路线确认，循环结束本身不代表结算成功。
"""

from __future__ import annotations

import re
import time
import logging
import threading
import traceback
from typing import TYPE_CHECKING
from contextlib import contextmanager
from dataclasses import InitVar, field, dataclass
from collections.abc import Callable

import numpy as np

from agent.production.loop.errors import HandBack, ResumeBlocked, DriveTimeoutError

if TYPE_CHECKING:
    from agent.production.runtime.frame import Frame
    from agent.production.vision.classify import PageHit


logger = logging.getLogger(__name__)
TICK = 0.3
ERROR_LIMIT = 10
INTERRUPT_EXTRA = 3.0
INTERRUPT_FRAME_GAP_S = 60.0
LIVE_MAX_S = 600.0
LOADING_STEP_MAX_S = 120.0
LOADING_BRIGHT_MIN = 200
LOADING_DL_CHECK_S = 60.0
LOADING_DL_RECHECK_S = 20.0
UNKNOWN_ALERT_S = 30.0
STALL_S = 180.0
STEP_GAP_S = 120.0
SHOT_STALL_S = 300.0
EXEC_STALL_S = 300.0
EXEC_GAP_S = 300.0
EXEC_STALL_LIMIT = 3

DOWNLOAD_WORDS = ('ダウンロード中',)
_PERCENT = re.compile(r'\d{1,3}(?:\.\d+)?%')


def download_percent(f: Frame) -> float | None:
    labels = [row.text.replace(' ', '') for row in f.texts]
    if any(word in label for label in labels for word in DOWNLOAD_WORDS):
        for label in labels:
            if _PERCENT.fullmatch(label) and (value := float(label[:-1])) <= 100:
                return value
    return None


def _loading_beat(f: Frame) -> bool:
    image = getattr(f, 'img', None)
    if not isinstance(image, np.ndarray) or image.ndim != 3 or not image.size or image.mean() <= LOADING_BRIGHT_MIN:
        return False
    from agent.production.vision.classify import loading

    return loading(image)


@dataclass(frozen=True)
class Outcome:
    kind: str
    reason: str = ''


DONE = Outcome('done')
STAY = Outcome('stay')
Handler = Callable[['Runtime', 'Frame', 'PageHit'], Outcome]


def stop(reason: str) -> Outcome:
    return Outcome('stop', reason)


class TakeoverInterrupted(Exception):
    """暂停期间的人工操作使上层动作持有的画面失效。"""


class ExecStalled(HandBack):
    """长处理器在检查点交还判页权。"""


def _pass_through() -> tuple[type[Exception], ...]:
    from agent.production.devices.base import DeviceError
    from agent.production.loop.date_change import DateChanged

    return ResumeBlocked, DateChanged, DeviceError, HandBack, TakeoverInterrupted


class _Flow:
    def __init__(self):
        from agent.production.loop import pause_flag

        self._go = threading.Event()
        self.request_resume()
        self.watcher = pause_flag.Watcher(self)

    def request_pause(self):
        self._go.clear()

    def request_resume(self):
        self._go.set()

    def wait(self) -> bool:
        from agent.production.loop import pause_flag

        if pause_flag.ENABLED:
            self.watcher.tick()
        flag = pause_flag.FLAG
        notify = not self._go.is_set() and flag.exists()
        if notify:
            ready, manual = flag.with_suffix('.flag.ready'), flag.with_suffix('.flag.manual')
            manual.unlink(missing_ok=True)
            ready.touch()
            logger.info('已暂停：自动操作已停到检查点')
        try:
            while not self._go.wait(pause_flag.POLL if pause_flag.ENABLED else None):
                self.watcher.tick()
        finally:
            if notify:
                ready.unlink(missing_ok=True)
        if not notify or not manual.exists():
            return False
        manual.unlink(missing_ok=True)
        return True


@dataclass
class _Execution:
    page: str
    progress: object
    since: float
    checked: float


@dataclass
class _Budget:
    """中断、演出和读取各自有上限。计入本拍处理和随后的间隔。"""

    start: float
    timeout: float
    every: float
    interrupted: float = 0.0
    live: float = 0.0
    loading: float = 0.0

    def interrupt(self, begin: float, now: float):
        self.interrupted = min(self.timeout * INTERRUPT_EXTRA, self.interrupted + now - begin + self.every)

    def expired(self, now: float) -> bool:
        return now - self.start - self.interrupted - self.live - self.loading >= self.timeout


def _default_interrupts():
    from agent.production.runtime.interrupts import DEFAULT

    return DEFAULT


def _default_clock():
    from agent.production.loop.pause_flag import active_clock

    return active_clock


@dataclass
class Runtime:
    raw_device: object
    classify: Callable[[object], PageHit]
    handlers: dict[str, Handler] = field(default_factory=dict)
    advance: Callable[[Runtime, Frame, PageHit], bool] = lambda *_: False
    session: object | None = None
    interrupts: tuple = field(default_factory=_default_interrupts)
    clock: Callable[[], float] = field(default_factory=_default_clock)
    sleep: Callable[[float], None] = time.sleep
    flow: _Flow = field(default_factory=_Flow)
    idle_stop_s: float | None = None
    landscape: object | None = None
    dialog_words: tuple[str, ...] = ()
    rescue: bool = False  # 正式任务固定为 False，不接远程操作
    exec_stall_s: float | None = EXEC_STALL_S

    tap_screen: InitVar[Callable | None] = None

    def __post_init__(self, tap_screen=None):
        from agent.production.runtime.frame import Screen
        from agent.production.runtime.guard import GuardedDevice

        self.screen = Screen(self.raw_device, self.clock)
        current = tap_screen(self.screen) if tap_screen is not None else self.screen
        self.device = GuardedDevice(self.raw_device, current, self.dialog_words)
        self.flow.watcher.session = self.session
        self._step_depth = 0
        self._exec: _Execution | None = None
        self._handbacks: dict[str, int] = {}
        self._err: tuple[str, int] | None = None
        self._interrupt: tuple[str, float, int] | None = None
        self._saved: dict[str, float] = {}
        self._progress_page = ''
        self._tick_t0 = self._shot_t0 = 0.0
        self._step_end = self._acted_at = None
        self._idle_warned = False
        self._base = self._unknown_since = self._live_since = None
        self._loading_since = self._download_pct = self._loading_dl_checked = None

    def run(self, until: Callable[[], bool], *, max_steps: int | None = None) -> int:
        from agent.production.loop.pause_flag import Watcher

        count = 0
        # 日切和窗口旋转会退出本轮 run。此时后续 drive 仍需同步核对暂停，
        # 不能把已经 stop 的后台监听器留给下一次检查点。
        checkpoints = self.flow.watcher
        checkpoints.session = self.session
        watcher = Watcher(self.flow, session=self.session)
        self.flow.watcher = watcher.start()
        try:
            while not until():
                if max_steps is not None and count >= max_steps:
                    break
                count += 1
                if self.step().kind == 'end':
                    break
            return count
        finally:
            watcher.stop()
            self.flow.watcher = checkpoints

    def step(self) -> Outcome:
        try:
            result = self._step()
        except TakeoverInterrupted:
            self._base = self._err = None
            self._acted_at = self.clock()
        except HandBack as signal:
            self._hand_back(signal)
        except _pass_through():
            raise
        except Exception as error:
            self.absorb(error, '判页 / 处理器', self.screen.frame)
            self.sleep(TICK)
        else:
            self._err = None
            return result
        finally:
            self._step_end = self.clock()
        return STAY

    def _step(self):
        from agent.production.progress import report

        frame, interrupted = self.tick()
        if self._step_end is not None and (gap := self._tick_t0 - self._step_end) >= STEP_GAP_S:
            self._resync(frame, self.clock(), gap, '两拍之间')
        if self._outdated(frame, self._shot_t0, SHOT_STALL_S, '截图 / 中断层'):
            return STAY
        if interrupted is not None or (self.landscape is not None and self.landscape.tick(frame.img)):
            self._mark_acted(frame.t)
            return STAY
        start = self.clock()
        hit = self.classify(frame.img)
        if self._outdated(frame, start, STEP_GAP_S, '判页'):
            return STAY
        if self._progress_page != hit.name:
            self._progress_page = hit.name
            report('识别游戏画面中' if hit.name == 'unknown' else '', page=hit.name)
        self._watch_progress(hit, frame)
        if self.session is not None:
            self.session.observe(scene=hit.name, img=frame.img, page_source=hit.source,
                                 fields=False if hit.fields is None else hit.fields)
        handler = self.handlers.get(hit.name)
        with self.step_scope():
            result = self._dispatch(handler, frame, hit)
        if result.kind == 'stop':
            raise ResumeBlocked(f'{hit.name}：{result.reason}')
        if result.kind != 'stay' or (self.landscape is not None and self.landscape.in_live(frame.img)):
            self._mark_acted(frame.t if handler is None else self.clock())
        else:
            self._check_idle(hit, frame.t, handler is not None)
        return result

    def _dispatch(self, handler, frame, hit):
        if handler is None:
            if hit.name in ('LOADING', 'unknown') and download_percent(frame) is not None:
                return STAY
            return DONE if self.advance(self, frame, hit) else STAY
        now = self.clock()
        self._exec = _Execution(hit.name, self._progress_mark(), now, now)
        try:
            return handler(self, frame, hit)
        finally:
            self._exec = None

    @contextmanager
    def step_scope(self):
        self._step_depth += 1
        try:
            yield
        finally:
            self._step_depth -= 1

    def _progress_mark(self):
        return getattr(getattr(self.session, 'guard', None), 'progress_t', None)

    def exec_progress(self):
        if self._exec is not None:
            self._exec.since = self.clock()

    def checkpoint(self):
        if self.flow.wait() and self._step_depth:
            raise TakeoverInterrupted()
        current = self._exec
        if not self.exec_stall_s or current is None:
            return
        now, mark = self.clock(), self._progress_mark()
        gap = now - current.checked
        current.checked = now
        if gap >= EXEC_GAP_S or current.progress != mark:
            current.since, current.progress = now, mark
        elif now - current.since >= self.exec_stall_s:
            raise ExecStalled(f'{current.page} 页的处理器 {self.exec_stall_s:.0f}s 没有进展（局面没变），打断它、交回主循环重新判页',
                              kind='exec_stall', limit=EXEC_STALL_LIMIT)

    def tick(self) -> tuple[Frame, str | None]:
        from agent.production.runtime.interrupts import check

        self._tick_t0 = self.clock()
        self.checkpoint()
        self._shot_t0 = self.clock()
        frame = self.screen.shot()
        try:
            message = check(frame, self, self.interrupts)
        except _pass_through():
            raise
        except Exception as error:
            self.absorb(error, '中断层', frame)
            message = f'中断层异常（{type(error).__name__}）'
        self._log_interrupt(message, frame)
        return frame, message

    def wait_until(self, pred, timeout: float, *, every: float = TICK) -> tuple[bool, Frame]:
        budget = _Budget(self.clock(), timeout, every)
        while True:
            begin = self.clock()
            frame, message = self.tick()
            if message is not None:
                budget.interrupt(begin, self.clock())
            elif self._guarded(pred, frame, '等待条件'):
                return True, frame
            if budget.expired(self.clock()):
                return False, frame
            self.sleep(every)

    def drive(self, step, timeout: float, what: str, *, every: float = TICK, progress_text: str | None = None):
        from agent.production.progress import report

        label = what if progress_text is None else progress_text
        report(label)
        self._progress_page = ''
        budget = _Budget(self.clock(), timeout, every)
        in_live = False
        while True:
            begin = self.clock()
            frame, message = self.tick()
            if message is not None:
                budget.interrupt(begin, self.clock())
            elif self._live_beat(frame):
                if not in_live:
                    report('等待 LIVE 演出结束')
                    in_live = True
                budget.live = min(LIVE_MAX_S, budget.live + self.clock() - begin + every)
                self.exec_progress()
            else:
                if in_live:
                    report(label)
                    in_live = False
                try:
                    with self.step_scope():
                        answer = self._guarded(step, frame, what)
                except TakeoverInterrupted:
                    if self._step_depth:
                        raise
                    continue
                if answer is not None:
                    return answer
                if budget.loading < LOADING_STEP_MAX_S and _loading_beat(frame):
                    if not budget.loading:
                        logger.info('%s 正在读取，最多顺延 %.0f 秒', what, LOADING_STEP_MAX_S)
                    budget.loading = min(LOADING_STEP_MAX_S, budget.loading + self.clock() - begin + every)
                    self.exec_progress()
            if budget.expired(self.clock()):
                raise DriveTimeoutError(f'{what}：{timeout:.0f}s 没完成')
            self.sleep(every)

    def _live_beat(self, f):
        image = getattr(f, 'img', None)
        if image is None:
            return False
        guard = self.landscape
        if guard is not None and guard.tick(image):
            return True
        if image.shape[1] > image.shape[0] or (guard is not None and guard.active and guard.in_live(image)):
            from agent.production.runtime.scenes import live_start

            live_start(self, f)
            return True
        return False

    def _guarded(self, fn, frame, where):
        try:
            result = fn(frame)
        except _pass_through():
            raise
        except Exception as error:
            self.absorb(error, where, frame)
            return None
        self._err = None
        return result

    def _save_frame(self, frame):
        trace = self.session.trace
        return trace.save_frame(trace.next_seq(), frame.img)

    def _log_interrupt(self, message, frame):
        now = frame.t
        if self._interrupt is not None:
            previous, start, count = self._interrupt
            if message == previous:
                self._interrupt = message, start, count + 1
                return
            if count > 1:
                logger.info('中断结束：%s（连续 %d 拍，%.1fs）', previous, count, now - start)
        if message is None:
            self._interrupt = None
            return
        self._interrupt = message, now, 1
        logger.info('中断：%s', message)
        if self.session is None or now - self._saved.get(message, -float('inf')) < INTERRUPT_FRAME_GAP_S:
            return
        self._saved[message] = now
        try:
            shot = self._save_frame(frame)
            self.session.note(f'中断：{message}（帧 {shot}）')
        except Exception:
            logger.debug('未记录中断画面', exc_info=True)

    def _recover(self, category, message, frame, suffix=''):
        if self.session is None:
            return
        shot = None
        try:
            if getattr(frame, 'img', None) is not None:
                shot = self._save_frame(frame)
        except Exception:
            logger.debug('未保存恢复画面', exc_info=True)
        self.session.recover(category, f'{message}；帧 {shot}{suffix}')

    def _hand_back(self, signal: HandBack):
        count = self._handbacks.get(signal.kind, 0) + 1
        self._handbacks[signal.kind] = count
        logger.warning('执行层交回主循环：%s（本局第 %d 次，到 %d 次停机）', signal, count, signal.limit)
        self._recover(signal.category, f'执行层交回主循环（本局第 {count} 次）：{signal}', getattr(self.screen, 'frame', None))
        if count >= signal.limit:
            raise ResumeBlocked(f'{signal}；本局第 {count} 次，停机') from signal
        self._base = self._unknown_since = None
        self._mark_acted(self.clock())

    def absorb(self, e: Exception, where: str, f: Frame | None):
        name = type(e).__name__
        key = f'{where}|{name}|{str(e)[:120]}'
        count = 1
        if self._err and self._err[0] == key:
            count += self._err[1]
        self._err = key, count
        logger.error('%s 异常（连续第 %d 次，到 %d 次停机）', where, count, ERROR_LIMIT, exc_info=e)
        if self.session is not None:
            lines = ''.join(traceback.format_exception(e)).strip().splitlines()
            tail = ' | '.join(line.strip() for line in lines[-4:])
            self._recover('unhandled', f'{where}异常（连续第 {count} 次）{name}: {e}', f, f'；栈尾 {tail}')
        if count >= ERROR_LIMIT:
            raise ResumeBlocked(f'{where}同一异常连续 {count} 次，停机：{name}: {e}') from e

    def _mark_acted(self, t):
        self._acted_at = t
        self._idle_warned = False

    def _outdated(self, frame, start, limit, source):
        now = self.clock()
        if now - start < limit:
            return False
        self._resync(frame, now, now - start, source)
        return True

    def _resync(self, f, now, gap, what):
        # 不更新旧帧时间。拍内超时的画面由调用者丢弃，拍间间隔过长可继续用本拍新帧。
        logger.warning('主循环%s间隔 %.0fs，重新计算空闲和画面停滞时间', what, gap)
        self._mark_acted(now)
        self._base = None
        if self._loading_since is not None:
            self._loading_since = now
        if self._unknown_since is not None:
            self._unknown_since = now

    def _check_idle(self, hit, t, handled):
        limit = self.idle_stop_s
        if limit is None:
            return
        if self._acted_at is None:
            self._acted_at = t
        idle = t - self._acted_at
        why = '处理器一直在等' if handled else '这一页没有处理器，程序也认不出该点哪里；LLM 兜底没开'
        message = f'{hit.name} 页 {idle:.0f}s 没有任何操作（{why}）'
        if idle >= limit:
            logger.error('%s，停机', message)
            raise ResumeBlocked(f'{message}，停机')
        if not self._idle_warned and idle >= limit / 2:
            logger.warning('%s，到 %.0fs 停机', message, limit)
            self._idle_warned = True

    def _download_advanced(self, frame):
        pct = download_percent(frame)
        previous = self._download_pct
        if pct is None or (previous is not None and pct <= previous):
            return False
        self._download_pct = pct
        if previous is not None:
            # 首次读数仅建立基线。进度确实上升才清空通信重试与未识别按钮计时。
            self._comm_retry = self._comm_unknown = None
        self._mark_acted(frame.t)
        logger.info('资源下载中 %.2f%%', pct)
        return True

    def _loading_download_moved(self, f):
        if self._loading_dl_checked is not None and f.t - self._loading_dl_checked < LOADING_DL_RECHECK_S:
            return False
        self._loading_dl_checked = f.t
        return self._download_advanced(f)

    def _during_retry(self, frame):
        # E209 间距可能短于通常的百分比读取间隔。只在重试后临时缩短轮询。
        retry = getattr(self, '_comm_retry', None)
        if retry is None or not 0 <= frame.t - retry[1] <= LOADING_DL_RECHECK_S:
            return
        checked = self._loading_dl_checked
        if checked is None or checked < retry[1] or frame.t - checked >= 5.0:
            self._loading_dl_checked = None
            if self._loading_download_moved(frame):
                self._base = None

    def _watch_progress(self, hit, frame):
        from agent.production.loop.repeat_guard import SCREEN_DIFF, _thumb

        page, now = hit.name, frame.t
        if page == 'LOADING':
            self._during_retry(frame)
        elif page not in ('unknown', 'DIALOG', 'TRANSITION', 'IDLE'):
            self._download_pct = self._loading_dl_checked = None
        if self.landscape is None or not self.landscape.in_live(frame.img):
            self._live_since = None
        else:
            if self._live_since is None:
                self._live_since = now
            if now - self._live_since < LIVE_MAX_S:
                self._base = self._unknown_since = None
                return

        if page != 'LOADING':
            self._loading_since = None
        elif self._loading_since is None:
            self._loading_since = now
        elif now - self._loading_since >= LOADING_DL_CHECK_S and self._loading_download_moved(frame):
            self._base = None
        if page == 'unknown' and self._download_advanced(frame):
            self._unknown_since = now
            self._base = None
            return

        thumb = _thumb(frame.img)
        base = self._base
        if base is None or page != base[0] or np.abs(thumb - base[1]).mean() >= SCREEN_DIFF:
            self._base = page, thumb, now
        elif now - base[2] >= STALL_S:
            raise ResumeBlocked(f'{page} 页面和画面 {now - base[2]:.0f}s 没变化，停机（LLM 兜底没开）')
        if page != 'unknown':
            self._unknown_since = None
        elif self._unknown_since is None:
            self._unknown_since = now
        else:
            elapsed = now - self._unknown_since
            if elapsed >= STALL_S:
                raise ResumeBlocked(f'画面连续 {elapsed:.0f}s 认不出，停机（LLM 兜底没开）')
            if elapsed >= UNKNOWN_ALERT_S:
                logger.warning('画面已连续 %.0fs 认不出', elapsed)
