"""初的开局、课程状态、试镜身份与名次目标。出牌和动作回执由培育任务持有。

行为依据为 GKH 640642cd 的 cultivation_dispatch、hiro_cultivation 及
matto49/hiro-gakumas-hero df0d2ae9 runtime/hajime.py (AGPL-3.0-or-later)。
"""

from agent.production.state import modes
from agent.production.devices import active
from agent.production.loop.errors import ResumeBlocked
from agent.production.loop.ledger import steps_of
from agent.production.runtime.prepare_start import LEGEND_WORDS
from agent.production.runtime.prepare_start import DIFFICULTY_WORDS as NIA_WORDS

MODES = {mode.difficulty: mode.produce_id for mode in modes.MODES.values() if mode.family == modes.HAJIME}
DIFFICULTY_WORDS = {'regular': ('レギュラー', 'REGULAR'), **NIA_WORDS, 'legend': LEGEND_WORDS}
FINAL_LABEL = 'hajime-final'
LESSON_END_S = 2.0
LESSON_REENTER_S = 8.0
LESSON_REENTER_MAX = 2
EXTRA_TURN_MAX = 3
RESULT_WAIT_S = 12.0
_ATTRS = {name.lower(): name for name in ('Vo', 'Da', 'Vi')}


def new_produce(rt, difficulty, **prep):
    from agent.production.runtime import opening

    return opening.new_produce(rt, 'hajime', difficulty=difficulty, **prep)


def need_rank(label, pass_rank, final_rank):
    return min(pass_rank, final_rank) if label == FINAL_LABEL and final_rank else pass_rank


def lesson_label(attr, choice, options):
    """课程图标优先，追い込み是整页属性，SP 是所选按钮的属性。"""
    observed = attr or getattr(choice, 'attr', None)
    if not observed:
        return 'hajime-lesson'
    label = f'hajime-lesson-{observed.lower()}'
    if any(option.get('oikomi') for option in options or ()):
        return label + '-hard'
    return label + '-sp' if getattr(choice, 'sp', False) else label


def lesson_kind(label):
    attr, _, suffix = label.removeprefix('hajime-lesson-').partition('-')
    return _ATTRS.get(attr), suffix if suffix in ('sp', 'hard') else 'normal'


class LessonInfo:
    """把同一节课的开场读数与满分读数分开。只持久化 exam_session.lesson 的既有字段。"""

    def __init__(self, label, nth, produce_id, idol_card_id):
        attr, kind = lesson_kind(label)
        self.produce_id = produce_id
        self.idol_card_id = idol_card_id
        self.d = dict(kind=kind, attr=attr, nth=nth, turns_total=None, clear_target=None, perfect_target=None,
                      param_start=None, level_ids=None, exam_extra_turn=None, lesson_limit_up_score=None)
        self._limits = self._last_perfect = None
        self._turns_bad = False

    @property
    def done(self):
        return self.d['perfect_target'] is not None

    def needs(self, goal):
        if self.d['turns_total'] is None and not self._turns_bad:
            return True
        return goal in ('clear', 'perfect') and self.d[f'{goal}_target'] is None

    def _levels(self):
        levels = modes.lesson_levels(self.produce_id, self.idol_card_id, self.d['kind'], self.d['clear_target'])
        self._limits = modes.lesson_limits(levels)
        return [level['id'] for level in levels] or None

    def restore(self, saved):
        # 次数属于当前流程。旧档已经记录 CLEAR 却没有总回合数时，不能把剩余回合当开课总数。
        for field in self.d:
            if field != 'nth' and saved.get(field) is not None:
                self.d[field] = saved[field]
        if self.d['clear_target'] is not None:
            self._levels()
            self._turns_bad = self.d['turns_total'] is None

    def _apply_limits(self):
        if self._limits is None:
            return
        base_turns, base_score = self._limits
        turns = self.d['turns_total']
        if turns is not None:
            extra = turns - base_turns
            self._turns_bad = not 0 <= extra <= EXTRA_TURN_MAX
            if self._turns_bad:
                self.d.update(turns_total=None, exam_extra_turn=None)
            else:
                self.d['exam_extra_turn'] = extra
        if self.done:
            self.d['lesson_limit_up_score'] = max(0, self.d['perfect_target'] - base_score)

    def _measurements(self):
        return self.d['turns_total'], self.d['clear_target'], self.d['perfect_target'], self._turns_bad

    def feed(self, goal, hud, turns):
        """新读数或撤销错误回合数时通知调用方。重算主表派生字段本身不算新帧。"""
        old = self._measurements()
        if not self._turns_bad and self.d['turns_total'] is None:
            self.d['turns_total'] = turns
        if hud is not None:
            left, current = hud.get('left'), hud.get('param')
            if left is not None and current is not None:
                if goal == 'clear' and self.d['clear_target'] is None:
                    self.d.update(clear_target=left, param_start=current)
                    self.d['level_ids'] = self._levels()
                elif goal == 'perfect' and not self.done and self.d['param_start'] is not None:
                    # 属性动画可能尚在滚动。追込的加成字样无属性值，不能参与推算。
                    target = current + left - self.d['param_start']
                    if self._last_perfect == target:
                        self.d['perfect_target'] = target
                    self._last_perfect = target
            self._apply_limits()
        return old != self._measurements()


def _states(directories):
    """只沿用同局已读取的状态。末帧没有后态时按原格式取前态。"""
    for directory in directories:
        try:
            for step in steps_of([directory]):
                yield step.get('state_after') or step.get('state') or {}
        except OSError:
            continue


class _Hajime:
    """公共培育宿主上的初专用行为。课程和试镜均由 route.cultivation_dispatch 派发。"""

    RETRY_JEWEL = ('ジュエル', 'マニー')
    last_action_choice = last_exam_next = None
    last_action_options = ()
    _lesson_done = False
    _lessons_entered = 0

    def on_action_select(self, ctx=None):
        self._lesson_done, self._lesson_done_at, self._lesson_reentries = False, None, 0
        return super().on_action_select(ctx)

    def _lesson_from_trace(self, label, reenter=False):
        if self._lessons_entered and not reenter:
            return None
        latest = {}
        for state in _states(self._prior_trace_dirs()):
            if state.get('exam_session') is not None:
                latest = state['exam_session']
        lesson = latest.get('lesson')
        if latest.get('label') == label and isinstance(lesson, dict) and lesson.get('clear_target') is not None:
            return lesson
        return None

    def _exam_next_from_trace(self):
        latest = None
        for state in _states(self._prior_trace_dirs()):
            latest = (state.get('page_fields') or {}).get('exam_next') or latest
        return latest if latest in ('mid1', 'mid2', 'final') else None

    def _stage_by_turns(self):
        from agent.production.vision.hif import read_hif_exam

        produce = self.s.state.produce or {}
        idol = produce.get('idol_card_id') or getattr(self.profile, 'idol_id', None)
        frame = active.device.screenshot()
        try:
            remaining = read_hif_exam(frame).get('remaining_turns')
            if remaining:
                mid = modes.audition_turns(produce.get('mode') or self._hajime_mode, idol, 'mid1')
                if mid and remaining > mid:
                    return 'final'
        except (KeyError, ValueError, TypeError, OSError):
            pass
        return None

    def _stop_if_lesson_under_card_move(self):
        from agent.production.vision.card_move import is_card_move
        from agent.live_decision.live_core.memory import ExamJournal

        if getattr(self.s, 'trace', None) is None:
            return
        label = ExamJournal.unfinished_label(self.s)
        if (not label or label.startswith('hajime-lesson')) and is_card_move(active.device.screenshot()):
            raise ResumeBlocked(f'停在技能卡移动框上，无法确认试镜场次（记录：{label or "没有"}）')

    def _battle_label(self, ctx):
        self._stop_if_lesson_under_card_move()
        self.s.state.exam_session.lesson = None
        self.exam_count += 1
        type(self).exams_done = self.exam_count
        stage = self.last_exam_next or self._exam_next_from_trace() or self._stage_by_turns()
        return 'hajime-' + (stage or ('mid1' if self.exam_count == 1 else 'final'))

    def _retry_if_failed(self, label, *, timeout=RESULT_WAIT_S):
        from agent.production.vision import hajime

        deadline = active.clock() + timeout
        while True:
            frame = active.device.screenshot()
            result = hajime.exam_rank(frame)
            if result is not None:
                break
            if active.clock() >= deadline:
                return False
            active.sleep(.5)

        target = need_rank(label, modes.mode(self._hajime_mode).pass_rank, getattr(self, 'final_rank', None))
        passed = hajime.result_passed(result, target)
        self.rec.log('exam_result', image=frame, exam=label, result=dict(result, passed=passed))
        self.s.observe(scene='HIF_EXAM_RESULT', img=frame, fields=dict(
            rank=result['rank'], my_score=result.get('score'), passed=passed, retry=result.get('retry')))
        return not passed and self._retry_result(label, frame, result['rank'], target)

    def _retry_result(self, label, frame, rank, target):
        from agent.production.vision.ocr import screen_texts
        from agent.production.produce.ops import button_text

        texts = screen_texts(frame)
        button = next((t for t in texts if t.rect.center.y > 900 and button_text(t.text, '再挑戦')), None)
        if button is None:
            self.s.note(f'{label} 第 {rank} 名没进前 {target}，没有再挑戦按钮，继续')
            return False
        # 费用与重开回执由同一个培育宿主核对，未生效不得提前回退计数。
        kind = self._click_retry(label, button, texts)
        if kind is None:
            return False
        self._retry_used(label)
        self.exam_restarted = True
        self.exam_count -= 1
        type(self).exams_done = self.exam_count
        self.s.note(f'{label} 第 {rank} 名没进前 {target}，使用再挑戦（{kind}）')
        self.rec.log('exam_retry', exam=label, retry_kind=kind)
        return True


def hajime_core(scenario_mode):
    from agent.production.produce.hif import HifCore

    class HajimeCore(_Hajime, HifCore):
        _hajime_mode = scenario_mode

    return HajimeCore
