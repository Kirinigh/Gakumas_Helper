"""GKH 初与 NIA 判页、培育推进和 NIA 三场试镜交回。

判据和交互语义对照 Hiro df0d2ae9 runtime/nia_sample.py (AGPL-3.0-or-later)。
共享开局、Maa 记录器和考试宿主分别拥有消费、截图和重试回执。
"""

import re
import json
import time
import logging
from pathlib import Path
from dataclasses import replace, dataclass

import cv2
import numpy as np

from agent.production import preferences
from agent.production.state import modes
from agent.production.devices import active
from agent.production.loop.errors import ResumeBlocked
from agent.production.loop.ledger import steps_of
from agent.production.produce.hif import HifCore
from agent.production.runtime.loop import DONE, STAY, stop
from agent.production.runtime.prepare_start import choose_difficulty as choose_difficulty

log = logging.getLogger(__name__)
MODES = {entry.difficulty: entry.produce_id for entry in modes.MODES.values() if entry.family == modes.NIA}
STAGES = tuple(f'nia-{stage}' for stage in modes.STAGE_ORDER)
FRAME_DIFF = 4.0
UNKNOWN_STOP_S = 15.0
IDLE_GAP_S = 30.0
QUIET_WAIT_S = 3.0
QUIET_TAP_MAX = 6
BUBBLE_TAP = (12, 12)
CHANGE_BUBBLE_TAP = (360, 1030)
BUBBLE_WORDS = ('上昇した', 'を強化しました', 'をカスタマイズしまし', 'を削除しまし',
                'を除去しまし', '獲得しました', 'コピーしまし', 'チェンジしまし')


def new_produce(rt, difficulty, **prep):
    from agent.production.runtime import opening

    return opening.new_produce(rt, 'nia', difficulty=difficulty, **prep)


def set_mode(session, mode):
    session.state.produce = dict(session.state.produce or {}, mode=mode)


class Sampler:
    """补辨营业、考前说明和塔样式的名次条，图像仅交给配置的本局保存接口。"""

    NIA_RECHECK = ('unknown', 'DIALOG', 'commu', 'IDLE', 'INITIAL_CHOICE', 'TOWER_RANKING')

    def __init__(self, classify, out, clock=time.monotonic, *, nia=True, save_frame=None):
        self.classify, self.out, self.clock = classify, Path(out), clock
        self.nia, self.save_frame = nia, save_frame
        self.last_thumb = self.last_page = self._brief_prev = None

    def __call__(self, img):
        from agent.production.vision.classify import UNKNOWN

        hit = self.classify(img)
        previous, self._brief_prev = self._brief_prev, None
        if (hit.name in self.NIA_RECHECK if self.nia else hit.name == 'unknown') and img is not None and img.shape[0] > img.shape[1]:
            hit = self._read_portrait(img, hit, previous)
        if hit.name == 'TOWER_EXAM':
            hit = replace(hit, name='EXAM')
        elif hit.name.startswith('TOWER_'):
            hit = UNKNOWN
        self.save(img, hit)
        return hit

    def _read_portrait(self, img, hit, previous):
        from agent.production.vision import nia
        from agent.production.vision.ocr import screen_texts
        from agent.production.vision.classify import PageHit

        texts = screen_texts(img)
        if self.nia:
            if found := nia.read_nia_page(texts, img):
                return PageHit(found[0], 'nia_ocr', fields=found[1])
        elif (brief := nia.read_briefing(texts, img)) is not None:
            return PageHit('HIF_EXAM_BRIEFING', 'briefing_ocr', fields=brief)
        if hit.name == 'unknown' and (brief := nia.read_briefing_loose(texts, img)) is not None:
            # 跳动中的倍率不能用于实战。只有相邻的两张完整倍率相同才认隐藏了 TAP 的说明页。
            rates = brief.get('multiplier_pct') or {}
            if all(rates.get(k) is not None for k in ('Vo', 'Da', 'Vi')):
                self._brief_prev = dict(rates)
                if previous == rates:
                    return PageHit('HIF_EXAM_BRIEFING', 'briefing_ocr', fields=brief)
        return hit

    def save(self, img, hit, force=False):
        if self.save_frame is None or img is None:
            return
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (90, 160)).astype(np.float32)
        if not force and self.last_page == hit.name and self.last_thumb is not None and np.abs(thumb - self.last_thumb).mean() < FRAME_DIFF:
            return
        self.save_frame(img, hit)
        self.last_page, self.last_thumb = hit.name, thumb


def _connecting(img):
    if img is None or img.shape[:2] != (1280, 720):
        return False
    from agent.production.vision.ui_templates import tpl

    return tpl('Common.TextConnecting').find(img, threshold=0.9) is not None


def _event_art(img):
    """支援事件插画在上下青色区域之间。整屏闪光不满足此条件。"""
    if img is None or img.shape[:2] != (1280, 720):
        return False

    def cyan(band):
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (88, 120, 150), (108, 255, 255))
        return cv2.countNonZero(mask) >= mask.size * 0.6

    return cyan(img[:380]) and cyan(img[900:]) and not cyan(img[520:820])


def _transition_target(img):
    if img is None:
        return None
    from agent.production.vision.quick import bottom_bubble

    if bubble := bottom_bubble(img):
        page, fields = bubble
        text = (fields or {}).get('text') or ''
        if page != 'TRANSITION' or any(word in text for word in BUBBLE_WORDS):
            return CHANGE_BUBBLE_TAP if 'チェンジしまし' in text else BUBBLE_TAP
    return BUBBLE_TAP if _event_art(img) else None


def _save_stop_frame(rt, sampler, frame, hit):
    trace = getattr(getattr(rt, 'session', None), 'trace', None)
    if getattr(trace, 'save', None):
        return trace.save('failure_scene', trace.next_seq(), frame.img)
    return None


@dataclass
class _Transitions:
    sampler: Sampler
    stop_s: float
    last: float | None = None
    since: float | None = None
    page: str | None = None
    quiet_since: float | None = None
    taps: int = 0

    def _blank(self, rt, frame):
        from agent.production.loop.advance import blocked
        from agent.production.vision.pages import dialog_header

        now = rt.clock()
        if self.quiet_since is None:
            self.quiet_since = now
            return None
        if now - self.quiet_since < QUIET_WAIT_S or self.taps >= QUIET_TAP_MAX or frame.img is None:
            return None
        texts = frame.texts
        if blocked([t.text for t in texts]) is not None or dialog_header(frame.img) is not None:
            return None
        if any(1050 <= t.rect.center.y <= 1180 for t in texts):
            return None
        self.quiet_since = now
        self.taps += 1
        return BUBBLE_TAP

    def __call__(self, rt, frame, hit):
        from agent.production.runtime import play

        now = rt.clock()
        acted = getattr(rt, '_acted_at', None)
        if self.last is not None and (now - self.last > IDLE_GAP_S or isinstance(acted, (float, int)) and acted > self.last):
            self.since = self.quiet_since = None
            self.taps = 0
        self.last = now
        if hit.name != 'unknown':
            self.quiet_since, self.taps = None, 0
        img = frame.img
        landscape = img is not None and img.shape[1] > img.shape[0]
        unknown = hit.name == 'unknown' and not landscape
        if unknown and _connecting(img):
            self.since = None
            return False
        if unknown and not play._produce_finished(frame):
            target = _transition_target(img) or self._blank(rt, frame)
            if target:
                from agent.production.produce.ops import dispatch

                dispatch(rt.device.tap, target)
            moved = bool(target)
        else:
            moved = play.advance(rt, frame, hit)
        if moved or landscape:
            self.since = None
            return moved
        now = rt.clock()
        if self.since is None or self.page != hit.name:
            self.since, self.page = now, hit.name
        elif now - self.since >= self.stop_s:
            saved = _save_stop_frame(rt, self.sampler, frame, hit)
            detail = f'，存帧 {saved}' if saved else ''
            raise ResumeBlocked(f'N.I.A {hit.name} 页 {now - self.since:.0f}s 认不出 / 没有处理器{detail}，停下交人')
        return False


def make_advance(sampler, stop_s=UNKNOWN_STOP_S):
    return _Transitions(sampler, stop_s)


_TRIAL = re.compile(r'nia-(mid1|mid2|final)(?:#audition-(\d+))?')


def _trial_steps(directories):
    """仅从本局的考试会话取标签。卡牌、物品等也可包含同名 label 字段。"""
    for directory in directories:
        try:
            for step in steps_of([directory]):
                view = (step.get('observation') or {}).get('page') or {}
                state = step.get('state_after') or step.get('state') or {}
                yield view.get('name'), (state.get('exam_session') or {}).get('label')
        except OSError:
            continue


@dataclass
class _TrialHistory:
    attempts: int = 0
    last: str | None = None
    unfinished: str | None = None

    @classmethod
    def read(cls, directories):
        history = cls()
        page = prior = None
        for next_page, label in _trial_steps(directories):
            if next_page and next_page != page:
                page = next_page
                history.unfinished = None
                if page == 'HIF_EXAM':
                    history.attempts += 1
                    prior = history.last
            if label and (trial := _TRIAL.fullmatch(label)):
                history.last = label
                # 刚进场尚未写入新标签的几帧，仍带着上一场的考试会话。
                if page == 'HIF_EXAM' and prior != label:
                    history.unfinished = label if trial[2] else None
        return history


def _exam_name(stage, number):
    return f'{stage}#audition-{number}' if number is not None else stage


class NiaCore(HifCore):
    """每场保存选档，重试只在重开得到确认后记次数。"""

    nia_stage = nia_audition_number = next_exam_file = None
    _started_trial = _retry_label = _result_tries = _last_result_key = None
    RESULT_NEXT = (382, 1134)
    RESULT_RETRY_TRIES = 2

    def _history(self):
        if getattr(getattr(self, 's', None), 'trace', None) is None:
            return _TrialHistory()
        return _TrialHistory.read(self._prior_trace_dirs())

    def _exam_attempt_from_trace(self):
        return self._history().attempts or None

    def _last_exam_label_from_trace(self):
        return self._history().last

    def _unfinished_exam_label_from_trace(self):
        return self._history().unfinished

    def restore_started_trial(self, pending):
        """恢复已经交回的试镜。选档先于开始写盘，不能单独把上一场替换掉。"""
        from agent.route.cultivation_dispatch import _acknowledged

        if (not _acknowledged(pending) or pending.get('segment') != 'nia'
                or pending.get('page') != 'NIA_AUDITION_SELECT' or pending.get('manual')):
            return
        # 宿主在分发结果前会清掉回执。只取同一局当前段最后的决策，
        # 不从可能写入失败而过期的 next-exam.json 或上一场的考试会话拼接。
        last = None
        try:
            for row in steps_of([self.s.trace.dir]):
                last = row
        except OSError:
            return
        if not last:
            return
        observed = last.get('observation') or {}
        action = (last.get('decision') or {}).get('action') or {}
        produce = (last.get('state') or {}).get('produce') or {}
        if ((observed.get('page') or {}).get('name') != 'NIA_AUDITION_SELECT' or action.get('kind') != 'EventSelect'
                or produce.get('mode') != self.produce_id or produce.get('step') != pending.get('step')):
            return
        fields, args = observed.get('fields') or {}, action.get('args') or {}
        stage, tiers = fields.get('stage'), fields.get('tiers') or []
        index, number = args.get('select'), args.get('audition_number')
        if (stage in modes.STAGE_ORDER and type(index) is int and isinstance(tiers, list) and 0 <= index < len(tiers)
                and type(number) is int and number > 0 and isinstance(tiers[index], dict) and tiers[index].get('number') == number):
            self._started_trial = stage, number

    def _saved_choice(self):
        path = self.next_exam_file
        if path is not None and path.is_file():
            try:
                saved = json.loads(path.read_bytes())
                if isinstance(saved, dict):
                    return saved.get('stage'), saved.get('audition_number')
            except (OSError, ValueError) as error:
                log.warning('NIA 选档无法读取，%s', error)
        return None, None

    def _count(self, value):
        self.exam_count = value

    def _battle_label(self, ctx):
        index = self.exam_count
        self._count(index + 1)
        started, self._started_trial = self._started_trial, None
        self._last_result_key = self._result_tries = None
        if self._retry_label:
            label, self._retry_label = self._retry_label, None
            return label
        stage, number = self.nia_stage, self.nia_audition_number
        self.nia_stage = self.nia_audition_number = None
        if not stage and started:
            stage, number = started
        if not stage:
            # 培育宿主在确认本次尝试结束时清理文件。重进考试和日切期间保持原选档。
            stage, saved_number = self._saved_choice()
            number = number or saved_number
        if not stage and number is None and (ongoing := self._unfinished_exam_label_from_trace()):
            return ongoing
        name = f'nia-{stage}' if stage else STAGES[min(index, len(STAGES) - 1)]
        return _exam_name(name, number)

    def _arm_rerun(self, label):
        if self._retry_label is None:
            self._count(max(0, self.exam_count - 1))
        self._retry_label = label
        self.exam_restarted = True

    def _disarm_rerun(self):
        label, self._retry_label = self._retry_label, None
        if label is not None:
            self._count(self.exam_count + 1)
        self.exam_restarted = False
        return label

    def _result_label(self, *, hit=None):
        if armed := self._disarm_rerun():
            return armed, '上次再挑戦没确认生效时记下的这一场'
        if self._started_trial and self._started_trial[0] in modes.STAGE_ORDER:
            # 手动打完后直接交回名次页，宿主未调用 _battle_label 更新考试会话。
            stage, number = self._started_trial
            label = _exam_name(f'nia-{stage}', number)
            if hit is not None:
                self.s.state.exam_session.label = label  # 留给本次名次的后续记录，覆盖交回前的旧场次。
            return label, '本次已开始的试镜选档'
        session = getattr(getattr(getattr(self, 's', None), 'state', None), 'exam_session', None)
        current = getattr(session, 'label', None)
        if current and _TRIAL.fullmatch(current):
            return current, '本进程上一场考试的标签'
        if prior := self._last_exam_label_from_trace():
            return prior, 'trace 里最后一场考试的标签'
        stage, number = self._saved_choice()
        if stage:
            return _exam_name(f'nia-{stage}', number), f'选档时记下的 {self.next_exam_file.name}'
        # 此前缀由培育结果接口识别，推算场次不计作实分。
        index = min(max(self.exam_count - 1, 0), len(STAGES) - 1)
        return STAGES[index], f'画面读不到场次，按已考 {self.exam_count} 场推（不带档位）'

    def _remember_tier_result(self, label, passed, res=None):
        from agent.production.state import nia_tiers

        trial = _TRIAL.fullmatch(label or '')
        if not trial or trial[2] is None:
            return
        result = res or {}
        try:
            nia_tiers.record(self.produce_id, trial[1], int(trial[2]), passed, score=result.get('score'),
                             rank=result.get('rank'), attempt=self._exam_attempt_from_trace())
        except Exception as error:  # 近期成绩只作反馈，不能因写入失败而重新派发这一页。
            log.warning('NIA 试镜 %s 的档位反馈未写入，%s', label, error)

    def _on_exam_result(self, label, res):
        if res.get('passed') is not None:
            self._remember_tier_result(label, bool(res['passed']), res)

    def _record_rank_result(self, label, img, res):
        score, rank = res.get('score'), res.get('rank')
        failed = bool(res.get('failed'))
        passed = not failed and rank == 1
        key = label, score, rank, failed
        if key != self._last_result_key:
            self._last_result_key = key
            self.rec.log('exam_result', exam=label, image=img, result=dict(res, passed=passed))
            self._remember_tier_result(label, passed, res)
            self.s.observe(scene='HIF_EXAM_RESULT', img=img,
                           fields=dict(my_score=score, rank=rank, passed=passed, retry=res.get('retry')))
        return passed

    def retry_allowed(self):
        return preferences.get('GKH_NIA_RETRY', '1').strip().lower() not in ('0', 'off', 'false')

    def _retry_if_failed(self, label, *, timeout=10.0):
        """回到结果页时用新图判断费用入口。日切盖住确认框不算重开，也不点旧的下一步。"""
        from agent.production.vision import hajime
        from agent.production.vision.hif import is_hif_result
        from agent.production.vision.ocr import screen_texts
        from agent.production.produce.ops import button_text

        deadline = active.clock() + timeout
        while True:
            image = active.device.screenshot()
            if is_hif_result(image):
                return super()._retry_if_failed(label, timeout=timeout)
            result = hajime.exam_rank(image)
            if result is not None:
                break
            if active.clock() >= deadline:
                return False
            active.sleep(.5)
        if self._record_rank_result(label, image, result) or not (result.get('retry') or {}).get('left'):
            return False
        if not self.retry_allowed():
            self.s.note(f'{label} 不合格（{result.get("score")} Pt），已关闭自动再挑戦')
            return False
        texts = screen_texts(image)
        button = next((t for t in texts if t.rect.center.y > 900 and button_text(t.text, '再挑戦')), None)
        if button is None:
            return False
        if self._offer_retry(label, image, button, texts):
            return self._handoff_in_exam
        if fresh := self._handoff_page:
            result, button, texts = fresh.fields, fresh.button, fresh.texts
            if button is None or (result.get('retry') or {}).get('left') == 0:
                return False
        kind = self._click_retry(label, button, texts, require_cost=True)
        if kind is None:
            return False
        if not self._retry_took_effect(label):
            if self._retry_interrupted:
                self._arm_rerun(label)
            return False
        self._arm_rerun(label)
        self.s.note(f'{label} 不合格（{result.get("score")} Pt），使用再挑戦（{kind}）')
        self.rec.log('exam_retry', exam=label, retry_kind=kind)
        return True

    def _tap_result_next(self, rt, fields):
        from agent.production.produce.ops import dispatch

        dispatch(rt.device.tap, fields.get('next') or self.RESULT_NEXT)
        return DONE

    def on_exam_result_page(self, rt, frame, hit):
        fields = hit.fields or {}
        label, basis = self._result_label(hit=hit)
        log.info('NIA 试镜名次页 %s，%s', label, basis)
        if not fields.get('failed') and fields.get('rank') == 1:
            self._record_rank_result(label, frame.img, fields)
            return self._tap_result_next(rt, fields)
        self._retry_interrupted = self._retry_comm_error = False
        self._handoff_page = None
        if self._retry_if_failed(label, timeout=3.0):
            self._result_tries = None
            return DONE
        if self._retry_interrupted or self._retry_comm_error:
            return STAY
        image = frame.img
        if fresh := self._handoff_page:
            self._handoff_page = None
            fields, image = fresh.fields, fresh.image
            if not fields.get('next'):
                return STAY
        reason = self._end_produce_blocked(label, image)
        if reason is None:
            self.s.note(f'{label} 不合格，不再挑戦（关了 / 到上限 / 次数用完），点「次へ」')
            return self._tap_result_next(rt, fields)
        # 同一张失败页的按钮未能生效。还有次数时不能借「次へ」结束培育。
        key = label, fields.get('score'), fields.get('rank')
        prior_key, count = self._result_tries or (None, 0)
        attempts = count + 1 if key == prior_key else 1
        self._result_tries = key, attempts
        return stop(reason) if attempts >= self.RESULT_RETRY_TRIES else STAY
