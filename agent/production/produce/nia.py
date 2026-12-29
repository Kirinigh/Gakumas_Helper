"""GKH 营业、试镜选档及名次页。交互规则依据 Hiro df0d2ae9 produce/nia.py (AGPL-3.0-or-later)。"""

import json
import time
import logging

from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.loop import DONE, STAY

log = logging.getLogger(__name__)
ACT_WAIT_S = 2.5
SETTLE_MAX_S = 8.0
UNDECIDED_STOP_S = 15.0

PLACE = 'NIA_SALES_PLACE'
TOPIC = 'NIA_SALES_EVENT'
AUDITION = 'NIA_AUDITION_SELECT'
RESULT = 'NIA_EXAM_RESULT'


class NiaPages:
    """选项的展开和提交分开识别。提交统一走外层 _tap 的 Maa 回执和手动接管。"""

    def __init__(self, core, persist=None):
        self.core = core
        self.persist = persist
        self.place_choice = self.audition_choice = None
        self._acted = self._undecided = self._settling = None

    def handlers(self):
        return {
            PLACE: self.on_sales_place,
            TOPIC: self.on_sales_event,
            AUDITION: self.on_audition_select,
            RESULT: self.on_exam_result,
            'NIA_AUDITION_BONUS': self.on_audition_bonus,
            'NIA_AUDITION_RESULT': self.on_audition_result,
        }

    @staticmethod
    def _now(rt):
        clock = getattr(rt, 'clock', None)
        return clock() if callable(clock) else time.monotonic()

    def _wait(self, rt, page):
        return bool(self._acted and page == self._acted[0] and self._now(rt) - self._acted[1] < ACT_WAIT_S)

    def _tap(self, rt, page, pos):
        from agent.production.produce.ops import dispatch

        dispatch(rt.device.tap, pos)
        self._acted = page, self._now(rt)

    def _decide(self, rt, page, fields):
        session = self.core.s
        frame = getattr(getattr(rt, 'screen', None), 'frame', None)
        observed = session.observe(scene=page, img=getattr(frame, 'img', None), fields=dict(fields), ready=True)
        if session.state.page.name != page:
            return None
        decision = self.core.deciders.decide(page, session.state)
        session.record(observed, decision=decision)
        action = decision.action
        if action.kind.name != 'WAIT' and (action.args or {}).get('select') is not None:
            self._undecided = None
            return decision
        now = self._now(rt)
        if not self._undecided or self._undecided[0] != page:
            self._undecided = page, now
        elif now - self._undecided[1] >= UNDECIDED_STOP_S:
            raise ResumeBlocked(f'N.I.A {page} 连续 {now - self._undecided[1]:.0f}s 都决策不出（{decision.reason}）')
        return None

    def _selection(self, rt, page, fields, rows):
        decision = self._decide(rt, page, fields)
        args = (decision.action.args or {}) if decision else {}
        index = args.get('select')
        if index is None or not 0 <= int(index) < len(rows):
            return None, args
        return rows[int(index)], args

    def on_sales_place(self, rt, frame, hit):
        if self._wait(rt, PLACE):
            return STAY
        fields = hit.fields or {}
        places = fields.get('places') or []
        if not fields.get('expanded') or self.place_choice is None:
            row, _ = self._selection(rt, PLACE, fields, places)
            if row is None:
                return STAY
            self.place_choice = row['kind']
        # 展开后卡片的高度、中心与列表位置会变，重新从本帧取点。
        place = next((p for p in places if p['kind'] == self.place_choice), None)
        if place is None:
            return STAY
        if fields.get('expanded') and fields.get('selected') == place['index'] and fields.get('start'):
            self._tap(rt, PLACE, fields['start'])
            self.place_choice = None
        else:
            self._tap(rt, PLACE, place['center'])
        return DONE

    def on_sales_event(self, rt, frame, hit):
        if self._wait(rt, TOPIC):
            return STAY
        fields = hit.fields or {}
        row, _ = self._selection(rt, TOPIC, fields, fields.get('choices') or [])
        if row is None:
            return STAY
        self._tap(rt, TOPIC, row['center'])
        return DONE

    def on_audition_select(self, rt, frame, hit):
        if self._wait(rt, AUDITION):
            return STAY
        fields = hit.fields or {}
        if fields.get('settling'):
            now = self._now(rt)
            if self._settling is None:
                self._settling = now
            if now - self._settling < SETTLE_MAX_S:
                return STAY
        else:
            self._settling = None
        tiers = fields.get('tiers') or []
        stage = fields.get('stage')
        if stage and getattr(self.core, 'nia_stage', None) not in (None, stage):
            self.audition_choice = None
        if not fields.get('expanded') or self.audition_choice is None:
            row, args = self._selection(rt, AUDITION, fields, tiers)
            if row is None:
                return STAY
            self.audition_choice = row['vote_need']
            self.core.nia_audition_number = args.get('audition_number') or row.get('number')
            if stage:
                self.core.nia_stage = stage
            self._save_next_exam()
        # 门槛 0 也可用。展开图可能遮掉原横幅，开始按钮和已选门槛仍可核对。
        if fields.get('expanded') and fields.get('chosen_need') == self.audition_choice and fields.get('start'):
            if stage and not getattr(self.core, 'nia_stage', None):
                self.core.nia_stage = stage
                self._save_next_exam()
            self._tap(rt, AUDITION, fields['start'])
            # 只有开始动作及手动接管正常交回才能覆盖上一场。展开横幅还不算开始。
            self.core._started_trial = (getattr(self.core, 'nia_stage', None), self.core.nia_audition_number)
            self.audition_choice = None
            return DONE
        target = next((row for row in tiers if row['vote_need'] == self.audition_choice), None)
        if target is None:
            return STAY
        self._tap(rt, AUDITION, target['center'])
        return DONE

    def _save_next_exam(self, *, choice=None):
        if self.persist is None:
            return
        if choice is None:
            choice = dict(stage=getattr(self.core, 'nia_stage', None),
                          audition_number=getattr(self.core, 'nia_audition_number', None))
        try:
            self.persist.parent.mkdir(parents=True, exist_ok=True)
            pending = self.persist.with_suffix('.tmp')
            pending.write_text(json.dumps(choice), encoding='utf-8')
            pending.replace(self.persist)
        except OSError as error:
            log.warning('未保存 NIA 试镜记录 %s，%s', self.persist, error)

    def _display(self, rt, hit, page, default):
        if self._wait(rt, page):
            return STAY
        self._tap(rt, page, (hit.fields or {}).get('tap') or default)
        return DONE

    def on_audition_bonus(self, rt, frame, hit):
        return self._display(rt, hit, 'NIA_AUDITION_BONUS', (360, 1222))

    def on_audition_result(self, rt, frame, hit):
        return self._display(rt, hit, 'NIA_AUDITION_RESULT', (360, 1147))

    def on_exam_result(self, rt, frame, hit):
        handle = getattr(self.core, 'on_exam_result_page', None)
        if not handle or self._wait(rt, RESULT):
            return STAY
        outcome = handle(rt, frame, hit)
        if outcome is DONE:
            self._acted = RESULT, self._now(rt)
        return outcome
