"""Maa trial result and page dispatch for 初 and NIA.

The shared game rules live in production.runtime.hajime and nia_sample.
These handlers own only same-segment observation, audition selection and receipts.
"""

import json
import logging
from types import SimpleNamespace

from agent.production import contracts
from agent.production.state import modes
from agent.production.runtime import loop, hajime
from agent.production.runtime import nia_sample as nia
from agent.production.produce.nia import NiaPages as TrialPages


class HajimeTrial(hajime.HajimeCore):
    exam_labels = ('hajime-mid1', hajime.FINAL_LABEL)

    def configure_pages(self, sampler):
        from agent.production.runtime import play

        self.original_classify = self.rt.classify
        self.rt.handlers['HAJIME_EXAM_RESULT'] = TrialPages(self).on_exam_result
        self.rt.classify = sampler(self.classify_hajime)
        return play.advance

    def on_practice_entered(self, ctx=None):
        from .cultivation_dispatch import play_lesson

        return play_lesson(self, self.rt, self.battle, self.produce_id)

    def _battle_label(self, context):
        label = self.checkpoint_label()
        if not label or label.startswith('hajime-lesson-'):
            return super()._battle_label(context)
        if label == hajime.FINAL_LABEL:
            # The native final supersedes the previous action-page header.
            self.last_exam_next = 'final'
            self.exam_count = 1
        super()._battle_label(context)
        return label

    def last_trial_label(self):
        label = self.s.state.exam_session.label
        if label is not None:
            return label if label in self.exam_labels else None
        for directory in reversed(self._prior_trace_dirs()):
            try:
                with (directory / 'steps.jsonl').open(encoding='utf-8') as steps:
                    last = None
                    for line in steps:
                        if line.strip():
                            last = line
                step = json.loads(last) if last is not None else None
            except (OSError, ValueError):
                return None
            if step is not None:
                page = (step.get('observation') or {}).get('page') or {}
                state = step.get('state_after') or step.get('state') or {}
                label = (state.get('exam_session') or {}).get('label')
                if page.get('name') in ('EXAM', 'HIF_EXAM', 'HIF_EXAM_RESULT', 'HAJIME_EXAM_RESULT'):
                    return label if label in self.exam_labels else None
                return None
        return None

    def classify_hajime(self, image):
        from agent.production.vision import nia as nia_vision
        from agent.production.vision.ocr import screen_texts
        from agent.production.vision.classify import PageHit

        hit = self.original_classify(image)
        if hit.name not in ('TOWER_RANKING', 'HIF_EXAM_RESULT'):
            return hit
        checkpoint = getattr(self.s.trace, 'native_position', None)
        if checkpoint is not None and checkpoint.is_file():
            return hit  # Existing exam recovery owns the checkpoint and its result.
        label = self.last_trial_label()
        if label is not None and (result := nia_vision.read_exam_result(screen_texts(image), image)) is not None:
            return PageHit('HAJIME_EXAM_RESULT', 'hajime_ocr', fields={**result, 'exam_label': label})
        return hit

    def on_exam_result_page(self, runtime, frame, hit):
        from agent.production.vision import hajime as hv

        result = hit.fields
        label = result['exam_label']
        pass_rank = modes.mode(self.produce_id).pass_rank
        need = hajime.need_rank(label, pass_rank, getattr(self, 'final_rank', None))
        rank, score = result.get('rank'), result.get('score')
        key = (label, rank, score)
        if key != self.recorded_trial_result and (type(score) is int and score >= 0 or result.get('failed')):
            self.log(dict(event='cultivation_exam_result', produce=self.produce_id, idol=self.idol_id, label=label,
                     rank=rank, score=score, failed=not hv.result_passed(result, pass_rank),
                     algorithm=None, result_source='hiro-result-page'))
            self.recorded_trial_result = key
        if not hv.result_passed(result, need):
            self._retry_interrupted = self._retry_comm_error = False
            self.exam_count = self.exam_labels.index(label) + 1
            if self._retry_if_failed(label):
                self.last_exam_next = label.removeprefix('hajime-')
                return loop.DONE
            if self._retry_interrupted or self._retry_comm_error:
                return loop.STAY
            if why := self._end_produce_blocked(label, frame.img):
                self._stop('HAJIME_EXAM_RESULT', why)
        runtime.device.tap(*result['next'])
        return loop.DONE


class NiaTrial(nia.NiaCore):
    def configure_pages(self, sampler):
        self.rt.classify = sampler(self.rt.classify)
        self.next_exam_file = self.s.trace.dir / 'next-exam.json'
        self.restore_started_trial(self.route_receipts.pending if self.route_receipts else None)
        self.nia_pages = NiaPages(self, persist=self.next_exam_file)
        self.rt.handlers.update(self.nia_pages.handlers())
        self._advance = nia.make_advance(self.rt.classify)
        return self.advance_nia

    def advance_nia(self, runtime, frame, hit):
        if (self.fallback and hit.name == 'unknown' and not nia._connecting(frame.img)
                and self.fallback(runtime, frame, hit)):
            return True
        return self._advance(runtime, frame, hit)

    def _battle_label(self, context):
        label = self.checkpoint_label()
        selected = super()._battle_label(context)
        if not (label and label.startswith('nia-')):
            label = selected
        stage, _, tier = label.partition('#audition-')
        if stage in nia.STAGES:
            self.exam_count = nia.STAGES.index(stage) + 1
            # A confirmed retry skips selection. Keep the actual tier for the new attempt.
            self.nia_pages._save_next_exam(choice=dict(stage=stage.removeprefix('nia-'),
                                                       audition_number=int(tier) if tier else None))
        return label

    def finish_nia_attempt(self):
        try:
            self.next_exam_file.unlink(missing_ok=True)
        except OSError as error:
            logging.getLogger(__name__).warning('NIA 选档记录清理失败：%s', error)

    def _result_label(self, *, hit=None):
        label, basis = super()._result_label(hit=hit)
        if hit is not None:
            fields = hit.fields or {}
            rank, score = fields.get('rank'), fields.get('score')
            key = (label, rank, score)
            # A fallback from the exam count alone cannot bind a visible score.
            if (type(score) is int and score >= 0 and key != self.recorded_trial_result
                    and not basis.startswith('画面读不到场次')):
                self.log(dict(event='cultivation_exam_result', produce=self.produce_id,
                         idol=self.idol_id, label=label,
                         rank=rank, score=score, failed=bool(fields.get('failed')) or rank != 1,
                         algorithm=None, result_source='hiro-result-page', label_basis=basis))
                self.recorded_trial_result = key
        return label, basis


class NiaPages(TrialPages):
    def __init__(self, core, persist):
        super().__init__(core, persist=persist)
        self.auditions = core.nia_auditions

    def on_sales_place(self, runtime, frame, hit):
        self.sales_fields = hit.fields or {}
        return super().on_sales_place(runtime, frame, hit)

    def on_audition_select(self, runtime, frame, hit):
        fields = hit.fields or {}
        if self.auditions is not None:
            stage = self.auditions.stage(frame, fields)
            if self.auditions.manual and not stage:
                return loop.STAY
            if stage and self.core.nia_stage and self.core.nia_stage != stage:
                self.audition_choice = None
            fields = dict(fields, stage=stage)
            hit = SimpleNamespace(fields=fields)
        self.audition_fields = fields
        return super().on_audition_select(runtime, frame, hit)

    def _decide(self, runtime, page, fields):
        if page != 'NIA_AUDITION_SELECT' or not self.auditions or not self.auditions.level:
            return super()._decide(runtime, page, fields)
        frame = runtime.screen.frame
        observation = self.core.s.observe(scene=page, img=frame.img, fields=dict(fields), ready=True)
        if self.core.s.state.page.name != page:
            return None
        votes = fields.get('votes')
        if votes is None:
            votes = (self.core.s.state.produce or {}).get('votes')
        target = self.auditions.lower(frame, fields, votes)
        if target is None:
            return None
        action = contracts.Action(contracts.ActionKind.EVENT_SELECT,
                                  dict(select=target['index'], audition_number=target['number']))
        decision = contracts.Decision(action, f"试镜降低 {self.auditions.level} 档，选择第 {target['number']} 档",
                                      'rule', .7, decider='audition_select')
        self.core.s.record(observation, decision=decision)
        return decision

    def _tap(self, runtime, page, pos):
        tap = super()._tap
        audition = page == 'NIA_AUDITION_SELECT'
        fields = self.audition_fields if audition else getattr(self, 'sales_fields', {})
        start = (fields or {}).get('start')
        starting = start and tuple(pos) == tuple(start) and page in ('NIA_SALES_PLACE', 'NIA_AUDITION_SELECT')
        manual = (self.core.nia_stage if starting and audition and self.auditions
                  and self.core.nia_stage in self.auditions.manual else None)
        if self.core.route_receipts and (page == 'NIA_SALES_EVENT' or starting):
            self.core.route_receipts.submit(self.core.s, page, lambda: tap(runtime, page, pos), point=pos, manual=manual)
        else:
            tap(runtime, page, pos)
        if manual:
            self.auditions.pause(runtime, manual)
            if self.core.route_receipts:
                del self.core.route_receipts.pending['manual']
                self.core.route_receipts.persist()
