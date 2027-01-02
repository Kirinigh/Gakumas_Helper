"""同次培育的恢复。只从上一个完整状态打底，沿用会话中的新读数和模式。

记录字段和接续阈值对照 matto49/hiro-gakumas-hero df0d2ae9 的 produce/hif.py
（AGPL-3.0-or-later，原文件的 KAA 培育部分为 GPL-3.0）。
"""

import re
from pathlib import Path
from dataclasses import replace, dataclass

from ..loop import ledger
from ..contracts import Source
from ..runtime.segments import prior_trace_dirs


@dataclass
class _History:
    state: dict | None = None
    seq: int = 0
    prior_step: int | None = None
    qualifier: int = 0
    last_label: str = ''
    last_page: str = ''

    def observe(self, row, *, prior):
        # 状态可能已跨页。只有动作前的考试标签与这帧的画面成对。
        before = row.get('state') or {}
        after = row.get('state_after') or before
        if produce := after.get('produce'):
            self.state, self.seq = after, row.get('seq') or 0
            if prior and isinstance(produce.get('step'), int):
                self.prior_step = produce['step']
        label = (before.get('exam_session') or {}).get('label')
        if label:
            self.last_label = label
            if match := re.fullmatch(r'qualify-(\d)', label):
                self.qualifier = max(self.qualifier, int(match[1]))
        page = (row.get('observation') or {}).get('page') or {}
        self.last_page = page.get('name') or self.last_page

    @property
    def completed(self):
        pending = self.last_page == 'HIF_EXAM' and self.last_label == f'qualify-{self.qualifier}'
        return max(0, self.qualifier - int(pending))

    def merge(self, session):
        if self.state is None:
            return
        saved = self.state['produce']
        current = session.state
        actual = {k: v for k, v in (current.produce or {}).items() if v is not None}
        # 旧段有独立的帧号。不能把此前的 P 点当成刚从当前货架读出的价格依据。
        inferred = {f'produce.{key}': Source('infer', -1) for key in saved}
        mode = self.state.get('mode', current.mode) if current.mode == 'unknown' else current.mode
        session.state = replace(current, mode=mode, produce=saved | actual, sources=inferred | current.sources)
        session.note(f"续跑：用之前 trace 的最后状态打底（seq {self.seq}：P {saved.get('produce_point')}、"
                     f"体力 {saved.get('stamina')}/{saved.get('max_stamina')}），画面读到就覆盖")


def _starting_cards():
    from .. import preferences

    # The Maa route has its own run ledger. A former launcher's environment is
    # not evidence that these cards were actually carried into this run.
    if preferences.active():
        return ()
    from ..formation_env import MEMORY_CARDS

    return MEMORY_CARDS


class ProduceHistory:
    RESUME_STEP_SLACK = 1
    RESUME_LOW_READS = 2

    @property
    def exam_count(self):
        return self.s.exam_count

    @exam_count.setter
    def exam_count(self, value):
        self.s.exam_count = value

    @property
    def lesson_count(self):
        return self.s.lesson_count

    @lesson_count.setter
    def lesson_count(self, value):
        self.s.lesson_count = value

    def _prior_trace_dirs(self):
        current = Path(self.s.trace.dir)
        broken = getattr(self.s, 'resume_broken', False)
        return [path for path in prior_trace_dirs(current) if not broken or path == current]

    def _restore_run(self):
        from ..state.finals_context import CONTEXT_FILE, load_context

        starting = _starting_cards()
        history = _History()
        dirs = self._prior_trace_dirs()
        for path in dirs:
            if (path / CONTEXT_FILE).is_file():
                load_context(path)
            prior = path != Path(self.s.trace.dir)
            for row in ledger.steps_of([path]):
                history.observe(row, prior=prior)
        history.merge(self.s)
        self._seed_idol_item()
        owned = set(ledger.owned_cards(ledger.steps_of(dirs), starting))
        self.deciders.picked_musts.update(owned, starting)
        self.deciders.farm_picked = ledger.picked_cards(ledger.steps_of(dirs))
        seeded = 0
        if self.scenario == 'qualify' and not self.exam_count:
            self.exam_count = seeded = history.completed
        # 会话在首次读到日程前重建宿主时，场数已包含旧段的基数。
        # 只接续尚未核实的基数，不能在判错局时把本段新增的场数清掉。
        watchers = self.s.listeners
        for watcher in tuple(watchers):
            if getattr(watcher, '__name__', None) == '_resume_watch':
                previous = getattr(watcher, '__self__', None)
                if getattr(previous, 's', None) is self.s and not seeded:
                    seeded = previous._restored_exams
                watchers.remove(watcher)
        self._resume_ref_step = history.prior_step
        if history.prior_step is not None:
            self._restored_cards, self._restored_exams = owned - set(starting), seeded
            self._resume_seen_seq, self._resume_low_reads = None, 0
            watchers.append(self._resume_watch)

    def _seed_idol_item(self):
        idol = getattr(self.profile, 'idol_id', None)
        state = self.s.state
        if not idol or (state.produce or {}).get('items'):
            return
        from ..state.modes import master

        try:
            item = master().one('IdolCard', idol).get('beforeProduceItemId')
        except (LookupError, AttributeError, ValueError, OSError, RuntimeError):
            return
        if item:
            state.produce = {**(state.produce or {}), 'items': [item]}
            state.sources['produce.items'] = Source('infer', 0)

    def _resume_watch(self, state):
        step = (state.produce or {}).get('step')
        source = state.sources.get('produce.step')
        if not isinstance(step, int) or not source or source.origin == 'infer' or self._resume_seen_seq == source.seq:
            return
        self._resume_seen_seq = source.seq
        advanced = step >= self._resume_ref_step - self.RESUME_STEP_SLACK
        if not advanced:
            self._resume_low_reads += 1
            if self._resume_low_reads < self.RESUME_LOW_READS:
                return
        self.s.listeners.remove(self._resume_watch)
        if not advanced:
            self._drop_resume_restore(step, self._resume_ref_step)

    def _drop_resume_restore(self, step, ref):
        from ..state.finals_context import CONTEXT, CONTEXT_FILE, load_context

        self.s.resume_broken = True
        paths = self._prior_trace_dirs()
        self.deciders.picked_musts.difference_update(self._restored_cards)
        self.deciders.picked_musts.update(ledger.owned_cards(ledger.steps_of(paths), _starting_cards()))
        self.deciders.farm_picked = ledger.picked_cards(ledger.steps_of(paths))
        CONTEXT.clear()
        for path in paths:
            if (path / CONTEXT_FILE).is_file():
                load_context(path)
        if self._restored_exams:
            self.exam_count = max(0, self.exam_count - self._restored_exams)
        state = self.s.state
        stale = {key for key, value in state.sources.items() if key.startswith('produce.') and key != 'produce.mode'
                 and value.origin == 'infer' and value.seq == -1}
        if stale:
            self.s.state = replace(state,
                                   produce={k: v for k, v in (state.produce or {}).items() if f'produce.{k}' not in stale},
                                   sources={k: v for k, v in state.sources.items() if k not in stale})
        self._seed_idol_item()
        self.s.note(f'续打接上的是上一局的记录（上一段停在第 {ref} 周），和当前局面（第 {step} 周）对不上，'
                    '已撤回旧段的牌组、场次和本战上下文')

    def _retries_so_far(self, label):
        # 未使记录落盘的本场重试也应占用预算。早期本战记录只有“本战”二字。
        used = sum('使用再挑戦' in line and label in line for line in self.s.notes)
        return used + sum('使用再挑戦' in note and (label in note or '本战' in note)
                          for row in ledger.steps_of(self._prior_trace_dirs()) for note in row.get('notes') or ())

    def _deck_size(self):
        return len((self.s.state.produce or {}).get('deck') or ()) or None
