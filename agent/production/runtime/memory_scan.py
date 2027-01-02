"""Bounded inspection of one final memory using the current Maa runtime only."""

import cv2

from .guard import FRESH_S
from ..loop.errors import ResumeBlocked
from ..vision.memory_panel import Panel, active_tab, scroll_edges
from ..brain.memory_targets import Memory
from ..vision.memory_result import read_page


def same_candidate(page, other):
    return bool(page and other and page.identity == other.identity and page.index == other.index
                and page.remaining == other.remaining)


def _unchanged(a, b, page):
    return cv2.absdiff(a.img[page.top:page.bottom], b.img[page.top:page.bottom]).mean() < 1.5


class _Reader:
    def __init__(self, rt, frame, page):
        self.rt, self.frame, self.page = rt, frame, page

    def _fresh(self, tab):
        """Wait for the same page after scrolling or changing the tab."""
        previous = None
        for _ in range(8):
            self.rt.sleep(.18)
            frame = self.rt.screen.shot()
            page = read_page(frame)
            if page is None or active_tab(frame, page) != tab:
                previous = None
                continue
            if not same_candidate(self.page, page):
                raise ResumeBlocked('回忆结算：检查期间候选或剩余次数已变化。')
            if previous is not None and _unchanged(previous, frame, page):
                self.frame, self.page = frame, page
                return
            previous = frame
        raise ResumeBlocked('回忆结算：未确认当前页签或滑动后的稳定画面。')

    def _tab(self, tab):
        current = active_tab(self.frame, self.page)
        if current is None:
            raise ResumeBlocked('回忆结算：无法区分培育与舞台页签。')
        if current == tab:
            return

        def check(x, y):
            frame = self.rt.screen.frame
            fresh = read_page(frame)
            if (not same_candidate(self.page, fresh) or active_tab(frame, fresh) != current
                    or getattr(fresh, tab) != (x, y)):
                raise ResumeBlocked('回忆结算：页签目标已变化。')

        with self.rt.device.check_plain_taps(check):
            self.rt.device.tap(*getattr(self.page, tab))
        self._fresh(tab)

    def _scroll(self, tab, down):
        before, page = self.frame, self.page
        if self.rt.screen.frame is not before or active_tab(before, page) != tab:
            raise ResumeBlocked('回忆结算：滑动前画面已变化。')
        if self.rt.clock() - before.t > FRESH_S:
            fresh = self.rt.screen.shot()
            check = read_page(fresh)
            if not same_candidate(page, check) or active_tab(fresh, check) != tab or not _unchanged(before, fresh, page):
                raise ResumeBlocked('回忆结算：滑动前画面已变化。')
            self.frame, self.page = before, page = fresh, check
        y1 = page.bottom - 45
        y2 = y1 - min(174, (page.bottom - page.top) // 2)
        if not down:
            y1, y2 = y2, y1
        self.rt.device.swipe(360, y1, 360, y2, duration=.38, hold=.22)
        self._fresh(tab)
        return not _unchanged(before, self.frame, page)

    def panel(self, tab, *, whole):
        self._tab(tab)
        for _ in range(9):
            edges = scroll_edges(self.frame, self.page)
            if edges is None or edges[0]:
                break
            if not self._scroll(tab, False):
                raise ResumeBlocked('回忆结算：无法回到详情顶部。')
        else:
            raise ResumeBlocked('回忆结算：详情顶部未确认。')

        panel = Panel.first(self.frame, self.page)
        if not whole:
            return panel
        # Only read a complete list from its start. A stalled mid-list swipe
        # never proves the last card or the absence of an ability.
        for _ in range(10):
            edges = scroll_edges(self.frame, self.page)
            if edges and edges[1]:
                panel.complete = True
                break
            if not self._scroll(tab, True):
                if edges is None and scroll_edges(self.frame, self.page) is None:
                    # Short lists without a scroll bar must have room below
                    # the last row and still show the same end after a swipe.
                    tail = self.frame.img[self.page.bottom - 32:self.page.bottom, 45:675]
                    panel.complete = bool((tail.min(axis=2) < 190).mean() < .005)
                break
            if not panel.append(self.frame, self.page):
                break
        return panel


def inspect_memory(rt, frame, page, book, plan):
    """Use only evidence from this candidate, never the formation inventory."""
    reader = _Reader(rt, frame, page)
    inherited = timing = special = ordinary = stage = pitems = None
    if any(plan.requested(group) for group in ('inherited', 'ordinary', 'hif')):
        produce = reader.panel('produce', whole=plan.requested('ordinary'))
        if plan.requested('inherited'):
            inherited, timing = produce.inherited(book)
        if plan.requested('hif'):
            special = produce.special(book)
            if special is None and not plan.requested('ordinary'):
                special = reader.panel('produce', whole=True).special(book)
        if plan.requested('ordinary'):
            ordinary = produce.abilities(book)
    stats = custom = None
    variants = []
    if plan.requested('stage') or plan.requested('pitems') or plan.requested('stats'):
        panel = reader.panel('stage', whole=True)
        if plan.requested('stage'):
            if plan.requested('stage_custom'):
                from .arena_detail import read_customizations

                locations = []
                stage = panel.cards(book, locations=locations)
                if stage:
                    custom = read_customizations(reader, panel, stage, locations, plan, book)
            else:
                stage = panel.cards(book)
        if plan.requested('pitems'):
            pitems = panel.pitems(book, unresolved=variants)
        if plan.requested('stats'):
            stats = panel.stats()
    return Memory(inherited, ordinary, special, stage, timing, pitems, custom, stats, tuple(variants))
