"""Synthetic Maa view changes run through the production tab and scroll reader."""

from types import SimpleNamespace as Obj

import numpy as np
import pytest
from test_memory_result import STATS, ABILITY, icon, word, catalog, generated, stage_frames

from agent.production.runtime import guard
from agent.production.vision.ocr import Box
from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.memory_scan import inspect_memory
from agent.production.brain.memory_targets import parse_plan
from agent.production.vision.memory_result import read_page


def screens():
    stage_a, stage_b, page, names = stage_frames()
    first, second = generated(), generated()
    start = 154
    height = page.bottom - page.top
    strip = np.full((height + start, 720, 3), 248, np.uint8)
    strip[:height] = first.img[page.top:page.bottom]
    words = [word('アビリティ', 105, 380)]
    for i, text in enumerate(STATS):
        y = 455 + 96*i
        icon(strip, 84, y - 31, 62, False)
        words.append(word(text, 296, y, 215))
    for f, offset in [(first, 0), (second, start)]:
        f.img[page.top:page.bottom] = strip[offset:offset+height]
        translated = []
        for old in f.texts:
            rect = old.rect
            if not page.top <= rect.center.y < page.bottom:
                translated.append(old)
            elif rect.center.y >= offset + page.top:
                translated.append(old._replace(rect=Box(rect.x1, rect.y1-offset, rect.x2, rect.y2-offset)))
        for row in words:
            rect = row.rect
            if offset < rect.center.y < offset + height:
                shift = page.top - offset
                translated.append(row._replace(rect=Box(rect.x1, rect.y1+shift, rect.x2, rect.y2+shift)))
        f.texts = translated
    for a, b in ((first, second), (stage_a, stage_b)):
        a.img[page.top+8:page.top+225, 709:714] = 141
        b.img[page.bottom-225:page.bottom-7, 709:714] = 141
    return dict(produce=(first, second), stage=(stage_a, stage_b)), names


class Views:
    name = 'local'

    def __init__(self, monkeypatch, tab='produce', offset=0):
        monkeypatch.setattr(guard, 'word_at', lambda *_: None)
        self.pages, self.names = screens()
        self.tab, self.offset, self.actions = tab, offset, []
        self.now = 1.
        self.frame = self.shot()
        self.device = guard.GuardedDevice(self, self)
        self.screen = self

    def sleep(self, seconds):
        self.now += seconds

    def clock(self):
        return self.now

    def shot(self):
        self.frame = self.pages[self.tab][self.offset]
        self.frame.t = self.now
        return self.frame

    def swipe(self, x1, y1, x2, y2, duration, hold):
        page = read_page(self.frame)
        assert page.top < min(y1, y2) < max(y1, y2) < page.bottom
        assert x1 == x2 == 360 and duration > 0 and hold > 0
        self.offset = int(y1 > y2)
        self.actions.append((self.tab, self.offset))

    def tap(self, x, y):
        assert (x, y) in ((225, 620), (494, 620))
        self.tab, self.offset = ('stage' if x == 494 else 'produce'), 0
        self.actions.append((self.tab, 'switch'))

    def inspect(self, **options):
        book = catalog()
        plan = parse_plan(dict(mode='all', **options), book, hif=True)
        memory = inspect_memory(self, self.frame, read_page(self.frame), book, plan)
        return Obj(memory=memory, result=plan.evaluate(memory))


def test_all_four_fields_and_stitched_duplicates_in_one_inspection(monkeypatch):
    rt = Views(monkeypatch)
    read = rt.inspect(inherited='軌道修正+', hif='アドリブ', ordinary=';'.join(STATS), stage='アドリブ×4;軌道修正+×2')
    assert read.result['hits'] == 6 and read.result['satisfied']
    assert read.memory.ordinary == STATS and read.memory.hif == ABILITY
    assert read.memory.stage == tuple(rt.names) and read.memory.timing == '開始時に獲得'
    assert rt.actions == [('produce', 1), ('stage', 'switch'), ('stage', 1)]
    repeat = rt.inspect(stage='アドリブ×3', quantity='minimum')
    assert repeat.result['satisfied'] and rt.actions[-2:] == [('stage', 0), ('stage', 1)]


def test_no_scroll_for_visible_goals_and_no_implicit_missing_count(monkeypatch):
    rt = Views(monkeypatch)
    assert rt.inspect(inherited='軌道修正+').result['satisfied']
    assert not rt.actions
    rt.pages['stage'][1].img[654:800, 32:680] = 254  # Cannot establish the seam.
    assert rt.inspect(stage='アドリブ×1').result['satisfied'] is None


def test_stall_wrong_tab_and_switched_result_prevent_a_known_miss(monkeypatch):
    rt = Views(monkeypatch, 'stage')
    rt.swipe = lambda *args, **kwargs: None
    assert rt.inspect(stage='アドリブ×4').result['satisfied'] is None
    rt = Views(monkeypatch)
    rt.tap = lambda *_: None
    with pytest.raises(ResumeBlocked, match='页签'):
        rt.inspect(stage='アドリブ×4')
    rt = Views(monkeypatch)
    frame = rt.pages['produce'][1]
    frame.texts[1] = word('別人', 175, 535)
    with pytest.raises(ResumeBlocked, match='候选'):
        rt.inspect(ordinary=STATS[0])


def test_fresh_swipe_rejects_a_page_change(monkeypatch):
    rt = Views(monkeypatch)
    rt.sleep(2.)
    rt.tab = 'stage'
    with pytest.raises(ResumeBlocked, match='滑动前'):
        rt.inspect(ordinary=STATS[0])
    assert not rt.actions
