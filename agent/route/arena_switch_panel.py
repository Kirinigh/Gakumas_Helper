"""Operate the regular Switch panel through the bound Hiro runtime only."""

from contextlib import nullcontext

from agent.production.vision import skill_switch as view
from agent.production.runtime import nav, opening
from agent.production.loop.errors import ResumeBlocked
from agent.production.produce.ops import dispatch
from agent.production.brain.arena_switch import BY_CARD
from agent.production.brain.memory_targets import compact


def blocked(reason):
    raise ResumeBlocked('竞技场练卡 · Switch：' + reason)


def _tap(rt, locate, reason):
    """GuardedDevice may refresh the screen during its pre-dispatch check."""
    point = locate(rt.screen.shot())
    if not point:
        blocked(reason)

    def verify(x, y):
        actual = locate(rt.screen.frame)
        if not actual or max(abs(x-actual[0]), abs(y-actual[1])) > 4:
            blocked(reason)

    guard = getattr(rt.device, 'check_plain_taps', None)
    with guard(verify) if guard else nullcontext():
        dispatch(rt.device.tap, point)
    rt.sleep(.44)


def _entry(frame):
    if frame.has_dialog:
        return None
    scenario = view.scenario_button(frame)
    if scenario and opening.at_produce_scenario(frame):
        return 'scenario', scenario
    if point := view.idol_button(frame):
        return 'item', point
    labels = [(compact(t.text), tuple(t.rect.center)) for t in frame.texts if t.conf >= .8]
    panels = [p for text, p in labels if 'プロデュース編成' in text and 'スキルカード' in text
              and 75 < p[0] < 420 and 757 <= p[1] <= 894]
    if len(panels) == 1 and not any('スキルカードスキン' in t or 'スイッチ' in t for t, _ in labels):
        return 'panel', panels[0]
    if nav.at_home(frame):
        tabs = [p for text, p in labels if text == 'アイドル' and 145 < p[0] < 305 and p[1] > 1060]
        if len(tabs) == 1:
            return 'idol', tabs[0]


class SwitchBoard:
    """Scan across overlapping rows, edit once per changed pair and reopen for proof."""

    def __init__(self, rt, names, level):
        self.rt, self.level = rt, level
        self.index = {names[cid]: cid for cid in BY_CARD if cid in names}
        self.origin = None

    def _open(self):
        used = set()
        for _ in range(16):
            frame = self.rt.screen.shot()
            if view.save_button(frame):
                if not used.intersection({'scenario', 'item'}):
                    blocked('切换页已打开，无法确认是否有未保存的手动改动。')
                self.origin = 'scenario' if 'scenario' in used else 'item'
                return
            entry = _entry(frame)
            if not entry or entry[0] in used:
                self.rt.sleep(.32)
                continue
            kind = entry[0]
            if kind == 'scenario' and used or used & {'scenario', 'item'}:
                blocked('进入切换页的画面已变化。')

            def target(current):
                hit = _entry(current)
                return hit[1] if hit and hit[0] == kind else None

            _tap(self.rt, target, '未能复核技能卡切换入口。')
            used.add(kind)
        blocked('没有确认切换入口或保存按钮。')

    def _page(self, frame):
        page = view.read_panel(frame, self.index)
        if not page:
            blocked('切换页不可辨认。')
        return page

    def _choose(self, tile, desired):
        def target(frame):
            page = self._page(frame)
            current = next((t for t in page.tiles if t.pair == tile.pair), None)
            if current == tile and not tile.locked and tile.pair.level <= self.level:
                return current.point(desired)

        _tap(self.rt, target, '切换前卡名、位置或解锁状态已变化。')
        for _ in range(5):
            page = self._page(self.rt.screen.shot())
            match = next((t for t in page.tiles if t.pair == tile.pair), None)
            if match and match.current == desired and not match.locked:
                return page
            self.rt.sleep(.3)
        blocked('未确认单组选中状态，不再补点。')

    def _walk(self, keys, *, edit=None, before=None):
        found = {}
        page = self._page(self.rt.screen.shot())
        # A panel can reopen at the previous scroll offset or with a different sort.
        direction = -1 if page.thumb is not None and page.thumb > 625 else 1
        turned = False
        for _ in range(44):
            for tile in page.tiles:
                key = tile.pair.left
                if key not in keys:
                    continue
                if tile.locked or tile.pair.level > self.level:
                    blocked(f'PLv {self.level} 与画面中的解锁状态不符。')
                if key in found:
                    if found[key] != tile.current:
                        blocked('滚动前后同组的选中状态不同。')
                    continue
                if edit and key in edit:
                    if before[key] != tile.current:
                        blocked('编辑期间选中卡发生变化。')
                    page = self._choose(tile, edit[key])
                    found[key] = edit[key]
                else:
                    found[key] = tile.current
            if keys == found.keys():
                return found
            fresh = self._page(self.rt.screen.shot())
            if fresh.tiles != page.tiles or fresh.thumb != page.thumb:
                blocked('滚动列表未稳定。')
            start, end = (833, 518) if direction > 0 else (484, 799)
            self.rt.device.swipe(355, start, 355, end, duration=.68, hold=.32)
            self.rt.sleep(.4)
            other = self._page(self.rt.screen.shot())
            if page.thumb == other.thumb and page.tiles == other.tiles:
                if turned:
                    break
                direction *= -1
                turned = True
            page = other
        blocked(f'切换列表未读全（{len(found)}/{len(keys)}），请检查筛选或锁定状态。')

    def read(self, keys):
        if not keys:
            return {}
        self._open()
        return self._walk(set(keys))

    def leave(self):
        # Only the observed toolbar can return from a clean, read-only panel.
        frame = self.rt.screen.shot()
        if not view.save_button(frame) or nav.home_button(frame) is None:
            blocked('未确认可从切换页返回首页。')
        nav.goto_home(self.rt)
        if not nav.at_home(self.rt.screen.shot()):
            blocked('未能确认已回到首页。')

    def _save(self):
        _tap(self.rt, view.save_button, '未确认「保存する」。')
        # The observed action returns directly to the previous page. Never
        # manufacture that transition by dismissing a dialog or going home.
        for _ in range(15):
            frame = self.rt.screen.shot()
            if frame.has_dialog:
                blocked('保存后出现额外弹窗，未确认或重发。')
            if not view.save_button(frame) and (entry := _entry(frame)):
                if entry[0] == self.origin or self.origin == 'item' and entry[0] == 'panel':
                    return
                blocked('保存后返回的页面与本次入口不一致，未继续。')
            self.rt.sleep(.35)
        blocked('保存后没有确认返回上一页，未再次提交。')

    def apply(self, before, desired):
        """The caller persisted both snapshots before invoking this method."""
        if desired.keys() != before.keys() or not before:
            blocked('没有齐全的切换前后记录。')
        edit = {key: cid for key, cid in desired.items() if before[key] != cid}
        if edit:
            if self._walk(set(before), edit=edit, before=before) != desired:
                blocked('选中结果与计划不一致，未保存。')
            self._save()
            if self.read(desired) != desired:
                blocked('重新打开后未确认保存结果，不重发。')
        self.leave()
