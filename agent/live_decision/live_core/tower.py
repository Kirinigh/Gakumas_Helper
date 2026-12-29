"""Ordinary Idol Road progress. The Maa task owns the actual input and saved receipts."""

from __future__ import annotations

import re
from dataclasses import field, dataclass

from .choices import control_hits, prompt_label

MAX_TRIES = 3
ENTRY_WAIT_S = 5.
RESULT_REDO_S = 10.
RETRY_COST_WORDS = ('ジュエル', 'アイテム', 'チケット', '回数')
SAMPLE_WARNING = '進行中のデータは破棄'


def retry_cost_word(text):
    """Only inspect other payment language on the actual retry, not every exam overlay."""
    text = re.sub(r'(購入|課金)は?不要|有[料償]ではありません', '', prompt_label(text))
    return next((word for word in (*RETRY_COST_WORDS, '課金', '有償', '購入', '有料') if word in text), None)


def sample_retry_label(rows, *, rebuild):
    """Read the requested option and active-exam warning from the same sheet."""
    records = [(prompt_label(row.text), row.box) for row in rows]
    text = ''.join(label for label, _ in records)
    if (not ('再挑戦確認' in text or 'ステージを再挑戦' in text) or SAMPLE_WARNING not in text
            or retry_cost_word(text) or 'リタイア' in text or '破棄' in text.replace(SAMPLE_WARNING, '')):
        return None
    name = '編成して再挑戦' if rebuild else '同じ編成で再挑戦'
    labels = control_hits(box for label, box in records if label.strip('○●◯◎') == name)
    if len(labels) != 1:
        return None
    box, = labels.values()
    x, y, width, height = box
    left, right = (0, 360) if rebuild else (360, 720)
    if left <= x < (187 if rebuild else 505) < x + width <= right and 980 <= y + height // 2 <= 1090:
        return box
    return None


def is_result_overlay(text):
    """The ranking or star page can still be readable behind either modal."""
    label = ''.join(text.split()).upper()
    return any(word in label for word in ('再挑戦確認', 'ステージを再挑戦', 'ランキングPT更新', '合計プロデューサーランキング'))


@dataclass
class FloorScroll:
    """Calibrate the carousel from the floor actually visible after each gesture."""

    pixels_per_floor: float = 170.
    max_moves = 30
    settle_s = 1.5

    def gesture(self, current, target):
        # Drag along the tower column and keep both ends off the challenge button.
        distance = int(min(520, max(80, abs(target - current) * self.pixels_per_floor)))
        start, end = (380, 380 + distance) if target > current else (900, 900 - distance)
        return 470, start, 470, end

    def observed(self, gesture, before, after):
        moved = abs(before - after)
        distance = abs(gesture[3] - gesture[1])
        measured = (self.pixels_per_floor + distance / moved) / 2 if moved else self.pixels_per_floor * 1.6
        self.pixels_per_floor = min(420., max(80., measured))


@dataclass
class TowerRun:
    """Track only one challenge series. A fresh challenge has its own retry budget."""

    tower_id: str
    max_layer: int | None = None
    tries: dict[int | None, int] = field(default_factory=dict)
    best: dict[int | None, int] = field(default_factory=dict)
    cleared: set[int | None] = field(default_factory=set)
    gave_up_three: list[int] = field(default_factory=list)
    prefer_current: bool = False

    def pick_layer(self, layers):
        # A higher locked node limits the visible frontier. Never infer that
        # some other floor is unlocked from its number alone.
        candidate = None
        for row in sorted(layers, key=lambda item: item['layer']):
            layer = row['layer']
            if not row.get('unlocked', True) or self.max_layer is not None and layer > self.max_layer:
                break
            if (row.get('stars') or 0) < 3 and layer not in self.gave_up_three:
                candidate = layer
        return candidate

    def frontier_target(self, inspected, target_stars):
        """Explore up to a confirmed lock or the displayed tower limit, then return to the best floor."""
        bounds = [floor.number - 1 for floor in inspected.values() if floor.challenge is None]
        if self.max_layer is not None:
            bounds.append(self.max_layer)
        totals = {floor.total_layers for floor in inspected.values() if floor.total_layers is not None}
        if len(totals) == 1 and max(inspected) <= next(iter(totals)):
            bounds.extend(totals)
        if not bounds or max(inspected) < min(bounds):
            return max(inspected) + 1
        ceiling = min(bounds)
        eligible = self.pick_layer(dict(layer=n, stars=floor.stars, unlocked=True)
                                   for n, floor in inspected.items()
                                   if n <= ceiling and floor.challenge is not None and floor.stars < target_stars)
        # A swipe can jump over a node. Check skipped floors above the best
        # candidate first, and never reuse a button from a departed frame.
        return next((n for n in range(ceiling, eligible or 0, -1) if n not in inspected), eligible)

    def after_result(self, layer, cleared, stars):
        return record_result(self, layer, cleared, stars, limit=MAX_TRIES, target_stars=3)


def record_result(run, layer, cleared, stars, *, limit, target_stars):
    """Only a confirmed clear contributes stars. Keep the user's target across retries."""
    run.tries[layer] = run.tries.get(layer, 0) + 1
    if cleared:
        run.cleared.add(layer)
    run.best[layer] = max(run.best.get(layer, 0), stars if cleared else 0)
    if cleared and stars >= target_stars:
        return 'next'
    if run.tries[layer] < limit:
        return 'retry'
    return 'next' if run.best[layer] >= target_stars else 'stop'
