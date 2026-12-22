"""Bounded seedlock-fast worker and deterministic, same-engine SKIP confirmation."""

from __future__ import annotations

import os
import time
import subprocess
from collections import Counter
from dataclasses import dataclass

from agent.utils.runtime_paths import resolve_packaged_runtime_path

from .engine import ATTRIBUTES, Face

MAX_CANDIDATES = 262_144


@dataclass(frozen=True)
class Observation:
    turn: int
    attribute: str
    hand: tuple[Face, ...]

    @classmethod
    def decode(cls, data):
        return cls(data["turn"], data["attribute"], tuple(Face(*face) for face in data["hand"]))


class MoreEvidence(ValueError):
    """Another observed SKIP may resolve the ambiguity."""


def visible_grades(deck, hand):
    """A covered '+' on an overlapping hand is missing evidence, not a downgrade."""
    if len(hand) < 4:
        return hand
    result = list(hand)
    for index, face in enumerate(hand[:-1]):
        if face.upgrade:
            continue
        grades = {entry.upgrade for entry in deck if entry.card_id == face.card_id}
        if grades == {1}:
            result[index] = Face(face.card_id, 1)
    return tuple(result)


def scanner_path():
    path = resolve_packaged_runtime_path(".local/idol-road/bin/seedlock_fast.exe", "data/idol_road/seedlock_fast.exe")
    if not path.is_file():
        raise ValueError("缺少偶像之路采样组件 seedlock_fast.exe，无法重新锁种")
    return path


def thread_count(requested):
    if type(requested) is not int or not 0 <= requested <= 64:
        raise ValueError("线程数超出范围")
    return requested or min(16, max(1, (os.cpu_count() or 2) - 1))


def _numbers(values):
    return ",".join(map(str, values))


def check_opening(engine, hand):
    first = Counter(card.card_id for card in hand)
    fixed = Counter(card.card_id for card, placed in zip(engine.faces, engine.initial, strict=True) if placed)
    if Counter(card.card_id for card in hand[:fixed.total()]) != fixed:
        raise ValueError("固定起手与当前编成不符，请核对定制")
    if first - Counter(card.card_id for card in engine.faces):
        raise ValueError("开局含未能绑定的生成牌，无法确认自然抽牌")


def constraints(engine, rows):
    if not rows or any(row.turn != index or not row.hand for index, row in enumerate(rows, 1)):
        raise ValueError("锁种需要从 T1 开始的连续手牌记录")
    turns = [engine.order.index(ATTRIBUTES.index(row.attribute) + 1) for row in rows[:sum(engine.counts)]]
    if Counter(turns) - Counter(dict(enumerate(engine.counts))):
        raise ValueError("回合属性超出了关卡配额")
    # Keep upgrades in the replay check. Upgrades can change after a card is dealt.
    deck = [card.card_id for card in engine.faces]
    codes = {cid: i for i, cid in enumerate(dict.fromkeys(deck))}
    check_opening(engine, rows[0].hand)
    batches = []
    available = Counter(deck)
    for row in rows:
        batch = [card.card_id for card in row.hand]
        if Counter(batch) - available:
            # Generated cards and recycled hands are verified by the simulator later.
            break
        batches.append(_numbers(codes[cid] for cid in batch))
        available.subtract(batch)
    burn = sum(engine.counts) + engine.npc_draws
    if not 0 < burn <= 255:
        raise ValueError("洗牌前的随机数消耗超出扫描范围")
    return [_numbers(engine.counts), _numbers(turns), str(burn), _numbers(codes[cid] for cid in deck),
            _numbers(map(int, engine.initial)), ":".join(batches)]


def scan(engine, rows, threads, check, *, timeout=120):
    args = constraints(engine, rows)
    command = [str(scanner_path()), *args, str(thread_count(threads))]
    limit = time.monotonic() + timeout
    check()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=flags) as worker:
        try:
            while True:
                check()
                if time.monotonic() >= limit:
                    raise MoreEvidence("扫描超时，尚未完整检查可行范围")
                try:
                    stdout, stderr = worker.communicate(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.communicate()
    if worker.returncode:
        raise RuntimeError(f"种子扫描器退出 {worker.returncode}，{stderr[:180]}")
    lines = stdout.splitlines()
    if lines == ["overflow"]:
        raise MoreEvidence("候选过多，需要继续采样")
    if not lines or not lines[0].startswith("complete "):
        raise ValueError("扫描器没有返回完整区间")
    _, start, end, size = lines[0].split()
    first = engine.order.index(ATTRIBUTES.index(rows[0].attribute) + 1)
    left = sum(engine.counts[:first])
    total = sum(engine.counts)

    def boundary(width):
        return max(1, (width * (1 << 32) + total - 1) // total)

    if int(start) != boundary(left) or int(end) != boundary(left + engine.counts[first]):
        raise ValueError("扫描器未覆盖首回合的全部可行区间")
    hits = [int(line) for line in lines[1:]]
    if len(hits) != int(size) or len(hits) != len(set(hits)) or len(hits) > MAX_CANDIDATES:
        raise ValueError("种子候选返回不完整")
    if any(not int(start) <= seed < int(end) for seed in hits):
        raise ValueError("种子不在已扫描区间内")
    return hits


def confirm(engine, rows, threads, check, report, previous=None):
    candidates = previous if previous is not None else scan(engine, rows, threads, check)
    report(f"T{len(rows)} 初筛得到 {len(candidates)} 个候选")
    if len(candidates) > 4096:
        raise MoreEvidence("候选过多，需要继续采样")
    check()
    observations = [dict(attribute=ATTRIBUTES.index(row.attribute) + 1,
                         hand=visible_grades(engine.faces, row.hand)) for row in rows]
    survivors = engine.confirm_candidates(candidates, observations, check)
    if not survivors:
        raise ValueError("种子候选全部与采样记录不符，未保存种子")
    if len(set(survivors)) != len(survivors) or set(survivors) - set(candidates):
        raise ValueError("核验结果含异常种子")
    return survivors
