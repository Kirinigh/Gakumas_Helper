"""Run the native fixed-seed planner and persist only verified improvements."""

import secrets
from typing import Callable
from contextlib import closing

from . import worker
from .engine import Route, TowerEngine
from .options import OPENINGS
from .seedlock import thread_count

STAGES = {
    "opening": "整局搜索",
    "beam": "流派引导搜索",
    "turn": "出牌顺序与复制目标",
    "refine": "分支优化",
    "tail": "尾局精算",
    "edit": "全局改牌",
    "reorder": "相邻回合重排",
}


def search(engine: TowerEngine, seed: int, objective: str, seconds: int, threads: int, *,
           previous: Route | None, publish: Callable[[Route], Route], check: Callable[[], None],
           report: Callable[[str], None], opening: str = "deep") -> Route:
    if not 1 <= seconds <= 99999 or objective not in ("score", "stars"):
        raise ValueError("搜索时长或目标无效")
    best = previous
    prefix = engine.verify(seed, best) if best is not None else ()
    workers = thread_count(threads)
    # The first run retains the old planner's reproducible opening seeds.
    # Re-searching a cached route should explore a different batch.
    salt = secrets.randbits(32) if previous else 0
    budget = dict(seconds=seconds, workers=workers, stars=objective == "stars", salt=salt,
                  previous=prefix, opening=opening, mechanic=engine.document.get("mechanic", ""))
    request = dict(command="search", seed=seed, setup=engine.setup, budget=budget)
    report(f"整局主搜采用{OPENINGS[opening]}，使用 {workers} 个线程")
    summary = None
    with closing(worker.events(request, check=check, timeout=seconds + 30)) as stream:
        for event in stream:
            if event["event"] == "complete":
                summary = event
                continue
            if event["event"] != "route" or summary is not None:
                raise ValueError("搜索器返回了无效事件")
            route = engine.from_commands(seed, event["moves"])
            if route.score != event["score"] or route.stars != event["stars"]:
                raise ValueError("搜索器与路线复演的终分或星数不符")
            if best and (route.score <= best.score or route.rank(objective) <= best.rank(objective)):
                continue
            check()
            best = publish(route)
            report(f"{STAGES[event['stage']]}，已复演最高分 {best.score:,}，预计 {best.stars} 星")
    check()
    if summary is None or best is None or best.score < summary["score"]:
        raise ValueError("未取得完整搜索结果，已验证的纪录仍保留")
    report(f"本次完成 {summary['rollouts']:,} 次推演，评估 {summary['tail_nodes']:,} 个尾局节点，"
           f"本次最佳 {best.score:,}")
    return best


def preview(engine, seed, route):
    """Describe a completely replayed trace. Do not infer any live hand positions."""
    engine.verify(seed, route)
    state = engine.open(seed)
    lines = []
    for step, move in enumerate(route.moves, 1):
        frame = state.frame
        kind = move.token[0]
        after, menus = engine.advance(state, move)
        if kind == "play":
            slot = move.token[1]
            face = frame.hand[slot]
            label = f"模拟手牌 {slot + 1} · {engine.name(face)}"
        elif kind == "drink":
            label = f"饮料 {move.token[1] + 1}"
        elif kind == "end":
            label = "结束回合"
        else:
            raise ValueError("无法预览未知动作")
        for menu, choice in zip(menus, move.choices, strict=True):
            names = {guid: engine.name((cid, grade)) for guid, cid, grade, _ in menu[-1]}
            label += " → " + ("、".join(names[target] for target in choice.targets) or "不选")
        lines.append(f"{step:02d}  T{frame.turn} {frame.attribute}  {label}  {state.score:,} → {after.score:,}")
        state = after
    if not state.ended or engine.finish(state, route.moves) != route:
        raise ValueError("路线复演未正常结算")
    return lines
