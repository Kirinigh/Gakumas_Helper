"""One standalone run, with no transition into the normal climbing loop."""

import time
from contextlib import closing

from agent.live_decision.idol_road_navigation import tower_game_day

from .store import Archive
from .engine import TowerEngine
from .search import search
from .seedlock import scanner_path
from .formation import prepare_battle, read_formation
from .navigation import navigate, target_name, matches_target

MODE_NAMES = {
    "read": "仅识别并保存编成",
    "search": "仅搜索",
    "play": "仅重放",
    "auto": "搜索 + 重放",
}


def _check_target(deck, options):
    if (options.deck and deck.id != options.deck) or not matches_target(deck.document, options.idol, options.layer):
        raise ValueError("已选编成、目标偶像或楼层不一致")


def _plan(store, deck, engine, options, day, check, report):
    seed = store.seed(deck, day)
    best = store.best(deck, day, seed, options.objective)
    if options.mode == "play":
        if best is None:
            raise ValueError("未找到对应搜索目标的今日最高分路线")
        engine.verify(seed, best)
        return best

    def save(route):
        return store.publish(deck, day, seed, options.objective, route, engine)

    # Reading tasker.stopping is a remote Maa call. Poll at a bounded rate
    # during the tight endgame loop. All real input still checks immediately.
    next_poll = 0.

    def search_check():
        nonlocal next_poll
        now = time.monotonic()
        if now >= next_poll:
            check()
            next_poll = now + .1

    report(f"从 T1 开始搜索，预算 {options.seconds} 秒")
    search(engine, seed, options.objective, options.seconds, options.threads,
           opening=options.opening, previous=best, publish=save, check=search_check, report=report)
    check()
    # A separate offline search may have improved the record in the meantime.
    return store.best(deck, day, seed, options.objective)


def run_task(options, connect, stopping, report):
    day = tower_game_day()

    def check():
        if stopping():
            raise InterruptedError("用户已停止")
        if tower_game_day() != day:
            raise ValueError("已跨过北京时间 04:00，原任务已停止")

    check()
    with closing(Archive(options.profile)) as store:
        report(f"偶像之路 · {MODE_NAMES[options.mode]}，本地档案 {options.profile}")
        if options.mode == "search" and not options.relock:
            deck = store.get(options.deck)
            _check_target(deck, options)
            if store.seed(deck, day) is None:
                raise ValueError("当前编成没有今日种子。请打开「重新锁种」后再搜索")
            _plan(store, deck, TowerEngine(deck.document), options, day, check, report)
            return
        chosen = store.get(options.deck) if options.deck else None
        if chosen:
            _check_target(chosen, options)
        if options.mode == "play":
            decks = [chosen] if chosen else store.list_decks()
            for candidate in decks:
                if not matches_target(candidate.document, options.idol, options.layer):
                    continue
                seed = store.seed(candidate, day)
                if seed is not None and store.best(candidate, day, seed, options.objective):
                    break
            else:
                raise ValueError("未找到对应目标的今日最高分打法，请先搜索")
        if options.relock and options.mode != "read":
            scanner_path()
        target = options.idol or (target_name(chosen.document) if chosen else "")
        layer = options.layer or (chosen.document["layer"] if chosen else 0)
        pending = store.pending(day) if options.mode != "read" else None
        state = pending[1] if pending else {}
        awaiting_result = state.get("phase") == "settling" or (
            state.get("phase") == "play" and state.get("in_flight") is True)
        battle = connect()
        page = navigate(battle, target, layer, report, awaiting_result=awaiting_result)
        check()
        resume = None
        if page in ("exam", "choice", "ranking", "clear"):
            if options.mode == "read":
                raise ValueError("识别编成需要从挑战前页面开始")
            if page == "choice" and not (pending and pending[1].get("phase") == "play" and pending[1].get("in_flight")):
                raise ValueError("没有与选择弹窗对应的出牌记录")
            if pending:
                deck, resume = pending
            elif chosen:
                deck = chosen
            else:
                raise ValueError("当前考试缺少匹配任务，请指定已核对的编成编号并停在 T1")
            _check_target(deck, options)
            engine = TowerEngine(deck.document)
        else:
            if pending and (state.get("phase") == "retry" or state.get("pending")):
                _check_target(pending[0], options)
                resume = state
            document = read_formation(battle, target=target, layer=layer, report=report)
            check()
            engine = TowerEngine(document)
            deck = store.save(document, specified=pending[0].id if resume else options.deck)
            report(f"已保存并选用编成 {deck.number}，共 {len(engine.faces)} 张技能卡")
            if options.mode == "read":
                return
        if options.mode == "auto" and not options.relock and store.seed(deck, day) is None:
            scanner_path()
        prepare_battle(battle, engine)
        from .live import Session

        session = Session(battle, store, deck, engine, day, options, check, report)
        session.run(page, resume, lambda: _plan(store, deck, engine, options, day, check, report))
