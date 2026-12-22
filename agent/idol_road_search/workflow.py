"""One standalone run, with no transition into the normal climbing loop."""

import time
from contextlib import closing

from agent.live_decision.idol_road_navigation import tower_game_day

from .stage import catalog
from .store import Archive, fingerprint
from .engine import TowerEngine
from .search import search
from .worker import engine_paths
from .seedlock import scanner_path
from .navigation import navigate, target_name, visible_page, matches_target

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
           previous=best, publish=save, check=search_check, report=report)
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
            best = _plan(store, deck, TowerEngine(deck.document), options, day, check, report)
            if best is None:
                raise ValueError("未找到通过复演的今日路线")
            report(f"当前编成今日最高分 {best.score:,}，预计 {best.stars} 星")
            return
        # A local search only needs the saved loadout and the pinned worker.
        from .formation import prepare_battle, read_formation

        pending = store.pending(day)
        if store.checkpoint_info() is not None and pending is None:
            raise ValueError("有跨日或旧版的未确认操作，请先在本地编成管理中核对")
        chosen = store.get(options.deck) if options.deck else None
        if pending:
            if options.mode == "read":
                raise ValueError("有未结束的挑战，请先核对任务进度")
            chosen, resume = pending
            if (resume.get("phase") not in ("sample", "locked", "play")
                    or resume.get("objective") != options.objective or not resume.get("run_id")):
                raise ValueError("上次进度未确认或搜索目标已改变，请先核对")
        else:
            resume = None
        if chosen:
            _check_target(chosen, options)

        # Replay needs a route. Auto can also start from a freshly read formation.
        candidates = []
        if options.mode == "play" or (options.mode == "auto" and not options.relock):
            for candidate in [chosen] if chosen else store.list_decks():
                if not matches_target(candidate.document, options.idol, options.layer):
                    continue
                seed = store.seed(candidate, day)
                if seed is None:
                    continue
                if options.mode == "play" and not store.best(candidate, day, seed, options.objective):
                    continue
                candidates.append(candidate)
            if options.mode == "play" and not candidates:
                raise ValueError("未找到对应目标的今日最高分打法，请先搜索")
        sampling = options.relock or (options.mode == "auto" and not candidates)
        if options.mode != "read":
            engine_paths()
            if sampling and (not resume or resume["phase"] != "play"):
                scanner_path()
            if chosen:
                # Reject contradictions now. Missing master rows can be resolved
                # by read_formation and are checked again by prepare_battle.
                catalog().validate(chosen.document)
            if chosen and candidates:
                # Reject corrupted cached commands and missing master data before input.
                probe = TowerEngine(chosen.document)
                seed = store.seed(chosen, day)
                saved = store.best(chosen, day, seed, options.objective)
                if saved:
                    probe.verify(seed, saved)
                else:
                    probe.open(seed)
        target = options.idol or (target_name(chosen.document) if chosen else "")
        layer = options.layer or (chosen.document["layer"] if chosen else 0)
        check()
        battle = connect()
        check()
        if pending:
            # Never leave a page or enter a different battle while resuming a job.
            deck = chosen
            store.require_checkpoint(deck, day, resume)
            if resume.get("game") != battle._screen_attempt_cache.game_created_at:
                raise ValueError("游戏进程已改变，未自动恢复上次操作")
            page, _ = battle.poll(lambda frame: visible_page(battle, frame, target), "tower-resume-page")
            if page != "exam":
                raise ValueError("当前页面与未完成的考试不符，未自动操作")
            if resume.get("observed_formation") == deck.fingerprint:
                # Only a checkpoint of this same running exam can carry the
                # verified two-page observation across a host restart.
                from agent.live_decision.hiro_maa_exam import confirmed_tower_job

                confirmed_tower_job(resume.get("entry_job"))
                battle._observed_formation = (day, deck.fingerprint)
            engine = TowerEngine(deck.document)
        else:
            if options.mode != "read" and sampling:
                limit = battle._screen_retry_limit
                if type(limit) is not int or limit <= 1:
                    raise ValueError("未授权重试次数，无法开始采样")
            page = navigate(battle, target, layer, report)
            check()
            if page != "formation":
                raise ValueError("请在挑战前识别编成，当前考试缺少可核对的任务记录")
            document = read_formation(battle, target=target, layer=layer, report=report)
            check()
            if not matches_target(document, target, layer):
                raise ValueError("识别的编成与任务目标不符")
            engine = TowerEngine(document)
            specified = options.deck
            if candidates:
                observed = fingerprint(document)
                matches = [d.id for d in candidates if d.fingerprint == observed]
                selected = store.selected()
                if selected in matches:
                    specified = selected
                elif len(matches) == 1:
                    specified = matches[0]
                elif matches or options.mode == "play" or specified:
                    raise ValueError("当前编成匹配不到唯一的今日记录，请明确选择编成编号")
                else:
                    # The saved seed belongs to another formation in this profile.
                    scanner_path()
            deck = store.save(document, specified=specified)
            report(f"已保存并选用编成 {deck.number}，共 {len(engine.faces)} 张技能卡")
            if options.mode == "read":
                return
        check()
        engine.open(store.seed(deck, day) or 1)
        prepare_battle(battle, engine)
        from .live import Session

        session = Session(battle, store, deck, engine, day, options, check, report)
        session.run(page, resume, lambda: _plan(store, deck, engine, options, day, check, report))
