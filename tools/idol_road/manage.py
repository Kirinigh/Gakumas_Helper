"""Local Tower archive management and game-free search in the packaged runtime."""

import os
import sys
import json
import sqlite3
import argparse
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "agent")]
if (ROOT / "runtimes/win-x64/native").is_dir():
    os.environ["MAAFW_BINARY_PATH"] = str(ROOT / "runtimes/win-x64/native")

from agent.idol_road_search.store import Archive
from tools.idol_road.route_import import convert_route
from agent.idol_road_search.engine import TowerEngine
from agent.idol_road_search.search import search


def show_decks(store):
    current = store.selected()
    day = store.clock()
    print(f"游戏日 {day}，北京时间 04:00 更新")
    decks = store.list_decks()
    if not decks:
        print("暂无编成，可在 Helper 识别或导入旧编成。")
    for deck in decks:
        doc = deck.document
        seed = store.seed(deck, day)
        scores = []
        if seed is not None:
            for goal, title in (("score", "最高分"), ("stars", "星级优先")):
                record = store.best(deck, day, seed, goal)
                if record:
                    scores.append(f"{title} {record.score:,}（预计 {record.stars} 星）")
        active = "✓" if current == deck.id else " "
        label = f"种子 {seed}" if seed is not None else "未锁种"
        print(f"{active} {deck.number}  {deck.name}  {doc['layer']} 层  {len(doc['produce_cards'])} 张  {label}", *scores)


def show_details(store, deck_id):
    deck = store.get(deck_id)
    engine = TowerEngine(deck.document)
    doc = deck.document
    print(f"{deck.name}  {doc['idol_card_id']}  {doc['mechanic']}  {engine.turns} 回合")
    print("倍率（千分比）", doc["score_bonus_permils"], "体力", doc["starting_stamina"], "/", doc["max_stamina"])
    for i, (face, card) in enumerate(zip(engine.faces, doc["produce_cards"], strict=True), 1):
        custom = {row["id"]: row["customize_count"] for row in card.get("customizes", [])}
        print(i, engine.name(face), " ".join(f"{key} × {count}" for key, count in custom.items()))
    from agent.idol_road_search.stage import catalog
    item_names = {row["id"]: row["name"] for row in catalog().master.rows("ProduceItem")}
    for item in doc["produce_item_ids"]:
        print(item_names[item], item)


def verified_document(content):
    if not isinstance(content, dict) or content.get("produce_id") != "tower":
        raise ValueError("请选择偶像之路的编成 JSON 文件")
    engine = TowerEngine(content)
    engine.open(1)
    return content


def import_file(store, source):
    if source.suffix.lower() == ".json":
        document = verified_document(json.loads(source.read_bytes()))
        return [store.save(document)]
    # Importing a formation alone never changes the current game day or seed.
    with closing(sqlite3.connect(source.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as old:
        rows = old.execute("SELECT name, document FROM decks ORDER BY id").fetchall()
    prepared = [(name, verified_document(json.loads(payload))) for name, payload in rows]
    existing = {deck.name for deck in store.list_decks()}
    imported = []
    for name, document in prepared:
        label = name
        index = 1
        while label in existing:
            index += 1
            label = f"{name} ({index})"
        deck = store.save(document, name=label, select=False)
        existing.add(deck.name)
        imported.append(deck)
    return imported


def import_records(store, source):
    """Only restore routes whose seed the current profile already confirmed."""
    from agent.idol_road_search.store import fingerprint

    day = store.clock()
    with closing(sqlite3.connect(source.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as old:
        rows = old.execute(
            "SELECT id,document,seed,score,route FROM decks JOIN daily ON decks.id=daily.deck "
            "WHERE day=? AND route IS NOT NULL", (day,),
        ).fetchall()
    count = 0
    for old_id, document, seed, score, payload in rows:
        key = fingerprint(json.loads(document))
        for deck in store.list_decks():
            if deck.fingerprint != key or store.seed(deck, day) != seed:
                continue
            engine = TowerEngine(deck.document)
            route = convert_route(engine, old_id, day, seed, score, json.loads(payload))
            best = store.publish(deck, day, seed, "score", route, engine)
            print(f"编成 {deck.number} 已复核旧路线，今日最高分 {best.score:,}")
            count += 1
    print(f"共复核 {count} 份记录，仅限已锁定相同今日种子的编成。")


def search_saved(store, deck_id, seconds, threads, goal):
    deck = store.get(deck_id)
    day = store.clock()
    seed = store.seed(deck, day)
    previous = store.best(deck, day, seed, goal)
    engine = TowerEngine(deck.document)

    def check():
        if store.seed(deck, day) != seed:
            raise ValueError("种子已改变，停止搜索")

    def save(route):
        return store.publish(deck, day, seed, goal, route, engine)

    return search(engine, seed, goal, seconds, threads, previous=previous, publish=save, check=check, report=print)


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


def show_route(engine, seed, route):
    lines = preview(engine, seed, route)
    print(f"路线预览，共 {len(lines)} 步，预计 {route.score:,} 分，{route.stars} 星")
    print(*lines, sep="\n")


def preview_saved(store, deck, goal):
    day = store.clock()
    seed = store.seed(deck, day)
    route = store.best(deck, day, seed, goal)
    if route is None:
        raise ValueError("当前编成和目标没有今日路线")
    show_route(TowerEngine(deck.document), seed, route)


def simulate(document, seed, seconds, threads, goal):
    """Try a hypothetical deal without attaching a controller or writing a daily record."""
    if type(seed) is not int or not 0 < seed < 2**32:
        raise ValueError("种子超出有效范围")
    engine = TowerEngine(document)
    print(f"离线假设局，种子 {seed}。仅供比较，不写入今日记录，不能直接用于实机。")
    route = search(engine, seed, goal, seconds, threads, previous=None, publish=lambda result: result,
                   check=lambda: None, report=print)
    show_route(engine, seed, route)
    return route


def checkpoint_info(store):
    """Read the current checkpoint for the local archive manager."""
    row = store.db.execute("SELECT deck, day, version, state FROM checkpoint WHERE slot=1").fetchone()
    return (*row[:3], json.loads(row[3])) if row else None


def clear_reviewed(store, snapshot):
    """Local manager only. Refuse to clear a job that advanced during review."""
    with store._transaction():
        if not snapshot or checkpoint_info(store) != snapshot:
            raise ValueError("待核对进度已变化，请重新检查")
        store.db.execute("DELETE FROM checkpoint WHERE slot=1")


def review_pending(store):
    snapshot = checkpoint_info(store)
    if not snapshot:
        print("没有待核对的操作。")
        return
    deck_id, day, version, progress = snapshot
    print(f"{day}  {store.get(deck_id).name}  {progress.get('phase')}  版本 {version}")
    print("请先停止相关任务，并人工确认游戏中没有待处理的点击或挑战。清除进度不会退回游戏或重试次数。")
    if input("确认已核对并放弃该进度请输入 CLEAR > ").strip() == "CLEAR":
        clear_reviewed(store, snapshot)


def file_input(message):
    return Path(input(message).strip().strip('"')).expanduser()


def manage(store):
    while True:
        show_decks(store)
        print("\n1 查看   2 选用   3 取消选用   4 改名   5 另存为   6 删除")
        print("7 导入   8 导出 JSON   9 从 JSON 修改   10 离线搜索   11 复核旧纪录")
        print("12 预览今日路线   13 试算假设局   14 核对未确认操作   0 退出")
        command = input("操作编号 > ").strip()
        try:
            if command == "0":
                return
            if command == "3":
                store.select(None)
                continue
            if command == "7":
                decks = import_file(store, file_input("编成 JSON 或原助手 formations.sqlite3 路径 > "))
                print("导入或匹配", len(decks), "份编成")
                continue
            if command == "11":
                import_records(store, file_input("原助手 formations.sqlite3 路径 > "))
                continue
            if command == "14":
                review_pending(store)
                continue
            if command not in {"1", "2", "4", "5", "6", "8", "9", "10", "12", "13"}:
                continue
            deck = store.by_number(int(input("编成编号（回车使用当前） > ").strip() or 0))
            if command == "1":
                show_details(store, deck.id)
            elif command == "2":
                store.select(deck.id)
            elif command == "4":
                store.edit(deck.id, name=input("名称 > "))
            elif command == "5":
                store.save(deck.document, name=input("新名称 > "), duplicate=True)
            elif command == "6":
                if input(f"删除 {deck.name} 及纪录？输入 DELETE 确认 > ") == "DELETE":
                    store.delete(deck.id)
            elif command == "8":
                path = file_input("新 JSON 文件路径 > ")
                with path.open("x", encoding="utf-8") as out:
                    json.dump(deck.document, out, ensure_ascii=False, indent=2)
            elif command == "9":
                content = verified_document(json.loads(file_input("编辑后的 JSON 路径 > ").read_bytes()))
                if input("更改编成内容会使今日记录失效，输入 YES 确认 > ") == "YES":
                    store.edit(deck.id, document=content)
            elif command == "12":
                goal = "stars" if input("三星优先请输入 1，回车使用最高分 > ") == "1" else "score"
                preview_saved(store, deck, goal)
            elif command == "13":
                seed = int(input("假设种子（默认 1） > ") or 1)
                seconds = int(input("试算秒数（默认 5） > ") or 5)
                simulate(deck.document, seed, seconds, 0, "score")
            elif command == "10":
                seconds = int(input("搜索秒数（默认 300） > ") or 300)
                goal = "stars" if input("三星优先请输入 1，回车使用最高分 > ") == "1" else "score"
                search_saved(store, deck.id, seconds, 0, goal)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            print(f"无法完成操作。{error}")


def run_offline_task():
    from agent.idol_road_search.options import Options
    from agent.idol_road_search.workflow import run_task

    def no_device():
        raise RuntimeError("离线搜索不能连接游戏窗口")

    try:
        options = Options.from_offline_task(json.load(sys.stdin))
        run_task(options, no_device, lambda: False, print)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        raise SystemExit(f"偶像之路离线搜索已停止。{error}") from error


def main():
    parser = argparse.ArgumentParser(description="管理偶像之路编成并使用已锁定的种子搜索")
    parser.add_argument("--profile", type=int, default=1)
    parser.add_argument("--deck", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--objective", choices=["score", "stars"], default="score")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list", action="store_true")
    actions.add_argument("--import-file", type=Path)
    actions.add_argument("--import-records", type=Path)
    actions.add_argument("--search", type=int, metavar="SECONDS")
    actions.add_argument("--preview", action="store_true", help="预览当前目标的今日路线")
    actions.add_argument("--simulate", type=int, metavar="SEED", help="离线试算，不写入今日记录")
    parser.add_argument("--formation", type=Path, help="配合 --simulate 直接读取 JSON，不打开本地档案")
    parser.add_argument("--seconds", type=int, help="离线试算时长（默认 5 秒）")
    actions.add_argument("--task-search", action="store_true", help="从标准输入读取 Maa 离线搜索参数")
    args = parser.parse_args()
    if args.task_search:
        if len(sys.argv) != 2:
            parser.error("--task-search 仅从标准输入读取完整任务配置")
        run_offline_task()
        return
    if args.simulate is None and (args.formation is not None or args.seconds is not None):
        parser.error("--formation 和 --seconds 仅用于 --simulate")
    seconds = 5 if args.seconds is None else args.seconds
    if args.formation is not None:
        if args.deck:
            parser.error("请在 --formation 与 --deck 之间选择一项")
        document = json.loads(args.formation.read_bytes())
        simulate(document, args.simulate, seconds, args.threads, args.objective)
        return
    with closing(Archive(args.profile)) as store:
        if args.import_file:
            import_file(store, args.import_file)
            show_decks(store)
        elif args.import_records:
            import_records(store, args.import_records)
        elif args.list:
            show_decks(store)
        elif args.preview:
            preview_saved(store, store.by_number(args.deck), args.objective)
        elif args.simulate is not None:
            simulate(store.by_number(args.deck).document, args.simulate, seconds, args.threads, args.objective)
        elif args.search is not None:
            search_saved(store, store.by_number(args.deck).id, args.search, args.threads, args.objective)
        else:
            manage(store)


if __name__ == "__main__":
    try:
        main()
    except (LookupError, TypeError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        raise SystemExit(f"无法完成操作。{error}") from error
