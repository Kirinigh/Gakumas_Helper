"""Local JSON-lines interface to the same archive used by the Maa action."""

import os
import csv
import sys
import json
import sqlite3
from pathlib import Path
from functools import cache
from contextlib import closing, redirect_stdout

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "agent")]
if (ROOT / "runtimes/win-x64/native").is_dir():
    os.environ["MAAFW_BINARY_PATH"] = str(ROOT / "runtimes/win-x64/native")

from tools.idol_road.manage import import_file, verified_document
from agent.utils.runtime_paths import resolve_runtime_path
from agent.idol_road_search.stage import catalog
from agent.idol_road_search.store import Archive


def _data(name):
    return resolve_runtime_path("assets/data/" + name, "data/" + name)


@cache
def definitions():
    master = catalog().master
    mapping = json.loads(_data("skill_card_classification.json").read_bytes())["cards"]
    local = {(item["internal_id"], int(item["upgraded"])): item["business_id"] for item in mapping}
    with _data("skill_cards.csv").open(encoding="utf-8-sig", newline="") as stream:
        options = {int(row["id"]): row["availableCustomizations"].split(",") for row in csv.DictReader(stream)}
    names = {str(row["id"]): row["name"] for row in json.loads(_data("customizations.json").read_bytes())}
    levels = {}
    for row in master.rows("ProduceCardCustomize"):
        entry = levels.setdefault(row["id"], {"name": "", "max": 0})
        entry["max"] = max(entry["max"], row["customizeCount"])
        if row["description"]:
            entry["name"] = row["description"]
    cards = []
    for row in master.rows("ProduceCard"):
        cid, up = row["id"], row["upgradeCount"]
        custom = row["produceCardCustomizeIds"]
        codes = options.get(local.get((cid, up)), [])
        choices = []
        for i, key in enumerate(custom):
            info = levels[key]
            name = names.get(codes[i]) if len(codes) == len(custom) else None
            choices.append(dict(id=key, name=name or info["name"] or f"定制 {i + 1}", maximum=info["max"]))
        cards.append(dict(id=cid, grade=up, name=row["name"], plan=row["planType"], rarity=row["rarity"].split("_")[-1].upper(),
                          category=row["category"].split("_")[-1], asset=row["assetId"], character=row["isCharacterAsset"],
                          hidden=row["libraryHidden"], choices=choices))
    items = [dict(id=row["id"], name=row["name"], plan=row["planType"], hidden=row["libraryHidden"])
             for row in master.rows("ProduceItem")]
    return dict(cards=cards, items=items)


def snapshot(store):
    source = catalog()
    day = store.clock()
    rows = []
    for deck in store.list_decks():
        doc = deck.document
        seed = store.seed(deck, day)
        records = {}
        if seed is not None:
            for objective in ("score", "stars"):
                best = store.best(deck, day, seed, objective)
                if best:
                    records[objective] = dict(score=best.score, steps=len(best.moves), stars=best.stars)
        idol = source.idols[doc["idol_card_id"]]
        rows.append(dict(id=deck.id, number=deck.number, name=deck.name, fingerprint=deck.fingerprint, document=doc,
                         idol=source.names[idol["characterId"]], title=idol["name"], plan=idol["planType"],
                         basics=len(source.master.idol_initial_cards(idol["id"])), seed=seed, records=records))
    return dict(day=day, active=store.selected(), decks=rows)


def deck_label(deck, source):
    doc = deck.document
    generated = f"{doc['tower_id']} · {doc['layer']}F · {deck.fingerprint[:8]}"
    if deck.name != generated:
        return deck.name
    idol = source.idols[doc["idol_card_id"]]
    return f"{source.names[idol['characterId']]} · {len(doc['produce_cards'])} 张"


def execute(store, request):
    action = request["action"]
    if action == "choices":
        source = catalog()
        layers = sorted({layer for _, layer in source.layers})
        decks = [dict(id=deck.id, number=deck.number, name=deck_label(deck, source), layer=deck.document["layer"])
                 for deck in store.list_decks()]
        return dict(layers=layers, decks=decks, active=store.selected())
    if action == "open":
        return dict(**snapshot(store), **definitions())
    if action == "refresh":
        return snapshot(store)
    if action == "reorder":
        store.reorder(request["previous"], request["ordered"])
        return snapshot(store)
    if action == "import":
        imported = import_file(store, Path(request["path"]))
        return dict(**snapshot(store), focus=imported[0].id if imported else None)
    deck_id = request["id"]
    if type(deck_id) is not int or deck_id <= 0:
        raise ValueError("请选择编成")
    deck = store.get(deck_id)
    if deck.fingerprint != request["fingerprint"] or deck.name != request["original_name"]:
        raise ValueError("编成已经变化，请刷新后再操作")
    if action == "select":
        store.select(deck_id)
    elif action == "unselect":
        if store.selected() != deck_id:
            raise ValueError("当前选用项已变化，请刷新")
        store.select(None)
    elif action == "delete":
        store.delete(deck_id)
        deck_id = None
    elif action in ("save", "copy"):
        name = request["name"].strip()
        if not name or len(name) > 96:
            raise ValueError("编成名应为 1 到 96 个字符")
        content = dict(deck.document)
        for field in ("produce_cards", "produce_item_ids", "score_bonus_permils", "starting_stamina", "max_stamina"):
            content[field] = request["document"][field]
        basics = catalog().master.idol_initial_cards(content["idol_card_id"])
        if basics and (len(content["produce_cards"]) <= len(basics)
                       or content["produce_cards"][-len(basics):] != deck.document["produce_cards"][-len(basics):]):
            raise ValueError("需要至少一张有效卡牌，关卡基础卡不可修改")
        verified_document(content)
        if action == "save":
            store.edit(deck_id, name=name, document=content)
        else:
            deck_id = store.save(content, name=name, duplicate=True, select=False).id
    else:
        raise ValueError("未知的编成操作")
    return dict(**snapshot(store), focus=deck_id)


def serve():
    # Only the owner window holds these pipes. The child never connects to the game.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr), closing(Archive(request["profile"])) as store:
                response = execute(store, request)
        except sqlite3.IntegrityError:
            response = {"error": "名称已存在，请更换名称"}
        except (sqlite3.Error, ValueError, OSError, RuntimeError, KeyError, TypeError, IndexError) as error:
            response = {"error": str(error)}
        print(json.dumps(response, ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    serve()
