"""Local JSON-lines interface to the same archive used by the Maa action."""

import os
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
from agent.idol_road_search.stage import catalog
from agent.idol_road_search.store import Archive

# The release-only classifier maps card art, not customization ordering.
# Read each branch by its exact master id, including equal-price branches.
_GROW_LABELS = {
    "AggressiveAdd": "干劲增加", "BlockAdd": "元气增加", "CostReduce": "减费",
    "FullPowerPointAdd": "全力值增加", "InitialAdd": "初始手牌", "LessonAdd": "参数增加",
    "LessonBuffAdd": "集中增加", "LessonCountAdd": "参数次数增加",
    "ParameterBuffTurnAdd": "好调回合增加", "ParameterBuffMultiplePerTurnAdd": "绝好调回合增加",
    "ReviewAdd": "好印象增加", "StaminaConsumptionDownTurnAdd": "体力消耗减少回合增加",
}


def _branch_label(levels, effects, positions):
    def describe(row):
        result = []
        for key in row["produceCardGrowEffectIds"]:
            effect = effects[key]
            label = _GROW_LABELS.get(effect["effectType"].removeprefix("ProduceCardGrowEffectType_"))
            if not label:
                result.append(key.removeprefix("g_effect-"))
            else:
                result.append(f"{label} {effect['value']}" if effect["value"] else label)
        return "、".join(result)

    rows = sorted(levels, key=lambda row: row["customizeCount"])
    names = list(dict.fromkeys(row["description"] or describe(row) for row in rows))
    zones = {positions.get(effects[key]["playProduceExamEffectId"])
             for row in rows for key in row["produceCardGrowEffectIds"]}
    zone = next(iter(zones)) if len(zones) == 1 else None
    suffix = f"（{zone}）" if zone else ""
    costs = "/".join(str(row["producePoint"]) for row in rows)
    return f"{' / '.join(names)}{suffix} · {costs} pt"


@cache
def definitions():
    master = catalog().master
    effects = {row["id"]: row for row in master.rows("ProduceCardGrowEffect")}
    zones = {"p_card_search-hold": "保留", "p_card_search-hand": "手牌"}
    positions = {row["id"]: zones.get(row["produceCardSearchId"]) for row in master.rows("ProduceExamEffect")}
    levels = {}
    for row in master.rows("ProduceCardCustomize"):
        levels.setdefault(row["id"], []).append(row)
    branches = {
        key: dict(id=key, name=_branch_label(rows, effects, positions), maximum=max(row["customizeCount"] for row in rows))
        for key, rows in levels.items()
    }
    cards = []
    for row in master.rows("ProduceCard"):
        cid, up = row["id"], row["upgradeCount"]
        custom = row["produceCardCustomizeIds"]
        choices = [branches[key] for key in custom]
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
