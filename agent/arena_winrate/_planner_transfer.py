"""Translate a single GKTools member and an edited planner member without running a task."""

from __future__ import annotations

import re

from agent.route.arena_link import card_cells, simulator_query

from .schema import _validate_loadout
from .stages import StageCatalogError, ContestStageCatalog
from .adapter import SubprocessArenaAdapter
from ._planner_catalog import Library, PlannerError

# In unoeins these pairs share numbers with unrelated RIS TOPS items. Resolve
# the active IDs by idol and form, not by translating the entire number range.
_UNOEINS_IDOLS = {706: 171, 710: 174, 712: 173, 714: 175, 716: 172}


def _item_number(host, number, library):
    if host == "gktools.unoeins.org" and (owner := _UNOEINS_IDOLS.get(number - number % 2)):
        matches = [key for key, row in library.items.items()
                   if row["sourceType"] == "pIdol" and row["pIdolId"] == owner and row["upgraded"] is bool(number % 2)]
        if len(matches) != 1:
            raise PlannerError(f"道具 #{number} 在本地找不到唯一的对应版本及效果。")
        return matches[0]
    return number


def _stage(library, number):
    catalog = ContestStageCatalog.from_bundle(library.component.bundle_dir)
    found = []
    for season in catalog.seasons:
        try:
            stages = catalog.resolve(season).stages
        except StageCatalogError:
            continue
        found.extend(s for s in stages if s.stage_id == number)
    if len(found) != 1:
        raise PlannerError(f"本地没有可核对的普通竞技场舞台 #{number}。")
    return found[0]


def _four(value, label, *, allow_empty):
    values = value.split("-")
    if not (1 if allow_empty else 4) <= len(values) <= 4 or any(
        not re.fullmatch(r"[0-9]{1,9}", token) for token in values
    ):
        raise PlannerError(f"请检查链接里的{label}。")
    return [int(token) for token in values] + [0] * (4 - len(values))


def _check(library, stage, member):
    issues = []
    _validate_loadout(member, "$", issues)
    if issues:
        raise PlannerError("请检查属性、体力、道具和卡组，空格不能带强化。")
    adapter = SubprocessArenaAdapter.from_bundle(
        library.component.bundle_dir, timeout_seconds=1, load_catalog=lambda: library.catalog
    )
    try:
        library.check(member, stage, adapter)
    except PlannerError:
        raise
    except ValueError as exc:
        raise PlannerError("请检查卡号、强化分支和次数，活动专用卡不能带入竞技场。") from exc


def _from_link(link, library):
    host, query = simulator_query(link, allow_ris=True)
    if "loadout" in query or "params2" in query:
        raise PlannerError("请使用普通竞技场的单人编成链接。")
    if any(len(query[k]) != 1 for k in query):
        raise PlannerError("链接包含重复字段，请重新复制。")
    values = {key: value[0] for key, value in query.items()}
    if not re.fullmatch(r"[1-9][0-9]{0,8}", values.get("stage", "")):
        raise PlannerError("链接缺少普通竞技场舞台。")
    if values.get("enter_percents") not in (None, "0"):
        raise PlannerError("请在网页中切回实际属性值，再复制链接。")
    stage = _stage(library, int(values["stage"]))
    params = _four(values.get("params", ""), "三维和体力", allow_empty=False)
    items = _four(values.get("items", ""), "P 道具", allow_empty=True)
    bonus = values.get("support_bonus", "0.1")
    if not re.fullmatch(r"(?:[01](?:\.[0-9]+)?|\.[0-9]+)", bonus) or float(bonus) > 1:
        raise PlannerError("链接中的支援加成无效。")
    cards = [[0] * 6 for _ in range(2)]
    groups = [[{} for _ in range(6)] for _ in range(2)]
    for row, col, number, levels in card_cells(query):
        cards[row][col] = number
        groups[row][col] = levels
    loadout = dict(params=params, pItemIds=[_item_number(host, i, library) for i in items],
                   skillCardIdGroups=cards, customizationGroups=groups, excludedDuplicateGroups=[[False] * 6 for _ in range(2)])
    _check(library, stage, loadout)
    notices = []
    if library.main_first(loadout) is not loadout:
        notices.append("专属道具对应下排。RIS 的出牌策略会受两排顺序影响。")
    if "support_bonus" not in query:
        notices.append("未指定支援，沿用网页默认 10%。")
    if any(key.startswith(("order_", "pri_", "strategy_")) for key in query):
        notices.append("只导入编成，出牌顺序和策略使用本机引擎。")
    if items != loadout["pItemIds"]:
        notices.append("已按偶像与普通／＋版本转换道具编号。")
    return dict(season=stage.season, stage=stage.stage_number, stageId=stage.stage_id, member=loadout,
                supportBonus=float(bonus), notice="".join(notices))


def _training(member, library, stage, *, gk_root=None):
    """Keep actor, side and exact upgrades. Only the training planner can release a side assignment."""
    from agent.route.arena_import import training_cards
    from agent.route.arena_campaign import prepare_job
    from agent.production.state.catalog import catalog
    from agent.production.brain.arena_capacity import read_slots
    from agent.production.brain.memory_targets import MemoryCatalog, compact

    _check(library, stage, member)
    notes = []
    ordered = library.main_first(member)
    if ordered is not member:
        notes.append("下排与专属道具配套，练作主回忆。上排练作副回忆。")
        member = ordered
    master = catalog()
    book = MemoryCatalog.load(master)
    cells = [
        (side, index, number, member["customizationGroups"][side][index])
        for side, row in enumerate(member["skillCardIdGroups"]) for index, number in enumerate(row) if number
    ]
    titles = training_cards(master, book, cells, active=library.catalog, gk_root=gk_root)
    slots = read_slots("；".join(titles), master, book, "exact")
    owners = {side: slot.owner for (side, _, _, _), slot in zip(cells, slots, strict=True) if slot.owner}
    items = []
    for number in member["pItemIds"]:
        if not number:
            continue
        name = compact(library.items[number]["name"])
        entry = book.items.get(name)
        if not entry or not (entry.support if items else entry.idol):
            raise PlannerError(f"练卡目录没有可继承的「{name}」，请先调整 P 道具。")
        items.append(name)
    primary = book.items[items[0]].idol
    paired = any(side == 1 for side, *_ in cells)
    partner = owners.get(1, primary) if paired else ""
    if owners.get(0, primary) != primary:
        raise PlannerError("主回忆固有卡与专属道具的练卡角色不一致。")
    # Match the training editor's “从主面添加”. The signature P item can't
    # drop from a support event, and a single support can only count once.
    supports = items[1:]
    minimum = min(2, len({book.items[name].support for name in supports}))
    fields = dict(mode="all", arena="pair" if paired else "main", partner=partner, grade="exact",
                  rank="SSS", sub_rank="SSS", pitems="；".join(items),
                  support_items="；".join(supports), minimum_items=str(minimum),
                  attempts="0", tickets="0", retries="0", keep="manual", switch_mode="off")
    fields["arena_stage"] = "；".join(
        title + ("@" + "主副"[cell[0]] if paired else "") for title, cell in zip(titles, cells, strict=True)
    )
    if paired and 1 not in owners:
        notes.append("副面无可见固有卡，已预选同一偶像卡，请核对。")
    # The first memory must carry at least half of all requested cards. For a
    # 5+6 lineup, training the second side first can retain every assignment.
    if paired and sum(side == 1 for side, *_ in cells) * 2 > len(cells):
        fields["arena"] = "reverse"
    try:
        prepare_job(master, primary, fields)
    except ValueError:
        if not paired:
            raise
        # Only accept a rearrangement if the normal preflight passes with all goals.
        fields.update(arena="pair", arena_stage="；".join(titles))
        prepare_job(master, primary, fields)
        notes.append("原分配超出练卡限制，已保留全部卡片和定制并重新分配。")
    else:
        if fields["arena"] == "reverse":
            notes.append("副回忆目标较多，先练副面以保留原分配。")
    return dict(primary=primary, options=fields, notice="".join(notes))


def transfer(request, library: Library, *, gk_root=None):
    if request.get("catalog") != library.component.commit:
        raise PlannerError("本机卡池已变更，请重新打开试算。")
    try:
        if request["action"] == "import":
            return _from_link(request["link"], library)
        season = library.component.season
        index = request["stage"]
        if type(index) is not int or index not in (1, 2, 3) or season.season != request["season"]:
            raise PlannerError("请重新选择舞台。")
        return _training(request["member"], library, season.stages[index - 1], gk_root=gk_root)
    except PlannerError:
        raise
    except ValueError as exc:
        raise PlannerError(str(exc)) from exc
