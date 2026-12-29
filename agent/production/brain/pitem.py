"""定制 P 道具。识别、主表编号及开考附魔的换算彼此独立。

编号格式、排序及触发规则参考 matto49/hiro-gakumas-hero df0d2ae9
brain/pitem.py (AGPL-3.0-or-later)，以 ProduceCustomizeItem 主表为准。
"""

import re


def _labels(*names):
    return {f"{i:03}": name for i, name in enumerate(names, start=1)}


COLOR = _labels("赤", "緑", "黄")
PLUSH = _labels("くま", "人形", "ロボ", "もじゃ", "インコ", "うさぎ")
DECO = _labels("花", "リボン", "メダル", "羽")
COLOR_KEY = dict(red="赤", green="緑", yellow="黄") | {c: c for c in COLOR.values()}
_CODE = {name: code for table in (COLOR, PLUSH, DECO) for code, name in table.items()}
POUCH_RANK = {"赤": 1, "緑": 2, "黄": 3}
PLUSH_RANK = {"くま": 1, "人形": 1, "うさぎ": 1, "インコ": 2, "もじゃ": 3, "ロボ": 4}
DECO_RANK = {"羽": 1, "メダル": 2, "リボン": 3, "花": 4}
_RANKS = {"pouch": POUCH_RANK, "plush": PLUSH_RANK, "deco": DECO_RANK}
WHY = {
    "黄": "背包选黄（饮料）：社区一致推荐 [seesaa][もなみ][もりし]",
    "緑": "没有黄时选緑（P 点）",
    "赤": "赤（回体力）社区评价最低 [seesaa]",
    "ロボ": "ロボ：每次课程后多拿一瓶饮料，第二段必能选花 [もなみ][もりし]",
    "もじゃ": "もじゃ：相談时拿饮料与折扣，ロボ不在时的首选；选了要记得最后一天去相談 [もなみ][もりし]",
    "花": "花：ロボ = 选饮料获得，もじゃ = 相談饮料 5 折 [もなみ]",
    "リボン": "リボン：没有花时的次选（もじゃ = 相談强化 5 折）[もなみ]",
    "メダル": "メダル：社区未推荐",
    "羽": "羽：社区认为不需要（追加卡会让牌组变大）[もなみ]",
}
_ID = re.compile(r"customize_pitem-\d+-04-3-(\d{3})(?:_00-04-2-(\d{3})_0[1-3]-0[1-3]-1-001(?:_00-04-4-(\d{3}))?)?$")
_NAME = re.compile(f"({'|'.join(DECO.values())})?(ポーチ|{'|'.join(PLUSH.values())})（([赤緑黄])）")


def parse(item: dict) -> dict | None:
    plush = deco = None
    if encoded := _ID.match(item.get("item_id") or item.get("id") or ""):
        color = COLOR.get(encoded[1])
        plush, deco = PLUSH.get(encoded[2]), DECO.get(encoded[3])
    elif label := _NAME.fullmatch((item.get("name") or "").strip()):
        deco, base, color = label.groups()
        if base != "ポーチ":
            plush = base
    else:
        color = COLOR_KEY.get(str(item.get("color") or "").strip().lower())
        if not color:
            return None
    stage = "deco" if deco else "plush" if plush else "pouch"
    return dict(stage=stage, color=color, plush=plush, deco=deco)


def _component(p):
    return p["color" if p["stage"] == "pouch" else p["stage"]]


def score(p: dict) -> int:
    return _RANKS[p["stage"]].get(_component(p), 0)


def reason(p: dict) -> str:
    return WHY.get(_component(p), "社区未提及")


def custom_id(p: dict, plan: str = "02") -> str | None:
    """按当前计划拼装完整定制编号。主表可用时排除不存在的组合。"""
    color, plush, deco = (p.get(k) for k in ("color", "plush", "deco"))
    if color not in POUCH_RANK or (plush and (plush not in PLUSH_RANK or (deco and deco not in DECO_RANK))):
        return None
    key = f"customize_pitem-{plan}-04-3-{_CODE[color]}"
    if plush:
        key += f"_00-04-2-{_CODE[plush]}_{plan}-{plan}-1-001"
        if deco:
            key += f"_00-04-4-{_CODE[deco]}"
    try:
        from agent.production.state.context import catalog

        exists = catalog().by_id("ProduceCustomizeItem", key)
    except Exception:
        # 记账时缺主表仍保留完整编号，后续读取时按实际计划核对。
        return key
    return key if exists else None


def for_plan(item_id: str, plan: str) -> str:
    if str(item_id).startswith("customize_pitem-") and (parts := parse({"item_id": item_id})):
        return custom_id(parts, plan) or item_id
    return item_id


_TRIGGERS = {
    "p_trigger-end_lesson-lesson": "lesson",
    "p_trigger-start_shop": "shop",
    "p_trigger-end_step_event_activity": "outing",
    "p_trigger-end_present-for_nia_master": "present",
}
_STEPS = {"Shop": "shop", "EventActivity": "outing", "Present": "present"}


def day_trigger(step_type: str | None) -> str | None:
    return "lesson" if str(step_type).startswith("OpenLesson") else _STEPS.get(step_type)


def next_exam_enchants(item_id: str, triggers: list[str] | None = None) -> list[str]:
    """None 表示按次数上限，空列表表示尚未触发。永久附魔由规则引擎计算。"""
    from agent.production.state.context import catalog

    master = catalog()
    rows = master.by_id("ProduceCustomizeItem", item_id)
    if not rows:
        return []
    item = rows[0]
    count = int(item.get("produceEffectTriggerCount") or 1)
    if triggers is not None:
        action = _TRIGGERS.get(item.get("produceTriggerId"))
        count = min(count, sum(entry.partition("@")[0] == action for entry in triggers))
    result = []
    for effect_id in item.get("produceEffectIds") or ():
        for effect in master.by_id("ProduceEffect", effect_id):
            if effect.get("produceEffectType") == "ProduceEffectType_ExamStatusEnchant":
                if enchant := effect.get("produceExamStatusEnchantId"):
                    result.append(enchant)
    return result * count
