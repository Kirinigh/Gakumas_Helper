"""编成读取的回忆分片。筛选标签和规则依据 matto49/hiro-gakumas-hero
df0d2ae9 state/memory_slices.py (AGPL-3.0-or-later)。
"""

import json

# 顺序也是扫描、补扫和合并库存时的遍历顺序。
PLAN_LABELS = {"sense": "センス", "logic": "ロジック", "anomaly": "アノマリー", "common": "共通"}
PRODUCE_LABELS = {"hajime": "定期公演", "nia": "AUDITION", "hif": "FESTIVAL"}
PLANS = tuple(PLAN_LABELS)
PRODUCES = tuple(PRODUCE_LABELS)
PLAN_CODES = {
    "sense": "ProducePlanType_Plan1",
    "logic": "ProducePlanType_Plan2",
    "anomaly": "ProducePlanType_Plan3",
    "common": "ProducePlanType_Common",
}
SWITCH = "GKH_MEMORY_SLICES"


def slice_key(plan: str, produce: str) -> str:
    if plan in PLANS and produce in PRODUCES:
        return f"{plan}:{produce}"
    raise ValueError(f"没有这一片：{plan} × {produce}")


SLICES = tuple(slice_key(plan, mode) for plan in PLANS for mode in PRODUCES)


def slices_for_plan(plan: str | None) -> list[str]:
    if plan is None:
        return list(SLICES)
    return [slice_key(group, mode) for group in (plan, "common") for mode in PRODUCES]


def _card_plan(card_id: str) -> str | None:
    from .context import catalog

    try:
        return catalog().card(card_id, 0).get("planType")
    except Exception:
        # 没有主表或没有该卡时，不能仅靠卡号判断流派。
        return None


def slice_of(entry: dict, *, plan_of=None) -> str | None:
    """扫描记录沿用原片。导入记录按技能卡和获得模式归属，赠送回忆不在模式筛选内。"""
    recorded = entry.get("slice")
    if recorded in SLICES:
        return recorded
    if entry.get("gift"):
        return None
    card_id = (entry.get("card") or {}).get("card_id")
    if not card_id:
        return None
    mode = entry.get("produce")
    if mode not in PRODUCES:
        from .modes import family

        mode = family(entry.get("produce_id"))
    code = (plan_of or _card_plan)(card_id)
    if mode in PRODUCES:
        for group, plan_code in PLAN_CODES.items():
            if code == plan_code:
                return slice_key(group, mode)
    return None


def enabled() -> bool:
    """显式开关优先，其次读调用方指定的设置目录。独立运行默认开启。"""
    from agent.production import preferences

    value = preferences.get(SWITCH, "").strip()
    if value:
        return value.lower() in {"on", "true", "1", "yes"}
    from agent.production.paths import formation_root

    directory = formation_root()
    try:
        options = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return not (isinstance(options, dict) and options.get("memory_slices_off"))
