"""Translate the saved formation and catalog rows into an unshuffled GE opening."""

from functools import cache
from collections import Counter

from .stage import catalog


@cache
def official_cards():
    return {(row["id"], row["upgradeCount"]): row for row in catalog().master.rows("ProduceCard")}


@cache
def branch_labels():
    """Use master descriptions, or the equivalent local label for numeric growth."""
    master = catalog().master
    return customization_labels(master.rows("ProduceCardGrowEffect"), master.rows("ProduceCardCustomize"))


def customization_labels(growth, customizations):
    """Use the same branch labels for the staged catalog and the loaded master."""
    names = {
        "ParameterBuffTurnAdd": "好調+", "BlockAdd": "元気+", "CostReduce": "コスト値-",
        "ReviewAdd": "好印象+", "AggressiveAdd": "やる気+",
        "LessonAdd": "パラメータ+", "StaminaConsumptionDownTurnAdd": "消費体力減少+",
        "LessonBuffAdd": "集中+", "LessonCountAdd": "パラメータ上昇回数+", "FullPowerPointAdd": "全力値+",
        "CostLessonBuffReduce": "集中コスト値-", "CostPenetrateReduce": "体力消費コスト値-", "EffectChange": "効果変更",
        "LessonDependBlockAdd": "元気分パラメータ+", "LessonDependExamReviewAdd": "好印象分パラメータ+",
    }
    grows = {row["id"]: row["effectType"].removeprefix("ProduceCardGrowEffectType_")
             for row in growth}
    labels = {}
    for row in customizations:
        if row["customizeCount"] != 1:
            continue
        effects = row["produceCardGrowEffectIds"]
        kind = grows.get(effects[0]) if effects else None
        labels[row["id"]] = row["description"] or names.get(kind)
    return labels


def branch_order(local, official, *, names=None):
    # Correct a permutation only when every option on this card has a unique
    # counterpart. Missing or repeated labels leave the original order intact.
    names = branch_labels() if names is None else names
    labels = [names.get(key) for key in official]
    if len(set(local)) == len(local) and set(local) == set(labels):
        by_label = dict(zip(labels, official, strict=True))
        official = [by_label[name] for name in local]
    return official


@cache
def _customizations():
    return {(row["id"], row["customizeCount"]): row["produceCardGrowEffectIds"]
            for row in catalog().master.rows("ProduceCardCustomize")}


@cache
def _gimmick_sizes():
    return Counter(row["id"] for row in catalog().master.rows("ProduceExamGimmickEffectGroup")
                   if row["produceExamEffectId"])


def _card(slot, card):
    key = card["id"], card["upgrade_count"]
    if key not in official_cards():
        raise ValueError(f"第 {slot + 1} 张技能卡身份或强化等级无效")
    row = official_cards()[key]
    custom = {entry["id"]: entry["customize_count"] for entry in card.get("customizes", [])}
    options = row["produceCardCustomizeIds"]
    if custom.keys() - set(options):
        raise ValueError(f"第 {slot + 1} 张技能卡定制分支不匹配")
    grows = []
    for branch in options:
        if branch not in custom:
            continue
        effects = _customizations().get((branch, custom[branch]))
        if effects is None:
            raise ValueError(f"第 {slot + 1} 张技能卡定制次数无效")
        grows.extend(effects)
    instance = dict(id=key[0], guid=f"card-tower-{slot:03d}", upgradeCount=key[1], baseUpgradeCount=key[1],
                    customizeCount=sum(custom.values()), customizeGrowEffectIds=grows)
    return instance, row["isInitial"] or "g_effect-initial_add" in grows


def card_name(face):
    return official_cards()[tuple(face)]["name"]


def build_setup(document):
    _, setup, initial = checked_setup(document)
    return setup, initial


def checked_setup(document):
    """Build the opening and return the same stage used to validate this document."""
    source = catalog()
    stage = source.validate(document)
    # Keep the shared catalog's weight rounding and star-condition parser. No
    # exam state is constructed here. The worker handles all draws and effects.
    from gakumas_exam.newgame import turn_counts

    from agent.production.search.tower import objective

    master = source.master
    rules = document["exam"]
    config = master.battle_config(rules["produce_exam_battle_config_id"])
    turns = config["turn"]
    if turns <= 3 or config["isStaticTurnParameterType"]:
        raise ValueError("当前关卡的回合日程需要独立适配")
    columns = source.tables.COLUMNS
    weights = {i: config[field] for i, field in enumerate(columns, 1)}
    order, counts = turn_counts(turns, weights)
    rivals = master.npc_group(rules["produce_exam_battle_npc_group_id"])
    if not rivals:
        raise ValueError("缺少对手数据，无法确定开局牌序")
    cards = [_card(i, card) for i, card in enumerate(document["produce_cards"])]
    bonuses = document["score_bonus_permils"]
    setting = master.rows("ExamSetting")[0]
    gimmick = rules["produce_exam_gimmick_effect_group_id"]
    opening = dict(
        planType=source.idols[document["idol_card_id"]]["planType"],
        hostedAudition=True, strict=True, startTurn=1, skipInitialTurnStart=False,
        drawPerTurn=3, playPerTurn=1, turnEndStaminaRecovery=setting["examTurnEndRecoveryStamina"],
        rules={"handLimit": setting["handLimit"]}, parameterRouting="turn", extendLastTurnTarget=True,
        stamina=document["starting_stamina"], maxStamina=document["max_stamina"],
        attributePermils={field: bonuses[str(i)] for i, field in enumerate(columns, 1)},
        deck=[card for card, _ in cards], initialHand=[],
        items=[{"id": item} for item in document["produce_item_ids"]], drinks=document.get("drink_ids", []),
    )
    settings = dict(opening=opening, order=order, counts=counts, npc_draws=turns * len(rivals),
                    objective=objective(document, rivals=[row["scoreMax"] for row in rivals]),
                    gimmick=gimmick, effect_count=_gimmick_sizes()[gimmick])
    return stage, settings, tuple(initial for _, initial in cards)
