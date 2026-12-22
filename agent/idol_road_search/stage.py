"""Resolve the visible stage against the pinned Hiro master, including unbound layers."""

import re
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass

from agent.live_decision.hiro_runtime import hiro_module

EFFECTS = {
    "ExamParameterBuff": ("exam_parameter_buff", 2),
    "ExamLessonBuff": ("exam_lesson_buff", 10),
    "ExamReview": ("exam_review", 31),
    "ExamCardPlayAggressive": ("exam_card_play_aggressive", 42),
    "ExamConcentration": ("exam_concentration", 45),
    "ExamFullPower": ("exam_full_power", 47),
}


@dataclass(frozen=True)
class StageReading:
    idol_card_id: str
    layer: int
    turns: int
    multipliers: tuple[int, int, int]
    parameters: tuple[int, int, int] | None
    gimmick: str | None
    item_assets: tuple[str, ...]


@dataclass(frozen=True)
class Stage:
    tower_id: str
    layer: int
    mechanic: str
    effect_type: int
    config: str
    gimmick: str
    npc_group: str
    fixed: tuple[str, ...]
    config_bound: bool

    def exam(self):
        return {
            "exam_effect_type": self.effect_type,
            "produce_exam_battle_config_id": self.config,
            "produce_exam_gimmick_effect_group_id": self.gimmick,
            "produce_exam_battle_npc_group_id": self.npc_group,
            "produce_item_ids": list(self.fixed),
        }


def read_parameters(rows):
    """Parameter totals are to the left of the three percentages on formation page one."""
    result = []
    for center in (401, 458, 519):
        matches = set()
        for row in rows:
            x, y, width, height = row["box"]
            if not (508 <= x + width / 2 <= 588 and abs(y + height / 2 - center) <= 17):
                continue
            number = re.fullmatch(r"[○◎〇×△Oo]?([0-9]{1,5})", row["text"].replace(",", "").strip())
            if number:
                matches.add(int(number[1]))
        if len(matches) != 1:
            return None
        result.append(matches.pop())
    return tuple(result)


@lru_cache(maxsize=1)
def catalog():
    return StageCatalog(hiro_module("bench_bridge.tower"))


class StageCatalog:
    def __init__(self, tables):
        self.tables = tables
        master = self.master = tables.master()
        self.layers = {(row["towerId"], row["layerNumber"]) for row in master.rows("TowerReset")}
        self.idols = {row["id"]: row for row in master.rows("IdolCard")}
        self.fixed_assets = {row["id"]: row["assetId"] for row in master.rows("ProduceItem")
                             if row["id"].startswith("pitem_tower_")}
        self.configs = [row for row in master.rows("ProduceExamBattleConfig")
                        if row["id"].startswith("p_exam_battle_config-tower_")]
        self.names = {row["id"]: row["lastName"] + row["firstName"] for row in master.rows("Character")}

    def idol_key(self, idol_card_id):
        idol = self.idols.get(idol_card_id)
        if idol is None:
            raise ValueError("主回忆的偶像卡不存在")
        effect = idol["examEffectType"].removeprefix("ProduceExamEffectType_")
        if effect not in EFFECTS:
            raise ValueError("无法确定主回忆的偶像之路流派")
        return "tower_001-" + idol["characterId"], *EFFECTS[effect]

    def _config(self, family, reading, bound):
        known = (bound or {}).get("exam", {}).get("produce_exam_battle_config_id")
        possible = [row["id"] for row in self.configs if row["turn"] == reading.turns
                    and row["id"].startswith(f"p_exam_battle_config-{family}-")]
        if not known and reading.parameters is None:
            raise ValueError("未绑定楼层的战斗配置需要实读三维和倍率")
        if reading.parameters is not None:
            if len(reading.parameters) != 3 or any(type(n) is not int or n < 0 for n in reading.parameters):
                raise ValueError("战斗配置缺少完整的三维参数")
            possible = [key for key in possible if tuple(self.tables.score_bonus_permils(
                key, list(reading.parameters), self.master)) == reading.multipliers]
        if known:
            if known not in possible:
                raise ValueError("关卡绑定与编成页回合或三维倍率不符")
            return known
        if len(possible) != 1:
            raise ValueError(f"第 {reading.layer} 层战斗配置未唯一匹配，候选 {len(possible)}，请核对三维和倍率")
        return possible[0]

    def resolve(self, reading: StageReading) -> Stage:
        tower, mechanic, effect = self.idol_key(reading.idol_card_id)
        family = tower.split("-")[0]
        layer = reading.layer
        if type(layer) is not int or (tower, layer) not in self.layers:
            raise ValueError(f"找不到 {tower} 第 {layer} 层")
        if (type(reading.turns) is not int or reading.turns <= 0 or len(reading.multipliers) != 3
                or any(type(n) is not int or n <= 0 for n in reading.multipliers)):
            raise ValueError("回合或倍率不完整")
        bound = self.tables.layer_exam(tower, layer, mechanic)
        config = self._config(family, reading, bound)
        # Require independent evidence first. A known binding cannot disambiguate an unread screen.
        variants = self.master.gimmick_variants(family, mechanic, layer)
        matches = []
        for identity in variants:
            if reading.gimmick and identity != reading.gimmick:
                continue
            fixed = tuple(self.tables.stage_items_for(identity, family, mechanic, layer, self.master))
            if Counter(self.fixed_assets[item] for item in fixed) == Counter(reading.item_assets):
                matches.append((identity, fixed))
        if len(matches) != 1:
            raise ValueError(f"第 {layer} 层机关与固定道具未唯一匹配，候选 {len(matches)}")
        identity, fixed = matches[0]
        npc_group = f"p_npc_group-{tower}-{mechanic}-stage_{layer:03d}"
        return self._checked_stage(tower, layer, mechanic, effect, config, identity, npc_group, fixed, bound)

    def _checked_stage(self, tower, layer, mechanic, effect, config, gimmick, npc_group, fixed, bound):
        """Use the same Hiro binding for observations and archived formations."""
        known = (bound or {}).get("exam", {})
        if known.get("produce_exam_battle_config_id") not in (None, config):
            raise ValueError("战斗配置与当前偶像、楼层和流派的绑定不符")
        if known.get("produce_exam_gimmick_effect_group_id") not in (None, gimmick):
            raise ValueError("关卡机关与当前楼层绑定不符")
        if known.get("exam_effect_type") not in (None, effect):
            raise ValueError("考试效果与当前楼层绑定不符")
        if (npc_group != f"p_npc_group-{tower}-{mechanic}-stage_{layer:03d}"
                or known.get("produce_exam_battle_npc_group_id") not in (None, npc_group)
                or not self.master.npc_group(npc_group)):
            raise ValueError("对手组与当前楼层绑定不符")
        if known.get("produce_item_ids") is not None and Counter(known["produce_item_ids"]) != Counter(fixed):
            raise ValueError("固定道具与当前楼层绑定不符")
        # This flag describes the fixed Hiro record only. A current formation
        # can resolve the missing fields independently of that record.
        complete = all(known.get(key) is not None for key in (
            "produce_exam_battle_config_id", "produce_exam_gimmick_effect_group_id",
            "produce_exam_battle_npc_group_id", "produce_item_ids", "exam_effect_type",
        ))
        return Stage(tower, layer, mechanic, effect, config, gimmick, npc_group, tuple(fixed), complete)

    def observed_binding(self, stage: Stage):
        """Fill Hiro's rule-derived fields from an already observed, resolved stage."""
        row = self.tables.layer_exam(stage.tower_id, stage.layer, stage.mechanic)
        if not row or not row.get("rivals"):
            return None
        config = self.master.battle_config(stage.config)
        return dict(row, exam=stage.exam(), turns=config["turn"], source="formation",
                    criteria=[config[key] for key in self.tables.COLUMNS])

    def validate(self, document) -> Stage:
        """Check a loadout against the master. A document alone is not an observation."""
        if (document.get("produce_id") != "tower" or document.get("schema") != "gkms.exam_loadout.v1"
                or type(document["layer"]) is not int):
            raise ValueError("仅支持偶像之路编成 JSON")
        exam = document["exam"]
        tower, mechanic, effect = self.idol_key(document["idol_card_id"])
        layer = document["layer"]
        if ((tower, layer) not in self.layers or tower != document["tower_id"]
                or document["mechanic"] != mechanic or exam["exam_effect_type"] != effect):
            raise ValueError("存档楼层、偶像卡和流派不匹配")
        family = tower.split("-")[0]
        config = exam["produce_exam_battle_config_id"]
        if not any(row["id"] == config and row["id"].startswith(f"p_exam_battle_config-{family}-")
                   for row in self.configs):
            raise ValueError("存档战斗配置无效")
        gimmick = exam["produce_exam_gimmick_effect_group_id"]
        if gimmick not in self.master.gimmick_variants(family, mechanic, layer):
            raise ValueError("存档关卡机关无效")
        fixed = self.tables.stage_items_for(gimmick, family, mechanic, layer, self.master)
        items = document["produce_item_ids"]
        if (Counter(fixed) != Counter(exam["produce_item_ids"])
                or Counter(fixed) != Counter(item for item in items if item.startswith("pitem_tower_"))):
            raise ValueError("存档固定道具与机关不符")
        stage = self._checked_stage(tower, layer, mechanic, effect, config, gimmick,
                                    exam["produce_exam_battle_npc_group_id"], fixed,
                                    self.tables.layer_exam(tower, layer, mechanic))
        if set(document["score_bonus_permils"]) != {"1", "2", "3"}:
            raise ValueError("存档三维倍率缺失")
        if any(type(n) is not int or n <= 0 for n in document["score_bonus_permils"].values()):
            raise ValueError("存档三维倍率格式错误")
        if (type(document["starting_stamina"]) is not int or type(document["max_stamina"]) is not int
                or not 0 < document["starting_stamina"] <= document["max_stamina"]):
            raise ValueError("存档体力无效")
        if not 1 <= len(document["produce_cards"]) <= 64:
            raise ValueError("技能卡数量超出可识别范围")
        for row in document["produce_cards"]:
            if not isinstance(row["id"], str) or type(row["upgrade_count"]) is not int:
                raise ValueError("技能卡身份或强化次数无效")
            options = row.get("customizes", [])
            if len({entry["id"] for entry in options}) != len(options):
                raise ValueError("定制分支重复，请把次数写进同一分支")
            if any(type(entry["customize_count"]) is not int or entry["customize_count"] < 1 for entry in options):
                raise ValueError("无效的技能卡定制等级")
        return stage
