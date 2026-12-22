"""Read a Tower formation without changing any selected memories."""

import re
import csv
import json
import time
import unicodedata
from types import SimpleNamespace
from functools import lru_cache
from collections import defaultdict

import cv2
import numpy as np

from agent.route.customization import CustomizationCatalog
from agent.utils.runtime_paths import resolve_runtime_path
from agent.arena_winrate.catalog import ArenaCatalogError
from agent.arena_winrate.card_cost import GenericCostReferenceGallery
from agent.live_decision.hiro_runtime import hiro_module
from agent.live_decision.hiro_maa_exam import confirmed_tower_job
from agent.live_decision.idol_road_maa import _data, read_exam_card_catalog
from agent.live_decision.idol_road_battle import IdolRoadLoadout
from agent.live_decision.idol_road_native import TowerCardCatalog
from agent.arena_winrate.customization_badge import measure_customization_badge, stable_customization_badge_presence
from agent.live_decision.idol_road_formation import (
    _PLANS,
    FormationCard,
    FormationOverview,
    read_formation_deck,
    read_formation_items,
    formation_deck_at_edge,
    resolve_formation_idol,
    read_formation_overview,
    formation_idol_from_card,
    has_fourth_formation_memory,
    load_formation_thumbnail_matcher,
    read_formation_fixed_item_assets,
)
from agent.live_decision.idol_road_card_rules import bind_tower_stage
from agent.live_decision.idol_road_navigation import tower_game_day, tower_entry_header

from .setup import build_setup
from .stage import StageReading, catalog, read_parameters
from .store import fingerprint


@lru_cache(maxsize=1)
def _customization_catalog():
    return CustomizationCatalog.load(_data("skill_cards.csv"), _data("customizations.json"))


def customizations():
    return _customization_catalog().identity_catalog


@lru_cache(maxsize=1)
def memory_items():
    with _data("p_items.csv").open(encoding="utf-8-sig", newline="") as stream:
        return tuple(row for row in csv.DictReader(stream) if row["mode"] == "stage")


@lru_cache(maxsize=3)
def _memory_item_ids(plan):
    """Use the same icon, plan and grade as the slot reader, including legacy numeric IDs."""
    local = {row["id"]: (row["plan"], row["upgraded"] == "TRUE") for row in memory_items()}
    by_asset = defaultdict(set)
    for row in catalog().master.rows("ProduceItem"):
        if row["id"].startswith("pitem_tower_"):
            continue
        if row["planType"] == "ProducePlanType_Common" or _PLANS.get(row["planType"]) == plan:
            by_asset[row["assetId"], row["isUpgraded"]].add(row["id"])
    options = defaultdict(set)
    for entry in json.loads((_data("hif_item_icons") / "crosswalk.json").read_bytes()):
        key = str(entry["business_id"])
        kind, upgraded = local.get(key, (entry.get("plan"), entry.get("upgraded")))
        if kind not in ("free", plan.value.lower()) or type(upgraded) is not bool:
            continue
        ids = by_asset[entry["asset_name"], upgraded]
        options[key].update(ids if key.isdecimal() else ids & {key})
    return {key: next(iter(ids)) for key, ids in options.items() if len(ids) == 1}


def item_ids(image, plan):
    slots = read_formation_items(image, _data("hif_item_icons"), memory_items(), plan, fixed_items=())
    ids = _memory_item_ids(plan)
    for index, slot in enumerate(slots, 1):
        if slot not in ids:
            raise ValueError(f"编成 P 道具无法唯一匹配，槽位 {index}")
    return [ids[slot] for slot in slots]


def tooltip(image):
    white = cv2.inRange(image[:690], (249, 249, 249), (255, 255, 255))
    boxes = cv2.connectedComponentsWithStats(white)[2][1:]
    found = [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in boxes
             if 340 <= w <= 360 and h >= 95 and area > 22000 and y + h <= 680]
    return found[0] if len(found) == 1 else None


def tooltip_text(rows, box):
    left, top, width, height = box
    lines = []
    for row in rows:
        x, y, w, h = row.box
        if left <= x + w / 2 <= left + width and top <= y + h / 2 <= top + height:
            lines.append((y // 10, x, row.text))
    return "\n".join(text for _, _, text in sorted(lines))


def _compact(text):
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", text)).replace("顏", "顔")


@lru_cache(maxsize=1)
def _cost_gallery():
    directory = "resource/base/model/embedding/arena_card_cost_reference"
    return GenericCostReferenceGallery.load(resolve_runtime_path("assets/" + directory, directory))


def _cost_values(business_id, frames, box):
    hypotheses = customizations().generic_cost_hypotheses(business_id)
    if not hypotheses:
        return None
    gallery = _cost_gallery()
    readings = [gallery.measure(frame, box, card_id=business_id, allowed_values=hypotheses) for frame in frames]
    return tuple(row.value if row.status == "MEASURED" else None for row in readings)


@lru_cache(maxsize=None)
def _master_rows(table):
    return {row["id"]: row for row in catalog().master.rows(table)}


@lru_cache(maxsize=1)
def _growth_steps():
    grows = _master_rows("ProduceCardGrowEffect")
    rows = catalog().master.rows("ProduceCardCustomize")
    labels = {r["id"]: r["description"].replace(r"\n", "") for r in rows if r["customizeCount"] == 1}
    # The first effect names the branch. setup._card applies every effect at
    # the chosen tier, including compound edits and both ticks of a timer.
    return {(row["id"], row["customizeCount"]): (labels.get(row["id"]), grows[ids[0]])
            for row in rows if (ids := row["produceCardGrowEffectIds"]) and ids[0] in grows}


# These are the same growth fields in the local effect DSL and in Hiro's master.
_GROWTH_FIELDS = {
    "LessonAdd": "score", "LessonCountAdd": "scoreTimes", "BlockAdd": "genki",
    "ParameterBuffTurnAdd": "goodConditionTurns", "LessonBuffAdd": "concentration",
    "ReviewAdd": "goodImpressionTurns", "AggressiveAdd": "motivation", "FullPowerPointAdd": "fullPowerCharge",
    "ParameterBuffMultiplePerTurnAdd": "perfectConditionTurns", "StaminaConsumptionDownTurnAdd": "halfCostTurns",
    "LessonDependExamReviewAdd": "scoreByGoodImpressionTurns", "LessonDependBlockAdd": "scoreByGenki",
    "LessonDependExamCardPlayAggressiveAdd": "scoreByMotivation", "CostReduce": "cost",
}
_CHANGE_TYPES = {
    "PlayTriggerChange": "条件変更", "PlayEffectTriggerChange": "条件変更",
    "EffectAdd": "効果追加", "EffectChange": "効果変更", "CardStatusEnchantChange": "成長変更",
    "PlayMovePositionTypeChange": "レッスン中1回の制限削除",
}


def _matches_growth(option, level, description, grow):
    kind = grow["effectType"].removeprefix("ProduceCardGrowEffectType_")
    field = _GROWTH_FIELDS.get(kind)
    if field is None and kind.startswith("Cost") and kind.endswith("Reduce"):
        field = "typedCost"
    if field:
        values = re.findall(rf"g\.{field}\+=([\d.]+)", option["effects"])
        scale = 1000 if field.startswith("scoreBy") else 1
        return level <= len(values) and float(values[level - 1]) * scale == grow["value"]
    if kind == "InitialAdd":
        return option["forceInitialHand"]
    label = description or _CHANGE_TYPES.get(kind)
    if not label or _compact(label) != _compact(option["name"]):
        return False
    if kind == "EffectAdd":
        action = option["actions"] or option["effects"]
        effect = _master_rows("ProduceExamEffect")[grow["playProduceExamEffectId"]]
        if action.startswith("at:turn ") != (effect["effectType"] == "ProduceExamEffectType_ExamEffectTimer"):
            return False
        if "target:held" in action or "target:hand" in action:
            zone = "hold" if "target:held" in action else "hand"
            return effect["produceCardSearchId"] == "p_card_search-" + zone
    return True


def _official_branch(card, option, level):
    # Prices can change without changing the applied effect. Only the selected
    # level and this card's offered branches participate in the join.
    matches = [branch for branch in card["produceCardCustomizeIds"]
               if (step := _growth_steps().get((branch, level))) and _matches_growth(option, level, *step)]
    if len(matches) != 1:
        raise ValueError("技能卡定制分支与主数据未唯一对应")
    return matches[0]


_TRIGGER_PATTERNS = {
    "LessonBuffUp": r"集中が(\d+)以上", "ParameterBuffUp": r"好調が(\d+)ターン以上",
    "ReviewUp": r"好印象が(\d+)以上", "BlockUp": r"元気が(\d+)以上",
}


def _visible_value(effect_id):
    effects = _master_rows("ProduceExamEffect")
    effect = effects.get(effect_id)
    if not effect:
        return None
    if effect["produceExamStatusEnchantId"]:
        enchant = _master_rows("ProduceExamStatusEnchant").get(effect["produceExamStatusEnchantId"])
        if not enchant or len(enchant["produceExamEffectIds"]) != 1:
            return None
        effect = effects[enchant["produceExamEffectIds"][0]]
    if effect["effectType"] == "ProduceExamEffectType_ExamLessonDependExamReview":
        return r"好印象の(\d+)%分", effect["effectValue1"] / 10
    return None


def _visible_change(grow):
    """Derive the unchanged and final numbers from the actual master targets."""
    if grow["effectType"] == "ProduceCardGrowEffectType_EffectChange":
        targets = grow["targetPlayProduceExamEffectIds"]
        if len(targets) != 1:
            return None
        old, new = _visible_value(targets[0]), _visible_value(grow["playProduceExamEffectId"])
        if old and new and old[0] == new[0]:
            return old[0], old[1], new[1]
    targets = grow["targetPlayEffectProduceExamTriggerIds"]
    if len(targets) == 1:
        triggers = _master_rows("ProduceExamTrigger")
        before = triggers[targets[0]]
        after = triggers.get(grow["playProduceExamTriggerId"] or grow["playEffectProduceExamTriggerId"])
        kinds = before["fieldStatusTypes"]
        if after and len(kinds) == 1 and kinds == after["fieldStatusTypes"]:
            pattern = _TRIGGER_PATTERNS.get(kinds[0].removeprefix("ProduceExamFieldStatusType_"))
            if pattern and len(before["fieldStatusValues"]) == len(after["fieldStatusValues"]) == 1:
                return pattern, before["fieldStatusValues"][0], after["fieldStatusValues"][0]
    return None


def _exclusive_change(card, text, count):
    """Resolve single-choice threshold/effect changes even on older shared readers."""
    if card["maxCustomizeCount"] != 1 or len(card["produceCardCustomizeIds"]) < 2:
        return None
    changes = {}
    for branch in card["produceCardCustomizeIds"]:
        step = _growth_steps().get((branch, 1))
        change = _visible_change(step[1]) if step else None
        if not change:
            return None
        changes[branch] = change
    compact = _compact(text)
    selected = []
    for branch, (pattern, old, new) in changes.items():
        values = {int(value) for value in re.findall(pattern, compact)}
        # One confirmed badge and one exact changed value identify the edit.
        # An omitted unchanged line is not a contradiction or a positive match.
        if not values and count == 1:
            continue
        if values == {new}:
            selected.append(branch)
        elif values != {old}:
            raise ValueError("卡片定制数值缺失或冲突")
    if len(selected) != 1:
        raise ValueError("无法唯一核对卡片详情中的定制数值")
    return selected[0]


def _detail_catalog(business_id, card):
    """Use the master amount for direct numeric additions in this tooltip only."""
    local = _customization_catalog()
    options = [local.options[str(key)] for key in local.identity_catalog.available_customization_ids(business_id)]
    edits = {}
    for branch in card["produceCardCustomizeIds"]:
        step = _growth_steps().get((branch, 1))
        if not step or step[1]["effectType"] != "ProduceCardGrowEffectType_EffectAdd":
            continue
        label, grow = step
        effect = _master_rows("ProduceExamEffect").get(grow["playProduceExamEffectId"])
        if not effect or not effect["effectValue1"]:
            continue
        # Only a plain addition has the same semantics as a scalar DSL increment.
        kind = effect["effectType"].removeprefix("ProduceExamEffectType_Exam")
        field = _GROWTH_FIELDS.get(kind + "Add")
        if not field:
            continue
        for option in options:
            if option["name"] == label and re.fullmatch(rf"{field}\+=\d+", option["actions"]):
                action = f'{field}+={effect["effectValue1"]}'
                if action != option["actions"]:
                    edits[option["id"]] = dict(option, actions=action)
    if not edits:
        return local
    # Keep the shared reader and its other cards untouched.
    return CustomizationCatalog([local.cards[str(business_id)]], [edits.get(o["id"], o) for o in options])


def resolve_customizations(business_id, card, text, count, cost_values=None):
    if _compact(card["name"]) not in {_compact(line) for line in text.splitlines()}:
        raise ValueError(f"卡片标题与 {card['name']} 不符")
    choice = _exclusive_change(card, text, count)
    if choice:
        if count not in (1, None):
            raise ValueError("技能卡定制次数与主数据不一致")
        return [{"id": choice, "customize_count": 1}]
    local = _detail_catalog(business_id, card)
    resolver = local.identity_catalog
    if count is None and cost_values is not None:
        resolved = resolver.resolve_effective_customizations_with_generic_cost_evidence(
            business_id, text, generic_cost_frame_values=cost_values)
    elif count is None:
        resolved = resolver.resolve_effective_customizations_without_badge_count(business_id, text)
    else:
        resolved = resolver.resolve_effective_customizations(business_id, text, expected_count=count)
    if cost_values is not None:
        resolver.certify_card_face_generic_cost(business_id, resolved=resolved, frame_values=cost_values)
    total = sum(resolved.values())
    if not resolved or total > (card["maxCustomizeCount"] or 1) or (count is not None and total != count):
        raise ValueError("技能卡定制次数与主数据不一致")
    return [{"id": _official_branch(card, local.options[key], level), "customize_count": level}
            for key, level in resolved.items()]


def _badge_digit(image, box):
    digits = hiro_module("vision.digits")
    x, y = box[:2]
    mask = cv2.inRange(image[y + 60:y + 78, x + 34:x + 48], (190, 215, 190), (255, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    values = []
    for i, (left, top, width, height, _) in enumerate(stats[1:], 1):
        if height < 8 or width > height:
            continue
        glyph = labels[top:top + height, left:left + width] == i
        confidence, char = digits._best_char(digits._scale(glyph))
        if confidence >= .59 and char and char.isdigit() and char != "0":
            values.append(int(char))
    return values[0] if len(values) == 1 else None


def badge_count(frames, box):
    evidence = tuple(measure_customization_badge(frame, box) for frame in frames)
    presence = stable_customization_badge_presence(evidence, required_frames=len(frames))
    if presence.state.value == "CONFIDENT_ZERO":
        return 0
    if presence.state.value != "DETAIL_CANDIDATE":
        raise ValueError("无法确认定制标记，卡组可能仍在滚动")
    digits = {_badge_digit(frame, box) for frame in frames}
    return digits.pop() if len(digits) == 1 else None


def same_grid(image, reference):
    if image.shape != reference.shape or tooltip(image) is not None:
        return False
    region = np.s_[365:650, 14:693]
    return cv2.absdiff(image[region], reference[region]).mean() < 2.5


def read_detail(battle, reference, box, business_id, card, count, cost_values):
    x, y, w, h = box
    if not same_grid(battle.capture(), reference):
        raise ValueError("打开详情前卡组位置改变")
    confirmed_tower_job(battle.click((x + w // 2, y + h // 2), purpose="tower-card-detail"))
    image = battle.poll(lambda frame: frame if tooltip(frame) else None, "tower-card-tooltip", duration=4)
    try:
        for attempt in range(3):
            rect = tooltip(image)
            if not rect:
                raise ValueError("定制详情提前关闭")
            if attempt == 0:
                rows = battle.ocr(image)
            elif attempt == 1:
                rows = battle.ocr(image, roi=rect)
            else:
                # The shared SIMD recognizer can omit a short last line.
                # Re-read the very same tooltip through Maa's OCR model.
                detail = battle.recognition("IdolRoadOCR", image, {
                    "recognition": "OCR", "roi": list(rect), "expected": ".+",
                })
                rows = detail.filtered_results if detail else ()
            text = tooltip_text(rows, rect)
            try:
                return resolve_customizations(business_id, card, text, count, cost_values)
            except (ArenaCatalogError, ValueError) as error:
                if attempt == 2:
                    raise ValueError(f"无法确认「{card['name']}」的定制，已停止挑战") from error
                time.sleep(.16)
                image = battle.capture()
    finally:
        if tooltip(battle.capture()) is not None:
            confirmed_tower_job(battle.click((702, 22), purpose="tower-close-card-detail"))
            battle.poll(lambda frame: same_grid(frame, reference) or None, "tower-restore-deck", duration=5)


@lru_cache(maxsize=3)
def gallery_faces(plan):
    """Join source CSV or packaged gallery metadata to one official ID and exact grade."""
    matcher = load_formation_thumbnail_matcher()
    source_forms = {}
    if any("internal_id" not in row for row in matcher.cards.values()):
        # The source checkout omits the generated release crosswalk. Use the same
        # native table join as the in-battle reader, never a positional ID guess.
        reader = TowerCardCatalog(SimpleNamespace(cards=read_exam_card_catalog(plan, native=True)))
        source_forms = {int(ids[0]): face for face, ids in reader.cards.items()
                        if len(ids) == 1 and ids[0].isdecimal()}
    result = {}
    for cid, row in matcher.cards.items():
        if row["plan"] not in ("free", plan.value.lower()):
            continue
        if type(row["upgraded"]) is not bool:
            continue
        grade = int(row["upgraded"])
        face = (row["internal_id"], grade) if "internal_id" in row else source_forms.get(cid)
        master = official_cards().get(face)
        if master is None or face[1] != grade:
            continue
        expected = "free" if master["planType"] == "ProducePlanType_Common" else plan.value.lower()
        if row["plan"] != expected or (expected != "free" and _PLANS.get(master["planType"]) != plan):
            continue
        if "internal_id" in row and row.get("asset_id") != master["assetId"]:
            continue
        result[cid] = face
    return result


def read_cards(battle, image, plan, *, fourth, bottom, report):
    matcher = load_formation_thumbnail_matcher()
    forms = gallery_faces(plan)
    boxes = []

    def identify(frame, box, upgraded, column):
        boxes.append(box)
        return matcher.identify(frame, box, upgraded, plan, column)

    cards = read_formation_deck(image, identify, with_fourth=fourth, after_scroll=bottom)
    frames = [image]
    for _ in range(2):
        time.sleep(.12)
        frames.append(battle.poll(lambda frame: frame if same_grid(frame, image) else None, "tower-grid-stable", duration=4))
    result = []
    for card, box in zip(cards, boxes, strict=True):
        if card.card_id is None:
            raise ValueError(f"未识别第 {card.row + 1} 行第 {card.column + 1} 张卡")
        business_id = int(card.card_id)
        face = forms.get(business_id)
        if face is None or face[1] != int(card.upgraded):
            raise ValueError(f"第 {card.row + 1} 行第 {card.column + 1} 张卡与主数据不匹配，请核对卡片及强化等级")
        row = official_cards()[face]
        entry = {"id": face[0], "upgrade_count": face[1]}
        count = badge_count(frames, box)
        if count != 0:
            report(f"核对第 {card.row + 1} 行第 {card.column + 1} 张卡 {row['name']} 的定制")
            costs = _cost_values(business_id, frames, box)
            entry["customizes"] = read_detail(battle, image, box, business_id, row, count, costs)
        result.append(entry)
    return result


@lru_cache(maxsize=1)
def official_cards():
    return {(row["id"], row["upgradeCount"]): row for row in catalog().master.rows("ProduceCard")}


def read_formation(battle, *, target, layer, report):
    # This proof lives only on the current Maa battle. Imported JSON cannot supply it.
    battle._observed_formation = None
    day = tower_game_day()

    def visible(frame):
        if tower_entry_header(frame) is not None:
            return None
        rows = battle.formation_ocr(frame)
        overview = read_formation_overview(rows)
        if overview and overview.layer and (not layer or overview.layer == layer):
            return frame, rows, overview
        return None

    _, _, overview = battle.poll(visible, "tower-read-formation")
    layer = overview.layer
    if overview.page == 2:
        battle.show_page(overview.previous_page, 1)
    # The page header can become readable while the item tiles are still fading in.
    first, rows, overview = battle.poll(visible, "tower-formation-confirm")
    if overview.page != 1 or not overview.max_stamina or not overview.turns or not overview.multiplier_permils:
        raise ValueError("未能确认编成页的体力、回合数或三维倍率")
    source = catalog()
    master = source.master
    idol = resolve_formation_idol(overview, characters=master.rows("Character"), idol_cards=source.idols.values(),
                                  initial_decks=master.rows("ExamInitialDeck"))
    if not idol or not idol.initial_cards:
        raise ValueError("无法确定主回忆身份及基础卡组")
    character = source.idols[idol.idol_card_id]["characterId"]
    if target and _compact(target) != _compact(source.names[character]):
        raise ValueError("编成中的偶像与指定目标不一致")
    report(f"识别 {source.names[character]} 第 {overview.layer} 层，{overview.turns} 回合")
    for attempt in range(3):
        try:
            fixed = read_formation_fixed_item_assets(first, _data("hif_item_icons"))
            memory = item_ids(first, idol.plan)
            break
        except ValueError as error:
            if attempt == 2:
                raise ValueError("无法确认编成中的 P 道具，已停止挑战") from error
            report("正在重新核对编成中的 P 道具")
            time.sleep(.3)
            first, rows, fresh = battle.poll(visible, "tower-formation-recheck")
            if fresh != overview:
                raise ValueError("重读道具期间编成发生变化") from error
    _, mechanic, _ = source.idol_key(idol.idol_card_id)
    variants = master.gimmick_variants("tower_001", mechanic, overview.layer)
    observed = None
    if len(variants) > 1:
        timeline = battle.inspect_formation_effects(first, overview.layer)
        observed = bind_tower_stage(overview.layer, timeline) if timeline else None
        if timeline and not observed:
            raise ValueError("场地效果无法匹配主数据")
    stage = source.resolve(StageReading(idol.idol_card_id, overview.layer, overview.turns, overview.multiplier_permils,
                                        read_parameters(rows), observed.identity if observed else None, fixed))
    image = battle.show_page(overview.next_page, 2)
    if tower_entry_header(image) is not None:
        raise ValueError("编成页被弹窗遮挡，已停止挑战")
    second = read_formation_overview(battle.formation_ocr(image))
    if not second or second.page != 2 or second.layer != stage.layer:
        raise ValueError("卡组页楼层与编成页不一致")
    if any(view.recommended_plan not in (None, idol.plan) for view in (overview, second)):
        raise ValueError("主回忆与编成页计划不一致")
    fourth = has_fourth_formation_memory(image)
    if fourth:
        image = battle.scroll_formation_deck(False, swipe=not formation_deck_at_edge(image, False))
    cards = read_cards(battle, image, idol.plan, fourth=fourth, bottom=False, report=report)
    if fourth:
        bottom = battle.scroll_formation_deck(True)
        cards.extend(read_cards(battle, bottom, idol.plan, fourth=True, bottom=True, report=report))
    if not cards:
        raise ValueError("编成中没有有效技能卡")
    cards.extend({"id": cid, "upgrade_count": up} for cid, up in idol.initial_cards)
    document = {
        "schema": "gkms.exam_loadout.v1", "produce_id": "tower", "round": "final",
        "tower_id": stage.tower_id, "layer": stage.layer, "mechanic": stage.mechanic,
        "idol_card_id": idol.idol_card_id, "max_stamina": overview.max_stamina, "starting_stamina": overview.max_stamina,
        "score_bonus_permils": dict(zip(("1", "2", "3"), overview.multiplier_permils, strict=True)),
        "produce_cards": cards, "produce_item_ids": memory + list(stage.fixed), "drink_ids": [], "exam": stage.exam(),
    }
    if source.validate(document) != stage or day != tower_game_day():
        raise ValueError("读取期间楼层绑定或游戏日已改变")
    battle._observed_formation = (day, fingerprint(document))
    return document


def recheck_formation(battle, document, *, report):
    """Re-read both pages after planning. A matching floor alone cannot authorize a challenge."""
    battle._observed_formation = None
    source = catalog()
    source.validate(document)
    day = tower_game_day()
    expected = fingerprint(document)
    target = source.names[source.idols[document["idol_card_id"]]["characterId"]]
    current = read_formation(battle, target=target, layer=document["layer"], report=report)
    if day != tower_game_day() or fingerprint(current) != expected:
        battle._observed_formation = None
        raise ValueError("挑战前编成已改变，请重新识别并保存编成")


def prepare_battle(battle, engine):
    """Prepare the reader only after an exact binding or a current, in-memory formation read."""
    doc = engine.document
    source = catalog()
    stage = source.validate(doc)
    observed = getattr(battle, "_observed_formation", None)
    if observed is not None and observed != (tower_game_day(), fingerprint(doc)):
        raise ValueError("当前编成与保存的编成不符")
    if not stage.config_bound and observed is None:
        raise ValueError("楼层配置尚未绑定，请先实读当前编成")
    row = source.idols[doc["idol_card_id"]]
    idol = formation_idol_from_card(row, source.master.rows("ExamInitialDeck"))
    if (idol is None or engine.turns != source.master.battle_config(stage.config)["turn"]
            or tuple(engine.faces) != tuple((card["id"], card["upgrade_count"]) for card in doc["produce_cards"])):
        raise ValueError("试算的楼层回合或牌序与编成不符")
    # Faces alone cannot distinguish two copies with different growth effects.
    if build_setup(doc) != (engine.setup, engine.initial):
        raise ValueError("试算的定制、道具或开局配置与编成不符")
    overview = FormationOverview(doc["layer"], source.names[row["characterId"]], row["name"], engine.turns,
                                 tuple(doc["score_bonus_permils"][str(i)] for i in (1, 2, 3)),
                                 doc["max_stamina"], 2, None, None, idol.plan)
    matcher = load_formation_thumbnail_matcher()
    battle.formation_matcher = matcher
    aliases = defaultdict(list)
    for key, face in gallery_faces(idol.plan).items():
        aliases[face].append(str(key))
    cards = []
    if not idol.initial_cards or tuple(engine.faces[-len(idol.initial_cards):]) != idol.initial_cards:
        raise ValueError("基础卡组与主回忆不符")
    for i, face in enumerate(engine.faces[:-len(idol.initial_cards)]):
        forms = aliases[face]
        if len(forms) != 1:
            raise ValueError(f"无法确定 {engine.name(face)} 的图像编号")
        cards.append(FormationCard(i // 6, i % 6, forms[0], bool(face.upgrade)))
    loadout = IdolRoadLoadout(overview, idol, tuple(cards))
    battle.prepare("recorded", cached=(loadout, {}, doc["produce_item_ids"], doc["exam"]["produce_exam_gimmick_effect_group_id"]))
    if len(battle.deck_ids) != len(engine.faces) or any(
            cid not in battle.card_catalog.cards.get(face, ())
            for cid, face in zip(battle.deck_ids, engine.faces, strict=True)):
        raise ValueError("编成图像与考试卡牌编号或强化等级不符")
    battle.hiro_policy_route = True
