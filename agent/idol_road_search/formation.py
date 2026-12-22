"""Read a Tower formation without changing any selected memories."""

import re
import csv
import json
import time
import unicodedata
from types import SimpleNamespace
from functools import lru_cache
from itertools import permutations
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


def resolve_customizations(business_id, card, text, count, cost_values=None):
    if _compact(card["name"]) not in {_compact(line) for line in text.splitlines()}:
        raise ValueError(f"卡片标题与 {card['name']} 不符")
    # Tower evidence requires all three frames. The arena reader permits a majority.
    if cost_values is not None and (
        len(cost_values) != 3 or any(type(value) is not int or value < 0 for value in cost_values)
        or len(set(cost_values)) != 1
    ):
        raise ArenaCatalogError("卡面消耗需要三帧有效且一致")
    resolver = customizations()
    if count is None and cost_values is not None:
        resolved = resolver.resolve_effective_customizations_with_generic_cost_evidence(
            business_id, text, generic_cost_frame_values=cost_values)
    elif count is None:
        resolved = resolver.resolve_effective_customizations_without_badge_count(business_id, text)
    else:
        resolved = resolver.resolve_effective_customizations(
            business_id, text, expected_count=count)
    if cost_values is not None:
        # A missed optional effect line can otherwise falsely select a cost reduction.
        resolver.certify_card_face_generic_cost(business_id, resolved=resolved, frame_values=cost_values)
    total = sum(resolved.values())
    if not resolved or total > (card["maxCustomizeCount"] or 1) or (count is not None and total != count):
        raise ValueError("技能卡定制次数与主数据不一致")
    key = (business_id, card["id"], card["upgradeCount"])
    mapping = _customization_bindings().get(key, {})
    if not resolved.keys() <= mapping.keys():
        raise ValueError("技能卡定制分支与主数据未唯一对应")
    return [{"id": mapping[option], "customize_count": level} for option, level in resolved.items()]


@lru_cache(maxsize=1)
def _customization_bindings():
    """Join local options to master effects without assuming both lists use the same order."""
    steps = defaultdict(list)
    for row in catalog().master.rows("ProduceCardCustomize"):
        steps[row["id"]].append((row["customizeCount"], row["producePoint"], tuple(row["produceCardGrowEffectIds"])))
    # Distinct wrapper IDs can carry the same growth effects. Compare every level.
    profiles = {branch: tuple(sorted(rows)) for branch, rows in steps.items()}
    local = _customization_catalog()
    faces = {cid: face for plan in _PLANS.values() for cid, face in gallery_faces(plan).items()}
    candidates = []
    effects_by_option = defaultdict(list)
    options_by_effect = defaultdict(list)
    for cid, face in faces.items():
        branches = official_cards()[face]["produceCardCustomizeIds"]
        if not branches or len(set(branches)) != len(branches):
            continue
        try:
            rules = local.rules(str(cid))
        except ValueError:
            continue
        prices = {key: tuple(enumerate(levels, 1)) for key, (_, levels) in rules.items()}
        costs = {b: tuple((n, price) for n, price, _ in profiles.get(b, ())) for b in branches}
        if len(prices) != len(costs):
            continue
        # Check each set of equally priced options separately. A disputed effect
        # at a different price cannot silently replace the branch on this card.
        for levels in set(prices.values()):
            keys = tuple(k for k in rules if prices[k] == levels)
            group = tuple(b for b in branches if costs[b] == levels)
            if len(keys) != len(group):
                continue
            for key in keys:
                effects_by_option[key].append({profiles[b] for b in group})
            for b in group:
                options_by_effect[profiles[b]].append(set(keys))
            candidates.append(((cid, *face), keys, group))

    # Equal prices alone cannot distinguish e.g. 好印象 from やる気. Require
    # agreement across cards in at least one direction, with no contrary evidence.
    forward = {key: set.intersection(*sets) for key, sets in effects_by_option.items()}
    reverse = {effect: set.intersection(*sets) for effect, sets in options_by_effect.items()}

    def compatible(key, branch):
        effect = profiles[branch]
        options, effects = reverse[effect], forward[key]
        return bool(options or effects) and (not options or key in options) and (not effects or effect in effects)

    result = defaultdict(dict)
    for identity, keys, group in candidates:
        # A card offers at most three branches. Only keep a unique one-to-one assignment.
        matches = [dict(zip(keys, order, strict=True)) for order in permutations(group)
                   if all(compatible(k, b) for k, b in zip(keys, order, strict=True))]
        if len(matches) == 1:
            result[identity].update(matches[0])
    return result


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
            if (business_id, *face) not in _customization_bindings():
                raise ValueError(f"暂无可核对的「{row['name']}」定制数据，已停止挑战")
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
