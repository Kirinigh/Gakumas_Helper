"""Read a Tower formation without changing any selected memories."""

import re
import csv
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
from agent.live_decision.idol_road_navigation import tower_game_day

from .setup import official_cards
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


def item_ids(image, plan):
    metadata = memory_items()
    slots = read_formation_items(image, _data("hif_item_icons"), metadata, plan, fixed_items=())
    names = {row["id"]: row["name"] for row in metadata}
    by_name = defaultdict(list)
    ids = set()
    for row in catalog().master.rows("ProduceItem"):
        if not row["id"].startswith("pitem_tower_"):
            by_name[row["name"]].append(row["id"])
            ids.add(row["id"])
    resolved = []
    for slot in slots:
        if slot in ids:
            resolved.append(slot)
        else:
            options = by_name[names.get(slot)]
            if len(options) != 1:
                raise ValueError(f"编成 P 道具无法唯一匹配，槽位 {len(resolved) + 1}")
            resolved.append(options[0])
    return resolved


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


@lru_cache(maxsize=1)
def _branch_labels():
    """Use master descriptions, or the equivalent local label for numeric growth."""
    names = {
        "ParameterBuffTurnAdd": "好調+", "BlockAdd": "元気+", "CostReduce": "コスト値-",
        "ReviewAdd": "好印象+", "AggressiveAdd": "やる気+",
        "LessonDependBlockAdd": "元気分パラメータ+", "LessonDependExamReviewAdd": "好印象分パラメータ+",
    }
    master = catalog().master
    grows = {row["id"]: row["effectType"].removeprefix("ProduceCardGrowEffectType_")
             for row in master.rows("ProduceCardGrowEffect")}
    labels = {}
    for row in master.rows("ProduceCardCustomize"):
        if row["customizeCount"] != 1:
            continue
        effects = row["produceCardGrowEffectIds"]
        kind = grows.get(effects[0]) if effects else None
        labels[row["id"]] = row["description"] or names.get(kind)
    return labels


def _branch_mapping(available, official):
    # Correct a permutation only when every option on this card has a unique
    # counterpart. Missing or repeated labels leave the original order intact.
    options = _customization_catalog().options
    local = [options[str(key)]["name"] for key in available]
    labels = [_branch_labels().get(key) for key in official]
    if len(set(local)) == len(local) and set(local) == set(labels):
        by_label = dict(zip(labels, official, strict=True))
        official = [by_label[name] for name in local]
    return dict(zip(available, official, strict=True))


def resolve_customizations(business_id, card, text, count, cost_values=None):
    if _compact(card["name"]) not in _compact(text):
        raise ValueError(f"卡片标题与 {card['name']} 不符")
    resolver = customizations()
    if count is None and cost_values is not None:
        resolved = resolver.resolve_effective_customizations_with_generic_cost_evidence(
            business_id, text, generic_cost_frame_values=cost_values)
    elif count is None:
        resolved = resolver.resolve_effective_customizations_without_badge_count(business_id, text)
    else:
        resolved = resolver.resolve_effective_customizations(business_id, text, expected_count=count)
    if cost_values is not None:
        # A missed optional effect line can otherwise falsely select a cost reduction.
        resolver.certify_card_face_generic_cost(business_id, resolved=resolved, frame_values=cost_values)
    available = list(resolver.available_customization_ids(business_id))
    official = card["produceCardCustomizeIds"]
    if not resolved or len(available) != len(official):
        raise ValueError("技能卡定制选项与主数据不一致")
    mapping = _branch_mapping(available, official)
    return [{"id": mapping[int(key)], "customize_count": level} for key, level in resolved.items()]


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
                    raise ValueError(f"{card['name']} 定制待核对，已停止挑战。{error}") from error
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


def read_formation(battle, *, target, layer, report):
    battle._observed_formation = None
    day = tower_game_day()

    def visible(frame):
        rows = battle.formation_ocr(frame)
        overview = read_formation_overview(rows)
        if overview and overview.layer and (not layer or overview.layer == layer):
            return frame, rows, overview
        return None

    _, _, overview = battle.poll(visible, "tower-read-formation")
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
    if not idol or idol.initial_cards is None:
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
                raise
            report(f"重新读取 P 道具，{error}")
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
    second = read_formation_overview(battle.formation_ocr(image))
    if not second or second.page != 2 or second.layer != stage.layer:
        raise ValueError("卡组页楼层与编成页不一致")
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
    if day != tower_game_day():
        raise ValueError("读取编成期间已跨过北京时间 04:00，请重新识别编成")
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


def formation_loadout(doc, faces, turns):
    """Reconstruct the same visible slots for ordinary play and recorded playback."""
    source = catalog()
    row = source.idols[doc["idol_card_id"]]
    idol = formation_idol_from_card(row, source.master.rows("ExamInitialDeck"))
    if not idol or not idol.initial_cards:
        raise ValueError("无法确认主回忆的基础卡组")
    count = len(faces) - len(idol.initial_cards)
    if (count <= 0 or tuple(faces[count:]) != idol.initial_cards
            or any(card.get("customizes") for card in doc["produce_cards"][count:])):
        raise ValueError("基础卡组与主回忆不符")
    overview = FormationOverview(doc["layer"], source.names[row["characterId"]], row["name"], turns,
                                 tuple(doc["score_bonus_permils"][str(i)] for i in (1, 2, 3)),
                                 doc["max_stamina"], 2, None, None, idol.plan)
    aliases = defaultdict(list)
    for key, face in gallery_faces(idol.plan).items():
        aliases[face].append(str(key))
    cards = []
    for i, face in enumerate(faces[:count]):
        forms = aliases[face]
        if len(forms) != 1:
            raise ValueError(f"无法确定 {official_cards()[face]['name']} 的图像编号")
        cards.append(FormationCard(i // 6, i % 6, forms[0], bool(face[1])))
    return IdolRoadLoadout(overview, idol, tuple(cards))


def prepare_battle(battle, engine):
    """Restore the screen reader from a verified deck without another visit to the grid."""
    doc = engine.document
    loadout = formation_loadout(doc, engine.faces, engine.turns)
    battle.formation_matcher = load_formation_thumbnail_matcher()
    battle.prepare("recorded", cached=(loadout, {}, doc["produce_item_ids"], doc["exam"]["produce_exam_gimmick_effect_group_id"]))
    battle.hiro_policy_route = True
