"""Read a Tower formation without changing any selected memories."""

import re
import time
import unicodedata
from functools import lru_cache
from collections import defaultdict

import cv2
import numpy as np

from agent.route.customization import CustomizationCatalog
from agent.utils.runtime_paths import resolve_runtime_path
from agent.arena_winrate.catalog import ArenaCatalogError
from agent.arena_winrate.card_cost import GenericCostReferenceGallery
from agent.live_decision.idol_road_maa import _data, watch_navigation
from agent.live_decision.idol_road_battle import IdolRoadLoadout
from agent.arena_winrate.customization_badge import measure_customization_badge, stable_customization_badge_presence
from agent.live_decision.idol_road_formation import (
    FormationCard,
    FormationOverview,
    read_formation_deck,
    read_formation_items,
    formation_deck_at_edge,
    resolve_formation_idol,
    formation_item_metadata,
    read_formation_overview,
    formation_idol_from_card,
    has_fourth_formation_memory,
    load_formation_thumbnail_matcher,
    read_formation_fixed_item_assets,
)
from agent.live_decision.idol_road_card_rules import bind_tower_stage
from agent.live_decision.idol_road_navigation import tower_entry_header

from .setup import branch_order, official_cards
from .stage import StageReading, catalog, read_parameters


@lru_cache(maxsize=1)
def _customization_catalog():
    return CustomizationCatalog.load(_data("skill_cards.csv"), _data("customizations.json"))


def customizations():
    return _customization_catalog().identity_catalog


def item_ids(image, plan):
    metadata = formation_item_metadata(_data("p_items.csv"))
    return list(read_formation_items(image, _data("hif_item_icons"), metadata, plan, fixed_items=()))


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


def _branch_mapping(available, official):
    options = _customization_catalog().options
    local = [options[str(key)]["name"] for key in available]
    return dict(zip(available, branch_order(local, official), strict=True))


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
    from agent.production.vision import digits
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


def _toggle_detail(battle, reference, source, box, *, opening):
    """Keep the card and its tooltip separate: closing a tooltip must never reselect the card."""
    x, y, w, h = box
    point = (x + w // 2, y + h // 2) if opening else (702, 22)
    purpose = "tower-card-detail" if opening else "tower-close-card-detail"
    timeout = 4 if opening else 5

    def unchanged(frame):
        if frame.shape != source.shape or tower_entry_header(frame) is not None:
            return False
        if opening:
            if not same_grid(frame, reference):
                return False
        elif tooltip(frame) != box:
            return False
        # The grid average alone can hide a change to one small thumbnail.
        return all(cv2.absdiff(frame[region], source[region]).mean() < 2.5 for region in (
            np.s_[:120, :210], np.s_[365:700, 14:710], np.s_[y:y + h, x:x + w]))

    def repeat(_frame):
        battle.click(point, purpose=purpose + "-retry", revalidate=unchanged)

    receipt = battle.click(point, purpose=purpose)
    retry = watch_navigation(battle, receipt, unchanged, repeat, timeout=timeout)

    def read(frame):
        arrived = tooltip(frame) if opening else same_grid(frame, reference)
        if arrived:
            return frame
        if retry:
            retry(frame)
        return None

    return battle.poll(read, "tower-card-tooltip" if opening else "tower-restore-deck", duration=timeout)


def read_detail(battle, reference, box, business_id, card, count, cost_values):
    source = battle.capture()
    if not same_grid(source, reference):
        raise ValueError("打开详情前卡组位置改变")
    image = _toggle_detail(battle, reference, source, box, opening=True)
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
        current = battle.capture()
        if (panel := tooltip(current)) is not None:
            _toggle_detail(battle, reference, current, panel, opening=False)


def read_cards(battle, image, plan, *, fourth, bottom, report):
    matcher = load_formation_thumbnail_matcher()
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
        mapped = matcher.cards[business_id]
        face = mapped["internal_id"], int(card.upgraded)
        row = official_cards().get(face)
        if row is None or row["assetId"] != mapped["asset_id"]:
            raise ValueError(f"卡片主数据不匹配，编号 {business_id}")
        entry = {"id": face[0], "upgrade_count": face[1]}
        count = badge_count(frames, box)
        if count != 0:
            report(f"核对第 {card.row + 1} 行第 {card.column + 1} 张卡 {row['name']} 的定制")
            costs = _cost_values(business_id, frames, box)
            entry["customizes"] = read_detail(battle, image, box, business_id, row, count, costs)
        result.append(entry)
    return result


def read_formation(battle, *, target, layer, report):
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
    return {
        "schema": "gkms.exam_loadout.v1", "produce_id": "tower", "round": "final",
        "tower_id": stage.tower_id, "layer": stage.layer, "mechanic": stage.mechanic,
        "idol_card_id": idol.idol_card_id, "max_stamina": overview.max_stamina, "starting_stamina": overview.max_stamina,
        "score_bonus_permils": dict(zip(("1", "2", "3"), overview.multiplier_permils, strict=True)),
        "produce_cards": cards, "produce_item_ids": memory + list(stage.fixed), "drink_ids": [], "exam": stage.exam(),
    }


def prepare_battle(battle, engine):
    """Restore the screen reader from a verified deck without another visit to the grid."""
    doc = engine.document
    source = catalog()
    row = source.idols[doc["idol_card_id"]]
    idol = formation_idol_from_card(row, source.master.rows("ExamInitialDeck"))
    overview = FormationOverview(doc["layer"], source.names[row["characterId"]], row["name"], engine.turns,
                                 tuple(doc["score_bonus_permils"][str(i)] for i in (1, 2, 3)),
                                 doc["max_stamina"], 2, None, None, idol.plan)
    matcher = load_formation_thumbnail_matcher()
    battle.formation_matcher = matcher
    aliases = defaultdict(list)
    for key, card in matcher.cards.items():
        aliases[card["internal_id"], int(card["upgraded"])].append(str(key))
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
    battle.hiro_policy_route = True
