"""Direct entry to an explicitly selected floor, including cleared stages."""

from agent.live_decision.exam_hud import battle_choice_buttons
from agent.live_decision.hiro_runtime import hiro_module, hiro_ui_templates
from agent.live_decision.hif_upstream_ui import HIF_SKIP_RECOGNITION
from agent.live_decision.idol_road_formation import read_formation_overview
from agent.live_decision.idol_road_navigation import tower_entry_header, read_floor_overview, read_tower_navigation

from .stage import catalog


def _clean(value):
    return "".join(value.split())


def target_name(document):
    source = catalog()
    return source.names[source.idols[document["idol_card_id"]]["characterId"]]


def matches_target(document, target, layer):
    return ((not layer or document["layer"] == layer)
            and (not target or _clean(target_name(document)) == _clean(target)))


def _floor_idol(rows):
    names = {_clean(name): name for name in catalog().names.values()}
    matches = {names[_clean(row.text)] for row in rows if row.box[0] < 210 and row.box[1] < 200
               and _clean(row.text) in names}
    return next(iter(matches)) if len(matches) == 1 else None


def visible_page(battle, frame, target):
    if battle_choice_buttons(frame) is not None:
        return "choice", None
    if tower_entry_header(frame) is not None:
        return "dialog", None
    if battle.target("ProduceRecognitionSkipRound", frame, HIF_SKIP_RECOGNITION):
        if battle.recognition("ProduceRecognitionHealthFlag", frame):
            return "exam", None
        return None
    rows = battle.ocr(frame)
    overview = read_formation_overview([dict(text=row.text, box=row.box) for row in rows])
    if overview:
        return "formation", overview
    floor = read_floor_overview(frame, rows, None)
    if floor:
        return "floor", _floor_idol(rows)

    def home_visible():
        with hiro_ui_templates():
            return hiro_module("vision.classify").at_home(frame)

    if read_tower_navigation(rows, target, home_visible=home_visible):
        return "entry", None
    for node in ("ReturnHome", "BackHome"):
        home = battle.target(node, frame)
        if home and home[1] > 1100:
            return "menu", node
    return None


def navigate(battle, target, layer, report):
    battle.tower_navigation = True
    battle.tower_date_watch = True
    if layer and not any(number == layer for _, number in catalog().layers):
        raise ValueError(f"主数据中没有第 {layer} 层")
    page, details = battle.poll(lambda frame: visible_page(battle, frame, target), "tower-entry-page")
    report(f"当前页面 {page}，目标 {target or '当前偶像'}，楼层 {layer or '当前'}")
    if page == "dialog":
        raise ValueError("当前有弹窗或其他未完成的挑战，未自动确认")
    if page in ("exam", "choice"):
        return page
    if page == "formation":
        if layer and details.layer != layer:
            raise ValueError("已打开的编成页楼层与目标不同，请返回楼层总览")
        return "formation"
    if page == "floor":
        if not details or (target and _clean(details) != _clean(target)):
            raise ValueError("当前楼层总览的偶像与所选目标不一致或无法确认")
        target = details
    else:
        if not target:
            raise ValueError("从其他页面进入时请指定目标偶像")
        if page == "menu":
            # Only leave a menu through the visible home control. Never use
            # blind back presses that could dismiss another challenge.
            battle.tap_visible_control(details)
            battle.poll(lambda image: battle.recognition("HomeFlag", image), "tower-return-home")
        battle.enter_idol_road(target)
    battle.enter_challengeable_floor(requested_layer=layer, idol=target)
    return "formation"
