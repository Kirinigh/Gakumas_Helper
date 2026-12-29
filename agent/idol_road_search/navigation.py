"""Direct entry to an explicitly selected floor, including cleared stages."""

from agent.live_decision.exam_hud import battle_choice_buttons
from agent.live_decision.hif_upstream_ui import HIF_SKIP_RECOGNITION
from agent.live_decision.hif_choice_panel import hif_choice_grid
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


def _home_visible(frame):
    from agent.production.vision import classify as vision_classify

    return vision_classify.at_home(frame)


def _choice_card_visible(frame):
    # Only probe the first slot here. Resume checks the complete grid against the saved move.
    try:
        hif_choice_grid(frame, expected_count=1, target_slot=0)
    except ValueError:
        return False
    return True


def visible_page(battle, frame, target):
    buttons = battle_choice_buttons(frame)
    # A mandatory move already has a verified title and check mark. The two-button
    # colour pattern alone also occurs on the curved navigation bar of a bright home screen.
    if buttons is not None and buttons[0] is None:
        return "choice", None
    if tower_entry_header(frame) is not None:
        # A loading comic can contain the same orange stripe as a dialog.
        if buttons is None:
            footer = battle.ocr(frame, roi=(400, 1150, 320, 130))
            if "NOWLOADING" in _clean("".join(row.text for row in footer)).upper():
                return None
        return "dialog", None
    if buttons is not None:
        if _home_visible(frame):
            return "entry", None
        if _choice_card_visible(frame):
            return "choice", None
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

    if read_tower_navigation(rows, target, home_visible=lambda: _home_visible(frame)):
        return "entry", None
    for node in ("ReturnHome", "BackHome"):
        home = battle.target(node, frame)
        if home and home[1] > 1100:
            return "menu", node
    return None


def result_page(battle, frame):
    """A failed ranking and a clear page can both show Retry and BackToList."""
    # The common reader only sets this field on a positive clear read. A
    # previous frame cannot supply the stars when a ranking or popup is shown.
    battle.screen_clear = None
    result = battle.read_hiro_tower_settlement(frame)
    if result is None:
        return None
    if battle.screen_clear is not None:
        if result.failed or result.rank is not None or result.score is not None:
            raise ValueError("同一帧的名次与星数证据冲突，未登记")
        return "clear", battle.screen_clear
    return "ranking", result


def navigate(battle, target, layer, report, *, awaiting_result=False):
    battle.tower_navigation = True
    battle.tower_date_watch = True
    if layer and not any(number == layer for _, number in catalog().layers):
        raise ValueError(f"主数据中没有第 {layer} 层")

    def identify(frame):
        # These two pages belong to the recorded run only when a corresponding
        # move or ranking is pending. The prepared host rereads the actual row.
        if awaiting_result:
            seen = result_page(battle, frame)
            if seen:
                return seen
        return visible_page(battle, frame, target)

    page, details = battle.poll(identify, "tower-entry-page")
    report(f"当前页面 {page}，目标 {target or '当前偶像'}，楼层 {layer or '当前'}")
    if page == "dialog":
        raise ValueError("当前有弹窗或其他未完成的挑战，未自动确认")
    if page in ("exam", "choice", "ranking", "clear"):
        return page
    if awaiting_result:
        raise ValueError("上次正式局的出牌或结算待确认，未开始新挑战")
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
