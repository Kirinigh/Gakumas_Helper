"""Explicit conversion of a verified same-day route from the standalone Tower assistant."""

from agent.idol_road_search.engine import action_index


def convert_route(engine, deck_id, day, seed, score, recorded):
    if (recorded["deck_id"] != deck_id or recorded["day"] != day or recorded["seed"] != seed
            or recorded["mode"] != "restart" or recorded["predicted_score"] != score):
        raise ValueError("旧纪录的编号、日期、种子或分数不匹配")
    commands = []
    selection = None
    for command in recorded["path"]:
        if command[0] == "select":
            if selection is not None:
                raise ValueError("旧纪录出现连续的独立选择")
            selection = command[1]
            continue
        slots = [] if selection is None else [selection]
        commands.append(dict(action=action_index(tuple(command)), selects=slots))
        selection = None
    if selection is not None or len(commands) != len(recorded["steps"]):
        raise ValueError("旧纪录不完整")
    route = engine.from_commands(seed, commands)
    if route.score != score:
        raise ValueError("旧纪录终分不一致")
    state = engine.open(seed)
    for index, (move, step) in enumerate(zip(route.moves, recorded["steps"], strict=True), 1):
        frame = state.frame
        if (frame.score != step["score_before"] or frame.turn != step["turn"]
                or [engine.name(face) for face in frame.hand] != step["hand"]):
            raise ValueError(f"旧纪录第 {index} 步开手不匹配")
        state, menus = engine.advance(state, move)
        copied = [engine.name(option[1:3]) for menu, choice in zip(menus, move.choices, strict=True)
                  for option in menu[-1] if option[0] in choice.targets]
        if copied != step["copy"]:
            raise ValueError(f"旧纪录第 {index} 步复制目标不匹配")
        if state.score != step["score_after"]:
            raise ValueError(f"旧纪录第 {index} 步得分不匹配")
    return route
