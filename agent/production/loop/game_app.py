"""Maa 只向场景层暴露帧的朝向。行为参考 Hiro df0d2ae9 loop/game_app.py (AGPL-3.0-or-later)。"""


def is_landscape(img) -> bool:
    shape = getattr(img, "shape", ())
    return len(shape) >= 2 and shape[1] > shape[0]
