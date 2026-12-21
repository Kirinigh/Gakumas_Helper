"""Typed Maa options for the optional score task."""

import json
from dataclasses import dataclass


def _parameters(node):
    params = node.get("custom_action_param") or node.get("action", {}).get("param", {}).get("custom_action_param", {})
    return json.loads(params) if isinstance(params, str) else params


@dataclass(frozen=True)
class Options:
    mode: str
    idol: str = ""
    layer: int = 0
    deck: int = 0
    profile: int = 1
    seconds: int = 300
    threads: int = 0
    objective: str = "score"
    relock: bool = False

    def __post_init__(self):
        if self.mode not in ("read", "search", "play", "auto"):
            raise ValueError("请选择有效的偶像之路运行模式")
        if self.objective not in ("score", "stars"):
            raise ValueError("请选择有效的搜索目标")
        for key, minimum, maximum in (("layer", 0, 999), ("deck", 0, 999999999), ("profile", 1, 999999),
                                      ("seconds", 1, 99999), ("threads", 0, 64)):
            value = getattr(self, key)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"偶像之路参数 {key} 应在 {minimum} 到 {maximum} 之间")

    @classmethod
    def from_maa(cls, context, argv):
        action = context.get_node_data("IdolRoadSearch") or {}
        settings = context.get_node_data("IdolRoadSearchSettings") or {}
        navigation = context.get_node_data("IdolRoadNavigate") or {}
        args = argv.custom_action_param
        if isinstance(args, str):
            args = json.loads(args)
        return cls._from_nodes(args["mode"], action, settings, navigation)

    @classmethod
    def from_offline_task(cls, nodes):
        action = nodes["IdolRoadSearch"]
        settings = nodes["IdolRoadSearchSettings"]
        if (_parameters(action).get("mode") != "search" or settings.get("enabled", False) is not False
                or nodes["IdolRoad"].get("next") != ["IdolRoadSearch"]):
            raise ValueError("离线任务只支持关闭重新锁种的「仅搜索」")
        return cls._from_nodes("search", action, settings, nodes.get("IdolRoadNavigate", {}))

    @classmethod
    def _from_nodes(cls, mode, action, settings, navigation):
        inputs = settings["attach"]
        return cls(
            mode=mode, idol=_parameters(navigation).get("idol", ""),
            layer=int(inputs["layer"]), deck=int(inputs["deck"]), profile=int(inputs["profile"]),
            seconds=int(inputs["seconds"]), threads=int(inputs["threads"]),
            objective=action["attach"]["objective"], relock=settings.get("enabled", False) is True,
        )
