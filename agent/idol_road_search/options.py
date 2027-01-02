"""Typed Maa options for the optional score task."""

import json
from dataclasses import dataclass

OPENINGS = {"deep": "四层搜索", "mixed": "三、四层各半", "legacy": "二、三层混合（3∶1）"}


def _mapping(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("偶像之路任务参数格式错误")
    return value


def _parameter_values(node):
    if node is None:
        return
    node = _mapping(node)
    if node.get("custom_action_param") is not None:
        yield _mapping(node["custom_action_param"])
    action = node.get("action")
    nested = _mapping(action.get("param", {})) if isinstance(action, dict) else {}
    if nested.get("custom_action_param") is not None:
        yield _mapping(nested["custom_action_param"])


def _parameters(node):
    # PR 5 uses the short form first, even when Maa also supplies an expanded node.
    return next((params for params in _parameter_values(node) if params), {})


def tower_action_params(node):
    """Keep the ordinary tower's existing handling of conflicting overrides."""
    values = list(_parameter_values(node))
    if len(values) == 2 and json.dumps(values[0], sort_keys=True) != json.dumps(values[1], sort_keys=True):
        raise ValueError("偶像之路任务的两处操作参数不一致")
    return values[0] if values else {}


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
    opening: str = "deep"

    def __post_init__(self):
        if self.mode not in ("read", "search", "play", "auto"):
            raise ValueError("请选择有效的偶像之路运行模式")
        if self.objective not in ("score", "stars"):
            raise ValueError("请选择有效的搜索目标")
        if not isinstance(self.opening, str) or self.opening not in OPENINGS:
            raise ValueError("请选择有效的主搜方式")
        for key, minimum, maximum in (("layer", 0, 999), ("deck", 0, 999999999), ("profile", 1, 999999),
                                      ("seconds", 1, 99999), ("threads", 0, 64)):
            value = getattr(self, key)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"偶像之路参数 {key} 应在 {minimum} 到 {maximum} 之间")

    @classmethod
    def from_maa(cls, context, argv):
        action = _mapping(context.get_node_data("IdolRoadSearch"))
        settings = _mapping(context.get_node_data("IdolRoadSearchSettings"))
        navigation = _mapping(context.get_node_data("IdolRoadNavigate") or {})
        args = _mapping(argv.custom_action_param)
        return cls._from_nodes(args["mode"], action, settings, navigation)

    @classmethod
    def from_offline_task(cls, nodes):
        nodes = _mapping(nodes)
        action = _mapping(nodes["IdolRoadSearch"])
        settings = _mapping(nodes["IdolRoadSearchSettings"])
        if (_parameters(action).get("mode") != "search" or settings.get("enabled", False) is not False
                or _mapping(nodes["IdolRoad"]).get("next") != ["IdolRoadSearch"]):
            raise ValueError("离线任务只支持关闭重新锁种的「仅搜索」")
        return cls._from_nodes("search", action, settings, nodes.get("IdolRoadNavigate", {}))

    @classmethod
    def _from_nodes(cls, mode, action, settings, navigation):
        inputs = _mapping(settings["attach"])
        return cls(
            mode=mode, idol=_parameters(navigation).get("idol", ""),
            layer=int(inputs["layer"]), deck=int(inputs["deck"]), profile=int(inputs["profile"]),
            seconds=int(inputs["seconds"]), threads=int(inputs["threads"]),
            objective=action["attach"]["objective"], relock=settings.get("enabled", False) is True,
            opening=inputs.get("opening", "deep") if mode in ("search", "auto") else "deep",
        )
