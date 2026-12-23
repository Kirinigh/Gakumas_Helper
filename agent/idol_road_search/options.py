"""Typed Maa options for the optional score task."""

import json
from dataclasses import dataclass


def _mapping(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("偶像之路任务参数格式错误")
    return value


def tower_action_params(node):
    """Decode both the pipeline's short form and Maa's expanded action node."""
    if node is None:
        return {}
    node = _mapping(node)
    action = node.get("action")
    nested = _mapping(action.get("param", {})) if isinstance(action, dict) else {}
    values = [_mapping(source["custom_action_param"]) for source in (node, nested)
              if source.get("custom_action_param") is not None]
    if len(values) == 2 and json.dumps(values[0], sort_keys=True) != json.dumps(values[1], sort_keys=True):
        raise ValueError("偶像之路任务的两处操作参数不一致")
    return values[0] if values else {}


def _number(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 9:
        return int(value)
    raise ValueError("请填写非负十进制整数")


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
        if not isinstance(self.idol, str) or (self.idol and not self.idol.strip()) or type(self.relock) is not bool:
            raise ValueError("目标偶像或重新锁种参数无效")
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
        if (tower_action_params(action).get("mode") != "search" or settings.get("enabled") is not False
                or _mapping(nodes["IdolRoad"]).get("next") != ["IdolRoadSearch"]):
            raise ValueError("离线任务只支持关闭重新锁种的「仅搜索」")
        return cls._from_nodes("search", action, settings, _mapping(nodes.get("IdolRoadNavigate", {})))

    @classmethod
    def _from_nodes(cls, mode, action, settings, navigation):
        inputs = _mapping(settings["attach"])
        return cls(
            mode=mode, idol=tower_action_params(navigation).get("idol", ""),
            layer=_number(inputs["layer"]), deck=_number(inputs["deck"]), profile=_number(inputs["profile"]),
            seconds=_number(inputs["seconds"]), threads=_number(inputs["threads"]),
            objective=action["attach"]["objective"], relock=settings.get("enabled", False),
        )
