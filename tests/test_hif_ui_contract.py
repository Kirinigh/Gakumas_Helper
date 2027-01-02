"""HIF configuration never enters the legacy preparation/input route."""

import ast
import json
from pathlib import Path

import pytest

from agent.route.hif import HifConfig

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


@pytest.mark.parametrize("selection, expected", [("skip", "auto"), ("play", "play"),
                                                  ("play_pick", "play_pick"), ("watch", "watch"), ("pick", "pick")])
def test_hiro_live_option_resolves_with_the_base_pipeline(selection, expected):
    from types import SimpleNamespace

    from agent.route.campaign_entry import selected_presentation_mode

    nodes = load("assets/resource/base/pipeline/ProduceHifAdvance.json")
    option = load("assets/tasks/produce.json")["option"]["培育演出方式"]
    case = next(case for case in option["cases"] if case["name"] == selection)
    for name, override in case["pipeline_override"].items():
        nodes[name].update(override)
    context = SimpleNamespace(get_node_data=nodes.get)
    assert selected_presentation_mode(context) == expected


def test_both_resource_variants_share_the_safe_hif_entry():
    base = load("assets/tasks/produce.json")
    localized = load("assets/tasks/produce_cn.json")
    options = base["option"] | localized["option"]
    for task in base["task"] + localized["task"]:
        assert "培育难度" in task["option"]
        assert task["entry"] == "Produce"
    difficulty = options["培育难度"]
    assert difficulty["default_case"] == "初"
    case = next(case for case in difficulty["cases"] if case["name"] == "HIF（提前支持）")
    assert case["pipeline_override"]["LocalDataConfigureProduce"]["next"] == ["ProduceHifAdvanceEntry"]
    assert case["option"] == ["HIF 主属性", "HIF 推进模式", "高级调试设置"]
    mode = options["HIF 推进模式"]
    assert mode["default_case"] == "HIF 关闭"
    # Serialization is the persisted interface contract; the GUI remains a live gate.
    restored = json.loads(json.dumps(mode, ensure_ascii=False))
    configs = [HifConfig.from_mapping(c["pipeline_override"]["ProduceHifAdvanceEntry"]["custom_action_param"])
               for c in restored["cases"] if "ProduceHifAdvanceEntry" in c["pipeline_override"]]
    assert [c.mode for c in configs] == ["off"]
    assert all(c.preset == "hif-main-current-v1" for c in configs)
    finals = [c['pipeline_override'] for c in restored['cases'] if c['name'] != 'HIF 关闭']
    from agent.live_decision.high_score.policy_factory import policy_options

    profiles = ['inherit', 'strong-reference-trial', 'fast', 'uinet-2.1', 'chinai-77']
    profiles.extend(key for key, spec in policy_options() if spec.label and 'main' in spec.modes)
    assert [c['ProduceHiroHifFinalsSettings']['attach']['battle_policy'] for c in finals] == profiles
    direct, = [c for c in restored["cases"] if c["name"] == "HIF ChinAI 77"]
    assert direct["option"] == ["Hiro 开局方式", "整局培育次数", "使用体力药", "使用道具", "允许战败",
                                "HIF 千奈资料", "HIF 千奈出牌方式", "HIF 锁种跟踪", "培育演出方式", "培育高级偏好", "HIF 回忆结算"]
    nodes = direct["pipeline_override"]
    assert nodes["ProduceHiroCampaignEntry"]["custom_action_param"] == {"hif": True, "hif_segment": "main"}
    assert nodes["ProduceHiroHifFinalsSettings"]["attach"] == {"battle_policy": "chinai-77"}
    assert nodes["ProduceHiroRewardSettings"]["attach"] == {"policy": "hiro"}
    assert "ProduceHifQualifierBattleSettings" not in nodes
    assert all(c['LocalDataConfigureProduce']['next'] == ['ProduceHiroCampaignEntry'] for c in finals)


def test_hif_default_pipeline_stops_and_translations_are_complete():
    pipeline = load("assets/resource/base/pipeline/ProduceHifAdvance.json")
    entry = pipeline["ProduceHifAdvanceEntry"]
    assert HifConfig.from_mapping(entry["custom_action_param"]).mode == "off"
    assert entry["next"] == entry["on_error"] == ["ProduceHifAdvanceStop"]
    assert pipeline["ProduceHifAdvanceStop"]["action"] == "StopTask"
    # The reusable action is inert unless the runtime supplies a verified target.
    assert pipeline["ProduceHifAdvanceClick"]["action"] == "DoNothing"
    options = load("assets/tasks/produce.json")["option"]
    mode = options["HIF 推进模式"]
    keys = [mode["label"], mode["description"], "$HIF（提前支持）"]
    keys += [case["label"] for case in mode["cases"]]
    keys += [options["HIF 主属性"]["label"], options["HIF 主属性"]["description"],
             options["HIF 主属性"]["cases"][0]["label"]]
    assert "HIF 选拔回忆" not in options
    keys += [options["整局培育次数"]["inputs"][0][field] for field in ("label", "description", "pattern_msg")]
    for language in ("zh-CN", "zh-Hant"):
        translations = load(f"assets/lang/{language}.json")
        assert all(translations[key[1:]] for key in keys)
    presets = load("assets/tasks/preset.json")
    assert "HIF（提前支持）" not in json.dumps(presets, ensure_ascii=False)


def test_hif_entries_show_only_options_used_by_the_selected_route():
    base = load("assets/tasks/produce.json")
    cn = load("assets/tasks/produce_cn.json")
    options = base["option"]
    expected = {
        "HIF（提前支持）": ["HIF 主属性", "HIF 推进模式", "高级调试设置"],
        "HIF 選抜試験": ["HIF 编成方式"],
        "HIF 選抜試験自动": ["Hiro 开局方式", "整局培育次数", "使用体力药", "使用道具", "允许战败",
                             "HIF 编成方式", "HIF 选人检查", "HIF 支援借卡", "HIF 培育策略", "HIF 仅选拔出牌策略", "HIF 锁种跟踪", "培育演出方式", "通用培育高级偏好", "高级调试设置"],
        "HIF Hiro 全流程": ["Hiro 开局方式", "整局培育次数", "使用体力药", "使用道具", "允许战败",
                             "HIF 编成方式", "HIF 全程方案", "HIF 锁种跟踪", "培育演出方式", "培育高级偏好", "HIF 回忆结算", "高级调试设置"],
    }
    selected = {case["name"]: case for case in options["培育难度"]["cases"] if case["name"] in expected}
    assert {name: case["option"] for name, case in selected.items()} == expected
    performance = options["培育演出方式"]
    assert performance["type"] == "select" and performance["default_case"] == "skip"
    assert [(c["name"], c["pipeline_override"]) for c in performance["cases"]] == [
        ("skip", {"ProduceHiroLiveSettings": {"attach": {"mode": "auto"}}}),
        *((name, {"ProduceHiroLiveSettings": {"attach": {"mode": name}}})
          for name in ("play", "play_pick", "watch", "pick")),
    ]
    pipeline = load("assets/resource/base/pipeline/ProduceHifAdvance.json")
    assert pipeline["ProduceHiroLiveSettings"] == {"enabled": False, "attach": {"mode": "default"}}
    schemes = options["HIF 全程方案"]
    custom, chinai = schemes["cases"]
    assert schemes["default_case"] == custom["name"] == "custom"
    assert custom["option"] == ["HIF 选人检查", "HIF 支援借卡", "HIF 培育策略", "HIF 全程选拔出牌策略", "HIF Hiro 本战策略"]
    assert chinai["name"] == "chinai-77" and chinai["option"] == ["HIF 千奈资料", "HIF 千奈出牌方式"]
    rental = options["HIF 支援借卡"]
    assert rental["type"] == "select" and rental["default_case"] == "auto"
    assert pipeline["ProduceHifRentalSettings"] == {
        "action": "DoNothing", "attach": {"mode": "auto", "support_id": "", "min_level": ""}}
    assert [(case["name"], case.get("option", [])) for case in rental["cases"]] == [
        ("auto", []), ("fixed", ["HIF 指定支援卡", "HIF 借卡最低等级"]), ("manual", [])]
    assert "HIF 支援借卡" not in chinai["option"]
    display = options["HIF 选人检查"]
    assert display["type"] == "select" and display["default_case"] == "auto"
    assert pipeline["ProduceHifDisplaySettings"] == {"action": "DoNothing", "attach": {"mode": "auto"}}
    assert [(case["name"], case["pipeline_override"]) for case in display["cases"]] == [
        (mode, {"ProduceHifDisplaySettings": {"attach": {"mode": mode}}}) for mode in ("auto", "preview", "manual")]
    assert all(case["next"] == case["on_error"] == ["ProduceHifAdvanceStop"]
               for case in (pipeline["ProduceHiroCampaignEntry"], pipeline["ProduceHifAdvanceEntry"]))
    engines = options["HIF 千奈出牌方式"]
    assert engines["default_case"] == "solver"
    assert [(c["name"], c["pipeline_override"]["ProduceChinaiBattleSettings"]["attach"])
            for c in engines["cases"]] == [(key, {"engine": key}) for key in ("solver", "v2", "hybrid")]
    assert all(field["default"] == "" for field in options["HIF 千奈资料"]["inputs"])
    assert chinai["pipeline_override"] == {
        "ProduceHiroRewardSettings": {"attach": {"policy": "hiro"}},
        "ProduceHifQualifierBattleSettings": {"attach": {"algorithm": "chinai-77"}},
        "ProduceHiroHifFinalsSettings": {"attach": {"battle_policy": "chinai-77"}},
    }
    assert selected["HIF 選抜試験"]["pipeline_override"] == {"Produce": {"next": ["ProduceHifQualifierPrepareEntry"]}}
    prepare = load("assets/resource/base/pipeline/ProduceHifAdvance.json")["ProduceHifQualifierPrepareEntry"]
    assert prepare["next"] == prepare["on_error"] == ["ProduceHifAdvanceStop"]
    assert base["task"][0]["option"] == ["培育偶像", "培育难度"]
    assert cn["task"][0]["option"] == ["培育偶像-zh_CN", "培育难度"]

    def children(names):
        for name in names:
            yield name
            for case in options[name].get("cases", ()):
                yield from children(case.get("option", ()))

    assert {"Live 决策", "智能选卡", "HIF 候选牌优先级", "HIF 选拔回忆"}.isdisjoint(options)
    # No orphan option in either task, including nested manual song and advanced branches.
    options = options | cn["option"]
    used = set(children(base["task"][0]["option"] + cn["task"][0]["option"]))
    assert set(options) == used

    def texts(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("label", "description") and item.startswith("$"):
                    yield item[1:]
                yield from texts(item)
        elif isinstance(value, list):
            for item in value:
                yield from texts(item)

    keys = set(texts(list(selected.values())))
    for name in ("HIF 支援借卡", "HIF 指定支援卡", "HIF 借卡最低等级",
                 "培育演出方式", "HIF 全程方案", "HIF 千奈资料", "HIF 千奈出牌方式", "HIF Hiro 本战策略", "HIF 全程选拔出牌策略", "HIF 仅选拔出牌策略", "Hiro 培育选卡", "HIF 编成方式",
                 "HIF 培育策略", "HIF 日程优先", "HIF 选牌依据", "HIF 优先卡名", "HIF 轮间偏好",
                 "Hiro 自动选择主属性", "Hiro 编成主属性", "Hiro 自动选择支援卡", "Hiro 自动选择回忆",
                 "Hiro 支援编成号", "Hiro 回忆编成号", "Hiro 支援编成覆盖授权", "Hiro 回忆编成覆盖授权",
                 "Hiro 支援库存读取", "Hiro 回忆库存读取", "Hiro 开局前补扫回忆"):
        keys.update(texts(options[name]))
    for language in ("zh-CN", "zh-Hant"):
        translations = load(f"assets/lang/{language}.json")
        assert all(translations[key] for key in keys)
        assert all(translations[case["label"][1:]].startswith("H.I.F. ") for case in selected.values())


@pytest.mark.parametrize("variant", ["produce", "produce_cn"])
@pytest.mark.parametrize("difficulty, formation_node", [
    ("初", "ProduceHiroFormationSettings"),
    ("NIA", "ProduceHiroFormationSettings"),
    ("HIF 選抜試験", "ProduceHifQualifierPreparationSettings"),
    ("HIF 選抜試験自动", "ProduceHifQualifierPreparationSettings"),
    ("HIF Hiro 全流程", "ProduceHifQualifierPreparationSettings"),
])
def test_formation_settings_follow_active_ui_branch(variant, difficulty, formation_node):
    base = load("assets/tasks/produce.json")
    interface = load(f"assets/tasks/{variant}.json")
    options = base["option"] | interface["option"]
    auto_option = "Hiro 自动选择主属性"
    manual_option = "Hiro 编成主属性"
    auto_node = "ProduceHifAutoFormationSettings"
    support_switch = "Hiro 自动选择支援卡"
    memory_switch = "Hiro 自动选择回忆"
    support_set = "Hiro 支援编成号"
    memory_set = "Hiro 回忆编成号"
    support_overwrite = "Hiro 支援编成覆盖授权"
    memory_overwrite = "Hiro 回忆编成覆盖授权"
    reuse_switch = "Hiro 复用助手编成"
    support_refresh = "Hiro 支援库存读取"
    memory_refresh = "Hiro 回忆库存读取"
    memory_pre_scan = "Hiro 开局前补扫回忆"
    inventory_options = {support_refresh, memory_refresh, memory_pre_scan}
    selected_refreshes = {support_refresh: "full", memory_refresh: "incremental", memory_pre_scan: "Yes"}

    assert {case["name"] for case in options[manual_option]["cases"]} == {"Vo", "Da", "Vi"}
    for name in (support_set, memory_set):
        assert options[name]["inputs"][0]["default"] == "1"
    for name in (support_overwrite, memory_overwrite):
        assert options[name]["inputs"][0]["default"] == "0"

    def active(selection):
        visible = set()
        attached = {}

        def visit(names):
            for name in names:
                visible.add(name)
                option = options[name]
                case = next((item for item in option.get("cases", ())
                             if item["name"] == selection.get(name, option.get("default_case"))), {})
                for current in (option, case):
                    for node, override in current.get("pipeline_override", {}).items():
                        attached.setdefault(node, {}).update(override.get("attach", {}))
                    visit(current.get("option", ()))

        visit(interface["task"][0]["option"])
        return visible, attached

    selection = {"培育难度": difficulty, "初／NIA 出牌策略": "UINet 2.1", "Hiro 从主页开始": "Hiro 全流程"}
    visible, attached = active(selection | selected_refreshes)
    assert {manual_option, support_set, memory_set} <= visible
    assert {auto_option, support_switch, memory_switch, support_overwrite, memory_overwrite}.isdisjoint(visible)
    assert inventory_options.isdisjoint(visible)
    assert attached[auto_node] == {"auto": False}
    assert attached[formation_node] == {
        "support_set": "{hiro_support_set}",
        "memory_set": "{hiro_memory_set}",
        "attribute": "Da",
    }

    selection |= {"HIF 编成方式": "自动编成", manual_option: "Vi"}
    visible, attached = active(selection)
    assert "Hiro 固定编成位" in visible and reuse_switch not in visible
    assert attached[auto_node]["reserved_slots"] is True
    selection |= {"Hiro 固定编成位": "No", reuse_switch: "Yes"}
    visible, attached = active(selection)
    assert {auto_option, support_switch, memory_switch, support_overwrite, memory_overwrite, reuse_switch} <= visible
    assert inventory_options <= visible
    assert {manual_option, support_set, memory_set}.isdisjoint(visible)
    assert attached[auto_node] == {
        "auto": True,
        "auto_main_attr": True,
        "auto_support": True,
        "auto_memory": True,
        "overwrite_support": "{hiro_overwrite_support}",
        "overwrite_memory": "{hiro_overwrite_memory}",
        "reuse_written": True,
        "reserved_slots": False,
        "refresh_support": False,
        "refresh_memory": "cache",
        "scan_before_start": False,
    }
    assert formation_node not in attached

    for memory_mode in ("incremental", "full"):
        _, attached = active(selection | selected_refreshes | {memory_refresh: memory_mode})
        assert attached[auto_node]["refresh_support"] is True
        assert attached[auto_node]["refresh_memory"] == memory_mode
        assert attached[auto_node]["scan_before_start"] is True

    visible, attached = active(selection | {auto_option: "No"})
    assert {auto_option, manual_option} <= visible
    assert attached[auto_node]["auto"] is True
    assert attached[auto_node]["auto_main_attr"] is False
    assert attached[formation_node]["attribute"] == "Vi"

    for support, memory in (("No", "Yes"), ("Yes", "No"), ("No", "No")):
        visible, attached = active(selection | selected_refreshes | {support_switch: support, memory_switch: memory})
        for kind, chosen, manual, overwrite in (
            ("support", support, support_set, support_overwrite),
            ("memory", memory, memory_set, memory_overwrite),
        ):
            enabled = chosen == "Yes"
            assert (manual in visible) is not enabled
            assert (overwrite in visible) is enabled
            assert attached[auto_node][f"auto_{kind}"] is enabled
            assert (f"overwrite_{kind}" in attached[auto_node]) is enabled
            assert (f"{kind}_set" in attached.get(formation_node, {})) is not enabled
        assert (support_refresh in visible) == (support == "Yes")
        assert ({memory_refresh, memory_pre_scan} <= visible) == (memory == "Yes")
        if support == "No":
            assert "refresh_support" not in attached[auto_node]
        if memory == "No":
            assert {"refresh_memory", "scan_before_start"}.isdisjoint(attached[auto_node])
        assert attached[auto_node]["auto_main_attr"] is True
        assert attached[auto_node]["reuse_written"] is True
        assert "attribute" not in attached[formation_node]

    visible, attached = active(selection | {"培育难度": "HIF（提前支持）"})
    assert ({auto_option, manual_option, support_switch, memory_switch, support_set, memory_set}
            | inventory_options).isdisjoint(visible)
    assert "HIF 主属性" in visible
    assert auto_node not in attached


def test_hif_registration_is_imported_by_both_production_packages():
    for kind, symbol in (("action", "ProduceHifAdvance"), ("reco", "ProduceHifSceneObserve")):
        package = ROOT / "agent/custom" / kind
        body = ast.parse((package / "__init__.py").read_text(encoding="utf-8")).body
        imports = [(item.name, item.asname) for node in body if isinstance(node, ast.ImportFrom)
                   and node.level == 1 and node.module == "hif" for item in node.names]
        assert imports == [(symbol, None)]
        exports, = [ast.literal_eval(node.value) for node in body if isinstance(node, ast.Assign)
                    and any(isinstance(name, ast.Name) and name.id == "__all__" for name in node.targets)]
        assert exports.count(symbol) == 1
        registrations = ast.parse((package / "hif.py").read_text(encoding="utf-8")).body
        cls, = [node for node in registrations if isinstance(node, ast.ClassDef) and node.name == symbol]
        method = "custom_action" if kind == "action" else "custom_recognition"
        assert any(isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == f"AgentServer.{method}"
                   and len(decorator.args) == 1 and ast.literal_eval(decorator.args[0]) == symbol
                   for decorator in cls.decorator_list)
