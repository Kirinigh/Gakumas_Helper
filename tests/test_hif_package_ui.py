"""The local strategy package is an explicit, full-campaign option only."""

import re
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "assets"


def load(name):
    return json.loads((ROOT / name).read_bytes())


def active_settings(variant, selections):
    """Expand only active options over a fresh base, keeping hidden values in the preset."""
    task = load(f"tasks/{variant}.json")
    options = load("tasks/produce.json")["option"] | task["option"]
    nodes = load("resource/base/pipeline/ProduceHifAdvance.json")
    visible = set()

    def visit(names):
        for name in names:
            visible.add(name)
            option = options[name]
            values = {}
            if option.get("type") == "input":
                for field in option["inputs"]:
                    values[field["name"]] = selections.get(name, {}).get(field["name"], field["default"])
            choice = selections.get(name, option.get("default_case"))
            case = next((c for c in option.get("cases", ()) if c["name"] == choice), {})
            for current in (option, case):
                for key, override in current.get("pipeline_override", {}).items():
                    if "attach" in override:
                        data = nodes.setdefault(key, {}).setdefault("attach", {})
                        for k, value in override["attach"].items():
                            data[k] = value.format(**values) if isinstance(value, str) else value
                visit(current.get("option", ()))

    visit(task["task"][0]["option"])
    return visible, {key: node.get("attach", {}) for key, node in nodes.items()}


@pytest.mark.parametrize("variant", ["produce", "produce_cn"])
def test_package_overrides_are_isolated_from_saved_chinai_and_custom_options(variant):
    preset = {
        "培育难度": "HIF Hiro 全流程",
        "HIF 全程方案": "local-package",
        "HIF 千奈资料": {"potential_rank": "1"},
        "HIF 千奈培育菜单": "hif8",
        "HIF 千奈出牌方式": "hybrid",
        "HIF 选拔出牌策略": "recommended",
        "HIF Hiro 本战策略": "快速",
    }
    visible, options = active_settings(variant, preset)
    assert "HIF 本机策略包" in visible
    assert "HIF 选人检查" in visible
    assert "HIF 支援借卡" in visible
    assert options["ProduceHifRentalSettings"] == {"mode": "auto", "support_id": "", "min_level": ""}
    assert options["ProduceHifDisplaySettings"] == {"mode": "preview"}
    _, manual = active_settings(variant, preset | {"HIF 选人检查": "manual"})
    assert manual["ProduceHifDisplaySettings"] == {"mode": "manual"}
    assert visible.isdisjoint({"HIF 千奈资料", "HIF 千奈出牌方式", "HIF 千奈培育菜单", "HIF 选拔出牌策略", "HIF Hiro 本战策略"})
    assert options["ProduceChinaiMenuSettings"] == {"model": "package", "hif_package_id": "sora-hif11"}
    assert options["ProduceChinaiBattleSettings"] == {"engine": "package", "strict": True}
    assert options["ProduceHiroHifFinalsSettings"]["chinai_potential_rank"] == ""
    assert options["ProduceHifQualifierBattleSettings"] == {"algorithm": "chinai-77"}
    assert options["ProduceHiroRewardSettings"] == {"policy": "hiro"}

    preset["HIF 本机策略包"] = {
        "hif_package_id": "idol_2-kit", "dearness_level": "37", "limit_rank": "4", "potential_rank": "0",
        "panel_04": "5", "panel_06": "6",
    }
    _, options = active_settings(variant, preset)
    assert options["ProduceChinaiMenuSettings"] == {"model": "package", "hif_package_id": "idol_2-kit"}
    assert options["ProduceHiroHifFinalsSettings"] == {
        "battle_policy": "chinai-77", "chinai_level_limit_rank": "4", "chinai_potential_rank": "0",
        "chinai_dearness_level": "37", "chinai_panel_04": "5", "chinai_panel_06": "6",
    }

    visible, options = active_settings(variant, preset | {"HIF 全程方案": "chinai-77"})
    assert "HIF 本机策略包" not in visible
    assert "HIF 选人检查" not in visible
    assert options["ProduceChinaiMenuSettings"] == {"model": "hif8"}
    assert options["ProduceChinaiBattleSettings"] == {"engine": "hybrid"}
    assert options["ProduceHiroHifFinalsSettings"]["chinai_potential_rank"] == "1"

    visible, options = active_settings(variant, preset | {"HIF 全程方案": "custom"})
    assert "HIF 本机策略包" not in visible
    assert "HIF 选人检查" not in visible
    assert options["ProduceChinaiMenuSettings"] == {"model": "legacy"}
    assert options["ProduceChinaiBattleSettings"] == {"engine": "solver"}
    assert options["ProduceHifQualifierBattleSettings"] == {"algorithm": "recommended"}
    assert options["ProduceHiroHifFinalsSettings"] == {"battle_policy": "fast"}

    visible, options = active_settings(variant, preset | {"培育难度": "HIF（提前支持）", "HIF 推进模式": "HIF ChinAI 77"})
    assert "HIF 本机策略包" not in visible
    assert options["ProduceChinaiMenuSettings"] == {"model": "legacy"}
    assert options["ProduceChinaiBattleSettings"] == {"engine": "hybrid"}


@pytest.mark.parametrize("variant", ["produce", "produce_cn"])
def test_rental_overrides_stay_with_active_package_and_selected_mode(variant):
    rental = "ProduceHifRentalSettings"
    empty = {"mode": "auto", "support_id": "", "min_level": ""}
    details = {"HIF 指定支援卡", "HIF 借卡完整卡号", "HIF 借卡最低等级"}
    saved = {
        "培育难度": "HIF Hiro 全流程",
        "HIF 全程方案": "local-package",
        "HIF 支援借卡": "fixed",
        "HIF 指定支援卡": "s_card-3-0085",
        "HIF 借卡完整卡号": {"hif_rental_support_id": "s_card-2-0007"},
        "HIF 借卡最低等级": {"hif_rental_min_level": "50"},
        "HIF 选人检查": "manual",
    }
    visible, nodes = active_settings(variant, saved)
    assert details & visible == {"HIF 指定支援卡", "HIF 借卡最低等级"}
    assert nodes[rental] == {"mode": "fixed", "support_id": "s_card-3-0085", "min_level": "50"}
    assert nodes["ProduceHifDisplaySettings"] == {"mode": "manual"}
    assert nodes["ProduceChinaiMenuSettings"] == {"model": "package", "hif_package_id": "sora-hif11"}
    visible, nodes = active_settings(variant, saved | {"HIF 指定支援卡": "custom"})
    assert details <= visible
    assert nodes[rental] == {"mode": "fixed", "support_id": "s_card-2-0007", "min_level": "50"}
    # A new fixed-mode preset must never silently select the first real card.
    visible, nodes = active_settings(variant, {k: v for k, v in saved.items() if k not in details})
    assert nodes[rental] == empty | {"mode": "fixed"}
    assert "HIF 借卡完整卡号" not in visible
    for mode in ("auto", "manual"):
        visible, nodes = active_settings(variant, saved | {"HIF 支援借卡": mode, "HIF 指定支援卡": "custom"})
        assert details.isdisjoint(visible)
        assert nodes[rental] == empty | {"mode": mode}
    for choices in ({"HIF 全程方案": "custom"}, {"HIF 全程方案": "chinai-77"},
                    {"培育难度": "HIF 選抜試験自动"}, {"培育难度": "HIF（提前支持）"}, {"培育难度": "初"}):
        visible, nodes = active_settings(variant, saved | choices)
        assert (details | {"HIF 支援借卡"}).isdisjoint(visible)
        assert nodes[rental] == empty


def test_rental_catalogue_maps_each_localized_card_to_its_full_id():
    options = load("tasks/produce.json")["option"]
    listing = options["HIF 指定支援卡"]
    placeholder, *cards, custom = listing["cases"]
    assert listing["default_case"] == placeholder["name"] == "none"
    assert custom["name"] == "custom" and custom["option"] == ["HIF 借卡完整卡号"]
    # Keep these indices stable for desktop presets. The first entry is a placeholder.
    groups = {
        "Da": (30, 46, 55, 69, 70, 85, -7, -62, -81),
        "Vo": (44, 75, 98),
        "Vi": (64, 93, 97, 99, 111),
        "HP": (100,),
    }
    translations = [load(f"lang/{lang}.json") for lang in ("zh-CN", "zh-Hant")]
    aliases = {card["id"]: card["name"] for card in load("data/support_cards.json")}
    expected = [(attr, number) for attr, numbers in groups.items() for number in numbers]
    assert len(cards) == len({c["name"] for c in cards}) == len(expected) == 18
    for case, (attr, number) in zip(cards, expected, strict=True):
        sid = f"s_card-{3 if number > 0 else 2}-{abs(number):04d}"
        assert case["name"] == sid and case["label"] == f"$HIF 借卡 {sid}"
        assert case["pipeline_override"] == {"ProduceHifRentalSettings": {"attach": {"support_id": sid}}}
        simplified, traditional = [lang[case["label"][1:]] for lang in translations]
        prefix = f"{attr} {'SSR' if number > 0 else 'SR'} · "
        assert simplified.startswith(prefix) and simplified.removeprefix(prefix).strip()
        assert simplified.split("／")[0] == traditional.split("／")[0]
        if sid in aliases:
            assert simplified.endswith("／" + aliases[sid])


def test_rental_inputs_require_full_card_ids_and_optional_integer_level():
    options = load("tasks/produce.json")["option"]
    card, = options["HIF 借卡完整卡号"]["inputs"]
    level, = options["HIF 借卡最低等级"]["inputs"]
    for field in (card, level):
        assert field["default"] == "" and field["pipeline_type"] == "string"
    code = re.compile(card["verify"])
    for valid in ("s_card-1-0000", "s_card-2-0007", "s_card-3-0085"):
        assert code.fullmatch(valid)
    for invalid in ("", "85", "0085", "s_card-3-85", "s_card-4-0085", "S_card-3-0085", "s_card-3-0085\n",
                    "s_card-3-0085 ", "s_card-3-００８５", "../s_card-3-0085"):
        assert not code.match(invalid)
    threshold = re.compile(level["verify"])
    assert threshold.fullmatch("") and all(threshold.fullmatch(str(i)) for i in range(1, 61))
    for invalid in ("0", "01", "-1", "61", "600", "1.2", "60\n", "６０", " 60"):
        assert not threshold.match(invalid)


def test_package_input_uses_a_single_local_id_and_compatible_account_fields():
    options = load("tasks/produce.json")["option"]
    field, *account = options["HIF 本机策略包"]["inputs"]
    assert account == options["HIF 千奈资料"]["inputs"]
    assert field["name"] == "hif_package_id" and field["pipeline_type"] == "string"
    check = re.compile(field["verify"])
    for valid in (field["default"], "1", "idol_2-kit", "a" * 64, "con-1"):
        assert check.fullmatch(valid)
    for invalid in ("", "_abc", "-abc", "a" * 65, "hif 11", "a\n", "Upper", "idol/v1", "a.b",
                    "con", "prn", "nul", "aux", "com1", "lpt9"):
        assert not check.match(invalid)


@pytest.mark.parametrize("language", ["zh-CN", "zh-Hant"])
def test_package_ui_has_localized_fields_and_operation_warnings(language):
    options = load("tasks/produce.json")["option"]
    case, = (c for c in options["HIF 全程方案"]["cases"] if c["name"] == "local-package")
    option = options["HIF 本机策略包"]
    texts = load(f"lang/{language}.json")
    display = options["HIF 选人检查"]
    assert display["default_case"] == "preview"
    assert "AP" in texts[display["cases"][1]["label"][1:]]
    for item in (case, option, *option["inputs"], display, *display["cases"]):
        for key in ("label", "description", "pattern_msg"):
            if key in item:
                assert item[key].startswith("$") and texts[item[key][1:]]
    assert "91" in texts[case["label"][1:]]
    for name in ("HIF 支援借卡", "HIF 指定支援卡", "HIF 借卡完整卡号", "HIF 借卡最低等级"):
        current = options[name]
        for item in (current, *current.get("cases", []), *current.get("inputs", [])):
            for key in ("label", "description", "pattern_msg"):
                if key in item:
                    assert item[key].startswith("$") and texts[item[key][1:]]
    assert "180" in texts["HIF 手动借卡说明"] and "決定" in texts["HIF 手动借卡说明"]
    assert "停止" in texts["HIF 指定借卡说明"] and "18" in texts["HIF 指定支援卡说明"]
    warning = texts[case["description"][1:]]
    assert "AP" in warning and "停止" in warning and "飲料" in warning.replace("饮", "飲")
    assert all("千奈" not in texts[field["label"][1:]] for field in option["inputs"])
