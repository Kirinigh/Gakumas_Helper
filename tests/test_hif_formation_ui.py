"""Only active qualifier choices may influence the current run."""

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
@pytest.mark.parametrize("route", ["HIF 選抜試験自动", "HIF Hiro 全流程"])
def test_rental_overrides_stay_with_the_selected_qualifier_and_mode(variant, route):
    rental = "ProduceHifRentalSettings"
    empty = {"mode": "auto", "support_id": "", "min_level": ""}
    details = {"HIF 指定支援卡", "HIF 借卡最低等级"}
    saved = {
        "培育难度": route,
        "HIF 支援借卡": "fixed",
        "HIF 指定支援卡": "s_card-3-0085",
        "HIF 借卡最低等级": {"hif_rental_min_level": "50"},
        "HIF 选人检查": "manual",
    }
    visible, nodes = active_settings(variant, saved)
    assert details & visible == {"HIF 指定支援卡", "HIF 借卡最低等级"}
    assert nodes[rental] == {"mode": "fixed", "support_id": "s_card-3-0085", "min_level": "50"}
    assert nodes["ProduceHifDisplaySettings"] == {"mode": "manual"}
    # A new fixed-mode preset must never silently select the first real card.
    visible, nodes = active_settings(variant, {k: v for k, v in saved.items() if k not in details})
    assert nodes[rental] == empty | {"mode": "fixed"}
    for mode in ("auto", "manual"):
        visible, nodes = active_settings(variant, saved | {"HIF 支援借卡": mode})
        assert details.isdisjoint(visible)
        assert nodes[rental] == empty | {"mode": mode}
    visible, nodes = active_settings(variant, {"培育难度": route})
    assert nodes[rental] == empty and nodes["ProduceHifDisplaySettings"] == {"mode": "auto"}
    assert {"HIF 支援借卡", "HIF 选人检查"} <= visible
    for name, scheme in [("HIF Hiro 全流程", "chinai-77"), ("HIF（提前支持）", "custom"),
                         ("HIF 選抜試験", "custom"), ("初", "custom"), ("NIA", "custom")]:
        visible, nodes = active_settings(variant, saved | {"培育难度": name, "HIF 全程方案": scheme})
        assert nodes[rental] == empty and nodes["ProduceHifDisplaySettings"] == {"mode": "auto"}
        assert (details | {"HIF 支援借卡", "HIF 选人检查"}).isdisjoint(visible)


def test_rental_catalogue_maps_each_localized_card_to_its_full_id():
    options = load("tasks/produce.json")["option"]
    listing = options["HIF 指定支援卡"]
    placeholder, *cards = listing["cases"]
    assert listing["default_case"] == placeholder["name"] == "none"
    translations = [load(f"lang/{lang}.json") for lang in ("zh-CN", "zh-Hant")]
    aliases = {card["id"]: card["name"] for card in load("data/support_cards.json")}
    assert len(cards) == len({c["name"] for c in cards}) == 220
    assert aliases.keys() <= {c["name"] for c in cards}
    for case in cards:
        sid = case["name"]
        assert re.fullmatch(r"s_card-[123]-[0-9]{4}", sid)
        assert case["name"] == sid and case["label"] == f"$HIF 借卡 {sid}"
        assert case["pipeline_override"] == {"ProduceHifRentalSettings": {"attach": {"support_id": sid}}}
        simplified, traditional = [lang[case["label"][1:]] for lang in translations]
        for label in (simplified, traditional):
            assert re.fullmatch(r"(Vo|Da|Vi|HP) (SSR|SR|R) · .+ · .+", label)
            assert sid not in label
        assert simplified.split(" · ")[-1].split("／")[0] == traditional.split(" · ")[-1].split("／")[0]
        if sid in aliases:
            assert simplified.endswith("／" + aliases[sid])


def test_rental_level_is_optional_and_support_is_chosen_by_name():
    options = load("tasks/produce.json")["option"]
    level, = options["HIF 借卡最低等级"]["inputs"]
    assert level["default"] == "" and level["pipeline_type"] == "string"
    assert not any(c.get("option") for c in options["HIF 指定支援卡"]["cases"])
    threshold = re.compile(level["verify"])
    assert threshold.fullmatch("") and all(threshold.fullmatch(str(i)) for i in range(1, 61))
    for invalid in ("0", "01", "-1", "61", "600", "1.2", "60\n", "６０", " 60"):
        assert not threshold.match(invalid)
