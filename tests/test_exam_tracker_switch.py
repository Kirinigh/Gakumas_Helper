"""Task settings and the user-visible, receipt-only tracker summary."""

import sys
import json
from types import SimpleNamespace
from pathlib import Path

import pytest

from agent.exam_tracker import _task_setting, untracked_exam
from agent.exam_tracker.progress import Progress

ROOT = Path(__file__).resolve().parents[1] / "assets"
HIF = "HIF 锁种跟踪"
TOWER = "偶像之路锁种跟踪"


def _data(path):
    return json.loads((ROOT / path).read_bytes())


def _cases(option):
    return {case["name"]: case for case in option["cases"]}


def test_tracker_is_independent_of_strategy_and_high_score_sampling():
    options = _data("tasks/produce.json")["option"]
    routes = _cases(options["培育难度"])
    for key, previous in (("HIF 選抜試験自动", "HIF 仅选拔出牌策略"), ("HIF Hiro 全流程", "HIF 全程方案")):
        names = routes[key]["option"]
        assert names[names.index(previous) + 1] == HIF
    assert all(HIF not in case.get("option", []) for key, case in routes.items() if key not in ("HIF 選抜試験自动", "HIF Hiro 全流程"))
    modes = _cases(options["HIF 推进模式"])
    active = {name for name, case in modes.items() if HIF in case.get("option", [])}
    assert active == {"HIF UINet 2.1", "HIF ChinAI 77", "HIF 非战斗推进"}
    for name in active:
        options = modes[name]["option"]
        assert options[options.index(HIF) + 1] == "培育演出方式"
        assert options.index(HIF) > options.index("允许战败")
    tower = _data("interface.json")["option"]
    road = _cases(tower["偶像之路运行模式"])
    normal = road["climb"]["option"]
    assert normal[normal.index("偶像之路出牌策略") + 1] == TOWER
    assert TOWER not in road["auto"]["option"] and "偶像之路重新锁种" not in normal
    assert all("偶像之路重新锁种" in c["option"] and TOWER not in c["option"] for c in tower["偶像之路高分操作"]["cases"])


@pytest.mark.parametrize(
    "name,interface,pipeline,node,profile,other",
    [
        (HIF, "tasks/produce.json", "ProduceHifAdvance", "ProduceHifTrackerSettings", "hif", "tower"),
        (TOWER, "interface.json", "IdolRoad", "IdolRoadTrackerSettings", "tower", "hif"),
    ],
)
def test_switch_only_overrides_its_own_settings(name, interface, pipeline, node, profile, other):
    option = _data(interface)["option"][name]
    assert option["type"] == "switch" and option["default_case"] == "No"
    for locale, label in (("zh-CN", "启用锁种跟踪"), ("zh-Hant", "啟用鎖種追蹤")):
        translations = _data(f"lang/{locale}.json")
        assert translations[option["label"].removeprefix("$")] == label
        assert translations[option["description"].removeprefix("$")]
    nodes = _data(f"resource/base/pipeline/{pipeline}.json")
    assert nodes[node]["enabled"] is False
    host = SimpleNamespace(context=SimpleNamespace(get_node_data=nodes.get))
    assert _task_setting(host, profile) is None
    for choice, enabled in (("No", False), ("Yes", True), ("No", False)):
        patch = _cases(option)[choice]["pipeline_override"]
        assert patch == {node: {"attach": {"shadow": enabled}}}
        nodes[node].update(patch[node])
        assert _task_setting(host, profile) is enabled
        assert _task_setting(host, other) is None


@pytest.fixture
def messages(monkeypatch):
    lines = []
    monkeypatch.setitem(sys.modules, "agent.utils", SimpleNamespace(logger=SimpleNamespace(info=lines.append)))
    return lines


def test_task_log_deduplicates_and_never_exposes_the_private_replay(messages):
    progress = Progress(SimpleNamespace(profile="hif", stage="r2"))
    row = dict(
        steps=1,
        status="ambiguous",
        mode="verify",
        candidates=1412,
        resources_verified=True,
        order_verified=True,
        seed=987654321,
        trace=["private-card-name"],
        attempt="hidden-attempt",
    )
    progress.update(row)
    progress.update(dict(row, steps=2))
    assert len(messages) == 2 and "候选 1,412 个" in messages[1]
    progress.update(dict(row, steps=3, candidates=1, status="verified"))
    assert "第 3 步回放" in messages[-1] and "验证通过" in messages[-1]
    progress.finished = True
    progress.update(dict(row, steps=4, superseded=True))
    assert len(messages) == 3
    progress.update(dict(row, candidates=1, status="closed", verified_before_result=True, observed_score=0, observed_minus_model=0))
    assert len(messages) == 4 and "结算分一致" in messages[-1]
    assert all("HIF 本战第 2 轮" in line and "锁种跟踪" in line for line in messages)
    assert all(token not in str(messages) for token in ("987654321", "private-card-name", "hidden-attempt"))


@pytest.mark.parametrize(
    "fields,expected",
    [
        (dict(status="state_only"), "动作回执"),
        (dict(status="unverified"), "不一致"),
        (dict(status="ambiguous"), "尚未锁定"),
        (dict(status="incomplete", reason="opening_bank_overflow", candidates=None), "候选过多"),
        (dict(status="unavailable", reason="missing_binary"), "缺少跟踪程序"),
        (dict(status="unavailable", reason="missing_master"), "缺少跟踪主表"),
        (dict(mode="observe", order_verified=False), "洗牌前牌序"),
        (dict(mode="observe", missing=["opening_before_resume"]), "续局"),
        (dict(mode="observe", verification_issue="schedule_mismatch"), "配额不符"),
        (dict(resources_verified=False), "仅供参考"),
        (dict(public_gauge_repaired=True), "校正数值"),
        (dict(status="closed", verified_before_result=False, observed_score=1122), "未能确认"),
        (dict(status="closed", verified_before_result=True, observed_score=1122, observed_minus_model=-12), "相差 12 分"),
        (dict(status="closed", verified_before_result=True, observed_score=1122), "缺少可比"),
    ],
)
def test_one_candidate_never_implies_verification(fields, expected, messages):
    progress = Progress(SimpleNamespace(profile="tower", stage="17"))
    progress.update(dict(dict(mode="verify", steps=2, candidates=1, status="verified", resources_verified=True, order_verified=True), **fields))
    assert "偶像之路第 17 层" in messages[-1] and expected in messages[-1]
    assert "验证通过" not in messages[-1]


def test_no_native_receipts_and_unrelated_tasks(messages):
    host = SimpleNamespace(context=SimpleNamespace(get_node_data=lambda _: {"attach": {"shadow": True}}))
    for name in ("lesson-1", "nia-final", "hajime-final", "tower-result"):
        untracked_exam(host, name)
    assert not messages
    for name in ("qualify-3", "r1", "tower-recommended"):
        untracked_exam(host, name)
    assert len(messages) == 3 and all("按原策略继续" in line for line in messages)
    host.context.get_node_data = lambda _: {"attach": {"shadow": False}}
    untracked_exam(host, "qualify-1")
    assert len(messages) == 3
