"""Two synthetic packs through the same campaign, menu and exam adapters, no game."""
from types import SimpleNamespace

import pytest
from test_hif_package import IDOL, OTHER, install  # noqa: F401

from agent.route.chinai77 import Campaign, current_campaign
from agent.route.hif_package import load_package
from agent.route.hif_package_menu import PackageMenu

# These workers only demonstrate the transport and slot contracts, not model quality.
WORKER = """
for line in sys.stdin.buffer:
    msg = json.loads(line)
    idol, model = ready["idol"], ready["model"]
    if ready["role"] == "exam":
        data = msg.pop("data")
        assert msg["idol"] == data["exam"]["idol"] == idol
        assert "seed" not in data
        action = data["legal"][preferred]
        reply = dict(msg, result=dict(action=action, worlds=1, expansions=1, evaluation=dict(objective="test")))
    elif "preflight" in msg:
        reply = dict(verified=msg["preflight"]["idol"]["id"] == idol)
    elif msg.get("restore"):
        reply = dict(ready=msg["prior"]["idol"] == idol, model=model)
    else:
        row = msg["row"]
        assert row["state"]["idol"] == idol and "seed" not in row["state"]
        assert row["slots"] == [1, 3]
        prior = msg.get("prior") or {"calls": 0, "idol": idol}
        assert prior["idol"] == idol
        prior["calls"] += 1
        scores = [1., 0.] if preferred == 0 else [0., 1.]
        reply = dict(slots=row["slots"], model=model, logits=scores, blocked_slots=[],
                     slot=row["slots"][preferred], prior=prior)
    print(json.dumps(reply), flush=True)
"""


def campaign(package_id, idol):
    package = load_package(package_id, idol)
    tracker = SimpleNamespace(
        update=lambda **kw: None, restore_state=lambda state: None,
        export_state=lambda: {"account": {}, "facts": {"memory_cards": {}}},
        observe_item_icons=lambda state, icons: {},
    )
    return Campaign(PackageMenu(package), tracker, {}, package=package)


def test_cases_share_adapters_but_not_a_save(install, monkeypatch):
    # Only replace formation acquisition. The two processes, hashes and callbacks are real.
    monkeypatch.setattr("agent.route.chinai77_roster.preflight_formation", lambda tracker, form: {"observed": True})
    cases = (("first", IDOL), ("second", OTHER))
    reports = []
    for index, (package_id, idol) in enumerate(cases):
        install(package_id, idol, worker=f"preferred={index}\n" + WORKER, menu=package_id + "-menu-v1", exam="public91-v1")
        plan = campaign(package_id, idol)
        report = dict(idol=idol, trace_run=f"session-{index}", exam_policies={"qualifier": "package", "finals": "package"})
        with plan.bind(report, None, lambda: None):
            assert current_campaign() is plan
            plan.policy.confirm_formation({"idol": {"id": idol}})
            state = dict(idol=idol, produce_id="produce-007", step=1, queue=[{"t": "day"}], seed="not-for-policies")
            game = SimpleNamespace(s=state, options=lambda: [{"auto": True}, {}, {"disabled": True}, {}])
            assert plan.policy.choose("selection", game, [0, 1, 2, 3]) == (1, 3)[index]
            assert game.ranking["model"] == package_id + "-menu-v1"
            observation = dict(v="uiobs.v2", exam={"idol": idol}, legal=[["play", 0], ["end"]], seed="not-for-policies")
            assert plan.exam_provider.search(observation)["action"] == observation["legal"][index]
            with pytest.raises(ValueError, match="unsupported_exam"):
                plan.exam_provider.search(dict(observation, exam={"idol": cases[1-index][1]}))
            plan.save()
        assert plan.exam_provider is None and plan.policy.worker is None and current_campaign() is None
        assert report["chinai77"]["package"]["prior"] == {"calls": 1, "idol": idol}
        reports.append(report)

    old = reports[0]
    new = dict(old, start_mode="resume")
    with campaign(*cases[0]).bind(dict(new), old, lambda: None) as resumed:
        assert resumed.policy.data["calls"] == 1
    with pytest.raises(ValueError):
        with campaign(*cases[1]).bind(dict(new, idol=OTHER), old, lambda: None):
            pytest.fail("a second idol reused the first idol's save")

    # Even the original ID must not be enough to resume after a content change.
    install(*cases[0], worker="preferred=1\n" + WORKER, menu="first-menu-v1", exam="public91-v1")
    with pytest.raises(ValueError, match="策略包身份"):
        with campaign(*cases[0]).bind(dict(new), old, lambda: None):
            pytest.fail("different registered bytes inherited a previous run")
