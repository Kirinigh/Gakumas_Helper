"""First-day formation, native session and menu receipts, without a device or a model."""

from types import SimpleNamespace

import pytest
from test_hif_initial_item import start_segment

from agent.production import contracts as ctl
from agent.route.chinai77 import IDOL, PROFILE, prepare
from agent.production.brain.deciders import _invalid_decision


class LocalMenu:
    """Only the policy response is simulated. Do not replace the host encoder."""

    def __init__(self, invalid):
        self.invalid = invalid
        self.requests = []

    def send(self, data):
        self.requests.append(data)
        if "preflight" in data:
            return {"verified": True}
        return dict(model="fixture.v1", slots=[1, 2], logits=[0, 5], slot=1 if self.invalid else 2,
                    blocked_slots=[], prior={"step": 1})

    def close(self):
        pass


@pytest.mark.parametrize("idol, invalid, unique, rank, late", [
    (IDOL, False, 1, 1, False), (IDOL, True, 1, 1, False), ("i_card-hrnm-3-017", False, 2, 1, False),
    (IDOL, False, 1, 2, False), (IDOL, False, 1, 2, True),
])
def test_first_day_host_maps_original_slot_and_records_execution(tmp_path, monkeypatch, idol, invalid, unique, rank, late):
    from agent.route import hif_package
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    menu = LocalMenu(invalid)
    pkg = SimpleNamespace(idol=idol, package_id="test", identity="fixture", menu_model="fixture.v1",
                          allow_consult_discard=True, open_menu=lambda: menu,
                          exam="public91-v1", master="fixture", open_exam=lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(hif_package, "load_package", lambda *_: pkg)
    settings = dict(chinai_menu="package", chinai_opening="package", hif_package_id="test",
                    chinai_level_limit_rank=6, chinai_potential_rank="" if late else rank, chinai_dearness_level=37,
                    chinai_panel_04=5, chinai_panel_06=0)
    host = prepare(full=True, idol=idol, qualifier=PROFILE, finals=PROFILE, settings=settings)
    report = dict(trace_run="one", idol=idol, exam_policies={"qualify": PROFILE, "main": PROFILE})
    state = ctl.GameState(mode="produce", seq=1, produce=dict(
        mode="produce-007", step=1, stamina=40, max_stamina=40, produce_point=230, star=30,
        params=dict(Vo=275, Da=355, Vi=255), growth_permil=dict(Vo=1230, Da=1603, Vi=1484),
        drink_capacity=4, drinks=[]))
    state.page.name = "ACTION_SELECT"
    # The calendar lists shop, gift and guidance. The screen order differs,
    # shop is disabled, and rest is unavailable with full stamina.
    state.page_fields = dict(complete=True, options=[dict(option="special_guidance"), dict(option="rest"),
                                                    dict(option="shop", disabled=True), dict(option="gift")])
    team = [("3-0030", 60), ("3-0069", 55), ("2-0007", 50), ("3-0070", 55), ("3-0099", 40), ("3-0064", 60)]
    form = dict(idol=dict(id=idol, level_limit_rank=6, potential_rank=rank),
                account=dict(dearness_level=37, growth_panel=host.account["growth_panel"]),
                supports=[dict(id="s_card-" + c, level=n, rental=i == 5) for i, (c, n) in enumerate(team)],
                memories=[])
    try:
        with host.bind(report, None, lambda: None):
            session = start_segment(tmp_path, idol, "qualify", host)
            if late:
                host.tracker.update(**host.tracker.visible_account([f"才能開花{rank}"]))
            host.formation["verify"] = lambda: host.policy.confirm_formation(form)
            host.verify_formation()
            # Keep the actual initialization and source when the first menu becomes visible.
            state.produce = {**session.state.produce, **state.produce}
            state.sources = session.state.sources.copy()
            session.state = state
            assert state.produce["items"] == [host.tracker.own_item(rank)]

            def decide():
                return host.produce_decide(state.page.name, state, None, {}, context=None,
                                           invalid=_invalid_decision, mode="hif", idol=idol)

            if invalid:
                with pytest.raises(ChinaiAcceptanceError, match="ACTION_SELECT"):
                    decide()
                assert not host.planned and "executions" not in host.policy.data
                return
            choice, why = decide()
            assert why is None and choice.plugin == PROFILE
            assert choice.action.kind == ctl.ActionKind.PRODUCE_NEXT
            assert choice.action.args["option"] == "special_guidance"
            request = menu.requests[-1]
            assert request["row"]["slots"] == [1, 2]
            assert request["row"]["state"]["star_permil"] == 500
            assert request["row"]["state"]["auditions"] == {}
            view = request["row"]["state"]
            assert view["idol"] == idol and view["wappen"] == 0
            own = {host.tracker.own_item(0), host.tracker.own_item(2)}
            assert [item["id"] for item in view["items"] if item["id"] in own] == [host.tracker.own_item(rank)]
            assert len(view["deck"]) == len(host.tracker.initial_deck) + unique
            assert all(card["up"] == 1 for card in view["deck"][-unique:])
            assert request["start"]["formation"] == form
            assert host.policy.data["last"]["slot"] == 2
            step = ctl.Step(1, 0., ctl.Observation(1, 0., ctl.PageObs(state.page.name)), state, decision=choice,
                            execution=ctl.ExecutionResult(choice.action, True),
                            observations_after=[ctl.Observation(2, 1., ctl.PageObs("SPECIAL_GUIDANCE"))])
            host.observe(step)
            host.observe(step)
            record = report["chinai77"]["package"]["executions"]["qualify"]
            assert record["receipts"] == record["page_changes"] == record["succeeded"] == 1
            assert report["chinai77"]["state"]["visit"]["option"] == "special_guidance"
    finally:
        host.tracker.master.catalog.db.close()
