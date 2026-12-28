"""Exercise the real segment initializer and the formation callback, without a device."""

import json
from types import SimpleNamespace as NS

import pytest

from agent.route import chinai77, hiro_cultivation
from agent.live_decision.hiro_runtime import hiro_module, hiro_runtime_root


def forbidden(*args, **kwargs):
    pytest.fail("initial item resolution must not invoke an exam or a device")


@pytest.fixture(scope="module")
def master():
    if not (hiro_runtime_root() / "vendor/gakumas-player/data/master/current.json").is_file():
        pytest.skip("requires the pinned offline catalogue")
    hiro_module("sim")
    from gakumas_exam.master import Master

    db = Master()
    yield db
    db.catalog.db.close()


@pytest.fixture
def open_segment(tmp_path, master):
    from agent.route.chinai77_state import ChinaiState

    def create(*, rank=None, prior=None, idol=chinai77.IDOL, package=True, mode="qualify"):
        tracker = ChinaiState(master, idol=idol, history=True)
        if rank is not None:
            tracker.update(potential_rank=rank)
        actor = chinai77.Campaign(None, tracker, {}, package=NS(idol=idol) if package else None)
        trace = hiro_cultivation._Trace(tmp_path, mode, lambda _: None, None)
        if prior is not None:
            state = dict(mode="produce", produce=dict(step=1, items=prior))
            (tmp_path / "steps.jsonl").write_text(json.dumps(dict(seq=7, state=state)) + "\n", encoding="utf-8")
        actor.begin_segment(mode, trace=trace)
        runtime = NS(clock=lambda: 0., sleep=forbidden, screen=NS(frame=None), classify=forbidden)
        token = chinai77._active.set(actor if package else None)
        try:
            _, core = hiro_cultivation._new_runtime(
                runtime, trace, mode=mode, difficulty=None, skin=idol.replace("i_card-", "i_card-skin-"),
                main_attr="Da", play_exam=forbidden, fallback=forbidden, log=lambda _: None,
                retry=False, reward_policy="hiro",
            )
        finally:
            chinai77._active.reset(token)
        return actor, core.s

    return create


@pytest.mark.parametrize("idol", [chinai77.IDOL, "i_card-hrnm-3-017"])
@pytest.mark.parametrize("rank", range(5))
@pytest.mark.parametrize("late", [False, True])
def test_initial_item_uses_the_confirmed_rank_before_charge(open_segment, idol, rank, late):
    actor, session = open_segment(idol=idol, rank=None if late else rank)
    tracker = actor.tracker
    if late:
        assert session.state.produce["items"] == [tracker.idol["beforeProduceItemId"]]
        tracker.update(**tracker.visible_account([f"才能開花{rank}"]))
    else:
        assert session.state.produce["items"] == [tracker.own_item(rank)]
    actor.formation["verify"] = lambda: tracker.bind_formation({"idol": {"id": idol, "potential_rank": rank}})
    actor.verify_formation()
    actor.verify_formation()
    assert session.state.produce["items"] == [tracker.own_item(rank)]


@pytest.mark.parametrize("prior", [["pitem_01-3-174-0"], ["pitem_01-3-174-1"],
                                    ["pitem_01-3-174-0", "pitem_01-3-174-1"]])
def test_restored_items_are_not_new_inferences(open_segment, prior):
    actor, session = open_segment(prior=prior)
    actor.formation["verify"] = lambda: actor.tracker.update(potential_rank=2)
    actor.verify_formation()
    assert session.state.produce["items"] == prior


@pytest.mark.parametrize("change", ["screen", "new_source", "other_item", "other_segment", "unknown"])
def test_late_confirmation_does_not_override_other_evidence(open_segment, change):
    actor, session = open_segment()
    old = actor.tracker.idol["beforeProduceItemId"]
    if change == "screen":
        session.state.sources["produce.items"] = NS(origin="screen", seq=3)
    elif change == "new_source":
        session.state.sources["produce.items"] = NS(origin="infer", seq=0)
    elif change == "other_item":
        session.state.produce["items"].append("pitem_00-3-265-0")
    elif change == "other_segment":
        actor.begin_segment("main")
    actor.formation["verify"] = lambda: actor.tracker.update(potential_rank=None if change == "unknown" else 2)
    actor.verify_formation()
    assert session.state.produce["items"] == ([old, "pitem_00-3-265-0"] if change == "other_item" else [old])


def test_confirmed_roster_can_supply_rank_and_failed_preflight_cannot(open_segment):
    actor, session = open_segment()

    def confirm():
        actor.tracker.update(potential_rank=2)
        raise ValueError("unconfirmed roster")

    actor.formation["verify"] = confirm
    with pytest.raises(ValueError, match="unconfirmed roster"):
        actor.verify_formation()
    assert session.state.produce["items"] == [actor.tracker.own_item(0)]
    actor.formation["verify"] = lambda: actor.tracker.update(potential_rank=2)
    actor.verify_formation()
    assert session.state.produce["items"] == [actor.tracker.own_item(2)]


def test_ordinary_hif_host_keeps_the_original_inference(open_segment):
    actor, session = open_segment(rank=2, package=False)
    assert session.state.produce["items"] == [actor.tracker.idol["beforeProduceItemId"]]
