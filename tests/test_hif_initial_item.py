"""Exercise the real segment initializer and the formation callback, without a device."""

import json
from types import SimpleNamespace as NS

import pytest

from agent.route import chinai77, hiro_cultivation


def forbidden(*args, **kwargs):
    pytest.fail("initial item resolution must not invoke an exam or a device")


def start_segment(tmp_path, idol, mode, actor):
    trace = hiro_cultivation._Trace(tmp_path, mode, lambda _: None, None)
    actor.begin_segment(mode, trace=trace)
    runtime = NS(clock=lambda: 0., sleep=forbidden, screen=NS(frame=None), classify=forbidden)
    _, core = hiro_cultivation._new_runtime(
        runtime, trace, mode=mode, difficulty="pro" if mode in ("hajime", "nia") else None,
        skin=idol.replace("i_card-", "i_card-skin-"), main_attr="Da", play_exam=forbidden, fallback=forbidden,
        log=lambda _: None, retry=False, reward_policy="hiro",
    )
    return core.s


@pytest.fixture(scope="module")
def master():
    db = chinai77._master()
    yield db
    db.catalog.db.close()


@pytest.fixture
def open_segment(tmp_path, master):
    from agent.route.chinai77_state import ChinaiState

    def create(*, rank=None, prior=None, idol=chinai77.IDOL, package=True, mode="qualify", skin_idol=None):
        tracker = ChinaiState(master, idol=idol, history=True)
        if rank is not None:
            tracker.update(potential_rank=rank)
        actor = chinai77.Campaign(None, tracker, {}, package=NS(idol=idol) if package else None)
        if prior is not None:
            state = dict(mode="produce", produce=dict(step=1, items=prior))
            (tmp_path / "steps.jsonl").write_text(json.dumps(dict(seq=7, state=state)) + "\n", encoding="utf-8")
        token = chinai77._active.set(actor if package else None)
        try:
            return actor, start_segment(tmp_path, skin_idol or idol, mode, actor)
        finally:
            chinai77._active.reset(token)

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


@pytest.mark.parametrize("mode", ["hajime", "nia"])
def test_other_modes_ignore_an_outer_campaign(open_segment, mode):
    actor, session = open_segment(mode=mode, rank=2)
    assert session.state.produce["items"] == [actor.tracker.own_item(0)]


def test_main_uses_its_own_runtime_idol(open_segment, master):
    actor, session = open_segment(mode="main", rank=2)
    assert session.state.produce["items"] == [actor.tracker.own_item(2)]
    other = "i_card-hrnm-3-017"
    actor, session = open_segment(mode="main", rank=2, skin_idol=other)
    assert session.state.produce["items"] == [master.catalog.one("IdolCard", other)["beforeProduceItemId"]]


@pytest.mark.parametrize("resuming", [False, True])
def test_legacy_entry_only_reconciles_a_new_opening(monkeypatch, master, resuming):
    from contextlib import nullcontext

    from test_live_core_routes import Device

    from agent.production.runtime import loop
    from agent.route.chinai77_state import ChinaiState

    actor = chinai77.Campaign(None, ChinaiState(master), {})
    device = Device()
    rt = loop.Runtime(device, forbidden, interrupts=(), sleep=forbidden)
    seen = []

    def enter(runtime):
        assert runtime.session.state.produce["items"] == [actor.tracker.own_item(0)]
        actor.tracker.update(potential_rank=2)
        return "resume" if resuming else None

    def first_menu(runtime, mode, log):
        seen.append(runtime.session.state.produce["items"])

    monkeypatch.setattr(hiro_cultivation, "hiro_maa_route", lambda *a, **kw: nullcontext(rt))
    monkeypatch.setattr(hiro_cultivation, "_run_cultivation_steps", first_menu)
    monkeypatch.setattr(hiro_cultivation, "_resume_native_exam_page", lambda *a: True)
    token = chinai77._active.set(actor)
    try:
        hiro_cultivation.run_hiro_cultivation(
            device, forbidden, mode="qualify", skin=actor.idol, enter=enter,
            play_exam=forbidden, log=lambda _: None,
        )
    finally:
        chinai77._active.reset(token)
    assert seen == [[actor.tracker.own_item(0 if resuming else 2)]]
    assert not device.taps
