"""Public evidence boundary. Real engine comparisons use the separately pinned local sources."""

import json
from copy import deepcopy
from types import SimpleNamespace
from dataclasses import replace

import pytest

from tools.task275.engine_tracker.rule77 import compare_hif
from tools.task275.engine_tracker.evidence import (
    Exam,
    Replay,
    track,
    hif_pool,
    action_tokens,
    tower_loadout,
    observed_types,
)

R1 = Exam("run-1", "r1", "attempt-1", "hif")
POOL = {"order": [2, 3, 1], "counts": [3, 2, 1]}
SCHEDULE = (2, 3, 1, 2, 3, 2, 1, 3, 2)
OPENING = {"produce_id": "produce-008", "round": "mid1", "deck_cards": [{"produce_card_id": "a", "current_upgrade_count": 1}]}


def frame(turn=1):
    return dict(
        exam=dict(
            turn=turn, limit=9, idol="idol", produce="produce-008", step="AUDITION_MID1", plan=2, permil=[15400, 17100, 16000], types=[1] * 9
        ),
        num=dict(score=0, stamina=35, max_stamina=35, block=0, plays=0, playable=1),
        hand=[dict(id="a", u=1, c=[["second", 1]]), dict(id="a", u=1, c=[["first", 1]])],
        deck=[dict(id="c", u=0, guid="sim-7"), dict(id="b", u=0)],
        grave=[],
        lost=[],
        hold=[],
        drinks=["bottle", "bottle"],
        status=[],
        legal=[["play", 1], ["end"]],
        seed=12345,
        private_state=dict(next_card="c"),
    )


def test_projections_preserve_hands_and_never_claim_an_order_or_use_a_forecast():
    source = frame()
    trial = Replay(R1, source)
    source["hand"].reverse()
    request = trial.request()
    assert request["mode"] == "observe" and request["loadout"] == {}
    obs = request["initial"]
    assert [x["id"] for x in obs["deck"]] == ["b", "c"]
    assert "guid" not in obs["deck"][1]
    assert obs["hand"] == frame()["hand"] and obs["drinks"] == ["bottle", "bottle"]
    assert not ({"seed", "private_state"} & obs.keys())
    assert obs["exam"]["types"] == [None] * 9
    assert trial.request(measured=SCHEDULE)["mode"] == "observe"
    assert trial.request(ordered_loadout=OPENING)["mode"] == "observe"
    assert trial.request(measured=[2], ordered_loadout=OPENING)["mode"] == "observe"
    assert Replay(replace(R1, attempt=""), frame()).request(measured=SCHEDULE, ordered_loadout=OPENING)["mode"] == "observe"


def test_partial_sequence_uses_only_measured_attributes_and_external_counts():
    trial = Replay(R1, frame())
    trial.committed(R1, ("host", 1), [["end"]], frame(2))
    assert trial.request(measured=[2], ordered_loadout=OPENING, pool=POOL)["mode"] == "observe"
    measured = observed_types(9, panel=[None, "Vi", None, "Da"], observed=["Da", 3])
    result = trial.request(measured=measured, ordered_loadout=OPENING, pool=POOL)
    assert result["mode"] == "verify"
    expected = [2, 3, None, 2, None, None, None, None, None]
    assert result["initial"]["exam"]["types"] == expected
    assert result["events"][0]["after"]["exam"]["types"] == expected
    assert trial.request(measured=SCHEDULE, ordered_loadout=OPENING)["mode"] == "verify"
    assert Replay(R1, frame(3)).request(measured=SCHEDULE, ordered_loadout=OPENING)["mode"] == "observe"
    with pytest.raises(ValueError, match="HIF stage"):
        trial.request(measured=SCHEDULE, ordered_loadout=dict(OPENING, round="final"))
    with pytest.raises(ValueError, match="answer"):
        trial.request(measured=SCHEDULE, ordered_loadout=dict(OPENING, seed=11))


@pytest.mark.parametrize("attrs", [(2, 2, 2, 2), (1, 3, 1), (*SCHEDULE[:-1], 1)])
def test_count_and_rank_contradictions(attrs):
    with pytest.raises(ValueError, match="schedule"):
        Replay(R1, frame()).request(measured=attrs, ordered_loadout=OPENING, pool=POOL)


def test_extra_turns_repeat_last_observed_attribute_without_filling_gaps():
    assert observed_types(3, panel=["Vo", "Da"], observed=[1, 2, 3, 3, 3]) == (1, 2, 3)
    with pytest.raises(ValueError, match="conflicting"):
        observed_types(3, panel=[1, 2], observed=[1, 1])
    with pytest.raises(ValueError, match="extra"):
        observed_types(3, observed=[1, 2, None, 3])
    with pytest.raises(ValueError, match="conflicting"):
        observed_types(3, observed=[1, 2, 3, 2])
    with pytest.raises(ValueError, match="unknown"):
        observed_types(3, observed=[True])


def test_order_supplied_to_77_must_survive_both_neutral_controls():
    session = SimpleNamespace(deck=SimpleNamespace(audition_parameter_values={1: 1000, 2: 1800, 3: 1200}))
    solver = SimpleNamespace(
        prepare=lambda doc: ([("a", 1)], 24), opening=lambda doc, k: {"session": session}, turn_pool=lambda s: ([2, 2, 2, 3, 3, 1], 6)
    )
    assert hif_pool(solver, OPENING) == POOL
    solver.prepare = lambda doc: ([("a", 0)], 24)
    with pytest.raises(ValueError, match="supplied deck"):
        hif_pool(solver, OPENING)


def test_each_receipt_counts_once_and_cannot_cross_attempts():
    trial = Replay(R1, frame())
    actions = [["play", 1], ["select", [0]]]
    trial.committed(R1, ("owner", 12), actions, frame(2))
    after = frame(2)
    after["exam"]["types"] = list(SCHEDULE)
    trial.committed(R1, ("owner", 12), actions, after)
    actions.clear()
    assert trial.request()["events"][0]["actions"] == [["play", 1], ["select", [0]]]
    with pytest.raises(ValueError, match="conflicting"):
        trial.committed(R1, ("owner", 12), [["end"]], frame(2))
    for exam in (replace(R1, attempt="retry"), replace(R1, stage="r2"), replace(R1, run="other")):
        with pytest.raises(ValueError, match="attempt"):
            trial.committed(exam, ("owner", 13), [["end"]], frame(2))
    assert len(trial.request()["events"]) == 1


def test_an_unsettled_choice_cannot_advance_the_trial():
    trial = Replay(R1, frame())
    with pytest.raises(ValueError, match="selection"):
        trial.committed(R1, ("owner", 1), [["play", 1]], dict(frame(), select={}))
    with pytest.raises(ValueError, match="completed"):
        trial.committed(R1, ("owner", 0), [["end"]], frame(2))
    after = frame(2)
    after["exam"]["permil"][0] += 1
    with pytest.raises(ValueError, match="multipliers"):
        trial.committed(R1, ("owner", 2), [["end"]], after)
    assert not trial.request()["events"]


def test_result_has_no_synthetic_hand_and_closes_only_that_attempt():
    trial = Replay(R1, frame())
    for value in (None, -1, False):
        with pytest.raises(ValueError, match="result"):
            trial.committed(R1, ("owner", 2), [["end"]], {"result_score": value})
    for _ in range(2):
        trial.committed(R1, ("owner", 2), [["end"]], {"result_score": 0})
    assert trial.request()["events"] == [{"actions": [["end"]], "after": {"result_score": 0}}]
    with pytest.raises(ValueError, match="finished"):
        trial.committed(R1, ("owner", 3), [["end"]], frame(2))


def test_mapping_depends_on_instance_and_menu_order_not_screen_slot():
    actions = {("play", 0): ("a", 4), ("play", 1): ("b", 0), ("drink", 1): ("drink", 3)}
    receipt = SimpleNamespace(slots=((4, "y"), (3, "x")), effect="copy", owner="owner", frame_id="f1", job_id=31)
    menus = [(("x", "y", "z"), receipt)]
    assert action_tokens(actions, ("b", 0), menus, owner="owner") == [["play", 1], ["select", [1, 0]]]
    assert action_tokens(actions, ("drink", 3)) == [["drink", 1]]
    with pytest.raises(ValueError, match="ambiguous"):
        action_tokens({("play", 0): "a", ("play", 1): "a"}, "a")
    with pytest.raises(ValueError, match="choice receipt"):
        action_tokens(actions, ("b", 0), menus, owner="other")
    with pytest.raises(ValueError, match="repeated"):
        action_tokens(actions, ("b", 0), menus * 2, owner="owner")
    with pytest.raises(ValueError, match="instance"):
        action_tokens(actions, ("b", 0), [(("x", "y", "y"), receipt)], owner="owner")


def test_tower_preserves_same_face_customizations_and_rejects_a_dealt_board():
    engine = SimpleNamespace(
        setup=dict(POOL, opening=dict(deck=[dict(id="a", upgradeCount=1, customizeCount=1)] * 2)),
        document={"produce_cards": [dict(id="a", upgrade_count=1, customizes=[dict(id=c, customize_count=1)]) for c in ("x", "y")]},
    )
    engine.setup["opening"]["deck"][1] = deepcopy(engine.setup["opening"]["deck"][0])
    board = tower_loadout(engine)
    assert [c["_benchCustomizes"] for c in board["opening"]["deck"]] == [[["x", 1]], [["y", 1]]]
    assert "_benchCustomizes" not in engine.setup["opening"]["deck"][0]
    exam = replace(R1, stage="tower_a", profile="tower")
    first = frame()
    first["exam"].update(produce="tower", step=None)
    replay = Replay(exam, first)
    assert replay.request(ordered_loadout=board, measured=[2])["pool"] == POOL
    with pytest.raises(ValueError, match="branch identities"):
        replay.request(ordered_loadout=engine.setup, measured=[2])
    board["opening"]["randomState"] = 123
    with pytest.raises(ValueError, match="precede"):
        replay.request(ordered_loadout=board, measured=[2])


def test_incomplete_or_repaired_replay_does_not_open_a_rule77_session():
    req = Replay(R1, frame()).request(ordered_loadout=OPENING, measured=SCHEDULE)
    for result in (
        dict(status="public"),
        dict(status="ambiguous"),
        dict(status="closed"),
        dict(status="verified", scope="wire_replay", candidate={"seed": 1}, public_gauge_repaired=True),
    ):
        assert compare_hif(req, dict(result, binding=req["binding"])) == {"compared": False}


def test_recheck_never_combines_another_attempt_or_earlier_receipts(monkeypatch, tmp_path):
    def mock_run(_cmd, *, input, stdout, check):
        assert check and "binding" not in json.loads(input)
        return SimpleNamespace(stdout=b'{"status":"verified","scope":"wire_replay","candidate":{"seed":1,"burn":24}}')

    monkeypatch.setattr("tools.task275.engine_tracker.evidence.subprocess.run", mock_run)
    trial = Replay(R1, frame())
    trial.committed(R1, ("owner", 12), [["play", 1]], frame(2))
    request = trial.request(ordered_loadout=OPENING, measured=SCHEDULE)
    result = track(tmp_path / "bridge", tmp_path / "pack", request)
    assert result["binding"]["receipts"] == [["owner", 12]]
    request["binding"]["attempt"] = "other"
    assert compare_hif(request, result) == {"compared": False}
    trial.committed(R1, ("owner", 13), [["end"]], frame(3))
    a_later_frame = trial.request(ordered_loadout=OPENING, measured=SCHEDULE)
    assert compare_hif(a_later_frame, result) == {"compared": False}
