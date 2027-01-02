"""The recorded tower recovery only owns fresh, separately acknowledged Maa effects."""

from copy import deepcopy
from types import SimpleNamespace as NS
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_idol_road_playback import Engine, position
from test_idol_road_route_skip import Replay
from test_idol_road_route_select import RAISED, Selected

from agent.live_decision import idol_road_maa, hif_card_retry
from agent.idol_road_search import playback
from agent.idol_road_search.engine import Move
from agent.live_decision.exam_loop import ExamNoProgress, ExamSettlement, ExamCardConfirmation
from agent.live_decision.live_core import maa_host


def driver(host, monkeypatch):
    clock = NS(monotonic=lambda: host.now, sleep=Mock())
    monkeypatch.setattr(playback, "time", clock)
    monkeypatch.setattr(maa_host, "time", clock)
    monkeypatch.setattr(hif_card_retry, "time", clock)
    player = playback.Playback(host, Engine(), Mock(), Mock())
    snapshots = []
    state = {}
    player.inputs.bind(state, lambda: snapshots.append(deepcopy(state["pending"])))
    return player, snapshots


@pytest.mark.parametrize("bad", [None, True, 0, NS(job_id=101), NS(job_id=101, succeeded=False)])
def test_unknown_primary_receipt_cannot_authorize_recovery(bad, monkeypatch):
    host = Replay()
    host.submit = Mock(return_value=bad)
    player, _ = driver(host, monkeypatch)
    with pytest.raises(ValueError, match="回执"):
        player.dispatch(host.state, Move(("play", 1)), (), host.before)
    assert not host.events and player._route_select is None


@pytest.mark.parametrize("mismatch", ["job", "point", "frame", "unobserved", "different-slot"])
def test_a_retained_marker_never_substitutes_for_this_dispatch(mismatch, monkeypatch):
    host = Selected()
    player, _ = driver(host, monkeypatch)
    first = host.submit

    def submit(before, action):
        if mismatch == "unobserved":
            host.card_confirmation = idol_road_maa.RecordedCardConfirmation(RAISED, 0., 101, host.frame_id)
            return 101
        first(before, action)
        if mismatch == "different-slot":
            player.inputs.pending["physical_card"] = dict(source_slot=0)
        else:
            fields = {"job": dict(job=77), "point": dict(box=(23, 24, 100, 180)), "frame": dict(frame_id="old")}
            host.card_confirmation = replace(host.card_confirmation, **fields[mismatch])

    host.submit = submit
    player.dispatch(host.state, Move(("play", 1)), (), host.before)
    host.queue = [(2., "raised"), (3., "raised"), (4., "after"), (4.3, "after")]
    assert player.wait("after", expected=[position(2, 10).frame]) is host.after
    assert host.events == ([] if mismatch == "unobserved" else ["confirm-card"])


def test_original_submit_and_persistent_marker_use_separate_physical_jobs(monkeypatch):
    host = Selected()
    host.submit = idol_road_maa.IdolRoadMaaBattle.submit.__get__(host)
    host.play_card = idol_road_maa.IdolRoadMaaBattle.play_card.__get__(host)
    host.current_card_target = lambda image, first, slot: (first, slot, first.boxes[slot])
    host.HIF_PREVIEW_X_TOLERANCE = 45
    host._hif_has_select = lambda context, image, box: image == "selected" and box[0] > 300
    host.read_hiro_tower_settlement = lambda _: None
    host.queue = [(0., "before"), (.2, "selected"), (1.9, "raised"), (2.7, "raised"),
                  (5., "raised"), (6., "after"), (6.3, "after")]

    def click(point, *, purpose):
        host.events.append((purpose, host.frame_id, point))
        return NS(job_id=700 + len(host.events), succeeded=True)

    host.click = click
    player, snapshots = driver(host, monkeypatch)
    player.dispatch(host.state, Move(("play", 1)), (), host.before)
    assert host.card_confirmation == idol_road_maa.RecordedCardConfirmation((375, 857, 192, 248), .2, 702, "image-2")
    assert player.wait("after", expected=[position(2, 10).frame], feedback_from=host.state.frame) is host.after
    expected = [("select-card", "image-1", (469, 1008)), ("confirm-card", "image-2", (471, 981)),
                ("tower-route-confirm-retry", "image-4", (471, 981))]
    assert host.events == expected and host.click is click
    pending = snapshots[-1]
    assert pending["job"] == 702 and "sending" not in pending
    assert [(t["purpose"], t["frame"], tuple(t["point"])) for t in pending["taps"]] == expected
    assert [t["job"] for t in pending["taps"]] == [701, 702, 703]
    assert [t["phase"] for t in pending["taps"]] == ["primary", "primary", "confirm-retry"]
    assert {t["run"] for t in pending["taps"]} == {player.inputs.owner}
    assert [state["sending"]["purpose"] for state in snapshots if state.get("sending")] == [e[0] for e in expected]


def test_nonrecorded_host_keeps_its_existing_confirmation(monkeypatch):
    host = Selected()
    host.algorithm = "recommended"
    host.current_card_target = lambda image, first, slot: (first, slot, first.boxes[slot])
    host.HIF_PREVIEW_X_TOLERANCE = 45
    host._hif_has_select = lambda context, image, box: box[0] > 300
    host.live_screen = host.before
    host.queue = [(0., "before"), (.2, "selected")]
    host.click = Mock(side_effect=[1, 2])
    clock = NS(monotonic=lambda: host.now, sleep=Mock())
    monkeypatch.setattr(maa_host, "time", clock)
    monkeypatch.setattr(hif_card_retry, "time", clock)
    idol_road_maa.IdolRoadMaaBattle.play_card(host, 1)
    assert type(host.card_confirmation) is ExamCardConfirmation
    assert host.read_recorded_preview("raised", 1) is None
    assert [call.kwargs["purpose"] for call in host.click.call_args_list] == ["select-card", "confirm-card"]


def test_visible_ranking_disarms_a_delayed_select(monkeypatch):
    host = Selected()
    player, snapshots = driver(host, monkeypatch)
    player.dispatch(host.state, Move(("play", 1)), (), host.before)
    host.queue = [(1.9, "raised")]
    ranking = ExamSettlement(1, 60, None)
    host.read_hiro_tower_settlement = lambda _: ranking
    assert player.wait("after", expected=[position(2, 10).frame], feedback_from=host.state.frame) is ranking
    assert player._route_select is None and host.events == ["confirm-card"]
    assert [tap["job"] for tap in snapshots[-1]["taps"]] == [101]


@pytest.mark.parametrize("receipt", [None, 101, 102])
def test_selection_retry_not_rearmed_after_reload_or_write_failure(monkeypatch, receipt):
    host = Selected()
    player, snapshots = driver(host, monkeypatch)
    player.dispatch(host.state, Move(("play", 1)), (), host.before)
    host.receipt = receipt
    host.queue = [(2., "raised"), (2.8, "raised")]

    def persist():
        snapshots.append(deepcopy(player.inputs.pending))
        if len(snapshots[-1]["taps"]) == 2:
            raise InterruptedError

    player.inputs.persist = persist
    with pytest.raises(InterruptedError if receipt == 102 else ValueError):
        player.wait("after", expected=[position(2, 10).frame])
    latest = snapshots[-1]
    if receipt == 102:
        assert latest["taps"][-1]["job"] == 102
    else:
        assert latest["sending"]["purpose"] == "tower-route-confirm-retry"
        assert latest["sending"]["job"] is None
    resumed = playback.Playback(host, Engine(), Mock(), Mock())
    resumed.inputs.bind({"pending": latest}, lambda: None)
    host.queue = [(4., "raised"), (9., "raised")]
    with pytest.raises(ExamNoProgress):
        resumed.wait("after", expected=[position(2, 10).frame])
    assert host.events == ["confirm-card", ("tower-route-confirm-retry", (471, 981))]


def test_skip_retry_never_replaces_the_original_receipt(monkeypatch):
    host = Replay()
    player, snapshots = driver(host, monkeypatch)
    player.dispatch(host.state, Move(("end",)), (), host.before)
    art = replace(host.before, observation=replace(host.before.observation, status_slots=("animating",)))
    host.batches = [[(.1, host.before), (8.3, art), (9., host.after), (9.4, host.after)]]
    assert player.wait("after", expected=[position(2, 10).frame], feedback_from=host.state.frame).observation.turns == 4
    assert [(tap["purpose"], tap["job"]) for tap in snapshots[-1]["taps"]] == [
        ("tower-route-skip", 101), ("tower-route-skip-retry", 102)]
    assert not snapshots[-1].get("sending") and host.taps() == ["tower-route-skip", "tower-route-skip-retry"]
