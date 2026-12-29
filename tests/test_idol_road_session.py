"""Exercise Nano recovery against the shared Maa tower host and archive."""

from types import SimpleNamespace
from itertools import count
from contextlib import closing, nullcontext
from unittest.mock import Mock

import pytest
from test_idol_road_playback import RECORD, Battle, Engine, position

from agent.idol_road_search import live, playback
from agent.idol_road_search.live import Session
from agent.idol_road_search.store import Archive
from agent.idol_road_search.options import Options


@pytest.fixture
def run(tmp_path, monkeypatch):
    ticks = count()
    monkeypatch.setattr(playback, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live, "hiro_maa_vision", lambda _: nullcontext())
    monkeypatch.setattr(live, "read_formation_overview", lambda rows: SimpleNamespace(layer=1))
    with closing(Archive(root=tmp_path, clock=lambda: "today")) as store:
        deck = store.save(dict(tower_id="tower_001-test", layer=1, mechanic="exam_review", exam={}, idol_card_id="test",
                               starting_stamina=70, max_stamina=70, produce_item_ids=[], score_bonus_permils={},
                               produce_cards=[dict(id="a", upgrade_count=1)]))
        store.lock(deck, "today", 123)
        battle = Battle()
        battle.ocr = Mock()
        battle._screen_attempt_cache = SimpleNamespace(game_created_at=314)
        yield Session(battle, store, deck, Engine(), "today", Options("play"), Mock(), Mock())


def reopen(run):
    return Session(run.battle, run.store, run.deck, run.engine, run.day, run.options, Mock(), Mock())


def test_play_reads_challenge_page_without_reopening_the_deck(run):
    run.battle.show_page = Mock(side_effect=AssertionError("unexpected page change"))
    submit = run.battle.submit
    intents = []

    def dispatch(before, action):
        state = run.store.pending(run.day)[1]
        assert state["phase"] == "play" and state["in_flight"]
        intents.append(state["offset"])
        submit(before, action)

    run.battle.submit = dispatch
    run.run("formation", None, lambda: RECORD)
    assert intents == list(range(5))
    assert run.battle.events.count("tower-enter-challenge") == 1
    assert run.store.pending(run.day) is None
    assert run.store.db.execute("SELECT expected, actual, stars FROM results").fetchall() == [(50, 50, 3)]


def test_changed_floor_after_search_does_not_start(run, monkeypatch):
    monkeypatch.setattr(live, "read_formation_overview", lambda rows: SimpleNamespace(layer=2))
    with pytest.raises(playback.ExamNoProgress):
        run.run("formation", None, lambda: RECORD)
    assert run.battle.events == [] and run.store.pending(run.day) is None


def test_interrupted_move_requires_successor_even_after_client_restart(run):
    original = run.battle.submit

    def interrupted(before, action):
        original(before, action)
        raise InterruptedError("stopped after dispatch")

    run.battle.submit = interrupted
    with pytest.raises(InterruptedError):
        run.run("formation", None, lambda: RECORD)
    run.battle.submit = original
    state = run.store.pending(run.day)[1]
    assert state["in_flight"] and state["offset"] == 0
    run.battle._screen_attempt_cache.game_created_at += 1
    run.battle.state = position(1, 0)
    with pytest.raises(ValueError, match="不符"):
        reopen(run).run("exam", state, Mock())
    assert run.store.pending(run.day)[1] == state
    assert run.battle.events == ["tower-enter-challenge", "play"]
    run.battle.state = position(2, 10)
    reopen(run).run("exam", state, Mock())
    assert run.battle.events == ["tower-enter-challenge"] + ["play"] * 5 + ["stop"]
    assert run.store.pending(run.day) is None


@pytest.mark.parametrize("offset", [-1, 6])
def test_invalid_offset_never_dispatches(run, offset):
    with pytest.raises(ValueError, match="步骤"):
        run._perform(123, RECORD, offset=offset)
    assert not run.battle.events


def test_unconfirmed_last_step_is_not_clicked_again(run):
    with pytest.raises(ValueError, match="最后一步"):
        run._perform(123, RECORD, offset=4, in_flight=True)
    assert not run.battle.events


@pytest.mark.parametrize("mode", ["auto", "play", "search"])
def test_unconfirmed_retry_is_not_clicked_again_in_an_exam(run, mode):
    run.options = Options(mode)
    run._save("retry", seed=123)
    state = run.store.pending(run.day)[1]
    with pytest.raises(ValueError, match="再挑战进度"):
        reopen(run).run("exam", state, Mock())
    assert not run.battle.events and run.store.pending(run.day)[1] == state


def test_different_seed_stops_before_any_resume_action(run):
    state = dict(phase="play", offset=1, route=RECORD.encode(), seed=456, in_flight=True)
    with pytest.raises(ValueError, match="种子"):
        run.run("exam", state, Mock())
    assert not run.battle.events


@pytest.mark.parametrize("actual", [50, 42])
def test_actual_stars_are_recorded_even_when_the_projection_differs(run, actual):
    run.battle.read_hiro_tower_settlement = lambda frame: SimpleNamespace(score=actual, failed=False)
    run.battle.settle_hiro_tower = lambda result, sink: sink.hiro_result(
        None, result, stars=2, receipt=None, series=None)
    # L18-05: the model error is diagnostic. Only the observed result completes the route.
    run.run("formation", None, lambda: RECORD)
    assert run.store.db.execute("SELECT expected, actual, stars, actual-expected FROM results").fetchall() == [
        (50, actual, 2, actual - 50)]
    assert f"分差 {actual - 50:+}" in run.report.call_args.args[0]
    assert run.battle.events == ["tower-enter-challenge"] + ["play"] * 5
    assert run.store.pending(run.day) is None
