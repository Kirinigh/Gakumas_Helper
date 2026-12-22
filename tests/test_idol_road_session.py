"""Interrupted tower jobs must have both a real submission and a distinct successor."""

from types import SimpleNamespace
from itertools import count
from contextlib import closing, nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_idol_road_playback import RECORD, Battle, Engine, position

from agent.idol_road_search import live, playback
from agent.idol_road_search.live import Session
from agent.idol_road_search.store import Archive
from agent.idol_road_search.engine import Move, Selection
from agent.idol_road_search.options import Options
from agent.live_decision.idol_road_maa import IdolRoadMaaBattle
from agent.live_decision.idol_road_navigation import TowerLoadoutCache


@pytest.fixture
def run(tmp_path, monkeypatch):
    ticks = count()
    monkeypatch.setattr(playback, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(live, "catalog", lambda: SimpleNamespace(validate=lambda _: SimpleNamespace(config_bound=True)))
    monkeypatch.setattr(live, "hiro_maa_vision", lambda _: nullcontext())
    monkeypatch.setattr(live, "read_formation_overview", lambda rows: SimpleNamespace(layer=1))
    monkeypatch.setattr(live, "recheck_formation", Mock())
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


def test_public_entry_rereads_formation_and_persists_before_click(run):
    submit = run.battle.click
    intents = []

    def click(point, *, purpose):
        state = run.store.pending(run.day)[1]
        if purpose == "tower-enter-challenge":
            assert state["phase"] == "starting" and state["entry_job"] is None
            live.recheck_formation.assert_called_once()
        else:
            assert state["phase"] == "play" and state["in_flight"] is True
            assert state["entry_job"] == 1 and state["receipt"]["taps"][-1]["job"] is None
            intents.append(state["offset"])
        return submit(point, purpose=purpose)

    run.battle.click = click
    run.run("formation", None, lambda: RECORD)
    assert intents == list(range(5))
    assert run.store.pending(run.day) is None
    assert run.store.db.execute("SELECT expected, actual, stars FROM results").fetchall() == [(50, 50, 3)]


def test_changed_formation_after_search_does_not_start(run):
    live.recheck_formation.side_effect = ValueError("编成已改变")
    with pytest.raises(ValueError, match="编成已改变"):
        run.run("formation", None, lambda: RECORD)
    assert run.battle.events == [] and run.store.pending(run.day) is None


@pytest.mark.parametrize("receipt", [None, True, 0, -1, SimpleNamespace(job_id=7, succeeded=False)])
def test_uncertain_start_never_becomes_a_replay_job(run, receipt):
    run.battle.click = Mock(return_value=receipt)
    with pytest.raises(ValueError, match="回执"):
        run.run("formation", None, lambda: RECORD)
    state = run.store.pending(run.day)[1]
    assert state["phase"] == "starting" and state["entry_job"] is None
    with pytest.raises(ValueError, match="未完成"):
        reopen(run).run("exam", state, Mock())
    run.battle.click.assert_called_once()


def test_post_dispatch_interruption_resumes_once_only_on_same_host_and_proven_successor(run):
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
    assert state["receipt"]["taps"][-1]["job"] == 2
    run.battle._screen_attempt_cache.game_created_at += 1
    with pytest.raises(ValueError, match="进程"):
        reopen(run).run("exam", state, Mock())
    run.battle._screen_attempt_cache.game_created_at -= 1
    run.battle.state = position(1, 0)
    with pytest.raises(ValueError, match="不符"):
        reopen(run).run("exam", state, Mock())
    assert run.store.pending(run.day)[1] == state and run.battle.events.count("play") == 1
    run.battle.state = position(2, 10)
    reopen(run).run("exam", state, Mock())
    assert run.battle.events.count("play") == 5
    assert run.store.pending(run.day) is None


@pytest.mark.parametrize("job", [None, 0, 1])
def test_missing_or_duplicate_dispatch_ids_never_consume_a_fresh_screen(run, job):
    run.battle.state = position(2, 10)
    state = run.store.checkpoint(run.deck, run.day, dict(
        game=314, run_id="test", mode="play", objective="score", phase="play", seed=123,
        entry_job=7, route=RECORD.encode(), offset=0, in_flight=True,
        receipt=dict(action="PLAY_CARD", frame="f0", card="right", slot=1,
                     taps=[dict(job=1, frame="f0", phase="select-card"),
                           dict(job=job, frame="f1", phase="confirm-card")])))
    with pytest.raises(ValueError, match="回执"):
        run.run("exam", state, Mock())
    assert run.battle.events == [] and run.store.pending(run.day)[1] == state


@pytest.mark.parametrize("in_flight", [False, True])
def test_hidden_changes_and_reordered_hand_are_not_proof_of_play(run, in_flight):
    def invisible(before, move):
        changed = replace(before.frame, actions=0, instances=("new", "other"), hand=before.frame.hand[::-1])
        return replace(before, frame=changed), []

    run.engine.advance = invisible
    with pytest.raises(ValueError, match="前后可见状态相同"):
        run._perform(123, RECORD, in_flight=in_flight)
    assert run.battle.events == []


def test_unexpected_result_is_recorded_once_and_blocks_automatic_restart(run):
    run.battle.read_hiro_tower_settlement = lambda _: SimpleNamespace(score=48, failed=False)
    with pytest.raises(ValueError, match="实机终分"):
        run.run("formation", None, lambda: RECORD)
    assert run.store.pending(run.day)[1]["phase"] == "review"
    with pytest.raises(ValueError, match="未确认"):
        reopen(run).run("formation", None, Mock())
    assert run.battle.events.count("tower-enter-challenge") == 1
    assert run.store.db.execute("SELECT expected, actual, stars FROM results").fetchall() == [(50, 48, 3)]


def test_unsubmitted_move_never_accepts_a_coincidental_successor(run):
    run.battle.state = position(2, 10)
    with pytest.raises(ValueError, match="回执"):
        run._perform(123, RECORD, in_flight=True)
    assert run.battle.events == []


@pytest.fixture
def sample(run, tmp_path, monkeypatch):
    # Connect the route controller to the same per-process retry ledger as the real host.
    monkeypatch.setattr(live, "confirm", lambda *_: [123])
    run.options = Options("search", relock=True)
    battle = run.battle
    battle.loadout = SimpleNamespace(overview=SimpleNamespace(layer=1), idol=SimpleNamespace(idol_card_id="test"))
    battle._screen_attempt_cache = TowerLoadoutCache(tmp_path / "tower", 314)
    battle._screen_retry_limit = 2
    battle.check_screen_retry_budget = IdolRoadMaaBattle.check_screen_retry_budget.__get__(battle)
    retry = battle.retry_from_exam

    def reserve(remaining, *, rebuild, check):
        battle.check_screen_retry_budget(sample=True)
        battle.check_screen_retry_budget(sample=True, reserve=True)
        return retry(remaining, rebuild=rebuild, check=check)

    battle.retry_from_exam = reserve
    return run


@pytest.mark.parametrize("mode", ["search", "auto"])
def test_sample_uses_same_id_until_rebuild_or_new_opening_is_proven(sample, mode):
    sample.options = Options(mode, relock=True)
    battle = sample.battle
    cache = battle._screen_attempt_cache
    rechecks = []

    def verify(*_, **kw):
        rechecks.append(cache.screen_challenge() if cache.path.exists() else None)

    live.recheck_formation.side_effect = verify
    sample.run("formation", None, lambda: RECORD)
    assert sample.run_id == battle.sample_id
    assert rechecks[0] is None
    if mode == "search":
        assert len(rechecks) == 2
        assert rechecks[1]["sample_id"] == sample.run_id
        assert rechecks[1]["retry_pending"] is True and rechecks[1]["count"] == 1
        assert battle.events[-1] == "rebuild" and "play" not in battle.events
    else:
        assert len(rechecks) == 1 and battle.events.count("play") == 5 and "same" in battle.events
    assert "sample_id" not in cache.screen_challenge()
    assert sample.store.pending(sample.day) is None


def test_sample_never_consumes_another_run_or_overwrites_a_pending_retry(sample):
    cache = sample.battle._screen_attempt_cache
    cache.start_screen_challenge(1, "test", sample_id="different")
    cache.check_sample_retry(1, "test", "different", 2, reserve=True)
    original = cache.path.read_bytes()
    with pytest.raises(ValueError, match="尚未结束"):
        sample.run("formation", None, Mock())
    assert cache.path.read_bytes() == original
    assert not sample.battle.events


def test_sample_abort_after_reserved_ok_holds_both_records_for_review(sample):
    battle = sample.battle
    submit = battle.retry_from_exam

    def lost(*args, **kw):
        submit(*args, **kw)
        return True

    battle.retry_from_exam = lost
    with pytest.raises(ValueError, match="回执"):
        sample.run("formation", None, Mock())
    state = sample.store.pending(sample.day)[1]
    assert state["phase"] == "retry" and state["run_id"] == battle.sample_id
    cache = battle._screen_attempt_cache
    assert cache.screen_challenge()["retry_pending"] is True
    with pytest.raises(ValueError, match="未完成"):
        reopen(sample).run("exam", state, Mock())
    assert battle.events.count("retry") == 1


@pytest.mark.parametrize("phase", ["open-drink", "hiro-network-retry", "tower-confirm-action", None])
def test_recovered_action_label_alone_cannot_prove_drink_use(phase):
    receipt = dict(frame="f0", intent="USE_DRINK", action="USE_DRINK", slot=0, drink="x",
                   taps=[dict(frame="f0", phase=phase, job=19)])
    with pytest.raises(ValueError, match="回执"):
        Session._require_receipt({"receipt": receipt}, Move(("drink", 0)))
    receipt["taps"].append(dict(frame="f1", phase="use-drink", job=20))
    Session._require_receipt({"receipt": receipt}, Move(("drink", 0)))


def test_recovered_choice_must_match_the_actual_confirmation_job_and_frame():
    move = Move(("play", 1), (Selection("copy", ("left",)),))
    before = position(1, 0).frame
    effect = dict(effect="copy", slots=[[1, "left"]], frame_id="f2", job_id=42)
    receipt = dict(frame="f0", action="PLAY_CARD", card="right", slot=1, choices=[effect],
                   taps=[dict(frame="f0", phase="confirm-card", job=40),
                         dict(frame="f1", phase="preview-recorded-copy", job=41),
                         dict(frame="f2", phase="confirm-recorded-copy", job=42)])
    Session._require_receipt({"receipt": receipt}, move, before)
    for frame, job in [("f0", 40), ("f1", 41), ("f1", 42)]:
        effect.update(frame_id=frame, job_id=job)
        with pytest.raises(ValueError, match="选牌回执"):
            Session._require_receipt({"receipt": receipt}, move, before)
