"""Interrupted tower jobs must have both a real submission and a distinct successor."""

import json
from types import SimpleNamespace
from itertools import count
from contextlib import closing, nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_idol_road_playback import RECORD, Battle, Engine, position

from agent.idol_road_search import live, playback, workflow, formation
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


def test_actual_stars_override_a_prediction_without_leaving_an_unfinished_job(run):
    def settlement(result, attempts):
        attempts.hiro_result(None, result, stars=2, receipt=None, series=None)

    run.battle.settle_hiro_tower = settlement
    run.run("formation", None, lambda: RECORD)
    assert run.store.db.execute("SELECT expected, actual, stars FROM results").fetchall() == [(50, 50, 2)]
    assert run.store.checkpoint_info() is None
    assert run.battle.events.count("tower-enter-challenge") == 1
    assert any("2 星" in call.args[0] and "3 星" in call.args[0] for call in run.report.call_args_list)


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
    assert sample.store.checkpoint_info() is None
    assert not sample.battle.events


@pytest.mark.parametrize("has_seed", [False, True])
def test_auto_samples_only_when_the_current_formation_has_no_daily_seed(sample, has_seed):
    sample.options = Options("auto")
    if not has_seed:
        sample.store.db.execute("DELETE FROM seeds")
    sample.run("formation", None, lambda: RECORD)
    assert sample.battle.events.count("tower-enter-challenge") == 1
    assert sample.battle.events.count("tower-sample-skip") == (0 if has_seed else 3)
    assert sample.battle.events.count("same") == (0 if has_seed else 1)
    assert sample.battle.events.count("play") == 5
    assert sample.store.seed(sample.deck, sample.day) == 123
    assert sample.store.checkpoint_info() is None


def test_initial_sampling_still_respects_a_zero_retry_budget(sample):
    sample.options = Options("auto")
    sample.store.db.execute("DELETE FROM seeds")
    sample.battle._screen_retry_limit = 1
    with pytest.raises(ValueError, match="重试次数"):
        sample.run("formation", None, lambda: RECORD)
    assert not sample.battle.events
    assert sample.store.checkpoint_info() is None
    assert not sample.battle._screen_attempt_cache.path.exists()


@pytest.fixture
def auto_task(sample, monkeypatch):
    task = SimpleNamespace(document=sample.deck.document, scan=Mock(), report=Mock())
    partial = SimpleNamespace(validate=lambda _: SimpleNamespace(config_bound=False))
    monkeypatch.setattr(workflow, "Archive", lambda _: sample.store)
    monkeypatch.setattr(workflow, "tower_game_day", lambda: sample.day)
    monkeypatch.setattr(workflow, "catalog", lambda: partial)
    monkeypatch.setattr(workflow, "engine_paths", Mock())
    monkeypatch.setattr(workflow, "scanner_path", task.scan)
    monkeypatch.setattr(workflow, "target_name", lambda _: "")
    monkeypatch.setattr(workflow, "navigate", lambda *_: "formation")
    monkeypatch.setattr(workflow, "visible_page", lambda *_: ("exam", None))
    monkeypatch.setattr(workflow, "TowerEngine", lambda _: sample.engine)
    monkeypatch.setattr(workflow, "_plan", lambda *_: RECORD)
    monkeypatch.setattr(sample.engine, "open", lambda seed: position(1, 0))

    def observe(host, **_):
        host._observed_formation = (sample.day, workflow.fingerprint(task.document))
        return task.document

    def prepare(host, engine):
        if getattr(host, "_observed_formation", None) != (sample.day, workflow.fingerprint(task.document)):
            raise ValueError("未实读当前编成")
        assert engine is sample.engine

    monkeypatch.setattr(formation, "read_formation", observe)
    monkeypatch.setattr(formation, "prepare_battle", prepare)
    return task


@pytest.mark.parametrize("saved", ["new", "specified", "other", "seeded"])
def test_automatic_workflow_rechecks_an_observed_unbound_floor(sample, auto_task, saved):
    battle = sample.battle
    if saved == "specified":
        sample.store.db.execute("DELETE FROM seeds")
    if saved == "new":
        sample.store.delete(sample.deck.id)
    if saved == "other":
        auto_task.document = dict(auto_task.document, max_stamina=75)
    options = Options("auto", deck=sample.deck.id if saved == "specified" else 0)
    workflow.run_task(options, lambda: battle, lambda: False, auto_task.report)
    live.recheck_formation.assert_called_once_with(battle, auto_task.document, report=auto_task.report)
    assert auto_task.scan.call_count == (0 if saved == "seeded" else 1)
    assert battle.events.count("tower-enter-challenge") == 1
    assert battle.events.count("same") == (0 if saved == "seeded" else 1)
    assert battle.events.count("play") == 5


@pytest.mark.parametrize("reason", ["missing scanner", "wrong deck", "replay"])
def test_fresh_sampling_never_overrides_a_specific_request_or_missing_worker(sample, auto_task, reason):
    auto_task.document = dict(auto_task.document, max_stamina=75)
    auto_task.scan.side_effect = ValueError("missing scanner")
    mode = "play" if reason == "replay" else "auto"
    options = Options(mode, deck=sample.deck.id if reason == "wrong deck" else 0)
    error = {"missing scanner": "missing scanner", "replay": "请先搜索", "wrong deck": "当前编成匹配不到"}
    with pytest.raises(ValueError, match=error[reason]):
        workflow.run_task(options, lambda: sample.battle, lambda: False, auto_task.report)
    assert not sample.battle.events
    assert auto_task.scan.call_count == (1 if reason == "missing scanner" else 0)
    live.recheck_formation.assert_not_called()


@pytest.mark.parametrize("condition", ["confirmed", "different", "no job", "new process", "archive only"])
def test_only_the_same_live_exam_can_resume_observed_formation(sample, auto_task, condition):
    sample.options = Options("auto")
    battle = sample.battle
    battle._observed_formation = (sample.day, sample.deck.fingerprint)
    click = battle.submit

    def interrupted(before, action):
        click(before, action)
        raise InterruptedError("receipt saved")

    battle.submit = interrupted
    with pytest.raises(InterruptedError, match="receipt saved"):
        sample.run("formation", None, lambda: RECORD)
    battle.submit = click
    state = sample.store.pending(sample.day)[1]
    assert state["observed_formation"] == sample.deck.fingerprint
    del battle._observed_formation
    changed = dict(state)
    if condition == "different":
        changed["observed_formation"] = "another deck"
    if condition == "no job":
        changed["entry_job"] = None
    if condition == "archive only":
        del changed["observed_formation"]
    if condition == "new process":
        cache = battle._screen_attempt_cache
        battle._screen_attempt_cache = replace(cache, game_created_at=cache.game_created_at + 1)
    if state != changed:
        sample.store.checkpoint(sample.deck, sample.day, changed, previous=state)
    if condition == "confirmed":
        workflow.run_task(sample.options, lambda: battle, lambda: False, auto_task.report)
    else:
        with pytest.raises(ValueError, match="实读|回执|进程"):
            workflow.run_task(sample.options, lambda: battle, lambda: False, auto_task.report)
    assert battle.events.count("tower-enter-challenge") == 1
    assert battle.events.count("play") == (5 if condition == "confirmed" else 1)
    auto_task.scan.assert_not_called()


@pytest.mark.parametrize("mode", ["search", "play"])
def test_missing_challenge_button_does_not_claim_a_start_or_block_a_fresh_run(sample, mode):
    sample.options = Options(mode, relock=mode == "search")
    battle = sample.battle
    target = battle.target
    battle.target = lambda *_: None
    with pytest.raises(playback.ExamNoProgress, match="tower-challenge"):
        sample.run("formation", None, lambda: RECORD)
    assert not battle.events and sample.store.checkpoint_info() is None
    assert not battle._screen_attempt_cache.path.exists()
    battle.target = target
    reopen(sample).run("formation", None, lambda: RECORD)
    assert battle.events.count("tower-enter-challenge") == 1
    assert sample.store.checkpoint_info() is None


@pytest.mark.parametrize("prior", ["ordinary", "same-id"])
def test_sample_start_never_claims_an_existing_screen_challenge(sample, prior):
    cache = sample.battle._screen_attempt_cache
    cache.start_screen_challenge(1, "test", sample_id=None if prior == "ordinary" else sample.run_id)
    original = cache.path.read_bytes()
    with pytest.raises(ValueError, match="尚未结束"):
        sample.run("formation", None, Mock())
    assert not sample.battle.events and sample.store.checkpoint_info() is None
    assert cache.path.read_bytes() == original


def test_rejected_retry_limit_never_claims_the_sample(sample):
    sample.battle._screen_retry_limit = 1
    with pytest.raises(ValueError, match="未授权重试"):
        sample.run("formation", None, Mock())
    assert not sample.battle.events and sample.store.checkpoint_info() is None
    assert not sample.battle._screen_attempt_cache.path.exists()


def test_sample_without_a_confirmed_reservation_cannot_enter_or_release_an_unknown_claim(sample):
    cache = Mock(game_created_at=314)
    cache.start_screen_challenge.return_value = None
    sample.battle._screen_attempt_cache = cache
    with pytest.raises(ValueError, match="无法确认新采样局"):
        sample.run("formation", None, Mock())
    assert not sample.battle.events and sample.store.checkpoint_info() is None
    cache.cancel_sample_start.assert_not_called()


@pytest.mark.parametrize("stop_at", ["button", "reservation", "starting"])
def test_stop_before_dispatch_releases_only_the_new_unsubmitted_start(sample, stop_at):
    battle = sample.battle
    cache = battle._screen_attempt_cache
    target = Mock(wraps=battle.target)
    battle.target = target

    def stop():
        if ((stop_at == "button" and target.called) or (stop_at == "reservation" and cache.path.exists())
                or (stop_at == "starting" and sample.store.checkpoint_info())):
            raise InterruptedError("用户已停止")

    sample._stop_check = stop
    with pytest.raises(InterruptedError, match="用户已停止"):
        sample.run("formation", None, Mock())
    assert not battle.events and sample.store.checkpoint_info() is None
    if stop_at == "button":
        assert not cache.path.exists()
    else:
        assert "screen_challenge" not in json.loads(cache.path.read_bytes())
    reopen(sample).run("formation", None, lambda: RECORD)
    assert battle.events.count("tower-enter-challenge") == 1


def test_sample_budget_rejection_releases_only_the_fresh_reservation(sample):
    battle = sample.battle
    cache = battle._screen_attempt_cache
    battle.loadout.overview.layer = 2
    with pytest.raises(ValueError, match="采样局与当前挑战记录不符"):
        sample.run("formation", None, Mock())
    assert not battle.events and sample.store.checkpoint_info() is None
    assert "screen_challenge" not in json.loads(cache.path.read_bytes())


def test_stopping_cannot_release_a_sample_whose_retry_advanced(sample):
    cache = sample.battle._screen_attempt_cache

    def stop():
        if sample.store.checkpoint_info():
            cache.check_sample_retry(1, "test", sample.run_id, 2, reserve=True)
            raise InterruptedError

    sample._stop_check = stop
    with pytest.raises(ValueError, match="预留已变化"):
        sample.run("formation", None, Mock())
    assert not sample.battle.events
    assert cache.screen_challenge()["retry_pending"] is True


def test_stopping_cannot_clear_a_changed_start_checkpoint_or_its_sample(sample):
    def stop():
        if sample.previous is not None:
            updated = dict(sample.previous, revision=2, entry_job=10, phase="sample")
            sample.store.checkpoint(sample.deck, sample.day, updated, previous=sample.previous)
            raise InterruptedError

    sample._stop_check = stop
    with pytest.raises(ValueError, match="待核对进度已变化"):
        sample.run("formation", None, Mock())
    assert not sample.battle.events and sample.store.pending(sample.day)[1]["entry_job"] == 10
    assert sample.battle._screen_attempt_cache.screen_challenge()["sample_id"] == sample.run_id


@pytest.mark.parametrize("raised", [False, True])
def test_sample_click_with_unknown_receipt_keeps_both_records(sample, raised):
    battle = sample.battle
    submit = battle.click

    def lost(point, *, purpose):
        submit(point, purpose=purpose)
        if raised:
            raise InterruptedError("提交后中断")
        return None

    battle.click = lost
    with pytest.raises(InterruptedError if raised else ValueError, match="提交后中断" if raised else "回执"):
        sample.run("formation", None, Mock())
    state = sample.store.pending(sample.day)[1]
    assert state["phase"] == "starting" and state["entry_job"] is None
    assert battle._screen_attempt_cache.screen_challenge()["sample_id"] == state["run_id"]
    with pytest.raises(ValueError, match="未完成"):
        reopen(sample).run("exam", state, Mock())
    assert battle.events == ["tower-enter-challenge"]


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
