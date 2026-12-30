"""Exercise Nano recovery against the shared Maa tower host and archive."""

from types import SimpleNamespace
from itertools import count
from contextlib import closing, nullcontext
from unittest.mock import Mock

import pytest
from test_idol_road_playback import RECORD, Battle, Engine, SampleBattle, position

from agent.idol_road_search import live, playback
from agent.idol_road_search.live import Session
from agent.idol_road_search.store import Archive
from agent.idol_road_search.options import Options
from agent.live_decision.live_core.session import TargetChanged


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
        battle = SampleBattle()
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


def _guarded_play(run, fault):
    battle = run.battle
    posted = []
    withdrawn = []

    def guarded(point, *, purpose, prepare, revalidate=None):
        state = run.store.pending(run.day)[1]
        assert state['in_flight'] and state['offset'] == battle.state.index
        if fault == 'after-intent':
            prepare()
            raise TargetChanged(purpose)
        if ((purpose == 'select-card' and (fault == 'twice' or fault == 'once' and not withdrawn))
                or (purpose == 'confirm-card' and fault == 'after-selection')):
            withdrawn.append(purpose)
            raise TargetChanged(purpose)
        prepare()
        posted.append(purpose)
        if purpose == 'confirm-card':
            Battle.click(battle, point, purpose=purpose)
        return len(posted)

    guarded.replay_guard = True

    def submit(before, action):
        battle.click((450, 880), purpose='select-card')
        battle.click((450, 880), purpose='confirm-card')

    battle.click = guarded
    battle.submit = submit
    return posted, withdrawn


def test_withdrawn_before_first_tap_reobserves_original_step_once(run):
    posted, withdrawn = _guarded_play(run, 'once')
    run.player.wait = Mock(wraps=run.player.wait)
    run.run('exam', None, lambda: RECORD)
    assert withdrawn == ['select-card']
    assert posted == ['select-card', 'confirm-card'] * 5
    assert run.player.wait.call_args_list[0].kwargs['expected'] == run.player.wait.call_args_list[1].kwargs['expected']
    assert run.store.pending(run.day) is None


def test_twice_withdrawn_is_not_a_phantom_submission_on_resume(run):
    posted, withdrawn = _guarded_play(run, 'twice')
    with pytest.raises(ValueError, match='未派发'):
        run.run('exam', None, lambda: RECORD)
    state = run.store.pending(run.day)[1]
    assert not posted and len(withdrawn) == 2
    assert state['in_flight'] is False and state['offset'] == 0 and not state['pending']
    posted, _ = _guarded_play(run, 'never')
    reopen(run).run('exam', state, Mock())
    assert posted == ['select-card', 'confirm-card'] * 5


def test_withdrawn_step_never_follows_a_different_turn(run):
    posted, _ = _guarded_play(run, 'once')
    submit = run.battle.submit

    def changed(before, action):
        try:
            submit(before, action)
        finally:
            run.battle.state = position(2, 10)

    run.battle.submit = changed
    with pytest.raises(ValueError, match='不符'):
        run.run('exam', None, lambda: RECORD)
    assert not posted
    state = run.store.pending(run.day)[1]
    assert state['in_flight'] is False and state['offset'] == 0


@pytest.mark.parametrize('fault', ['missing-skip', 'withdrawn', 'twice', 'after-intent'])
def test_sample_rechecks_only_an_explicitly_unsent_skip(run, monkeypatch, fault):
    monkeypatch.setattr(live, 'confirm', lambda *args: [123])
    battle = run.battle
    attempts = []

    def guarded(point, *, purpose, prepare, revalidate=None):
        assert purpose == 'tower-sample-skip'
        # Only the prior, confirmed turns may be on disk before the final guard.
        prior = run.store.pending(run.day)
        assert (len(prior[1]['rows']) if prior else 0) == battle.state.index
        attempts.append(battle.state.index)
        if fault == 'twice' or (fault == 'withdrawn' and len(attempts) == 1):
            raise TargetChanged(purpose)
        prepare()
        state = run.store.pending(run.day)[1]
        assert state['waiting'] and len(state['rows']) == battle.state.index + 1
        assert state['pending']['sending']['purpose'] == purpose
        if fault == 'after-intent':
            raise TargetChanged(purpose)
        return Battle.click(battle, point, purpose=purpose)

    guarded.replay_guard = True
    battle.click = guarded
    if fault == 'missing-skip':
        current_skip = battle.current_skip
        battle.current_skip = Mock(side_effect=[None] + [current_skip(battle.state, 5)] * 4)
    if fault in ('twice', 'after-intent'):
        with pytest.raises(ValueError if fault == 'twice' else TargetChanged):
            run._sample({})
        pending = run.store.pending(run.day)
        if fault == 'twice':
            assert pending is None
        else:
            state = pending[1]
            assert state['waiting'] and 'sending' in state['pending'] and len(state['rows']) == 1
        assert attempts == ([0, 0] if fault == 'twice' else [0])
        assert not battle.events
        return
    seed, rows = run._sample({})
    assert seed == 123 and len(rows) == 4
    assert attempts == ([0, 0, 1, 2] if fault == 'withdrawn' else [0, 1, 2])
    assert battle.events == ['tower-sample-skip'] * 3


@pytest.mark.parametrize('fault', ['after-selection', 'after-intent'])
def test_withdrawal_after_any_possible_input_does_not_repeat_the_move(run, fault):
    posted, _ = _guarded_play(run, fault)
    with pytest.raises(TargetChanged):
        run.run('exam', None, lambda: RECORD)
    state = run.store.pending(run.day)[1]
    assert state['in_flight'] and state['offset'] == 0
    assert ('sending' in state['pending']) == (fault == 'after-intent')
    assert posted == (['select-card'] if fault == 'after-selection' else [])
    with pytest.raises(ValueError, match='不符'):
        reopen(run).run('exam', state, Mock())
    assert posted == (['select-card'] if fault == 'after-selection' else [])
    assert run.store.pending(run.day)[1] == state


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
