"""Recorded end-turn taps use live evidence, independently of sample SKIP."""

from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from test_idol_road_playback import Engine, SampleBattle, position

from agent.idol_road_search import playback
from agent.idol_road_search.engine import Move
from agent.live_decision.exam_loop import ExamNoProgress


class Replay(SampleBattle):
    def __init__(self):
        super().__init__()
        self.now = 0.
        self.sequence = 0
        self.dialog = None
        self.receipts = iter([101, 102])
        self.turn_hint = None
        self.live_screen = self.observe_live(self.capture())
        self.before = self.live_screen
        self.after = self.observe_live(position(2, 10))
        self.durations = []
        self.batches = []

    @property
    def frame_id(self):
        return f"read-{self.sequence}"

    def current_skip(self, frame, remaining, *, sample=None):
        return (610 + self.sequence, 720, 60, 80) if frame.remain_turn == remaining else None

    def pending_dialog_button(self, image, action, *, slow=False):
        return self.dialog

    def click(self, point, *, purpose):
        self.events.append((self.now, purpose, point))
        return next(self.receipts)

    def remaining_turns(self, _):
        return self.turn_hint

    def poll(self, read, purpose, *, duration):
        self.durations.append(duration)
        for self.now, screen in self.batches.pop(0):
            self.sequence += 1
            if callable(screen):
                screen = screen()
            if screen is not None:
                screen = replace(screen, observation=replace(screen.observation, frame_id=self.frame_id))
            self.observe_live = Mock(return_value=screen)
            result = read(self.capture())
            if result is not None:
                return result
        raise ExamNoProgress(purpose)

    def taps(self):
        return [purpose for _, purpose, _ in self.events]


@pytest.fixture
def route(monkeypatch):
    battle = Replay()
    monkeypatch.setattr(playback, "time", SimpleNamespace(monotonic=lambda: battle.now))
    driver = playback.Playback(battle, Engine(), Mock(), Mock())
    driver.dispatch(battle.state, Move(("end",)), (), battle.before)
    return driver, battle


def feedback(driver):
    return driver.wait("feedback", expected=[position(2, 10).frame])


def test_ignored_tap_retries_once_on_stable_original_turn_and_rebinds_button(route):
    driver, b = route
    b.batches = [[(.1, None), (.5, b.before), (8., b.before), (8.6, b.before), (9., None),
                  (10., b.after), (10.3, b.after)]]
    assert feedback(driver).observation.turns == 4
    assert b.events == [(0., "tower-route-skip", (640, 760)), (8., "tower-route-skip-retry", (643, 760))]
    assert b.now == 10.3 and driver.pending_action is None


def test_unreadable_frames_cannot_tap_but_do_not_restart_the_response_timeout(route):
    driver, b = route
    b.batches = [[(.1, b.before), (7.9, None), (8.5, b.before), (9., b.after), (9.3, b.after)]]
    feedback(driver)
    assert b.taps() == ["tower-route-skip", "tower-route-skip-retry"]
    assert b.events[-1][0] == 8.5


def test_first_fresh_reread_after_a_slow_capture_does_not_start_a_second_timeout(route):
    driver, b = route
    b.batches = [[(9., b.before), (9.3, b.after), (9.6, b.after)]]
    feedback(driver)
    assert b.taps() == ["tower-route-skip", "tower-route-skip-retry"]


def test_animated_status_column_and_late_numeric_reads_do_not_cancel_skip(route):
    driver, b = route
    # Effects can still be fading in after a copy. New, consistent readings
    # do not constitute a payout while the turn and actionable HUD are intact.
    def effects(slot, *values):
        return replace(b.before, observation=replace(b.before.observation, statuses=values, status_slots=(slot,)))

    one = effects("unread", ("motivation", 0))
    two = effects("resolved", ("review_score_percent", 25), ("good_impression_turns", 0))
    b.batches = [[(.1, None), (.3, one), (3., two), (7., one), (8.4, two), (10., b.after), (10.3, b.after)]]
    feedback(driver)
    assert b.taps() == ["tower-route-skip", "tower-route-skip-retry"]


def test_effect_art_alone_does_not_extend_feedback_and_timeout_records_why(route):
    driver, b = route
    dim = replace(b.before, observation=replace(b.before.observation, status_slots=("faint",)))
    b.batches = [[(.2, dim), (8.4, dim), (32., dim)]]
    with pytest.raises(ValueError, match="不符"):
        feedback(driver)
    assert b.durations == [32]
    assert b.log.call_args.args[0]["reason"] == "retried"


def test_contradictory_known_bonus_disarms_even_if_raw_icons_are_unchanged():
    b = Replay()
    b.before = replace(b.before, observation=replace(b.before.observation, statuses=(("concentration", 4),)))
    driver = playback.Playback(b, Engine(), Mock(), Mock())
    driver.dispatch(b.state, Move(("end",)), (), b.before)
    changed = replace(b.before, observation=replace(b.before.observation, statuses=(("concentration", 5),)))
    b.batches = [[(.2, changed), (10., b.before), (20., b.before), (32., b.before)]]
    with pytest.raises(ValueError, match="不符"):
        feedback(driver)
    assert b.taps() == ["tower-route-skip"]
    assert b.log.call_args.args[0]["reason"] == "concentration"


def test_no_third_tap_or_implicit_retry_in_a_new_wait(route):
    driver, b = route
    b.batches = [[(.2, b.before), (8.4, b.before), (18., b.before), (32., b.before)],
                 [(33., b.before), (45., b.before)]]
    for _ in range(2):
        with pytest.raises(ValueError, match="不符"):
            feedback(driver)
    assert b.taps() == ["tower-route-skip", "tower-route-skip-retry"]


@pytest.mark.parametrize("change", [
    {"turns": 4}, {"score": 1}, {"stamina": 72}, {"hand": ("b", "a")}, {"genki": 1},
    {"statuses": (("motivation", 3),)}, {"playable": (0,)}, {"end_available": False},
    {"rejected_score": 55}, {"drinks": ((0, "new"),)}, {"available_drinks": (0,)},
])
def test_observed_change_disarms_even_if_the_previous_image_returns(route, change):
    driver, b = route
    changed = replace(b.before, observation=replace(b.before.observation, **change))
    b.batches = [[(.1, b.before), (2., changed), (3., b.before), (15., b.before),
                  (16., b.after), (16.3, b.after)]]
    feedback(driver)
    assert b.taps() == ["tower-route-skip"]


def test_counter_advances_before_hand_and_score_late_in_the_poll(route):
    driver, b = route
    b.turn_hint = 4
    b.batches = [[(.1, None), (3., b.before), (16., b.before), (32., None)],
                 [(32.1, None), (35., b.after), (35.3, b.after)]]
    assert feedback(driver).observation.score == 10
    assert b.durations == [32, 8] and b.taps() == ["tower-route-skip"]


@pytest.mark.parametrize('phase, allowed', [('auxiliary', 'tower-cancel-dialog'), ('detail-close', 'tower-close-detail'),
                                           ('dialog-confirm', None), ('drink-use', None)])
def test_late_transition_only_dismisses_an_identified_cover(route, phase, allowed):
    driver, b = route

    def late_cover():
        b.dialog = ((140, 1118, 120, 60), phase)
        return None

    def payout():
        b.dialog = None
        return b.after

    b.turn_hint = 4
    b.batches = [[(.1, None), (32., None)], [(32.1, late_cover), (35., payout), (35.3, b.after)]]
    assert feedback(driver).observation.score == 10
    assert b.durations == [32, 8] and b.taps() == ["tower-route-skip"] + ([allowed] if allowed else [])


def test_skip_payout_only_restores_stamina_at_timeout(route):
    driver, b = route
    payout = replace(b.before, observation=replace(b.before.observation, stamina=72))
    b.batches = [[(.1, b.before), (3., None), (32., payout)],
                 [(32.2, payout), (33., b.after), (33.3, b.after)]]
    assert feedback(driver).observation.score == 10
    assert b.taps() == ["tower-route-skip"] and b.now == 33.3


def test_late_confirmation_gets_one_read_only_window(route):
    driver, b = route
    b.dialog = ((1, 2, 4, 4), "dialog-confirm")
    b.batches = [[(.1, b.before), (10., b.before), (32., None)], [(40., None)]]
    with pytest.raises(ValueError, match="不符"):
        feedback(driver)
    assert b.taps() == ["tower-route-skip", "tower-confirm-action"]
    assert b.durations == [32, 8]


@pytest.mark.parametrize(("phase", "purpose"), [
    ("auxiliary", "tower-cancel-dialog"),
    ("detail-close", "tower-close-detail"),
])
def test_replay_dismisses_a_stuck_cover_without_replaying_skip(route, phase, purpose):
    driver, b = route
    b.receipts = iter([102, 103])
    b.capture = lambda: np.zeros((1280, 720, 3), np.uint8)
    b.pending_dialog_button = lambda *_, **kw: ((140, 1118, 120, 60), phase) if b.now <= 1.2 else None
    b.batches = [[(.1, None), (.5, None), (1.2, None), (1.3, b.after), (1.6, b.after)]]
    assert feedback(driver).observation.turns == 4
    assert b.taps() == ["tower-route-skip", purpose, purpose]
    assert [e[0] for e in b.events] == [0., .1, 1.2]
    assert [tap["job"] for tap in driver.inputs.pending["taps"]] == [101, 102, 103]
    assert not driver.dialog_confirmed


def test_dismissal_is_separate_from_the_one_confirmation(route):
    driver, b = route
    b.receipts = iter([102, 103, 104])
    b.dialog = ((450, 1100, 120, 60), "dialog-confirm")
    assert driver._confirm(b.capture())
    b.sequence += 1
    b.dialog = ((100, 1100, 120, 60), "auxiliary")
    assert driver._confirm(b.capture())
    b.sequence += 1
    b.dialog = ((450, 1100, 120, 60), "dialog-confirm")
    assert not driver._confirm(b.capture())
    assert b.taps() == ["tower-route-skip", "tower-confirm-action", "tower-cancel-dialog"]
    assert driver.dialog_confirmed and driver._route_skip is None


def test_a_detail_retry_needs_a_new_frame_and_a_settled_close_region(route):
    driver, b = route
    b.receipts = iter([102, 103])
    b.dialog = ((280, 1120, 160, 60), "detail-close")
    image = np.zeros((1280, 720, 3), np.uint8)
    assert driver._confirm(image)
    b.now = 1.
    assert driver._confirm(image.copy())
    b.sequence += 1
    changed = image.copy()
    changed[1090:1210, 265:460] = 255
    assert driver._confirm(changed)
    assert b.taps() == ["tower-route-skip", "tower-close-detail"]
    b.sequence += 1
    settled = changed.copy()
    settled[:950] = 255
    assert driver._confirm(settled)
    assert b.taps() == ["tower-route-skip", "tower-close-detail", "tower-close-detail"]


@pytest.mark.parametrize("job", [None, 101])
def test_unknown_cancel_job_prevents_a_second_input(route, job):
    driver, b = route
    b.receipts = iter([job, 103])
    b.dialog = ((100, 1100, 120, 60), "auxiliary")
    with pytest.raises(ValueError, match="回执"):
        driver._confirm(b.capture())
    b.sequence += 1
    b.now = 5.
    with pytest.raises(ValueError, match="回执"):
        driver._confirm(b.capture())
    assert b.taps() == ["tower-route-skip", "tower-cancel-dialog"]
    assert driver.inputs.pending["sending"]["purpose"] == "tower-cancel-dialog"


@pytest.mark.parametrize("reason", ["lost", "duplicate", "stale", "button", "health", "panel", "stop"])
def test_retry_requires_live_button_new_frame_and_separate_receipt(route, monkeypatch, reason):
    driver, b = route
    if reason in ("lost", "duplicate"):
        b.receipts = iter([None if reason == "lost" else 101])
    if reason == "stale":
        monkeypatch.setattr(Replay, "frame_id", "same")
    if reason == "button":
        b.current_skip = Mock(return_value=None)
    if reason == "health":
        b.recognition = Mock(return_value=False)
    if reason == "panel":
        monkeypatch.setattr(playback, "battle_choice_buttons", lambda _: (None, (4, 5, 6, 7)))
    if reason == "stop":
        driver.check = Mock(side_effect=[None, None, InterruptedError("stop")])
    b.batches = [[(.1, b.before), (9., b.before), (20., b.before)]]
    with pytest.raises(InterruptedError if reason == "stop" else ValueError):
        feedback(driver)
    # A visible button on the same live turn does not need a second HUD template.
    assert b.taps().count("tower-route-skip-retry") == int(reason in ("lost", "duplicate", "health"))


def test_unacknowledged_initial_click_cannot_arm_a_retry():
    b = Replay()
    b.receipts = iter([None])
    driver = playback.Playback(b, Engine(), Mock(), Mock())
    with pytest.raises(ValueError, match="回执"):
        driver.dispatch(b.state, Move(("end",)), (), b.before)
    assert driver._route_skip is None


def test_resume_without_current_dispatch_cannot_send_skip(route):
    _, b = route
    driver = playback.Playback(b, Engine(), Mock(), Mock())
    b.batches = [[(1., b.before), (15., b.before), (16., b.after), (16.3, b.after)]]
    feedback(driver)
    assert b.taps() == ["tower-route-skip"]


def test_same_turn_target_and_sample_never_arm_a_retry(route):
    driver, b = route
    b.batches = [[(.1, b.before), (11., b.before)], [(11.2, b.before), (11.5, b.before)], [(12., b.before), (24., b.before)]]
    driver.wait("unchanged turn", expected=[b.state.frame])
    driver.skip(driver.wait("sample", remaining=b.before.observation.turns))
    with pytest.raises(ValueError, match="不符"):
        feedback(driver)
    assert b.taps() == ["tower-route-skip", "tower-sample-skip"]


def test_terminal_skip_waits_for_real_settlement(route):
    driver, b = route
    result = SimpleNamespace(score=10, failed=False)
    b.read_hiro_tower_settlement = Mock(side_effect=[None, None, None, result])
    b.batches = [[(.2, b.before), (8.4, b.before), (19., b.before), (22., None)]]
    assert driver.wait("settlement", settlement=True) is result
    assert b.taps() == ["tower-route-skip", "tower-route-skip-retry"]
