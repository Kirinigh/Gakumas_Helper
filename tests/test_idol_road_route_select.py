"""Replay may confirm a still-selected card once, never replay its selection."""

from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_idol_road_playback import Battle, Engine, position

from agent.live_decision import hif_card_retry
from agent.idol_road_search import playback
from agent.idol_road_search.engine import Move
from agent.live_decision.exam_loop import ExamNoProgress
from agent.live_decision.idol_road_maa import IdolRoadMaaBattle, RecordedCardConfirmation

LEFT = (155, 884, 192, 248)
RIGHT = (373, 884, 192, 248)
RAISED = (373, 856, 192, 248)


class Selected(Battle):
    read_recorded_preview = IdolRoadMaaBattle.read_recorded_preview
    _recorded_preview_title = IdolRoadMaaBattle._recorded_preview_title
    _hif_card_is_raised = staticmethod(IdolRoadMaaBattle._hif_card_is_raised)

    def __init__(self):
        super().__init__()
        self.sequence = 0
        self.now = 0.
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.before = replace(super().observe_live(self.state), boxes=(LEFT, RIGHT))
        self.after = super().observe_live(position(2, 10))
        self.queue = []
        self.receipt = 102
        self.job = 101
        self.dialog = None

    @property
    def frame_id(self):
        return f"image-{self.sequence}"

    def submit(self, before, action):
        job = self.click((469, 980), purpose="confirm-card")
        self.card_confirmation = RecordedCardConfirmation(RAISED, self.now, job, self.frame_id)

    def capture(self):
        self.now, image = self.queue.pop(0)
        if image != "stale":
            self.sequence += 1
        return image

    def poll(self, read, purpose, **kwargs):
        while self.queue:
            result = read(self.capture())
            if result is not None:
                return result
        raise ExamNoProgress(purpose)

    def observe_live(self, image):
        return {"after": self.after, "normal": self.before}.get(image)

    def pending_dialog_button(self, image, action, *, slow=False):
        return self.dialog if image == "dialog" else None

    def read_hand_strip(self, image):
        marker = SimpleNamespace(text="SELECT", box=(425, 1105, 88, 24))
        if image == "moved":
            marker.box = (140, 1105, 88, 24)
        if image in ("left-edge", "right-edge"):
            marker.box = (403 if image == "left-edge" else 447, 1105, 88, 24)
        # Two detections at exactly the same point are one physical marker.
        rows = [marker]
        if image == "ambiguous":
            rows.append(SimpleNamespace(text="SELECT", box=(140, 1105, 88, 24)))
        if image == "duplicate":
            rows.append(marker)
        if image == "overlap":
            rows.append(SimpleNamespace(text="SELEC1", box=(421, 1103, 92, 24)))
        if image == "split":
            rows.insert(0, SimpleNamespace(text="SELEC1", box=(387, 1105, 88, 24)))
        return SimpleNamespace(hit=image != "gone", filtered_results=rows)

    def hand_boxes(self, image):
        left = (155, 855, 192, 248) if image == "two" else LEFT
        right = RIGHT if image == "lowered" else (375, 857, 192, 248)
        return (left, right), (0,) if image == "disabled" else (0, 1)

    def current_skip(self, image, turns):
        return None if image == "other_turn" else (620, 740, 80, 80)

    def recognition(self, name, image):
        return name == "ProduceRecognitionHealthFlag" and image != "no_hud"

    def live_hand_titles(self, image, boxes):
        return {1: "a" if image == "wrong" else "b"}, (), {}

    def _read_hand_frame(self, image, blocked, skip, boxes, playable, bound_slot=None):
        changes = {"different": {"hand": ("b", "b")}, "hp": {"stamina": 69}, "score": {"score": 1},
                   "other_turn": {"turns": self.before.observation.turns - 1},
                   "masked": {"hand": (None, "b")}, "no_target": {"hand": ("a", None)}}
        obs = replace(self.before.observation, frame_id=self.frame_id, **changes.get(image, {}))
        return replace(self.before, observation=obs, boxes=boxes)

    def click(self, point, *, purpose):
        if purpose == "confirm-card":
            self.events.append(purpose)
            return self.job
        self.events.append((purpose, point))
        return self.receipt


@pytest.fixture
def replay(monkeypatch):
    b = Selected()
    monkeypatch.setattr(playback, "time", SimpleNamespace(monotonic=lambda: b.now))
    monkeypatch.setattr(hif_card_retry, "time", SimpleNamespace(sleep=Mock()))
    driver = playback.Playback(b, Engine(), Mock(), Mock())
    driver.dispatch(b.state, Move(("play", 1)), (), b.before)
    return driver, b


def wait(driver):
    return driver.wait("after", expected=[position(2, 10).frame])


def test_one_confirmation_after_grace_and_recheck_on_still_selected_original(replay):
    driver, b = replay
    b.queue = [(.2, "raised"), (1.4, "raised"), (1.6, "raised"), (2.4, "raised"),
               (8., "raised"), (11., "raised"), (12., "after"), (12.3, "after")]
    assert wait(driver) is b.after
    assert b.events == ["confirm-card", ("tower-route-confirm-retry", (471, 981))]
    hif_card_retry.time.sleep.assert_called_once_with(.8)


@pytest.mark.parametrize("first, second", [
    ("raised", "duplicate"), ("duplicate", "raised"), ("overlap", "duplicate"), ("overlap", "overlap"),
    ("raised", "no_hud"), ("masked", "masked"),
    ("split", "raised"), ("raised", "split"),
])
def test_same_select_can_be_read_twice_without_losing_the_single_retry(replay, first, second):
    driver, b = replay
    b.queue = [(1.6, first), (2.4, second), (8., "raised"), (9., "after"), (9.3, "after")]
    assert wait(driver) is b.after
    assert b.events == ["confirm-card", ("tower-route-confirm-retry", (471, 981))]
    assert [t["job"] for t in driver.inputs.pending["taps"]] == [101, 102]
    hif_card_retry.time.sleep.assert_called_once_with(.8)


@pytest.mark.parametrize(("texts", "ids", "accepted"), [
    (["complete+"], {"b"}, True),
    (["complete"], {"b"}, False),
    (["complete+"], {"b", "c"}, False),
    (["complete+", "next"], {"b"}, False),
    ([], {"b"}, False),
])
def test_overflowing_title_box_requires_unique_complete_recrop(replay, texts, ids, accepted):
    driver, b = replay
    b.live_hand_titles = Mock(return_value=({}, (), {}))
    b.kernel = SimpleNamespace(cards={})
    b._hand_title_catalog = b.kernel.cards, {"complete+": ids}
    b.normalize_hand_title = lambda text: text
    b.ocr = Mock(return_value=[SimpleNamespace(text=t, score=.98) for t in texts])
    b.queue = [(1.6, "raised"), (2.4, "raised"), (3., "after"), (3.3, "after")]
    wait(driver)
    assert b.ocr.call_args.kwargs["roi"] == (375, 1065, 192, 40)
    assert len(b.events) == 1 + int(accepted)


def test_raised_title_crop_stops_at_the_next_card():
    b = Selected()
    b.kernel = SimpleNamespace(cards={})
    b._hand_title_catalog = b.kernel.cards, {"card": {"a"}}
    b.ocr = Mock(return_value=[])
    assert not b._recorded_preview_title("image", ((154, 857, 192, 248), (275, 884, 192, 248)), 0, "a")
    b.ocr.assert_called_once_with("image", roi=(154, 1065, 121, 40))


@pytest.mark.parametrize("signal", [
    "gone", "moved", "ambiguous", "lowered", "two", "disabled", "wrong", "different", "hp", "score",
    "other_turn", "stale", "no_target",
])
def test_recheck_never_taps_through_a_change_or_unreadable_preview(replay, signal):
    driver, b = replay
    b.queue = [(1.6, "raised"), (2.4, signal), (8., "raised"), (9., "after"), (9.3, "after")]
    assert wait(driver) is b.after
    assert b.events == ["confirm-card"]


def test_marker_must_stay_put_across_both_reads_even_inside_the_card(replay):
    driver, b = replay
    b.queue = [(1.6, "left-edge"), (2.4, "right-edge"), (3., "after"), (3.3, "after")]
    wait(driver)
    assert b.events == ["confirm-card"]


def test_stop_while_rechecking_prevents_confirming(replay):
    driver, b = replay
    hif_card_retry.time.sleep.side_effect = lambda _: setattr(b.context.tasker, "stopping", True)
    b.queue = [(1.6, "raised")]
    with pytest.raises(ExamNoProgress):
        wait(driver)
    assert b.events == ["confirm-card"]


def test_a_matching_predecessor_is_not_a_distinguishable_successor(replay):
    driver, b = replay
    b.queue = [(2., "raised"), (3., "raised"), (4., "normal"), (4.4, "normal")]
    driver.wait("before", expected=[b.state.frame])
    assert b.events == ["confirm-card"]


@pytest.mark.parametrize("signal", ["normal", "gone", "dialog"])
def test_no_retry_when_select_went_away_in_grace_period(replay, signal):
    driver, b = replay
    b.dialog = ((10, 20, 30, 40), "dialog-confirm")
    b.queue = [(.2, signal), (1.6, "raised"), (2.4, "raised"), (3., "after"), (3.3, "after")]
    assert wait(driver) is b.after
    assert b.events == ["confirm-card"] + ([("tower-confirm-action", (25, 40))] if signal == "dialog" else [])


@pytest.mark.parametrize("receipt", [None, 101])
def test_lost_or_repeated_retry_job_cannot_be_sent_again(replay, receipt):
    driver, b = replay
    b.receipt = receipt
    b.queue = [(2., "raised"), (2.8, "raised")]
    with pytest.raises(ValueError, match="回执"):
        wait(driver)
    b.queue = [(4., "raised"), (6., "raised")]
    with pytest.raises(ExamNoProgress):
        wait(driver)
    assert len(b.events) == 2


def test_resume_does_not_inherit_confirmation_or_accept_the_preview(replay):
    _, b = replay
    driver = playback.Playback(b, Engine(), Mock(), Mock())
    b.queue = [(3., "raised"), (6., "raised")]
    with pytest.raises(ExamNoProgress):
        wait(driver)
    assert b.events == ["confirm-card"]


def test_missing_original_job_never_arms_selection():
    b = Selected()
    b.job = None
    driver = playback.Playback(b, Engine(), Mock(), Mock())
    with pytest.raises(ValueError, match="回执"):
        driver.dispatch(b.state, Move(("play", 1)), (), b.before)
    assert driver._route_select is None
