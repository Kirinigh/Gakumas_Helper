"""Controller cache regression without a device, game, input, or wall clock."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.arena_winrate._screencap import ArenaCaptureError, checked_screencap
from agent.arena_winrate.cancellation import ArenaTaskCancelled, ArenaReadSuperseded


def _controller(*jobs):
    return SimpleNamespace(post_screencap=Mock(side_effect=[
        SimpleNamespace(wait=Mock(return_value=job)) for job in jobs
    ]))


@pytest.mark.parametrize("status", (False, None, 1, "success", Mock()))
def test_failed_or_unproven_capture_never_reads_previously_successful_pixels(status):
    old = np.full((2, 2, 3), 33, dtype=np.uint8)
    new = np.full_like(old, 88)
    jobs = [SimpleNamespace(succeeded=ok, get=Mock(return_value=frame))
            for ok, frame in ((True, old), (status, old), (True, new))]
    controller = _controller(*jobs)
    assert checked_screencap(controller) is old
    with pytest.raises(ArenaCaptureError, match="did not succeed"):
        checked_screencap(controller)
    jobs[1].get.assert_not_called()
    assert controller.post_screencap.call_count == 2
    assert checked_screencap(controller) is new
    for job in (jobs[0], jobs[2]):
        job.get.assert_called_once_with()


def test_missing_status_never_consumes_the_cache():
    job = SimpleNamespace(get=Mock())
    with pytest.raises(ArenaCaptureError):
        checked_screencap(_controller(job))
    job.get.assert_not_called()


@pytest.mark.parametrize("image", (None, np.empty((0, 0, 3)), np.empty((5, 0, 3))))
def test_empty_success_is_not_a_frame(image):
    job = SimpleNamespace(succeeded=True, get=Mock(return_value=image))
    with pytest.raises(ArenaCaptureError, match="empty frame"):
        checked_screencap(_controller(job))


def test_black_or_unchanged_pixels_can_be_two_genuine_successful_observations():
    images = [np.zeros((2, 2, 3), np.uint8) for _ in range(2)]
    controller = _controller(*(SimpleNamespace(succeeded=True, get=Mock(return_value=frame)) for frame in images))
    for image in images:
        assert checked_screencap(controller) is image
    assert controller.post_screencap.call_count == 2


@pytest.mark.parametrize("phase", ("post", "wait", "status", "get"))
def test_controller_exceptions_are_cause_chained_without_retry(phase):
    error = RuntimeError("controller failed")

    class Job:
        def wait(self):
            if phase == "wait":
                raise error
            return self

        @property
        def succeeded(self):
            if phase == "status":
                raise error
            return True

        def get(self):
            raise error

    controller = SimpleNamespace(post_screencap=Mock(side_effect=error if phase == "post" else Job))
    with pytest.raises(ArenaCaptureError) as failed:
        checked_screencap(controller)
    assert failed.value.__cause__ is error
    controller.post_screencap.assert_called_once_with()


@pytest.mark.parametrize("signal", (ArenaTaskCancelled, ArenaReadSuperseded))
def test_cancellation_and_supersession_propagate(signal):
    with pytest.raises(signal):
        checked_screencap(SimpleNamespace(post_screencap=Mock(side_effect=signal)))
