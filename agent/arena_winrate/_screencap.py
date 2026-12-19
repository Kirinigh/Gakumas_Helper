"""Accept a controller image only after its own capture job succeeded."""

from __future__ import annotations

from typing import Any

from .cancellation import cancellation_for


class ArenaCaptureError(RuntimeError):
    """The requested frame is unavailable. No cached frame may replace it."""


def checked_screencap(controller: Any) -> Any:
    """Issue exactly one capture. Maa's get() reads the controller-wide cache."""
    try:
        job = controller.post_screencap().wait()
        succeeded = getattr(job, "succeeded", None) is True
        image = job.get() if succeeded else None
    except Exception as error:
        raise ArenaCaptureError("arena screenshot request or retrieval failed") from error
    if not succeeded:
        raise ArenaCaptureError("arena screenshot job did not succeed")
    if image is None or getattr(image, "size", None) == 0:
        raise ArenaCaptureError("arena screenshot job returned an empty frame")
    return image


def capture_challenge_frame(context: Any) -> Any:
    """Keep Stop ahead of both recognition and capture-error recovery."""
    cancellation = cancellation_for(context)
    cancellation.check()
    try:
        return checked_screencap(context.tasker.controller)
    finally:
        cancellation.check()
