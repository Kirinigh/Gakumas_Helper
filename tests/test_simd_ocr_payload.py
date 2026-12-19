"""Keep the OCR wire message exact without JSON-scanning encoded pixels."""

import json
import base64
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.live_decision import simd_ocr


@pytest.mark.parametrize("shape", [(1, 1, 3), (1279, 720, 3), (1280, 720, 3), (9, 11, 3)])
@pytest.mark.parametrize("options", [
    {"only_rec": False},
    {"only_rec": True},
    {"options": {"expected": ['重複', 'a"\\\nb', '", "pixels": "'], "roi": [0, 0, 16, 24]}},
])
def test_ocr_payload_is_byte_identical_without_rescanning_the_pixel_string(monkeypatch, shape, options):
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    if shape[1] == 11:
        pixels = pixels[::2, 1::2, :]
        assert not pixels.flags.c_contiguous
    height, width = pixels.shape[:2]
    reference = json.dumps(dict(
        width=width, height=height, **options, pixels=base64.b64encode(pixels.tobytes()).decode("ascii"),
    )) + "\n"

    encode = Mock(wraps=json.dumps)
    monkeypatch.setattr(simd_ocr, "json", SimpleNamespace(dumps=encode))
    worker = simd_ocr.OcrWorker(())
    worker.process = process = Mock()
    worker._read = Mock(return_value={"lines": []})
    try:
        assert worker._request_pixels(pixels, **options) == {"lines": []}
        process.stdin.write.assert_called_once_with(reference)
        process.stdin.flush.assert_called_once_with()
        encode.assert_called_once()
        assert "pixels" not in encode.call_args.args[0]
    finally:
        worker.close()


@pytest.mark.parametrize("shape,roi", [
    ((16, 16, 3), None),
    ((16, 32, 3), None),
    ((1279, 720, 3), None),
    ((1280, 720, 3), (5, 31, 505, 179)),
    ((1281, 720, 3), (0, 0, 720, 1281)),
])
def test_simd_encodes_the_same_grayscale_bgr_bytes_after_resize(monkeypatch, shape, roi):
    # Include every gray level and a colored source whose channels disagree.
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    image[:16, :16, :] = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    x, y, width, height = roi or (0, 0, shape[1], shape[0])
    gray = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2GRAY)
    if roi is not None and 2 * max(width, height) <= 2048:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    triplets = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    reference = json.dumps(dict(
        width=gray.shape[1], height=gray.shape[0], only_rec=False,
        pixels=base64.b64encode(triplets).decode("ascii"),
    )) + "\n"
    encode = Mock(wraps=base64.b64encode)
    monkeypatch.setattr(simd_ocr, "base64", SimpleNamespace(b64encode=encode))
    worker = simd_ocr.SimdOcr(())
    worker.process = process = Mock()
    worker._read = Mock(return_value={"lines": []})
    try:
        assert worker.read(image, roi=roi) == ()
        process.stdin.write.assert_called_once_with(reference)
        if gray.size >= 512:
            encode.assert_not_called()
        else:
            encode.assert_called_once()
    finally:
        worker.close()


@pytest.mark.parametrize("running", [False, True])
def test_expired_gray_conversion_cannot_start_a_worker_or_write_to_it(monkeypatch, running):
    worker = simd_ocr.OcrWorker(())
    worker._start = Mock()
    worker._exchange_deadline = 12.0
    process = Mock()
    if running:
        worker.process = process
    now = [11.0]
    monkeypatch.setattr(simd_ocr, "monotonic", lambda: now[0])
    lookup = cv2.LUT

    def delayed_lookup(*args):
        now[0] = 13.0
        return lookup(*args)

    monkeypatch.setattr(simd_ocr.cv2, "LUT", delayed_lookup)
    try:
        view = np.broadcast_to(np.zeros((32, 32, 1), dtype=np.uint8), (32, 32, 3))
        with pytest.raises(RuntimeError, match="timed out"):
            worker._request_pixels(view, only_rec=True)
        worker._start.assert_not_called()
        process.stdin.write.assert_not_called()
    finally:
        worker.close()


@pytest.mark.parametrize("advertised", [None, False, 1, "true", True])
def test_gray_transport_is_negotiated_per_process_and_cannot_change_pixels(monkeypatch, advertised):
    worker = simd_ocr.OcrWorker(())
    first, replacement = Mock(), Mock()
    monkeypatch.setattr(simd_ocr.subprocess, "Popen", Mock(side_effect=[first, replacement]))
    monkeypatch.setattr(simd_ocr, "Thread", Mock())
    ok = {"lines": []}
    handshake = {"ready": True} if advertised is None else {"ready": True, "gray8": advertised}
    worker._read = Mock(side_effect=[handshake, ok, ok, ok, {"ready": True}, ok, ok])
    plane = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)[::2, ::-1]
    view = np.broadcast_to(plane[:, :, None], (*plane.shape, 3))
    color = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)[::2, ::-1]

    def send(image, process, *, gray=False):
        assert worker._request_pixels(image, only_rec=False) == ok
        data = json.loads(process.stdin.write.call_args.args[0])
        payload = base64.b64decode(data.pop("pixels"), validate=True)
        if gray:
            assert data.pop("gray8") is True
            assert payload == plane.tobytes()
            payload = np.repeat(np.frombuffer(payload, np.uint8), 3).tobytes()
        assert data == {"height": 32, "width": 64, "only_rec": False}
        assert payload == image.tobytes()

    try:
        send(view, first)
        send(view, first, gray=advertised is True)
        send(color, first)
        worker._close_process()
        send(view, replacement)
        send(view, replacement)
    finally:
        worker.close()


def test_gray_transport_rejects_an_explicit_override_or_expired_encode(monkeypatch):
    worker = simd_ocr.OcrWorker(())
    worker.process = process = Mock()
    worker._gray8 = True
    now = [1.0]
    worker._exchange_deadline = 2.0
    encode = base64.b64encode

    def slow_encode(pixels):
        now[0] = 3.0
        return encode(pixels)

    monkeypatch.setattr(simd_ocr, "monotonic", lambda: now[0])
    monkeypatch.setattr(simd_ocr.base64, "b64encode", slow_encode)
    try:
        with pytest.raises(ValueError, match="gray8"):
            worker._request_pixels(np.zeros((32, 32, 3), np.uint8), gray8=True)
        with pytest.raises(RuntimeError, match="timed out"):
            worker._request_pixels(np.broadcast_to(np.zeros((32, 32, 1), np.uint8), (32, 32, 3)))
        process.stdin.write.assert_not_called()
    finally:
        worker.close()


@pytest.mark.parametrize("raw, gray", [(None, True), (True, False), (False, True), (1, True), ("true", True), (True, True)])
def test_send_raw_plane_only_after_this_helper_advertises_both_formats(monkeypatch, raw, gray):
    first, second = Mock(), Mock()
    first.stdin.buffer = BytesIO()
    second.stdin.buffer = BytesIO()
    monkeypatch.setattr(simd_ocr.subprocess, "Popen", Mock(side_effect=[first, second]))
    monkeypatch.setattr(simd_ocr, "Thread", Mock())
    worker = simd_ocr.OcrWorker(())
    result = {"lines": []}
    worker._read = Mock(side_effect=[
        {"ready": True, "gray8": gray, "raw8": raw}, result, result, result,
        {"ready": True, "gray8": True}, result, result,
    ])
    plane = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)[::2, ::-1]
    view = np.broadcast_to(plane[:, :, None], (*plane.shape, 3))
    try:
        assert worker._request_pixels(view, only_rec=False) == result
        assert not first.stdin.buffer.getvalue()
        assert worker._request_pixels(view, only_rec=False) == result
        message = first.stdin.buffer.getvalue()
        if raw is True and gray is True:
            header, pixels = message.split(b"\n", 1)
            assert json.loads(header) == {"width": 64, "height": 32, "only_rec": False, "gray8": True, "raw8": True}
            assert pixels == plane.tobytes()
        else:
            assert not message
        assert worker._request_pixels(view.copy(), only_rec=True) == result
        assert first.stdin.buffer.getvalue() == message
        worker._close_process()
        for _ in range(2):
            assert worker._request_pixels(view, only_rec=True) == result
        assert not second.stdin.buffer.getvalue()
        assert base64.b64decode(json.loads(second.stdin.write.call_args.args[0])["pixels"]) == plane.tobytes()
    finally:
        worker.close()


@pytest.mark.parametrize("short_header", [True, False])
def test_raw_plane_short_write_closes_stream_without_reading_reply(short_header):
    worker = simd_ocr.OcrWorker(())
    worker.process = process = Mock()
    worker._gray8 = worker._raw8 = True
    worker._read = Mock()
    view = np.broadcast_to(np.zeros((720, 1280, 1), np.uint8), (720, 1280, 3))
    process.stdin.buffer.write.side_effect = lambda data: len(data) - int(isinstance(data, bytes) == short_header)
    try:
        with pytest.raises(RuntimeError, match="incomplete"):
            worker._request_pixels(view, only_rec=False)
        assert process.stdin.buffer.write.call_count == (1 if short_header else 2)
        worker._read.assert_not_called()
        assert worker.process is None and not worker._raw8
    finally:
        worker.close()


def test_raw_frame_cannot_be_requested_by_an_option_or_written_after_expiry(monkeypatch):
    worker = simd_ocr.OcrWorker(())
    worker.process = process = Mock()
    worker._gray8 = worker._raw8 = True
    worker._exchange_deadline = 5.
    image = np.broadcast_to(np.zeros((32, 32, 1), np.uint8), (32, 32, 3))
    try:
        monkeypatch.setattr(simd_ocr, "monotonic", Mock(side_effect=[1., 1., 6.]))
        with pytest.raises(ValueError, match="raw8"):
            worker._request_pixels(image, raw8=True)
        with pytest.raises(RuntimeError, match="timed out"):
            worker._request_pixels(image, only_rec=True)
        process.stdin.buffer.write.assert_not_called()
        process.stdin.write.assert_not_called()
    finally:
        worker.close()


@pytest.mark.parametrize("expire_at", ["header", "pixels", "flush"])
def test_expired_raw_request_stops_before_next_step_and_discards_transport(monkeypatch, expire_at):
    worker = simd_ocr.OcrWorker(())
    worker.process = process = Mock()
    worker._gray8 = worker._raw8 = True
    worker._exchange_deadline = 5.
    now = [1.]
    monkeypatch.setattr(simd_ocr, "monotonic", lambda: now[0])
    worker._read = Mock(return_value={"lines": []})

    def expire(step):
        if step == expire_at:
            now[0] = 6.

    def write(data):
        expire("header" if isinstance(data, bytes) else "pixels")
        return len(data)

    process.stdin.buffer.write.side_effect = write
    process.stdin.buffer.flush.side_effect = lambda: expire("flush")
    try:
        pixels = np.broadcast_to(np.zeros((720, 1280, 1), np.uint8), (720, 1280, 3))
        with pytest.raises(RuntimeError, match="timed out"):
            worker._request_pixels(pixels, only_rec=False)
        assert process.stdin.buffer.write.call_count == (1 if expire_at == "header" else 2)
        assert process.stdin.buffer.flush.call_count == int(expire_at == "flush")
        worker._read.assert_not_called()
        assert worker.process is None and not worker._raw8
    finally:
        worker.close()
