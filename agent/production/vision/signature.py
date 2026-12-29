# Page vote and masked correlation based on matto49/hiro-gakumas-hero
# df0d2ae9, src/hiro/vision/signature.py (AGPL-3.0-or-later).
"""Recognise a page from independent sprite anchors on the 720 px board."""

import json
from functools import cache
from dataclasses import dataclass

import cv2
import numpy as np

UI_SCALE = 720 / 1080
MIN_VOTE = 0.66
MARGIN = 10
COARSE_MIN_AREA = 6000
REFINE = 3
FLAT_VAR = 1.0


def _half(pixels):
    height, width = pixels.shape
    return cv2.resize(pixels, (width // 2, height // 2), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class _Pattern:
    centered: np.ndarray
    weights: np.ndarray
    count: float
    energy: float

    @classmethod
    def build(cls, luma, alpha):
        weights = (alpha > 128).astype(np.float32)
        count = float(weights.sum())
        if not count:
            raise ValueError("页面签名模板没有可见像素")
        image = luma.astype(np.float32)
        mean = float((image * weights).sum()) / count
        centered = (image - mean) * weights
        return cls(centered, weights, count, float(np.square(centered).sum()))

    def locate(self, window):
        """Cross-correlate visible pixels only. Flat patches have no usable contrast."""
        if self.energy == 0 or any(a < b for a, b in zip(window.shape, self.weights.shape)):
            return 0.0, (0, 0)
        pixels = window.astype(np.float32)
        total = cv2.matchTemplate(pixels, self.weights, cv2.TM_CCORR)
        squares = cv2.matchTemplate(np.square(pixels), self.weights, cv2.TM_CCORR)
        contrast = squares - np.square(total) / self.count
        covariance = cv2.matchTemplate(pixels, self.centered, cv2.TM_CCORR)
        scores = np.zeros_like(covariance)
        usable = contrast > self.count * FLAT_VAR
        scores[usable] = covariance[usable] / np.sqrt(contrast[usable] * self.energy)
        _, peak, _, offset = cv2.minMaxLoc(scores)
        return peak, offset


@dataclass(frozen=True)
class _Anchor:
    box: tuple[int, int, int, int]
    threshold: float
    pattern: _Pattern
    preview: _Pattern | None

    @classmethod
    def load(cls, root, spec):
        path = root / spec["sprite"]
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(f"页面签名需要包含透明度的图像 {path}")
        size = tuple(max(6, round(n * UI_SCALE)) for n in image.shape[1::-1])
        scaled = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGRA2GRAY)
        alpha = scaled[:, :, 3]
        full = _Pattern.build(gray, alpha)
        preview = None
        if gray.size >= COARSE_MIN_AREA:
            opacity = cv2.threshold(alpha, 128, 255, cv2.THRESH_BINARY)[1]
            preview = _Pattern.build(_half(gray), _half(opacity))
        return cls(tuple(spec["box"]), spec["threshold"], full, preview)

    def score(self, frame):
        x, y, width, height = self.box
        window = frame[max(0, y - MARGIN):y + height + MARGIN, max(0, x - MARGIN):x + width + MARGIN]
        rows, cols = self.pattern.weights.shape
        if window.shape[0] < rows or window.shape[1] < cols:
            return 0.0
        if self.preview:
            _, (u, v) = self.preview.locate(_half(window))
            # Coordinates from the preview can be off by a pixel after rounding.
            left, top = 2 * u, 2 * v
            window = window[max(0, top - REFINE):top + rows + REFINE, max(0, left - REFINE):left + cols + REFINE]
        return self.pattern.locate(window)[0]


@cache
def _signatures():
    from agent.production.paths import resource
    from agent.production.vision.assets import sprites_dir

    index = resource("vision/signatures.json")
    sprites = sprites_dir()
    if not index.is_file() or sprites is None:
        return {}
    records = json.loads(index.read_text(encoding="utf-8"))
    return {name: [_Anchor.load(sprites, spec) for spec in group] for name, group in records.items() if group}


def match(img) -> tuple[str | None, dict]:
    """Return the best supported scene and the rounded per-anchor observations."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    best, winner = 0.0, None
    report = {}
    for scene, anchors in _signatures().items():
        scores, margins = [], []
        for anchor in anchors:
            score = anchor.score(gray)
            scores.append(round(score, 3))
            if score >= anchor.threshold:
                margins.append(score - anchor.threshold)
        report[scene] = scores
        if len(margins) >= max(1, round(len(anchors) * MIN_VOTE)):
            quality = sum(margins) / len(margins)
            if quality > best:
                best, winner = quality, scene
    return winner, report
