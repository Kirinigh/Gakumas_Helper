"""Match complete cultivation sidebars without changing the formation reader."""

import cv2
import numpy as np

if __package__.startswith('agent.'):
    from agent.p_item_recognition.icons import highpass, _colour_grid
else:
    from p_item_recognition.icons import highpass, _colour_grid


class _MaskedPatterns:
    """Channel-centred normalized correlation, with an individual mask per icon."""

    def __init__(self, images, masks):
        self.weights = np.asarray(masks, np.float32).reshape(len(masks), -1)
        self.count = np.maximum(self.weights.sum(axis=1), 1)
        pixels = np.asarray(images, np.float32).reshape(len(images), -1, 3)
        self.mean = (pixels * self.weights[:, :, None]).sum(axis=1) / self.count[:, None]
        pixels = (pixels - self.mean[:, None]) * self.weights[:, :, None]
        flat = pixels.reshape(len(images), -1)
        self.norm = np.linalg.norm(flat, axis=1)
        self.patterns = flat / np.maximum(self.norm[:, None], 1e-6)

    def scores(self, crops, *, colour=False):
        pixels = np.ascontiguousarray(crops, np.float32).reshape(len(crops), -1, 3)
        sums = self.weights @ pixels.transpose(1, 0, 2).reshape(self.weights.shape[1], -1)
        sums = sums.reshape(len(self.count), -1, 3)
        energy = self.weights @ np.square(pixels).sum(axis=2).T
        energy -= np.square(sums).sum(axis=2) / self.count[:, None]
        dot = self.patterns @ pixels.reshape(len(pixels), -1).T
        scores = dot / np.sqrt(np.maximum(energy, 1e-6))
        scores[(energy <= 1e-4) | ~np.isfinite(scores)] = -1
        if not colour:
            return scores
        # Check absolute colour as well as the shape of the centred pattern.
        rms = energy + np.square(self.norm[:, None]) - 2 * dot * self.norm[:, None]
        rms /= 3 * self.count[:, None]
        rms += np.square(sums / self.count[:, None, None] - self.mean[:, None]).mean(axis=2)
        return scores, np.sqrt(np.maximum(rms, 0))


def shortlist(search, gallery, size):
    """Rank the original 9x9 search grid in a batch. Recheck finalists in OpenCV."""
    if not hasattr(gallery, 'grids') or len(gallery) < 12:
        return gallery
    if not hasattr(gallery, '_sidebar_edges'):
        gallery._sidebar_edges = _MaskedPatterns([row[1] for row in gallery], [row[2] for row in gallery])
    patches = np.lib.stride_tricks.sliding_window_view(search, (size, size), axis=(0, 1))
    crops = patches.transpose(0, 1, 3, 4, 2).reshape(-1, size, size, 3)
    scores = gallery._sidebar_edges.scores(crops).max(axis=1)
    # Keep ties. A flat or unstable input must not turn into a single candidate.
    if not np.isfinite(scores).all() or not 0 < scores.max() <= 1.001:
        return gallery
    cutoff = np.partition(scores, -4)[-4] - .001
    return [gallery[i] for i in np.flatnonzero(scores >= cutoff)]


def recover_badged_icon(frame, gallery, left, top, size):
    """A bright surround can invert high-pass edges. Check the opaque interior separately."""
    if not hasattr(gallery, 'grids') or size not in (52, 66):
        return None
    if not hasattr(gallery, '_sidebar_colours'):
        gallery._sidebar_colours = _MaskedPatterns(gallery.grids, gallery.masks)
    index = gallery._sidebar_colours
    positions = [(x, y) for y in range(top - 2, top + 3) for x in range(left - 2, left + 3)]
    crops = [frame[y:y+size, x:x+size] for x, y in positions]
    grids = [_colour_grid(crop) for crop in crops]
    scores, errors = index.scores(grids, colour=True)
    peaks = scores.max(axis=1)
    best, second = np.argsort(-peaks)[:2]
    pose = scores[best].argmax()
    error = errors[best, pose]
    if (gallery.counts[best] < 32 or index.norm[best] < 16 * np.sqrt(3 * index.count[best])
            or not .94 <= peaks[best] <= 1.001 or peaks[best] - peaks[second] < .15
            or error > 30 or np.min(np.delete(errors, best, axis=0)) - error < 8):
        return None
    asset, template, mask = gallery[best]
    crop = crops[pose]
    if gallery.is_transition(crop, asset):
        return None
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8))
    inner[:size//3, -size//3:] = 0
    if inner.sum() < 64:
        return None
    score = cv2.matchTemplate(highpass(crop), template, cv2.TM_CCOEFF_NORMED, mask=inner)[0, 0]
    if .75 <= score <= 1:
        return asset, (*positions[pose], size, size)
    return None
