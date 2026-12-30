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


def _colour_search(frame, gallery, left, top, size, radius):
    if not hasattr(gallery, '_sidebar_colours'):
        gallery._sidebar_colours = _MaskedPatterns(gallery.grids, gallery.masks)
    index = gallery._sidebar_colours
    positions = [(x, y) for y in range(top - radius, top + radius + 1)
                 for x in range(left - radius, left + radius + 1)]
    crops = [frame[y:y+size, x:x+size] for x, y in positions]
    grids = [_colour_grid(crop) for crop in crops]
    scores, errors = index.scores(grids, colour=True)
    return index, positions, crops, scores, errors


def conflicts_with_art(frame, gallery, left, top, asset, box):
    """An isolated edge can survive scaling while the full icon has a different palette."""
    x, y, size, _ = box
    if not hasattr(gallery, 'grids') or size not in (52, 66):
        return False
    row = gallery.by_asset[asset]
    grid = _colour_grid(frame[y:y+size, x:x+size])
    delta = (grid - gallery.grids[row])[gallery.masks[row]]
    # Skip the search when the observed colours are within the existing
    # sidebar tolerance. A small lead for a different tint is inconclusive.
    if np.square(delta).sum() <= delta.size * 30 ** 2:
        return False
    _, _, _, scores, errors = _colour_search(frame, gallery, left, top, size, 4)
    best, pose = np.unravel_index(scores.argmax(), scores.shape)
    error = errors[best, pose]
    # Require the same rival and pose for texture and colour. This can
    # discard an edge match, never assign a different icon or its grade.
    return (best != row and gallery.counts[best] >= 32 and .94 <= scores[best, pose] <= 1.001
            and errors[row].min() > 30 and error <= 16 and np.min(np.delete(errors, best, axis=0)) - error >= 8)


def recover_badged_icon(frame, gallery, left, top, size):
    """A bright surround can invert high-pass edges. Check the opaque interior separately."""
    if not hasattr(gallery, 'grids') or size not in (52, 66):
        return None
    index, positions, crops, scores, errors = _colour_search(frame, gallery, left, top, size, 2)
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


def _linear_light(colours):
    # Linearize the 8-bit sRGB grid before comparing ink against bright scenery.
    x = colours / 255
    return 255 * np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def confirms_thin_art(crop, gallery, asset, rival):
    """Verify an existing close edge winner using both the outline and the full colour library."""
    i = gallery.by_asset[asset]
    # Ordinary colour matching already handles masks with at least 32 cells.
    if not 24 <= gallery.counts[i] < 32 or len(gallery.siblings[asset]) != 1:
        return False
    # Reject a competing outline at the independently anchored position,
    # both with the original search mask and with the counter hidden.
    mask = gallery[i][2].astype(np.float32)
    keep = np.ones_like(mask, bool)
    side = len(mask) // 3
    keep[:side, -side:] = False
    _, template, rival_mask = gallery[gallery.by_asset[rival]]
    edges = highpass(crop)
    for rival_area, limit in ((rival_mask, .10), (rival_mask * keep, .15)):
        aligned = cv2.matchTemplate(edges, template, cv2.TM_CCOEFF_NORMED, mask=rival_area)[0, 0]
        if not -1 <= aligned < limit:
            return False
    outside = keep & (cv2.dilate(mask, np.ones((11, 11), np.uint8)) == 0)
    if outside.sum() < 256 or mask[keep].sum() < 256:
        return False
    # A clipped stage light leaves a saturated channel outside the stroke.
    # A second silhouette in that space breaks this even during a light fade.
    background = crop[outside]
    if (background == 255).mean(axis=0).max() < .90:
        return False
    # Thin shapes need their negative space, not just a small patch of similar ink.
    distance = np.linalg.norm(crop[keep] - np.median(background, axis=0), axis=1)
    outline = cv2.GaussianBlur(mask, (0, 0), 1.5)[keep]
    distance -= distance.mean()
    outline -= outline.mean()
    fit = distance @ outline / max(1., np.linalg.norm(distance) * np.linalg.norm(outline))
    if fit < .80:
        return False

    if not hasattr(gallery, '_sidebar_light'):
        gallery._sidebar_light = _MaskedPatterns(_linear_light(gallery.grids), gallery.masks)
    index = gallery._sidebar_light
    sample = _linear_light(_colour_grid(crop))
    # Centred correlation alone can accept a faded icon or a second overlay.
    # Require an opaque, high-contrast interior at the original position.
    if index.norm[i] < 32 * np.sqrt(3 * index.count[i]):
        return False
    gain = (index.patterns[i] @ sample.ravel()) / index.norm[i]
    if not .96 <= gain <= 1.04:
        return False
    scores, errors = index.scores([sample], colour=True)
    return (.98 <= scores[i, 0] <= 1.001 and scores[i, 0] - np.max(np.delete(scores, i)) >= .20
            and errors[i, 0] <= 16 and np.min(np.delete(errors, i)) - errors[i, 0] >= 12
            and gallery.supports_bound_icon(crop, asset))
