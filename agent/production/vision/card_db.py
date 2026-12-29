"""Local art matching for deck cells, the shop and card offers.

Calibration and retrieval contract from matto49/hiro-gakumas-hero df0d2ae9
vision/card_db.py (AGPL-3.0-or-later) and GKH's packaged SIFT vectors.
The original KAA voting convention is from kotones-auto-assistant (GPL-3.0).
"""

from hashlib import blake2b
from pathlib import Path
from functools import cache
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from . import assets

NFEATURES = 500
NLIST, NPROBE = 1024, 16
IVF_MIN = 39 * NLIST
GOOD_MATCH_MAX_DIST = 20_000
MIN_VOTES = 3
MEMO_SIZE = 512
# Kept for the host's cache context. The bundled and supplemental galleries
# are combined in memory and never replace files in the resource directory.
CACHE = None


@dataclass(frozen=True)
class Hit:
    key: str
    votes: int
    distance: float


def _card_dir():
    return assets.source().game_data('skill_cards')


def descriptors(img):
    _, features = cv2.SIFT_create(nfeatures=NFEATURES).detectAndCompute(img, None)
    return features if features is not None else np.empty((0, 128), np.float32)


def _gallery():
    from .prebuilt_raw_cards import load_sift, raw_images

    raw = _card_dir()
    stock = load_sift(NFEATURES, raw)
    inputs = raw_images(raw, stock[0] if stock else ())
    additions = {name: rows for name, image in inputs if len(rows := descriptors(image))}
    if not additions:
        return stock
    if stock:
        # The verified loader emits contiguous descriptor ranges in name order.
        # Insert extras before training so a seeded sample has the same meaning
        # as it would have with the complete original PNG directory.
        names, owners, vectors = stock
        end = np.cumsum(np.bincount(owners, minlength=len(names)))
        for i, name in enumerate(names):
            additions[name] = vectors[end[i - 1] if i else 0:end[i]]
    names = tuple(sorted(additions, key=Path))
    rows = [additions[key] for key in names]
    owners = np.repeat(np.arange(len(names), dtype=np.int32), list(map(len, rows)))
    return names, owners, np.concatenate(rows)


@cache
def _db():
    import faiss

    gallery = _gallery()
    if not gallery:
        return (), np.empty(0, np.int32), None
    names, owners, vectors = gallery
    count, dimensions = vectors.shape
    flat = faiss.IndexFlatL2(dimensions)
    if count < IVF_MIN:
        index = flat
    else:
        index = faiss.IndexIVFFlat(flat, dimensions, NLIST)
        sample = np.random.default_rng(0).choice(count, size=min(count, 100 * NLIST), replace=False)
        index.train(vectors[sample])
        index.nprobe = NPROBE
    index.add(vectors)
    return names, owners, index


def _query(img):
    names, owners, index = _db()
    if index is None or not len(rows := descriptors(img)):
        return []
    distances, neighbors = index.search(rows, 1)
    # One vote per descriptor. Keep the first-seen order for exact ties.
    matches = defaultdict(list)
    for neighbor, distance in zip(neighbors.ravel(), distances.ravel(), strict=True):
        if neighbor >= 0 and distance <= GOOD_MATCH_MAX_DIST:
            matches[names[owners[neighbor]]].append(float(distance))
    hits = (Hit(name, len(values), min(values)) for name, values in matches.items())
    return sorted(hits, key=lambda hit: (-hit.votes, hit.distance))


_MEMO = {}


def query(img):
    """Rank individual illustrations. Never retain captured pixel data."""
    key = img.shape, blake2b(np.ascontiguousarray(img), digest_size=16).digest()
    if key not in _MEMO:
        hits = tuple(_query(img))
        if len(_MEMO) >= MEMO_SIZE:
            _MEMO.pop(next(iter(_MEMO)))
        _MEMO[key] = hits
    return list(_MEMO[key])


def match(img, *, min_votes=MIN_VOTES):
    from .deck import ranked_assets

    ranked = ranked_assets(query(img))
    return ranked[0][0] if ranked and ranked[0][1] >= min_votes else None
