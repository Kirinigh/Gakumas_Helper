"""Per-formation memory coordinates. These hints never become plan entries or receipts."""

import logging
import sqlite3
from collections import defaultdict

from .memory_picker import COL_X, entry_key, content_key
from ..state.memory_slices import SLICES, slices_for_plan

logger = logging.getLogger(__name__)
NEWEST_FIRST = 'acquired_desc'


def _cell(entry):
    cell = entry.get('cell')
    if not isinstance(cell, (tuple, list)) or len(cell) != 2:
        return None
    row, col = cell
    if not isinstance(row, int) or not isinstance(col, int) or row < 0 or not 0 <= col < len(COL_X):
        return None
    return row * len(COL_X) + col


def _identity(entry):
    card = entry.get('card')
    if not isinstance(card, dict) or not card.get('card_id') or card.get('upgrade') is None:
        return None
    if entry.get('timing') in ('start', 'mid') and entry.get('abilities'):
        return card['card_id'], card['upgrade'], entry['timing']
    return None


class Positions:
    """Read only comparable views from the account already bound by the caller.

    The planner may intentionally choose an older whole list. A filtered view
    supplies search coordinates only, never replacement skills or abilities.
    """

    def __init__(self, inventory, store, style):
        self.anchors = defaultdict(dict)
        self.repeated = defaultdict(set)
        self.copies = defaultdict(list)
        entries = inventory.get('entries') or ()
        self.ordered = inventory.get('order') == NEWEST_FIRST
        if inventory.get('source') == 'slices' or inventory.get('slices'):
            for row in entries:
                if isinstance(row, dict) and row.get('slice') in SLICES:
                    self._index(row['slice'], row)
        elif self.ordered:
            for row in entries:
                if isinstance(row, dict):
                    self._index(None, row)
        elif store is not None:
            # Whole snapshots made before sort provenance was recorded cannot
            # calibrate a newly sorted list. Look for the same copy in a slice.
            try:
                coverage = store.slice_coverage()
                for group in slices_for_plan(style):
                    meta = coverage.get(group) or {}
                    if meta.get('complete') and meta.get('full_at'):
                        for row in store.slice_entries(group):
                            if isinstance(row, dict) and row.get('slice') == group:
                                self._index(group, row, link=True)
            except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
                logger.warning('读取分组位置失败，沿用原回忆定位：%s', exc)
                self.anchors.clear()
                self.repeated.clear()
                self.copies.clear()

    def _index(self, group, row, *, link=False):
        identity, pos = _identity(row), _cell(row)
        if identity is None or pos is None:
            return
        if link:
            self.copies[identity].append((group, pos, row))
        # Ignore the stat totals: other occupied slots change them. Repeated
        # detail keys, even a suspect duplicate, are not unique landmarks.
        key = content_key(row)
        index = self.anchors[group]
        if key in index:
            if index[key] is not None:
                self.repeated[group].add(index[key])
            self.repeated[group].add(pos)
            index[key] = None
            return
        index[key] = None if row.get('suspect') or row.get('refreshed') is False else pos

    def equivalent(self, core, target_key, matches):
        """Only translate the address of a uniquely identifiable copy."""
        candidates = self.copies.get(tuple(core or ()), ())
        hits = []
        for group, pos, row in candidates:
            # An already selected cell may not have triggered a panel change.
            # In that case only a full detail match can hint at its own location.
            key = entry_key(row)
            if key == target_key or (row.get('refreshed') is not False and matches(key)):
                hits.append((group, pos, row))
        if len(hits) == 1 and not hits[0][2].get('suspect'):
            return hits[0][:2]
        return None


class Displacement:
    """Estimate a shift in a single view, never from the amount scrolled."""

    def __init__(self, anchors):
        self.anchors = anchors
        self.offsets = {}
        self.unseen = 0

    def observe(self, index, entry):
        if not self.anchors or not _identity(entry) or entry.get('suspect') or entry.get('refreshed') is False:
            return
        key = content_key(entry)
        if key not in self.anchors:
            self.unseen += 1
        elif (pos := self.anchors[key]) is not None:
            self.offsets[index] = index - pos

    def estimate(self):
        deltas = set(self.offsets.values())
        return deltas.pop() if len(deltas) == 1 else None

    def nearest(self, pos, count=1):
        """Use only a local run of consistent neighbours across a deletion."""
        if len(self.offsets) < count:
            return None
        cached = [i - self.offsets[i] for i in sorted(self.offsets)]
        if any(left >= right for left, right in zip(cached, cached[1:])):
            return None
        distances = sorted((abs(i - delta - pos), delta) for i, delta in self.offsets.items())
        limit = distances[count - 1][0]
        local = {delta for distance, delta in distances if distance <= limit}
        return local.pop() if len(local) == 1 else None

    def probes(self, limit, extra_rows):
        """Use the normal neighbours first, then sample a possible prefix of new memories."""
        if not self.anchors:
            return
        width = len(COL_X)
        yield from range(1, width + 1)
        if self.offsets and self.estimate() is None:
            # The first row can straddle a deletion. Reuse the next ordinary
            # row to look for a pair on the target's side of the gap.
            yield from range(width + 1, 2 * width + 1)
        if self.offsets or self.unseen < width:
            return
        # All readable neighbours are absent from the old index. Sample
        # farther rows instead of opening every new memory. Use the existing
        # row-search radius for spare landmarks if the entire prefix is new.
        offset = width * 2
        while offset < limit:
            yield offset
            offset *= 2
        # Leave room for a second reference even when the group is smaller
        # than two pages and the first visible landmark is a duplicate.
        stride = 1 if len(self.anchors) < 4 * width else 2
        for row in range(0, extra_rows + 1, stride):
            yield limit + row * width
