"""Check support inventory re-observation through the fixed Hiro list reader."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.route import inventory_supports, cultivation_formation


def _card(identity, col, row_y=600, level=40, score=.92, *, partial=False, breaks=4):
    return dict(support_card_id=identity, name=identity, attr='Da', level=level, breaks=breaks,
                partial=partial, col=col, row_y=row_y, score=score, margin=.12)


def _page(*cards):
    return dict(page=1, pages=2, controls={'cancel': [220, 1157]}, cards=cards)


def _run(monkeypatch, frames):
    from agent.production.vision import support_screens

    captures, swipes, clicks = [], [], []
    reads = {}

    def read(device_frame):
        assert device_frame == len(swipes)
        samples = frames[min(device_frame, len(frames) - 1)]
        sample = reads.get(device_frame, 0)
        reads[device_frame] = sample + 1
        captures.append(device_frame)
        return samples[min(sample, len(samples) - 1)]

    monkeypatch.setattr(support_screens, 'read_support_list', read)
    device = SimpleNamespace(shoot=lambda: len(swipes), click=lambda *args: clicks.append(args),
                             sleep=lambda _: None, swipe=lambda *args, **kw: swipes.append(args))
    return cultivation_formation.scan_support_inventory(device), captures, swipes, clicks


def test_unread_cell_can_be_rechecked_in_place_then_used_for_complete_cache(monkeypatch):
    unknown = _page(_card('a', 0), _card('b', 1), _card(None, 2, score=.61))
    fresh = _page(_card('a', 0, 602), _card('b', 1, 601), _card('c', 2, 603))
    inventory, captures, swipes, clicks = _run(monkeypatch, [[unknown, unknown, unknown, fresh], [fresh]])

    assert inventory['unknown'] == [] and list(inventory['cards']) == ['a', 'b', 'c']
    assert inventory['complete'] and cultivation_formation._usable_support_cache(inventory)
    assert len(captures) == 6 and len(swipes) == 2 and clicks == [(220, 1157)]
    assert inventory['scan_diagnostics'] == {
        'stop': 'end_observed', 'screens': 3, 'rereads': 1, 'recovered': 1,
        'duplicate_observations': 6, 'issues': [],
    }


@pytest.mark.parametrize('failure', ['one-anchor', 'moved', 'duplicate', 'changed-level'])
def test_weak_or_conflicting_position_evidence_never_resolves_unknown_card(monkeypatch, failure):
    unknown = _page(_card('a', 0), _card('b', 1), _card(None, 2, score=.61))
    fresh = {
        'one-anchor': _page(_card('a', 0), _card(None, 1), _card('c', 2)),
        'moved': _page(_card('a', 0, 610), _card('b', 1, 610), _card('c', 2, 610)),
        'duplicate': _page(_card('a', 0), _card('b', 1), _card('a', 2)),
        'changed-level': _page(_card('a', 0, level=41), _card('b', 1), _card('c', 2)),
    }[failure]
    inventory, _, swipes, _ = _run(monkeypatch, [[unknown, unknown, unknown, fresh], [unknown]])

    assert len(swipes) == 2 and inventory['scan_finished'] and not inventory['complete']
    assert cultivation_formation._usable_support_cache(inventory)  # Only the two known cards, never the unresolved cell.
    assert list(inventory['cards']) == ['a', 'b']
    diagnostic = inventory['scan_diagnostics']
    assert diagnostic['recovered'] == 0 and diagnostic['rereads'] == 3
    assert all(row['reason'] == 'identity' and row['col'] == 2 and row['row_y'] == 600 and row['score'] == .61
               for row in diagnostic['issues'])


def test_scroll_overlap_and_unsafe_data_are_reported_separately(monkeypatch):
    page = _page(_card('a', 0), _card('a', 1), _card('b', 2, level=None), _card('c', 0, 700, level=40))
    fresh = _page(_card('a', 0), _card('b', 2, level=None), _card('c', 0, 700, level=41))
    inventory, _, _, _ = _run(monkeypatch, [[page], [fresh]])

    assert inventory['scan_finished'] and not inventory['complete']
    assert list(inventory['cards']) == ['a'] and inventory['unread_levels'] == 2
    diagnostic = inventory['scan_diagnostics']
    assert diagnostic['duplicate_observations'] == 7
    assert {row['reason'] for row in diagnostic['issues']} == {'duplicate_id_on_screen', 'level', 'conflicting_level'}
    conflict, = (row for row in diagnostic['issues'] if row['reason'] == 'conflicting_level')
    assert {row['level'] for row in conflict['observations']} == {40, 41}


def test_plain_inventory_has_no_extra_capture_and_blank_frames_cannot_prove_end(monkeypatch):
    page = _page(_card('a', 0), _card('b', 1), _card('c', 2))
    inventory, captures, _, _ = _run(monkeypatch, [[page]])
    assert len(captures) == 5 and inventory['complete']
    assert inventory['scan_diagnostics']['rereads'] == 0

    inventory, _, _, clicks = _run(monkeypatch, [[_page()]])
    assert clicks == [(220, 1157)]
    assert not inventory['complete'] and not inventory['scan_finished']
    assert inventory['scan_diagnostics']['stop'] == 'end_unverified'


@pytest.mark.parametrize('same_view', [True, False])
def test_breaks_from_an_unread_level_do_not_block_or_override_a_supported_read(monkeypatch, same_view):
    old = _page(_card('a', 0), _card('b', 1), _card('c', 2, 945, level=None, breaks=4))
    fresh = _page(_card('a', 0), _card('b', 1),
                  _card('c', 2, 945 if same_view else 672, level=10, breaks=0))
    frames = [[old, old, old, fresh], [fresh]] if same_view else [[old], [fresh]]
    inventory, _, _, _ = _run(monkeypatch, frames)

    assert inventory['complete']
    assert inventory['cards']['c']['level'] == 10
    assert inventory['cards']['c']['breaks'] == 0
    assert 'limit_rank' not in inventory['cards']['c']


def test_conflicting_breaks_cannot_write_a_complete_support_cache(monkeypatch):
    old = _page(_card('a', 0), _card('c', 1, 945, level=10, breaks=4))
    fresh = _page(_card('a', 0), _card('c', 1, 672, level=10, breaks=0))
    inventory, _, _, _ = _run(monkeypatch, [[old], [fresh]])

    assert inventory['scan_finished'] and not inventory['complete']
    assert inventory['cards']['c']['level'] == 10
    assert inventory['cards']['c']['breaks'] is None
    issue, = inventory['scan_diagnostics']['issues']
    assert issue['reason'] == 'conflicting_breaks'


def _overlap_pages(old, fresh, *, anchors=((0, 950), (1, 950)), shift=273):
    return (_page(old, *(_card(f'anchor-{i}', col, y) for i, (col, y) in enumerate(anchors))),
            _page(fresh, *(_card(f'anchor-{i}', col, y - shift) for i, (col, y) in enumerate(anchors))))


def test_adjacent_viewport_supplies_a_visible_level_without_extra_input_or_old_breakthrough(monkeypatch):
    old = _card('a', 0, 812, level=None, breaks=4)
    fresh = dict(_card(None, 0, 539, level=10, partial=True, breaks=4), attr_icon='Da')
    before, after = _overlap_pages(old, fresh)
    inventory, captures, swipes, clicks = _run(monkeypatch, [[before], [after]])

    assert inventory['complete'] and inventory['scan_diagnostics']['adjacent_recovered'] == 1
    assert inventory['cards']['a']['level'] == 10 and inventory['cards']['a']['breaks'] is None
    assert 'limit_rank' not in inventory['cards']['a']
    assert old['level'] is None and fresh['support_card_id'] is None
    assert len(captures) == 6 and len(swipes) == 2 and clicks == [(220, 1157)]


def test_adjacent_viewport_recovers_identity_from_the_same_full_grid_cell(monkeypatch):
    from agent.production.vision import support_screens

    old = dict(_card(None, 2, 945, level=10, score=.522), rect=(476, 945, 211, 118))
    fresh = _card('a', 2, 672, level=10)
    before, after = _overlap_pages(old, fresh)
    confirmation = dict(after, cards=[dict(card) for card in after['cards']])
    inventory, captures, swipes, clicks = _run(monkeypatch, [[before], [after], [confirmation]])

    assert inventory['complete'] and inventory['scan_diagnostics']['adjacent_recovered'] == 1
    assert inventory['cards']['a']['level'] == 10 and inventory['unknown'] == []
    assert len(captures) == 7 and len(swipes) == 3 and clicks == [(220, 1157)]
    repaired, _, _ = inventory_supports._merge_adjacent_support_viewports(
        [before, after, confirmation], support_screens, .70)
    assert repaired[0]['cards'][0]['row_y'] == 945
    assert repaired[0]['cards'][0]['rect'] == old['rect']
    assert repaired[0]['cards'][0]['score'] == .522


def test_adjacent_viewport_accepts_no_single_donor_for_missing_identity(monkeypatch):
    old = _card(None, 2, 945, level=10, score=.522)
    fresh = dict(_card('a', 2, 672, level=10, score=.701), margin=.001)
    before, after = _overlap_pages(old, fresh)
    terminal = dict(after, cards=[dict(card) for card in after['cards'][1:]])
    inventory, _, _, _ = _run(monkeypatch, [[before], [after], [terminal]])

    assert inventory['scan_finished'] and not inventory['complete']
    assert 'adjacent_recovered' not in inventory['scan_diagnostics']
    assert inventory['scan_diagnostics']['issues'][0]['reason'] == 'identity'


def test_adjacent_verified_level_is_usable_but_a_moving_tail_cannot_complete_cache(monkeypatch):
    old = _card('a', 0, 812, level=None)
    fresh = dict(_card(None, 0, 539, level=10, partial=True), attr_icon='Da')
    before, after = _overlap_pages(old, fresh)
    moving = dict(after, cards=[dict(card, row_y=card['row_y'] - 20) for card in after['cards']])
    inventory, captures, swipes, clicks = _run(monkeypatch, [[before], [after], [moving]])

    assert inventory['scan_finished'] and not inventory['complete']
    assert inventory['cards']['a']['level'] == 10
    assert inventory['scan_diagnostics']['issues'] == [{'reason': 'adjacent_tail_unverified'}]
    assert len(captures) == 6 and len(swipes) == 2 and clicks == [(220, 1157)]


def test_adjacent_partial_level_without_rank_does_not_conflict_with_a_full_rank():
    from agent.production.vision import support_screens

    known = _card('a', 0, 730, level=37, breaks=2)
    unread = _card('a', 0, 630, level=None)
    partial = dict(_card(None, 0, 530, level=37, partial=True), attr_icon='Da')
    before, middle = _overlap_pages(known, unread, anchors=((1, 850), (2, 850)), shift=100)
    _, after = _overlap_pages(unread, partial, anchors=((1, 750), (2, 750)), shift=100)
    repaired, _, _ = inventory_supports._merge_adjacent_support_viewports(
        [before, middle, after], support_screens, .70)
    assert repaired[1]['cards'][0]['level'] == 37 and repaired[1]['cards'][0]['breaks'] == 2


@pytest.mark.parametrize('failure', ['one-anchor', 'wrong-column', 'wrong-shift', 'duplicate-grid-cell',
                                     'conflicting-level', 'conflicting-attribute', 'hidden-numeric-roi',
                                     'no-confirmed-owner'])
def test_adjacent_viewport_rejects_ambiguous_or_unsupported_reads(failure):
    from agent.production.vision import support_screens

    old = _card('a', 0, 812, level=None)
    fresh = dict(_card(None, 0, 539, level=10, partial=True), attr_icon='Da')
    if failure == 'conflicting-level':
        old = dict(old, level=11)
    if failure == 'conflicting-attribute':
        fresh = dict(fresh, attr='Vo', attr_icon='Vo')
    if failure == 'hidden-numeric-roi':
        old, fresh = dict(old, row_y=748), dict(fresh, row_y=475)
    if failure == 'no-confirmed-owner':
        old = dict(old, support_card_id=None, score=.522)
    before, after = _overlap_pages(old, fresh)
    if failure == 'one-anchor':
        after = dict(after, cards=after['cards'][:-1])
    if failure in ('wrong-column', 'wrong-shift'):
        *rest, anchor = after['cards']
        moved = dict(anchor, col=2) if failure == 'wrong-column' else dict(anchor, row_y=685)
        after = dict(after, cards=[*rest, moved])
    if failure == 'duplicate-grid-cell':
        after = dict(after, cards=[*after['cards'], dict(fresh, row_y=541)])
    pages = [before, after]
    repaired, recovered, _ = inventory_supports._merge_adjacent_support_viewports(
        pages, support_screens, .70)
    assert recovered == 0 and repaired is pages


def test_adjacent_reports_the_a29_unread_breakthrough_pair_without_inventing_a_level(monkeypatch):
    before, after = _overlap_pages(_card('s_card-2-0005', 2, 945, level=None, breaks=4),
                                  _card('s_card-2-0005', 2, 672, level=None, breaks=0))
    inventory, captures, swipes, clicks = _run(monkeypatch, [[before], [after]])

    assert inventory['scan_finished'] and not inventory['complete']
    assert 'adjacent_recovered' not in inventory['scan_diagnostics']
    issue, = inventory['scan_diagnostics']['issues']
    assert issue['reason'] == 'level'
    assert [(row['row_y'], row['level'], row['breaks']) for row in issue['observations']][:2] == [
        (945, None, 4), (672, None, 0),
    ]
    assert len(captures) == 8 and len(swipes) == 2 and clicks == [(220, 1157)]


@pytest.mark.parametrize(('font', 'white_ocr', 'expected'), [(7, 7, 7), (7, None, None),
                                                           (7, 8, None), (10, 10, 10)])
def test_support_scan_supplies_one_independent_glyph_vote(monkeypatch, font, white_ocr, expected):
    from agent.production.vision import ocr, digits
    from agent.production.vision import support_screens as screens

    old = digits.read_dddd
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    font_boxes = []
    widget_reads = []

    def read_font(_image, box):
        font_boxes.append(box[2])
        return font

    read_tile = screens.read_tile

    def read(_):
        widget_reads.append(screens.read_tile(image, 0, 0)['level'])
        return _page(_card('a', 0))

    monkeypatch.setattr(screens, 'find_spec', lambda _: None)
    monkeypatch.setattr(digits, '_dddd', lambda: None)
    monkeypatch.setattr(digits, 'read_int', read_font)
    monkeypatch.setattr(ocr, 'ocr_digits', lambda *_args, **_kw: white_ocr)
    monkeypatch.setattr(ocr, 'ocr', lambda *_args, **_kw: ())
    monkeypatch.setattr(screens, '_match', lambda *_: (0., 0., None, (0, 0)))
    monkeypatch.setattr(screens, 'read_support_list', read)
    device = SimpleNamespace(shoot=lambda: None, click=lambda *_: None,
                             sleep=lambda _: None, swipe=lambda *_, **__: None)
    assert cultivation_formation.scan_support_inventory(device)['complete']
    assert widget_reads and set(widget_reads) == {expected}
    wide = screens.LEVEL_BOX[2]
    assert font_boxes == [wide, screens.LEVEL_X2_ONE_DIGIT if font < 10 else wide] * len(widget_reads)
    assert digits.read_dddd is old
    assert screens.read_tile is read_tile
