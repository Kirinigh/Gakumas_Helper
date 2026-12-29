"""Synthetic exam-rail artwork tests. No client, screenshots or model files."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.production.vision import assets, status, memory_icons, prebuilt_card_art
from agent.production.vision.enchant_art import Sides

_FIRST = 'img_general_skillcard_act-2_003'
_OTHER = 'img_general_skillcard_men-2_003'


def _symbol(seed):
    pixels = np.random.default_rng(seed).integers(55, 215, (12, 12, 3), dtype=np.uint8)
    return cv2.resize(pixels, (96, 96), interpolation=cv2.INTER_CUBIC)


def _feat(img):
    return memory_icons._art_feat(img, 0)


def _index(pairs, enabled=None):
    names = [key for key, _ in pairs]
    return Sides.build(names if enabled is None else enabled,
                       (names, np.stack([pixels for _, pixels in pairs])))


def _frame(tile, half=26, dy=-3, *, dim=False):
    frame = np.full((1280, 720, 3), 176, np.uint8)
    y, x = status._slot_y(0) + dy, status.SLOT_X
    slot = frame[y-half:y+half, x-half:x+half]
    yy, xx = np.mgrid[-half:half, -half:half] + .5
    inside = np.abs(yy) + np.abs(xx) <= half - 2
    art = cv2.resize(tile, (2*half, 2*half), interpolation=cv2.INTER_AREA)
    if dim:
        art = cv2.convertScaleAbs(art, alpha=.82)
    slot[inside] = art[inside]
    cv2.circle(slot, (half+10, half+10), 9, (24, 38, 51), -1)
    return frame


@pytest.fixture
def fresh():
    status._card_index.cache_clear()
    yield
    status._card_index.cache_clear()


def test_colour_and_luminance_must_come_from_one_role_at_one_offset():
    tile = _symbol(23)
    correct = _feat(tile)
    wrong = correct.copy()
    wrong[:, 1:] = 16
    other = _feat(_symbol(9))
    primary, alternate = _FIRST + '-onea', _FIRST + '-twob'
    sides = _index([(primary, wrong), (alternate, correct), (_OTHER, other)])
    score, found = sides.match(lambda *_: tile, primary, .87)
    assert score > .95 and found == alternate
    # The best greyscale picture and a different role's palette cannot be spliced.
    spliced = correct.copy()
    spliced[:, 0] = 255 - spliced[:, 0]
    sides = _index([(primary, wrong), (alternate, spliced)])
    assert sides.match(lambda *_: tile, primary, .98) == (0., '')


def test_different_skills_with_identical_art_and_conflicting_strong_reads_stay_unresolved():
    tile = _symbol(24)
    tied = _index([(_FIRST, _feat(tile)), (_OTHER, _feat(tile))])
    assert tied.match(lambda *_: tile, _FIRST, .98) == (0., '')
    clear = _index([(_FIRST, _feat(tile)), (_OTHER, _feat(_symbol(3)))])
    assert clear.match(lambda *_: tile, _OTHER, .98) == (0., '')
    assert clear.match(lambda *_: np.full_like(tile, 170), _FIRST, .90) == (0., '')


def test_no_inactive_label_or_duplicated_full_colour_cache():
    tile = _symbol(25)
    sides = _index([(_FIRST, _feat(tile)), (_OTHER, _feat(_symbol(26)))], [_OTHER])
    assert sides.names == [_OTHER] and sides.pixels.dtype == np.uint8
    assert sides.pixels.shape == (1, 135, 3)
    assert not sides.match(lambda *_: tile, _OTHER, .72)[1]
    assert Sides.build([_OTHER], None) is None
    assert _index([(_FIRST, _feat(tile))], [_OTHER]) is None


@pytest.mark.parametrize('dim,half,dy', [(False, 25, 2), (True, 26, -3), (False, 28, 0)])
def test_same_frame_card_under_value_badge_reuses_memory_view(monkeypatch, fresh, dim, half, dy):
    tile = _symbol(501)
    other = _symbol(100)
    names = [_FIRST, _OTHER]
    monkeypatch.setattr(assets, 'card_art_dir', lambda: None)
    monkeypatch.setattr(prebuilt_card_art, 'gray', lambda key: (names, np.stack([
        prebuilt_card_art._feature(key, src) for src in (tile, other)])))
    monkeypatch.setattr(prebuilt_card_art, 'art', lambda: (names, np.stack([_feat(tile), _feat(other)])))
    frame = _frame(tile, half, dy, dim=dim)
    score, answer = status.match_enchant_card(frame, 0)
    assert answer == _FIRST and .95 <= score <= 1
    assert status._card_index.cache_info().misses == 1


def test_non_square_source_and_no_archive_fallback(monkeypatch, fresh, tmp_path):
    tile = _symbol(62)
    wide = cv2.copyMakeBorder(tile, 0, 0, 12, 12, cv2.BORDER_CONSTANT)
    (tmp_path / (_FIRST + '.png')).write_bytes(cv2.imencode('.png', wide)[1].tobytes())
    monkeypatch.setattr(assets, 'card_art_dir', lambda: tmp_path)
    assert status.match_enchant_card(_frame(tile), 0)[1] == _FIRST
    monkeypatch.setattr(assets, 'card_art_dir', lambda: None)
    monkeypatch.setattr(prebuilt_card_art, 'gray', lambda _: None)
    status._card_index.cache_clear()
    assert status.match_enchant_card(_frame(tile), 0) == (0., '')


def test_centre_only_gallery_cannot_override_a_status(monkeypatch, fresh):
    tile = _symbol(33)
    frame = _frame(tile)
    monkeypatch.setattr(assets, 'card_art_dir', lambda: None)
    monkeypatch.setattr(prebuilt_card_art, 'gray', lambda key: ([_FIRST], np.stack([
        prebuilt_card_art._feature(key, tile)])))
    monkeypatch.setattr(prebuilt_card_art, 'art', lambda: None)
    assert status.match_enchant_card(frame, 0)[1] == _FIRST
    assert status.match_enchant_card(frame, 0, strong_only=True) == (0., '')


@pytest.mark.parametrize('glyph,second,art,mapped,expected', [
    (.605, .588, .996, True, 'enchant'),
    (.605, .588, .94, True, 'status'),
    (.605, .588, .996, False, 'status'),
    (.605, .52, .996, True, 'status'),
    (.88, .87, .996, True, 'status'),
])
def test_only_a_resolved_illustration_can_displace_weak_ambiguous_glyphs(
        monkeypatch, glyph, second, art, mapped, expected):
    frame = np.full((1280, 720, 3), (240, 170, 35), np.uint8)
    monkeypatch.setattr(status, '_icon_index', lambda: ({}, {}))
    monkeypatch.setattr(status, 'match_status_icon', lambda _: [(glyph, 'a'), (second, 'b')])
    calls = []

    def match(*args, **kwargs):
        calls.append(kwargs)
        return art, _FIRST

    monkeypatch.setattr(status, 'match_enchant_card', match)
    card = SimpleNamespace(_id='owned', name='Example') if mapped else None
    monkeypatch.setattr(status, '_card_from_asset', lambda _: card)
    assert status._identify(frame, 0, False)['kind'] == expected
    assert calls == ([{'strong_only': True}] if glyph < .72 and glyph - second < .02 else [])
