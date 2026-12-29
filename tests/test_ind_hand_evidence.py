"""Compare alternate crops, identity votes, disabled brightness and the same offset."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.production.vision import hif, assets, status, card_art, memory_icons, prebuilt_card_art

_A = 'img_general_skillcard_act-1_001'
_B = 'img_general_skillcard_men-1_001'


def _art(seed):
    pixels = np.random.default_rng(seed).integers(35, 220, (16, 16, 3), dtype=np.uint8)
    return cv2.resize(pixels, (256, 256), interpolation=cv2.INTER_CUBIC)


def _crop(image):
    return cv2.resize(image, (168, 168), interpolation=cv2.INTER_AREA)[20:, 27:84]


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    names, images = [_A, _B], [_art(1), _art(2)]

    def source(key):
        return names, np.stack([prebuilt_card_art._feature(key, image) for image in images])

    def extra(folder):
        return tmp_path if folder == 'skill_card_views' else None

    monkeypatch.setattr(assets, 'card_art_dir', lambda: None)
    monkeypatch.setattr(assets, 'source', lambda: SimpleNamespace(game_data_extra=extra))
    monkeypatch.setattr(prebuilt_card_art, 'gray', source)
    monkeypatch.setattr(prebuilt_card_art, 'art', lambda: source('memory'))
    for module in (card_art._index, status._card_index):
        module.cache_clear()
    yield tmp_path, images
    for module in (card_art._index, status._card_index):
        module.cache_clear()


def test_an_alternate_pose_has_one_vote_and_cannot_enable_a_label(gallery):
    directory, (old, _) = gallery
    new = _art(50)
    for name in (_A, 'unknown'):
        (directory / (name + '.png')).write_bytes(cv2.imencode('.png', new)[1].tobytes())
    (directory / (_B + '.png')).write_bytes(cv2.imencode('.png', new[:128])[1].tobytes())
    assert set(prebuilt_card_art.other_views([_A, _B])) == {_A}
    for img in (new, old):
        hits = card_art.match_card_art(_crop(img), k=5)
        assert hits[0][0] == _A and hits[0][1] > .95
        assert [name for name, _ in hits] == [_A, _B]
        assert card_art.supported(_A, _crop(img))
        labels, _, sides = status._card_index()
        assert labels == [_A, _B] and sides.names.count(_A) == 2
        assert sides.match(lambda *_: img, _B, .4)[1] == _A
    assert memory_icons.card_key(hits[0][0]) == 'act-1_001'


@pytest.mark.parametrize('scale,offset', [(1., 0), (1/3, 0), (.46, 43)])
def test_hand_brightness_is_shared_by_all_channels(gallery, scale, offset):
    _, (tile, rival) = gallery
    frame = cv2.convertScaleAbs(_crop(tile), alpha=scale, beta=offset)
    assert card_art.supported(_A, frame)
    assert not card_art.supported(_A, _crop(rival))


def test_unambiguous_colour_conflict_keeps_the_original_name_reader_available(gallery, monkeypatch):
    _, (tile, _) = gallery
    frame = np.zeros((330, 320, 3), np.uint8)
    frame[72:220, 87:144] = _crop(tile)
    monkeypatch.setattr(card_art, 'match_card_art', lambda *a, **kw: [(_B, .98), (_A, .62)])
    result = hif._Art.measure(frame, (90, 80, 147, 228))
    assert result.card is None and result.uncertain and result.matches == [('', 0.)]


@pytest.mark.parametrize('challenger,expected', [(.94, _A), (.99, _B)])
def test_only_near_exact_displaced_art_can_replace_a_confident_anchor(monkeypatch, challenger, expected):
    seen = []
    frame = np.broadcast_to(np.arange(240, dtype=np.uint8)[:, None, None], (240, 180, 3))

    def match(crop, k):
        y = int(crop[0, 0, 0])
        return [(_B, challenger)] if y == 76 else [(_A, .76)]

    def supported(key, crop):
        seen.append((key, int(crop[0, 0, 0])))
        return True

    monkeypatch.setattr(card_art, 'supported', supported)
    monkeypatch.setattr(card_art, 'match_card_art', match)
    hits = hif._match_shifted(frame, 90, 80, 147, 228)
    assert hits[0][0] == expected
    assert seen == [(expected, 76 if expected == _B else 72)]
