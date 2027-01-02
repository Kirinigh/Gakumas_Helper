"""Offline checks for the three support views and their shared identity index."""
import json

import cv2
import numpy as np
import pytest

from agent.route import hif_rental as rental
from agent.production.vision import support, support_bank
from agent.route.qualifier_support import SupportGallery, _normalize_feature
from agent.production.vision.support_screens import BADGE_BLANK

A = 'img_general_csprt-2-0042_thumb-landscape'
B = 'img_general_csprt-3-0061_thumb-landscape'


def _bank(folder):
    metadata = {B: dict(id='s_card-3-0061', name='second', type='SupportCardType_Dance'),
                A: dict(id='s_card-2-0042', name='first', type='SupportCardType_Vocal')}
    bank = dict(keys=[A, B], badge_blank=BADGE_BLANK, opencv=cv2.__version__)
    rng = np.random.default_rng(89)
    for name in support_bank.VIEWS:
        bank[name] = rng.integers(0, 256, (2, 20, 64), np.uint8)
    (folder / 'index.json').write_text(json.dumps(metadata), encoding='utf8')
    np.savez(folder / 'support_features.npz', **bank)
    return metadata, bank


@pytest.fixture
def shelf(monkeypatch, tmp_path):
    metadata, bank = _bank(tmp_path)
    monkeypatch.setattr(support.assets, 'support_dir', lambda: tmp_path)
    monkeypatch.setattr(rental, 'require_resource', lambda *_: tmp_path / 'index.json')
    support._library.cache_clear()
    yield tmp_path, metadata, bank
    support._library.cache_clear()


def test_one_compact_read_across_support_paths_preserves_order_and_projection(shelf, monkeypatch):
    path, metadata, bank = shelf
    calls = []
    load = np.load

    def read(filename, **kw):
        calls.append(filename)
        return load(filename, **kw)

    monkeypatch.setattr(np, 'load', read)
    pool = rental._artwork()
    raw = support._library()
    mask = support._library(BADGE_BLANK)
    qualifier = SupportGallery(path)
    assert calls == [path / 'support_features.npz']
    assert raw[0] == mask[0] == [A, B]
    assert raw[2] is mask[2]
    assert pool == {row['id']: row for row in metadata.values()}
    assert [v['name'] for v in qualifier.cards] == ['second', 'first']
    np.testing.assert_array_equal(raw[1][0], support._normalize(bank['hiro'][0]))
    np.testing.assert_array_equal(mask[1][0], support._normalize(bank['masked'][0]))
    np.testing.assert_array_equal(qualifier.matrix[0], _normalize_feature(bank['qualifier'][1]))


def test_replacing_same_name_metadata_and_features_reloads_both_views(shelf):
    path, metadata, bank = shelf
    previous = support._library()
    old = SupportGallery(path)
    metadata[B]['name'] = 'updated support'
    (path / 'index.json').write_text(json.dumps(metadata), encoding='utf8')
    assert rental._artwork()['s_card-3-0061']['name'] == 'updated support'
    assert support._library()[2][B]['name'] == 'updated support'
    for view in support_bank.VIEWS:
        bank[view] = 255 - bank[view]
    np.savez_compressed(path / 'support_features.npz', **bank)
    new = support._library()
    assert not np.array_equal(new[1], previous[1])
    assert not np.array_equal(SupportGallery(path).matrix, old.matrix)
    assert previous[2][B]['name'] == 'second'


@pytest.mark.parametrize('fault', ['id_mixup', 'duplicate_key', 'duplicate_index'])
def test_misbound_identity_cannot_supply_a_rental_or_qualifier(shelf, fault):
    path, metadata, bank = shelf
    if fault == 'duplicate_key':
        np.savez(path / 'support_features.npz', **dict(bank, keys=[A, A]))
    else:
        if fault == 'duplicate_index':
            value = '{"alias": {}, "alias": {}}'
        else:
            metadata[A], metadata[B] = metadata[B], metadata[A]
            value = json.dumps(metadata)
        (path / 'index.json').write_text(value, encoding='utf8')
    with pytest.raises(ValueError, match='[Ss]upport'):
        rental._artwork()
    with pytest.raises(ValueError, match='[Ss]upport'):
        SupportGallery(path)
    with pytest.raises(ValueError, match='[Ss]upport'):
        support._library()


def test_unavailable_secondary_view_is_never_filled_from_another(shelf):
    path, _, bank = shelf
    del bank['qualifier']
    np.savez(path / 'support_features.npz', **bank)
    assert support._library()[0] == [A, B]
    with pytest.raises(ValueError, match='qualifier'):
        SupportGallery(path)


def _tile_gallery(path):
    rng = np.random.default_rng(137)
    stems = [f'img_general_csprt-3-{n:04d}_thumb-landscape' for n in range(215)]
    catalog = {stem: dict(id=f's_card-3-{i:04d}', name=f'card-{i}', type='SupportCardType_Visual')
               for i, stem in enumerate(stems)}
    views = rng.integers(35, 213, size=(len(stems), 20, 64), dtype=np.uint8)
    (path / 'index.json').write_text(json.dumps(catalog), encoding='utf8')
    np.savez(path / 'support_features.npz', keys=stems, hiro=views, qualifier=views, opencv=cv2.__version__)
    scene = np.full((1280, 720, 3), 140, np.uint8)
    scene[714:772, 255:466] = cv2.resize(views[37], (211, 58))[:, :, None]
    return scene, SupportGallery(path)


def test_qualifier_uses_its_own_occluded_art_without_guessing_from_the_requested_card(tmp_path):
    frame, reader = _tile_gallery(tmp_path)
    frame[714:729, 255:466] = 245
    frame[714:772, 255:282] = 245
    other = np.zeros_like(frame)
    assert reader.identify(other, 254, 713) is None
    observed = reader.identify(frame, 254, 713)
    assert observed['id'] == 's_card-3-0037' and observed['score'] >= .87
    assert observed['attribute'] == 'Vi'
    # A different skill type is independently visible at the actual tile.
    frame[790:817, 431:463] = (245, 110, 32)
    assert reader.identify(frame, 254, 713) is None


def test_different_cards_with_the_same_visible_illustration_are_not_one_identity(shelf):
    path, _, bank = shelf
    bank['qualifier'][1] = bank['qualifier'][0]
    np.savez(path / 'support_features.npz', **bank)
    frame = np.full((1280, 720, 3), 128, np.uint8)
    frame[715:773, 29:240] = cv2.resize(bank['qualifier'][0], (211, 58))[:, :, None]
    assert SupportGallery(path).identify(frame, 29, 715) is None


def test_close_qualifier_can_only_confirm_its_first_candidate(tmp_path, monkeypatch):
    from agent.route import hif_rental_art

    frame, gallery = _tile_gallery(tmp_path)
    # At the native scale, a similar full view needs a second look.
    other = gallery.matrix[73].copy()
    gallery.matrix[73] = gallery.matrix[37] * .98 + other * .02
    seen = []

    def evidence(_, __, ___, bank, *, rental):
        seen.append(bank is gallery._gallery)
        row = gallery.cards[73 if len(seen) == 1 else 37]
        return row, (255, 714, 211, 118), .98, .35, 'Vi', None

    monkeypatch.setattr(hif_rental_art, 'visible_art', evidence)
    assert gallery.identify(frame, 255, 714) is None
    assert gallery.identify(frame, 255, 714)['id'] == gallery.cards[37]['id']
    assert seen == [True, True]


def test_a_shared_background_cannot_supply_a_different_portrait():
    rng = np.random.default_rng(1229)
    background = cv2.resize(rng.uniform(0, 160, size=(3, 8)).astype(np.float32), (64, 20))
    reference = background + rng.normal(0, 16, size=(20, 64))
    other = background + rng.normal(0, 16, size=(20, 64))
    truth = support._normalize(reference)
    probe = support._normalize(other)
    assert support.MIN_SCORE < float(probe @ truth) < support_bank.ART_MIN
    assert not support_bank.confirms_tile(truth, [probe], 0)
    assert support_bank.confirms_tile(truth, [probe, truth], 0)


def test_loose_pinned_rental_does_not_issue_an_index_entry_without_art(tmp_path, monkeypatch):
    metadata = {A: dict(id='s_card-2-0042', name=A, type='SupportCardType_Visual'),
                B: dict(id='s_card-3-0061', name=B, type='SupportCardType_Dance')}
    (tmp_path / 'index.json').write_text(json.dumps(metadata), encoding='utf8')
    art = np.random.default_rng(42).integers(0, 255, (128, 256, 3), np.uint8)
    assert cv2.imwrite(str(tmp_path / f'{A}.png'), art)
    monkeypatch.setattr(rental, 'require_resource', lambda *_: tmp_path / 'index.json')
    assert rental._artwork() == {'s_card-2-0042': metadata[A]}
