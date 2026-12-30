"""Offline checks for the GKH card archives. No application data is needed."""

import json
from hashlib import sha256

import cv2
import numpy as np
import pytest

from agent.production.vision import assets, card_art
from agent.production.vision import prebuilt_card_art as art
from agent.production.vision import prebuilt_raw_cards as raw
from agent.production.defaults import assets as defaults

DATA = 'resources/game_data'
GRID = f'{DATA}/skill_card_indices/grid.npz'
SIFT = f'{DATA}/skill_card_indices/sift.npz'


def _record(root, relative, **fields):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **fields)
    manifest = root / 'runtime-manifest.json'
    record = json.loads(manifest.read_bytes())
    record['files'][relative] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(record), encoding='utf-8')


@pytest.fixture
def bank(tmp_path, monkeypatch):
    root = tmp_path / 'fixed'
    # The hand crop lazily imports UI templates. Keep their real root intact
    # when this synthetic archive fixture precedes a full HIF replay.
    for module in (defaults, art, raw):
        monkeypatch.setattr(module, 'resource', root.joinpath)
    monkeypatch.setattr(art, 'ROOT', root)
    (root / 'assets/pack/sprites').mkdir(parents=True)
    (root / 'assets/pack/sprites/stock').touch()
    pointer = root / art.MASTER
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(b'{}')
    record = {'files': {}, 'source_revisions': {'hiro': root.name, 'master': 'm'}}
    (root / 'runtime-manifest.json').write_text(json.dumps(record), encoding='utf-8')

    rng = np.random.default_rng(928)
    keys = dict(names=['a', 'b_mid-1', 'd'], rows=np.array([1, 0, 1], np.uint16), opencv=cv2.__version__)
    _record(root, art.FEATURES, **keys, hiro=root.name, master='m', master_pointer_sha256=sha256(pointer.read_bytes()).hexdigest(),
            hand=rng.integers(0, 256, (2, 2072), np.uint8), enchant=rng.integers(0, 256, (2, 576), np.uint8),
            memory=rng.integers(0, 256, (2, 576, 3), np.uint8))
    _record(root, art.RENDER, names=['a', 'd'], imgs=np.zeros((2, 48, 48, 3), np.uint8))
    _record(root, GRID, **keys, schema=1, image_version='one', gray=rng.integers(0, 256, (2, 36, 36), np.uint8))
    _record(root, SIFT, **keys, schema=1, image_version='one', nfeatures=500, offsets=np.array([0, 1, 3], np.uint32),
            vectors=np.repeat(np.uint8([[12], [30], [44]]), 128, axis=1))
    (root / DATA / 'images-version.txt').write_text('one\n', encoding='utf-8')
    source = defaults.PublicAssetSource()
    monkeypatch.setattr(assets, 'source', lambda: source)
    card_art._index.cache_clear()
    yield root
    card_art._index.cache_clear()


def test_dark_half_card_alias_and_memory_filter(bank):
    labels, hand = art._load('hand')
    assert labels == ['a', 'b_mid-1', 'd']
    assert art.installed() and art.render_archive() == bank / art.RENDER
    sample = hand[0].reshape(74, 28)
    dark = cv2.cvtColor(sample // 3, cv2.COLOR_GRAY2BGR)
    ranking = card_art.match_card_art(dark, k=2)
    assert {name for name, _ in ranking} == {'a', 'd'}
    # Two logical names must share exactly the same vector. BLAS can reduce
    # the last row of a matrix in a different order from the first.
    rows = card_art._index()[1]
    np.testing.assert_array_equal(rows[0], rows[2])
    expected = rows @ card_art._normalize(dark)
    assert ranking == [(labels[i], float(expected[i])) for i in np.argsort(-expected)[:2]]
    assert ranking[1][1] > .999
    assert art.gray('enchant')[1].shape == (3, 576)
    names, vectors = art.art()
    assert names == ['a', 'd'] and vectors.shape == (2, 576, 3)
    np.testing.assert_array_equal(vectors[0], vectors[1])
    assert not card_art._normalize(np.full((148, 57, 3), 30, np.uint8)).any()


def _png(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode('.png', pixels)[1].tobytes())


def test_explicit_art_supplement_is_sorted_and_cannot_replace_stock(bank):
    before = art.gray('hand')[1]
    extra = bank / 'resources/game_data_extra/skill_cards'
    image = np.random.default_rng(40).integers(0, 256, (301, 256, 3), np.uint8)
    for name in ('a', 'c', 'z_mid-1'):
        _png(extra / f'{name}.png', image)
    assert art.extra_paths() == [extra / 'c.png', extra / 'z_mid-1.png']
    names, rows = art.gray('hand')
    assert names == ['a', 'b_mid-1', 'c', 'd', 'z_mid-1']
    np.testing.assert_array_equal(rows[0], before[0])
    # Visible area at 168/256 scale is 86x225 pixels on the original.
    np.testing.assert_array_equal(rows[2], card_art._normalize(image[-225:, 42:128]))
    enchanted = art.gray('enchant')[1]
    assert enchanted.shape == (5, 576)
    np.testing.assert_array_equal(enchanted[2], art.gray_feature(image[86:214, 64:192], (24, 24)))
    assert art.art()[0] == ['a', 'c', 'd']
    assert raw.load_grid(36, extra)[0] == ['a', 'b_mid-1', 'd']
    assert raw.load_sift(500, bank / 'unrelated') is None


def test_illustration_only_sources_cannot_change_grid_or_replace_stock_and_shared_inputs(bank):
    shared = bank / 'resources/game_data_extra/skill_cards'
    artwork = shared.with_name('skill_card_art')
    image = np.random.default_rng(79).integers(0, 256, (256, 256, 3), np.uint8)
    _png(shared / 'c.png', image)
    for name in ('a', 'c', 'e'):
        _png(artwork / f'{name}.png', 255 - image)
    assert art.extra_paths() == [shared / 'c.png', artwork / 'e.png']
    for key in ('hand', 'enchant'):
        labels, _ = art.gray(key)
        assert labels == ['a', 'b_mid-1', 'c', 'd', 'e']
    assert art.art()[0] == ['a', 'c', 'd', 'e']
    assert [name for name, _ in raw.raw_images(shared, ['a', 'd'])] == ['c']
    assert raw.load_grid(36, shared)[0] == ['a', 'b_mid-1', 'd']
    assert raw.load_sift(500, shared)[0] == ('a', 'b_mid-1', 'd')


def test_replay_holds_affect_only_one_view_and_cannot_shadow_existing_rows(bank):
    extra = bank / 'resources/game_data_extra'
    image = np.random.default_rng(20).integers(0, 256, (256, 256, 3), np.uint8)
    for subdir, name in [('skill_card_art', 'common'), ('skill_card_art_no_render', 'raw'),
                         ('skill_card_art_no_cell', 'close'), ('skill_card_art_no_cell', 'a'),
                         ('skill_card_art_no_cell', 'common')]:
        _png(extra / subdir / (name + '.png'), image)
    assert [p.stem for p in art.extra_paths()] == ['close', 'common']
    for view in ('hand', 'enchant'):
        assert art.gray(view)[0] == ['a', 'b_mid-1', 'close', 'common', 'd', 'raw']
    labels, _ = art.colour_views()
    assert labels == ['a', 'close', 'common', 'd', 'raw']
    assert art.cell_labels(labels) == ['a', 'common', 'd', 'raw']
    assert raw.load_grid(36)[0] == ['a', 'b_mid-1', 'd']
    assert raw.load_sift(500)[0] == ('a', 'b_mid-1', 'd')


def test_stock_source_and_custom_sources_stay_separate(bank):
    _png(bank / 'assets/pack/cards/my.png', np.full((256, 256, 3), 20, np.uint8))
    assert art._load('hand') is None
    assert art.render_archive() is None
    assert card_art._index()[0] == ['my']
    original = bank / DATA / 'skill_cards'
    assert raw.stock_skill_names(original) == {'a.png', 'b_mid-1.png', 'd.png'}
    _png(original / 'other.png', np.zeros((32, 32, 3), np.uint8))
    assert raw.load_grid(36, original) is None and raw.load_sift(500) is None


@pytest.mark.parametrize('file', [art.FEATURES, art.MASTER])
def test_wrong_art_or_master_never_reads_an_unbound_bank(bank, file):
    (bank / file).write_bytes(b'changed')
    assert art.installed()
    assert art.render_archive() is None
    assert card_art.match_card_art(np.zeros((148, 57), np.uint8)) == [('', 0.0)]


def test_grid_and_sift_expand_the_same_aliases_in_order(bank):
    grid_labels, rows = raw.load_grid(36)
    keys, owners, vectors = raw.load_sift(500)
    assert keys == tuple(grid_labels) == ('a', 'b_mid-1', 'd')
    assert rows.dtype == np.float32 and rows.shape == (3, 1296)
    np.testing.assert_array_equal(rows[0], rows[2])
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-6)
    assert owners.dtype == np.int32 and vectors.dtype == np.float32
    np.testing.assert_array_equal(owners, [0, 0, 1, 2, 2])
    np.testing.assert_array_equal(vectors, np.repeat([[30], [44], [12], [30], [44]], 128, axis=1))


@pytest.mark.parametrize(('file', 'key', 'value'), [
    (SIFT, 'offsets', np.uint32([0, 3, 3])),
    (SIFT, 'nfeatures', 499),
    (GRID, 'image_version', 'wrong'),
    (GRID, 'rows', np.uint16([0, 2, 0])),
    (GRID, 'opencv', 'mismatch'),
    (GRID, 'names', ['a', 'b', 'a']),
])
def test_bound_but_incompatible_indexes_are_rejected(bank, file, key, value):
    with np.load(bank / file, allow_pickle=False) as source:
        fields = dict(source)
    _record(bank, file, **{**fields, key: value})
    with pytest.raises(ValueError):
        raw.load_grid(36) if file == GRID else raw.load_sift(500)
