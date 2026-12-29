"""Card gallery changes at a cultivation boundary. No active device or trained index."""

from types import SimpleNamespace
from functools import cache

import cv2
import numpy as np
import pytest

from agent.production import vision
from agent.production.vision import deck, assets, card_db, card_art, memory_icons
from agent.route.hiro_cultivation import _hiro_memory_indexes
from agent.production.defaults.assets import PublicAssetSource


@pytest.mark.parametrize('exam_cells', (False, True))
def test_segment_refreshes_art_once_and_releases_even_on_error(monkeypatch, exam_cells):
    # The small-cell reader is only present in releases with the exam supplement.
    monkeypatch.setattr(vision, 'status', SimpleNamespace(), raising=False)
    readers = [(memory_icons, '_art_index'), (memory_icons, '_render_index'),
               (card_art, '_index'), (vision.status, '_card_index')]
    if exam_cells:
        readers.append((deck, '_exam_cell_index'))
    else:
        monkeypatch.delattr(deck, '_exam_cell_index', raising=False)
    indexes = []
    for module, name in readers:
        index = cache(lambda: (mounted, object()))
        monkeypatch.setattr(module, name, index, raising=False)
        indexes.append(index)

    mounted = 'old'
    for index in indexes:
        index()
    for mounted in ('stock', 'supplement', 'stock'):
        with _hiro_memory_indexes():
            for index in indexes:
                assert index()[0] == mounted
                assert index() is index()
        assert all(index.cache_info().currsize == 0 for index in indexes)
    with pytest.raises(RuntimeError, match='end segment'), _hiro_memory_indexes():
        for index in indexes:
            index()
        raise RuntimeError('end segment')
    assert all(index.cache_info().currsize == 0 for index in indexes)


def test_card_rail_first_loaded_during_segment_is_released(monkeypatch):
    # Importing the rail itself reads the exam layout. Leave it lazy.
    monkeypatch.delattr(vision, 'status', raising=False)
    with _hiro_memory_indexes():
        assert not hasattr(vision, 'status')
        rail = cache(object)
        monkeypatch.setattr(vision, 'status', SimpleNamespace(_card_index=rail), raising=False)
        rail()
    assert rail.cache_info().currsize == 0


def test_unavailable_optional_gallery_does_not_block_segment_entry(monkeypatch):
    def missing():
        raise PermissionError('unavailable local artwork')

    monkeypatch.setattr(assets, 'source', missing)
    monkeypatch.setattr(card_db, '_MEMO', {'previous': ()})
    with _hiro_memory_indexes():
        assert not card_db._MEMO


def test_only_changed_shared_art_expires_grid_search_and_same_crop_memo(monkeypatch, tmp_path):
    source = PublicAssetSource(kaa_game_data=tmp_path / 'game_data')
    monkeypatch.setattr(assets, 'source', lambda: source)
    monkeypatch.setattr(deck, '_grid_art_index', cache(deck._grid_art_index.__wrapped__))
    # Use real PNG discovery, merging and query memoization. Stand in only for feature search.
    monkeypatch.setattr(card_db, 'descriptors', lambda _: np.ones((1, 128), np.float32))
    monkeypatch.setattr(card_db, '_db', cache(lambda: card_db._gallery()[0]))
    monkeypatch.setattr(card_db, '_query', lambda _: card_db._db())
    monkeypatch.setattr(card_db, '_MEMO', {})
    crop = np.arange(64, dtype=np.uint8).reshape(8, 8)

    def add(directory, name):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'{name}.png').write_bytes(cv2.imencode('.png', crop)[1].tobytes())

    def check(*expected):
        with _hiro_memory_indexes():
            assert card_db.query(crop) == list(expected)
            assert deck._grid_art_index()[0] == list(expected)
            assert card_db.query(crop.copy()) == list(expected)
            return card_db._db(), deck._grid_art_index()

    add(source.kaa / 'skill_cards', 'a')
    original, grid = check('a')
    extra = tmp_path / 'game_data_extra'
    add(extra / 'skill_card_art', 'b')
    add(extra / 'skill_card_views', 'a')
    same, same_grid = check('a')
    assert same is original and same_grid is grid

    add(extra / 'skill_cards', 'c')
    expanded, more_grid = check('a', 'c')
    same, same_grid = check('a', 'c')
    assert same is expanded and same_grid is more_grid
    # An in-place replacement does not necessarily change the directory timestamp.
    image = extra / 'skill_cards/c.png'
    image.write_bytes(cv2.imencode('.png', np.tile(255 - crop, (4, 4)))[1].tobytes())
    replaced, changed_grid = check('a', 'c')
    assert replaced is not expanded and changed_grid is not more_grid
    assert not np.array_equal(changed_grid[1][1], more_grid[1][1])
    add(extra / 'skill_cards', 'd')
    check('a', 'c', 'd')
    (extra / 'skill_cards').rename(tmp_path / 'unmounted')
    check('a')
