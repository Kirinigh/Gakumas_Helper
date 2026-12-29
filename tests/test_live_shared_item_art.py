"""Check in-place P-item updates with private samples and existing reference files."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.live_decision import item_assets, item_supplements
from agent.live_decision import idol_road_formation as formation
from agent.p_item_recognition import PItemReferenceError, PItemRenderedReferenceGallery
from agent.live_decision.high_score.contracts import PlanType

_ASSETS = Path(__file__).resolve().parents[1] / 'assets'
_WIRE = 'pitem_01-3-394-0'
_ART = 'img_general_pitem_3-394'


def _replace(path, data):
    incoming = path.with_suffix('.new')
    incoming.write_bytes(data)
    incoming.replace(path)


@pytest.fixture
def local_icons(tmp_path):
    with TemporaryDirectory(dir=tmp_path) as folder:
        base = Path(folder)
        icons = base / 'data/hif_item_icons'
        icons.mkdir(parents=True)
        gallery = Path('resource/base/model/embedding/p_item_reference')
        (base / gallery).mkdir(parents=True)
        for name in ('data/p_item_classification.json', 'data/p_item_detail_text.json', 'data/p_items.csv',
                     'data/hif_item_icons/crosswalk.json', gallery / 'manifest.json',
                     gallery / 'p_item_rendered_reference_gallery.npz'):
            shutil.copyfile(_ASSETS / name, base / name)
        # Simulate the gap even if a later local pack supplies this pair.
        crosswalk = icons / 'crosswalk.json'
        rows = [row for row in json.loads(crosswalk.read_bytes()) if row['asset_name'] != _ART]
        _replace(crosswalk, json.dumps(rows).encode())
        yield icons


def _alias(icons):
    return formation._arena_memory_aliases(icons, PlanType.SENSE)[1].get('520')


def test_formation_and_owned_counters_share_pixels_but_keep_separate_identity_rules(local_icons, monkeypatch):
    icons = local_icons
    load = Mock(wraps=PItemRenderedReferenceGallery.load)
    monkeypatch.setattr(PItemRenderedReferenceGallery, 'load', load)
    assert _alias(icons) == _WIRE
    rows, images = formation._arena_memory_items(icons)
    limits, _ = item_supplements._available(icons)
    assert limits[_WIRE] == (_ART, 3)
    assert images[_ART].shape[2] == 4
    assert {row['upgraded'] for row in rows if row['asset_name'] == _ART} == {True, False}
    assert load.call_count == 1
    # Removing a description changes the counter evidence, not the artwork.
    path = icons.parent / 'p_item_detail_text.json'
    data = json.loads(path.read_bytes())
    data['rows'] = [row for row in data['rows'] if row['id'] != 520]
    _replace(path, json.dumps(data).encode())
    assert _WIRE not in item_supplements._available(icons)[0]
    assert _alias(icons) == _WIRE and load.call_count == 1

    path = icons.parent / 'p_item_classification.json'
    doc = json.loads(path.read_bytes())
    for item in doc['items']:
        if item['business_id'] in (520, 521):
            item['reference_available'] = False
    _replace(path, json.dumps(doc).encode())
    assert _alias(icons) is None and _ART not in formation._arena_memory_items(icons)[1]
    with pytest.raises(ValueError, match='identity_unread'):
        list(formation.local_formation_items(icons, (), PlanType.SENSE, ('520',)))


def test_replaced_reference_archive_drops_stale_aliases_and_counters(local_icons):
    icons = local_icons
    root = item_assets.reference_source(icons)[0]
    assert _alias(icons) == _WIRE and _WIRE in item_supplements._available(icons)[0]
    manifest = root / 'manifest.json'
    source = manifest.read_bytes()
    draft = json.loads(source)
    info = draft['reference_gallery']
    info['provisional_business_ids'] = sorted(set(info.get('provisional_business_ids', ())) | {520, 521})
    _replace(manifest, json.dumps(draft).encode())
    assert _alias(icons) is None and _WIRE not in item_supplements._available(icons)[0]
    _replace(manifest, source)
    assert _alias(icons) == _WIRE and _WIRE in item_supplements._available(icons)[0]
    _replace(root / info['path'], b'incomplete')
    with pytest.raises(PItemReferenceError):
        _alias(icons)
    assert item_supplements._available(icons) == ({}, {})


def test_csv_and_crosswalk_replacements_refresh_local_ids(local_icons):
    path = local_icons.parent / 'p_items.csv'
    crosswalk = local_icons / 'crosswalk.json'
    rows = json.loads(crosswalk.read_bytes())

    def current():
        metadata = formation.formation_item_metadata(path)
        return formation._formation_item_catalog(local_icons, metadata, PlanType.SENSE)[1].get('3')

    assert current() == 'pitem_01-3-003-0'
    _replace(crosswalk, json.dumps([row for row in rows if str(row['business_id']) != '3']).encode())
    assert current() is None
    _replace(crosswalk, json.dumps(rows).encode())
    assert current() == 'pitem_01-3-003-0'
    _replace(path, b''.join(line for line in path.read_bytes().splitlines(keepends=True) if not line.startswith(b'3,')))
    assert current() is None


def test_one_frame_reuses_views_but_the_next_observes_a_changed_webp(tmp_path, monkeypatch):
    folder = tmp_path / 'official-art'
    folder.mkdir()
    sample = folder / 'missing.webp'
    image = np.full((44, 44, 4), 255, np.uint8)
    image[:22, :, 0] = 0
    # An opaque WebP is decoded as three-channel and cannot provide an icon mask.
    image[:2, :, 3] = 0
    _replace(sample, cv2.imencode('.webp', image)[1].tobytes())
    hud = {44: object()}
    load = Mock(return_value=(hud, {}))
    monkeypatch.setattr(formation, 'load_hud_references', load)
    page = formation._frame_item_views(tmp_path, 44)
    first = page()
    before = first[0].templates[first[0].keys.index('missing')].copy()
    _replace(sample, cv2.imencode('.webp', image[::-1])[1].tobytes())
    assert page() is first
    after = formation._frame_item_views(tmp_path, 44, hud)()
    assert after[3] is first[3] is hud[44] and load.call_count == 1
    assert not np.array_equal(before, after[0].templates[after[0].keys.index('missing')])
    _replace(sample, cv2.imencode('.webp', image[:, :, :3])[1].tobytes())
    with pytest.raises(ValueError, match='item_reference_invalid:missing'):
        formation._frame_item_views(tmp_path, 44, hud)()


@pytest.mark.parametrize("fallback", [False, True])
def test_four_fixed_items_share_one_lookup_but_compare_both_locations(tmp_path, monkeypatch, fallback):
    library, hud = Mock(), Mock()
    hud.is_transition.return_value = False
    library.match_many.return_value = [((.25 if fallback else .92, _ART), (.15, 'other'))]
    source = Mock(return_value=(library, .5, .15))
    local = Mock(return_value=({44: hud}, {}))
    rank = Mock(side_effect=lambda image, gallery, x, y, size:
                ((.86, _ART, (x, y, size, size)), (.44, 'other', (0, 0, 0, 0))))
    monkeypatch.setattr(formation, '_formation_memory_icon_library', source)
    monkeypatch.setattr(formation, 'load_hud_references', local)
    monkeypatch.setattr(formation, 'rank_icons', rank)
    image = np.full((1280, 720, 3), 100, np.uint8)
    assert formation.read_formation_fixed_item_assets(image, tmp_path) == (_ART,) * 4
    assert source.call_count == local.call_count == 1
    assert library.match_many.call_count == (16 if fallback else 8)
    assert rank.call_count == (8 if fallback else 0)
    assert hud.is_transition.call_count == 8
