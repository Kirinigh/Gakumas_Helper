"""Same-frame calibration tests with synthetic, non-identifying skill tiles."""
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from agent.route import hif_memory_icons as align
from agent.production.vision import memory_icons

BOX = (587, 875, 674, 962)
ROW = dict(slot=3, method='render', known=False, card='original', margin=4., score=23.)


def _forbid(*args):
    pytest.fail('no lookup or navigation expected')


@pytest.fixture
def gallery():
    rng = np.random.default_rng(308)
    tile = cv2.resize(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8), (87, 87))
    mask = np.zeros((48, 48), bool)
    mask[15:34, 19:29] = True
    def vector(crop):
        square = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(square, cv2.COLOR_BGR2LAB).astype(np.float32)[mask]

    features = np.stack([vector(tile), vector(tile), vector(np.flip(tile, axis=0))])
    labels = ['skill', 'skill', 'different']
    index = (['a', 'b', 'c'], labels, features, mask)

    def read(crop):
        assert np.array_equal(crop, tile)
        return dict(method='render', known=True, card=labels[0], score=0., margin=50.)

    icons = NS(STEP3_ICONS=(BOX,)*4, _render_index=lambda: index, _lab=memory_icons._lab, ICON=48,
               EMPTY_STD=20., THRESHOLDS={'render': (20., 10.)},
               _plan_mismatch=lambda image, box: False, read_icon=read)

    def image(dx=2, dy=-3):
        im = np.full((1280, 720, 3), 128, np.uint8)
        x, y, _, _ = BOX
        im[y+dy:y+dy+87, x+dx:x+dx+87] = tile
        return im

    return NS(icons=icons, features=features, image=image, labels=labels, vector=vector)


@pytest.mark.parametrize('dx,dy', [(-1, 0), (2, 1), (4, 4), (-4, -4), (0, 3), (3, -2)])
def test_realign_only_the_observed_slot_without_an_expected_key(gallery, dx, dy):
    row = dict(ROW)
    im = gallery.image(dx, dy)
    image_before = im.copy()
    got = align.realign(im, row, gallery.icons)
    assert got['known'] and got['realigned'] and got['card'] == 'skill' and got['slot'] == 3
    assert (got['dx'], got['dy']) == (dx, dy)
    assert row == ROW and np.array_equal(image_before, im)


@pytest.mark.parametrize('fault', [dict(known=True), dict(method='art'), dict(empty=True), dict(slot=-1),
                                    dict(slot=4), dict(slot=True), dict(plan_mismatch=True), dict(card=None)])
def test_no_override_of_known_empty_mismatched_or_invalid_slots(gallery, fault):
    gallery.icons._render_index = _forbid
    assert align.realign(gallery.image(), ROW | fault, gallery.icons) is None


@pytest.mark.parametrize('fault', ['empty', 'nan', 'missing', 'alias', 'truncated', 'out_of_range',
                                   'wrong_size', 'bad_type', 'strong_prior', 'other_position'])
def test_ambiguous_or_unsafe_candidates_never_create_a_match(gallery, fault):
    image, row, icons = gallery.image(), ROW, gallery.icons
    icons.read_icon = _forbid
    if fault == 'empty':
        image[:] = 255
    elif fault == 'nan':
        gallery.features[0, 1, 1] = np.nan
    elif fault == 'missing':
        icons._render_index = lambda: None
    elif fault == 'alias':
        gallery.labels[1] = 'unrelated'
    elif fault == 'truncated':
        image = image[:1000]
    elif fault == 'out_of_range':
        image = gallery.image(dx=20)
    elif fault == 'wrong_size':
        icons.STEP3_ICONS = ((587, 875, 673, 962),)*4
    elif fault == 'bad_type':
        image = image.astype(np.float32)
    elif fault == 'strong_prior':
        row = dict(row, margin=13.)
    elif fault == 'other_position':
        # A rival wins at a different translation. It still counts.
        x, y, r, b = BOX
        gallery.features[2] = gallery.vector(image[y+1:b+1, x-2:r-2])
    assert align.realign(image, row, icons) is None


def test_red_warning_over_corrected_box_blocks_even_an_exact_match(gallery):
    gallery.icons._plan_mismatch = lambda img, rect: rect != BOX
    gallery.icons.read_icon = _forbid
    result = align.realign(gallery.image(), ROW, gallery.icons)
    assert result['plan_mismatch'] and not result['known']


@pytest.mark.parametrize('change', [dict(known=False), dict(card='different'), dict(method='art')])
def test_native_reader_must_independently_confirm_the_corrected_crop(gallery, change):
    gallery.icons.read_icon = lambda crop: dict(card='skill', known=True, method='render') | change
    assert align.realign(gallery.image(), ROW, gallery.icons) is None


@pytest.mark.parametrize('runner,valid', [(29.5, False), (30., True), (30.3, True)])
def test_exact_margin_applies_across_artwork_variants(runner, valid):
    views = np.zeros((1, 190, 3), np.float32)
    bank = np.zeros((3, 190, 3), np.float32)
    bank[:, :, 0] = np.array([20., 24., runner])[:, None]
    winner = align._winner(views, ['a', 'a', 'b'], bank, 20., 10.)
    assert winner == (('a', 0) if valid else None)
