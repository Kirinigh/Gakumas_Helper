"""Synthetic support-illustration regression. No OCR worker, client or controller."""

from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from produce_action_stub import stub_services

from agent.route import hif_rental_art as art

RENT = (483, 847)
OWN = ((29, 715), (254, 713), (481, 715), (29, 847), (256, 847))
ATTR = 'SupportCardType_Visual'
SID = 's_card-3-0064'


@pytest.fixture
def gallery(monkeypatch):
    rng = np.random.default_rng(1437)
    keys = [f'image_{i}' for i in range(215)]
    index = {key: dict(id=f's_card-3-{i:04d}', name=f'name_{i}', type=ATTR, rarity='SupportCardRarity_Ssr')
             for i, key in enumerate(keys)}
    patterns = [cv2.resize(rng.integers(40, 215, (9, 23), dtype=np.uint8), (64, 20)) for _ in keys]
    matrix = art._normalize(np.stack(patterns))
    state = NS(keys=keys, index=index, matrix=matrix, icon='Vi', patterns=patterns)
    screens = NS(STEP2_TILES=OWN, STEP2_RENTAL=RENT, TYPE_ATTR={ATTR: 'Vi'}, _attr_icon=lambda *_: state.icon)
    library = NS(_library=lambda: (state.keys, state.matrix, state.index))
    modules = {'vision.support': library, 'vision.support_screens': screens}
    stub_services(monkeypatch, modules)
    return state


def render(gallery, slot=RENT, *, ident=64, width=211, dx=0, dy=0, side=0, top=0):
    x, y = slot[0]+dx, slot[1]+dy
    image = np.full((1280, 720, 3), 140, np.uint8)
    h = int(width*.275)
    image[y:y+h, x:x+width] = cv2.resize(gallery.patterns[ident], (width, h))[:, :, None]
    image[y:y+top, x:x+width] = 245
    image[y:y+h, x:x+side] = 245
    return image


@pytest.mark.parametrize('slot', [RENT, *OWN, (44, 650)])
def test_visible_slot_recovery_preserves_bounded_fields(gallery, slot):
    image = render(gallery, slot, side=27, top=15)
    before = dict(rect=[*slot, 211, 118], level=60, breaks=4, player='private', score=.62,
                  support_card_id=None, name=None, attr='Vi')
    result = art.recover_tile(image, before, *slot)
    assert result['support_card_id'] == SID and result['name'] == 'name_64'
    assert result['art_recovered'] and result['score'] >= .87 and result['margin'] >= .10
    assert result['level'] == 60 and result['breaks'] == 4 and result['attr_icon'] == 'Vi'
    assert 'player' not in result and before['score'] == .62 and before['support_card_id'] is None


@pytest.mark.parametrize(('dx', 'dy', 'width'), [(0, 16, 211), (8, -15, 211), (-10, 12, 205), (6, 9, 217)])
def test_moved_tile_has_fresh_geometry_and_requires_new_level(gallery, dx, dy, width):
    image = render(gallery, dx=dx, dy=dy, width=width, top=10)
    result = art.recover_tile(image, dict(rect=[*RENT, 211, 118], level=60, breaks=4), *RENT)
    assert result['support_card_id'] == SID
    left, top, w, h = result['rect']
    assert abs(left-RENT[0]-dx) <= 2 and abs(top-RENT[1]-dy) <= 2 and w == width
    assert result['center'] == [left+w//2, top+h//2]
    assert result['level'] is None and result['breaks'] is None


def test_all_cards_compete_even_if_unavailable_to_the_model(gallery):
    result = art.recover_tile(render(gallery, ident=152), None, *RENT)
    assert result['support_card_id'] == 's_card-3-0152' and result['level'] is None


@pytest.mark.parametrize('dy', [0, -2, -4, -6])
def test_equipped_ribbon_cannot_drag_the_lower_label_off_the_card(gallery, dy):
    image = render(gallery, dx=-2, dy=dy)
    image[843:869, 608:692] = (190, 10, 239)
    image[848:864:3, 617:685] = (255, 255, 255)
    result = art.recover_tile(image, {}, *RENT)
    assert result['support_card_id'] == SID and result['rect'] == [481, 847+dy, 211, 118]
    assert result['score'] >= .87 and result['margin'] >= .10


def test_identical_visible_but_different_under_the_ribbon_is_ambiguous(gallery):
    alias = gallery.matrix[151].reshape(20, 64)
    alias[:] = gallery.matrix[64].reshape(20, 64)
    alias[7:10, 32:54] *= -1
    assert art.recover_tile(render(gallery), None, *RENT) is None


@pytest.mark.parametrize('conflict', [dict(attr='Vo'), dict(attr_icon='Da'), dict(name='name_71'),
                                      dict(support_card_id='s_card-3-0071'), dict(type='SupportCardType_Dance')])
def test_conflicting_observation_is_not_overwritten(gallery, conflict):
    assert art.recover_tile(render(gallery), conflict, *RENT) is None


def test_corrected_icon_cannot_contradict_the_illustration(gallery):
    gallery.icon = 'Da'
    assert art.recover_tile(render(gallery), {}, *RENT) is None


@pytest.mark.parametrize('broken', ['near_tie', 'missing', 'duplicate', 'nan', 'bad_name', 'short'])
def test_ambiguous_or_incomplete_bank_fails_closed(gallery, broken):
    if broken == 'near_tie':
        gallery.matrix[151] = gallery.matrix[64] * .95 + gallery.matrix[151] * .05
    elif broken == 'duplicate':
        gallery.index['image_97']['id'] = SID
    elif broken == 'nan':
        gallery.matrix[96, 123] = np.nan
    elif broken == 'bad_name':
        gallery.index['image_97']['id'] = 'unidentified'
    elif broken == 'short':
        gallery.matrix = gallery.matrix[:, :640]
    else:
        del gallery.index['image_214']
        gallery.keys.pop()
        gallery.matrix = gallery.matrix[:-1]
    assert art.recover_tile(render(gallery), {}, *RENT) is None


@pytest.mark.parametrize('slot', [(42, 601), (44, 554), (44, 873), (700, 1188), (-10, 0), (489, 845)])
def test_nominal_position_must_be_known_and_fully_visible(gallery, slot):
    assert art.recover_tile(render(gallery), None, *slot) is None


def test_noise_empty_and_invalid_inputs_do_not_create_evidence(gallery):
    valid = render(gallery)
    for invalid in (valid[:, :701], np.zeros_like(valid), np.random.default_rng(21).integers(
            0, 256, valid.shape, dtype=np.uint8), valid.astype(np.float32), valid[:, :, 0], None):
        assert art.recover_tile(invalid, None, *RENT) is None
    assert art.recover_tile(valid, ['bad'], *RENT) is None
