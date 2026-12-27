"""Isolated support level recovery. No device, installed OCR assets or network needed."""

from copy import deepcopy
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from agent.route import hif_rental_level as levels


@pytest.fixture
def rig(monkeypatch):
    state = NS(icon='Vi', rank=4, text='55', uncertain=False, rows=[[('55', .98)]], calls=0,
               glyphs=dict(occluded=False, glyphs=2, span=(7, 79, 41, 100)))

    def recognize(pixels, *, scale, languages):
        assert pixels.shape[:2] == (27, 43) and languages == ('en-US',)
        assert scale in (3, 4)
        state.calls += 1
        return state.rows.pop(0)

    def glyphs(card, box):
        assert card.shape == (118, 211, 3) and box == (3, 76, 46, 103)
        return state.text, state.uncertain, state.glyphs

    screens = NS(LEVEL_BOX=(3, 76, 46, 103), BREAK_X0=61, BREAK_DX=25, BREAK_Y=95, BREAK_R=9,
                 _attr_icon=lambda *_: state.icon, _breaks=lambda *_: state.rank)
    modules = {'vision.support_screens': screens, 'vision.digits': NS(_read_glyphs=glyphs),
               'vision.ocr': NS(ocr=recognize, digits_image=lambda pic, white_min: 255-pic)}
    monkeypatch.setattr(levels, 'hiro_module', modules.__getitem__)
    return state


def sample(width=211, rank=4, light=229):
    left, top, height = 483, 847, round(118 * width / 211)
    image = np.zeros((1280, 720, 3), np.uint8)
    card = np.full((118, 211, 3), 45, np.uint8)
    for k in range(4):
        cv2.circle(card, (61 + 25*k, 95), 9, (245, 245, 255) if k < rank else (80, 100, 110), -1)
    card[79:101, 6:44] = light
    image[top:top+height, left:left+width] = cv2.resize(card, (width, height))
    return image, dict(rect=[left, top, width, height], support_card_id='s_card-3-0064', score=.8, margin=.2,
                       attr='Vi', attr_icon='Vi', breaks=rank, level=None)


@pytest.mark.parametrize('width', [205, 211, 217])
@pytest.mark.parametrize('rank', [3, 4])
def test_dim_label_needs_matching_ocr_and_glyphs_and_preserves_original(rig, width, rank):
    image, tile = sample(width, rank)
    original = deepcopy(tile)
    before = image.copy()
    rig.rank = rank
    recovered = levels.recover_level(image, tile)
    assert recovered == dict(tile, level=55, level_recovered=True)
    assert rig.calls == 1 and tile == original and np.array_equal(image, before)


def test_rank_is_never_used_to_supply_a_level(rig):
    image, tile = sample()
    rig.text = ''
    assert levels.recover_level(image, tile) is None
    assert rig.calls == 0
    rig.text = '55'
    recovered = levels.recover_level(image, dict(tile, breaks=None, attr_icon=None))
    assert recovered['level'] == 55 and recovered['breaks'] == 4 and recovered['attr_icon'] == 'Vi'


@pytest.mark.parametrize('delta', [
    dict(level=20), dict(level=70), dict(level='55'), dict(level=False), dict(support_card_id=None),
    dict(score=.74), dict(score=float('nan')), dict(margin=.059), dict(breaks=True), dict(breaks=3),
    dict(attr_icon='Da'), dict(attr='Vo'), dict(attr=None), dict(rect=[0, 0, 211, 117]),
    dict(rect=[-1, 0, 211, 118]), dict(rect=[510, 0, 211, 118]), dict(rect=[0, 1163, 211, 118]),
    dict(rect=[10.1, 0, 211, 118]), dict(rect=[0, 0, 200, 112]), dict(rect=()), dict(rect=None),
])
def test_missing_or_conflicting_metadata_never_replaced(rig, delta):
    image, tile = sample()
    assert levels.recover_level(image, tile | delta) is None
    assert rig.calls == 0


@pytest.mark.parametrize('delta', [
    dict(icon=None), dict(icon='Vo'), dict(rank=None), dict(rank=5), dict(rank=True), dict(rank=0),
    dict(text='5'), dict(text='00'), dict(text='61'), dict(text='0%'), dict(text='055'), dict(uncertain=True),
    dict(glyphs=None), dict(glyphs=dict(occluded=True)), dict(glyphs=dict(occluded=False, glyphs=1)),
    dict(glyphs=dict(occluded=False, glyphs=2, span=(0, 77, 42, 95))),
    dict(glyphs=dict(occluded=False, glyphs=2, span=(8, 71, 36, 79))),
])
def test_no_ocr_guess_without_badges_and_complete_two_digit_geometry(rig, delta):
    image, tile = sample()
    vars(rig).update(delta)
    assert levels.recover_level(image, tile) is None
    assert rig.calls == 0


@pytest.mark.parametrize('flat', [0, 140, 252])
def test_unreadable_markers_and_empty_or_malformed_images(rig, flat):
    image, tile = sample()
    image[925:956, 531:638] = flat
    assert levels.recover_level(image, tile) is None
    assert levels.recover_level(image[:1230], tile) is None
    assert levels.recover_level(image.astype(np.float32), tile) is None
    assert levels.recover_level(image, None) is None
    assert rig.calls == 0


@pytest.mark.parametrize('rows', [
    [[], []], [[('5', .999)]], [[('60', .91)]], [[('55', .98)], [('56', .11)]],
    [[('55', .7)], [('55', .89)]], [[('55', .98)], [('55', float('nan'))]],
    [[('55', .99), ('5', .01)]], [[('55', .99)], [('55.', .98)]],
])
def test_any_conflicting_digits_or_no_strong_vote_rejected(rig, rows):
    image, tile = sample(light=255)
    rig.rows = rows
    assert levels.recover_level(image, tile) is None


@pytest.mark.parametrize('rows', [[[('５５', .91)], []], [[], [('55', .98)]], [[('55', .98)], [('55', .95)]]])
def test_second_ocr_view_corroborates_only_exact_text(rig, rows):
    image, tile = sample(light=255)
    rig.rows = rows
    assert levels.recover_level(image, tile)['level'] == 55
    assert rig.calls == 2
