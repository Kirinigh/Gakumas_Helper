"""Isolated support level recovery. No device, installed OCR assets or network needed."""

from copy import deepcopy
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from produce_action_stub import stub_services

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
    state.modules = modules
    stub_services(monkeypatch, modules)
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


@pytest.fixture
def bright(rig):
    # Build our own glyph bank with the vector strokes bundled with OpenCV.
    # This test does not depend on, or distribute, the game's typeface.
    bank = {}
    for digit in '0123456789':
        canvas = np.zeros((90, 90), np.uint8)
        cv2.putText(canvas, digit, (6, 73), cv2.FONT_HERSHEY_DUPLEX, 2.6, 255, 5)
        x, y, w, h = cv2.boundingRect(canvas)
        bank[digit] = cv2.resize(canvas[y:y+h, x:x+w], (30, 40)) > 128
    rig.uncertain = True
    rig.modules['vision.digits']._templates = lambda: bank
    screens = rig.modules['vision.support_screens']
    screens.STEP2_RENTAL = (483, 847)
    screens.STEP2_TILES = ((29, 715),)
    rig.views = []

    def recognize(pixels, *, scale, languages):
        assert 29 <= pixels.shape[0] <= 43 and 40 <= pixels.shape[1] <= 60
        assert scale == (3 if pixels.ndim == 3 else 4) and languages == ('en-US',)
        rig.views.append(pixels.ndim)
        return rig.rows.pop(0)

    rig.modules['vision.ocr'].ocr = recognize

    def render(text, *, dy=0):
        image, tile = sample()
        label = image[847+70:847+115, 483:483+49]
        label[:] = 228
        for letter, x in zip(text, (6, 25)):
            shape = cv2.resize(bank[letter].astype(np.float32), (17, 23), interpolation=cv2.INTER_AREA)
            label[14+dy:37+dy, x:x+17] = (228 + 27*shape[:, :, None]).astype(np.uint8)
        rig.rows = [[(text, .97)], [(text, .98)]]
        return image, tile

    return render


@pytest.mark.parametrize('text', ['40', '55', '60'])
def test_weak_binary_full_stop_needs_clear_gray_and_matching_contours(rig, bright, text):
    image, tile = bright(text, dy=-4)
    rig.text, rig.uncertain = text, False
    rig.rows = [[(text, .99)], [(text + '.', .863)]]
    rig.modules['vision.ocr'].ocr = lambda *args, **kwargs: rig.rows.pop(0)
    details = {}
    result = levels.recover_level(image, tile, diagnostics=details)
    assert details == {'level_check': 'font_ocr'} and not rig.rows
    assert result['level'] == int(text) and result['breaks'] == 4
    assert tile['level'] is None


@pytest.mark.parametrize('printed,gray,binary', [
    (None, [('60', .99)], [('60.', .863)]),  # no recognizable contour
    ('59', [('60', .99)], [('60.', .863)]),  # different contour in the very same crop
    ('60', [], [('60.', .863)]),
    ('60', [('60', .89)], [('60.', .863)]),
    ('60', [('60.', .863)], [('60', .99)]),
    ('60', [('60', .99)], [('60.', .90)]),
    ('60', [('60', .99)], [('60.', float('nan'))]),
    ('60', [('60', .99)], [('59.', .863)]),
    ('60', [('60', .99)], [('60.0', .863)]),
    ('60', [('60', .99)], [('6.0', .863)]),
    ('60', [('60', .99)], [('60..', .863)]),
    ('60', [('60', .99)], [('60', .99), ('.', .01)]),
    ('60', [('6', .99), ('0', .99)], [('60.', .863)]),
])
def test_binary_punctuation_is_never_a_vote_or_a_digit_repair(rig, bright, printed, gray, binary):
    image, tile = bright(printed, dy=-4) if printed else sample(light=255)
    rig.text, rig.uncertain = '60', False
    rig.rows = [gray, binary]
    rig.modules['vision.ocr'].ocr = lambda *args, **kwargs: rig.rows.pop(0)
    details = {}
    assert levels.recover_level(image, tile, diagnostics=details) is None
    assert details == {'level_check': 'ocr_conflict', 'conflict': True}


@pytest.mark.parametrize('case', [
    'split', 'weak_fragment', 'other_digit', 'two_values', 'extra', 'same_half', 'separate_lines',
    'opposite', 'wrong_binary', 'no_binary', 'weak_binary', 'split_binary', 'wrong_contour',
    'weak_contour', 'split_contour', 'no_contour', 'wrong_number', 'wrong_shape',
])
def test_split_own_label_requires_registered_contours_and_complete_ocr(rig, bright, case):
    image, tile = bright('60', dy=-4)
    image[713:831, 27:238] = image[847:965, 483:694]
    tile.update(rect=[27, 713, 211, 118], label_rect=[29, 715, 211, 118])
    rig.text, rig.uncertain = '60', False
    left, right = (3, 3, 23, 27), (16, 0, 43, 27)
    pieces = [('0', .738, right), ('6', .99, left)]  # detection order is not reading order
    binary = [('60', .99)]
    if case == 'weak_fragment':
        pieces = [('C', .15, (25, 6, 35, 23)), ('0', .39, (6, 14, 15, 24))]
        binary = [('60.', .98)]
    elif case == 'other_digit':
        pieces[0] = ('9', .1, right)
    elif case == 'two_values':
        pieces = [('60', .99, left), ('59', .1, right)]
    elif case == 'extra':
        pieces.append(('6', .1, left))
    elif case == 'same_half':
        pieces[0] = ('0', .99, left)
    elif case == 'separate_lines':
        pieces[0] = ('0', .99, (17, 0, 40, 3))
    elif case == 'opposite':
        pieces[0] = ('0', .99, left)
        pieces[1] = ('6', .99, right)
    elif case == 'wrong_binary':
        binary = [('59', .99)]
    elif case == 'no_binary':
        binary = []
    elif case == 'weak_binary':
        binary = [('60', .89)]
    elif case == 'split_binary':
        binary = [('6', .99), ('0', .99)]
    elif case == 'wrong_number':
        rig.modules['vision.digits']._read_glyphs = lambda card, box: (
            '60' if card[0, 0, 0] == 45 else '59', False, rig.glyphs)
        image[715, 29] = 0
    elif case == 'wrong_shape':
        other, _ = bright('59', dy=-4)
        image[713:831, 27:238] = other[847:965, 483:694]
    final = {'weak_contour': [('60', .89)], 'wrong_contour': [('59', .99)],
             'split_contour': [('6', .99), ('0', .99)], 'no_contour': []}.get(case, [('60', .99)])
    ocr = rig.modules['vision.ocr']
    ocr.ocr_boxes = lambda *a, **kw: pieces
    ocr.ocr = lambda pixels, *, scale, languages: (
        [(v, s) for v, s, _ in pieces] if pixels.shape[:2] == (27, 43) and scale == 4 else
        binary if pixels.shape[:2] == (27, 43) else final if scale == 4 else [('60', .99)])
    details = {}
    found = levels.recover_level(image, tile, diagnostics=details)
    if case in ('split', 'weak_fragment'):
        assert found and found['level'] == 60 and found['breaks'] == 4
    else:
        assert not found and details.get('conflict')


@pytest.mark.parametrize('text', ['20', '40', '50', '55', '59', '60'])
@pytest.mark.parametrize('dy', [-4, 0])
def test_complete_bright_label_needs_a_shape_and_two_full_ocr_views(rig, bright, text, dy):
    image, tile = bright(text, dy=dy)
    details = {}
    recovered = levels.recover_level(image, tile, diagnostics=details)
    assert details == {'level_check': 'outline_ocr'}
    assert recovered['level'] == int(text)
    assert rig.views == [3, 2]
    assert tile['level'] is None


@pytest.mark.parametrize('rows, expected', [
    ([[], [('60', .98)]], 'ocr_uncertain'),
    ([[('60', .99)], []], 'ocr_uncertain'),
    ([[('60', .89)], [('60', .99)]], 'ocr_uncertain'),
    ([[('60', .99)], [('59', .9)]], 'ocr_conflict'),
    ([[('30', .99)], [('60', .99)]], 'ocr_conflict'),
    ([[('60', .99)], [('6', .99), ('0', .99)]], 'ocr_conflict'),
    ([[], [('55', .99)]], 'ocr_conflict'),
])
def test_one_vote_is_never_enough_on_an_unreadable_dark_ring(rig, bright, rows, expected):
    image, tile = bright('60')
    rig.rows = rows
    details = {}
    assert levels.recover_level(image, tile, diagnostics=details) is None
    assert details['level_check'] == expected
    assert bool(details.get('conflict')) == (expected == 'ocr_conflict')


@pytest.mark.parametrize('span', [(0, 22), (24, 46), (0, 14), (25, 34), (0, 48)])
def test_partial_label_is_not_accepted_even_with_two_plausible_ocr_results(rig, bright, span):
    image, tile = bright('60')
    image[921:958, 483+span[0]:483+span[1]] = 222
    details = {}
    assert levels.recover_level(image, tile, diagnostics=details) is None
    assert details['level_check'] == 'outline_uncertain'
    assert not rig.views


def test_registered_rect_and_nominal_rect_must_be_the_same_step_two_slot(rig, bright):
    image, tile = bright('60')
    for box in ([29, 715, 211, 118], [484, 849, 211, 118], [483, 847, 205, 115], [44, 650, 211, 118]):
        details = {}
        assert levels.recover_level(image, dict(tile, label_rect=box), diagnostics=details) is None
        assert details['level_check'] == 'bad_label_rect'
    assert not rig.views


@pytest.mark.parametrize('evidence, expected', [
    ([(None, None), ('Vi', 4)], 'outline_ocr'),
    ([('Vi', 4), ('Vi', None)], 'outline_ocr'),
    ([('Vi', 3), ('Vi', 4)], 'breaks_conflict'),
    ([('Da', 4), ('Vi', 4)], 'attribute_conflict'),
    ([('Vi', None), (None, 4)], 'breaks_uncertain'),
    ([('Vi', None), ('Vi', None)], 'breaks_uncertain'),
])
def test_original_grid_can_restore_badges_without_overriding_contradictions(rig, bright, monkeypatch, evidence, expected):
    image, tile = bright('60')
    icons = iter(icon for icon, _ in evidence)
    marks = iter(rank for _, rank in evidence)
    rig.modules['vision.support_screens']._attr_icon = lambda *_: next(icons)
    monkeypatch.setattr(levels, '_badges', lambda *_: next(marks))
    tile.update(rect=[484, 849, 205, 115], label_rect=tile['rect'], breaks=None)
    details = {}
    result = levels.recover_level(image, tile, diagnostics=details)
    assert details['level_check'] == expected
    assert bool(details.get('conflict')) == expected.endswith('_conflict')
    if expected == 'outline_ocr':
        assert result['level'] == 60 and result['breaks'] == 4
    else:
        assert not result


def test_two_visible_labels_with_different_shapes_are_a_hard_conflict(bright, monkeypatch):
    image, tile = bright('60')
    tile.update(rect=[484, 849, 205, 115], label_rect=tile['rect'])
    labels = iter([('60', None, None), ('50', None, None)])
    monkeypatch.setattr(levels, '_outline', lambda *_: next(labels))
    monkeypatch.setattr(levels, '_badges', lambda *_: 4)
    details = {}
    assert levels.recover_level(image, tile, diagnostics=details) is None
    assert details == {'level_check': 'shape_conflict', 'conflict': True}


def test_fixed_diagnostics_and_no_output_for_an_unrelated_tile(rig):
    import re

    assert isinstance(levels.LEVEL_CHECKS, frozenset)
    assert all(re.fullmatch('[a-z_]+', key) for key in levels.LEVEL_CHECKS)
    image, tile = sample()
    details = {}
    assert levels.recover_level(image, tile | {'breaks': 2}, diagnostics=details) is None
    assert details == {'level_check': 'breaks_conflict', 'conflict': True}


@pytest.mark.parametrize('rect, expected', [
    ([483, 847, 211, 118], True), ([484, 849, 205, 115], True), ([477, 850, 217, 121], True),
    ([483, 862, 211, 118], False), ([474, 859, 205, 115], False), ([489, 856, 217, 121], False),
    ([489, 853, 211, 118], True), ([490, 847, 211, 118], False), ([483, 854, 211, 118], False),
    ([486, 847, 217, 121], False), ([485, 847, 217, 121], True),
    ([483, 851, 217, 121], False), ([483, 850, 217, 121], True),
])
def test_nominal_vote_requires_both_ends_of_the_marker_row_to_overlap(rig, rect, expected):
    assert levels._registered(rig.modules['vision.support_screens'], rect, [483, 847, 211, 118]) is expected


@pytest.mark.parametrize('dx, dy, width', [(0, 15, 211), (-9, 12, 205), (6, 9, 217)])
def test_offset_nominal_panel_cannot_invent_a_conflicting_zero(rig, bright, monkeypatch, dx, dy, width):
    image, tile = bright('60')
    h = round(width*118/211)
    moved = np.zeros_like(image)
    patch = cv2.resize(image[847:965, 483:694], (width, h))
    moved[847+dy:847+dy+h, 483+dx:483+dx+width] = patch
    tile.update(rect=[483+dx, 847+dy, width, h], label_rect=tile['rect'], breaks=None)
    marks = []
    monkeypatch.setattr(levels, '_badges', lambda *_: marks.append(1) or (4 if len(marks) == 1 else 0))
    details = {}
    result = levels.recover_level(moved, tile, diagnostics=details)
    assert len(marks) == 1
    assert result['level'] == 60 and result['breaks'] == 4
    assert details == {'level_check': 'outline_ocr'}


@pytest.fixture
def own(rig, bright, monkeypatch):
    image, tile = bright('40')
    tile.update(rect=[29, 715, 211, 118], label_rect=[29, 715, 211, 118], breaks=None)
    image[715:833, 29:240] = image[847:965, 483:694]
    rig.rank = None
    rig.rows = [[('40', .99)] for _ in range(4)]
    index = {'a': {'id': tile['support_card_id']}, 'b': {'id': 's_card-3-0007'}}
    rig.modules['vision.support'] = NS(
        ART_TOP=.55, _library=lambda: (['a', 'b'], np.eye(2), index),
        _vec=lambda region: np.array([.91, .1]) if region.mean() < 180 else np.array([.1, .91]),
    )
    stub_services(monkeypatch, {'vision.support': rig.modules['vision.support']})
    return image, tile


@pytest.mark.parametrize('raw_rank', [None, 0])
def test_own_slot_requires_opt_in_and_keeps_breaks_unknown(own, rig, raw_rank):
    image, tile = own
    tile['breaks'] = raw_rank
    assert levels.recover_level(image, tile) is None
    details = {}
    result = levels.recover_level(image, tile, allow_unread_breaks=True, diagnostics=details)
    assert details == {'level_check': 'own_outline_ocr'}
    assert result['level'] == 40 and result['breaks'] is None and rig.views == [3, 2, 3, 2]


@pytest.mark.parametrize('dx, dy', [(2, 0), (4, 2)])
def test_shifted_own_artwork_keeps_leftmost_digit_in_view(own, rig, dx, dy):
    image, tile = own
    tile['rect'] = [29+dx, 715+dy, 211, 118]
    details = {}
    result = levels.recover_level(image, tile, allow_unread_breaks=True, diagnostics=details)
    assert details == {'level_check': 'own_outline_ocr'}
    assert result['level'] == 40 and result['breaks'] is None and rig.views == [3, 2, 3, 2]


@pytest.mark.parametrize('reason', ['different_card', 'blank', 'glare', 'cover', 'missing', 'rental', 'ocr', 'known'])
def test_own_unreadable_rank_never_applies_to_the_rental_or_conflicting_evidence(own, rig, reason):
    image, tile = own
    if reason == 'different_card':
        image[715:773, 29:240] = 250
    elif reason in ('blank', 'glare', 'cover'):
        image[795:825, 76:178] = {'blank': 0, 'glare': 255, 'cover': 152}[reason]
    elif reason == 'missing':
        tile.pop('label_rect')
    elif reason == 'rental':
        tile.update(rect=[483, 847, 211, 118], label_rect=[483, 847, 211, 118])
    elif reason == 'ocr':
        rig.rows[-1] = [('49', .99)]
    else:
        tile['breaks'] = 2
    details = {}
    assert levels.recover_level(image, tile, allow_unread_breaks=True, diagnostics=details) is None
    assert details['level_check'] in levels.LEVEL_CHECKS
    if reason in ('different_card', 'ocr'):
        assert details['conflict'] is True
