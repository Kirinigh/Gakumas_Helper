"""Illustration, disabled controls and off-screen picker guards on generated pixels."""
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from agent.route.hif_memory_selection import selected_position

BOXES = ((261, 744, 348, 831), (587, 744, 674, 831), (261, 875, 348, 962), (587, 875, 674, 962))


def _thumb(img, cell):
    x, y, w, h = cell['rect']
    return cv2.resize(cv2.cvtColor(img[y+8:y+h-8, x+8:x+w-8], cv2.COLOR_BGR2GRAY), (48, 24))


@pytest.fixture
def scene():
    rng = np.random.default_rng(117)
    overview = np.full((1280, 720, 3), 60, np.uint8)
    picker = np.full_like(overview, 235)
    for i, (x, y, right, bottom) in enumerate(BOXES):
        art = rng.integers(30, 220, (120, 210, 3), dtype=np.uint8)
        overview[y-35:y+85, x-211:x-1] = art
        overview[y:bottom, x:right] = cv2.resize(art, (87, 87))
    cells = []
    for row in range(2):
        for col in range(3):
            x, y = 35 + 220*col, 585 + 137*row
            cells.append(dict(rect=(x, y, 210, 120), row=row, col=col))
            picker[y:y+120, x:x+210] = rng.integers(30, 220, (120, 210, 3), dtype=np.uint8)
    picker[34:114, 30:109] = rng.integers(0, 255, (80, 79, 3), dtype=np.uint8)
    picker[511:551, 214:254] = 197
    picker[511:551, 466:506] = 165
    picker[1132:1188, 109:325] = 245
    picker[1150:1160, 160:265] = 90
    picker[1131:1189, 394:611] = (75, 113, 186)
    picker[1155:1161, 397:432] = 187
    picker[1155:1161, 490:556] = 187
    picker[222:370, 44:192] = cv2.resize(overview[875:962, 587:674], (148, 148))
    api = NS(grid_cells=lambda _: cells, cell_selected=lambda _, c: c.get('chosen', False), cell_thumb=_thumb)
    icons = NS(STEP3_ICONS=BOXES, MIN_STD=15)
    return overview, picker, cells, lambda slot: selected_position(overview, slot, picker, api, icons)


def _select(scene, index):
    overview, picker, cells, _ = scene
    cells[4]['chosen'] = True
    x, y, _, _ = cells[4]['rect']
    left, top, _, _ = BOXES[index]
    illustration = overview[top-35:top+85, left-211:left-1]
    picker[y:y+120, x:x+210] = np.uint8(illustration*.78)
    picker[y+35:y+120, x:x+85] = (255, 230, 0)
    picker[y+89:y+119, x+85:x+190] = (255, 230, 0)


@pytest.mark.parametrize('slot', range(4))
def test_dim_selected_art_and_badges_match_only_the_equipped_slot(scene, slot):
    _select(scene, slot)
    _, _, _, read = scene
    assert read(slot) == (1, 1)
    with pytest.raises(ValueError):
        read((slot+1) % 4)


@pytest.mark.parametrize('case', ['blank', 'ambiguous', 'multiple', 'enabled', 'invalid', 'partial'])
def test_visible_conflicts_are_not_offscreen(scene, case):
    overview, picker, cells, read = scene
    _select(scene, 0)
    if case == 'blank':
        picker[722:842, 255:465] = 90
    elif case == 'ambiguous':
        overview[709:829, 376:586] = overview[709:829, 50:260]
    elif case == 'multiple':
        cells[1]['chosen'] = True
    elif case == 'enabled':
        picker[1131:1189, 394:611] = (45, 132, 245)
    elif case == 'invalid':
        cells[4]['rect'] = (-5, 722, 210, 120)
    elif case == 'partial':
        picker[722:842, 390:460] = 120
    with pytest.raises(ValueError):
        read(0)


def test_offscreen_requires_the_same_grid_and_profile_on_both_pages(scene):
    _, img, _, read = scene
    first = read(3)
    img[511:551, 214:254] = 165
    img[511:551, 466:506] = 197
    img[180:495] = 155
    assert first == read(3)
    assert first != read(2)
    temp = img[585:705, 35:245].copy()
    img[585:705, 35:245] = img[585:705, 255:465]
    assert first != read(3)
    img[585:705, 35:245] = temp
    img[50:100, 151:510] = 0
    assert first != read(3)


@pytest.mark.parametrize('case', ['visible_without_frame', 'no_cancel', 'no_decide', 'active_decide',
                                  'no_label', 'no_grid', 'bad_slot', 'no_avatar', 'no_page', 'moved_grid',
                                  'wrong_icon', 'empty_grid', 'wrong_size'])
def test_offscreen_requires_complete_independent_evidence(scene, case):
    _, img, cells, read = scene
    if case == 'visible_without_frame':
        _select(scene, 3)
        del cells[4]['chosen']
    elif case == 'no_cancel':
        img[1132:1188, 109:325] = 255
    elif case == 'no_decide':
        img[1131:1189, 394:611] = 141
    elif case == 'active_decide':
        img[1131:1189, 394:611] = (32, 123, 249)
    elif case == 'no_label':
        img[1131:1189, 394:611] = (75, 113, 186)
    elif case == 'no_grid':
        cells.pop()
    elif case == 'no_avatar':
        img[34:114, 30:109] = 80
    elif case == 'no_page':
        img[511:551] = 128
    elif case == 'moved_grid':
        cells[2]['rect'] = (35, 612, 210, 120)
    elif case == 'wrong_icon':
        img[222:370, 44:192] = 74
    elif case == 'empty_grid':
        img[585:705, 35:245] = 240
    elif case == 'wrong_size':
        img.shape = (720, 1280, 3)
    with pytest.raises(ValueError):
        read(-1 if case == 'bad_slot' else 3)
