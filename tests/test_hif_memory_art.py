"""HIF-only second evidence. Pixel fixtures do not use account data or a screen."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from agent.route import hif_memory_art as art
from agent.route import hif_memory_icons as reader
from agent.production.vision import memory_icons as icons
from agent.production.vision import card_icon_render as render
from agent.production.produce import formation_steps


def pictures():
    rng = np.random.default_rng(1171)
    first = cv2.resize(rng.integers(48, 201, (12, 12, 3), np.uint8), (48, 48))
    cv2.rectangle(first, (0, 0), (47, 47), (34, 34, 34), 2)
    second = first.copy()
    # Both cards have nearly identical central portraits. Their frames and
    # upper decorations differ visibly, even with one-pixel displacement.
    second[:15] = 255 - first[:15]
    second[15:] += 3
    other = np.full_like(first, (215, 200, 12))
    return np.stack([first, second, other])


def mount(monkeypatch, cards, images):
    names = [f'{c}-{i}' for i, c in enumerate(cards)]
    mask = render.overlay_mask(48)
    pixels = cv2.cvtColor(images[:, mask], cv2.COLOR_BGR2LAB).astype(np.float32)
    data = (names, cards, pixels, mask)
    monkeypatch.setattr(icons, '_render_index', lambda: data)
    monkeypatch.setattr(render, 'templates', lambda: (names, images))
    monkeypatch.setattr(art, '_current', None)
    return data


def slot(tile, dx=0, dy=0):
    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    x, y, right, bottom = icons.STEP3_ICONS[3]
    frame[y+dy:bottom+dy, x+dx:right+dx] = cv2.resize(tile, (87, 87), interpolation=cv2.INTER_CUBIC)
    return frame


@pytest.mark.parametrize(('dx', 'dy'), [(0, 0), (-1, 0), (3, -2)])
def test_two_regions_disambiguate_a_pale_portrait_on_the_same_frame(monkeypatch, dx, dy):
    images = pictures()
    mount(monkeypatch, ['one', 'two', 'other'], images)
    frame = slot(images[0], dx, dy)
    frozen = frame.copy()
    raw = icons.read_step3_icons(frame)[3]
    assert not raw.get('empty') and raw['card'] is not None
    assert raw['known'] is False and reader.realign(frame, raw, icons) is None
    got = reader.observe(frame, raw, icons)
    assert got['known'] and got['realigned'] and got['card'] == 'one'
    assert (got['dx'], got['dy']) == (dx, dy)
    assert got['asset'] == 'one-0'
    assert np.array_equal(frame, frozen)
    assert icons.read_step3_icons(frame)[3] == raw


@pytest.mark.parametrize('case', ['same', 'shifted', 'not_in_plan', 'ambiguous', 'wrong_top', 'other_mode', 'red', 'duplicate'])
def test_auto_qualifier_only_confirms_an_independently_identified_planned_icon(monkeypatch, case):
    monkeypatch.setenv('GKH_MEMORY_CARD_CHECK', 'block')
    bank = pictures()
    if case == 'ambiguous':
        bank[1] = bank[0]
    mount(monkeypatch, ['men-2_012', 'men-2_075', 'act-2_001'], bank)
    dx, dy = {'shifted': (-1, 0), 'wrong_top': (3, -2)}.get(case, (0, 0))
    image = slot(bank[0], dx, dy)
    if case == 'red':
        image[835:871, 577:694] = (0, 0, 255)
    if case == 'duplicate':
        image[744:831, 261:348] = image[875:962, 587:674]
    plan = dict(mode='produce-001' if case == 'other_mode' else 'produce-007',
                memory=dict(set=18, cards=['p_card-00-men-2_075' if case == 'not_in_plan' else 'p_card-00-men-2_012']))
    before = icons.read_step3_icons(image)[3]
    assert not before['known']
    errors, warnings = formation_steps.memory_card_problems(image, plan)
    if case in ('same', 'shifted'):
        assert not errors and len(warnings) == 3 and not any('第 4 格' in why for why in warnings)
    else:
        assert errors and any('第 4 格' in why for why in warnings)
    assert icons.read_step3_icons(image)[3] == before


def test_removed_skill_cannot_make_its_neighbour_true_by_inflating_the_gap(monkeypatch):
    images = pictures()
    mount(monkeypatch, ['two', 'other'], images[1:])
    frame = slot(images[0])
    raw = icons.read_step3_icons(frame)[3]
    assert raw['known'] and raw['card'] == 'two'
    assert not reader.observe(frame, raw, icons)['known']
    detail = cv2.resize(images[0], (148, 148))
    nearest = icons.read_icon(detail)
    assert nearest['known'] and nearest['card'] == 'two'
    assert not reader.detail_known(icons, detail, nearest)


def test_indistinguishable_skills_and_red_flags_stay_unknown(monkeypatch):
    images = pictures()
    images[1] = images[0]
    mount(monkeypatch, ['one', 'two', 'other'], images)
    image = slot(images[0])
    raw = icons.read_step3_icons(image)[3]
    assert not reader.observe(image, raw, icons)['known']
    flagged = dict(raw, plan_mismatch=True)
    assert reader.observe(image, flagged, icons) is flagged
    empty = icons.read_step3_icons(np.zeros_like(image))[3]
    assert empty['empty'] and reader.observe(image, empty, icons) is empty


def test_different_renditions_do_not_fabricate_a_unique_reference(monkeypatch):
    images = pictures()
    images[1] = images[0]
    source = mount(monkeypatch, ['one', 'one', 'other'], images)
    bank = art.for_gallery(source)
    lab = icons._lab(images[0], 48)
    assert bank.identify(lab[None]) == art.Match('one', None, 0)
    assert bank.variant(lab, 'one') is None


def test_new_generation_must_match_labels_and_central_pixels(monkeypatch):
    images = pictures()
    first = mount(monkeypatch, ['one', 'two', 'other'], images)
    initial = art.for_gallery(first)
    assert initial is not None and art.for_gallery(first) is initial
    swapped = (first[0], first[1], first[2][::-1], first[3])
    assert art.for_gallery(swapped) is None
    renamed = (list(reversed(first[0])), *first[1:])
    assert art.for_gallery(renamed) is None
    updated = images.copy()
    updated[0, :14] = 0
    monkeypatch.setattr(render, 'templates', lambda: (first[0], updated))
    replacement = art.for_gallery((first[0], first[1], first[2].copy(), first[3]))
    assert replacement is not initial and not np.array_equal(initial.upper, replacement.upper)


def test_brightness_cannot_lend_the_wrong_rendition_as_detail_evidence(monkeypatch):
    source = mount(monkeypatch, ['one', 'one', 'other'], pictures())
    bank = art.for_gallery(source)
    pixels = icons._lab(pictures()[0], 48)
    # An underexposed picture looks closer to the other rendition by absolute
    # colour in both patches. Only the chroma still points to the true one.
    bank.upper[0, :, 0] = 145
    bank.upper[1] = bank.upper[0]
    bank.upper[1, :, 0] = 135
    bank.upper[1, :, 1] += 2
    bank.center[1] = bank.center[0]
    pixels[art._WIDE, 0] = 135
    assert bank.variant(pixels, 'one') is None
    pixels[art._WIDE, 1] += 2
    assert bank.variant(pixels, 'one') == 'one-1'


def test_unbadged_weak_detail_must_have_the_observed_rendition(monkeypatch):
    images = pictures()
    mount(monkeypatch, ['one', 'two', 'other'], images)
    crop = cv2.resize(images[0], (148, 148))
    raw = icons.read_icon(crop)
    assert raw['card'] == 'one' and not raw['known']
    assert reader.detail_pattern(icons, crop, raw, 'one-0')
    assert not reader.detail_pattern(icons, crop, raw, 'two-1')
    assert not reader.detail_pattern(icons, crop, raw, None)


def test_overview_and_detail_must_agree_outside_nearly_identical_strokes(monkeypatch):
    images = pictures()
    mount(monkeypatch, ['one', 'one', 'other'], images)
    crop = cv2.resize(images[0], (148, 148))
    first, second = (cv2.resize(img, (87, 87)) for img in images[:2])
    hit = icons.read_icon(crop)
    assert hit['card'] == 'one' and reader.detail_known(icons, crop, hit)
    # Isolate the weak-detail branch. The central nearest-name estimate may
    # agree on the wrong rendition, or disagree between two correct images.
    weak = dict(hit, known=False, asset='one-0')
    assert reader.detail_pattern(icons, crop, weak, 'one-0', first)
    assert not reader.detail_pattern(icons, crop, weak, 'one-0', second)
    mistaken = dict(weak, asset='one-1')
    assert not reader.detail_pattern(icons, crop, mistaken, 'one-1')
    assert not reader.detail_pattern(icons, crop, mistaken, 'one-1', second)
    assert reader.detail_pattern(icons, crop, mistaken, 'one-1', first)
