"""Synthetic illustrations for the exam cell fallback. No UI, device or model inference."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.production import master
from agent.live_decision import idol_road_formation
from agent.production.vision import deck, status, enchant_art, memory_icons, prebuilt_card_art
from agent.route.hiro_exam_deck import exam_deck_card_reader

_KEY = "img_general_skillcard_act-2_007"
_OTHER = "img_general_skillcard_ido-3_553"


def _art(seed):
    pixels = np.random.default_rng(seed).integers(32, 240, (15, 15, 3), dtype=np.uint8)
    return cv2.resize(pixels, (256, 256), interpolation=cv2.INTER_CUBIC)


@pytest.fixture
def gallery(monkeypatch):
    deck._exam_cell_index.cache_clear()
    entries = [(_KEY + "-hmsz", _art(1)), (_KEY + "-hrnm", _art(2)), (_OTHER, _art(3))]

    def source():
        return [name for name, _ in entries], np.stack([memory_icons._art_feat(img, 0) for _, img in entries])

    monkeypatch.setattr(prebuilt_card_art, "art", source)
    monkeypatch.setattr(prebuilt_card_art, "other_views", lambda labels: {})
    monkeypatch.setattr(master, "card_by_asset", lambda key: SimpleNamespace(
        _id=key, name=key, plan_type="s", category="Active"))
    yield entries
    deck._exam_cell_index.cache_clear()


def _cell(image, size, border, gain):
    out = np.full((size, size, 3), 35, np.uint8)
    inset = round(size * border)
    width = size - 2 * inset
    box = cv2.resize(image, (width, width), interpolation=cv2.INTER_AREA)
    out[inset:inset + width, inset:inset + width] = cv2.convertScaleAbs(box, alpha=gain)
    cv2.circle(out, (int(size * .13), int(size * .15)), round(size * .14), (241, 34, 35), -1)
    out[int(.40 * size):int(.53 * size), int(.78 * size):int(.89 * size)] = (0, 0, 246)
    out[int(.67 * size):int(.81 * size), int(.4 * size):int(.6 * size)] = (12, 240, 12)
    return out


@pytest.mark.parametrize("size,border,gain", [(118, 0, 1.), (124, 0, .68), (125, 0, 1.16), (141, 4.5 / 96, 1.)])
def test_exam_cells_share_primary_role_art_without_adding_grid_votes(gallery, size, border, gain, monkeypatch):
    monkeypatch.setattr(deck, "_grid_art_index", lambda: pytest.fail("must not change the original gray vote"))
    cell = _cell(gallery[1][1], size, border, gain)
    original = cell.copy()
    assert deck.match_exam_cell(cell)._id == _KEY
    assert np.array_equal(cell, original)
    sides, keep = deck._exam_cell_index()
    assert sides.pixels.dtype == np.uint8 and sides.pixels.shape == (3, keep.sum(), 3)
    assert deck._exam_cell_index.cache_info().misses == 1


def test_dialog_letter_height_only_extends_the_mental_card_crop(gallery, monkeypatch):
    from agent.production.vision import card_select
    from agent.production.vision.ui_templates import tpl

    image = np.full((1280, 720, 3), 155, np.uint8)
    image[824:944, 300:420] = _cell(gallery[0][1], 120, 0, 1.)
    letter = tpl("InProduce.M").pixels
    height, width = letter.shape
    left = 360 - width // 2
    image[929:929 + height, left:left + width] = cv2.cvtColor(letter, cv2.COLOR_GRAY2BGR)
    samples = []
    monkeypatch.setattr(idol_road_formation, "load_formation_thumbnail_matcher", lambda: pytest.fail("unneeded"))
    reader = exam_deck_card_reader(lambda cell: samples.append(cell.shape), None)
    offers = card_select.base_card_options(image, reader=reader)
    assert samples == [(119, 120, 3)]
    assert [offer.card._id for offer in offers] == [_KEY]
    assert deck.match_exam_cell(image[824:942, 300:420]) is None
    assert deck.match_exam_cell(image[824:944, 300:419]) is None


def test_unavailable_art_ties_unrelated_and_unsupported_inputs_never_supply_a_family(gallery, monkeypatch):
    cell = _cell(gallery[0][1], 118, 0, 1.)
    gallery.append((_OTHER, gallery[0][1]))
    for image in (None, np.array(0, np.uint8), np.zeros_like(cell), _art(7)[:118, :118],
                  cell[:, :-1], cell[:84, :84], cell.astype(np.float32), cell):
        assert deck.match_exam_cell(image) is None
    deck._exam_cell_index.cache_clear()
    monkeypatch.setattr(prebuilt_card_art, "art", lambda: None)
    assert deck.match_exam_cell(cell) is None


def test_valid_primary_is_untouched_and_exam_fallback_preserves_grade_and_customization(gallery, monkeypatch):
    def unavailable(cell):
        raise ModuleNotFoundError(name="faiss")

    monkeypatch.setattr(idol_road_formation, "load_formation_thumbnail_matcher", lambda: pytest.fail("unneeded"))
    primary = SimpleNamespace(_id="observed", plan_type="s", category="Active")
    cell = _cell(gallery[1][1], 141, 0, 1.)
    assert exam_deck_card_reader(lambda _: primary, "s")(cell) is primary
    assert deck._exam_cell_index.cache_info().misses == 0
    reader = exam_deck_card_reader(unavailable, "s")
    monkeypatch.setattr(deck, "_has_version", lambda key, level: key == _KEY and level == 1)
    row = deck._identify(cell, reader, lambda _: 1)
    assert row["card_id"] == _KEY and row["upgrade"] == 1 and row["customized"] is True


def test_incompatible_category_or_plan_still_uses_existing_thumbnail_reader(gallery, monkeypatch):
    seen = []
    backup = SimpleNamespace(identify_deck_family=lambda cell: seen.append(cell.shape))
    monkeypatch.setattr(idol_road_formation, "load_formation_thumbnail_matcher", lambda: backup)
    cell = _cell(gallery[1][1], 141, 0, 1.)
    assert exam_deck_card_reader(lambda _: None, "s")(cell, category="Mental") is None
    assert exam_deck_card_reader(lambda _: None, "a")(cell, category="Active") is None
    assert exam_deck_card_reader(lambda _: None, "s")(cell, category="Active")._id == _KEY
    assert seen == [cell.shape, cell.shape]


def test_amplified_cell_requires_the_remaining_nonwhite_pattern():
    def lab(levels):
        gray = np.repeat(levels[..., None], 3, axis=2).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_BGR2LAB).astype(np.float32)

    pixels = np.full((3, enchant_art.CELL_MASK.sum()), 163., np.float32)
    pixels[[0, 2], :20] = 83
    pixels[1, :9] = 83
    ref = lab(pixels)
    bright = lab((pixels * 1.65).clip(0, 255))
    bright[2, 20:35] = bright[2, :15]
    peaks = (enchant_art._texture(bright) * enchant_art._texture(ref)).sum(axis=1)
    # Same foreground, too few samples, and a different silhouette.
    assert enchant_art._cell_confirmation(bright, ref, peaks, .42).tolist() == [True, False, False]


def test_two_independent_crops_must_agree_on_the_exact_role_and_separate_other_cards(gallery, monkeypatch):
    sides, keep = deck._exam_cell_index()
    label, image = gallery[0]
    view = memory_icons._art_feat(image, 0)[keep]
    centre = status._norm(status._inner(image))
    keys = [label, _OTHER]
    data = np.stack([centre, status._norm(status._inner(gallery[2][1]))])
    monkeypatch.setattr(status, "_card_index", lambda: (keys, data, None))
    scores = np.array([.74, .78, .55])
    assert sides._centred_cell(image, view, scores) == label
    assert not sides._centred_cell(image, view, np.array([.74, .78, .66]))
    assert not sides._centred_cell(image, sides.pixels[1].astype(np.float32), scores)
    data[1] = centre
    assert not sides._centred_cell(image, view, scores)
    monkeypatch.setattr(status, "_card_index", lambda: ([], None, None))
    assert not sides._centred_cell(image, view, scores)


def test_close_bright_competitors_require_the_chosen_pose_and_its_own_centre(gallery, monkeypatch):
    key, image = gallery[0]
    pixels = memory_icons._art_feat(image, 0)[enchant_art.CELL_MASK]
    observed = pixels.copy()
    observed[:, 1] += 17.
    rival = pixels.copy()
    rival[:, 0] += np.random.default_rng(46).normal(0., 11., len(rival))
    refs = np.stack([pixels, rival]).clip(0, 255).astype(np.uint8)
    sides = enchant_art.Sides([key, _OTHER], np.array([_KEY, _OTHER]), refs, enchant_art._texture(refs))
    views = np.stack([np.zeros_like(observed), observed])
    rival_score = sides.texture[1] @ enchant_art._texture(views)[1]
    assert .85 < rival_score < .99
    matrix = np.stack([status._norm(status._inner(image))])
    monkeypatch.setattr(status, "_card_index", lambda: ([key], matrix, None))
    assert sides.match_cell(views, [gallery[2][1], image]) == key
    assert not sides.match_cell(views, [image, gallery[2][1]])
    monkeypatch.setattr(status, "_card_index", lambda: ([gallery[1][0]], matrix, None))
    assert not sides.match_cell(views, [image, image])


def test_an_absolute_lead_alone_cannot_resolve_a_missing_lookalike(gallery, monkeypatch):
    key, image = gallery[0]
    size = int(enchant_art.CELL_MASK.sum())
    seen = np.full((1, size, 3), 128., np.float32)
    seen[0, :, 0] += np.resize([-28., -28., 28., 28.], size)
    refs = np.repeat(seen, 2, axis=0)
    noise = np.resize([1., -1.], size)
    refs[0, :, 0] += 8 * noise
    refs[0, :, 1] += 8
    refs[1, :, 0] += 17 * noise
    sides = enchant_art.Sides([key, _OTHER], np.array([_KEY, _OTHER]), refs.astype(np.uint8),
                              enchant_art._texture(refs))
    top, runner = sides.texture @ enchant_art._texture(seen)[0]
    assert top - runner >= .10 and not enchant_art._separated(top, runner)
    matrix = np.stack([status._norm(status._inner(image))])
    monkeypatch.setattr(status, "_card_index", lambda: ([key], matrix, None))
    assert sides.match_cell(seen, [image]) == key
    assert not sides.match_cell(seen, [gallery[2][1]])


def test_projected_brightness_cannot_mask_conflicting_detail_or_pick_a_different_winner(gallery, monkeypatch):
    label, image = gallery[0]
    sides, keep = deck._exam_cell_index()
    bright = cv2.convertScaleAbs(image, alpha=1.1)
    view = memory_icons._art_feat(bright, 0)[keep]
    matrix = np.stack([status._norm(status._inner(image)), status._norm(status._inner(gallery[2][1]))])
    monkeypatch.setattr(status, "_card_index", lambda: ([label, _OTHER], matrix, None))
    scores = np.array([.976, .71, .941])
    assert sides._centred_cell(bright, view, scores) == label
    assert not sides._centred_cell(bright, view, np.array([.976, .99, .941]))
    assert not sides._centred_cell(bright, view, np.array([.976, .71, .976]))
    # Preserve a strong whole-centre match but change just its internal detail.
    other = matrix[1].reshape(24, 24)
    middle = matrix[0].reshape(24, 24)[3:17, 4:20]
    middle += .8 * other[3:17, 4:20]
    matrix[0] = status._norm(matrix[0])
    assert matrix[0] @ status._norm(status._inner(bright)) >= .90
    assert not sides._centred_cell(bright, view, scores)


def test_exam_art_coverage_counts_a_second_framing_once_per_family(gallery, monkeypatch):
    from tools.task275.live_core_gallery_audit import loaded_views

    name, image = gallery[0]
    monkeypatch.setattr(prebuilt_card_art, "other_views", lambda labels: {name: image})
    monkeypatch.setattr(prebuilt_card_art, "gray", lambda key: None)
    monkeypatch.setattr(deck, "_grid_art_index", lambda: ([_KEY], np.zeros((1, 6))))
    names = {name: "one", gallery[1][0]: "one", _OTHER: "two", _KEY + "-shro": "one"}
    views = loaded_views(names, {"one", "two"}, None)
    assert views["grid"]["missing_visible"] == ["two"]
    assert views["exam_cell_art"] == {
        "labels": 4, "families": 2, "visible": 2, "covered_visible": 2,
        "missing_visible": [], "missing_role_keys": [_KEY + "-shro"]}
    assert views["memory_art"]["labels"] == 3
