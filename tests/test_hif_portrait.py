"""Geometry, negative cases and local PNG loading. All artwork is synthetic."""
import json
import struct

import cv2
import numpy as np
import pytest

from agent.route import hif_portrait as portraits

IDOL = "i_card-kcna-3-014"
SKIN = "i_card-skin-kcna-3-014"


def tile(key=314):
    rng = np.random.default_rng(key)
    picture = rng.integers(25, 220, (24, 18, 3), dtype=np.uint8)
    picture = cv2.resize(picture, (216, 288), interpolation=cv2.INTER_CUBIC)
    # Shared top and bottom decorations must not dominate the match.
    picture[:68] = 200
    cv2.circle(picture, (42, 35), 24, (37, 55, 94), 7)
    picture[-64:] = 38
    cv2.putText(picture, "6 2", (40, 266), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (218, 213, 159), 3)
    return picture


def screen():
    return np.full((1280, 720, 3), 95, dtype=np.uint8)


def paste(image, ref, x, y, width=144):
    h = round(width * 4 / 3)
    image[y:y+h, x:x+width] = cv2.resize(ref, (width, h), interpolation=cv2.INTER_LINEAR)


def checked(image, refs):
    before = image.tobytes()
    result = portraits.preview_with_references(image, refs)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert before == image.tobytes()
    if result["status"] != "candidate":
        assert result["status"] == "rejected" and result["box"] is None
    else:
        assert result["reason"] == "require_title_and_idol"
    return result


@pytest.mark.parametrize("x,y,w", [(32, 570, 144), (202, 661, 149), (374, 714, 146), (544, 844, 144), (544, 844, 152)])
def test_preview_returns_one_local_box_without_executing_an_action(x, y, w):
    image = screen()
    ref = tile()
    paste(image, tile(953), 32, 769)
    if x == 32:
        image[769:] = 95
    paste(image, ref, x, y, w)
    found = checked(image, [ref])
    assert found["status"] == "candidate"
    left, top, right, bottom = found["box"]
    assert abs(left - x) <= 3 and abs(top - y) <= 3 and abs(right - x - w) <= 3
    assert top < bottom <= 992
    assert found["score"] > .80


def test_brightness_shift_different_level_marks_and_two_views_of_one_card():
    image = screen()
    ref = tile()
    lower = cv2.convertScaleAbs(ref, alpha=.80, beta=12)
    lower[:64, :70] = 45
    lower[-54:] = 100
    paste(image, lower, 374, 676)
    assert checked(image, [ref, lower])["status"] == "candidate"
    assert checked(image, [ref])["status"] == "candidate"


def test_multiple_cards_or_duplicated_portrait_are_ambiguous():
    image = screen()
    ref = tile()
    paste(image, ref, 202, 572)
    paste(image, ref, 202, 790)
    assert checked(image, [ref])["reason"] == "ambiguous"
    image = screen()
    paste(image, ref, 32, 650)
    paste(image, tile(2), 544, 650)
    assert checked(image, [ref, tile(2)])["reason"] == "ambiguous"


def test_reject_matching_badges_and_palette_with_foreign_interior():
    image = screen()
    ref = tile()
    wrong = ref.copy()
    wrong[68:-64] = wrong[68:-64, ::-1]
    paste(image, wrong, 374, 610)
    paste(image, tile(33), 544, 610)
    assert checked(image, [ref])["reason"] == "weak_match"


def test_reject_reflected_clipped_outside_or_incomplete_views():
    image = screen()
    ref = tile()
    paste(image, ref, 32, 212)
    paste(image, ref, 544, 915)
    paste(image, ref, 275, 660)
    assert checked(image, [ref])["status"] == "rejected"
    image[568:992] = 255
    result = checked(image, [ref])
    assert result["reason"] == "frame_clipped" and result["clipped"] == 1.
    ref[70:216, :120] = 254
    assert checked(screen(), [ref])["reason"] == "reference_clipped"


def test_reject_individually_clipped_candidate_even_when_page_looks_normal():
    ref = tile()
    image = screen()
    key = ref.copy()
    key[72:216, :95] = 255
    paste(image, key, 202, 615)
    assert checked(image, [ref])["status"] == "rejected"


def test_lone_edge_or_badge_is_not_a_portrait():
    ref = np.full((288, 216, 3), 92, dtype=np.uint8)
    cv2.circle(ref, (41, 110), 25, (225, 220, 248), 12)
    image = screen()
    paste(image, ref, 32, 740)
    assert checked(image, [ref])["status"] == "rejected"


@pytest.mark.parametrize("bad", [None, np.zeros((1280, 720), np.uint8),
                                  np.zeros((640, 360, 3), np.uint8), np.zeros((1280, 720, 3), np.float32)])
def test_wrong_screen_size_format_or_type_fails_closed(bad):
    assert portraits.preview_with_references(bad, [tile()])["reason"] == "shape"


@pytest.mark.parametrize("refs", [None, [None], [tile()] * 5, [np.zeros((80, 112, 3), np.uint8)],
                                   [np.zeros((154, 154, 3), np.uint8)], [np.zeros((256, 192, 3), np.uint8)]])
def test_malformed_or_unusable_reference_fails_closed(refs):
    assert checked(screen(), refs)["reason"] == "bad_reference"


@pytest.mark.parametrize("name", ["", None, "i_card-../outside", "../i_card-kcna-3-014", "i_card-kcna-3-014/x"])
def test_idol_id_cannot_address_a_file(tmp_path, name):
    assert portraits.preview_portrait(screen(), name, root=tmp_path)["reason"] == "bad_reference"


def test_matching_local_reference_and_no_cross_id_lookup(tmp_path):
    image, ref = screen(), tile()
    paste(image, ref, 32, 572)
    assert portraits.preview_portrait(image, SKIN, root=tmp_path)["reason"] == "missing_reference"
    folder = tmp_path / IDOL
    folder.mkdir()
    blob = cv2.imencode(".png", ref)[1].tobytes()
    (folder / "form.png").write_bytes(blob)
    for key in (SKIN, IDOL):
        assert portraits.preview_portrait(image, key, root=tmp_path)["status"] == "candidate"
    assert portraits.preview_portrait(image, "i_card-kcna-3-015", root=tmp_path)["reason"] == "missing_reference"
    assert (folder / "form.png").read_bytes() == blob
    (folder / "form.png").write_bytes(b"broken")
    assert portraits.preview_portrait(image, IDOL, root=tmp_path)["reason"] == "bad_reference"


def test_png_bounds_are_checked_before_decoding(tmp_path, monkeypatch):
    folder = tmp_path / IDOL
    folder.mkdir()
    head = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    (folder / "large.png").write_bytes(head + struct.pack(">II", 60000, 80000) + bytes(12))
    monkeypatch.setattr(cv2, "imdecode", lambda *_: pytest.fail("unbounded decode"))
    assert portraits.preview_portrait(screen(), IDOL, root=tmp_path)["reason"] == "bad_reference"


def test_transparent_interior_rejected(tmp_path):
    folder = tmp_path / IDOL
    folder.mkdir()
    rgba = cv2.cvtColor(tile(), cv2.COLOR_BGR2BGRA)
    rgba[120:170, :, 3] = 0
    (folder / "bad.png").write_bytes(cv2.imencode(".png", rgba)[1].tobytes())
    assert portraits.preview_portrait(screen(), IDOL, root=tmp_path)["reason"] == "bad_reference"
